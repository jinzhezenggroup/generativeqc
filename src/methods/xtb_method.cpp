#include "methods/xtb_method.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/periodic_cell.hpp"
#include "methods/batch_capabilities.hpp"
#include "methods/geometry.hpp"
#include "methods/gfn1_runtime_bridge.hpp"
#include "methods/gfn2_runtime_bridge.hpp"

namespace generativeqc::methods::detail {
namespace {

generativeqc_status map_gfn2_runtime_status(Gfn2RuntimeStatus status) noexcept {
  switch (status) {
    case Gfn2RuntimeStatus::kInvalidArgument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case Gfn2RuntimeStatus::kBackendUnavailable:
    case Gfn2RuntimeStatus::kNotSupported:
    case Gfn2RuntimeStatus::kNotImplemented:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case Gfn2RuntimeStatus::kAllocationFailed:
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    case Gfn2RuntimeStatus::kNotConverged:
      return GENERATIVEQC_STATUS_NOT_CONVERGED;
    case Gfn2RuntimeStatus::kEigensolverFailed:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    case Gfn2RuntimeStatus::kSuccess:
    case Gfn2RuntimeStatus::kInternalError:
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

[[noreturn]] void throw_gfn2_runtime(Gfn2RuntimeStatus status, const char* stage,
                                     const std::string& detail = {}) {
  const generativeqc_status mapped = map_gfn2_runtime_status(status);
  std::string message = std::string("GFN2-xTB ") + stage + " failed: ";
  message += detail.empty() ? gfn2_runtime_status_name(status) : detail;
  throw MethodError(mapped, message);
}

void validate_xtb_descriptor_options(generativeqc_method method,
                                     const generativeqc_method_descriptor& descriptor,
                                     core::ContextState& context) {
  const bool is_gfn1 = method == GENERATIVEQC_METHOD_GFN1_XTB;
  const char* label = is_gfn1 ? "GFN1-xTB" : "GFN2-xTB";
  if (context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
      context.requested_backend != GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string("unsupported ") + label + " execution backend");
  if (is_gfn1 && context.requested_backend == GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "GFN1-xTB native CUDA execution is not yet admitted; use CPU execution");
#if !defined(GENERATIVEQC_HAS_GFN2_CUDA)
  if (!is_gfn1 && context.requested_backend == GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "GFN2-xTB native CUDA execution is not included in this build");
#endif
  if (descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(label) + " does not use Gaussian density fitting");
  if (descriptor.precision_mode != GENERATIVEQC_PRECISION_FP64)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      std::string(label) + " currently exposes FP64 execution only");
  if (descriptor.max_iterations == 0u ||
      descriptor.max_iterations > std::numeric_limits<std::int32_t>::max())
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(label) + " maximum iterations must fit positive int32");
  if (descriptor.diis_history == 0u || descriptor.diis_history > 64u)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(label) + " mixer history must lie in [1, 64]");
  if (!(descriptor.energy_tolerance > 0.0) || !std::isfinite(descriptor.energy_tolerance) ||
      !(descriptor.density_tolerance > 0.0) || !std::isfinite(descriptor.density_tolerance))
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(label) + " SCC tolerances must be positive finite values");
}

generativeqc_gfn2_periodic_energy_diagnostic_v1 to_c_periodic_diagnostic(
    const Gfn2PeriodicEnergyDiagnostic& src) noexcept {
  generativeqc_gfn2_periodic_energy_diagnostic_v1 out{};
  out.struct_size = sizeof(out);
  out.abi_version = GENERATIVEQC_ABI_VERSION;
  out.available = src.available ? 1 : 0;
  out.reserved = 0u;
  out.total_energy = src.total_energy;
  out.core_energy = src.core_energy;
  out.es2_energy = src.es2_energy;
  out.es3_energy = src.es3_energy;
  out.aes2_energy = src.aes2_energy;
  out.spin_energy = src.spin_energy;
  out.d4_two_body_energy = src.d4_two_body_energy;
  out.d4_atm_energy = src.d4_atm_energy;
  out.repulsion_energy = src.repulsion_energy;
  out.entropy_energy = src.entropy_energy;
  out.internal_energy = src.internal_energy;
  out.ewald_alpha_es2 = src.ewald_alpha_es2;
  out.ewald_alpha_aes2 = src.ewald_alpha_aes2;
  return out;
}

Gfn2RuntimeBackend runtime_backend(generativeqc_backend backend) {
  if (backend == GENERATIVEQC_BACKEND_CPU_REFERENCE) return Gfn2RuntimeBackend::kCpu;
  if (backend == GENERATIVEQC_BACKEND_CUDA) return Gfn2RuntimeBackend::kCuda;
  throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unsupported GFN2-xTB execution backend");
}

class Gfn2PreparedCalculation final : public PreparedCalculation {
 public:
  Gfn2PreparedCalculation(const Capabilities& capabilities, const core::System& system,
                          const generativeqc_method_descriptor& descriptor,
                          core::ContextState& context)
      : PreparedCalculation(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        atoms_(system.atoms),
        periodic_(system.periodic),
        external_electrostatics_(system.external_electrostatics),
        charge_(system.charge),
        multiplicity_(system.multiplicity),
        backend_(context.requested_backend),
        maximum_iterations_(descriptor.max_iterations),
        mixer_history_(descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance),
        charge_tolerance_(descriptor.density_tolerance) {
    if (maximum_iterations_ == 0u || maximum_iterations_ > std::numeric_limits<std::int32_t>::max())
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN2-xTB maximum iterations must fit positive int32");
    if (mixer_history_ == 0u || mixer_history_ > 64u)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN2-xTB mixer history must lie in [1, 64]");
    if (!(energy_tolerance_ > 0.0) || !std::isfinite(energy_tolerance_) ||
        !(charge_tolerance_ > 0.0) || !std::isfinite(charge_tolerance_))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN2-xTB SCC tolerances must be positive finite values");
    if (periodic_.enabled && backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
        && backend_ != GENERATIVEQC_BACKEND_CUDA
#endif
    )
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic GFN2-xTB requires CPU or CUDA runtime support");
    // The context is locked by preparation's ABI boundary. Reuse only the
    // backend owner: execute still submits the full request with FRESH SCC,
    // and the bridge validates topology/options and refreshes coordinates.
    runtime_ = std::dynamic_pointer_cast<Gfn2RuntimeBridge>(context.workspace);
    if (!runtime_) {
      runtime_ = std::make_shared<Gfn2RuntimeBridge>(runtime_backend(backend_), context.device_id);
      context.workspace = runtime_;
    }
  }

  [[nodiscard]] std::size_t atom_count() const noexcept override { return atoms_.size(); }
  [[nodiscard]] const Capabilities& capabilities() const noexcept override { return capabilities_; }
  [[nodiscard]] generativeqc_property_flags supported_properties() const noexcept override {
    return periodic_.enabled
               ? static_cast<generativeqc_property_flags>(GENERATIVEQC_PROPERTY_ENERGY |
                                                          GENERATIVEQC_PROPERTY_FORCES |
                                                          GENERATIVEQC_PROPERTY_STRESS)
               : capabilities_.supported_properties;
  }

  Result execute_impl(bool compute_forces) override {
    return execute_periodic_impl(compute_forces, false);
  }

  Result execute_periodic_impl(bool compute_forces, bool compute_stress) override {
    if (compute_stress && !periodic_.enabled) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "GFN2-xTB stress requires a periodic system");
    }
    std::vector<std::int32_t> atomic_numbers;
    atomic_numbers.reserve(atoms_.size());
    for (const core::Atom& atom : atoms_) {
      atomic_numbers.push_back(atom.atomic_number);
    }
    const auto positions = geometry::coordinates(atoms_);

    const bool has_qmmm = external_electrostatics_.active();
    Gfn2RuntimeRequest request;
    request.atomic_numbers = atomic_numbers;
    request.positions = positions;
    request.periodic = periodic_;
    request.charge = charge_;
    request.multiplicity = multiplicity_;
    request.compute_forces = compute_forces;
    request.compute_atomic_charges = has_qmmm;
    request.compute_point_charge_forces =
        compute_forces && external_electrostatics_.has_point_charges();
    request.compute_stress = compute_stress;
    request.maximum_iterations = static_cast<std::int32_t>(maximum_iterations_);
    request.mixer_history = static_cast<std::int32_t>(mixer_history_);
    request.energy_tolerance = energy_tolerance_;
    request.charge_tolerance = charge_tolerance_;
    if (has_qmmm) {
      // Reuse the persistent workspace plan and warm SCC state across MD steps
      // while falling back cleanly to fresh SAD initialization on first step or
      // topology change.
      request.external_electrostatics = &external_electrostatics_;
      request.scc_start_mode = Gfn2SccStartMode::kWarm;
      request.allow_warm_fallback = true;
      request.update_warm_state = true;
    }

    Gfn2RuntimeResult runtime_result = runtime_->execute(request);
    if (runtime_result.status != Gfn2RuntimeStatus::kSuccess)
      throw_gfn2_runtime(runtime_result.status, "execution", runtime_result.detail);

    Result result;
    result.energy = runtime_result.energy;
    result.forces = std::move(runtime_result.forces);
    result.stress = runtime_result.stress;
    if (has_qmmm) {
      result.mulliken_charges = std::move(runtime_result.atomic_charges);
      result.external_point_forces = std::move(runtime_result.point_charge_forces);
    }
    result.convergence.iterations = runtime_result.iterations;
    result.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
    result.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
    result.convergence.converged = runtime_result.converged;
    result.executed_backend = backend_;
    if (runtime_result.periodic_energy_diagnostic &&
        runtime_result.periodic_energy_diagnostic->available) {
      result.gfn2_periodic_energy_diagnostic =
          to_c_periodic_diagnostic(*runtime_result.periodic_energy_diagnostic);
    }
    return result;
  }

 private:
  const Capabilities& capabilities_;
  std::vector<core::Atom> atoms_;
  core::PeriodicBoundary periodic_;
  core::ExternalElectrostatics external_electrostatics_;
  int charge_{};
  unsigned multiplicity_{1u};
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  unsigned maximum_iterations_{};
  unsigned mixer_history_{};
  double energy_tolerance_{};
  double charge_tolerance_{};
  std::shared_ptr<Gfn2RuntimeBridge> runtime_;
};

class Gfn2PreparedBatch final : public PreparedBatch,
                                public BatchWarmStartControls,
                                public BatchExternalElectrostaticsControls {
 public:
  Gfn2PreparedBatch(const Capabilities& capabilities, core::ContextState& context,
                    std::vector<core::System> systems,
                    const generativeqc_method_descriptor& descriptor,
                    generativeqc_batch_flags flags)
      : PreparedBatch(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        systems_(std::move(systems)),
        backend_(context.requested_backend),
        warm_enabled_((flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0u),
        maximum_iterations_(descriptor.max_iterations),
        mixer_history_(descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance),
        charge_tolerance_(descriptor.density_tolerance),
        runtime_(
            std::make_unique<Gfn2RuntimeBridge>(runtime_backend(backend_), context.device_id)) {
    const std::size_t count = systems_.size();
    bool any_periodic = false;
    bool any_molecular = false;
    for (const auto& sys : systems_) {
      if (sys.periodic.enabled) {
        any_periodic = true;
      } else {
        any_molecular = true;
      }
    }
    if (any_periodic && any_molecular) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "GFN2-xTB prepared batch cannot mix periodic and molecular systems");
    }
    if (any_periodic && backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
        && backend_ != GENERATIVEQC_BACKEND_CUDA
#endif
    ) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic GFN2-xTB prepared batches require CPU or CUDA runtime support");
    }
    periodic_batch_ = any_periodic;
    atomic_numbers_.resize(count);
    last_valid_coordinates_.resize(count);
    bucket_ids_.resize(count);
    std::map<std::vector<std::int32_t>, std::size_t> buckets;
    for (std::size_t i = 0u; i < count; ++i) {
      atomic_numbers_[i].reserve(systems_[i].atoms.size());
      for (const core::Atom& atom : systems_[i].atoms) {
        atomic_numbers_[i].push_back(atom.atomic_number);
      }
      last_valid_coordinates_[i] = geometry::coordinates(systems_[i]);
      auto [it, inserted] = buckets.emplace(atomic_numbers_[i], buckets.size());
      (void)inserted;
      bucket_ids_[i] = it->second;
    }
  }

  [[nodiscard]] std::size_t size() const noexcept override { return systems_.size(); }

  [[nodiscard]] std::optional<generativeqc_property_flags> supported_properties(
      std::size_t index) const noexcept override {
    if (index >= systems_.size()) return std::nullopt;
    return systems_[index].periodic.enabled
               ? static_cast<generativeqc_property_flags>(GENERATIVEQC_PROPERTY_ENERGY |
                                                          GENERATIVEQC_PROPERTY_FORCES |
                                                          GENERATIVEQC_PROPERTY_STRESS)
               : capabilities_.supported_properties;
  }

  void clear_warm_starts() override {
    if (runtime_) runtime_->clear_warm_states();
  }

  void set_warm_start_updates(bool enabled) override { warm_updates_ = enabled; }

  void set_item_external_electrostatics(std::size_t index,
                                        core::ExternalElectrostatics electrostatics) override {
    if (index >= systems_.size()) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN2-xTB batch item index out of range");
    }
    if (periodic_batch_) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "external electrostatics is not supported on periodic GFN2-xTB batches");
    }
    systems_[index].external_electrostatics = std::move(electrostatics);
  }

 protected:
  std::vector<BatchItemResult> execute_impl(const Coordinates& coordinates,
                                            bool compute_forces) override {
    return execute_periodic_impl(coordinates, compute_forces, false);
  }

  std::vector<BatchItemResult> execute_periodic_impl(const Coordinates& coordinates,
                                                     bool compute_forces,
                                                     bool compute_stress) override {
    if (compute_stress && !periodic_batch_) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "GFN2-xTB batch stress requires periodic systems");
    }
    if (!coordinates.empty() && coordinates.size() != size()) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN2-xTB batch coordinates do not match system count");
    }

    const std::size_t count = size();
    std::vector<BatchItemResult> results(count);
    std::vector<std::uint8_t> item_valid(count, 0u);
    std::vector<std::vector<double>> target_positions(count);
    std::vector<Gfn2RuntimeBatchItemRequest> runtime_items(count);
    bool any_valid = false;
    bool any_qmmm = false;
    bool any_point_charges = false;

    for (std::size_t i = 0u; i < count; ++i) {
      auto& result = results[i];
      const core::ExternalElectrostatics* ext = systems_[i].external_electrostatics.active()
                                                    ? &systems_[i].external_electrostatics
                                                    : nullptr;
      if (ext != nullptr) {
        any_qmmm = true;
        if (ext->has_point_charges()) any_point_charges = true;
      }
      try {
        auto target = geometry::bind_batch_item(systems_[i], coordinates, i, result, backend_,
                                                bucket_ids_[i]);
        target_positions[i] = geometry::coordinates(target);
        item_valid[i] = 1u;
        any_valid = true;
        runtime_items[i] = {atomic_numbers_[i],
                            target_positions[i],
                            systems_[i].charge,
                            systems_[i].multiplicity,
                            /*active=*/true,
                            /*warm_start=*/warm_enabled_,
                            /*update_warm_state=*/warm_enabled_ && warm_updates_,
                            systems_[i].periodic,
                            ext};
      } catch (const std::invalid_argument& error) {
        // Isolate malformed coordinates without mutating this slot's retained
        // warm checkpoint or rebuilding the ragged batch topology.
        item_valid[i] = 0u;
        result.status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        result.detail = error.what();
        result.warm_start_used = false;
        result.warm_start_fallback = false;
        result.gfn2_scc_state = Gfn2SccStateDiagnostic{
            false, false, false,
            static_cast<std::uint32_t>(Gfn2SccStateDisposition::kFreshInvalidatedState)};
        runtime_items[i] = {atomic_numbers_[i],
                            last_valid_coordinates_[i],
                            systems_[i].charge,
                            systems_[i].multiplicity,
                            /*active=*/false,
                            /*warm_start=*/false,
                            /*update_warm_state=*/false,
                            systems_[i].periodic,
                            ext};
      }
    }

    if (!any_valid) return results;

    Gfn2RuntimeBatchRequest batch_request;
    batch_request.items = runtime_items;
    batch_request.compute_forces = compute_forces;
    batch_request.compute_atomic_charges = any_qmmm;
    batch_request.compute_point_charge_forces = compute_forces && any_point_charges;
    batch_request.compute_stress = compute_stress;
    batch_request.allow_warm_fallback = true;
    batch_request.maximum_iterations = static_cast<std::int32_t>(maximum_iterations_);
    batch_request.mixer_history = static_cast<std::int32_t>(mixer_history_);
    batch_request.energy_tolerance = energy_tolerance_;
    batch_request.charge_tolerance = charge_tolerance_;

    Gfn2RuntimeBatchResult batch_result = runtime_->execute_batch(batch_request);
    if (batch_result.status != Gfn2RuntimeStatus::kSuccess) {
      throw_gfn2_runtime(batch_result.status, "batch execution", batch_result.detail);
    }
    if (batch_result.items.size() != count) {
      throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                        "GFN2-xTB batch runtime returned an incomplete result vector");
    }

    for (std::size_t i = 0u; i < count; ++i) {
      if (item_valid[i] == 0u) {
        if (results[i].gfn2_scc_state) {
          results[i].gfn2_scc_state->workspace_reused = batch_result.items[i].workspace_reused;
        }
        continue;
      }
      last_valid_coordinates_[i] = std::move(target_positions[i]);
      auto& src = batch_result.items[i];
      auto& dst = results[i];
      dst.bucket_id = bucket_ids_[i];
      dst.warm_start_used = src.warm_scc_state_used || src.warm_scc_fallback;
      dst.warm_start_fallback = src.warm_scc_fallback;
      dst.gfn2_scc_state = Gfn2SccStateDiagnostic{
          src.workspace_reused, src.warm_scc_state_used, src.warm_scc_fallback,
          static_cast<std::uint32_t>(src.scc_state_disposition)};
      dst.calculation.executed_backend = backend_;
      dst.calculation.convergence.iterations = src.iterations;
      dst.calculation.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
      dst.calculation.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
      dst.calculation.convergence.converged = src.converged;

      if (src.status == Gfn2RuntimeStatus::kSuccess && src.converged) {
        dst.status = GENERATIVEQC_STATUS_SUCCESS;
        dst.calculation.energy = src.energy;
        dst.calculation.forces = std::move(src.forces);
        dst.calculation.stress = src.stress;
        if (systems_[i].external_electrostatics.active()) {
          dst.calculation.mulliken_charges = std::move(src.atomic_charges);
          dst.calculation.external_point_forces = std::move(src.point_charge_forces);
        }
        if (src.periodic_energy_diagnostic && src.periodic_energy_diagnostic->available) {
          dst.calculation.gfn2_periodic_energy_diagnostic =
              to_c_periodic_diagnostic(*src.periodic_energy_diagnostic);
        }
      } else {
        dst.status = map_gfn2_runtime_status(src.status);
        dst.detail = src.detail.empty() ? gfn2_runtime_status_name(src.status) : src.detail;
        dst.calculation.energy = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.forces.clear();
      }
    }
    return results;
  }

 private:
  const Capabilities& capabilities_;
  std::vector<core::System> systems_;
  std::vector<std::vector<std::int32_t>> atomic_numbers_;
  std::vector<std::vector<double>> last_valid_coordinates_;
  std::vector<std::size_t> bucket_ids_;
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  bool periodic_batch_{false};
  bool warm_enabled_{};
  bool warm_updates_{true};
  unsigned maximum_iterations_{};
  unsigned mixer_history_{};
  double energy_tolerance_{};
  double charge_tolerance_{};
  std::unique_ptr<Gfn2RuntimeBridge> runtime_;
};

generativeqc_status map_gfn1_runtime_status(Gfn1RuntimeStatus status) noexcept {
  switch (status) {
    case Gfn1RuntimeStatus::kInvalidArgument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case Gfn1RuntimeStatus::kBackendUnavailable:
    case Gfn1RuntimeStatus::kNotSupported:
    case Gfn1RuntimeStatus::kNotImplemented:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case Gfn1RuntimeStatus::kAllocationFailed:
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    case Gfn1RuntimeStatus::kNotConverged:
      return GENERATIVEQC_STATUS_NOT_CONVERGED;
    case Gfn1RuntimeStatus::kEigensolverFailed:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    case Gfn1RuntimeStatus::kSuccess:
    case Gfn1RuntimeStatus::kInternalError:
    default:
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}

class Gfn1WorkspaceOwner final : public core::ContextWorkspace {
 public:
  Gfn1RuntimeBridge bridge;
};

class Gfn1PreparedCalculation final : public PreparedCalculation {
 public:
  Gfn1PreparedCalculation(const Capabilities& capabilities, const core::System& system,
                          const generativeqc_method_descriptor& descriptor,
                          core::ContextState& context)
      : PreparedCalculation(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        atoms_(system.atoms),
        charge_(system.charge),
        multiplicity_(system.multiplicity),
        backend_(context.requested_backend),
        maximum_iterations_(descriptor.max_iterations),
        mixer_history_(descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance),
        charge_tolerance_(descriptor.density_tolerance) {
    workspace_ = std::dynamic_pointer_cast<Gfn1WorkspaceOwner>(context.workspace);
    if (!workspace_) {
      workspace_ = std::make_shared<Gfn1WorkspaceOwner>();
      context.workspace = workspace_;
    }
  }

  [[nodiscard]] std::size_t atom_count() const noexcept override { return atoms_.size(); }
  [[nodiscard]] const Capabilities& capabilities() const noexcept override { return capabilities_; }

  Result execute_impl(bool compute_forces) override {
    std::vector<std::int32_t> atomic_numbers;
    atomic_numbers.reserve(atoms_.size());
    for (const core::Atom& atom : atoms_) {
      atomic_numbers.push_back(atom.atomic_number);
    }
    const auto positions = geometry::coordinates(atoms_);

    Gfn1RuntimeRequest request;
    request.atomic_numbers = atomic_numbers;
    request.positions = positions;
    request.charge = charge_;
    request.multiplicity = multiplicity_;
    request.compute_forces = compute_forces;
    request.maximum_iterations = static_cast<std::int32_t>(maximum_iterations_);
    request.mixer_history = static_cast<std::int32_t>(mixer_history_);
    request.energy_tolerance = energy_tolerance_;
    request.charge_tolerance = charge_tolerance_;

    auto runtime_result = workspace_->bridge.execute(request);
    if (runtime_result.status != Gfn1RuntimeStatus::kSuccess) {
      throw MethodError(
          map_gfn1_runtime_status(runtime_result.status),
          std::string("GFN1-xTB execution failed: ") +
              (runtime_result.detail.empty() ? gfn1_runtime_status_name(runtime_result.status)
                                             : runtime_result.detail));
    }

    Result result;
    result.energy = runtime_result.energy;
    result.forces = std::move(runtime_result.forces);
    result.convergence.iterations = runtime_result.iterations;
    result.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
    result.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
    result.convergence.converged = runtime_result.converged;
    result.executed_backend = backend_;
    return result;
  }

 private:
  const Capabilities& capabilities_;
  std::vector<core::Atom> atoms_;
  int charge_{};
  unsigned multiplicity_{1u};
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  unsigned maximum_iterations_{};
  unsigned mixer_history_{};
  double energy_tolerance_{};
  double charge_tolerance_{};
  std::shared_ptr<Gfn1WorkspaceOwner> workspace_;
};

class Gfn1PreparedBatch final : public PreparedBatch, public BatchWarmStartControls {
 public:
  Gfn1PreparedBatch(const Capabilities& capabilities, core::ContextState& context,
                    std::vector<core::System> systems,
                    const generativeqc_method_descriptor& descriptor,
                    generativeqc_batch_flags flags)
      : PreparedBatch(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        systems_(std::move(systems)),
        backend_(context.requested_backend),
        warm_enabled_((flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0u),
        maximum_iterations_(descriptor.max_iterations),
        mixer_history_(descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance),
        charge_tolerance_(descriptor.density_tolerance),
        bridges_(systems_.size()) {
    const std::size_t count = systems_.size();
    atomic_numbers_.resize(count);
    bucket_ids_.resize(count);
    std::map<std::vector<std::int32_t>, std::size_t> buckets;
    for (std::size_t i = 0u; i < count; ++i) {
      atomic_numbers_[i].reserve(systems_[i].atoms.size());
      for (const core::Atom& atom : systems_[i].atoms) {
        atomic_numbers_[i].push_back(atom.atomic_number);
      }
      auto [it, inserted] = buckets.emplace(atomic_numbers_[i], buckets.size());
      (void)inserted;
      bucket_ids_[i] = it->second;
    }
  }

  [[nodiscard]] std::size_t size() const noexcept override { return systems_.size(); }

  [[nodiscard]] std::optional<generativeqc_property_flags> supported_properties(
      std::size_t index) const noexcept override {
    if (index >= systems_.size()) return std::nullopt;
    return capabilities_.supported_properties;
  }

  void clear_warm_starts() override {
    for (auto& bridge : bridges_) bridge.clear_warm_states();
  }

  void set_warm_start_updates(bool enabled) override { warm_updates_ = enabled; }

 protected:
  std::vector<BatchItemResult> execute_impl(const Coordinates& coordinates,
                                            bool compute_forces) override {
    if (!coordinates.empty() && coordinates.size() != size()) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "GFN1-xTB batch coordinates do not match system count");
    }
    const std::size_t count = size();
    std::vector<BatchItemResult> results(count);
    for (std::size_t i = 0u; i < count; ++i) {
      auto& dst = results[i];
      std::vector<double> positions;
      try {
        auto target =
            geometry::bind_batch_item(systems_[i], coordinates, i, dst, backend_, bucket_ids_[i]);
        positions = geometry::coordinates(target);
      } catch (const std::invalid_argument& error) {
        dst.status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        dst.detail = error.what();
        dst.warm_start_used = false;
        dst.warm_start_fallback = false;
        continue;
      } catch (const std::bad_alloc&) {
        dst.status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        dst.detail = "GFN1-xTB batch item coordinate allocation failed";
        dst.warm_start_used = false;
        dst.warm_start_fallback = false;
        dst.calculation.executed_backend = backend_;
        dst.calculation.convergence.iterations = 0u;
        dst.calculation.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.convergence.converged = false;
        dst.calculation.energy = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.forces.clear();
        continue;
      }

      Gfn1RuntimeRequest request;
      request.atomic_numbers = atomic_numbers_[i];
      request.positions = positions;
      request.charge = systems_[i].charge;
      request.multiplicity = systems_[i].multiplicity;
      request.compute_forces = compute_forces;
      request.maximum_iterations = static_cast<std::int32_t>(maximum_iterations_);
      request.mixer_history = static_cast<std::int32_t>(mixer_history_);
      request.energy_tolerance = energy_tolerance_;
      request.charge_tolerance = charge_tolerance_;
      request.use_warm_start = warm_enabled_;
      request.update_warm_state = warm_enabled_ && warm_updates_;
      request.allow_warm_fallback = true;

      Gfn1RuntimeResult src;
      try {
        src = bridges_[i].execute(request);
      } catch (const std::bad_alloc&) {
        dst.bucket_id = bucket_ids_[i];
        dst.status = GENERATIVEQC_STATUS_OUT_OF_MEMORY;
        dst.detail = "failed to allocate CPU GFN1-xTB workspaces";
        dst.warm_start_used = false;
        dst.warm_start_fallback = false;
        dst.calculation.executed_backend = backend_;
        dst.calculation.convergence.iterations = 0u;
        dst.calculation.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.convergence.converged = false;
        dst.calculation.energy = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.forces.clear();
        continue;
      }
      dst.bucket_id = bucket_ids_[i];
      dst.warm_start_used = src.warm_start_used;
      dst.warm_start_fallback = src.warm_start_fallback;
      dst.calculation.executed_backend = backend_;
      dst.calculation.convergence.iterations = src.iterations;
      dst.calculation.convergence.energy_change = std::numeric_limits<double>::quiet_NaN();
      dst.calculation.convergence.residual_rms = std::numeric_limits<double>::quiet_NaN();
      dst.calculation.convergence.converged = src.converged;

      if (src.status == Gfn1RuntimeStatus::kSuccess && src.converged) {
        dst.status = GENERATIVEQC_STATUS_SUCCESS;
        dst.calculation.energy = src.energy;
        dst.calculation.forces = std::move(src.forces);
      } else {
        dst.status = map_gfn1_runtime_status(src.status);
        dst.detail =
            src.detail.empty() ? gfn1_runtime_status_name(src.status) : std::move(src.detail);
        dst.calculation.energy = std::numeric_limits<double>::quiet_NaN();
        dst.calculation.forces.clear();
      }
    }
    return results;
  }

 private:
  const Capabilities& capabilities_;
  std::vector<core::System> systems_;
  std::vector<std::vector<std::int32_t>> atomic_numbers_;
  std::vector<std::size_t> bucket_ids_;
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  bool warm_enabled_{};
  bool warm_updates_{true};
  unsigned maximum_iterations_{};
  unsigned mixer_history_{};
  double energy_tolerance_{};
  double charge_tolerance_{};
  std::vector<Gfn1RuntimeBridge> bridges_;
};

}  // namespace

generativeqc_status validate_xtb_system(generativeqc_method method, const core::System& system,
                                        std::string& detail) {
  if (method != GENERATIVEQC_METHOD_GFN1_XTB && method != GENERATIVEQC_METHOD_GFN2_XTB) {
    detail = "unsupported semiempirical method identifier";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const char* label = method == GENERATIVEQC_METHOD_GFN1_XTB ? "GFN1-xTB" : "GFN2-xTB";
  if (!system.shells.empty()) {
    detail =
        std::string(label) + " uses its intrinsic minimal basis; Gaussian shells must be omitted";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!system.ecp_terms.empty()) {
    detail = std::string(label) + " does not accept Gaussian ECP descriptors";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (system.periodic.enabled) {
    if (method != GENERATIVEQC_METHOD_GFN2_XTB) {
      detail = "periodic boundary conditions are not admitted for GFN1-xTB";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!(system.periodic.pbc[0] && system.periodic.pbc[1] && system.periodic.pbc[2])) {
      detail = "periodic GFN2-xTB requires full 3-D periodicity";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    core::PeriodicCell validated_cell;
    std::string cell_error;
    if (!core::PeriodicCell::create(system.periodic.lattice, system.periodic.pbc, validated_cell,
                                    cell_error)) {
      detail = cell_error;
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (system.charge != 0) {
      detail =
          "periodic GFN2-xTB currently requires a neutral unit cell (charge == 0); "
          "charged-cell background conventions are not yet admitted";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!system.periodic.is_gamma_only()) {
      detail = "periodic GFN2-xTB currently admits Gamma-only Brillouin-zone sampling";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (system.periodic.is_smeared()) {
      detail =
          "periodic GFN2-xTB uses its intrinsic 300 K Fermi-Dirac smearing and does not yet "
          "admit explicit periodic smearing overrides";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
  }
  for (const core::Atom& atom : system.atoms) {
    if (atom.atomic_number < 1 || atom.atomic_number > 86) {
      detail = std::string(label) + " supports atomic numbers 1 through 86";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
  }
  const std::int64_t spin_excess = static_cast<std::int64_t>(system.multiplicity) - 1;
  std::int64_t electron_count = static_cast<std::int64_t>(system.electron_count);
  {
    // Both GFN1-xTB and GFN2-xTB count valence/reference electrons from their
    // intrinsic element shell occupations (for example, even-Z lanthanides such
    // as Ce/Gd contribute 3 reference electrons rather than all-electron Z).
    // Validate spin parity against the active model's exact electron count so
    // preparation and wavefunction admission agree for all Z=1..86.
    std::vector<std::int32_t> numbers;
    numbers.reserve(system.atoms.size());
    for (const core::Atom& atom : system.atoms) {
      numbers.push_back(atom.atomic_number);
    }
    const bool ok = method == GENERATIVEQC_METHOD_GFN1_XTB
                        ? gfn1_runtime_model_electron_count(numbers, system.charge, electron_count)
                        : gfn2_runtime_model_electron_count(numbers, system.charge, electron_count);
    if (!ok) {
      detail = std::string(label) + " could not determine model electron count";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  if (spin_excess < 0 || electron_count < 0 || spin_excess > electron_count ||
      ((electron_count + spin_excess) & 1) != 0) {
    detail =
        std::string(label) + " charge and multiplicity do not define integral spin occupations";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

std::unique_ptr<PreparedCalculation> prepare_xtb_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System*) {
  validate_xtb_descriptor_options(capabilities.method, descriptor, context);
  if (capabilities.method == GENERATIVEQC_METHOD_GFN1_XTB) {
    return std::make_unique<Gfn1PreparedCalculation>(capabilities, system, descriptor, context);
  }
  return std::make_unique<Gfn2PreparedCalculation>(capabilities, system, descriptor, context);
}

std::unique_ptr<PreparedBatch> prepare_xtb_batch(const Capabilities& capabilities,
                                                 core::ContextState& context,
                                                 std::vector<core::System> systems,
                                                 const generativeqc_method_descriptor& descriptor,
                                                 generativeqc_batch_flags flags,
                                                 const core::System*) {
  validate_xtb_descriptor_options(capabilities.method, descriptor, context);
  const char* label = capabilities.method == GENERATIVEQC_METHOD_GFN1_XTB ? "GFN1-xTB" : "GFN2-xTB";
  if (systems.empty()) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(label) + " prepared batch requires at least one system");
  }
  const generativeqc_batch_flags unsupported_flags =
      flags & ~static_cast<generativeqc_batch_flags>(GENERATIVEQC_BATCH_ENABLE_WARM_STARTS);
  if (unsupported_flags != 0u) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      std::string(label) + " prepared batch supports only warm-start flags");
  }
  if (capabilities.method == GENERATIVEQC_METHOD_GFN1_XTB) {
    return std::make_unique<Gfn1PreparedBatch>(capabilities, context, std::move(systems),
                                               descriptor, flags);
  }
  return std::make_unique<Gfn2PreparedBatch>(capabilities, context, std::move(systems), descriptor,
                                             flags);
}

}  // namespace generativeqc::methods::detail
