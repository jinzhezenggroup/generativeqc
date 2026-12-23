#include "methods/hf_method.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

#include "methods/batch_capabilities.hpp"
#include "methods/scf_common_options.hpp"
#include "runtime/execution_context.hpp"
#include "runtime/precision_facade_policy.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/fleet.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/hf_fock_work.hpp"
#include "scf/initial_guess/overlap.hpp"
#include "scf/mean_field.hpp"
#include "scf/preliminary_guess.hpp"
#include "scf/types.hpp"

namespace generativeqc::methods::detail {
namespace {

double density_fitting_threshold(const generativeqc_method_descriptor& descriptor) {
  return descriptor.density_fitting_relative_threshold == 0.0
             ? 1.0e-10
             : descriptor.density_fitting_relative_threshold;
}

std::size_t density_fitting_memory_budget(const generativeqc_method_descriptor& descriptor) {
  return static_cast<std::size_t>(descriptor.density_fitting_memory_budget_bytes);
}

std::optional<core::System> density_fitting_auxiliary_template(
    const generativeqc_method_descriptor& descriptor, const core::System* native_auxiliary) {
  if (descriptor.density_fitting_auxiliary_basis == nullptr) return std::nullopt;
  if (native_auxiliary == nullptr)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "auxiliary basis must be resolved at the API boundary");
  return *native_auxiliary;
}

scf::ScfOptions scf_options(const generativeqc_method_descriptor& descriptor) {
  scf::ScfOptions options = common_scf_options(descriptor);
  options.density_fitting_mode = checked_density_fitting_mode(descriptor);
  options.density_fitting_relative_threshold = density_fitting_threshold(descriptor);
  options.density_fitting_memory_budget_bytes = density_fitting_memory_budget(descriptor);
  options.precision_mode = checked_precision_mode(descriptor);
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
      (!(options.density_fitting_relative_threshold > 0.0) ||
       !(options.density_fitting_relative_threshold < 1.0) ||
       !std::isfinite(options.density_fitting_relative_threshold))) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "density-fitting threshold must lie strictly between zero and one");
  }
  return options;
}

// Resolve the public selection exactly once. AUTO selects a backend
// within the explicitly requested DF approximation; it never switches exact/DF.
void resolve_hf_options(scf::ScfOptions& options, generativeqc_method method,
                        const runtime::ExecutionContext& execution) {
  const bool fitted = options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
  const bool cpu_df = options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  const scf::FockBackend backend =
      execution.cuda_requested() && !cpu_df ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
  options.resolved_fock_build = scf::resolve_fock_build(
      scf::make_hf_fock_spec(
          method == GENERATIVEQC_METHOD_UHF ? scf::FockSpin::Unrestricted
                                            : scf::FockSpin::Restricted,
          fitted ? scf::FockApproximation::DensityFitted : scf::FockApproximation::Exact),
      backend, options.screening_tolerance, options.density_fitting_relative_threshold);

  if (incremental_direct_jk_benchmark_requested("GENERATIVEQC_INCREMENTAL_DIRECT_JK")) {
    if (backend != scf::FockBackend::Cuda || fitted) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "incremental Direct-J/K benchmark mode requires exact CUDA HF");
    }
    options.incremental_direct_jk = true;
    if (const auto interval = incremental_direct_jk_benchmark_rebuild_interval(
            "GENERATIVEQC_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL")) {
      options.incremental_direct_jk_rebuild_interval = *interval;
    }
  }
}

void validate_density_fitting_auxiliary(const core::System& orbital,
                                        const std::optional<core::System>& auxiliary) {
  if (!auxiliary.has_value()) return;
  if (auxiliary->atoms.size() != orbital.atoms.size()) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "density-fitting auxiliary basis must contain the same atoms");
  }
  for (std::size_t atom = 0; atom < orbital.atoms.size(); ++atom) {
    if (auxiliary->atoms[atom].atomic_number != orbital.atoms[atom].atomic_number ||
        auxiliary->atoms[atom].position != orbital.atoms[atom].position) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "density-fitting auxiliary basis must share the system geometry");
    }
  }
  for (const core::Shell& shell : auxiliary->shells) {
    if (shell.atom_index >= orbital.atoms.size()) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "density-fitting auxiliary shell atom is out of range");
    }
  }
}

std::optional<core::System> normalized_auxiliary_template(const core::System& orbital,
                                                          std::optional<core::System> auxiliary) {
  if (!auxiliary.has_value()) return std::nullopt;
  validate_density_fitting_auxiliary(orbital, auxiliary);
  return auxiliary;
}

Result adapt_result(scf::ScfResult native, generativeqc_backend backend) {
  Result result;
  result.preliminary_guess = native.preliminary_guess;
  result.energy = native.energy;
  result.forces = std::move(native.forces);
  result.external_point_forces = std::move(native.external_point_forces);
  result.mulliken_charges = std::move(native.mulliken_charges);
  result.density = std::move(native.density);
  result.convergence.iterations = native.iterations;
  result.convergence.energy_change = native.energy_change;
  result.convergence.residual_rms = native.density_rms;
  result.convergence.converged = native.converged;
  if (native.converged && native.spin_squared.has_value()) {
    result.spin_squared = native.spin_squared;
  }
  result.executed_backend = backend;
  result.fock_builds = native.fock_builds;
  result.precision = native.precision;
  result.precision_work = std::move(native.precision_work);
  result.incremental_direct_jk = native.incremental_direct_jk;
  return result;
}

std::uint32_t histogram_quantile(const std::vector<std::uint64_t>& histogram,
                                 std::uint64_t numerator, std::uint64_t denominator) {
  const std::uint64_t count = std::accumulate(histogram.begin(), histogram.end(), std::uint64_t{0});
  if (count == 0U) return 0U;
  const std::uint64_t rank = (count * numerator + denominator - 1U) / denominator;
  std::uint64_t cumulative = 0U;
  for (std::size_t value = 0; value < histogram.size(); ++value) {
    cumulative += histogram[value];
    if (cumulative >= rank) return static_cast<std::uint32_t>(value);
  }
  return static_cast<std::uint32_t>(histogram.size() - 1U);
}

DirectPppsQueueProfile adapt_ppps_queue_profile(const scf::CudaPppsQueueProfile& native) {
  DirectPppsQueueProfile profile;
  profile.descriptor_slots = native.descriptor_slots;
  profile.non_empty_descriptors = native.non_empty_descriptors;
  profile.empty_descriptors = native.descriptor_slots - native.non_empty_descriptors;
  profile.tasks = native.tasks;
  profile.primitive_work = native.primitive_work;
  profile.ket_count_min =
      histogram_quantile(native.ket_count_histogram, 1U, native.non_empty_descriptors);
  profile.ket_count_median = histogram_quantile(native.ket_count_histogram, 1U, 2U);
  profile.ket_count_p90 = histogram_quantile(native.ket_count_histogram, 9U, 10U);
  profile.ket_count_p99 = histogram_quantile(native.ket_count_histogram, 99U, 100U);
  profile.ket_count_max = histogram_quantile(
      native.ket_count_histogram, native.non_empty_descriptors, native.non_empty_descriptors);
  for (std::size_t index = 0; index < scf::kPppsProfileBlockThreads.size(); ++index) {
    profile.lane_efficiency[index] =
        native.lane_slots[index] == 0U
            ? 0.0
            : static_cast<double>(native.tasks) / static_cast<double>(native.lane_slots[index]);
    profile.task_tail_imbalance[index] =
        native.task_schedule_ideal[index] == 0.0
            ? 0.0
            : native.task_schedule_makespan[index] / native.task_schedule_ideal[index] - 1.0;
    profile.primitive_tail_imbalance[index] =
        native.primitive_schedule_ideal[index] == 0.0
            ? 0.0
            : native.primitive_schedule_makespan[index] / native.primitive_schedule_ideal[index] -
                  1.0;
  }
  profile.primitive_warp_efficiency = native.primitive_warp_slots == 0U
                                          ? 0.0
                                          : static_cast<double>(native.primitive_work) /
                                                static_cast<double>(native.primitive_warp_slots);
  profile.orientation_tasks = native.orientation_tasks;
  profile.orientation_primitive_work = native.orientation_primitive_work;
  profile.bra_primitive_tasks = native.bra_primitive_tasks;
  profile.bra_primitive_work = native.bra_primitive_work;
  profile.ket_primitive_tasks = native.ket_primitive_tasks;
  profile.ket_primitive_work = native.ket_primitive_work;
  return profile;
}

EigensolverDiagnostic adapt_eigensolver_diagnostic(const scf::CudaEigensolverDiagnostic& native) {
  const scf::XsyevBatchedGraphProbeResult& probe = native.xsyev_probe;
  EigensolverDiagnostic diagnostic;
  diagnostic.bucket_id = static_cast<std::uint32_t>(native.bucket_id);
  diagnostic.ordinary_family = static_cast<std::uint32_t>(native.ordinary_family);
  diagnostic.graph_family = static_cast<std::uint32_t>(native.family);
  diagnostic.selection_source = static_cast<std::uint32_t>(native.selection_source);
  diagnostic.matrix_dimension = native.matrix_dimension;
  diagnostic.physical_system_count = native.physical_system_count;
  diagnostic.solver_batch_count = native.solver_batch_count;
  diagnostic.api_eligible = probe.api.eligible;
  diagnostic.api_reason = static_cast<std::uint32_t>(probe.api.reason);
  diagnostic.matrix_batch_product = probe.api.matrix_batch_product;
  diagnostic.probe_failure_stage = static_cast<std::uint32_t>(probe.failure_stage);
  diagnostic.device_workspace_bytes = probe.device_workspace_bytes;
  diagnostic.host_workspace_bytes = probe.host_workspace_bytes;
  diagnostic.available_device_bytes = probe.available_device_bytes;
  diagnostic.device_id = probe.device_id;
  diagnostic.device_uuid = probe.device_uuid;
  diagnostic.device_name = probe.device_name;
  diagnostic.compute_capability_major = probe.compute_capability_major;
  diagnostic.compute_capability_minor = probe.compute_capability_minor;
  diagnostic.cuda_runtime_version = probe.cuda_runtime_version;
  diagnostic.cuda_driver_version = probe.cuda_driver_version;
  diagnostic.cusolver_version = probe.cusolver_version;
  diagnostic.cuda_error = probe.cuda_error;
  diagnostic.cusolver_error = probe.cusolver_error;
  diagnostic.ordinary_execution_passed = probe.ordinary_execution_passed;
  diagnostic.graph_capture_passed = probe.graph_capture_passed;
  diagnostic.host_graph_replay_passed = probe.host_graph_replay_passed;
  diagnostic.device_tail_replay_passed = probe.device_tail_replay_passed;
  diagnostic.graph_eligible = probe.graph_eligible;
  diagnostic.maximum_eigenvalue_error = probe.maximum_eigenvalue_error;
  diagnostic.maximum_residual = probe.maximum_residual;
  diagnostic.maximum_orthogonality_error = probe.maximum_orthogonality_error;
  return diagnostic;
}

InactiveEigensolverProfileEntry adapt_inactive_eigensolver_profile_entry(
    const scf::CudaInactiveEigensolverProfileEntry& native) {
  InactiveEigensolverProfileEntry entry;
  entry.bucket_id = static_cast<std::uint32_t>(native.bucket_id);
  entry.iteration = native.iteration;
  entry.family = static_cast<std::uint32_t>(native.family);
  entry.physical_system_count = native.physical_system_count;
  entry.solver_batch_count = native.solver_batch_count;
  entry.active_physical_count = native.active_physical_count;
  entry.active_solver_count = native.active_solver_count;
  entry.solver_elapsed_nanoseconds = native.solver_elapsed_nanoseconds;
  entry.inactive_input_nonfinite_count = native.inactive_input_nonfinite_count;
  entry.inactive_submission_nonfinite_count = native.inactive_submission_nonfinite_count;
  entry.inactive_info_nonzero_count = native.inactive_info_nonzero_count;
  entry.inactive_touch_flags = native.inactive_touch_flags;
  entry.provider_invoked = native.provider_invoked;
  return entry;
}

class HfPreparedCalculation final : public PreparedCalculation {
 public:
  HfPreparedCalculation(Capabilities capabilities, runtime::ExecutionContext execution,
                        core::System system, scf::ScfOptions options,
                        std::optional<core::System> auxiliary_template)
      : PreparedCalculation(execution.backend(), execution.device_id()),
        capabilities_(capabilities),
        execution_(std::move(execution)),
        system_(std::move(system)),
        options_(options),
        auxiliary_template_(std::move(auxiliary_template)) {
    scf::initial_guess::resolve_automatic_preliminary_guess(system_, *options_.resolved_fock_build,
                                                            options_);
  }

  [[nodiscard]] std::size_t atom_count() const noexcept override { return system_.atoms.size(); }

  [[nodiscard]] const Capabilities& capabilities() const noexcept override { return capabilities_; }
  [[nodiscard]] runtime::ExecutionResourceSnapshot execution_resources() const noexcept override {
    return execution_.resources();
  }

  Result execute_impl(bool compute_forces) override {
    // Keep the prepared scientific controls immutable. Output selection is an
    // execution property and must not leak into a later replay of this plan.
    scf::ScfOptions execution_options = options_;
    execution_options.compute_forces = compute_forces;
    const scf::ResolvedFockBuild& strategy = *execution_options.resolved_fock_build;
    const bool use_cuda = strategy.backend == scf::FockBackend::Cuda;
    // PreparedCalculation's external-serialization contract covers both
    // cache replacement and the entire solve on its non-reentrant workspace.
    auto native = scf::run_fock_strategy_cached(
        fock_cache_, system_, auxiliary_template_ ? &*auxiliary_template_ : nullptr,
        execution_options, execution_.device_id(), nullptr, &overlap_cache_);
    return adapt_result(std::move(native),
                        use_cuda ? GENERATIVEQC_BACKEND_CUDA : GENERATIVEQC_BACKEND_CPU_REFERENCE);
  }

  void reset_execution_impl() override { fock_cache_.reset(); }

 private:
  Capabilities capabilities_;
  runtime::ExecutionContext execution_;
  core::System system_;
  scf::ScfOptions options_;
  std::optional<core::System> auxiliary_template_;
  std::unique_ptr<scf::PreparedFockPlan> fock_cache_;
  // The calculation fixes basis/device. Keep X through output-driven source
  // replacements and fused/independent dispatch transitions.
  scf::initial_guess::OverlapOrthogonalizer overlap_cache_;
};

class HfPreparedBatch final : public PreparedBatch,
                              public BatchWarmStarts,
                              public BatchHfProjection,
                              public BatchDirectQueueProfiles,
                              public BatchEigensolverProfiles,
                              public BatchDfMetricDiagnostics {
 public:
  HfPreparedBatch(Capabilities capabilities, const runtime::ExecutionContext& execution,
                  std::vector<core::System> systems, scf::ScfOptions options,
                  generativeqc_batch_flags flags, std::optional<core::System> auxiliary_template)
      : HfPreparedBatch(capabilities, execution.backend(), execution.device_id(),
                        std::move(systems), std::move(options), flags,
                        std::move(auxiliary_template)) {}

  HfPreparedBatch(Capabilities capabilities, generativeqc_backend backend, int device_id,
                  std::vector<core::System> systems, scf::ScfOptions options,
                  generativeqc_batch_flags flags, std::optional<core::System> auxiliary_template)
      : PreparedBatch(backend, device_id),
        capabilities_(capabilities),
        backend_(backend),
        device_id_(device_id),
        systems_(systems),
        options_(options),
        flags_(flags),
        auxiliary_template_(auxiliary_template),
        plan_(std::move(systems), capabilities.method, options,
              (flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0,
              options.resolved_fock_build->schedule == scf::FockSchedule::CudaFused,
              (flags & GENERATIVEQC_BATCH_ENABLE_SHELL_CLASS_PROFILING) != 0,
              (flags & GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING) != 0, device_id,
              std::move(auxiliary_template),
              options.resolved_fock_build->schedule == scf::FockSchedule::CudaDfResident),
        counted_cuda_df_(options.resolved_fock_build->schedule ==
                         scf::FockSchedule::CudaDfResident) {}

  [[nodiscard]] std::size_t size() const noexcept override { return plan_.size(); }

  [[nodiscard]] std::size_t replay_input_bytes() const noexcept {
    if (options_.hooks || options_.reference_provider_initialization ||
        options_.reference_provider_initialization_intent ||
        options_.reference_provider_initialization_owner || !options_.resolved_fock_build)
      return 0;
    try {
      using runtime::size_add;
      using runtime::size_mul;
      const auto system_bytes = [](const core::System& system) {
        auto bytes = runtime::vector_capacities(system.atoms, system.shells, system.ecp_terms);
        for (const auto& shell : system.shells)
          bytes = size_add(bytes, size_mul(shell.primitives.capacity(), sizeof(core::Primitive)));
        return bytes;
      };
      auto bytes = size_add(sizeof(HfPreparedBatch), runtime::vector_capacities(systems_));
      for (const auto& system : systems_) bytes = size_add(bytes, system_bytes(system));
      if (auxiliary_template_) bytes = size_add(bytes, system_bytes(*auxiliary_template_));
      return bytes;
    } catch (const std::overflow_error&) {
      return 0;
    }
  }

  [[nodiscard]] KsBatchReplay stage_replay() const {
    struct RecipeInputs {
      Capabilities capabilities;
      generativeqc_backend backend;
      int device_id;
      std::vector<core::System> systems;
      scf::ScfOptions options;
      generativeqc_batch_flags flags;
      std::optional<core::System> auxiliary;
    };
    auto inputs = std::make_shared<const RecipeInputs>(RecipeInputs{
        capabilities_, backend_, device_id_, systems_, options_, flags_, auxiliary_template_});

    KsBatchReplay replay;
    replay.prepare = [inputs] {
      return std::make_unique<HfPreparedBatch>(inputs->capabilities, inputs->backend,
                                               inputs->device_id, inputs->systems, inputs->options,
                                               inputs->flags, inputs->auxiliary);
    };
    const bool valid_precision = !options_.precision_mode ||
                                 *options_.precision_mode == GENERATIVEQC_PRECISION_FP64 ||
                                 *options_.precision_mode == GENERATIVEQC_PRECISION_AUTO;
    if ((backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE || backend_ == GENERATIVEQC_BACKEND_CUDA) &&
        valid_precision && options_.resolved_fock_build) {
      replay.prepare_auditor = [inputs](std::size_t index, std::uint32_t role,
                                        std::span<const double> coordinates,
                                        KsAuditControls& output) {
        if (index >= inputs->systems.size() || role > 1)
          throw std::invalid_argument("invalid native HF audit recipe request");
        auto system = inputs->systems[index];
        if (coordinates.size() != runtime::size_mul(system.atoms.size(), 3) ||
            std::any_of(coordinates.begin(), coordinates.end(),
                        [](double value) { return !std::isfinite(value); }))
          throw std::invalid_argument("native HF audit coordinates are malformed");
        for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
          std::copy_n(coordinates.data() + 3 * atom, 3, system.atoms[atom].position.begin());

        std::optional<core::System> auxiliary = inputs->auxiliary;
        if (auxiliary && auxiliary->atoms.size() == system.atoms.size()) {
          for (std::size_t atom = 0; atom < auxiliary->atoms.size(); ++atom)
            std::copy_n(coordinates.data() + 3 * atom, 3, auxiliary->atoms[atom].position.begin());
        }

        auto options = inputs->options;
        const std::array requested{options.energy_tolerance, options.density_tolerance,
                                   options.screening_tolerance};
        std::array<double, 3> controls{};
        if (!runtime::precision_facade_controls(role + 1, 7, {}, requested, controls))
          throw std::invalid_argument("native HF audit source controls are invalid");
        options.energy_tolerance = controls[0];
        options.density_tolerance = controls[1];
        options.screening_tolerance = controls[2];
        options.precision_mode = GENERATIVEQC_PRECISION_FP64;
        options.application_precision_budget = {};
        options.incremental_direct_jk = false;
        options.incremental_direct_jk_auto = false;
        if (options.resolved_fock_build) {
          options.resolved_fock_build->precision = scf::FockPrecision::Float64;
          options.resolved_fock_build->screening_tolerance = options.screening_tolerance;
        }
        output = {role, options.energy_tolerance, options.density_tolerance,
                  options.screening_tolerance};
        return std::make_unique<HfPreparedBatch>(
            inputs->capabilities, inputs->backend, inputs->device_id,
            std::vector<core::System>{std::move(system)}, std::move(options), inputs->flags,
            std::move(auxiliary));
      };
    }
    return replay;
  }

  std::vector<BatchItemResult> execute_impl(const Coordinates& coordinates,
                                            bool compute_forces = true) override {
    std::vector<scf::FleetItemResult> native = plan_.execute(coordinates, compute_forces);
    std::vector<BatchItemResult> results;
    results.reserve(native.size());
    for (scf::FleetItemResult& item : native) {
      BatchItemResult result;
      result.status = item.status;
      if (item.executed_backend == GENERATIVEQC_BACKEND_CUDA) {
        result.target_fock_work.emplace();
        result.target_fock_work->begin_attempt();
        result.target_fock_work->finish_attempt(
            item.status == GENERATIVEQC_STATUS_SUCCESS
                ? scf::completed_hf_fock_work(item.scf, item.warm_start_fallback, counted_cuda_df_)
                : std::nullopt);
      }
      result.calculation = adapt_result(std::move(item.scf), item.executed_backend);
      result.bucket_id = item.bucket_id;
      result.warm_start_used = item.warm_start_used;
      result.warm_start_fallback = item.warm_start_fallback;
      results.push_back(std::move(result));
    }
    return results;
  }

  void invalidate_result() override { plan_.invalidate_projection_source(); }
  scf::FleetPlan& projection_fleet() override { return plan_; }
  const scf::FleetPlan& projection_fleet() const override { return plan_; }
  void clear_warm_starts() override { plan_.clear_warm_starts(); }
  std::size_t warm_density_size(std::size_t index) const override {
    return plan_.warm_density_size(index);
  }
  const std::optional<scf::HfWarmState>& warm_state(std::size_t index) const override {
    return plan_.warm_state(index);
  }
  void restore_warm_states(std::vector<std::optional<scf::HfWarmState>> states) override {
    plan_.restore_warm_states(std::move(states));
  }

  void set_warm_start_updates(bool enabled) override { plan_.set_warm_start_updates(enabled); }

  [[nodiscard]] std::optional<std::vector<DirectShellClassProfileEntry>>
  last_direct_shell_class_profile() const override {
    const auto& native = plan_.last_shell_class_profile();
    if (!native.has_value()) return std::nullopt;
    std::vector<DirectShellClassProfileEntry> profile;
    profile.reserve(native->size());
    for (const scf::CudaRhfShellClassProfileEntry& entry : *native) {
      profile.push_back(
          {entry.shell_quartets, entry.tiles, entry.ao_quartets, entry.primitive_quartets});
    }
    return profile;
  }

  [[nodiscard]] std::optional<DirectPppsQueueProfile> last_direct_ppps_queue_profile()
      const override {
    const auto& native = plan_.last_ppps_queue_profile();
    if (!native.has_value()) return std::nullopt;
    return adapt_ppps_queue_profile(*native);
  }

  [[nodiscard]] std::vector<EigensolverDiagnostic> last_eigensolver_diagnostics() const override {
    const auto& native = plan_.last_eigensolver_diagnostics();
    std::vector<EigensolverDiagnostic> diagnostics;
    diagnostics.reserve(native.size());
    std::transform(native.begin(), native.end(), std::back_inserter(diagnostics),
                   adapt_eigensolver_diagnostic);
    return diagnostics;
  }

  [[nodiscard]] std::vector<scf::CudaDensityFittingMetricDiagnostic>
  last_density_fitting_metric_diagnostics() const override {
    return plan_.last_density_fitting_metric_diagnostics();
  }

  [[nodiscard]] std::vector<InactiveEigensolverProfileEntry> last_inactive_eigensolver_profile()
      const override {
    const auto& native = plan_.last_inactive_eigensolver_profile();
    std::vector<InactiveEigensolverProfileEntry> profile;
    profile.reserve(native.size());
    std::transform(native.begin(), native.end(), std::back_inserter(profile),
                   adapt_inactive_eigensolver_profile_entry);
    return profile;
  }

 private:
  Capabilities capabilities_{};
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  int device_id_{-1};
  std::vector<core::System> systems_;
  scf::ScfOptions options_;
  generativeqc_batch_flags flags_{};
  std::optional<core::System> auxiliary_template_;
  scf::FleetPlan plan_;
  bool counted_cuda_df_{};
};

}  // namespace

generativeqc_status validate_hf_system(generativeqc_method method, const core::System& system,
                                       std::string& detail) {
  if (system.shells.empty()) {
    detail = "Hartree-Fock requires an explicit Gaussian orbital basis";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (method == GENERATIVEQC_METHOD_RHF) {
    if (system.electron_count % 2 == 0 && system.multiplicity == 1) {
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    detail = "RHF requires an even electron count and spin multiplicity 1";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  if (spin_excess >= 0 && spin_excess <= system.electron_count &&
      ((system.electron_count + spin_excess) & 1) == 0) {
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  detail = "UHF requires electron count and multiplicity to define integral spin occupations";
  return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
}

std::unique_ptr<PreparedCalculation> prepare_hf_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis) {
  runtime::ExecutionContext execution(context);
  scf::ScfOptions options = scf_options(descriptor);
  const auto auxiliary = density_fitting_auxiliary_template(descriptor, auxiliary_basis);
  if (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
      !execution.cuda_requested()) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "CUDA density-fitting mode requires a CUDA execution context");
  }
  if (execution.cuda_requested() && system.external_electrostatics.active()) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA Hartree-Fock external electrostatic embedding is not yet implemented; "
                      "use CPU backend for HF or CUDA Kohn-Sham DFT");
  }
  resolve_hf_options(options, capabilities.method, execution);
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
    if (!system.ecp_terms.empty())
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "ECP density-fitting execution is not yet validated");
    validate_density_fitting_auxiliary(system, auxiliary);
  }
  return std::make_unique<HfPreparedCalculation>(capabilities, std::move(execution), system,
                                                 options,
                                                 normalized_auxiliary_template(system, auxiliary));
}

std::unique_ptr<PreparedBatch> prepare_hf_batch(const Capabilities& capabilities,
                                                core::ContextState& context,
                                                std::vector<core::System> systems,
                                                const generativeqc_method_descriptor& descriptor,
                                                generativeqc_batch_flags flags,
                                                const core::System* auxiliary_basis) {
  constexpr generativeqc_batch_flags supported_flags =
      GENERATIVEQC_BATCH_ENABLE_WARM_STARTS | GENERATIVEQC_BATCH_ENABLE_SHELL_CLASS_PROFILING |
      GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING;
  if ((flags & ~supported_flags) != 0) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unsupported Hartree-Fock batch flag");
  }
  runtime::ExecutionContext execution(context);
  scf::ScfOptions options = scf_options(descriptor);
  const auto auxiliary = density_fitting_auxiliary_template(descriptor, auxiliary_basis);
  if (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
      !execution.cuda_requested()) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "CUDA density-fitting mode requires a CUDA execution context");
  }
  if (execution.cuda_requested()) {
    for (const auto& system : systems) {
      if (system.external_electrostatics.active()) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "CUDA Hartree-Fock external electrostatic embedding is not yet implemented; "
            "use CPU backend for HF or CUDA Kohn-Sham DFT");
      }
    }
  }
  resolve_hf_options(options, capabilities.method, execution);
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE)
    for (const auto& system : systems)
      if (!system.ecp_terms.empty())
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "ECP density-fitting execution is not yet validated");
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && auxiliary.has_value()) {
    if (auxiliary->atoms.size() != systems.front().atoms.size()) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "density-fitting auxiliary basis must match every batch topology");
    }
    for (const core::System& system : systems) {
      if (auxiliary->atoms.size() != system.atoms.size()) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "density-fitting auxiliary basis must match every batch atom count");
      }
      for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
        if (auxiliary->atoms[atom].atomic_number != system.atoms[atom].atomic_number) {
          throw MethodError(
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
              "density-fitting auxiliary basis atomic topology differs from a batch system");
        }
      }
    }
    for (const core::Shell& shell : auxiliary->shells) {
      if (shell.atom_index >= systems.front().atoms.size()) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "density-fitting auxiliary shell atom is out of range");
      }
    }
  }
  return std::make_unique<HfPreparedBatch>(capabilities, execution, std::move(systems), options,
                                           flags, auxiliary);
}

std::size_t hf_batch_replay_bytes(const PreparedBatch& batch) noexcept {
  const auto* hf = dynamic_cast<const HfPreparedBatch*>(&batch);
  return hf ? hf->replay_input_bytes() : 0;
}

KsBatchReplay stage_hf_batch_replay(const PreparedBatch& batch) {
  const auto* hf = dynamic_cast<const HfPreparedBatch*>(&batch);
  return hf ? hf->stage_replay() : KsBatchReplay{};
}

}  // namespace generativeqc::methods::detail
