#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "api/cuda_response.hpp"
#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/ks_snapshot.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "dft/xc_point_response.hpp"
#include "hf/reference.hpp"
#include "integrals/ecp.hpp"
#include "integrals/ecp_cuda.hpp"
#include "integrals/ecp_gaussian.hpp"
#include "integrals/s_integrals.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#include "methods/dft_method.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/mp2_energy.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/raw_source.hpp"
#include "posthf/ump2_energy.hpp"
#include "response/resident_krylov.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/stationary_integral_gradient.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/cuda_xc.hpp"
#include "dft/grid_task_view.cuh"
#include "runtime/cuda_resources.cuh"

extern "C" generativeqc_status generativeqc_internal_nonlocal_cuda_force_seed_device_v1(
    generativeqc_nonlocal_cuda_force* owner, generativeqc_context* expected_context, int device,
    const double* density, const double* gradient, std::size_t point_count, void* source_stream,
    const generativeqc::dft::GridTaskView* view);
#endif

struct generativeqc_ks_snapshot {
  std::size_t index{};
  std::size_t atoms{};
  generativeqc::dft::CudaKsFinalStateToken token;
  std::vector<double> values;
  std::vector<double> nonlocal_grid_values;
  generativeqc::dft::CudaMolecularGridView nonlocal_resident_grid;
  // Snapshot creation already paid the strict final-state export/validation.
  // Retain only D/W needed by the later stationary integral bridge instead of
  // triggering a second complete final-state device export.
  std::vector<generativeqc::scf::reference::Matrix> stationary_density;
  std::vector<generativeqc::scf::reference::Matrix> stationary_weighted_density;
  double energy{};
  double stationarity_tolerance{1e-8};
  bool all_electron{};
};

struct generativeqc_ks_xc_response {
#if GENERATIVEQC_HAS_CUDA
  std::size_t index{}, count{}, device_bytes{};
  int device{};
  std::uint64_t generation{}, input_bytes{}, extra_synchronizations{1};
  std::uint64_t export_bytes{}, export_reads{}, export_synchronizations{};
  generativeqc::dft::CudaKsFinalStateToken token;
  // Reverse destruction drains the plan before freeing its borrowed arena;
  // every buffer is also tied to the still-live stream on exceptional exit.
  generativeqc::runtime::OwnedCudaStream stream;
  generativeqc::runtime::OwnedCudaBuffer<std::byte> arena;
  generativeqc::runtime::OwnedCudaBuffer<double> direction;
  // The batch/token, not this response consumer, owns the converged D. Every
  // response action rechecks that token before touching this borrowed pointer.
  const double* density{};
  std::unique_ptr<generativeqc::dft::CudaXcPlan> plan;
#endif
};

namespace {
generativeqc_status check_current(const generativeqc_batch& batch, std::size_t index,
                                  const generativeqc::dft::CudaKsFinalStateToken& token) {
  generativeqc::dft::CudaKsFinalStateToken current;
  std::string detail;
  const auto status =
      generativeqc::methods::detail::dft_final_state_token(*batch.plan, index, current, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  return current == token ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_INVALID_ARGUMENT;
}
generativeqc_status check_current(const generativeqc_batch& batch,
                                  const generativeqc_ks_snapshot& snapshot) {
  return check_current(batch, snapshot.index, snapshot.token);
}

struct CpuDirectRangeOwner {
  const generativeqc::dft::AoBasis* basis{};
  double short_coefficient{}, long_coefficient{}, omega{};
};

/** Bind both physical operators to the converged native model. The SCF
 * correction coefficient is long-minus-short, not the standalone LR weight. */
generativeqc_status borrow_cpu_direct_range_owner(generativeqc_batch& batch,
                                                  const generativeqc_ks_snapshot& snapshot,
                                                  CpuDirectRangeOwner& owner) {
  using namespace generativeqc;
  const auto& model = snapshot.token.identity.model;
  if (!model.range_correction || !scf::cpu_stationary_direct_range_available())
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  auto& detail = batch.context->last_detail;
  methods::detail::KsHostDerivativeSources sources;
  const auto status = methods::detail::borrow_dft_host_derivative_sources(
      *batch.plan, snapshot.index, snapshot.token, sources, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (!sources.fock || !sources.system || !sources.basis ||
      sources.system->atoms.size() != snapshot.atoms ||
      !sources.fock->matches_system(*sources.system))
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  const auto& primary = sources.fock->strategy();
  const auto& main = primary.spec;
  const auto& correction = *model.range_correction;
  const auto& term = correction.spec.exchange;
  const auto exact_full = [](const scf::FockTermSpec& candidate) {
    return candidate.approximation == scf::FockApproximation::Exact &&
           candidate.op == scf::FockOperator::FullRange && candidate.omega == 0.0;
  };
  const double short_coefficient = main.exchange.present ? main.exchange.coefficient : 0.0;
  const double long_coefficient = short_coefficient + term.coefficient;
  if (primary.backend != scf::FockBackend::Cpu || correction.backend != scf::FockBackend::Cpu ||
      !main.coulomb.present || !exact_full(main.coulomb) || main.coulomb.coefficient != 1.0 ||
      (main.exchange.present && !exact_full(main.exchange)) || correction.spec.coulomb.present ||
      main.derivative_order != 0 || correction.spec.derivative_order != 0 ||
      main.spin != correction.spec.spin ||
      (main.spin != scf::FockSpin::Restricted && main.spin != scf::FockSpin::Unrestricted) ||
      model.spins != (main.spin == scf::FockSpin::Restricted ? 1U : 2U) || !term.present ||
      term.op != scf::FockOperator::LongRange ||
      term.approximation != scf::FockApproximation::Exact || !std::isfinite(term.omega) ||
      term.omega <= 0.0 || !std::isfinite(short_coefficient) || !std::isfinite(long_coefficient) ||
      !scf::cpu_stationary_direct_force_work_admitted(*sources.system, true, 0, 1))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (snapshot.stationary_density.size() != model.spins)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  owner = {sources.basis, short_coefficient, long_coefficient, term.omega};
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc::scf::CpuStationaryForceExchange cpu_direct_integral_exchange(
    const generativeqc_ks_snapshot& snapshot) {
  using Exchange = generativeqc::scf::CpuStationaryForceExchange;
  // The SCF primary full-range K is part of the SR/LR decomposition, not
  // another physical source to add on top of the separate SR/LR gradients.
  return snapshot.token.identity.model.range_correction ? Exchange::SeparateRangeSources
                                                        : Exchange::PreparedFullRange;
}

generativeqc_status borrow_cpu_direct_integral_owner(
    generativeqc_batch& batch, const generativeqc_ks_snapshot& snapshot,
    generativeqc::methods::detail::KsHostDerivativeSources& sources, std::string& detail) {
  using namespace generativeqc;
  if (snapshot.token.identity.determinant.model.backend != scf::FockBackend::Cpu)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  auto status = methods::detail::borrow_dft_host_derivative_sources(
      *batch.plan, snapshot.index, snapshot.token, sources, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (!sources.system || !sources.fock || !sources.fock->matches_system(*sources.system) ||
      sources.system->atoms.size() != snapshot.atoms)
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  const auto& strategy = sources.fock->strategy();
  const auto exact_full_range = [](const scf::FockTermSpec& term) {
    return !term.present || (term.approximation == scf::FockApproximation::Exact &&
                             term.op == scf::FockOperator::FullRange && term.omega == 0.0);
  };
  const auto spins = snapshot.token.identity.model.spins;
  const bool hybrid =
      strategy.spec.exchange.present &&
      cpu_direct_integral_exchange(snapshot) == scf::CpuStationaryForceExchange::PreparedFullRange;
  if (strategy.backend != scf::FockBackend::Cpu || strategy.spec.derivative_order != 0 ||
      !strategy.spec.coulomb.present || strategy.spec.coulomb.coefficient != 1.0 ||
      !exact_full_range(strategy.spec.coulomb) || !exact_full_range(strategy.spec.exchange) ||
      (strategy.spec.exchange.present && (!std::isfinite(strategy.spec.exchange.coefficient) ||
                                          strategy.spec.exchange.coefficient >= 0.0)) ||
      (spins != 1 && spins != 2) ||
      spins != (strategy.spec.spin == scf::FockSpin::Restricted ? 1U : 2U) ||
      !integrals::has_packaged_cpu_eri_shell_derivatives() ||
      !scf::cpu_stationary_direct_force_work_admitted(*sources.system, hybrid, 0, 1))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (snapshot.stationary_density.size() != spins ||
      snapshot.stationary_weighted_density.size() != spins)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto matrix =
      runtime::size_mul(sources.fock->one_electron().nbf, sources.fock->one_electron().nbf);
  const auto finite_matrix = [matrix](const auto& values) {
    return values.size() == matrix &&
           std::ranges::all_of(values, [](double value) { return std::isfinite(value); });
  };
  for (unsigned spin = 0; spin < spins; ++spin)
    if (!finite_matrix(snapshot.stationary_density[spin]) ||
        !finite_matrix(snapshot.stationary_weighted_density[spin]))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return GENERATIVEQC_STATUS_SUCCESS;
}

#if GENERATIVEQC_HAS_CUDA
void check_cpks_cuda(cudaError_t status) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_CUDA_ERROR,
                                             cudaGetErrorString(status));
}

/** Adapt the shared orbital/vector engine, not a second CPKS algebra. Its
 * density callback holds the current KS lease and supplies the native XC map. */
class CudaKsKrylov final : public generativeqc::response::ResidentKrylovBackend {
 public:
  explicit CudaKsKrylov(generativeqc_rhf_response_resident* owner) : owner_(owner) {
    const auto info = diagnostic();
    dimension_ = info.dimension;
    slots_ = info.vector_slots;
    bytes_ = info.owned_device_bytes;
  }
  std::size_t dimension() const noexcept override { return dimension_; }
  std::size_t vector_slots() const noexcept override { return slots_; }
  std::size_t owned_resident_bytes() const noexcept override { return bytes_; }
  void upload(std::size_t slot, std::span<const double> values) override {
    check(generativeqc_rhf_response_resident_upload(owner_, slot, values.data(), values.size()));
  }
  void download(std::size_t slot, std::span<double> values) override {
    check(generativeqc_rhf_response_resident_download(owner_, slot, values.data(), values.size()));
  }
  void zero(std::size_t slot) override {
    check(generativeqc_rhf_response_resident_zero(owner_, slot));
  }
  void copy(std::size_t destination, std::size_t source) override {
    check(generativeqc_rhf_response_resident_copy(owner_, destination, source));
  }
  void scale(std::size_t slot, double alpha) override {
    check(generativeqc_rhf_response_resident_scale(owner_, slot, alpha));
  }
  void axpy(std::size_t destination, double alpha, std::size_t source) override {
    check(generativeqc_rhf_response_resident_axpy(owner_, destination, alpha, source));
  }
  double dot(std::size_t left, std::size_t right) override {
    double result = 0;
    check(generativeqc_rhf_response_resident_dot(owner_, left, right, &result));
    return result;
  }
  double norm(std::size_t slot) override {
    double result = 0;
    check(generativeqc_rhf_response_resident_norm(owner_, slot, &result));
    return result;
  }
  void apply(std::size_t destination, std::size_t source) override {
    check(generativeqc_rhf_response_resident_apply(owner_, destination, source));
  }
  generativeqc_rhf_response_resident_diagnostic diagnostic() const {
    generativeqc_rhf_response_resident_diagnostic result{};
    result.struct_size = sizeof(result);
    result.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_rhf_response_resident_get_diagnostic(owner_, &result));
    return result;
  }

 private:
  void check(generativeqc_status status) const {
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw generativeqc::methods::MethodError(
          status, generativeqc_rhf_response_resident_last_error(owner_));
  }
  generativeqc_rhf_response_resident* owner_;
  std::size_t dimension_{}, slots_{}, bytes_{};
};
#endif
}  // namespace

extern "C" {

/** Explicit diagnostic read; no CUDA launch, source emission, or file lookup.
 * Descriptors have static lifetime. Caller-owned arrays publish transactionally
 * only after the prepared owner authenticates its current converged token. */
generativeqc_status generativeqc_ks_batch_automatic_artifact_v1(
    const generativeqc_batch* batch, std::uint32_t index, const char** identities,
    std::size_t identity_count, const void** owners, std::size_t owner_count, std::uint64_t* work,
    std::size_t work_count) {
  if (!batch || index >= batch->plan->size() || !identities || identity_count != 7 || !owners ||
      owner_count != 2 || !work || work_count != 40)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    generativeqc::methods::detail::KsAutomaticArtifactDiagnostic diagnostic;
    const auto status = generativeqc::methods::detail::dft_automatic_artifact_diagnostic(
        *batch->plan, index, diagnostic, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy_n(diagnostic.identities.begin(), identity_count, identities);
    std::copy_n(diagnostic.artifact_owners.begin(), owner_count, owners);
    std::copy_n(diagnostic.work.begin(), work_count, work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Add shared-consumer and executable point identities without changing v1's
 * extents. Callback addresses authenticate the modules actually executing the
 * staged pipeline, independently of registration descriptor storage. */
generativeqc_status generativeqc_ks_batch_automatic_artifact_v2(
    const generativeqc_batch* batch, std::uint32_t index, const char** identities,
    std::size_t identity_count, const void** owners, std::size_t owner_count, std::uint64_t* work,
    std::size_t work_count) {
  if (!batch || index >= batch->plan->size() || !identities || identity_count != 11 || !owners ||
      owner_count != 4 || !work || work_count != 43)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    generativeqc::methods::detail::KsAutomaticArtifactDiagnostic diagnostic;
    const auto status = generativeqc::methods::detail::dft_automatic_artifact_diagnostic(
        *batch->plan, index, diagnostic, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(diagnostic.identities.begin(), diagnostic.identities.end(), identities);
    std::copy(diagnostic.artifact_owners.begin(), diagnostic.artifact_owners.end(), owners);
    std::copy(diagnostic.work.begin(), diagnostic.work.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Authenticate the same additional capacity against the prepared item. This
 * query needs no SCF/final token and publishes only after complete admission. */
generativeqc_status generativeqc_ks_batch_stationary_cuda_capacity_v1(
    const generativeqc_batch* batch, std::uint32_t index, std::uint64_t* values,
    std::size_t count) {
  if (!batch || !values || count != 9 || index >= batch->plan->size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    generativeqc::dft::CudaStationaryCapacity capacity;
    std::string detail;
    const auto status = generativeqc::methods::detail::dft_cuda_stationary_capacity(
        *batch->plan, index, capacity, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto snapshot = generativeqc::dft::cuda_stationary_capacity_values(capacity);
    std::copy(snapshot.begin(), snapshot.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Apply an admitted per-item bound before force consumers are constructed.
 * The native item retains it across geometry replacement and failed replays. */
generativeqc_status generativeqc_ks_batch_stationary_cuda_limit_v1(
    generativeqc_batch* batch, std::uint32_t index, std::uint64_t maximum_device_bytes) {
  if (!batch || index >= batch->plan->size() ||
      maximum_device_bytes > std::numeric_limits<std::size_t>::max())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    return generativeqc::methods::detail::dft_cuda_stationary_limit(
        *batch->plan, index, maximum_device_bytes, batch->context->last_detail);
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Expose only stationary *integral sources* to a native single calculation.
 * The verified current-state token and D/W are sourced from the same prepared
 * SCF owner as the energy. No Python orchestrator, approximation switch, or
 * partial user-buffer publication is permitted.
 *
 * Output blocks are +dE/dR for H', overlap/Pulay, J' and K'. Not a force:
 * molecular XC, moving-grid/Becke and nuclear repulsion are absent. */
generativeqc_status generativeqc_ks_calculation_integral_sources_v1(
    generativeqc_calculation* calculation, double* values, std::size_t count,
    std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count) {
  if (!calculation || !values || !work || work_count != 9 || !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const std::size_t atoms = calculation->plan->atom_count();
    if (!atoms || atoms > std::numeric_limits<std::size_t>::max() / 12 || count != 12 * atoms)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

    generativeqc::dft::CudaKsFinalStateToken token;
    std::string detail;
    auto status =
        generativeqc::methods::detail::dft_final_state_token(*calculation->plan, token, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      if (!detail.empty()) calculation->context->last_detail = detail;
      return status;
    }

    generativeqc::dft::VerifiedKsFinalState frame;
    status = generativeqc::methods::detail::read_dft_final_state(*calculation->plan, token, true,
                                                                 frame, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      if (!detail.empty()) calculation->context->last_detail = detail;
      return status;
    }

    std::vector<double> candidate;
    std::array<std::uint64_t, 9> usage{};
    status = generativeqc::methods::detail::dft_prepared_integral_gradient_cached(
        *calculation->plan, token, frame.density, frame.weighted_density, candidate, maximum_bytes,
        usage, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      if (!detail.empty()) calculation->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count ||
        !std::all_of(candidate.begin(), candidate.end(),
                     [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;

    // Publication is transactional. Never leak partial H'/J'/K' on stale
    // tokens, provider failures or a geometry/SCF owner replacement.
    generativeqc::dft::CudaKsFinalStateToken current;
    status =
        generativeqc::methods::detail::dft_final_state_token(*calculation->plan, current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS || current != token) {
      calculation->context->last_detail =
          detail.empty() ? "native stationary integral source token is stale" : detail;
      return status == GENERATIVEQC_STATUS_SUCCESS ? GENERATIVEQC_STATUS_INVALID_ARGUMENT : status;
    }
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_create_v1(generativeqc_batch* batch, std::size_t index,
                                                       generativeqc_ks_snapshot** output,
                                                       std::uint64_t* metadata,
                                                       std::size_t metadata_count) {
  if (output) *output = nullptr;
  if (!batch || !output || !metadata || metadata_count != 16)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (batch->cuda_ks_host_budgeted) {
    batch->context->last_detail =
        "derivative snapshots are outside the admitted CUDA KS host budget";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  try {
    auto result = std::make_unique<generativeqc_ks_snapshot>();
    result->index = index;
    std::string detail;
    auto status = generativeqc::methods::detail::dft_final_state_token(*batch->plan, index,
                                                                       result->token, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    generativeqc::methods::detail::KsDerivativeSnapshot source;
    status = generativeqc::methods::detail::read_dft_derivative_state(
        *batch->plan, index, result->token, source, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    const auto& state = source.state;
    result->atoms = source.system.atoms.size();
    result->all_electron = source.system.ecp_terms.empty() &&
                           std::all_of(source.system.atoms.begin(), source.system.atoms.end(),
                                       [](const auto& atom) { return atom.ecp_core == 0; });
    result->energy = state.components.total();
    result->stationarity_tolerance = state.stationarity_tolerance.value_or(1e-8);
    const auto& identity = state.identity;
    const auto n = state.orbitals.at(0).values.size();
    auto& values = result->values;
    const auto append = [&](const auto& array) {
      values.insert(values.end(), array.begin(), array.end());
    };
    // Fixed private wire layout: residual/charge, atoms, D/F/C/epsilon/f/W,
    // then the actual metric, packed AO basis and explicit quadrature.
    values = {state.diagnostic.physical_residual, static_cast<double>(source.system.charge)};
    for (const auto& atom : source.system.atoms) {
      values.push_back(atom.atomic_number);
      append(atom.position);
    }
    for (const auto& matrix : state.density) append(matrix);
    for (const auto& matrix : state.fock) append(matrix);
    for (const auto& frame : state.orbitals) append(frame.vectors);
    for (const auto& frame : state.orbitals) append(frame.values);
    for (const auto occupied : identity.determinant.occupied)
      for (std::size_t orbital = 0; orbital < n; ++orbital)
        values.push_back(orbital < occupied ? (identity.model.spins == 1 ? 2.0 : 1.0) : 0.0);
    for (const auto& matrix : state.weighted_density) append(matrix);
    append(source.overlap);
    append(source.packed_basis);
    append(source.points);
    append(source.weights);
    append(source.grid_owners);
    if (identity.model.nonlocal_grid) {
      const auto& nonlocal_grid = *identity.model.nonlocal_grid;
      auto& quadrature = result->nonlocal_grid_values;
      quadrature = {static_cast<double>(source.nonlocal_weights.size()),
                    static_cast<double>(nonlocal_grid.version),
                    static_cast<double>(nonlocal_grid.radial_points),
                    static_cast<double>(nonlocal_grid.angular_polar),
                    static_cast<double>(nonlocal_grid.angular_azimuth),
                    static_cast<double>(nonlocal_grid.partition_iterations),
                    nonlocal_grid.coincident_tolerance};
      const auto append_nonlocal = [&](const auto& array) {
        quadrature.insert(quadrature.end(), array.begin(), array.end());
      };
      append_nonlocal(nonlocal_grid.element_radii);
      append_nonlocal(source.nonlocal_points);
      append_nonlocal(source.nonlocal_weights);
      append_nonlocal(source.nonlocal_grid_owners);
      append_nonlocal(source.nonlocal_atomic_weights);
      result->nonlocal_resident_grid = source.nonlocal_resident_grid;
    }
    const bool cpu = identity.determinant.model.backend == generativeqc::scf::FockBackend::Cpu;
    const auto& exchange = identity.determinant.model.spec.exchange;
    const bool composition = identity.model.semilocal_exchange_scale != 1 ||
                             identity.model.semilocal_correlation_scale != 1 || exchange.present;
    // CPU v2 is unchanged. CUDA v3 adds the same actual prescription/measures
    // suffix while retaining its visible device ordinal. Legacy CUDA v1 reads
    // remain supported by Python, but cannot qualify a weight derivative.
    {
      const auto& grid = identity.model.grid;
      for (double value :
           {static_cast<double>(grid.version), static_cast<double>(grid.radial_points),
            static_cast<double>(grid.angular_polar), static_cast<double>(grid.angular_azimuth),
            static_cast<double>(grid.partition_iterations), grid.coincident_tolerance})
        values.push_back(value);
      append(grid.element_radii);
      append(source.atomic_weights);
      if (!cpu) {
        values.push_back(static_cast<double>(source.export_d2h_bytes));
        values.push_back(static_cast<double>(source.export_reads));
        values.push_back(static_cast<double>(source.export_synchronizations));
      }
    }
    // ECP v4 (CPU) / v5 (CUDA) bind the live Hamiltonian. Hybrid
    // composition uses CPU v6/v7 and CUDA v8/v9, with the latter version
    // in each pair carrying ECP records. Select this suffix from the actual
    // composition, independently of the functional's scientific domain.
    const bool ecp = !source.system.ecp_terms.empty();
    if (ecp) {
      for (const auto& atom : source.system.atoms) values.push_back(atom.ecp_core);
      values.push_back(static_cast<double>(source.system.ecp_terms.size()));
      for (const auto& term : source.system.ecp_terms)
        for (double value :
             {static_cast<double>(term.atom_index), static_cast<double>(term.channel),
              static_cast<double>(term.power), term.exponent, term.coefficient})
          values.push_back(value);
    }
    if (composition) {
      values.push_back(identity.model.semilocal_exchange_scale);
      values.push_back(identity.model.semilocal_correlation_scale);
      values.push_back(exchange.present ? exchange.coefficient : 0.0);
    }
    const auto wire_version = cpu ? (composition ? (ecp ? 7U : 6U) : (ecp ? 4U : 2U))
                                  : (composition ? (ecp ? 9U : 8U) : (ecp ? 5U : 3U));
    const std::array<std::uint64_t, 16> info{
        wire_version,
        n,
        identity.model.spins,
        source.system.atoms.size(),
        source.packed_basis.size(),
        source.weights.size(),
        identity.model.functional,
        identity.model.scf_domain_version,
        identity.model.owner,
        identity.determinant.solve_epoch,
        identity.determinant.factor.density_generation,
        identity.determinant.factor.orbital_generation,
        static_cast<std::uint64_t>(identity.model.device),
        static_cast<std::uint64_t>(source.system.basis_representation),
        source.system.multiplicity,
        values.size()};
    // Even publication uses the same token gate as a later derivative read.
    status = check_current(*batch, *result);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    result->stationary_density = std::move(source.state.density);
    result->stationary_weighted_density = std::move(source.state.weighted_density);
    std::copy(info.begin(), info.end(), metadata);
    *output = result.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Authenticate the method-owner physical allowance, never a Python estimate. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_stationarity_tolerance_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* value) {
  if (!batch || !snapshot || !value) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *value = snapshot->stationarity_tolerance;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Separate transport leaves every existing shared-grid snapshot unchanged.
 * Both the prescription and materialized arrays come from the token's owner. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_nonlocal_grid_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t capacity, std::size_t* count) {
  if (!batch || !snapshot || !count || (!values && capacity != 0))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto status = check_current(*batch, *snapshot);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  *count = snapshot->nonlocal_grid_values.size();
  if (!values) return GENERATIVEQC_STATUS_SUCCESS;
  if (capacity != *count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::copy(snapshot->nonlocal_grid_values.begin(), snapshot->nonlocal_grid_values.end(), values);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Borrow only the immutable independent grid of this live snapshot. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_cuda_nonlocal_grid_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** points, const double** weights, const double** atomic_weights,
    std::size_t* count) {
  if (!batch || !snapshot || !device || !points || !weights || !atomic_weights || !count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto status = check_current(*batch, *snapshot);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto& grid = snapshot->nonlocal_resident_grid;
  if (!grid) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *device = grid.device;
  *points = grid.points;
  *weights = grid.weights;
  *atomic_weights = grid.atomic_weights;
  *count = grid.point_count;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_ks_snapshot_nonlocal_model_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count) {
  if (!batch || !snapshot || !values || count != 9) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& identity = snapshot->token.identity;
    const auto& model = identity.model;
    const auto& primary = identity.determinant.model;
    // Both backends retain the full-range short fraction plus the LR
    // correction in this identity. The live owner token, rather than a CPU
    // backend tag, proves the complete model for the stationary consumer.
    if (!model.range_correction || !model.nonlocal_correlation)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const double spin_factor = model.spins == 1 ? -0.5 : -1.0;
    const double short_exchange = primary.spec.exchange.coefficient / spin_factor;
    const auto& range = *model.range_correction;
    const auto& nonlocal = *model.nonlocal_correlation;
    const std::array<double, 9> proof{
        short_exchange,
        short_exchange + range.spec.exchange.coefficient / spin_factor,
        range.spec.exchange.omega,
        static_cast<double>(nonlocal.variant),
        nonlocal.b,
        nonlocal.c,
        nonlocal.coefficient,
        static_cast<double>(model.nonlocal_density_domain),
        primary.screening_tolerance};
    std::copy(proof.begin(), proof.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_range_provider_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t* approximation) {
  if (!batch || !snapshot || !approximation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& range = snapshot->token.identity.model.range_correction;
    *approximation = range ? static_cast<std::uint32_t>(range->spec.exchange.approximation)
                           : std::numeric_limits<std::uint32_t>::max();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_wb97mv_model_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count) {
  return generativeqc_ks_snapshot_nonlocal_model_v1(batch, snapshot, values, count);
}

generativeqc_status generativeqc_ks_snapshot_hamiltonian_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t* kind) {
  if (!batch || !snapshot || !kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *kind = snapshot->all_electron ? 0U : 1U;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_fock_provider_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t* coulomb_approximation, std::uint32_t* exchange_approximation,
    double* metric_relative_threshold) {
  if (!batch || !snapshot || !coulomb_approximation || !exchange_approximation ||
      !metric_relative_threshold)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& model = snapshot->token.identity.determinant.model;
    const auto absent = std::numeric_limits<std::uint32_t>::max();
    *coulomb_approximation = model.spec.coulomb.present
                                 ? static_cast<std::uint32_t>(model.spec.coulomb.approximation)
                                 : absent;
    *exchange_approximation = model.spec.exchange.present
                                  ? static_cast<std::uint32_t>(model.spec.exchange.approximation)
                                  : absent;
    *metric_relative_threshold = model.metric_relative_threshold;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_xc_response_create_v1(generativeqc_batch* batch,
                                                          const generativeqc_ks_snapshot* snapshot,
                                                          std::size_t tile_points,
                                                          std::size_t budget_bytes,
                                                          generativeqc_ks_xc_response** output) {
  if (output) *output = nullptr;
  if (!batch || !snapshot || !output || !budget_bytes) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
#if GENERATIVEQC_HAS_CUDA
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& identity = snapshot->token.identity;
    const auto* family =
        generativeqc::dft::semilocal_family_metadata_from_code(identity.model.functional);
    if (identity.determinant.model.backend != generativeqc::scf::FockBackend::Cuda || !family ||
        !generativeqc::dft::cuda_xc_capability_qualified(family->cuda_fast_paths.response) ||
        !snapshot->all_electron)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    generativeqc::methods::detail::KsDerivativeSnapshot source;
    std::string detail;
    status = generativeqc::methods::detail::read_dft_derivative_sources(
        *batch->plan, snapshot->index, snapshot->token, source, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    const generativeqc::dft::AoBasis basis(source.system);
    if (basis.packed != source.packed_basis)
      throw std::invalid_argument("CUDA response packed basis differs from native state");
    const auto borrow_grid = static_cast<bool>(source.resident_grid);
    const auto layout = generativeqc::dft::cuda_xc_layout_shape(
        basis.natom, basis.nprimitive, basis.nao, source.weights.size(), identity.model.functional,
        identity.model.spins == 2, tile_points, true, generativeqc::dft::CudaXcAoPrecision::Fp64,
        identity.model.semilocal_exchange_scale, identity.model.semilocal_correlation_scale,
        borrow_grid);
    using generativeqc::runtime::size_mul;
    const auto count = size_mul(size_mul(layout.spins, layout.nao, "XC response overflow"),
                                layout.nao, "XC response overflow");
    const auto bytes = generativeqc::runtime::size_add(
        layout.device_bytes, size_mul(count, sizeof(double), "XC response overflow"),
        "XC response overflow");
    if (bytes > budget_bytes) throw std::bad_alloc();
    int density_device = -1;
    const double *alpha = nullptr, *beta = nullptr;
    std::size_t matrix_elements = 0;
    unsigned spins = 0;
    void* source_stream = nullptr;
    status = generativeqc::methods::detail::dft_cuda_resident_density(
        *batch->plan, snapshot->index, snapshot->token, density_device, alpha, beta,
        matrix_elements, spins, source_stream, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (density_device != identity.model.device || spins != layout.spins ||
        matrix_elements != layout.nao * layout.nao || !alpha || !source_stream ||
        (spins == 2 && beta != alpha + matrix_elements))
      throw std::invalid_argument("CUDA response resident spin shape mismatch");
    auto result = std::make_unique<generativeqc_ks_xc_response>();
    result->index = snapshot->index;
    result->token = snapshot->token;
    result->device = identity.model.device;
    result->count = count;
    result->device_bytes = bytes;
    result->export_bytes = source.export_d2h_bytes;
    result->export_reads = source.export_reads;
    result->export_synchronizations = source.export_synchronizations;
    generativeqc::runtime::CudaDeviceScope device(result->device);
    result->stream.create(result->device);
    const auto stream = result->stream.get();
    result->arena.allocate(result->device, layout.device_bytes, stream);
    result->density = alpha;
    result->direction.allocate(result->device, count, stream);
    result->plan = std::make_unique<generativeqc::dft::CudaXcPlan>(
        layout, source.packed_basis, source.points, source.weights, result->arena.get(),
        layout.device_bytes, stream, source.resident_grid);
    // Grid and D remain with the prepared SCF owner. Establish the dependency
    // once without an export/re-upload; snapshot freshness guards later actions.
    generativeqc::runtime::OwnedCudaEvent ready(result->device, cudaEventDisableTiming);
    ready.record(static_cast<cudaStream_t>(source_stream));
    generativeqc::runtime::cuda_resource_check(cudaStreamWaitEvent(stream, ready.get(), 0));
    result->stream.synchronize();
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *output = result.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  (void)tile_points;
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_ks_response_solve_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    generativeqc_ks_xc_response* response, generativeqc_fock_plan* fock,
    const generativeqc_ks_response_controls* controls, const double* rhs, std::size_t count,
    const double* guess, std::size_t guess_count, std::size_t device_budget_bytes, double* solution,
    std::size_t solution_count, double* residual, std::size_t residual_count, std::uint64_t* work,
    std::size_t work_count) {
  if (!batch || !snapshot || !response || !fock || !controls ||
      controls->struct_size != sizeof(*controls) || !rhs || !solution || !residual || !work ||
      solution_count != count || residual_count != 2 || work_count != 10 ||
      (guess_count && (!guess || guess_count != count)) || !device_budget_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
#if GENERATIVEQC_HAS_CUDA
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (response->index != snapshot->index || response->token != snapshot->token)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto& identity = snapshot->token.identity;
    const auto& model = identity.model;
    const auto& determinant = identity.determinant;
    const auto* family = generativeqc::dft::semilocal_family_metadata_from_code(model.functional);
    if (!snapshot->all_electron || model.spins != 1 || model.range_correction ||
        model.nonlocal_correlation || !family ||
        !generativeqc::dft::cuda_xc_capability_qualified(family->cuda_fast_paths.response))
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto nbf = response->plan->layout().nao;
    const auto occupied = determinant.occupied.at(0);
    if (!occupied || occupied >= nbf || count != occupied * (nbf - occupied))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    generativeqc::response::GmresOptions options;
    options.relative_tolerance = controls->rtol;
    options.absolute_tolerance = controls->atol;
    options.restart = controls->restart;
    options.max_iterations = controls->max_iterations;
    options.max_workspace_bytes = controls->max_workspace_bytes;
    if (controls->reorthogonalize > std::numeric_limits<unsigned>::max())
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    options.reorthogonalize = controls->reorthogonalize;
    options.breakdown_tolerance = controls->breakdown_tolerance;
    options.true_residual_every = controls->true_residual_every;
    options.stagnation_window = controls->stagnation_window;
    options.stagnation_tolerance = controls->stagnation_tolerance;
    const auto plan = generativeqc::response::prepare_gmres(count, options);
    generativeqc::methods::detail::KsDerivativeSnapshot source;
    std::string detail;
    status = generativeqc::methods::detail::read_dft_derivative_sources(
        *batch->plan, snapshot->index, snapshot->token, source, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw generativeqc::methods::MethodError(status, detail);
    status = generativeqc::api::validate_cuda_cpks_source(fock, source.system,
                                                          determinant.model.spec, response->device);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto workspace = generativeqc::response::resident_gmres_workspace(plan);
    const auto host_bytes = generativeqc::runtime::size_add(
        workspace.host_scalar_bytes, workspace.host_result_bytes, "CPKS host workspace overflow");
    if (host_bytes > options.max_workspace_bytes) {
      const std::array<std::uint64_t, 10> refused{
          static_cast<std::uint64_t>(generativeqc::response::GmresStatus::workspace_limit),
          0,
          0,
          0,
          host_bytes,
          0,
          0,
          0,
          0,
          0};
      std::copy(refused.begin(), refused.end(), work);
      residual[0] = residual[1] = std::numeric_limits<double>::infinity();
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (device_budget_bytes <= response->device_bytes) throw std::bad_alloc();
    const auto matrix = generativeqc::runtime::size_mul(nbf, nbf, "CPKS matrix overflow");
    const auto coefficients_offset = 2 + 4 * snapshot->atoms + 2 * matrix;
    if (snapshot->values.size() < coefficients_offset + matrix + nbf)
      throw std::invalid_argument("CPKS snapshot orbital payload is incomplete");
    generativeqc::runtime::CudaDeviceScope device(response->device, check_cpks_cuda);
    generativeqc::runtime::OwnedCudaEvent ready(response->device, cudaEventDisableTiming,
                                                check_cpks_cuda);
    const auto xc_before = response->plan->transfers();
    const auto density_response = [&](const double* direction, void* stream) {
      const auto current = check_current(*batch, response->index, response->token);
      if (current != GENERATIVEQC_STATUS_SUCCESS)
        throw generativeqc::methods::MethodError(current, "stale CPKS response generation");
      try {
        ready.record(static_cast<cudaStream_t>(stream));
        check_cpks_cuda(cudaStreamWaitEvent(response->stream.get(), ready.get(), 0));
        const auto generation = ++response->generation;
        response->plan->enqueue_response(response->density, direction, response->count, generation);
        const auto scalars = response->plan->read_scalars(generation);
        if (scalars.error) throw std::invalid_argument("invalid resident XC response domain");
        return response->plan->view(generation).potential;
      } catch (...) {
        // The XC stream may already borrow the resident orbital arena. Settle
        // that lease before its owner unwinds, without replacing the failure.
        try {
          response->stream.synchronize();
        } catch (...) {
        }
        throw;
      }
    };
    generativeqc_rhf_response_resident* raw_owner = nullptr;
    status = generativeqc::api::create_cuda_cpks_response(
        fock, source.system, determinant.model.spec, response->device,
        snapshot->values.data() + coefficients_offset, matrix,
        snapshot->values.data() + coefficients_offset + matrix, nbf, occupied,
        workspace.vector_slots, device_budget_bytes - response->device_bytes, density_response,
        &raw_owner);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw generativeqc::methods::MethodError(status,
                                               "resident CPKS provider/capacity admission failed");
    const std::unique_ptr<generativeqc_rhf_response_resident,
                          decltype(&generativeqc_rhf_response_resident_destroy)>
        owner(raw_owner, generativeqc_rhf_response_resident_destroy);
    CudaKsKrylov backend(owner.get());
    const auto solved = generativeqc::response::solve_gmres_resident(plan, backend, {rhs, count},
                                                                     {guess, guess_count});
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto diagnostic = backend.diagnostic();
    const auto& xc_after = response->plan->transfers();
    const auto device_bytes = generativeqc::runtime::size_add(
        response->device_bytes,
        generativeqc::runtime::size_add(diagnostic.owned_device_bytes,
                                        generativeqc::api::cuda_cpks_response_provider_bytes(fock),
                                        "CPKS device workspace overflow"),
        "CPKS device workspace overflow");
    const auto& result = solved.result;
    const std::array<std::uint64_t, 10> summary{
        static_cast<std::uint64_t>(result.status),
        result.iterations,
        result.restarts,
        result.operator_actions,
        result.workspace_bytes,
        device_bytes,
        diagnostic.h2d_bytes,
        diagnostic.d2h_bytes + xc_after.output_d2h_bytes - xc_before.output_d2h_bytes,
        diagnostic.synchronizations + xc_after.synchronizations - xc_before.synchronizations,
        diagnostic.blas_calls};
    if (!result.solution.empty())
      std::copy(result.solution.begin(), result.solution.end(), solution);
    residual[0] = result.residual_norm;
    residual[1] = result.relative_residual;
    std::copy(summary.begin(), summary.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_ks_xc_response_apply_v1(generativeqc_batch* batch,
                                                         generativeqc_ks_xc_response* response,
                                                         const double* direction, std::size_t count,
                                                         double* output, std::size_t output_count) {
  if (!batch || !response || !direction || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
#if GENERATIVEQC_HAS_CUDA
  try {
    auto status = check_current(*batch, response->index, response->token);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != response->count || output_count != count)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    generativeqc::runtime::CudaDeviceScope device(response->device);
    const auto stream = response->stream.get();
    // On every failure the Python caller discards its output. Publication is
    // staged below until numerical validity and the live token both hold.
    generativeqc::runtime::cuda_resource_check(cudaMemcpyAsync(response->direction.get(), direction,
                                                               count * sizeof(double),
                                                               cudaMemcpyHostToDevice, stream));
    response->input_bytes += count * sizeof(double);
    response->plan->enqueue_response(response->density, response->direction.get(), count,
                                     ++response->generation);
    const auto scalars = response->plan->read_scalars(response->generation);
    if (scalars.error) throw std::invalid_argument("invalid CUDA XC response direction/domain");
    const auto result = response->plan->download_potential(response->generation);
    status = check_current(*batch, response->index, response->token);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(result.begin(), result.end(), output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    // A failed upload/launch must not outlive a borrowed host input buffer.
    ++response->extra_synchronizations;
    try {
      response->stream.synchronize();
    } catch (...) {
    }
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  (void)count;
  (void)output_count;
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_ks_xc_response_diagnostic_v1(
    const generativeqc_ks_xc_response* response, std::uint64_t* values, std::size_t count) {
  if (!response || !values || count != 12) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  const auto& t = response->plan->transfers();
  const auto& l = response->plan->layout();
  const std::array<std::uint64_t, 12> result{response->device_bytes,
                                             t.setup_h2d_bytes,
                                             response->input_bytes,
                                             t.output_d2h_bytes,
                                             t.synchronizations + response->extra_synchronizations,
                                             t.evaluations,
                                             l.spins,
                                             l.nao,
                                             l.npoint,
                                             response->export_bytes,
                                             response->export_reads,
                                             response->export_synchronizations};
  std::copy(result.begin(), result.end(), values);
  return GENERATIVEQC_STATUS_SUCCESS;
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

void generativeqc_ks_xc_response_destroy_v1(generativeqc_ks_xc_response* response) {
  delete response;
}

generativeqc_status generativeqc_ks_snapshot_check_v1(const generativeqc_batch* batch,
                                                      const generativeqc_ks_snapshot* snapshot) {
  if (!batch || !snapshot) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    return check_current(*batch, *snapshot);
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_copy_v1(const generativeqc_batch* batch,
                                                     const generativeqc_ks_snapshot* snapshot,
                                                     double* values, std::size_t count) {
  if (!batch || !snapshot || !values || count != snapshot->values.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(snapshot->values.begin(), snapshot->values.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_copy_range_v1(const generativeqc_batch* batch,
                                                           const generativeqc_ks_snapshot* snapshot,
                                                           std::uint32_t region, std::size_t offset,
                                                           double* values, std::size_t count) {
  if (!batch || !snapshot || !values || region > 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& source = region == 0 ? snapshot->values : snapshot->nonlocal_grid_values;
    if (offset > source.size() || count > source.size() - offset)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::copy_n(source.begin() + offset, count, values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_nuclear_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count) {
  if (!batch || !batch->context || !snapshot || !values || !count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto current = check_current(*batch, *snapshot);
    if (current != GENERATIVEQC_STATUS_SUCCESS) return current;
    if (snapshot->token.identity.determinant.model.backend != generativeqc::scf::FockBackend::Cpu)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const generativeqc::core::System* system = nullptr;
    const auto status = generativeqc::methods::detail::borrow_dft_integral_system(
        *batch->plan, snapshot->index, snapshot->token, system, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!system || count != generativeqc::runtime::size_mul(3, system->atoms.size()))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> gradient(count, 0.0);
    generativeqc::molecule::add_nuclear_repulsion_gradient(*system, gradient);
    if (!std::ranges::all_of(gradient, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::ranges::copy(gradient, values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_ecp_stationary_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t maximum_bytes,
    double* values, std::size_t count, std::uint64_t* work, std::size_t work_count) {
  if (!batch || !batch->context || !snapshot || !maximum_bytes || !values || !work ||
      work_count != 5)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto current = check_current(*batch, *snapshot);
    if (current != GENERATIVEQC_STATUS_SUCCESS) return current;
    if (snapshot->token.identity.determinant.model.backend != generativeqc::scf::FockBackend::Cpu)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    using generativeqc::runtime::size_add;
    using generativeqc::runtime::size_mul;
    const generativeqc::core::System* system = nullptr;
    auto& detail = batch->context->last_detail;
    const auto status = generativeqc::methods::detail::borrow_dft_integral_system(
        *batch->plan, snapshot->index, snapshot->token, system, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!system || system->ecp_terms.empty() || system->atoms.size() != snapshot->atoms ||
        count != size_mul(6, snapshot->atoms))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto aos = generativeqc::molecule::ao_count(*system);
    const auto matrix = size_mul(aos, aos);
    const auto spins = snapshot->token.identity.model.spins;
    if (!matrix || (spins != 1 && spins != 2) || snapshot->stationary_density.size() != spins)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto finite = [](double value) { return std::isfinite(value); };
    for (const auto& density : snapshot->stationary_density)
      if (density.size() != matrix || !std::ranges::all_of(density, finite))
        return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const bool gaussian = generativeqc::integrals::gaussian_ecp_supported(*system);
    const auto provider =
        gaussian ? generativeqc::integrals::gaussian_ecp_gradient_components_capacity(*system)
                 : generativeqc::integrals::checked_ecp_cpu_grid_derivative_capacity(
                       aos, snapshot->atoms);
    const auto workspace =
        size_add(provider, size_mul(sizeof(double), size_add(count, spins == 2 ? matrix : 0)));
    if (workspace > maximum_bytes) {
      detail = "CPU ECP stationary gradient exceeds its provider workspace";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    // Only the UKS sum allocates another AO matrix. The Gaussian provider then
    // contracts the pair jets directly; no coordinate/AO output panel is retained.
    std::vector<double> summed;
    std::span<const double> weights = snapshot->stationary_density[0];
    if (spins == 2) {
      summed.assign(weights.begin(), weights.end());
      for (std::size_t item = 0; item < matrix; ++item)
        summed[item] += snapshot->stationary_density[1][item];
      if (!std::ranges::all_of(summed, finite)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      weights = summed;
    }
    std::vector<double> candidate;
    std::size_t dense_elements = 0;
    if (gaussian) {
      candidate = generativeqc::integrals::gaussian_ecp_gradient_components(*system, weights);
    } else {
      // Preserve the existing checked coarse/fine quadrature and its convergence
      // gate. Its dense derivative panels are kept inside the native bound.
      const auto ecp = generativeqc::integrals::checked_ecp_integrals(*system, true);
      const auto coordinates = count / 2;
      const auto panel = size_mul(coordinates, matrix);
      if (ecp.local_derivative.size() != panel || ecp.nonlocal_derivative.size() != panel)
        return GENERATIVEQC_STATUS_INTERNAL_ERROR;
      dense_elements = size_mul(2, panel);
      candidate.assign(count, 0.0);
      for (std::size_t coord = 0; coord < coordinates; ++coord)
        for (std::size_t item = 0; item < matrix; ++item) {
          candidate[coord] += weights[item] * ecp.local_derivative[coord * matrix + item];
          candidate[coordinates + coord] +=
              weights[item] * ecp.nonlocal_derivative[coord * matrix + item];
        }
    }
    if (candidate.size() != count || !std::ranges::all_of(candidate, finite))
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const auto verified = check_current(*batch, *snapshot);
    if (verified != GENERATIVEQC_STATUS_SUCCESS) return verified;
    const std::array<std::uint64_t, 5> receipt{workspace, dense_elements, count, spins,
                                               gaussian ? 2U : 1U};
    std::ranges::copy(candidate, values);
    std::ranges::copy(receipt, work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

// Borrow the authenticated native geometry, never a caller-supplied ECP model.
generativeqc_status generativeqc_ks_snapshot_ecp_gaussian_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint32_t operation,
    const double* weights, std::size_t weight_count, std::size_t maximum_bytes,
    std::uint64_t maximum_kernel_blocks, double* values, std::size_t count, std::uint64_t* work,
    std::size_t work_count) {
  if (!batch || !snapshot || !values || !work || work_count != 8 || operation > 1 ||
      !maximum_bytes || !maximum_kernel_blocks || (operation == 0 && (weights || weight_count)) ||
      (operation == 1 && !weights))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (snapshot->token.identity.determinant.model.backend != generativeqc::scf::FockBackend::Cpu) {
      batch->context->last_detail = "analytic Gaussian ECP snapshot execution requires CPU";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const generativeqc::core::System* system = nullptr;
    status = generativeqc::methods::detail::borrow_dft_integral_system(
        *batch->plan, snapshot->index, snapshot->token, system, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!system || !generativeqc::integrals::gaussian_ecp_supported(*system)) {
      batch->context->last_detail = "ECP operator outside the analytic Gaussian specialization";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto coordinates = generativeqc::runtime::size_mul(3, system->atoms.size());
    const auto aos = generativeqc::molecule::ao_count(*system);
    const auto matrix_size = generativeqc::runtime::size_mul(aos, aos);
    const auto entries = generativeqc::runtime::size_add(1, coordinates);
    const auto expected =
        operation == 0
            ? generativeqc::runtime::size_mul(2,
                                              generativeqc::runtime::size_mul(entries, matrix_size))
            : generativeqc::runtime::size_mul(
                  2, generativeqc::runtime::size_add(
                         entries, generativeqc::runtime::size_mul(coordinates, coordinates)));
    if (count != expected || (operation == 1 && weight_count != matrix_size))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto publication = generativeqc::runtime::size_mul(sizeof(double), count);
    if (publication >= maximum_bytes) {
      batch->context->last_detail = "Gaussian ECP publication exceeds maximum_bytes";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    const generativeqc::integrals::EcpGaussianLimits limits{maximum_bytes - publication,
                                                            maximum_kernel_blocks};
    const auto publish =
        [&](std::initializer_list<std::span<const double>> panels,
            const generativeqc::integrals::EcpGaussianWork& observed) -> generativeqc_status {
      std::size_t elements = 0;
      for (const auto panel : panels)
        elements = generativeqc::runtime::size_add(elements, panel.size());
      if (elements != count) return GENERATIVEQC_STATUS_INTERNAL_ERROR;
      const std::array<std::uint64_t, 8> receipt{
          observed.shell_pairs,
          observed.primitive_groups,
          observed.radial_frontiers,
          observed.kernel_blocks,
          observed.cartesian_values,
          observed.kernel_block_bound,
          generativeqc::runtime::size_add(observed.workspace_bound_bytes, publication),
          count};
      const auto current = check_current(*batch, *snapshot);
      if (current != GENERATIVEQC_STATUS_SUCCESS) return current;
      auto* cursor = values;
      for (const auto panel : panels) cursor = std::copy(panel.begin(), panel.end(), cursor);
      std::copy(receipt.begin(), receipt.end(), work);
      return GENERATIVEQC_STATUS_SUCCESS;
    };
    if (operation == 0) {
      generativeqc::integrals::EcpGaussianWork observed;
      const auto result =
          generativeqc::integrals::gaussian_ecp_integrals(*system, true, &observed, limits);
      return publish(
          {result.local, result.local_derivative, result.nonlocal, result.nonlocal_derivative},
          observed);
    }
    const auto result = generativeqc::integrals::gaussian_ecp_weighted_second_order(
        *system, std::span<const double>(weights, weight_count), limits);
    return publish({std::span<const double>(&result.parts[0].value, 1), result.parts[0].gradient,
                    result.parts[0].hessian, std::span<const double>(&result.parts[1].value, 1),
                    result.parts[1].gradient, result.parts[1].hessian},
                   result.work);
  } catch (const std::length_error& error) {
    batch->context->last_detail = error.what();
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

// Diagnostic-only backend export. Generated TensorIR owns its density weights.
generativeqc_status generativeqc_ks_snapshot_ecp_derivatives_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count) {
  if (!batch || !snapshot || !values) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    generativeqc::methods::detail::KsDerivativeSnapshot source;
    std::string detail;
    status = generativeqc::methods::detail::read_dft_derivative_sources(
        *batch->plan, snapshot->index, snapshot->token, source, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (source.system.ecp_terms.empty()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto n = generativeqc::molecule::ao_count(source.system);
    const auto atoms = source.system.atoms.size();
    if (!n || atoms > std::numeric_limits<std::size_t>::max() / 6 / n / n ||
        count != 6 * atoms * n * n)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    generativeqc::integrals::EcpData ecp;
    if (snapshot->token.identity.determinant.model.backend == generativeqc::scf::FockBackend::Cpu) {
      ecp = generativeqc::integrals::checked_ecp_integrals(source.system, true);
    } else {
      // No CPU derivative fallback. The native two-grid convergence gate is
      // the same one used by the energy owner and direct-HF force consumer.
      status = generativeqc::integrals::ecp_integrals_cuda(
          snapshot->token.identity.model.device, source.system, 0, 0, true, ecp, detail, true);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        batch->context->last_detail = detail;
        return status;
      }
    }
    if (ecp.local_derivative.size() != count / 2 || ecp.nonlocal_derivative.size() != count / 2)
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(ecp.local_derivative.begin(), ecp.local_derivative.end(), values);
    std::copy(ecp.nonlocal_derivative.begin(), ecp.nonlocal_derivative.end(), values + count / 2);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_ecp_gradient_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes,
    std::size_t count) {
  if (!batch || !batch->context || !snapshot || !bytes || count != 2)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (snapshot->token.identity.determinant.model.backend !=
            generativeqc::scf::FockBackend::Cuda ||
        snapshot->all_electron)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const generativeqc::core::System* system{};
    auto& detail = batch->context->last_detail;
    status = generativeqc::methods::detail::borrow_dft_integral_system(
        *batch->plan, snapshot->index, snapshot->token, system, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!system || system->ecp_terms.empty() || system->atoms.size() != snapshot->atoms)
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const auto capacity = generativeqc::integrals::quote_ecp_cuda_gradient(*system);
    const auto host = generativeqc::runtime::size_add(
        capacity.host_staging_bytes,
        generativeqc::runtime::size_mul(snapshot->atoms, 6 * sizeof(double)));
    bytes[0] = capacity.device_bytes;
    bytes[1] = host;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_ks_snapshot_cuda_ecp_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_device_bytes) {
  if (!batch || !batch->context || !snapshot || !values)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    std::array<std::uint64_t, 2> capacity{};
    auto status = generativeqc_ks_snapshot_cuda_ecp_gradient_capacity_v1(
        batch, snapshot, capacity.data(), capacity.size());
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != generativeqc::runtime::size_mul(snapshot->atoms, 6))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (capacity[0] > maximum_device_bytes) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    auto& detail = batch->context->last_detail;
    const generativeqc::core::System* system{};
    status = generativeqc::methods::detail::borrow_dft_integral_system(
        *batch->plan, snapshot->index, snapshot->token, system, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    int device{};
    const double *alpha{}, *beta{};
    std::size_t matrix{};
    unsigned spins{};
    void* stream{};
    status = generativeqc::methods::detail::dft_cuda_resident_density(
        *batch->plan, snapshot->index, snapshot->token, device, alpha, beta, matrix, spins, stream,
        detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!alpha || (spins != 1 && spins != 2) || (spins == 2 && !beta))
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const std::span<const double> beta_density =
        spins == 2 ? std::span<const double>(beta, matrix) : std::span<const double>{};
    std::vector<double> gradient(count);
    status = generativeqc::integrals::ecp_gradient_cuda(device, *system, stream, {alpha, matrix},
                                                        beta_density, gradient,
                                                        maximum_device_bytes, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!std::ranges::all_of(gradient, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    std::ranges::copy(gradient, values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  (void)count;
  (void)maximum_device_bytes;
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

/** Private all-electron full-range derivative source. The native prepared
 * Direct owner supplies shell topology/screening/compaction and borrows the
 * exact live KS density; unsupported providers return NOT_IMPLEMENTED so the
 * generic bounded AO producer can remain a capability fallback. */
generativeqc_status generativeqc_ks_snapshot_cuda_full_range_derivatives_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count) {
  if (!batch || !snapshot || !values || count != 6 * snapshot->atoms)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::vector<double> candidate;
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_full_range_integral_derivatives(
        *batch->plan, snapshot->index, snapshot->token, candidate, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      if (!detail.empty()) batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count) return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

// A private, token-checked stationary consumer. Publish all integral sources
// together only after the current CUDA owner has completed successfully.
generativeqc_status generativeqc_ks_snapshot_cuda_resident_grid_v2(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** points, const double** weights, const double** atomic_weights,
    std::size_t* point_count) {
  if (!batch || !snapshot || !device || !points || !weights || !atomic_weights || !point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *device = -1;
  *points = nullptr;
  *weights = nullptr;
  *atomic_weights = nullptr;
  *point_count = 0;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto current = check_current(*batch, *snapshot);
    if (current != GENERATIVEQC_STATUS_SUCCESS) return current;
    std::string detail;
    const auto status = generativeqc::methods::detail::dft_cuda_resident_grid(
        *batch->plan, snapshot->index, snapshot->token, *device, *points, *weights, *atomic_weights,
        *point_count, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      *device = -1;
      *points = nullptr;
      *weights = nullptr;
      *atomic_weights = nullptr;
      *point_count = 0;
      return status;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_resident_density_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** alpha, const double** beta, std::size_t* matrix_elements, unsigned* spins,
    void** source_stream) {
  if (!batch || !snapshot || !device || !alpha || !beta || !matrix_elements || !spins ||
      !source_stream)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *device = -1;
  *alpha = nullptr;
  *beta = nullptr;
  *matrix_elements = 0;
  *spins = 0;
  *source_stream = nullptr;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto current = check_current(*batch, *snapshot);
    if (current != GENERATIVEQC_STATUS_SUCCESS) return current;
    std::string detail;
    const auto status = generativeqc::methods::detail::dft_cuda_resident_density(
        *batch->plan, snapshot->index, snapshot->token, *device, *alpha, *beta, *matrix_elements,
        *spins, *source_stream, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      *device = -1;
      *alpha = nullptr;
      *beta = nullptr;
      *matrix_elements = 0;
      *spins = 0;
      *source_stream = nullptr;
      return status;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_fixed_density_profile_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* milliseconds,
    std::size_t count, std::uint32_t* present_mask) {
  if (!batch || !snapshot || !milliseconds || count != 4 || !present_mask)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::fill(milliseconds, milliseconds + count, 0.0);
  *present_mask = 0;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    generativeqc::methods::detail::KsFixedDensityProfile profile;
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_fixed_density_profile(
        *batch->plan, snapshot->index, snapshot->token, profile, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(profile.milliseconds.begin(), profile.milliseconds.end(), milliseconds);
    *present_mask = profile.present_mask;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_prepare_force_memory_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint64_t additional_device_bytes, std::uint64_t* receipt, std::size_t count) {
  if (!batch || !snapshot || !receipt || count != 4 ||
      additional_device_bytes > std::numeric_limits<std::size_t>::max())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::fill(receipt, receipt + count, 0);
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::array<std::uint64_t, 4> candidate{};
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_prepare_force_memory(
        *batch->plan, snapshot->index, snapshot->token,
        static_cast<std::size_t>(additional_device_bytes), candidate, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), receipt);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_additional_device_bytes_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes) {
  if (!batch || !snapshot || !bytes) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::size_t candidate{};
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_integral_gradient_additional_device_bytes(
        *batch->plan, snapshot->index, snapshot->token, candidate, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *bytes = candidate;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count) {
  return generativeqc_ks_snapshot_cuda_integral_gradient_v2(batch, snapshot, 0, values, count,
                                                            maximum_bytes, work, work_count);
}

static generativeqc_status cuda_integral_gradient_snapshot(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int combined,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* work,
    std::size_t work_count, bool separate_ecp) {
  if (!batch || !snapshot || !values || !work || work_count != 9 || !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (combined != 0 && combined != 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (separate_ecp && (snapshot->all_electron || snapshot->token.identity.model.range_correction))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (combined && snapshot->token.identity.model.range_correction)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto source_count = combined                                          ? 3U
                              : snapshot->token.identity.model.range_correction ? 5U
                                                                                : 4U;
    if (count != source_count * 3 * snapshot->atoms) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::array<std::uint64_t, 9> usage{};
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_integral_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density,
        snapshot->stationary_weighted_density, candidate, maximum_bytes, usage, detail,
        combined != 0, separate_ecp);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_v2(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int combined,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* work,
    std::size_t work_count) {
  return cuda_integral_gradient_snapshot(batch, snapshot, combined, values, count, maximum_bytes,
                                         work, work_count, false);
}

generativeqc_status generativeqc_ks_snapshot_cuda_ecp_integral_complement_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count) {
  return cuda_integral_gradient_snapshot(batch, snapshot, 0, values, count, maximum_bytes, work,
                                         work_count, true);
}

generativeqc_status generativeqc_ks_snapshot_cpu_semilocal_compat_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t tile_points,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* numeric_bytes) {
  if (!batch || !snapshot || !tile_points || !values || !numeric_bytes || !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != generativeqc::runtime::size_mul(snapshot->atoms, 9))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::uint64_t owned{};
    std::string detail;
    status = generativeqc::methods::detail::dft_cpu_semilocal_compat_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density, tile_points,
        candidate, maximum_bytes, owned, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count || !owned || owned > maximum_bytes ||
        !std::ranges::all_of(candidate, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    *numeric_bytes = owned;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_nonlocal_compat_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t tile_points,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* work,
    std::size_t work_count) {
  if (!batch || !snapshot || !tile_points || !values || !work || work_count != 2 || !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != generativeqc::runtime::size_mul(snapshot->atoms, 9))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::array<std::uint64_t, 2> usage{};
    std::string detail;
    status = generativeqc::methods::detail::dft_cpu_nonlocal_compat_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density, tile_points,
        candidate, maximum_bytes, usage, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count || !usage[0] || usage[0] > maximum_bytes ||
        !std::ranges::all_of(candidate, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_direct_integral_gradient_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes) {
  if (!batch || !batch->context || !snapshot || !bytes) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    generativeqc::methods::detail::KsHostDerivativeSources sources;
    auto& detail = batch->context->last_detail;
    status = borrow_cpu_direct_integral_owner(*batch, *snapshot, sources, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& spec = sources.fock->strategy().spec;
    const bool hybrid = spec.exchange.present &&
                        cpu_direct_integral_exchange(*snapshot) ==
                            generativeqc::scf::CpuStationaryForceExchange::PreparedFullRange;
    const auto capacity = generativeqc::scf::cpu_stationary_direct_integral_gradient_capacity(
        *sources.system, hybrid, snapshot->token.identity.model.spins == 2, false);
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *bytes = capacity;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_direct_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count,
    double* omitted_bounds, std::size_t bound_count) {
  if (!batch || !batch->context || !snapshot || !values || !maximum_bytes || !work ||
      work_count != 4 || !omitted_bounds || bound_count != 2)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    generativeqc::methods::detail::KsHostDerivativeSources sources;
    auto& detail = batch->context->last_detail;
    status = borrow_cpu_direct_integral_owner(*batch, *snapshot, sources, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto coordinates = generativeqc::runtime::size_mul(3, snapshot->atoms);
    if (count != generativeqc::runtime::size_mul(4, coordinates))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto spins = snapshot->token.identity.model.spins;
    const std::span<const double> empty;
    const auto candidate = generativeqc::scf::cpu_stationary_integral_gradient(
        *sources.fock, snapshot->stationary_density[0], snapshot->stationary_weighted_density[0],
        maximum_bytes,
        spins == 2 ? std::span<const double>(snapshot->stationary_density[1]) : empty,
        spins == 2 ? std::span<const double>(snapshot->stationary_weighted_density[1]) : empty,
        generativeqc::scf::CpuStationaryForceScreening::Conservative, false,
        cpu_direct_integral_exchange(*snapshot));
    if (candidate.sources.size() != count || candidate.numeric_capacity > maximum_bytes ||
        !std::ranges::all_of(candidate.sources, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    const auto verified = check_current(*batch, *snapshot);
    if (verified != GENERATIVEQC_STATUS_SUCCESS) return verified;
    const std::array<std::uint64_t, 4> receipt{candidate.numeric_capacity, candidate.shell_quartets,
                                               candidate.primitive_evaluations,
                                               candidate.screened_quartets};
    const std::array<double, 2> bounds{candidate.omitted_coulomb_bound,
                                       candidate.omitted_exchange_bound};
    std::ranges::copy(candidate.sources, values);
    std::ranges::copy(receipt, work);
    std::ranges::copy(bounds, omitted_bounds);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_direct_range_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes) {
  if (!batch || !batch->context || !snapshot || !bytes) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    CpuDirectRangeOwner owner;
    status = borrow_cpu_direct_range_owner(*batch, *snapshot, owner);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    *bytes = generativeqc::scf::cpu_stationary_direct_range_capacity(snapshot->atoms);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_direct_range_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t maximum_bytes,
    double* values, std::size_t count, std::uint64_t* work, std::size_t work_count) {
  if (!batch || !batch->context || !snapshot || !values || !work || work_count != 7 ||
      !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    CpuDirectRangeOwner owner;
    status = borrow_cpu_direct_range_owner(*batch, *snapshot, owner);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto coordinates = generativeqc::runtime::size_mul(3, snapshot->atoms);
    if (count != generativeqc::runtime::size_mul(2, coordinates))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto spins = snapshot->token.identity.model.spins;
    const auto beta = spins == 2 ? std::span<const double>(snapshot->stationary_density[1])
                                 : std::span<const double>{};
    const auto result = generativeqc::scf::cpu_stationary_direct_range_derivatives(
        *owner.basis, snapshot->stationary_density[0], beta, spins, owner.short_coefficient,
        owner.long_coefficient, owner.omega, maximum_bytes);
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto& [short_range, long_range] = result;
    if (short_range.sources.size() != coordinates || long_range.sources.size() != coordinates)
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const std::array<std::uint64_t, 7> receipt{
        std::max(short_range.numeric_capacity, long_range.numeric_capacity),
        short_range.canonical_ao_quartets,
        short_range.primitive_records,
        short_range.recurrence_evaluations,
        long_range.canonical_ao_quartets,
        long_range.primitive_records,
        long_range.recurrence_evaluations};
    std::ranges::copy(short_range.sources, values);
    std::ranges::copy(long_range.sources, values + coordinates);
    std::ranges::copy(receipt, work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_density_fitted_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count) {
  if (!batch || !snapshot || !values || !work || work_count != 9 || !maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto source_count = 4U;
    if (count != source_count * 3 * snapshot->atoms) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::array<std::uint64_t, 9> usage{};
    std::string detail;
    status = generativeqc::methods::detail::dft_density_fitted_integral_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density,
        snapshot->stationary_weighted_density, candidate, maximum_bytes, usage, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_mixed_density_fitted_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    const double* lr_correction, std::size_t correction_count, double* values, std::size_t count,
    std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count) {
  if (!batch || !snapshot || !values || !work || work_count != 9 || !maximum_bytes ||
      (!lr_correction && correction_count))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != 5U * 3 * snapshot->atoms) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::array<std::uint64_t, 9> usage{};
    std::string detail;
    status = generativeqc::methods::detail::dft_mixed_density_fitted_integral_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density,
        snapshot->stationary_weighted_density, {lr_correction, correction_count}, candidate,
        maximum_bytes, usage, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cpu_mixed_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::size_t range_maximum_bytes,
    std::uint64_t* work, std::size_t work_count) {
  if (!batch || !snapshot || !values || !work || work_count != 13 || !maximum_bytes ||
      !range_maximum_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (count != generativeqc::runtime::size_mul(snapshot->atoms, 15))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::vector<double> candidate;
    std::array<std::uint64_t, 9> usage{};
    generativeqc::methods::detail::CpuMixedRangeWork range{range_maximum_bytes};
    std::string detail;
    status = generativeqc::methods::detail::dft_mixed_density_fitted_integral_gradient_cached(
        *batch->plan, snapshot->index, snapshot->token, snapshot->stationary_density,
        snapshot->stationary_weighted_density, {}, candidate, maximum_bytes, usage, detail, &range);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    if (candidate.size() != count || !usage[3] || usage[3] > maximum_bytes || !range.usage[0] ||
        range.usage[0] > range_maximum_bytes ||
        !std::ranges::all_of(candidate, [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::copy(candidate.begin(), candidate.end(), values);
    std::copy(usage.begin(), usage.end(), work);
    std::copy(range.usage.begin(), range.usage.end(), work + usage.size());
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_ks_snapshot_cuda_seed_nonlocal_force_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    generativeqc_nonlocal_cuda_force* owner, const generativeqc::dft::GridTaskView* view) {
  if (!batch || !snapshot || !owner || !view) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
#if GENERATIVEQC_HAS_CUDA
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto status = check_current(*batch, *snapshot);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    int device = -1;
    const double* density = nullptr;
    const double* gradient = nullptr;
    std::size_t point_count = 0;
    void* source_stream = nullptr;
    std::string detail;
    status = generativeqc::methods::detail::dft_cuda_resident_nonlocal_features(
        *batch->plan, snapshot->index, snapshot->token, device, density, gradient, point_count,
        source_stream, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    status = generativeqc_internal_nonlocal_cuda_force_seed_device_v1(
        owner, batch->context, device, density, gradient, point_count, source_stream, view);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    return check_current(*batch, *snapshot);
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
#else
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

generativeqc_status generativeqc_ks_snapshot_energy_v1(const generativeqc_batch* batch,
                                                       const generativeqc_ks_snapshot* snapshot,
                                                       double* energy) {
  if (!batch || !snapshot || !energy) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto status = check_current(*batch, *snapshot);
  if (status == GENERATIVEQC_STATUS_SUCCESS) *energy = snapshot->energy;
  return status;
}

/** Private restricted SCF-domain response bridge. Rows contain the directional
 * derivative of (v_rho, v_grad[3]) for total density, before AO assembly. */
generativeqc_status generativeqc_xc_rks_response_batch_v1(std::uint32_t pbe, const double* rho,
                                                          const double* gradient,
                                                          const double* delta_rho,
                                                          const double* delta_gradient,
                                                          std::size_t point_count, double* values,
                                                          std::size_t value_count) {
  return generativeqc_xc_rks_response_batch_v2(pbe, 1.0, 1.0, rho, gradient, delta_rho,
                                               delta_gradient, point_count, values, value_count);
}

generativeqc_status generativeqc_xc_rks_response_batch_v2(
    std::uint32_t pbe, double exchange_scale, double correlation_scale, const double* rho,
    const double* gradient, const double* delta_rho, const double* delta_gradient,
    std::size_t point_count, double* values, std::size_t value_count) {
  constexpr std::size_t stride = 4;
  if (pbe > 1 || !std::isfinite(exchange_scale) || exchange_scale < 0.0 ||
      !std::isfinite(correlation_scale) || correlation_scale < 0.0 || !rho || !gradient ||
      !delta_rho || !delta_gradient || !values || point_count == 0 ||
      point_count > std::numeric_limits<std::size_t>::max() / stride ||
      value_count != stride * point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::size_t point = 0; point < point_count; ++point) {
    const auto xc = generativeqc::dft::point::restricted_response(
        pbe != 0, rho[point], gradient + 3 * point, delta_rho[point], delta_gradient + 3 * point,
        exchange_scale, correlation_scale);
    if (!xc.valid) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    values[stride * point] = xc.rho[0];
    for (unsigned k = 0; k < 3; ++k) values[stride * point + 1 + k] = xc.gradient[0][k];
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_xc_uks_response_batch_v1(std::uint32_t pbe, const double* rho,
                                                          const double* gradient,
                                                          const double* delta_rho,
                                                          const double* delta_gradient,
                                                          std::size_t point_count, double* values,
                                                          std::size_t value_count) {
  return generativeqc_xc_uks_response_batch_v2(pbe, 1.0, 1.0, rho, gradient, delta_rho,
                                               delta_gradient, point_count, values, value_count);
}

generativeqc_status generativeqc_xc_uks_response_batch_v2(
    std::uint32_t pbe, double exchange_scale, double correlation_scale, const double* rho,
    const double* gradient, const double* delta_rho, const double* delta_gradient,
    std::size_t point_count, double* values, std::size_t value_count) {
  constexpr std::size_t stride = 8;
  if (pbe > 1 || !std::isfinite(exchange_scale) || exchange_scale < 0.0 ||
      !std::isfinite(correlation_scale) || correlation_scale < 0.0 || !rho || !gradient ||
      !delta_rho || !delta_gradient || !values || point_count == 0 ||
      point_count > std::numeric_limits<std::size_t>::max() / stride ||
      value_count != stride * point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::size_t point = 0; point < point_count; ++point) {
    double local_rho[2], local_delta_rho[2], local_gradient[2][3], local_delta_gradient[2][3];
    for (unsigned s = 0; s < 2; ++s) {
      local_rho[s] = rho[s * point_count + point];
      local_delta_rho[s] = delta_rho[s * point_count + point];
      for (unsigned k = 0; k < 3; ++k) {
        local_gradient[s][k] = gradient[(s * point_count + point) * 3 + k];
        local_delta_gradient[s][k] = delta_gradient[(s * point_count + point) * 3 + k];
      }
    }
    const auto xc = generativeqc::dft::point::unrestricted_response(
        pbe != 0, local_rho, local_gradient, local_delta_rho, local_delta_gradient, exchange_scale,
        correlation_scale);
    if (!xc.valid) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    for (unsigned s = 0; s < 2; ++s) {
      values[stride * point + s] = xc.rho[s];
      for (unsigned k = 0; k < 3; ++k) values[stride * point + 2 + 3 * s + k] = xc.gradient[s][k];
    }
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_xc_point_batch_v1(std::uint32_t pbe, const double* rho,
                                                   const double* gradient, std::size_t point_count,
                                                   double* values, std::size_t value_count) {
  constexpr std::size_t stride = 9;
  if (pbe > 1 || !rho || !gradient || !values || point_count == 0 ||
      point_count > std::numeric_limits<std::size_t>::max() / stride ||
      value_count != stride * point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::size_t point = 0; point < point_count; ++point) {
    double local_rho[2]{rho[point], rho[point_count + point]};
    double local_gradient[2][3]{};
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t axis = 0; axis < 3; ++axis)
        local_gradient[spin][axis] = gradient[(spin * point_count + point) * 3 + axis];
    const auto xc = generativeqc::dft::point::evaluate(pbe != 0, local_rho, local_gradient);
    if (!xc.valid) return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    double* output = values + stride * point;
    output[0] = xc.energy;
    output[1] = xc.rho[0];
    output[2] = xc.rho[1];
    for (std::size_t spin = 0; spin < 2; ++spin)
      for (std::size_t axis = 0; axis < 3; ++axis)
        output[3 + spin * 3 + axis] = xc.gradient[spin][axis];
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_xc_point_batch_v3(std::uint32_t functional, double exchange_scale,
                                                   double correlation_scale, const double* rho,
                                                   const double* gradient, const double* tau,
                                                   std::size_t point_count, double* values,
                                                   std::size_t value_count) {
  constexpr std::size_t stride = 11;
  const auto automatic = generativeqc::dft::generated::automatic_libxc_entry(functional);
  const auto* family =
      automatic ? nullptr : generativeqc::dft::semilocal_family_metadata_from_code(functional);
  const bool scaled = exchange_scale != 1.0 || correlation_scale != 1.0;
  const bool scaling_qualified = family && generativeqc::dft::cuda_xc_capability_qualified(
                                               family->cuda_fast_paths.component_scaling);
  if (!std::isfinite(exchange_scale) || !std::isfinite(correlation_scale) || exchange_scale < 0 ||
      correlation_scale < 0 || (!family && !automatic) || (scaled && !scaling_qualified) || !rho ||
      !gradient || !tau || !values || point_count == 0 ||
      point_count > std::numeric_limits<std::size_t>::max() / stride ||
      value_count != stride * point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    if (automatic) generativeqc::dft::validate_semilocal_point_program(*automatic.program);
    for (std::size_t point = 0; point < point_count; ++point) {
      double local_rho[2]{rho[point], rho[point_count + point]};
      double local_gradient[2][3]{};
      double local_tau[2]{tau[point], tau[point_count + point]};
      for (std::size_t spin = 0; spin < 2; ++spin)
        for (std::size_t axis = 0; axis < 3; ++axis)
          local_gradient[spin][axis] = gradient[(spin * point_count + point) * 3 + axis];
      double* output = values + stride * point;
      const auto publish_gga = [&](const auto& xc) {
        output[0] = xc.energy;
        output[1] = xc.rho[0];
        output[2] = xc.rho[1];
        for (std::size_t spin = 0; spin < 2; ++spin)
          for (std::size_t axis = 0; axis < 3; ++axis)
            output[3 + spin * 3 + axis] = xc.gradient[spin][axis];
        output[9] = output[10] = 0.0;
      };
      const auto publish_mgga = [&](const auto& xc) {
        output[0] = xc.energy;
        output[1] = xc.rho[0];
        output[2] = xc.rho[1];
        for (std::size_t spin = 0; spin < 2; ++spin)
          for (std::size_t axis = 0; axis < 3; ++axis)
            output[3 + spin * 3 + axis] = xc.gradient[spin][axis];
        output[9] = xc.kinetic[0];
        output[10] = xc.kinetic[1];
      };
      if (automatic) {
        // This legacy ABI is explicitly polarized. Restricted density-work
        // consumers use v4 so they do not apply a per-spin floor to total rho.
        const auto xc = automatic.program->evaluate(local_rho, local_gradient, local_tau);
        bool finite = std::isfinite(xc.energy);
        for (double value : xc.rho) finite = finite && std::isfinite(value);
        for (double value : xc.kinetic) finite = finite && std::isfinite(value);
        for (const auto& spin_gradient : xc.gradient)
          for (double value : spin_gradient) finite = finite && std::isfinite(value);
        if (!finite) throw std::runtime_error("nonfinite automatic Libxc point result");
        publish_mgga(xc);
        continue;
      }
      switch (family->family) {
        case generativeqc::dft::SemilocalFamily::Lda: {
          const auto xc = generativeqc::dft::point::evaluate(false, local_rho, local_gradient,
                                                             exchange_scale, correlation_scale);
          if (!xc.valid) throw std::runtime_error("invalid LDA point result");
          publish_gga(xc);
          break;
        }
        case generativeqc::dft::SemilocalFamily::Pbe: {
          const auto xc = generativeqc::dft::point::evaluate(true, local_rho, local_gradient,
                                                             exchange_scale, correlation_scale);
          if (!xc.valid) throw std::runtime_error("invalid GGA point result");
          publish_gga(xc);
          break;
        }
        case generativeqc::dft::SemilocalFamily::R2scan:
          publish_mgga(
              generativeqc::dft::evaluate_r2scan_point(local_rho, local_gradient, local_tau));
          break;
        case generativeqc::dft::SemilocalFamily::B3lyp:
          publish_gga(generativeqc::dft::evaluate_b3lyp_point(local_rho, local_gradient));
          break;
        case generativeqc::dft::SemilocalFamily::Wb97mv:
          publish_mgga(
              generativeqc::dft::evaluate_wb97mv_point(local_rho, local_gradient, local_tau));
          break;
      }
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
}

generativeqc_status generativeqc_xc_point_batch_v2(std::uint32_t functional, const double* rho,
                                                   const double* gradient, const double* tau,
                                                   std::size_t point_count, double* values,
                                                   std::size_t value_count) {
  return generativeqc_xc_point_batch_v3(functional, 1.0, 1.0, rho, gradient, tau, point_count,
                                        values, value_count);
}

/** Layout-aware private stationary bridge. RKS feature transport retains two
 * equal half-density channels, but the U1 descriptor consumes their original
 * total. Duplicating total-feature derivatives makes the existing half-channel
 * pullback contract to the same restricted derivative, including native vtau/2.
 * Spin is explicit producer metadata, never inferred from equal input values.
 * Legacy domains retain their SCF's polarized-fold continuation. */
generativeqc_status generativeqc_xc_point_batch_v4(std::uint32_t functional, std::uint32_t spins,
                                                   double exchange_scale, double correlation_scale,
                                                   const double* rho, const double* gradient,
                                                   const double* tau, std::size_t point_count,
                                                   double* values, std::size_t value_count) {
  constexpr std::size_t stride = 11;
  if ((spins != 1U && spins != 2U) || !rho || !gradient || !tau || !values || !point_count ||
      point_count > std::numeric_limits<std::size_t>::max() / stride ||
      value_count != stride * point_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (spins == 2U)
    return generativeqc_xc_point_batch_v3(functional, exchange_scale, correlation_scale, rho,
                                          gradient, tau, point_count, values, value_count);
  for (std::size_t point = 0; point < point_count; ++point) {
    if (rho[point] != rho[point_count + point] || tau[point] != tau[point_count + point])
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t axis = 0; axis < 3; ++axis)
      if (gradient[point * 3 + axis] != gradient[(point_count + point) * 3 + axis])
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto automatic = generativeqc::dft::generated::automatic_libxc_entry(functional);
  if (!automatic || automatic.program->domain_version <= 4U)
    return generativeqc_xc_point_batch_v3(functional, exchange_scale, correlation_scale, rho,
                                          gradient, tau, point_count, values, value_count);
  if (exchange_scale != 1.0 || correlation_scale != 1.0)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* restricted = generativeqc::dft::generated::automatic_restricted_libxc_program(
      automatic.program->identifier);
  if (!restricted || restricted->domain_version != automatic.program->domain_version ||
      restricted->ingredient_mask != automatic.program->ingredient_mask)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  try {
    generativeqc::dft::validate_semilocal_point_program(*restricted);
    for (std::size_t point = 0; point < point_count; ++point) {
      double total_gradient[3]{};
      for (std::size_t axis = 0; axis < 3; ++axis)
        total_gradient[axis] =
            gradient[point * 3 + axis] + gradient[(point_count + point) * 3 + axis];
      const auto xc = restricted->evaluate(rho[point] + rho[point_count + point], total_gradient,
                                           tau[point] + tau[point_count + point]);
      bool finite = std::isfinite(xc.energy) && std::isfinite(xc.rho) && std::isfinite(xc.kinetic);
      for (double coefficient : xc.gradient) finite = finite && std::isfinite(coefficient);
      if (!finite) throw std::runtime_error("nonfinite restricted Libxc point result");
      double* output = values + stride * point;
      output[0] = xc.energy;
      output[1] = output[2] = xc.rho;
      for (std::size_t axis = 0; axis < 3; ++axis)
        output[3 + axis] = output[6 + axis] = xc.gradient[axis];
      output[9] = output[10] = xc.kinetic;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
}

generativeqc_status generativeqc_ks_snapshot_pt2_spin_energies_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint32_t frozen_core,
    double denominator_threshold, std::size_t budget_bytes, double* opposite_spin_energy,
    double* same_spin_energy) {
  if (!batch || !snapshot || !opposite_spin_energy || !same_spin_energy ||
      !std::isfinite(denominator_threshold) || denominator_threshold <= 0.0 || !budget_bytes)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    if (auto status = check_current(*batch, *snapshot); status != GENERATIVEQC_STATUS_SUCCESS)
      return status;
    generativeqc::methods::detail::KsDerivativeSnapshot source;
    std::string detail;
    const auto status = generativeqc::methods::detail::read_dft_derivative_state(
        *batch->plan, snapshot->index, snapshot->token, source, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      batch->context->last_detail = detail;
      return status;
    }
    const auto& state = source.state;
    const auto spins = state.identity.model.spins;
    if ((spins != 1U && spins != 2U) || state.orbitals.size() != spins ||
        state.identity.determinant.occupied.size() != spins)
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const auto nbf = state.orbitals.at(0).values.size();
    generativeqc::posthf::RawSource raw_source(source.system, nullptr);
    double os_energy = 0.0;
    double ss_energy = 0.0;
    if (spins == 1U) {
      generativeqc::hf::PhysicalReference ref;
      ref.nbf = nbf;
      ref.nocc = state.identity.determinant.occupied.at(0);
      ref.coefficients = state.orbitals.at(0).vectors;
      ref.orbital_energies = state.orbitals.at(0).values;
      ref.energy = state.components.total();
      if (frozen_core > ref.nocc) {
        generativeqc::api::set_detail_nothrow(&batch->context->last_detail,
                                              "frozen_core exceeds occupied orbital count");
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (frozen_core < ref.nocc && ref.nocc < nbf) {
        const auto corr = generativeqc::mp2::conventional_energy(
            ref, raw_source, budget_bytes, denominator_threshold, 8, false, 0, {}, frozen_core);
        os_energy = corr.opposite_spin;
        ss_energy = corr.same_spin;
      }
    } else {
      generativeqc::hf::UnrestrictedPhysicalReference ref;
      ref.nbf = nbf;
      ref.nocc = {state.identity.determinant.occupied.at(0),
                  state.identity.determinant.occupied.at(1)};
      ref.overlap = source.overlap;
      ref.hcore.assign(nbf * nbf, 0.0);
      ref.density = {state.density.at(0), state.density.at(1)};
      ref.fock = {state.fock.at(0), state.fock.at(1)};
      ref.coefficients = {state.orbitals.at(0).vectors, state.orbitals.at(1).vectors};
      ref.orbital_energies = {state.orbitals.at(0).values, state.orbitals.at(1).values};
      ref.energy = state.components.total();
      ref.source_identity.emplace(source.system);
      ref.source_charge = source.system.charge;
      ref.source_electrons = source.system.electron_count;
      ref.source_multiplicity = source.system.multiplicity;
      (void)generativeqc::mp2::validate_unrestricted_energy_input(
          ref, raw_source, denominator_threshold, frozen_core);
      generativeqc::posthf::NativeBlockProvider provider(raw_source, ref, budget_bytes, 2,
                                                         generativeqc::posthf::AOTileDomain::Shell);
      const std::array<std::array<unsigned, 2>, 3> channels{{{0, 0}, {1, 1}, {0, 1}}};
      std::array<double, 3> channel_energies{};
      for (unsigned ch = 0; ch < 3; ++ch) {
        const auto [left, right] = channels[ch];
        const auto no_l = ref.nocc[left] - frozen_core;
        const auto no_r = ref.nocc[right] - frozen_core;
        const auto nv_l = nbf - ref.nocc[left];
        const auto nv_r = nbf - ref.nocc[right];
        if (!no_l || !no_r || !nv_l || !nv_r) continue;
        // Shrink occupied tiles using the provider's complete host-memory plan so
        // every admitted block fits within budget_bytes without false OOMs.
        const auto plan_fits = [&](std::size_t tl, std::size_t tr) -> bool {
          try {
            return provider.plan({tl, nv_l, tr, nv_r}).host_bytes <= budget_bytes;
          } catch (const std::length_error&) {
            return false;
          }
        };
        std::size_t tile_l = no_l;
        std::size_t tile_r = no_r;
        while (!plan_fits(tile_l, tile_r) && (tile_l > 1 || tile_r > 1)) {
          if (tile_l >= tile_r && tile_l > 1) {
            tile_l = std::max<std::size_t>(1, tile_l / 2);
          } else {
            tile_r = std::max<std::size_t>(1, tile_r / 2);
          }
        }
        if (!plan_fits(tile_l, tile_r)) {
          throw std::length_error("UKS PT2 single occupied-pair tile exceeds memory budget");
        }

        const auto& eps_l = ref.orbital_energies[left];
        const auto& eps_r = ref.orbital_energies[right];
        double sum = 0.0;
        double comp = 0.0;
        for (std::size_t i0 = 0; i0 < no_l; i0 += tile_l) {
          const std::size_t ni = std::min(tile_l, no_l - i0);
          for (std::size_t j0 = 0; j0 < no_r; j0 += tile_r) {
            const std::size_t nj = std::min(tile_r, no_r - j0);
            generativeqc::posthf::SpinMOSlots request;
            request.spins = {left, left, right, right};
            request.slots[0].resize(ni);
            request.slots[1].resize(nv_l);
            request.slots[2].resize(nj);
            request.slots[3].resize(nv_r);
            for (std::size_t k = 0; k < ni; ++k) request.slots[0][k] = frozen_core + i0 + k;
            for (std::size_t k = 0; k < nv_l; ++k) request.slots[1][k] = ref.nocc[left] + k;
            for (std::size_t k = 0; k < nj; ++k) request.slots[2][k] = frozen_core + j0 + k;
            for (std::size_t k = 0; k < nv_r; ++k) request.slots[3][k] = ref.nocc[right] + k;
            const auto block = provider.get_spin(request);
            const auto idx = [&](std::size_t i, std::size_t a, std::size_t j, std::size_t b) {
              return ((i * nv_l + a) * nj + j) * nv_r + b;
            };
            for (std::size_t i = 0; i < ni; ++i) {
              const double ei = eps_l[frozen_core + i0 + i];
              for (std::size_t j = 0; j < nj; ++j) {
                const double eij = ei + eps_r[frozen_core + j0 + j];
                for (std::size_t a = 0; a < nv_l; ++a) {
                  const double ea = eps_l[ref.nocc[left] + a];
                  for (std::size_t b = 0; b < nv_r; ++b) {
                    const double denom = eij - ea - eps_r[ref.nocc[right] + b];
                    const double g = block[idx(i, a, j, b)];
                    double contrib = 0.0;
                    if (left == right) {
                      const double diff = g - block[idx(i, b, j, a)];
                      contrib = 0.25 * diff * diff / denom;
                    } else {
                      contrib = g * g / denom;
                    }
                    const double y = contrib - comp;
                    const double t = sum + y;
                    comp = (t - sum) - y;
                    sum = t;
                  }
                }
              }
            }
          }
        }
        channel_energies[ch] = sum;
      }
      os_energy = channel_energies[2];
      ss_energy = channel_energies[0] + channel_energies[1];
    }
    if (!std::isfinite(os_energy) || !std::isfinite(ss_energy))
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    *opposite_spin_energy = os_energy;
    *same_spin_energy = ss_energy;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::length_error& error) {
    generativeqc::api::set_detail_nothrow(&batch->context->last_detail, error.what());
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

void generativeqc_ks_snapshot_destroy_v1(generativeqc_ks_snapshot* snapshot) { delete snapshot; }
}  // extern "C"
