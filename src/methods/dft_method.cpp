#include "methods/dft_method.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "dft/ao_grid.hpp"
#include "dft/application_precision.hpp"
#include "dft/compact_range_df_policy.hpp"
#include "dft/cuda_hessian_semilocal_model.hpp"
#include "dft/cuda_ks_final_validation_policy.hpp"
#include "dft/cuda_spd_force_policy.hpp"
#include "dft/dispersion/d3_runtime.hpp"
#include "dft/dispersion/d4_runtime.hpp"
#include "dft/dispersion/gcp_r2scan3c.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"
#include "dft/dispersion/srb_gqc_rxn3c.hpp"
#include "dft/host_range_program.hpp"
#include "dft/r2scan_cuda_selection.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "generated_chg_dispersion.hpp"
#include "generated_native_range_force.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/cosx_scf.hpp"
#include "dft/dispersion/chg_cuda.hpp"
#include "dft/dispersion/gcp_cuda.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "scf/gradient/hf_gradient.hpp"
#endif
#include "dft/grid.hpp"
#include "dft/host_force_resources.hpp"
#include "dft/ks_tile_policy.hpp"
#include "dft/mixed_rsh_df_sources.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "dft/periodic_response.hpp"
#include "dft/periodic_rks.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/periodic_rks_cuda.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#endif
#include "dft/semilocal_family.hpp"
#include "dft/xc.hpp"
#include "generated_method_parameters.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/ecp.hpp"
#include "integrals/external_electrostatics.hpp"
#include "methods/batch_capabilities.hpp"
#include "methods/dft_method_owner_port.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/exact_density_response_cache.hpp"
#include "methods/execution_failure.hpp"
#include "methods/geometry.hpp"
#include "methods/ks_frontier_stability.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/ks_pt2.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/precision_facade_policy.hpp"
#include "runtime/resource_ledger.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_job_progress.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "scf/df_fock_capacity.hpp"
#include "scf/df_source_capacity.hpp"
#include "scf/df_value_storage.hpp"
#include "scf/fock_precision.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/ks_device_resources.hpp"
#include "scf/ks_direct_fock_host_capacity.hpp"
#include "scf/mean_field.hpp"
#include "scf/preliminary_guess.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/rks_cold_fock.hpp"
#include "scf/solver/root_following.hpp"
#include "scf/stationary_integral_gradient.hpp"
#include "scf/types.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/cuda_ks.hpp"
#include "dft/cuda_xc.hpp"
#include "dft/split_hybrid_cuda_selection.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "runtime/cuda_device_facts.hpp"
#include "scf/cuda/matrix_library.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda_direct_jk.hpp"
#include "scf/cuda_fock_execution.hpp"
#include "scf/cuda_one_electron_gradient.hpp"
#endif

namespace generativeqc::methods::detail {
namespace {

/** Automatic LR preparation refused before any energy was evaluated. */
struct AutomaticLrFitRefused final : std::exception {};

/** Resolve the public capacity once. Replay keeps the same reduction and
 * numeric capacity as the original fleet, independent of process settings. */
std::optional<scf::CpuPackedEriPreparation> packed_eri_request(std::uint64_t bytes) {
  if (!bytes) return {};
  if (bytes > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("CPU packed ERI budget overflows host size_t");
  return scf::CpuPackedEriPreparation{static_cast<std::size_t>(bytes)};
}

std::uint64_t next_cpu_ks_owner() {
  static std::atomic<std::uint64_t> next{1};
  auto value = next.load(std::memory_order_relaxed);
  do {
    if (value == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("CPU KS owner identity exhausted");
  } while (!next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed));
  return value;
}

Result adapt_result(scf::ScfResult native, generativeqc_backend backend,
                    bool compact_range_df_eligible = false) {
  Result result;
  result.preliminary_guess = native.preliminary_guess;
  result.energy = native.energy;
  result.convergence.iterations = native.iterations;
  result.convergence.energy_change = native.energy_change;
  result.convergence.residual_rms = native.density_rms;
  result.physical_residual_rms = native.physical_residual_rms;
  result.convergence.converged = native.converged;
  if (native.converged && native.spin_squared.has_value()) {
    result.spin_squared = native.spin_squared;
  }
  result.executed_backend = backend;
  result.fock_builds = native.fock_builds;
  result.precision = native.precision;
  result.incremental_direct_jk = native.incremental_direct_jk;
  result.precision_work = std::move(native.precision_work);
  native.dft_diagnostic.fock_builds = native.fock_builds;
  native.dft_diagnostic.initial_density_used = native.initial_density_used;
  if (native.dft_diagnostic.execution_selection)
    native.dft_diagnostic.execution_selection->compact_range_df_eligible =
        compact_range_df_eligible;
  // Move the snapshot instead of retaining another max-iteration history.
  result.ks_diagnostic = std::move(native.dft_diagnostic);
  return result;
}

/** The method's global ledger supplies the budget. Size the common direct
 * source explicitly so its standalone default cap is not a second KS limit. */
unsigned ks_direct_derivative_order(const scf::ResolvedFockBuild& strategy,
                                    generativeqc_backend backend,
                                    const NativeKsExecutionPlan& plan) noexcept {
#if GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA && strategy.backend == scf::FockBackend::Cuda) {
    const auto exact = [](const scf::FockTermSpec& term) {
      return term.present && term.approximation == scf::FockApproximation::Exact;
    };
    if (exact(strategy.spec.coulomb) || exact(strategy.spec.exchange)) {
      if (plan.user_point) return plan.user_stationary ? 1U : 0U;
      // The radial Fock inventory reserves first-order Direct storage. Its
      // recipe's callable force capability is checked separately.
      if (dft::generated::host_range_point(plan.functional)) return 1U;
      // Match the allocation-free planner. An energy-only package must not
      // retain derivative sources absent from its declared J-only inventory.
      return plan.automatic_program
                 ? dft::automatic_stationary_derivative_order(
                       ks_xc_functional_code(plan), ks_scf_domain_version(plan), plan.spin_channels)
                 : 1U;
    }
  }
#else
  (void)strategy;
  (void)backend;
  (void)plan;
#endif
  return 0;
}

/** Retain the existing generated DF response only for the semilocal CUDA J
 * domain. Hybrid/RSH/nonlocal promotion remains a separate provider contract. */
unsigned ks_fitted_derivative_order(const scf::ResolvedFockBuild& strategy,
                                    generativeqc_backend backend) noexcept {
#if GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA && strategy.backend == scf::FockBackend::Cuda &&
      strategy.spec.coulomb.present &&
      strategy.spec.coulomb.approximation == scf::FockApproximation::DensityFitted &&
      !strategy.spec.exchange.present)
    return 1;
#else
  (void)strategy;
  (void)backend;
#endif
  return 0;
}

enum class KsProviderPurpose { scf, mandatory_scf, derivative_only };

/** Keep SCF's established optional J allowance separate from a lazy force lease.
 * Derivative order alone cannot distinguish these owners: the primary SCF
 * provider also retains first-order resources for the eventual force. */
std::size_t ks_provider_bytes(const core::System& system, generativeqc_backend backend,
                              unsigned direct_derivative_order = 0,
                              KsProviderPurpose purpose = KsProviderPurpose::scf) {
#if GENERATIVEQC_HAS_CUDA
  if (backend == GENERATIVEQC_BACKEND_CUDA) {
    std::size_t primitives = 0;
    for (const auto& shell : system.shells)
      primitives = runtime::add_capacity(primitives, shell.primitives.size());
    // The lazy first-order LR owner competes with composite grid response
    // under one capacity cap. Use its known Cartesian size rather than the
    // shape-only 2*nao envelope, which can otherwise starve grid concurrency.
    // The primary provider needs its established allowance even when it also
    // owns derivatives; tightening that cap can silently evict its MD-J source.
    // A lazy exchange-only derivative lease never consumes MD-J values.
    // Reserving that optional Coulomb engine here can reject the complete
    // force before allocation, even though the bounded derivative fits. Its
    // core capacity remains charged; only SCF retains the optional J margin.
    const bool retain_through_f =
        direct_derivative_order && purpose != KsProviderPurpose::derivative_only &&
        system.basis_representation == core::kSphericalBasis &&
        std::any_of(system.shells.begin(), system.shells.end(),
                    [](const auto& shell) { return shell.angular_momentum == 3U; });
    const auto cartesian_nao =
        purpose == KsProviderPurpose::derivative_only ? molecule::cartesian_ao_count(system) : 0U;
    return scf::cuda_direct_coulomb_device_bytes(
        1, molecule::ao_count(system), system.atoms.size(), system.shells.size(), primitives,
        direct_derivative_order, purpose == KsProviderPurpose::scf, cartesian_nao,
        retain_through_f);
  }
#else
  (void)direct_derivative_order;
  (void)purpose;
#endif
  return 0;
}

/** An explicit DF envelope covers both independent radial owners. Zero keeps
 * automatic admission; never turn a small explicit half into that sentinel. */
std::size_t ks_fitted_provider_budget(const scf::ScfOptions& options,
                                      const NativeKsExecutionPlan& plan, bool long_range) {
  return ks_fitted_radial_budget(options.density_fitting_memory_budget_bytes,
                                 plan.density_fitted_range_exchange &&
                                     options.resolved_fock_build->backend == scf::FockBackend::Cuda,
                                 long_range);
}

#if GENERATIVEQC_HAS_CUDA
KsTransportDiagnostic adapt_transfers(const dft::CudaKsTransfers& value) {
  return {value.setup_h2d_bytes,
          value.density_h2d_bytes,
          value.scalar_d2h_bytes,
          value.matrix_d2h_bytes,
          value.final_state_d2h_bytes,
          value.final_state_reads,
          value.synchronizations,
          value.iterations,
          value.occupation_stabilized_proposals};
}

void add_transfers(dft::CudaKsTransfers& target, const dft::CudaKsTransfers& value) {
  const auto add = [](std::uint64_t& destination, std::uint64_t increment) {
    if (increment > std::numeric_limits<std::uint64_t>::max() - destination)
      throw std::overflow_error("CUDA KS transport counter overflow");
    destination += increment;
  };
  add(target.setup_h2d_bytes, value.setup_h2d_bytes);
  add(target.density_h2d_bytes, value.density_h2d_bytes);
  add(target.scalar_d2h_bytes, value.scalar_d2h_bytes);
  add(target.matrix_d2h_bytes, value.matrix_d2h_bytes);
  add(target.final_state_d2h_bytes, value.final_state_d2h_bytes);
  add(target.final_state_reads, value.final_state_reads);
  add(target.resident_final_validations, value.resident_final_validations);
  add(target.synchronizations, value.synchronizations);
  add(target.iterations, value.iterations);
  add(target.occupation_stabilized_proposals, value.occupation_stabilized_proposals);
}
#endif

/** Own auxiliary shells and rebind centers when a batch item moves. The source
 * owner copies the result, so descriptor/temporary system lifetimes never leak
 * into a prepared calculation. Native callers supply an already decoded System
 * without an opaque C ABI handle; that explicit source must take precedence.
 * Only omission of both forms requests the orbital basis as the fit basis. */
std::optional<core::System> ks_auxiliary_template(const generativeqc_method_descriptor& descriptor,
                                                  const core::System* native_auxiliary) {
  if (native_auxiliary != nullptr) return *native_auxiliary;
  if (descriptor.density_fitting_auxiliary_basis)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "auxiliary basis must be resolved at the API boundary");
  return std::nullopt;
}

void validate_ks_auxiliary_geometry(const core::System& system,
                                    const std::optional<core::System>& auxiliary) {
  if (!auxiliary) return;
  if (auxiliary->atoms.size() != system.atoms.size())
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DFT auxiliary basis atom count differs");
  for (std::size_t i = 0; i < system.atoms.size(); ++i)
    if (auxiliary->atoms[i].atomic_number != system.atoms[i].atomic_number ||
        auxiliary->atoms[i].position != system.atoms[i].position)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "DFT auxiliary basis must share the initial system geometry");
}

std::optional<core::System> ks_auxiliary_for_system(const core::System& system,
                                                    std::optional<core::System> auxiliary) {
  if (!auxiliary) return auxiliary;
  if (auxiliary->atoms.size() != system.atoms.size())
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DFT auxiliary basis atom count differs");
  for (std::size_t i = 0; i < system.atoms.size(); ++i) {
    if (auxiliary->atoms[i].atomic_number != system.atoms[i].atomic_number)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "DFT auxiliary basis atom ordering differs");
    auxiliary->atoms[i].position = system.atoms[i].position;
  }
  return auxiliary;
}

/** Backend selection must precede materialization: constructing the reference
 * grid and then uploading it hides cubic host work in CUDA preparation. */
dft::MolecularGrid ks_molecular_grid(const core::System& system, dft::GridSpec spec,
                                     generativeqc_backend backend, int device, bool retain_device) {
  if (backend == GENERATIVEQC_BACKEND_CUDA) {
#if GENERATIVEQC_HAS_CUDA
    return dft::MolecularGrid::from_cuda(system, spec, device, retain_device);
#else
    throw std::runtime_error("CUDA quadrature is unavailable in this build");
#endif
  }
  return dft::MolecularGrid(system, spec);
}

scf::FockOccupiedProjectionReservation ks_fitted_projection_reservation(
    const core::System& system, const NativeKsExecutionPlan& execution_plan,
    const scf::ResolvedFockBuild& strategy) {
  // This method owns an integer restricted determinant. Fixed-density Fock
  // callers do not acquire this promise from the same dimensions or system.
  const auto& spec = strategy.spec;
  // Each radial owner reserves its own B/U storage against remaining capacity.
  // Both consume the method's determinant, but never borrow each other's metric
  // or transformed integrals. Arbitrary-density callers retain bounded panels.
  const bool full_range = spec.coulomb.present &&
                          spec.coulomb.approximation == scf::FockApproximation::DensityFitted &&
                          spec.exchange.op == scf::FockOperator::FullRange;
  const bool fitted_range = !spec.coulomb.present &&
                            spec.exchange.op == scf::FockOperator::LongRange &&
                            spec.exchange.omega > 0.0;
  const bool restricted_match =
      execution_plan.spin_channels == 1 && spec.spin == scf::FockSpin::Restricted;
  const bool unrestricted_match =
      execution_plan.spin_channels == 2 && spec.spin == scf::FockSpin::Unrestricted;
  if ((!restricted_match && !unrestricted_match) || strategy.backend != scf::FockBackend::Cuda ||
      spec.derivative_order != 0 || !spec.exchange.present ||
      spec.exchange.approximation != scf::FockApproximation::DensityFitted ||
      (!full_range && !fitted_range))
    return {};
  const auto [alpha, beta] = scf::initial_guess::spin_occupations(system);
  const auto max_occ = std::max(alpha, beta);
  if (restricted_match) {
    if (system.electron_count <= 0 || !alpha || alpha != beta || system.multiplicity != 1 ||
        alpha > molecule::ao_count(system))
      throw std::invalid_argument(
          "KS projection reservation requires valid restricted occupations");
    return {alpha};
  }
  // Unrestricted SCF evaluates alpha and beta occupied-MO DF exchange
  // sequentially in the same bounded U scratch; reserve max(n_alpha, n_beta)
  // so open-shell radicals and transition-metal UKS use resident packed U.
  if (system.electron_count <= 0 || !max_occ || max_occ > molecule::ao_count(system))
    throw std::invalid_argument(
        "KS projection reservation requires valid unrestricted occupations");
  return {0, max_occ};
}

#if GENERATIVEQC_HAS_CUDA
bool cuda_rsh_provider_compatible(const scf::PreparedFockPlan& provider,
                                  const scf::ResolvedFockBuild& correction,
                                  const scf::PreparedFockPlan* range_provider) noexcept {
  const auto& primary = provider.strategy();
  const auto& primary_spec = primary.spec;
  const auto& correction_spec = correction.spec;
  const auto primary_binding = scf::prepared_cuda_fock_binding(provider);
  const bool correction_compatible =
      correction.backend == scf::FockBackend::Cuda && correction_spec.spin == primary_spec.spin &&
      correction_spec.derivative_order == 0 && !correction_spec.coulomb.present &&
      correction_spec.exchange.present &&
      (correction_spec.exchange.approximation == scf::FockApproximation::Exact ||
       (correction_spec.exchange.approximation == scf::FockApproximation::DensityFitted &&
        primary_spec.coulomb.approximation == scf::FockApproximation::DensityFitted &&
        correction.metric_relative_threshold == primary.metric_relative_threshold)) &&
      correction_spec.exchange.op == scf::FockOperator::LongRange &&
      std::isfinite(correction_spec.exchange.omega) && correction_spec.exchange.omega > 0.0 &&
      std::isfinite(correction_spec.exchange.coefficient) &&
      correction.screening_tolerance == primary.screening_tolerance;
  if (!primary_binding || primary.backend != scf::FockBackend::Cuda ||
      primary_spec.derivative_order != 0 || !primary_spec.coulomb.present ||
      primary_spec.coulomb.coefficient != 1.0 ||
      primary_spec.coulomb.op != scf::FockOperator::FullRange ||
      primary_spec.coulomb.omega != 0.0 || !correction_compatible)
    return false;

  const bool fitted_primary =
      primary_spec.coulomb.approximation == scf::FockApproximation::DensityFitted &&
      (!primary_spec.exchange.present ||
       (primary_spec.exchange.approximation == scf::FockApproximation::DensityFitted &&
        primary_spec.exchange.op == scf::FockOperator::FullRange &&
        primary_spec.exchange.omega == 0.0));
  if (fitted_primary) {
    if (!range_provider || range_provider->strategy() != correction ||
        !range_provider->matches_system(provider.system()))
      return false;
    const auto range_binding = scf::prepared_cuda_fock_binding(*range_provider);
    return range_binding && range_binding.device_id == primary_binding.device_id &&
           range_binding.nbf == primary_binding.nbf;
  }

  const bool exact_primary =
      primary_spec.coulomb.approximation == scf::FockApproximation::Exact &&
      (!primary_spec.exchange.present ||
       (primary_spec.exchange.approximation == scf::FockApproximation::Exact &&
        primary_spec.exchange.op == scf::FockOperator::FullRange &&
        primary_spec.exchange.omega == 0.0));
  return exact_primary && range_provider == nullptr;
}
#endif

/** One immutable CUDA admission rule for metadata and complete force consumers.
 * Availability is deliberately context-specific, not a method-global force bit.
 * Optional compiled bindings, precise Fock coefficients, representation and
 * FP64 final states are prerequisites. Strict-density AUTO may narrow the
 * gradient; budget-Fock AUTO reuses only the FP64 force body. Neither route
 * weakens the final token checks; other contexts retain their consumer. */
const dft::CudaStationaryBinding* native_cuda_stationary_binding(
    const NativeKsExecutionPlan& execution_plan, const scf::ScfOptions& options,
    const dft::GridSpec& grid, bool all_electron, std::size_t maximum_angular, std::size_t aos,
    std::size_t atoms, bool qualify_through_d = false,
    std::optional<core::BasisRepresentation> representation = std::nullopt) noexcept {
  const auto* catalog_recipe = dft::generated::host_range_point(execution_plan.functional);
  // Automatic Libxc semilocal/global-hybrid and custom user point programs
  // supply feature derivatives only. They share the qualified stationary
  // Automatic point programs share the same orthogonal CUDA AO/partition
  // geometry, ECP one-electron, and Direct/DF integral owners: Direct forces
  // admit Cartesian and spherical orbital shells through f (all-electron) or
  // through d (scalar ECP), and explicit CUDA DF admits Cartesian or spherical
  // through f (all-electron or scalar ECP with an ECP-free auxiliary). User
  // expressions and range/VV10 catalog recipes keep their all-electron /
  // recipe-specific contracts.
  const bool automatic_point =
      static_cast<bool>(execution_plan.automatic_program) && !catalog_recipe;
  const bool automatic_fitted =
      automatic_point && options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA;
  const bool automatic_f_direct = all_electron && automatic_point &&
                                  options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE;
  const auto point_angular_limit = (automatic_fitted || automatic_f_direct) ? 3U : 2U;
  // Direct all-electron host-range catalog recipes (e.g. WB97X RKS/UKS,
  // WB97X-V, CAM-B3LYP, WB97, B97M-V) share the exact same through-f Direct
  // RSH/full-range integral derivatives and AO/partition pullback across both
  // spins and representations. Density-fitted WB97X remains scoped to
  // spherical uncorrected WB97X RKS through d shells.
  const bool wb97x_rks = ks_is_wb97x_rks(execution_plan);
  const bool spherical_wb97x_rks = wb97x_rks && representation == core::kSphericalBasis;
  const bool fitted_wb97x_rks = options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
                                (spherical_wb97x_rks || (wb97x_rks && !atoms && !aos));
  const auto catalog_angular_limit =
      options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE
          ? 3U
          : (spherical_wb97x_rks ? 2U : 1U);
  const bool requires_all_electron = catalog_recipe != nullptr || execution_plan.user_point;
  if ((execution_plan.automatic_program || catalog_recipe) &&
      ((requires_all_electron && !all_electron) ||
       (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && !fitted_wb97x_rks &&
        !automatic_fitted) ||
       maximum_angular > (catalog_recipe ? catalog_angular_limit : point_angular_limit) ||
       (options.precision_mode != GENERATIVEQC_PRECISION_FP64 &&
        !(fitted_wb97x_rks && options.precision_mode == GENERATIVEQC_PRECISION_AUTO &&
          options.application_precision_budget[0] <= 0.0)) ||
       options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused))
    return {};
  const bool application =
      dft::admit_stationary_force_controls(options.energy_tolerance, options.density_tolerance,
                                           options.screening_tolerance, false) &&
      dft::admit_application_gradient(options.application_precision_budget, aos, atoms,
                                      maximum_angular, execution_plan.spin_channels == 1);
  const bool budget_force =
      options.precision_mode == GENERATIVEQC_PRECISION_AUTO && options.resolved_fock_build &&
      dft::admit_stationary_force_controls(options.energy_tolerance, options.density_tolerance,
                                           options.screening_tolerance, true) &&
      dft::admit_application_fock(
          options.application_precision_budget, aos, atoms, maximum_angular,
          execution_plan.spin_channels == 1 &&
              options.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused,
          all_electron,
          scf::cuda_fock_precision_capabilities(*options.resolved_fock_build).coulomb) &&
      dft::admit_native_stationary_gradient_shape(aos, atoms, maximum_angular,
                                                  execution_plan.spin_channels == 1);
  // Restricted non-VV10 DF RSHs in Fast/application-budget mode close in
  // strict FP64 with strict DF J/K and therefore retain the native CUDA
  // stationary force consumer without falling back to Python gradient setup.
  const bool fitted_rsh_budget_force =
      options.precision_mode == GENERATIVEQC_PRECISION_AUTO &&
      options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
      execution_plan.range_exchange && !execution_plan.nonlocal_correlation &&
      execution_plan.spin_channels == 1 && all_electron &&
      options.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused &&
      dft::admit_stationary_force_controls(options.energy_tolerance, options.density_tolerance,
                                           options.screening_tolerance, true) &&
      dft::admit_application_df_xc_budget(options.application_precision_budget, true) &&
      aos >= 24 && aos <= 1200 && atoms >= 2 && atoms <= 96 && maximum_angular <= 2;
  const bool composite = execution_plan.range_exchange || execution_plan.nonlocal_correlation;
  const auto exact = options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE;
  const auto functional = ks_xc_functional_code(execution_plan);
  auto work_domain = ks_scf_domain_version(execution_plan);
  const bool revised_nonlocal =
      execution_plan.nonlocal_correlation && !execution_plan.range_exchange &&
      dft::r2scan_rvv10_model_matches(
          execution_plan.semilocal_family, execution_plan.nonlocal_parameters,
          options.semilocal_exchange_scale, options.semilocal_correlation_scale,
          execution_plan.full_range_exchange != 0);
  const bool r2scan_variational =
      functional == dft::semilocal_family_code(dft::SemilocalFamily::R2scan) &&
      options.resolved_fock_build && !options.resolved_fock_build->spec.exchange.present &&
      (!composite || revised_nonlocal) &&
      dft::use_cuda_r2scan_variational(options, grid, maximum_angular);
  if (revised_nonlocal && !r2scan_variational) return {};
  if (r2scan_variational) work_domain = dft::kCudaR2scanVariationalDomain;
#if GENERATIVEQC_HAS_CUDA
  const bool split_ecp_angular_ok =
      all_electron ||
      (representation && *representation == core::kSphericalBasis ? maximum_angular <= 3U
                                                                  : maximum_angular <= 1U);
  if (!composite && options.resolved_fock_build && split_ecp_angular_ok &&
      dft::use_cuda_split_hybrid_variational(functional, options, *options.resolved_fock_build,
                                             execution_plan.spin_channels, grid, maximum_angular))
    work_domain = dft::cuda_split_hybrid_variational_domain(functional);
#endif
  // FP64 derivatives use the same emitted AO/partition pullback for every
  // linked profile and both spins. Size-dependent optimized schedules remain
  // provider choices; checked capacities, rather than oracle fixture sizes,
  // determine whether the complete owner fits. Exact Direct remains through-d
  // for scalar ECP bases; every all-electron, device-fused, strict-FP64 (or
  // strict-closing AUTO on non-automatic models) Cartesian or spherical f-shell
  // Direct model shares the linked through-f Direct shell derivative source,
  // independently of functional family, spin, hybrid fraction, or geometry-only
  // dispersion. Catalog range/VV10 recipes keep their own envelope above.
  // Ordinary AUTO without an application precision budget always closes with a
  // strict FP64 physical Fock; native_cuda_stationary_gradient_once verifies
  // expected.strict_physical_fock before borrowing device state.
  const bool auto_strict = options.precision_mode == GENERATIVEQC_PRECISION_AUTO &&
                           options.application_precision_budget[0] <= 0.0;
  const bool exact_f =
      exact && all_electron && maximum_angular == 3 &&
      !execution_plan.density_fitted_range_exchange &&
      options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
      (options.precision_mode == GENERATIVEQC_PRECISION_FP64 ||
       (auto_strict && !automatic_point && !catalog_recipe)) &&
      options.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused;
  const auto maximum_direct_angular = exact && !exact_f ? 2U : 3U;
  if ((!r2scan_variational && maximum_angular > maximum_direct_angular) ||
      grid.partition_iterations != 3 ||
      (options.precision_mode != GENERATIVEQC_PRECISION_FP64 && !auto_strict && !application &&
       !budget_force && !fitted_rsh_budget_force) ||
      !options.resolved_fock_build ||
      options.resolved_fock_build->backend != scf::FockBackend::Cuda)
    return {};
  const bool native_range_only =
      execution_plan.range_exchange && !execution_plan.nonlocal_correlation &&
      dft::semilocal_family_metadata(execution_plan.semilocal_family).range_omega > 0.0;
  if (composite &&
      ((!catalog_recipe && ((!execution_plan.range_exchange && !revised_nonlocal) ||
                            (!execution_plan.nonlocal_correlation && !native_range_only))) ||
       (options.precision_mode != GENERATIVEQC_PRECISION_FP64 && !auto_strict &&
        !fitted_rsh_budget_force) ||
       options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused ||
       (options.nonlocal_grid_spec && options.nonlocal_grid_spec->partition_iterations != 3)))
    return {};
  const auto& spec = options.resolved_fock_build->spec;
  const auto approximation =
      exact ? scf::FockApproximation::Exact : scf::FockApproximation::DensityFitted;
  const auto admitted_term = [approximation](const scf::FockTermSpec& term) {
    return !term.present || (term.approximation == approximation &&
                             term.op == scf::FockOperator::FullRange && term.omega == 0.0);
  };
  if (spec.derivative_order != 0 || !spec.coulomb.present || spec.coulomb.coefficient != 1.0 ||
      !admitted_term(spec.coulomb) || !admitted_term(spec.exchange) ||
      execution_plan.spin_channels != (spec.spin == scf::FockSpin::Restricted ? 1u : 2u))
    return {};
  // Convert the authenticated Fock density convention back to the MethodIR
  // energy weight before matching the generated complete model contract.
  const double exchange =
      spec.exchange.present
          ? -spec.exchange.coefficient * (execution_plan.spin_channels == 1 ? 2.0 : 1.0)
          : 0.0;
  const dft::CudaStationaryModel model{
      functional,
      work_domain,
      execution_plan.spin_channels,
      grid.partition_iterations,
      options.semilocal_exchange_scale,
      options.semilocal_correlation_scale,
      composite ? 0.0 : exchange,
      composite ? execution_plan.short_range_exchange : 0.0,
      composite ? execution_plan.long_range_exchange : 0.0,
      composite ? execution_plan.range_omega : 0.0,
      execution_plan.nonlocal_correlation ? execution_plan.nonlocal_parameters.b : 0.0,
      execution_plan.nonlocal_correlation ? execution_plan.nonlocal_parameters.c : 0.0,
      execution_plan.nonlocal_correlation ? execution_plan.nonlocal_parameters.coefficient : 0.0,
      execution_plan.nonlocal_correlation ? execution_plan.nonlocal_parameters.variant
                                          : dft::nlc::Vv10Variant::vv10};
  if (composite && exchange != execution_plan.short_range_exchange) return {};
  const auto* binding = execution_plan.user_point ? execution_plan.user_stationary.get()
                                                  : dft::cuda_stationary_binding(model);
  if (binding && binding->model != model) return {};
  if (application &&
      (!binding ||
       !dft::application_gradient_qualification(
           *binding, options.application_precision_budget, aos, atoms, maximum_angular,
           {options.energy_tolerance, options.density_tolerance, options.screening_tolerance})))
    return {};
  return binding;
}

/** Reserve the counted native CUDA owners before constructing any fleet item.
 * The initial domain is strict all-electron s/p PBE/PBE0 Direct/DF, without
 * preliminary guesses. Individual D4 owners use the same allocator-owned
 * capacity query as preparation, including qualified Direct d-shell contexts.
 * Budget-bearing FP64 owners share this bound only when their selected force
 * consumer is also FP64; mixed derivative scratch retains bounded admission.
 * D3/gCP remain outside this promise. Unsupported configurations
 * and insufficient caps retain the incumbent admission path. This is a numeric
 * and declared-provider bound, not a CUDA-context/opaque-runtime measurement.
 */
#if GENERATIVEQC_HAS_CUDA
/** Use the same resolved full-range DF capacity for both resource ledgers. */
scf::PreparedFockDeviceCapacity ks_fitted_provider_capacity(const core::System& orbital,
                                                            const core::System* auxiliary,
                                                            const scf::ScfOptions& options,
                                                            const NativeKsExecutionPlan& plan) {
  const auto& strategy = *options.resolved_fock_build;
  return scf::prepared_fock_device_capacity(
      orbital, auxiliary, strategy, ks_fitted_provider_budget(options, plan, false), 0, 1,
      ks_fitted_projection_reservation(orbital, plan, strategy));
}
#endif

std::unique_ptr<runtime::DeviceCapacityReservation> ks_device_capacity_reservation(
    const std::vector<core::System>& systems, const NativeKsExecutionPlan& execution_plan,
    const scf::ScfOptions& options, const dft::GridSpec& grid, generativeqc_backend backend,
    const std::optional<core::System>& auxiliary) {
#if GENERATIVEQC_HAS_CUDA
  const auto ledger = runtime::active_device_resource_ledger;
  if (!ledger || ledger->admission != runtime::DeviceResourceAdmission::NumericCap ||
      backend != GENERATIVEQC_BACKEND_CUDA || systems.empty() ||
      execution_plan.semilocal_family != dft::SemilocalFamily::Pbe ||
      execution_plan.automatic_program || execution_plan.generated_split_hybrid ||
      execution_plan.range_exchange || execution_plan.nonlocal_correlation ||
      (execution_plan.dispersion.kind && execution_plan.dispersion.kind != 3) ||
      execution_plan.dispersion.composite_profile || options.preliminary_guess ||
      options.nonlocal_grid_spec || options.precision_mode != GENERATIVEQC_PRECISION_FP64 ||
      options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused ||
      options.incremental_direct_jk || !options.resolved_fock_build ||
      std::any_of(systems.begin(), systems.end(),
                  [](const auto& s) { return s.external_electrostatics.active(); }) ||
      std::getenv("GENERATIVEQC_EXPERIMENTAL_PBE_POINT_FP32") ||
      std::getenv("GENERATIVEQC_EXPERIMENTAL_PBE_POINT_KEEP_DIIS"))
    return {};
  const auto& strategy = *options.resolved_fock_build;
  const auto approximation = strategy.spec.coulomb.approximation;
  if (!strategy.spec.coulomb.present || (approximation != scf::FockApproximation::Exact &&
                                         approximation != scf::FockApproximation::DensityFitted))
    return {};
  for (const auto* term : {&strategy.spec.coulomb, &strategy.spec.exchange})
    if (term->present && (term->approximation != approximation ||
                          term->op != scf::FockOperator::FullRange || term->omega != 0))
      return {};
  const unsigned capacity_angular =
      approximation == scf::FockApproximation::Exact &&
              (execution_plan.d4_correction || execution_plan.dispersion.kind == 3)
          ? 2U
          : 1U;
  scf::CudaKsDeviceFleetResources fleet;
  std::size_t correction_bytes = 0;
  for (const auto& system : systems) {
    if (!system.ecp_terms.empty() ||
        std::any_of(system.atoms.begin(), system.atoms.end(),
                    [](const auto& atom) { return atom.ecp_core != 0; }) ||
        std::any_of(system.shells.begin(), system.shells.end(),
                    [capacity_angular](const auto& shell) {
                      return shell.angular_momentum > capacity_angular;
                    }))
      return {};
    const auto n = molecule::ao_count(system), cart = molecule::cartesian_ao_count(system);
    const auto atoms = system.atoms.size(), shells = system.shells.size();
    if (execution_plan.d4_correction || execution_plan.dispersion.kind == 3) {
      // Each KS item retains a separate D4 owner, including its tables and
      // force workspace. Geometry replacement destroys it before rebuilding,
      // so the full retained sum also protects later items and force replays.
      const auto correction = dft::dispersion::d4_resource_usage(
          backend, 1, atoms, atoms, std::numeric_limits<std::uint64_t>::max());
      correction_bytes = runtime::size_add(correction_bytes, correction.device_bytes);
    }
    std::size_t primitives = 0, angular = 0;
    for (const auto& shell : system.shells) {
      primitives = runtime::size_add(primitives, shell.primitives.size());
      angular = std::max(angular, std::size_t{shell.angular_momentum});
    }
    const auto* binding = native_cuda_stationary_binding(
        execution_plan, options, grid, true, angular, n, atoms, false, system.basis_representation);
    if (binding &&
        dft::application_gradient_qualification(
            *binding, options.application_precision_budget, n, atoms, angular,
            {options.energy_tolerance, options.density_tolerance, options.screening_tolerance}))
      return {};
    const auto points = dft::grid_point_count(system, grid);
    const auto direct =
        approximation == scf::FockApproximation::Exact
            ? ks_provider_bytes(system, backend,
                                ks_direct_derivative_order(strategy, backend, execution_plan),
                                KsProviderPurpose::mandatory_scf)
            : 0;
    const auto aux = ks_auxiliary_for_system(system, auxiliary);
    const auto fock =
        approximation == scf::FockApproximation::DensityFitted
            ? ks_fitted_provider_capacity(system, aux ? &*aux : nullptr, options, execution_plan)
            : scf::prepared_fock_device_capacity(
                  system, aux ? &*aux : nullptr, strategy,
                  direct ? direct : ks_fitted_provider_budget(options, execution_plan, false),
                  direct, 0U, ks_fitted_projection_reservation(system, execution_plan, strategy));
    const auto xc = dft::cuda_xc_layout_shape(
        atoms, primitives, n, points, ks_xc_functional_code(execution_plan),
        execution_plan.spin_channels == 2, options.xc_tile_points, false,
        dft::CudaXcAoPrecision::Fp64, options.semilocal_exchange_scale,
        options.semilocal_correlation_scale, true);
    std::size_t stationary = 0;
    if (approximation == scf::FockApproximation::Exact) {
      if (!binding) return {};
      const auto force = dft::cuda_stationary_capacity(*binding, atoms, n, primitives, points,
                                                       options.stationary_tile_points(), false);
      stationary = std::max(force.minimum_device_bytes, force.cached_device_bytes);
    }
    const auto state = dft::cuda_ks_rebuild_state_bytes(
        n, execution_plan.spin_channels, options.diis_history, strategy.spec.exchange.present);
    fleet.append({cart, atoms, shells, primitives, state,
                  runtime::size_add(xc.device_bytes, dft::cuda_resident_grid_bytes(points, atoms)),
                  fock.retained_response_bytes, dft::cuda_quadrature_bytes(atoms, points),
                  scf::cuda_execution::MatrixLibraryOwner::provider_allowance(static_cast<int>(n)),
                  0, true, stationary, stationary, fock.setup_bytes,
                  scf::cuda_ks_one_electron_capacity(cart, atoms, shells, primitives, true)});
  }
  return runtime::DeviceCapacityReservation::try_create(
      ledger, runtime::size_add(fleet.inventory()[8], correction_bytes),
      approximation == scf::FockApproximation::Exact && correction_bytes != 0);
#else
  (void)systems;
  (void)execution_plan;
  (void)options;
  (void)grid;
  (void)backend;
  (void)auxiliary;
  return {};
#endif
}

bool compact_range_df_workload(const core::System& orbital, const core::System* auxiliary,
                               const scf::ScfOptions& options, const NativeKsExecutionPlan& plan,
                               generativeqc_backend backend,
                               const runtime::DeviceCapacityReservation* capacity, bool singleton) {
  if (!singleton || backend != GENERATIVEQC_BACKEND_CUDA ||
      options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA ||
      options.precision_mode != GENERATIVEQC_PRECISION_FP64 || plan.spin_channels != 1 ||
      plan.cosx_v1 || !auxiliary || !options.resolved_fock_build || !plan.range_exchange ||
      plan.range_omega <= 0.0 || !plan.density_fitted_range_exchange || plan.nonlocal_correlation)
    return false;
  const auto maximum_angular = [](const core::System& system) {
    std::size_t maximum{};
    for (const auto& shell : system.shells)
      maximum = std::max(maximum, std::size_t{shell.angular_momentum});
    return maximum;
  };
  const auto full_fit = [](const scf::FockTermSpec& term) {
    return term.present && term.approximation == scf::FockApproximation::DensityFitted &&
           term.op == scf::FockOperator::FullRange && term.omega == 0.0;
  };
  const auto& spec = options.resolved_fock_build->spec;
  return dft::compact_range_df(
      {spec.spin == scf::FockSpin::Restricted,
       orbital.basis_representation == GENERATIVEQC_BASIS_SPHERICAL &&
           auxiliary->basis_representation == GENERATIVEQC_BASIS_SPHERICAL &&
           dft::compact_range_df_all_electron(orbital) &&
           dft::compact_range_df_all_electron(*auxiliary),
       full_fit(spec.coulomb) && full_fit(spec.exchange), false,
       dft::compact_range_df_resource_contract(
           scf::requested_df_pair_storage_request() != scf::DfPairStorageRequest::Automatic,
           capacity || runtime::active_device_resource_ledger,
           options.reference_memory_budget_bytes, options.density_fitting_memory_budget_bytes),
       molecule::ao_count(orbital), molecule::ao_count(*auxiliary), maximum_angular(orbital),
       maximum_angular(*auxiliary)});
}

#if GENERATIVEQC_HAS_CUDA
bool compact_range_df_packing_fits(const core::System& orbital, const core::System* auxiliary,
                                   const scf::ScfOptions& options,
                                   const NativeKsExecutionPlan& plan, const dft::GridSpec& grid,
                                   generativeqc_backend backend, int device) {
  std::size_t maximum_angular{};
  for (const auto& shell : orbital.shells)
    maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
  if (!native_cuda_stationary_binding(plan, options, grid, true, maximum_angular,
                                      molecule::ao_count(orbital), orbital.atoms.size(), false,
                                      orbital.basis_representation))
    return false;
  const auto fitted = ks_fitted_provider_capacity(orbital, auxiliary, options, plan);
  const auto df_peak = std::max(fitted.retained_response_bytes, fitted.setup_bytes);
  const auto exact_peak = ks_provider_bytes(orbital, backend, 1U);
  const auto live = scf::cuda_density_fitting_memory_info(device);
  const auto reserve = std::max<std::size_t>(1ULL << 30, live.total_bytes / 8);
  const auto correction_peak = std::max(df_peak, exact_peak);
  const bool fits = live.available && scf::compact_ks_packing_quote(live.free_bytes, reserve,
                                                                    df_peak, correction_peak);
  runtime::df_progress::Scope quote("ks_packed_owner_group");
  runtime::df_progress::number("owner_group_available_bytes", live.free_bytes);
  runtime::df_progress::number("owner_group_reserve_bytes", reserve);
  runtime::df_progress::number("owner_group_primary_bytes", df_peak);
  runtime::df_progress::number("owner_group_correction_bytes", correction_peak);
  runtime::df_progress::number("owner_group_admitted", fits);
  quote.finish();
  return fits;
}
#endif

/** Retained scientific state for one item. Execution policy belongs to
 * KsPreparedBatch for both public single calculations and ragged batches. */
class KsPreparedState final : public KsSingleOwnerPort {
 public:
  KsPreparedState(Capabilities capabilities, core::System system,
                  NativeKsExecutionPlan execution_plan, scf::ScfOptions options, dft::GridSpec grid,
                  generativeqc_backend backend, int device,
                  const std::optional<core::System>& auxiliary,
                  const runtime::DeviceCapacityReservation* capacity,
                  std::optional<scf::CpuPackedEriPreparation> packed_eri,
                  std::optional<scf::CpuShellEriPreparation> shell_eri, bool initial_geometry,
                  bool singleton)
      : capabilities_(capabilities),
        system_(std::move(system)),
        execution_plan_(execution_plan),
        options_(std::move(options)),
        backend_(backend),
        capacity_(capacity),
        device_id_(device),
#if GENERATIVEQC_HAS_CUDA
        cosx_(execution_plan.cosx_v1
                  ? std::make_unique<dft::PreparedCosxFockPlan>(
                        system_, auxiliary ? &*auxiliary : nullptr, *options_.resolved_fock_build,
                        16, device, options_.density_fitting_memory_budget_bytes)
                  : nullptr),
#endif
        compact_range_df_(compact_range_df_workload(system_, auxiliary ? &*auxiliary : nullptr,
                                                    options_, execution_plan_, backend_, capacity,
                                                    singleton)),
#if GENERATIVEQC_HAS_CUDA
        compact_df_packing_(compact_range_df_ && initial_geometry &&
                            compact_range_df_packing_fits(system_, &*auxiliary, options_,
                                                          execution_plan_, grid, backend_, device)),
#endif
        ordinary_fock_(
            execution_plan.cosx_v1
                ? nullptr
                : std::make_unique<scf::PreparedFockPlan>(
                      system_, auxiliary ? &*auxiliary : nullptr, *options_.resolved_fock_build,
                      device,
                      options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE
                          ? ks_provider_bytes(
                                system_, backend,
                                ks_direct_derivative_order(*options_.resolved_fock_build, backend,
                                                           execution_plan_))
                          : ks_fitted_provider_budget(options_, execution_plan_, false),
                      options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE
                          ? ks_direct_derivative_order(*options_.resolved_fock_build, backend,
                                                       execution_plan_)
                          : 0U,
                      options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE ||
                              (execution_plan_.automatic_program &&
                               backend == GENERATIVEQC_BACKEND_CUDA &&
                               !execution_plan_.density_fitted_range_exchange &&
                               !ks_is_wb97x_rks(execution_plan_) &&
                               (dft::generated::host_range_point(execution_plan_.functional) !=
                                    nullptr ||
                                !(execution_plan_.user_point
                                      ? static_cast<bool>(execution_plan_.user_stationary)
                                      : dft::automatic_stationary_derivative_order(
                                            ks_xc_functional_code(execution_plan_),
                                            ks_scf_domain_version(execution_plan_),
                                            execution_plan_.spin_channels) != 0)))
                          ? 0U
                          : 1U,
                      ks_fitted_projection_reservation(system_, execution_plan_,
                                                       *options_.resolved_fock_build),
                      packed_eri, shell_eri, nullptr,
                      compact_df_packing_ ? scf::DfCompactKsPackedRank::Full
                                          : scf::DfCompactKsPackedRank::Inactive)),
        fock_(ordinary_fock_ ? *ordinary_fock_
#if GENERATIVEQC_HAS_CUDA
              : cosx_ ? cosx_->coulomb_plan()
#endif
                      : throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                          "CUDA COSX is not linked")),
        basis_(system_),
        grid_(ks_molecular_grid(
            system_, grid, backend_, device,
            !execution_plan_.cosx_v1 && options_.xc_execution_schedule ==
                                            scf::ScfOptions::XcExecutionSchedule::DeviceFused)) {
#if GENERATIVEQC_HAS_CUDA
    if (cosx_) {
      if (!fock_.density_fitting_response_valid())
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "COSX-v1 RI-J metric is not admitted for analytic response");
      options_.retain_ks_state = true;
      options_.certify_ks_export = true;
      options_.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::HostUnfused;
      return;
    }
#endif
    if (options_.nonlocal_grid_spec && *options_.nonlocal_grid_spec != grid_.spec()) {
      nonlocal_grid_ = std::make_unique<dft::MolecularGrid>(ks_molecular_grid(
          system_, *options_.nonlocal_grid_spec, backend_, device,
          options_.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused));
      options_.nonlocal_grid = nonlocal_grid_.get();
    }
    scf::initial_guess::resolve_automatic_preliminary_guess(system_, fock_.strategy(), options_);
    options_.retain_ks_state = backend_ != GENERATIVEQC_BACKEND_CUDA && options_.certify_ks_export;
    options_.certify_ks_export = options_.retain_ks_state;
    if (execution_plan_.range_exchange) prepare_range_exchange(device, initial_geometry);
#if GENERATIVEQC_HAS_CUDA
    if (backend_ == GENERATIVEQC_BACKEND_CUDA && execution_plan_.range_exchange &&
        (!range_strategy_ ||
         !cuda_rsh_provider_compatible(fock_, *range_strategy_, range_correction_.get())))
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "CUDA range-separated KS requires compatible primary and Direct LR providers");
#endif
    if (execution_plan_.nonlocal_correlation) prepare_nonlocal(device);
    // Mandatory dispersion owners precede optional CUDA XC/nonlocal caches.
    // Without a shared capacity ledger, allocating the frozen-potential anchor
    // first could consume memory required by the requested physical method.
    if (execution_plan_.d4_correction || execution_plan_.dispersion.kind == 3) prepare_d4(device);
    if (execution_plan_.dispersion.kind == 1 || execution_plan_.dispersion.kind == 2)
      prepare_d3(device);
    if (execution_plan_.dispersion.kind == 4) prepare_chg(device);
#if GENERATIVEQC_HAS_CUDA
    if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      const auto& metadata = dft::semilocal_family_metadata(execution_plan_.semilocal_family);
      if (execution_plan_.nonlocal_correlation &&
          options_.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "public CUDA nonlocal KS requires device-fused XC/nonlocal execution");
      const auto* range = range_strategy_ ? &*range_strategy_ : nullptr;
      // Only the two admitted complete CUDA compositions use this owner.
      const auto domain = execution_plan_.nonlocal_correlation
                              ? dft::nlc::Vv10DensityDomain::MolecularV1
                              : dft::nlc::Vv10DensityDomain::StrictPositive;
      bool enlarged_compact_scf = false;
      bool compact_fitted_range_xc = false;
      bool match_low_fp64_rks_gga_force = false;
      if (options_.automatic_xc_tile_points) {
        // Resolve the two consumers independently. Explicit SCF tiles retain
        // force inheritance; an explicit force tile always wins over this policy.
        const bool automatic_force = !options_.xc_force_tile_points;
        if (automatic_force) options_.xc_force_tile_points = 256;
        const bool fused_fp64 =
            (execution_plan_.spin_channels == 1 || execution_plan_.spin_channels == 2) &&
            metadata.requires_gradient && options_.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
            options_.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused;
        const bool fused_rks_fp64 = fused_fp64 && execution_plan_.spin_channels == 1;
        const bool fitted_fp64 =
            fused_fp64 && options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA;
        const bool fitted_rks_fp64 = fitted_fp64 && execution_plan_.spin_channels == 1;
        // Public numeric promises quote the conservative 256-point owner.
        // Do not change its work/storage shape after admission. Reserve ample
        // observed headroom for ordinary unpromised preparation as well.
        const bool unconstrained = !capacity_ && !runtime::active_device_resource_ledger &&
                                   !options_.reference_memory_budget_bytes;
        if (unconstrained && !execution_plan_.nonlocal_correlation) {
          options_.xc_tile_points = dft::automatic_ks_scf_tile(0, fitted_rks_fp64, true, basis_.nao,
                                                               grid_.point_count(), false, 0, 0);
          // Set the ordinary force tile before refining the SCF schedule.
          if (automatic_force) {
            options_.xc_force_tile_points = options_.xc_tile_points;
            automatic_force_tile_enlarged_ = options_.xc_force_tile_points > 256;
          }
        }
        const bool compact_gga =
            fitted_rks_fp64 && !metadata.requires_tau && !execution_plan_.nonlocal_correlation &&
            !execution_plan_.range_exchange && execution_plan_.full_range_exchange == 0.0 &&
            dft::compact_gga_grid(basis_.nao, grid_.point_count());
        const bool compact_fitted =
            fitted_fp64 && !execution_plan_.nonlocal_correlation &&
            ((execution_plan_.spin_channels == 1 &&
              dft::compact_gradient_scf_grid(basis_.nao, grid_.point_count(),
                                             metadata.requires_tau)) ||
             dft::compact_gradient_scf_low_fp64_grid(basis_.nao, grid_.point_count(),
                                                     metadata.requires_tau,
                                                     execution_plan_.spin_channels));
        // The public AO width bounds even the largest active-AO union.
        // Select exact Direct by workload independently of XC identity.
        const bool compact_direct =
            fused_fp64 && options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
            !execution_plan_.nonlocal_correlation && !execution_plan_.cosx_v1 &&
            ((execution_plan_.spin_channels == 1 &&
              dft::compact_gradient_scf_grid(basis_.nao, grid_.point_count(),
                                             metadata.requires_tau)) ||
             dft::compact_gradient_scf_low_fp64_grid(basis_.nao, grid_.point_count(),
                                                     metadata.requires_tau,
                                                     execution_plan_.spin_channels)) &&
            system_.basis_representation == GENERATIVEQC_BASIS_SPHERICAL &&
            system_.ecp_terms.empty() &&
            std::none_of(system_.atoms.begin(), system_.atoms.end(),
                         [](const auto& atom) { return atom.ecp_core != 0; }) &&
            std::all_of(system_.shells.begin(), system_.shells.end(),
                        [](const auto& shell) { return shell.angular_momentum <= 2; });
        const bool large_nonlocal = execution_plan_.nonlocal_correlation &&
                                    (fitted_rks_fp64 || (automatic_force && fused_rks_fp64)) &&
                                    basis_.nao >= 512 && grid_.point_count() >= (1U << 19);
        const bool small_nonlocal = execution_plan_.nonlocal_correlation && fused_rks_fp64 &&
                                    basis_.nao < 512 &&
                                    options_.application_precision_budget[0] == 0.0;
        if (unconstrained &&
            (compact_fitted || compact_direct || compact_gga || large_nonlocal || small_nonlocal)) {
          runtime::CudaTargetInfo target;
          char device_name[256]{};
          auto status = runtime::cuda_device_facts(device, target, device_name);
          if (status == cudaErrorNotSupported || status == cudaErrorInvalidValue) {
            const auto pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != status)
              throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(pending));
          } else {
            if (status != cudaSuccess)
              throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(status));
            std::size_t available{}, total{};
            status = cudaMemGetInfo(&available, &total);
            if (status != cudaSuccess)
              throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(status));
            const bool headroom = available >= (1ULL << 30);
            if (compact_fitted || compact_direct) {
              compact_fitted_range_xc = dft::compact_range_df_xc_automatic(
                  compact_range_df_ && compact_fitted && fitted_rks_fp64 && !metadata.requires_tau,
                  execution_plan_.density_fitted_range_exchange && range_correction_ &&
                      fock_.density_fitting_response_valid() &&
                      range_correction_->density_fitting_response_valid(),
                  options_.automatic_xc_tile_points, automatic_force,
                  target.compute_capability_major, target.fp32_fp64_ratio);
              options_.xc_tile_points = dft::compact_gradient_scf_tile(
                  basis_.nao, grid_.point_count(), metadata.requires_tau, available,
                  target.compute_capability_major, target.fp32_fp64_ratio, compact_fitted_range_xc,
                  execution_plan_.spin_channels);
              enlarged_compact_scf = options_.xc_tile_points > 1024;
              // Keep force tile independently selected (1024) for newly admitted
              // UKS and meta-GGA domains; retain RKS GGA force matching only
              // after prepare_cuda() confirms the surviving SCF tile.
              match_low_fp64_rks_gga_force = automatic_force && enlarged_compact_scf &&
                                             target.fp32_fp64_ratio > 2 && fused_rks_fp64 &&
                                             !metadata.requires_tau;
            } else if (headroom || large_nonlocal) {
              options_.xc_tile_points = dft::automatic_ks_scf_tile(
                  0, fused_rks_fp64, headroom, basis_.nao, grid_.point_count(),
                  execution_plan_.nonlocal_correlation, target.compute_capability_major,
                  target.fp32_fp64_ratio, fitted_rks_fp64, compact_gga);
            }
            if (large_nonlocal && automatic_force && admitted_cuda_stationary_binding() &&
                !application_gradient_qualification()) {
              std::size_t maximum_angular{};
              for (const auto& shell : system_.shells)
                maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
              const bool all_electron =
                  system_.ecp_terms.empty() &&
                  std::none_of(system_.atoms.begin(), system_.atoms.end(),
                               [](const auto& atom) { return atom.ecp_core != 0; });
              options_.xc_force_tile_points = dft::automatic_ks_force_tile(
                  fused_rks_fp64, headroom, all_electron, maximum_angular, basis_.natom, basis_.nao,
                  grid_.point_count(), target.compute_capability_major);
              automatic_force_tile_enlarged_ = options_.xc_force_tile_points > 256;
            }
          }
        }
      }
      const auto prepare_cuda = [&] {
        return std::make_unique<dft::CudaKsPlan>(
            fock_, basis_, grid_, options_, ks_xc_functional_code(execution_plan_),
            options_.xc_tile_points, range, nonlocal_.get(), domain, dft::CudaXcPreparationBudget{},
            range_correction_.get(),
            execution_plan_.user_point ? execution_plan_.user_point->cuda_program : nullptr,
            fitted_lr_response_refused_, compact_fitted_range_xc);
      };
      const auto offered_scf_tile = options_.xc_tile_points;
      while (true) {
        try {
          cuda_ = prepare_cuda();
          break;
        } catch (const std::bad_alloc&) {
          if (!options_.automatic_xc_tile_points || options_.xc_tile_points <= 256) throw;
          // CudaKsPlan drains its partial construction before a smaller retry.
          // Only allocation failures may change the automatic SCF tile.
          const auto pending = cudaGetLastError();
          if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
            throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(pending));
          options_.xc_tile_points = dft::compact_gradient_scf_retry_tile(
              options_.xc_tile_points, enlarged_compact_scf, metadata.requires_tau);
        }
      }
      if (match_low_fp64_rks_gga_force && options_.xc_tile_points > 1024) {
        options_.xc_force_tile_points = options_.xc_tile_points;
        automatic_force_tile_enlarged_ = true;
      }
      if (compact_fitted_range_xc && options_.xc_tile_points > options_.xc_force_tile_points &&
          admitted_cuda_stationary_binding()) {
        // Read after both XC owners hold their storage. Live free bytes already
        // exclude the resident AO panels and the prepared potential provider.
        const auto live = scf::cuda_density_fitting_memory_info(device);
        const auto force_tile = dft::compact_range_df_force_tile(
            compact_fitted_range_xc, basis_.nao, options_.xc_tile_points,
            options_.xc_force_tile_points, live.available ? live.free_bytes : 0);
        if (force_tile > options_.xc_force_tile_points) {
          // Use the executed SCF width after any allocation retreat. The
          // stationary controller separately quotes and owns its workspace.
          options_.xc_force_tile_points = force_tile;
          automatic_force_tile_enlarged_ = true;
          compact_force_tile_matched_ = true;
        }
      }
      runtime::df_progress::Scope tile_selection("ks_xc_tile_selection");
      if (tile_selection.enabled()) {
        runtime::df_progress::number("compact_fitted_range_eligible", compact_fitted_range_xc);
        runtime::df_progress::number("offered_scf_tile", offered_scf_tile);
        runtime::df_progress::number("selected_scf_tile", options_.xc_tile_points);
        runtime::df_progress::number("offered_force_tile", options_.stationary_tile_points());
        runtime::df_progress::number("compact_force_tile_matched", compact_force_tile_matched_);
      }
    }
#endif
    runtime::sample_cpu_capacity(host_numeric_capacity());
  }

  [[nodiscard]] const std::optional<scf::initial_guess::PreliminaryOptions>& initial_guess_policy()
      const noexcept {
    return options_.preliminary_guess;
  }

  /** The actual approximation chosen before SCF on this geometry. */
  [[nodiscard]] bool density_fitted_range_exchange() const noexcept {
    return execution_plan_.density_fitted_range_exchange;
  }
  [[nodiscard]] bool compact_range_df_eligible() const noexcept { return compact_range_df_; }

  // A NumericCap DF promise currently covers energy preparation/replay only.
  // Keep that fast path, but do not admit an unreserved stationary consumer.
  [[nodiscard]] bool has_energy_only_df_capacity_promise() const noexcept {
    return capacity_ && backend_ == GENERATIVEQC_BACKEND_CUDA &&
           fock_.strategy().spec.coulomb.approximation == scf::FockApproximation::DensityFitted;
  }

  /** Force capability belongs to the immutable prepared context, never the
   * method-global manifest. The shared point program supplies rho/gradient/tau
   * response; Direct/DF and optional range, nonlocal and ECP sources must all
   * have a derivative owner. CUDA additionally requires an authenticated linked
   * binding and checked capacity. Unsupported inventories remain fail-closed. */
  [[nodiscard]] bool supports_native_gga_force() const noexcept {
    if (execution_plan_.pt2_correlation.active()) return false;
    if (execution_plan_.cosx_v1) return true;
    if (has_energy_only_df_capacity_promise()) return false;
    if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      const auto* binding = admitted_cuda_stationary_binding();
      if (!binding) return false;
      try {
        (void)dft::cuda_stationary_capacity(
            *binding, basis_.natom, basis_.nao, basis_.nprimitive, grid_.point_count(),
            options_.stationary_tile_points(), false,
            options_.nonlocal_grid ? options_.nonlocal_grid->point_count() : 0);
        return true;
      } catch (...) {
        return false;
      }
    }
    const bool composite = execution_plan_.range_exchange || execution_plan_.nonlocal_correlation;
    const bool host_range = dft::generated::host_range_point(execution_plan_.functional) != nullptr;
    // Both Direct and DF FP64 owners compose semilocal PBE with the prepared
    // nonlocal gradient; allow both just like canonical r2SCAN+rVV10.
    const bool cpu_pbe_nonlocal = execution_plan_.semilocal_family == dft::SemilocalFamily::Pbe &&
                                  execution_plan_.nonlocal_correlation &&
                                  !execution_plan_.range_exchange &&
                                  !execution_plan_.automatic_program &&
                                  options_.precision_mode == GENERATIVEQC_PRECISION_FP64;
    const bool cpu_r2scan_rvv10 =
        execution_plan_.semilocal_family == dft::SemilocalFamily::R2scan &&
        execution_plan_.nonlocal_correlation && !execution_plan_.range_exchange &&
        !execution_plan_.automatic_program &&
        options_.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
        dft::r2scan_rvv10_electronic_model_matches(
            execution_plan_.semilocal_family, execution_plan_.nonlocal_parameters,
            options_.semilocal_exchange_scale, options_.semilocal_correlation_scale,
            execution_plan_.full_range_exchange != 0);
    if ((execution_plan_.range_exchange &&
         (!scf::native_range_force_available || !range_strategy_)) ||
        (execution_plan_.nonlocal_correlation && !nonlocal_) ||
        (composite && !host_range && !cpu_pbe_nonlocal && !cpu_r2scan_rvv10 &&
         !(execution_plan_.semilocal_family == dft::SemilocalFamily::Wb97mv &&
           execution_plan_.range_exchange && execution_plan_.nonlocal_correlation) &&
         !(dft::semilocal_family_metadata(execution_plan_.semilocal_family).range_omega > 0.0 &&
           execution_plan_.range_exchange && !execution_plan_.nonlocal_correlation)))
      return false;
    // Auto is not itself a derivative provider. Match the actual CPU fit and
    // the existing stationary profile before sharing the explicit fit owner.
    const auto& strategy = fock_.strategy();
    const auto& spec = strategy.spec;
    const bool ordinary_fp64 = !composite && !execution_plan_.automatic_program &&
                               options_.precision_mode == GENERATIVEQC_PRECISION_FP64;
    const bool ordinary_df_j = ordinary_fp64 && !spec.exchange.present &&
                               (execution_plan_.semilocal_family == dft::SemilocalFamily::Lda ||
                                execution_plan_.semilocal_family == dft::SemilocalFamily::Pbe);
    const bool system_has_ecp = !system_.ecp_terms.empty() ||
                                std::any_of(system_.atoms.begin(), system_.atoms.end(),
                                            [](const auto& atom) { return atom.ecp_core != 0; });
    const bool native_rsh_cpu_df_ecp =
        dft::semilocal_family_metadata(execution_plan_.semilocal_family).range_omega > 0.0 &&
        execution_plan_.range_exchange && !execution_plan_.nonlocal_correlation;
    const bool automatic_cpu_df_ecp =
        (!composite || native_rsh_cpu_df_ecp) && !execution_plan_.user_point &&
        execution_plan_.dispersion.composite_profile == 0 &&
        options_.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO &&
        strategy.backend == scf::FockBackend::Cpu &&
        strategy.precision == scf::FockPrecision::Float64 && system_has_ecp;
    const bool ordinary_uncorrected_auto_fit =
        !composite && !execution_plan_.user_point &&
        options_.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
        strategy.precision == scf::FockPrecision::Float64 &&
        execution_plan_.dispersion.composite_profile == 0;
    // The bound 3c program uses the same stationary DF-J and geometry-only
    // correction owners whether the caller selected CPU fitting or resolved it.
    const bool fitted_r2scan3c = ordinary_fp64 &&
                                 strategy.precision == scf::FockPrecision::Float64 &&
                                 !spec.exchange.present &&
                                 execution_plan_.semilocal_family == dft::SemilocalFamily::R2scan &&
                                 execution_plan_.dispersion.composite_profile == 1 && d4_ &&
                                 d4_->profile() == dft::dispersion::D4EEQProfile::r2scan3c;
    const bool automatic_cpu_fit =
        (ordinary_df_j || composite || ordinary_uncorrected_auto_fit || fitted_r2scan3c) &&
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO &&
        strategy.backend == scf::FockBackend::Cpu && (!system_has_ecp || automatic_cpu_df_ecp);
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        (options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
         options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
         !automatic_cpu_fit) ||
        execution_plan_.generated_split_hybrid)
      return false;
    if (options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
        (!integrals::has_packaged_cpu_eri_shell_derivatives() ||
         std::any_of(system_.shells.begin(), system_.shells.end(),
                     [](const auto& shell) { return shell.angular_momentum > 3; })))
      return false;
    if (execution_plan_.spin_channels != (spec.spin == scf::FockSpin::Restricted ? 1u : 2u))
      return false;
    const auto approximation = options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE
                                   ? scf::FockApproximation::Exact
                                   : scf::FockApproximation::DensityFitted;
    const auto admitted_term = [approximation](const scf::FockTermSpec& term) {
      return !term.present || (term.approximation == approximation &&
                               term.op == scf::FockOperator::FullRange && term.omega == 0.0);
    };
    if (!spec.coulomb.present || spec.coulomb.coefficient != 1.0 || !admitted_term(spec.coulomb) ||
        !admitted_term(spec.exchange))
      return false;
    // Normalize the spin-specific Fock K coefficient to the scientific hybrid
    // fraction. Families whose CPU stationary gradient supports arbitrary native
    // scales and full-range exchange (e.g. PBE) admit any finite non-negative
    // scaling orthogonally on both all-electron and scalar-ECP systems.
    const double exchange_fraction =
        spec.exchange.present
            ? -spec.exchange.coefficient * (execution_plan_.spin_channels == 1 ? 2.0 : 1.0)
            : 0.0;
    const auto& family_metadata = dft::semilocal_family_metadata(execution_plan_.semilocal_family);
    const bool native_scaled_full_range =
        !composite && family_metadata.stationary_ecp_gradient &&
        family_metadata.component_coefficients_are_native_scales &&
        std::isfinite(options_.semilocal_exchange_scale) &&
        options_.semilocal_exchange_scale >= 0.0 &&
        std::isfinite(options_.semilocal_correlation_scale) &&
        options_.semilocal_correlation_scale >= 0.0 &&
        (!spec.exchange.present || (std::isfinite(exchange_fraction) && exchange_fraction >= 0.0));
    return (execution_plan_.automatic_program || native_scaled_full_range ||
            dft::semilocal_family_cpu_stationary_force_qualified(
                execution_plan_.semilocal_family, execution_plan_.spin_channels,
                spec.exchange.present, exchange_fraction, options_.semilocal_exchange_scale,
                options_.semilocal_correlation_scale)) &&
           (options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE ||
            scf::cpu_stationary_direct_force_work_admitted(
                system_, spec.exchange.present, grid_.point_count(), options_.xc_tile_points));
  }

  [[nodiscard]] generativeqc_property_flags supported_properties() const noexcept {
    // Method metadata cannot re-enable a force excluded by this prepared owner.
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE && !options_.retain_ks_state)
      return GENERATIVEQC_PROPERTY_ENERGY;
    if (has_energy_only_df_capacity_promise())
      return capabilities_.supported_properties & ~GENERATIVEQC_PROPERTY_FORCES;
    return capabilities_.supported_properties |
           (supports_native_gga_force()
                ? static_cast<generativeqc_property_flags>(GENERATIVEQC_PROPERTY_FORCES)
                : generativeqc_property_flags{0});
  }

  const core::System& system() const noexcept { return system_; }
  const std::vector<scf::CudaDensityFittingMetricDiagnostic>& fitted_diagnostics() const noexcept {
    return fock_.diagnostic().fitted;
  }

  /** Explicit retained vectors; object metadata and transient setup are not
   * inferred from this lower-bound observation. Grid/basis buffers are owned. */
  std::size_t host_numeric_capacity() const noexcept {
    auto bytes =
        runtime::add_capacity(fock_.cpu_observation_capacity(),
                              runtime::vector_capacities(basis_.packed, grid_.points(),
                                                         grid_.weights(), grid_.owners(), warm_));
    bytes = runtime::add_capacity(bytes, integral_response_cache_.bytes());
    if (nonlocal_grid_)
      bytes = runtime::add_capacity(
          bytes, runtime::vector_capacities(nonlocal_grid_->points(), nonlocal_grid_->weights(),
                                            nonlocal_grid_->owners()));
    if (range_correction_)
      bytes = runtime::add_capacity(bytes, range_correction_->cpu_observation_capacity());
#if GENERATIVEQC_HAS_CUDA
    if (range_derivative_correction_)
      bytes =
          runtime::add_capacity(bytes, range_derivative_correction_->cpu_observation_capacity());
#endif
    if (cpu_physical_)
      for (const auto* matrices : {&cpu_physical_->density, &cpu_physical_->fock})
        for (const auto& matrix : *matrices)
          bytes = runtime::add_capacity(bytes, runtime::vector_bytes(matrix));
    bytes = runtime::add_capacity(bytes, runtime::vector_bytes(cpu_external_total_density_));
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) bytes = runtime::add_capacity(bytes, cuda_->resources().retained_host_numeric_bytes);
    if (stationary_controller_)
      bytes = runtime::add_capacity(bytes, stationary_controller_->resources().ao_map_host_bytes);
#endif
    if (d4_) {
      const auto& resources = d4_->resources();
      bytes = runtime::add_capacity(bytes, static_cast<std::size_t>(resources.plan_host_bytes));
      bytes =
          runtime::add_capacity(bytes, static_cast<std::size_t>(resources.execution_host_bytes));
    }
    if (d3_) {
      const auto& resources = d3_->resources();
      bytes = runtime::add_capacity(bytes, static_cast<std::size_t>(resources.plan_host_bytes));
      bytes =
          runtime::add_capacity(bytes, static_cast<std::size_t>(resources.execution_host_bytes));
    }
    if (nonlocal_) {
      const auto& resources = nonlocal_->resources();
      bytes =
          runtime::add_capacity(bytes, static_cast<std::size_t>(resources.host_workspace_bytes));
    }
    return bytes;
  }

  /** Explicit output/rebuild export. Ordinary CUDA replays keep this on device. */
  std::vector<double> warm_density() {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) return cuda_->warm_density();
#endif
    return warm_;
  }

  void clear_warm_start() noexcept {
    warm_.clear();
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) cuda_->clear_warm_start();
#endif
  }

  std::optional<std::vector<double>> prepare_cold_initial_guess(
      scf::initial_guess::PreliminaryDiagnostic& diagnostic) const {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    if (!options_.preliminary_guess) return std::nullopt;
    scf::initial_guess::validate_preliminary_target(system_, fock_.strategy(), options_);
    diagnostic.requested_kind = static_cast<std::uint32_t>(options_.preliminary_guess->kind);
    diagnostic.target_attempts = 1;
    const auto started = std::chrono::steady_clock::now();
    try {
      runtime::CpuRetainedCapacity retained(host_numeric_capacity());
      scf::initial_guess::EigenOperation eigen;
      scf::initial_guess::MatrixProductOperation products;
#if GENERATIVEQC_HAS_CUDA
      // The prepared CUDA owner already charges its idle solver workspace.
      // Borrow it synchronously rather than running CPU Jacobi for a CUDA seed.
      if (cuda_) {
        eigen = cuda_->seed_eigen_operation();
        products = cuda_->seed_product_operation();
      }
#endif
      auto density = scf::initial_guess::prepare_preliminary_density(
          fock_, *options_.preliminary_guess, diagnostic, eigen, products);
      diagnostic.preparation_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      return density;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const generativeqc::Error& error) {
      if (error.status() != GENERATIVEQC_STATUS_NUMERICAL_FAILURE) throw;
      diagnostic.outcome = scf::initial_guess::PreliminaryOutcome::PreparationFailed;
      diagnostic.work_counters_complete = false;
      diagnostic.preparation_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      return std::nullopt;
    } catch (const std::exception&) {
      diagnostic.outcome = scf::initial_guess::PreliminaryOutcome::PreparationFailed;
      diagnostic.work_counters_complete = false;
      diagnostic.preparation_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
      return std::nullopt;
    }
  }

  void invalidate_final_state() noexcept {
    cpu_physical_.reset();
    cpu_external_total_density_.clear();
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) cuda_->invalidate_final_state();
#endif
  }

#if GENERATIVEQC_HAS_CUDA
  dft::CudaKsPlan* cuda_plan() noexcept { return cuda_.get(); }
#endif

  generativeqc_status internal_final_state_token(dft::CudaKsFinalStateToken& token,
                                                 std::string& detail) const {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) return cuda_->final_state_token(token, detail);
#endif
    token = {};
    if (!cpu_physical_) {
      detail = "CPU KS owner has no successful current final state";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    token = {1, cpu_physical_->identity};
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status final_state_token(dft::CudaKsFinalStateToken& token,
                                        std::string& detail) const override {
    if (backend_ != GENERATIVEQC_BACKEND_CUDA && !execution_plan_.allow_public_ks_export) {
      token = {};
      detail = "CPU KS owner has no exported current final state";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return internal_final_state_token(token, detail);
  }

  generativeqc_status read_final_state_internal(const dft::CudaKsFinalStateToken& expected,
                                                bool compute_weighted_density,
                                                dft::VerifiedKsFinalState& state,
                                                std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) return cuda_->read_final_state(expected, compute_weighted_density, state, detail);
#endif
    state = {};
    dft::CudaKsFinalStateToken current;
    const auto status = internal_final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (expected != current) {
      detail = "CPU KS final-state token is stale";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    // The SCF frame predates the last F[D] rebuild. Diagonalize that actual
    // retained physical F here; do not relabel the lagged orbital energies.
    // Explicit export costs one eigen solve and validation, zero Fock builds.
    const auto& ints = fock_.one_electron();
    const auto x = scf::reference::symmetric_orthogonalizer(ints.overlap, ints.nbf);
    std::vector<scf::reference::EigenResult> spins;
    spins.reserve(current.identity.model.spins);
    for (std::size_t spin = 0; spin < cpu_physical_->fock.size(); ++spin) {
      auto frame = scf::reference::generalized_eigen(cpu_physical_->fock[spin], x, ints.nbf);
      if (cpu_physical_->root_followed)
        frame = scf::solver::follow_occupied_root(std::move(frame), cpu_physical_->density[spin],
                                                  ints.overlap,
                                                  current.identity.determinant.occupied[spin]);
      spins.push_back(std::move(frame));
    }
    dft::KsFinalStateCandidate candidate{current.identity,
                                         current.identity.determinant.factor.density_generation,
                                         true, std::move(spins)};
    scf::solver::FinalStateLimits limits{options_.density_tolerance, options_.energy_tolerance, 0,
                                         true};
    // Export the gate actually verified by the owner, not an unqualified label.
    // Explicit stationarity also tightens canonical density reconstruction to
    // the requested tolerance before stationary second-order reuse is allowed.
    limits.stationarity_tolerance = std::min(1e-9, options_.density_tolerance);
    const auto root = scf::solver::final_density_overlap_root(ints.overlap, ints.nbf, &x);
    if (!dft::validate_ks_final_state(current.identity, ints.overlap, ints.hcore, *cpu_physical_,
                                      candidate, limits, compute_weighted_density, state, detail,
                                      nullptr, &root)) {
      invalidate_final_state();
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status read_final_state(const dft::CudaKsFinalStateToken& expected,
                                       bool compute_weighted_density,
                                       dft::VerifiedKsFinalState& state,
                                       std::string& detail) override {
    if (backend_ != GENERATIVEQC_BACKEND_CUDA && !execution_plan_.allow_public_ks_export) {
      state = {};
      detail = "CPU KS owner has no exported current final state";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return read_final_state_internal(expected, compute_weighted_density, state, detail);
  }

  generativeqc_status resident_orbital_frame(const dft::CudaKsFinalStateToken& expected,
                                             dft::CudaKsResidentOrbitalFrameBinding& binding,
                                             std::string& detail, bool prepare) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    binding = {};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) {
      if (prepare) {
        dft::KsFinalStateDiagnostic diagnostic;
        return cuda_->prepare_resident_final_orbital_frame(expected, binding, diagnostic, detail);
      }
      return cuda_->resident_final_orbital_frame(expected, binding, detail);
    }
#endif
    detail = "resident orbital frame requires a native CUDA KS owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status resident_fock_sources(const dft::CudaKsFinalStateToken& expected,
                                            dft::CudaKsResidentFockBinding& binding,
                                            std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    binding = {};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) return cuda_->resident_final_fock_sources(expected, binding, detail);
#endif
    detail = "resident Fock sources require a native CUDA KS owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status resident_grid_reference(const dft::CudaKsFinalStateToken& expected,
                                              dft::CudaKsResidentGridBinding& binding,
                                              std::string& detail, dft::CudaKsGridRole role) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    binding = {};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) {
      const auto status = cuda_->resident_final_grid(expected, binding, detail, role);
      if (status == GENERATIVEQC_STATUS_SUCCESS && role == dft::CudaKsGridRole::primary &&
          stationary_controller_)
        stationary_controller_->attach_center_pairs(binding);
      return status;
    }
#endif
    detail = "resident basis/grid requires a native CUDA KS owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status resident_density(const dft::CudaKsFinalStateToken& expected, int& device,
                                       const double*& alpha, const double*& beta,
                                       std::size_t& matrix_elements, unsigned& spins,
                                       void*& source_stream, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    device = -1;
    alpha = nullptr;
    beta = nullptr;
    matrix_elements = 0;
    spins = 0;
    source_stream = nullptr;
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_) {
      detail = "resident final density requires a CUDA KS owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsResidentDensityBinding binding;
    const auto status = cuda_->resident_final_density(expected, binding, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!binding) {
      detail = "CUDA KS resident final-density binding is invalid";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    device = binding.device_id;
    alpha = binding.alpha;
    beta = binding.beta;
    matrix_elements = binding.matrix_elements;
    spins = binding.spins;
    source_stream = binding.stream;
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    detail = "resident final density requires a CUDA build";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status fixed_density_profile(const dft::CudaKsFinalStateToken& expected,
                                            KsFixedDensityProfile& profile, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    profile = {};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) {
      dft::CudaKsFixedDensityProfile native;
      const auto status = cuda_->profile_fixed_density_components(expected, native, detail);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        profile.milliseconds = native.milliseconds;
        profile.present_mask = native.present_mask;
      }
      return status;
    }
#endif
    detail = "fixed-density component profiling requires a CUDA KS owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status resident_grid(const dft::CudaKsFinalStateToken& expected, int& device,
                                    const double*& points, const double*& weights,
                                    const double*& atomic_weights, std::size_t& point_count,
                                    std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    device = -1;
    points = nullptr;
    weights = nullptr;
    atomic_weights = nullptr;
    point_count = 0;
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_) {
      detail = "resident molecular grid requires a CUDA KS owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    // Reuse the exact final-density lease as the zero-transfer token gate. The
    // grid is immutable for this prepared KS owner and survives for its lifetime.
    dft::CudaKsResidentDensityBinding density_binding;
    const auto status = cuda_->resident_final_density(expected, density_binding, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto grid = grid_.cuda_view();
    if (density_binding && !grid &&
        options_.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::HostUnfused) {
      detail = "host-unfused KS owner has no resident molecular grid";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!density_binding || !grid || grid.device != density_binding.device_id) {
      detail = "CUDA KS resident molecular-grid binding is invalid";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    device = grid.device;
    points = grid.points;
    weights = grid.weights;
    atomic_weights = grid.atomic_weights;
    point_count = grid.point_count;
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    detail = "resident molecular grid requires a CUDA build";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status resident_nonlocal_features(const dft::CudaKsFinalStateToken& expected,
                                                 int& device, const double*& density,
                                                 const double*& gradient, std::size_t& point_count,
                                                 void*& source_stream, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    device = -1;
    density = nullptr;
    gradient = nullptr;
    point_count = 0;
    source_stream = nullptr;
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_) {
      detail = "resident nonlocal features require a CUDA KS owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsResidentNonlocalFeaturesBinding binding;
    const auto status = cuda_->resident_final_nonlocal_features(expected, binding, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!binding) {
      detail = "CUDA KS resident nonlocal feature binding is invalid";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    device = binding.device_id;
    density = binding.density;
    gradient = binding.gradient;
    point_count = binding.point_count;
    source_stream = binding.stream;
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    detail = "resident nonlocal features require a CUDA build";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status read_derivative_state(const dft::CudaKsFinalStateToken& expected,
                                            KsDerivativeSnapshot& output, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    output = {};
    dft::VerifiedKsFinalState state;
#if GENERATIVEQC_HAS_CUDA
    const auto before = cuda_ ? cuda_->transfers() : dft::CudaKsTransfers{};
#endif
    const auto status = read_final_state(expected, true, state, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto sources_status = read_derivative_sources(expected, output, detail);
    if (sources_status != GENERATIVEQC_STATUS_SUCCESS) return sources_status;
    output.state = std::move(state);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) {
      const auto after = cuda_->transfers();
      output.export_d2h_bytes = after.final_state_d2h_bytes - before.final_state_d2h_bytes;
      output.export_reads = after.final_state_reads - before.final_state_reads;
      output.export_synchronizations = after.synchronizations - before.synchronizations;
    }
#endif
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status borrow_host_derivative_sources(const dft::CudaKsFinalStateToken& expected,
                                                     KsHostDerivativeSources& output,
                                                     std::string& detail) {
    output = {};
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      detail = "native CPU derivative sources require a CPU KS owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "native CPU derivative sources have a stale final-state token";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    output = {&system_,
              &fock_,
              &basis_,
              &grid_,
              &execution_plan_.dispersion,
              execution_plan_.user_point.get(),
              execution_plan_.d4_correction || d4_ != nullptr ||
                  execution_plan_.pt2_correlation.active()};
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status borrow_integral_system(const dft::CudaKsFinalStateToken& expected,
                                             const core::System*& output, std::string& detail) {
    output = nullptr;
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "KS integral geometry has a stale final-state token";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    output = &system_;
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status borrow_hessian_corrections(const dft::CudaKsFinalStateToken& expected,
                                                 KsHessianCorrections& output,
                                                 std::string& detail) {
    output = {};
    const core::System* system{};
    const auto status = borrow_integral_system(expected, system, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (execution_plan_.pt2_correlation.active()) {
      detail = "no complete native Hessian provider for post-SCF PT2 correlation";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!d3_ && !d4_) return GENERATIVEQC_STATUS_SUCCESS;
#if GENERATIVEQC_HAS_CUDA
    if (d3_ && !d4_ && !gcp_cuda_ && backend_ == GENERATIVEQC_BACKEND_CUDA) {
      output.d3 = d3_.get();
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    // Electronic admission precedes this borrow. D4 depends on geometry and
    // total charge, not on the spin or exchange model authenticated above.
    if (d4_ && !d3_ && !gcp_cuda_ && backend_ == GENERATIVEQC_BACKEND_CUDA &&
        execution_plan_.dispersion.composite_profile == 0 &&
        d4_->profile() == dft::dispersion::D4EEQProfile::standard &&
        (execution_plan_.d4_correction || execution_plan_.dispersion.kind == 3)) {
      const bool srb = execution_plan_.semilocal_family == dft::SemilocalFamily::GqcRxn3c;
      output = {d4_.get(), nullptr, nullptr, srb};
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (dft::kCudaR2scanVariational &&
        expected.identity.model.scf_domain_version == dft::kCudaR2scanVariationalDomain && d4_ &&
        gcp_cuda_ && !d3_ && execution_plan_.dispersion.composite_profile == 1 &&
        d4_->profile() == dft::dispersion::D4EEQProfile::r2scan3c) {
      output = {d4_.get(), gcp_cuda_.get()};
      return GENERATIVEQC_STATUS_SUCCESS;
    }
#endif
    detail = "no complete native Hessian provider for the active post-SCF corrections";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status read_derivative_sources(const dft::CudaKsFinalStateToken& expected,
                                              KsDerivativeSnapshot& output, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    output = {};
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "KS derivative sources have a stale final-state token";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    // These are the provider's actual metric and the collocation/grid sources
    // used by this immutable KS owner, not caller-supplied identity labels.
    output.system = system_;
    output.overlap = fock_.one_electron().overlap;
    output.packed_basis = basis_.packed;
    output.points = grid_.points();
    output.weights = grid_.weights();
    output.grid_owners = grid_.owners();
    // Both backends collocate this owner's exact host-built quadrature. Export
    // its raw measures directly; dividing partitioned weights loses tail data.
    output.atomic_weights = grid_.atomic_weights();
    output.resident_grid = grid_.cuda_view();
    if (nonlocal_grid_) {
      output.nonlocal_points = nonlocal_grid_->points();
      output.nonlocal_weights = nonlocal_grid_->weights();
      output.nonlocal_grid_owners = nonlocal_grid_->owners();
      output.nonlocal_atomic_weights = nonlocal_grid_->atomic_weights();
      output.nonlocal_resident_grid = nonlocal_grid_->cuda_view();
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  generativeqc_status density_fitted_integral_gradient(
      const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density,
      const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail,
      bool allow_mixed_rsh_primary = false,
      std::optional<std::size_t> one_electron_device_maximum_bytes = std::nullopt) {
    if (has_energy_only_df_capacity_promise()) {
      output.clear();
      work = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    output.clear();
    work = {};
    // A generated CPU point or canonical r2SCAN+rVV10 with only nonlocal
    // correlation still uses the ordinary full-range fitted J/K primary. Its
    // VV10/rVV10 gradient is added later.
    const bool cpu_nonlocal_only_primary =
        backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
        (options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE ||
         options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO) &&
        execution_plan_.nonlocal_correlation && !execution_plan_.range_exchange && nonlocal_ &&
        (dft::generated::host_range_point(execution_plan_.functional) ||
         (execution_plan_.semilocal_family == dft::SemilocalFamily::Pbe &&
          !execution_plan_.automatic_program &&
          options_.precision_mode == GENERATIVEQC_PRECISION_FP64) ||
         dft::r2scan_rvv10_electronic_model_matches(
             execution_plan_.semilocal_family, nonlocal_->parameters(),
             options_.semilocal_exchange_scale, options_.semilocal_correlation_scale,
             fock_.strategy().spec.exchange.present || range_correction_ != nullptr));
    // This split export does not own COSX K. Never publish RI-J alone as
    // complete integral derivatives for a token with COSX exchange.
    if (execution_plan_.cosx_v1 ||
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE ||
        ((execution_plan_.range_exchange ||
          (execution_plan_.nonlocal_correlation && !cpu_nonlocal_only_primary)) &&
         !allow_mixed_rsh_primary) ||
        (allow_mixed_rsh_primary && !execution_plan_.range_exchange)) {
      detail =
          "density-fitted stationary derivatives require qualified all-electron full-range primary";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto& strategy = fock_.strategy();
    const auto fitted_term = [](const scf::FockTermSpec& term) {
      return !term.present || (term.approximation == scf::FockApproximation::DensityFitted &&
                               term.op == scf::FockOperator::FullRange);
    };
    if (!fitted_term(strategy.spec.coulomb) || !fitted_term(strategy.spec.exchange)) {
      detail = "density-fitted stationary derivative provider identity mismatch";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsFinalStateToken current;
    auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "density-fitted stationary derivative token is stale";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const auto spins = expected.identity.model.spins;
    const auto& one = fock_.one_electron();
    const auto matrix_elements = one.nbf * one.nbf;
    const auto coordinates = 3 * system_.atoms.size();
    if (spins < 1 || spins > 2 || density.size() != spins || weighted_density.size() != spins) {
      detail = "density-fitted stationary D/W shape mismatch";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    for (unsigned spin = 0; spin < spins; ++spin)
      if (density[spin].size() != matrix_elements ||
          weighted_density[spin].size() != matrix_elements) {
        detail = "density-fitted stationary D/W AO shape mismatch";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    // H'/Pulay/J'/K' vectors coexist with the four-source publication buffer.
    // This allowance covers only compact publication, not DF-provider scratch.
    if (!maximum_bytes || coordinates > maximum_bytes / (8U * sizeof(double))) {
      detail = "density-fitted stationary derivative publication exceeds its budget";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }

    std::vector<double> hcore, pulay;
    std::size_t one_electron_device_bytes = 0;
    std::size_t one_electron_h2d_bytes = 0;
    std::size_t one_electron_d2h_bytes = 0;
    bool resident_one_electron = false;
#if GENERATIVEQC_HAS_CUDA
    if (cuda_) {
      scf::OneElectronGradientResources one_electron;
      dft::CudaKsResidentStationaryWeightsBinding resident_weights;
      const auto resident_status =
          cuda_->resident_final_stationary_weights(expected, resident_weights, detail);
      if (resident_status == GENERATIVEQC_STATUS_SUCCESS) {
        if (!resident_weights || resident_weights.device_id != expected.identity.model.device ||
            resident_weights.matrix_elements != matrix_elements ||
            resident_weights.spins != spins) {
          detail = "CUDA DF stationary D/W binding is incompatible with the final KS state";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        // The standalone paired bridge supports the same generated schedules
        // as the prepared Direct owner. Honor its existing execution policy;
        // forcing thread-per-AO here serializes every attraction-center sum.
        const auto one_status = scf::execute_cuda_stationary_one_electron_pair(
            resident_weights.device_id, system_, {}, {},
            scf::cuda_policy::one_electron_derivative_mapping_requested(),
            one_electron_device_maximum_bytes.value_or(maximum_bytes), hcore, pulay, detail,
            &one_electron, resident_weights.density, resident_weights.weighted_density);
        if (one_status == GENERATIVEQC_STATUS_SUCCESS) {
          resident_one_electron = true;
          one_electron_device_bytes = one_electron.device_bytes;
          one_electron_h2d_bytes = one_electron.host_to_device_bytes;
          one_electron_d2h_bytes = one_electron.device_to_host_bytes;
        } else if (one_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                   one_status != GENERATIVEQC_STATUS_OUT_OF_MEMORY) {
          return one_status;
        }
      } else if (resident_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
        return resident_status;
      }
    }
#endif
    if (!resident_one_electron) {
      if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
          (one.hcore_derivative.empty() || one.overlap_derivative.empty())) {
        // Stream one-electron Hcore/Pulay derivatives directly from total D/W so
        // large CPU/WASM DF solves never materialize O(N_atom * N_bf^2) tensors.
        std::vector<double> total_density(matrix_elements, 0.0);
        std::vector<double> neg_total_weighted(matrix_elements, 0.0);
        for (unsigned spin = 0; spin < spins; ++spin) {
          for (std::size_t item = 0; item < matrix_elements; ++item) {
            total_density[item] += density[spin][item];
            neg_total_weighted[item] -= weighted_density[spin][item];
          }
        }
        const std::vector<double> zeros(matrix_elements, 0.0);
        hcore = integrals::contract_weighted_one_electron_derivative(
            system_, zeros, total_density, /*include_nuclear_repulsion=*/false,
            /*include_ecp_residual=*/true);
        pulay = integrals::contract_weighted_one_electron_derivative(
            system_, neg_total_weighted, zeros, /*include_nuclear_repulsion=*/false,
            /*include_ecp_residual=*/false);
        detail.clear();
      } else {
        // CPU and bounded CUDA fallback preserve the established exact host
        // contraction. CUDA only reaches this branch when the optional resident
        // one-electron consumer cannot be admitted; J/K response ownership is
        // unaffected.
        fock_.ensure_one_electron_derivatives();
        if (one.ncoord != coordinates ||
            one.hcore_derivative.size() != coordinates * matrix_elements ||
            one.overlap_derivative.size() != coordinates * matrix_elements) {
          detail = "density-fitted stationary one-electron derivative shape mismatch";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        hcore.assign(coordinates, 0.0);
        pulay.assign(coordinates, 0.0);
        for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate) {
          const auto* dh = one.hcore_derivative.data() + coordinate * matrix_elements;
          const auto* ds = one.overlap_derivative.data() + coordinate * matrix_elements;
          for (unsigned spin = 0; spin < spins; ++spin)
            for (std::size_t item = 0; item < matrix_elements; ++item) {
              hcore[coordinate] += density[spin][item] * dh[item];
              pulay[coordinate] -= weighted_density[spin][item] * ds[item];
            }
        }
        detail.clear();
      }
    }

    const std::vector<double> empty;
    scf::FockEnergyDerivativeComponents two;
    std::optional<scf::CudaDfBorrowedResponseDensity> response_density;
    std::optional<scf::CudaDfBorrowedFittedProjection> fitted_projection;
#if GENERATIVEQC_HAS_CUDA
    if (cuda_ && spins == 1) {
      dft::CudaKsResidentDensityBinding lease;
      std::string lease_detail;
      const auto lease_status = cuda_->resident_final_density(expected, lease, lease_detail);
      if (lease_status == GENERATIVEQC_STATUS_SUCCESS) {
        if (!lease || lease.spins != 1 || lease.matrix_elements != matrix_elements ||
            lease.device_id != expected.identity.model.device) {
          detail = "CUDA KS returned an incompatible final density lease for DF response";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        response_density.emplace(scf::CudaDfBorrowedResponseDensity{
            lease.device_id, lease.alpha, lease.matrix_elements, lease.stream});
      } else if (lease_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
        detail = lease_detail;
        return lease_status;
      }
    }
    if (cuda_ && spins == 1 && strategy.spec.exchange.present) {
      dft::CudaKsResidentFittedProjectionBinding lease;
      std::string lease_detail;
      const auto lease_status =
          cuda_->resident_final_fitted_projection(expected, lease, lease_detail);
      if (lease_status == GENERATIVEQC_STATUS_SUCCESS) {
        if (!lease) {
          detail = "CUDA KS returned an invalid final fitted projection lease";
          return GENERATIVEQC_STATUS_INTERNAL_ERROR;
        }
        fitted_projection.emplace(scf::CudaDfBorrowedFittedProjection{
            lease.device_id, lease.occupied_coefficients, lease.projection, lease.nbf, lease.naux,
            lease.rank, lease.stream});
      } else if (lease_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                 lease_status != GENERATIVEQC_STATUS_INVALID_ARGUMENT) {
        detail = lease_detail;
        return lease_status;
      }
    }
#endif
    try {
      two = response_density ? fock_.energy_derivative_components_with_cuda_df_state(
                                   density[0], empty, &*response_density,
                                   fitted_projection ? &*fitted_projection : nullptr)
            : fitted_projection
                ? fock_.energy_derivative_components_with_fitted_projection(density[0], empty,
                                                                            *fitted_projection)
                : fock_.energy_derivative_components(density[0], spins == 2 ? density[1] : empty);
    } catch (const std::bad_alloc&) {
      detail = "density-fitted stationary response exceeded the prepared resource budget";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::invalid_argument& error) {
      detail = error.what();
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& error) {
      detail = error.what();
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    if (two.coulomb.size() != coordinates || two.exchange.size() != coordinates) {
      detail = "density-fitted stationary J/K derivative source shape mismatch";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    std::vector<double> candidate;
    candidate.reserve(4 * coordinates);
    std::size_t publication_remaining_bytes = maximum_bytes;
    for (const auto* values : {&hcore, &pulay, &two.coulomb, &two.exchange, &candidate}) {
      if (values->capacity() > publication_remaining_bytes / sizeof(double)) {
        detail = "density-fitted stationary derivative publication exceeds its budget";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      publication_remaining_bytes -= values->capacity() * sizeof(double);
    }
    const auto publication_peak_bytes = maximum_bytes - publication_remaining_bytes;
    candidate.insert(candidate.end(), hcore.begin(), hcore.end());
    candidate.insert(candidate.end(), pulay.begin(), pulay.end());
    candidate.insert(candidate.end(), two.coulomb.begin(), two.coulomb.end());
    candidate.insert(candidate.end(), two.exchange.begin(), two.exchange.end());
    if (!std::all_of(candidate.begin(), candidate.end(),
                     [](double value) { return std::isfinite(value); })) {
      detail = "density-fitted stationary derivative source is nonfinite";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    // H'/S' derivative tensors remain retained host provider data. CUDA may
    // instead contract the exact final resident D/W with the paired device
    // consumer; slots 2/4/5 report that consumer's device peak and actual
    // metadata/output movement. DF J/K response scratch/transfers remain
    // separate and are not inferred from spin dimensions.
    work[0] = fock_.diagnostic().device_bytes;
    work[2] = one_electron_device_bytes;
    work[3] = publication_peak_bytes;
    work[4] = one_electron_h2d_bytes;
    work[5] = one_electron_d2h_bytes;
    output = std::move(candidate);
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Use the prepared CPU semilocal program and the exact converged quadrature. */
  generativeqc_status cpu_semilocal_compat_gradient(
      const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
      std::vector<double>& output, std::size_t maximum_bytes, std::uint64_t& numeric_bytes,
      std::string& detail) {
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected || !tile_points || density.size() != expected.identity.model.spins)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto& plan = execution_plan_;
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        (!ks_is_unrestricted(plan) && plan.automatic_restricted_program) ||
        (!plan.automatic_program &&
         !dft::has_stationary_curated_xc_derivative(plan.semilocal_family)))
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto owned = dft::stationary_xc_component_capacity(basis_.nao, basis_.natom,
                                                             grid_.point_count(), tile_points);
    if (owned > maximum_bytes) {
      detail = "CPU semilocal stationary derivative exceeds its numeric stage";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    auto response =
        plan.automatic_program
            ? dft::stationary_program_xc_derivative(basis_, grid_, density, tile_points,
                                                    *plan.automatic_program, true)
            : dft::stationary_curated_xc_derivative(
                  basis_, grid_, density, tile_points, plan.semilocal_family,
                  options_.semilocal_exchange_scale, options_.semilocal_correlation_scale, true);
    output = std::move(response.components);
    numeric_bytes = owned;
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Reuse the live CPU pair plan and its exact quadrature and active domain. */
  generativeqc_status cpu_nonlocal_compat_gradient(
      const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
      std::vector<double>& output, std::size_t maximum_bytes, std::array<std::uint64_t, 2>& work,
      std::string& detail) {
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto& model = expected.identity.model;
    if (!nonlocal_ || backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        model.nonlocal_density_domain != dft::nlc::Vv10DensityDomain::MolecularV1 ||
        !model.nonlocal_correlation || *model.nonlocal_correlation != nonlocal_->parameters())
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (!tile_points || density.size() != model.spins) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto& grid = options_.nonlocal_grid ? *options_.nonlocal_grid : grid_;
    std::size_t numeric_bytes{};
    output = dft::nlc::stationary_vv10_derivative_components(
        basis_, grid, density, *nonlocal_, tile_points, model.nonlocal_density_domain,
        maximum_bytes, numeric_bytes);
    work = {numeric_bytes, nonlocal_->last_execution_pair_evaluations()};
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Reuse the exact retained response providers without claiming a complete
   * analytic force. The validated single-system snapshot supplies D/W and the
   * live token proves the SCF Hamiltonian and basis have not changed. */
  generativeqc_status prepared_integral_gradient(
      const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density,
      const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail) override {
    if (has_energy_only_df_capacity_promise()) {
      output.clear();
      work = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    output.clear();
    work = {};
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "native stationary integral source token is stale";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const auto add_exact_cpu_range = [&](std::vector<double>& primary) {
      const auto retained = runtime::vector_bytes(primary);
      if (retained >= maximum_bytes) throw std::bad_alloc();
      if (!range_strategy_ || density.empty() || density.size() > 2)
        throw std::invalid_argument(
            "native CPU range force has no prepared strategy or spin state");
      const auto beta =
          density.size() == 2 ? std::span<const double>(density[1]) : std::span<const double>();
      const auto range = scf::cpu_stationary_range_correction(
          fock_, basis_, *range_strategy_, density[0], beta, maximum_bytes - retained);
      const auto coordinates = range.sources.size();
      if (primary.size() != runtime::size_mul(4, coordinates))
        throw std::runtime_error("native CPU range force source shape mismatch");
      for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate)
        primary[3 * coordinates + coordinate] += range.sources[coordinate];
      return runtime::size_add(retained, range.numeric_capacity);
    };
    if (options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
      // Mixed CUDA response must select its owner before any primary response
      // runs: the primary consumes the final one-shot fitted projection. The
      // mixed owner first borrows its canonical C for the separate LR metric.
      // Computing primary rows and then declining this route loses that lease
      // and repeats the primary work in the fallback adapter.
      if (backend_ == GENERATIVEQC_BACKEND_CUDA && execution_plan_.range_exchange)
        return mixed_rsh_df_integral_gradient(expected, output, maximum_bytes, work, detail,
                                              &density, &weighted_density);
      const auto fitted_status = density_fitted_integral_gradient(
          expected, density, weighted_density, output, maximum_bytes, work, detail,
          execution_plan_.range_exchange);
      if (fitted_status != GENERATIVEQC_STATUS_SUCCESS || !execution_plan_.range_exchange)
        return fitted_status;
      if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
        if (execution_plan_.density_fitted_range_exchange) {
          const auto correction = range_correction_->retained_energy_derivative(
              density[0], density.size() == 2 ? density[1] : std::vector<double>{});
          for (std::size_t coordinate = 0; coordinate < correction.size(); ++coordinate)
            output[3 * correction.size() + coordinate] += correction[coordinate];
        } else {
          work[3] = std::max<std::uint64_t>(work[3], add_exact_cpu_range(output));
        }
        return GENERATIVEQC_STATUS_SUCCESS;
      }
      // CUDA mixed sources use their resident native controller instead.
      output.clear();
      detail = "mixed CUDA integral export requires the existing mixed-source adapter";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
#if GENERATIVEQC_HAS_CUDA
    if (cuda_)
      return cuda_integral_gradient(expected, output, maximum_bytes, work, detail, &density,
                                    &weighted_density);
#endif
    if (!supports_native_gga_force()) {
      detail = "CPU Direct KS stationary integral sources require a qualified GGA owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto spins = expected.identity.model.spins;
    if (density.size() != spins || weighted_density.size() != spins || (spins != 1 && spins != 2)) {
      detail = "CPU Direct stationary D/W spin shape mismatch";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const std::span<const double> empty;
    auto candidate = scf::cpu_stationary_integral_gradient(
        fock_, density[0], weighted_density[0], maximum_bytes,
        spins == 2 ? std::span<const double>(density[1]) : empty,
        spins == 2 ? std::span<const double>(weighted_density[1]) : empty);
    if (execution_plan_.range_exchange)
      candidate.numeric_capacity =
          std::max(candidate.numeric_capacity, add_exact_cpu_range(candidate.sources));
    work[3] = candidate.numeric_capacity;
    output = std::move(candidate.sources);
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Authenticate the restricted exact full-range derivative source. Pure J
   * uses the same spatial recurrence, including when a separate D4/gCP owner
   * contributes geometry corrections. Their forces do not change this source. */
  bool qualified_spatial_force_default(
      const scf::DirectForcePrecisionRequest* precision = nullptr) const {
    const auto& strategy = fock_.strategy();
    const auto& spec = strategy.spec;
    const bool pure_coulomb = !spec.exchange.present;
    const bool global_hybrid =
        spec.exchange.present &&
        dft::restricted_global_hybrid_exchange_coefficient(spec.exchange.coefficient) &&
        spec.exchange.approximation == scf::FockApproximation::Exact &&
        spec.exchange.op == scf::FockOperator::FullRange && !execution_plan_.d4_correction;
    // A range-separated nonlocal owner (WB97M-V) carries its full-range J and
    // global-hybrid K in this Fock owner; its long-range correction keeps its
    // own derivative consumer. Only that measured composition is admitted.
    const bool range_separated_nonlocal = execution_plan_.nonlocal_correlation &&
                                          (execution_plan_.range_exchange || range_strategy_) &&
                                          global_hybrid;
    const bool direct_full_range =
        (pure_coulomb || global_hybrid) && strategy.backend == scf::FockBackend::Cuda &&
        spec.derivative_order == 0 && spec.coulomb.present && spec.coulomb.coefficient == 1.0 &&
        spec.coulomb.approximation == scf::FockApproximation::Exact &&
        spec.coulomb.op == scf::FockOperator::FullRange &&
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
        ((!execution_plan_.range_exchange && !range_strategy_ &&
          !execution_plan_.nonlocal_correlation) ||
         range_separated_nonlocal) &&
        system_.ecp_terms.empty() &&
        std::none_of(system_.atoms.begin(), system_.atoms.end(),
                     [](const auto& atom) { return atom.ecp_core != 0; });
    // This schedule contracts the authenticated final density. Its arithmetic
    // follows the force invocation, not the earlier SCF proposal precision or
    // availability of a fused stationary binding. Python's strict fallback and
    // a mixed-force retry therefore retain the same FP64 source optimization.
    const bool strict_force = !precision || (!precision->mixed_weighted &&
                                             !precision->mixed_geometry && !precision->mixed_grid);
    return dft::spatial_spd_force_default_eligible(
        fock_.diagnostic().nbf, execution_plan_.spin_channels, direct_full_range, strict_force);
  }

  generativeqc_status cuda_full_range_integral_derivatives(
      const dft::CudaKsFinalStateToken& expected, std::vector<double>& output,
      std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
#if GENERATIVEQC_HAS_CUDA
    output.clear();
    if (!cuda_ || !system_.ecp_terms.empty() || range_strategy_ ||
        options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
      detail = "CUDA full-range stationary shell derivatives require an all-electron Direct owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto derivative_source = scf::prepared_cuda_direct_derivative_binding(fock_);
    if (!derivative_source) {
      detail = "prepared CUDA Fock owner has no retained Direct shell derivative lease";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsResidentDensityBinding resident_density;
    auto status = cuda_->resident_final_density(expected, resident_density, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!resident_density || resident_density.device_id != derivative_source.device_id ||
        resident_density.matrix_elements != derivative_source.nbf * derivative_source.nbf) {
      detail = "CUDA full-range stationary density is incompatible with the Direct shell owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    status = scf::execute_prepared_cuda_direct_shell_full_range_derivatives_device(
        fock_, resident_density.alpha, resident_density.beta, resident_density.matrix_elements,
        output, detail, true, qualified_spatial_force_default());
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      output.clear();
      return status;
    }
    const auto coordinates = 3 * system_.atoms.size();
    if (output.size() != 2 * coordinates) {
      output.clear();
      detail = "prepared CUDA full-range shell derivative source shape mismatch";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    (void)expected;
    (void)output;
    detail = "CUDA full-range stationary shell derivatives are unavailable in this build";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status cuda_prepare_force_memory(const dft::CudaKsFinalStateToken& expected,
                                                std::size_t additional_device_bytes,
                                                std::array<std::uint64_t, 4>& receipt,
                                                std::string& detail) {
    if (has_energy_only_df_capacity_promise()) {
      receipt = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    receipt = {};
#if GENERATIVEQC_HAS_CUDA
    if (cuda_)
      return cuda_->prepare_force_memory(expected, additional_device_bytes, receipt, detail);
#else
    (void)expected;
    (void)additional_device_bytes;
#endif
    detail = "CUDA force-memory handoff requires a CUDA KS owner";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  generativeqc_status cuda_integral_gradient_additional_device_bytes(
      const dft::CudaKsFinalStateToken& expected, std::size_t& bytes, std::string& detail) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    bytes = 0;
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_ || backend_ != GENERATIVEQC_BACKEND_CUDA) {
      detail = "CUDA integral derivative capacity requires a CUDA KS owner";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    dft::CudaKsFinalStateToken current;
    const auto status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (current != expected) {
      detail = "CUDA integral derivative capacity token is stale";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (execution_plan_.range_exchange &&
        options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
      if (!range_strategy_ || !range_correction_ || !range_correction_->matches_system(system_) ||
          range_correction_->strategy() != *range_strategy_ ||
          fock_.strategy().backend != scf::FockBackend::Cuda ||
          fock_.strategy().spec.coulomb.approximation != scf::FockApproximation::DensityFitted) {
        detail = "mixed RSH-DF derivative capacity lacks its resolved CUDA providers";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      // Keep cold and warm admission identical: this is the same conservative
      // capacity used before constructing the separate first-order LR owner.
      bytes = execution_plan_.density_fitted_range_exchange
                  ? 0U
                  : ks_provider_bytes(system_, backend_, 1U, KsProviderPurpose::derivative_only);
    }
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    (void)expected;
    detail = "CUDA integral derivative capacity requires CUDA";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  /** Stationary bridge for a full-range DF primary and an independent LR
   * owner (exact by default, fitted only by explicit opt-in). Admission separately qualifies the
   * complete semilocal/nonlocal/moving-grid inventory; this source bridge is not a C force API.
   *
   * Only legacy Direct LR needs a separate lazy derivative owner. Fitted LR
   * retains its own bounded response capability with its forward metric. */
  generativeqc_status mixed_rsh_df_integral_gradient(
      const dft::CudaKsFinalStateToken& expected, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail,
      const std::vector<scf::reference::Matrix>* cached_density,
      const std::vector<scf::reference::Matrix>* cached_weighted_density,
      std::span<const double> cpu_lr_correction = {}, CpuMixedRangeWork* cpu_range = nullptr) {
    if (has_energy_only_df_capacity_promise()) {
      output.clear();
      work = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    output.clear();
    work = {};
    // AUTO retains its descriptor spelling after resolving a CUDA DF primary.
    // Backend/approximation identities below, not that spelling, own execution.
    // Full RI-K RSH delegates 1e+ECP derivatives to density_fitted_integral_gradient
    // (which includes add_ecp_cuda on GPU and host ECP derivatives on CPU) and
    // purely 2e/3c DF-LR response to range_correction_; only Direct LR stays
    // all-electron-only here.
    if (!range_strategy_ || !range_correction_ ||
        (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend_ != GENERATIVEQC_BACKEND_CUDA) ||
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE ||
        options_.precision_mode != GENERATIVEQC_PRECISION_FP64 || !execution_plan_.range_exchange ||
        (!execution_plan_.density_fitted_range_exchange && !system_.ecp_terms.empty()) ||
        !range_correction_->matches_system(system_) ||
        range_correction_->strategy() != *range_strategy_) {
      detail = "mixed RSH-DF stationary sources require live strict-FP64 providers";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto& primary = fock_.strategy();
    const auto& p = primary.spec;
    const auto& correction = *range_strategy_;
    const auto& c = correction.spec;
    const double spin_factor = p.spin == scf::FockSpin::Restricted ? -0.5 : -1.0;
    const double full_coefficient = p.exchange.present ? p.exchange.coefficient : 0.0;
    const auto provider_backend =
        backend_ == GENERATIVEQC_BACKEND_CUDA ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
    const bool matched =
        primary.backend == provider_backend && correction.backend == provider_backend &&
        primary.screening_tolerance == correction.screening_tolerance && p.spin == c.spin &&
        p.derivative_order == 0 && c.derivative_order == 0 && p.coulomb.present &&
        p.coulomb.coefficient == 1.0 && p.coulomb.op == scf::FockOperator::FullRange &&
        p.coulomb.approximation == scf::FockApproximation::DensityFitted &&
        (!p.exchange.present ||
         (p.exchange.op == scf::FockOperator::FullRange &&
          p.exchange.approximation == scf::FockApproximation::DensityFitted)) &&
        !c.coulomb.present && c.exchange.present &&
        (c.exchange.approximation == scf::FockApproximation::Exact ||
         (execution_plan_.density_fitted_range_exchange &&
          c.exchange.approximation == scf::FockApproximation::DensityFitted &&
          correction.metric_relative_threshold == primary.metric_relative_threshold)) &&
        c.exchange.op == scf::FockOperator::LongRange &&
        c.exchange.omega == execution_plan_.range_omega && c.exchange.omega > 0.0 &&
        full_coefficient == spin_factor * execution_plan_.short_range_exchange &&
        c.exchange.coefficient == spin_factor * (execution_plan_.long_range_exchange -
                                                 execution_plan_.short_range_exchange) &&
        std::isfinite(full_coefficient) && std::isfinite(c.exchange.coefficient) &&
        c.exchange.coefficient != 0.0 &&
        expected.identity.model.spins == (p.spin == scf::FockSpin::Restricted ? 1U : 2U);
    if (!matched) {
      detail = "mixed RSH-DF primary/LR correction have incompatible resolved Fock identities";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (cpu_range && (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
                      execution_plan_.density_fitted_range_exchange ||
                      c.exchange.approximation != scf::FockApproximation::Exact ||
                      !scf::native_range_force_available ||
                      !scf::cpu_stationary_direct_force_work_admitted(system_, true, 0, 1))) {
      detail = "native CPU mixed RSH-DF source requires a packaged exact LR correction";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto nc = 3 * system_.atoms.size();
    // Four primary rows, one LR row and five result rows can coexist.
    if (!maximum_bytes || nc > maximum_bytes / (10U * sizeof(double))) {
      detail = "mixed RSH-DF compact source publication exceeds its host budget";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    if ((cached_density == nullptr) != (cached_weighted_density == nullptr)) {
      detail = "mixed RSH-DF cached D/W must be provided together";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    dft::VerifiedKsFinalState exported;
    if (!cached_density) {
      const auto status = read_final_state(expected, true, exported, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      cached_density = &exported.density;
      cached_weighted_density = &exported.weighted_density;
    }
    if (execution_plan_.density_fitted_range_exchange) {
      if (!cpu_lr_correction.empty()) {
        detail = "full RI-K response must not consume a Direct LR correction";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      // C remains KS-owned and token-valid even after primary response consumes
      // its one-shot U. The LR response uses its own radial A/M, never U.
      std::optional<scf::CudaDfBorrowedOccupiedFactor> range_factor;
#if GENERATIVEQC_HAS_CUDA
      if (cuda_ && expected.identity.model.spins == 1) {
        dft::CudaKsResidentOccupiedFactorBinding lease;
        std::string lease_detail;
        const auto lease_status =
            cuda_->resident_final_occupied_factor(expected, lease, lease_detail);
        if (lease_status == GENERATIVEQC_STATUS_SUCCESS) {
          if (!lease) {
            detail = "CUDA KS returned an invalid occupied factor lease for LR response";
            return GENERATIVEQC_STATUS_INTERNAL_ERROR;
          }
          range_factor.emplace(scf::CudaDfBorrowedOccupiedFactor{
              lease.device_id, lease.coefficients, lease.nbf, lease.rank, lease.stream});
        } else if (lease_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                   lease_status != GENERATIVEQC_STATUS_INVALID_ARGUMENT) {
          detail = lease_detail;
          return lease_status;
        }
      }
#endif
      std::vector<double> fitted_four;
      auto status =
          density_fitted_integral_gradient(expected, *cached_density, *cached_weighted_density,
                                           fitted_four, maximum_bytes, work, detail, true);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      const auto& alpha = cached_density->at(0);
      const scf::reference::Matrix beta =
          cached_density->size() == 2 ? cached_density->at(1) : scf::reference::Matrix{};
      const auto fitted_lr =
          range_factor ? range_correction_->retained_exchange_derivative_with_occupied_factor(
                             alpha, *range_factor)
                       : range_correction_->retained_energy_derivative(alpha, beta);
      status = dft::compose_mixed_rsh_df_integral_sources(
          fitted_four, fitted_lr, nc, full_coefficient, c.exchange.coefficient, output, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      work[3] = std::max<std::uint64_t>(work[3], 10U * nc * sizeof(double));
      dft::CudaKsFinalStateToken current;
      status = final_state_token(current, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS || current != expected) {
        output.clear();
        detail = "RI-K source token changed during response";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      scf::CpuStationaryExactLrGradient native_lr;
      if (cpu_range) {
        dft::CudaKsFinalStateToken current;
        const auto status = final_state_token(current, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        if (current != expected || !cpu_lr_correction.empty() ||
            cached_density->size() != expected.identity.model.spins) {
          detail = "native CPU mixed RSH-DF density snapshot is stale or inconsistent";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        const auto beta = cached_density->size() == 2
                              ? std::span<const double>(cached_density->at(1))
                              : std::span<const double>();
        native_lr = scf::cpu_stationary_exact_lr_correction(
            basis_, cached_density->front(), beta, expected.identity.model.spins,
            c.exchange.coefficient, c.exchange.omega, cpu_range->maximum_bytes);
        cpu_lr_correction = native_lr.sources;
      }
      if (cpu_lr_correction.size() != nc) {
        detail = "mixed RSH-DF CPU source requires one compact LR correction";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      std::vector<double> fitted_four;
      auto status =
          density_fitted_integral_gradient(expected, *cached_density, *cached_weighted_density,
                                           fitted_four, maximum_bytes, work, detail, true);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      status = dft::compose_mixed_rsh_df_integral_sources(fitted_four, cpu_lr_correction, nc,
                                                          full_coefficient, c.exchange.coefficient,
                                                          output, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      work[3] = std::max<std::uint64_t>(work[3], 10U * nc * sizeof(double));
      dft::CudaKsFinalStateToken current;
      status = final_state_token(current, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS || current != expected) {
        output.clear();
        detail = "mixed RSH-DF CPU source token changed during response";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (cpu_range)
        cpu_range->usage = {native_lr.numeric_capacity, native_lr.canonical_ao_quartets,
                            native_lr.primitive_records, native_lr.recurrence_evaluations};
      detail.clear();
      return GENERATIVEQC_STATUS_SUCCESS;
    }
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_ || !cpu_lr_correction.empty()) {
      detail = "mixed RSH-DF CUDA source requires its resident density owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    dft::CudaKsResidentDensityBinding resident;
    auto status = cuda_->resident_final_density(expected, resident, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto nbf = fock_.diagnostic().nbf;
    if (!resident || resident.device_id != expected.identity.model.device ||
        resident.matrix_elements != nbf * nbf || resident.spins != expected.identity.model.spins ||
        !resident.stream) {
      detail = "mixed RSH-DF resident density disagrees with the live KS token";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    // The independent value-side range owner remains untouched; the
    // derivative-only lease is a separate, lazy provider with identical
    // operator/omega/spin/geometry and a charged direct-workspace budget.
    // This derivative owner was not paid for by the energy-only SCF plan.
    // Charge it on every call, including reuse, before creating any storage;
    // maximum_bytes independently bounds compact host and additional device use.
    const auto derivative_device_bytes =
        range_derivative_correction_
            ? range_derivative_correction_->diagnostic().device_bytes
            : ks_provider_bytes(system_, backend_, 1U, KsProviderPurpose::derivative_only);
    std::size_t primary_device_bytes{};
    status = dft::mixed_rsh_df_primary_device_allowance(maximum_bytes, derivative_device_bytes,
                                                        primary_device_bytes, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!range_derivative_correction_) {
      try {
        range_derivative_correction_ = std::make_unique<scf::PreparedFockPlan>(
            system_, nullptr, *range_strategy_, resident.device_id, derivative_device_bytes, 1U);
      } catch (const std::bad_alloc&) {
        detail = "mixed RSH-DF LR derivative source exceeded its provider budget";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      } catch (const std::exception& error) {
        detail = error.what();
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
    }
    const auto lr_binding =
        scf::prepared_cuda_direct_derivative_binding(*range_derivative_correction_);
    if (!lr_binding || lr_binding.device_id != resident.device_id || lr_binding.nbf != nbf ||
        range_derivative_correction_->strategy() != correction ||
        !range_derivative_correction_->matches_system(system_) ||
        lr_binding.retained_device_bytes > derivative_device_bytes) {
      detail = "mixed RSH-DF independent LR source lacks a matching first-order lease";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }

    std::vector<double> fitted_four;
    status = density_fitted_integral_gradient(expected, *cached_density, *cached_weighted_density,
                                              fitted_four, maximum_bytes, work, detail, true,
                                              primary_device_bytes);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

    // The KS final D is produced on its own stream. The isolated LR gradient
    // kernel must wait on that exact producer before dereferencing resident D.
    // An event records the dependency without a host/device-wide synchronize.
    {
      runtime::CudaDeviceScope device_scope(resident.device_id, std::nothrow);
      if (device_scope.status() != cudaSuccess) {
        detail = std::string("mixed RSH-DF device selection: ") +
                 cudaGetErrorString(device_scope.status());
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      cudaEvent_t density_ready{};
      auto cuda_status = cudaEventCreateWithFlags(&density_ready, cudaEventDisableTiming);
      if (cuda_status != cudaSuccess) {
        detail = std::string("mixed RSH-DF density event: ") + cudaGetErrorString(cuda_status);
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      const auto producer = static_cast<cudaStream_t>(resident.stream);
      const auto recorded = cudaEventRecord(density_ready, producer);
      const auto waited = recorded == cudaSuccess
                              ? cudaStreamWaitEvent(lr_binding.stream, density_ready, 0)
                              : recorded;
      (void)cudaEventDestroy(density_ready);
      if (waited != cudaSuccess) {
        detail = std::string("mixed RSH-DF LR density dependency: ") + cudaGetErrorString(waited);
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
    }

    std::vector<double> direct_lr;
    status = scf::execute_prepared_cuda_direct_long_range_derivatives_device(
        *range_derivative_correction_, resident.alpha, resident.beta, resident.matrix_elements,
        direct_lr, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    status = dft::compose_mixed_rsh_df_integral_sources(
        fitted_four, direct_lr, nc, full_coefficient, c.exchange.coefficient, output, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    // Slot 2 is the mixed bridge's additional-device peak: its lazy LR
    // owner coexists with one-electron staging. DF J/K response resources
    // remain outside this deliberately partial nine-slot resource scope.
    if (work[2] > maximum_bytes || lr_binding.retained_device_bytes > maximum_bytes - work[2]) {
      output.clear();
      detail = "mixed RSH-DF additional derivative storage exceeds its device budget";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    // Slot 0 remains the primary SCF-owned bytes; do not double-charge LR.
    work[2] += lr_binding.retained_device_bytes;
    work[3] = std::max<std::uint64_t>(work[3], 10U * nc * sizeof(double));
    dft::CudaKsFinalStateToken current;
    status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS || current != expected) {
      output.clear();
      detail = "mixed RSH-DF final-state source token changed during response";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    (void)expected;
    (void)output;
    (void)maximum_bytes;
    (void)work;
    (void)cached_density;
    (void)cached_weighted_density;
    detail = "mixed RSH-DF stationary sources require CUDA";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status cuda_integral_gradient(
      const dft::CudaKsFinalStateToken& expected, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail,
      const std::vector<scf::reference::Matrix>* cached_density = nullptr,
      const std::vector<scf::reference::Matrix>* cached_weighted_density = nullptr,
      bool combined_two_electron = false, bool separate_ecp = false) {
    if (has_energy_only_df_capacity_promise()) {
      output.clear();
      work = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_ || separate_ecp != !system_.ecp_terms.empty())
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const bool fitted = options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
    if (separate_ecp && (fitted || execution_plan_.range_exchange || combined_two_electron))
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (fitted && execution_plan_.range_exchange && !combined_two_electron)
      return mixed_rsh_df_integral_gradient(expected, output, maximum_bytes, work, detail,
                                            cached_density, cached_weighted_density);
    if (fitted && ks_fitted_derivative_order(fock_.strategy(), backend_) == 0) {
      detail =
          "CUDA density-fitted stationary derivatives require the qualified semilocal DF-J domain";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const bool range_exchange = execution_plan_.range_exchange;
    if (combined_two_electron && (fitted || range_exchange)) {
      detail = "combined stationary two-electron derivative requires full-range Direct sources";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (range_exchange != range_strategy_.has_value()) {
      detail = "CUDA stationary integral gradient has inconsistent range-exchange ownership";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if ((cached_density == nullptr) != (cached_weighted_density == nullptr)) {
      detail = "cached CUDA stationary D/W must be supplied together";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    // Only the already exported, token-bound Direct RSH density is a key.
    // This experiment introduces no new host density export and never reuses W.
    const auto* reuse_policy = std::getenv("GENERATIVEQC_KS_INTEGRAL_RESPONSE_REUSE");
    const bool reuse_response = reuse_policy && std::string_view(reuse_policy) == "1" && !fitted &&
                                range_exchange && cached_density &&
                                !std::getenv("GENERATIVEQC_DIRECT_SHELL_DERIVATIVE_FALLBACK");
    const auto response_cache_limit = std::min<std::size_t>(64U << 20, maximum_bytes / 4);
    if (!reuse_response || integral_response_cache_.bytes() > response_cache_limit)
      integral_response_cache_.clear();
    const auto transfers_before = cuda_->transfers();
    dft::VerifiedKsFinalState exported_state;
    generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
    if (!cached_density && fitted) {
      status = read_final_state(expected, true, exported_state, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      cached_density = &exported_state.density;
      cached_weighted_density = &exported_state.weighted_density;
    }
    const auto& model = expected.identity.model;
    const auto device = model.device;
    const auto bytes = maximum_bytes - integral_response_cache_.bytes();
    const auto derivative_source = scf::prepared_cuda_direct_derivative_binding(fock_);
    if (!fitted && !derivative_source) {
      detail = "CUDA integral gradient requires a retained prepared Direct derivative source";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    const auto spins = model.spins;
    const auto nbf = fock_.diagnostic().nbf;
    const auto matrix_elements = nbf * nbf;
    if (!nbf) {
      detail = "CUDA stationary derivative source has an empty AO basis";
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    const auto valid_cached = [&](const auto& blocks) {
      return blocks.size() == spins &&
             std::all_of(blocks.begin(), blocks.end(),
                         [&](const auto& matrix) { return matrix.size() == matrix_elements; });
    };
    if (cached_density &&
        (!valid_cached(*cached_density) || !valid_cached(*cached_weighted_density))) {
      detail = "cached CUDA stationary D/W has an incompatible spin or AO shape";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (!fitted && (derivative_source.device_id != device || derivative_source.nbf != nbf)) {
      detail = "CUDA stationary Direct derivative source disagrees with the live KS owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    dft::CudaKsResidentDensityBinding resident_density;
    status = cuda_->resident_final_density(expected, resident_density, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!resident_density || resident_density.device_id != device ||
        resident_density.matrix_elements != matrix_elements || resident_density.spins != spins) {
      detail = "CUDA stationary derivative density is incompatible with the prepared Fock owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    dft::CudaKsResidentStationaryWeightsBinding resident_weights;
    if (cached_density) {
      status = cuda_->resident_final_stationary_weights(expected, resident_weights, detail);
    } else {
      // Direct sources need only resident D/W. The native owner authenticates
      // and validates them without manufacturing a detached host snapshot.
      dft::KsFinalStateDiagnostic resident_diagnostic;
      status = cuda_->prepare_resident_final_stationary_weights(expected, resident_weights,
                                                                resident_diagnostic, detail);
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (!resident_weights || resident_weights.device_id != device ||
        resident_weights.matrix_elements != matrix_elements || resident_weights.spins != spins) {
      detail = "CUDA stationary one-electron D/W is incompatible with the prepared Fock owner";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const auto transfers_after = cuda_->transfers();
    // Both Direct and DF sources belong to the already-budgeted SCF owner.
    // Report retained provider bytes without charging them again to the
    // stationary consumer's additional-device allowance.
    work = {fitted ? fock_.diagnostic().device_bytes : derivative_source.retained_device_bytes,
            0,
            0,
            0,
            0,
            0,
            transfers_after.final_state_d2h_bytes - transfers_before.final_state_d2h_bytes,
            transfers_after.final_state_reads - transfers_before.final_state_reads,
            transfers_after.synchronizations - transfers_before.synchronizations};
    scf::OneElectronGradientResources one;
    const auto nc = 3 * system_.atoms.size();
    std::vector<double> candidate;
    candidate.reserve((combined_two_electron ? 3 : range_exchange ? 5 : 4) * nc);
    std::vector<double> hcore, pulay, value;
    status = GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (!fitted)
      status = scf::execute_prepared_cuda_stationary_one_electron_pair(
          fock_.cuda_direct_source(), resident_weights.density, resident_weights.weighted_density,
          resident_weights.matrix_elements, bytes, hcore, pulay, detail, &one);
    // The retained Direct pair uses ionic charges and does not add the residual
    // ECP operator. The generic pair includes it in Hcore, so it cannot back
    // the explicitly separated publication.
    if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && !separate_ecp)
      status = scf::execute_cuda_stationary_one_electron_pair(
          device, system_, {}, {}, scf::cuda_policy::one_electron_derivative_mapping_requested(),
          bytes, hcore, pulay, detail, &one, resident_weights.density,
          resident_weights.weighted_density);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      const bool retry_without_cache =
          status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && integral_response_cache_.bytes() != 0;
      integral_response_cache_.clear();
      if (retry_without_cache)
        return cuda_integral_gradient(expected, output, maximum_bytes, work, detail, cached_density,
                                      cached_weighted_density, combined_two_electron, separate_ecp);
      return status;
    }
    work[2] = std::max<std::uint64_t>(work[2], one.device_bytes);
    work[3] = std::max<std::uint64_t>(work[3], one.host_numeric_bytes);
    work[4] += one.host_to_device_bytes;
    work[5] += one.device_to_host_bytes;
    candidate.insert(candidate.end(), hcore.begin(), hcore.end());
    candidate.insert(candidate.end(), pulay.begin(), pulay.end());
    if (fitted) {
      try {
        value = spins == 1 ? fock_.retained_energy_derivative(cached_density->at(0))
                           : fock_.retained_energy_derivative(cached_density->at(0),
                                                              cached_density->at(1));
      } catch (const std::bad_alloc&) {
        detail = "CUDA density-fitted stationary response exceeded its retained budget";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      } catch (const std::invalid_argument& error) {
        detail = error.what();
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      } catch (const std::exception& error) {
        detail = error.what();
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
      if (value.size() != nc) {
        detail = "CUDA density-fitted stationary response returned the wrong coordinate shape";
        return GENERATIVEQC_STATUS_INTERNAL_ERROR;
      }
      candidate.insert(candidate.end(), value.begin(), value.end());
      // Semilocal DF is deliberately J-only. Keep the stationary runtime's
      // canonical four-source layout without manufacturing exchange work.
      candidate.insert(candidate.end(), nc, 0.0);
    } else {
      runtime::df_progress::Scope response_trace("ks_integral_response", "cuda_completed");
      const bool hit = reuse_response && integral_response_cache_.matches(*cached_density, 3 * nc,
                                                                          response_cache_limit);
      if (hit) {
        const auto retained = integral_response_cache_.response();
        value.assign(retained.begin(), retained.end());
        status = GENERATIVEQC_STATUS_SUCCESS;
      } else {
        integral_response_cache_.clear();
        status = range_exchange
                     ? scf::execute_prepared_cuda_direct_rsh_energy_derivatives_device(
                           fock_, *range_strategy_, resident_density.alpha, resident_density.beta,
                           resident_density.matrix_elements, value, detail)
                     : scf::execute_prepared_cuda_direct_shell_full_range_derivatives_device(
                           fock_, resident_density.alpha, resident_density.beta,
                           resident_density.matrix_elements, value, detail, !combined_two_electron,
                           qualified_spatial_force_default());
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        // Reserve room for both transient one-electron work and publication;
        // refusal or allocation failure leaves the ordinary computed value.
        const auto publication_bytes = 8 * (candidate.capacity() + value.capacity());
        const auto used_host = work[3] + publication_bytes;
        const auto available = used_host < maximum_bytes ? maximum_bytes - used_host : 0;
        if (reuse_response && value.size() == 3 * nc)
          integral_response_cache_.store(*cached_density, value,
                                         std::min<std::uint64_t>(response_cache_limit, available));
      }
      runtime::df_progress::Scope::number("density_key_hit", hit);
      runtime::df_progress::Scope::number("two_electron_response_evaluations", hit ? 0 : 1);
      runtime::df_progress::Scope::number("retained_host_bytes", integral_response_cache_.bytes());
      response_trace.finish(hit ? "exact_density_reuse" : "computed");
      candidate.insert(candidate.end(), value.begin(), value.end());
    }
    // Slot 1 is retained source host preparation, separate from the transient
    // one-electron peak in slot 3. The prepared owner reports this same slab.
    work[1] = integral_response_cache_.bytes();
    output = std::move(candidate);
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status native_cuda_stationary_gradient(
      const dft::CudaKsFinalStateToken& expected, std::size_t maximum_device_bytes,
      std::vector<double>& output, dft::CudaStationaryResources& resources, std::string& detail,
      scf::DirectForcePrecisionRequest* precision = nullptr) {
    auto status = native_cuda_stationary_gradient_once(expected, maximum_device_bytes, output,
                                                       resources, detail, precision);
    if (status != GENERATIVEQC_STATUS_OUT_OF_MEMORY || !retire_automatic_force_tile())
      return status;
    // Only optional automatic storage may shrink. Drain the failed controller
    // before retrying the whole force at the same authenticated density token;
    // consumed projection leases are re-queried, never reused from the failure.
    output.clear();
    resources = {};
    return native_cuda_stationary_gradient_once(expected, maximum_device_bytes, output, resources,
                                                detail, precision);
  }

  /** One-way, bounded retreat from an automatically enlarged force owner. */
  bool retire_automatic_force_tile() {
#if GENERATIVEQC_HAS_CUDA
    if (!automatic_force_tile_enlarged_) return false;
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
      throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(pending));
    stationary_controller_.reset();
    last_native_force_token_.reset();
    options_.xc_force_tile_points = 256;
    automatic_force_tile_enlarged_ = false;
    return true;
#else
    return false;
#endif
  }

  generativeqc_status native_cuda_stationary_gradient_once(
      const dft::CudaKsFinalStateToken& expected, std::size_t maximum_device_bytes,
      std::vector<double>& output, dft::CudaStationaryResources& resources, std::string& detail,
      scf::DirectForcePrecisionRequest* precision = nullptr) {
    if (has_energy_only_df_capacity_promise()) {
      output.clear();
      resources = {};
      detail = "CUDA DF derivatives are not admitted by this energy-only capacity promise";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    resources = {};
    detail.clear();
#if GENERATIVEQC_HAS_CUDA
    const auto current = [&] {
      dft::CudaKsFinalStateToken token;
      std::string token_detail;
      return cuda_ &&
             cuda_->final_state_token(token, token_detail) == GENERATIVEQC_STATUS_SUCCESS &&
             token == expected;
    };
    if (!current()) {
      detail = "native CUDA stationary gradient requires the exact live final-state token";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    if (options_.precision_mode == GENERATIVEQC_PRECISION_AUTO && !expected.strict_physical_fock &&
        !expected.relaxed_stationarity) {
      detail = "native CUDA AUTO stationary gradient requires a strict FP64 final physical Fock";
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    // Private probes can qualify complete d-shell providers. Public requests
    // must first pass the immutable application-budget/model admission above.
    const auto* binding = admitted_cuda_stationary_binding();
    if (!binding) {
      detail = "native CUDA stationary profile is unavailable for this scientific model";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    try {
      if (stationary_controller_ &&
          stationary_controller_->resources().device_upper_bytes > maximum_device_bytes) {
        detail = "retained native CUDA stationary controller exceeds the new device allowance";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      // The controller's shape plan includes grid/provider scratch. Charge only
      // storage not already retained on a replay, before creating any force owner.
      const auto capacity = dft::cuda_stationary_capacity(
          *binding, basis_.natom, basis_.nao, basis_.nprimitive, grid_.point_count(),
          options_.stationary_tile_points(), precision && precision->mixed_grid,
          options_.nonlocal_grid ? options_.nonlocal_grid->point_count() : 0);
      // Preserve the public nonlocal sub-budget as well as the complete force
      // allowance. SCF capacity does not authorize a larger derivative owner.
      if (capacity.nonlocal_device_bytes > execution_plan_.nonlocal_maximum_bytes) {
        detail = "native nonlocal force exceeds nonlocal_maximum_bytes";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      const auto envelope = std::min(maximum_device_bytes, capacity.cached_device_bytes);
      const auto retained =
          stationary_controller_ ? stationary_controller_->resources().device_upper_bytes : 0;
      std::array<std::uint64_t, 4> memory_receipt{};
      auto memory_status = cuda_->prepare_force_memory(
          expected, envelope > retained ? envelope - retained : 0, memory_receipt, detail);
      if (memory_status != GENERATIVEQC_STATUS_SUCCESS) return memory_status;
      if (!stationary_controller_) {
        stationary_controller_ = std::make_unique<dft::CudaStationaryController>(
            system_, basis_, grid_, *binding, expected.identity.model.device,
            options_.stationary_tile_points(), maximum_device_bytes,
            nonlocal_ ? (options_.nonlocal_grid ? options_.nonlocal_grid : &grid_) : nullptr);
      }
      dft::CudaKsResidentDensityBinding density;
      auto status = cuda_->resident_final_density(expected, density, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      dft::CudaKsResidentStationaryWeightsBinding weights;
      dft::KsFinalStateDiagnostic diagnostic;
      status =
          cuda_->prepare_resident_final_stationary_weights(expected, weights, diagnostic, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      dft::CudaKsResidentNonlocalFeaturesBinding features;
      if (nonlocal_) {
        status = cuda_->resident_final_nonlocal_features(expected, features, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      }
      dft::CudaKsResidentOccupiedFactorBinding factor;
      if (execution_plan_.density_fitted_range_exchange && density.spins == 1) {
        status = cuda_->resident_final_occupied_factor(expected, factor, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS && status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED)
          return status;
      }
      dft::CudaKsResidentFittedProjectionBinding projection;
      if (density.spins == 1 && fock_.strategy().spec.exchange.present &&
          fock_.strategy().spec.exchange.approximation == scf::FockApproximation::DensityFitted) {
        // Reuse only the final K producer's authenticated factor/projection.
        // A prior force may have consumed its scratch lease; repeated force
        // calls then retain the bounded ordinary response at the same token.
        std::string projection_detail;
        const auto projection_status =
            cuda_->resident_final_fitted_projection(expected, projection, projection_detail);
        if (projection_status != GENERATIVEQC_STATUS_SUCCESS &&
            projection_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
            projection_status != GENERATIVEQC_STATUS_INVALID_ARGUMENT) {
          detail = projection_detail;
          return projection_status;
        }
      }
      status = stationary_controller_->gradient(
          density, weights, fock_, current, output, detail,
          qualified_spatial_force_default(precision), precision,
          range_strategy_ ? &*range_strategy_ : nullptr, nonlocal_ ? &features : nullptr,
          range_derivative_correction_ ? range_derivative_correction_.get()
                                       : range_correction_.get(),
          projection ? &projection : nullptr, factor ? &factor : nullptr);
      if (status == GENERATIVEQC_STATUS_NUMERICAL_FAILURE && precision &&
          (precision->mixed_geometry || precision->mixed_grid)) {
        // Failed geometry never publishes a partial result. Reset every source
        // and retry the complete gradient once in FP64 at the SAME final token.
        // Driver, token and resource failures must not masquerade as rounding.
        // The first attempt may have consumed U; never lend it to this retry.
        ++precision->geometry_retries;
        detail.clear();
        status = stationary_controller_->gradient(
            density, weights, fock_, current, output, detail, qualified_spatial_force_default(),
            nullptr, range_strategy_ ? &*range_strategy_ : nullptr, nonlocal_ ? &features : nullptr,
            range_derivative_correction_ ? range_derivative_correction_.get()
                                         : range_correction_.get(),
            nullptr, factor ? &factor : nullptr);
      }
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        resources = stationary_controller_->resources();
        last_native_force_token_ = expected;
      } else
        stationary_controller_.reset();
      return status;
    } catch (const std::bad_alloc&) {
      detail = "native CUDA stationary host/device allocation or admission failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const generativeqc::Error& failure) {
      stationary_controller_.reset();
      detail = failure.what();
      return failure.status();
    } catch (const std::invalid_argument& failure) {
      detail = failure.what();
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    } catch (const std::exception& failure) {
      stationary_controller_.reset();
      detail = failure.what();
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
#else
    detail = "native CUDA stationary gradient requires a CUDA build";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  generativeqc_status automatic_artifact_diagnostic(KsAutomaticArtifactDiagnostic& output,
                                                    std::string& detail) const {
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_ || !execution_plan_.automatic_program) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    dft::CudaKsFinalStateToken token;
    const auto status = cuda_->final_state_token(token, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto* point =
        execution_plan_.user_point
            ? execution_plan_.user_point->cuda_program
            : dft::generated::automatic_cuda_point_entry(ks_xc_functional_code(execution_plan_));
    if (!point) return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    const auto* binding = admitted_cuda_stationary_binding();
    const bool completed = binding && stationary_controller_ && last_native_force_token_ &&
                           *last_native_force_token_ == token;
    KsAutomaticArtifactDiagnostic value;
    value.identities = {point->identifier,
                        point->expression_identity,
                        point->source_identity,
                        binding ? binding->profile : "",
                        binding ? binding->plan_identity : "",
                        binding ? binding->source_identity : "",
                        completed ? "none"
                        : binding ? "force-not-executed-at-current-token"
                                  : "force-artifact-or-context-unavailable",
                        binding ? binding->consumer_identity : "",
                        binding ? binding->consumer_profile : "",
                        point->polarized_executable_identity,
                        point->restricted_executable_identity};
    // The private user binding is heap-owned. Identify the loaded force
    // module by its constructor callback, not by that copied descriptor.
    const void* force_artifact = binding;
    if (binding && execution_plan_.user_point)
      force_artifact = reinterpret_cast<const void*>(binding->create);
    value.artifact_owners = {point, force_artifact,
                             completed && binding->point_program
                                 ? reinterpret_cast<const void*>(point->launch_stationary)
                                 : reinterpret_cast<const void*>(point->launch),
                             binding ? reinterpret_cast<const void*>(binding->geometry) : nullptr};
    value.work[0] = completed;
    value.work[1] = point->domain_version;
    value.work[2] = execution_plan_.spin_channels;
    value.work[3] = binding ? binding->source_count : 0;
    if (completed) {
      const auto& resources = stationary_controller_->resources();
      if (!resources.cached_geometry) value.identities[6] = "minimum-workspace";
      const std::array<std::uint64_t, 6> capacity{resources.device_upper_bytes,
                                                  resources.minimum_device_bytes,
                                                  resources.grid_numeric_bytes,
                                                  resources.stationary_numeric_bytes,
                                                  resources.grid_provider_allowance_bytes,
                                                  resources.grid_provider_retained_bytes};
      std::copy(capacity.begin(), capacity.end(), value.work.begin() + 4);
      std::copy(resources.stationary_work.begin(), resources.stationary_work.end(),
                value.work.begin() + 10);
      const auto& grid = resources.grid_work;
      const std::array<std::uint64_t, 6> grid_work{
          grid.evaluation_points,    grid.evaluation_tiles,          grid.ao_jet_values,
          grid.projection_fma_pairs, grid.identical_spin_copy_bytes, grid.feature_passes};
      std::copy(grid_work.begin(), grid_work.end(), value.work.begin() + 34);
      std::copy(resources.point_work.begin(), resources.point_work.end(), value.work.begin() + 40);
    }
    output = value;
    return GENERATIVEQC_STATUS_SUCCESS;
#else
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
  }

  const dft::CudaStationaryBinding* cuda_stationary_shape_binding() const noexcept {
    if (backend_ != GENERATIVEQC_BACKEND_CUDA) return {};
    const bool all_electron = system_.ecp_terms.empty() &&
                              std::none_of(system_.atoms.begin(), system_.atoms.end(),
                                           [](const auto& atom) { return atom.ecp_core != 0; });
    std::size_t maximum_angular = 0;
    for (const auto& shell : system_.shells)
      maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
    return native_cuda_stationary_binding(execution_plan_, options_, grid_.spec(), all_electron,
                                          maximum_angular, basis_.nao, basis_.natom, false,
                                          system_.basis_representation);
  }

  const dft::CudaStationaryBinding* admitted_cuda_stationary_binding() const noexcept {
    if (backend_ != GENERATIVEQC_BACKEND_CUDA) return {};
    if (ks_is_wb97x_rks(execution_plan_) &&
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
        (!fock_.density_fitting_response_valid() || !range_correction_ ||
         (execution_plan_.density_fitted_range_exchange &&
          !range_correction_->density_fitting_response_valid())))
      return {};
    if (execution_plan_.automatic_program &&
        !dft::generated::host_range_point(execution_plan_.functional) &&
        options_.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
        !fock_.density_fitting_response_valid())
      return {};
    return cuda_stationary_shape_binding();
  }

  /** Both capacity planning and execution consume the same budget/model gate.
   * In particular, strict SCF does not imply strict derivative arithmetic. */
  std::uint64_t application_gradient_qualification() const noexcept {
    const auto* binding = admitted_cuda_stationary_binding();
    if (!binding) return 0;
    std::size_t maximum_angular = 0;
    for (const auto& shell : system_.shells)
      maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
    return dft::application_gradient_qualification(
        *binding, options_.application_precision_budget, basis_.nao, basis_.natom, maximum_angular,
        {options_.energy_tolerance, options_.density_tolerance, options_.screening_tolerance});
  }

  generativeqc_status native_cuda_stationary_capacity(dft::CudaStationaryCapacity& capacity,
                                                      std::string& detail) const {
    const auto* binding = admitted_cuda_stationary_binding();
    if (!binding) {
      detail = "native CUDA stationary capacity is unavailable for this prepared context";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    try {
      const auto candidate = dft::cuda_stationary_capacity(
          *binding, basis_.natom, basis_.nao, basis_.nprimitive, grid_.point_count(),
          options_.stationary_tile_points(), application_gradient_qualification() != 0,
          options_.nonlocal_grid ? options_.nonlocal_grid->point_count() : 0);
      capacity = candidate;
      detail.clear();
      return GENERATIVEQC_STATUS_SUCCESS;
    } catch (const std::bad_alloc&) {
      detail = "native CUDA stationary capacity metadata allocation failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    } catch (const std::exception& error) {
      detail = error.what();
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
  }

  generativeqc_status native_cuda_stationary_limit(std::size_t maximum_device_bytes,
                                                   std::string& detail) {
    dft::CudaStationaryCapacity capacity;
    auto status = native_cuda_stationary_capacity(capacity, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    bool retained_exceeds_allowance = false;
#if GENERATIVEQC_HAS_CUDA
    retained_exceeds_allowance =
        stationary_controller_ &&
        stationary_controller_->resources().device_upper_bytes > maximum_device_bytes;
#endif
    if ((maximum_device_bytes < capacity.minimum_device_bytes || retained_exceeds_allowance) &&
        retire_automatic_force_tile()) {
      status = native_cuda_stationary_capacity(capacity, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    if (maximum_device_bytes < capacity.minimum_device_bytes) {
      detail = "native CUDA stationary allowance is below the complete consumer minimum";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
#if GENERATIVEQC_HAS_CUDA
    if (stationary_controller_ &&
        stationary_controller_->resources().device_upper_bytes > maximum_device_bytes) {
      detail = "retained native CUDA stationary controller exceeds the new item allowance";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
#endif
    stationary_device_allowance_ = maximum_device_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  /** Give SCF the already-owned force envelope before it chooses where to
   * prepare its warm energy. Energy-only requests clear an older force hint. */
  void set_following_force_memory(bool compute_forces) {
#if GENERATIVEQC_HAS_CUDA
    if (!cuda_) return;
    std::size_t additional{};
    if (compute_forces) {
      // Match native_cuda_stationary_gradient's imminent allocation exactly.
      // The hint only prevents deferring work past an expected source eviction;
      // force allocation, retirement and resource failure retain their owners.
      dft::CudaStationaryCapacity capacity;
      std::string detail;
      const auto status = native_cuda_stationary_capacity(capacity, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) throw MethodError(status, detail);
      const auto envelope =
          std::min(stationary_device_allowance_.value_or(capacity.cached_device_bytes),
                   capacity.cached_device_bytes);
      const auto retained =
          stationary_controller_ ? stationary_controller_->resources().device_upper_bytes : 0;
      additional = envelope > retained ? envelope - retained : 0;
    }
    cuda_->set_following_force_request(compute_forces, additional);
#else
    (void)compute_forces;
#endif
  }

  /** The native single-system and batch entry points consume identical
   * token-qualified stationary sources and one complete force sink. */
  void add_prepared_native_forces(Result& result) {
    runtime::DeviceCapacityScope capacity_scope(capacity_);
    if (!supports_native_gga_force())
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "native DFT analytic forces are unqualified for this prepared context (#2151)");
    if (!result.convergence.converged) return;
    runtime::web_job_progress::report(runtime::web_job_progress::Phase::Forces);
    dft::CudaKsFinalStateToken token;
    dft::VerifiedKsFinalState frame;
    std::string detail;
    auto status = final_state_token(token, detail);
#if GENERATIVEQC_HAS_CUDA
    if (cosx_) {
      if (status == GENERATIVEQC_STATUS_SUCCESS)
        status = read_final_state(token, true, frame, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        throw MethodError(status, detail.empty() ? "COSX final state unavailable" : detail);
      fock_.ensure_one_electron_derivatives();
      const auto& one = fock_.one_electron();
      const bool unrestricted = frame.density.size() == 2;
      const auto two = unrestricted ? cosx_->energy_derivative(frame.density[0], frame.density[1])
                                    : cosx_->energy_derivative(frame.density[0]);
      auto forces = unrestricted ? scf::gradient::analytic_uhf_forces(
                                       one, frame.density[0], frame.density[1],
                                       frame.weighted_density[0], frame.weighted_density[1], two)
                                 : scf::gradient::analytic_forces(one, frame.density[0],
                                                                  frame.weighted_density[0], two);
      const auto xc = execution_plan_.automatic_program
                          ? dft::stationary_program_xc_derivative(
                                basis_, grid_, frame.density, options_.stationary_tile_points(),
                                *execution_plan_.automatic_program)
                          : dft::stationary_curated_xc_derivative(
                                basis_, grid_, frame.density, options_.stationary_tile_points(),
                                execution_plan_.semilocal_family, options_.semilocal_exchange_scale,
                                options_.semilocal_correlation_scale);
      if (xc.gradient.size() != forces.size())
        throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR, "COSX force source shape mismatch");
      for (std::size_t coordinate = 0; coordinate < forces.size(); ++coordinate) {
        forces[coordinate] -= xc.gradient[coordinate];
        if (!std::isfinite(forces[coordinate]))
          throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "nonfinite COSX force");
      }
      result.forces.swap(forces);
      return;
    }
#endif
    if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      dft::CudaStationaryCapacity capacity;
      if (status == GENERATIVEQC_STATUS_SUCCESS)
        status = native_cuda_stationary_capacity(capacity, detail);
      std::vector<double> gradient;
      dft::CudaStationaryResources resources;
      scf::DirectForcePrecisionRequest precision;
      const auto qualification = application_gradient_qualification();
      const bool application = qualification != 0;
      precision.mixed_weighted = application;
      precision.mixed_geometry = application;
      precision.mixed_grid = application;
      if (status == GENERATIVEQC_STATUS_SUCCESS)
        status = native_cuda_stationary_gradient(
            token, stationary_device_allowance_.value_or(capacity.cached_device_bytes), gradient,
            resources, detail, application ? &precision : nullptr);
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        throw MethodError(status, detail.empty() ? "native CUDA DFT force unavailable" : detail);
      for (auto& value : gradient) value = -value;
      result.forces.swap(gradient);
      if (result.ks_diagnostic && result.ks_diagnostic->execution_selection) {
        auto& selection = *result.ks_diagnostic->execution_selection;
        selection.force_tile_points = resources.force_tile_points;
        selection.compact_xc_force_matched =
            compact_force_tile_matched_ && resources.force_tile_points == selection.scf_tile_points;
      }
      if (application) {
        result.precision_work.gradient = {1, precision.mixed_weighted, precision.geometry_points,
                                          precision.grid_points, precision.geometry_retries};
        result.precision_work.gradient_qualification = qualification;
      }
      return;
    }
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = read_final_state(token, true, frame, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw MethodError(status, detail.empty() ? "native DFT final state unavailable" : detail);

    auto retained_bytes = host_numeric_capacity();
    for (const auto* matrices : {&frame.density, &frame.fock, &frame.weighted_density})
      for (const auto& matrix : *matrices)
        retained_bytes = runtime::add_capacity(retained_bytes, runtime::vector_bytes(matrix));
    for (const auto& orbital : frame.orbitals)
      retained_bytes = runtime::add_capacity(
          retained_bytes, runtime::vector_capacities(orbital.values, orbital.vectors));
    if (result.ks_diagnostic)
      retained_bytes = runtime::add_capacity(retained_bytes,
                                             runtime::vector_bytes(result.ks_diagnostic->history));
    runtime::CpuRetainedCapacity retained(retained_bytes);

    std::vector<double> integrals;
    std::array<std::uint64_t, 9> work{};
    // Bound owned source/weight buffers separately from the retained SCF owner
    // and DF response providers. This is not an allocator/recurrence census.
    status = prepared_integral_gradient(token, frame.density, frame.weighted_density, integrals,
                                        dft::cpu_stationary_force_source_bytes, work, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw MethodError(status, detail.empty() ? "native DFT integral force unavailable" : detail);
    runtime::CpuRetainedCapacity retained_integrals(runtime::vector_bytes(integrals));

    const auto xc = execution_plan_.automatic_program
                        ? dft::stationary_program_xc_derivative(basis_, grid_, frame.density,
                                                                options_.xc_tile_points,
                                                                *execution_plan_.automatic_program)
                        : dft::stationary_curated_xc_derivative(
                              basis_, grid_, frame.density, options_.xc_tile_points,
                              execution_plan_.semilocal_family, options_.semilocal_exchange_scale,
                              options_.semilocal_correlation_scale);
    const std::size_t ncoord = 3 * system_.atoms.size();
    if (integrals.size() != 4 * ncoord || xc.gradient.size() != ncoord)
      throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                        "native DFT stationary-force source shape mismatch");
    std::vector<double> gradient = xc.gradient;
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
      for (std::size_t source = 0; source < 4; ++source)
        gradient[coordinate] += integrals[source * ncoord + coordinate];
    if (nonlocal_) {
      // Honor the caller's or method's configured nonlocal budget directly
      // rather than silently clamping it down to cpu_stationary_force_source_bytes,
      // and use the exact nonlocal density domain recorded in the SCF final state.
      const auto response = dft::nlc::stationary_vv10_derivative(
          basis_, options_.nonlocal_grid ? *options_.nonlocal_grid : grid_, frame.density,
          *nonlocal_, options_.xc_tile_points, frame.identity.model.nonlocal_density_domain,
          static_cast<std::size_t>(execution_plan_.nonlocal_maximum_bytes));
      for (std::size_t c = 0; c < ncoord; ++c) gradient[c] += response[c];
    }
    molecule::add_nuclear_repulsion_gradient(system_, gradient);
#ifdef __EMSCRIPTEN__
    if (runtime::web_solvation::active_ao()) {
      std::vector<double> d_total = frame.density[0];
      if (frame.density.size() == 2) {
        for (std::size_t i = 0; i < d_total.size(); ++i) d_total[i] += frame.density[1][i];
      }
      runtime::web_solvation::add_ao_gradient(d_total.data(), fock_.one_electron().nbf,
                                              gradient.data(), gradient.size());
    }
#endif
    dft::CudaKsFinalStateToken current;
    status = final_state_token(current, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS || current != token)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "native DFT final-state force token changed");
    result.forces.resize(ncoord);
    runtime::sample_cpu_capacity(runtime::vector_capacities(xc.gradient, gradient, result.forces));
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
      if (!std::isfinite(gradient[coordinate]))
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "nonfinite complete native DFT nuclear gradient");
      result.forces[coordinate] = -gradient[coordinate];
    }
  }

  void apply_external_electrostatics(Result& result, bool compute_forces) {
    if (!result.convergence.converged || !system_.external_electrostatics.active()) return;
    std::vector<double> total_density;
    if (backend_ != GENERATIVEQC_BACKEND_CUDA && !cpu_physical_ &&
        !cpu_external_total_density_.empty()) {
      // Allow CPU energy-only embedding batches with GENERATIVEQC_BATCH_DISABLE_KS_EXPORT
      // to evaluate Mulliken charges without retaining full KS export state.
      total_density = cpu_external_total_density_;
    } else {
      dft::CudaKsFinalStateToken token;
      std::string detail;
      auto status = internal_final_state_token(token, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        throw MethodError(status, detail.empty()
                                      ? "external electrostatics final-state token unavailable"
                                      : detail);
      }
      dft::VerifiedKsFinalState state;
      status = read_final_state_internal(token, false, state, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS || state.density.empty()) {
        throw MethodError(
            status != GENERATIVEQC_STATUS_SUCCESS ? status : GENERATIVEQC_STATUS_INTERNAL_ERROR,
            detail.empty() ? "external electrostatics final density unavailable" : detail);
      }
      total_density = state.density[0];
      if (state.density.size() == 2) {
        for (std::size_t idx = 0; idx < total_density.size(); ++idx) {
          total_density[idx] += state.density[1][idx];
        }
      }
    }
    const auto& overlap = fock_.one_electron().overlap;
    const auto per = integrals::evaluate_periodic_mulliken(system_, total_density, overlap);
    result.mulliken_charges = per.mulliken_charges;
    if (!compute_forces) return;

    const std::size_t ncoord = 3 * system_.atoms.size();
    if (result.forces.size() != ncoord) {
      throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                        "external electrostatics force vector shape mismatch");
    }
    std::vector<double> ext_qm_grad(ncoord, 0.0);
    std::vector<double> ext_mm_grad;
    if (system_.external_electrostatics.has_point_charges()) {
#if GENERATIVEQC_HAS_CUDA
      if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
        std::string ext_detail;
        if (!integrals::evaluate_external_point_charge_gradients_cuda(
                device_id_, system_, total_density, ext_qm_grad, ext_mm_grad, ext_detail)) {
          throw MethodError(
              GENERATIVEQC_STATUS_CUDA_ERROR,
              ext_detail.empty() ? "CUDA external electrostatics gradient failed" : ext_detail);
        }
      } else
#endif
      {
        integrals::evaluate_external_point_charge_gradients_cpu(system_, total_density, ext_qm_grad,
                                                                ext_mm_grad);
      }
    }
    if (system_.external_electrostatics.has_periodic_mulliken()) {
      integrals::add_periodic_mulliken_nuclear_gradient(system_, total_density, overlap,
                                                        per.atom_potential, ext_qm_grad);
    }
    for (std::size_t k = 0; k < ncoord; ++k) {
      if (!std::isfinite(ext_qm_grad[k])) {
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "nonfinite external electrostatics QM nuclear gradient");
      }
      result.forces[k] -= ext_qm_grad[k];
    }
    result.external_point_forces.resize(ext_mm_grad.size());
    for (std::size_t k = 0; k < ext_mm_grad.size(); ++k) {
      if (!std::isfinite(ext_mm_grad[k])) {
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "nonfinite external electrostatics MM point force");
      }
      result.external_point_forces[k] = -ext_mm_grad[k];
    }
  }

  void apply_pt2_correlation(Result& result) {
    if (!result.convergence.converged || !execution_plan_.pt2_correlation.active()) return;
    // Double-hybrid PT2 energies are correlated post-KS results; do not expose
    // the reference Kohn-Sham determinant's <S^2> as a correlated expectation value.
    result.spin_squared.reset();
    dft::CudaKsFinalStateToken token;
    std::string detail;
    auto status = internal_final_state_token(token, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw MethodError(
          status, detail.empty() ? "double-hybrid PT2 final-state token unavailable" : detail);
    }
    dft::VerifiedKsFinalState state;
    status = read_final_state_internal(token, false, state, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      throw MethodError(status,
                        detail.empty() ? "double-hybrid PT2 canonical state unavailable" : detail);
    }
    posthf::KsPt2SpinEnergies pt2{};
    try {
      pt2 = posthf::evaluate_ks_pt2_spin_energies(system_, state, fock_.one_electron().overlap, 0,
                                                  1.0e-10, execution_plan_.pt2_budget_bytes);
    } catch (const std::length_error& error) {
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY, error.what());
    }
    const double correlation_energy =
        execution_plan_.pt2_correlation.opposite_spin * pt2.opposite_spin +
        execution_plan_.pt2_correlation.same_spin * pt2.same_spin;
    if (!std::isfinite(correlation_energy) || !std::isfinite(result.energy + correlation_energy)) {
      throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                        "double-hybrid PT2 correlation energy is nonfinite");
    }
    result.energy += correlation_energy;
  }

  void apply_gqc_rxn3c_srb(Result& result) const {
    if (execution_plan_.semilocal_family != dft::SemilocalFamily::GqcRxn3c) return;
    std::vector<std::int32_t> numbers;
    std::vector<double> coordinates;
    numbers.reserve(system_.atoms.size());
    coordinates.reserve(3 * system_.atoms.size());
    for (const auto& atom : system_.atoms) {
      numbers.push_back(atom.atomic_number);
      coordinates.insert(coordinates.end(), atom.position.begin(), atom.position.end());
    }
    const bool want_gradient = !result.forces.empty();
    double srb_energy = 0.0;
    std::vector<double> srb_gradient;
    if (want_gradient) srb_gradient.resize(coordinates.size());
    const auto srb_status = dft::dispersion::evaluate_gqc_rxn3c_srb(
        numbers.size(), numbers.data(), coordinates.data(), &srb_energy,
        want_gradient ? srb_gradient.data() : nullptr);
    if (srb_status == dft::dispersion::SRBStatus::unsupported_element)
      throw MethodError(
          GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "GQC-Rxn-3c supports only the 72 Karlsruhe def2 elements H-La (Z = 1..57) and "
          "Hf-Rn (Z = 72..86); 4f lanthanides Ce-Lu (Z = 58..71) are not supported");
    if (srb_status != dft::dispersion::SRBStatus::success || !std::isfinite(srb_energy))
      throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "native GQC-Rxn-3c 1-SRB failed");
    result.energy += srb_energy;
    if (want_gradient) {
      for (std::size_t index = 0; index < result.forces.size(); ++index)
        result.forces[index] -= srb_gradient[index];
    }
  }

  void apply_dispersion(Result& result) {
    if (!result.convergence.converged) return;
    if (execution_plan_.dispersion.kind == 4) {
      apply_chg(result);
      return;
    }
    if (!d4_ && !d3_) return;
    apply_gqc_rxn3c_srb(result);
    std::vector<double> coordinates;
    coordinates.reserve(3 * system_.atoms.size());
    for (const auto& atom : system_.atoms)
      coordinates.insert(coordinates.end(), atom.position.begin(), atom.position.end());
    const std::uint8_t active = 1;
    const std::uint8_t want_gradient = !result.forces.empty();
    std::vector<double> components, gradients, charges;
    std::string detail;
    generativeqc_status status;
    bool complete = false;
    if (d4_) {
      std::vector<dft::dispersion::D4Status> statuses;
      status = d4_->execute(coordinates, std::span(&active, 1), std::span(&want_gradient, 1),
                            statuses, components, gradients, charges, detail);
      complete = statuses.size() == 1 && statuses[0] == dft::dispersion::D4Status::success &&
                 components.size() == 2;
    } else {
      std::vector<dft::dispersion::D3Status> statuses;
      status = d3_->execute(coordinates, std::span(&active, 1), std::span(&want_gradient, 1),
                            statuses, components, gradients, detail);
      complete = statuses.size() == 1 && statuses[0] == dft::dispersion::D3Status::success &&
                 components.size() == 1;
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS || !complete ||
        (want_gradient && gradients.size() != result.forces.size()) ||
        !std::all_of(components.begin(), components.end(),
                     [](double x) { return std::isfinite(x); }) ||
        !std::all_of(gradients.begin(), gradients.end(), [](double x) { return std::isfinite(x); }))
      throw MethodError(
          status == GENERATIVEQC_STATUS_SUCCESS ? GENERATIVEQC_STATUS_NUMERICAL_FAILURE : status,
          detail.empty() ? "complete native dispersion correction failed" : detail);
    for (const auto energy : components) result.energy += energy;
    // The correction providers return +dE/dR; public forces are -dE/dR.
    for (std::size_t index = 0; index < result.forces.size(); ++index)
      result.forces[index] -= gradients[index];
    if (!want_gradient) gradients.clear();
    result.dispersion = DispersionResult{
        components[0], d4_ ? components[1] : 0.0, std::move(gradients), std::move(charges),
        d3_ ? dft::dispersion::d3_variant_identity(d3_->parameters()) : "d4-bj-eeq-v1"};
    if (execution_plan_.dispersion.composite_profile == 1) {
      DispersionResult::Composite combined;
      std::vector<std::int32_t> numbers;
      numbers.reserve(system_.atoms.size());
      for (const auto& atom : system_.atoms) numbers.push_back(atom.atomic_number);
      if (want_gradient) combined.gcp_gradient.resize(coordinates.size());
      auto gcp_status = dft::dispersion::GCPStatus::success;
#if GENERATIVEQC_HAS_CUDA
      if (gcp_cuda_) {
        gcp_cuda_->execute(coordinates, combined.gcp_energy, combined.gcp_gradient);
      } else
#endif
        gcp_status = dft::dispersion::evaluate_r2scan3c_gcp(
            static_cast<int>(numbers.size()), numbers.data(), coordinates.data(),
            dft::dispersion::r2scan3c_gcp_parameters(), &combined.gcp_energy,
            want_gradient ? combined.gcp_gradient.data() : nullptr);
      if (gcp_status != dft::dispersion::GCPStatus::success ||
          !std::isfinite(combined.gcp_energy) ||
          !std::all_of(combined.gcp_gradient.begin(), combined.gcp_gradient.end(),
                       [](double x) { return std::isfinite(x); }))
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, "native r2SCAN-3c gCP failed");
      result.energy += combined.gcp_energy;
      combined.energy = components[0] + components[1] + combined.gcp_energy;
      combined.gradient = result.dispersion->gradient;
      for (std::size_t index = 0; index < result.forces.size(); ++index) {
        result.forces[index] -= combined.gcp_gradient[index];
        combined.gradient[index] += combined.gcp_gradient[index];
      }
      if (!std::isfinite(result.energy) || !std::isfinite(combined.energy) ||
          !std::all_of(result.forces.begin(), result.forces.end(),
                       [](double x) { return std::isfinite(x); }) ||
          !std::all_of(combined.gradient.begin(), combined.gradient.end(),
                       [](double x) { return std::isfinite(x); }))
        throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                          "nonfinite complete native r2SCAN-3c correction");
      result.dispersion->composite = std::move(combined);
    }
  }

  /** Add the CHG geometry correction after the stationary electronic force. */
  void apply_chg(Result& result) const {
    namespace chg = generativeqc::generated::dispersion::chg;
    DispersionResult correction{0.0, 0.0, {}, {}, "chg-wb97x-d-v1"};
    const bool want_gradient = !result.forces.empty();
    if (want_gradient) correction.gradient.resize(result.forces.size());
#if GENERATIVEQC_HAS_CUDA
    if (chg_cuda_) {
      std::vector<double> coordinates;
      coordinates.reserve(3 * system_.atoms.size());
      for (const auto& atom : system_.atoms)
        coordinates.insert(coordinates.end(), atom.position.begin(), atom.position.end());
      chg_cuda_->execute(coordinates, correction.two_body_energy, correction.gradient);
      result.energy += correction.two_body_energy;
      for (std::size_t index = 0; index < result.forces.size(); ++index)
        result.forces[index] -= correction.gradient[index];
      result.dispersion = std::move(correction);
      return;
    }
#endif
    for (std::size_t first = 0; first < system_.atoms.size(); ++first) {
      const auto& a = system_.atoms[first];
      for (std::size_t second = 0; second < first; ++second) {
        const auto& b = system_.atoms[second];
        const double dx = a.position[0] - b.position[0];
        const double dy = a.position[1] - b.position[1];
        const double dz = a.position[2] - b.position[2];
        const double distance = std::hypot(dx, dy, dz);
        if (!std::isfinite(distance) || distance <= 0)
          throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            "CHG dispersion requires finite, distinct atom positions");
        if (want_gradient) {
          double pair_out[2]{};
          chg::pair<true>(a.atomic_number, b.atomic_number, distance, pair_out);
          correction.two_body_energy += pair_out[0];
          const std::array displacement{dx, dy, dz};
          for (std::size_t axis = 0; axis < 3; ++axis) {
            const double gradient = pair_out[1] * displacement[axis];
            correction.gradient[3 * first + axis] += gradient;
            correction.gradient[3 * second + axis] -= gradient;
          }
        } else {
          double pair_out[1]{};
          chg::pair<false>(a.atomic_number, b.atomic_number, distance, pair_out);
          correction.two_body_energy += pair_out[0];
        }
      }
    }
    result.energy += correction.two_body_energy;
    for (std::size_t index = 0; index < result.forces.size(); ++index)
      result.forces[index] -= correction.gradient[index];
    result.dispersion = std::move(correction);
  }

  generativeqc_status dispersion_diagnostic(generativeqc_d3_runtime_diagnostic* d3,
                                            generativeqc_d4_runtime_diagnostic* d4) const {
    const auto copy_resources = [&](auto& out, const auto& r) {
      out.backend = backend_;
      out.plan_host_bytes = r.plan_host_bytes;
      out.execution_host_bytes = r.execution_host_bytes;
      out.device_bytes = r.device_bytes;
      out.table_bytes = r.table_bytes;
      out.workspace_bytes = r.workspace_bytes;
      out.maximum_bytes = r.maximum_bytes;
      out.total_atoms = r.total_atoms;
      out.system_count = r.system_count;
      out.maximum_atoms = r.maximum_atoms;
    };
    if (d3 && d3_) {
      copy_resources(*d3, d3_->resources());
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (d4 && d4_) {
      copy_resources(*d4, d4_->resources());
      d4->profile = execution_plan_.dispersion.composite_profile == 1
                        ? GENERATIVEQC_D4_PROFILE_R2SCAN3C_EEQ
                        : GENERATIVEQC_D4_PROFILE_STANDARD_EEQ;
      d4->worker_blocks = d4_->resources().worker_blocks;
      d4->workspace_slots = d4_->resources().workspace_slots;
      d4->atm_enabled = d4_->parameters().s9 != 0;
      const auto& counters = d4_->counters();
      d4->execution_count = counters.execution_count;
      d4->unchanged_geometry_replays = counters.unchanged_geometry_replays;
      d4->changed_geometry_replays = counters.changed_geometry_replays;
      d4->coordinate_h2d_bytes = counters.coordinate_h2d_bytes;
      d4->kernel_launches = counters.kernel_launches;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }

  /** Host-controlled solve; resident CUDA plans instead advance per stream. */
  scf::ScfResult run_host(const std::vector<double>* initial_density, bool reuse_warm,
                          bool update_warm, bool allow_preliminary,
                          const scf::RksColdFockDamping* cold_damping) {
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE && !execution_plan_.cosx_v1)
      throw std::logic_error("host KS solve requires a host-controlled prepared owner");
    invalidate_final_state();
    if (cpu_epoch_ == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("CPU KS solve epoch exhausted");
    ++cpu_epoch_;
    const auto* seed =
        initial_density ? initial_density : (reuse_warm && !warm_.empty() ? &warm_ : nullptr);
    // The CPU driver already samples its provider/grid. Add only the retained
    // last-good density, which coexists with its current/proposed densities.
    runtime::CpuRetainedCapacity retained_warm(runtime::vector_bytes(warm_));
    auto execution_options = options_;
    if (!allow_preliminary) execution_options.preliminary_guess.reset();
    scf::ScfResult native;
#if GENERATIVEQC_HAS_CUDA
    if (cosx_) {
      if (execution_plan_.automatic_program) {
        native = ks_is_unrestricted(execution_plan_)
                     ? scf::run_program_cosx_uks(*cosx_, basis_, grid_, execution_options,
                                                 ks_xc_functional_code(execution_plan_),
                                                 *execution_plan_.automatic_program, seed)
                     : scf::run_program_cosx_rks(*cosx_, basis_, grid_, execution_options,
                                                 ks_xc_functional_code(execution_plan_),
                                                 *execution_plan_.automatic_program, seed);
      } else {
        native = ks_is_unrestricted(execution_plan_)
                     ? scf::run_global_hybrid_cosx_uks(*cosx_, basis_, grid_, execution_options,
                                                       execution_plan_.semilocal_family, seed)
                     : scf::run_global_hybrid_cosx_rks(*cosx_, basis_, grid_, execution_options,
                                                       execution_plan_.semilocal_family, seed);
      }
    } else
#endif
        if (execution_plan_.automatic_program) {
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_semilocal_uks(fock_, basis_, grid_, execution_options,
                                            *execution_plan_.automatic_program, seed,
                                            range_correction_.get(), nonlocal_.get())
               : execution_plan_.automatic_restricted_program
                   ? scf::run_semilocal_rks(fock_, basis_, grid_, execution_options,
                                            *execution_plan_.automatic_restricted_program, seed)
                   : scf::run_semilocal_rks(fock_, basis_, grid_, execution_options,
                                            *execution_plan_.automatic_program, seed,
                                            range_correction_.get(), nonlocal_.get());
    } else if (execution_plan_.generated_split_hybrid)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "generated split-global-hybrid CPU KS is unavailable");
    else if (dft::semilocal_family_uses_molecular_nonlocal_domain(
                 execution_plan_.semilocal_family)) {
      if (!range_correction_ || !nonlocal_)
        throw std::runtime_error("WB97M-V requires both range-exchange and nonlocal owners");
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_wb97mv_uks(fock_, *range_correction_, basis_, grid_,
                                         execution_options, *nonlocal_, seed)
                   : scf::run_wb97mv_rks(fock_, *range_correction_, basis_, grid_,
                                         execution_options, *nonlocal_, seed);
    } else if (execution_plan_.semilocal_family == dft::SemilocalFamily::GqcRxn3c) {
      if (!range_correction_)
        throw std::runtime_error("GQC-Rxn-3c requires a range-exchange correction owner");
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_gqc_rxn3c_uks(fock_, *range_correction_, basis_, grid_,
                                            execution_options, seed)
                   : scf::run_gqc_rxn3c_rks(fock_, *range_correction_, basis_, grid_,
                                            execution_options, seed);
    } else if (execution_plan_.range_exchange) {
      if (!range_correction_)
        throw std::runtime_error("KS range-exchange correction owner is missing");
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_pbe_rsh_uks(fock_, *range_correction_, basis_, grid_,
                                          execution_options, seed, nonlocal_.get())
                   : scf::run_pbe_rsh_rks(fock_, *range_correction_, basis_, grid_,
                                          execution_options, seed, nonlocal_.get());
    } else if (execution_plan_.semilocal_family == dft::SemilocalFamily::B3lyp)
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_b3lyp_uks(fock_, basis_, grid_, execution_options,
                                        execution_plan_.full_range_exchange, seed)
                   : scf::run_b3lyp_rks(fock_, basis_, grid_, execution_options,
                                        execution_plan_.full_range_exchange, seed, cold_damping);
    else if (execution_plan_.semilocal_family == dft::SemilocalFamily::Pbe && nonlocal_)
      native =
          ks_is_unrestricted(execution_plan_)
              ? scf::run_pbe_uks_nonlocal(fock_, basis_, grid_, execution_options, seed, *nonlocal_)
              : scf::run_pbe_rks_nonlocal(fock_, basis_, grid_, execution_options, seed,
                                          *nonlocal_);
    else if (execution_plan_.semilocal_family == dft::SemilocalFamily::R2scan && nonlocal_)
      native = ks_is_unrestricted(execution_plan_)
                   ? scf::run_r2scan_uks_nonlocal(fock_, basis_, grid_, execution_options, seed,
                                                  *nonlocal_)
                   : scf::run_r2scan_rks_nonlocal(fock_, basis_, grid_, execution_options, seed,
                                                  *nonlocal_);
    else
      native = scf::run_curated_semilocal_ks(fock_, basis_, grid_, execution_options,
                                             execution_plan_.semilocal_family,
                                             execution_plan_.spin_channels, seed);
    // This owner has immutable model/geometry/spin identity. Only successful
    // executions may replace its compatible last-good density; DIIS is fresh.
    if (native.converged && options_.retain_ks_state) {
      const auto spins = execution_plan_.spin_channels;
      const auto matrix = fock_.one_electron().nbf * fock_.one_electron().nbf;
      if (native.density.size() != spins * matrix ||
          native.ks_physical_fock.size() != spins * matrix ||
          (spins == 2 && native.dft_diagnostic.occupations.size() != spins))
        throw std::runtime_error("CPU KS retained spin-state shape mismatch");
      std::vector<scf::reference::Matrix> densities, focks;
      densities.reserve(spins);
      focks.reserve(spins);
      for (unsigned spin = 0; spin < spins; ++spin) {
        const auto begin = spin * matrix;
        densities.emplace_back(native.density.begin() + begin,
                               native.density.begin() + begin + matrix);
        focks.emplace_back(native.ks_physical_fock.begin() + begin,
                           native.ks_physical_fock.begin() + begin + matrix);
      }
      std::vector<std::size_t> occupied;
      if (spins == 1)
        occupied = {static_cast<std::size_t>(system_.electron_count / 2)};
      else
        occupied.assign(native.dft_diagnostic.occupations.begin(),
                        native.dft_diagnostic.occupations.end());
      dft::KsFinalStateIdentity identity;
      identity.determinant = {
          {cpu_owner_, 1, 1, 1},
          cpu_epoch_,
          execution_plan_.cosx_v1 ? *options_.resolved_fock_build : fock_.strategy(),
          std::move(occupied)};
      identity.model = {1,
                        ks_scf_domain_version(execution_plan_),
                        grid_.spec(),
                        options_.xc_tile_points,
                        ks_xc_functional_code(execution_plan_),
                        spins,
                        execution_plan_.cosx_v1 ? device_id_ : -1,
                        cpu_owner_,
                        options_.semilocal_exchange_scale,
                        options_.semilocal_correlation_scale};
      if (range_correction_) identity.model.range_correction = range_correction_->strategy();
      if (nonlocal_) identity.model.nonlocal_correlation = nonlocal_->parameters();
      identity.model.nonlocal_grid = options_.nonlocal_grid_spec;
      if (execution_plan_.user_point)
        identity.model.user_expression_identity = execution_plan_.user_point->expression_identity;
      if (dft::semilocal_family_uses_molecular_nonlocal_domain(execution_plan_.semilocal_family) ||
          (nonlocal_ && dft::generated::host_range_point(execution_plan_.functional)) ||
          (nonlocal_ &&
           dft::r2scan_rvv10_electronic_model_matches(
               execution_plan_.semilocal_family, nonlocal_->parameters(),
               options_.semilocal_exchange_scale, options_.semilocal_correlation_scale,
               fock_.strategy().spec.exchange.present || range_correction_ != nullptr)))
        identity.model.nonlocal_density_domain = dft::nlc::Vv10DensityDomain::MolecularV1;
      dft::KsPhysicalState physical{identity,
                                    true,
                                    std::move(densities),
                                    std::move(focks),
                                    native.dft_diagnostic.components,
                                    native.energy,
                                    native.dft_diagnostic.physical_residual,
                                    native.dft_diagnostic.root_followed};
      cpu_physical_ = std::move(physical);
      if (seed && spins == 2) {
        // A warm UKS proposal may pass the SCF step gate while its latest
        // physical F[D] frame still fails the stricter derivative export.
        // Certify that frame before publishing success or replacing the last
        // good seed. Rejection uses the existing single cold retry in the
        // batch owner, never a hidden solve during snapshot/force export.
        dft::VerifiedKsFinalState verified;
        std::string detail;
        const dft::CudaKsFinalStateToken token{1, cpu_physical_->identity};
        // Use the internal reader so warm-start UKS certification stays
        // independent of GENERATIVEQC_BATCH_DISABLE_KS_EXPORT.
        if (read_final_state_internal(token, false, verified, detail) !=
            GENERATIVEQC_STATUS_SUCCESS) {
          native.converged = false;
          native.ks_physical_fock.clear();
        }
      }
    }
    if (native.converged && system_.external_electrostatics.active() && !options_.retain_ks_state) {
      const auto spins = execution_plan_.spin_channels;
      const auto matrix = fock_.one_electron().nbf * fock_.one_electron().nbf;
      if (native.density.size() != spins * matrix)
        throw std::runtime_error("CPU KS external electrostatics density shape mismatch");
      cpu_external_total_density_.assign(native.density.begin(), native.density.begin() + matrix);
      if (spins == 2) {
        for (std::size_t idx = 0; idx < matrix; ++idx)
          cpu_external_total_density_[idx] += native.density[matrix + idx];
      }
    }
    if (native.converged && update_warm && !execution_plan_.cosx_v1)
      warm_ = std::move(native.density);
    runtime::sample_cpu_capacity(host_numeric_capacity());
    return native;
  }

  void publish_cosx_warm_density() {
    if (!execution_plan_.cosx_v1) return;
    // A failed requested derivative must not replace the last successful seed.
    const auto& density = cpu_physical_->density;
    warm_ =
        density.size() == 1 ? density.front() : scf::reference::concatenate(density[0], density[1]);
  }

 private:
  void prepare_range_exchange(int device, bool initial_geometry) {
    const auto spin = ks_is_unrestricted(execution_plan_) ? scf::FockSpin::Unrestricted
                                                          : scf::FockSpin::Restricted;
    const auto fock_backend =
        backend_ == GENERATIVEQC_BACKEND_CUDA ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
    const auto prepare = [&](bool* stationary_response_refused = nullptr) {
      range_strategy_ = scf::resolve_fock_build(
          scf::make_rsh_correction_fock_spec(
              spin, execution_plan_.short_range_exchange, execution_plan_.long_range_exchange,
              execution_plan_.range_omega,
              execution_plan_.density_fitted_range_exchange ? scf::FockApproximation::DensityFitted
                                                            : scf::FockApproximation::Exact),
          fock_backend, options_.screening_tolerance, options_.density_fitting_relative_threshold);
      const bool fitted_primary =
          fock_.strategy().spec.coulomb.approximation == scf::FockApproximation::DensityFitted;
      if (fock_backend == scf::FockBackend::Cpu || fitted_primary) {
        const auto budget = execution_plan_.density_fitted_range_exchange
                                ? ks_fitted_provider_budget(options_, execution_plan_, true)
                            : fock_backend == scf::FockBackend::Cuda
                                ? ks_provider_bytes(system_, backend_, 1U)
                                : 0U;
        const auto* auxiliary =
            execution_plan_.density_fitted_range_exchange ? fock_.auxiliary_system() : nullptr;
        range_correction_ = std::make_unique<scf::PreparedFockPlan>(
            system_, auxiliary, *range_strategy_, device, budget,
            fock_backend == scf::FockBackend::Cuda && !execution_plan_.density_fitted_range_exchange
                ? 1U
                : 0U,
            execution_plan_.density_fitted_range_exchange ? 1U : 0U,
            ks_fitted_projection_reservation(system_, execution_plan_, *range_strategy_),
            std::nullopt, std::nullopt, stationary_response_refused,
            scf::compact_ks_erf_packing_request(execution_plan_.density_fitted_range_exchange,
                                                fock_.diagnostic().compact_ks_packing_selected));
      }
    };
    if (ks_is_wb97x_rks(execution_plan_) && execution_plan_.density_fitted_range_exchange) {
      const bool early_refusal =
          fock_backend == scf::FockBackend::Cuda && !capacity_ &&
          !options_.reference_memory_budget_bytes &&
          !options_.density_fitting_memory_budget_bytes && cuda_stationary_shape_binding() &&
          wb97x_lr_response_action(
              initial_geometry && execution_plan_.automatic_density_fitted_range_exchange,
              fock_.density_fitting_response_valid(), false) == Wb97xLrResponseAction::PrepareExact;
      bool response_refused = false;
      try {
        prepare(early_refusal ? &response_refused : nullptr);
      } catch (const generativeqc::Error& error) {
        if (!response_refused || error.status() != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) throw;
        // The refused provider has unwound before allocating the exact owner.
        // Retain the primary fit and publish the same pinned radial route.
        execution_plan_.density_fitted_range_exchange = false;
        execution_plan_.automatic_density_fitted_range_exchange = false;
        runtime::df_progress::Scope trace("reuse_primary_after_fitted_lr_response_refusal");
        prepare();
        fitted_lr_response_refused_ = true;
        trace.finish();
        return;
      }
      if (!range_correction_)
        throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                          "WB97X fitted LR preparation did not construct a correction");
      const bool stationary_lr_refused =
          !range_correction_->density_fitting_response_valid() && cuda_stationary_shape_binding();
      // A precision replay can create a fresh owner with an already pinned route.
      const auto action = wb97x_lr_response_action(
          initial_geometry && execution_plan_.automatic_density_fitted_range_exchange,
          fock_.density_fitting_response_valid(), !stationary_lr_refused);
      if (action == Wb97xLrResponseAction::RequireFreshPreparation)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "WB97X fitted LR response refused on replay; prepare the new geometry");
      if (action == Wb97xLrResponseAction::PrepareExact) throw AutomaticLrFitRefused{};
      execution_plan_.automatic_density_fitted_range_exchange = false;
      return;
    }
    if (!execution_plan_.automatic_density_fitted_range_exchange) {
      prepare();
      return;
    }

    // Recheck a displaced automatic fit before SCF, even for energy-only
    // requests. Capability refusal can fall back only at initial preparation.
    try {
      prepare();
    } catch (const generativeqc::Error& error) {
      if (!initial_geometry || error.status() != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) throw;
      throw AutomaticLrFitRefused{};
    }
    if (range_correction_ ? !range_correction_->density_fitting_response_valid() : initial_geometry)
      throw AutomaticLrFitRefused{};
    execution_plan_.automatic_density_fitted_range_exchange = false;
  }

  void prepare_nonlocal(int device) {
    const auto& nonlocal_grid = options_.nonlocal_grid ? *options_.nonlocal_grid : grid_;
    if (nonlocal_grid.point_count() > std::numeric_limits<std::uint32_t>::max())
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "KS grid exceeds the VV10 public point-count domain");
    generativeqc_status status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
    std::string detail;
    nonlocal_ = dft::nlc::Vv10Plan::prepare(
        backend_, device, static_cast<std::uint32_t>(nonlocal_grid.point_count()),
        static_cast<std::uint32_t>(options_.xc_tile_points), execution_plan_.nonlocal_parameters,
        execution_plan_.nonlocal_maximum_bytes, detail, status);
    if (!nonlocal_)
      throw MethodError(
          status, detail.empty() ? "self-consistent nonlocal plan preparation failed" : detail);
  }

  void prepare_d4(int device) {
    const auto source = ::generativeqc::generated::method_parameters::pbeD4();
    dft::dispersion::D4Parameters parameters{dft::dispersion::D4ReferenceModel::eeq,
                                             source.s6,
                                             source.s8,
                                             source.s9,
                                             source.a1,
                                             source.a2,
                                             source.cn_cutoff,
                                             source.pair_cutoff,
                                             source.atm_cutoff,
                                             source.ga,
                                             source.gc};
    if (execution_plan_.dispersion.kind == 3) {
      const auto& p = execution_plan_.dispersion;
      parameters = {dft::dispersion::D4ReferenceModel::eeq,
                    p.s6,
                    p.s8,
                    p.s9,
                    p.a1,
                    p.a2,
                    p.cn_cutoff,
                    p.pair_cutoff,
                    p.atm_cutoff,
                    p.ga,
                    p.gc};
      // The current native EEQ owner fixes the charge-CN domain at 25 Bohr.
      if (p.charge_cn_cutoff != 25.0)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "unsupported D4 charge-CN cutoff");
    }
    auto maximum_bytes = execution_plan_.dispersion.kind ? execution_plan_.dispersion_maximum_bytes
                                                         : 256ull * 1024ull * 1024ull;
    std::uint64_t gcp_device_bytes = 0;
    if (execution_plan_.dispersion.composite_profile == 1) {
      // Each item gets an equal share of the fleet cap. Preflight the complete
      // correction even for E-only requests, before either owner allocates.
      if (system_.atoms.size() > std::numeric_limits<std::uint32_t>::max())
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "native r2SCAN-3c exceeds the per-item atom domain");
      const auto atoms = static_cast<std::uint32_t>(system_.atoms.size());
      const auto layout =
          dft::dispersion::ks_r2scan3c_resource_usage(backend_, std::span(&atoms, 1));
      if (maximum_bytes < layout.minimum_maximum_bytes)
        throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                          "native r2SCAN-3c correction exceeds maximum_bytes");
      gcp_device_bytes = layout.gcp_device_bytes;
      maximum_bytes -= layout.gcp_host_bytes + gcp_device_bytes;
    }
    std::vector<std::uint32_t> offsets{0, static_cast<std::uint32_t>(system_.atoms.size())};
    std::vector<std::int32_t> atomic_numbers;
    std::vector<double> coordinates;
    atomic_numbers.reserve(system_.atoms.size());
    coordinates.reserve(3 * system_.atoms.size());
    for (const auto& atom : system_.atoms) {
      atomic_numbers.push_back(atom.atomic_number);
      coordinates.insert(coordinates.end(), atom.position.begin(), atom.position.end());
    }
    generativeqc_status status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
    std::string detail;
#if GENERATIVEQC_HAS_CUDA
    if (gcp_device_bytes)
      gcp_cuda_ =
          std::make_unique<dft::dispersion::GcpCudaPlan>(device, atomic_numbers, gcp_device_bytes);
#endif
    d4_ = dft::dispersion::D4Plan::prepare(
        backend_, device, std::move(offsets), std::move(atomic_numbers),
        std::vector<double>{static_cast<double>(system_.charge)}, std::move(coordinates),
        parameters,
        execution_plan_.dispersion.composite_profile == 1 ? dft::dispersion::D4EEQProfile::r2scan3c
                                                          : dft::dispersion::D4EEQProfile::standard,
        maximum_bytes, detail, status);
    if (!d4_)
      throw MethodError(status, detail.empty() ? "D4 production plan preparation failed" : detail);
  }

  void prepare_d3(int device) {
    using namespace dft::dispersion;
    const auto& p = execution_plan_.dispersion;
    D3ModelParameters parameters;
    parameters.damping = p.kind == 1 ? D3Damping::bj : D3Damping::zero;
    parameters.bj = {p.s6, p.s8, p.a1, p.a2, 0.0, p.cn_cutoff, p.pair_cutoff, p.pair_switch_width};
    parameters.zero = {p.s6,  p.s8,        p.rs6,         p.rs8,
                       p.alp, p.cn_cutoff, p.pair_cutoff, p.pair_switch_width};
    parameters.atm_enabled = p.s9 != 0;
    parameters.atm = {p.s9, p.cn_cutoff, p.atm_cutoff, p.atm_switch_width};
    std::vector<std::int32_t> numbers;
    std::vector<double> coordinates;
    for (const auto& atom : system_.atoms) {
      numbers.push_back(atom.atomic_number);
      coordinates.insert(coordinates.end(), atom.position.begin(), atom.position.end());
    }
    generativeqc_status status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
    std::string detail;
    const auto atom_count = static_cast<std::uint32_t>(numbers.size());
    d3_ = D3Plan::prepare(backend_, device, {0, atom_count}, std::move(numbers),
                          std::move(coordinates), parameters,
                          execution_plan_.dispersion_maximum_bytes, detail, status);
    if (!d3_) throw MethodError(status, detail.empty() ? "native D3 preparation failed" : detail);
  }

  void prepare_chg(int device) {
    if (backend_ != GENERATIVEQC_BACKEND_CUDA || system_.atoms.empty()) return;
#if GENERATIVEQC_HAS_CUDA
    std::vector<std::int32_t> numbers;
    numbers.reserve(system_.atoms.size());
    for (const auto& atom : system_.atoms) numbers.push_back(atom.atomic_number);
    // CUDA apply_chg packs a 3*N host coordinate buffer alongside the 3*N
    // gradient vector, so charge 6*N doubles against the equal-share host cap.
    constexpr std::size_t kCudaHostBytesPerAtom = 6 * sizeof(double);
    if (system_.atoms.size() > execution_plan_.dispersion_maximum_bytes / kCudaHostBytesPerAtom)
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "CHG gradient exceeds its equal-share correction budget");
    const std::size_t host_bytes = system_.atoms.size() * kCudaHostBytesPerAtom;
    const std::size_t device_cap = execution_plan_.dispersion_maximum_bytes - host_bytes;
    chg_cuda_ = std::make_unique<dft::dispersion::ChgCudaPlan>(device, numbers, device_cap);
#else
    (void)device;
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA CHG dispersion requires a CUDA-enabled library");
#endif
  }

  Capabilities capabilities_;
  core::System system_;
  NativeKsExecutionPlan execution_plan_;
  scf::ScfOptions options_;
  generativeqc_backend backend_;
  // Borrowed from the batch, whose promise outlives all geometry owners.
  const runtime::DeviceCapacityReservation* capacity_{};
  int device_id_{};
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<dft::PreparedCosxFockPlan> cosx_;
#endif
  bool compact_range_df_{};
  bool compact_df_packing_{};
  bool compact_force_tile_matched_{};
  std::unique_ptr<scf::PreparedFockPlan> ordinary_fock_;
  // COSX owns its RI-J plan; do not allocate a second fit or one-electron owner.
  const scf::PreparedFockPlan& fock_;
  std::optional<scf::ResolvedFockBuild> range_strategy_;
  std::unique_ptr<scf::PreparedFockPlan> range_correction_;
  bool fitted_lr_response_refused_{};
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<scf::PreparedFockPlan> range_derivative_correction_;
#endif
  dft::AoBasis basis_;
  dft::MolecularGrid grid_;
  std::unique_ptr<dft::MolecularGrid> nonlocal_grid_;
  std::vector<double> warm_;
  ExactDensityResponseCache integral_response_cache_;
  const std::uint64_t cpu_owner_{next_cpu_ks_owner()};
  std::uint64_t cpu_epoch_{};
  std::optional<dft::KsPhysicalState> cpu_physical_;
  std::vector<double> cpu_external_total_density_;
  std::unique_ptr<dft::dispersion::D4Plan> d4_;
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<dft::dispersion::ChgCudaPlan> chg_cuda_;
  std::unique_ptr<dft::dispersion::GcpCudaPlan> gcp_cuda_;
#endif
  std::unique_ptr<dft::dispersion::D3Plan> d3_;
  std::unique_ptr<dft::nlc::Vv10Plan> nonlocal_;
  std::optional<std::size_t> stationary_device_allowance_;
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<dft::CudaKsPlan> cuda_;
  std::unique_ptr<dft::CudaStationaryController> stationary_controller_;
  // Private prepared-owner state: explicit force bounds can never enter retry.
  bool automatic_force_tile_enlarged_{};
  std::optional<dft::CudaKsFinalStateToken> last_native_force_token_;
#endif
};

/** Independent native KS owners, with ordinary-stream round-robin CUDA work.
 * Geometry is rebuilt per item, while model/basis/charge/spin remain immutable.
 * No HF graph or Python calculation loop participates in this schedule. */
class KsPreparedBatch final : public PreparedBatch,
                              public KsBatchOwnerPort,
                              public BatchDispersionDiagnostics,
                              public BatchWarmStarts,
                              public BatchKsTransportDiagnostics,
                              public BatchDfMetricDiagnostics {
 public:
  KsPreparedBatch(Capabilities capabilities, std::vector<core::System> systems,
                  NativeKsExecutionPlan execution_plan, scf::ScfOptions options, dft::GridSpec grid,
                  generativeqc_backend backend, int device, bool warm_enabled,
                  std::optional<core::System> auxiliary, std::uint64_t cpu_packed_eri_bytes,
                  const scf::RksColdFockDamping* cold_damping, bool require_streamed_cpu_df,
                  std::optional<scf::CpuShellEriPreparation> shell_eri)
      : PreparedBatch(backend, device),
        capabilities_(capabilities),
        systems_(std::move(systems)),
        execution_plan_(execution_plan),
        options_(std::move(options)),
        grid_spec_(std::move(grid)),
        backend_(backend),
        device_(device),
        warm_enabled_(warm_enabled),
        auxiliary_(std::move(auxiliary)),
        packed_eri_(packed_eri_request(cpu_packed_eri_bytes)),
        shell_eri_(shell_eri),
        cold_damping_(cold_damping ? std::optional(*cold_damping) : std::nullopt),
        require_streamed_cpu_df_(require_streamed_cpu_df),
        items_(systems_.size()) {
    // Prepared KS plans are retained together. Geometry replay retires its
    // old plan first and does not alter the AO count, so preflight the entire
    // fleet before allocating any of its packed integral values.
    if (packed_eri_)
      scf::preflight_packed_eri(*options_.resolved_fock_build, systems_, *packed_eri_);
    capacity_ = ks_device_capacity_reservation(systems_, execution_plan_, options_, grid_spec_,
                                               backend_, auxiliary_);
    for (std::size_t i = 0; i < size(); ++i) {
      runtime::CpuRetainedCapacity neighbors(host_numeric_capacity());
      items_[i].plan = make_plan(systems_[i]);
      items_[i].density_fitted_range_exchange = items_[i].plan->density_fitted_range_exchange();
      items_[i].prepared_properties = items_[i].plan->supported_properties();
    }
  }

  std::size_t size() const noexcept override { return systems_.size(); }

  std::size_t replay_input_bytes() const noexcept {
    // Only value inputs (and static linked XC program descriptors) may outlive
    // the calculation. In particular, do not snapshot provider owners or hooks.
    if (options_.nonlocal_grid || options_.hooks || options_.reference_provider_initialization ||
        options_.reference_provider_initialization_intent ||
        options_.reference_provider_initialization_owner)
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
      // Upper bound for the recipe's fixed closure and nested copied inputs.
      auto bytes = size_add(sizeof(KsPreparedBatch), runtime::vector_capacities(systems_));
      for (const auto& system : systems_) bytes = size_add(bytes, system_bytes(system));
      if (auxiliary_) bytes = size_add(bytes, system_bytes(*auxiliary_));
      return bytes;
    } catch (const std::overflow_error&) {
      return 0;
    }
  }

  bool audit_eligible(std::size_t index) const noexcept {
    if (index >= systems_.size() ||
        (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend_ != GENERATIVEQC_BACKEND_CUDA) ||
        !options_.resolved_fock_build || options_.nonlocal_grid || options_.hooks ||
        options_.reference_provider_initialization ||
        options_.reference_provider_initialization_intent ||
        options_.reference_provider_initialization_owner)
      return false;
    if (options_.precision_mode && *options_.precision_mode != GENERATIVEQC_PRECISION_FP64 &&
        *options_.precision_mode != GENERATIVEQC_PRECISION_AUTO)
      return false;
    if (!(items_[index].prepared_properties & GENERATIVEQC_PROPERTY_ENERGY)) return false;

    const auto& system = systems_[index];
    return system.electron_count > 0;
  }

  bool audit_fleet_eligible() const noexcept {
    for (std::size_t index = 0; index < systems_.size(); ++index)
      if (!audit_eligible(index)) return false;
    return true;
  }

  KsBatchReplay stage_replay() const {
    struct RecipeInputs {
      Capabilities capabilities;
      std::vector<core::System> systems;
      std::vector<bool> item_df_range_exchange;
      NativeKsExecutionPlan execution;
      scf::ScfOptions options;
      dft::GridSpec grid;
      generativeqc_backend backend;
      int device;
      bool warm;
      std::optional<core::System> auxiliary;
      std::uint64_t packed_bytes;
      std::optional<scf::RksColdFockDamping> cold;
      bool streamed;
      std::optional<scf::CpuShellEriPreparation> shell_eri;
    };
    std::vector<bool> item_df_range(items_.size(), false);
    for (std::size_t i = 0; i < items_.size(); ++i)
      item_df_range[i] = items_[i].density_fitted_range_exchange;
    auto inputs = std::make_shared<const RecipeInputs>(RecipeInputs{
        capabilities_, systems_, std::move(item_df_range), execution_plan_, options_, grid_spec_,
        backend_, device_, warm_enabled_, auxiliary_, packed_eri_ ? packed_eri_->maximum_bytes : 0,
        cold_damping_, require_streamed_cpu_df_, shell_eri_});

    KsBatchReplay replay;
    replay.prepare = [inputs] {
      return std::make_unique<KsPreparedBatch>(
          inputs->capabilities, inputs->systems, inputs->execution, inputs->options, inputs->grid,
          inputs->backend, inputs->device, inputs->warm, inputs->auxiliary, inputs->packed_bytes,
          inputs->cold ? &*inputs->cold : nullptr, inputs->streamed, inputs->shell_eri);
    };
    if (audit_fleet_eligible()) {
      replay.prepare_auditor = [inputs](std::size_t index, std::uint32_t role,
                                        std::span<const double> coordinates,
                                        KsAuditControls& output) {
        if (index >= inputs->systems.size() || role > 1)
          throw std::invalid_argument("invalid native KS audit recipe request");
        auto system = inputs->systems[index];
        if (coordinates.size() != runtime::size_mul(system.atoms.size(), 3) ||
            std::any_of(coordinates.begin(), coordinates.end(),
                        [](double value) { return !std::isfinite(value); }))
          throw std::invalid_argument("native KS audit coordinates are malformed");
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
          throw std::invalid_argument("native KS audit source controls are invalid");
        options.energy_tolerance = controls[0];
        options.density_tolerance = controls[1];
        options.screening_tolerance = controls[2];
        // The independent auditor always executes strictly in FP64 without
        // candidate application-precision relaxations or automatic incremental JK.
        options.precision_mode = GENERATIVEQC_PRECISION_FP64;
        options.application_precision_budget = {};
        options.incremental_direct_jk = false;
        options.incremental_direct_jk_auto = false;
        if (options.resolved_fock_build) {
          options.resolved_fock_build->precision = scf::FockPrecision::Float64;
          options.resolved_fock_build->screening_tolerance = options.screening_tolerance;
        }
        auto execution = inputs->execution;
        if (execution.range_exchange && index < inputs->item_df_range_exchange.size()) {
          execution.density_fitted_range_exchange = inputs->item_df_range_exchange[index];
          execution.automatic_density_fitted_range_exchange = false;
        }
        output = {role, options.energy_tolerance, options.density_tolerance,
                  options.screening_tolerance};
        return std::make_unique<KsPreparedBatch>(
            inputs->capabilities, std::vector<core::System>{std::move(system)}, execution,
            std::move(options), inputs->grid, inputs->backend, inputs->device, inputs->warm,
            std::move(auxiliary), inputs->packed_bytes, inputs->cold ? &*inputs->cold : nullptr,
            inputs->streamed, inputs->shell_eri);
      };
    }
    return replay;
  }

  generativeqc_status dispersion_diagnostic(std::size_t index,
                                            generativeqc_d3_runtime_diagnostic* d3,
                                            generativeqc_d4_runtime_diagnostic* d4) const override {
    if (index >= items_.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (!items_[index].plan) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    return items_[index].plan->dispersion_diagnostic(d3, d4);
  }

  std::optional<generativeqc_property_flags> supported_properties(
      std::size_t index) const noexcept override {
    if (index >= items_.size()) return std::nullopt;
    return items_[index].prepared_properties;
  }

  void invalidate_result() override {
    for (auto& item : items_)
      if (item.plan) item.plan->invalidate_final_state();
  }

  std::vector<BatchItemResult> execute_impl(const Coordinates& coordinates,
                                            bool compute_forces) override {
    return execute_items(coordinates, compute_forces, {});
  }

  std::vector<BatchItemResult> execute_selected_forces_impl(
      const Coordinates& coordinates, std::span<const std::uint8_t> forces) override {
    return execute_items(coordinates, false, forces);
  }

  /** Selection changes only derivative consumers. All items share the existing
   * SCF scheduler, warm policy, state generations and error isolation. */
  std::vector<BatchItemResult> execute_items(const Coordinates& coordinates, bool compute_forces,
                                             std::span<const std::uint8_t> selected_forces) {
    runtime::DeviceCapacityScope capacity_scope(capacity_.get());
    // A geometry replacement must not re-read the diagnostic switch and
    // instantiate unqualified dense derivative tensors instead of streaming.
    if (require_streamed_cpu_df_ && scf::cpu_materialized_df_derivatives_requested())
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "prepared CPU DF KS ECP requires streamed fitted derivatives");
    const auto wants_forces = [&](std::size_t index) {
      return selected_forces.empty() ? compute_forces : selected_forces[index] != 0;
    };
    // Every requested force still needs its exact prepared capability. An
    // energy-only neighbor does not grant or revoke another item's admission.
    // An energy-only DF capacity promise remains a batch-wide contract error.
    for (std::size_t i = 0; i < size(); ++i) {
      if (wants_forces(i) && items_[i].plan &&
          items_[i].plan->has_energy_only_df_capacity_promise())
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "CUDA DF forces are not admitted by this energy-only capacity promise; "
                          "prepare a separately admitted owner without that promise");
    }
    if (!coordinates.empty() && coordinates.size() != size())
      throw std::invalid_argument("KS batch coordinates do not match system count");
    for (auto& item : items_) item.failure = nullptr;
    std::vector<BatchItemResult> results(size());
    std::vector<scf::CoulombExchangeWork> target_coulomb_exchange_work(
        size(), scf::CoulombExchangeWork::empty());
    std::vector<bool> ready(size(), false);
#if GENERATIVEQC_HAS_CUDA
    std::vector<bool> moved_batch_seed(size(), false);
    std::vector<KsFrontierState> frontier(size());
#endif
    std::vector<std::optional<std::vector<double>>> preliminary_seeds(size());
    std::vector<scf::initial_guess::PreliminaryDiagnostic> preliminary_diagnostics(size());
    std::vector<bool> preliminary_requested(size(), false);
    // Allocate source-geometry metadata before launching any item. The success
    // path can then publish its last-good identity without a coordinate copy.
    std::vector<scf::HfWarmState> candidates(size());
    prepare_batch_item_owners(coordinates, compute_forces, selected_forces, results, candidates,
                              ready, preliminary_seeds, preliminary_diagnostics,
                              preliminary_requested
#if GENERATIVEQC_HAS_CUDA
                              ,
                              moved_batch_seed
#endif
    );

#if GENERATIVEQC_HAS_CUDA
    // Closed-shell frontier stability (#3606). The probe runs after the
    // attempt's energy/forces are final, borrows only idle DIIS storage and
    // restores the published J/K/XC outputs, so a stable state keeps its
    // exact energy, forces and final-state token. An unstable (saddle) state
    // is replaced only by a strictly lower state that passes the same probe.
    const KsFrontierPolicy frontier_policy;
    const char* frontier_switch = std::getenv("GENERATIVEQC_CUDA_KS_FRONTIER_PROBE");
    const bool frontier_enabled = !(frontier_switch && std::strcmp(frontier_switch, "0") == 0);
#endif

    const auto finish = [&](std::size_t i, scf::ScfResult native) {
      finalize_batch_item_result(i, std::move(native), wants_forces(i),
                                 target_coulomb_exchange_work[i], preliminary_requested[i],
                                 preliminary_diagnostics[i], candidates[i], results[i]);
    };

    // A rejected/nonconverged warm solve gets one cold retry. CUDA retries
    // retain the same per-item scheduler; a failed neighbor never halts it.
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
      std::vector<bool> running(size(), false);
      for (std::size_t i = 0; i < size(); ++i) {
        auto& result = results[i];
        // Retry only seed-related failures. Resource/driver failures and terminal
        // frontier-stability failures preserve their status and never fall back
        // into ordinary cold seed recovery.
        const bool seed_failure = retryable_seed_failure(result.status, items_[i].failure);
        const bool preliminary_seeded = preliminary_seeds[i].has_value();
        const bool first_seeded = result.warm_start_used || preliminary_seeded;
        const bool frontier_terminal =
#if GENERATIVEQC_HAS_CUDA
            frontier[i].terminal_failure || frontier[i].restarts != 0;
#else
            false;
#endif
        if (!ready[i] || (attempt && (!first_seeded || !seed_failure || frontier_terminal)))
          continue;
        if (attempt) {
          result.warm_start_fallback = true;
          // Release the failed attempt's exported history before starting another
          // solve, preserving the two-history resource bound.
          result.calculation.ks_diagnostic.reset();
          if (preliminary_requested[i]) {
            auto& diagnostic = preliminary_diagnostics[i];
            diagnostic.target_attempts = 2;
            diagnostic.discarded_target_iterations = result.calculation.convergence.iterations;
            diagnostic.discarded_target_fock_builds = result.calculation.fock_builds;
            diagnostic.work_counters_complete = result.status == GENERATIVEQC_STATUS_NOT_CONVERGED;
            if (preliminary_seeded)
              diagnostic.outcome = scf::initial_guess::PreliminaryOutcome::TargetRetried;
          }
          preliminary_seeds[i].reset();
        }
        auto& item = items_[i];
        item.failure = nullptr;
        result.detail.clear();
        const bool reuse = !attempt && result.warm_start_used;
        const auto* seed =
            reuse && !item.resident_warm
                ? &item.warm->density
                : (!attempt && preliminary_seeds[i] ? &*preliminary_seeds[i] : nullptr);
        try {
#if GENERATIVEQC_HAS_CUDA
          if (auto* cuda = item.plan->cuda_plan()) {
            if (!result.target_fock_work) result.target_fock_work.emplace();
            result.target_fock_work->begin_attempt();
            item.plan->set_following_force_memory(wants_forces(i));
            cuda->set_warm_start_updates(warm_enabled_ && warm_updates_);
            auto origin = dft::CudaKsSeedOrigin::External;
            if (!attempt && !reuse && preliminary_seeds[i])
              origin = dft::CudaKsSeedOrigin::NativeColdGuess;
            else if (reuse && seed && moved_batch_seed[i])
              origin = dft::CudaKsSeedOrigin::MovedBatchDensity;
            cuda->begin(seed, reuse && item.resident_warm && !preliminary_seeds[i], origin);
            running[i] = true;
            continue;
          }
#endif
          runtime::CpuRetainedCapacity neighbors(host_numeric_capacity(i));
          const auto discarded_iterations = result.calculation.convergence.iterations;
          const auto discarded_fock_builds = result.calculation.fock_builds;
          const bool discarded_complete = result.status == GENERATIVEQC_STATUS_NOT_CONVERGED;
          auto native = item.plan->run_host(
              seed, reuse && item.resident_warm, warm_enabled_ && warm_updates_, !attempt,
              !attempt && !reuse && cold_damping_ ? &*cold_damping_ : nullptr);
          if (attempt && item.plan->initial_guess_policy()) {
            auto& diagnostic = native.preliminary_guess;
            diagnostic.requested_kind =
                static_cast<std::uint32_t>(item.plan->initial_guess_policy()->kind);
            diagnostic.outcome = scf::initial_guess::PreliminaryOutcome::ExplicitDensity;
            diagnostic.target_attempts = 2;
            diagnostic.discarded_target_iterations = discarded_iterations;
            diagnostic.discarded_target_fock_builds = discarded_fock_builds;
            diagnostic.work_counters_complete = discarded_complete;
          }
          finish(i, std::move(native));
        } catch (...) {
          if (execution_plan_.cosx_v1) item.plan->invalidate_final_state();
          target_coulomb_exchange_work[i].complete = false;
          if (result.calculation.ks_diagnostic)
            result.calculation.ks_diagnostic->coulomb_exchange_work.complete = false;
          items_[i].failure = std::current_exception();
          result.status = item_exception_status();
          result.detail = item_exception_detail();
        }
      }
#if GENERATIVEQC_HAS_CUDA
      while (std::any_of(running.begin(), running.end(), [](bool value) { return value; })) {
        // Submit ALL active streams before synchronizing any scalar record.
        for (std::size_t i = 0; i < size(); ++i) {
          if (!running[i]) continue;
          try {
            items_[i].plan->cuda_plan()->enqueue_iteration();
          } catch (...) {
            target_coulomb_exchange_work[i].complete = false;
            if (results[i].calculation.ks_diagnostic)
              results[i].calculation.ks_diagnostic->coulomb_exchange_work.complete = false;
            items_[i].failure = std::current_exception();
            results[i].status = item_exception_status();
            results[i].detail = item_exception_detail();
            running[i] = false;
          }
        }
        for (std::size_t i = 0; i < size(); ++i) {
          if (!running[i]) continue;
          try {
            auto* cuda = items_[i].plan->cuda_plan();
            if (cuda->finish_iteration()) continue;
            running[i] = false;
            if (cuda->failed()) {
              results[i].calculation = adapt_result(cuda->result(false), backend_,
                                                    items_[i].plan->compact_range_df_eligible());
              throw MethodError(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, cuda->failure_detail());
            }
            finish(i, cuda->result(false));
            results[i].detail = cuda->failure_detail();
            results[i].target_fock_work->finish_attempt(cuda->completed_fock_builds());
            if (run_cuda_frontier_followup(i, *cuda, frontier_enabled, frontier_policy, frontier[i],
                                           candidates[i], results[i]))
              running[i] = true;
          } catch (...) {
            target_coulomb_exchange_work[i].complete = false;
            if (results[i].calculation.ks_diagnostic)
              results[i].calculation.ks_diagnostic->coulomb_exchange_work.complete = false;
            items_[i].failure = std::current_exception();
            results[i].status = item_exception_status();
            results[i].detail = item_exception_detail();
            running[i] = false;
          }
        }
      }
#endif
    }
    runtime::sample_cpu_capacity(host_numeric_capacity());
    return results;
  }

  /** Run one item with the exact batch schedule, preserving scalar error semantics.
   * Nonconvergence returns diagnostics; other failures remain exceptions. */
  Result execute_single(bool compute_forces) {
    if (size() != 1) throw std::logic_error("single calculation requires exactly one KS item");
    auto results = execute({}, compute_forces);
    auto& result = results.front();
    if (result.status != GENERATIVEQC_STATUS_SUCCESS &&
        result.status != GENERATIVEQC_STATUS_NOT_CONVERGED) {
      if (items_.front().failure) std::rethrow_exception(items_.front().failure);
      throw MethodError(result.status, "prepared KS calculation failed");
    }
    return std::move(result.calculation);
  }

  /** Bind per-item coordinates, materialize/rebuild moved owners, and prepare cold seeds. */
  void prepare_batch_item_owners(
      const Coordinates& coordinates, bool compute_forces,
      std::span<const std::uint8_t> selected_forces, std::vector<BatchItemResult>& results,
      std::vector<scf::HfWarmState>& candidates, std::vector<bool>& ready,
      std::vector<std::optional<std::vector<double>>>& preliminary_seeds,
      std::vector<scf::initial_guess::PreliminaryDiagnostic>& preliminary_diagnostics,
      std::vector<bool>& preliminary_requested
#if GENERATIVEQC_HAS_CUDA
      ,
      std::vector<bool>& moved_batch_seed
#endif
  ) {
    const auto wants_forces = [&](std::size_t index) {
      return selected_forces.empty() ? compute_forces : selected_forces[index] != 0;
    };
    for (std::size_t i = 0; i < size(); ++i) {
      auto& result = results[i];
      try {
        auto target = geometry::bind_batch_item(systems_[i], coordinates, i, result, backend_, i);
        auto& item = items_[i];
        // Public CPU and CUDA forces cannot retry through a separate Python
        // controller. Refuse an unqualified slot before rebuilding its owner
        // or launching SCF; admit neighbors independently and leave the last
        // good state available for replay.
        if (wants_forces(i) && !(item.prepared_properties & GENERATIVEQC_PROPERTY_FORCES))
          throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "native DFT analytic forces are unqualified for this prepared context");
        candidates[i].coordinates = geometry::coordinates(target);
        if (!item.plan || geometry::coordinates(item.plan->system()) != candidates[i].coordinates) {
          // Preserve the last GOOD seed before freeing its device owner. This
          // explicit rebuild download is never part of routine SCF iterations.
          materialize_warm(i);
#if GENERATIVEQC_HAS_CUDA
          if (auto* cuda = item.plan ? item.plan->cuda_plan() : nullptr) {
            // A resident seed belongs to a successful solve in this batch.
            // Imported checkpoints and failed geometry rebuilds have no such lease.
            moved_batch_seed[i] = item.resident_warm && item.warm &&
                                  item.warm->coordinates != candidates[i].coordinates;
            add_transfers(item.retired_transfers, cuda->transfers());
          }
#endif
          item.plan.reset();
          item.resident_warm = false;
          item.plan = make_plan(target, item.stationary_device_allowance,
                                item.density_fitted_range_exchange);
          item.density_fitted_range_exchange = item.plan->density_fitted_range_exchange();
        }
        result.warm_start_used = warm_enabled_ && item.warm.has_value();
#if GENERATIVEQC_HAS_CUDA
        if (item.plan->cuda_plan() && item.plan->initial_guess_policy()) {
          auto& diagnostic = preliminary_diagnostics[i];
          preliminary_requested[i] = true;
          diagnostic.requested_kind =
              static_cast<std::uint32_t>(item.plan->initial_guess_policy()->kind);
          diagnostic.target_attempts = 1;
          if (result.warm_start_used) {
            diagnostic.outcome = scf::initial_guess::PreliminaryOutcome::ExplicitDensity;
          } else {
            preliminary_seeds[i] = item.plan->prepare_cold_initial_guess(diagnostic);
          }
        }
#else
        (void)preliminary_seeds;
        (void)preliminary_diagnostics;
        (void)preliminary_requested;
#endif
        ready[i] = true;
      } catch (...) {
        items_[i].failure = std::current_exception();
        result.status = item_exception_status();
        result.detail = item_exception_detail();
      }
    }
  }

  /** Adapt one completed SCF result, attach prepared forces/dispersion, and publish warm state. */
  void finalize_batch_item_result(
      std::size_t i, scf::ScfResult native, bool item_wants_forces,
      scf::CoulombExchangeWork& observed, bool item_preliminary_requested,
      const scf::initial_guess::PreliminaryDiagnostic& item_preliminary_diagnostic,
      scf::HfWarmState& candidate, BatchItemResult& result) {
    observed.add(native.dft_diagnostic.coulomb_exchange_work);
    native.dft_diagnostic.coulomb_exchange_work = observed;
    if (execution_plan_.range_exchange)
      native.dft_diagnostic.range_exchange_route = items_[i].density_fitted_range_exchange
                                                       ? dft::RangeExchangeRoute::Fitted
                                                       : dft::RangeExchangeRoute::Exact;
    if (item_preliminary_requested && !native.preliminary_guess.requested_kind)
      native.preliminary_guess = item_preliminary_diagnostic;
    result.calculation =
        adapt_result(std::move(native), backend_, items_[i].plan->compact_range_df_eligible());
    if (item_wants_forces && result.calculation.convergence.converged)
      items_[i].plan->add_prepared_native_forces(result.calculation);
    items_[i].plan->apply_external_electrostatics(result.calculation, item_wants_forces);
    items_[i].plan->apply_dispersion(result.calculation);
    items_[i].plan->apply_pt2_correlation(result.calculation);
    const auto& calculation = result.calculation;
    result.status = calculation.convergence.converged ? GENERATIVEQC_STATUS_SUCCESS
                                                      : GENERATIVEQC_STATUS_NOT_CONVERGED;
    if (calculation.convergence.converged && warm_enabled_ && warm_updates_) {
      items_[i].plan->publish_cosx_warm_density();
      auto& state = candidate;
      state.energy = calculation.energy;
      state.energy_change = calculation.convergence.energy_change;
      state.density_rms = calculation.convergence.residual_rms;
      state.iterations = calculation.convergence.iterations;
      items_[i].warm = std::move(state);
      items_[i].resident_warm = true;
    }
  }

#if GENERATIVEQC_HAS_CUDA
  static void publish_cuda_frontier_state(const KsFrontierState& state,
                                          BatchItemResult& result) noexcept {
    auto& diagnostic = result.calculation.ks_diagnostic;
    if (!diagnostic || !diagnostic->execution_selection) return;
    auto& selection = *diagnostic->execution_selection;
    selection.frontier_probe_energies = state.probe_energies;
    selection.frontier_restarts = state.restarts;
    selection.frontier_discarded_iterations = state.discarded_iterations;
    selection.frontier_discarded_fock_builds = state.discarded_fock_builds;
    selection.frontier_outcome = state.outcome;
  }

  /** Run closed-shell HOMO->LUMO frontier stability follow-up on a converged CUDA KS slot.
   * Returns true when a downhill restart has begun on the same owner. */
  template <class CudaPlan>
  bool run_cuda_frontier_followup(std::size_t i, CudaPlan& cuda, bool frontier_enabled,
                                  const KsFrontierPolicy& frontier_policy, KsFrontierState& state,
                                  scf::HfWarmState& candidate, BatchItemResult& result) {
    if (!frontier_enabled) return false;
    const bool restarted = state.restarts != 0;
    const auto number = [](double value) {
      char text[32]{};
      std::snprintf(text, sizeof(text), "%.10g", value);
      return std::string(text);
    };
    const auto note = [&](const std::string& text) {
      if (!state.record.empty()) state.record += "; ";
      state.record += text;
    };
    const auto discard = [&] {
      state.discarded_iterations += result.calculation.convergence.iterations;
      state.discarded_fock_builds += result.calculation.fock_builds;
    };
    const auto restart_next = [&]() -> bool {
      if (state.seeds.empty() || state.restarts >= frontier_policy.max_restarts) return false;
      state.active_seed = std::move(state.seeds.front());
      state.seeds.pop_front();
      ++state.restarts;
      // finalize_batch_item_result() moved this geometry's warm candidate into
      // the discarded state's warm record. Return it so only the accepted state publishes.
      if (warm_enabled_ && warm_updates_ && items_[i].warm) {
        candidate = std::move(*items_[i].warm);
        items_[i].warm.reset();
        items_[i].resident_warm = false;
      }
      result.target_fock_work->begin_attempt();
      cuda.begin(&state.active_seed, false, dft::CudaKsSeedOrigin::External);
      return true;
    };
    // Never publish the saddle, its warm seed or its final-state leases.
    const auto invalidate_and_fail = [&](generativeqc_status status, const std::string& why,
                                         const std::string& message) {
      note(why);
      state.seeds.clear();
      state.terminal_failure = true;
      cuda.invalidate_final_state();
      cuda.clear_warm_start();
      items_[i].warm.reset();
      items_[i].resident_warm = false;
      result.calculation.convergence.converged = false;
      publish_cuda_frontier_state(state, result);
      return MethodError(status, message);
    };
    const auto failure = [&](const std::string& why) {
      return invalidate_and_fail(GENERATIVEQC_STATUS_NUMERICAL_FAILURE, why,
                                 "converged closed-shell KS state is an internal saddle along its "
                                 "HOMO->LUMO rotation and no lower stable state was reached (" +
                                     state.record + (state.record.empty() ? "" : "; ") + why + ")");
    };
    if (result.status != GENERATIVEQC_STATUS_SUCCESS || !result.calculation.convergence.converged) {
      if (!restarted) return false;
      note("restart " + std::to_string(state.restarts) + " did not converge");
      discard();
      if (restart_next()) return true;
      throw failure("no further downhill seed");
    }
    dft::CudaKsFinalStateToken token;
    dft::CudaKsFrontierRotationProbe probe;
    std::string detail;
    const auto token_status = cuda.final_state_token(token, detail);
    if (token_status != GENERATIVEQC_STATUS_SUCCESS) {
      if (token_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && !restarted) {
        // Owners outside the probe domain keep the incumbent unchecked state.
        state.outcome = 3;
        publish_cuda_frontier_state(state, result);
        return false;
      }
      if (restarted) throw failure("restarted state could not be probed: " + detail);
      throw invalidate_and_fail(token_status, "final state token unavailable: " + detail,
                                "CUDA KS frontier stability probe failed to obtain final-state "
                                "token: " +
                                    detail);
    }
    const auto probe_status =
        cuda.probe_frontier_rotation(token, {frontier_policy.probe_angle}, probe, detail);
    if (probe_status != GENERATIVEQC_STATUS_SUCCESS) {
      if (probe_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && !restarted) {
        // Owners outside the probe domain keep the incumbent unchecked state.
        state.outcome = 3;
        publish_cuda_frontier_state(state, result);
        return false;
      }
      if (restarted) throw failure("restarted state could not be probed: " + detail);
      throw invalidate_and_fail(probe_status, "frontier probe failed: " + detail,
                                "CUDA KS frontier stability probe failed: " + detail);
    }
    if (probe.energy_changes.empty()) {
      if (restarted) throw failure("restarted state probe returned no energy change");
      throw invalidate_and_fail(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                                "frontier probe returned no energy change",
                                "CUDA KS frontier stability probe returned no energy change");
    }
    ++state.probe_energies;
    const auto energy = probe.reference_energy;
    const auto change = probe.energy_changes.front();
    const auto verdict =
        classify_frontier_state(energy, change, state.ceiling, frontier_policy.threshold);
    if (verdict == KsFrontierVerdict::Accept) {
      state.outcome = restarted ? 2 : 1;
      if (restarted) {
        note("accepted stable E=" + number(energy));
        result.detail = state.record;
      }
      publish_cuda_frontier_state(state, result);
      return false;
    }
    if (verdict == KsFrontierVerdict::Retry) {
      note("restart " + std::to_string(state.restarts) + " reached E=" + number(energy));
      discard();
      if (restart_next()) return true;
      throw failure("no further downhill seed");
    }
    // A strictly lower internal saddle: record the ceiling before any fallible
    // line-search or seed-export work so no later recovery can publish a higher state.
    state.ceiling = std::min(state.ceiling, energy);
    note("E=" + number(energy) + " dE(" + number(frontier_policy.probe_angle) +
         ")=" + number(change) + " gap=" + number(probe.homo_lumo_gap));
    dft::CudaKsFrontierRotationProbe search;
    const std::vector<double> angles(frontier_policy.search_angles.begin(),
                                     frontier_policy.search_angles.end());
    if (cuda.probe_frontier_rotation(token, angles, search, detail) != GENERATIVEQC_STATUS_SUCCESS)
      throw failure("line search failed: " + detail);
    state.probe_energies += search.angles.size();
    search.angles.push_back(frontier_policy.probe_angle);
    search.energy_changes.push_back(change);
    const auto ranked =
        rank_frontier_angles(search.angles, search.energy_changes, frontier_policy.threshold,
                             frontier_policy.seeds_per_search);
    state.seeds.clear();
    for (const auto angle : ranked) {
      std::vector<double> seed;
      if (cuda.frontier_rotated_density(token, angle, seed, detail) != GENERATIVEQC_STATUS_SUCCESS)
        throw failure("rotated seed export failed: " + detail);
      state.seeds.push_back(std::move(seed));
    }
    discard();
    if (restart_next()) return true;
    throw failure("no downhill seed");
  }
#endif

  /** Borrow the sole scientific port; the facade never replaces this geometry. */
  KsSingleOwnerPort& single_owner() const { return *items_.at(0).plan; }

  void clear_warm_starts() override {
    for (auto& item : items_) {
      item.warm.reset();
      item.resident_warm = false;
      if (item.plan) item.plan->clear_warm_start();
    }
  }

  std::size_t warm_density_size(std::size_t index) const override {
    const auto n = molecule::ao_count(systems_.at(index));
    const std::size_t spins = execution_plan_.spin_channels;
    if (!n || n > std::numeric_limits<std::size_t>::max() / n / spins / sizeof(double))
      throw std::invalid_argument("KS warm density dimensions overflow");
    return spins * n * n;
  }

  const std::optional<scf::HfWarmState>& warm_state(std::size_t index) const override {
    materialize_warm(index);
    return items_.at(index).warm;
  }

  void restore_warm_states(std::vector<std::optional<scf::HfWarmState>> states) override {
    runtime::DeviceCapacityScope capacity_scope(capacity_.get());
    if (!warm_enabled_ || states.size() != size())
      throw std::invalid_argument("KS seed restore requires a matching warm-enabled batch");
    for (std::size_t i = 0; i < size(); ++i) {
      if (!states[i]) continue;
      const auto& state = *states[i];
      if (state.density.size() != warm_density_size(i) ||
          !geometry::valid_coordinates(state.coordinates, systems_[i]) || state.iterations < 0 ||
          !std::isfinite(state.energy) || !std::isfinite(state.energy_change) ||
          !std::isfinite(state.density_rms) || state.density_rms < 0)
        throw std::invalid_argument("invalid KS seed dimensions or diagnostics");
      auto source = systems_[i];
      geometry::set_coordinates(source, state.coordinates);
      scf::initial_guess::EigenOperation eigen;
      scf::initial_guess::MatrixProductOperation products;
#if GENERATIVEQC_HAS_CUDA
      if (auto* cuda = items_[i].plan ? items_[i].plan->cuda_plan() : nullptr) {
        eigen = cuda->seed_eigen_operation();
        products = cuda->seed_product_operation();
      }
#endif
      // This common validation reads only source S and checks the shared
      // spin-density convention. An idle CUDA plan supplies the ordinary
      // eigensolver and optional products without overwriting final/warm state.
      // Source coordinates still determine S for changed-geometry checkpoints.
      // The shared validator retains its legacy near-symmetric input fallback.
      scf::validate_hf_warm_density(
          source,
          ks_is_unrestricted(execution_plan_) ? GENERATIVEQC_METHOD_UHF : GENERATIVEQC_METHOD_RHF,
          state.density, eigen, products);
    }
    // All source-metric validation precedes the no-throw commit. Missing
    // entries preserve neighbors, including their resident density ownership.
    for (std::size_t i = 0; i < size(); ++i) {
      if (!states[i]) continue;
      auto& item = items_[i];
      item.warm.swap(states[i]);
      item.resident_warm = false;
      if (item.plan) item.plan->clear_warm_start();
    }
  }

  void set_warm_start_updates(bool enabled) override { warm_updates_ = enabled; }

  std::optional<KsTransportDiagnostic> ks_transport_diagnostic(std::size_t index) const override {
    const auto& item = items_.at(index);
#if GENERATIVEQC_HAS_CUDA
    if (auto* cuda = item.plan ? item.plan->cuda_plan() : nullptr) {
      auto cumulative = item.retired_transfers;
      add_transfers(cumulative, cuda->transfers());
      return adapt_transfers(cumulative);
    }
#endif
    return std::nullopt;
  }

  generativeqc_status automatic_artifact_diagnostic(std::size_t index,
                                                    KsAutomaticArtifactDiagnostic& output,
                                                    std::string& detail) const override {
    if (index >= items_.size() || !items_[index].plan) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    // Geometry/driver failures can precede begin() revoking the solver token.
    // Retained last-good state is not evidence for this failed item.
    if (items_[index].failure) std::rethrow_exception(items_[index].failure);
    return items_[index].plan->automatic_artifact_diagnostic(output, detail);
  }

  generativeqc_status final_state_token(std::size_t index, dft::CudaKsFinalStateToken& token,
                                        std::string& detail) const override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->final_state_token(token, detail);
    token = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status read_final_state(std::size_t index,
                                       const dft::CudaKsFinalStateToken& expected,
                                       bool compute_weighted_density,
                                       dft::VerifiedKsFinalState& state,
                                       std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->read_final_state(expected, compute_weighted_density, state,
                                                  detail);
    state = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status native_cuda_stationary_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected,
      std::size_t maximum_device_bytes, std::vector<double>& output,
      dft::CudaStationaryResources& resources, std::string& detail,
      scf::DirectForcePrecisionRequest* precision = nullptr) {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->native_cuda_stationary_gradient(
          expected, maximum_device_bytes, output, resources, detail, precision);
    resources = {};
    detail = "KS batch item has no native stationary owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status native_cuda_stationary_capacity(std::size_t index,
                                                      dft::CudaStationaryCapacity& capacity,
                                                      std::string& detail) const {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->native_cuda_stationary_capacity(capacity, detail);
    detail = "KS batch item has no native stationary owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status native_cuda_stationary_limit(std::size_t index,
                                                   std::size_t maximum_device_bytes,
                                                   std::string& detail) {
    if (index >= items_.size() || !items_[index].plan) {
      detail = "native CUDA stationary allowance requires a live prepared item";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const auto status =
        items_[index].plan->native_cuda_stationary_limit(maximum_device_bytes, detail);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      items_[index].stationary_device_allowance = maximum_device_bytes;
    return status;
  }

  generativeqc_status resident_orbital_frame(std::size_t index,
                                             const dft::CudaKsFinalStateToken& expected,
                                             dft::CudaKsResidentOrbitalFrameBinding& binding,
                                             std::string& detail, bool prepare) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_orbital_frame(expected, binding, detail, prepare);
    binding = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status resident_fock_sources(std::size_t index,
                                            const dft::CudaKsFinalStateToken& expected,
                                            dft::CudaKsResidentFockBinding& binding,
                                            std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_fock_sources(expected, binding, detail);
    binding = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status resident_grid_reference(std::size_t index,
                                              const dft::CudaKsFinalStateToken& expected,
                                              dft::CudaKsResidentGridBinding& binding,
                                              std::string& detail,
                                              dft::CudaKsGridRole role) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_grid_reference(expected, binding, detail, role);
    binding = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status resident_density(std::size_t index,
                                       const dft::CudaKsFinalStateToken& expected, int& device,
                                       const double*& alpha, const double*& beta,
                                       std::size_t& matrix_elements, unsigned& spins,
                                       void*& source_stream, std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_density(expected, device, alpha, beta, matrix_elements,
                                                  spins, source_stream, detail);
    device = -1;
    alpha = nullptr;
    beta = nullptr;
    matrix_elements = 0;
    spins = 0;
    source_stream = nullptr;
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status fixed_density_profile(std::size_t index,
                                            const dft::CudaKsFinalStateToken& expected,
                                            KsFixedDensityProfile& profile,
                                            std::string& detail) override {
    profile = {};
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->fixed_density_profile(expected, profile, detail);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status resident_grid(std::size_t index, const dft::CudaKsFinalStateToken& expected,
                                    int& device, const double*& points, const double*& weights,
                                    const double*& atomic_weights, std::size_t& point_count,
                                    std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_grid(expected, device, points, weights, atomic_weights,
                                               point_count, detail);
    device = -1;
    points = nullptr;
    weights = nullptr;
    atomic_weights = nullptr;
    point_count = 0;
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status resident_nonlocal_features(std::size_t index,
                                                 const dft::CudaKsFinalStateToken& expected,
                                                 int& device, const double*& density,
                                                 const double*& gradient, std::size_t& point_count,
                                                 void*& source_stream,
                                                 std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->resident_nonlocal_features(expected, device, density, gradient,
                                                            point_count, source_stream, detail);
    device = -1;
    density = nullptr;
    gradient = nullptr;
    point_count = 0;
    source_stream = nullptr;
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status read_derivative_state(std::size_t index,
                                            const dft::CudaKsFinalStateToken& expected,
                                            KsDerivativeSnapshot& output,
                                            std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->read_derivative_state(expected, output, detail);
    output = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status read_derivative_sources(std::size_t index,
                                              const dft::CudaKsFinalStateToken& expected,
                                              KsDerivativeSnapshot& output,
                                              std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->read_derivative_sources(expected, output, detail);
    output = {};
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status borrow_host_derivative_sources(std::size_t index,
                                                     const dft::CudaKsFinalStateToken& expected,
                                                     KsHostDerivativeSources& output,
                                                     std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->borrow_host_derivative_sources(expected, output, detail);
    output = {};
    detail = "KS batch item has no prepared native CPU source owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status borrow_integral_system(std::size_t index,
                                             const dft::CudaKsFinalStateToken& expected,
                                             const core::System*& output,
                                             std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->borrow_integral_system(expected, output, detail);
    output = nullptr;
    detail = "KS batch item has no prepared integral-system owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status borrow_hessian_corrections(std::size_t index,
                                                 const dft::CudaKsFinalStateToken& expected,
                                                 KsHessianCorrections& output,
                                                 std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->borrow_hessian_corrections(expected, output, detail);
    output = {};
    detail = "KS batch item has no prepared post-SCF Hessian owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cuda_prepare_force_memory(std::size_t index,
                                                const dft::CudaKsFinalStateToken& expected,
                                                std::size_t additional_device_bytes,
                                                std::array<std::uint64_t, 4>& receipt,
                                                std::string& detail) override {
    receipt = {};
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cuda_prepare_force_memory(expected, additional_device_bytes,
                                                           receipt, detail);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cuda_integral_gradient_additional_device_bytes(
      std::size_t index, const dft::CudaKsFinalStateToken& expected, std::size_t& bytes,
      std::string& detail) override {
    bytes = 0;
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cuda_integral_gradient_additional_device_bytes(expected, bytes,
                                                                                detail);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cpu_semilocal_compat_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
      std::vector<double>& output, std::size_t maximum_bytes, std::uint64_t& numeric_bytes,
      std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cpu_semilocal_compat_gradient(
          expected, density, tile_points, output, maximum_bytes, numeric_bytes, detail);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cpu_nonlocal_compat_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
      std::vector<double>& output, std::size_t maximum_bytes, std::array<std::uint64_t, 2>& work,
      std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cpu_nonlocal_compat_gradient(expected, density, tile_points,
                                                              output, maximum_bytes, work, detail);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status density_fitted_integral_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density,
      const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->density_fitted_integral_gradient(
          expected, density, weighted_density, output, maximum_bytes, work, detail);
    output.clear();
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cuda_full_range_integral_derivatives(
      std::size_t index, const dft::CudaKsFinalStateToken& expected, std::vector<double>& output,
      std::string& detail) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cuda_full_range_integral_derivatives(expected, output, detail);
    output.clear();
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status mixed_density_fitted_integral_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density,
      const std::vector<scf::reference::Matrix>& weighted_density,
      std::span<const double> lr_correction, std::vector<double>& output, std::size_t maximum_bytes,
      std::array<std::uint64_t, 9>& work, std::string& detail,
      CpuMixedRangeWork* cpu_range) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->mixed_rsh_df_integral_gradient(
          expected, output, maximum_bytes, work, detail, &density, &weighted_density, lr_correction,
          cpu_range);
    output.clear();
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  generativeqc_status cuda_integral_gradient(
      std::size_t index, const dft::CudaKsFinalStateToken& expected, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail,
      const std::vector<scf::reference::Matrix>* cached_density = nullptr,
      const std::vector<scf::reference::Matrix>* cached_weighted_density = nullptr,
      bool combined_two_electron = false, bool separate_ecp = false) override {
    if (index < items_.size() && items_[index].plan)
      return items_[index].plan->cuda_integral_gradient(
          expected, output, maximum_bytes, work, detail, cached_density, cached_weighted_density,
          combined_two_electron, separate_ecp);
    detail = "KS batch item has no prepared final-state owner";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  std::vector<scf::CudaDensityFittingMetricDiagnostic> last_density_fitting_metric_diagnostics()
      const override {
    std::vector<scf::CudaDensityFittingMetricDiagnostic> result;
    for (std::size_t index = 0; index < items_.size(); ++index)
      if (items_[index].plan)
        for (auto diagnostic : items_[index].plan->fitted_diagnostics()) {
          // KS assigns one provider/bucket per input slot, including equal shapes.
          diagnostic.bucket_id = index;
          diagnostic.system_index = index;
          result.push_back(diagnostic);
        }
    return result;
  }

 private:
  /** All other owners remain alive while one CPU item executes. The selected
   * item's externally materialized seed is also distinct from its plan. */
  std::size_t host_numeric_capacity(std::size_t exclude_plan = SIZE_MAX) const noexcept {
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < items_.size(); ++i) {
      const auto& item = items_[i];
      if (item.plan && i != exclude_plan)
        bytes = runtime::add_capacity(bytes, item.plan->host_numeric_capacity());
      if (item.warm)
        bytes = runtime::add_capacity(
            bytes, runtime::vector_capacities(item.warm->density, item.warm->coordinates));
    }
    return bytes;
  }

  struct Item {
    // Once automatic admission selects exact LR, later plans keep it.
    // A fitted automatic owner rechecks its metric when geometry changes.
    bool density_fitted_range_exchange{};
    // Admission belongs to the immutable prepared model/basis/backend, not a
    // replaceable geometry owner. A failed rebuild must not revoke it and
    // prevent the next force replay from reconstructing this item's plan.
    generativeqc_property_flags prepared_properties{};
    std::optional<std::size_t> stationary_device_allowance;
    // A single-calculation adapter rethrows the original terminal failure so
    // C ABI status mapping and context detail survive the ragged scheduler.
    std::exception_ptr failure;
    std::unique_ptr<KsPreparedState> plan;
    // Density is materialized only for explicit output, import, or rebuilding
    // an owner. Empty density with resident_warm=true is a valid lazy snapshot.
    mutable std::optional<scf::HfWarmState> warm;
    bool resident_warm{};
#if GENERATIVEQC_HAS_CUDA
    dft::CudaKsTransfers retired_transfers;
#endif
  };
  std::unique_ptr<KsPreparedState> make_plan(
      const core::System& system, std::optional<std::size_t> stationary_device_allowance = {},
      std::optional<bool> density_fitted_range_exchange = {}) const {
    runtime::DeviceCapacityScope capacity_scope(capacity_.get());
    auto execution_plan = execution_plan_;
    const bool initial_geometry = !density_fitted_range_exchange.has_value();
    if (density_fitted_range_exchange)
      execution_plan.density_fitted_range_exchange = *density_fitted_range_exchange;
    execution_plan.automatic_density_fitted_range_exchange =
        execution_plan.automatic_density_fitted_range_exchange &&
        execution_plan.density_fitted_range_exchange;
    const auto prepare = [&] {
      return std::make_unique<KsPreparedState>(
          capabilities_, system, execution_plan, options_, grid_spec_, backend_, device_,
          ks_auxiliary_for_system(system, auxiliary_), capacity_.get(), packed_eri_, shell_eri_,
          initial_geometry, systems_.size() == 1);
    };
    std::unique_ptr<KsPreparedState> plan;
    try {
      plan = prepare();
    } catch (const AutomaticLrFitRefused&) {
      // The partially built fitted owner has unwound before the exact retry.
    } catch (const std::bad_alloc&) {
      if (!initial_geometry || !execution_plan.automatic_density_fitted_range_exchange ||
          ks_is_wb97x_rks(execution_plan))
        throw;
#if GENERATIVEQC_HAS_CUDA
      if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
          throw MethodError(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(pending));
      }
#endif
    }
    if (!plan) {
      // All fitted candidate providers have retired. Exact preparation can
      // use the original explicit total DF cap without overlapping owners.
      execution_plan.density_fitted_range_exchange = false;
      execution_plan.automatic_density_fitted_range_exchange = false;
      plan = prepare();
    }
    if (stationary_device_allowance) {
      std::string detail;
      const auto status = plan->native_cuda_stationary_limit(*stationary_device_allowance, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) throw MethodError(status, detail);
    }
    return plan;
  }
  void materialize_warm(std::size_t i) const {
    const auto& item = items_.at(i);
    if (item.warm && item.warm->density.empty() && item.resident_warm)
      item.warm->density = item.plan->warm_density();
  }

  Capabilities capabilities_;
  std::vector<core::System> systems_;
  NativeKsExecutionPlan execution_plan_;
  scf::ScfOptions options_;
  dft::GridSpec grid_spec_;
  generativeqc_backend backend_;
  int device_;
  bool warm_enabled_, warm_updates_{true};
  std::optional<core::System> auxiliary_;
  const std::optional<scf::CpuPackedEriPreparation> packed_eri_;
  const std::optional<scf::CpuShellEriPreparation> shell_eri_;
  const std::optional<scf::RksColdFockDamping> cold_damping_;
  const bool require_streamed_cpu_df_;
  // Declared before items: their allocations retire while the promise is open.
  std::unique_ptr<runtime::DeviceCapacityReservation> capacity_;
  std::vector<Item> items_;
};

}  // namespace

std::size_t ks_batch_replay_bytes(const PreparedBatch& batch) noexcept {
  const auto* ks = dynamic_cast<const KsPreparedBatch*>(&batch);
  return ks ? ks->replay_input_bytes() : 0;
}

KsBatchReplay stage_ks_batch_replay(const PreparedBatch& batch) {
  const auto* ks = dynamic_cast<const KsPreparedBatch*>(&batch);
  return ks ? ks->stage_replay() : KsBatchReplay{};
}

std::size_t cuda_ks_fitted_fock_host_capacity(const core::System& orbital,
                                              const core::System* auxiliary,
                                              const scf::ScfOptions& options,
                                              const NativeKsExecutionPlan& plan, bool forces,
                                              std::size_t ecp_host_bytes) {
#if GENERATIVEQC_HAS_CUDA
  // All admitted fitted full-range models retain their first-order DF source
  // even in an energy-only batch; scalar ECP setups additionally stage host ECP
  // buffers, and force leases stage one-electron derivatives.
  const auto capacity = ks_fitted_provider_capacity(orbital, auxiliary, options, plan);
  auto host_bytes =
      runtime::size_add(scf::prepared_df_fock_host_capacity(
                            scf::df_source_capacity::shape(orbital),
                            scf::df_source_capacity::shape(auxiliary ? *auxiliary : orbital),
                            capacity.retained_response_bytes),
                        ecp_host_bytes);
  if (forces) {
    const auto shape = scf::df_source_capacity::shape(orbital);
    host_bytes = runtime::size_add(
        host_bytes, scf::cuda_ks_one_electron_capacity(shape.cartesian_aos, shape.atoms,
                                                       shape.shells, shape.primitives));
  }
  return host_bytes;
#else
  (void)orbital;
  (void)auxiliary;
  (void)options;
  (void)plan;
  (void)forces;
  (void)ecp_host_bytes;
  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "fitted CUDA host capacity requires a CUDA-enabled library");
#endif
}

std::size_t cuda_ks_radial_fock_host_capacity(const core::System& orbital,
                                              const core::System* auxiliary,
                                              const scf::ScfOptions& options,
                                              const NativeKsExecutionPlan& plan,
                                              std::size_t ecp_host_bytes, bool forces) {
#if GENERATIVEQC_HAS_CUDA
  const auto orbital_shape = scf::df_source_capacity::shape(orbital);
  const auto bare_one_electron =
      scf::cuda_ks_one_electron_capacity(orbital_shape.cartesian_aos, orbital_shape.atoms,
                                         orbital_shape.shells, orbital_shape.primitives);
  const auto exact_host = [&]() {
    const auto device = scf::cuda_direct_coulomb_device_bytes(
        1, orbital_shape.public_aos, orbital_shape.atoms, orbital_shape.shells,
        orbital_shape.primitives, 1, true);
    return scf::cuda_ks_direct_fock_host_capacity(orbital_shape, device, bare_one_electron,
                                                  ecp_host_bytes);
  };
  if (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE) return exact_host();
  const auto& fitted_basis = auxiliary ? *auxiliary : orbital;
  const auto auxiliary_shape = scf::df_source_capacity::shape(fitted_basis);
  const auto& strategy = *options.resolved_fock_build;
  const auto reservation = ks_fitted_projection_reservation(orbital, plan, strategy);
  const auto projected_rank = std::max(reservation.restricted_rank, reservation.unrestricted_rank);
  const auto full_df_host = [&](std::size_t cap) {
    const auto device = scf::prepared_df_fock_device_capacity(
        orbital_shape, auxiliary_shape, cap, 0, projected_rank, true, false,
        scf::requested_df_pair_storage_request() == scf::DfPairStorageRequest::Automatic);
    const auto host = scf::prepared_df_fock_host_capacity(orbital_shape, auxiliary_shape,
                                                          device.retained_response_bytes);
    return runtime::size_add(host, ecp_host_bytes);
  };
  const bool wb97x = ks_is_wb97x_rks(plan);
  const auto bytes = wb97x ? options.density_fitting_memory_budget_bytes
                           : ks_fitted_provider_budget(options, plan, false);
  if (wb97x && bytes == 1) throw std::bad_alloc();
  const auto policy =
      wb97x ? KsRangeExchangePolicy::Automatic
            : ks_range_exchange_policy(
                  true, (dft::semilocal_family_metadata(plan.semilocal_family).range_omega > 0.0 ||
                         dft::generated::host_range_point(plan.functional) != nullptr)
                            ? KsRangeExchangePolicy::Automatic
                            : KsRangeExchangePolicy::Exact);
  std::size_t host_bytes = 0;
  if (policy != KsRangeExchangePolicy::Fitted)
    host_bytes = runtime::size_add(full_df_host(bytes), exact_host());
  if (policy == KsRangeExchangePolicy::Fitted ||
      (policy == KsRangeExchangePolicy::Automatic && bytes != 1)) {
    const auto first = ks_fitted_radial_budget(bytes, true, false);
    const auto second = ks_fitted_radial_budget(bytes, true, true);
    host_bytes = std::max(host_bytes, runtime::size_add(full_df_host(first), full_df_host(second)));
  }
  if (forces) host_bytes = runtime::size_add(host_bytes, bare_one_electron);
  return host_bytes;
#else
  (void)orbital;
  (void)auxiliary;
  (void)options;
  (void)plan;
  (void)ecp_host_bytes;
  (void)forces;
  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "radial CUDA host capacity requires a CUDA-enabled library");
#endif
}

bool ks_batch_audit_eligible(const PreparedBatch& batch, std::size_t index) noexcept {
  const auto* ks = dynamic_cast<const KsPreparedBatch*>(&batch);
  return ks && ks->audit_eligible(index);
}

Result adapt_dft_result(scf::ScfResult native, generativeqc_backend backend) {
  return adapt_result(std::move(native), backend);
}

std::size_t cuda_ks_direct_energy_fock_host_capacity(const core::System& system,
                                                     const scf::ScfOptions& options,
                                                     const NativeKsExecutionPlan& plan,
                                                     std::size_t ecp_host_bytes) {
  constexpr auto backend = GENERATIVEQC_BACKEND_CUDA;
  const auto orbital = scf::df_source_capacity::shape(system);
  const auto device = ks_provider_bytes(
      system, backend, ks_direct_derivative_order(*options.resolved_fock_build, backend, plan));
  const auto one_electron = scf::cuda_ks_one_electron_capacity(orbital.cartesian_aos, orbital.atoms,
                                                               orbital.shells, orbital.primitives);
  return scf::cuda_ks_direct_fock_host_capacity(orbital, device, one_electron, ecp_host_bytes);
}

bool dft_cuda_stationary_model_available(const generativeqc_method_descriptor& descriptor) {
  NativeKsExecutionPlan execution_plan;
  auto options = dft_options(descriptor, GENERATIVEQC_BACKEND_CUDA, execution_plan);
  const auto grid = ks_grid_options(descriptor, options, execution_plan);
  // A model-level upper bound for clients without a molecule yet. Zero sizes
  // deliberately cannot borrow shape-specific precision/d-shell qualification.
  // Prepared properties and the resource query still validate the real shape.
  return native_cuda_stationary_binding(execution_plan, options, grid, true, 1, 0, 0) != nullptr;
}

generativeqc_status dft_cuda_stationary_capacity(
    const generativeqc_method_descriptor& descriptor, std::span<const std::uint64_t> shape,
    dft::CudaStationaryCapacity& capacity, std::string& detail,
    std::span<const std::uint32_t> elements,
    std::optional<core::BasisRepresentation> representation) {
  if (shape.size() != 7 || !shape[0] || !shape[1] || !shape[2] ||
      std::any_of(shape.begin(), shape.end(),
                  [](auto value) { return value > std::numeric_limits<std::size_t>::max(); }) ||
      (!elements.empty() && (elements.size() != shape[0] ||
                             std::any_of(elements.begin(), elements.end(),
                                         [](auto number) { return !number || number > 118; }))))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    NativeKsExecutionPlan execution_plan;
    auto options = dft_options(descriptor, GENERATIVEQC_BACKEND_CUDA, execution_plan);
    const auto grid = ks_grid_options(descriptor, options, execution_plan);
    // The arena sizes depend on public AO extents, but the choice of binding
    // can also depend on representation. Preparation checks the System again.
    const auto* binding = native_cuda_stationary_binding(execution_plan, options, grid,
                                                         shape[5] == 0 && shape[6] == 0, shape[4],
                                                         shape[1], shape[0], false, representation);
    if (!binding) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto point_count = [&](const dft::GridSpec& spec) {
      if (spec.version != 4) return runtime::size_mul(shape[0], dft::grid_points_per_atom(spec));
      std::size_t points = 0;
      for (const auto number : elements)
        points = runtime::size_add(points, dft::grid_atom_point_count(spec, number));
      return points;
    };
    if ((grid.version != 4 || !elements.empty()) && point_count(grid) != shape[3])
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::size_t nonlocal_points = 0;
    if (execution_plan.nonlocal_correlation) {
      nonlocal_points = shape[3];
      if (options.nonlocal_grid_spec && *options.nonlocal_grid_spec != grid) {
        if (options.nonlocal_grid_spec->version == 4 && elements.empty()) {
          detail = "distinct atom-dependent nonlocal grid requires element metadata";
          return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
        }
        nonlocal_points = point_count(*options.nonlocal_grid_spec);
      }
    }
    const auto candidate = dft::cuda_stationary_capacity(
        *binding, shape[0], shape[1], shape[2], shape[3], options.stationary_tile_points(),
        dft::application_gradient_qualification(
            *binding, options.application_precision_budget, shape[1], shape[0], shape[4],
            {options.energy_tolerance, options.density_tolerance, options.screening_tolerance}) !=
            0,
        nonlocal_points);
    capacity = candidate;
    detail.clear();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const MethodError& error) {
    detail = error.what();
    return error.status();
  } catch (const std::bad_alloc&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

namespace {
std::unique_ptr<KsPreparedBatch> prepare_ks_batch(
    const Capabilities& capabilities, core::ContextState& context,
    std::vector<core::System> systems, const generativeqc_method_descriptor& descriptor,
    generativeqc_batch_flags flags, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion = nullptr, std::uint64_t dispersion_bytes = 0,
    std::uint64_t cpu_packed_eri_bytes = 0, const scf::RksColdFockDamping* cold_damping = nullptr,
    std::uint64_t cpu_shell_eri_cache_bytes = 0,
    std::shared_ptr<const dft::SemilocalPointProgram> user_point = {},
    const named_ks::Pt2Correlation* pt2 = nullptr) {
  constexpr generativeqc_batch_flags supported_flags =
      GENERATIVEQC_BATCH_ENABLE_WARM_STARTS | GENERATIVEQC_BATCH_DISABLE_KS_EXPORT;
  if ((flags & ~supported_flags) != 0)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "KS batches support warm starts but not HF-specific profiling flags");
#if !GENERATIVEQC_HAS_CUDA
  if (context.requested_backend == GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "DFT CUDA backend is not built");
#endif
  NativeKsExecutionPlan execution_plan;
  auto options =
      dft_options(descriptor, context.requested_backend, execution_plan, std::move(user_point));
  if (execution_plan.cosx_v1 && (systems.size() != 1 || dispersion || cpu_packed_eri_bytes ||
                                 runtime::active_device_resource_ledger))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "COSX-v1 requires one uncorrected system without a shared device ledger");
#if GENERATIVEQC_HAS_CUDA
  if (execution_plan.user_point && context.requested_backend == GENERATIVEQC_BACKEND_CUDA) {
    // The shared staged worker contains only integral weights and geometry.
    // Bind our point before construction; never update the static registry.
    for (const auto* candidate : dft::cuda_stationary_bindings()) {
      if (!candidate->bind_point || !candidate->point_program ||
          candidate->point_program->ingredient_mask != execution_plan.user_point->ingredient_mask ||
          candidate->spin_blocks != execution_plan.spin_channels ||
          candidate->model.full_range_exchange != 0 || candidate->model.range_omega != 0 ||
          candidate->model.nonlocal_coefficient != 0 || candidate->model.partition_iterations != 3)
        continue;
      auto binding = std::make_shared<dft::CudaStationaryBinding>(*candidate);
      binding->profile = "user-expression";
      binding->source_identity = binding->consumer_identity;
      binding->model.functional = ks_xc_functional_code(execution_plan);
      binding->model.domain_version = ks_scf_domain_version(execution_plan);
      binding->point_program = execution_plan.user_point->cuda_program;
      binding->method_identity = execution_plan.user_point->expression_identity;
      binding->plan_identity = execution_plan.user_point->cuda_program->source_identity;
      execution_plan.user_stationary = std::move(binding);
      break;
    }
  }
#endif
  if (cold_damping) {
    if (systems.size() != 1 || context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        ks_is_unrestricted(execution_plan) || !execution_plan.compiler_resolved ||
        execution_plan.semilocal_family != dft::SemilocalFamily::B3lyp ||
        execution_plan.range_exchange || execution_plan.nonlocal_correlation ||
        execution_plan.full_range_exchange != 0.2 || execution_plan.automatic_program ||
        execution_plan.generated_split_hybrid || !dispersion || dispersion->kind != 1 ||
        dispersion->s9 != 0 || dispersion->cn_cutoff != 0 || dispersion->pair_cutoff != 0 ||
        options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 || options.preliminary_guess ||
        options.incremental_direct_jk || options.incremental_direct_jk_auto)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "cold Fock damping requires direct FP64 CPU B3LYP-D3(BJ) RKS");
    // Refuse before allocating the prepared basis, integrals or grid.
    (void)cold_damping->proposal_bytes(molecule::ao_count(systems.front()), options.max_iterations);
  }
  const bool disable_export = (flags & GENERATIVEQC_BATCH_DISABLE_KS_EXPORT) != 0;
  if (disable_export && context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "disabling KS export requires a CPU KS owner");
  execution_plan.allow_public_ks_export = !disable_export;
  options.certify_ks_export = !disable_export;
  if (pt2 && pt2->active()) {
    if (std::any_of(systems.begin(), systems.end(),
                    [](const core::System& s) { return s.external_electrostatics.active(); }))
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "native double-hybrid PT2 correlation does not yet support external electrostatics");
    if (context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "native double-hybrid PT2 correlation currently requires CPU");
    if (options.precision_mode != GENERATIVEQC_PRECISION_FP64)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "native double-hybrid PT2 correlation requires strict FP64");
    if (pt2->frozen_core || !std::isfinite(pt2->opposite_spin) || !std::isfinite(pt2->same_spin) ||
        pt2->opposite_spin < 0.0 || pt2->same_spin < 0.0)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "invalid native double-hybrid PT2 correlation specification");
    // Post-SCF PT2 correlation reads canonical KS orbitals internally while
    // `allow_public_ks_export` preserves the caller's snapshot export opt-out.
    options.retain_ks_state = true;
    options.certify_ks_export = true;
    constexpr std::size_t kDefaultPt2MemoryBudgetBytes = 256ULL << 20;
    execution_plan.pt2_budget_bytes =
        descriptor.correlation_memory_budget_bytes
            ? static_cast<std::size_t>(descriptor.correlation_memory_budget_bytes)
            : kDefaultPt2MemoryBudgetBytes;
    execution_plan.pt2_correlation = *pt2;
  }
  if (dispersion) {
    if (!dispersion_bytes || execution_plan.d4_correction || dispersion->kind < 1 ||
        dispersion->kind > 4)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "invalid or duplicate KS dispersion owner");
    // Additive D3/D4/gCP corrections always evaluate in strict FP64; CUDA
    // precision="auto" applies only to the electronic SCF preconvergence path.
    const bool cuda_auto_dispersion = context.requested_backend == GENERATIVEQC_BACKEND_CUDA &&
                                      options.precision_mode == GENERATIVEQC_PRECISION_AUTO;
    if (options.precision_mode != GENERATIVEQC_PRECISION_FP64 && !cuda_auto_dispersion)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "named dispersion requires strict FP64");
    execution_plan.dispersion = *dispersion;
    if (dispersion->kind == 4) {
      namespace chg = generativeqc::generated::dispersion::chg;
      if (context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
          context.requested_backend != GENERATIVEQC_BACKEND_CUDA)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "CHG dispersion requires the CPU or CUDA KS backend");
#if !GENERATIVEQC_HAS_CUDA
      if (context.requested_backend == GENERATIVEQC_BACKEND_CUDA)
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "CUDA CHG dispersion requires a CUDA-enabled library");
#endif
      for (const auto& system : systems) {
        const std::size_t per_system_cap = dispersion_bytes / systems.size();
        if (!std::ranges::all_of(
                system.atoms, [](const auto& atom) { return chg::supports(atom.atomic_number); }))
          throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "CHG dispersion has element parameters only for H through Xe");
        const std::size_t host_bytes_per_atom =
            (context.requested_backend == GENERATIVEQC_BACKEND_CUDA ? 6 : 3) * sizeof(double);
        if (system.atoms.size() > per_system_cap / host_bytes_per_atom)
          throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                            "CHG gradient exceeds its equal-share correction budget");
#if GENERATIVEQC_HAS_CUDA
        if (context.requested_backend == GENERATIVEQC_BACKEND_CUDA && !system.atoms.empty()) {
          const std::size_t host_bytes = system.atoms.size() * host_bytes_per_atom;
          const std::size_t device_bytes =
              dft::dispersion::ChgCudaPlan::numeric_bytes(system.atoms.size());
          if (device_bytes > per_system_cap - host_bytes)
            throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              "CUDA CHG dispersion exceeds its equal-share correction budget");
        }
#endif
      }
    } else {
      using namespace dft::dispersion;
      const auto backend = context.requested_backend;
      std::vector<std::uint32_t> atom_counts;
      atom_counts.reserve(systems.size());
      for (const auto& system : systems) {
        const auto count = system.atoms.size();
        if (dispersion->kind == 3 ? !d4_runtime_atom_count_indexable(backend, count)
                                  : count > kD3ReplayAtomLimit)
          throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "dispersion topology exceeds the provider's atom indexing range");
        atom_counts.push_back(static_cast<std::uint32_t>(count));
      }
      const auto correction_cap =
          dispersion->kind != 3 ? ks_d3_resource_usage(backend, atom_counts).maximum_bytes
          : dispersion->composite_profile == 1
              ? ks_r2scan3c_resource_usage(backend, atom_counts).minimum_maximum_bytes
              : ks_d4_resource_usage(backend, atom_counts).maximum_bytes;
      if (dispersion_bytes < correction_cap)
        throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                          "KS dispersion fleet exceeds its equal-share correction budget");
    }
    // KS retains a correction owner per system. Equal shares conservatively
    // bound their aggregate storage, including replicated immutable tables.
    execution_plan.dispersion_maximum_bytes = dispersion_bytes / systems.size();
    if (!execution_plan.dispersion_maximum_bytes)
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY, "dispersion fleet exceeds its budget");
  }
  // Scalar semilocal ECP lives exclusively in the one-electron Hamiltonian
  // (H and H'), independently of the semilocal XC point evaluator. Any
  // strict-FP64 full-range CUDA DF functional (curated, split-hybrid, or
  // automatic Libxc, excluding user expressions and range/VV10 catalog recipes)
  // shares the same fitted J/K and ECP one-electron owners when supplied with
  // an ECP-free auxiliary basis.
  const bool cuda_canonical_df_ecp =
      context.requested_backend == GENERATIVEQC_BACKEND_CUDA &&
      options.precision_mode == GENERATIVEQC_PRECISION_FP64 && !execution_plan.range_exchange &&
      !execution_plan.nonlocal_correlation && !execution_plan.user_point &&
      !dft::generated::host_range_point(execution_plan.functional) &&
      (dft::cuda_hessian_canonical_semilocal(
           execution_plan.semilocal_family, execution_plan.full_range_exchange,
           options.semilocal_exchange_scale, options.semilocal_correlation_scale) ||
       execution_plan.semilocal_family == dft::SemilocalFamily::R2scan ||
       execution_plan.generated_split_hybrid || execution_plan.automatic_program);
  const auto grid = ks_grid_options(descriptor, options, execution_plan);
  const auto auxiliary = ks_auxiliary_template(descriptor, auxiliary_basis);
  if (!systems.empty()) validate_ks_auxiliary_geometry(systems.front(), auxiliary);
  const auto has_ecp = [](const core::System& system) {
    return !system.ecp_terms.empty() ||
           std::any_of(system.atoms.begin(), system.atoms.end(),
                       [](const auto& atom) { return atom.ecp_core != 0; });
  };
  const bool wb97x_df = context.requested_backend == GENERATIVEQC_BACKEND_CUDA &&
                        options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
                        ks_is_wb97x_rks(execution_plan);
  if (wb97x_df) {
    if (grid.partition_iterations != 3)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "CUDA WB97X RKS fitting requires Becke partition order 3");
    const auto spherical = [&](const core::System& system, unsigned maximum_angular) {
      return system.basis_representation == core::kSphericalBasis && !has_ecp(system) &&
             std::ranges::all_of(system.shells, [=](const auto& shell) {
               return shell.angular_momentum <= maximum_angular;
             });
    };
    if (!auxiliary || !spherical(*auxiliary, 4) ||
        !std::ranges::all_of(systems, [&](const auto& system) { return spherical(system, 2); }))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "CUDA WB97X RKS fitting requires all-electron spherical orbital shells "
                        "through d and an explicit spherical auxiliary through g");
  }
  if (execution_plan.user_point && std::any_of(systems.begin(), systems.end(), has_ecp))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "user XC requires an all-electron system");
  if (execution_plan.user_point &&
      options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
      (!auxiliary || has_ecp(*auxiliary)))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "user XC DF-J requires an explicit all-electron auxiliary basis");
  if (execution_plan.cosx_v1) {
    const auto supported_basis = [&](const core::System& system, std::size_t maximum_aos) {
      return !has_ecp(system) && system.atoms.size() <= 16 &&
             molecule::ao_count(system) <= maximum_aos &&
             std::ranges::all_of(system.shells,
                                 [](const auto& shell) { return shell.angular_momentum <= 1; });
    };
    if (!auxiliary || !supported_basis(systems.front(), 64) || !supported_basis(*auxiliary, 128) ||
        !((grid.version == 1 && grid.radial_points <= 32 && grid.angular_polar <= 16 &&
           grid.angular_azimuth <= 32) ||
          (grid.version == 4 && grid.radial_points <= 3)) ||
        grid.partition_iterations != 3)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "COSX-v1 requires all-electron s/p bases within AO and XC grid limits");
  }
  const bool cuda_range_pbe_df_ecp =
      context.requested_backend == GENERATIVEQC_BACKEND_CUDA &&
      options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
      options.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
      options.application_precision_budget == std::array<double, 3>{} &&
      options.xc_execution_schedule == scf::ScfOptions::XcExecutionSchedule::DeviceFused &&
      grid.partition_iterations == 3 && execution_plan.dispersion.composite_profile == 0 &&
      ks_is_range_pbe(execution_plan, options) && execution_plan.short_range_exchange <= 1 &&
      execution_plan.long_range_exchange <= 1;
  const bool revised_nonlocal = execution_plan.semilocal_family == dft::SemilocalFamily::R2scan &&
                                execution_plan.nonlocal_correlation;
  // The fit supplies electron repulsion only. The existing CPU one-electron
  // owner retains the scalar ECP in H and H'; it does not fit the residual.
  const auto supports_fitted_angular = [](const core::System& system) {
    return std::ranges::all_of(system.shells,
                               [](const auto& shell) { return shell.angular_momentum <= 3; });
  };
  const bool cpu_qualified_df_ecp =
      context.requested_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
      (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE ||
       (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO &&
        options.resolved_fock_build &&
        options.resolved_fock_build->backend == scf::FockBackend::Cpu &&
        options.resolved_fock_build->precision == scf::FockPrecision::Float64 &&
        options.resolved_fock_build->spec.coulomb.present &&
        options.resolved_fock_build->spec.coulomb.coefficient == 1.0 &&
        options.resolved_fock_build->spec.coulomb.approximation ==
            scf::FockApproximation::DensityFitted &&
        options.resolved_fock_build->spec.coulomb.op == scf::FockOperator::FullRange &&
        options.resolved_fock_build->spec.coulomb.omega == 0.0 &&
        (!options.resolved_fock_build->spec.exchange.present ||
         (options.resolved_fock_build->spec.exchange.approximation ==
              scf::FockApproximation::DensityFitted &&
          options.resolved_fock_build->spec.exchange.op == scf::FockOperator::FullRange &&
          options.resolved_fock_build->spec.exchange.omega == 0.0)))) &&
      options.precision_mode == GENERATIVEQC_PRECISION_FP64 && auxiliary && !has_ecp(*auxiliary) &&
      supports_fitted_angular(*auxiliary) &&
      (!options.preliminary_guess || options.preliminary_guess->automatic_cpu) &&
      !cpu_packed_eri_bytes && !scf::cpu_materialized_df_derivatives_requested() &&
      !execution_plan.range_exchange && !execution_plan.nonlocal_correlation &&
      execution_plan.dispersion.composite_profile == 0 && !execution_plan.user_point &&
      !dft::generated::host_range_point(execution_plan.functional) &&
      !execution_plan.generated_split_hybrid;
  bool require_streamed_cpu_df = false;
  for (const auto& system : systems) {
    validate_ks_spin_state(execution_plan, system, context.requested_backend);
    if (execution_plan.semilocal_family == dft::SemilocalFamily::GqcRxn3c) {
      for (const auto& atom : system.atoms) {
        if (!dft::dispersion::gqc_rxn3c_supports_element(atom.atomic_number)) {
          throw MethodError(
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
              "GQC-Rxn-3c supports only the 72 Karlsruhe def2 elements H-La (Z = 1..57) and "
              "Hf-Rn (Z = 72..86); 4f lanthanides Ce-Lu (Z = 58..71) are not supported");
        }
      }
    }
    if (!has_ecp(system)) continue;
    // The ECP participates only in the orbital Hamiltonian, not in either fit.
    if (cuda_range_pbe_df_ecp && (!auxiliary || has_ecp(*auxiliary)))
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "CUDA range-PBE ECP density fitting requires an explicit ECP-free auxiliary basis");
    bool split_hybrid_df_ecp = false;
#if GENERATIVEQC_HAS_CUDA
    // Unlike ordinary DF energy, this paired model requires an explicit
    // Coulomb-only fit basis and the linked variational J/K composition.
    if (execution_plan.generated_split_hybrid && !execution_plan.range_exchange &&
        !execution_plan.nonlocal_correlation && execution_plan.dispersion.composite_profile == 0 &&
        auxiliary && options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
        options.resolved_fock_build && auxiliary->ecp_terms.empty() &&
        dft::cuda_split_hybrid_ecp_angular_domain(system, 3) &&
        dft::cuda_split_hybrid_ecp_angular_domain(*auxiliary, 4)) {
      std::size_t maximum_angular = 0;
      for (const auto& shell : system.shells)
        maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
      split_hybrid_df_ecp = dft::use_cuda_split_hybrid_variational(
          ks_xc_functional_code(execution_plan), options, *options.resolved_fock_build,
          execution_plan.spin_channels, grid, maximum_angular);
    }
#endif
    if (revised_nonlocal) {
      std::size_t maximum_angular = 0;
      for (const auto& shell : system.shells)
        maximum_angular = std::max(maximum_angular, std::size_t{shell.angular_momentum});
      // Admit the paired ECP/rVV10 model only when SCF will use the very
      // same variational r2SCAN point as the native Hessian response.
      if (context.requested_backend != GENERATIVEQC_BACKEND_CUDA || execution_plan.range_exchange ||
          !dft::r2scan_rvv10_model_matches(
              execution_plan.semilocal_family, execution_plan.nonlocal_parameters,
              options.semilocal_exchange_scale, options.semilocal_correlation_scale,
              execution_plan.full_range_exchange != 0) ||
          !dft::use_cuda_r2scan_variational(options, grid, maximum_angular) ||
          (options.nonlocal_grid_spec && options.nonlocal_grid_spec->partition_iterations != 3))
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "r2SCAN+rVV10 ECP requires the linked CUDA variational domain");
    }
    // An explicit auxiliary basis must never carry ECP terms on any DF path.
    if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && auxiliary &&
        has_ecp(*auxiliary))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "DFT ECP density fitting requires an ECP-free auxiliary basis");
    // Require an explicit ECP-free auxiliary for non-canonical CUDA DF ECP
    // models (automatic Libxc, incumbent split hybrids, incumbent r2SCAN).
    const bool cuda_df_ecp_aux_ok =
        (!execution_plan.automatic_program && !execution_plan.generated_split_hybrid &&
         execution_plan.semilocal_family != dft::SemilocalFamily::R2scan)
            ? true
            : (auxiliary && !has_ecp(*auxiliary));
    const bool revised_nonlocal_df_ecp = revised_nonlocal && auxiliary && !has_ecp(*auxiliary);
    const bool range_df_ecp =
        dft::semilocal_family_metadata(execution_plan.semilocal_family).range_omega > 0.0;
    if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && !range_df_ecp &&
        !(cuda_canonical_df_ecp && cuda_df_ecp_aux_ok) && !cuda_range_pbe_df_ecp &&
        !revised_nonlocal_df_ecp && !split_hybrid_df_ecp &&
        !(cpu_qualified_df_ecp && supports_fitted_angular(system)))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "DFT ECP density fitting is not qualified");
    // Check the incremental ECP builder before constructing any prepared Fock
    // providers. This is the ECP setup bound, not an aggregate host lease.
    const bool cpu_range_df_ecp =
        range_df_ecp && context.requested_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
        (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE ||
         (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_AUTO &&
          options.resolved_fock_build &&
          options.resolved_fock_build->spec.coulomb.approximation ==
              scf::FockApproximation::DensityFitted));
    if ((cpu_qualified_df_ecp || cpu_range_df_ecp) &&
        integrals::ecp_workspace_capacity(system) > dft::cpu_stationary_force_source_bytes)
      throw MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                        "CPU DF KS ECP preparation exceeds its source budget");
    require_streamed_cpu_df |= cpu_qualified_df_ecp;
  }
  std::optional<scf::CpuShellEriPreparation> shell_eri;
  if (cpu_shell_eri_cache_bytes) {
    if (context.requested_backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 ||
        options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE ||
        execution_plan.range_exchange || cpu_packed_eri_bytes || systems.empty() ||
        cpu_shell_eri_cache_bytes > std::numeric_limits<std::size_t>::max())
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "shell ERI cache requires full-range exact FP64 CPU KS");
    // Plans coexist. Divide the aggregate cap once; replay replaces its own
    // plan, so it cannot acquire a second share of the cache.
    shell_eri = scf::CpuShellEriPreparation{static_cast<std::size_t>(cpu_shell_eri_cache_bytes) /
                                            systems.size()};
  }
  return std::make_unique<KsPreparedBatch>(
      capabilities, std::move(systems), execution_plan, std::move(options), std::move(grid),
      context.requested_backend, context.device_id,
      (flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0, auxiliary, cpu_packed_eri_bytes,
      cold_damping, require_streamed_cpu_df, shell_eri);
}

/** Single-system ABI/SDK view of the same native scheduler used by Python.
 * Keep repeated-call warm starts, token identity and diagnostics in the batch;
 * this adapter owns no scientific buffers and performs no SCF/force work. */
class KsPreparedCalculation final : public PreparedCalculation, public KsSingleOwnerPort {
 public:
  KsPreparedCalculation(Capabilities capabilities, std::size_t atoms, generativeqc_backend backend,
                        int device, std::unique_ptr<KsPreparedBatch> owner)
      : PreparedCalculation(backend, device),
        capabilities_(capabilities),
        atoms_(atoms),
        owner_(std::move(owner)) {}

  std::size_t atom_count() const noexcept override { return atoms_; }
  const Capabilities& capabilities() const noexcept override { return capabilities_; }
  generativeqc_property_flags supported_properties() const noexcept override {
    return *owner_->supported_properties(0);
  }
  runtime::ExecutionResourceSnapshot execution_resources() const noexcept override {
    return owner_->execution_resources(0);
  }
  void invalidate_result() override { owner_->invalidate_result(); }
  std::optional<KsTransportDiagnostic> ks_transport_diagnostic() const override {
    return owner_->ks_transport_diagnostic(0);
  }
  generativeqc_status final_state_token(dft::CudaKsFinalStateToken& token,
                                        std::string& detail) const override {
    return owner_->single_owner().final_state_token(token, detail);
  }
  generativeqc_status read_final_state(const dft::CudaKsFinalStateToken& expected,
                                       bool compute_weighted_density,
                                       dft::VerifiedKsFinalState& state,
                                       std::string& detail) override {
    return owner_->single_owner().read_final_state(expected, compute_weighted_density, state,
                                                   detail);
  }
  generativeqc_status prepared_integral_gradient(
      const dft::CudaKsFinalStateToken& expected,
      const std::vector<scf::reference::Matrix>& density,
      const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
      std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail) override {
    return owner_->single_owner().prepared_integral_gradient(expected, density, weighted_density,
                                                             output, maximum_bytes, work, detail);
  }

 protected:
  Result execute_impl(bool compute_forces) override {
    return owner_->execute_single(compute_forces);
  }
  void reset_execution_impl() override { owner_->reset_execution(); }

 private:
  Capabilities capabilities_;
  std::size_t atoms_;
  std::unique_ptr<KsPreparedBatch> owner_;
};
// Classify native periodic DFT/band error strings into their semantic C API status
// so budget, admission, and convergence errors are not collapsed to INTERNAL_ERROR.
generativeqc_status classify_periodic_dft_error_status(const std::string& detail) noexcept {
  if (detail.find("memory budget") != std::string::npos ||
      detail.find("maximum_bytes") != std::string::npos ||
      detail.find("overflows size_t") != std::string::npos ||
      detail.find("byte count overflowed") != std::string::npos) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  if (detail.find("not implemented") != std::string::npos ||
      detail.find("not yet admitted") != std::string::npos ||
      detail.find("not supported") != std::string::npos ||
      detail.find("currently supports") != std::string::npos ||
      detail.find("currently requires") != std::string::npos ||
      detail.find("has no qualified") != std::string::npos ||
      detail.find("has no compiled") != std::string::npos ||
      detail.find("only supported") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (detail.find("must be finite") != std::string::npos ||
      detail.find("strictly positive") != std::string::npos ||
      detail.find("invalid") != std::string::npos ||
      detail.find("incompatible") != std::string::npos ||
      detail.find("requires at least") != std::string::npos ||
      detail.find("fewer linearly independent") != std::string::npos) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (detail.find("did not converge") != std::string::npos ||
      detail.find("failed to converge") != std::string::npos) {
    return GENERATIVEQC_STATUS_NOT_CONVERGED;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

class PeriodicPbePreparedCalculation final : public PreparedCalculation {
 public:
  PeriodicPbePreparedCalculation(const Capabilities& capabilities, core::ContextState& context,
                                 core::System system,
                                 const generativeqc_method_descriptor& descriptor,
                                 const core::System* auxiliary_basis,
                                 const named_ks::Dispersion* dispersion = nullptr,
                                 std::uint64_t dispersion_maximum_bytes = 0)
      : PreparedCalculation(context.requested_backend, context.device_id),
        capabilities_(capabilities),
        system_(std::move(system)),
        backend_(context.requested_backend),
        dispersion_maximum_bytes_(dispersion_maximum_bytes),
        device_id_(context.device_id),
        max_iterations_(descriptor.max_iterations == 0u ? 100u : descriptor.max_iterations),
        diis_history_(descriptor.diis_history == 0u ? 8u : descriptor.diis_history),
        energy_tolerance_(descriptor.energy_tolerance > 0.0 ? descriptor.energy_tolerance : 1.0e-9),
        density_tolerance_(descriptor.density_tolerance > 0.0 ? descriptor.density_tolerance
                                                              : 1.0e-6),
        screening_tolerance_(descriptor.screening_tolerance > 0.0 ? descriptor.screening_tolerance
                                                                  : 1.0e-13),
        df_memory_budget_bytes_(descriptor.density_fitting_memory_budget_bytes),
        df_metric_threshold_(descriptor.density_fitting_relative_threshold > 0.0
                                 ? descriptor.density_fitting_relative_threshold
                                 : 1.0e-9) {
    if (!std::isfinite(descriptor.energy_tolerance) ||
        !std::isfinite(descriptor.density_tolerance) ||
        !std::isfinite(descriptor.screening_tolerance) ||
        !std::isfinite(descriptor.density_fitting_relative_threshold) ||
        descriptor.density_fitting_relative_threshold < 0.0) {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "DFT tolerances and density-fitting threshold must be finite and valid");
    }
    bool default_lda = false;
    bool default_pbe_d4 = false;
    if (descriptor.method == GENERATIVEQC_METHOD_PBE_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = false;
    } else if (descriptor.method == GENERATIVEQC_METHOD_PBE_D4_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = false;
      default_pbe_d4 = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_R2SCAN_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::R2scan;
      unrestricted_ = false;
    } else if (descriptor.method == GENERATIVEQC_METHOD_PBE_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Pbe;
      unrestricted_ = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_R2SCAN_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::R2scan;
      unrestricted_ = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_LDA_RKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      unrestricted_ = false;
      default_lda = true;
    } else if (descriptor.method == GENERATIVEQC_METHOD_LDA_UKS) {
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      unrestricted_ = true;
      default_lda = true;
    } else {
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "periodic Gaussian DFT requires a supported RKS/UKS semilocal or hybrid carrier");
    }
    if (dispersion != nullptr && dispersion->kind != 0u) {
      if (dispersion->kind != 1u && dispersion->kind != 2u && dispersion->kind != 3u) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic DFT dispersion currently admits only D3(BJ), D3(0), and D4");
      }
      if (dispersion->composite_profile != 0u) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic DFT does not yet admit composite gCP/3c dispersion profiles");
      }
      dispersion_ = *dispersion;
    } else if (default_pbe_d4) {
      const auto source = ::generativeqc::generated::method_parameters::pbeD4();
      named_ks::Dispersion pbe_d4{};
      pbe_d4.kind = 3u;
      pbe_d4.s6 = source.s6;
      pbe_d4.s8 = source.s8;
      pbe_d4.s9 = source.s9;
      pbe_d4.a1 = source.a1;
      pbe_d4.a2 = source.a2;
      pbe_d4.cn_cutoff = source.cn_cutoff;
      pbe_d4.pair_cutoff = source.pair_cutoff;
      pbe_d4.atm_cutoff = source.atm_cutoff;
      pbe_d4.ga = source.ga;
      pbe_d4.gc = source.gc;
      pbe_d4.charge_cn_cutoff = 25.0;
      pbe_d4.composite_profile = 0u;
      dispersion_ = pbe_d4;
    }
    if (descriptor.ks_options == nullptr && default_lda) {
      const generativeqc_ks_semilocal_component lda_comps[2]{{"LDA_X", 1.0}, {"LDA_C_PW", 1.0}};
      generativeqc_ks_options lda_ks{};
      lda_ks.semilocal_components = lda_comps;
      lda_ks.semilocal_component_count = 2u;
      const auto auto_entry = dft::generated::automatic_libxc_composition(lda_ks);
      if (!auto_entry) {
        throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                          "periodic LDA requires a compiled LDA_X + LDA_C_PW point program");
      }
      xc_functional_ = dft::PeriodicXcFunctional::Program;
      semilocal_program_ = auto_entry.program;
      cuda_functional_code_ = auto_entry.functional_code;
      exact_exchange_fraction_ = 0.0;
    }
    if (descriptor.ks_options != nullptr) {
      const auto& ks = *descriptor.ks_options;
      if (ks.struct_size < sizeof(generativeqc_ks_options) ||
          ks.abi_version != GENERATIVEQC_ABI_VERSION) {
        throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH, "KS execution-plan ABI mismatch");
      }
      const std::uint32_t expected_spin_channels = unrestricted_ ? 2u : 1u;
      if (ks.spin_channels != 0u && ks.spin_channels != expected_spin_channels) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "KS spin_channels does not match the periodic RKS/UKS method carrier");
      }
      if (ks.has_nonlocal_correlation != 0u || !std::isfinite(ks.semilocal_range_omega) ||
          ks.semilocal_range_omega < 0.0 || ks.semilocal_component_count == 0u ||
          ks.semilocal_components == nullptr) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic Gaussian DFT requires semilocal components without nonlocal VV10");
      }
      auto matches_comp = [&](std::string_view id, double coeff) -> bool {
        for (std::uint32_t i = 0; i < ks.semilocal_component_count; ++i) {
          const auto& c = ks.semilocal_components[i];
          if (c.component_id != nullptr && std::string_view(c.component_id) == id &&
              std::isfinite(c.coefficient) && std::abs(c.coefficient - coeff) <= 1.0e-12) {
            return true;
          }
        }
        return false;
      };
      bool matched_curated = false;
      if (ks.semilocal_component_count == 2u && ks.exchange_term_count == 0u &&
          ks.semilocal_range_omega == 0.0) {
        if (matches_comp("GGA_X_PBE", 1.0) && matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Pbe;
          exact_exchange_fraction_ = 0.0;
          matched_curated = true;
        } else if (matches_comp("MGGA_X_R2SCAN", 1.0) && matches_comp("MGGA_C_R2SCAN", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::R2scan;
          exact_exchange_fraction_ = 0.0;
          matched_curated = true;
        }
      } else if (ks.semilocal_component_count == 2u && ks.exchange_term_count == 1u &&
                 ks.exchange_terms != nullptr) {
        const auto& ex = ks.exchange_terms[0];
        const double expected_fock_coeff =
            unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
        if (ex.operator_kind == GENERATIVEQC_KS_EXCHANGE_FULL_RANGE &&
            ks.semilocal_range_omega == 0.0 && std::isfinite(ex.coefficient) &&
            std::abs(ex.coefficient - 0.25) <= 1.0e-12 && std::isfinite(ex.fock_coefficient) &&
            std::abs(ex.fock_coefficient - expected_fock_coeff) <= 1.0e-12 &&
            std::isfinite(ex.omega) && ex.omega == 0.0 && matches_comp("GGA_X_PBE", 0.75) &&
            matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Pbe0;
          exact_exchange_fraction_ = 0.25;
          matched_curated = true;
        }
      } else if (ks.semilocal_component_count == 3u && ks.exchange_term_count == 1u &&
                 ks.exchange_terms != nullptr) {
        const auto& ex = ks.exchange_terms[0];
        const double expected_fock_coeff =
            unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
        if (ex.operator_kind == GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE &&
            std::isfinite(ex.coefficient) && std::abs(ex.coefficient - 0.25) <= 1.0e-12 &&
            std::isfinite(ex.fock_coefficient) &&
            std::abs(ex.fock_coefficient - expected_fock_coeff) <= 1.0e-12 &&
            std::isfinite(ex.omega) && ex.omega > 0.0 &&
            std::abs(ks.semilocal_range_omega - ex.omega) <= 1.0e-12 &&
            matches_comp("GGA_X_WPBEH_0", 1.0) && matches_comp("GGA_X_WPBEH", -0.25) &&
            matches_comp("GGA_C_PBE", 1.0)) {
          xc_functional_ = dft::PeriodicXcFunctional::Hse06;
          exchange_sr_omega_ = ex.omega;
          exact_exchange_fraction_ = 0.25;
          matched_curated = true;
        }
      }
      if (!matched_curated) {
        if (ks.semilocal_range_omega != 0.0 || ks.exchange_term_count > 1u) {
          throw MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "periodic Gaussian DFT currently admits curated PBE/r2SCAN/PBE0/HSE06 and "
              "compiler-imported semilocal/global-hybrid functionals");
        }
        double exx_frac = 0.0;
        if (ks.exchange_term_count == 1u) {
          if (ks.exchange_terms == nullptr) {
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                              "periodic hybrid KS options require non-null exchange_terms");
          }
          const auto& ex = ks.exchange_terms[0];
          const double expected_fock_coeff =
              unrestricted_ ? -ex.coefficient : (-0.5 * ex.coefficient);
          if (ex.operator_kind != GENERATIVEQC_KS_EXCHANGE_FULL_RANGE ||
              !std::isfinite(ex.coefficient) || !(ex.coefficient > 0.0) || ex.coefficient > 1.0 ||
              !std::isfinite(ex.fock_coefficient) ||
              std::abs(ex.fock_coefficient - expected_fock_coeff) > 1.0e-12 ||
              !std::isfinite(ex.omega) || ex.omega != 0.0) {
            throw MethodError(
                GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                "periodic compiler-imported hybrids currently admit only full-range exact "
                "exchange");
          }
          exx_frac = ex.coefficient;
        }
        dft::generated::AutomaticLibxcEntry auto_entry{};
        if (ks.semilocal_component_count == 1u && ks.exchange_term_count == 0u &&
            ks.semilocal_components[0].component_id != nullptr &&
            std::isfinite(ks.semilocal_components[0].coefficient) &&
            std::abs(ks.semilocal_components[0].coefficient - 1.0) <= 1.0e-12) {
          auto_entry = dft::generated::automatic_libxc_entry(
              std::string_view(ks.semilocal_components[0].component_id));
        }
        if (!auto_entry) {
          auto_entry = dft::generated::automatic_libxc_composition(ks);
        }
        if (!auto_entry) {
          throw MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "periodic Gaussian DFT has no compiled semilocal point program for this functional");
        }
        xc_functional_ = dft::PeriodicXcFunctional::Program;
        semilocal_program_ = auto_entry.program;
        cuda_functional_code_ = auto_entry.functional_code;
        exact_exchange_fraction_ = exx_frac;
      }
      if (ks.grid_version != 4u) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic Gaussian DFT currently requires grid_version == 4 (Treutler-Becke)");
      }
      dft::GridSpec parsed_grid = dft::default_grid_spec();
      parsed_grid.version = ks.grid_version;
      parsed_grid.radial_points = ks.radial_points;
      parsed_grid.angular_polar = ks.angular_polar;
      parsed_grid.angular_azimuth = ks.angular_azimuth;
      parsed_grid.partition_iterations = ks.partition_iterations;
      parsed_grid.coincident_tolerance = ks.coincident_tolerance;
      if ((ks.element_radii == nullptr) != (ks.element_radius_count == 0u) ||
          (ks.element_radii != nullptr &&
           ks.element_radius_count != parsed_grid.element_radii.size())) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "KS element radii require 119 entries or NULL/zero");
      }
      if (ks.element_radii != nullptr) {
        for (std::size_t z = 1; z < parsed_grid.element_radii.size(); ++z) {
          const double radius = ks.element_radii[z];
          if (!std::isfinite(radius) || radius < 0.0) {
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid KS element radius");
          }
          parsed_grid.element_radii[z] = radius;
        }
      }
      dft::validate_grid_spec(parsed_grid);
      grid_spec_ = parsed_grid;
      grid_level_ = static_cast<unsigned>(parsed_grid.radial_points);
    }
#if GENERATIVEQC_HAS_CUDA
    if (backend_ == GENERATIVEQC_BACKEND_CUDA &&
        xc_functional_ == dft::PeriodicXcFunctional::Program) {
      const auto* cuda_prog = dft::generated::automatic_cuda_point_entry(cuda_functional_code_);
      if (cuda_prog == nullptr || cuda_prog->launch_stationary == nullptr) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "periodic CUDA DFT has no compiled CUDA stationary point program for this functional");
      }
    }
#endif
    if (backend_ != GENERATIVEQC_BACKEND_CPU_REFERENCE
#if GENERATIVEQC_HAS_CUDA
        && backend_ != GENERATIVEQC_BACKEND_CUDA
#endif
    ) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT is currently qualified on CPU and CUDA only");
    }
    if (descriptor.precision_mode != GENERATIVEQC_PRECISION_FP64) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT currently requires FP64 precision");
    }
    if (system_.charge != 0) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic DFT currently requires electrically neutral cells (charge == 0)");
    }
    if (unrestricted_) {
      if (system_.multiplicity < 1u || system_.electron_count <= 0) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "periodic UKS requires multiplicity >= 1 and a positive electron count");
      }
      const int spin_excess = static_cast<int>(system_.multiplicity) - 1;
      if (spin_excess > system_.electron_count ||
          ((system_.electron_count + spin_excess) % 2) != 0) {
        throw MethodError(
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "periodic UKS multiplicity is incompatible with the unit-cell electron count");
      }
    } else if (system_.periodic.is_smeared()) {
      if (system_.multiplicity != 1u || system_.electron_count <= 0) {
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "smeared periodic RKS currently requires a spin-paired cell (multiplicity == 1) with "
            "at least one electron");
      }
    } else if (system_.multiplicity != 1u || system_.electron_count <= 0 ||
               (system_.electron_count % 2) != 0) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic RKS requires a closed-shell even-electron singlet cell");
    }
    if (auxiliary_basis != nullptr) {
      auxiliary_basis_ = *auxiliary_basis;
    }
  }

  [[nodiscard]] std::size_t atom_count() const noexcept override { return system_.atoms.size(); }
  [[nodiscard]] const Capabilities& capabilities() const noexcept override { return capabilities_; }
  [[nodiscard]] generativeqc_property_flags supported_properties() const noexcept override {
    return GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES |
           GENERATIVEQC_PROPERTY_STRESS;
  }
  void invalidate_result() override { last_converged_state_.reset(); }
  [[nodiscard]] std::optional<std::size_t> periodic_band_capacity() const override {
    if (!last_converged_state_ || !last_converged_state_->converged) return std::nullopt;
    return last_converged_state_->unrestricted ? (2u * last_converged_state_->nbf)
                                               : last_converged_state_->nbf;
  }
  [[nodiscard]] PeriodicBandEvaluation evaluate_periodic_bands(
      const std::vector<core::PeriodicKPoint>& band_kpoints,
      bool compute_projections) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic band evaluation requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicBandStructureResult native_bands;
    std::string detail;
    bool ok = false;
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      ok = dft::evaluate_periodic_rks_bands_cpu(
          system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr, options,
          *last_converged_state_, band_kpoints, compute_projections, native_bands, detail);
    }
#if GENERATIVEQC_HAS_CUDA
    else if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      ok = dft::evaluate_periodic_rks_bands_cuda(
          system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr, device_id_, options,
          *last_converged_state_, band_kpoints, compute_projections, native_bands, detail);
    }
#endif
    if (!ok) {
      throw MethodError(classify_periodic_dft_error_status(detail),
                        detail.empty() ? "periodic band evaluation failed" : detail);
    }
    PeriodicBandEvaluation out;
    out.n_kpoints = native_bands.n_kpoints;
    out.n_bands = native_bands.n_bands;
    out.n_atoms = native_bands.n_atoms;
    out.eigenvalues = std::move(native_bands.eigenvalues);
    out.atom_projections = std::move(native_bands.atom_projections);
    return out;
  }
  [[nodiscard]] PeriodicCpksHvpEvaluation evaluate_periodic_cpks_hvp(
      const std::vector<double>& direction, double tolerance,
      unsigned max_iterations) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic CPKS HVP requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicResponseOptions resp_opts;
    resp_opts.tolerance = tolerance;
    resp_opts.max_iterations = max_iterations;
    resp_opts.dispersion_maximum_bytes = dispersion_maximum_bytes_;
#if GENERATIVEQC_HAS_CUDA
    resp_opts.use_cuda = (backend_ == GENERATIVEQC_BACKEND_CUDA);
    resp_opts.device_id = device_id_;
#endif
    dft::PeriodicCpksHvpResult native_res;
    std::string detail;
    if (!dft::solve_periodic_cpks_hvp(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                      options, *last_converged_state_, dispersion_, direction,
                                      resp_opts, native_res, detail)) {
      const generativeqc_status st = native_res.failure_status != GENERATIVEQC_STATUS_SUCCESS
                                         ? native_res.failure_status
                                         : GENERATIVEQC_STATUS_INTERNAL_ERROR;
      throw MethodError(st, detail.empty() ? "periodic CPKS HVP failed" : detail);
    }
    PeriodicCpksHvpEvaluation out;
    out.converged = native_res.converged;
    out.iterations = native_res.iterations;
    out.residual = native_res.residual;
    out.hvp = std::move(native_res.hvp);
    return out;
  }
  [[nodiscard]] PeriodicDfptQPointEvaluation evaluate_periodic_dfpt_qpoint(
      const std::array<double, 3>& q_fractional, double tolerance,
      unsigned max_iterations) const override {
    if (!last_converged_state_ || !last_converged_state_->converged) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic q-point DFPT requires a converged periodic SCF state");
    }
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicResponseOptions resp_opts;
    resp_opts.tolerance = tolerance;
    resp_opts.max_iterations = max_iterations;
    resp_opts.dispersion_maximum_bytes = dispersion_maximum_bytes_;
#if GENERATIVEQC_HAS_CUDA
    resp_opts.use_cuda = (backend_ == GENERATIVEQC_BACKEND_CUDA);
    resp_opts.device_id = device_id_;
#endif
    dft::PeriodicDfptQPointResult native_res;
    std::string detail;
    if (!dft::solve_periodic_dfpt_qpoint(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         options, *last_converged_state_, dispersion_, q_fractional,
                                         resp_opts, native_res, detail)) {
      const generativeqc_status st = native_res.failure_status != GENERATIVEQC_STATUS_SUCCESS
                                         ? native_res.failure_status
                                         : GENERATIVEQC_STATUS_INTERNAL_ERROR;
      throw MethodError(st, detail.empty() ? "periodic q-point DFPT failed" : detail);
    }
    PeriodicDfptQPointEvaluation out;
    out.converged = native_res.converged;
    out.total_iterations = native_res.total_iterations;
    out.max_residual = native_res.max_residual;
    out.raw_symmetry_error = native_res.raw_symmetry_error;
    out.natoms = native_res.natoms;
    const std::size_t n2 = native_res.force_constants_q.size();
    out.fc_re.resize(n2);
    out.fc_im.resize(n2);
    for (std::size_t i = 0; i < n2; ++i) {
      out.fc_re[i] = native_res.force_constants_q[i].real();
      out.fc_im[i] = native_res.force_constants_q[i].imag();
    }
    return out;
  }

 protected:
  void reset_execution_impl() override { last_converged_state_.reset(); }
  Result execute_impl(bool compute_forces) override {
    return execute_periodic_impl(compute_forces, false);
  }

  Result execute_periodic_impl(bool compute_forces, bool compute_stress) override {
    dft::PeriodicRksOptions options;
    options.xc_functional = xc_functional_;
    options.unrestricted = unrestricted_;
    options.exchange_sr_omega = exchange_sr_omega_;
    options.semilocal_program = semilocal_program_;
    options.cuda_functional_code = cuda_functional_code_;
    options.exact_exchange_fraction = exact_exchange_fraction_;
    options.max_iterations = max_iterations_;
    options.diis_history = diis_history_;
    options.energy_tolerance = energy_tolerance_;
    options.density_tolerance = density_tolerance_;
    options.screening_tolerance = screening_tolerance_;
    options.grid_spec = grid_spec_;
    options.grid_level = grid_level_;
    options.df_metric_threshold = df_metric_threshold_;
    options.compute_forces = compute_forces;
    options.compute_stress = compute_stress;
    options.occupation_scheme = system_.periodic.occupation_scheme;
    options.smearing_width_eh = system_.periodic.smearing_width_eh;
    if (df_memory_budget_bytes_ > 0u) {
      options.df_memory_budget_bytes = static_cast<std::size_t>(df_memory_budget_bytes_);
    }

    dft::PeriodicRksResult periodic_result;
    std::string detail;
    bool ok = false;
    if (backend_ == GENERATIVEQC_BACKEND_CPU_REFERENCE) {
      ok = dft::run_periodic_pbe_rks_cpu(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         options, periodic_result, detail);
    }
#if GENERATIVEQC_HAS_CUDA
    else if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
      ok =
          dft::run_periodic_pbe_rks_cuda(system_, auxiliary_basis_ ? &(*auxiliary_basis_) : nullptr,
                                         device_id_, options, periodic_result, detail);
    }
#endif
    if (!ok) {
      throw MethodError(classify_periodic_dft_error_status(detail),
                        detail.empty() ? "periodic DFT execution failed" : detail);
    }

    Result result;
    result.energy = periodic_result.total_energy;
    if (compute_forces) {
      result.forces = std::move(periodic_result.forces);
    }
    if (compute_stress && periodic_result.has_stress) {
      result.stress = periodic_result.stress;
    }
    double dispersion_energy = 0.0;
    if (dispersion_.has_value() && dispersion_->kind != 0u) {
      core::PeriodicCell cell;
      std::string disp_err;
      if (!core::PeriodicCell::create(system_.periodic.lattice, system_.periodic.pbc, cell,
                                      disp_err)) {
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, disp_err);
      }
      dft::dispersion::PeriodicDispersionResult disp_res;
      bool budget_exceeded = false;
      bool disp_ok = false;
#if GENERATIVEQC_HAS_CUDA
      if (backend_ == GENERATIVEQC_BACKEND_CUDA) {
        disp_ok = dft::dispersion::evaluate_periodic_dispersion_cuda(
            cell, system_, *dispersion_, device_id_, compute_forces, compute_stress, disp_res,
            disp_err, dispersion_maximum_bytes_, &budget_exceeded);
      } else
#endif
      {
        disp_ok = dft::dispersion::evaluate_periodic_dispersion(
            cell, system_, *dispersion_, compute_forces, compute_stress, disp_res, disp_err,
            dispersion_maximum_bytes_, &budget_exceeded);
      }
      if (!disp_ok) {
        throw MethodError(budget_exceeded ? GENERATIVEQC_STATUS_OUT_OF_MEMORY
                                          : GENERATIVEQC_STATUS_INTERNAL_ERROR,
                          disp_err.empty() ? "periodic dispersion evaluation failed" : disp_err);
      }
      dispersion_energy = disp_res.energy;
      result.energy += disp_res.energy;
      if (compute_forces && disp_res.has_forces) {
        for (std::size_t i = 0; i < result.forces.size(); ++i) {
          result.forces[i] += disp_res.forces[i];
        }
      }
      if (compute_stress && disp_res.has_stress && result.stress.has_value()) {
        for (std::size_t i = 0; i < 9u; ++i) {
          (*result.stress)[i] += disp_res.stress[i];
        }
      }
    }
    result.convergence.iterations = periodic_result.iterations;
    result.convergence.energy_change = periodic_result.energy_change;
    result.convergence.residual_rms = periodic_result.density_rms;
    result.convergence.converged = periodic_result.converged;
    result.physical_residual_rms = periodic_result.residual_rms;
    result.executed_backend = backend_;
    if (periodic_result.converged && periodic_result.has_smearing) {
      generativeqc_periodic_occupation_diagnostic_v1 occ_diag{};
      occ_diag.struct_size = sizeof(generativeqc_periodic_occupation_diagnostic_v1);
      occ_diag.abi_version = GENERATIVEQC_ABI_VERSION;
      occ_diag.available = 1;
      occ_diag.scheme = static_cast<std::uint32_t>(system_.periodic.occupation_scheme);
      occ_diag.smearing_width_eh = system_.periodic.smearing_width_eh;
      occ_diag.fermi_level_eh = periodic_result.fermi_level;
      occ_diag.entropy_energy_eh = periodic_result.entropy_energy;
      occ_diag.internal_energy_eh = periodic_result.internal_energy + dispersion_energy;
      occ_diag.free_energy_eh = periodic_result.total_energy + dispersion_energy;
      result.periodic_occupation_diagnostic = occ_diag;
    }
    if (periodic_result.converged) {
      last_converged_state_ = std::move(periodic_result);
    } else {
      last_converged_state_.reset();
    }
    return result;
  }

 private:
  Capabilities capabilities_;
  core::System system_;
  std::optional<core::System> auxiliary_basis_;
  std::optional<dft::PeriodicRksResult> last_converged_state_;
  generativeqc_backend backend_{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  dft::PeriodicXcFunctional xc_functional_{dft::PeriodicXcFunctional::Pbe};
  bool unrestricted_{false};
  double exchange_sr_omega_{0.11};
  const dft::SemilocalPointProgram* semilocal_program_{nullptr};
  std::uint32_t cuda_functional_code_{0};
  double exact_exchange_fraction_{0.0};
  std::optional<named_ks::Dispersion> dispersion_;
  std::uint64_t dispersion_maximum_bytes_{0};
  int device_id_{0};
  unsigned max_iterations_{100};
  unsigned diis_history_{8};
  double energy_tolerance_{1.0e-9};
  double density_tolerance_{1.0e-6};
  double screening_tolerance_{1.0e-13};
  std::uint64_t df_memory_budget_bytes_{0};
  double df_metric_threshold_{1.0e-9};
  dft::GridSpec grid_spec_{dft::default_grid_spec()};
  unsigned grid_level_{dft::kDefaultTreutlerLevel};
};

}  // namespace

std::unique_ptr<PreparedCalculation> prepare_dft_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis) {
  if (system.periodic.enabled) {
    return std::make_unique<PeriodicPbePreparedCalculation>(capabilities, context, system,
                                                            descriptor, auxiliary_basis);
  }
  // Retained native calculations historically reuse their last good density.
  // Python singlepoint remains cold by constructing a fresh owner per call.
  auto owner = prepare_ks_batch(capabilities, context, {system}, descriptor,
                                GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, auxiliary_basis);
  return std::make_unique<KsPreparedCalculation>(capabilities, system.atoms.size(),
                                                 context.requested_backend, context.device_id,
                                                 std::move(owner));
}

std::unique_ptr<PreparedBatch> prepare_dft_batch(const Capabilities& capabilities,
                                                 core::ContextState& context,
                                                 std::vector<core::System> systems,
                                                 const generativeqc_method_descriptor& descriptor,
                                                 generativeqc_batch_flags flags,
                                                 const core::System* auxiliary_basis) {
  if (std::any_of(systems.begin(), systems.end(),
                  [](const core::System& s) { return s.periodic.enabled; })) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "periodic Gaussian DFT prepared batches are not yet admitted");
  }
  return prepare_ks_batch(capabilities, context, std::move(systems), descriptor, flags,
                          auxiliary_basis);
}

std::unique_ptr<PreparedCalculation> prepare_composed_dft_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion, std::uint64_t maximum_bytes,
    std::uint64_t cpu_packed_eri_bytes, std::uint64_t cpu_shell_eri_cache_bytes,
    const named_ks::Pt2Correlation* pt2) {
  if (system.periodic.enabled) {
    if (pt2 != nullptr) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "periodic Gaussian DFT does not yet admit composed PT2 terms");
    }
    return std::make_unique<PeriodicPbePreparedCalculation>(
        capabilities, context, system, descriptor, auxiliary_basis, dispersion, maximum_bytes);
  }
  auto owner = prepare_ks_batch(capabilities, context, {system}, descriptor,
                                GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, auxiliary_basis, dispersion,
                                maximum_bytes, cpu_packed_eri_bytes, nullptr,
                                cpu_shell_eri_cache_bytes, {}, pt2);
  return std::make_unique<KsPreparedCalculation>(capabilities, system.atoms.size(),
                                                 context.requested_backend, context.device_id,
                                                 std::move(owner));
}

std::unique_ptr<PreparedBatch> prepare_composed_dft_batch(
    const Capabilities& capabilities, core::ContextState& context,
    std::vector<core::System> systems, const generativeqc_method_descriptor& descriptor,
    generativeqc_batch_flags flags, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion, std::uint64_t maximum_bytes,
    std::uint64_t cpu_packed_eri_bytes, const scf::RksColdFockDamping* cold_damping,
    std::uint64_t cpu_shell_eri_cache_bytes,
    std::shared_ptr<const dft::SemilocalPointProgram> user_point,
    const named_ks::Pt2Correlation* pt2) {
  if (std::any_of(systems.begin(), systems.end(),
                  [](const core::System& s) { return s.periodic.enabled; })) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "periodic Gaussian DFT prepared batches are not yet admitted");
  }
  return prepare_ks_batch(capabilities, context, std::move(systems), descriptor, flags,
                          auxiliary_basis, dispersion, maximum_bytes, cpu_packed_eri_bytes,
                          cold_damping, cpu_shell_eri_cache_bytes, std::move(user_point), pt2);
}

}  // namespace generativeqc::methods::detail
