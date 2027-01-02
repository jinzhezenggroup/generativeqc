#include "methods/dft_method_capacity.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/application_precision.hpp"
#include "dft/compact_range_df_policy.hpp"
#include "dft/cuda_stationary_binding.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/cuda_stationary_controller.hpp"
#include "dft/dispersion/d4_runtime.hpp"
#include "dft/grid.hpp"
#include "dft/host_range_program.hpp"
#include "dft/semilocal_family.hpp"
#include "methods/dft_method.hpp"
#include "methods/dft_method_admission.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/resource_ledger.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/df_compact_ks_packing.hpp"
#include "scf/df_fock_capacity.hpp"
#include "scf/df_source_capacity.hpp"
#include "scf/df_value_storage.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/initial_guess/density.hpp"
#include "scf/ks_device_resources.hpp"
#include "scf/ks_direct_fock_host_capacity.hpp"
#include "scf/types.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/cuda_ks.hpp"
#include "dft/cuda_xc.hpp"
#include "scf/cuda/matrix_library.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_direct_jk.hpp"
#include "scf/cuda_fock_execution.hpp"
#endif

namespace generativeqc::methods::detail {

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

std::size_t ks_provider_bytes(const core::System& system, generativeqc_backend backend,
                              unsigned direct_derivative_order, KsProviderPurpose purpose) {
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
  (void)system;
  (void)backend;
  (void)direct_derivative_order;
  (void)purpose;
#endif
  return 0;
}

std::size_t ks_fitted_provider_budget(const scf::ScfOptions& options,
                                      const NativeKsExecutionPlan& plan, bool long_range) {
  return ks_fitted_radial_budget(options.density_fitting_memory_budget_bytes,
                                 plan.density_fitted_range_exchange &&
                                     options.resolved_fock_build->backend == scf::FockBackend::Cuda,
                                 long_range);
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

}  // namespace generativeqc::methods::detail
