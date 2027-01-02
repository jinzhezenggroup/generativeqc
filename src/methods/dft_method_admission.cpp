#include "methods/dft_method_admission.hpp"

#include <algorithm>
#include <array>

#include "dft/application_precision.hpp"
#include "dft/cuda_stationary_controller.hpp"
#include "dft/host_range_program.hpp"
#include "dft/r2scan_cuda_selection.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "dft/semilocal_family.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "dft/split_hybrid_cuda_selection.hpp"
#endif
#include "dft/xc.hpp"
#include "methods/method.hpp"
#include "scf/fock_precision.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/types.hpp"

namespace generativeqc::methods::detail {

bool ks_system_has_ecp(const core::System& system) noexcept {
  return !system.ecp_terms.empty() ||
         std::any_of(system.atoms.begin(), system.atoms.end(),
                     [](const auto& atom) { return atom.ecp_core != 0; });
}

const dft::CudaStationaryBinding* native_cuda_stationary_binding(
    const NativeKsExecutionPlan& execution_plan, const scf::ScfOptions& options,
    const dft::GridSpec& grid, bool all_electron, std::size_t maximum_angular, std::size_t aos,
    std::size_t atoms, bool qualify_through_d,
    std::optional<core::BasisRepresentation> representation) noexcept {
  const auto* catalog_recipe = dft::generated::host_range_point(execution_plan.functional);
  // Automatic Libxc semilocal/global-hybrid and custom user point programs
  // supply feature derivatives only. They share the qualified stationary
  // CUDA AO/partition geometry, ECP one-electron, and Direct/DF integral
  // owners: Direct forces admit Cartesian and spherical orbital shells through
  // f (all-electron) or through d (scalar ECP), and explicit CUDA DF admits
  // Cartesian or spherical through f (all-electron or scalar ECP with an
  // ECP-free auxiliary). User expressions and range/VV10 catalog recipes keep
  // their all-electron contracts.
  const bool automatic_point =
      static_cast<bool>(execution_plan.automatic_program) && !catalog_recipe;
  const bool automatic_fitted =
      automatic_point && options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA;
  const bool automatic_f_direct = all_electron && automatic_point &&
                                  options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE;
  const auto point_angular_limit = (automatic_fitted || automatic_f_direct) ? 3U : 2U;
  // Direct and explicit CUDA DF all-electron host-range catalog recipes (e.g.
  // WB97X RKS/UKS, WB97X-D/D3/V, CAM-B3LYP, WB97, LC-QTP, B97M-V) share the
  // same through-f integral derivatives and AO/partition pullback across both
  // spins and representations.
  const bool wb97x_rks = ks_is_wb97x_rks(execution_plan);
  const bool fitted_wb97x_rks =
      wb97x_rks && options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA;
  const bool host_range_fitted = catalog_recipe != nullptr &&
                                 options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA;
  const auto catalog_angular_limit = 3U;
  const bool requires_all_electron = catalog_recipe != nullptr || execution_plan.user_point;
  if ((execution_plan.automatic_program || catalog_recipe) &&
      ((requires_all_electron && !all_electron) ||
       (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && !host_range_fitted &&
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
  (void)qualify_through_d;
  return binding;
}

unsigned ks_fitted_primary_derivative_order(const NativeKsExecutionPlan& execution_plan,
                                            const scf::ScfOptions& options,
                                            generativeqc_backend backend) noexcept {
  if (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE) return 0U;
  if (execution_plan.automatic_program && backend == GENERATIVEQC_BACKEND_CUDA &&
      !execution_plan.density_fitted_range_exchange &&
      dft::generated::host_range_point(execution_plan.functional) == nullptr) {
    const bool has_stationary =
        execution_plan.user_point
            ? static_cast<bool>(execution_plan.user_stationary)
            : dft::automatic_stationary_derivative_order(ks_xc_functional_code(execution_plan),
                                                         ks_scf_domain_version(execution_plan),
                                                         execution_plan.spin_channels) != 0;
    if (!has_stationary) return 0U;
  }
  return 1U;
}

bool ks_cuda_df_stationary_response_valid(const NativeKsExecutionPlan& execution_plan,
                                          const scf::ScfOptions& options,
                                          const scf::PreparedFockPlan& primary_fock,
                                          const scf::PreparedFockPlan* range_correction) noexcept {
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA) return true;
  const bool is_host_range = dft::generated::host_range_point(execution_plan.functional) != nullptr;
  if (is_host_range) {
    if (!primary_fock.density_fitting_response_valid()) return false;
    if (execution_plan.range_exchange) {
      if (!range_correction) return false;
      if (execution_plan.density_fitted_range_exchange &&
          !range_correction->density_fitting_response_valid())
        return false;
    }
    return true;
  }
  if (execution_plan.automatic_program) return primary_fock.density_fitting_response_valid();
  return true;
}

void ks_validate_wb97x_df_batch(const NativeKsExecutionPlan& execution_plan,
                                const scf::ScfOptions& options, const dft::GridSpec& grid,
                                generativeqc_backend backend, std::span<const core::System> systems,
                                const std::optional<core::System>& auxiliary) {
  const bool wb97x_df = backend == GENERATIVEQC_BACKEND_CUDA &&
                        options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CUDA &&
                        ks_is_wb97x_rks(execution_plan);
  if (!wb97x_df) return;
  if (grid.partition_iterations != 3)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA WB97X RKS fitting requires Becke partition order 3");
  const auto all_electron_within = [](const core::System& system, unsigned maximum_angular) {
    return !ks_system_has_ecp(system) && std::ranges::all_of(system.shells, [=](const auto& shell) {
      return shell.angular_momentum <= maximum_angular;
    });
  };
  if (!auxiliary || !all_electron_within(*auxiliary, 4) ||
      !std::ranges::all_of(systems,
                           [&](const auto& system) { return all_electron_within(system, 3); }))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA WB97X RKS fitting requires all-electron orbital shells "
                      "through f and an explicit all-electron auxiliary through g");
}

}  // namespace generativeqc::methods::detail
