#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "api/host_resources.hpp"
#include "core/types.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/global_hybrid_fock.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "methods/dft_method.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/ks_host_resources.hpp"
#include "scf/preliminary_guess.hpp"

namespace generativeqc::api {

/** Recompute the CUDA KS energy/force budget from physical descriptors.
 * A shape-only planner receipt cannot authorize copying native topology. */
class CudaKsHostInventory {
 public:
  explicit CudaKsHostInventory(const generativeqc_method_descriptor& descriptor, bool forces)
      : descriptor_(descriptor), forces_(forces) {
    auto& plan = plan_;
    auto options = methods::detail::dft_options(descriptor, GENERATIVEQC_BACKEND_CUDA, plan);
    grid_ = methods::detail::ks_grid_options(descriptor, options, plan);
    fitted_df_ = methods::detail::cuda_ks_fitted_host_eligible(descriptor, plan, options);
    // Global hybrids use the same Direct provider for J and K. A selected
    // device ledger keeps optional incremental anchors and host-resident J/K
    // caches out of this lease; switching on either owner would require new
    // accounting.
    const bool lda = plan.semilocal_family == dft::SemilocalFamily::Lda;
    const bool pbe = plan.semilocal_family == dft::SemilocalFamily::Pbe;
    const bool b3lyp = plan.semilocal_family == dft::SemilocalFamily::B3lyp;
    const bool r2scan = plan.semilocal_family == dft::SemilocalFamily::R2scan;
    const auto& fock = options.resolved_fock_build->spec;
    const auto exact = scf::FockApproximation::Exact;
    r2scan_rvv10_ = plan.nonlocal_correlation && !plan.range_exchange &&
                    dft::r2scan_rvv10_model_matches(plan.semilocal_family, plan.nonlocal_parameters,
                                                    options.semilocal_exchange_scale,
                                                    options.semilocal_correlation_scale,
                                                    plan.full_range_exchange != 0.0);
    wb97mv_ = plan.semilocal_family == dft::SemilocalFamily::Wb97mv && plan.range_exchange &&
              plan.nonlocal_correlation && plan.full_range_exchange == 0.0 &&
              plan.range_omega > 0.0 && options.semilocal_exchange_scale == 1.0 &&
              options.semilocal_correlation_scale == 1.0;
    range_pbe_ = plan.full_range_exchange == 0.0 && methods::detail::ks_is_range_pbe(plan, options);
    direct_global_hybrid_ =
        !plan.nonlocal_correlation && !plan.range_exchange && (pbe || b3lyp) &&
        !plan.automatic_program && !plan.generated_split_hybrid &&
        fock.coulomb.approximation == exact && fock.exchange.approximation == exact &&
        dft::global_hybrid_coefficients_match(fock, methods::detail::ks_xc_functional_code(plan),
                                              plan.spin_channels, options.semilocal_exchange_scale,
                                              options.semilocal_correlation_scale);
    const bool guess_allowed =
        !options.preliminary_guess ||
        (!options.preliminary_guess->automatic_cpu && plan.spin_channels == 1 &&
         (options.preliminary_guess->kind == scf::initial_guess::PreliminaryKind::Huckel ||
          (!fitted_df_ &&
           options.preliminary_guess->kind == scf::initial_guess::PreliminaryKind::Minao)));
    if ((!lda && !pbe && !b3lyp && !r2scan && !wb97mv_) || plan.automatic_program ||
        plan.generated_split_hybrid || plan.d4_correction || plan.dispersion.kind ||
        plan.dispersion.composite_profile || plan.cosx_v1 ||
        (plan.nonlocal_correlation && !r2scan_rvv10_ && !wb97mv_) ||
        (plan.range_exchange && !wb97mv_ && !range_pbe_) ||
        (plan.full_range_exchange != 0.0 && !direct_global_hybrid_ && !fitted_df_) ||
        (!plan.nonlocal_correlation && options.nonlocal_grid_spec) ||
        (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && !fitted_df_) ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 || !guess_allowed ||
        options.incremental_direct_jk ||
        options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused)
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "shared host resources require an admitted FP64 DeviceFused CUDA KS "
          "Direct or fitted energy/force model");
    radial_fock_ = wb97mv_ || range_pbe_ || (r2scan_rvv10_ && !fitted_df_);
    options_ = std::move(options);
    spins_ = plan.spin_channels;
    first_derivatives_ = plan.semilocal_family != dft::SemilocalFamily::Lda;
  }

  void append(const core::System& system, const core::System* auxiliary) {
    using runtime::size_add;
    using runtime::size_mul;
    std::size_t primitives = 0, angular = 0;
    for (const auto& shell : system.shells) {
      primitives = size_add(primitives, shell.primitives.size());
      angular = std::max(angular, std::size_t{shell.angular_momentum});
    }
    std::uint64_t ecp_core_sum = 0;
    for (const auto& atom : system.atoms)
      ecp_core_sum = size_add(ecp_core_sum, static_cast<std::uint64_t>(atom.ecp_core));
    const bool has_ecp = !system.ecp_terms.empty() || ecp_core_sum != 0;
    // Direct energy and most hybrid/meta-GGA lanes stay through-d; force lanes
    // that have qualified through-f bindings (Direct spherical PBE/WB97M-V and
    // fitted stationary owners) defer exact layout validation to
    // dft_cuda_stationary_capacity below.
    const bool force_through_f =
        forces_ && !direct_global_hybrid_ && !range_pbe_ && !r2scan_rvv10_ &&
        (fitted_df_ || !wb97mv_ ||
         (!has_ecp && system.basis_representation == core::kSphericalBasis));
    const auto maximum_angular = force_through_f ? 3U : 2U;
    if (angular > maximum_angular)
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "CUDA KS host admission requires an admitted shell angular domain");
    if (fitted_df_) {
      const auto& fitted_basis = auxiliary ? *auxiliary : system;
      std::size_t auxiliary_angular = 0;
      for (const auto& shell : fitted_basis.shells)
        auxiliary_angular = std::max(auxiliary_angular, std::size_t{shell.angular_momentum});
      if (auxiliary_angular > 4 || !fitted_basis.ecp_terms.empty() ||
          std::any_of(fitted_basis.atoms.begin(), fitted_basis.atoms.end(),
                      [](const auto& atom) { return atom.ecp_core != 0; }))
        throw methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "fitted CUDA KS host admission requires an ECP-free auxiliary basis through g shells");
    }
    const auto aos = molecule::ao_count(system);
    const auto cartesian_aos = molecule::cartesian_ao_count(system);
    std::uint64_t ecp_host = 0;
    if (!system.ecp_terms.empty() &&
        generativeqc_resource_ecp_workspace_v1(aos, cartesian_aos, system.atoms.size(), primitives,
                                               system.ecp_terms.size(), 0, &ecp_host))
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "CUDA KS ECP host workspace query failed");
    if (options_.preliminary_guess) {
      scf::initial_guess::validate_preliminary_target(system, *options_.resolved_fock_build,
                                                      options_);
      const auto guess = scf::initial_guess::cpu_direct_preliminary_inventory(
          system, *options_.preliminary_guess, false);
      fleet_.add_retained(guess.seed_bytes);
      preliminary_workspace_ = std::max(preliminary_workspace_, guess.workspace_bytes);
    }
    const auto topology = size_add(size_mul(system.atoms.size(), sizeof(core::Atom)),
                                   size_add(size_mul(system.shells.size(), sizeof(core::Shell)),
                                            size_mul(primitives, sizeof(core::Primitive))));
    templates_ = size_add(templates_, topology);
    coordinates_ = size_add(coordinates_, size_mul(system.atoms.size(), 6 * sizeof(double)));
    binding_ = std::max(binding_, topology);
    const auto points = dft::grid_point_count(system, grid_);
    if (forces_) {
      std::array<std::uint64_t, 7> shape{
          system.atoms.size(),     aos,         primitives, points, angular,
          system.ecp_terms.size(), ecp_core_sum};
      std::vector<std::uint32_t> elements;
      elements.reserve(system.atoms.size());
      for (const auto& atom : system.atoms)
        elements.push_back(static_cast<std::uint32_t>(atom.atomic_number));
      dft::CudaStationaryCapacity stationary;
      std::string detail;
      const auto status = methods::detail::dft_cuda_stationary_capacity(
          descriptor_, std::span<const std::uint64_t>(shape), stationary, detail, elements,
          system.basis_representation);
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        throw methods::MethodError(
            status, detail.empty() ? "CUDA KS force host inventory is unavailable" : detail);
      stationary_host_ = size_add(stationary_host_, stationary.ao_map_host_bytes);
      force_output_ = size_add(force_output_, size_mul(system.atoms.size(), 3 * sizeof(double)));
    }
    if (plan_.nonlocal_correlation) {
      const bool separate_nonlocal_grid =
          options_.nonlocal_grid_spec && *options_.nonlocal_grid_spec != grid_;
      const auto nonlocal_points = separate_nonlocal_grid
                                       ? dft::grid_point_count(system, *options_.nonlocal_grid_spec)
                                       : points;
      const auto vv10 =
          dft::nlc::Vv10Plan::resource_usage(GENERATIVEQC_BACKEND_CUDA, nonlocal_points,
                                             options_.xc_tile_points, plan_.nonlocal_maximum_bytes);
      if (vv10.workspace_bytes > plan_.nonlocal_maximum_bytes)
        throw methods::MethodError(
            GENERATIVEQC_STATUS_OUT_OF_MEMORY,
            "CUDA KS nonlocal provider workspace exceeds nonlocal_memory_budget_bytes");
      fleet_.add_retained(vv10.host_workspace_bytes);
      if (separate_nonlocal_grid) fleet_.add_retained(size_mul(36, nonlocal_points));
    }
    fleet_.append({system.atoms.size(), aos, cartesian_aos, system.shells.size(), primitives,
                   spins_, angular, system.ecp_terms.size(), points, grid_.radial_points,
                   grid_.version == 4 ? 0 : grid_.angular_polar, options_.xc_tile_points,
                   options_.diis_history, options_.max_iterations, first_derivatives_,
                   plan_.nonlocal_correlation, ecp_host},
                  1, scf::KsHostExecution::cuda_fused);
    // Rebinding retires the old provider before constructing its replacement.
    if (radial_fock_) {
      fleet_.add_retained(methods::detail::cuda_ks_radial_fock_host_capacity(
          system, auxiliary, options_, plan_, ecp_host, forces_));
    } else if (fitted_df_) {
      fleet_.add_retained(methods::detail::cuda_ks_fitted_fock_host_capacity(
          system, auxiliary, options_, plan_, forces_, ecp_host));
    } else {
      fleet_.add_retained(methods::detail::cuda_ks_direct_energy_fock_host_capacity(
          system, options_, plan_, ecp_host));
    }
  }

  /** Templates coexist across the fleet; one replacement binding is live at a time. */
  std::array<std::uint64_t, 2> capacity() const {
    const auto inventory = fleet_.inventory();
    return {runtime::size_add(runtime::size_add(inventory[12], templates_), stationary_host_),
            runtime::size_add(runtime::size_add(runtime::size_add(inventory[13], coordinates_),
                                                runtime::size_add(binding_, force_output_)),
                              preliminary_workspace_)};
  }

 private:
  const generativeqc_method_descriptor& descriptor_;
  bool forces_{};
  methods::detail::NativeKsExecutionPlan plan_;
  scf::ScfOptions options_;
  dft::GridSpec grid_;
  std::uint64_t spins_{};
  bool first_derivatives_{};
  bool fitted_df_{};
  bool direct_global_hybrid_{};
  bool r2scan_rvv10_{};
  bool wb97mv_{};
  bool range_pbe_{};
  bool radial_fock_{};
  scf::KsHostFleetResources fleet_;
  std::size_t templates_{}, coordinates_{}, binding_{}, stationary_host_{}, force_output_{};
  std::uint64_t preliminary_workspace_{};
};

}  // namespace generativeqc::api
