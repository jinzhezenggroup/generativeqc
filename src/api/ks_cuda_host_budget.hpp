#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/global_hybrid_fock.hpp"
#include "methods/dft_method.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/method.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/ks_host_resources.hpp"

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
    const bool pbe = plan.semilocal_family == dft::SemilocalFamily::Pbe;
    const bool b3lyp = plan.semilocal_family == dft::SemilocalFamily::B3lyp;
    const auto& fock = options.resolved_fock_build->spec;
    const auto exact = scf::FockApproximation::Exact;
    direct_global_hybrid_ =
        (pbe || b3lyp) && !plan.automatic_program && !plan.generated_split_hybrid &&
        fock.coulomb.approximation == exact && fock.exchange.approximation == exact &&
        dft::global_hybrid_coefficients_match(fock, methods::detail::ks_xc_functional_code(plan),
                                              plan.spin_channels, options.semilocal_exchange_scale,
                                              options.semilocal_correlation_scale);
    if ((plan.semilocal_family != dft::SemilocalFamily::Lda && !pbe && !b3lyp) ||
        plan.automatic_program || plan.generated_split_hybrid || plan.nonlocal_correlation ||
        plan.d4_correction || plan.range_exchange || plan.cosx_v1 ||
        (plan.full_range_exchange != 0 && !direct_global_hybrid_ && !fitted_df_) ||
        options.nonlocal_grid_spec ||
        (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE && !fitted_df_) ||
        options.precision_mode != GENERATIVEQC_PRECISION_FP64 || options.preliminary_guess ||
        options.incremental_direct_jk ||
        options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused)
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "shared host resources require admitted Direct FP64 CUDA LDA/PBE/PBE0/B3LYP "
          "or fitted FP64 LDA/PBE/PBE0/B3LYP RKS/UKS energy/force without a seed");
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
    // Global hybrids and fitted DF leases stay through-d. The semilocal Direct
    // E/F lane still uses its representation-aware force binding for through-f.
    const auto maximum_angular = forces_ && !fitted_df_ && !direct_global_hybrid_ ? 3U : 2U;
    if (angular > maximum_angular || !system.ecp_terms.empty() ||
        std::any_of(system.atoms.begin(), system.atoms.end(),
                    [](const auto& atom) { return atom.ecp_core != 0; }))
      throw methods::MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "CUDA KS host admission requires an admitted all-electron shell domain");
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
    const auto topology = size_add(size_mul(system.atoms.size(), sizeof(core::Atom)),
                                   size_add(size_mul(system.shells.size(), sizeof(core::Shell)),
                                            size_mul(primitives, sizeof(core::Primitive))));
    templates_ = size_add(templates_, topology);
    coordinates_ = size_add(coordinates_, size_mul(system.atoms.size(), 6 * sizeof(double)));
    binding_ = std::max(binding_, topology);
    const auto points = dft::grid_point_count(system, grid_);
    if (forces_) {
      std::array<std::uint64_t, 7> shape{
          system.atoms.size(), molecule::ao_count(system), primitives, points, angular, 0, 0};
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
    fleet_.append(
        {system.atoms.size(), molecule::ao_count(system), molecule::cartesian_ao_count(system),
         system.shells.size(), primitives, spins_, angular, 0, points, grid_.radial_points,
         grid_.version == 4 ? 0 : grid_.angular_polar, options_.xc_tile_points,
         options_.diis_history, options_.max_iterations, first_derivatives_, false, 0},
        1, scf::KsHostExecution::cuda_fused);
    // Rebinding retires the old provider before constructing its replacement.
    if (fitted_df_) {
      fleet_.add_retained(methods::detail::cuda_ks_fitted_fock_host_capacity(
          system, auxiliary, options_, plan_, forces_));
    } else {
      fleet_.add_retained(
          methods::detail::cuda_ks_direct_energy_fock_host_capacity(system, options_, plan_));
    }
  }

  /** Templates coexist across the fleet; one replacement binding is live at a time. */
  std::array<std::uint64_t, 2> capacity() const {
    const auto inventory = fleet_.inventory();
    return {runtime::size_add(runtime::size_add(inventory[12], templates_), stationary_host_),
            runtime::size_add(runtime::size_add(inventory[13], coordinates_),
                              runtime::size_add(binding_, force_output_))};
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
  scf::KsHostFleetResources fleet_;
  std::size_t templates_{}, coordinates_{}, binding_{}, stationary_host_{}, force_output_{};
};

}  // namespace generativeqc::api
