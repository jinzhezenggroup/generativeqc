#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include "core/work_budget.hpp"
#include "methods/method.hpp"
#include "posthf/capacity.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::methods::detail {

/** Owned auxiliary/reference policy. Correlation-only fitting never changes
 * the UHF stationary problem; full fitting uses the same metric branch in both. */
struct UnrestrictedFitting {
  std::optional<core::System> auxiliary;
  std::optional<core::System> correlation_auxiliary;
  bool full_reference{};
  double threshold{1e-10};
  std::size_t budget{};

  /** Reserve fitted preparation, spectral conditioning, and UHF reference
   * storage before constructing the reference provider. On CUDA, exact UHF
   * uses Direct J/K (no dense O(N^4) ERI tensor) and DF-UHF streams nuclear
   * gradients via execute_cuda_df_hf_gradient (no simultaneous 1+3*N_atom
   * derivative tensors); PreparedFockPlan's actual peak_device_bytes is added
   * separately once constructed. */
  std::size_t reference_capacity(const core::System& system, unsigned history,
                                 bool include_derivatives = true, bool cuda = false) const {
    auto result = posthf::uhf_reference_capacity(system, history, !full_reference && !cuda,
                                                 !include_derivatives);
    const auto nbf = molecule::ao_count(system);
    if (include_derivatives) {
      // PreparedFockPlan materializes coordinate-indexed one-electron overlap
      // and core-Hamiltonian derivative tensors (H', S') on force calls, while
      // two-electron DF nuclear derivatives remain streamed in bounded tiles.
      const auto coords = posthf::checked_mul(system.atoms.size(), 3U);
      const auto one_e_deriv_bytes = posthf::checked_mul(
          sizeof(double),
          posthf::checked_mul(2U, posthf::checked_mul(coords, posthf::checked_mul(nbf, nbf))));
      result = posthf::checked_add(result, one_e_deriv_bytes);
      if (!full_reference && !cuda) {
        // Exact CPU force plans also unpack coordinate-indexed ERI derivatives
        // in Cartesian AO storage before any spherical transform.
        const auto cart = molecule::cartesian_ao_count(system);
        const auto cart2 = posthf::checked_mul(cart, cart);
        const auto eri_deriv_bytes = posthf::checked_mul(
            sizeof(double), posthf::checked_mul(coords, posthf::checked_mul(cart2, cart2)));
        result = posthf::checked_add(result, eri_deriv_bytes);
      }
    }
    if (!full_reference) return result;
    const auto naux = molecule::ao_count(*auxiliary);
    const auto metric = posthf::checked_mul(naux, naux);
    const auto three_center = posthf::checked_mul(posthf::checked_mul(nbf, nbf), naux);
    // DF-UHF retains value tensors (metric + raw/whitened three-center) while
    // nuclear gradients stream via execute_cuda_df_hf_gradient (CUDA) or
    // contract_weighted_density_fitting_derivative (CPU) without materializing
    // (1 + 3*N_atom) simultaneous two-electron DF derivative tensors.
    auto value_elements =
        posthf::checked_add(posthf::checked_mul(2, metric), posthf::checked_mul(3, three_center));
    if (!cuda) {
      const auto orbital_cart = molecule::cartesian_ao_count(system);
      const auto aux_cart = molecule::cartesian_ao_count(*auxiliary);
      const auto cart_metric = posthf::checked_mul(aux_cart, aux_cart);
      const auto cart_raw =
          posthf::checked_mul(posthf::checked_mul(orbital_cart, orbital_cart), aux_cart);
      value_elements = posthf::checked_add(
          value_elements, posthf::checked_mul(2, posthf::checked_add(cart_raw, cart_metric)));
    }
    auto fitted = posthf::checked_mul(sizeof(double), value_elements);
    fitted = posthf::checked_add(fitted, posthf::checked_mul(2, posthf::source_scratch_bytes));
    fitted = posthf::checked_add(fitted, posthf::source_capacity(*auxiliary));
    if (fitted > budget)
      throw std::length_error("unrestricted DF reference exceeds fitting memory budget");
    const auto alpha =
        static_cast<std::size_t>((system.electron_count + system.multiplicity - 1) / 2);
    core::admit_correlation_work("df_reference_metric", core::checked_work_mul(metric, naux),
                                 fitted, nbf, alpha,
                                 static_cast<std::size_t>(system.electron_count) - alpha);
    return posthf::checked_add(result, fitted);
  }

  /** Energy-only references do not reserve derivative-only Fock resources. */
  scf::FockBuildSpec reference_spec(bool compute_forces) const {
    auto spec = scf::make_hf_fock_spec(scf::FockSpin::Unrestricted);
    spec.derivative_order = compute_forces ? 1 : 0;
    if (full_reference) {
      spec.coulomb.approximation = scf::FockApproximation::DensityFitted;
      spec.exchange.approximation = scf::FockApproximation::DensityFitted;
    }
    return spec;
  }
};

inline UnrestrictedFitting unrestricted_fitting(
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary,
    std::size_t endpoint_budget, const core::System* correlation_auxiliary = nullptr) {
  UnrestrictedFitting result;
  const auto mode = descriptor.density_fitting_mode;
  if (mode == GENERATIVEQC_DENSITY_FITTING_NONE) {
    if (auxiliary || correlation_auxiliary || descriptor.density_fitting_auxiliary_basis ||
        descriptor.density_fitting_memory_budget_bytes)
      throw std::invalid_argument("unrestricted auxiliary controls require density fitting");
    return result;
  }
  if (!auxiliary) throw std::invalid_argument("unrestricted DF requires an auxiliary basis");
  if (mode != GENERATIVEQC_DENSITY_FITTING_CUDA && mode != GENERATIVEQC_DENSITY_FITTING_AUTO &&
      mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
      mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA &&
      mode != GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA)
    throw std::invalid_argument("unknown unrestricted density-fitting mode");
  result.auxiliary = *auxiliary;
  if (correlation_auxiliary) result.correlation_auxiliary = *correlation_auxiliary;
  result.full_reference = mode == GENERATIVEQC_DENSITY_FITTING_FULL_CUDA;
  result.threshold = descriptor.density_fitting_relative_threshold
                         ? descriptor.density_fitting_relative_threshold
                         : 1e-10;
  if (!std::isfinite(result.threshold) || result.threshold <= 0 || result.threshold >= 1)
    throw std::invalid_argument("invalid unrestricted DF metric threshold");
  result.budget =
      descriptor.density_fitting_memory_budget_bytes
          ? std::min<std::size_t>(descriptor.density_fitting_memory_budget_bytes, endpoint_budget)
          : endpoint_budget;
  return result;
}
}  // namespace generativeqc::methods::detail
