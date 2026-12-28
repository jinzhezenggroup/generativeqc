#ifndef GENERATIVEQC_INTEGRALS_DF_F12_CUDA_HPP
#define GENERATIVEQC_INTEGRALS_DF_F12_CUDA_HPP

#include <cstddef>
#include <span>
#include <vector>

#include "core/types.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"

namespace generativeqc::integrals {

/** Return true iff both systems have non-empty normalized shells with l <= 6. */
[[nodiscard]] inline bool supports_df_i_cuda(const core::System& orbital_system,
                                             const core::System& auxiliary_system) noexcept {
  if (orbital_system.shells.empty() || auxiliary_system.shells.empty() ||
      orbital_system.atoms.empty()) {
    return false;
  }
  for (const auto& s : orbital_system.shells) {
    if (s.angular_momentum > 6 || s.primitives.empty()) return false;
  }
  for (const auto& s : auxiliary_system.shells) {
    if (s.angular_momentum > 6 || s.primitives.empty()) return false;
  }
  return true;
}

#if GENERATIVEQC_HAS_CUDA

/** Evaluate l <= 6 two- and/or three-center Coulomb DF integrals on CUDA using
 * build-time compiler-emitted AOT shell polynomials and auxiliary-shell slab streaming.
 * Output layout matches `build_density_fitting_integrals`:
 *   metric:       [naux, naux]
 *   three_center: [nbf, nbf, naux]
 */
[[nodiscard]] DensityFittingIntegralData build_density_fitting_integrals_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    bool compute_metric = true, bool compute_three_center = true);

/** Evaluate l <= 6 two- and/or three-center F12 geminal DF integrals on CUDA
 * for symmetric Slater fits (`left == right`). Output layout matches
 * `build_f12_density_fitting_integrals`. */
[[nodiscard]] DensityFittingIntegralData build_f12_density_fitting_integrals_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    GeminalProduct op, const FittedSlater& fit, bool compute_metric = true,
    bool compute_three_center = true);

/** Contract public-basis Coulomb DF metric and/or three-center weights with
 * analytic nuclear derivatives on CUDA (`l <= 6`). Returns positive energy
 * derivatives dE/dR of length `3 * natoms`. Either weight span may be empty. */
[[nodiscard]] std::vector<double> contract_weighted_density_fitting_derivative_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights);

/** Contract public-basis F12 geminal DF metric and/or three-center weights with
 * analytic nuclear derivatives on CUDA (`l <= 6`, symmetric Slater fit).
 * Returns positive energy derivatives dE/dR of length `3 * natoms`. */
[[nodiscard]] std::vector<double> contract_weighted_f12_density_fitting_derivative_cuda(
    int device_id, const core::System& orbital_system, const core::System& auxiliary_system,
    GeminalProduct op, const FittedSlater& fit, std::span<const double> metric_weights,
    std::span<const double> three_center_weights);

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_DF_F12_CUDA_HPP
