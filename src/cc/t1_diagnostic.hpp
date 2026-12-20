#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace generativeqc::cc {

/** Documented singles-amplitude T1 diagnostic for a converged CC calculation.
 *
 * Restricted (`unrestricted == false`):
 *   correlated_electrons = 2 * n_occ_act (excluding frozen-core orbitals)
 *   t1_norm = ||t1||_F in spatial orbitals
 *   t1_diagnostic = t1_norm / sqrt(correlated_electrons)
 *   t1_alpha_norm = t1_beta_norm = 0.0 (unused)
 *
 * Unrestricted (`unrestricted == true`):
 *   correlated_electrons = n_alpha_act + n_beta_act (including singly occupied
 *   active electrons and excluding frozen-core orbitals)
 *   t1_alpha_norm = ||t1_alpha||_F, t1_beta_norm = ||t1_beta||_F
 *   t1_norm = hypot(t1_alpha_norm, t1_beta_norm) in spin orbitals
 *   t1_diagnostic = t1_norm / sqrt(2.0 * correlated_electrons)
 *
 * In the symmetry-preserving closed-shell singlet limit
 * (n_alpha_act == n_beta_act and t1_alpha == t1_beta), the unrestricted
 * formula recovers the restricted T1 value identically.
 */
struct T1Diagnostic {
  bool unrestricted{};
  std::uint64_t correlated_electrons{};
  double t1_norm{};
  double t1_diagnostic{};
  double t1_alpha_norm{};
  double t1_beta_norm{};
};

/** Numerically stable Frobenius (Euclidean) norm of a finite real buffer. */
inline std::optional<double> frobenius_norm(std::span<const double> values) noexcept {
  double scale = 0.0;
  double sum_sq = 0.0;
  for (double value : values) {
    if (!std::isfinite(value)) return std::nullopt;
    const double abs_value = std::abs(value);
    if (abs_value == 0.0) continue;
    if (abs_value > scale) {
      const double ratio = scale / abs_value;
      sum_sq = sum_sq * ratio * ratio + 1.0;
      scale = abs_value;
    } else {
      const double ratio = abs_value / scale;
      sum_sq += ratio * ratio;
    }
  }
  const double norm = scale * std::sqrt(sum_sq);
  if (!std::isfinite(norm)) return std::nullopt;
  return norm;
}

/** Compute the closed-shell restricted spatial-orbital T1 diagnostic. */
inline std::optional<T1Diagnostic> compute_restricted_t1_diagnostic(
    std::size_t active_occ, std::span<const double> t1) noexcept {
  if (active_occ == 0) return std::nullopt;
  const auto norm = frobenius_norm(t1);
  if (!norm) return std::nullopt;
  const std::uint64_t n_corr = static_cast<std::uint64_t>(active_occ) * 2U;
  const double t1_diag = *norm / std::sqrt(static_cast<double>(n_corr));
  if (!std::isfinite(t1_diag)) return std::nullopt;
  return T1Diagnostic{false, n_corr, *norm, t1_diag, 0.0, 0.0};
}

/** Compute the open-shell unrestricted spin-orbital T1 diagnostic. */
inline std::optional<T1Diagnostic> compute_unrestricted_t1_diagnostic(
    std::size_t active_alpha, std::size_t active_beta, std::span<const double> t1_alpha,
    std::span<const double> t1_beta) noexcept {
  const std::uint64_t n_corr =
      static_cast<std::uint64_t>(active_alpha) + static_cast<std::uint64_t>(active_beta);
  if (n_corr == 0) return std::nullopt;
  const auto alpha_norm = frobenius_norm(t1_alpha);
  const auto beta_norm = frobenius_norm(t1_beta);
  if (!alpha_norm || !beta_norm) return std::nullopt;
  const double spin_norm = std::hypot(*alpha_norm, *beta_norm);
  const double t1_diag = spin_norm / std::sqrt(2.0 * static_cast<double>(n_corr));
  if (!std::isfinite(spin_norm) || !std::isfinite(t1_diag)) return std::nullopt;
  return T1Diagnostic{true, n_corr, spin_norm, t1_diag, *alpha_norm, *beta_norm};
}

/** Convert symmetry-paired spin-block norms into the restricted spatial convention.
 *
 * Used when a closed-shell restricted method (such as CPU DF-RCCSD(T)) executes
 * through the spin-blocked unrestricted DF engine with identical alpha/beta
 * orbitals and amplitudes, so CPU and CUDA restricted paths publish identical
 * spatial-orbital ||t1||_F, N_corr, and T1 values.
 */
inline std::optional<T1Diagnostic> compute_restricted_from_spin_blocks(
    std::size_t active_alpha, std::size_t active_beta, double t1_alpha_norm,
    double t1_beta_norm) noexcept {
  if (active_alpha == 0 || active_alpha != active_beta) return std::nullopt;
  if (!std::isfinite(t1_alpha_norm) || !std::isfinite(t1_beta_norm)) return std::nullopt;
  const std::uint64_t n_corr = static_cast<std::uint64_t>(active_alpha) * 2U;
  const double spatial_norm = std::hypot(t1_alpha_norm, t1_beta_norm) / std::sqrt(2.0);
  const double t1_diag = spatial_norm / std::sqrt(static_cast<double>(n_corr));
  if (!std::isfinite(spatial_norm) || !std::isfinite(t1_diag)) return std::nullopt;
  return T1Diagnostic{false, n_corr, spatial_norm, t1_diag, 0.0, 0.0};
}

}  // namespace generativeqc::cc
