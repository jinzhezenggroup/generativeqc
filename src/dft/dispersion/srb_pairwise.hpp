// Copyright (C) 2026 GenerativeQC contributors
// SPDX-License-Identifier: MPL-2.0
//
// Parameterizable pairwise Short-Range Basis (SRB) correction with optional
// effective-valence-charge scaling:
//
//   E_SRB = -sum_{m=1}^{M} s_m * sum_{A < B} (Z_eff_A * Z_eff_B)^z_exp
//                                            * exp(-eta_m * (R_AB / R0_AB)^r_exp)
//
// where R0_AB = R_cov(Z_A) + R_cov(Z_B) uses Pyykko & Atsumi (2009) single-bond
// covalent radii for elements H-Rn (Z = 1..86) and Z_eff_A = Z_A - n_ecp_A.
// Provides exact energy (Eh), analytic nuclear gradient (dE/dR in Eh/bohr), and
// symmetric analytic nuclear Hessian (d^2E/dR_i dR_j in Eh/bohr^2).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace generativeqc::dft::dispersion {

enum class SrbStatus : std::int32_t {
  success = 0,
  invalid_argument = 1,
  unsupported_element = 2,
  coincident_atoms = 3,
  numerical_failure = 4,
};

struct SrbScaleTerm {
  double eta = 0.0;
  double weight = 0.0;
};

struct SrbPairwiseOptions {
  double z_exponent = 1.5;
  double r_exponent = 1.5;
  bool use_def2_ecp_default_cores = true;
};

inline constexpr double kSrbPairwiseAngstromToBohr = 1.8897261246257702;

// Pyykko & Atsumi (Chem. Eur. J. 2009, 15, 186) single-bond covalent radii
// (Angstrom) for H-Rn (Z = 1..86).
inline constexpr double kSrbPairwiseCovalentRadiusAng[87] = {
    -1.0,                                                        // 0 (invalid)
    0.32, 0.46,                                                  // H, He (1..2)
    1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,              // Li..Ne (3..10)
    1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96,              // Na..Ar (11..18)
    1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10,  // K..Ni (19..28)
    1.12, 1.18, 1.24, 1.21, 1.21, 1.16, 1.14, 1.17,              // Cu..Kr (29..36)
    2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20,  // Rb..Pd (37..46)
    1.28, 1.36, 1.42, 1.40, 1.40, 1.36, 1.33, 1.31,              // Ag..Xe (47..54)
    2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68, 1.69,  // Cs..Gd (55..64)
    1.68, 1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37,  // Tb..W  (65..74)
    1.31, 1.29, 1.22, 1.23, 1.24, 1.33, 1.44, 1.44, 1.51, 1.45,  // Re..Po (75..84)
    1.47, 1.42,                                                  // At..Rn (85..86)
};

// Returns Pyykko single-bond covalent radius in Bohr for H-Rn (Z = 1..86), or <= 0.0 outside.
inline constexpr double srb_covalent_radius_bohr(std::int32_t atomic_number) noexcept {
  if (atomic_number < 1 || atomic_number > 86) return -1.0;
  return kSrbPairwiseCovalentRadiusAng[atomic_number] * kSrbPairwiseAngstromToBohr;
}

// Default Karlsruhe def2-ECP core electron count (0 for all-electron Z <= 36).
inline constexpr std::int32_t srb_def2_ecp_core_electrons(std::int32_t atomic_number) noexcept {
  if (atomic_number < 1 || atomic_number > 86) return -1;
  if (atomic_number <= 36) return 0;
  if (atomic_number <= 54) return 28;  // Rb-Xe: [Ar] 3d10 core
  if (atomic_number <= 56) return 46;  // Cs-Ba: [Kr] 4d10 core
  if (atomic_number <= 71) return 28;  // La-Lu: def2-ECP 28-electron core
  return 60;                           // Hf-Rn: [Kr] 4d10 4f14 core
}

// Effective valence nuclear charge Z_eff = Z - n_ecp for pairwise SRB scaling.
// Uses explicit ecp_core when > 0; otherwise uses canonical def2-ECP core count
// when use_def2_ecp_default_cores is enabled, or 0 for all-electron scaling.
inline constexpr double srb_effective_nuclear_charge(
    std::int32_t atomic_number, std::int32_t ecp_core = 0,
    bool use_def2_ecp_default_cores = true) noexcept {
  if (atomic_number < 1 || atomic_number > 86 || ecp_core < 0) return -1.0;
  const std::int32_t n_ecp =
      ecp_core > 0 ? ecp_core
                   : (use_def2_ecp_default_cores ? srb_def2_ecp_core_electrons(atomic_number) : 0);
  if (n_ecp < 0 || n_ecp >= atomic_number) return -1.0;
  return static_cast<double>(atomic_number - n_ecp);
}

inline constexpr bool srb_supports_element(std::int32_t atomic_number) noexcept {
  return srb_covalent_radius_bohr(atomic_number) > 0.0;
}

/** Evaluate parameterizable pairwise SRB energy (Eh), optional nuclear gradient
 *  (dE/dR in Eh/bohr, length 3*n_atoms), and optional symmetric nuclear Hessian
 *  (d^2E/dR_p dR_q in Eh/bohr^2, row-major length (3*n_atoms)^2).
 *  Coordinates are in Bohr. Optional ecp_cores supplies per-atom removed core
 *  electron counts (0 uses the default policy in options). */
inline SrbStatus evaluate_srb_pairwise(std::size_t n_atoms, const std::int32_t* atomic_numbers,
                                       const double* coords_bohr, std::size_t n_terms,
                                       const SrbScaleTerm* terms, const SrbPairwiseOptions& options,
                                       double* energy_out, double* gradient_out = nullptr,
                                       double* hessian_out = nullptr,
                                       const std::int32_t* ecp_cores = nullptr) noexcept {
  if (!energy_out || (n_atoms > 0 && (!atomic_numbers || !coords_bohr)) ||
      (n_terms > 0 && !terms) || !std::isfinite(options.z_exponent) ||
      !std::isfinite(options.r_exponent) || !(options.r_exponent > 0.0))
    return SrbStatus::invalid_argument;

  for (std::size_t m = 0; m < n_terms; ++m) {
    if (!std::isfinite(terms[m].eta) || !std::isfinite(terms[m].weight) || !(terms[m].eta > 0.0))
      return SrbStatus::invalid_argument;
  }

  *energy_out = 0.0;
  const std::size_t ndof = 3 * n_atoms;
  if (gradient_out) {
    for (std::size_t i = 0; i < ndof; ++i) gradient_out[i] = 0.0;
  }
  if (hessian_out) {
    for (std::size_t i = 0; i < ndof * ndof; ++i) hessian_out[i] = 0.0;
  }

  for (std::size_t a = 0; a < n_atoms; ++a) {
    if (!srb_supports_element(atomic_numbers[a])) return SrbStatus::unsupported_element;
    const double za = srb_effective_nuclear_charge(atomic_numbers[a], ecp_cores ? ecp_cores[a] : 0,
                                                   options.use_def2_ecp_default_cores);
    if (!(za > 0.0)) return SrbStatus::invalid_argument;
    for (std::size_t k = 0; k < 3; ++k) {
      if (!std::isfinite(coords_bohr[3 * a + k])) return SrbStatus::numerical_failure;
    }
  }

  const double gamma = options.r_exponent;
  double total_e = 0.0;
  for (std::size_t a = 0; a < n_atoms; ++a) {
    const double rcov_a = srb_covalent_radius_bohr(atomic_numbers[a]);
    const double za = srb_effective_nuclear_charge(atomic_numbers[a], ecp_cores ? ecp_cores[a] : 0,
                                                   options.use_def2_ecp_default_cores);
    for (std::size_t b = a + 1; b < n_atoms; ++b) {
      const double rcov_b = srb_covalent_radius_bohr(atomic_numbers[b]);
      const double r0 = rcov_a + rcov_b;
      const double zb = srb_effective_nuclear_charge(
          atomic_numbers[b], ecp_cores ? ecp_cores[b] : 0, options.use_def2_ecp_default_cores);
      const double z_pref = std::pow(za * zb, options.z_exponent);

      const double d[3] = {
          coords_bohr[3 * a + 0] - coords_bohr[3 * b + 0],
          coords_bohr[3 * a + 1] - coords_bohr[3 * b + 1],
          coords_bohr[3 * a + 2] - coords_bohr[3 * b + 2],
      };
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (r2 < 1.0e-18) return SrbStatus::coincident_atoms;
      const double r = std::sqrt(r2);
      const double inv_r = 1.0 / r;
      const double u = r / r0;
      const double u_gamma = std::pow(u, gamma);

      // For each term e_m(r) = -s_m * (Z_eff_a Z_eff_b)^z_exp * exp(-eta_m * u^gamma):
      //   k_m(r)   = gamma * eta_m * u^gamma / r
      //   e'_m(r)  = -e_m * k_m
      //   e''_m(r) =  e'_m * ((gamma - 1) / r - k_m)
      // In Cartesian coordinates:
      //   grad_a   = (e'/r) * d
      //   H_aa,ij  = (e'/r) * delta_ij + ((e'' - e'/r) / r^2) * d_i * d_j
      double pair_de_dr = 0.0;
      double pair_d2e_dr2 = 0.0;
      for (std::size_t m = 0; m < n_terms; ++m) {
        const double arg = -terms[m].eta * u_gamma;
        if (arg < -700.0) continue;
        const double e_m = -terms[m].weight * z_pref * std::exp(arg);
        const double k_m = gamma * terms[m].eta * u_gamma * inv_r;
        const double de_m = -e_m * k_m;
        const double d2e_m = de_m * ((gamma - 1.0) * inv_r - k_m);
        total_e += e_m;
        pair_de_dr += de_m;
        pair_d2e_dr2 += d2e_m;
      }

      const double c1 = pair_de_dr * inv_r;
      const double c2 = (pair_d2e_dr2 - c1) * inv_r * inv_r;
      if (gradient_out) {
        for (std::size_t k = 0; k < 3; ++k) {
          const double g = c1 * d[k];
          gradient_out[3 * a + k] += g;
          gradient_out[3 * b + k] -= g;
        }
      }
      if (hessian_out) {
        for (std::size_t i = 0; i < 3; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            const double hij = (i == j ? c1 : 0.0) + c2 * d[i] * d[j];
            const std::size_t ai = 3 * a + i;
            const std::size_t aj = 3 * a + j;
            const std::size_t bi = 3 * b + i;
            const std::size_t bj = 3 * b + j;
            hessian_out[ai * ndof + aj] += hij;
            hessian_out[bi * ndof + bj] += hij;
            hessian_out[ai * ndof + bj] -= hij;
            hessian_out[bi * ndof + aj] -= hij;
          }
        }
      }
    }
  }
  if (!std::isfinite(total_e)) return SrbStatus::numerical_failure;
  *energy_out = total_e;
  return SrbStatus::success;
}

}  // namespace generativeqc::dft::dispersion
