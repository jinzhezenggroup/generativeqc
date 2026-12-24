// Copyright (C) 2026 GenerativeQC contributors
// SPDX-License-Identifier: MPL-2.0
//
// Exact valence-count single-scale Short-Range Basis (1-SRB, z_mode="z_val",
// z_exp=1) pairwise correction for GQC-Rxn-3c (v1.3):
//
//   E_SRB = -s_1 * sum_{A < B} (Z_val_A * Z_val_B) * exp(-eta_1 * (R_AB / R0_AB)^(3/2))
//
// where Z_val_A is the monotonic periodic-table valence electron count across
// the 72 Karlsruhe def2-ECP elements H-La (Z = 1..57) and Hf-Rn (Z = 72..86).
// 4f lanthanides Ce-Lu (Z = 58..71) are explicitly rejected to guard against
// silent def2-ECP omission. Matches gqc_rxn.rxn3c_model.srb_energy_and_forces
// bit-for-bit, providing energy (Eh), exact analytic nuclear gradient
// (dE/dR in Eh/bohr), and exact analytic nuclear Hessian (d^2E/dR_i dR_j in Eh/bohr^2).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define GQC_SRB_HOST_DEVICE __host__ __device__
#else
#define GQC_SRB_HOST_DEVICE
#endif

namespace generativeqc::dft::dispersion {

enum class SRBStatus : std::int32_t {
  success = 0,
  invalid_argument = 1,
  unsupported_element = 2,
  coincident_atoms = 3,
  numerical_failure = 4,
};

struct GqcRxn3cSrbScale {
  double eta;
  double weight;
};

// Frozen 16-parameter GQC-Rxn-3c v1.3 exact rational 1-SRB parameter
// (eta = 9/2, s_1 = 5171/523000, z_exp = 1.0, z_mode = "z_val").
inline constexpr double kGqcRxn3cSrbEta = 9.0 / 2.0;
inline constexpr double kGqcRxn3cSrbWeight = 5171.0 / 523000.0;
inline constexpr GqcRxn3cSrbScale kGqcRxn3cSrbScales[1] = {
    {kGqcRxn3cSrbEta, kGqcRxn3cSrbWeight},
};

inline constexpr double kSrbAngstromToBohr = 1.8897261246257702;

// Pyykko & Atsumi (Chem. Eur. J. 2009, 15, 186) single-bond covalent radii (Angstrom)
// for H-Rn (Z = 1..86). 4f lanthanides Ce-Lu (Z = 58..71) are rejected by
// gqc_rxn3c_supports_element below.
inline constexpr double kGqcRxn3cCovalentRadiusAng[87] = {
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

// Returns true iff atomic_number belongs to the 72 Karlsruhe def2-ECP elements:
// H-La (Z = 1..57) and Hf-Rn (Z = 72..86). Explicitly rejects 4f lanthanides
// Ce-Lu (Z = 58..71).
GQC_SRB_HOST_DEVICE inline constexpr bool gqc_rxn3c_supports_element(
    std::int32_t atomic_number) noexcept {
  return (atomic_number >= 1 && atomic_number <= 57) ||
         (atomic_number >= 72 && atomic_number <= 86);
}

// Returns Pyykko single-bond covalent radius in Bohr for supported elements, or <= 0.0 outside.
GQC_SRB_HOST_DEVICE inline constexpr double gqc_rxn3c_covalent_radius_bohr(
    std::int32_t atomic_number) noexcept {
  if (!gqc_rxn3c_supports_element(atomic_number)) return -1.0;
  // Function-local constexpr table works identically in host C++ and CUDA __device__ code.
  constexpr double kRadiiAng[87] = {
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
  return kRadiiAng[atomic_number] * kSrbAngstromToBohr;
}

// Monotonic periodic-table valence electron count Z_val for the 72 supported
// elements H-La (1..57) and Hf-Rn (72..86), matching
// gqc_rxn.rxn3c_model.valence_electron_count bit-for-bit:
//   - Main-group elements take group valence 1..8 (e.g. F/Cl/Br/I = 7).
//   - d-block transition metals take 3..12 (e.g. Ni/Pd/Pt = 10).
//   - La (Z=57) takes 3.
// Returns <= 0.0 for unsupported elements (including Ce-Lu, Z = 58..71).
GQC_SRB_HOST_DEVICE inline constexpr double gqc_rxn3c_valence_electron_count(
    std::int32_t atomic_number) noexcept {
  if (!gqc_rxn3c_supports_element(atomic_number)) return -1.0;
  if (atomic_number <= 2) return static_cast<double>(atomic_number);
  if (atomic_number <= 10) return static_cast<double>(atomic_number - 2);
  if (atomic_number <= 18) return static_cast<double>(atomic_number - 10);
  if (atomic_number <= 30) return static_cast<double>(atomic_number - 18);
  if (atomic_number <= 36) return static_cast<double>(atomic_number - 28);
  if (atomic_number <= 48) return static_cast<double>(atomic_number - 36);
  if (atomic_number <= 54) return static_cast<double>(atomic_number - 46);
  if (atomic_number <= 56) return static_cast<double>(atomic_number - 54);
  if (atomic_number == 57) return 3.0;
  if (atomic_number <= 80) return static_cast<double>(atomic_number - 68);
  return static_cast<double>(atomic_number - 78);
}

/** Evaluate exact GQC-Rxn-3c v1.3 valence-count 1-SRB energy (Eh), optional
 *  nuclear gradient (dE/dR in Eh/bohr, length 3*n_atoms), and optional
 *  symmetric nuclear Hessian (d^2E/dR_p dR_q in Eh/bohr^2, row-major length
 *  (3*n_atoms)^2). Coordinates are in Bohr. */
inline SRBStatus evaluate_gqc_rxn3c_srb(std::size_t n_atoms, const std::int32_t* atomic_numbers,
                                        const double* coords_bohr, double* energy_out,
                                        double* gradient_out = nullptr,
                                        double* hessian_out = nullptr) noexcept {
  if (!energy_out || (n_atoms > 0 && (!atomic_numbers || !coords_bohr)))
    return SRBStatus::invalid_argument;

  *energy_out = 0.0;
  const std::size_t ndof = 3 * n_atoms;
  if (gradient_out) {
    for (std::size_t i = 0; i < ndof; ++i) gradient_out[i] = 0.0;
  }
  if (hessian_out) {
    for (std::size_t i = 0; i < ndof * ndof; ++i) hessian_out[i] = 0.0;
  }

  for (std::size_t a = 0; a < n_atoms; ++a) {
    if (!gqc_rxn3c_supports_element(atomic_numbers[a])) return SRBStatus::unsupported_element;
    for (std::size_t k = 0; k < 3; ++k) {
      if (!std::isfinite(coords_bohr[3 * a + k])) return SRBStatus::numerical_failure;
    }
  }

  double total_e = 0.0;
  for (std::size_t a = 0; a < n_atoms; ++a) {
    const double rcov_a = gqc_rxn3c_covalent_radius_bohr(atomic_numbers[a]);
    const double za = gqc_rxn3c_valence_electron_count(atomic_numbers[a]);
    if (!(za > 0.0)) return SRBStatus::invalid_argument;
    for (std::size_t b = a + 1; b < n_atoms; ++b) {
      const double rcov_b = gqc_rxn3c_covalent_radius_bohr(atomic_numbers[b]);
      const double r0 = rcov_a + rcov_b;
      const double zb = gqc_rxn3c_valence_electron_count(atomic_numbers[b]);
      if (!(zb > 0.0)) return SRBStatus::invalid_argument;
      const double z_pref = za * zb;  // (Z_val_a * Z_val_b)^1.0

      const double d[3] = {
          coords_bohr[3 * a + 0] - coords_bohr[3 * b + 0],
          coords_bohr[3 * a + 1] - coords_bohr[3 * b + 1],
          coords_bohr[3 * a + 2] - coords_bohr[3 * b + 2],
      };
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (r2 < 1.0e-18) return SRBStatus::coincident_atoms;
      const double r = std::sqrt(r2);
      const double inv_r = 1.0 / r;
      const double u = r / r0;
      const double sqrt_u = std::sqrt(u);
      const double u_32 = u * sqrt_u;  // u^(3/2)

      // For each term e_m(r) = -s_m * (Z_val_a Z_val_b) * exp(-eta_m * u^(3/2)):
      //   e'_m(r)  = -e_m * (1.5 * eta_m * sqrt(u) / r0)
      //   e''_m(r) =  e'_m * (0.5 / r - 1.5 * eta_m * sqrt(u) / r0)
      // In Cartesian coords:
      //   grad_a   = (e'/r) * d
      //   H_aa,ij  = (e'/r) * delta_ij + ((e'' - e'/r) / r^2) * d_i * d_j
      double pair_de_dr = 0.0;
      double pair_d2e_dr2 = 0.0;
      for (const auto& sc : kGqcRxn3cSrbScales) {
        const double arg = -sc.eta * u_32;
        if (arg < -700.0) continue;
        const double e_m = -sc.weight * z_pref * std::exp(arg);
        const double k_m = (1.5 * sc.eta * sqrt_u) / r0;
        const double de_m = -e_m * k_m;
        const double d2e_m = de_m * (0.5 * inv_r - k_m);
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
            const std::size_t ai = 3 * a + i, aj = 3 * a + j;
            const std::size_t bi = 3 * b + i, bj = 3 * b + j;
            hessian_out[ai * ndof + aj] += hij;
            hessian_out[bi * ndof + bj] += hij;
            hessian_out[ai * ndof + bj] -= hij;
            hessian_out[bi * ndof + aj] -= hij;
          }
        }
      }
    }
  }
  if (!std::isfinite(total_e)) return SRBStatus::numerical_failure;
  *energy_out = total_e;
  return SRBStatus::success;
}

}  // namespace generativeqc::dft::dispersion
