#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "electronic_properties.hpp"
#include "integrals/s_integrals.hpp"
#include "runtime/web_threads.hpp"
#include "scf/reference/linalg.hpp"

namespace web_multiwfn {

inline constexpr double kBohrToAngstrom = 0.529177210903;
inline constexpr double kAngstromToBohr = 1.0 / kBohrToAngstrom;
inline constexpr double kHartreeToEv = 27.211386245988;
inline constexpr double kHartreeToKcalMol = 627.5094740631;
inline constexpr double kAuDipoleToDebye = web_properties::kAuDipoleToDebye;

// --- Element radii tables (Angstrom) ---

/** Covalent radii (Cordero et al., Dalton Trans. 2008) in Angstrom for Z = 1..54+. */
inline double covalent_radius_angstrom(int z) noexcept {
  static constexpr double kCov[] = {
      1.50, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
      1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26,
      1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64,
      1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40};
  if (z >= 1 && z < static_cast<int>(std::size(kCov))) return kCov[z];
  return 1.50;
}

/** Bondi/Mantina van der Waals radii in Angstrom for CHELPG/RESP cavity construction. */
inline double vdw_radius_angstrom(int z) noexcept {
  static constexpr double kVdw[] = {
      1.70, 1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, 2.27, 1.73, 1.84,
      2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 2.31, 2.11, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
      1.63, 1.40, 1.39, 1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49, 2.00, 2.00, 2.00,
      2.00, 2.00, 2.00, 2.00, 1.63, 1.72, 1.58, 1.93, 2.17, 2.06, 2.06, 1.98, 2.16};
  if (z >= 1 && z < static_cast<int>(std::size(kVdw))) return kVdw[z];
  return 1.90;
}

// --- Spherically-averaged atomic promolecular radial density (Clementi-Raimondi + Slater) ---

struct AtomicRadialShell {
  int n{};        // principal quantum number (1..6)
  double occ{};   // electron occupation in this shell
  double zeta{};  // Slater exponent (Bohr^-1)
  double norm{};  // occ * (2*zeta)^(2n+1) / (4*pi * (2n)!)
};

struct AtomicPromolecularModel {
  std::vector<AtomicRadialShell> shells;
};

inline double factorial_int(int m) noexcept {
  double f = 1.0;
  for (int i = 2; i <= m; ++i) f *= static_cast<double>(i);
  return f;
}

/** Construct an exact-integral (int rho_A^0 d^3r = Z_A) spherically-averaged promolecular
 * atomic density model using Clementi-Raimondi (JCP 1963) single-zeta HF exponents for Z=1..36
 * and Slater screening rules for heavier elements. */
inline AtomicPromolecularModel build_atomic_promolecular(int z) {
  AtomicPromolecularModel model;
  auto add_shell = [&](int n, double occ, double zeta) {
    if (occ <= 0.0 || zeta <= 0.0) return;
    const double norm =
        occ * std::pow(2.0 * zeta, 2 * n + 1) / (4.0 * std::numbers::pi * factorial_int(2 * n));
    model.shells.push_back({n, occ, zeta, norm});
  };

  // Clementi & Raimondi (1963) single-zeta HF orbital exponents for Z = 1..36 (s, p, d shells).
  struct CrEntry {
    double s1, s2, p2, s3, p3, d3, s4, p4;
    double o1s, o2s, o2p, o3s, o3p, o3d, o4s, o4p;
  };
  static constexpr CrEntry kCr[37] = {
      {},
      {1.0000, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},                                   // H
      {1.6875, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0},                                   // He
      {2.6906, 0.6396, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0},                              // Li
      {3.6848, 0.9560, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0},                              // Be
      {4.6795, 1.2881, 1.2107, 0, 0, 0, 0, 0, 2, 2, 1, 0, 0, 0, 0, 0},                         // B
      {5.6727, 1.6083, 1.5679, 0, 0, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0},                         // C
      {6.6651, 1.9237, 1.9170, 0, 0, 0, 0, 0, 2, 2, 3, 0, 0, 0, 0, 0},                         // N
      {7.6579, 2.2458, 2.2266, 0, 0, 0, 0, 0, 2, 2, 4, 0, 0, 0, 0, 0},                         // O
      {8.6501, 2.5638, 2.5500, 0, 0, 0, 0, 0, 2, 2, 5, 0, 0, 0, 0, 0},                         // F
      {9.6421, 2.8792, 2.8792, 0, 0, 0, 0, 0, 2, 2, 6, 0, 0, 0, 0, 0},                         // Ne
      {10.6259, 3.2857, 3.4009, 0.8358, 0, 0, 0, 0, 2, 2, 6, 1, 0, 0, 0, 0},                   // Na
      {11.6089, 3.6960, 3.9129, 1.1025, 0, 0, 0, 0, 2, 2, 6, 2, 0, 0, 0, 0},                   // Mg
      {12.5910, 4.1068, 4.4817, 1.3724, 1.3552, 0, 0, 0, 2, 2, 6, 2, 1, 0, 0, 0},              // Al
      {13.5745, 4.5100, 4.9725, 1.6344, 1.4284, 0, 0, 0, 2, 2, 6, 2, 2, 0, 0, 0},              // Si
      {14.5578, 4.9125, 5.4806, 1.8806, 1.6288, 0, 0, 0, 2, 2, 6, 2, 3, 0, 0, 0},              // P
      {15.5409, 5.3144, 5.9885, 2.1223, 1.8273, 0, 0, 0, 2, 2, 6, 2, 4, 0, 0, 0},              // S
      {16.5239, 5.7152, 6.4966, 2.3561, 2.0387, 0, 0, 0, 2, 2, 6, 2, 5, 0, 0, 0},              // Cl
      {17.5075, 6.1152, 7.0041, 2.5856, 2.2547, 0, 0, 0, 2, 2, 6, 2, 6, 0, 0, 0},              // Ar
      {18.4895, 6.5031, 7.5136, 2.8933, 2.5752, 0, 0.8738, 0, 2, 2, 6, 2, 6, 0, 1, 0},         // K
      {19.4730, 6.8882, 8.0207, 3.2005, 2.8861, 0, 1.0995, 0, 2, 2, 6, 2, 6, 0, 2, 0},         // Ca
      {20.4566, 7.2868, 8.5273, 3.4466, 3.1351, 2.3733, 1.1581, 0, 2, 2, 6, 2, 6, 1, 2, 0},    // Sc
      {21.4409, 7.6883, 9.0324, 3.6777, 3.3679, 2.7138, 1.2042, 0, 2, 2, 6, 2, 6, 2, 2, 0},    // Ti
      {22.4256, 8.0907, 9.5364, 3.9031, 3.5950, 2.9943, 1.2453, 0, 2, 2, 6, 2, 6, 3, 2, 0},    // V
      {23.4138, 8.4919, 10.0376, 4.1226, 3.8220, 3.2522, 1.2833, 0, 2, 2, 6, 2, 6, 5, 1, 0},   // Cr
      {24.3957, 8.8969, 10.5420, 4.3393, 4.0364, 3.5094, 1.3208, 0, 2, 2, 6, 2, 6, 5, 2, 0},   // Mn
      {25.3810, 9.2995, 11.0444, 4.5587, 4.2593, 3.7266, 1.3585, 0, 2, 2, 6, 2, 6, 6, 2, 0},   // Fe
      {26.3668, 9.7025, 11.5462, 4.7741, 4.4782, 3.9518, 1.3941, 0, 2, 2, 6, 2, 6, 7, 2, 0},   // Co
      {27.3526, 10.1063, 12.0476, 4.9870, 4.6950, 4.1765, 1.4277, 0, 2, 2, 6, 2, 6, 8, 2, 0},  // Ni
      {28.3386, 10.5099, 12.5485, 5.1981, 4.9102, 4.4002, 1.4606, 0, 2, 2, 6, 2, 6, 10, 1,
       0},  // Cu
      {29.3245, 10.9140, 13.0490, 5.4064, 5.1231, 4.6261, 1.4913, 0, 2, 2, 6, 2, 6, 10, 2,
       0},  // Zn
      {30.3094, 11.2995, 13.5454, 5.6654, 5.4012, 5.0311, 1.7667, 1.5554, 2, 2, 6, 2, 6, 10, 2,
       1},  // Ga
      {31.2937, 11.6824, 14.0411, 5.9299, 5.6712, 5.4171, 2.0109, 1.6951, 2, 2, 6, 2, 6, 10, 2,
       2},  // Ge
      {32.2783, 12.0656, 14.5364, 6.1985, 5.9499, 5.7928, 2.2360, 1.8623, 2, 2, 6, 2, 6, 10, 2,
       3},  // As
      {33.2622, 12.4442, 15.0326, 6.4678, 6.2350, 6.1590, 2.4394, 2.0718, 2, 2, 6, 2, 6, 10, 2,
       4},  // Se
      {34.2471, 12.8217, 15.5282, 6.7395, 6.5236, 6.5197, 2.6382, 2.2570, 2, 2, 6, 2, 6, 10, 2,
       5},  // Br
      {35.2316, 13.1990, 16.0235, 7.0109, 6.8114, 6.8753, 2.8289, 2.4423, 2, 2, 6, 2, 6, 10, 2,
       6},  // Kr
  };

  if (z >= 1 && z <= 36) {
    const auto& e = kCr[z];
    add_shell(1, e.o1s, e.s1);
    add_shell(2, e.o2s, e.s2);
    add_shell(2, e.o2p, e.p2);
    add_shell(3, e.o3s, e.s3);
    add_shell(3, e.o3p, e.p3);
    add_shell(3, e.o3d, e.d3);
    add_shell(4, e.o4s, e.s4);
    add_shell(4, e.o4p, e.p4);
    return model;
  }

  // Fallback for Z > 36: Slater screening shell model preserving exact int rho_A^0 d^3r = Z.
  int rem = std::max(1, z);
  const int caps[] = {2, 8, 18, 18, 32, 32};
  double inner = 0.0;
  for (int idx = 0; idx < 6 && rem > 0; ++idx) {
    const int n = idx + 1;
    const int occ = std::min(rem, caps[idx]);
    const double shield = inner * 0.85 + std::max(0, occ - 1) * 0.35;
    const double z_eff = std::max(1.0, static_cast<double>(z) - shield);
    const double n_eff = (n <= 3) ? static_cast<double>(n) : (n == 4 ? 3.7 : (n == 5 ? 4.0 : 4.2));
    add_shell(n, static_cast<double>(occ), z_eff / n_eff);
    inner += static_cast<double>(occ);
    rem -= occ;
  }
  return model;
}

/** Evaluate promolecular atomic radial density rho_A^0(r) and radial derivative d(rho_A^0)/dr
 * at radius r (Bohr). Safe at r = 0 without division by zero. */
inline void eval_promolecular_radial(const AtomicPromolecularModel& model, double r, double& rho,
                                     double& drho_dr) noexcept {
  rho = 0.0;
  drho_dr = 0.0;
  for (const auto& sh : model.shells) {
    const double arg = 2.0 * sh.zeta * r;
    if (arg > 65.0) continue;
    const double exp_term = std::exp(-arg);
    const int p = 2 * sh.n - 2;  // 0 for n=1, 2 for n=2, 4 for n=3, ...
    if (p == 0) {
      const double val = sh.norm * exp_term;
      rho += val;
      drho_dr += -2.0 * sh.zeta * val;
    } else {
      const double r_pm1 = std::pow(r, p - 1);
      const double r_p = r_pm1 * r;
      const double term = sh.norm * exp_term;
      rho += term * r_p;
      drho_dr += term * (static_cast<double>(p) * r_pm1 - 2.0 * sh.zeta * r_p);
    }
  }
}

// ============================================================================
// MODULE 1: Exact Mayer & Wiberg/Lowdin Bond Orders + Atomic Valences
// ============================================================================

struct BondOrderPair {
  std::size_t a{};
  std::size_t b{};
  double mayer{};
  double wiberg{};
  double distance_angstrom{};
};

struct AtomValenceEntry {
  std::size_t atom_index{};
  int atomic_number{};
  double mayer_valence{};
  double wiberg_valence{};
  double free_valence{};
};

struct BondOrdersResult {
  bool unrestricted{false};
  std::vector<BondOrderPair> pairs;
  std::vector<AtomValenceEntry> atoms;
};

struct WeightedMoFactors {
  Eigen::MatrixXd c_a;  // columns pre-scaled by sqrt(occupation weight)
  Eigen::MatrixXd c_b;  // non-empty only for unrestricted (2 spin channels)
};

/** Build occupation-weighted MO coefficient factors so sum_k |psi_k(r)|^2
 * reproduces exact rho(r), grad rho(r), hess rho(r), and G(r) across closed-shell,
 * unrestricted, and fractional-occupation natural-orbital (CASSCF 1-RDM) states. */
inline WeightedMoFactors build_weighted_mo_factors(
    std::size_t nao, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const double> fractional_occupations = {}) {
  WeightedMoFactors out;
  const auto n = static_cast<Eigen::Index>(nao);
  if (channels.size() == 1 && fractional_occupations.size() == nao) {
    std::vector<std::size_t> active;
    active.reserve(nao);
    for (std::size_t mo = 0; mo < nao; ++mo) {
      if (fractional_occupations[mo] > 1e-14) active.push_back(mo);
    }
    out.c_a.resize(n, static_cast<Eigen::Index>(active.size()));
    for (std::size_t idx = 0; idx < active.size(); ++idx) {
      const std::size_t mo = active[idx];
      const double scale = std::sqrt(fractional_occupations[mo]);
      for (std::size_t ao = 0; ao < nao; ++ao)
        out.c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(idx)) =
            scale * channels[0].vectors[ao * nao + mo];
    }
    return out;
  }
  const bool restricted = channels.size() == 1;
  const std::size_t nocc_a = occupied[0];
  const double scale_a = restricted ? std::sqrt(2.0) : 1.0;
  out.c_a.resize(n, static_cast<Eigen::Index>(nocc_a));
  for (std::size_t ao = 0; ao < nao; ++ao)
    for (std::size_t mo = 0; mo < nocc_a; ++mo)
      out.c_a(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
          scale_a * channels[0].vectors[ao * nao + mo];
  if (!restricted && channels.size() > 1 && occupied.size() > 1) {
    const std::size_t nocc_b = occupied[1];
    out.c_b.resize(n, static_cast<Eigen::Index>(nocc_b));
    for (std::size_t ao = 0; ao < nao; ++ao)
      for (std::size_t mo = 0; mo < nocc_b; ++mo)
        out.c_b(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
            channels[1].vectors[ao * nao + mo];
  }
  return out;
}

inline BondOrdersResult compute_bond_orders(
    const generativeqc::core::System& system, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const double> fractional_occupations = {}) {
  if (channels.empty() || occupied.size() != channels.size())
    throw std::invalid_argument("Invalid orbital channels for bond-order analysis.");
  const std::size_t nao = channels[0].values.size();
  const auto owners = web_properties::ao_atom_map(system);
  if (!nao || owners.size() != nao) throw std::invalid_argument("AO basis map mismatch.");

  Eigen::MatrixXd p_alpha, p_beta, p_total, p_spin;
  if (channels.size() == 1 && fractional_occupations.size() == nao) {
    const auto n = static_cast<Eigen::Index>(nao);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c(
        channels[0].vectors.data(), n, n);
    Eigen::VectorXd occ_vec(n);
    for (Eigen::Index k = 0; k < n; ++k)
      occ_vec[k] = fractional_occupations[static_cast<std::size_t>(k)];
    p_total.noalias() = c * occ_vec.asDiagonal() * c.transpose();
    p_alpha = 0.5 * p_total;
    p_beta = p_alpha;
    p_spin = Eigen::MatrixXd::Zero(n, n);
  } else {
    web_properties::build_density_matrices(occupied, channels, p_alpha, p_beta, p_total, p_spin);
  }

  std::vector<double> s_buf(nao * nao, 0.0);
  generativeqc::integrals::cross_overlap(system, system, s_buf);
  const auto n = static_cast<Eigen::Index>(nao);
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> s_raw(
      s_buf.data(), n, n);
  const Eigen::MatrixXd s_mat = (0.5 * (s_raw + s_raw.transpose())).eval();

  const Eigen::MatrixXd ps_a = p_alpha * s_mat;
  const Eigen::MatrixXd ps_b = p_beta * s_mat;
  const Eigen::MatrixXd ps_spin = ps_a - ps_b;

  // Lowdin orthogonalized densities: P^Low = S^(1/2) P S^(1/2).
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(s_mat);
  if (es.info() != Eigen::Success)
    throw std::runtime_error("Overlap eigendecomposition failed for Wiberg bond orders.");
  const Eigen::VectorXd sqrt_l =
      es.eigenvalues().unaryExpr([](double v) { return v > 0.0 ? std::sqrt(v) : 0.0; });
  const Eigen::MatrixXd s_half =
      es.eigenvectors() * sqrt_l.asDiagonal() * es.eigenvectors().transpose();
  const Eigen::MatrixXd pl_a = s_half * p_alpha * s_half;
  const Eigen::MatrixXd pl_b = s_half * p_beta * s_half;

  const std::size_t natom = system.atoms.size();
  std::vector<std::vector<Eigen::Index>> atom_aos(natom);
  for (std::size_t mu = 0; mu < nao; ++mu)
    atom_aos[owners[mu]].push_back(static_cast<Eigen::Index>(mu));

  BondOrdersResult out;
  out.unrestricted = channels.size() == 2;
  out.atoms.resize(natom);
  for (std::size_t a = 0; a < natom; ++a) {
    out.atoms[a].atom_index = a;
    out.atoms[a].atomic_number = system.atoms[a].atomic_number;
    if (out.unrestricted) {
      double fv = 0.0;
      for (const Eigen::Index mu : atom_aos[a]) {
        for (const Eigen::Index nu : atom_aos[a]) {
          fv += ps_spin(mu, nu) * ps_spin(nu, mu);
        }
      }
      out.atoms[a].free_valence = std::max(0.0, fv);
    }
  }

  for (std::size_t a = 0; a < natom; ++a) {
    for (std::size_t b = a + 1; b < natom; ++b) {
      double mayer = 0.0;
      double wiberg = 0.0;
      for (const Eigen::Index mu : atom_aos[a]) {
        for (const Eigen::Index nu : atom_aos[b]) {
          mayer += 2.0 * (ps_a(mu, nu) * ps_a(nu, mu) + ps_b(mu, nu) * ps_b(nu, mu));
          wiberg += 2.0 * (pl_a(mu, nu) * pl_a(mu, nu) + pl_b(mu, nu) * pl_b(mu, nu));
        }
      }
      out.atoms[a].mayer_valence += mayer;
      out.atoms[b].mayer_valence += mayer;
      out.atoms[a].wiberg_valence += wiberg;
      out.atoms[b].wiberg_valence += wiberg;
      if (std::max(std::abs(mayer), std::abs(wiberg)) >= 0.05) {
        const auto& pa = system.atoms[a].position;
        const auto& pb = system.atoms[b].position;
        const double dist_ang =
            std::hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]) * kBohrToAngstrom;
        out.pairs.push_back({a, b, mayer, wiberg, dist_ang});
      }
    }
  }
  std::ranges::sort(out.pairs, [](const auto& lhs, const auto& rhs) {
    if (lhs.mayer != rhs.mayer) return lhs.mayer > rhs.mayer;
    return std::tie(lhs.a, lhs.b) < std::tie(rhs.a, rhs.b);
  });
  return out;
}

// ============================================================================
// MODULE 2: Advanced Atomic Charges — Hirshfeld, ADCH, CHELPG & RESP
// ============================================================================

struct HirshfeldPopResult {
  std::vector<double> charges;
  std::vector<std::array<double, 3>> atomic_dipoles_au;
  double integrated_electrons{};
};

/** Compute Hirshfeld atomic charges and electronic atomic dipoles on a molecular grid. */
inline HirshfeldPopResult compute_hirshfeld_on_grid(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    const generativeqc::dft::MolecularGrid& grid, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const double> fractional_occupations = {}) {
  const std::size_t nao = basis.nao;
  const std::size_t natom = system.atoms.size();
  const std::size_t npts = grid.point_count();
  const auto factors = build_weighted_mo_factors(nao, occupied, channels, fractional_occupations);
  const auto& c_a = factors.c_a;
  const auto& c_b = factors.c_b;
  const std::size_t ncol_a = static_cast<std::size_t>(c_a.cols());
  const std::size_t ncol_b = static_cast<std::size_t>(c_b.cols());

  std::vector<AtomicPromolecularModel> pro_models(natom);
  std::vector<std::array<double, 3>> atom_pos(natom);
  for (std::size_t a = 0; a < natom; ++a) {
    pro_models[a] = build_atomic_promolecular(system.atoms[a].atomic_number);
    atom_pos[a] = system.atoms[a].position;
  }

  constexpr std::size_t tile = 256;
  const std::size_t ntiles = (npts + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
  std::vector<std::vector<double>> t_pop(nthreads, std::vector<double>(natom, 0.0));
  std::vector<std::vector<std::array<double, 3>>> t_dip(
      nthreads, std::vector<std::array<double, 3>>(natom, {0.0, 0.0, 0.0}));
  const double* pts = grid.points().data();
  const double* wts = grid.weights().data();
  const auto n = static_cast<Eigen::Index>(nao);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::vector<double> aos(tile * nao);
    std::vector<double> pro(natom);
    Eigen::MatrixXd mo_a(tile, static_cast<Eigen::Index>(ncol_a));
    Eigen::MatrixXd mo_b;
    if (ncol_b > 0) mo_b.resize(tile, static_cast<Eigen::Index>(ncol_b));
    auto& loc_pop = t_pop[tid];
    auto& loc_dip = t_dip[tid];

    for (std::size_t t = tid; t < ntiles; t += workers) {
      const std::size_t begin = t * tile;
      const std::size_t count = std::min(tile, npts - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      basis.evaluate(pts + 3 * begin, count, 0, 0, nao, aos.data(), count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          aos.data(), c_idx, n);
      if (ncol_a > 0) mo_a.topRows(c_idx).noalias() = phi * c_a;
      if (ncol_b > 0) mo_b.topRows(c_idx).noalias() = phi * c_b;

      for (Eigen::Index p = 0; p < c_idx; ++p) {
        const std::size_t g = begin + static_cast<std::size_t>(p);
        const double wt = wts[g];
        if (wt == 0.0) continue;
        double rho = ncol_a > 0 ? mo_a.row(p).squaredNorm() : 0.0;
        if (ncol_b > 0) rho += mo_b.row(p).squaredNorm();
        if (rho < 1e-16) continue;

        const double rx = pts[3 * g + 0];
        const double ry = pts[3 * g + 1];
        const double rz = pts[3 * g + 2];
        double pro_sum = 0.0;
        for (std::size_t a = 0; a < natom; ++a) {
          const double r =
              std::hypot(rx - atom_pos[a][0], ry - atom_pos[a][1], rz - atom_pos[a][2]);
          double rval = 0.0, drval = 0.0;
          eval_promolecular_radial(pro_models[a], r, rval, drval);
          pro[a] = rval;
          pro_sum += rval;
        }
        if (pro_sum <= 1e-30) continue;
        const double wrho_inv = (wt * rho) / pro_sum;
        for (std::size_t a = 0; a < natom; ++a) {
          const double wa_wrho = pro[a] * wrho_inv;
          loc_pop[a] += wa_wrho;
          loc_dip[a][0] -= wa_wrho * (rx - atom_pos[a][0]);
          loc_dip[a][1] -= wa_wrho * (ry - atom_pos[a][1]);
          loc_dip[a][2] -= wa_wrho * (rz - atom_pos[a][2]);
        }
      }
    }
  });

  std::vector<double> pops(natom, 0.0);
  std::vector<std::array<double, 3>> dips(natom, {0.0, 0.0, 0.0});
  for (unsigned t = 0; t < nthreads; ++t) {
    for (std::size_t a = 0; a < natom; ++a) {
      pops[a] += t_pop[t][a];
      for (int k = 0; k < 3; ++k) dips[a][k] += t_dip[t][a][k];
    }
  }
  const double sum_pop = std::accumulate(pops.begin(), pops.end(), 0.0);
  double target_elec = 0.0;
  for (const auto& atom : system.atoms) target_elec += static_cast<double>(atom.ionic_charge());
  target_elec -= static_cast<double>(system.charge);

  // Scale tiny quadrature residual (< 1e-5 e) uniformly so sum(q_Hirshfeld) == Q_tot to < 1e-14.
  const double pop_scale = (sum_pop > 1e-12) ? (target_elec / sum_pop) : 1.0;
  std::vector<double> charges(natom, 0.0);
  for (std::size_t a = 0; a < natom; ++a) {
    charges[a] = static_cast<double>(system.atoms[a].ionic_charge()) - pops[a] * pop_scale;
  }
  return {std::move(charges), std::move(dips), sum_pop};
}

struct AdvancedChargesResult {
  std::vector<double> hirshfeld;
  std::vector<double> adch;
  std::vector<double> chelpg;
  std::vector<double> resp;
  std::vector<double> atomic_dipole_norms_debye;
  std::array<double, 3> exact_dipole_debye{};
  std::array<double, 3> adch_dipole_debye{};
  double adch_dipole_error_debye{};
  double chelpg_rmsd_kcal_mol{};
  double chelpg_rrms{};
  double resp_rmsd_kcal_mol{};
  double resp_rrms{};
  std::size_t esp_grid_points{};
};

/** Compute Hirshfeld, ADCH (exact dipole-preserving, Lu & Chen 2012), CHELPG, and RESP charges. */
inline AdvancedChargesResult compute_advanced_charges(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    const Eigen::MatrixXd& p_total, const std::vector<web_properties::HermitePair>& hermite_pairs,
    std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const double> fractional_occupations = {}) {
  const std::size_t natom = system.atoms.size();
  auto grid_spec = generativeqc::dft::default_grid_spec();
  grid_spec.radial_points = 3;
  generativeqc::dft::MolecularGrid grid(system, grid_spec);

  auto hirsh =
      compute_hirshfeld_on_grid(system, basis, grid, occupied, channels, fractional_occupations);
  const auto exact_dip_au = web_properties::compute_dipole_au(system, p_total);

  // Align tiny grid-quadrature dipole residual (< 1e-4 a.u.) equally across atomic dipoles so
  // ADCH reproduces the exact AO-integral quantum dipole moment to < 1e-10 Debye.
  std::array<double, 3> grid_dip_au{0.0, 0.0, 0.0};
  for (std::size_t a = 0; a < natom; ++a) {
    for (int k = 0; k < 3; ++k)
      grid_dip_au[k] +=
          hirsh.charges[a] * system.atoms[a].position[k] + hirsh.atomic_dipoles_au[a][k];
  }
  for (std::size_t a = 0; a < natom; ++a) {
    for (int k = 0; k < 3; ++k)
      hirsh.atomic_dipoles_au[a][k] +=
          (exact_dip_au[k] - grid_dip_au[k]) / static_cast<double>(natom);
  }

  // --- ADCH (Lu & Chen, J. Theor. Comput. Chem. 2012, 11, 163) ---
  std::vector<double> adch = hirsh.charges;
  if (natom >= 2) {
    std::vector<double> cov_bohr(natom);
    for (std::size_t a = 0; a < natom; ++a)
      cov_bohr[a] = covalent_radius_angstrom(system.atoms[a].atomic_number) * kAngstromToBohr;

    for (std::size_t a = 0; a < natom; ++a) {
      std::vector<double> w(natom, 0.0);
      double w_sum = 0.0;
      for (std::size_t b = 0; b < natom; ++b) {
        const double r = std::hypot(system.atoms[a].position[0] - system.atoms[b].position[0],
                                    system.atoms[a].position[1] - system.atoms[b].position[1],
                                    system.atoms[a].position[2] - system.atoms[b].position[2]);
        w[b] = std::exp(-r / std::max(0.2, cov_bohr[a] + cov_bohr[b]));
        w_sum += w[b];
      }
      Eigen::Vector3d r_bar = Eigen::Vector3d::Zero();
      for (std::size_t b = 0; b < natom; ++b) {
        w[b] /= w_sum;
        r_bar += w[b] * Eigen::Map<const Eigen::Vector3d>(system.atoms[b].position.data());
      }
      Eigen::Matrix3d m_mat = Eigen::Matrix3d::Zero();
      for (std::size_t b = 0; b < natom; ++b) {
        const Eigen::Vector3d u =
            Eigen::Map<const Eigen::Vector3d>(system.atoms[b].position.data()) - r_bar;
        m_mat.noalias() += w[b] * (u * u.transpose());
      }
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(m_mat, Eigen::ComputeFullU | Eigen::ComputeFullV);
      const auto svals = svd.singularValues();
      const double tol = 1e-10 * (svals.size() > 0 ? svals[0] : 1.0);
      Eigen::Vector3d s_inv = Eigen::Vector3d::Zero();
      for (int k = 0; k < 3; ++k) s_inv[k] = (svals[k] > tol) ? (1.0 / svals[k]) : 0.0;
      const Eigen::Vector3d mu_a(hirsh.atomic_dipoles_au[a][0], hirsh.atomic_dipoles_au[a][1],
                                 hirsh.atomic_dipoles_au[a][2]);
      const Eigen::Vector3d lam =
          svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose() * mu_a;
      for (std::size_t b = 0; b < natom; ++b) {
        const Eigen::Vector3d u =
            Eigen::Map<const Eigen::Vector3d>(system.atoms[b].position.data()) - r_bar;
        adch[b] += w[b] * u.dot(lam);
      }
    }
  }

  // --- CHELPG & RESP ESP-fitted charges ---
  std::array<double, 3> bmin{1e30, 1e30, 1e30}, bmax{-1e30, -1e30, -1e30};
  std::vector<double> r_vdw_bohr(natom);
  constexpr double kOuterPadBohr = 2.8 * kAngstromToBohr;
  for (std::size_t a = 0; a < natom; ++a) {
    r_vdw_bohr[a] = vdw_radius_angstrom(system.atoms[a].atomic_number) * kAngstromToBohr;
    const double pad = r_vdw_bohr[a] + kOuterPadBohr;
    for (int k = 0; k < 3; ++k) {
      bmin[k] = std::min(bmin[k], system.atoms[a].position[k] - pad);
      bmax[k] = std::max(bmax[k], system.atoms[a].position[k] + pad);
    }
  }

  // Pick grid spacing starting at 0.50 Angstrom, coarsening smoothly if box exceeds ~5500 pts.
  double step_ang = 0.50;
  std::vector<double> esp_pts;
  for (int attempt = 0; attempt < 5; ++attempt) {
    const double step_bohr = step_ang * kAngstromToBohr;
    const auto nx = static_cast<int>(std::ceil((bmax[0] - bmin[0]) / step_bohr)) + 1;
    const auto ny = static_cast<int>(std::ceil((bmax[1] - bmin[1]) / step_bohr)) + 1;
    const auto nz = static_cast<int>(std::ceil((bmax[2] - bmin[2]) / step_bohr)) + 1;
    if (static_cast<std::size_t>(nx) * ny * nz > 60000u && attempt < 4) {
      step_ang *= 1.25;
      continue;
    }
    // Center grid symmetrically on bounding-box midpoint so symmetric molecules get exact symmetric
    // ESP grids.
    const double ox = 0.5 * (bmin[0] + bmax[0]) - 0.5 * static_cast<double>(nx - 1) * step_bohr;
    const double oy = 0.5 * (bmin[1] + bmax[1]) - 0.5 * static_cast<double>(ny - 1) * step_bohr;
    const double oz = 0.5 * (bmin[2] + bmax[2]) - 0.5 * static_cast<double>(nz - 1) * step_bohr;
    esp_pts.clear();
    for (int ix = 0; ix < nx; ++ix) {
      const double x = ox + ix * step_bohr;
      for (int iy = 0; iy < ny; ++iy) {
        const double y = oy + iy * step_bohr;
        for (int iz = 0; iz < nz; ++iz) {
          const double z = oz + iz * step_bohr;
          bool inside_core = false;
          bool inside_outer = false;
          for (std::size_t a = 0; a < natom; ++a) {
            const double d =
                std::hypot(x - system.atoms[a].position[0], y - system.atoms[a].position[1],
                           z - system.atoms[a].position[2]);
            if (d < r_vdw_bohr[a]) {
              inside_core = true;
              break;
            }
            if (d <= r_vdw_bohr[a] + kOuterPadBohr) inside_outer = true;
          }
          if (!inside_core && inside_outer) {
            esp_pts.push_back(x);
            esp_pts.push_back(y);
            esp_pts.push_back(z);
          }
        }
      }
    }
    if (esp_pts.size() / 3 <= 6500u || attempt == 4) break;
    step_ang *= 1.22;
  }

  const std::size_t n_esp = esp_pts.size() / 3;
  std::vector<double> esp_vals(n_esp, 0.0);
  if (n_esp > 0) {
    web_properties::evaluate_esp_points(system, std::optional<generativeqc::dft::AoBasis>(basis),
                                        p_total, hermite_pairs, esp_pts.data(), n_esp,
                                        esp_vals.data());
  }

  const auto na = static_cast<Eigen::Index>(natom);
  const auto np = static_cast<Eigen::Index>(n_esp);
  Eigen::MatrixXd a_mat(np, na);
  Eigen::VectorXd v_vec(np);
  for (std::size_t p = 0; p < n_esp; ++p) {
    v_vec[static_cast<Eigen::Index>(p)] = esp_vals[p];
    const double px = esp_pts[3 * p + 0];
    const double py = esp_pts[3 * p + 1];
    const double pz = esp_pts[3 * p + 2];
    for (std::size_t a = 0; a < natom; ++a) {
      const double d =
          std::hypot(px - system.atoms[a].position[0], py - system.atoms[a].position[1],
                     pz - system.atoms[a].position[2]);
      a_mat(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(a)) = 1.0 / std::max(d, 1e-6);
    }
  }

  const double q_tot = static_cast<double>(system.charge);
  const Eigen::MatrixXd h_base = a_mat.transpose() * a_mat;
  const Eigen::VectorXd b_base = a_mat.transpose() * v_vec;

  auto solve_kkt = [&](const Eigen::VectorXd& diag_penalty) -> Eigen::VectorXd {
    Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(na + 1, na + 1);
    kkt.topLeftCorner(na, na) = h_base;
    for (Eigen::Index a = 0; a < na; ++a) kkt(a, a) += diag_penalty[a];
    kkt.topRightCorner(na, 1).setOnes();
    kkt.bottomLeftCorner(1, na).setOnes();
    Eigen::VectorXd rhs(na + 1);
    rhs.head(na) = b_base;
    rhs[na] = q_tot;
    const Eigen::VectorXd sol = kkt.completeOrthogonalDecomposition().solve(rhs);
    return sol.head(na);
  };

  Eigen::VectorXd q_chelpg = (n_esp >= natom) ? solve_kkt(Eigen::VectorXd::Zero(na))
                                              : Eigen::VectorXd::Constant(na, q_tot / natom);

  // RESP hyperbolic restraint (Bayly et al. JPC 1993: a = 0.0005 a.u., b = 0.1 a.u. on heavy
  // atoms).
  Eigen::VectorXd q_resp = q_chelpg;
  if (n_esp >= natom) {
    constexpr double kRespA = 0.0005;
    constexpr double kRespB = 0.1;
    for (int iter = 0; iter < 25; ++iter) {
      Eigen::VectorXd pen = Eigen::VectorXd::Zero(na);
      for (std::size_t a = 0; a < natom; ++a) {
        if (system.atoms[a].atomic_number > 1) {
          const double qa = q_resp[static_cast<Eigen::Index>(a)];
          pen[static_cast<Eigen::Index>(a)] = kRespA / (2.0 * std::hypot(qa, kRespB));
        }
      }
      const Eigen::VectorXd next = solve_kkt(pen);
      const double diff = (next - q_resp).lpNorm<Eigen::Infinity>();
      q_resp = next;
      if (diff < 1e-10) break;
    }
  }

  auto esp_metrics = [&](const Eigen::VectorXd& q) -> std::pair<double, double> {
    if (n_esp == 0) return {0.0, 0.0};
    const Eigen::VectorXd err = v_vec - a_mat * q;
    const double rmsd_au = std::sqrt(err.squaredNorm() / static_cast<double>(n_esp));
    const double v_rms = std::sqrt(v_vec.squaredNorm() / static_cast<double>(n_esp));
    const double rrms = v_rms > 1e-12 ? rmsd_au / v_rms : 0.0;
    return {rmsd_au * kHartreeToKcalMol, rrms};
  };

  AdvancedChargesResult res;
  res.hirshfeld = std::move(hirsh.charges);
  res.adch = std::move(adch);
  res.chelpg.assign(q_chelpg.data(), q_chelpg.data() + natom);
  res.resp.assign(q_resp.data(), q_resp.data() + natom);
  res.esp_grid_points = n_esp;
  res.atomic_dipole_norms_debye.resize(natom);
  for (std::size_t a = 0; a < natom; ++a) {
    res.atomic_dipole_norms_debye[a] =
        std::hypot(hirsh.atomic_dipoles_au[a][0], hirsh.atomic_dipoles_au[a][1],
                   hirsh.atomic_dipoles_au[a][2]) *
        kAuDipoleToDebye;
  }
  std::array<double, 3> adch_dip_au{0.0, 0.0, 0.0};
  for (std::size_t a = 0; a < natom; ++a) {
    for (int k = 0; k < 3; ++k) adch_dip_au[k] += res.adch[a] * system.atoms[a].position[k];
  }
  for (int k = 0; k < 3; ++k) {
    res.exact_dipole_debye[k] = exact_dip_au[k] * kAuDipoleToDebye;
    res.adch_dipole_debye[k] = adch_dip_au[k] * kAuDipoleToDebye;
  }
  res.adch_dipole_error_debye = std::hypot(res.exact_dipole_debye[0] - res.adch_dipole_debye[0],
                                           res.exact_dipole_debye[1] - res.adch_dipole_debye[1],
                                           res.exact_dipole_debye[2] - res.adch_dipole_debye[2]);
  std::tie(res.chelpg_rmsd_kcal_mol, res.chelpg_rrms) = esp_metrics(q_chelpg);
  std::tie(res.resp_rmsd_kcal_mol, res.resp_rrms) = esp_metrics(q_resp);
  return res;
}

// ============================================================================
// MODULE 3: QTAIM Topology Analysis (BCP/RCP search, Bond Paths, Espinosa E_HB)
// ============================================================================

struct DensityJet2 {
  double rho{};
  Eigen::Vector3d grad{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d hess{Eigen::Matrix3d::Zero()};
  double kinetic_g{};  // positive-definite Lagrangian kinetic energy density G(r)
};

inline DensityJet2 eval_density_jet2(const generativeqc::dft::AoBasis& basis,
                                     const Eigen::MatrixXd& c_a, const Eigen::MatrixXd& c_b,
                                     bool restricted, const Eigen::Vector3d& r_bohr,
                                     std::vector<double>& ao_scratch) {
  const std::size_t nao = basis.nao;
  const double pt[3] = {r_bohr[0], r_bohr[1], r_bohr[2]};
  ao_scratch.resize(10 * nao);
  basis.evaluate(pt, 1, 2, 0, nao, ao_scratch.data(), 10 * nao);
  Eigen::Map<const Eigen::Matrix<double, 10, Eigen::Dynamic, Eigen::RowMajor>> jets(
      ao_scratch.data(), 10, static_cast<Eigen::Index>(nao));

  DensityJet2 out;
  auto accum = [&](const Eigen::MatrixXd& c_occ, double w) {
    if (c_occ.cols() == 0) return;
    const Eigen::MatrixXd m = jets * c_occ;  // 10 x nocc
    const auto psi = m.row(0);
    const auto dx = m.row(1);
    const auto dy = m.row(2);
    const auto dz = m.row(3);
    const auto dxx = m.row(4);
    const auto dxy = m.row(5);
    const auto dxz = m.row(6);
    const auto dyy = m.row(7);
    const auto dyz = m.row(8);
    const auto dzz = m.row(9);
    const double two_w = 2.0 * w;
    out.rho += w * psi.squaredNorm();
    out.grad[0] += two_w * psi.dot(dx);
    out.grad[1] += two_w * psi.dot(dy);
    out.grad[2] += two_w * psi.dot(dz);
    const double hxx = two_w * (dx.squaredNorm() + psi.dot(dxx));
    const double hxy = two_w * (dx.dot(dy) + psi.dot(dxy));
    const double hxz = two_w * (dx.dot(dz) + psi.dot(dxz));
    const double hyy = two_w * (dy.squaredNorm() + psi.dot(dyy));
    const double hyz = two_w * (dy.dot(dz) + psi.dot(dyz));
    const double hzz = two_w * (dz.squaredNorm() + psi.dot(dzz));
    out.hess(0, 0) += hxx;
    out.hess(0, 1) += hxy;
    out.hess(1, 0) += hxy;
    out.hess(0, 2) += hxz;
    out.hess(2, 0) += hxz;
    out.hess(1, 1) += hyy;
    out.hess(1, 2) += hyz;
    out.hess(2, 1) += hyz;
    out.hess(2, 2) += hzz;
    out.kinetic_g += 0.5 * w * (dx.squaredNorm() + dy.squaredNorm() + dz.squaredNorm());
  };
  accum(c_a, restricted ? 2.0 : 1.0);
  if (!restricted && c_b.cols() > 0) accum(c_b, 1.0);
  return out;
}

struct CriticalPoint {
  std::size_t index{};
  std::string kind;  // "BCP" (3,-1), "RCP" (3,+1), "CCP" (3,+3)
  std::array<double, 3> pos_angstrom{};
  double rho{};
  double laplacian{};
  double ellipticity{};
  double kinetic_g{};
  double potential_v{};
  double energy_h{};
  double grad_norm{};
  std::optional<double> espinosa_hb_kcal_mol;
  int atom_a{-1};
  int atom_b{-1};
  std::vector<double> bond_path_angstrom;  // flat [x0,y0,z0, x1,y1,z1, ...]
};

struct QtaimResult {
  std::vector<CriticalPoint> critical_points;
  std::size_t bcp_count{};
  std::size_t rcp_count{};
};

inline QtaimResult compute_qtaim(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const double> fractional_occupations = {}) {
  const std::size_t nao = basis.nao;
  const std::size_t natom = system.atoms.size();
  // Pre-weighted factors carry sqrt(occupation), so eval_density_jet2 uses weight 1.0.
  const bool restricted = false;
  const auto factors = build_weighted_mo_factors(nao, occupied, channels, fractional_occupations);
  const auto& c_a = factors.c_a;
  const auto& c_b = factors.c_b;

  std::vector<Eigen::Vector3d> atom_pos(natom);
  Eigen::Vector3d bmin(1e30, 1e30, 1e30), bmax(-1e30, -1e30, -1e30);
  for (std::size_t a = 0; a < natom; ++a) {
    atom_pos[a] = Eigen::Map<const Eigen::Vector3d>(system.atoms[a].position.data());
    bmin = bmin.cwiseMin(atom_pos[a]);
    bmax = bmax.cwiseMax(atom_pos[a]);
  }
  bmin.array() -= 4.0;
  bmax.array() += 4.0;

  // Build seed points: covalent pairs (3 fractions), non-covalent pairs (<= 3.5 A), and small
  // rings.
  std::vector<Eigen::Vector3d> seeds;
  std::vector<std::vector<std::size_t>> adj(natom);
  for (std::size_t a = 0; a < natom; ++a) {
    for (std::size_t b = a + 1; b < natom; ++b) {
      const double dist_ang = (atom_pos[a] - atom_pos[b]).norm() * kBohrToAngstrom;
      const double cov_cut = covalent_radius_angstrom(system.atoms[a].atomic_number) +
                             covalent_radius_angstrom(system.atoms[b].atomic_number) + 0.45;
      if (dist_ang <= cov_cut) {
        adj[a].push_back(b);
        adj[b].push_back(a);
        for (const double f : {0.32, 0.50, 0.68})
          seeds.push_back((1.0 - f) * atom_pos[a] + f * atom_pos[b]);
      } else if (dist_ang <= 3.5) {
        seeds.push_back(0.5 * (atom_pos[a] + atom_pos[b]));
        if (system.atoms[a].atomic_number == 1 || system.atoms[b].atomic_number == 1) {
          seeds.push_back(0.38 * atom_pos[a] + 0.62 * atom_pos[b]);
          seeds.push_back(0.62 * atom_pos[a] + 0.38 * atom_pos[b]);
        }
      }
    }
  }
  // Ring centroid seeds (for 3-6 membered rings and triangles of nearby atoms).
  for (std::size_t a = 0; a < natom; ++a) {
    for (std::size_t b : adj[a]) {
      if (b <= a) continue;
      for (std::size_t c : adj[b]) {
        if (c <= a || c == b) continue;
        // 3-ring
        if (std::ranges::find(adj[c], a) != adj[c].end()) {
          seeds.push_back((atom_pos[a] + atom_pos[b] + atom_pos[c]) / 3.0);
        }
        // Check 4/5/6-ring via simple shortest alternate path or geometric centroid of 6-ring.
        for (std::size_t d : adj[c]) {
          if (d <= a || d == b || d == c) continue;
          if (std::ranges::find(adj[d], a) != adj[d].end()) {
            seeds.push_back((atom_pos[a] + atom_pos[b] + atom_pos[c] + atom_pos[d]) / 4.0);
          } else {
            for (std::size_t e : adj[d]) {
              if (e <= a || e == b || e == c || e == d) continue;
              if (std::ranges::find(adj[e], a) != adj[e].end()) {
                seeds.push_back(
                    (atom_pos[a] + atom_pos[b] + atom_pos[c] + atom_pos[d] + atom_pos[e]) / 5.0);
              } else {
                for (std::size_t f : adj[e]) {
                  if (f <= a || f == b || f == c || f == d || f == e) continue;
                  if (std::ranges::find(adj[f], a) != adj[f].end()) {
                    seeds.push_back((atom_pos[a] + atom_pos[b] + atom_pos[c] + atom_pos[d] +
                                     atom_pos[e] + atom_pos[f]) /
                                    6.0);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Parallel damped Newton-Raphson search from all candidate seeds.
  struct RawCp {
    Eigen::Vector3d pos;
    DensityJet2 jet;
    Eigen::Vector3d evals;
    Eigen::Matrix3d evecs;
    int neg_count{};
  };
  const std::size_t nseeds = seeds.size();
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(nseeds);
  std::vector<std::vector<RawCp>> thread_cps(nthreads);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::vector<double> ao_scratch;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es;
    for (std::size_t s = tid; s < nseeds; s += workers) {
      Eigen::Vector3d r = seeds[s];
      bool ok = false;
      DensityJet2 jet;
      for (int iter = 0; iter < 65; ++iter) {
        if ((r.array() < bmin.array()).any() || (r.array() > bmax.array()).any()) break;
        jet = eval_density_jet2(basis, c_a, c_b, restricted, r, ao_scratch);
        if (!std::isfinite(jet.rho) || jet.rho < 1e-6) break;
        const double gn = jet.grad.norm();
        if (gn < 1e-8) {
          ok = true;
          break;
        }
        es.computeDirect(jet.hess);
        if (es.info() != Eigen::Success) break;
        const auto& ev = es.eigenvalues();
        const auto& V = es.eigenvectors();
        // Trust-region Newton step in Hessian eigenbasis (avoids stalling near inflection points).
        const Eigen::Vector3d g_eig = V.transpose() * jet.grad;
        Eigen::Vector3d step_eig;
        for (int k = 0; k < 3; ++k) {
          const double d = std::abs(ev[k]) > 1e-6 ? ev[k] : (ev[k] >= 0.0 ? 1e-6 : -1e-6);
          step_eig[k] = -g_eig[k] / d;
        }
        Eigen::Vector3d step = V * step_eig;
        const double sn = step.norm();
        const double max_step = (iter < 10) ? 0.20 : 0.12;
        if (sn > max_step) step *= (max_step / sn);
        r += step;
      }
      if (!ok || jet.rho < 5e-4) continue;
      // Exclude nuclei (3,-3) and points right on top of a nucleus.
      bool on_nuc = false;
      for (std::size_t a = 0; a < natom; ++a) {
        if ((r - atom_pos[a]).norm() < 0.12) {
          on_nuc = true;
          break;
        }
      }
      if (on_nuc) continue;
      es.computeDirect(jet.hess);
      if (es.info() != Eigen::Success) continue;
      const auto& ev = es.eigenvalues();
      int neg = 0;
      for (int k = 0; k < 3; ++k)
        if (ev[k] < -1e-7) ++neg;
      // Retain BCP (neg==2), RCP (neg==1), CCP (neg==0).
      if (neg <= 2) {
        thread_cps[tid].push_back({r, jet, ev, es.eigenvectors(), neg});
      }
    }
  });

  // Deduplicate found critical points cleanly within 0.05 Bohr.
  std::vector<RawCp> unique_cps;
  for (unsigned t = 0; t < nthreads; ++t) {
    for (const auto& cp : thread_cps[t]) {
      bool dup = false;
      for (const auto& existing : unique_cps) {
        if ((cp.pos - existing.pos).norm() < 0.05) {
          dup = true;
          break;
        }
      }
      if (!dup) unique_cps.push_back(cp);
    }
  }
  std::ranges::sort(unique_cps, [](const RawCp& a, const RawCp& b) {
    if (a.neg_count != b.neg_count) return a.neg_count > b.neg_count;  // BCP first, then RCP, CCP
    return a.jet.rho > b.jet.rho;
  });

  // Trace bond paths from each BCP along +/- v3 (eigenvector of lambda_3 > 0) via RK2 steepest
  // ascent.
  std::vector<double> ao_scratch;
  auto trace_branch = [&](const Eigen::Vector3d& start, const Eigen::Vector3d& dir,
                          std::vector<Eigen::Vector3d>& pts_out) -> int {
    Eigen::Vector3d r = start + 0.025 * dir;
    pts_out.push_back(r);
    constexpr double h = 0.055;
    for (int step = 0; step < 220; ++step) {
      for (std::size_t a = 0; a < natom; ++a) {
        if ((r - atom_pos[a]).norm() < 0.16) {
          pts_out.push_back(atom_pos[a]);
          return static_cast<int>(a);
        }
      }
      const auto j1 = eval_density_jet2(basis, c_a, c_b, restricted, r, ao_scratch);
      const double n1 = j1.grad.norm();
      if (n1 < 1e-10) break;
      const Eigen::Vector3d k1 = j1.grad / n1;
      const auto j2 = eval_density_jet2(basis, c_a, c_b, restricted, r + 0.5 * h * k1, ao_scratch);
      const double n2 = j2.grad.norm();
      const Eigen::Vector3d k2 = (n2 > 1e-10) ? (j2.grad / n2).eval() : k1;
      r += h * k2;
      if (step % 2 == 0) pts_out.push_back(r);
    }
    // Fallback: closest atom if converged near cusp.
    int best = -1;
    double best_d = 0.45;
    for (std::size_t a = 0; a < natom; ++a) {
      const double d = (r - atom_pos[a]).norm();
      if (d < best_d) {
        best_d = d;
        best = static_cast<int>(a);
      }
    }
    if (best >= 0) pts_out.push_back(atom_pos[static_cast<std::size_t>(best)]);
    return best;
  };

  QtaimResult out;
  for (std::size_t idx = 0; idx < unique_cps.size(); ++idx) {
    const auto& raw = unique_cps[idx];
    CriticalPoint cp;
    cp.index = idx + 1;
    cp.kind = (raw.neg_count == 2) ? "BCP" : (raw.neg_count == 1 ? "RCP" : "CCP");
    for (int k = 0; k < 3; ++k) cp.pos_angstrom[k] = raw.pos[k] * kBohrToAngstrom;
    cp.rho = raw.jet.rho;
    cp.laplacian = raw.evals[0] + raw.evals[1] + raw.evals[2];
    cp.kinetic_g = raw.jet.kinetic_g;
    cp.potential_v = 0.25 * cp.laplacian - 2.0 * cp.kinetic_g;
    cp.energy_h = cp.kinetic_g + cp.potential_v;
    cp.grad_norm = raw.jet.grad.norm();
    if (raw.neg_count == 2) {
      ++out.bcp_count;
      cp.ellipticity =
          (std::abs(raw.evals[1]) > 1e-10) ? std::max(0.0, raw.evals[0] / raw.evals[1] - 1.0) : 0.0;
      if (cp.laplacian > 0.0) {
        // Espinosa, Molins & Lecomte (CPL 1998): E_HB = 0.5 * V(r_BCP) for closed-shell H-bonds.
        cp.espinosa_hb_kcal_mol = 0.5 * cp.potential_v * kHartreeToKcalMol;
      }
      const Eigen::Vector3d v3 = raw.evecs.col(2).normalized();
      std::vector<Eigen::Vector3d> branch_a, branch_b;
      int a = trace_branch(raw.pos, v3, branch_a);
      int b = trace_branch(raw.pos, -v3, branch_b);
      if (a > b && b >= 0) {
        std::swap(a, b);
        std::swap(branch_a, branch_b);
      }
      cp.atom_a = a;
      cp.atom_b = b;
      // Assemble continuous path: atom_a -> ... -> BCP -> ... -> atom_b (in Angstrom).
      std::reverse(branch_a.begin(), branch_a.end());
      cp.bond_path_angstrom.reserve((branch_a.size() + 1 + branch_b.size()) * 3);
      auto push_pt = [&](const Eigen::Vector3d& p) {
        cp.bond_path_angstrom.push_back(p[0] * kBohrToAngstrom);
        cp.bond_path_angstrom.push_back(p[1] * kBohrToAngstrom);
        cp.bond_path_angstrom.push_back(p[2] * kBohrToAngstrom);
      };
      for (const auto& p : branch_a) push_pt(p);
      push_pt(raw.pos);
      for (const auto& p : branch_b) push_pt(p);
    } else if (raw.neg_count == 1) {
      ++out.rcp_count;
    }
    out.critical_points.push_back(std::move(cp));
  }
  return out;
}

// ============================================================================
// MODULE 4: IGMH (Independent Gradient Model based on Hirshfeld partition)
// Lu & Chen, J. Comput. Chem. 2022, 43, 539-555
// ============================================================================

struct IgmhStats {
  std::vector<double> atom_delta_g;  // integrated atomic contribution
  std::vector<double> atom_percent;  // % contribution to inter-fragment interaction
  double max_dg_inter{};
  double total_dg_inter_integral{};
};

/** Evaluate 3D IGMH inter-fragment delta_g_inter(r) and exact sign(lambda_2(r))*rho(r) on a
 * z-fastest orthogonal grid in Bohr, plus per-atom % contribution to the interaction. */
inline IgmhStats compute_igmh_grid(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    std::span<const int> frag_a_flags, const double* origin, const double* step, unsigned nx,
    unsigned ny, unsigned nz, double* out_dg_inter, double* out_sign_lambda2_rho,
    std::span<const double> fractional_occupations = {}) {
  const std::size_t nao = basis.nao;
  const std::size_t natom = system.atoms.size();
  if (frag_a_flags.size() != natom)
    throw std::invalid_argument("IGMH fragment mask length does not match atom count.");
  bool has_a = false, has_b = false;
  for (int f : frag_a_flags) {
    if (f)
      has_a = true;
    else
      has_b = true;
  }
  if (!has_a || !has_b)
    throw std::invalid_argument("IGMH requires both Fragment A and Fragment B to be non-empty.");

  const auto factors = build_weighted_mo_factors(nao, occupied, channels, fractional_occupations);
  const auto& c_a = factors.c_a;
  const auto& c_b = factors.c_b;
  const std::size_t ncol_a = static_cast<std::size_t>(c_a.cols());
  const std::size_t ncol_b = static_cast<std::size_t>(c_b.cols());

  std::vector<AtomicPromolecularModel> pro_models(natom);
  std::vector<std::array<double, 3>> atom_pos(natom);
  std::vector<std::size_t> frag_a_idx, frag_b_idx;
  for (std::size_t a = 0; a < natom; ++a) {
    pro_models[a] = build_atomic_promolecular(system.atoms[a].atomic_number);
    atom_pos[a] = system.atoms[a].position;
    if (frag_a_flags[a])
      frag_a_idx.push_back(a);
    else
      frag_b_idx.push_back(a);
  }

  const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * nz;
  const std::size_t nyz = static_cast<std::size_t>(ny) * nz;
  const double dV = step[0] * step[1] * step[2];

  constexpr std::size_t tile = 64;
  const std::size_t tile_count = (total + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
  std::vector<std::vector<double>> t_atom_dg(nthreads, std::vector<double>(natom, 0.0));
  std::vector<double> t_max_dg(nthreads, 0.0);
  std::vector<double> t_tot_dg(nthreads, 0.0);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::array<double, 3 * tile> points;
    std::vector<double> aos(10 * tile * nao);
    Eigen::MatrixXd mo_a, mo_b;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigensolver;
    std::vector<double> pro(natom);
    std::vector<std::array<double, 3>> gpro(natom);
    std::vector<std::array<double, 3>> grad_i(natom);
    std::vector<double> grad_norm(natom, 0.0);
    auto& loc_atom_dg = t_atom_dg[tid];
    double loc_max = 0.0;
    double loc_tot = 0.0;

    for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += workers) {
      const std::size_t begin = tile_idx * tile;
      const std::size_t count = std::min<std::size_t>(tile, total - begin);
      for (std::size_t p = 0; p < count; ++p) {
        const std::size_t idx = begin + p;
        points[3 * p + 0] = origin[0] + static_cast<double>(idx / nyz) * step[0];
        points[3 * p + 1] = origin[1] + static_cast<double>((idx / nz) % ny) * step[1];
        points[3 * p + 2] = origin[2] + static_cast<double>(idx % nz) * step[2];
      }
      basis.evaluate(points.data(), count, 2, 0, nao, aos.data(), 10 * count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
          ao_mat(aos.data(), static_cast<Eigen::Index>(10 * count), static_cast<Eigen::Index>(nao));
      if (ncol_a > 0) mo_a.noalias() = ao_mat * c_a;
      if (ncol_b > 0) mo_b.noalias() = ao_mat * c_b;

      const auto c_idx = static_cast<Eigen::Index>(count);
      for (std::size_t p = 0; p < count; ++p) {
        const auto pr = static_cast<Eigen::Index>(p);
        double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
        double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
        auto accum = [&](const Eigen::MatrixXd& mo, std::size_t ncol) {
          if (ncol == 0) return;
          const auto psi = mo.row(pr);
          const auto dx = mo.row(c_idx + pr);
          const auto dy = mo.row(2 * c_idx + pr);
          const auto dz = mo.row(3 * c_idx + pr);
          const auto dxx = mo.row(4 * c_idx + pr);
          const auto dxy = mo.row(5 * c_idx + pr);
          const auto dxz = mo.row(6 * c_idx + pr);
          const auto dyy = mo.row(7 * c_idx + pr);
          const auto dyz = mo.row(8 * c_idx + pr);
          const auto dzz = mo.row(9 * c_idx + pr);
          rho += psi.squaredNorm();
          gx += 2.0 * psi.dot(dx);
          gy += 2.0 * psi.dot(dy);
          gz += 2.0 * psi.dot(dz);
          hxx += 2.0 * (dx.squaredNorm() + psi.dot(dxx));
          hxy += 2.0 * (dx.dot(dy) + psi.dot(dxy));
          hxz += 2.0 * (dx.dot(dz) + psi.dot(dxz));
          hyy += 2.0 * (dy.squaredNorm() + psi.dot(dyy));
          hyz += 2.0 * (dy.dot(dz) + psi.dot(dyz));
          hzz += 2.0 * (dz.squaredNorm() + psi.dot(dzz));
        };
        accum(mo_a, ncol_a);
        if (ncol_b > 0) accum(mo_b, ncol_b);

        if (rho < 1e-8 || !std::isfinite(rho)) {
          out_dg_inter[begin + p] = 0.0;
          out_sign_lambda2_rho[begin + p] = 0.0;
          continue;
        }

        const double rx = points[3 * p + 0];
        const double ry = points[3 * p + 1];
        const double rz = points[3 * p + 2];
        double pro_sum = 0.0;
        double gpro_sum[3] = {0.0, 0.0, 0.0};
        for (std::size_t a = 0; a < natom; ++a) {
          const double dx = rx - atom_pos[a][0];
          const double dy = ry - atom_pos[a][1];
          const double dz = rz - atom_pos[a][2];
          const double r = std::hypot(dx, dy, dz);
          double rval = 0.0, drval = 0.0;
          eval_promolecular_radial(pro_models[a], r, rval, drval);
          pro[a] = rval;
          pro_sum += rval;
          if (r > 1e-12) {
            const double s = drval / r;
            gpro[a] = {s * dx, s * dy, s * dz};
            gpro_sum[0] += gpro[a][0];
            gpro_sum[1] += gpro[a][1];
            gpro_sum[2] += gpro[a][2];
          } else {
            gpro[a] = {0.0, 0.0, 0.0};
          }
        }
        if (pro_sum <= 1e-30) {
          out_dg_inter[begin + p] = 0.0;
          out_sign_lambda2_rho[begin + p] = 0.0;
          continue;
        }

        const double inv_p = 1.0 / pro_sum;
        double ga[3] = {0.0, 0.0, 0.0};
        double gb[3] = {0.0, 0.0, 0.0};
        for (std::size_t a = 0; a < natom; ++a) {
          const double wi = pro[a] * inv_p;
          const double dwx = (gpro[a][0] - wi * gpro_sum[0]) * inv_p;
          const double dwy = (gpro[a][1] - wi * gpro_sum[1]) * inv_p;
          const double dwz = (gpro[a][2] - wi * gpro_sum[2]) * inv_p;
          grad_i[a] = {wi * gx + rho * dwx, wi * gy + rho * dwy, wi * gz + rho * dwz};
          if (frag_a_flags[a]) {
            ga[0] += grad_i[a][0];
            ga[1] += grad_i[a][1];
            ga[2] += grad_i[a][2];
          } else {
            gb[0] += grad_i[a][0];
            gb[1] += grad_i[a][1];
            gb[2] += grad_i[a][2];
          }
        }
        const double norm_a = std::hypot(ga[0], ga[1], ga[2]);
        const double norm_b = std::hypot(gb[0], gb[1], gb[2]);
        const double norm_ab = std::hypot(ga[0] + gb[0], ga[1] + gb[1], ga[2] + gb[2]);
        const double dg = std::max(0.0, (norm_a + norm_b) - norm_ab);
        out_dg_inter[begin + p] = dg;
        if (dg > loc_max) loc_max = dg;
        loc_tot += dg * dV;

        // Evaluate Hessian eigenvalues for sign(lambda_2)*rho where dg_inter is non-trivial.
        if (dg > 1e-5) {
          Eigen::Matrix3d hessian;
          hessian << hxx, hxy, hxz, hxy, hyy, hyz, hxz, hyz, hzz;
          eigensolver.computeDirect(hessian, Eigen::EigenvaluesOnly);
          const double lambda2 = eigensolver.eigenvalues()[1];
          const double sign_l2 = (lambda2 < 0.0) ? -1.0 : (lambda2 > 0.0 ? 1.0 : 0.0);
          out_sign_lambda2_rho[begin + p] = sign_l2 * rho;
        } else {
          out_sign_lambda2_rho[begin + p] = 0.0;
        }

        // Exact Lu-Chen atomic pair decomposition delta_g_ij >= 0 (triangle inequality),
        // evaluated independently of the fragment-level dg cutoff because opposite-sign
        // intra-fragment atomic gradients can cancel in ga while still giving dg_ij > 0.
        for (std::size_t a = 0; a < natom; ++a) {
          grad_norm[a] = std::hypot(grad_i[a][0], grad_i[a][1], grad_i[a][2]);
        }
        for (const std::size_t ia : frag_a_idx) {
          const double ni = grad_norm[ia];
          if (ni < 1e-6) continue;
          for (const std::size_t ib : frag_b_idx) {
            const double nj = grad_norm[ib];
            if (nj < 1e-6) continue;
            const double nij =
                std::hypot(grad_i[ia][0] + grad_i[ib][0], grad_i[ia][1] + grad_i[ib][1],
                           grad_i[ia][2] + grad_i[ib][2]);
            const double dg_ij = std::max(0.0, ni + nj - nij) * dV;
            loc_atom_dg[ia] += 0.5 * dg_ij;
            loc_atom_dg[ib] += 0.5 * dg_ij;
          }
        }
      }
    }
    t_max_dg[tid] = loc_max;
    t_tot_dg[tid] = loc_tot;
  });

  IgmhStats stats;
  stats.atom_delta_g.assign(natom, 0.0);
  for (unsigned t = 0; t < nthreads; ++t) {
    stats.max_dg_inter = std::max(stats.max_dg_inter, t_max_dg[t]);
    stats.total_dg_inter_integral += t_tot_dg[t];
    for (std::size_t a = 0; a < natom; ++a) stats.atom_delta_g[a] += t_atom_dg[t][a];
  }
  const double sum_atom =
      std::accumulate(stats.atom_delta_g.begin(), stats.atom_delta_g.end(), 0.0);
  stats.atom_percent.resize(natom, 0.0);
  if (sum_atom > 1e-12) {
    for (std::size_t a = 0; a < natom; ++a)
      stats.atom_percent[a] = 100.0 * stats.atom_delta_g[a] / sum_atom;
  }
  return stats;
}

// ============================================================================
// MODULE 5: Conceptual DFT (CDFT) — Fukui Functions, Dual Descriptor & Global Indices
// ============================================================================

struct CdftAtomEntry {
  std::size_t atom_index{};
  int atomic_number{};
  double q_n{};
  double q_np1{};
  double q_nm1{};
  double f_plus{};     // nucleophilic attack susceptibility
  double f_minus{};    // electrophilic attack susceptibility
  double f_zero{};     // radical attack susceptibility
  double dual_desc{};  // Delta f = f+ - f- (>0: electrophilic/nuc attack, <0: nucleophilic/elec
                       // attack)
  double local_omega_plus{};
  double local_omega_minus{};
};

struct CdftResult {
  bool exact_3state{false};
  double ip_ev{};
  double ea_ev{};
  double mu_ev{};
  double eta_ev{};
  double softness_inv_ev{};
  double electrophilicity_ev{};
  double nucleophilicity_ev{};
  std::size_t top_nuc_attack_atom{};   // argmax(dual_desc): preferred nucleophilic attack site
  std::size_t top_elec_attack_atom{};  // argmin(dual_desc): preferred electrophilic attack site
  std::vector<CdftAtomEntry> atoms;
};

struct FrontierOrbitalRef {
  std::size_t channel{0};
  std::size_t mo_index{0};
  double energy_ha{0.0};
};

/** Select true frontier HOMO (highest occupied eigenvalue across all spin channels)
 * and LUMO (lowest virtual eigenvalue across all spin channels). For closed-shell
 * wavefunctions (1 channel) this reduces to (0, nocc - 1) and (0, nocc); for
 * open-shell UHF/UKS/ROHF/ROKS it captures beta-spin frontier acceptors/donors. */
inline std::pair<FrontierOrbitalRef, FrontierOrbitalRef> select_frontier_orbitals(
    std::size_t nao, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels) {
  const std::size_t nch = std::min(channels.size(), occupied.size());
  bool found_homo = false;
  bool found_lumo = false;
  FrontierOrbitalRef homo{};
  FrontierOrbitalRef lumo{};
  for (std::size_t c = 0; c < nch; ++c) {
    const std::size_t nocc = occupied[c];
    const auto& ch = channels[c];
    if (nocc > 0 && nocc <= ch.values.size()) {
      const double eh = ch.values[nocc - 1];
      if (!found_homo || eh > homo.energy_ha) {
        homo = {c, nocc - 1, eh};
        found_homo = true;
      }
    }
    if (nocc < nao && nocc < ch.values.size()) {
      const double el = ch.values[nocc];
      if (!found_lumo || el < lumo.energy_ha) {
        lumo = {c, nocc, el};
        found_lumo = true;
      }
    }
  }
  if (!found_homo || !found_lumo)
    throw std::invalid_argument(
        "CDFT FMO requires at least one occupied (HOMO) and one virtual (LUMO) MO.");
  return {homo, lumo};
}

/** Compute Conceptual DFT indices in Instant FMO mode (f+ ~ |psi_LUMO|^2, f- ~ |psi_HOMO|^2)
 * using Hirshfeld atomic partitioning on the exact molecular quadrature grid. */
inline CdftResult compute_cdft_fmo(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels) {
  if (channels.empty() || occupied.empty())
    throw std::invalid_argument("No orbital snapshot available for CDFT.");
  const std::size_t nao = basis.nao;
  const auto [homo, lumo] = select_frontier_orbitals(nao, occupied, channels);
  const double e_homo_ev = homo.energy_ha * kHartreeToEv;
  const double e_lumo_ev = lumo.energy_ha * kHartreeToEv;

  auto grid_spec = generativeqc::dft::default_grid_spec();
  grid_spec.radial_points = 3;
  generativeqc::dft::MolecularGrid grid(system, grid_spec);
  const auto hirsh = compute_hirshfeld_on_grid(system, basis, grid, occupied, channels);

  const std::size_t natom = system.atoms.size();
  const std::size_t npts = grid.point_count();
  Eigen::VectorXd c_homo(static_cast<Eigen::Index>(nao));
  Eigen::VectorXd c_lumo(static_cast<Eigen::Index>(nao));
  const auto& ch_homo = channels[homo.channel];
  const auto& ch_lumo = channels[lumo.channel];
  for (std::size_t ao = 0; ao < nao; ++ao) {
    c_homo[static_cast<Eigen::Index>(ao)] = ch_homo.vectors[ao * nao + homo.mo_index];
    c_lumo[static_cast<Eigen::Index>(ao)] = ch_lumo.vectors[ao * nao + lumo.mo_index];
  }
  std::vector<AtomicPromolecularModel> pro_models(natom);
  std::vector<std::array<double, 3>> atom_pos(natom);
  for (std::size_t a = 0; a < natom; ++a) {
    pro_models[a] = build_atomic_promolecular(system.atoms[a].atomic_number);
    atom_pos[a] = system.atoms[a].position;
  }

  constexpr std::size_t tile = 256;
  const std::size_t ntiles = (npts + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
  std::vector<std::vector<double>> t_fp(nthreads, std::vector<double>(natom, 0.0));
  std::vector<std::vector<double>> t_fm(nthreads, std::vector<double>(natom, 0.0));
  const double* pts = grid.points().data();
  const double* wts = grid.weights().data();
  const auto n = static_cast<Eigen::Index>(nao);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::vector<double> aos(tile * nao);
    std::vector<double> pro(natom);
    Eigen::VectorXd psi_h(tile), psi_l(tile);
    auto& lfp = t_fp[tid];
    auto& lfm = t_fm[tid];
    for (std::size_t t = tid; t < ntiles; t += workers) {
      const std::size_t begin = t * tile;
      const std::size_t count = std::min(tile, npts - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      basis.evaluate(pts + 3 * begin, count, 0, 0, nao, aos.data(), count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          aos.data(), c_idx, n);
      psi_h.head(c_idx).noalias() = phi * c_homo;
      psi_l.head(c_idx).noalias() = phi * c_lumo;
      for (Eigen::Index p = 0; p < c_idx; ++p) {
        const std::size_t g = begin + static_cast<std::size_t>(p);
        const double wt = wts[g];
        if (wt == 0.0) continue;
        const double d_m = psi_h[p] * psi_h[p];
        const double d_p = psi_l[p] * psi_l[p];
        if (d_m + d_p < 1e-18) continue;
        const double rx = pts[3 * g + 0], ry = pts[3 * g + 1], rz = pts[3 * g + 2];
        double pro_sum = 0.0;
        for (std::size_t a = 0; a < natom; ++a) {
          const double r =
              std::hypot(rx - atom_pos[a][0], ry - atom_pos[a][1], rz - atom_pos[a][2]);
          double rval = 0.0, drval = 0.0;
          eval_promolecular_radial(pro_models[a], r, rval, drval);
          pro[a] = rval;
          pro_sum += rval;
        }
        if (pro_sum <= 1e-30) continue;
        const double inv_p = wt / pro_sum;
        for (std::size_t a = 0; a < natom; ++a) {
          const double wa = pro[a] * inv_p;
          lfp[a] += wa * d_p;
          lfm[a] += wa * d_m;
        }
      }
    }
  });

  std::vector<double> fp(natom, 0.0), fm(natom, 0.0);
  for (unsigned t = 0; t < nthreads; ++t) {
    for (std::size_t a = 0; a < natom; ++a) {
      fp[a] += t_fp[t][a];
      fm[a] += t_fm[t][a];
    }
  }
  const double sum_fp = std::accumulate(fp.begin(), fp.end(), 0.0);
  const double sum_fm = std::accumulate(fm.begin(), fm.end(), 0.0);
  if (sum_fp > 1e-12)
    for (double& v : fp) v /= sum_fp;
  if (sum_fm > 1e-12)
    for (double& v : fm) v /= sum_fm;

  CdftResult res;
  res.exact_3state = false;
  res.ip_ev = -e_homo_ev;
  res.ea_ev = -e_lumo_ev;
  res.mu_ev = -0.5 * (res.ip_ev + res.ea_ev);
  res.eta_ev = std::max(1e-6, res.ip_ev - res.ea_ev);
  res.softness_inv_ev = 1.0 / res.eta_ev;
  res.electrophilicity_ev = (res.mu_ev * res.mu_ev) / (2.0 * res.eta_ev);
  // Domingo nucleophilicity index relative to tetracyanoethylene (TCE, E_HOMO = -9.12 eV).
  res.nucleophilicity_ev = e_homo_ev - (-9.12);

  res.atoms.resize(natom);
  double best_pos = -1e30, best_neg = 1e30;
  for (std::size_t a = 0; a < natom; ++a) {
    const double f0 = 0.5 * (fp[a] + fm[a]);
    const double df = fp[a] - fm[a];
    res.atoms[a] = {a,
                    system.atoms[a].atomic_number,
                    hirsh.charges[a],
                    hirsh.charges[a] - fp[a],
                    hirsh.charges[a] + fm[a],
                    fp[a],
                    fm[a],
                    f0,
                    df,
                    res.electrophilicity_ev * fp[a],
                    res.electrophilicity_ev * fm[a]};
    if (df > best_pos) {
      best_pos = df;
      res.top_nuc_attack_atom = a;
    }
    if (df < best_neg) {
      best_neg = df;
      res.top_elec_attack_atom = a;
    }
  }
  return res;
}

/** Compute exact 3-state Finite-Difference CDFT indices from N, N+1 (anion), and N-1 (cation)
 * converged wavefunctions using Hirshfeld charges on the exact same molecular grid. */
inline CdftResult compute_cdft_3state(
    const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
    double energy_n_ha, double energy_np1_ha, double energy_nm1_ha,
    std::span<const std::size_t> occ_n,
    std::span<const generativeqc::scf::reference::EigenResult> ch_n,
    std::span<const std::size_t> occ_np1,
    std::span<const generativeqc::scf::reference::EigenResult> ch_np1,
    std::span<const std::size_t> occ_nm1,
    std::span<const generativeqc::scf::reference::EigenResult> ch_nm1) {
  auto grid_spec = generativeqc::dft::default_grid_spec();
  grid_spec.radial_points = 3;
  generativeqc::dft::MolecularGrid grid(system, grid_spec);

  auto sys_np1 = system;
  sys_np1.charge = system.charge - 1;
  auto sys_nm1 = system;
  sys_nm1.charge = system.charge + 1;

  const auto hn = compute_hirshfeld_on_grid(system, basis, grid, occ_n, ch_n);
  const auto hnp1 = compute_hirshfeld_on_grid(sys_np1, basis, grid, occ_np1, ch_np1);
  const auto hnm1 = compute_hirshfeld_on_grid(sys_nm1, basis, grid, occ_nm1, ch_nm1);

  CdftResult res;
  res.exact_3state = true;
  res.ip_ev = (energy_nm1_ha - energy_n_ha) * kHartreeToEv;
  res.ea_ev = (energy_n_ha - energy_np1_ha) * kHartreeToEv;
  res.mu_ev = -0.5 * (res.ip_ev + res.ea_ev);
  res.eta_ev = std::max(1e-6, res.ip_ev - res.ea_ev);
  res.softness_inv_ev = 1.0 / res.eta_ev;
  res.electrophilicity_ev = (res.mu_ev * res.mu_ev) / (2.0 * res.eta_ev);
  double e_homo_ev = -res.ip_ev;
  bool found_homo = false;
  const std::size_t nch_n = std::min(ch_n.size(), occ_n.size());
  for (std::size_t c = 0; c < nch_n; ++c) {
    if (occ_n[c] > 0 && occ_n[c] <= ch_n[c].values.size()) {
      const double ev = ch_n[c].values[occ_n[c] - 1] * kHartreeToEv;
      if (!found_homo || ev > e_homo_ev) {
        e_homo_ev = ev;
        found_homo = true;
      }
    }
  }
  res.nucleophilicity_ev = e_homo_ev - (-9.12);

  const std::size_t natom = system.atoms.size();
  res.atoms.resize(natom);
  double best_pos = -1e30, best_neg = 1e30;
  for (std::size_t a = 0; a < natom; ++a) {
    const double fp = hn.charges[a] - hnp1.charges[a];
    const double fm = hnm1.charges[a] - hn.charges[a];
    const double f0 = 0.5 * (fp + fm);
    const double df = fp - fm;
    res.atoms[a] = {a,
                    system.atoms[a].atomic_number,
                    hn.charges[a],
                    hnp1.charges[a],
                    hnm1.charges[a],
                    fp,
                    fm,
                    f0,
                    df,
                    res.electrophilicity_ev * fp,
                    res.electrophilicity_ev * fm};
    if (df > best_pos) {
      best_pos = df;
      res.top_nuc_attack_atom = a;
    }
    if (df < best_neg) {
      best_neg = df;
      res.top_elec_attack_atom = a;
    }
  }
  return res;
}

/** Sample 3D Dual Descriptor Delta_f(r) in FMO mode: |psi_LUMO(r)|^2 - |psi_HOMO(r)|^2. */
inline void sample_dual_descriptor_fmo(
    const generativeqc::dft::AoBasis& basis, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels, unsigned nx, unsigned ny,
    unsigned nz, const double* grid, double* output, unsigned capacity) {
  const std::size_t nao = basis.nao;
  const auto [homo, lumo] = select_frontier_orbitals(nao, occupied, channels);
  Eigen::VectorXd c_homo(static_cast<Eigen::Index>(nao));
  Eigen::VectorXd c_lumo(static_cast<Eigen::Index>(nao));
  const auto& ch_homo = channels[homo.channel];
  const auto& ch_lumo = channels[lumo.channel];
  for (std::size_t ao = 0; ao < nao; ++ao) {
    c_homo[static_cast<Eigen::Index>(ao)] = ch_homo.vectors[ao * nao + homo.mo_index];
    c_lumo[static_cast<Eigen::Index>(ao)] = ch_lumo.vectors[ao * nao + lumo.mo_index];
  }
  constexpr std::size_t tile = 64;
  const std::size_t tile_count = (capacity + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::array<double, 3 * tile> points;
    std::vector<double> aos(tile * nao);
    Eigen::VectorXd ph(tile), pl(tile);
    for (std::size_t t = tid; t < tile_count; t += workers) {
      const std::size_t begin = t * tile;
      const auto count = std::min<std::size_t>(tile, capacity - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      for (std::size_t p = 0; p < count; ++p) {
        const auto idx = begin + p;
        points[3 * p + 0] = grid[0] + (idx / (ny * nz)) * grid[3];
        points[3 * p + 1] = grid[1] + ((idx / nz) % ny) * grid[3];
        points[3 * p + 2] = grid[2] + (idx % nz) * grid[3];
      }
      basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          aos.data(), c_idx, static_cast<Eigen::Index>(nao));
      ph.head(c_idx).noalias() = phi * c_homo;
      pl.head(c_idx).noalias() = phi * c_lumo;
      for (std::size_t p = 0; p < count; ++p) {
        const auto pi = static_cast<Eigen::Index>(p);
        output[begin + p] = pl[pi] * pl[pi] - ph[pi] * ph[pi];
      }
    }
  });
}

/** Sample exact 3-state 3D Dual Descriptor: Delta_f(r) = rho(N+1) - 2*rho(N) + rho(N-1). */
inline void sample_dual_descriptor_3state(
    const generativeqc::dft::AoBasis& basis, std::span<const std::size_t> occ_n,
    std::span<const generativeqc::scf::reference::EigenResult> ch_n,
    std::span<const std::size_t> occ_np1,
    std::span<const generativeqc::scf::reference::EigenResult> ch_np1,
    std::span<const std::size_t> occ_nm1,
    std::span<const generativeqc::scf::reference::EigenResult> ch_nm1, unsigned nx, unsigned ny,
    unsigned nz, const double* grid, double* output, unsigned capacity) {
  const std::size_t nao = basis.nao;
  auto build_p = [&](std::span<const std::size_t> occ,
                     std::span<const generativeqc::scf::reference::EigenResult> ch) {
    Eigen::MatrixXd p =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nao));
    const double weight = (ch.size() == 1) ? 2.0 : 1.0;
    for (std::size_t s = 0; s < ch.size(); ++s) {
      const std::size_t nocc = occ[s];
      if (!nocc) continue;
      Eigen::MatrixXd c(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nocc));
      for (std::size_t ao = 0; ao < nao; ++ao)
        for (std::size_t mo = 0; mo < nocc; ++mo)
          c(static_cast<Eigen::Index>(ao), static_cast<Eigen::Index>(mo)) =
              ch[s].vectors[ao * nao + mo];
      p.noalias() += weight * (c * c.transpose());
    }
    return p;
  };
  // Difference density matrix Delta_P = P(N+1) - 2 P(N) + P(N-1):
  // Delta_f(r) = phi(r)^T Delta_P phi(r).
  const Eigen::MatrixXd delta_p =
      build_p(occ_np1, ch_np1) - 2.0 * build_p(occ_n, ch_n) + build_p(occ_nm1, ch_nm1);
  constexpr std::size_t tile = 64;
  const std::size_t tile_count = (capacity + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::array<double, 3 * tile> points;
    std::vector<double> aos(tile * nao);
    Eigen::MatrixXd pd(tile, static_cast<Eigen::Index>(nao));
    for (std::size_t t = tid; t < tile_count; t += workers) {
      const std::size_t begin = t * tile;
      const auto count = std::min<std::size_t>(tile, capacity - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      for (std::size_t p = 0; p < count; ++p) {
        const auto idx = begin + p;
        points[3 * p + 0] = grid[0] + (idx / (ny * nz)) * grid[3];
        points[3 * p + 1] = grid[1] + ((idx / nz) % ny) * grid[3];
        points[3 * p + 2] = grid[2] + (idx % nz) * grid[3];
      }
      basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          aos.data(), c_idx, static_cast<Eigen::Index>(nao));
      pd.topRows(c_idx).noalias() = phi * delta_p;
      for (std::size_t p = 0; p < count; ++p) {
        const auto pi = static_cast<Eigen::Index>(p);
        output[begin + p] = phi.row(pi).dot(pd.row(pi));
      }
    }
  });
}

// ============================================================================
// JSON Serializers
// ============================================================================

inline void write_bond_orders_json(std::ostream& out, const BondOrdersResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"unrestricted\":" << (res.unrestricted ? "true" : "false") << ",\"pairs\":[";
  for (std::size_t i = 0; i < res.pairs.size(); ++i) {
    if (i) out << ',';
    const auto& p = res.pairs[i];
    out << "{\"a\":" << p.a << ",\"b\":" << p.b << ",\"mayer\":";
    num(p.mayer);
    out << ",\"wiberg\":";
    num(p.wiberg);
    out << ",\"distanceAngstrom\":";
    num(p.distance_angstrom);
    out << '}';
  }
  out << "],\"atoms\":[";
  for (std::size_t i = 0; i < res.atoms.size(); ++i) {
    if (i) out << ',';
    const auto& a = res.atoms[i];
    out << "{\"atomIndex\":" << a.atom_index << ",\"atomicNumber\":" << a.atomic_number
        << ",\"mayerValence\":";
    num(a.mayer_valence);
    out << ",\"wibergValence\":";
    num(a.wiberg_valence);
    out << ",\"freeValence\":";
    num(a.free_valence);
    out << '}';
  }
  out << "]}";
}

inline void write_advanced_charges_json(std::ostream& out, const AdvancedChargesResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  auto arr = [&](const std::vector<double>& v) {
    out << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (i) out << ',';
      num(v[i]);
    }
    out << ']';
  };
  out << "{\"hirshfeld\":";
  arr(res.hirshfeld);
  out << ",\"adch\":";
  arr(res.adch);
  out << ",\"chelpg\":";
  arr(res.chelpg);
  out << ",\"resp\":";
  arr(res.resp);
  out << ",\"atomicDipoleNormsDebye\":";
  arr(res.atomic_dipole_norms_debye);
  out << ",\"exactDipoleDebye\":[";
  for (int k = 0; k < 3; ++k) {
    if (k) out << ',';
    num(res.exact_dipole_debye[k]);
  }
  out << "],\"adchDipoleDebye\":[";
  for (int k = 0; k < 3; ++k) {
    if (k) out << ',';
    num(res.adch_dipole_debye[k]);
  }
  out << "],\"adchDipoleErrorDebye\":";
  num(res.adch_dipole_error_debye);
  out << ",\"chelpgRmsdKcalMol\":";
  num(res.chelpg_rmsd_kcal_mol);
  out << ",\"chelpgRrms\":";
  num(res.chelpg_rrms);
  out << ",\"respRmsdKcalMol\":";
  num(res.resp_rmsd_kcal_mol);
  out << ",\"respRrms\":";
  num(res.resp_rrms);
  out << ",\"espGridPoints\":" << res.esp_grid_points << '}';
}

inline void write_qtaim_json(std::ostream& out, const QtaimResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"bcpCount\":" << res.bcp_count << ",\"rcpCount\":" << res.rcp_count
      << ",\"criticalPoints\":[";
  for (std::size_t i = 0; i < res.critical_points.size(); ++i) {
    if (i) out << ',';
    const auto& cp = res.critical_points[i];
    out << "{\"index\":" << cp.index << ",\"kind\":\"" << cp.kind << "\",\"posAngstrom\":[";
    for (int k = 0; k < 3; ++k) {
      if (k) out << ',';
      num(cp.pos_angstrom[k]);
    }
    out << "],\"rho\":";
    num(cp.rho);
    out << ",\"laplacian\":";
    num(cp.laplacian);
    out << ",\"ellipticity\":";
    num(cp.ellipticity);
    out << ",\"kineticG\":";
    num(cp.kinetic_g);
    out << ",\"potentialV\":";
    num(cp.potential_v);
    out << ",\"energyH\":";
    num(cp.energy_h);
    out << ",\"gradNorm\":";
    num(cp.grad_norm);
    out << ",\"espinosaHbKcalMol\":";
    if (cp.espinosa_hb_kcal_mol)
      num(*cp.espinosa_hb_kcal_mol);
    else
      out << "null";
    out << ",\"atomA\":" << cp.atom_a << ",\"atomB\":" << cp.atom_b << ",\"bondPathAngstrom\":[";
    for (std::size_t j = 0; j < cp.bond_path_angstrom.size(); ++j) {
      if (j) out << ',';
      num(cp.bond_path_angstrom[j]);
    }
    out << "]}";
  }
  out << "]}";
}

inline void write_igmh_stats_json(std::ostream& out, const IgmhStats& s) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"maxDgInter\":";
  num(s.max_dg_inter);
  out << ",\"totalDgInterIntegral\":";
  num(s.total_dg_inter_integral);
  out << ",\"atomDeltaG\":[";
  for (std::size_t i = 0; i < s.atom_delta_g.size(); ++i) {
    if (i) out << ',';
    num(s.atom_delta_g[i]);
  }
  out << "],\"atomPercent\":[";
  for (std::size_t i = 0; i < s.atom_percent.size(); ++i) {
    if (i) out << ',';
    num(s.atom_percent[i]);
  }
  out << "]}";
}

inline void write_cdft_json(std::ostream& out, const CdftResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"exact3State\":" << (res.exact_3state ? "true" : "false") << ",\"ipEv\":";
  num(res.ip_ev);
  out << ",\"eaEv\":";
  num(res.ea_ev);
  out << ",\"muEv\":";
  num(res.mu_ev);
  out << ",\"etaEv\":";
  num(res.eta_ev);
  out << ",\"softnessInvEv\":";
  num(res.softness_inv_ev);
  out << ",\"electrophilicityEv\":";
  num(res.electrophilicity_ev);
  out << ",\"nucleophilicityEv\":";
  num(res.nucleophilicity_ev);
  out << ",\"topNucAttackAtom\":" << res.top_nuc_attack_atom
      << ",\"topElecAttackAtom\":" << res.top_elec_attack_atom << ",\"atoms\":[";
  for (std::size_t i = 0; i < res.atoms.size(); ++i) {
    if (i) out << ',';
    const auto& a = res.atoms[i];
    out << "{\"atomIndex\":" << a.atom_index << ",\"atomicNumber\":" << a.atomic_number
        << ",\"qN\":";
    num(a.q_n);
    out << ",\"qNp1\":";
    num(a.q_np1);
    out << ",\"qNm1\":";
    num(a.q_nm1);
    out << ",\"fPlus\":";
    num(a.f_plus);
    out << ",\"fMinus\":";
    num(a.f_minus);
    out << ",\"fZero\":";
    num(a.f_zero);
    out << ",\"dualDesc\":";
    num(a.dual_desc);
    out << ",\"localOmegaPlus\":";
    num(a.local_omega_plus);
    out << ",\"localOmegaMinus\":";
    num(a.local_omega_minus);
    out << '}';
  }
  out << "]}";
}

}  // namespace web_multiwfn
