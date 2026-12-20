#pragma once

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <generativeqc/geometry_optimizer.hpp>
#include <limits>
#include <numbers>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "runtime/web_threads.hpp"

namespace web_vibrations {

inline constexpr double step_bohr = 0.005;

// CODATA 2022 harmonic IR absorption intensity factor (km/mol per e^2 / amu).
inline constexpr double ir_intensity_km_mol_per_au2_amu = 974.8801118403106;

/** Force evaluation payload with optional electric dipole moment (e*Bohr) for IR intensities. */
struct ForceDipole {
  std::vector<double> forces;
  std::optional<std::array<double, 3>> dipole_au;
};

/** Use abridged CIAAW standard atomic weights. Elements without a standard
 * weight have no browser default; do not silently substitute a mass number. */
inline double mass(unsigned atomic_number) {
  constexpr std::array weights{
      0.,     1.0080, 4.0026, 6.94,   9.0122, 10.81,  12.011, 14.007, 15.999, 18.998, 20.180,
      22.990, 24.305, 26.982, 28.085, 30.974, 32.06,  35.45,  39.95,  39.098, 40.078, 44.956,
      47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,  69.723, 72.630,
      74.922, 78.971, 79.904, 83.798, 85.468, 87.62,  88.906, 91.224, 92.906, 95.95,  0.,
      101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29,
      132.91, 137.33, 138.91, 140.12, 140.91, 144.24, 0.,     150.36, 151.96, 157.25, 158.93,
      162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21, 190.23,
      192.22, 195.08, 196.97, 200.59, 204.38, 207.2,  208.98, 0.,     0.,     0.,     0.,
      0.,     0.,     232.04, 231.04, 238.03};
  if (atomic_number >= weights.size() || !weights[atomic_number])
    throw std::invalid_argument(
        "No standard atomic weight is available for an element in this geometry.");
  return weights[atomic_number];
}

/** Emit finite JSON numbers explicitly rather than invalid NaN/Infinity tokens. */
inline void write_number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

/** Compute kJ/mol energy and J/(mol K) entropy/Cv for vibrations plus standard
 * 1 atm ideal-gas translational, rigid-rotor rotational (with exact rotational
 * symmetry number sigma >= 1), and electronic spin contributions.
 * A soft or imaginary mode makes the full harmonic partition function invalid. */
inline void write_thermo(std::ostream& out, std::span<const double> frequencies, double temperature,
                         double total_mass_amu,
                         const std::array<double, 3>& principal_moments_amu_bohr2,
                         Eigen::Index rotation_count, unsigned multiplicity,
                         unsigned symmetry_number = 1) {
  constexpr double gas_constant = 8.31446261815324;
  constexpr double hc_over_k = 1.4387768775039338;
  constexpr double boltzmann = 1.380649e-23;
  constexpr double planck = 6.62607015e-34;
  constexpr double amu_kg = 1.66053906892e-27;
  constexpr double bohr_m = 5.29177210544e-11;
  constexpr double pressure_pa = 101325.0;
  const unsigned sigma = std::max(1u, symmetry_number);
  if (std::ranges::any_of(frequencies, [](double frequency) { return frequency <= 1.; })) {
    out << "null";
    return;
  }
  double zpe = 0, thermal = 0, entropy = 0, heat_capacity = 0;
  for (const double frequency : frequencies) {
    const double kelvin = hc_over_k * frequency;
    zpe += gas_constant * kelvin / 2;
    const double scaled = kelvin / temperature;
    if (scaled > 700.) continue;
    const double exponential = std::exp(-scaled);
    const double vacancy = -std::expm1(-scaled);
    const double occupation = exponential / vacancy;
    thermal += gas_constant * kelvin * occupation;
    entropy += gas_constant * (scaled * occupation - std::log(vacancy));
    heat_capacity += gas_constant * std::pow(scaled / vacancy, 2) * exponential;
  }
  const double internal_energy = zpe + thermal;
  const double free_energy = (internal_energy - temperature * entropy) / 1000;

  // Ideal-gas translational (3 DOF, P = 1 atm) and rigid-rotor (sigma >= 1) terms.
  const double mass_kg = total_mass_amu * amu_kg;
  const double q_trans =
      std::pow(2 * std::numbers::pi * mass_kg * boltzmann * temperature / (planck * planck), 1.5) *
      (boltzmann * temperature / pressure_pa);
  const double u_trans = 1.5 * gas_constant * temperature;
  const double s_trans = gas_constant * (std::log(q_trans) + 2.5);
  double u_rot = 0, s_rot = 0;
  const double moment_scale = amu_kg * bohr_m * bohr_m;
  const double rot_prefactor =
      planck * planck / (8 * std::numbers::pi * std::numbers::pi * boltzmann);
  if (rotation_count == 2) {
    const double moment =
        0.5 * (principal_moments_amu_bohr2[1] + principal_moments_amu_bohr2[2]) * moment_scale;
    const double theta_rot = rot_prefactor / moment;
    const double q_rot = temperature / (static_cast<double>(sigma) * theta_rot);
    u_rot = gas_constant * temperature;
    s_rot = gas_constant * (std::log(q_rot) + 1.0);
  } else if (rotation_count == 3) {
    const double t0 = rot_prefactor / (principal_moments_amu_bohr2[0] * moment_scale);
    const double t1 = rot_prefactor / (principal_moments_amu_bohr2[1] * moment_scale);
    const double t2 = rot_prefactor / (principal_moments_amu_bohr2[2] * moment_scale);
    const double q_rot =
        std::sqrt(std::numbers::pi * temperature * temperature * temperature / (t0 * t1 * t2)) /
        static_cast<double>(sigma);
    u_rot = 1.5 * gas_constant * temperature;
    s_rot = gas_constant * (std::log(q_rot) + 1.5);
  }
  const double s_elec = gas_constant * std::log(static_cast<double>(std::max(1u, multiplicity)));
  const double total_entropy = s_trans + s_rot + entropy + s_elec;
  const double enthalpy_corr =
      (u_trans + u_rot + internal_energy + gas_constant * temperature) / 1000;
  const double gibbs_corr = enthalpy_corr - temperature * total_entropy / 1000;

  if (!std::isfinite(internal_energy) || !std::isfinite(free_energy) || !std::isfinite(entropy) ||
      !std::isfinite(heat_capacity) || !std::isfinite(enthalpy_corr) ||
      !std::isfinite(gibbs_corr) || !std::isfinite(total_entropy)) {
    out << "null";
    return;
  }
  out << "{\"zpeKJMol\":";
  write_number(out, zpe / 1000);
  out << ",\"internalKJMol\":";
  write_number(out, internal_energy / 1000);
  out << ",\"helmholtzKJMol\":";
  write_number(out, free_energy);
  out << ",\"entropyJMolK\":";
  write_number(out, entropy);
  out << ",\"cvJMolK\":";
  write_number(out, heat_capacity);
  out << ",\"pressurePa\":" << pressure_pa << ",\"symmetryNumber\":" << sigma
      << ",\"transInternalKJMol\":";
  write_number(out, u_trans / 1000);
  out << ",\"transEntropyJMolK\":";
  write_number(out, s_trans);
  out << ",\"rotInternalKJMol\":";
  write_number(out, u_rot / 1000);
  out << ",\"rotEntropyJMolK\":";
  write_number(out, s_rot);
  out << ",\"elecEntropyJMolK\":";
  write_number(out, s_elec);
  out << ",\"totalEntropyJMolK\":";
  write_number(out, total_entropy);
  out << ",\"enthalpyCorrectionKJMol\":";
  write_number(out, enthalpy_corr);
  out << ",\"gibbsCorrectionKJMol\":";
  write_number(out, gibbs_corr);
  out << '}';
}

/** Options controlling finite-difference Hessian & dipole-gradient construction. */
struct FdHessianOptions {
  double step = step_bohr;
  int charge = 0;
  bool allow_symmetry = true;
  unsigned max_parallel_displacements = 1U;
  bool want_dipole_grad = true;
  double symmetry_asymmetry_gate = 1e-4;
};

/** Assembled finite-difference Hessian, optional dipole gradient, and work receipt. */
struct FdHessianResult {
  Eigen::MatrixXd hessian;
  Eigen::Matrix<double, 3, Eigen::Dynamic> dipole_grad;
  bool has_ir_intensities = false;
  double asymmetry = 0.0;
  std::size_t evaluated_displacements = 0;
  std::size_t full_displacements = 0;
  std::size_t symmetry_order = 1;
  bool used_symmetry_reduction = false;
  bool used_translation_reduction = false;
};

namespace detail {

struct SymmetryOp {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  std::vector<int> perm;
};

inline Eigen::Matrix3d rotation_matrix(const Eigen::Vector3d& axis, double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double t = 1.0 - c;
  const double x = axis.x(), y = axis.y(), z = axis.z();
  Eigen::Matrix3d R;
  R << c + x * x * t, x * y * t - z * s, x * z * t + y * s, y * x * t + z * s, c + y * y * t,
      y * z * t - x * s, z * x * t - y * s, z * y * t + x * s, c + z * z * t;
  return R;
}

inline Eigen::Vector3d orthogonal_unit(const Eigen::Vector3d& u) {
  Eigen::Vector3d ref = Eigen::Vector3d::UnitX();
  if (std::abs(u.x()) > 0.7) ref = Eigen::Vector3d::UnitY();
  Eigen::Vector3d v = ref - ref.dot(u) * u;
  return v.normalized();
}

/** Detect exact molecular point-group operations (R, perm) in the center-of-mass frame
 * satisfying ||R r_i - r_{perm[i]}|| < 1e-6 Bohr and Z_i == Z_{perm[i]}.
 * Uses finite group closure capped at |G| <= 120 (covers up to Ih and finite D4h subgroup
 * for linear molecules) so Hessian reconstruction is mathematically exact. */
inline std::vector<SymmetryOp> detect_exact_symmetry(
    std::span<const int> numbers, std::span<const double> xyz, const Eigen::Vector3d& center,
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>& inertia_eigen,
    Eigen::Index rotation_count) {
  using Eigen::Matrix3d;
  using Eigen::Vector3d;
  constexpr double sym_tol = 1e-6;
  constexpr std::size_t max_group_order = 120;
  const std::size_t natoms = numbers.size();

  SymmetryOp identity;
  identity.R = Matrix3d::Identity();
  identity.perm.resize(natoms);
  for (std::size_t i = 0; i < natoms; ++i) identity.perm[i] = static_cast<int>(i);
  if (natoms <= 1) return {identity};

  std::vector<Vector3d> centered(natoms);
  std::vector<double> radii(natoms);
  for (std::size_t i = 0; i < natoms; ++i) {
    centered[i] = Eigen::Map<const Vector3d>(xyz.data() + 3 * i) - center;
    radii[i] = centered[i].norm();
  }

  auto verify_op = [&](const Matrix3d& R, std::vector<int>& perm) -> bool {
    if ((R.transpose() * R - Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-8) return false;
    perm.assign(natoms, -1);
    std::vector<bool> used(natoms, false);
    for (std::size_t i = 0; i < natoms; ++i) {
      const Vector3d mapped = R * centered[i];
      int best = -1;
      double best_dist = sym_tol;
      for (std::size_t j = 0; j < natoms; ++j) {
        if (used[j] || numbers[j] != numbers[i]) continue;
        const double dist = (mapped - centered[j]).norm();
        if (dist < best_dist) {
          best_dist = dist;
          best = static_cast<int>(j);
        }
      }
      if (best < 0) return false;
      perm[i] = best;
      used[static_cast<std::size_t>(best)] = true;
    }
    return true;
  };

  std::vector<Vector3d> axes;
  auto add_axis = [&](const Vector3d& raw) {
    const double nrm = raw.norm();
    if (nrm < 1e-8) return;
    Vector3d u = raw / nrm;
    // Canonicalize sign so +u and -u deduplicate cleanly.
    for (int k = 0; k < 3; ++k) {
      if (std::abs(u[k]) > 1e-6) {
        if (u[k] < 0.0) u = -u;
        break;
      }
    }
    for (const auto& existing : axes) {
      if ((existing - u).norm() < 1e-5) return;
    }
    axes.push_back(u);
  };

  const bool is_linear = (rotation_count == 2);
  Vector3d linear_axis = Vector3d::UnitZ();
  if (is_linear) {
    double max_r = 0.0;
    for (std::size_t i = 0; i < natoms; ++i) {
      if (radii[i] > max_r) {
        max_r = radii[i];
        linear_axis = centered[i] / radii[i];
      }
    }
    const Vector3d v1 = orthogonal_unit(linear_axis);
    const Vector3d v2 = linear_axis.cross(v1).normalized();
    add_axis(linear_axis);
    add_axis(v1);
    add_axis(v2);
    add_axis((v1 + v2).normalized());
  } else {
    if (inertia_eigen.info() == Eigen::Success) {
      for (int c = 0; c < 3; ++c) add_axis(inertia_eigen.eigenvectors().col(c));
    }
    for (std::size_t i = 0; i < natoms; ++i) add_axis(centered[i]);
    for (std::size_t i = 0; i < natoms; ++i) {
      for (std::size_t j = i + 1; j < natoms; ++j) {
        if (numbers[i] != numbers[j] || std::abs(radii[i] - radii[j]) > 1e-4) continue;
        add_axis(centered[i] - centered[j]);
        add_axis(centered[i] + centered[j]);
        add_axis(centered[i].cross(centered[j]));
      }
    }
    if (natoms <= 24) {
      for (std::size_t i = 0; i < natoms; ++i) {
        for (std::size_t j = i + 1; j < natoms; ++j) {
          if (numbers[i] != numbers[j] || std::abs(radii[i] - radii[j]) > 1e-4) continue;
          for (std::size_t k = j + 1; k < natoms; ++k) {
            if (numbers[k] != numbers[i] || std::abs(radii[k] - radii[i]) > 1e-4) continue;
            add_axis((centered[j] - centered[i]).cross(centered[k] - centered[i]));
            add_axis(centered[i] + centered[j] + centered[k]);
          }
        }
      }
    }
  }

  std::vector<SymmetryOp> group;
  group.push_back(identity);
  std::vector<SymmetryOp> generators;

  auto contains_matrix = [&](const Matrix3d& R) -> bool {
    for (const auto& op : group) {
      if ((op.R - R).norm() < 1e-5) return true;
    }
    return false;
  };

  auto try_add_generator = [&](const Matrix3d& R) {
    if (group.size() >= max_group_order || contains_matrix(R)) return;
    std::vector<int> perm;
    if (verify_op(R, perm)) {
      SymmetryOp op{R, std::move(perm)};
      generators.push_back(op);
      group.push_back(std::move(op));
    }
  };

  // Inversion -I.
  try_add_generator(-Matrix3d::Identity());

  for (const auto& axis : axes) {
    const Matrix3d refl = Matrix3d::Identity() - 2.0 * axis * axis.transpose();
    try_add_generator(refl);
    if (is_linear && std::abs(axis.dot(linear_axis)) > 1.0 - 1e-5) {
      // Finite D4h/C4v subgroup along the linear axis gives exact perpendicular axis collapse.
      try_add_generator(rotation_matrix(axis, std::numbers::pi));
      try_add_generator(rotation_matrix(axis, 0.5 * std::numbers::pi));
      continue;
    }
    for (const int order : {2, 3, 4, 5, 6}) {
      const double angle = 2.0 * std::numbers::pi / static_cast<double>(order);
      const Matrix3d rot = rotation_matrix(axis, angle);
      try_add_generator(rot);
      if (order == 4 || order == 6) try_add_generator(refl * rot);
    }
  }

  // BFS finite group closure under composition, re-verifying every element directly.
  for (std::size_t idx = 0; idx < group.size() && group.size() < max_group_order; ++idx) {
    const Matrix3d cur_R = group[idx].R;
    for (const auto& gen : generators) {
      if (group.size() >= max_group_order) break;
      const Matrix3d prod = cur_R * gen.R;
      if (contains_matrix(prod)) continue;
      std::vector<int> perm;
      if (verify_op(prod, perm)) {
        group.push_back(SymmetryOp{prod, std::move(perm)});
      }
    }
  }
  return group;
}

/** Detect the exact rotational symmetry number (sigma >= 1) of a molecular geometry
 * in the center-of-mass frame for rigid-rotor thermochemistry:
 *   - Monatomic (rotation_count == 0): sigma = 1.
 *   - Linear (rotation_count == 2): sigma = 2 if centrosymmetric (D_inf_h, e.g. CO2/H2/C2H2),
 *     else sigma = 1 (C_inf_v, e.g. HCl/HCN/CO).
 *   - Nonlinear (rotation_count == 3): order of the proper rotational subgroup G+ = G intersect
 * SO(3) (C1/Cs/Ci -> 1, Cn/Cnv/Cnh -> n, Dn/Dnh/Dnd -> 2n, S2n -> n, T/Td/Th -> 12, O/Oh -> 24,
 * I/Ih -> 60). Uses a geometry tolerance of `sym_tol = 2e-2` Bohr (~0.01 Å) so converged BFGS/RFO
 * geometries with 1e-4..1e-3 Bohr numerical drift still receive their exact symmetry number,
 * while deduplicating proper rotations by Frobenius distance (< 0.15, well below the minimum
 * separation 2*sqrt(2)*sin(pi/12) = 0.73 between distinct rotations of order <= 12). */
inline unsigned detect_rotational_symmetry_number(
    std::span<const int> numbers, std::span<const double> xyz, const Eigen::Vector3d& center,
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>& inertia_eigen,
    Eigen::Index rotation_count, double sym_tol = 2e-2) {
  using Eigen::Matrix3d;
  using Eigen::Vector3d;
  const std::size_t natoms = numbers.size();
  if (natoms <= 1 || rotation_count <= 0) return 1u;

  std::vector<Vector3d> centered(natoms);
  std::vector<double> radii(natoms);
  for (std::size_t i = 0; i < natoms; ++i) {
    centered[i] = Eigen::Map<const Vector3d>(xyz.data() + 3 * i) - center;
    radii[i] = centered[i].norm();
  }

  auto verify_op = [&](const Matrix3d& R, double tol,
                       std::vector<int>* perm_out = nullptr) -> bool {
    std::vector<bool> used(natoms, false);
    if (perm_out) perm_out->assign(natoms, -1);
    for (std::size_t i = 0; i < natoms; ++i) {
      const Vector3d mapped = R * centered[i];
      int best = -1;
      double best_dist = tol;
      for (std::size_t j = 0; j < natoms; ++j) {
        if (used[j] || numbers[j] != numbers[i]) continue;
        const double dist = (mapped - centered[j]).norm();
        if (dist < best_dist) {
          best_dist = dist;
          best = static_cast<int>(j);
        }
      }
      if (best < 0) return false;
      used[static_cast<std::size_t>(best)] = true;
      if (perm_out) (*perm_out)[i] = best;
    }
    return true;
  };

  // Linear molecules (rotation_count == 2): D_inf_h (inversion valid) -> 2, C_inf_v -> 1.
  if (rotation_count == 2) {
    return verify_op(-Matrix3d::Identity(), sym_tol) ? 2u : 1u;
  }

  std::vector<Vector3d> axes;
  auto add_axis = [&](const Vector3d& raw) {
    const double nrm = raw.norm();
    if (nrm < 1e-6) return;
    Vector3d u = raw / nrm;
    for (int k = 0; k < 3; ++k) {
      if (std::abs(u[k]) > 1e-6) {
        if (u[k] < 0.0) u = -u;
        break;
      }
    }
    for (const auto& existing : axes) {
      if ((existing - u).norm() < 5e-3) return;
    }
    axes.push_back(u);
  };

  if (inertia_eigen.info() == Eigen::Success) {
    const auto& V = inertia_eigen.eigenvectors();
    for (int c = 0; c < 3; ++c) add_axis(V.col(c));
    for (int a = 0; a < 3; ++a) {
      for (int b = a + 1; b < 3; ++b) {
        add_axis(V.col(a) + V.col(b));
        add_axis(V.col(a) - V.col(b));
      }
    }
  }
  for (std::size_t i = 0; i < natoms; ++i) {
    if (radii[i] > sym_tol) add_axis(centered[i]);
  }

  // Group non-origin atoms into radial equivalence shells (smallest shells first).
  struct AtomItem {
    std::size_t idx;
    int z;
    double r;
  };
  std::vector<AtomItem> items;
  items.reserve(natoms);
  for (std::size_t i = 0; i < natoms; ++i) {
    if (radii[i] > std::max(sym_tol, 0.05)) items.push_back({i, numbers[i], radii[i]});
  }
  std::sort(items.begin(), items.end(), [](const AtomItem& a, const AtomItem& b) {
    return a.z != b.z ? a.z < b.z : a.r < b.r;
  });
  struct Shell {
    int z;
    double r_ref;
    std::vector<std::size_t> atoms;
  };
  const double shell_tol = std::max(sym_tol * 3.0, 0.2);
  std::vector<Shell> shells;
  for (const auto& it : items) {
    if (!shells.empty() && shells.back().z == it.z &&
        std::abs(it.r - shells.back().r_ref) <= shell_tol) {
      shells.back().atoms.push_back(it.idx);
    } else {
      shells.push_back({it.z, it.r, {it.idx}});
    }
  }
  std::sort(shells.begin(), shells.end(), [](const Shell& a, const Shell& b) {
    return a.atoms.size() != b.atoms.size() ? a.atoms.size() < b.atoms.size() : a.r_ref < b.r_ref;
  });

  const std::size_t shell_limit = std::min<std::size_t>(shells.size(), 3);
  for (std::size_t si = 0; si < shell_limit; ++si) {
    const auto& atoms = shells[si].atoms;
    const std::size_t m = atoms.size();
    if (m <= 24) {
      for (std::size_t a = 0; a < m; ++a) {
        const Vector3d& ra = centered[atoms[a]];
        for (std::size_t b = a + 1; b < m; ++b) {
          const Vector3d& rb = centered[atoms[b]];
          add_axis(ra + rb);
          add_axis(ra - rb);
          add_axis(ra.cross(rb));
        }
      }
      const std::size_t tri_limit = std::min<std::size_t>(m, 14);
      for (std::size_t a = 0; a < tri_limit; ++a) {
        const Vector3d& ra = centered[atoms[a]];
        for (std::size_t b = a + 1; b < tri_limit; ++b) {
          const Vector3d& rb = centered[atoms[b]];
          const Vector3d ab = rb - ra;
          for (std::size_t c = b + 1; c < tri_limit; ++c) {
            const Vector3d& rc = centered[atoms[c]];
            add_axis(ab.cross(rc - ra));
            add_axis(ra + rb + rc);
          }
        }
      }
    } else {
      // Large shells (e.g. C60 Ih): sample 4 nearest neighbors per atom in O(m^2) to recover
      // all pentagon C5, hexagon C3, and bond-midpoint C2 axes cleanly.
      constexpr std::size_t k_near = 4;
      std::vector<std::pair<double, std::size_t>> dists;
      dists.reserve(m);
      for (std::size_t a = 0; a < m; ++a) {
        const Vector3d& ra = centered[atoms[a]];
        dists.clear();
        for (std::size_t b = 0; b < m; ++b) {
          if (a == b) continue;
          dists.push_back({(ra - centered[atoms[b]]).norm(), atoms[b]});
        }
        const std::size_t kn = std::min(k_near, dists.size());
        std::nth_element(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(kn),
                         dists.end(),
                         [](const auto& x, const auto& y) { return x.first < y.first; });
        for (std::size_t p = 0; p < kn; ++p) {
          const Vector3d& rp = centered[dists[p].second];
          add_axis(ra + rp);
          add_axis(ra - rp);
          for (std::size_t q = p + 1; q < kn; ++q) {
            const Vector3d& rq = centered[dists[q].second];
            add_axis((rp - ra).cross(rq - ra));
            add_axis(ra + rp + rq);
          }
        }
      }
    }
  }

  // Proper rotational subgroup elements paired with their induced atom permutation.
  // For any genuinely non-linear geometry the action of G+ <= SO(3) on atoms is faithful,
  // so deduplicating by atom permutation as well as rotation matrix prevents near-linear
  // geometries (where inertia gives rotation_count == 3) from counting spurious axial
  // rotations that all induce the identity permutation on atoms.
  struct ProperOp {
    Matrix3d R;
    std::vector<int> perm;
  };
  constexpr std::size_t max_proper_order = 60;
  constexpr double mat_dedup_tol = 0.15;
  std::vector<ProperOp> proper_group;
  std::vector<int> identity_perm(natoms);
  for (std::size_t i = 0; i < natoms; ++i) identity_perm[i] = static_cast<int>(i);
  proper_group.push_back({Matrix3d::Identity(), std::move(identity_perm)});
  std::vector<Matrix3d> generators;

  auto contains_rot = [&](const Matrix3d& R) -> bool {
    for (const auto& existing : proper_group) {
      if ((existing.R - R).norm() < mat_dedup_tol) return true;
    }
    return false;
  };

  auto contains_perm = [&](const std::vector<int>& perm) -> bool {
    for (const auto& existing : proper_group) {
      if (existing.perm == perm) return true;
    }
    return false;
  };

  std::vector<int> cand_perm;
  auto try_add_gen = [&](const Matrix3d& R) {
    if (proper_group.size() >= max_proper_order || contains_rot(R)) return;
    if (verify_op(R, sym_tol, &cand_perm) && !contains_perm(cand_perm)) {
      generators.push_back(R);
      proper_group.push_back({R, cand_perm});
    }
  };

  for (const auto& axis : axes) {
    for (const int order : {2, 3, 4, 5, 6, 7, 8, 10, 12}) {
      const double angle = 2.0 * std::numbers::pi / static_cast<double>(order);
      try_add_gen(rotation_matrix(axis, angle));
    }
  }

  // BFS closure of the proper rotational subgroup G+ <= SO(3).
  const double closure_tol = sym_tol * 1.5;
  for (std::size_t idx = 0; idx < proper_group.size() && proper_group.size() < max_proper_order;
       ++idx) {
    const Matrix3d cur_R = proper_group[idx].R;
    for (const auto& gen : generators) {
      if (proper_group.size() >= max_proper_order) break;
      const Matrix3d prod = cur_R * gen;
      if (contains_rot(prod)) continue;
      if (verify_op(prod, closure_tol, &cand_perm) && !contains_perm(cand_perm)) {
        proper_group.push_back({prod, cand_perm});
      }
    }
  }
  return static_cast<unsigned>(std::max<std::size_t>(1, proper_group.size()));
}

enum class AxisEvalMode { PlusMinus, PlusOnly, MappedFromAxis };

struct AxisPlan {
  AxisEvalMode mode = AxisEvalMode::PlusMinus;
  int op_idx = -1;     // flip op for PlusOnly, mapping op for MappedFromAxis
  int src_axis = -1;   // earlier axis m < k for MappedFromAxis
  double sign = 1.0;   // +1 or -1 such that op.R * e_m = sign * e_k
  int plus_task = -1;  // index in displacement task list
  int minus_task = -1;
};

struct OrbitPlan {
  int representative = -1;
  std::vector<int> members;
  std::vector<int> member_op_idx;  // group[member_op_idx[m]].perm[rep] == members[m]
  Eigen::Matrix3d frame = Eigen::Matrix3d::Identity();
  std::array<AxisPlan, 3> axes;
  bool skipped_by_translation = false;
  std::size_t displacement_count = 0;
};

struct DisplacementTask {
  int atom = 0;
  Eigen::Vector3d delta_bohr = Eigen::Vector3d::Zero();
};

/** Build an optimal orthonormal local displacement frame E_r = [e0, e1, e2] aligned
 * to site-symmetry mirror normals and rotation axes fixing representative atom r. */
inline Eigen::Matrix3d choose_site_frame(int rep, const std::vector<SymmetryOp>& group) {
  using Eigen::Matrix3d;
  using Eigen::Vector3d;
  std::vector<Vector3d> mirror_normals;
  std::vector<Vector3d> c2_axes;
  std::vector<Vector3d> rot_axes;

  auto push_unique = [](std::vector<Vector3d>& list, const Vector3d& raw) {
    const double nrm = raw.norm();
    if (nrm < 1e-8) return;
    Vector3d u = raw / nrm;
    for (const auto& existing : list) {
      if (std::abs(existing.dot(u)) > 1.0 - 1e-5) return;
    }
    list.push_back(u);
  };

  for (const auto& op : group) {
    if (op.perm[static_cast<std::size_t>(rep)] != rep) continue;
    const double det = op.R.determinant();
    const double tr = op.R.trace();
    if (det < 0.0 && std::abs(tr - 1.0) < 1e-5) {
      // Pure reflection: eigenvector with eigenvalue -1 is any nonzero column of (I - R).
      const Matrix3d m = Matrix3d::Identity() - op.R;
      for (int c = 0; c < 3; ++c) {
        if (m.col(c).norm() > 1e-5) {
          push_unique(mirror_normals, m.col(c));
          break;
        }
      }
    } else if (det > 0.0 && std::abs(tr + 1.0) < 1e-5) {
      // C2 rotation: eigenvector with eigenvalue +1 is any nonzero column of (I + R).
      const Matrix3d p = Matrix3d::Identity() + op.R;
      for (int c = 0; c < 3; ++c) {
        if (p.col(c).norm() > 1e-5) {
          push_unique(c2_axes, p.col(c));
          break;
        }
      }
    } else if (det > 0.0 && std::abs(tr - 3.0) > 1e-5) {
      // Higher-order proper rotation: axial vector of (R - R^T).
      Vector3d ax(op.R(2, 1) - op.R(1, 2), op.R(0, 2) - op.R(2, 0), op.R(1, 0) - op.R(0, 1));
      push_unique(rot_axes, ax);
    }
  }

  auto make_frame = [](const Vector3d& e0, const Vector3d& e1) {
    Matrix3d E;
    const Vector3d u0 = e0.normalized();
    const Vector3d u1 = (e1 - e1.dot(u0) * u0).normalized();
    const Vector3d u2 = u0.cross(u1).normalized();
    E.col(0) = u0;
    E.col(1) = u1;
    E.col(2) = u2;
    return E;
  };

  // Prefer two orthogonal reflection normals (e.g., C2v site in C6H6 / C2H4 / H2O-O).
  for (std::size_t i = 0; i < mirror_normals.size(); ++i) {
    for (std::size_t j = i + 1; j < mirror_normals.size(); ++j) {
      if (std::abs(mirror_normals[i].dot(mirror_normals[j])) < 1e-5) {
        return make_frame(mirror_normals[i], mirror_normals[j]);
      }
    }
  }
  // One reflection normal + orthogonal C2 or higher rotation axis.
  if (!mirror_normals.empty()) {
    const Vector3d n = mirror_normals[0];
    for (const auto& a : c2_axes) {
      if (std::abs(n.dot(a)) < 1e-5) return make_frame(n, a.cross(n));
    }
    for (const auto& a : rot_axes) {
      if (std::abs(n.dot(a)) < 1e-5) return make_frame(n, a.cross(n));
    }
    return make_frame(n, orthogonal_unit(n));
  }
  // Pure C2 axis: both perpendicular directions are flipped by C2.
  if (!c2_axes.empty()) {
    const Vector3d a = c2_axes[0];
    const Vector3d e0 = orthogonal_unit(a);
    return make_frame(e0, a.cross(e0));
  }
  return Matrix3d::Identity();
}

}  // namespace detail

/** Compute the Cartesian Hessian (Hartree/Bohr^2) and optional dipole gradient (e) by
 * central finite differences with exact point-group orbit reduction, site-symmetry
 * displacement reduction, and singleton-orbit translational invariance.
 * Fails closed to full 6N central finite differences if reconstructed asymmetry exceeds
 * options.symmetry_asymmetry_gate. */
template <typename Force, typename Progress>
FdHessianResult compute_fd_hessian(
    std::span<const int> numbers, std::span<const double> xyz,
    std::span<const double> central_forces, const Eigen::Vector3d& center,
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>& inertia_eigen,
    Eigen::Index rotation_count, const FdHessianOptions& options, Force&& force,
    Progress&& progress) {
  using Eigen::Index;
  using Eigen::Matrix3d;
  using Eigen::MatrixXd;
  using Eigen::Vector3d;
  using Eigen::VectorXd;

  const std::size_t natoms = numbers.size();
  const std::size_t size = xyz.size();
  const auto dimension = static_cast<Index>(size);
  const std::size_t full_displacements = 2 * size;
  const double step = options.step;

  auto eval_displacement = [&](unsigned tid, std::span<const double> point) -> ForceDipole {
    if constexpr (std::is_invocable_v<Force, unsigned, std::span<const double>>) {
      auto raw = force(tid, point);
      if constexpr (std::is_same_v<std::decay_t<decltype(raw)>, ForceDipole>) {
        return raw;
      } else {
        return ForceDipole{std::move(raw), std::nullopt};
      }
    } else {
      (void)tid;
      auto raw = force(point);
      if constexpr (std::is_same_v<std::decay_t<decltype(raw)>, ForceDipole>) {
        return raw;
      } else {
        return ForceDipole{std::move(raw), std::nullopt};
      }
    }
  };

  auto run_plan = [&](bool use_symmetry) -> FdHessianResult {
    FdHessianResult out;
    out.hessian = MatrixXd::Zero(dimension, dimension);
    out.dipole_grad = Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(3, dimension);
    out.has_ir_intensities = options.want_dipole_grad;
    out.full_displacements = full_displacements;

    std::vector<detail::SymmetryOp> group;
    if (use_symmetry) {
      group = detail::detect_exact_symmetry(numbers, xyz, center, inertia_eigen, rotation_count);
    } else {
      detail::SymmetryOp id;
      id.R = Matrix3d::Identity();
      id.perm.resize(natoms);
      for (std::size_t i = 0; i < natoms; ++i) id.perm[i] = static_cast<int>(i);
      group.push_back(std::move(id));
    }
    out.symmetry_order = group.size();

    // Partition atoms into symmetry orbits.
    std::vector<bool> assigned(natoms, false);
    std::vector<detail::OrbitPlan> orbits;
    for (std::size_t a = 0; a < natoms; ++a) {
      if (assigned[a]) continue;
      detail::OrbitPlan orbit;
      orbit.representative = static_cast<int>(a);
      orbit.members.push_back(static_cast<int>(a));
      orbit.member_op_idx.push_back(0);
      assigned[a] = true;
      for (std::size_t op_i = 0; op_i < group.size(); ++op_i) {
        const int mapped = group[op_i].perm[a];
        if (!assigned[static_cast<std::size_t>(mapped)]) {
          assigned[static_cast<std::size_t>(mapped)] = true;
          orbit.members.push_back(mapped);
          orbit.member_op_idx.push_back(static_cast<int>(op_i));
        }
      }
      orbit.frame = use_symmetry ? detail::choose_site_frame(orbit.representative, group)
                                 : Matrix3d::Identity();

      // Plan the 3 local displacement axes for this orbit representative.
      for (int k = 0; k < 3; ++k) {
        auto& ap = orbit.axes[static_cast<std::size_t>(k)];
        ap.mode = detail::AxisEvalMode::PlusMinus;
        const Vector3d ek = orbit.frame.col(k);
        if (use_symmetry && group.size() > 1) {
          // 1) Check if an earlier axis m < k maps exactly onto +/-e_k via site symmetry.
          bool mapped = false;
          for (int m = 0; m < k && !mapped; ++m) {
            const Vector3d em = orbit.frame.col(m);
            for (std::size_t op_i = 0; op_i < group.size(); ++op_i) {
              if (group[op_i].perm[static_cast<std::size_t>(orbit.representative)] !=
                  orbit.representative)
                continue;
              const Vector3d rem = group[op_i].R * em;
              if ((rem - ek).norm() < 1e-6) {
                ap.mode = detail::AxisEvalMode::MappedFromAxis;
                ap.op_idx = static_cast<int>(op_i);
                ap.src_axis = m;
                ap.sign = 1.0;
                mapped = true;
                break;
              }
              if ((rem + ek).norm() < 1e-6) {
                ap.mode = detail::AxisEvalMode::MappedFromAxis;
                ap.op_idx = static_cast<int>(op_i);
                ap.src_axis = m;
                ap.sign = -1.0;
                mapped = true;
                break;
              }
            }
          }
          if (mapped) continue;
          // 2) Check if a site-symmetry op flips e_k -> -e_k (requires only +step).
          for (std::size_t op_i = 0; op_i < group.size(); ++op_i) {
            if (group[op_i].perm[static_cast<std::size_t>(orbit.representative)] !=
                orbit.representative)
              continue;
            if ((group[op_i].R * ek + ek).norm() < 1e-6) {
              ap.mode = detail::AxisEvalMode::PlusOnly;
              ap.op_idx = static_cast<int>(op_i);
              break;
            }
          }
        }
      }
      orbit.displacement_count = 0;
      for (const auto& ap : orbit.axes) {
        if (ap.mode == detail::AxisEvalMode::PlusMinus)
          orbit.displacement_count += 2;
        else if (ap.mode == detail::AxisEvalMode::PlusOnly)
          orbit.displacement_count += 1;
      }
      orbits.push_back(std::move(orbit));
    }

    // Eliminate one singleton orbit via exact translational invariance (sum_A H_{B,A} = 0,
    // sum_A dmu/dR_A = Q_tot * I_3) whenever total force conservation holds at the center.
    bool net_force_conserved = false;
    if (use_symmetry && natoms >= 2 && orbits.size() >= 2 && central_forces.size() == size) {
      Vector3d net_force = Vector3d::Zero();
      for (std::size_t a = 0; a < natoms; ++a) {
        net_force += Eigen::Map<const Vector3d>(central_forces.data() + 3 * a);
      }
      net_force_conserved = net_force.norm() < 1e-5;
    }

    int skipped_singleton_atom = -1;
    if (net_force_conserved) {
      int best_orbit = -1;
      std::size_t best_savings = 0;
      for (std::size_t oi = 0; oi < orbits.size(); ++oi) {
        if (orbits[oi].members.size() != 1) continue;
        // Tie-break toward higher orbit index so C1 molecules skip the last atom.
        if (best_orbit < 0 || orbits[oi].displacement_count >= best_savings) {
          best_orbit = static_cast<int>(oi);
          best_savings = orbits[oi].displacement_count;
        }
      }
      if (best_orbit >= 0) {
        orbits[static_cast<std::size_t>(best_orbit)].skipped_by_translation = true;
        skipped_singleton_atom = orbits[static_cast<std::size_t>(best_orbit)].representative;
        out.used_translation_reduction = true;
      }
    }

    // Flatten displacement tasks for all evaluated orbits.
    std::vector<detail::DisplacementTask> tasks;
    for (auto& orbit : orbits) {
      if (orbit.skipped_by_translation) continue;
      for (int k = 0; k < 3; ++k) {
        auto& ap = orbit.axes[static_cast<std::size_t>(k)];
        const Vector3d ek = orbit.frame.col(k);
        if (ap.mode == detail::AxisEvalMode::PlusMinus) {
          ap.plus_task = static_cast<int>(tasks.size());
          tasks.push_back({orbit.representative, step * ek});
          ap.minus_task = static_cast<int>(tasks.size());
          tasks.push_back({orbit.representative, -step * ek});
        } else if (ap.mode == detail::AxisEvalMode::PlusOnly) {
          ap.plus_task = static_cast<int>(tasks.size());
          tasks.push_back({orbit.representative, step * ek});
        }
      }
    }

    out.evaluated_displacements = tasks.size();
    out.used_symmetry_reduction =
        use_symmetry && (tasks.size() < full_displacements) && (group.size() > 1);

    auto report_scaled_progress = [&](std::size_t completed) {
      if (tasks.empty()) {
        progress(full_displacements);
        return;
      }
      const std::size_t scaled = std::max<std::size_t>(
          1, (completed * full_displacements + tasks.size() / 2) / tasks.size());
      progress(std::min(scaled, full_displacements));
    };

    std::vector<ForceDipole> results(tasks.size());
    const unsigned nthreads =
        options.max_parallel_displacements > 1U
            ? std::min(options.max_parallel_displacements,
                       generativeqc::runtime::web_threads::worker_count(tasks.size()))
            : 1U;
    if (nthreads <= 1U) {
      std::vector<double> displaced(xyz.begin(), xyz.end());
      for (std::size_t t = 0; t < tasks.size(); ++t) {
        const auto a = static_cast<std::size_t>(tasks[t].atom);
        for (int c = 0; c < 3; ++c) displaced[3 * a + c] = xyz[3 * a + c] + tasks[t].delta_bohr[c];
        auto res = eval_displacement(0U, displaced);
        for (int c = 0; c < 3; ++c) displaced[3 * a + c] = xyz[3 * a + c];
        if (res.forces.size() != size)
          throw std::runtime_error("Incomplete force vector for a displaced geometry.");
        results[t] = std::move(res);
        report_scaled_progress(t + 1);
      }
    } else {
      std::atomic<std::size_t> completed{0};
      generativeqc::runtime::web_threads::run_parallel(
          nthreads, [&](unsigned tid, unsigned total_workers) {
            std::vector<double> displaced(xyz.begin(), xyz.end());
            for (std::size_t t = tid; t < tasks.size(); t += total_workers) {
              const auto a = static_cast<std::size_t>(tasks[t].atom);
              for (int c = 0; c < 3; ++c)
                displaced[3 * a + c] = xyz[3 * a + c] + tasks[t].delta_bohr[c];
              auto res = eval_displacement(tid, displaced);
              for (int c = 0; c < 3; ++c) displaced[3 * a + c] = xyz[3 * a + c];
              if (res.forces.size() != size)
                throw std::runtime_error("Incomplete force vector for a displaced geometry.");
              results[t] = std::move(res);
              const auto done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
              // Only tid == 0 touches Emscripten's main-worker JS progress hook.
              if (tid == 0U) report_scaled_progress(done);
            }
          });
      progress(full_displacements);
    }

    const double q_tot = static_cast<double>(options.charge);
    const Vector3d q_com = q_tot * center;

    // Reconstruct Hessian columns and dipole derivatives for every evaluated orbit and its members.
    for (const auto& orbit : orbits) {
      if (orbit.skipped_by_translation) continue;
      const int rep = orbit.representative;
      std::array<VectorXd, 3> h_dir;
      std::array<Vector3d, 3> d_dir{Vector3d::Zero(), Vector3d::Zero(), Vector3d::Zero()};
      for (int k = 0; k < 3; ++k) {
        const auto& ap = orbit.axes[static_cast<std::size_t>(k)];
        h_dir[static_cast<std::size_t>(k)] = VectorXd::Zero(dimension);
        if (ap.mode == detail::AxisEvalMode::PlusMinus) {
          const auto& plus = results[static_cast<std::size_t>(ap.plus_task)];
          const auto& minus = results[static_cast<std::size_t>(ap.minus_task)];
          h_dir[static_cast<std::size_t>(k)] =
              (Eigen::Map<const VectorXd>(minus.forces.data(), dimension) -
               Eigen::Map<const VectorXd>(plus.forces.data(), dimension)) /
              (2.0 * step);
          if (out.has_ir_intensities) {
            if (plus.dipole_au && minus.dipole_au) {
              const Vector3d mp((*plus.dipole_au)[0], (*plus.dipole_au)[1], (*plus.dipole_au)[2]);
              const Vector3d mm((*minus.dipole_au)[0], (*minus.dipole_au)[1],
                                (*minus.dipole_au)[2]);
              d_dir[static_cast<std::size_t>(k)] = (mp - mm) / (2.0 * step);
            } else {
              out.has_ir_intensities = false;
            }
          }
        } else if (ap.mode == detail::AxisEvalMode::PlusOnly) {
          const auto& plus = results[static_cast<std::size_t>(ap.plus_task)];
          const auto& op = group[static_cast<std::size_t>(ap.op_idx)];
          VectorXd f_minus(dimension);
          for (std::size_t i = 0; i < natoms; ++i) {
            const Vector3d fi = Eigen::Map<const Vector3d>(plus.forces.data() + 3 * i);
            f_minus.segment<3>(3 * op.perm[i]) = op.R * fi;
          }
          h_dir[static_cast<std::size_t>(k)] =
              (f_minus - Eigen::Map<const VectorXd>(plus.forces.data(), dimension)) / (2.0 * step);
          if (out.has_ir_intensities) {
            if (plus.dipole_au) {
              const Vector3d mp((*plus.dipole_au)[0], (*plus.dipole_au)[1], (*plus.dipole_au)[2]);
              // Rotate COM-referenced dipole: mu(-delta) - Q*com = R * (mu(+delta) - Q*com).
              const Vector3d mm = q_com + op.R * (mp - q_com);
              d_dir[static_cast<std::size_t>(k)] = (mp - mm) / (2.0 * step);
            } else {
              out.has_ir_intensities = false;
            }
          }
        } else {
          // MappedFromAxis: op.R * e_{src} = sign * e_k with op.perm[rep] == rep.
          const auto& op = group[static_cast<std::size_t>(ap.op_idx)];
          const auto& src_h = h_dir[static_cast<std::size_t>(ap.src_axis)];
          auto& dst_h = h_dir[static_cast<std::size_t>(k)];
          for (std::size_t i = 0; i < natoms; ++i) {
            dst_h.segment<3>(3 * op.perm[i]) = ap.sign * (op.R * src_h.segment<3>(3 * i));
          }
          if (out.has_ir_intensities) {
            d_dir[static_cast<std::size_t>(k)] =
                ap.sign * (op.R * d_dir[static_cast<std::size_t>(ap.src_axis)]);
          }
        }
      }

      // Convert directional columns into Cartesian 3x3 blocks for the representative atom.
      const Matrix3d Et = orbit.frame.transpose();
      for (std::size_t i = 0; i < natoms; ++i) {
        Matrix3d M;
        M.col(0) = h_dir[0].segment<3>(3 * static_cast<Index>(i));
        M.col(1) = h_dir[1].segment<3>(3 * static_cast<Index>(i));
        M.col(2) = h_dir[2].segment<3>(3 * static_cast<Index>(i));
        out.hessian.block<3, 3>(3 * static_cast<Index>(i), 3 * rep) = M * Et;
      }
      if (out.has_ir_intensities) {
        Matrix3d N_dip;
        N_dip.col(0) = d_dir[0];
        N_dip.col(1) = d_dir[1];
        N_dip.col(2) = d_dir[2];
        out.dipole_grad.block<3, 3>(0, 3 * rep) = N_dip * Et;
      }

      // Reconstruct every symmetry-equivalent member a = op.perm[rep] via H_{p[i], a} = R H_{i, r}
      // R^T.
      for (std::size_t mi = 1; mi < orbit.members.size(); ++mi) {
        const int member = orbit.members[mi];
        const auto& op = group[static_cast<std::size_t>(orbit.member_op_idx[mi])];
        const Matrix3d Rt = op.R.transpose();
        for (std::size_t i = 0; i < natoms; ++i) {
          out.hessian.block<3, 3>(3 * op.perm[i], 3 * member) =
              op.R * out.hessian.block<3, 3>(3 * static_cast<Index>(i), 3 * rep) * Rt;
        }
        if (out.has_ir_intensities) {
          out.dipole_grad.block<3, 3>(0, 3 * member) =
              op.R * out.dipole_grad.block<3, 3>(0, 3 * rep) * Rt;
        }
      }
    }

    // Reconstruct the skipped singleton atom via exact translational invariance.
    if (skipped_singleton_atom >= 0) {
      const Index s = 3 * skipped_singleton_atom;
      for (std::size_t i = 0; i < natoms; ++i) {
        Matrix3d sum = Matrix3d::Zero();
        for (std::size_t j = 0; j < natoms; ++j) {
          if (static_cast<int>(j) == skipped_singleton_atom) continue;
          sum += out.hessian.block<3, 3>(3 * static_cast<Index>(i), 3 * static_cast<Index>(j));
        }
        out.hessian.block<3, 3>(3 * static_cast<Index>(i), s) = -sum;
      }
      if (out.has_ir_intensities) {
        Matrix3d sum_dip = Matrix3d::Zero();
        for (std::size_t j = 0; j < natoms; ++j) {
          if (static_cast<int>(j) == skipped_singleton_atom) continue;
          sum_dip += out.dipole_grad.block<3, 3>(0, 3 * static_cast<Index>(j));
        }
        out.dipole_grad.block<3, 3>(0, s) = q_tot * Matrix3d::Identity() - sum_dip;
      }
    }

    if (out.hessian.allFinite()) {
      out.asymmetry = (out.hessian - out.hessian.transpose()).cwiseAbs().maxCoeff();
    } else {
      out.asymmetry = std::numeric_limits<double>::infinity();
    }
    return out;
  };

  auto result = run_plan(options.allow_symmetry);
  // Fail-closed gate: if symmetry or translational reconstruction broke Hessian symmetry
  // (e.g., coarse non-rotationally-invariant DFT quadrature grid), fall back cleanly to full 6N.
  if (options.allow_symmetry &&
      (result.used_symmetry_reduction || result.used_translation_reduction) &&
      (!result.hessian.allFinite() || result.asymmetry > options.symmetry_asymmetry_gate)) {
    result = run_plan(false);
  }
  return result;
}

/** A complete energy Hessian from paired force evaluations at +/-step_bohr.
 * Work in the mass-weighted complement of all rigid modes, rather than
 * deleting the five or six smallest eigenvalues (which could be imaginary).
 * Only a stationary central geometry qualifies for harmonic thermochemistry.
 */
template <typename Force, typename Progress>
void write_modes(std::ostream& out, std::span<const int> numbers, std::span<const double> xyz,
                 double temperature, Force&& force, Progress&& progress,
                 std::span<const double> precomputed_central_force = {}, unsigned multiplicity = 1,
                 int charge = 0, bool allow_symmetry = true,
                 unsigned max_parallel_displacements = 1U) {
  using Eigen::Index;
  using Eigen::Matrix3d;
  using Eigen::MatrixXd;
  using Eigen::Vector3d;
  using Eigen::VectorXd;
  if (!std::isfinite(temperature) || temperature <= 0.)
    throw std::invalid_argument("Temperature must be finite and greater than 0 K.");
  constexpr std::size_t numeric_budget = 16u << 20;
  const auto size = xyz.size();
  if (!size || size > numeric_budget / sizeof(double) / (16 * size + 32))
    throw std::length_error("Dense vibrational workspace exceeds the browser's 16 MiB budget.");
  const auto dimension = static_cast<Index>(size);
  VectorXd root_mass(dimension);
  Vector3d center = Vector3d::Zero();
  double total_mass = 0;
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = mass(numbers[offset / 3]);
    root_mass.segment<3>(offset).setConstant(std::sqrt(weight));
    center += weight * Eigen::Map<const Vector3d>(xyz.data() + offset);
    total_mass += weight;
  }
  center /= total_mass;
  Matrix3d inertia = Matrix3d::Zero();
  MatrixXd rotations(dimension, 3);
  MatrixXd translations = MatrixXd::Zero(dimension, 3);
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = root_mass[offset] * root_mass[offset];
    const Vector3d centered = Eigen::Map<const Vector3d>(xyz.data() + offset) - center;
    inertia +=
        weight * (centered.squaredNorm() * Matrix3d::Identity() - centered * centered.transpose());
    translations.block<3, 3>(offset, 0).diagonal().setConstant(root_mass[offset] /
                                                               std::sqrt(total_mass));
    for (Index axis = 0; axis < 3; ++axis)
      rotations.block<3, 1>(offset, axis) =
          root_mass[offset] * Vector3d::Unit(axis).cross(centered);
  }
  const Eigen::SelfAdjointEigenSolver<Matrix3d> inertia_eigen(inertia);
  std::array<double, 3> principal_moments{0., 0., 0.};
  if (inertia_eigen.info() == Eigen::Success) {
    for (int axis = 0; axis < 3; ++axis)
      principal_moments[axis] = std::max(0., inertia_eigen.eigenvalues()[axis]);
  }
  rotations -= (translations * (translations.transpose() * rotations)).eval();
  Eigen::JacobiSVD<MatrixXd> rotation_svd(rotations, Eigen::ComputeThinU);
  const auto singular = rotation_svd.singularValues();
  const Index rotation_count =
      numbers.size() == 1 ? 0 : (singular.array() > 1e-8 * singular[0]).count();
  if (numbers.size() > 1 && rotation_count < 2)
    throw std::invalid_argument("The geometry has undefined rotational rank.");
  const Index rigid_count = 3 + rotation_count;
  constexpr double force_tolerance = generativeqc::geometry::Options{}.force_tolerance;
  double max_force = 0.;  // Translation invariance makes the isolated atom's force zero.
  std::vector<double> central_forces_storage;
  std::span<const double> central_forces_view;
  if (dimension != rigid_count) {
    if (precomputed_central_force.size() == size) {
      max_force = generativeqc::geometry::maximum_atomic_norm(precomputed_central_force);
      central_forces_view = precomputed_central_force;
    } else {
      progress(0);
      auto eval_center = [&] {
        if constexpr (std::is_invocable_v<Force, unsigned, std::span<const double>>) {
          return force(0U, xyz);
        } else {
          return force(xyz);
        }
      };
      auto raw = eval_center();
      if constexpr (std::is_same_v<std::decay_t<decltype(raw)>, ForceDipole>) {
        central_forces_storage = std::move(raw.forces);
      } else {
        central_forces_storage = std::move(raw);
      }
      if (central_forces_storage.size() != size)
        throw std::runtime_error("Incomplete force vector for the central geometry.");
      max_force = generativeqc::geometry::maximum_atomic_norm(central_forces_storage);
      central_forces_view = central_forces_storage;
    }
  }
  const bool stationary = max_force <= force_tolerance;
  out << "{\"temperatureK\":";
  write_number(out, temperature);
  out << ",\"stepBohr\":" << step_bohr << ",\"rigidCount\":" << rigid_count
      << ",\"stationary\":" << (stationary ? "true" : "false") << ",\"maxForceEhBohr\":";
  write_number(out, max_force);
  out << ",\"forceToleranceEhBohr\":" << force_tolerance;
  std::vector<double> frequencies;
  const unsigned rot_symmetry_number = detail::detect_rotational_symmetry_number(
      numbers, xyz, center, inertia_eigen, rotation_count);
  if (dimension == rigid_count) {
    out << ",\"asymmetry\":0,\"evaluatedDisplacements\":0,\"fullDisplacements\":0"
        << ",\"symmetryOrder\":1,\"hessianMethod\":\"none\",\"modes\":[],\"thermo\":";
    write_thermo(out, frequencies, temperature, total_mass, principal_moments, rotation_count,
                 multiplicity, rot_symmetry_number);
    out << '}';
    return;
  }
  MatrixXd rigid(dimension, rigid_count);
  rigid.leftCols(3) = translations;
  rigid.rightCols(rotation_count) = rotation_svd.matrixU().leftCols(rotation_count);
  const MatrixXd complement =
      Eigen::HouseholderQR<MatrixXd>(rigid).householderQ() *
      MatrixXd::Identity(dimension, dimension).rightCols(dimension - rigid_count);

  FdHessianOptions fd_opts;
  fd_opts.step = step_bohr;
  fd_opts.charge = charge;
  fd_opts.allow_symmetry = allow_symmetry;
  fd_opts.max_parallel_displacements = max_parallel_displacements;
  fd_opts.want_dipole_grad = true;
  auto fd =
      compute_fd_hessian(numbers, xyz, central_forces_view, center, inertia_eigen, rotation_count,
                         fd_opts, std::forward<Force>(force), std::forward<Progress>(progress));
  if (!fd.hessian.allFinite()) throw std::runtime_error("Nonfinite finite-difference Hessian.");
  if (!fd.dipole_grad.allFinite()) fd.has_ir_intensities = false;
  const double asymmetry = fd.asymmetry;
  MatrixXd hessian = (0.5 * fd.hessian + 0.5 * fd.hessian.transpose()).eval();
  const VectorXd inverse_masses = root_mass.cwiseInverse();
  const auto inverse = inverse_masses.asDiagonal();
  const MatrixXd reduced = complement.transpose() * inverse * hessian * inverse * complement;
  const Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(reduced);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    throw std::runtime_error("Vibrational eigensolver did not converge.");
  const MatrixXd modes = inverse * complement * eigen.eigenvectors();
  const double to_cm1 =
      std::sqrt(4.3597447222060e-18 / (1.66053906892e-27 * std::pow(5.29177210544e-11, 2))) /
      (2 * std::numbers::pi * 299792458.0 * 100);
  const char* hessian_method =
      (fd.used_symmetry_reduction || fd.used_translation_reduction) ? "symmetry-fd" : "full-fd";
  out << ",\"asymmetry\":";
  write_number(out, asymmetry);
  out << ",\"evaluatedDisplacements\":" << fd.evaluated_displacements
      << ",\"fullDisplacements\":" << fd.full_displacements
      << ",\"symmetryOrder\":" << fd.symmetry_order << ",\"hessianMethod\":\"" << hessian_method
      << "\",\"hasIrIntensities\":" << (fd.has_ir_intensities ? "true" : "false") << ",\"modes\":[";
  for (Index mode = 0; mode < modes.cols(); ++mode) {
    const double eigenvalue = eigen.eigenvalues()[mode];
    const double frequency = std::copysign(std::sqrt(std::abs(eigenvalue)) * to_cm1, eigenvalue);
    frequencies.push_back(frequency);
    if (mode) out << ',';
    out << "{\"frequencyCm1\":";
    write_number(out, frequency);
    if (fd.has_ir_intensities) {
      const Vector3d dmu_dq = fd.dipole_grad * modes.col(mode);
      const double intensity = ir_intensity_km_mol_per_au2_amu * dmu_dq.squaredNorm();
      out << ",\"irIntensityKmMol\":";
      write_number(out, intensity);
    }
    out << ",\"displacements\":[";
    for (Index row = 0; row < dimension; ++row) {
      if (row) out << ',';
      write_number(out, modes(row, mode));
    }
    out << "]}";
  }
  out << "],\"thermo\":";
  if (stationary)
    write_thermo(out, frequencies, temperature, total_mass, principal_moments, rotation_count,
                 multiplicity, rot_symmetry_number);
  else
    out << "null";
  out << '}';
}

struct HarmonicSummary {
  std::size_t imaginary_count = 0;
  int imaginary_mode_index = -1;
  double imaginary_freq_cm1 = 0.0;
};

/** Diagonalize an already-computed raw Cartesian Hessian (Hartree/Bohr^2) in the
 * mass-weighted complement of rigid motions, emitting the exact same JSON schema
 * as write_modes without redundant force evaluations. */
inline HarmonicSummary write_modes_from_hessian(std::ostream& out, std::span<const int> numbers,
                                                std::span<const double> xyz, double temperature,
                                                std::span<const double> raw_hessian,
                                                double max_force, unsigned multiplicity = 1) {
  using Eigen::Index;
  using Eigen::Matrix3d;
  using Eigen::MatrixXd;
  using Eigen::Vector3d;
  using Eigen::VectorXd;
  HarmonicSummary summary;
  const auto size = xyz.size();
  const auto dimension = static_cast<Index>(size);
  if (!size || raw_hessian.size() != size * size)
    throw std::invalid_argument("Invalid Hessian dimensions for harmonic analysis.");
  VectorXd root_mass(dimension);
  Vector3d center = Vector3d::Zero();
  double total_mass = 0;
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = mass(numbers[offset / 3]);
    root_mass.segment<3>(offset).setConstant(std::sqrt(weight));
    center += weight * Eigen::Map<const Vector3d>(xyz.data() + offset);
    total_mass += weight;
  }
  center /= total_mass;
  Matrix3d inertia = Matrix3d::Zero();
  MatrixXd rotations(dimension, 3);
  MatrixXd translations = MatrixXd::Zero(dimension, 3);
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = root_mass[offset] * root_mass[offset];
    const Vector3d centered = Eigen::Map<const Vector3d>(xyz.data() + offset) - center;
    inertia +=
        weight * (centered.squaredNorm() * Matrix3d::Identity() - centered * centered.transpose());
    translations.block<3, 3>(offset, 0).diagonal().setConstant(root_mass[offset] /
                                                               std::sqrt(total_mass));
    for (Index axis = 0; axis < 3; ++axis)
      rotations.block<3, 1>(offset, axis) =
          root_mass[offset] * Vector3d::Unit(axis).cross(centered);
  }
  const Eigen::SelfAdjointEigenSolver<Matrix3d> inertia_eigen(inertia);
  std::array<double, 3> principal_moments{0., 0., 0.};
  if (inertia_eigen.info() == Eigen::Success) {
    for (int axis = 0; axis < 3; ++axis)
      principal_moments[axis] = std::max(0., inertia_eigen.eigenvalues()[axis]);
  }
  rotations -= (translations * (translations.transpose() * rotations)).eval();
  Eigen::JacobiSVD<MatrixXd> rotation_svd(rotations, Eigen::ComputeThinU);
  const auto singular = rotation_svd.singularValues();
  const Index rotation_count =
      numbers.size() == 1 ? 0 : (singular.array() > 1e-8 * singular[0]).count();
  const Index rigid_count = 3 + rotation_count;
  constexpr double force_tolerance = generativeqc::geometry::Options{}.force_tolerance;
  const bool stationary = max_force <= force_tolerance;
  out << "{\"temperatureK\":";
  write_number(out, temperature);
  out << ",\"stepBohr\":" << step_bohr << ",\"rigidCount\":" << rigid_count
      << ",\"stationary\":" << (stationary ? "true" : "false") << ",\"maxForceEhBohr\":";
  write_number(out, max_force);
  out << ",\"forceToleranceEhBohr\":" << force_tolerance;
  std::vector<double> frequencies;
  if (dimension <= rigid_count) {
    out << ",\"asymmetry\":0,\"hasIrIntensities\":false,\"modes\":[],\"thermo\":null}";
    return summary;
  }
  MatrixXd rigid(dimension, rigid_count);
  rigid.leftCols(3) = translations;
  rigid.rightCols(rotation_count) = rotation_svd.matrixU().leftCols(rotation_count);
  const MatrixXd complement =
      Eigen::HouseholderQR<MatrixXd>(rigid).householderQ() *
      MatrixXd::Identity(dimension, dimension).rightCols(dimension - rigid_count);
  MatrixXd hessian(dimension, dimension);
  for (Index row = 0; row < dimension; ++row)
    for (Index col = 0; col < dimension; ++col)
      hessian(row, col) = raw_hessian[static_cast<std::size_t>(row) * size + col];
  const double asymmetry = (hessian - hessian.transpose()).cwiseAbs().maxCoeff();
  hessian = (0.5 * hessian + 0.5 * hessian.transpose()).eval();
  const VectorXd inverse_masses = root_mass.cwiseInverse();
  const auto inverse = inverse_masses.asDiagonal();
  const MatrixXd reduced = complement.transpose() * inverse * hessian * inverse * complement;
  const Eigen::SelfAdjointEigenSolver<MatrixXd> eigen(reduced);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    throw std::runtime_error("Vibrational eigensolver did not converge.");
  const MatrixXd modes = inverse * complement * eigen.eigenvectors();
  const double to_cm1 =
      std::sqrt(4.3597447222060e-18 / (1.66053906892e-27 * std::pow(5.29177210544e-11, 2))) /
      (2 * std::numbers::pi * 299792458.0 * 100);
  out << ",\"asymmetry\":";
  write_number(out, asymmetry);
  out << ",\"hasIrIntensities\":false,\"modes\":[";
  for (Index mode = 0; mode < modes.cols(); ++mode) {
    const double eigenvalue = eigen.eigenvalues()[mode];
    const double frequency = std::copysign(std::sqrt(std::abs(eigenvalue)) * to_cm1, eigenvalue);
    frequencies.push_back(frequency);
    if (frequency < -10.0) {
      ++summary.imaginary_count;
      if (summary.imaginary_mode_index < 0 || frequency < summary.imaginary_freq_cm1) {
        summary.imaginary_mode_index = static_cast<int>(mode);
        summary.imaginary_freq_cm1 = frequency;
      }
    }
    if (mode) out << ',';
    out << "{\"frequencyCm1\":";
    write_number(out, frequency);
    out << ",\"displacements\":[";
    for (Index row = 0; row < dimension; ++row) {
      if (row) out << ',';
      write_number(out, modes(row, mode));
    }
    out << "]}";
  }
  out << "],\"thermo\":";
  if (stationary && summary.imaginary_count == 0) {
    const unsigned rot_symmetry_number = detail::detect_rotational_symmetry_number(
        numbers, xyz, center, inertia_eigen, rotation_count);
    write_thermo(out, frequencies, temperature, total_mass, principal_moments, rotation_count,
                 multiplicity, rot_symmetry_number);
  } else {
    out << "null";
  }
  out << '}';
  return summary;
}

/** Build a symmetrized row-major Cartesian Hessian (Hartree/Bohr^2) for transition-state
 * optimization using the same exact point-group + translational FD reduction. */
template <typename Force>
std::vector<double> compute_raw_fd_hessian(std::span<const int> numbers,
                                           std::span<const double> xyz,
                                           std::span<const double> central_forces,
                                           const FdHessianOptions& options, Force&& force) {
  using Eigen::Index;
  using Eigen::Matrix3d;
  using Eigen::MatrixXd;
  using Eigen::Vector3d;
  using Eigen::VectorXd;
  const std::size_t size = xyz.size();
  const auto dimension = static_cast<Index>(size);
  VectorXd root_mass(dimension);
  Vector3d center = Vector3d::Zero();
  double total_mass = 0.0;
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = mass(static_cast<unsigned>(numbers[offset / 3]));
    root_mass.segment<3>(offset).setConstant(std::sqrt(weight));
    center += weight * Eigen::Map<const Vector3d>(xyz.data() + offset);
    total_mass += weight;
  }
  center /= total_mass;
  Matrix3d inertia = Matrix3d::Zero();
  MatrixXd rotations(dimension, 3);
  MatrixXd translations = MatrixXd::Zero(dimension, 3);
  for (Index offset = 0; offset < dimension; offset += 3) {
    const double weight = root_mass[offset] * root_mass[offset];
    const Vector3d centered = Eigen::Map<const Vector3d>(xyz.data() + offset) - center;
    inertia +=
        weight * (centered.squaredNorm() * Matrix3d::Identity() - centered * centered.transpose());
    translations.block<3, 3>(offset, 0).diagonal().setConstant(root_mass[offset] /
                                                               std::sqrt(total_mass));
    for (Index axis = 0; axis < 3; ++axis)
      rotations.block<3, 1>(offset, axis) =
          root_mass[offset] * Vector3d::Unit(axis).cross(centered);
  }
  const Eigen::SelfAdjointEigenSolver<Matrix3d> inertia_eigen(inertia);
  rotations -= (translations * (translations.transpose() * rotations)).eval();
  Eigen::JacobiSVD<MatrixXd> rotation_svd(rotations, Eigen::ComputeThinU);
  const auto singular = rotation_svd.singularValues();
  const Index rotation_count =
      numbers.size() == 1 ? 0 : (singular.array() > 1e-8 * singular[0]).count();

  auto fd = compute_fd_hessian(numbers, xyz, central_forces, center, inertia_eigen, rotation_count,
                               options, std::forward<Force>(force), [](std::size_t) {});
  if (!fd.hessian.allFinite()) throw std::runtime_error("Nonfinite finite-difference TS Hessian.");
  MatrixXd sym = (0.5 * fd.hessian + 0.5 * fd.hessian.transpose()).eval();
  std::vector<double> raw(size * size, 0.0);
  for (Index row = 0; row < dimension; ++row) {
    for (Index col = 0; col < dimension; ++col) {
      raw[static_cast<std::size_t>(row) * size + static_cast<std::size_t>(col)] = sym(row, col);
    }
  }
  return raw;
}

}  // namespace web_vibrations
