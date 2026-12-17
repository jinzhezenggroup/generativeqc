#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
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
#include <string_view>
#include <vector>

#include "core/types.hpp"
#include "dft/ao_grid.hpp"
#include "electronic_properties.hpp"
#include "integrals/range_moments.hpp"
#include "integrals/s_integrals.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "runtime/web_threads.hpp"

namespace web_cpcm {

inline constexpr double kBohrPerAngstrom = 1.8897261259077822;
inline constexpr double kHartreeToKcalMol = 627.5094740631;
inline constexpr double kRadiusScale = 1.2;

/** Standard Bondi (1964) / Mantina (2009) van der Waals radii in Angstrom with
 * UFF/Alvarez fallback for Z = 1..118. Scaled by kRadiusScale (1.2) for PCM. */
inline double vdw_radius_angstrom(int z) noexcept {
  static constexpr std::array<double, 119> kRadii = {
      1.70,                                                              // 0 (unused)
      1.20, 1.40,                                                        // H, He
      1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,                    // Li..Ne
      2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88,                    // Na..Ar
      2.75, 2.31, 2.11, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 1.63, 1.40,  // K..Cu
      1.39, 1.87, 2.11, 1.85, 1.90, 1.85, 2.02,                          // Zn..Kr
      3.03, 2.49, 2.19, 2.12, 2.07, 2.09, 2.09, 2.07, 1.95, 1.63, 1.72,  // Rb..Ag
      1.58, 1.93, 2.17, 2.06, 2.06, 1.98, 2.16,                          // Cd..Xe
      3.43, 2.68, 2.40, 2.35, 2.39, 2.29, 2.36, 2.29, 2.33, 2.37, 2.21,  // Cs..Tb
      2.29, 2.16, 2.35, 2.27, 2.42, 2.21, 2.12, 2.17, 2.10, 2.17, 2.16,  // Dy..Os
      2.02, 1.75, 1.66, 1.55, 1.96, 2.02, 2.07, 1.97, 2.02, 2.20,        // Ir..Rn
      3.48, 2.83, 2.47, 2.45, 2.43, 1.86, 2.39, 2.43, 2.44, 2.45, 2.44,  // Fr..Bk
      2.45, 2.45, 2.45, 2.46, 2.46, 2.46, 2.00, 2.00, 2.00, 2.00, 2.00,  // Cf..Hs
      2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00         // Mt..Og
  };
  if (z >= 1 && z <= 118) return kRadii[static_cast<std::size_t>(z)];
  return 1.70;
}

inline double cavity_radius_bohr(int z) noexcept {
  return kRadiusScale * vdw_radius_angstrom(z) * kBohrPerAngstrom;
}

struct LebedevPoint {
  double x{}, y{}, z{}, w{};  // Normalized weights summing to 1.0.
};

struct LebedevOrbit {
  int kind{};
  double a{};
  double w{};
};

/** Expand compact octahedral Lebedev symmetry generators (matching pinned
 * treutler-lebedev.json rules) into full unit-sphere quadrature nodes. */
inline std::vector<LebedevPoint> expand_lebedev_orbits(std::span<const LebedevOrbit> orbits) {
  std::vector<LebedevPoint> out;
  auto push_unique = [&](double x, double y, double z, double w) {
    for (const auto& p : out) {
      if (std::abs(p.x - x) < 1e-12 && std::abs(p.y - y) < 1e-12 && std::abs(p.z - z) < 1e-12)
        return;
    }
    out.push_back({x, y, z, w});
  };
  for (const auto& orb : orbits) {
    std::array<double, 3> base{0.0, 0.0, 0.0};
    if (orb.kind == 0) {
      base = {1.0, 0.0, 0.0};
    } else if (orb.kind == 1) {
      const double s = std::sqrt(0.5);
      base = {s, s, 0.0};
    } else if (orb.kind == 2) {
      const double s = std::sqrt(1.0 / 3.0);
      base = {s, s, s};
    } else if (orb.kind == 3) {
      base = {orb.a, orb.a, std::sqrt(std::max(0.0, 1.0 - 2.0 * orb.a * orb.a))};
    } else if (orb.kind == 4) {
      base = {orb.a, std::sqrt(std::max(0.0, 1.0 - orb.a * orb.a)), 0.0};
    }
    constexpr std::array<std::array<int, 3>, 6> perms{{
        {0, 1, 2},
        {0, 2, 1},
        {1, 0, 2},
        {1, 2, 0},
        {2, 0, 1},
        {2, 1, 0},
    }};
    for (const auto& perm : perms) {
      const double px = base[perm[0]];
      const double py = base[perm[1]];
      const double pz = base[perm[2]];
      for (int sx : {1, -1}) {
        for (int sy : {1, -1}) {
          for (int sz : {1, -1}) {
            push_unique(px * sx, py * sy, pz * sz, orb.w);
          }
        }
      }
    }
  }
  return out;
}

inline const std::vector<LebedevPoint>& lebedev_50() {
  static const std::vector<LebedevPoint> rule = [] {
    constexpr std::array<LebedevOrbit, 4> orbits{{
        {0, 0.0, 0.0126984126984127},
        {1, 0.0, 0.02257495590828924},
        {2, 0.0, 0.02109375},
        {3, 0.3015113445777636, 0.02017333553791887},
    }};
    return expand_lebedev_orbits(orbits);
  }();
  return rule;
}

inline const std::vector<LebedevPoint>& lebedev_110() {
  static const std::vector<LebedevPoint> rule = [] {
    constexpr std::array<LebedevOrbit, 6> orbits{{
        {0, 0.0, 0.003828270494937162},
        {2, 0.0, 0.009793737512487513},
        {3, 0.1851156353447362, 0.008211737283191111},
        {3, 0.6904210483822922, 0.009942814891178103},
        {3, 0.3956894730559419, 0.009595471336070962},
        {4, 0.4783690288121502, 0.009694996361663029},
    }};
    return expand_lebedev_orbits(orbits);
  }();
  return rule;
}

/** 1D McMurchie-Davidson Hermite expansion table E[i][j][t] supporting
 * i, j <= 4 (through f-shell basis-center derivatives where l + 1 <= 4). */
inline void build_md_e_table_5(unsigned max_i, unsigned max_j, double alpha, double beta, double ax,
                               double bx, double e[5][5][9]) {
  const double p = alpha + beta;
  const double inv_2p = 0.5 / p;
  const double mu = alpha * beta / p;
  const double ab = ax - bx;
  const double px = (alpha * ax + beta * bx) / p;
  const double pa = px - ax;
  const double pb = px - bx;
  for (unsigned i = 0; i <= max_i; ++i)
    for (unsigned j = 0; j <= max_j; ++j)
      for (unsigned t = 0; t <= max_i + max_j; ++t) e[i][j][t] = 0.0;
  e[0][0][0] = std::exp(-mu * ab * ab);
  for (unsigned i = 1; i <= max_i; ++i) {
    for (unsigned t = 0; t <= i; ++t) {
      double val = pa * e[i - 1][0][t];
      if (t > 0) val += inv_2p * e[i - 1][0][t - 1];
      if (t + 1 <= i - 1) val += static_cast<double>(t + 1) * e[i - 1][0][t + 1];
      e[i][0][t] = val;
    }
  }
  for (unsigned j = 1; j <= max_j; ++j) {
    for (unsigned i = 0; i <= max_i; ++i) {
      for (unsigned t = 0; t <= i + j; ++t) {
        double val = pb * e[i][j - 1][t];
        if (t > 0) val += inv_2p * e[i][j - 1][t - 1];
        if (t + 1 <= i + j - 1) val += static_cast<double>(t + 1) * e[i][j - 1][t + 1];
        e[i][j][t] = val;
      }
    }
  }
}

/** Bottom-up McMurchie-Davidson Coulomb auxiliary tensor R_{t,u,v}^{(0)} up to
 * total angular order L <= 7 (supports s/p/d/f ESP values and gradients). */
inline void build_md_r_tensor(unsigned L, double p, double dx, double dy, double dz,
                              double r_out[8][8][8]) {
  double boys[8];
  const double arg = p * (dx * dx + dy * dy + dz * dz);
  generativeqc::integrals::bounded_full_range_moments<7>(L, arg, boys);
  if (L == 0) {
    r_out[0][0][0] = boys[0];
    return;
  }
  double r_next[8][8][8];
  const double neg_2p = -2.0 * p;
  double scale_n = 1.0;
  for (unsigned k = 0; k < L; ++k) scale_n *= neg_2p;
  r_next[0][0][0] = scale_n * boys[L];
  for (int n = static_cast<int>(L) - 1; n >= 0; --n) {
    scale_n /= neg_2p;
    const unsigned rem = L - static_cast<unsigned>(n);
    r_out[0][0][0] = scale_n * boys[n];
    for (unsigned v = 1; v <= rem; ++v) {
      double val = dz * r_next[0][0][v - 1];
      if (v > 1) val += static_cast<double>(v - 1) * r_next[0][0][v - 2];
      r_out[0][0][v] = val;
    }
    for (unsigned u = 1; u <= rem; ++u) {
      for (unsigned v = 0; v <= rem - u; ++v) {
        double val = dy * r_next[0][u - 1][v];
        if (u > 1) val += static_cast<double>(u - 1) * r_next[0][u - 2][v];
        r_out[0][u][v] = val;
      }
    }
    for (unsigned t = 1; t <= rem; ++t) {
      for (unsigned u = 0; u <= rem - t; ++u) {
        for (unsigned v = 0; v <= rem - t - u; ++v) {
          double val = dx * r_next[t - 1][u][v];
          if (t > 1) val += static_cast<double>(t - 1) * r_next[t - 2][u][v];
          r_out[t][u][v] = val;
        }
      }
    }
    if (n > 0) {
      for (unsigned t = 0; t <= rem; ++t)
        for (unsigned u = 0; u <= rem - t; ++u)
          for (unsigned v = 0; v <= rem - t - u; ++v) r_next[t][u][v] = r_out[t][u][v];
    }
  }
}

struct SolvationSummary {
  std::string solvent_name;
  std::string model_label;
  double dielectric{1.0};
  double energy_hartree{0.0};
  double area_ang2{0.0};
  double volume_ang3{0.0};
  double surface_charge{0.0};
  std::size_t tessera_count{0};
};

inline void write_json_number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

inline void write_json_string(std::ostream& out, std::string_view value) {
  out << '"';
  for (const char c : value) {
    if (c == '"' || c == '\\') out << '\\';
    out << c;
  }
  out << '"';
}

inline void append_solvation(std::ostream& out, const SolvationSummary& s) {
  out << ",\"solvation\":{\"solvent\":";
  write_json_string(out, s.solvent_name);
  out << ",\"model\":";
  write_json_string(out, s.model_label);
  out << ",\"dielectric\":";
  write_json_number(out, s.dielectric);
  out << ",\"energyHartree\":";
  write_json_number(out, s.energy_hartree);
  out << ",\"energyKcalMol\":";
  write_json_number(out, s.energy_hartree * kHartreeToKcalMol);
  out << ",\"areaAng2\":";
  write_json_number(out, s.area_ang2);
  out << ",\"volumeAng3\":";
  write_json_number(out, s.volume_ang3);
  out << ",\"surfaceCharge\":";
  write_json_number(out, s.surface_charge);
  out << ",\"tesseraCount\":" << s.tessera_count << '}';
}

struct Tessera {
  std::size_t atom{};
  std::array<double, 3> pos{};
  std::array<double, 3> normal{};
  double zeta{};
  double f_sw{};
  double area{};
  double s_diag{};
};

/** Smooth York & Karplus (1999) SwIG C-PCM session for one molecular geometry.
 * Builds the molecular cavity and Cholesky-factorized S matrix once, then
 * serves self-consistent reaction-field potentials, free energies, and exact
 * analytic nuclear gradients for both AO-basis HF/DFT and charge-coupled xTB. */
class CpcmSession {
 public:
  CpcmSession(std::span<const int> atomic_numbers, std::span<const double> coords_bohr,
              double dielectric, std::string solvent_name, std::string model_label,
              const generativeqc::core::System* ao_system = nullptr)
      : natoms_(atomic_numbers.size()),
        dielectric_(dielectric),
        f_eps_((dielectric - 1.0) / dielectric),
        solvent_name_(std::move(solvent_name)),
        model_label_(std::move(model_label)),
        atomic_numbers_(atomic_numbers.begin(), atomic_numbers.end()),
        coords_(coords_bohr.begin(), coords_bohr.end()) {
    if (!(dielectric > 1.0) || !std::isfinite(dielectric))
      throw std::invalid_argument("C-PCM dielectric constant must be finite and greater than 1.");
    if (natoms_ == 0 || coords_.size() != 3 * natoms_)
      throw std::invalid_argument("Invalid geometry for C-PCM cavity construction.");
    if (ao_system) {
      ao_system_ = *ao_system;
      nbf_ = 0;
      const bool cart = ao_system_->basis_representation == generativeqc::core::kCartesianBasis;
      for (const auto& sh : ao_system_->shells) {
        const unsigned l = sh.angular_momentum;
        nbf_ += cart ? static_cast<std::size_t>((l + 1) * (l + 2) / 2)
                     : static_cast<std::size_t>(2 * l + 1);
      }
      if (std::ranges::all_of(ao_system_->shells,
                              [](const auto& sh) { return sh.angular_momentum <= 3; })) {
        ao_basis_.emplace(*ao_system_);
        build_shell_groups();
      }
    }
    build_cavity_and_factor_s();
    if (ao_system_) {
      build_nuclear_potential();
      precompute_ao_esp_cache();
    }
  }

  /** Evaluate C-PCM reaction field for HF/DFT total AO density D (row-major nbf x nbf).
   * Accumulates symmetric V_cpcm = -sum_k q_k v^{(k)} into v_fock_add and writes
   * e_pol = 0.5 q^T V_mol(D) and e_nuc_pol = 0.5 q^T V_nuc. */
  void evaluate_ao(const double* density_total, std::size_t nbf, double* v_fock_add, double& e_pol,
                   double& e_nuc_pol) {
    if (!ao_system_ || nbf != nbf_)
      throw std::invalid_argument("C-PCM AO basis dimension mismatch.");
    const std::size_t m = tesserae_.size();
    const std::size_t n_tri = nbf * (nbf + 1) / 2;

    // Pack symmetric D with doubled off-diagonals for exact dot(v_tri, d_tri) == Tr(D v).
    std::vector<double> d_packed(n_tri);
    std::size_t idx = 0;
    for (std::size_t i = 0; i < nbf; ++i) {
      d_packed[idx++] = density_total[i * nbf + i];
      for (std::size_t j = i + 1; j < nbf; ++j) {
        d_packed[idx++] = density_total[i * nbf + j] + density_total[j * nbf + i];
      }
    }

    Eigen::VectorXd v_mol(static_cast<Eigen::Index>(m));
    if (v_packed_cached_) {
      for (std::size_t k = 0; k < m; ++k) {
        const double* vk = v_packed_.data() + k * n_tri;
        double v_el = 0.0;
        for (std::size_t t = 0; t < n_tri; ++t) v_el += vk[t] * d_packed[t];
        v_mol[static_cast<Eigen::Index>(k)] = v_nuc_[k] - v_el;
      }
    } else {
      evaluate_ao_potential_streaming(density_total, v_mol);
    }

    // Solve S q = -f(eps) V_mol.
    last_v_ = v_mol;
    last_q_ = s_llt_.solve(-f_eps_ * v_mol);
    e_pol = 0.5 * last_q_.dot(v_mol);
    double nuc_dot = 0.0;
    for (std::size_t k = 0; k < m; ++k)
      nuc_dot += last_q_[static_cast<Eigen::Index>(k)] * v_nuc_[k];
    e_nuc_pol = 0.5 * nuc_dot;
    last_energy_ = e_pol;
    last_surface_charge_ = last_q_.sum();

    if (v_fock_add) {
      if (v_packed_cached_) {
        std::vector<double> v_solv_tri(n_tri, 0.0);
        for (std::size_t k = 0; k < m; ++k) {
          const double neg_qk = -last_q_[static_cast<Eigen::Index>(k)];
          const double* vk = v_packed_.data() + k * n_tri;
          for (std::size_t t = 0; t < n_tri; ++t) v_solv_tri[t] += neg_qk * vk[t];
        }
        std::size_t tidx = 0;
        for (std::size_t i = 0; i < nbf; ++i) {
          v_fock_add[i * nbf + i] += v_solv_tri[tidx++];
          for (std::size_t j = i + 1; j < nbf; ++j) {
            const double val = v_solv_tri[tidx++];
            v_fock_add[i * nbf + j] += val;
            v_fock_add[j * nbf + i] += val;
          }
        }
      } else {
        add_ao_fock_streaming(last_q_, v_fock_add);
      }
    }
  }

  /** Accumulate exact explicit fixed-density C-PCM nuclear gradient dG_pol/dR|_D
   * into grad_out (length 3 * natoms, Hartree/Bohr). */
  void add_ao_gradient(const double* density_total, std::size_t nbf, double* grad_out,
                       std::size_t ncoord) {
    if (!ao_system_ || nbf != nbf_ || ncoord != 3 * natoms_)
      throw std::invalid_argument("C-PCM AO gradient dimension mismatch.");
    // Ensure last_q_ matches the exact converged density.
    double e_pol = 0.0;
    double e_nuc_pol = 0.0;
    evaluate_ao(density_total, nbf, nullptr, e_pol, e_nuc_pol);

    // 1. SwIG cavity metric derivative: +0.5 / f(eps) * q^T (dS/dR) q.
    add_swig_metric_gradient(last_q_, grad_out);

    // 2. Explicit nuclear-tessera Coulomb derivative: sum_{k, B} q_k d(Z_B / |r_k - R_B|)/dR.
    const std::size_t m = tesserae_.size();
    for (std::size_t k = 0; k < m; ++k) {
      const double qk = last_q_[static_cast<Eigen::Index>(k)];
      const std::size_t host = tesserae_[k].atom;
      const auto& rk = tesserae_[k].pos;
      for (std::size_t b = 0; b < natoms_; ++b) {
        if (b == host) continue;
        const double zb = static_cast<double>(ao_system_->atoms[b].ionic_charge());
        const double dx = rk[0] - coords_[3 * b + 0];
        const double dy = rk[1] - coords_[3 * b + 1];
        const double dz = rk[2] - coords_[3 * b + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
        const double pref = qk * zb * inv_r3;
        // d(1/|r_k - R_b|)/dR_b = +(r_k - R_b)/r^3, d(...)/dR_host = -(r_k - R_b)/r^3.
        grad_out[3 * b + 0] += pref * dx;
        grad_out[3 * b + 1] += pref * dy;
        grad_out[3 * b + 2] += pref * dz;
        grad_out[3 * host + 0] -= pref * dx;
        grad_out[3 * host + 1] -= pref * dy;
        grad_out[3 * host + 2] -= pref * dz;
      }
    }

    // 3. Explicit electronic derivative: -sum_k q_k sum_{mu,nu} D_{mu,nu} d<mu|1/|r-r_k||nu>/dR
    //    (both probe-coordinate movement with host atom and basis-center movement).
    if (ao_basis_) {
      add_ao_electronic_gradient_md(density_total, last_q_, grad_out);
    } else {
      // Exact fallback for g+ bases via native contracted ESP geometry derivative.
      std::vector<double> scaled_d(nbf * nbf);
      for (std::size_t k = 0; k < m; ++k) {
        const double neg_qk = -last_q_[static_cast<Eigen::Index>(k)];
        for (std::size_t i = 0; i < nbf * nbf; ++i) scaled_d[i] = neg_qk * density_total[i];
        const auto d = generativeqc::integrals::contract_weighted_esp_geometry_derivative(
            *ao_system_, tesserae_[k].pos, scaled_d);
        for (std::size_t c = 0; c < ncoord; ++c) grad_out[c] += d.nuclear_derivative[c];
        const std::size_t host = tesserae_[k].atom;
        for (std::size_t axis = 0; axis < 3; ++axis)
          grad_out[3 * host + axis] += d.probe_derivative[axis];
      }
    }
  }

  /** Evaluate charge-coupled C-PCM reaction field for xTB Mulliken atomic charges q_at.
   * Accumulates v_solv_A = dG_pol/dq_A = sum_k q_surf_k / |r_k - R_A| into
   * atomic_pot_add (when non-null) and returns G_pol = 0.5 q_surf^T V(q_at). */
  double evaluate_xtb(const double* atomic_charges, std::size_t natoms, double* atomic_pot_add) {
    if (natoms != natoms_) throw std::invalid_argument("C-PCM xTB atom count mismatch.");
    const std::size_t m = tesserae_.size();
    Eigen::VectorXd v_mol = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(m));
    for (std::size_t k = 0; k < m; ++k) {
      const auto& rk = tesserae_[k].pos;
      double vk = 0.0;
      for (std::size_t a = 0; a < natoms_; ++a) {
        const double r = std::hypot(rk[0] - coords_[3 * a], rk[1] - coords_[3 * a + 1],
                                    rk[2] - coords_[3 * a + 2]);
        vk += atomic_charges[a] / r;
      }
      v_mol[static_cast<Eigen::Index>(k)] = vk;
    }
    last_v_ = v_mol;
    last_q_ = s_llt_.solve(-f_eps_ * v_mol);
    last_energy_ = 0.5 * last_q_.dot(v_mol);
    last_surface_charge_ = last_q_.sum();

    if (atomic_pot_add) {
      for (std::size_t a = 0; a < natoms_; ++a) {
        double va = 0.0;
        const double ax = coords_[3 * a + 0];
        const double ay = coords_[3 * a + 1];
        const double az = coords_[3 * a + 2];
        for (std::size_t k = 0; k < m; ++k) {
          const auto& rk = tesserae_[k].pos;
          const double r = std::hypot(rk[0] - ax, rk[1] - ay, rk[2] - az);
          va += last_q_[static_cast<Eigen::Index>(k)] / r;
        }
        atomic_pot_add[a] += va;
      }
    }
    return last_energy_;
  }

  /** Accumulate exact explicit fixed-charge C-PCM nuclear gradient dG_pol/dR|_q
   * for charge-coupled xTB into grad_out (length 3 * natoms, Hartree/Bohr). */
  void add_xtb_gradient(const double* atomic_charges, std::size_t natoms, double* grad_out,
                        std::size_t ncoord) {
    if (natoms != natoms_ || ncoord != 3 * natoms_)
      throw std::invalid_argument("C-PCM xTB gradient dimension mismatch.");
    evaluate_xtb(atomic_charges, natoms, nullptr);
    add_swig_metric_gradient(last_q_, grad_out);

    const std::size_t m = tesserae_.size();
    for (std::size_t k = 0; k < m; ++k) {
      const double qk = last_q_[static_cast<Eigen::Index>(k)];
      const std::size_t host = tesserae_[k].atom;
      const auto& rk = tesserae_[k].pos;
      for (std::size_t a = 0; a < natoms_; ++a) {
        if (a == host) continue;
        const double qa = atomic_charges[a];
        const double dx = rk[0] - coords_[3 * a + 0];
        const double dy = rk[1] - coords_[3 * a + 1];
        const double dz = rk[2] - coords_[3 * a + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
        const double pref = qk * qa * inv_r3;
        grad_out[3 * a + 0] += pref * dx;
        grad_out[3 * a + 1] += pref * dy;
        grad_out[3 * a + 2] += pref * dz;
        grad_out[3 * host + 0] -= pref * dx;
        grad_out[3 * host + 1] -= pref * dy;
        grad_out[3 * host + 2] -= pref * dz;
      }
    }
  }

  [[nodiscard]] SolvationSummary summary() const {
    return {solvent_name_, model_label_, dielectric_,          last_energy_,
            area_ang2_,    volume_ang3_, last_surface_charge_, tesserae_.size()};
  }

#ifdef __EMSCRIPTEN__
  generativeqc::runtime::web_solvation::AoCallbacks ao_callbacks() noexcept {
    return {
        this,
        [](void* ctx, const double* d, std::size_t nbf, double* v_add, double& e_pol,
           double& e_nuc_pol) {
          static_cast<CpcmSession*>(ctx)->evaluate_ao(d, nbf, v_add, e_pol, e_nuc_pol);
        },
        [](void* ctx, const double* d, std::size_t nbf, double* grad_out, std::size_t ncoord) {
          static_cast<CpcmSession*>(ctx)->add_ao_gradient(d, nbf, grad_out, ncoord);
        },
    };
  }

  generativeqc::runtime::web_solvation::XtbCallbacks xtb_callbacks() noexcept {
    return {
        this,
        [](void* ctx, const double* q, std::size_t nat, double* pot_add) {
          return static_cast<CpcmSession*>(ctx)->evaluate_xtb(q, nat, pot_add);
        },
        [](void* ctx, const double* q, std::size_t nat, double* grad_out, std::size_t ncoord) {
          static_cast<CpcmSession*>(ctx)->add_xtb_gradient(q, nat, grad_out, ncoord);
        },
    };
  }
#endif

 private:
  struct AoShellGroup {
    std::size_t atom{};
    std::size_t prim_begin{};
    std::size_t prim_count{};
    std::size_t ao_begin{};
    std::size_t ao_count{};
    unsigned max_l{};
  };

  void switching_window(std::size_t atom_j, double& a_sw, double& b_sw) const noexcept {
    const double rj = radii_[atom_j];
    const double w_sw = std::max(0.25, sw_frac_ * rj);
    const double ratio = rj / w_sw;
    const double alpha = 0.5 + ratio - std::sqrt(std::max(0.0, ratio * ratio - 1.0 / 28.0));
    a_sw = rj - alpha * w_sw;
    b_sw = rj + (1.0 - alpha) * w_sw;
  }

  void build_cavity_and_factor_s() {
    radii_.resize(natoms_);
    for (std::size_t a = 0; a < natoms_; ++a) radii_[a] = cavity_radius_bohr(atomic_numbers_[a]);

    // Use Lebedev-110 for up to 25 atoms and Lebedev-50 for larger molecules
    // to keep cavity construction and S-matrix Cholesky fast in WASM.
    const bool use_110 = natoms_ <= 25;
    const auto& leb = use_110 ? lebedev_110() : lebedev_50();
    const double zeta_leb = use_110 ? 4.90101060987 : 4.89250673295;
    sw_frac_ = use_110 ? 0.12 : 0.16;

    tesserae_.clear();
    tesserae_.reserve(natoms_ * leb.size());
    constexpr double kFourPi = 4.0 * std::numbers::pi;
    const double sqrt_2_over_pi = std::sqrt(2.0 / std::numbers::pi);

    for (std::size_t i = 0; i < natoms_; ++i) {
      const double ri = radii_[i];
      const double xi = coords_[3 * i + 0];
      const double yi = coords_[3 * i + 1];
      const double zi = coords_[3 * i + 2];
      for (const auto& pt : leb) {
        const std::array<double, 3> rk{xi + ri * pt.x, yi + ri * pt.y, zi + ri * pt.z};
        double fk = 1.0;
        for (std::size_t j = 0; j < natoms_; ++j) {
          if (j == i) continue;
          double a_sw = 0.0;
          double b_sw = 0.0;
          switching_window(j, a_sw, b_sw);
          const double r_kj = std::hypot(rk[0] - coords_[3 * j], rk[1] - coords_[3 * j + 1],
                                         rk[2] - coords_[3 * j + 2]);
          if (r_kj <= a_sw) {
            fk = 0.0;
            break;
          }
          if (r_kj < b_sw) {
            const double t = (r_kj - a_sw) / (b_sw - a_sw);
            fk *= t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
          }
        }
        if (fk < 1e-8) continue;
        const double w_sr = kFourPi * pt.w;
        const double zeta = zeta_leb / (ri * std::sqrt(w_sr));
        const double area = fk * w_sr * ri * ri;
        const double s_diag = zeta * sqrt_2_over_pi / fk;
        tesserae_.push_back({i, rk, {pt.x, pt.y, pt.z}, zeta, fk, area, s_diag});
      }
    }
    if (tesserae_.empty()) throw std::runtime_error("C-PCM cavity has zero exposed tesserae.");

    // Exact surface area (A^2) and Gauss-divergence volume (A^3) relative to centroid.
    std::array<double, 3> centroid{0.0, 0.0, 0.0};
    for (std::size_t a = 0; a < natoms_; ++a) {
      centroid[0] += coords_[3 * a + 0];
      centroid[1] += coords_[3 * a + 1];
      centroid[2] += coords_[3 * a + 2];
    }
    for (double& c : centroid) c /= static_cast<double>(natoms_);
    double area_bohr2 = 0.0;
    double vol_bohr3 = 0.0;
    for (const auto& t : tesserae_) {
      area_bohr2 += t.area;
      const double rdotn = (t.pos[0] - centroid[0]) * t.normal[0] +
                           (t.pos[1] - centroid[1]) * t.normal[1] +
                           (t.pos[2] - centroid[2]) * t.normal[2];
      vol_bohr3 += t.area * rdotn / 3.0;
    }
    area_ang2_ = area_bohr2 / (kBohrPerAngstrom * kBohrPerAngstrom);
    volume_ang3_ = vol_bohr3 / (kBohrPerAngstrom * kBohrPerAngstrom * kBohrPerAngstrom);

    // Assemble symmetric positive-definite SwIG interaction matrix S and Cholesky factor.
    const auto m = static_cast<Eigen::Index>(tesserae_.size());
    Eigen::MatrixXd s_mat(m, m);
    const double two_over_sqrt_pi = 2.0 / std::sqrt(std::numbers::pi);
    for (Eigen::Index k = 0; k < m; ++k) {
      const auto& tk = tesserae_[static_cast<std::size_t>(k)];
      s_mat(k, k) = tk.s_diag;
      for (Eigen::Index l = k + 1; l < m; ++l) {
        const auto& tl = tesserae_[static_cast<std::size_t>(l)];
        const double r =
            std::hypot(tk.pos[0] - tl.pos[0], tk.pos[1] - tl.pos[1], tk.pos[2] - tl.pos[2]);
        const double zkl = (tk.zeta * tl.zeta) / std::hypot(tk.zeta, tl.zeta);
        const double val = (r > 1e-10) ? (std::erf(zkl * r) / r) : (two_over_sqrt_pi * zkl);
        s_mat(k, l) = val;
        s_mat(l, k) = val;
      }
    }
    s_llt_.compute(s_mat);
    if (s_llt_.info() != Eigen::Success)
      throw std::runtime_error("C-PCM cavity interaction matrix S failed Cholesky factorization.");
  }

  void build_nuclear_potential() {
    const std::size_t m = tesserae_.size();
    v_nuc_.assign(m, 0.0);
    for (std::size_t k = 0; k < m; ++k) {
      const auto& rk = tesserae_[k].pos;
      double vn = 0.0;
      for (std::size_t a = 0; a < natoms_; ++a) {
        const double za = static_cast<double>(ao_system_->atoms[a].ionic_charge());
        const double r = std::hypot(rk[0] - coords_[3 * a], rk[1] - coords_[3 * a + 1],
                                    rk[2] - coords_[3 * a + 2]);
        vn += za / r;
      }
      v_nuc_[k] = vn;
    }
  }

  void build_shell_groups() {
    shells_.clear();
    const auto& basis = *ao_basis_;
    const double* centers = basis.packed.data();
    const double* primitives = centers + 3 * basis.natom;
    const double* aos = primitives + 2 * basis.nprimitive;
    for (std::size_t ao = 0; ao < basis.nao;) {
      const double* first = aos + 16 * ao;
      const auto atom = static_cast<std::size_t>(first[0]);
      const auto prim_begin = static_cast<std::size_t>(first[1]);
      const auto prim_count = static_cast<std::size_t>(first[2]);
      std::size_t count = 1;
      unsigned max_l = 0;
      auto update_l = [&](const double* rec) {
        const auto nterms = static_cast<unsigned>(rec[3]);
        for (unsigned t = 0; t < nterms && t < 3; ++t) {
          max_l = std::max(max_l,
                           static_cast<unsigned>(rec[4 + 4 * t] + rec[5 + 4 * t] + rec[6 + 4 * t]));
        }
      };
      update_l(first);
      while (ao + count < basis.nao) {
        const double* rec = aos + 16 * (ao + count);
        if (rec[0] != first[0] || rec[1] != first[1] || rec[2] != first[2]) break;
        update_l(rec);
        ++count;
      }
      shells_.push_back({atom, prim_begin, prim_count, ao, count, max_l});
      ao += count;
    }
  }

  /** Precompute packed upper-triangular AO ESP matrices v^{(k)}_{mu,nu} once per
   * geometry when within the 64 MiB cache budget so every SCF iteration is O(M * n_tri). */
  void precompute_ao_esp_cache() {
    const std::size_t m = tesserae_.size();
    const std::size_t n_tri = nbf_ * (nbf_ + 1) / 2;
    constexpr std::size_t kMaxCacheDoubles = 8ull * 1024ull * 1024ull;  // 64 MiB
    if (m == 0 || n_tri == 0 || m > kMaxCacheDoubles / n_tri) {
      v_packed_cached_ = false;
      return;
    }
    v_packed_.assign(m * n_tri, 0.0);
    v_packed_cached_ = true;

    if (!ao_basis_) {
      // Higher angular momentum (g+) fallback via native build_esp_integrals.
      constexpr std::size_t kTile = 16;
      std::vector<double> pts(3 * kTile);
      for (std::size_t begin = 0; begin < m; begin += kTile) {
        const std::size_t count = std::min(kTile, m - begin);
        for (std::size_t local = 0; local < count; ++local) {
          pts[3 * local + 0] = tesserae_[begin + local].pos[0];
          pts[3 * local + 1] = tesserae_[begin + local].pos[1];
          pts[3 * local + 2] = tesserae_[begin + local].pos[2];
        }
        const auto esp = generativeqc::integrals::build_esp_integrals(
            *ao_system_, std::span<const double>{pts.data(), 3 * count});
        for (std::size_t local = 0; local < count; ++local) {
          const double* src = esp.values.data() + local * nbf_ * nbf_;
          double* dst = v_packed_.data() + (begin + local) * n_tri;
          std::size_t tidx = 0;
          for (std::size_t i = 0; i < nbf_; ++i)
            for (std::size_t j = i; j < nbf_; ++j) dst[tidx++] = src[i * nbf_ + j];
        }
      }
      return;
    }

    // Fast parallel McMurchie-Davidson AO ESP integrals over shell pairs (sa <= sb).
    const auto& basis = *ao_basis_;
    const double* centers = basis.packed.data();
    const double* primitives = centers + 3 * basis.natom;
    const double* aos = primitives + 2 * basis.nprimitive;

    struct ShellPair {
      std::size_t sa, sb;
    };
    std::vector<ShellPair> pairs;
    pairs.reserve(shells_.size() * (shells_.size() + 1) / 2);
    for (std::size_t sa = 0; sa < shells_.size(); ++sa)
      for (std::size_t sb = sa; sb < shells_.size(); ++sb) pairs.push_back({sa, sb});

    // Each shell pair writes disjoint upper-triangular AO indices, so threads
    // write lock-free directly into v_packed_.
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(pairs.size());
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                   unsigned total_workers) {
      double ex[5][5][9];
      double ey[5][5][9];
      double ez[5][5][9];
      double r_ten[8][8][8];
      for (std::size_t p_idx = tid; p_idx < pairs.size(); p_idx += total_workers) {
        const auto& ga = shells_[pairs[p_idx].sa];
        const auto& gb = shells_[pairs[p_idx].sb];
        const double* ra = centers + 3 * ga.atom;
        const double* rb = centers + 3 * gb.atom;
        const double rab2 = (ra[0] - rb[0]) * (ra[0] - rb[0]) + (ra[1] - rb[1]) * (ra[1] - rb[1]) +
                            (ra[2] - rb[2]) * (ra[2] - rb[2]);
        const unsigned max_l = ga.max_l + gb.max_l;

        for (std::size_t pa = 0; pa < ga.prim_count; ++pa) {
          const double alpha = primitives[2 * (ga.prim_begin + pa)];
          const double ca = primitives[2 * (ga.prim_begin + pa) + 1];
          for (std::size_t pb = 0; pb < gb.prim_count; ++pb) {
            const double beta = primitives[2 * (gb.prim_begin + pb)];
            const double cb = primitives[2 * (gb.prim_begin + pb) + 1];
            const double p = alpha + beta;
            const double mu = alpha * beta / p;
            const double overlap_decay = std::exp(-mu * rab2);
            const double pref = ca * cb * (2.0 * std::numbers::pi / p);
            if (std::abs(pref) * overlap_decay < 1e-15) continue;

            build_md_e_table_5(ga.max_l, gb.max_l, alpha, beta, ra[0], rb[0], ex);
            build_md_e_table_5(ga.max_l, gb.max_l, alpha, beta, ra[1], rb[1], ey);
            build_md_e_table_5(ga.max_l, gb.max_l, alpha, beta, ra[2], rb[2], ez);
            const double px = (alpha * ra[0] + beta * rb[0]) / p;
            const double py = (alpha * ra[1] + beta * rb[1]) / p;
            const double pz = (alpha * ra[2] + beta * rb[2]) / p;

            for (std::size_t k = 0; k < m; ++k) {
              const auto& rk = tesserae_[k].pos;
              build_md_r_tensor(max_l, p, px - rk[0], py - rk[1], pz - rk[2], r_ten);
              double* dst = v_packed_.data() + k * n_tri;

              for (std::size_t i = 0; i < ga.ao_count; ++i) {
                const std::size_t mu_ao = ga.ao_begin + i;
                const double* rec_a = aos + 16 * mu_ao;
                const auto na_t = static_cast<unsigned>(rec_a[3]);
                const std::size_t j_begin = (pairs[p_idx].sa == pairs[p_idx].sb) ? i : 0;
                const std::size_t row_off = mu_ao * nbf_ - (mu_ao * (mu_ao - 1)) / 2;
                for (std::size_t j = j_begin; j < gb.ao_count; ++j) {
                  const std::size_t nu_ao = gb.ao_begin + j;
                  const double* rec_b = aos + 16 * nu_ao;
                  const auto nb_t = static_cast<unsigned>(rec_b[3]);
                  double acc = 0.0;
                  for (unsigned ta = 0; ta < na_t && ta < 3; ++ta) {
                    const auto ax_l = static_cast<unsigned>(rec_a[4 + 4 * ta]);
                    const auto ay_l = static_cast<unsigned>(rec_a[5 + 4 * ta]);
                    const auto az_l = static_cast<unsigned>(rec_a[6 + 4 * ta]);
                    const double wa = rec_a[7 + 4 * ta];
                    for (unsigned tb = 0; tb < nb_t && tb < 3; ++tb) {
                      const auto bx_l = static_cast<unsigned>(rec_b[4 + 4 * tb]);
                      const auto by_l = static_cast<unsigned>(rec_b[5 + 4 * tb]);
                      const auto bz_l = static_cast<unsigned>(rec_b[6 + 4 * tb]);
                      const double w = pref * wa * rec_b[7 + 4 * tb];
                      for (unsigned t = 0; t <= ax_l + bx_l; ++t) {
                        const double wt = w * ex[ax_l][bx_l][t];
                        if (wt == 0.0) continue;
                        for (unsigned u = 0; u <= ay_l + by_l; ++u) {
                          const double wtu = wt * ey[ay_l][by_l][u];
                          if (wtu == 0.0) continue;
                          for (unsigned v = 0; v <= az_l + bz_l; ++v) {
                            acc += wtu * ez[az_l][bz_l][v] * r_ten[t][u][v];
                          }
                        }
                      }
                    }
                  }
                  dst[row_off + (nu_ao - mu_ao)] += acc;
                }
              }
            }
          }
        }
      }
    });
  }

  /** Streaming ESP evaluation fallback when M * n_tri exceeds the 64 MiB cache cap. */
  void evaluate_ao_potential_streaming(const double* density_total, Eigen::VectorXd& v_mol) const {
    const std::size_t m = tesserae_.size();
    std::vector<double> pts(3 * m);
    for (std::size_t k = 0; k < m; ++k) {
      pts[3 * k + 0] = tesserae_[k].pos[0];
      pts[3 * k + 1] = tesserae_[k].pos[1];
      pts[3 * k + 2] = tesserae_[k].pos[2];
    }
    const auto n = static_cast<Eigen::Index>(nbf_);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> d_map(
        density_total, n, n);
    const Eigen::MatrixXd d_mat = d_map;
    std::vector<web_properties::HermitePair> pairs;
    if (ao_basis_) pairs = web_properties::build_hermite_esp_pairs(*ao_basis_, d_mat);
    std::vector<double> out(m, 0.0);
    web_properties::evaluate_esp_points(*ao_system_, ao_basis_, d_mat, pairs, pts.data(), m,
                                        out.data());
    for (std::size_t k = 0; k < m; ++k) v_mol[static_cast<Eigen::Index>(k)] = out[k];
  }

  /** Streaming Fock assembly fallback when M * n_tri exceeds the 64 MiB cache cap. */
  void add_ao_fock_streaming(const Eigen::VectorXd& q_surf, double* v_fock_add) const {
    const std::size_t m = tesserae_.size();
    constexpr std::size_t kTile = 16;
    std::vector<double> pts(3 * kTile);
    for (std::size_t begin = 0; begin < m; begin += kTile) {
      const std::size_t count = std::min(kTile, m - begin);
      for (std::size_t local = 0; local < count; ++local) {
        pts[3 * local + 0] = tesserae_[begin + local].pos[0];
        pts[3 * local + 1] = tesserae_[begin + local].pos[1];
        pts[3 * local + 2] = tesserae_[begin + local].pos[2];
      }
      const auto esp = generativeqc::integrals::build_esp_integrals(
          *ao_system_, std::span<const double>{pts.data(), 3 * count});
      for (std::size_t local = 0; local < count; ++local) {
        const double neg_qk = -q_surf[static_cast<Eigen::Index>(begin + local)];
        const double* src = esp.values.data() + local * nbf_ * nbf_;
        for (std::size_t idx = 0; idx < nbf_ * nbf_; ++idx) v_fock_add[idx] += neg_qk * src[idx];
      }
    }
  }

  /** Analytic SwIG cavity metric derivative: +0.5 / f(eps) * q^T (dS/dR) q. */
  void add_swig_metric_gradient(const Eigen::VectorXd& q_surf, double* grad_out) const {
    const std::size_t m = tesserae_.size();
    const double inv_f = 1.0 / f_eps_;
    const double two_over_sqrt_pi = 2.0 / std::sqrt(std::numbers::pi);

    // Off-diagonal S_{kl} = erf(zkl * r) / r (only pairs on different host atoms move).
    for (std::size_t k = 0; k < m; ++k) {
      const auto& tk = tesserae_[k];
      const double qk = q_surf[static_cast<Eigen::Index>(k)];
      for (std::size_t l = k + 1; l < m; ++l) {
        const auto& tl = tesserae_[l];
        if (tk.atom == tl.atom) continue;
        const double ql = q_surf[static_cast<Eigen::Index>(l)];
        const double dx = tk.pos[0] - tl.pos[0];
        const double dy = tk.pos[1] - tl.pos[1];
        const double dz = tk.pos[2] - tl.pos[2];
        const double r = std::hypot(dx, dy, dz);
        if (!(r > 1e-10)) continue;
        const double zkl = (tk.zeta * tl.zeta) / std::hypot(tk.zeta, tl.zeta);
        const double zr = zkl * r;
        const double s_kl = std::erf(zr) / r;
        const double ds_dr = (two_over_sqrt_pi * zkl * std::exp(-zr * zr) - s_kl) / r;
        // Both (k, l) and (l, k) contribute -> factor 2 cancels 1/2.
        const double coeff = (qk * ql * inv_f) * ds_dr / r;
        grad_out[3 * tk.atom + 0] += coeff * dx;
        grad_out[3 * tk.atom + 1] += coeff * dy;
        grad_out[3 * tk.atom + 2] += coeff * dz;
        grad_out[3 * tl.atom + 0] -= coeff * dx;
        grad_out[3 * tl.atom + 1] -= coeff * dy;
        grad_out[3 * tl.atom + 2] -= coeff * dz;
      }
    }

    // Diagonal S_{kk} = zeta_k * sqrt(2/pi) / F_k -> dS_kk/dR = -(S_kk / F_k) dF_k/dR.
    for (std::size_t k = 0; k < m; ++k) {
      const auto& tk = tesserae_[k];
      const double qk = q_surf[static_cast<Eigen::Index>(k)];
      const double pref_k = -0.5 * inv_f * qk * qk * tk.s_diag;
      for (std::size_t j = 0; j < natoms_; ++j) {
        if (j == tk.atom) continue;
        double a_sw = 0.0;
        double b_sw = 0.0;
        switching_window(j, a_sw, b_sw);
        const double dx = tk.pos[0] - coords_[3 * j + 0];
        const double dy = tk.pos[1] - coords_[3 * j + 1];
        const double dz = tk.pos[2] - coords_[3 * j + 2];
        const double r = std::hypot(dx, dy, dz);
        if (r <= a_sw || r >= b_sw) continue;
        const double inv_w = 1.0 / (b_sw - a_sw);
        const double t = (r - a_sw) * inv_w;
        const double f_j = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
        if (!(f_j > 1e-12)) continue;
        const double df_dt = 30.0 * t * t * (1.0 - t) * (1.0 - t);
        const double coeff = pref_k * (df_dt * inv_w / f_j) / r;
        grad_out[3 * tk.atom + 0] += coeff * dx;
        grad_out[3 * tk.atom + 1] += coeff * dy;
        grad_out[3 * tk.atom + 2] += coeff * dz;
        grad_out[3 * j + 0] -= coeff * dx;
        grad_out[3 * j + 1] -= coeff * dy;
        grad_out[3 * j + 2] -= coeff * dz;
      }
    }
  }

  /** Fast thread-parallel McMurchie-Davidson analytic electronic gradient for
   * through-f bases: computes both probe-movement (dV_el/dr_k on host atoms)
   * and basis-center derivatives (-sum_k q_k <dmu/dR | 1/|r-r_k| | nu>). */
  void add_ao_electronic_gradient_md(const double* density_total, const Eigen::VectorXd& q_surf,
                                     double* grad_out) const {
    const std::size_t m = tesserae_.size();
    const auto n = static_cast<Eigen::Index>(nbf_);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> d_map(
        density_total, n, n);
    const Eigen::MatrixXd d_mat = d_map;

    // Part A: probe-coordinate derivative sum_k q_k (dV_el(r_k)/dr_k) on each tessera's host atom.
    // V_el(C) = -sum c_{t,u,v} R_{t,u,v}^{(0)}(P - C) => dV_el/dC_x = +sum c_{t,u,v}
    // R_{t+1,u,v}^{(0)}.
    const auto hermite_pairs = web_properties::build_hermite_esp_pairs(*ao_basis_, d_mat);
    {
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(m);
      std::vector<std::vector<double>> thread_grads(nthreads,
                                                    std::vector<double>(3 * natoms_, 0.0));
      generativeqc::runtime::web_threads::run_parallel(
          nthreads, [&](unsigned tid, unsigned total_workers) {
            double r_ten[8][8][8];
            auto& g_loc = thread_grads[tid];
            for (std::size_t k = tid; k < m; k += total_workers) {
              const double qk = q_surf[static_cast<Eigen::Index>(k)];
              const auto& rk = tesserae_[k].pos;
              const std::size_t host = tesserae_[k].atom;
              double gx = 0.0, gy = 0.0, gz = 0.0;
              for (const auto& pair : hermite_pairs) {
                const unsigned L = pair.max_l + 1;
                build_md_r_tensor(L, pair.exponent, pair.center[0] - rk[0], pair.center[1] - rk[1],
                                  pair.center[2] - rk[2], r_ten);
                for (const auto& term : pair.terms) {
                  gx += term.coeff * r_ten[term.t + 1][term.u][term.v];
                  gy += term.coeff * r_ten[term.t][term.u + 1][term.v];
                  gz += term.coeff * r_ten[term.t][term.u][term.v + 1];
                }
              }
              g_loc[3 * host + 0] += qk * gx;
              g_loc[3 * host + 1] += qk * gy;
              g_loc[3 * host + 2] += qk * gz;
            }
          });
      for (const auto& tg : thread_grads)
        for (std::size_t c = 0; c < 3 * natoms_; ++c) grad_out[c] += tg[c];
    }

    // Part B: basis-center derivatives -sum_{mu,nu} D_{mu,nu} sum_k q_k d<mu|1/|r-r_k||nu>/dR_A,B.
    // For each primitive pair, sum R_sum[t][u][v] = sum_k q_k R_{t,u,v}^{(0)}(p, P - r_k) ONCE,
    // then contract with dphi_a/dA_x = 2*alpha*phi_{a+1x} - i_a*phi_{a-1x}.
    const auto& basis = *ao_basis_;
    const double* centers = basis.packed.data();
    const double* primitives = centers + 3 * basis.natom;
    const double* aos = primitives + 2 * basis.nprimitive;

    struct ShellPair {
      std::size_t sa, sb;
    };
    std::vector<ShellPair> pairs;
    for (std::size_t sa = 0; sa < shells_.size(); ++sa)
      for (std::size_t sb = sa; sb < shells_.size(); ++sb) pairs.push_back({sa, sb});

    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(pairs.size());
    std::vector<std::vector<double>> thread_grads(nthreads, std::vector<double>(3 * natoms_, 0.0));
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                   unsigned total_workers) {
      double ex[5][5][9];
      double ey[5][5][9];
      double ez[5][5][9];
      double r_ten[8][8][8];
      double r_sum[8][8][8];
      auto& g_loc = thread_grads[tid];

      auto contract_one = [&](unsigned ax, unsigned ay, unsigned az, unsigned bx, unsigned by,
                              unsigned bz) -> double {
        double acc = 0.0;
        for (unsigned t = 0; t <= ax + bx; ++t) {
          const double ext = ex[ax][bx][t];
          if (ext == 0.0) continue;
          for (unsigned u = 0; u <= ay + by; ++u) {
            const double exy = ext * ey[ay][by][u];
            if (exy == 0.0) continue;
            for (unsigned v = 0; v <= az + bz; ++v) {
              acc += exy * ez[az][bz][v] * r_sum[t][u][v];
            }
          }
        }
        return acc;
      };

      for (std::size_t p_idx = tid; p_idx < pairs.size(); p_idx += total_workers) {
        const auto& ga = shells_[pairs[p_idx].sa];
        const auto& gb = shells_[pairs[p_idx].sb];
        const double sym_factor = (pairs[p_idx].sa == pairs[p_idx].sb) ? 1.0 : 2.0;

        double max_d = 0.0;
        for (std::size_t i = 0; i < ga.ao_count; ++i)
          for (std::size_t j = 0; j < gb.ao_count; ++j)
            max_d = std::max(max_d,
                             std::abs(density_total[(ga.ao_begin + i) * nbf_ + (gb.ao_begin + j)]));
        if (max_d < 1e-14) continue;

        const double* ra = centers + 3 * ga.atom;
        const double* rb = centers + 3 * gb.atom;
        const double rab2 = (ra[0] - rb[0]) * (ra[0] - rb[0]) + (ra[1] - rb[1]) * (ra[1] - rb[1]) +
                            (ra[2] - rb[2]) * (ra[2] - rb[2]);
        const unsigned max_l_deriv = ga.max_l + gb.max_l + 1;

        for (std::size_t pa = 0; pa < ga.prim_count; ++pa) {
          const double alpha = primitives[2 * (ga.prim_begin + pa)];
          const double ca = primitives[2 * (ga.prim_begin + pa) + 1];
          for (std::size_t pb = 0; pb < gb.prim_count; ++pb) {
            const double beta = primitives[2 * (gb.prim_begin + pb)];
            const double cb = primitives[2 * (gb.prim_begin + pb) + 1];
            const double p = alpha + beta;
            const double mu = alpha * beta / p;
            const double overlap_decay = std::exp(-mu * rab2);
            const double pref = sym_factor * ca * cb * (2.0 * std::numbers::pi / p);
            if (std::abs(pref) * max_d * overlap_decay < 1e-15) continue;

            build_md_e_table_5(ga.max_l + 1, gb.max_l + 1, alpha, beta, ra[0], rb[0], ex);
            build_md_e_table_5(ga.max_l + 1, gb.max_l + 1, alpha, beta, ra[1], rb[1], ey);
            build_md_e_table_5(ga.max_l + 1, gb.max_l + 1, alpha, beta, ra[2], rb[2], ez);
            const double px = (alpha * ra[0] + beta * rb[0]) / p;
            const double py = (alpha * ra[1] + beta * rb[1]) / p;
            const double pz = (alpha * ra[2] + beta * rb[2]) / p;

            for (unsigned t = 0; t <= max_l_deriv; ++t)
              for (unsigned u = 0; u <= max_l_deriv - t; ++u)
                for (unsigned v = 0; v <= max_l_deriv - t - u; ++v) r_sum[t][u][v] = 0.0;

            for (std::size_t k = 0; k < m; ++k) {
              const double qk = q_surf[static_cast<Eigen::Index>(k)];
              const auto& rk = tesserae_[k].pos;
              build_md_r_tensor(max_l_deriv, p, px - rk[0], py - rk[1], pz - rk[2], r_ten);
              for (unsigned t = 0; t <= max_l_deriv; ++t)
                for (unsigned u = 0; u <= max_l_deriv - t; ++u)
                  for (unsigned v = 0; v <= max_l_deriv - t - u; ++v)
                    r_sum[t][u][v] += qk * r_ten[t][u][v];
            }

            double gax = 0.0, gay = 0.0, gaz = 0.0;
            double gbx = 0.0, gby = 0.0, gbz = 0.0;
            for (std::size_t i = 0; i < ga.ao_count; ++i) {
              const double* rec_a = aos + 16 * (ga.ao_begin + i);
              const auto na_t = static_cast<unsigned>(rec_a[3]);
              for (std::size_t j = 0; j < gb.ao_count; ++j) {
                const double d_ij = density_total[(ga.ao_begin + i) * nbf_ + (gb.ao_begin + j)];
                if (std::abs(d_ij) < 1e-15) continue;
                const double* rec_b = aos + 16 * (gb.ao_begin + j);
                const auto nb_t = static_cast<unsigned>(rec_b[3]);
                for (unsigned ta = 0; ta < na_t && ta < 3; ++ta) {
                  const auto ax = static_cast<unsigned>(rec_a[4 + 4 * ta]);
                  const auto ay = static_cast<unsigned>(rec_a[5 + 4 * ta]);
                  const auto az = static_cast<unsigned>(rec_a[6 + 4 * ta]);
                  const double wa = rec_a[7 + 4 * ta];
                  for (unsigned tb = 0; tb < nb_t && tb < 3; ++tb) {
                    const auto bx = static_cast<unsigned>(rec_b[4 + 4 * tb]);
                    const auto by = static_cast<unsigned>(rec_b[5 + 4 * tb]);
                    const auto bz = static_cast<unsigned>(rec_b[6 + 4 * tb]);
                    const double w = -pref * d_ij * wa * rec_b[7 + 4 * tb];

                    double dax = 2.0 * alpha * contract_one(ax + 1, ay, az, bx, by, bz);
                    if (ax > 0)
                      dax -= static_cast<double>(ax) * contract_one(ax - 1, ay, az, bx, by, bz);
                    double day = 2.0 * alpha * contract_one(ax, ay + 1, az, bx, by, bz);
                    if (ay > 0)
                      day -= static_cast<double>(ay) * contract_one(ax, ay - 1, az, bx, by, bz);
                    double daz = 2.0 * alpha * contract_one(ax, ay, az + 1, bx, by, bz);
                    if (az > 0)
                      daz -= static_cast<double>(az) * contract_one(ax, ay, az - 1, bx, by, bz);
                    gax += w * dax;
                    gay += w * day;
                    gaz += w * daz;

                    double dbx = 2.0 * beta * contract_one(ax, ay, az, bx + 1, by, bz);
                    if (bx > 0)
                      dbx -= static_cast<double>(bx) * contract_one(ax, ay, az, bx - 1, by, bz);
                    double dby = 2.0 * beta * contract_one(ax, ay, az, bx, by + 1, bz);
                    if (by > 0)
                      dby -= static_cast<double>(by) * contract_one(ax, ay, az, bx, by - 1, bz);
                    double dbz = 2.0 * beta * contract_one(ax, ay, az, bx, by, bz + 1);
                    if (bz > 0)
                      dbz -= static_cast<double>(bz) * contract_one(ax, ay, az, bx, by, bz - 1);
                    gbx += w * dbx;
                    gby += w * dby;
                    gbz += w * dbz;
                  }
                }
              }
            }
            g_loc[3 * ga.atom + 0] += gax;
            g_loc[3 * ga.atom + 1] += gay;
            g_loc[3 * ga.atom + 2] += gaz;
            g_loc[3 * gb.atom + 0] += gbx;
            g_loc[3 * gb.atom + 1] += gby;
            g_loc[3 * gb.atom + 2] += gbz;
          }
        }
      }
    });
    for (const auto& tg : thread_grads)
      for (std::size_t c = 0; c < 3 * natoms_; ++c) grad_out[c] += tg[c];
  }

  std::size_t natoms_{0};
  std::size_t nbf_{0};
  double dielectric_{1.0};
  double f_eps_{0.0};
  double sw_frac_{0.12};
  std::string solvent_name_;
  std::string model_label_;
  std::vector<int> atomic_numbers_;
  std::vector<double> coords_;
  std::vector<double> radii_;
  std::vector<Tessera> tesserae_;
  Eigen::LLT<Eigen::MatrixXd> s_llt_;
  double area_ang2_{0.0};
  double volume_ang3_{0.0};

  std::optional<generativeqc::core::System> ao_system_;
  std::optional<generativeqc::dft::AoBasis> ao_basis_;
  std::vector<AoShellGroup> shells_;
  std::vector<double> v_nuc_;
  std::vector<double> v_packed_;
  bool v_packed_cached_{false};

  Eigen::VectorXd last_v_;
  Eigen::VectorXd last_q_;
  double last_energy_{0.0};
  double last_surface_charge_{0.0};
};

}  // namespace web_cpcm
