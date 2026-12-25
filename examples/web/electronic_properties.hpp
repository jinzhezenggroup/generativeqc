#pragma once

#include <Eigen/Eigenvalues>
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
#include <vector>

#include "core/types.hpp"
#include "dft/ao_grid.hpp"
#include "integrals/range_moments.hpp"
#include "integrals/s_integrals.hpp"
#include "runtime/web_threads.hpp"
#include "scf/reference/linalg.hpp"

namespace web_properties {

// CODATA 2022 electric dipole conversion: 1 e*Bohr in Debye.
inline constexpr double kAuDipoleToDebye = 2.5417464714730396;

// CODATA 2022 harmonic IR absorption intensity prefactor:
//   I_k [km/mol] = (N_A / (12 * eps_0 * c^2)) * (e^2 / u) / 1000 * |dmu/dQ_k|^2
// where dmu/dQ_k is in e * amu^(-1/2) (mu in e*Bohr, Cartesian coordinates in Bohr,
// mass-weighted normal-mode displacements L_k = M^(-1/2) q_k in amu^(-1/2)).
inline constexpr double kIrIntensityKmMolPerAu2Amu = 974.8801118403106;

struct BondOrderEntry {
  std::size_t a{};
  std::size_t b{};
  double order{};
};

struct ElectronicProperties {
  std::array<double, 3> dipole_au{0.0, 0.0, 0.0};
  std::array<double, 3> dipole_debye{0.0, 0.0, 0.0};
  double dipole_norm_debye{0.0};
  bool origin_dependent{false};
  std::vector<double> mulliken_charges;
  std::vector<double> lowdin_charges;
  std::optional<std::vector<double>> mulliken_spin;
  std::vector<BondOrderEntry> mayer_bond_orders;
  double s_squared{0.0};
  double s_squared_exact{0.0};
  double spin_contamination{0.0};
  bool has_spin_expectation{false};
};

struct HermiteTerm {
  unsigned t{};
  unsigned u{};
  unsigned v{};
  double coeff{};
};

struct HermitePair {
  std::array<double, 3> center{0.0, 0.0, 0.0};
  double exponent{0.0};
  unsigned max_l{0};
  std::vector<HermiteTerm> terms;
};

inline void write_json_number(std::ostream& out, double value) {
  if (std::isfinite(value))
    out << value;
  else
    out << "null";
}

/** Map each public AO index (Cartesian or real-spherical) to its owning atom index. */
inline std::vector<std::size_t> ao_atom_map(const generativeqc::core::System& system) {
  const bool cartesian = system.basis_representation == generativeqc::core::kCartesianBasis;
  std::vector<std::size_t> owners;
  for (const auto& shell : system.shells) {
    const unsigned l = shell.angular_momentum;
    const std::size_t count = cartesian ? static_cast<std::size_t>((l + 1) * (l + 2) / 2)
                                        : static_cast<std::size_t>(2 * l + 1);
    owners.insert(owners.end(), count, shell.atom_index);
  }
  return owners;
}

/** Build spin-resolved density matrices P_alpha, P_beta, P_total, and P_spin from canonical MOs. */
inline void build_density_matrices(
    std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels, Eigen::MatrixXd& p_alpha,
    Eigen::MatrixXd& p_beta, Eigen::MatrixXd& p_total, Eigen::MatrixXd& p_spin) {
  if (channels.empty() || occupied.size() != channels.size())
    throw std::invalid_argument("Invalid orbital channels for density assembly.");
  const auto nao = static_cast<Eigen::Index>(channels[0].values.size());
  auto channel_density = [nao](const generativeqc::scf::reference::EigenResult& ch,
                               std::size_t nocc) -> Eigen::MatrixXd {
    Eigen::MatrixXd p = Eigen::MatrixXd::Zero(nao, nao);
    if (!nocc) return p;
    // EigenResult::vectors stores row-major AO x MO coefficients: vectors[ao * nao + mo].
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c(
        ch.vectors.data(), nao, nao);
    const auto c_occ = c.leftCols(static_cast<Eigen::Index>(nocc));
    p.noalias() = c_occ * c_occ.transpose();
    return p;
  };
  p_alpha = channel_density(channels[0], occupied[0]);
  if (channels.size() == 1) {
    p_beta = p_alpha;
    p_total = 2.0 * p_alpha;
    p_spin = Eigen::MatrixXd::Zero(nao, nao);
  } else {
    p_beta = channel_density(channels[1], occupied[1]);
    p_total = p_alpha + p_beta;
    p_spin = p_alpha - p_beta;
  }
}

/** Compute exact molecular electric dipole moment (e*Bohr) from P_total and AO position integrals.
 */
inline std::array<double, 3> compute_dipole_au(const generativeqc::core::System& system,
                                               const Eigen::MatrixXd& p_total) {
  const auto nao = static_cast<std::size_t>(p_total.rows());
  std::vector<double> position_mats(3 * nao * nao, 0.0);
  generativeqc::integrals::position_integrals(system, position_mats);

  std::array<double, 3> dipole{0.0, 0.0, 0.0};
  for (const auto& atom : system.atoms) {
    const double q = static_cast<double>(atom.ionic_charge());
    for (int axis = 0; axis < 3; ++axis) dipole[axis] += q * atom.position[axis];
  }
  const Eigen::Index n = p_total.rows();
  for (int axis = 0; axis < 3; ++axis) {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> r_mat(
        position_mats.data() + static_cast<std::size_t>(axis) * nao * nao, n, n);
    dipole[axis] -= p_total.cwiseProduct(r_mat).sum();
  }
  return dipole;
}

/** Lightweight dipole-only helper used during vibrational displacements for IR intensities. */
inline std::optional<std::array<double, 3>> compute_dipole_from_orbitals(
    const generativeqc::core::System& system, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels) {
  if (channels.empty() || occupied.size() != channels.size()) return std::nullopt;
  const std::size_t nao = channels[0].values.size();
  if (!nao || nao > 512) return std::nullopt;
  for (std::size_t s = 0; s < channels.size(); ++s) {
    if (channels[s].values.size() != nao || channels[s].vectors.size() != nao * nao ||
        occupied[s] > nao)
      return std::nullopt;
  }
  Eigen::MatrixXd p_alpha, p_beta, p_total, p_spin;
  build_density_matrices(occupied, channels, p_alpha, p_beta, p_total, p_spin);
  const auto dipole = compute_dipole_au(system, p_total);
  if (!std::ranges::all_of(dipole, [](double v) { return std::isfinite(v); })) return std::nullopt;
  return dipole;
}

/** Compute dipole, Mulliken/Lowdin atomic charges, spin populations, and Mayer bond orders.
 * When `fractional_occupations` is non-empty (length nao, e.g. CASSCF natural orbitals),
 * assembles the exact 1-RDM P_total = C diag(n) C^T instead of integer occupied projectors. */
inline std::optional<ElectronicProperties> compute_electronic_properties(
    const generativeqc::core::System& system, std::span<const std::size_t> occupied,
    std::span<const generativeqc::scf::reference::EigenResult> channels,
    Eigen::MatrixXd& out_p_total, std::span<const double> fractional_occupations = {},
    std::optional<double> spin_squared_override = std::nullopt) {
  if (channels.empty() || occupied.size() != channels.size()) return std::nullopt;
  const std::size_t nao = channels[0].values.size();
  if (!nao || nao > 512) return std::nullopt;
  const auto owners = ao_atom_map(system);
  if (owners.size() != nao) return std::nullopt;

  const bool use_fractional = fractional_occupations.size() == nao;
  Eigen::MatrixXd p_alpha, p_beta, p_spin;
  if (use_fractional) {
    const auto n = static_cast<Eigen::Index>(nao);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c(
        channels[0].vectors.data(), n, n);
    Eigen::VectorXd occ_vec(n);
    for (Eigen::Index k = 0; k < n; ++k)
      occ_vec[k] = fractional_occupations[static_cast<std::size_t>(k)];
    out_p_total.noalias() = c * occ_vec.asDiagonal() * c.transpose();
    p_alpha = 0.5 * out_p_total;
    p_beta = p_alpha;
    p_spin = Eigen::MatrixXd::Zero(n, n);
  } else {
    build_density_matrices(occupied, channels, p_alpha, p_beta, out_p_total, p_spin);
  }

  const std::size_t natom = system.atoms.size();
  ElectronicProperties props;
  props.origin_dependent = system.charge != 0;
  props.dipole_au = compute_dipole_au(system, out_p_total);
  for (int axis = 0; axis < 3; ++axis)
    props.dipole_debye[axis] = props.dipole_au[axis] * kAuDipoleToDebye;
  props.dipole_norm_debye =
      std::hypot(props.dipole_debye[0], props.dipole_debye[1], props.dipole_debye[2]);

  // Exact overlap matrix S via cross_overlap(system, system) without computing Hcore/ERIs.
  std::vector<double> s_buf(nao * nao, 0.0);
  generativeqc::integrals::cross_overlap(system, system, s_buf);
  const auto n = static_cast<Eigen::Index>(nao);
  Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> s_raw(
      s_buf.data(), n, n);
  const Eigen::MatrixXd s_mat = 0.5 * (s_raw + s_raw.transpose());

  // Mulliken atomic charges and optional open-shell spin populations.
  props.mulliken_charges.resize(natom, 0.0);
  for (std::size_t a = 0; a < natom; ++a)
    props.mulliken_charges[a] = static_cast<double>(system.atoms[a].ionic_charge());
  const Eigen::MatrixXd ps_alpha = p_alpha * s_mat;
  const Eigen::MatrixXd ps_beta = p_beta * s_mat;
  const Eigen::MatrixXd ps_total = ps_alpha + ps_beta;
  for (std::size_t mu = 0; mu < nao; ++mu)
    props.mulliken_charges[owners[mu]] -=
        ps_total(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(mu));
  if (!use_fractional && channels.size() == 2) {
    std::vector<double> spin_pop(natom, 0.0);
    const Eigen::MatrixXd ps_spin = ps_alpha - ps_beta;
    for (std::size_t mu = 0; mu < nao; ++mu)
      spin_pop[owners[mu]] += ps_spin(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(mu));
    props.mulliken_spin = std::move(spin_pop);
  }

  // Exact single-determinant spin expectation value:
  //   <S^2> = S_z(S_z + 1) + N_beta - Tr(P_alpha S P_beta S)
  // where S_z = (N_alpha - N_beta) / 2. For restricted references P_a = P_b so
  // Tr(P_a S P_b S) = N_beta and spin contamination is identically zero.
  // For multiconfigurational CASSCF wavefunctions, use the exact CI <S^2>.
  const double sz =
      use_fractional
          ? 0.5 * static_cast<double>(system.multiplicity > 0 ? system.multiplicity - 1 : 0)
          : 0.5 * (static_cast<double>(occupied[0]) -
                   static_cast<double>(channels.size() == 1 ? occupied[0] : occupied[1]));
  props.s_squared_exact = sz * (sz + 1.0);
  if (spin_squared_override) {
    props.s_squared = *spin_squared_override;
  } else if (use_fractional || channels.size() == 1) {
    props.s_squared = props.s_squared_exact;
  } else {
    const double n_beta = static_cast<double>(occupied[1]);
    const double overlap_ab = ps_alpha.cwiseProduct(ps_beta.transpose()).sum();
    props.s_squared = props.s_squared_exact + n_beta - overlap_ab;
  }
  props.spin_contamination = props.s_squared - props.s_squared_exact;
  props.has_spin_expectation = std::isfinite(props.s_squared);

  // Lowdin symmetric orthogonalization S^(1/2) P S^(1/2).
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> s_eigen(s_mat);
  if (s_eigen.info() == Eigen::Success) {
    const Eigen::VectorXd sqrt_evals =
        s_eigen.eigenvalues().unaryExpr([](double v) { return v > 0.0 ? std::sqrt(v) : 0.0; });
    const Eigen::MatrixXd s_half =
        s_eigen.eigenvectors() * sqrt_evals.asDiagonal() * s_eigen.eigenvectors().transpose();
    const Eigen::MatrixXd p_lowdin = s_half * out_p_total * s_half;
    props.lowdin_charges.resize(natom, 0.0);
    for (std::size_t a = 0; a < natom; ++a)
      props.lowdin_charges[a] = static_cast<double>(system.atoms[a].ionic_charge());
    for (std::size_t mu = 0; mu < nao; ++mu)
      props.lowdin_charges[owners[mu]] -=
          p_lowdin(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(mu));
  }

  // Mayer bond orders: B_AB = 2 * sum_{mu in A, nu in B} [(P_a S)_mn (P_a S)_nm + (P_b S)_mn (P_b
  // S)_nm]. For closed-shell P_a = P_b = P/2, this identically equals sum (P S)_mn (P S)_nm.
  // For open-shell CASSCF natural orbitals we only retain the spin-traced 1-RDM P_total, so omit
  // spin-dependent Mayer bond orders rather than assuming an equal P_a = P_b split.
  if (!(use_fractional && system.multiplicity > 1)) {
    std::vector<std::vector<Eigen::Index>> atom_aos(natom);
    for (std::size_t mu = 0; mu < nao; ++mu)
      atom_aos[owners[mu]].push_back(static_cast<Eigen::Index>(mu));
    for (std::size_t a = 0; a < natom; ++a) {
      for (std::size_t b = a + 1; b < natom; ++b) {
        double bo = 0.0;
        for (const Eigen::Index mu : atom_aos[a]) {
          for (const Eigen::Index nu : atom_aos[b]) {
            bo += 2.0 * (ps_alpha(mu, nu) * ps_alpha(nu, mu) + ps_beta(mu, nu) * ps_beta(nu, mu));
          }
        }
        if (std::isfinite(bo) && bo >= 0.05) props.mayer_bond_orders.push_back({a, b, bo});
      }
    }
    std::ranges::sort(props.mayer_bond_orders,
                      [](const BondOrderEntry& lhs, const BondOrderEntry& rhs) {
                        if (lhs.order != rhs.order) return lhs.order > rhs.order;
                        return std::tie(lhs.a, lhs.b) < std::tie(rhs.a, rhs.b);
                      });
  }
  return props;
}

inline void append_electronic_properties(std::ostream& out, const ElectronicProperties& props,
                                         bool can_sample_density, bool can_sample_spin_density,
                                         bool can_sample_esp) {
  out << ",\"properties\":{\"dipoleAu\":[";
  for (int i = 0; i < 3; ++i) {
    if (i) out << ',';
    write_json_number(out, props.dipole_au[i]);
  }
  out << "],\"dipoleDebye\":[";
  for (int i = 0; i < 3; ++i) {
    if (i) out << ',';
    write_json_number(out, props.dipole_debye[i]);
  }
  out << "],\"dipoleNormDebye\":";
  write_json_number(out, props.dipole_norm_debye);
  out << ",\"originDependent\":" << (props.origin_dependent ? "true" : "false")
      << ",\"mullikenCharges\":[";
  for (std::size_t i = 0; i < props.mulliken_charges.size(); ++i) {
    if (i) out << ',';
    write_json_number(out, props.mulliken_charges[i]);
  }
  out << "],\"lowdinCharges\":[";
  for (std::size_t i = 0; i < props.lowdin_charges.size(); ++i) {
    if (i) out << ',';
    write_json_number(out, props.lowdin_charges[i]);
  }
  out << "],\"mullikenSpin\":";
  if (props.mulliken_spin) {
    out << '[';
    for (std::size_t i = 0; i < props.mulliken_spin->size(); ++i) {
      if (i) out << ',';
      write_json_number(out, (*props.mulliken_spin)[i]);
    }
    out << ']';
  } else {
    out << "null";
  }
  out << ",\"mayerBondOrders\":[";
  for (std::size_t i = 0; i < props.mayer_bond_orders.size(); ++i) {
    if (i) out << ',';
    const auto& bo = props.mayer_bond_orders[i];
    out << "{\"a\":" << bo.a << ",\"b\":" << bo.b << ",\"order\":";
    write_json_number(out, bo.order);
    out << '}';
  }
  out << "],\"sSquared\":";
  if (props.has_spin_expectation) {
    write_json_number(out, props.s_squared);
    out << ",\"sSquaredExact\":";
    write_json_number(out, props.s_squared_exact);
    out << ",\"spinContamination\":";
    write_json_number(out, props.spin_contamination);
  } else {
    out << "null,\"sSquaredExact\":null,\"spinContamination\":null";
  }
  out << ",\"canSampleDensity\":" << (can_sample_density ? "true" : "false")
      << ",\"canSampleSpinDensity\":" << (can_sample_spin_density ? "true" : "false")
      << ",\"canSampleEsp\":" << (can_sample_esp ? "true" : "false") << '}';
}

/** 1D McMurchie-Davidson Hermite expansion table E[i][j][t] for i, j <= 3. */
inline void build_md_e_table(unsigned max_i, unsigned max_j, double alpha, double beta, double ax,
                             double bx, double e[4][4][7]) {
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

/** Pre-contract the symmetric total density matrix into screened Hermite Gaussian pairs
 * directly from AoBasis's normalized public-AO Cartesian expansions (s/p/d/f). */
inline std::vector<HermitePair> build_hermite_esp_pairs(const generativeqc::dft::AoBasis& basis,
                                                        const Eigen::MatrixXd& p_total) {
  const std::size_t nao = basis.nao;
  const double* centers = basis.packed.data();
  const double* primitives = centers + 3 * basis.natom;
  const double* aos = primitives + 2 * basis.nprimitive;

  struct AoShellGroup {
    std::size_t atom{};
    std::size_t prim_begin{};
    std::size_t prim_count{};
    std::size_t ao_begin{};
    std::size_t ao_count{};
    unsigned max_l{};
    double max_weight{0.0};
  };
  std::vector<AoShellGroup> shells;
  for (std::size_t ao = 0; ao < nao;) {
    const double* first = aos + 16 * ao;
    const auto atom = static_cast<std::size_t>(first[0]);
    const auto prim_begin = static_cast<std::size_t>(first[1]);
    const auto prim_count = static_cast<std::size_t>(first[2]);
    std::size_t count = 1;
    unsigned max_l = 0;
    double max_weight = 0.0;
    auto update_l = [&](const double* rec) {
      const auto nterms = static_cast<unsigned>(rec[3]);
      for (unsigned t = 0; t < nterms && t < 3; ++t) {
        max_l = std::max(max_l,
                         static_cast<unsigned>(rec[4 + 4 * t] + rec[5 + 4 * t] + rec[6 + 4 * t]));
        max_weight = std::max(max_weight, std::abs(rec[7 + 4 * t]));
      }
    };
    update_l(first);
    while (ao + count < nao) {
      const double* rec = aos + 16 * (ao + count);
      if (rec[0] != first[0] || rec[1] != first[1] || rec[2] != first[2]) break;
      update_l(rec);
      ++count;
    }
    shells.push_back({atom, prim_begin, prim_count, ao, count, max_l, max_weight});
    ao += count;
  }

  std::vector<HermitePair> pairs;
  constexpr double kPairScreenTol = 1e-12;
  double ex[4][4][7];
  double ey[4][4][7];
  double ez[4][4][7];
  double coeff_grid[7][7][7];

  for (std::size_t sa = 0; sa < shells.size(); ++sa) {
    const auto& ga = shells[sa];
    const double* ra = centers + 3 * ga.atom;
    for (std::size_t sb = sa; sb < shells.size(); ++sb) {
      const auto& gb = shells[sb];
      const double* rb = centers + 3 * gb.atom;
      const double sym_factor = (sa == sb) ? 1.0 : 2.0;

      // Skip shell pairs whose density block is identically negligible.
      double max_p = 0.0;
      for (std::size_t i = 0; i < ga.ao_count; ++i) {
        for (std::size_t j = 0; j < gb.ao_count; ++j) {
          max_p = std::max(max_p, std::abs(p_total(static_cast<Eigen::Index>(ga.ao_begin + i),
                                                   static_cast<Eigen::Index>(gb.ao_begin + j))));
        }
      }
      if (max_p < kPairScreenTol) continue;

      const double dx = ra[0] - rb[0];
      const double dy = ra[1] - rb[1];
      const double dz = ra[2] - rb[2];
      const double rab2 = dx * dx + dy * dy + dz * dz;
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
          const double scale = sym_factor * ca * cb * (2.0 * std::numbers::pi / p);
          if (std::abs(scale) * max_p * ga.max_weight * gb.max_weight * overlap_decay <
              kPairScreenTol)
            continue;

          build_md_e_table(ga.max_l, gb.max_l, alpha, beta, ra[0], rb[0], ex);
          build_md_e_table(ga.max_l, gb.max_l, alpha, beta, ra[1], rb[1], ey);
          build_md_e_table(ga.max_l, gb.max_l, alpha, beta, ra[2], rb[2], ez);

          for (unsigned t = 0; t <= max_l; ++t)
            for (unsigned u = 0; u <= max_l - t; ++u)
              for (unsigned v = 0; v <= max_l - t - u; ++v) coeff_grid[t][u][v] = 0.0;

          for (std::size_t i = 0; i < ga.ao_count; ++i) {
            const double* rec_a = aos + 16 * (ga.ao_begin + i);
            const auto na_terms = static_cast<unsigned>(rec_a[3]);
            for (std::size_t j = 0; j < gb.ao_count; ++j) {
              const double p_ij = p_total(static_cast<Eigen::Index>(ga.ao_begin + i),
                                          static_cast<Eigen::Index>(gb.ao_begin + j));
              if (std::abs(p_ij) < kPairScreenTol) continue;
              const double* rec_b = aos + 16 * (gb.ao_begin + j);
              const auto nb_terms = static_cast<unsigned>(rec_b[3]);
              for (unsigned ta = 0; ta < na_terms && ta < 3; ++ta) {
                const auto ax_l = static_cast<unsigned>(rec_a[4 + 4 * ta]);
                const auto ay_l = static_cast<unsigned>(rec_a[5 + 4 * ta]);
                const auto az_l = static_cast<unsigned>(rec_a[6 + 4 * ta]);
                const double wa = rec_a[7 + 4 * ta];
                for (unsigned tb = 0; tb < nb_terms && tb < 3; ++tb) {
                  const auto bx_l = static_cast<unsigned>(rec_b[4 + 4 * tb]);
                  const auto by_l = static_cast<unsigned>(rec_b[5 + 4 * tb]);
                  const auto bz_l = static_cast<unsigned>(rec_b[6 + 4 * tb]);
                  const double wb = rec_b[7 + 4 * tb];
                  const double w = scale * p_ij * wa * wb;
                  if (std::abs(w) < kPairScreenTol) continue;
                  for (unsigned t = 0; t <= ax_l + bx_l; ++t) {
                    const double w_tx = w * ex[ax_l][bx_l][t];
                    if (w_tx == 0.0) continue;
                    for (unsigned u = 0; u <= ay_l + by_l; ++u) {
                      const double w_tu = w_tx * ey[ay_l][by_l][u];
                      if (w_tu == 0.0) continue;
                      for (unsigned v = 0; v <= az_l + bz_l; ++v) {
                        coeff_grid[t][u][v] += w_tu * ez[az_l][bz_l][v];
                      }
                    }
                  }
                }
              }
            }
          }

          HermitePair pair;
          pair.center = {(alpha * ra[0] + beta * rb[0]) / p, (alpha * ra[1] + beta * rb[1]) / p,
                         (alpha * ra[2] + beta * rb[2]) / p};
          pair.exponent = p;
          unsigned actual_max_l = 0;
          for (unsigned t = 0; t <= max_l; ++t) {
            for (unsigned u = 0; u <= max_l - t; ++u) {
              for (unsigned v = 0; v <= max_l - t - u; ++v) {
                const double c = coeff_grid[t][u][v];
                if (std::abs(c) > kPairScreenTol) {
                  pair.terms.push_back({t, u, v, c});
                  actual_max_l = std::max(actual_max_l, t + u + v);
                }
              }
            }
          }
          if (!pair.terms.empty()) {
            pair.max_l = actual_max_l;
            pairs.push_back(std::move(pair));
          }
        }
      }
    }
  }
  return pairs;
}

/** Evaluate exact analytic molecular ESP V(r) (Hartree/e) at arbitrary Bohr points.
 * Uses pre-contracted Hermite Gaussian pairs for through-f bases (fast & thread-parallel)
 * and falls back to build_esp_integrals for higher angular momentum. */
inline void evaluate_esp_points(const generativeqc::core::System& system,
                                const std::optional<generativeqc::dft::AoBasis>& basis,
                                const Eigen::MatrixXd& p_total,
                                const std::vector<HermitePair>& hermite_pairs,
                                const double* points_bohr, std::size_t point_count,
                                double* output) {
  if (!point_count) return;
  if (basis && !hermite_pairs.empty()) {
    constexpr std::size_t tile = 32;
    const std::size_t tile_count = (point_count + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
    generativeqc::runtime::web_threads::run_parallel(
        nthreads, [&](unsigned tid, unsigned total_workers) {
          // Fixed stack scratch for R[n][t][u][v] with max_l <= 6 (n + t + u + v <= 6).
          double boys[7];
          double r_cur[7][7][7];
          double r_next[7][7][7];
          for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
            const std::size_t begin = tile_idx * tile;
            const std::size_t end = std::min(point_count, begin + tile);
            for (std::size_t p_idx = begin; p_idx < end; ++p_idx) {
              const double cx = points_bohr[3 * p_idx];
              const double cy = points_bohr[3 * p_idx + 1];
              const double cz = points_bohr[3 * p_idx + 2];

              double v_nuc = 0.0;
              bool on_nucleus = false;
              for (const auto& atom : system.atoms) {
                const double dist =
                    std::hypot(cx - atom.position[0], cy - atom.position[1], cz - atom.position[2]);
                if (dist < 1e-10) {
                  on_nucleus = true;
                  break;
                }
                v_nuc += static_cast<double>(atom.ionic_charge()) / dist;
              }
              if (on_nucleus) {
                output[p_idx] = std::numeric_limits<double>::infinity();
                continue;
              }

              double v_el = 0.0;
              for (const auto& pair : hermite_pairs) {
                const double dx = pair.center[0] - cx;
                const double dy = pair.center[1] - cy;
                const double dz = pair.center[2] - cz;
                const double arg = pair.exponent * (dx * dx + dy * dy + dz * dz);
                const unsigned L = pair.max_l;
                if (L == 0) {
                  generativeqc::integrals::bounded_full_range_moments<6>(0, arg, boys);
                  v_el += pair.terms[0].coeff * boys[0];
                  continue;
                }
                generativeqc::integrals::bounded_full_range_moments<6>(L, arg, boys);
                // Build R_{t,u,v}^{(n)} bottom-up from n = L down to n = 0.
                const double neg_2p = -2.0 * pair.exponent;
                double scale_n = 1.0;
                for (unsigned k = 0; k < L; ++k) scale_n *= neg_2p;
                r_next[0][0][0] = scale_n * boys[L];
                for (int n = static_cast<int>(L) - 1; n >= 0; --n) {
                  scale_n /= neg_2p;
                  const unsigned rem = L - static_cast<unsigned>(n);
                  r_cur[0][0][0] = scale_n * boys[n];
                  for (unsigned v = 1; v <= rem; ++v) {
                    double val = dz * r_next[0][0][v - 1];
                    if (v > 1) val += static_cast<double>(v - 1) * r_next[0][0][v - 2];
                    r_cur[0][0][v] = val;
                  }
                  for (unsigned u = 1; u <= rem; ++u) {
                    for (unsigned v = 0; v <= rem - u; ++v) {
                      double val = dy * r_next[0][u - 1][v];
                      if (u > 1) val += static_cast<double>(u - 1) * r_next[0][u - 2][v];
                      r_cur[0][u][v] = val;
                    }
                  }
                  for (unsigned t = 1; t <= rem; ++t) {
                    for (unsigned u = 0; u <= rem - t; ++u) {
                      for (unsigned v = 0; v <= rem - t - u; ++v) {
                        double val = dx * r_next[t - 1][u][v];
                        if (t > 1) val += static_cast<double>(t - 1) * r_next[t - 2][u][v];
                        r_cur[t][u][v] = val;
                      }
                    }
                  }
                  if (n > 0) {
                    for (unsigned t = 0; t <= rem; ++t)
                      for (unsigned u = 0; u <= rem - t; ++u)
                        for (unsigned v = 0; v <= rem - t - u; ++v)
                          r_next[t][u][v] = r_cur[t][u][v];
                  }
                }
                for (const auto& term : pair.terms)
                  v_el += term.coeff * r_cur[term.t][term.u][term.v];
              }
              output[p_idx] = v_nuc - v_el;
            }
          }
        });
    return;
  }

  // Fallback for higher-angular-momentum bases (g+): exact AO ESP integral contraction in small
  // tiles.
  constexpr std::size_t tile = 8;
  const std::size_t nao = static_cast<std::size_t>(p_total.rows());
  const Eigen::Index n = p_total.rows();
  for (std::size_t begin = 0; begin < point_count; begin += tile) {
    const std::size_t count = std::min(tile, point_count - begin);
    const auto esp = generativeqc::integrals::build_esp_integrals(
        system, std::span<const double>{points_bohr + 3 * begin, 3 * count});
    for (std::size_t local = 0; local < count; ++local) {
      const double cx = points_bohr[3 * (begin + local)];
      const double cy = points_bohr[3 * (begin + local) + 1];
      const double cz = points_bohr[3 * (begin + local) + 2];
      double v_nuc = 0.0;
      for (const auto& atom : system.atoms) {
        const double dist =
            std::hypot(cx - atom.position[0], cy - atom.position[1], cz - atom.position[2]);
        v_nuc += dist < 1e-10 ? std::numeric_limits<double>::infinity()
                              : static_cast<double>(atom.ionic_charge()) / dist;
      }
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
          v_mat(esp.values.data() + local * nao * nao, n, n);
      output[begin + local] = v_nuc - p_total.cwiseProduct(v_mat).sum();
    }
  }
}

/** Sample total electron density rho(r) (mode=0) or spin density rho_a(r) - rho_b(r) (mode=1)
 * on a z-fastest orthogonal grid in Bohr, parallelized across WASM threads. */
inline void sample_density_grid(const generativeqc::dft::AoBasis& basis,
                                std::span<const std::size_t> occupied,
                                std::span<const generativeqc::scf::reference::EigenResult> channels,
                                unsigned mode, unsigned nx, unsigned ny, unsigned nz,
                                const double* grid, double* output, unsigned capacity,
                                std::span<const double> fractional_occupations = {}) {
  if (mode > 1) throw std::invalid_argument("Unsupported density sampling mode.");
  const std::size_t nao = basis.nao;
  const bool use_fractional = fractional_occupations.size() == nao;
  if (use_fractional) {
    if (mode == 1)
      throw std::invalid_argument(
          "Spin density sampling is not available for CASSCF natural orbitals.");
    std::vector<double> weights;
    std::vector<double> c_nat;
    for (std::size_t mo = 0; mo < nao; ++mo) {
      const double w = fractional_occupations[mo];
      if (w <= 1e-12) continue;
      weights.push_back(w);
      const std::size_t off = c_nat.size();
      c_nat.resize(off + nao);
      for (std::size_t ao = 0; ao < nao; ++ao) c_nat[off + ao] = channels[0].vectors[ao * nao + mo];
    }
    const std::size_t n_act = weights.size();
    constexpr std::size_t tile = 64;
    const std::size_t tile_count = (capacity + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
    generativeqc::runtime::web_threads::run_parallel(
        nthreads, [&](unsigned tid, unsigned total_workers) {
          std::array<double, 3 * tile> points;
          std::vector<double> aos(tile * nao);
          for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
            const std::size_t begin = tile_idx * tile;
            const auto count = std::min<std::size_t>(tile, capacity - begin);
            for (std::size_t point = 0; point < count; ++point) {
              const auto index = begin + point;
              points[point * 3] = grid[0] + (index / (ny * nz)) * grid[3];
              points[point * 3 + 1] = grid[1] + ((index / nz) % ny) * grid[3];
              points[point * 3 + 2] = grid[2] + (index % nz) * grid[3];
            }
            basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
            for (std::size_t point = 0; point < count; ++point) {
              const double* phi = aos.data() + point * nao;
              double rho = 0.0;
              for (std::size_t mo = 0; mo < n_act; ++mo) {
                const double psi = std::inner_product(c_nat.data() + mo * nao,
                                                      c_nat.data() + (mo + 1) * nao, phi, 0.0);
                rho += weights[mo] * psi * psi;
              }
              output[begin + point] = rho;
            }
          }
        });
    return;
  }
  if (mode == 1 && channels.size() < 2)
    throw std::invalid_argument("Spin density requires an unrestricted (open-shell) calculation.");
  const bool restricted = channels.size() == 1;
  const std::size_t nocc_a = occupied[0];
  const std::size_t nocc_b = restricted ? 0 : occupied[1];

  // Pack occupied MO columns contiguous as [nocc, nao] for cache-friendly inner products.
  std::vector<double> c_a(nocc_a * nao);
  for (std::size_t mo = 0; mo < nocc_a; ++mo)
    for (std::size_t ao = 0; ao < nao; ++ao)
      c_a[mo * nao + ao] = channels[0].vectors[ao * nao + mo];
  std::vector<double> c_b(nocc_b * nao);
  if (!restricted) {
    for (std::size_t mo = 0; mo < nocc_b; ++mo)
      for (std::size_t ao = 0; ao < nao; ++ao)
        c_b[mo * nao + ao] = channels[1].vectors[ao * nao + mo];
  }

  constexpr std::size_t tile = 64;
  const std::size_t tile_count = (capacity + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
  generativeqc::runtime::web_threads::run_parallel(
      nthreads, [&](unsigned tid, unsigned total_workers) {
        std::array<double, 3 * tile> points;
        std::vector<double> aos(tile * nao);
        for (std::size_t tile_idx = tid; tile_idx < tile_count; tile_idx += total_workers) {
          const std::size_t begin = tile_idx * tile;
          const auto count = std::min<std::size_t>(tile, capacity - begin);
          for (std::size_t point = 0; point < count; ++point) {
            const auto index = begin + point;
            points[point * 3] = grid[0] + (index / (ny * nz)) * grid[3];
            points[point * 3 + 1] = grid[1] + ((index / nz) % ny) * grid[3];
            points[point * 3 + 2] = grid[2] + (index % nz) * grid[3];
          }
          basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
          for (std::size_t point = 0; point < count; ++point) {
            const double* phi = aos.data() + point * nao;
            double rho_a = 0.0;
            for (std::size_t mo = 0; mo < nocc_a; ++mo) {
              const double psi =
                  std::inner_product(c_a.data() + mo * nao, c_a.data() + (mo + 1) * nao, phi, 0.0);
              rho_a += psi * psi;
            }
            if (restricted) {
              output[begin + point] = 2.0 * rho_a;
            } else {
              double rho_b = 0.0;
              for (std::size_t mo = 0; mo < nocc_b; ++mo) {
                const double psi = std::inner_product(c_b.data() + mo * nao,
                                                      c_b.data() + (mo + 1) * nao, phi, 0.0);
                rho_b += psi * psi;
              }
              output[begin + point] = (mode == 0) ? (rho_a + rho_b) : (rho_a - rho_b);
            }
          }
        }
      });
}

}  // namespace web_properties
