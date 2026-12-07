#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3588_part1 failure: " + message);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "test_f12_3588_part1 mismatch for " << label
        << ": actual=" << actual << " expected=" << expected << " err=" << err << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells,
                                       generativeqc::core::BasisRepresentation rep, int charge = 0,
                                       int multiplicity = 1) {
  generativeqc::core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = rep;
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

generativeqc::core::System shift_coord(const generativeqc::core::System& sys, std::size_t coord,
                                       double delta) {
  generativeqc::core::System out = sys;
  out.atoms[coord / 3].position[coord % 3] += delta;
  return out;
}

void build_oriented_h2_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                               generativeqc::core::System& aux) {
  // Non-axis-aligned oriented H2 singlet (bond length ~1.40 bohr, matching issue #3588 Sec. 4.3).
  const std::vector<generativeqc::core::Atom> atoms{
      {1, {0.0, 0.0, 0.0}, 0},
      {1, {1.348430, 0.269686, -0.314634}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {0, 0, {{0.122, 1.0}}},
      {0, 1, {{0.727, 1.0}}},
      {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {1, 0, {{0.122, 1.0}}},
      {1, 1, {{0.727, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{2.4, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{2.4, 1.0}}},
      {1, 1, {{1.8, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{14.0, 1.0}}}, {0, 0, {{3.8, 1.0}}}, {0, 0, {{1.1, 1.0}}}, {0, 0, {{0.3, 1.0}}},
      {0, 1, {{2.6, 1.0}}},  {0, 1, {{0.8, 1.0}}}, {0, 2, {{1.5, 1.0}}}, {1, 0, {{14.0, 1.0}}},
      {1, 0, {{3.8, 1.0}}},  {1, 0, {{1.1, 1.0}}}, {1, 0, {{0.3, 1.0}}}, {1, 1, {{2.6, 1.0}}},
      {1, 1, {{0.8, 1.0}}},  {1, 2, {{1.5, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, 0, 1);
}

void build_h3_doublet_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                              generativeqc::core::System& aux) {
  // Asymmetric H3 doublet (na=2, nb=1 => nonzero aa and ab spin blocks).
  const std::vector<generativeqc::core::Atom> atoms{
      {1, {0.0, 0.0, 0.0}, 0},
      {1, {1.50, 0.15, -0.10}, 0},
      {1, {0.40, 1.65, 0.25}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {0, 0, {{0.45, 1.0}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{1.8, 1.0}}}, {0, 1, {{1.1, 1.0}}}, {1, 0, {{1.8, 1.0}}},
      {1, 1, {{1.1, 1.0}}}, {2, 0, {{1.8, 1.0}}}, {2, 1, {{1.1, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{8.0, 1.0}}}, {0, 0, {{1.8, 1.0}}}, {0, 0, {{0.4, 1.0}}}, {0, 1, {{1.2, 1.0}}},
      {1, 0, {{8.0, 1.0}}}, {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}}, {1, 1, {{1.2, 1.0}}},
      {2, 0, {{8.0, 1.0}}}, {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}}, {2, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, 0, 2);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, 0, 2);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, 0, 2);
}

void build_h2o_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                       generativeqc::core::System& aux, int charge = 0, int multiplicity = 1) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
      {2, 0, {{1.6, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
}

// ============================================================================
// Independent textbook dense spin-orbital CCSD-F12b reference solver
// (Stanton-Gauss spin-orbital CCSD + Knizia Eqs. 4.123-4.127).
// Shares ZERO coupled-cluster or F12-CCSD code with f12_ccsd.cpp / f12_ccsd_uhf.cpp.
// ============================================================================
struct DenseSpinOrbitalCcsdF12Result {
  double e_c_mp2{0.0};                 // 1/4 sum C_sp * t2_MP2 (coupling inside MP2-F12)
  double ccsd_f12b_extra_energy{0.0};  // E_CCSD_F12b_corr - E_F12_uncoupled
  double mp2_ordinary_energy{0.0};
  std::size_t iterations{0};
};

DenseSpinOrbitalCcsdF12Result solve_independent_dense_spin_orbital_ccsd_f12b(
    const generativeqc::core::System& obs, const generativeqc::core::System& cabs,
    const generativeqc::core::System& aux,
    const generativeqc::f12::MolecularDfMp2F12Options& mp2_o) {
  auto uo = mp2_o;
  uo.unrestricted = true;
  uo.compute_forces = false;
  const auto session =
      generativeqc::f12::MolecularUhfF12ForceSession::prepare(obs, cabs, aux, false, uo);
  const auto& st = session.state();

  const std::size_t oa_full = st.n_occ_alpha;
  const std::size_t ob_full = st.n_occ_beta;
  const std::size_t va = st.n_vir_alpha;
  const std::size_t vb = st.n_vir_beta;
  const std::size_t n_mo = st.n_mo_obs;
  const std::size_t n_cabs = st.n_cabs;
  const std::size_t n_ri = st.n_ri;
  const std::size_t n_aux = st.n_aux;

  const auto& frozen_b = uo.frozen_occupied_indices_beta.empty() ? uo.frozen_occupied_indices
                                                                 : uo.frozen_occupied_indices_beta;
  const auto act_a = generativeqc::f12::resolve_active_occupied_indices(
      oa_full, uo.n_frozen_core, uo.frozen_occupied_indices, "dense_ref(alpha)");
  const auto act_b = generativeqc::f12::resolve_active_occupied_indices(
      ob_full, uo.n_frozen_core, frozen_b, "dense_ref(beta)");

  // Spin-orbital indexing:
  // Active occupied: [0 .. na-1] alpha, [na .. na+nb-1] beta (total no = na + nb).
  // Virtual:         [0 .. va-1] alpha, [va .. va+vb-1] beta (total nv = va + vb).
  const std::size_t na = act_a.size();
  const std::size_t nb = act_b.size();
  const std::size_t no = na + nb;
  const std::size_t nv = va + vb;
  const std::size_t ns = no + nv;

  struct SpinOrb {
    int spin;            // 0 = alpha, 1 = beta
    std::size_t mo_idx;  // index in [0, n_mo)
  };
  std::vector<SpinOrb> orbs(ns);
  for (std::size_t ia = 0; ia < na; ++ia) orbs[ia] = {0, act_a[ia]};
  for (std::size_t ib = 0; ib < nb; ++ib) orbs[na + ib] = {1, act_b[ib]};
  for (std::size_t a = 0; a < va; ++a) orbs[no + a] = {0, oa_full + a};
  for (std::size_t b = 0; b < vb; ++b) orbs[no + va + b] = {1, ob_full + b};

  // Fock matrix in active spin-orbital basis [ns, ns].
  std::vector<double> f(ns * ns, 0.0);
  auto F = [&](std::size_t p, std::size_t q) -> double& { return f[p * ns + q]; };
  for (std::size_t p = 0; p < ns; ++p) {
    for (std::size_t q = 0; q < ns; ++q) {
      if (orbs[p].spin != orbs[q].spin) continue;
      const auto& fri = (orbs[p].spin == 0) ? st.fock_ri_alpha : st.fock_ri_beta;
      F(p, q) = fri[orbs[p].mo_idx * n_ri + orbs[q].mo_idx];
    }
  }

  // Raw chemist DF ERI (pr|qs) from b_mo_corr [n_aux, n_mo, n_mo].
  const auto& ba = session.b_mo_corr_alpha();
  const auto& bb = session.b_mo_corr_beta();
  auto chem_eri = [&](int s1, std::size_t p, std::size_t r, int s2, std::size_t q,
                      std::size_t s) -> double {
    const auto& b1 = (s1 == 0) ? ba : bb;
    const auto& b2 = (s2 == 0) ? ba : bb;
    double sum = 0.0;
    for (std::size_t P = 0; P < n_aux; ++P) {
      sum += b1[(P * n_mo + p) * n_mo + r] * b2[(P * n_mo + q) * n_mo + s];
    }
    return sum;
  };

  // Antisymmetrized physicist ERI <pq||rs> = <pq|rs> - <pq|sr> in spin-orbital basis.
  auto g4 = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
    return ((p * ns + q) * ns + r) * ns + s;
  };
  std::vector<double> g(ns * ns * ns * ns, 0.0);
  for (std::size_t p = 0; p < ns; ++p) {
    for (std::size_t q = 0; q < ns; ++q) {
      for (std::size_t r = 0; r < ns; ++r) {
        for (std::size_t s = 0; s < ns; ++s) {
          double val = 0.0;
          if (orbs[p].spin == orbs[r].spin && orbs[q].spin == orbs[s].spin) {
            val += chem_eri(orbs[p].spin, orbs[p].mo_idx, orbs[r].mo_idx, orbs[q].spin,
                            orbs[q].mo_idx, orbs[s].mo_idx);
          }
          if (orbs[p].spin == orbs[s].spin && orbs[q].spin == orbs[r].spin) {
            val -= chem_eri(orbs[p].spin, orbs[p].mo_idx, orbs[s].mo_idx, orbs[q].spin,
                            orbs[q].mo_idx, orbs[r].mo_idx);
          }
          g[g4(p, q, r, s)] = val;
        }
      }
    }
  }

  // Helper: robust Dunlap DF geminal (i1 p1 | op | i2 p2) in RI basis.
  auto robust_df = [&](int s1, std::size_t i1, std::size_t p1, int s2, std::size_t i2,
                       std::size_t p2, const std::vector<std::vector<double>>& raw1,
                       const std::vector<std::vector<double>>& raw2,
                       const std::vector<double>& metric) -> double {
    const auto& fit1 = (s1 == 0) ? st.fit_by_occ_alpha[i1] : st.fit_by_occ_beta[i1];
    const auto& fit2 = (s2 == 0) ? st.fit_by_occ_alpha[i2] : st.fit_by_occ_beta[i2];
    const auto& r1 = raw1[i1];
    const auto& r2 = raw2[i2];
    double val = 0.0;
    for (std::size_t P = 0; P < n_aux; ++P) {
      const double f1 = fit1[P * n_ri + p1];
      const double f2 = fit2[P * n_ri + p2];
      val += f1 * r2[P * n_ri + p2] + r1[P * n_ri + p1] * f2;
      double mf = 0.0;
      for (std::size_t Q = 0; Q < n_aux; ++Q) {
        mf += metric[P * n_aux + Q] * fit2[Q * n_ri + p2];
      }
      val -= f1 * mf;
    }
    return val;
  };

  auto raw_f12_of = [&](int s, std::size_t i1, std::size_t p1, int s2, std::size_t i2,
                        std::size_t p2) {
    return robust_df(s, i1, p1, s2, i2, p2,
                     (s == 0) ? st.raw_f12_by_occ_alpha : st.raw_f12_by_occ_beta,
                     (s2 == 0) ? st.raw_f12_by_occ_alpha : st.raw_f12_by_occ_beta, st.metric_f12);
  };
  auto raw_f12_r_of = [&](int s, std::size_t i1, std::size_t p1, int s2, std::size_t i2,
                          std::size_t p2) {
    return robust_df(
        s, i1, p1, s2, i2, p2,
        (s == 0) ? st.raw_f12_over_coulomb_by_occ_alpha : st.raw_f12_over_coulomb_by_occ_beta,
        (s2 == 0) ? st.raw_f12_over_coulomb_by_occ_alpha : st.raw_f12_over_coulomb_by_occ_beta,
        st.metric_f12_over_coulomb);
  };

  // Raw C and V in RI space for opposite-spin pairs require spin-overlap S_ab = C_ri_a^T S_ri
  // C_ri_b for the 1/8 particle-exchange SP dressing: M_dressed = 3/8 M + 1/8 S_ab M^T S_ab.
  const auto& sab = st.cross_overlap_ri;
  auto opp_dressed_mat = [&](const std::vector<double>& m_raw) -> std::vector<double> {
    // m_raw is [n_ri, n_ri] indexed (p_alpha, q_beta).
    // (S_ab * m_raw^T * S_ab)_{p, q} = sum_{u, v} sab[p, u] * m_raw[v, u] * sab[v, q].
    std::vector<double> tmp(n_ri * n_ri, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p)
      for (std::size_t v = 0; v < n_ri; ++v) {
        double s = 0.0;
        for (std::size_t u = 0; u < n_ri; ++u) s += sab[p * n_ri + u] * m_raw[v * n_ri + u];
        tmp[p * n_ri + v] = s;
      }
    std::vector<double> out(n_ri * n_ri, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p)
      for (std::size_t q = 0; q < n_ri; ++q) {
        double s = 0.0;
        for (std::size_t v = 0; v < n_ri; ++v) s += tmp[p * n_ri + v] * sab[v * n_ri + q];
        out[p * n_ri + q] = 0.375 * m_raw[p * n_ri + q] + 0.125 * s;
      }
    return out;
  };

  auto raw_C_same = [&](int s1, std::size_t i1, std::size_t i2, std::size_t a1,
                        std::size_t b2) -> double {
    const auto& f1 = (s1 == 0) ? st.fock_ri_alpha : st.fock_ri_beta;
    double sum = 0.0;
    for (std::size_t x = 0; x < n_cabs; ++x) {
      const std::size_t rx = n_mo + x;
      sum += f1[a1 * n_ri + rx] * raw_f12_of(s1, i1, rx, s1, i2, b2);
      sum += f1[b2 * n_ri + rx] * raw_f12_of(s1, i1, a1, s1, i2, rx);
    }
    return sum;
  };

  auto raw_V_same = [&](int s1, std::size_t i1, std::size_t i2, std::size_t p1,
                        std::size_t q2) -> double {
    double val = raw_f12_r_of(s1, i1, p1, s1, i2, q2);
    for (std::size_t r = 0; r < n_mo; ++r)
      for (std::size_t s = 0; s < n_mo; ++s)
        val -= chem_eri(s1, p1, r, s1, q2, s) * raw_f12_of(s1, i1, r, s1, i2, s);
    return val;
  };

  // Precompute dressed opposite-spin F12 and F12/r matrices for each active (i_alpha, j_beta).
  std::vector<std::vector<double>> opp_f_dr(na * nb);
  std::vector<std::vector<double>> opp_fg_dr(na * nb);
  for (std::size_t ia = 0; ia < na; ++ia) {
    for (std::size_t jb = 0; jb < nb; ++jb) {
      std::vector<double> f_raw(n_ri * n_ri, 0.0), fg_raw(n_ri * n_ri, 0.0);
      for (std::size_t p = 0; p < n_ri; ++p)
        for (std::size_t q = 0; q < n_ri; ++q) {
          f_raw[p * n_ri + q] = raw_f12_of(0, act_a[ia], p, 1, act_b[jb], q);
          fg_raw[p * n_ri + q] = raw_f12_r_of(0, act_a[ia], p, 1, act_b[jb], q);
        }
      opp_f_dr[ia * nb + jb] = opp_dressed_mat(f_raw);
      opp_fg_dr[ia * nb + jb] = opp_dressed_mat(fg_raw);
    }
  }
  auto dressed_C_opp = [&](std::size_t ia, std::size_t jb, std::size_t ma,
                           std::size_t mb) -> double {
    const auto& fdr = opp_f_dr[ia * nb + jb];
    double sum = 0.0;
    for (std::size_t x = 0; x < n_cabs; ++x) {
      const std::size_t rx = n_mo + x;
      sum += fdr[ma * n_ri + rx] * st.fock_ri_beta[mb * n_ri + rx];
      sum += st.fock_ri_alpha[ma * n_ri + rx] * fdr[rx * n_ri + mb];
    }
    return sum;
  };
  auto dressed_V_opp = [&](std::size_t ia, std::size_t jb, std::size_t pa,
                           std::size_t qb) -> double {
    const auto& fdr = opp_f_dr[ia * nb + jb];
    const auto& fgdr = opp_fg_dr[ia * nb + jb];
    double val = fgdr[pa * n_ri + qb];
    for (std::size_t r = 0; r < n_mo; ++r)
      for (std::size_t s = 0; s < n_mo; ++s)
        val -= chem_eri(0, pa, r, 1, qb, s) * fdr[r * n_ri + s];
    return val;
  };

  // Build SP-dressed antisymmetrized spin-orbital tensors:
  //   c_sp[i, j, a, b]  (antisymmetric in i<->j and a<->b)
  //   w_vv[i, j, a, b]  (antisymmetric in i<->j and a<->b)
  //   w_vo[i, j, a, k]  (antisymmetric in i<->j; same convention as uccsd_f12_sources)
  auto idx_oovv = [&](std::size_t i, std::size_t j, std::size_t a, std::size_t b) {
    return ((i * no + j) * nv + a) * nv + b;
  };
  auto idx_oovo = [&](std::size_t i, std::size_t j, std::size_t a, std::size_t k) {
    return ((i * no + j) * nv + a) * no + k;
  };
  std::vector<double> c_sp(no * no * nv * nv, 0.0);
  std::vector<double> w_vv(no * no * nv * nv, 0.0);
  std::vector<double> w_vo(no * no * nv * no, 0.0);

  for (std::size_t i = 0; i < no; ++i) {
    for (std::size_t j = 0; j < no; ++j) {
      const int si = orbs[i].spin;
      const int sj = orbs[j].spin;
      const std::size_t mi = orbs[i].mo_idx;
      const std::size_t mj = orbs[j].mo_idx;
      for (std::size_t a = 0; a < nv; ++a) {
        const int sa = orbs[no + a].spin;
        const std::size_t ma = orbs[no + a].mo_idx;
        for (std::size_t b = 0; b < nv; ++b) {
          const int sb = orbs[no + b].spin;
          const std::size_t mb = orbs[no + b].mo_idx;
          if (si == sj && sa == sb && si == sa) {
            c_sp[idx_oovv(i, j, a, b)] =
                0.25 * (raw_C_same(si, mi, mj, ma, mb) - raw_C_same(si, mi, mj, mb, ma));
            w_vv[idx_oovv(i, j, a, b)] =
                0.25 * (raw_V_same(si, mi, mj, ma, mb) - raw_V_same(si, mi, mj, mb, ma));
          } else if (si != sj && sa != sb) {
            const std::size_t ia_idx = (si == 0) ? i : j;
            const std::size_t jb_idx = (si == 0) ? (j - na) : (i - na);
            const std::size_t ma_v = (sa == 0) ? ma : mb;
            const std::size_t mb_v = (sa == 0) ? mb : ma;
            const double sign = (si == sa) ? 1.0 : -1.0;
            c_sp[idx_oovv(i, j, a, b)] = sign * dressed_C_opp(ia_idx, jb_idx, ma_v, mb_v);
            w_vv[idx_oovv(i, j, a, b)] = sign * dressed_V_opp(ia_idx, jb_idx, ma_v, mb_v);
          }
        }
        for (std::size_t k = 0; k < no; ++k) {
          const int sk = orbs[k].spin;
          const std::size_t mk = orbs[k].mo_idx;
          if (si == sj && sa == sk && si == sa) {
            w_vo[idx_oovo(i, j, a, k)] =
                0.25 * (raw_V_same(si, mi, mj, ma, mk) - raw_V_same(si, mi, mj, mk, ma));
          } else if (si != sj && sa != sk) {
            const std::size_t ia_idx = (si == 0) ? i : j;
            const std::size_t jb_idx = (si == 0) ? (j - na) : (i - na);
            const std::size_t pa = (sa == 0) ? ma : mk;
            const std::size_t qb = (sa == 0) ? mk : ma;
            const double sign = (si == sa) ? 1.0 : -1.0;
            w_vo[idx_oovo(i, j, a, k)] = sign * dressed_V_opp(ia_idx, jb_idx, pa, qb);
          }
        }
      }
    }
  }

  // Singles source R1_f12[i, a] = sum_j W_vo[i, j, a, j].
  std::vector<double> r1_f12(no * nv, 0.0);
  for (std::size_t i = 0; i < no; ++i) {
    for (std::size_t a = 0; a < nv; ++a) {
      double s = 0.0;
      for (std::size_t j = 0; j < no; ++j) s += w_vo[idx_oovo(i, j, a, j)];
      r1_f12[i * nv + a] = s;
    }
  }

  auto eval_energy = [&](const std::vector<double>& t1, const std::vector<double>& t2) -> double {
    double e = 0.0;
    for (std::size_t i = 0; i < no; ++i) {
      for (std::size_t a = 0; a < nv; ++a) {
        e += (F(i, no + a) + r1_f12[i * nv + a]) * t1[i * nv + a];
      }
    }
    for (std::size_t i = 0; i < no; ++i) {
      for (std::size_t j = 0; j < no; ++j) {
        for (std::size_t a = 0; a < nv; ++a) {
          for (std::size_t b = 0; b < nv; ++b) {
            const double t2v = t2[idx_oovv(i, j, a, b)];
            const double tau =
                t2v + t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a];
            // Ordinary CCSD: 1/4 <ij||ab> tau_ij^ab
            // F12b connected C*t2: 1/4 C_sp * t2 (NO factor of 2, NO disconnected t1*t1!)
            // F12b V_vv*tau: 1/4 W_vv * tau
            e += 0.25 * g[g4(i, j, no + a, no + b)] * tau;
            e += 0.25 * c_sp[idx_oovv(i, j, a, b)] * t2v;
            e += 0.25 * w_vv[idx_oovv(i, j, a, b)] * tau;
          }
        }
      }
    }
    return e;
  };

  // Initialize MP2 guess (t1 = 0, t2 = <ab||ij> / (e_i + e_j - e_a - e_b)) and check MP2-F12 limit!
  std::vector<double> t1(no * nv, 0.0);
  std::vector<double> t2(no * no * nv * nv, 0.0);
  double e_mp2 = 0.0;
  for (std::size_t i = 0; i < no; ++i) {
    for (std::size_t j = 0; j < no; ++j) {
      for (std::size_t a = 0; a < nv; ++a) {
        for (std::size_t b = 0; b < nv; ++b) {
          const double denom = F(i, i) + F(j, j) - F(no + a, no + a) - F(no + b, no + b);
          const double val = g[g4(no + a, no + b, i, j)] / denom;
          t2[idx_oovv(i, j, a, b)] = val;
          e_mp2 += 0.25 * g[g4(i, j, no + a, no + b)] * val;
        }
      }
    }
  }
  double e_c_mp2 = 0.0;
  for (std::size_t i = 0; i < no; ++i) {
    for (std::size_t j = 0; j < no; ++j) {
      for (std::size_t a = 0; a < nv; ++a) {
        for (std::size_t b = 0; b < nv; ++b) {
          const double denom = F(i, i) + F(j, j) - F(no + a, no + a) - F(no + b, no + b);
          const double gv = g[g4(i, j, no + a, no + b)];
          const double cv = c_sp[idx_oovv(i, j, a, b)];
          // Exact MP2-F12 C-coupling in the Hylleraas functional:
          // E_MP2 + E_C_mp2 = 1/4 sum (g + C_sp)^2 / (e_i + e_j - e_a - e_b)
          // => E_C_mp2 = 1/4 sum (2 g C_sp + C_sp^2) / (e_i + e_j - e_a - e_b).
          e_c_mp2 += 0.25 * (2.0 * gv * cv + cv * cv) / denom;
        }
      }
    }
  }

  // Textbook Stanton-Gauss spin-orbital CCSD + Knizia Eqs. 4.123-4.124 F12b residuals.
  std::size_t iter = 0;
  bool converged = false;
  for (; iter < 600; ++iter) {
    std::vector<double> tau_tilde(no * no * nv * nv, 0.0);
    std::vector<double> tau(no * no * nv * nv, 0.0);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j)
        for (std::size_t a = 0; a < nv; ++a)
          for (std::size_t b = 0; b < nv; ++b) {
            const double d = t1[i * nv + a] * t1[j * nv + b] - t1[i * nv + b] * t1[j * nv + a];
            tau_tilde[idx_oovv(i, j, a, b)] = t2[idx_oovv(i, j, a, b)] + 0.5 * d;
            tau[idx_oovv(i, j, a, b)] = t2[idx_oovv(i, j, a, b)] + d;
          }

    // Intermediates Fae, Fmi, Fme, Wmnij, Wabef, Wmbej (Stanton et al. 1991 Eqs. 3-8).
    std::vector<double> Fae(nv * nv, 0.0);
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t e = 0; e < nv; ++e) {
        double v = (a == e) ? 0.0 : F(no + a, no + e);
        for (std::size_t m = 0; m < no; ++m) v -= 0.5 * F(m, no + e) * t1[m * nv + a];
        for (std::size_t m = 0; m < no; ++m)
          for (std::size_t ff = 0; ff < nv; ++ff)
            v += t1[m * nv + ff] * g[g4(m, no + a, no + ff, no + e)];
        for (std::size_t m = 0; m < no; ++m)
          for (std::size_t n = 0; n < no; ++n)
            for (std::size_t ff = 0; ff < nv; ++ff)
              v -= 0.5 * tau_tilde[idx_oovv(m, n, a, ff)] * g[g4(m, n, no + e, no + ff)];
        Fae[a * nv + e] = v;
      }

    std::vector<double> Fmi(no * no, 0.0);
    for (std::size_t m = 0; m < no; ++m)
      for (std::size_t i = 0; i < no; ++i) {
        double v = (m == i) ? 0.0 : F(m, i);
        for (std::size_t e = 0; e < nv; ++e) v += 0.5 * t1[i * nv + e] * F(m, no + e);
        for (std::size_t n = 0; n < no; ++n)
          for (std::size_t e = 0; e < nv; ++e) v += t1[n * nv + e] * g[g4(m, n, i, no + e)];
        for (std::size_t n = 0; n < no; ++n)
          for (std::size_t e = 0; e < nv; ++e)
            for (std::size_t ff = 0; ff < nv; ++ff)
              v += 0.5 * tau_tilde[idx_oovv(i, n, e, ff)] * g[g4(m, n, no + e, no + ff)];
        Fmi[m * no + i] = v;
      }

    std::vector<double> Fme(no * nv, 0.0);
    for (std::size_t m = 0; m < no; ++m)
      for (std::size_t e = 0; e < nv; ++e) {
        double v = F(m, no + e);
        for (std::size_t n = 0; n < no; ++n)
          for (std::size_t ff = 0; ff < nv; ++ff)
            v += t1[n * nv + ff] * g[g4(m, n, no + e, no + ff)];
        Fme[m * nv + e] = v;
      }

    auto i4o = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d) {
      return ((a * no + b) * no + c) * no + d;
    };
    std::vector<double> Wmnij(no * no * no * no, 0.0);
    for (std::size_t m = 0; m < no; ++m)
      for (std::size_t n = 0; n < no; ++n)
        for (std::size_t i = 0; i < no; ++i)
          for (std::size_t j = 0; j < no; ++j) {
            double v = g[g4(m, n, i, j)];
            for (std::size_t e = 0; e < nv; ++e)
              v +=
                  t1[j * nv + e] * g[g4(m, n, i, no + e)] - t1[i * nv + e] * g[g4(m, n, j, no + e)];
            for (std::size_t e = 0; e < nv; ++e)
              for (std::size_t ff = 0; ff < nv; ++ff)
                v += 0.25 * tau[idx_oovv(i, j, e, ff)] * g[g4(m, n, no + e, no + ff)];
            Wmnij[i4o(m, n, i, j)] = v;
          }

    auto i4v = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d) {
      return ((a * nv + b) * nv + c) * nv + d;
    };
    std::vector<double> Wabef(nv * nv * nv * nv, 0.0);
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t b = 0; b < nv; ++b)
        for (std::size_t e = 0; e < nv; ++e)
          for (std::size_t ff = 0; ff < nv; ++ff) {
            double v = g[g4(no + a, no + b, no + e, no + ff)];
            for (std::size_t m = 0; m < no; ++m)
              v -= t1[m * nv + b] * g[g4(no + a, m, no + e, no + ff)] -
                   t1[m * nv + a] * g[g4(no + b, m, no + e, no + ff)];
            for (std::size_t m = 0; m < no; ++m)
              for (std::size_t n = 0; n < no; ++n)
                v += 0.25 * tau[idx_oovv(m, n, a, b)] * g[g4(m, n, no + e, no + ff)];
            Wabef[i4v(a, b, e, ff)] = v;
          }

    auto iovvo = [&](std::size_t m, std::size_t b, std::size_t e, std::size_t j) {
      return ((m * nv + b) * nv + e) * no + j;
    };
    std::vector<double> Wmbej(no * nv * nv * no, 0.0);
    for (std::size_t m = 0; m < no; ++m)
      for (std::size_t b = 0; b < nv; ++b)
        for (std::size_t e = 0; e < nv; ++e)
          for (std::size_t j = 0; j < no; ++j) {
            double v = g[g4(m, no + b, no + e, j)];
            for (std::size_t ff = 0; ff < nv; ++ff)
              v += t1[j * nv + ff] * g[g4(m, no + b, no + e, no + ff)];
            for (std::size_t n = 0; n < no; ++n) v -= t1[n * nv + b] * g[g4(m, n, no + e, j)];
            for (std::size_t n = 0; n < no; ++n)
              for (std::size_t ff = 0; ff < nv; ++ff)
                v -= (0.5 * t2[idx_oovv(j, n, ff, b)] + t1[j * nv + ff] * t1[n * nv + b]) *
                     g[g4(m, n, no + e, no + ff)];
            Wmbej[iovvo(m, b, e, j)] = v;
          }

    // Singles residual R1 (Stanton Eq. 1 + F12b R1_f12).
    std::vector<double> r1(no * nv, 0.0);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a) {
        double v = F(i, no + a) + r1_f12[i * nv + a];
        v += (F(no + a, no + a) - F(i, i)) * t1[i * nv + a];
        for (std::size_t e = 0; e < nv; ++e) v += t1[i * nv + e] * Fae[a * nv + e];
        for (std::size_t m = 0; m < no; ++m) v -= t1[m * nv + a] * Fmi[m * no + i];
        for (std::size_t m = 0; m < no; ++m)
          for (std::size_t e = 0; e < nv; ++e) v += t2[idx_oovv(i, m, a, e)] * Fme[m * nv + e];
        for (std::size_t n = 0; n < no; ++n)
          for (std::size_t ff = 0; ff < nv; ++ff)
            v -= t1[n * nv + ff] * g[g4(n, no + a, i, no + ff)];
        for (std::size_t m = 0; m < no; ++m)
          for (std::size_t e = 0; e < nv; ++e)
            for (std::size_t ff = 0; ff < nv; ++ff)
              v -= 0.5 * t2[idx_oovv(i, m, e, ff)] * g[g4(m, no + a, no + e, no + ff)];
        for (std::size_t m = 0; m < no; ++m)
          for (std::size_t n = 0; n < no; ++n)
            for (std::size_t e = 0; e < nv; ++e)
              v -= 0.5 * t2[idx_oovv(m, n, a, e)] * g[g4(n, m, no + e, i)];
        r1[i * nv + a] = v;
      }

    // Doubles residual R2 (Stanton Eq. 2 + F12b C_sp + W_vv - W_vo*t1 + P(ab) W_vo*t1).
    std::vector<double> r2(no * no * nv * nv, 0.0);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j)
        for (std::size_t a = 0; a < nv; ++a)
          for (std::size_t b = 0; b < nv; ++b) {
            double v = g[g4(i, j, no + a, no + b)] + c_sp[idx_oovv(i, j, a, b)] +
                       w_vv[idx_oovv(i, j, a, b)];
            v += (F(no + a, no + a) + F(no + b, no + b) - F(i, i) - F(j, j)) *
                 t2[idx_oovv(i, j, a, b)];
            // F12b linear-in-t1 doubles terms: -W_vo[i,j,a,k]*t1[k,b] + W_vo[i,j,b,k]*t1[k,a].
            for (std::size_t k = 0; k < no; ++k) {
              v -= w_vo[idx_oovo(i, j, a, k)] * t1[k * nv + b];
              v += w_vo[idx_oovo(i, j, b, k)] * t1[k * nv + a];
            }
            for (std::size_t e = 0; e < nv; ++e) {
              double Fae_be = Fae[b * nv + e];
              double Fae_ae = Fae[a * nv + e];
              for (std::size_t m = 0; m < no; ++m) {
                Fae_be -= 0.5 * t1[m * nv + b] * Fme[m * nv + e];
                Fae_ae -= 0.5 * t1[m * nv + a] * Fme[m * nv + e];
              }
              v += t2[idx_oovv(i, j, a, e)] * Fae_be - t2[idx_oovv(i, j, b, e)] * Fae_ae;
            }
            for (std::size_t m = 0; m < no; ++m) {
              double Fmi_mj = Fmi[m * no + j];
              double Fmi_mi = Fmi[m * no + i];
              for (std::size_t e = 0; e < nv; ++e) {
                Fmi_mj += 0.5 * t1[j * nv + e] * Fme[m * nv + e];
                Fmi_mi += 0.5 * t1[i * nv + e] * Fme[m * nv + e];
              }
              v -= t2[idx_oovv(i, m, a, b)] * Fmi_mj - t2[idx_oovv(j, m, a, b)] * Fmi_mi;
            }
            for (std::size_t m = 0; m < no; ++m)
              for (std::size_t n = 0; n < no; ++n)
                v += 0.5 * tau[idx_oovv(m, n, a, b)] * Wmnij[i4o(m, n, i, j)];
            for (std::size_t e = 0; e < nv; ++e)
              for (std::size_t ff = 0; ff < nv; ++ff)
                v += 0.5 * tau[idx_oovv(i, j, e, ff)] * Wabef[i4v(a, b, e, ff)];
            for (std::size_t m = 0; m < no; ++m)
              for (std::size_t e = 0; e < nv; ++e) {
                v += t2[idx_oovv(i, m, a, e)] * Wmbej[iovvo(m, b, e, j)] -
                     t1[i * nv + e] * t1[m * nv + a] * g[g4(m, no + b, no + e, j)];
                v -= t2[idx_oovv(j, m, a, e)] * Wmbej[iovvo(m, b, e, i)] -
                     t1[j * nv + e] * t1[m * nv + a] * g[g4(m, no + b, no + e, i)];
                v -= t2[idx_oovv(i, m, b, e)] * Wmbej[iovvo(m, a, e, j)] -
                     t1[i * nv + e] * t1[m * nv + b] * g[g4(m, no + a, no + e, j)];
                v += t2[idx_oovv(j, m, b, e)] * Wmbej[iovvo(m, a, e, i)] -
                     t1[j * nv + e] * t1[m * nv + b] * g[g4(m, no + a, no + e, i)];
              }
            for (std::size_t e = 0; e < nv; ++e) {
              v += t1[i * nv + e] * g[g4(no + a, no + b, no + e, j)] -
                   t1[j * nv + e] * g[g4(no + a, no + b, no + e, i)];
            }
            for (std::size_t m = 0; m < no; ++m) {
              v -=
                  t1[m * nv + a] * g[g4(m, no + b, i, j)] - t1[m * nv + b] * g[g4(m, no + a, i, j)];
            }
            r2[idx_oovv(i, j, a, b)] = v;
          }

    double max_res = 0.0;
    for (double x : r1) {
      require(std::isfinite(x), "dense spin-orbital CCSD-F12b reference r1 is non-finite");
      max_res = std::max(max_res, std::abs(x));
    }
    for (double x : r2) {
      require(std::isfinite(x), "dense spin-orbital CCSD-F12b reference r2 is non-finite");
      max_res = std::max(max_res, std::abs(x));
    }
    if (max_res < 1.0e-13) {
      converged = true;
      break;
    }

    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a)
        t1[i * nv + a] += r1[i * nv + a] / (F(i, i) - F(no + a, no + a));
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j)
        for (std::size_t a = 0; a < nv; ++a)
          for (std::size_t b = 0; b < nv; ++b)
            t2[idx_oovv(i, j, a, b)] += r2[idx_oovv(i, j, a, b)] /
                                        (F(i, i) + F(j, j) - F(no + a, no + a) - F(no + b, no + b));
  }

  require(converged,
          "dense spin-orbital CCSD-F12b reference did not converge within 600 iterations");
  return DenseSpinOrbitalCcsdF12Result{e_c_mp2, eval_energy(t1, t2), e_mp2, iter};
}

void verify_two_step_ccsd_forces(const std::string& label, const generativeqc::core::System& obs,
                                 const generativeqc::core::System& cabs,
                                 const generativeqc::core::System& aux,
                                 const generativeqc::f12::MolecularDfCcsdF12Options& opts,
                                 const std::vector<std::size_t>& coords, double h, double tol) {
  auto ana_opts = opts;
  ana_opts.mp2_f12.compute_forces = true;
  const auto ana = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, ana_opts);
  const std::size_t expected_coords = 3 * obs.atoms.size();
  require(ana.total_forces.size() == expected_coords,
          label + " analytic force vector length mismatch");
  auto e_opts = opts;
  e_opts.mp2_f12.compute_forces = false;

  double max_err_h = 0.0;
  double max_err_half = 0.0;
  double max_err_rich = 0.0;
  for (std::size_t coord : coords) {
    require(coord < expected_coords, label + " coordinate index out of range");
    auto eval = [&](double d) {
      return generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
                 shift_coord(obs, coord, d), shift_coord(cabs, coord, d),
                 shift_coord(aux, coord, d), e_opts)
          .total_energy;
    };
    const double fm2 = eval(-h);
    const double fp2 = eval(+h);
    const double fm1 = eval(-0.5 * h);
    const double fp1 = eval(+0.5 * h);
    const double f_h = -(fp2 - fm2) / (2.0 * h);
    const double f_half = -(fp1 - fm1) / h;
    const double f_rich = (4.0 * f_half - f_h) / 3.0;
    require(std::isfinite(f_h) && std::isfinite(f_half) && std::isfinite(f_rich),
            label + " non-finite FD force");
    require_near(ana.total_forces[coord], f_rich, tol,
                 label + " Richardson FD force coord " + std::to_string(coord));
    max_err_h = std::max(max_err_h, std::abs(ana.total_forces[coord] - f_h));
    max_err_half = std::max(max_err_half, std::abs(ana.total_forces[coord] - f_half));
    max_err_rich = std::max(max_err_rich, std::abs(ana.total_forces[coord] - f_rich));
  }
  std::cout << std::scientific << std::setprecision(2) << "[PASS] " << label
            << " two-step FD err: h=" << max_err_h << " h/2=" << max_err_half
            << " Rich=" << max_err_rich << " Eh/bohr\n";
  require(max_err_rich < tol,
          label + " Richardson FD force mismatch: " + std::to_string(max_err_rich));
}

void test_oriented_h2_singlet_independent_dense_and_forces() {
  generativeqc::core::System obs, cabs, aux;
  build_oriented_h2_systems(obs, cabs, aux);

  generativeqc::f12::MolecularDfCcsdF12Options opts{};
  opts.enable_f12 = true;
  opts.mp2_f12.slater_beta = 0.9;
  opts.triples_model = generativeqc::f12::F12TriplesModel::None;

  const auto rhf = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
  auto u_opts = opts;
  u_opts.mp2_f12.unrestricted = true;
  const auto uhf = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, u_opts);
  const auto dense = solve_independent_dense_spin_orbital_ccsd_f12b(obs, cabs, aux, opts.mp2_f12);

  // E_F12_uncoupled = E_MP2_F12_corr - E_C_mp2 (where E_C_mp2 = 1/4 sum C_sp * t2_MP2, weight 1!).
  // This simultaneously verifies 1.1a (exact MP2-F12 C*t2 limit with no factor-of-2 bug) and 1.1b!
  const double dense_ccsd_f12b_corr =
      dense.ccsd_f12b_extra_energy + (rhf.mp2_f12_correction_energy - dense.e_c_mp2);
  require_near(dense.mp2_ordinary_energy, rhf.mp2_ordinary_energy, 1.0e-12,
               "oriented H2 MP2 ordinary vs dense");
  require_near(rhf.ccsd_f12b_corr_energy, dense_ccsd_f12b_corr, 1.0e-11,
               "oriented H2 RHF CCSD-F12b vs independent dense");
  require_near(uhf.ccsd_f12b_corr_energy, dense_ccsd_f12b_corr, 1.0e-11,
               "oriented H2 UHF CCSD-F12b vs independent dense");
  require_near(rhf.total_energy, uhf.total_energy, 1.0e-12, "oriented H2 RHF==UHF");

  std::cout << std::setprecision(12)
            << "[PASS] #3588 1.1a/1.1b oriented H2 singlet (beta=0.9): E_CCSD-F12b_corr="
            << rhf.ccsd_f12b_corr_energy << " dCCSD-F12b=" << rhf.delta_ccsd_f12b_energy
            << " dense_err=" << std::abs(rhf.ccsd_f12b_corr_energy - dense_ccsd_f12b_corr)
            << " Ha\n";

  // Verify ALL 6 Cartesian coordinates by two-step central differences & Richardson extrapolation.
  verify_two_step_ccsd_forces("#3588 oriented H2 RHF CCSD-F12b (all 6 coords)", obs, cabs, aux,
                              opts, {0, 1, 2, 3, 4, 5}, 1.0e-3, 1.0e-9);
  verify_two_step_ccsd_forces("#3588 oriented H2 UHF CCSD-F12b (all 6 coords)", obs, cabs, aux,
                              u_opts, {0, 1, 2, 3, 4, 5}, 1.0e-3, 1.0e-9);
}

void test_uhf_h3_and_frozen_core_independent_dense() {
  // 1. Open-shell UHF H3 doublet (na=2, nb=1 => nonzero aa and ab).
  {
    generativeqc::core::System obs, cabs, aux;
    build_h3_doublet_systems(obs, cabs, aux);
    generativeqc::f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = true;
    opts.amplitude_tolerance = 1.0e-12;
    opts.energy_tolerance = 1.0e-13;
    opts.mp2_f12.unrestricted = true;
    opts.mp2_f12.slater_beta = 0.9;
    opts.triples_model = generativeqc::f12::F12TriplesModel::None;
    const auto res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    const auto dense = solve_independent_dense_spin_orbital_ccsd_f12b(obs, cabs, aux, opts.mp2_f12);
    const double dense_corr =
        dense.ccsd_f12b_extra_energy + (res.mp2_f12_correction_energy - dense.e_c_mp2);
    require_near(res.ccsd_f12b_corr_energy, dense_corr, 1.0e-11,
                 "H3 doublet UHF CCSD-F12b vs independent dense");
    std::cout << std::setprecision(12)
              << "[PASS] #3588 1.1b H3 doublet UHF CCSD-F12b vs dense: err="
              << std::abs(res.ccsd_f12b_corr_energy - dense_corr) << " Ha\n";
    verify_two_step_ccsd_forces("#3588 H3 doublet UHF CCSD-F12b", obs, cabs, aux, opts, {0, 4, 8},
                                1.0e-3, 1.0e-9);
  }

  // 2. Frozen-core RHF H2O (n_frozen_core=1 AND non-prefix frozen_occupied_indices={1}) vs dense.
  {
    generativeqc::core::System obs, cabs, aux;
    build_h2o_systems(obs, cabs, aux, 0, 1);

    for (bool non_prefix : {false, true}) {
      generativeqc::f12::MolecularDfCcsdF12Options opts{};
      opts.enable_f12 = true;
      opts.amplitude_tolerance = 1.0e-12;
      opts.energy_tolerance = 1.0e-13;
      opts.triples_model = generativeqc::f12::F12TriplesModel::None;
      if (non_prefix) {
        opts.mp2_f12.frozen_occupied_indices = {1};
      } else {
        opts.mp2_f12.n_frozen_core = 1;
      }
      const auto rhf = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
      auto u_opts = opts;
      u_opts.mp2_f12.unrestricted = true;
      const auto uhf =
          generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, u_opts);
      const auto dense =
          solve_independent_dense_spin_orbital_ccsd_f12b(obs, cabs, aux, opts.mp2_f12);
      const double dense_corr =
          dense.ccsd_f12b_extra_energy + (rhf.mp2_f12_correction_energy - dense.e_c_mp2);
      require(rhf.n_frozen_core == 1 && uhf.n_frozen_core == 1,
              "frozen-core count must be recorded as 1");
      require_near(rhf.ccsd_f12b_corr_energy, dense_corr, 1.0e-11,
                   "frozen-core RHF H2O CCSD-F12b vs dense");
      require_near(uhf.ccsd_f12b_corr_energy, dense_corr, 1.0e-11,
                   "frozen-core UHF H2O CCSD-F12b vs dense");
      std::cout << "[PASS] #3588 1.2 H2O frozen=" << (non_prefix ? "{1}" : "1")
                << " RHF & UHF CCSD-F12b vs dense err="
                << std::abs(rhf.ccsd_f12b_corr_energy - dense_corr) << " Ha\n";
    }
  }

  // 3. Frozen-core UHF H2O+ doublet (n_frozen_core=1 => 4 alpha, 3 beta active: nonzero aa, bb,
  // ab).
  {
    generativeqc::core::System obs, cabs, aux;
    build_h2o_systems(obs, cabs, aux, 1, 2);
    generativeqc::f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = true;
    opts.amplitude_tolerance = 1.0e-12;
    opts.energy_tolerance = 1.0e-13;
    opts.mp2_f12.unrestricted = true;
    opts.mp2_f12.n_frozen_core = 1;
    opts.triples_model = generativeqc::f12::F12TriplesModel::None;
    const auto res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    const auto dense = solve_independent_dense_spin_orbital_ccsd_f12b(obs, cabs, aux, opts.mp2_f12);
    const double dense_corr =
        dense.ccsd_f12b_extra_energy + (res.mp2_f12_correction_energy - dense.e_c_mp2);
    require(res.n_frozen_core == 1, "H2O+ frozen-core count must be 1");
    require_near(res.ccsd_f12b_corr_energy, dense_corr, 1.0e-11,
                 "frozen-core UHF H2O+ CCSD-F12b vs dense");
    std::cout << "[PASS] #3588 1.1b/1.2 H2O+ doublet frozen=1 (aa/bb/ab nonzero) vs dense err="
              << std::abs(res.ccsd_f12b_corr_energy - dense_corr) << " Ha\n";
  }
}

void test_pyscf_frozen_core_oracles() {
  // Exact PySCF 2.14.0 DF-RCCSD(T) (H2O) and DF-UCCSD(T) (H2O+) frozen-core oracles.
  {
    generativeqc::core::System obs, cabs, aux;
    build_h2o_systems(obs, cabs, aux, 0, 1);

    generativeqc::f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = false;
    opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
    opts.mp2_f12.n_frozen_core = 1;
    const auto r1 = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    require_near(r1.hf_energy, -74.980687598908887, 1.0e-10, "PySCF RHF H2O frozen=1 HF");
    require_near(r1.ccsd_f12b_corr_energy, -0.050902778157715, 1.0e-10,
                 "PySCF RHF H2O frozen=1 CCSD");
    require_near(r1.triples_energy, -0.000072924960959, 1.0e-10, "PySCF RHF H2O frozen=1 (T)");

    opts.mp2_f12.n_frozen_core = 0;
    opts.mp2_f12.frozen_occupied_indices = {1};
    const auto r2 = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    require_near(r2.ccsd_f12b_corr_energy, -0.035721380053021, 1.0e-10,
                 "PySCF RHF H2O frozen=[1] CCSD");
    require_near(r2.triples_energy, -0.000037149317281, 1.0e-10, "PySCF RHF H2O frozen=[1] (T)");
  }
  {
    generativeqc::core::System obs, cabs, aux;
    build_h2o_systems(obs, cabs, aux, 1, 2);

    generativeqc::f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = false;
    opts.mp2_f12.unrestricted = true;
    opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
    opts.mp2_f12.n_frozen_core = 1;
    const auto r1 = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    require_near(r1.hf_energy, -74.671474200661251, 1.0e-10, "PySCF UHF H2O+ frozen=1 HF");
    require_near(r1.ccsd_f12b_corr_energy, -0.039759910928115, 1.0e-10,
                 "PySCF UHF H2O+ frozen=1 UCCSD");
    require_near(r1.triples_energy, -0.000135146393861, 1.0e-10, "PySCF UHF H2O+ frozen=1 (T)");

    opts.mp2_f12.n_frozen_core = 0;
    opts.mp2_f12.frozen_occupied_indices = {1};
    opts.mp2_f12.frozen_occupied_indices_beta = {1};
    const auto r2 = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    require_near(r2.ccsd_f12b_corr_energy, -0.024174746395043, 1.0e-10,
                 "PySCF UHF H2O+ frozen=([1],[1]) UCCSD");
    require_near(r2.triples_energy, -0.000038733046065, 1.0e-10,
                 "PySCF UHF H2O+ frozen=([1],[1]) (T)");
  }
  std::cout << "[PASS] #3588 1.2 PySCF 2.14.0 frozen-core RHF H2O & UHF H2O+ (prefix & non-prefix) "
               "oracles matched to <1e-10 Ha\n";
}

void test_frozen_core_invariants_forces_cuda_and_focal_guards() {
  generativeqc::core::System obs, cabs, aux;
  build_h2o_systems(obs, cabs, aux, 0, 1);
  generativeqc::core::System obs_p, cabs_p, aux_p;
  build_h2o_systems(obs_p, cabs_p, aux_p, 1, 2);

  // 1. HF and CABS singles must remain strictly invariant to n_frozen_core (0 vs 1 vs {1}).
  generativeqc::f12::MolecularDfMp2F12Options m0{}, m1{}, m_idx{};
  m1.n_frozen_core = 1;
  m_idx.frozen_occupied_indices = {1};
  const auto r_m0 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, m0);
  const auto r_m1 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, m1);
  const auto r_mi = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, m_idx);
  require_near(r_m1.hf_energy, r_m0.hf_energy, 1.0e-14, "RHF MP2-F12 frozen=1 HF invariance");
  require_near(r_m1.cabs_singles_energy, r_m0.cabs_singles_energy, 1.0e-14,
               "RHF MP2-F12 frozen=1 CABS invariance");
  require_near(r_mi.cabs_singles_energy, r_m0.cabs_singles_energy, 1.0e-14,
               "RHF MP2-F12 frozen={1} CABS invariance");
  require(r_m1.n_frozen_core == 1 && r_m1.orbital_f12_energies.size() == 4,
          "RHF MP2-F12 frozen=1 orbital_f12_energies length");

  // 2. Closed-shell RHF == UHF invariance for frozen=1 and frozen={1} (MP2-F12 + CCSD-F12b(T+)).
  auto um1 = m1;
  um1.unrestricted = true;
  um1.compute_forces = true;
  m1.compute_forces = true;
  const auto rf_m1 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, m1);
  const auto uf_m1 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, um1);
  require_near(rf_m1.total_energy, uf_m1.total_energy, 1.0e-12, "frozen=1 MP2-F12 RHF==UHF E");
  const std::size_t n_h2o_coords = 3 * obs.atoms.size();
  require(rf_m1.total_forces.size() == n_h2o_coords && uf_m1.total_forces.size() == n_h2o_coords,
          "frozen=1 MP2-F12 force vector length mismatch");
  for (std::size_t c = 0; c < n_h2o_coords; ++c) {
    require_near(rf_m1.total_forces[c], uf_m1.total_forces[c], 1.0e-10,
                 "frozen=1 MP2-F12 RHF==UHF F");
  }

  generativeqc::f12::MolecularDfCcsdF12Options cc_r{};
  cc_r.enable_f12 = true;
  cc_r.mp2_f12.n_frozen_core = 1;
  cc_r.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  cc_r.mp2_f12.compute_forces = true;
  auto cc_u = cc_r;
  cc_u.mp2_f12.unrestricted = true;
  const auto r_cc = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, cc_r);
  const auto u_cc = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, cc_u);
  require_near(r_cc.total_energy, u_cc.total_energy, 1.0e-11, "frozen=1 CCSD-F12b(T+) RHF==UHF E");
  require(r_cc.total_forces.size() == n_h2o_coords && u_cc.total_forces.size() == n_h2o_coords,
          "frozen=1 CCSD-F12b(T+) force vector length mismatch");
  for (std::size_t c = 0; c < n_h2o_coords; ++c) {
    require_near(r_cc.total_forces[c], u_cc.total_forces[c], 1.0e-10,
                 "frozen=1 CCSD-F12b(T+) RHF==UHF F");
  }

  // 3. Frozen-core analytic forces vs two-step Richardson FD for RHF (prefix + non-prefix) & UHF.
  verify_two_step_ccsd_forces("#3588 RHF H2O frozen=1 CCSD-F12b(T+)", obs, cabs, aux, cc_r, {2, 5},
                              1.0e-3, 1.0e-8);
  generativeqc::f12::MolecularDfCcsdF12Options cc_nonpref{};
  cc_nonpref.enable_f12 = true;
  cc_nonpref.mp2_f12.frozen_occupied_indices = {1};
  cc_nonpref.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  verify_two_step_ccsd_forces("#3588 RHF H2O frozen={1} CCSD-F12b(T)", obs, cabs, aux, cc_nonpref,
                              {2, 5}, 1.0e-3, 1.0e-8);

  generativeqc::f12::MolecularDfCcsdF12Options ucc_p{};
  ucc_p.enable_f12 = true;
  ucc_p.mp2_f12.unrestricted = true;
  ucc_p.mp2_f12.n_frozen_core = 1;
  ucc_p.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  verify_two_step_ccsd_forces("#3588 UHF H2O+ frozen=1 UCCSD-F12b(T+)", obs_p, cabs_p, aux_p, ucc_p,
                              {2, 5}, 1.0e-3, 1.0e-8);

  // 4. UHF H2O+ frozen-core MP2-F12 analytic forces vs two-step Richardson FD + HF/CABS invariance.
  {
    generativeqc::f12::MolecularDfMp2F12Options up0{}, up1{};
    up0.unrestricted = true;
    up1.unrestricted = true;
    up1.n_frozen_core = 1;
    up1.compute_forces = true;
    const auto r0 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs_p, cabs_p, aux_p, up0);
    const auto r1 = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs_p, cabs_p, aux_p, up1);
    const std::size_t expected_p_coords = 3 * obs_p.atoms.size();
    require(r1.total_forces.size() == expected_p_coords,
            "UHF H2O+ frozen=1 MP2-F12 force vector length mismatch");
    require_near(r1.hf_energy, r0.hf_energy, 1.0e-14, "UHF H2O+ frozen=1 HF invariance");
    require_near(r1.cabs_singles_energy, r0.cabs_singles_energy, 1.0e-14,
                 "UHF H2O+ frozen=1 CABS invariance");
    auto e_up1 = up1;
    e_up1.compute_forces = false;
    const double h = 1.0e-3;
    double max_err = 0.0;
    for (std::size_t coord : {std::size_t{2}, std::size_t{5}}) {
      require(coord < expected_p_coords, "UHF H2O+ frozen=1 MP2-F12 coord out of range");
      auto ev = [&](double d) {
        return generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
                   shift_coord(obs_p, coord, d), shift_coord(cabs_p, coord, d),
                   shift_coord(aux_p, coord, d), e_up1)
            .total_energy;
      };
      const double fh = -(ev(h) - ev(-h)) / (2.0 * h);
      const double f2 = -(ev(0.5 * h) - ev(-0.5 * h)) / h;
      const double fr = (4.0 * f2 - fh) / 3.0;
      require(std::isfinite(fh) && std::isfinite(f2) && std::isfinite(fr),
              "UHF H2O+ frozen=1 MP2-F12 non-finite FD force");
      require_near(r1.total_forces[coord], fr, 1.0e-8,
                   "UHF H2O+ frozen=1 MP2-F12 FD coord " + std::to_string(coord));
      max_err = std::max(max_err, std::abs(r1.total_forces[coord] - fr));
    }
    require(max_err < 1.0e-8, "UHF H2O+ frozen=1 MP2-F12 FD mismatch: " + std::to_string(max_err));
    std::cout << "[PASS] #3588 1.2 UHF H2O+ frozen=1 MP2-F12 FD err=" << max_err << " Eh/bohr\n";
  }

  // 5. CUDA RHF MP2-F12 frozen-core parity (when a CUDA device is available).
#if GENERATIVEQC_HAS_CUDA
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    generativeqc::f12::MolecularDfMp2F12Options c1{}, ci{};
    c1.n_frozen_core = 1;
    ci.frozen_occupied_indices = {1};
    const auto g1 =
        generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, c1);
    const auto gi =
        generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, ci);
    require_near(g1.total_energy, r_m1.total_energy, 1.0e-13, "CUDA frozen=1 MP2-F12 vs CPU");
    require_near(gi.total_energy, r_mi.total_energy, 1.0e-13, "CUDA frozen={1} MP2-F12 vs CPU");
    require(g1.n_frozen_core == 1 && gi.n_frozen_core == 1, "CUDA n_frozen_core metadata");
    std::cout
        << "[PASS] #3588 1.2 CUDA RHF MP2-F12 frozen=1 & frozen={1} parity vs CPU (<1e-13 Ha)\n";
  }
#endif

  // 6. Focal ΔCV frozen-core mismatch guard (must reject all-active valence + nonzero ΔCV).
  for (bool unrestricted : {false, true}) {
    const auto& o = unrestricted ? obs_p : obs;
    const auto& c = unrestricted ? cabs_p : cabs;
    const auto& a = unrestricted ? aux_p : aux;
    generativeqc::f12::F12FocalRequest bad_req{};
    bad_req.primary_slot = {o, c, a, std::nullopt, 2, 1.0};
    bad_req.unrestricted = unrestricted;
    bad_req.n_frozen_core = 0;  // All-active valence!
    generativeqc::f12::F12CorrectionOptions cv_opts{};
    cv_opts.n_frozen_valence = 1;  // Incompatible with n_frozen_core = 0!
    cv_opts.n_frozen_cv = 0;
    cv_opts.unrestricted = unrestricted;
    bad_req.delta_cv_slot = generativeqc::f12::F12AdditiveSlot{o, a, cv_opts};
    bool threw = false;
    try {
      (void)generativeqc::f12::execute_f12_focal_cpu(bad_req);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "focal driver must reject all-active valence paired with nonzero ΔCV");

    // Matching n_frozen_core = 1 succeeds cleanly.
    bad_req.n_frozen_core = 1;
    const auto ok = generativeqc::f12::execute_f12_focal_cpu(bad_req);
    require(std::isfinite(ok.total_energy), "consistent frozen-core focal+ΔCV must succeed");
  }
  std::cout
      << "[PASS] #3588 1.2 focal incompatible valence/ΔCV frozen-core guard verified (RHF & UHF)\n";
}

}  // namespace

int main() {
  test_oriented_h2_singlet_independent_dense_and_forces();
  test_uhf_h3_and_frozen_core_independent_dense();
  test_pyscf_frozen_core_oracles();
  test_frozen_core_invariants_forces_cuda_and_focal_guards();
  std::cout << "All #3588 Part 1 (1.1a, 1.1b, 1.2) native verification tests passed!\n";
  return 0;
}
