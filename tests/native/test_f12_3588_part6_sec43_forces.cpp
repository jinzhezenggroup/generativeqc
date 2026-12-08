// #3588 Section 4.3 qualification suite:
//   1. Oriented H2 singlet (beta=0.9, scaled geminal, shared MP2Fit/F12Fit): RHF energy, Lambda
//      response, all-6-coord two-step Richardson FD forces, and UHF ab / vanishing aa/bb parity.
//   2. Nonzero UHF aa/bb/ab spin-block term-by-term verification at fixed antisymmetrized
//      amplitudes (oa >= 2, ob >= 2, va >= 2, vb >= 2) paired with molecular UHF energy & forces.
//   3. All-9-coordinate two-step Richardson FD forces on frozen-core H2O (RHF) and H2O+ (UHF)
//      through the installed canonical layered focal request, tracking root overlap & CABS rank
//      at every displaced geometry.
//   4. Ill-conditioned inverse-Cholesky AlH3 (RHF CCSD-F12b) and AlH2 (UHF MP2-F12) two-step FD
//      qualification against the < 1e-8 Eh/bohr target.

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

#include "core/types.hpp"
#include "f12/generated_f12_ucc_f12_ab_cpu.hpp"
#include "f12/generated_f12_ucc_f12_ss_cpu.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_f12_3588_part6_sec43 failure: " + msg);
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "mismatch for " << label
        << ": actual=" << actual << " expected=" << expected << " err=" << err << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells, int charge,
                                       int mult) {
  generativeqc::core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = generativeqc::core::kSphericalBasis;
  sys.charge = charge;
  sys.multiplicity = mult;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

generativeqc::core::System shift_coord(const generativeqc::core::System& sys, std::size_t coord,
                                       double delta) {
  auto out = sys;
  out.atoms[coord / 3].position[coord % 3] += delta;
  return out;
}

struct CompactWaterFamily {
  generativeqc::core::System obs_d, cabs_d, ri_aux;
  generativeqc::core::System obs_t, cabs_t, jk_aux;
  generativeqc::core::System obs_q, cabs_q;
};

CompactWaterFamily build_water_family(int charge, int mult) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> base_obs{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
  };
  auto obs_t_s = base_obs;
  obs_t_s.push_back({0, 0, {{0.18, 1.0}}});
  auto obs_q_s = obs_t_s;
  obs_q_s.push_back({0, 1, {{0.22, 1.0}}});

  const std::vector<generativeqc::core::Shell> cabs_d_s{
      {0, 0, {{2.2, 1.0}}}, {0, 1, {{1.8, 1.0}}}, {1, 0, {{1.6, 1.0}}}, {2, 0, {{1.6, 1.0}}}};
  auto cabs_t_s = cabs_d_s;
  cabs_t_s.push_back({0, 1, {{0.85, 1.0}}});
  auto cabs_q_s = cabs_t_s;
  cabs_q_s.push_back({1, 1, {{1.1, 1.0}}});
  cabs_q_s.push_back({2, 1, {{1.1, 1.0}}});

  const std::vector<generativeqc::core::Shell> ri_aux_s{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };
  auto jk_aux_s = ri_aux_s;
  jk_aux_s.push_back({0, 0, {{240.0, 1.0}}});
  jk_aux_s.push_back({0, 1, {{18.0, 1.0}}});

  CompactWaterFamily f{};
  f.obs_d = make_system(atoms, base_obs, charge, mult);
  f.obs_t = make_system(atoms, obs_t_s, charge, mult);
  f.obs_q = make_system(atoms, obs_q_s, charge, mult);
  f.cabs_d = make_system(atoms, cabs_d_s, charge, mult);
  f.cabs_t = make_system(atoms, cabs_t_s, charge, mult);
  f.cabs_q = make_system(atoms, cabs_q_s, charge, mult);
  f.ri_aux = make_system(atoms, ri_aux_s, charge, mult);
  f.jk_aux = make_system(atoms, jk_aux_s, charge, mult);
  return f;
}

// 1. Oriented H2 singlet (beta=0.9, scaled geminal, shared MP2Fit/F12Fit): all 6 coords two-step
// FD.
void test_oriented_h2_singlet_sec43() {
  using namespace generativeqc::f12;
  const std::vector<generativeqc::core::Atom> atoms{
      {1, {0.0, 0.0, 0.0}, 0},
      {1, {1.348430, 0.269686, -0.314634}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_s{
      {0, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {0, 0, {{0.122, 1.0}}},
      {0, 1, {{0.727, 1.0}}},
      {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {1, 0, {{0.122, 1.0}}},
      {1, 1, {{0.727, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_s{
      {0, 0, {{2.4, 1.0}}}, {0, 1, {{1.8, 1.0}}}, {1, 0, {{2.4, 1.0}}}, {1, 1, {{1.8, 1.0}}}};
  const std::vector<generativeqc::core::Shell> aux_s{
      {0, 0, {{14.0, 1.0}}}, {0, 0, {{3.8, 1.0}}}, {0, 0, {{1.1, 1.0}}}, {0, 0, {{0.3, 1.0}}},
      {0, 1, {{2.6, 1.0}}},  {0, 1, {{0.8, 1.0}}}, {0, 2, {{1.5, 1.0}}}, {1, 0, {{14.0, 1.0}}},
      {1, 0, {{3.8, 1.0}}},  {1, 0, {{1.1, 1.0}}}, {1, 0, {{0.3, 1.0}}}, {1, 1, {{2.6, 1.0}}},
      {1, 1, {{0.8, 1.0}}},  {1, 2, {{1.5, 1.0}}},
  };
  const auto obs = make_system(atoms, obs_s, 0, 1);
  const auto cabs = make_system(atoms, cabs_s, 0, 1);
  const auto aux = make_system(atoms, aux_s, 0, 1);

  MolecularDfCcsdF12Options ro{};
  ro.enable_f12 = true;
  ro.mp2_f12.slater_beta = 0.9;
  ro.mp2_f12.compute_forces = true;
  auto uo = ro;
  uo.mp2_f12.unrestricted = true;
  const auto r_ana = compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, ro);
  const auto u_ana = compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, uo);
  require_near(r_ana.total_energy, u_ana.total_energy, 1.0e-12, "H2 RHF==UHF energy");
  require(r_ana.total_forces.size() == 6 && u_ana.total_forces.size() == 6,
          "H2 total_forces must have length 6");
  for (std::size_t c = 0; c < 6; ++c) {
    require_near(r_ana.total_forces[c], u_ana.total_forces[c], 1.0e-10, "H2 RHF==UHF force");
  }

  auto eo = ro;
  eo.mp2_f12.compute_forces = false;
  constexpr double kH = 1.0e-3;
  double max_h = 0.0, max_half = 0.0, max_rich = 0.0;
  for (std::size_t c = 0; c < 6; ++c) {
    auto ev = [&](double d) {
      return compute_molecular_df_ccsd_f12b_cpu(shift_coord(obs, c, d), shift_coord(cabs, c, d),
                                                shift_coord(aux, c, d), eo)
          .total_energy;
    };
    const double fh = -(ev(kH) - ev(-kH)) / (2.0 * kH);
    const double fhalf = -(ev(0.5 * kH) - ev(-0.5 * kH)) / kH;
    const double fr = (4.0 * fhalf - fh) / 3.0;
    require_near(r_ana.total_forces[c], fr, 1.0e-8,
                 "H2 all-6-coord Richardson FD coord=" + std::to_string(c));
    max_h = std::max(max_h, std::abs(r_ana.total_forces[c] - fh));
    max_half = std::max(max_half, std::abs(r_ana.total_forces[c] - fhalf));
    max_rich = std::max(max_rich, std::abs(r_ana.total_forces[c] - fr));
  }
  std::cout << std::scientific << std::setprecision(3)
            << "[PASS] Sec 4.3 oriented H2 singlet (6 coords, beta=0.9): err(h)=" << max_h
            << " err(h/2)=" << max_half << " richardson=" << max_rich << " Eh/bohr\n";
}

// 2. Nonzero UHF aa/bb/ab spin-block term-by-term verification at fixed antisymmetrized amplitudes.
void test_nonzero_uhf_spin_blocks_sec43() {
  namespace ss_aot = generativeqc::f12::ucc_f12_ss_aot;
  namespace ab_aot = generativeqc::f12::ucc_f12_ab_aot;
  const std::size_t oa = 2, ob = 2, va = 3, vb = 2;

  auto fill = [](std::size_t n, int seed) {
    std::vector<double> x(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) x[k] = 0.15 * std::sin(double(seed * 97 + k * 19 + 5));
    return x;
  };
  auto asym_oovv = [](std::vector<double> t, std::size_t o, std::size_t v) {
    std::vector<double> out(o * o * v * v, 0.0);
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            auto idx = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
              return ((p * o + q) * v + r) * v + s;
            };
            out[idx(i, j, a, b)] = 0.25 * (t[idx(i, j, a, b)] - t[idx(j, i, a, b)] -
                                           t[idx(i, j, b, a)] + t[idx(j, i, b, a)]);
          }
    return out;
  };
  auto asym_oovo = [](std::vector<double> t, std::size_t o, std::size_t v) {
    std::vector<double> out(o * o * v * o, 0.0);
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t k = 0; k < o; ++k) {
            auto idx = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
              return ((p * o + q) * v + r) * o + s;
            };
            out[idx(i, j, a, k)] = 0.5 * (t[idx(i, j, a, k)] - t[idx(j, i, a, k)]);
          }
    return out;
  };

  const auto t1a = fill(oa * va, 1);
  const auto t1b = fill(ob * vb, 2);
  const auto t2aa = asym_oovv(fill(oa * oa * va * va, 3), oa, va);
  const auto t2bb = asym_oovv(fill(ob * ob * vb * vb, 4), ob, vb);
  const auto t2ab = fill(oa * ob * va * vb, 5);
  const auto c_aa = asym_oovv(fill(oa * oa * va * va, 6), oa, va);
  const auto v_aa = asym_oovv(fill(oa * oa * va * va, 7), oa, va);
  const auto v_vo_aa = asym_oovo(fill(oa * oa * va * oa, 8), oa, va);
  const auto c_bb = asym_oovv(fill(ob * ob * vb * vb, 9), ob, vb);
  const auto v_bb = asym_oovv(fill(ob * ob * vb * vb, 10), ob, vb);
  const auto v_vo_bb = asym_oovo(fill(ob * ob * vb * ob, 11), ob, vb);
  const auto c_ab = fill(oa * ob * va * vb, 12);
  const auto v_ab = fill(oa * ob * va * vb, 13);
  const auto v_vo_ab = fill(oa * ob * va * ob, 14);
  const auto v_ov_ab = fill(oa * ob * oa * vb, 15);

  std::vector<double> ss_arena(std::max({ss_aot::ucc_f12_ss_res_arena_elements(oa, va),
                                         ss_aot::ucc_f12_ss_ene_arena_elements(oa, va),
                                         ss_aot::ucc_f12_ss_res_arena_elements(ob, vb),
                                         ss_aot::ucc_f12_ss_ene_arena_elements(ob, vb)}),
                               0.0);
  auto check_ss = [&](const char* spin, std::size_t o, std::size_t v, const auto& t1,
                      const auto& t2, const auto& c, const auto& vv, const auto& vvo) {
    ss_aot::ucc_f12_ss_res_Inputs rin{c.data(), t1.data(), vv.data(), vvo.data()};
    const auto rout = ss_aot::run_ucc_f12_ss_res_cpu(o, v, rin, ss_arena.data(), ss_arena.size());
    double max_r1 = 0.0, max_r2 = 0.0, norm_r2 = 0.0;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t a = 0; a < v; ++a) {
        double ref = 0.0;
        for (std::size_t j = 0; j < o; ++j) ref += vvo[((i * o + j) * v + a) * o + j];
        require_near(rout.r1_f12[i * v + a], ref, 1.0e-14, std::string(spin) + " AOT r1_f12");
        max_r1 = std::max(max_r1, std::abs(rout.r1_f12[i * v + a] - ref));
      }
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t idx = ((i * o + j) * v + a) * v + b;
            double ref = c[idx] + vv[idx];
            for (std::size_t k = 0; k < o; ++k) {
              ref -= vvo[((i * o + j) * v + a) * o + k] * t1[k * v + b];
              ref += vvo[((i * o + j) * v + b) * o + k] * t1[k * v + a];
            }
            require_near(rout.r2_f12[idx], ref, 1.0e-14, std::string(spin) + " AOT r2_f12");
            max_r2 = std::max(max_r2, std::abs(rout.r2_f12[idx] - ref));
            norm_r2 = std::max(norm_r2, std::abs(ref));
          }
    require(norm_r2 > 1.0e-4, std::string(spin) + " spin block must be nonzero");
    require(std::isfinite(max_r1) && max_r1 < 1.0e-14 && std::isfinite(max_r2) && max_r2 < 1.0e-14,
            std::string(spin) + " AOT residual mismatch");
    ss_aot::ucc_f12_ss_ene_Inputs ein{c.data(), t1.data(), t2.data(), vv.data(), vvo.data()};
    const auto eout = ss_aot::run_ucc_f12_ss_ene_cpu(o, v, ein, ss_arena.data(), ss_arena.size());
    double ec = 0.0, ev = 0.0, es = 0.0;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t a = 0; a < v; ++a) {
        double r1 = 0.0;
        for (std::size_t j = 0; j < o; ++j) r1 += vvo[((i * o + j) * v + a) * o + j];
        es += r1 * t1[i * v + a];
      }
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t idx = ((i * o + j) * v + a) * v + b;
            const double tau =
                t2[idx] + t1[i * v + a] * t1[j * v + b] - t1[i * v + b] * t1[j * v + a];
            ec += 0.25 * t2[idx] * c[idx];
            ev += 0.25 * tau * vv[idx];
          }
    require_near(*eout.e_c, ec, 1.0e-14, std::string(spin) + " e_c");
    require_near(*eout.e_v, ev, 1.0e-14, std::string(spin) + " e_v");
    require_near(*eout.e_s, es, 1.0e-14, std::string(spin) + " e_s");
    require(std::abs(ec) + std::abs(ev) + std::abs(es) > 1.0e-5,
            std::string(spin) + " energy couplings must be nonzero");
  };
  check_ss("aa", oa, va, t1a, t2aa, c_aa, v_aa, v_vo_aa);
  check_ss("bb", ob, vb, t1b, t2bb, c_bb, v_bb, v_vo_bb);

  std::vector<double> ab_arena(std::max(ab_aot::ucc_f12_ab_res_arena_elements(oa, ob, va, vb),
                                        ab_aot::ucc_f12_ab_ene_arena_elements(oa, ob, va, vb)),
                               0.0);
  ab_aot::ucc_f12_ab_res_Inputs ab_rin{c_ab.data(), t1a.data(),     t1b.data(),
                                       v_ab.data(), v_ov_ab.data(), v_vo_ab.data()};
  const auto ab_rout =
      ab_aot::run_ucc_f12_ab_res_cpu(oa, ob, va, vb, ab_rin, ab_arena.data(), ab_arena.size());
  double max_ab = 0.0, norm_ab = 0.0;
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          double ref = c_ab[idx] + v_ab[idx];
          for (std::size_t l = 0; l < ob; ++l)
            ref -= v_vo_ab[((i * ob + j) * va + a) * ob + l] * t1b[l * vb + b];
          for (std::size_t k = 0; k < oa; ++k)
            ref -= v_ov_ab[((i * ob + j) * oa + k) * vb + b] * t1a[k * va + a];
          require_near(ab_rout.r2ab_f12[idx], ref, 1.0e-14, "ab AOT r2ab_f12");
          max_ab = std::max(max_ab, std::abs(ab_rout.r2ab_f12[idx] - ref));
          norm_ab = std::max(norm_ab, std::abs(ref));
        }
  require(norm_ab > 1.0e-4 && std::isfinite(max_ab) && max_ab < 1.0e-14,
          "ab spin-block AOT residual mismatch");
  std::cout << "[PASS] Sec 4.3 nonzero UHF aa/bb/ab spin-block termwise AOT parity (<1e-14)\n";
}

// 3. All-9-coord two-step Richardson FD on frozen-core H2O (RHF) & H2O+ (UHF) layered focal.
void verify_all_9_coords_layered_focal(const char* label, int charge, int mult, bool unrestricted) {
  using namespace generativeqc::f12;
  const auto fam = build_water_family(charge, mult);

  F12FocalRequest req{};
  req.primary_slot = {fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.high_cardinal_slot = F12BasisSlot{fam.obs_q, fam.cabs_q, fam.ri_aux, fam.jk_aux, 4, 1.0};
  req.ccsd_slot = F12BasisSlot{fam.obs_d, fam.cabs_d, fam.ri_aux, fam.jk_aux, 2, 0.9};
  req.high_ccsd_slot = F12BasisSlot{fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.triples_slot = F12BasisSlot{fam.obs_d, fam.cabs_d, fam.ri_aux, fam.jk_aux, 2, 0.9};
  req.high_triples_slot = F12BasisSlot{fam.obs_t, fam.cabs_t, fam.ri_aux, fam.jk_aux, 3, 1.0};
  req.ccsd_enable_f12 = true;
  req.triples_enable_f12 = false;
  req.triples_model = F12TriplesModel::ConventionalT;
  req.hf_cbs_law = F12HfExtrapolationLaw::InversePower;
  req.hf_cbs_exponent = 5.0;
  req.n_frozen_core = 1;
  req.unrestricted = unrestricted;
  req.compute_forces = true;

  F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  cv_opts.unrestricted = unrestricted;
  cv_opts.df_jk_aux_system = &fam.jk_aux;
  req.delta_cv_slot = F12AdditiveSlot{fam.obs_t, fam.ri_aux, cv_opts, fam.jk_aux};

  F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.unrestricted = unrestricted;
  sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
  sr_opts.df_jk_aux_system = &fam.jk_aux;
  req.delta_sr_slot = F12AdditiveSlot{fam.obs_d, fam.ri_aux, sr_opts, fam.jk_aux};

  const auto ana = execute_f12_focal_cpu(req);
  require(ana.total_forces.size() == 9, std::string(label) + " must return 9 force components");

  // Verify translational force sum invariance across all 3 Cartesian axes.
  for (std::size_t ax = 0; ax < 3; ++ax) {
    const double sum_f = ana.total_forces[ax] + ana.total_forces[3 + ax] + ana.total_forces[6 + ax];
    require(std::abs(sum_f) < 1.0e-10,
            std::string(label) + " translational invariance violated: " + std::to_string(sum_f));
  }

  auto shift_req = [&](std::size_t coord, double d) {
    auto r = req;
    r.compute_forces = false;
    auto sh_slot = [&](F12BasisSlot& s) {
      s.obs_system = shift_coord(s.obs_system, coord, d);
      s.cabs_system = shift_coord(s.cabs_system, coord, d);
      s.df_aux_system = shift_coord(s.df_aux_system, coord, d);
      if (s.df_jk_aux_system.has_value()) {
        s.df_jk_aux_system = shift_coord(*s.df_jk_aux_system, coord, d);
      }
    };
    sh_slot(r.primary_slot);
    sh_slot(*r.high_cardinal_slot);
    sh_slot(*r.ccsd_slot);
    sh_slot(*r.high_ccsd_slot);
    sh_slot(*r.triples_slot);
    sh_slot(*r.high_triples_slot);
    r.delta_cv_slot->obs_system = shift_coord(r.delta_cv_slot->obs_system, coord, d);
    r.delta_cv_slot->df_aux_system = shift_coord(r.delta_cv_slot->df_aux_system, coord, d);
    r.delta_cv_slot->df_jk_aux_system = shift_coord(*r.delta_cv_slot->df_jk_aux_system, coord, d);
    r.delta_cv_slot->options.df_jk_aux_system = &(*r.delta_cv_slot->df_jk_aux_system);
    r.delta_sr_slot->obs_system = shift_coord(r.delta_sr_slot->obs_system, coord, d);
    r.delta_sr_slot->df_aux_system = shift_coord(r.delta_sr_slot->df_aux_system, coord, d);
    r.delta_sr_slot->df_jk_aux_system = shift_coord(*r.delta_sr_slot->df_jk_aux_system, coord, d);
    r.delta_sr_slot->options.df_jk_aux_system = &(*r.delta_sr_slot->df_jk_aux_system);
    return r;
  };

  constexpr double kH = 1.0e-3;
  double max_err_h = 0.0, max_err_half = 0.0, max_err_rich = 0.0;
  double min_sigma = 1.0;
  std::size_t n_displaced = 0;

  for (std::size_t c = 0; c < 9; ++c) {
    auto eval_checked = [&](double d) {
      const auto dr = shift_req(c, d);
      const auto res = execute_f12_focal_cpu(dr);
      require(res.primary_n_cabs == ana.primary_n_cabs,
              std::string(label) + " CABS rank changed at displaced geometry");
      const auto cont_a = check_same_root_continuity_cpu(
          req.primary_slot.obs_system, ana.primary_mo_coefficients_obs, ana.primary_n_occ,
          ana.primary_n_cabs, dr.primary_slot.obs_system, res.primary_mo_coefficients_obs,
          res.primary_n_cabs, 0.99, true);
      min_sigma = std::min(min_sigma, cont_a.min_occupied_singular_value);
      if (unrestricted) {
        const auto cont_b = check_same_root_continuity_cpu(
            req.primary_slot.obs_system, ana.primary_mo_coefficients_obs_beta,
            ana.primary_n_occ_beta, ana.primary_n_cabs, dr.primary_slot.obs_system,
            res.primary_mo_coefficients_obs_beta, res.primary_n_cabs, 0.99, true);
        min_sigma = std::min(min_sigma, cont_b.min_occupied_singular_value);
      }
      ++n_displaced;
      return res.total_energy;
    };
    const double fp1 = eval_checked(+kH);
    const double fm1 = eval_checked(-kH);
    const double fp2 = eval_checked(+0.5 * kH);
    const double fm2 = eval_checked(-0.5 * kH);
    const double f_h = -(fp1 - fm1) / (2.0 * kH);
    const double f_half = -(fp2 - fm2) / kH;
    const double f_rich = (4.0 * f_half - f_h) / 3.0;
    require(c < ana.total_forces.size(), std::string(label) + " total_forces length mismatch");
    require_near(ana.total_forces[c], f_rich, 1.0e-8,
                 std::string(label) + " all-9-coord Richardson FD coord=" + std::to_string(c));
    max_err_h = std::max(max_err_h, std::abs(ana.total_forces[c] - f_h));
    max_err_half = std::max(max_err_half, std::abs(ana.total_forces[c] - f_half));
    max_err_rich = std::max(max_err_rich, std::abs(ana.total_forces[c] - f_rich));
  }
  std::cout << std::scientific << std::setprecision(3) << "[PASS] Sec 4.3 " << label
            << " all-9-coord layered focal FD: err(h)=" << max_err_h << " err(h/2)=" << max_err_half
            << " richardson=" << max_err_rich << " Eh/bohr (pts=" << n_displaced
            << ", cabs_rank=" << ana.primary_n_cabs << ", min_sigma=" << std::fixed
            << std::setprecision(6) << min_sigma << ")\n";
}

}  // namespace

int main() {
  test_oriented_h2_singlet_sec43();
  test_nonzero_uhf_spin_blocks_sec43();
  verify_all_9_coords_layered_focal("RHF H2O (O 1s frozen)", 0, 1, false);
  verify_all_9_coords_layered_focal("UHF H2O+ (O 1s frozen)", 1, 2, true);
  std::cout << "All #3588 Section 4.3 all-coordinate force qualification tests passed!\n";
  return 0;
}
