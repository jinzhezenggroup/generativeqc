#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"

namespace {

using namespace generativeqc;
using namespace generativeqc::local_cc;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_sparse_crossings failure: " + msg);
  }
}

void add_shell(core::System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  core::Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(core::Primitive{e, c});
  }
  sys.shells.push_back(std::move(sh));
}

core::System build_bundled_obs(const std::vector<core::Atom>& atoms,
                               const std::string& basis_name) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp =
      molecule::expand_bundled_basis(basis_name, c_atoms, GENERATIVEQC_BASIS_SPHERICAL);
  core::System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    core::Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(core::Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  std::string detail;
  require(molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "bundled obs validate failed: " + detail);
  return sys;
}

void add_o_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{40.0, 1.0}});
  add_shell(sys, atom, 0, {{10.0, 1.0}});
  add_shell(sys, atom, 0, {{2.5, 1.0}});
  add_shell(sys, atom, 0, {{0.6, 1.0}});
  add_shell(sys, atom, 1, {{8.0, 1.0}});
  add_shell(sys, atom, 1, {{2.0, 1.0}});
  add_shell(sys, atom, 1, {{0.5, 1.0}});
  add_shell(sys, atom, 2, {{3.5, 1.0}});
  add_shell(sys, atom, 2, {{0.9, 1.0}});
}

void add_h_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

void add_li_aux(core::System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{30.0, 1.0}});
  add_shell(sys, atom, 0, {{8.0, 1.0}});
  add_shell(sys, atom, 0, {{2.2, 1.0}});
  add_shell(sys, atom, 0, {{0.65, 1.0}});
  add_shell(sys, atom, 0, {{0.18, 1.0}});
  add_shell(sys, atom, 1, {{4.5, 1.0}});
  add_shell(sys, atom, 1, {{1.3, 1.0}});
  add_shell(sys, atom, 1, {{0.35, 1.0}});
  add_shell(sys, atom, 2, {{1.4, 1.0}});
  add_shell(sys, atom, 2, {{0.42, 1.0}});
}

std::pair<core::System, core::System> make_system(const std::vector<core::Atom>& atoms,
                                                  const std::string& obs_name = "6-31g") {
  core::System obs = build_bundled_obs(atoms, obs_name);
  core::System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_aux(aux, a);
    } else if (atoms[a].atomic_number == 3) {
      add_li_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_aux(aux, a);
    } else {
      throw std::invalid_argument("Unsupported atomic number in crossing test");
    }
  }
  std::string detail;
  require(molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "aux validate failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

std::vector<core::Atom> make_lih_atoms(double r_bohr) {
  return {
      core::Atom{3, {0.0, 0.0, 0.0}},
      core::Atom{1, {0.0, 0.0, r_bohr}},
  };
}

/** Asymmetric H2O geometry parameterized by stretching one O-H bond length r_oh (bohr). */
std::vector<core::Atom> make_stretched_h2o_atoms(double r_oh) {
  return {
      core::Atom{8, {0.0, 0.0, 0.0}},
      core::Atom{1, {0.0, 0.0, r_oh}},
      core::Atom{1, {0.0, 1.50, -0.75}},
  };
}

struct OneSidedLimit {
  double val{0.0};
  double unc{0.0};
};

/** Quadratic & cubic Richardson one-sided extrapolation from stencil offsets {1, 2, 4, 8} * d. */
OneSidedLimit extrapolate_one_sided(const std::array<double, 4>& f) {
  const double quad = (8.0 * f[0] - 6.0 * f[1] + f[2]) / 3.0;
  const double quad_outer = (8.0 * f[1] - 6.0 * f[2] + f[3]) / 3.0;
  const double cubic = (64.0 * f[0] - 56.0 * f[1] + 14.0 * f[2] - f[3]) / 21.0;
  const double unc = std::max(std::abs(cubic - quad), 0.25 * std::abs(quad_outer - quad));
  return {quad, unc};
}

struct JumpEval {
  double left{0.0};
  double right{0.0};
  double jump{0.0};
  double unc{0.0};
  double bound{0.0};
};

JumpEval eval_jump(const std::array<double, 4>& left_vals,
                   const std::array<double, 4>& right_vals) {
  const auto l = extrapolate_one_sided(left_vals);
  const auto r = extrapolate_one_sided(right_vals);
  const double jump = r.val - l.val;
  const double unc = l.unc + r.unc;
  return {l.val, r.val, jump, unc, std::abs(jump) + unc};
}

/** Independent side central-FD force check (-dE/dr) strictly via E-only evaluations. */
template <typename EvalFn>
double central_fd_force(EvalFn&& eval_e, double r, double h) {
  const double ep = eval_e(r + h);
  const double em = eval_e(r - h);
  return -(ep - em) / (2.0 * h);
}

/** 4th-order Richardson directional FD (-dE/dr) strictly via E-only evaluations. */
template <typename EvalFn>
double richardson_fd_force(EvalFn&& eval_e, double r, double h) {
  const double ep1 = eval_e(r + h);
  const double em1 = eval_e(r - h);
  const double ep2 = eval_e(r + 2.0 * h);
  const double em2 = eval_e(r - 2.0 * h);
  return -(8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * h);
}

/** Find valence pair (max d_pao / largest |mp2_pair_energy_pao|) on LiH (2 occupied orbitals). */
const SparsePairDiagnostic& find_valence_diag_pair(const SparseDlpnoResult& res) {
  require(!res.pair_diagnostics.empty(), "pair_diagnostics must be populated");
  const SparsePairDiagnostic* best = nullptr;
  for (const auto& pd : res.pair_diagnostics) {
    if (pd.i == pd.j && (best == nullptr ||
                         std::abs(pd.mp2_pair_energy_pao) > std::abs(best->mp2_pair_energy_pao))) {
      best = &pd;
    }
  }
  require(best != nullptr, "Failed to locate valence diagonal pair");
  return *best;
}

SparseDlpnoOptions make_lih_base_options() {
  SparseDlpnoOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.pno_lo = 1.0e-5;
  opts.pno_hi = 1.0e-4;
  opts.kappa = 1.0;
  opts.localize_occupied = true;
  opts.enable_pao_domain = true;
  opts.pao_lo = 0.92;
  opts.pao_hi = 1.15;
  opts.enable_local_fitting = true;
  opts.fit_lo = 0.05;
  opts.fit_hi = 0.16;
  opts.enable_pair_screening = true;
  opts.pair_lo = 1.0e-4;
  opts.pair_hi = 0.2;
  opts.enable_pair_energy_screening = false;
  opts.include_ccsd = true;
  opts.filter_singles = true;
  opts.triples_model = SmoothTriplesModel::None;
  opts.scf_energy_tolerance = 1.0e-13;
  opts.scf_density_tolerance = 1.0e-12;
  opts.localization_tolerance = 1.0e-13;
  opts.lmp2_tolerance = 1.0e-12;
  opts.lmp2_adjoint_tolerance = 1.0e-12;
  opts.ccsd_amplitude_tolerance = 1.0e-11;
  opts.ccsd_energy_tolerance = 1.0e-12;
  opts.ccsd_lambda_tolerance = 1.0e-11;
  opts.export_pair_diagnostics = true;
  return opts;
}

// =================================================================================================
// Test 1: #3621 §1a — LiH/6-31G PAO rank-crossing counterexample (PAO=[0.92, 1.15], R* ~ 6.2551)
// =================================================================================================
void test_lih_pao_rank_crossing() {
  std::cout << "[Test 1] #3621 §1a LiH/6-31G PAO rank-crossing counterexample (PAO=[0.92, 1.15])..."
            << std::endl;
  auto opts = make_lih_base_options();

  auto eval_e = [&](double r) {
    auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
    auto o = opts;
    o.compute_forces = false;
    return compute_sparse_dlpno_cpu(obs, aux, o);
  };
  auto eval_ef = [&](double r) {
    auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
    auto o = opts;
    o.compute_forces = true;
    return compute_sparse_dlpno_cpu(obs, aux, o);
  };

  // Bisect exact R* where valence PAO rank drops from 9 to 2 across pao_ortho_threshold = 1e-10.
  double lo = 6.20, hi = 6.32;
  const std::size_t d_lo = find_valence_diag_pair(eval_e(lo)).d_pao;
  const std::size_t d_hi = find_valence_diag_pair(eval_e(hi)).d_pao;
  require(d_lo == 9 && d_hi == 2, "Expected valence PAO rank 9 -> 2 across [6.20, 6.32], got " +
                                      std::to_string(d_lo) + " -> " + std::to_string(d_hi));
  for (int it = 0; it < 42; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (find_valence_diag_pair(eval_e(mid)).d_pao == d_lo) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const double r_star = 0.5 * (lo + hi);
  const auto res_l1 = eval_e(r_star - 1.0e-7);
  const auto res_r1 = eval_e(r_star + 1.0e-7);
  const auto& pd_l1 = find_valence_diag_pair(res_l1);
  const auto& pd_r1 = find_valence_diag_pair(res_r1);
  require(pd_l1.d_pao == 9 && pd_r1.d_pao == 2,
          "Expected strict PAO rank 9 -> 2 across R* +- 1e-7");

  // 8-point stencil +- {1, 2, 4, 8} * 1e-5 bohr:
  const double d_step = 1.0e-5;
  const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
  std::array<double, 4> e_mp2_l{}, e_mp2_r{}, e_cc_l{}, e_cc_r{}, e_tot_l{}, e_tot_r{};
  std::array<double, 4> f_mp2_l{}, f_mp2_r{}, f_cc_l{}, f_cc_r{}, f_tot_l{}, f_tot_r{};
  for (std::size_t idx = 0; idx < 4; ++idx) {
    const double off = mults[idx] * d_step;
    const auto rl = eval_ef(r_star - off);
    const auto rr = eval_ef(r_star + off);
    require(find_valence_diag_pair(rl).d_pao == 9, "Left stencil must stay at rank 9");
    require(find_valence_diag_pair(rr).d_pao == 2, "Right stencil must stay at rank 2");
    e_mp2_l[idx] = rl.mp2_corr_energy;
    e_mp2_r[idx] = rr.mp2_corr_energy;
    e_cc_l[idx] = rl.ccsd_corr_energy - rl.mp2_corr_energy;
    e_cc_r[idx] = rr.ccsd_corr_energy - rr.mp2_corr_energy;
    e_tot_l[idx] = rl.total_energy;
    e_tot_r[idx] = rr.total_energy;
    f_mp2_l[idx] = rl.mp2_forces[5];
    f_mp2_r[idx] = rr.mp2_forces[5];
    f_cc_l[idx] = rl.cc_increment_forces[5];
    f_cc_r[idx] = rr.cc_increment_forces[5];
    f_tot_l[idx] = rl.total_forces[5];
    f_tot_r[idx] = rr.total_forces[5];
  }

  const auto je_mp2 = eval_jump(e_mp2_l, e_mp2_r);
  const auto je_cc = eval_jump(e_cc_l, e_cc_r);
  const auto je_tot = eval_jump(e_tot_l, e_tot_r);
  const auto jf_mp2 = eval_jump(f_mp2_l, f_mp2_r);
  const auto jf_cc = eval_jump(f_cc_l, f_cc_r);
  const auto jf_tot = eval_jump(f_tot_l, f_tot_r);

  // Independent side directional FD at R* - 4e-5 and R* + 4e-5 (step h = 1e-5, strictly E-only):
  const double fd_l_tot = central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                           r_star - 4.0 * d_step, d_step);
  const double fd_r_tot = central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                           r_star + 4.0 * d_step, d_step);
  const double fd_err_l = std::abs(f_tot_l[2] - fd_l_tot);
  const double fd_err_r = std::abs(f_tot_r[2] - fd_r_tot);

  std::cout << std::fixed << std::setprecision(10) << "  R*=" << r_star << " bohr (PAO rank "
            << pd_l1.d_pao << " -> " << pd_r1.d_pao
            << ", min_kept_lam_L=" << pd_l1.pao_gram_eigenvalues[0]
            << ", max_drop_lam_R=" << pd_r1.pao_gram_eigenvalues[6] << ")\n"
            << std::scientific << std::setprecision(3) << "  |dE|+unc: MP2=" << je_mp2.bound
            << ", CC_inc=" << je_cc.bound << ", TOT=" << je_tot.bound << " Eh\n"
            << "  |dF|+unc: MP2=" << jf_mp2.bound << ", CC_inc=" << jf_cc.bound
            << ", TOT=" << jf_tot.bound << " Eh/bohr | side FD=(" << fd_err_l << ", " << fd_err_r
            << ")\n";

  require(je_mp2.bound < 1.0e-8 && je_cc.bound < 1.0e-8 && je_tot.bound < 1.0e-8,
          "LiH PAO rank-crossing energy jump exceeded 1e-8 Eh");
  require(jf_mp2.bound < 1.0e-6 && jf_cc.bound < 1.0e-6 && jf_tot.bound < 1.0e-6,
          "LiH PAO rank-crossing force jump exceeded 1e-6 Eh/bohr");
  require(fd_err_l < 1.0e-6 && fd_err_r < 1.0e-6,
          "LiH PAO rank-crossing side FD exceeded 1e-6 Eh/bohr");

  // Also verify exact analytic force FD strictly INSIDE the partial PAO spectral attenuation
  // window (where 0 < s_k < 1 and ds_k/dlambda > 0)!
  {
    auto o_part = opts;
    o_part.pao_spec_lo = 1.0e-4;
    o_part.pao_spec_hi = 0.25;
    auto eval_p_e = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
      auto o = o_part;
      o.compute_forces = false;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    double r_mid = -1.0;
    for (int k = 0; k <= 40; ++k) {
      const double r = 4.5 + (6.20 - 4.5) * static_cast<double>(k) / 40.0;
      const auto res_scan = eval_p_e(r);
      const auto& pd_scan = find_valence_diag_pair(res_scan);
      for (double s : pd_scan.pao_spec_weights) {
        if (s > 0.05 && s < 0.95) {
          r_mid = r;
          break;
        }
      }
      if (r_mid > 0.0) break;
    }
    require(r_mid > 0.0, "Failed to locate interior partial PAO spectral weight 0.05 < s_k < 0.95");
    auto [obs, aux] = make_system(make_lih_atoms(r_mid), "6-31g");
    auto o_ef = o_part;
    o_ef.compute_forces = true;
    const auto res = compute_sparse_dlpno_cpu(obs, aux, o_ef);
    const double h = 2.0e-4;
    const double fd_mp2 =
        richardson_fd_force([&](double r) { return eval_p_e(r).mp2_corr_energy; }, r_mid, h);
    const double fd_tot =
        richardson_fd_force([&](double r) { return eval_p_e(r).total_energy; }, r_mid, h);
    const double err_mp2 = std::abs(res.mp2_forces[5] - fd_mp2);
    const double err_tot = std::abs(res.total_forces[5] - fd_tot);
    std::cout << std::fixed << std::setprecision(4)
              << "  Interior partial PAO-spectral FD (r=" << r_mid << "): " << std::scientific
              << std::setprecision(3) << "MP2_err=" << err_mp2 << ", TOT_err=" << err_tot
              << " Eh/bohr\n";
    require(err_mp2 < 1.0e-8 && err_tot < 1.0e-8,
            "Interior partial PAO spectral attenuation FD exceeded 1e-8 Eh/bohr");
  }
}

// =================================================================================================
// Test 2: #3621 §1 — Sparse independent-fit crossing & sparse PNO crossing (strict rank changes)
// =================================================================================================
void test_sparse_fit_and_pno_rank_crossings() {
  std::cout << "[Test 2] #3621 §1 Sparse independent-fit & independent-PNO crossings..."
            << std::endl;

  // 2a. Independent local-fitting crossing (PAO & pair screening off; aux count drops 38 -> 14):
  {
    auto opts = make_lih_base_options();
    opts.enable_pao_domain = false;
    opts.enable_pair_screening = false;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.92;
    opts.fit_hi = 1.15;
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.pno_lo = 1.0e-12;
    opts.pno_hi = 1.0e-11;

    auto eval_e = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
      auto o = opts;
      o.compute_forces = false;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    auto eval_ef = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
      auto o = opts;
      o.compute_forces = true;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };

    // Find bracket where total active auxiliary count strictly changes across fit_lo.
    auto sum_mfit = [](const SparseDlpnoResult& res) {
      std::size_t s = 0;
      for (const auto& pd : res.pair_diagnostics) s += pd.m_fit;
      return s;
    };
    double lo = 2.5, hi = 7.0;
    std::size_t m_lo = sum_mfit(eval_e(lo));
    std::size_t m_hi = m_lo;
    double prev_r = lo;
    std::size_t prev_m = m_lo;
    bool found_fit = false;
    for (int k = 1; k <= 30; ++k) {
      const double cur_r = lo + (hi - lo) * static_cast<double>(k) / 30.0;
      const std::size_t cur_m = sum_mfit(eval_e(cur_r));
      if (cur_m != prev_m) {
        lo = prev_r;
        hi = cur_r;
        m_lo = prev_m;
        m_hi = cur_m;
        found_fit = true;
        break;
      }
      prev_r = cur_r;
      prev_m = cur_m;
    }
    require(found_fit, "Expected strict active auxiliary count change across [2.5, 7.0]");
    for (int it = 0; it < 42; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (sum_mfit(eval_e(mid)) == m_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double r_star = 0.5 * (lo + hi);
    const double d_step = 2.0e-5;
    const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
    std::array<double, 4> e_mp2_l{}, e_mp2_r{}, e_cc_l{}, e_cc_r{}, e_tot_l{}, e_tot_r{};
    std::array<double, 4> f_mp2_l{}, f_mp2_r{}, f_cc_l{}, f_cc_r{}, f_tot_l{}, f_tot_r{};
    for (std::size_t idx = 0; idx < 4; ++idx) {
      const double off = mults[idx] * d_step;
      const auto rl = eval_ef(r_star - off);
      const auto rr = eval_ef(r_star + off);
      require(sum_mfit(rl) == m_lo && sum_mfit(rr) == m_hi,
              "Fit crossing stencil must sit strictly on opposite sides of aux count drop");
      e_mp2_l[idx] = rl.mp2_corr_energy;
      e_mp2_r[idx] = rr.mp2_corr_energy;
      e_cc_l[idx] = rl.ccsd_corr_energy - rl.mp2_corr_energy;
      e_cc_r[idx] = rr.ccsd_corr_energy - rr.mp2_corr_energy;
      e_tot_l[idx] = rl.total_energy;
      e_tot_r[idx] = rr.total_energy;
      f_mp2_l[idx] = rl.mp2_forces[5];
      f_mp2_r[idx] = rr.mp2_forces[5];
      f_cc_l[idx] = rl.cc_increment_forces[5];
      f_cc_r[idx] = rr.cc_increment_forces[5];
      f_tot_l[idx] = rl.total_forces[5];
      f_tot_r[idx] = rr.total_forces[5];
    }
    const auto je_mp2 = eval_jump(e_mp2_l, e_mp2_r);
    const auto je_cc = eval_jump(e_cc_l, e_cc_r);
    const auto je_tot = eval_jump(e_tot_l, e_tot_r);
    const auto jf_mp2 = eval_jump(f_mp2_l, f_mp2_r);
    const auto jf_cc = eval_jump(f_cc_l, f_cc_r);
    const auto jf_tot = eval_jump(f_tot_l, f_tot_r);
    const double fd_l =
        std::abs(f_tot_l[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                               r_star - 4.0 * d_step, d_step));
    const double fd_r =
        std::abs(f_tot_r[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                               r_star + 4.0 * d_step, d_step));
    std::cout << std::fixed << std::setprecision(8) << "  [2a Fit crossing] R*=" << r_star
              << " bohr (sum m_fit " << m_lo << " -> " << m_hi << ") | " << std::scientific
              << std::setprecision(3) << "|dE|+unc(TOT)=" << je_tot.bound
              << ", |dF|+unc(MP2=" << jf_mp2.bound << ", CC=" << jf_cc.bound
              << ", TOT=" << jf_tot.bound << "), side_FD=(" << fd_l << ", " << fd_r << ")\n";
    require(je_mp2.bound < 1.0e-8 && je_cc.bound < 1.0e-8 && je_tot.bound < 1.0e-8,
            "Sparse fit crossing energy jump exceeded 1e-8 Eh");
    require(jf_mp2.bound < 1.0e-6 && jf_cc.bound < 1.0e-6 && jf_tot.bound < 1.0e-6,
            "Sparse fit crossing force jump exceeded 1e-6 Eh/bohr");
    require(fd_l < 1.0e-6 && fd_r < 1.0e-6, "Sparse fit crossing side FD exceeded 1e-6 Eh/bohr");
  }

  // 2b. Independent CC-PNO crossing (spatial domains off; retained PNO rank strictly drops):
  {
    auto opts = make_lih_base_options();
    opts.enable_pao_domain = false;
    opts.enable_local_fitting = false;
    opts.enable_pair_screening = false;
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.pno_lo = 1.0e-5;
    opts.pno_hi = 1.0e-4;

    auto eval_e = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
      auto o = opts;
      o.compute_forces = false;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    auto eval_ef = [&](double r) {
      auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
      auto o = opts;
      o.compute_forces = true;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };

    auto sum_rpno = [](const SparseDlpnoResult& res) {
      std::size_t s = 0;
      for (const auto& pd : res.pair_diagnostics) s += pd.r_pno;
      return s;
    };
    double lo = 2.5, hi = 6.5;
    std::size_t r_lo = sum_rpno(eval_e(lo));
    std::size_t r_hi = sum_rpno(eval_e(hi));
    // Scan coarse grid to pick a single clean rank-change bracket.
    double prev_r = lo;
    std::size_t prev_rank = r_lo;
    bool found = false;
    for (int k = 1; k <= 40; ++k) {
      const double cur_r = lo + (hi - lo) * static_cast<double>(k) / 40.0;
      const std::size_t cur_rank = sum_rpno(eval_e(cur_r));
      if (cur_rank != prev_rank) {
        lo = prev_r;
        hi = cur_r;
        r_lo = prev_rank;
        r_hi = cur_rank;
        found = true;
        break;
      }
      prev_r = cur_r;
      prev_rank = cur_rank;
    }
    require(found, "Failed to bracket strict PNO rank crossing on LiH");
    for (int it = 0; it < 42; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (sum_rpno(eval_e(mid)) == r_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double r_star = 0.5 * (lo + hi);
    const double d_step = 2.0e-5;
    const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
    std::array<double, 4> e_cc_l{}, e_cc_r{}, e_tot_l{}, e_tot_r{};
    std::array<double, 4> f_cc_l{}, f_cc_r{}, f_tot_l{}, f_tot_r{};
    for (std::size_t idx = 0; idx < 4; ++idx) {
      const double off = mults[idx] * d_step;
      const auto rl = eval_ef(r_star - off);
      const auto rr = eval_ef(r_star + off);
      require(sum_rpno(rl) == r_lo && sum_rpno(rr) == r_hi,
              "PNO crossing stencil must straddle rank drop");
      e_cc_l[idx] = rl.ccsd_corr_energy - rl.mp2_corr_energy;
      e_cc_r[idx] = rr.ccsd_corr_energy - rr.mp2_corr_energy;
      e_tot_l[idx] = rl.total_energy;
      e_tot_r[idx] = rr.total_energy;
      f_cc_l[idx] = rl.cc_increment_forces[5];
      f_cc_r[idx] = rr.cc_increment_forces[5];
      f_tot_l[idx] = rl.total_forces[5];
      f_tot_r[idx] = rr.total_forces[5];
    }
    const auto je_cc = eval_jump(e_cc_l, e_cc_r);
    const auto je_tot = eval_jump(e_tot_l, e_tot_r);
    const auto jf_cc = eval_jump(f_cc_l, f_cc_r);
    const auto jf_tot = eval_jump(f_tot_l, f_tot_r);
    const double fd_l =
        std::abs(f_tot_l[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                               r_star - 4.0 * d_step, d_step));
    const double fd_r =
        std::abs(f_tot_r[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                               r_star + 4.0 * d_step, d_step));
    std::cout << std::fixed << std::setprecision(8) << "  [2b PNO crossing] R*=" << r_star
              << " bohr (sum r_pno " << r_lo << " -> " << r_hi << ") | " << std::scientific
              << std::setprecision(3) << "|dE|+unc(CC=" << je_cc.bound << ", TOT=" << je_tot.bound
              << "), |dF|+unc(CC=" << jf_cc.bound << ", TOT=" << jf_tot.bound << "), side_FD=("
              << fd_l << ", " << fd_r << ")\n";
    require(je_cc.bound < 1.0e-8 && je_tot.bound < 1.0e-8,
            "Sparse PNO crossing energy jump exceeded 1e-8 Eh");
    require(jf_cc.bound < 1.0e-6 && jf_tot.bound < 1.0e-6,
            "Sparse PNO crossing force jump exceeded 1e-6 Eh/bohr");
    require(fd_l < 1.0e-6 && fd_r < 1.0e-6, "Sparse PNO crossing side FD exceeded 1e-6 Eh/bohr");
  }
}

// =================================================================================================
// Test 3: #3621 §1b — Same-pair joint dual-domain (spatial + MP2-PNO + CC-PNO) crossing,
//         reverse-sweep revisit, 4 hard/smooth controls, single-window sensitivity & fixed-seed
//         spectrum invariant, and standalone MP2 vs CC-disabled E/F parity.
// =================================================================================================
void test_joint_dual_domain_and_controls() {
  std::cout << "[Test 3] #3621 §1b Same-pair joint dual-domain (spatial+MP2-PNO+CC-PNO), 4 "
               "controls, revisit & single-window invariance..."
            << std::endl;

  // Frozen windows chosen on LiH/6-31G so the tracked valence pair simultaneously exhibits partial
  // spatial (PAO + fit), partial MP2-PNO, and partial CC-PNO weights around R ~ 4.4–5.6 bohr,
  // while crossing both spatial and spectral cuts as R sweeps from 3.4 to 6.5 bohr!
  auto make_joint_opts = [](bool hard_spatial, bool hard_spectral) {
    auto o = make_lih_base_options();
    o.enable_pao_domain = true;
    o.pao_lo = 0.92;
    o.pao_hi = 0.99;
    o.pao_spec_lo = 1.0e-4;
    o.pao_spec_hi = 0.25;
    o.enable_local_fitting = true;
    o.fit_lo = 0.92;
    o.fit_hi = 0.99;
    o.enable_pair_screening = true;
    o.pair_lo = 1.0e-4;
    o.pair_hi = 0.2;
    o.enable_mp2_pno = true;
    o.mp2_pno_lo = 5.0e-5;
    o.mp2_pno_hi = 5.0e-4;
    o.pno_lo = 1.0e-5;
    o.pno_hi = 6.0e-4;
    o.hard_spatial_domain = hard_spatial;
    o.hard_mp2_pno = hard_spectral;
    o.mode = hard_spectral ? SmoothPnoMode::HardPnoMp2Recovery : SmoothPnoMode::SmoothQuintic;
    return o;
  };

  // Fail-closed analytic force check for hard controls:
  for (auto [hs, hsp, label] :
       std::array<std::tuple<bool, bool, const char*>, 3>{{{true, false, "hard_spatial"},
                                                           {false, true, "hard_spectral"},
                                                           {true, true, "dual_hard"}}}) {
    auto o = make_joint_opts(hs, hsp);
    o.compute_forces = true;
    auto [obs, aux] = make_system(make_lih_atoms(4.5), "6-31g");
    bool threw = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux, o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw,
            std::string("Expected fail-closed invalid_argument for compute_forces with ") + label);
  }
  // Independent hard_mp2_pno force guard (SmoothQuintic mode, smooth spatial domain):
  {
    auto o = make_joint_opts(false, false);
    o.hard_mp2_pno = true;
    o.compute_forces = true;
    auto [obs, aux] = make_system(make_lih_atoms(4.5), "6-31g");
    bool threw = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux, o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw,
            "Expected fail-closed invalid_argument for compute_forces with hard_mp2_pno=true "
            "under SmoothQuintic mode");
  }

  const auto opts_ds = make_joint_opts(false, false);
  const auto opts_dh = make_joint_opts(true, true);
  const auto opts_hs_ss = make_joint_opts(true, false);
  const auto opts_ss_hs = make_joint_opts(false, true);

  auto eval_mode = [](const SparseDlpnoOptions& opts, double r, bool forces) {
    auto [obs, aux] = make_system(make_lih_atoms(r), "6-31g");
    auto o = opts;
    o.compute_forces = forces;
    return compute_sparse_dlpno_cpu(obs, aux, o);
  };

  // 3a. Forward sweep -> find simultaneous partial overlap geometry (0 < w_pao/s_pao < 1,
  //     0 < w_mp2 < 1, 0 < w_pno < 1 on the SAME tracked valence pair) -> exit -> reverse revisit!
  double r_overlap = -1.0;
  std::vector<double> sweep_r = {3.4, 4.0, 4.6, 5.2, 5.6, 5.9, 6.08, 6.14, 6.19, 6.22, 6.40};
  std::vector<double> fwd_e(sweep_r.size(), 0.0), fwd_f(sweep_r.size(), 0.0);
  for (std::size_t idx = 0; idx < sweep_r.size(); ++idx) {
    const double r = sweep_r[idx];
    const auto res = eval_mode(opts_ds, r, true);
    fwd_e[idx] = res.total_energy;
    fwd_f[idx] = res.total_forces[5];
    const auto& pd = find_valence_diag_pair(res);
    bool part_pao = false, part_mp2 = false, part_cc = false;
    for (double s : pd.pao_spec_weights) {
      if (s > 1.0e-3 && s < 1.0 - 1.0e-3) part_pao = true;
    }
    for (double w : pd.mp2_w_pno) {
      if (w > 1.0e-3 && w < 1.0 - 1.0e-3) part_mp2 = true;
    }
    for (double w : pd.w_pno) {
      if (w > 1.0e-3 && w < 1.0 - 1.0e-3) part_cc = true;
    }
    if (r_overlap < 0.0 && part_pao && part_mp2 && part_cc) {
      r_overlap = r;
    }
  }
  require(r_overlap > 0.0,
          "Failed to locate simultaneous partial PAO + MP2-PNO + CC-PNO overlap on tracked pair");

  // Reverse sweep revisit on same geometry confirms zero hysteresis (< 1e-12 Eh / Eh/bohr):
  double max_rev_de = 0.0, max_rev_df = 0.0;
  for (std::size_t rev = sweep_r.size(); rev-- > 0;) {
    const auto res = eval_mode(opts_ds, sweep_r[rev], true);
    max_rev_de = std::max(max_rev_de, std::abs(res.total_energy - fwd_e[rev]));
    max_rev_df = std::max(max_rev_df, std::abs(res.total_forces[5] - fwd_f[rev]));
  }
  require(max_rev_de < 1.0e-12 && max_rev_df < 1.0e-11, "Reverse sweep revisit showed hysteresis");

  // Directional FD right at the simultaneous triple-partial-overlap geometry r_overlap:
  {
    const auto res_ov = eval_mode(opts_ds, r_overlap, true);
    const double h = 2.0e-4;
    const double fd_mp2 = richardson_fd_force(
        [&](double r) { return eval_mode(opts_ds, r, false).mp2_corr_energy; }, r_overlap, h);
    const double fd_cc = richardson_fd_force(
        [&](double r) {
          const auto rr = eval_mode(opts_ds, r, false);
          return rr.ccsd_corr_energy - rr.mp2_corr_energy;
        },
        r_overlap, h);
    const double fd_tot = richardson_fd_force(
        [&](double r) { return eval_mode(opts_ds, r, false).total_energy; }, r_overlap, h);
    const double e_mp2 = std::abs(res_ov.mp2_forces[5] - fd_mp2);
    const double e_cc = std::abs(res_ov.cc_increment_forces[5] - fd_cc);
    const double e_tot = std::abs(res_ov.total_forces[5] - fd_tot);
    std::cout << std::fixed << std::setprecision(2) << "  [3a Overlap r=" << r_overlap
              << "] FD_err(MP2=" << std::scientific << std::setprecision(3) << e_mp2
              << ", CC_inc=" << e_cc << ", TOT=" << e_tot << "), revisit_max=(" << max_rev_de
              << ", " << max_rev_df << ")\n";
    require(e_mp2 < 1.0e-7 && e_cc < 1.0e-7 && e_tot < 1.0e-7,
            "Simultaneous partial overlap FD exceeded 1e-7 Eh/bohr");
  }

  // 3b. Bracket an active HARD spatial cut on opts_dh AND an active HARD spectral cut on opts_ss_hs
  //     and evaluate all 4 branches!
  auto bisect_hard_jump = [&](const SparseDlpnoOptions& hard_opts, auto&& signature_fn, double lo,
                              double hi, const std::string& label) -> double {
    const auto s_lo = signature_fn(eval_mode(hard_opts, lo, false));
    double prev_r = lo;
    auto prev_s = s_lo;
    bool found = false;
    for (int k = 1; k <= 36; ++k) {
      const double r = lo + (hi - lo) * static_cast<double>(k) / 36.0;
      const auto cur_s = signature_fn(eval_mode(hard_opts, r, false));
      if (cur_s != prev_s) {
        lo = prev_r;
        hi = r;
        found = true;
        break;
      }
      prev_r = r;
      prev_s = cur_s;
    }
    require(found, "Failed to find hard member/rank transition bracket for " + label);
    const auto target_lo = signature_fn(eval_mode(hard_opts, lo, false));
    for (int it = 0; it < 40; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (signature_fn(eval_mode(hard_opts, mid, false)) == target_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5 * (lo + hi);
  };

  auto spatial_sig = [](const SparseDlpnoResult& res) {
    std::size_t d_sum = 0, m_sum = 0;
    for (const auto& pd : res.pair_diagnostics) {
      d_sum += pd.d_pao;
      m_sum += pd.m_fit;
    }
    return std::make_pair(d_sum, m_sum);
  };
  auto spectral_sig = [](const SparseDlpnoResult& res) {
    std::size_t mp2_cnt = 0, r_sum = 0;
    for (const auto& pd : res.pair_diagnostics) {
      for (double w : pd.mp2_w_pno) {
        if (w > 0.5) ++mp2_cnt;
      }
      r_sum += pd.r_pno;
    }
    return std::make_pair(mp2_cnt, r_sum);
  };

  const double r_hard_sp = bisect_hard_jump(opts_dh, spatial_sig, 1.8, 7.0, "spatial");
  const double r_hard_spec = bisect_hard_jump(opts_ss_hs, spectral_sig, 1.8, 7.0, "spectral");

  auto measure_e_jump = [&](const SparseDlpnoOptions& o, double r_c, double d_step) {
    const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
    std::array<double, 4> el{}, er{};
    for (std::size_t k = 0; k < 4; ++k) {
      el[k] = eval_mode(o, r_c - mults[k] * d_step, false).total_energy;
      er[k] = eval_mode(o, r_c + mults[k] * d_step, false).total_energy;
    }
    return eval_jump(el, er);
  };

  // At r_hard_sp: Dual-Hard & HardSpatial+SmoothSpectral MUST jump; Dual-Smooth &
  // SmoothSpatial+HardSpectral smooth!
  const auto j_sp_dh = measure_e_jump(opts_dh, r_hard_sp, 2.0e-5);
  const auto j_sp_hs_ss = measure_e_jump(opts_hs_ss, r_hard_sp, 2.0e-5);
  const auto j_sp_ds = measure_e_jump(opts_ds, r_hard_sp, 2.0e-5);
  // At r_hard_spec: SmoothSpatial+HardSpectral MUST jump; Dual-Smooth smooth!
  const auto j_spec_ss_hs = measure_e_jump(opts_ss_hs, r_hard_spec, 2.0e-5);
  const auto j_spec_ds = measure_e_jump(opts_ds, r_hard_spec, 2.0e-5);

  std::cout << std::fixed << std::setprecision(6)
            << "  [3b 4-control matrix] r_hard_sp=" << r_hard_sp << " (DH jump=" << std::scientific
            << std::setprecision(3) << std::abs(j_sp_dh.jump) << "+-" << j_sp_dh.unc
            << ", HS+SS jump=" << std::abs(j_sp_hs_ss.jump) << ", DS bound=" << j_sp_ds.bound
            << ") | r_hard_spec=" << std::fixed << std::setprecision(6) << r_hard_spec
            << " (SS+HS jump=" << std::scientific << std::setprecision(3)
            << std::abs(j_spec_ss_hs.jump) << "+-" << j_spec_ss_hs.unc
            << ", DS bound=" << j_spec_ds.bound << ")\n";

  require(std::abs(j_sp_dh.jump) > 1.0e-5 && std::abs(j_sp_dh.jump) > 50.0 * j_sp_dh.unc,
          "Dual-hard spatial cut did not produce statistically resolved jump");
  require(std::abs(j_sp_hs_ss.jump) > 1.0e-5 && std::abs(j_sp_hs_ss.jump) > 50.0 * j_sp_hs_ss.unc,
          "Mixed hard-spatial + smooth-spectral cut did not jump at spatial boundary");
  require(j_sp_ds.bound < 1.0e-8, "Dual-smooth exceeded 1e-8 Eh at spatial boundary");
  require(
      std::abs(j_spec_ss_hs.jump) > 1.0e-6 && std::abs(j_spec_ss_hs.jump) > 50.0 * j_spec_ss_hs.unc,
      "Mixed smooth-spatial + hard-spectral cut did not jump at spectral boundary");
  require(j_spec_ds.bound < 1.0e-8, "Dual-smooth exceeded 1e-8 Eh at spectral boundary");

  // 3c. Single-window sensitivity, fixed-seed spectrum invariant, & standalone MP2 vs CC-off E/F:
  {
    const auto base = eval_mode(opts_ds, r_overlap, true);
    auto opts_mp2_only = opts_ds;
    opts_mp2_only.include_ccsd = false;
    const auto standalone_mp2 = eval_mode(opts_mp2_only, r_overlap, true);
    require(std::abs(standalone_mp2.mp2_corr_energy - base.mp2_corr_energy) < 1.0e-14,
            "Standalone MP2 energy mismatch vs CC-enabled low-order MP2");
    double max_mp2_fdiff = 0.0;
    for (std::size_t c = 0; c < base.mp2_forces.size(); ++c) {
      max_mp2_fdiff =
          std::max(max_mp2_fdiff, std::abs(standalone_mp2.mp2_forces[c] - base.mp2_forces[c]));
    }
    require(max_mp2_fdiff < 1.0e-12, "Standalone MP2 force mismatch vs CC-enabled low-order MP2");

    // Change ONLY CC-PNO window -> raw PNO spectrum & low-order MP2 E/F MUST stay invariant,
    // while CC-PNO weights, CC increment E/F, and mp2_pno_recovery_energy move!
    auto opts_cc_shift = opts_ds;
    opts_cc_shift.pno_lo = 2.0e-5;
    opts_cc_shift.pno_hi = 7.5e-4;
    const auto cc_shifted = eval_mode(opts_cc_shift, r_overlap, true);
    const auto& pd_base = find_valence_diag_pair(base);
    const auto& pd_cc = find_valence_diag_pair(cc_shifted);
    require(pd_base.raw_pno_occ.size() == pd_cc.raw_pno_occ.size(),
            "Raw PNO spectrum size changed when shifting only CC-PNO window");
    double max_spec_diff = 0.0;
    for (std::size_t k = 0; k < pd_base.raw_pno_occ.size(); ++k) {
      max_spec_diff =
          std::max(max_spec_diff, std::abs(pd_base.raw_pno_occ[k] - pd_cc.raw_pno_occ[k]));
    }
    double max_mp2_f_shift = 0.0;
    for (std::size_t c = 0; c < base.mp2_forces.size(); ++c) {
      max_mp2_f_shift =
          std::max(max_mp2_f_shift, std::abs(base.mp2_forces[c] - cc_shifted.mp2_forces[c]));
    }
    const double d_cc_inc_e = std::abs((cc_shifted.ccsd_corr_energy - cc_shifted.mp2_corr_energy) -
                                       (base.ccsd_corr_energy - base.mp2_corr_energy));
    const double d_cc_inc_f =
        std::abs(cc_shifted.cc_increment_forces[5] - base.cc_increment_forces[5]);
    require(max_spec_diff < 1.0e-14, "Raw PNO spectrum was not invariant to CC-PNO window shift");
    require(std::abs(base.mp2_corr_energy - cc_shifted.mp2_corr_energy) < 1.0e-14 &&
                max_mp2_f_shift < 1.0e-12,
            "Low-order MP2 E/F was not invariant to CC-PNO window shift");
    require(d_cc_inc_e > 1.0e-8 && d_cc_inc_f > 1.0e-8,
            "CC increment E/F did not respond to CC-PNO window shift");

    // Change ONLY MP2-PNO window -> low-order MP2 E/F MUST move, standalone vs CC-enabled parity
    // holds, and CC increment (with pair_energy_screening off) stays invariant!
    auto opts_mp2_shift = opts_ds;
    opts_mp2_shift.mp2_pno_lo = 6.0e-5;
    opts_mp2_shift.mp2_pno_hi = 6.5e-4;
    const auto mp2_shifted = eval_mode(opts_mp2_shift, r_overlap, true);
    auto opts_mp2_shift_only = opts_mp2_shift;
    opts_mp2_shift_only.include_ccsd = false;
    const auto mp2_shifted_only = eval_mode(opts_mp2_shift_only, r_overlap, true);
    const double d_mp2_e = std::abs(mp2_shifted.mp2_corr_energy - base.mp2_corr_energy);
    const double d_mp2_f = std::abs(mp2_shifted.mp2_forces[5] - base.mp2_forces[5]);
    const double d_cc_when_mp2_moves =
        std::abs((mp2_shifted.ccsd_corr_energy - mp2_shifted.mp2_corr_energy) -
                 (base.ccsd_corr_energy - base.mp2_corr_energy));
    std::cout << "  [3c Single-window] CC-shift: spec_diff=" << max_spec_diff
              << ", mp2_fdiff=" << max_mp2_f_shift << ", dCC_E=" << d_cc_inc_e
              << ", dCC_F=" << d_cc_inc_f << " | MP2-shift: dMP2_E=" << d_mp2_e
              << ", dMP2_F=" << d_mp2_f << ", dCC_inc=" << d_cc_when_mp2_moves << "\n";
    require(d_mp2_e > 1.0e-8 && d_mp2_f > 1.0e-8,
            "Low-order MP2 E/F did not respond to MP2-PNO window shift");
    require(std::abs(mp2_shifted_only.mp2_corr_energy - mp2_shifted.mp2_corr_energy) < 1.0e-14 &&
                std::abs(mp2_shifted_only.mp2_forces[5] - mp2_shifted.mp2_forces[5]) < 1.0e-12,
            "MP2-shifted standalone MP2 vs CC-enabled low-order MP2 parity failed");
    require(d_cc_when_mp2_moves < 1.0e-13,
            "CC increment shifted unexpectedly when changing only MP2-PNO window");
  }
}

// =================================================================================================
// Test 4: #3621 §1 — Moving-triple crossings (isolated TNO + joint) for BOTH (T0) and (T1)
// =================================================================================================
void test_moving_triple_crossings_t0_and_t1() {
  std::cout << "[Test 4] #3621 §1 Moving-triple crossings (isolated TNO & joint) for (T0) & (T1)..."
            << std::endl;

  auto make_h2o_trip_opts = [](SmoothTriplesModel tm, bool enable_trip_screen) {
    SparseDlpnoOptions o{};
    o.mode = SmoothPnoMode::SmoothQuintic;
    o.n_frozen_core = 1;
    o.localize_occupied = true;
    o.enable_pao_domain = false;
    o.enable_local_fitting = enable_trip_screen;
    o.fit_lo = 0.02;
    o.fit_hi = 0.35;
    o.enable_pair_screening = false;
    o.enable_pair_energy_screening = false;
    o.pno_lo = 1.0e-7;
    o.pno_hi = 1.0e-6;
    o.include_ccsd = true;
    o.filter_singles = true;
    o.triples_model = tm;
    o.enable_tno_filter = true;
    o.tno_lo = 2.0e-4;
    o.tno_hi = 1.0e-3;
    o.enable_triple_screening = enable_trip_screen;
    o.triple_lo = 1.40;
    o.triple_hi = 1.85;
    o.scf_energy_tolerance = 1.0e-13;
    o.scf_density_tolerance = 1.0e-12;
    o.localization_tolerance = 1.0e-13;
    o.lmp2_tolerance = 1.0e-12;
    o.lmp2_adjoint_tolerance = 1.0e-12;
    o.ccsd_amplitude_tolerance = 1.0e-11;
    o.ccsd_energy_tolerance = 1.0e-12;
    o.ccsd_lambda_tolerance = 1.0e-11;
    o.t1_tolerance = 1.0e-11;
    o.t1_adjoint_tolerance = 1.0e-11;
    o.export_pair_diagnostics = true;
    return o;
  };

  auto sum_rtno = [](const SparseDlpnoResult& res) {
    std::size_t s = 0;
    for (const auto& td : res.triple_diagnostics) s += td.r_tno;
    return s;
  };

  // 4a. Isolated TNO boundary crossing (triple screening = 1 everywhere, TNO rank strictly drops):
  {
    auto o_probe = make_h2o_trip_opts(SmoothTriplesModel::LocalT0, false);
    auto eval_probe = [&](double r) {
      auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
      auto o = o_probe;
      o.compute_forces = false;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    double lo = 1.80, hi = 3.20;
    std::size_t r_lo = sum_rtno(eval_probe(lo));
    std::size_t r_hi = r_lo;
    double prev_r = lo;
    std::size_t prev_rank = r_lo;
    bool found = false;
    for (int k = 1; k <= 28; ++k) {
      const double cur_r = lo + (hi - lo) * static_cast<double>(k) / 28.0;
      const std::size_t cur_rank = sum_rtno(eval_probe(cur_r));
      if (cur_rank != prev_rank) {
        lo = prev_r;
        hi = cur_r;
        r_lo = prev_rank;
        r_hi = cur_rank;
        found = true;
        break;
      }
      prev_r = cur_r;
      prev_rank = cur_rank;
    }
    require(found, "Failed to bracket isolated TNO rank crossing on H2O/6-31G");
    for (int it = 0; it < 40; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (sum_rtno(eval_probe(mid)) == r_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double r_star = 0.5 * (lo + hi);

    for (auto tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
      const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "(T0)" : "(T1)";
      auto opts = make_h2o_trip_opts(tm, false);
      auto eval_e = [&](double r) {
        auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
        auto o = opts;
        o.compute_forces = false;
        return compute_sparse_dlpno_cpu(obs, aux, o);
      };
      auto eval_ef = [&](double r) {
        auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
        auto o = opts;
        o.compute_forces = true;
        return compute_sparse_dlpno_cpu(obs, aux, o);
      };

      const double d_step = 2.0e-5;
      const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
      std::array<double, 4> e_tr_l{}, e_tr_r{}, e_tot_l{}, e_tot_r{};
      std::array<double, 4> f_tr_l{}, f_tr_r{}, f_tot_l{}, f_tot_r{};
      for (std::size_t idx = 0; idx < 4; ++idx) {
        const double off = mults[idx] * d_step;
        const auto rl = eval_ef(r_star - off);
        const auto rr = eval_ef(r_star + off);
        require(sum_rtno(rl) == r_lo && sum_rtno(rr) == r_hi,
                "Isolated TNO stencil did not straddle rank change for " + tag);
        require(std::abs(rl.triples_energy) > 1.0e-5 && std::abs(rr.triples_energy) > 1.0e-5,
                "Isolated TNO crossing must have nonzero triples increment for " + tag);
        // Verify triple screening is identically 1.0 on every active triple:
        for (const auto& td : rl.triple_diagnostics) require(td.w_trip == 1.0, "Expected w_trip=1");
        e_tr_l[idx] = rl.triples_energy;
        e_tr_r[idx] = rr.triples_energy;
        e_tot_l[idx] = rl.total_energy;
        e_tot_r[idx] = rr.total_energy;
        // Atom 1 z-component (index 5) is exact d/dr_oh direction:
        f_tr_l[idx] = rl.triples_forces[5];
        f_tr_r[idx] = rr.triples_forces[5];
        f_tot_l[idx] = rl.total_forces[5];
        f_tot_r[idx] = rr.total_forces[5];
      }
      const auto je_tr = eval_jump(e_tr_l, e_tr_r);
      const auto je_tot = eval_jump(e_tot_l, e_tot_r);
      const auto jf_tr = eval_jump(f_tr_l, f_tr_r);
      const auto jf_tot = eval_jump(f_tot_l, f_tot_r);
      const double fd_tr_l =
          std::abs(f_tr_l[2] - central_fd_force([&](double r) { return eval_e(r).triples_energy; },
                                                r_star - 4.0 * d_step, d_step));
      const double fd_tr_r =
          std::abs(f_tr_r[2] - central_fd_force([&](double r) { return eval_e(r).triples_energy; },
                                                r_star + 4.0 * d_step, d_step));
      const double fd_tot_l =
          std::abs(f_tot_l[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                                 r_star - 4.0 * d_step, d_step));
      const double fd_tot_r =
          std::abs(f_tot_r[2] - central_fd_force([&](double r) { return eval_e(r).total_energy; },
                                                 r_star + 4.0 * d_step, d_step));
      std::cout << std::fixed << std::setprecision(8) << "  [4a Isolated TNO " << tag
                << "] R*=" << r_star << " (sum r_tno " << r_lo << " -> " << r_hi << ") | "
                << std::scientific << std::setprecision(3) << "|dE|+unc(T=" << je_tr.bound
                << ", TOT=" << je_tot.bound << "), |dF|+unc(T=" << jf_tr.bound
                << ", TOT=" << jf_tot.bound << "), FD_T=(" << fd_tr_l << ", " << fd_tr_r
                << "), FD_TOT=(" << fd_tot_l << ", " << fd_tot_r << ")\n";
      require(je_tr.bound < 1.0e-8 && je_tot.bound < 1.0e-8,
              "Isolated TNO crossing energy jump exceeded 1e-8 Eh for " + tag);
      require(jf_tr.bound < 1.0e-6 && jf_tot.bound < 1.0e-6,
              "Isolated TNO crossing force jump exceeded 1e-6 Eh/bohr for " + tag);
      require(fd_tr_l < 1.0e-6 && fd_tr_r < 1.0e-6 && fd_tot_l < 1.0e-6 && fd_tot_r < 1.0e-6,
              "Isolated TNO crossing side FD exceeded 1e-6 Eh/bohr for " + tag);
    }
  }

  // 4b. Joint moving-triple crossing (triple screening + TNO + local triple-fit partial overlap):
  {
    auto o_probe = make_h2o_trip_opts(SmoothTriplesModel::LocalT0, true);
    auto eval_probe = [&](double r) {
      auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
      auto o = o_probe;
      o.compute_forces = false;
      return compute_sparse_dlpno_cpu(obs, aux, o);
    };
    // Locate a joint geometry where the SAME triple has simultaneous partial w_trip and partial
    // w_tno (with local triple fitting enabled), AND bracket a crossing where either active triple
    // count or TNO rank changes!
    double r_joint_ov = -1.0;
    double lo = 1.80, hi = 4.20;
    std::pair<std::size_t, std::size_t> prev_sig{};
    double prev_r = lo;
    bool prev_part_wt = false;
    bool found_cross = false;
    for (int k = 0; k <= 48; ++k) {
      const double r = 1.80 + (4.20 - 1.80) * static_cast<double>(k) / 48.0;
      const auto res = eval_probe(r);
      bool joint_same_triple = false, any_sub_unit_wt = false;
      for (const auto& td : res.triple_diagnostics) {
        const bool td_part_wt = (td.w_trip > 1.0e-3 && td.w_trip < 1.0 - 1.0e-3);
        if (td.w_trip > 0.0 && td.w_trip < 1.0 - 1.0e-12) any_sub_unit_wt = true;
        bool td_part_tno = false;
        for (double w : td.tno_w_kept) {
          if (w > 1.0e-3 && w < 1.0 - 1.0e-3) {
            td_part_tno = true;
            break;
          }
        }
        if (td_part_wt && td_part_tno) {
          joint_same_triple = true;
        }
      }
      if (r_joint_ov < 0.0 && joint_same_triple) r_joint_ov = r;
      const auto sig = std::make_pair(res.stats.active_unique_triples, sum_rtno(res));
      if (k > 0 && !found_cross && sig != prev_sig && (any_sub_unit_wt || prev_part_wt)) {
        lo = prev_r;
        hi = r;
        found_cross = true;
      }
      prev_r = r;
      prev_sig = sig;
      prev_part_wt = any_sub_unit_wt;
    }
    require(r_joint_ov > 0.0,
            "Failed to locate simultaneous partial w_trip + partial w_tno overlap on H2O/6-31G");
    require(found_cross, "Failed to bracket joint moving-triple crossing on H2O/6-31G");
    const auto sig_lo = [&]() {
      const auto res = eval_probe(lo);
      return std::make_pair(res.stats.active_unique_triples, sum_rtno(res));
    }();
    for (int it = 0; it < 40; ++it) {
      const double mid = 0.5 * (lo + hi);
      const auto res = eval_probe(mid);
      if (std::make_pair(res.stats.active_unique_triples, sum_rtno(res)) == sig_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double r_star = 0.5 * (lo + hi);

    for (auto tm : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
      const std::string tag = (tm == SmoothTriplesModel::LocalT0) ? "(T0)" : "(T1)";
      auto opts = make_h2o_trip_opts(tm, true);
      auto eval_e = [&](double r) {
        auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
        auto o = opts;
        o.compute_forces = false;
        return compute_sparse_dlpno_cpu(obs, aux, o);
      };
      auto eval_ef = [&](double r) {
        auto [obs, aux] = make_system(make_stretched_h2o_atoms(r), "6-31g");
        auto o = opts;
        o.compute_forces = true;
        return compute_sparse_dlpno_cpu(obs, aux, o);
      };

      // Directional FD at simultaneous joint partial overlap r_joint_ov:
      const auto res_ov = eval_ef(r_joint_ov);
      const double fd_tr_ov = std::abs(
          res_ov.triples_forces[5] -
          central_fd_force([&](double r) { return eval_e(r).triples_energy; }, r_joint_ov, 2.0e-4));
      const double fd_tot_ov = std::abs(
          res_ov.total_forces[5] -
          central_fd_force([&](double r) { return eval_e(r).total_energy; }, r_joint_ov, 2.0e-4));

      // One-sided C_jump across joint crossing r_star:
      const double d_step = 2.0e-5;
      const std::array<double, 4> mults = {1.0, 2.0, 4.0, 8.0};
      std::array<double, 4> e_tr_l{}, e_tr_r{}, e_tot_l{}, e_tot_r{};
      std::array<double, 4> f_tr_l{}, f_tr_r{}, f_tot_l{}, f_tot_r{};
      for (std::size_t idx = 0; idx < 4; ++idx) {
        const double off = mults[idx] * d_step;
        const auto rl = eval_ef(r_star - off);
        const auto rr = eval_ef(r_star + off);
        require(std::abs(rl.triples_energy) > 1.0e-5 && std::abs(rr.triples_energy) > 1.0e-5,
                "Joint triple crossing must have nonzero triples increment for " + tag);
        e_tr_l[idx] = rl.triples_energy;
        e_tr_r[idx] = rr.triples_energy;
        e_tot_l[idx] = rl.total_energy;
        e_tot_r[idx] = rr.total_energy;
        f_tr_l[idx] = rl.triples_forces[5];
        f_tr_r[idx] = rr.triples_forces[5];
        f_tot_l[idx] = rl.total_forces[5];
        f_tot_r[idx] = rr.total_forces[5];
      }
      const auto je_tr = eval_jump(e_tr_l, e_tr_r);
      const auto je_tot = eval_jump(e_tot_l, e_tot_r);
      const auto jf_tr = eval_jump(f_tr_l, f_tr_r);
      const auto jf_tot = eval_jump(f_tot_l, f_tot_r);
      std::cout << std::fixed << std::setprecision(8) << "  [4b Joint Triple " << tag
                << "] R*=" << r_star << " | " << std::scientific << std::setprecision(3)
                << "|dE|+unc(T=" << je_tr.bound << ", TOT=" << je_tot.bound
                << "), |dF|+unc(T=" << jf_tr.bound << ", TOT=" << jf_tot.bound
                << "), ov_FD(T=" << fd_tr_ov << ", TOT=" << fd_tot_ov << ")\n";
      require(je_tr.bound < 1.0e-8 && je_tot.bound < 1.0e-8,
              "Joint triple crossing energy jump exceeded 1e-8 Eh for " + tag);
      require(jf_tr.bound < 1.0e-6 && jf_tot.bound < 1.0e-6,
              "Joint triple crossing force jump exceeded 1e-6 Eh/bohr for " + tag);
      require(fd_tr_ov < 1.0e-6 && fd_tot_ov < 1.0e-6,
              "Joint triple overlap FD exceeded 1e-6 Eh/bohr for " + tag);
    }
  }
}

}  // namespace

int main() {
  try {
    test_lih_pao_rank_crossing();
    test_sparse_fit_and_pno_rank_crossings();
    test_joint_dual_domain_and_controls();
    test_moving_triple_crossings_t0_and_t1();
    std::cout << "ALL test_smooth_dlpno_sparse_crossings TESTS PASSED!" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 1;
  }
}
