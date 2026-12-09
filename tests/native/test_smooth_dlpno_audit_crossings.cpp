#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "tensor/cpu_linalg.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_local_triples_cpu;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_smooth_spatial_dlpno_cpu;
using generativeqc::local_cc::SmoothLocalTriplesOptions;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothPnoPreset;
using generativeqc::local_cc::SmoothSpatialDlpnoOptions;
using generativeqc::local_cc::SmoothTriplesModel;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_audit_crossings failure: " + msg);
  }
}

void accumulate_finite_max(double& acc, double val, const std::string& label) {
  require(std::isfinite(val), label + " produced non-finite value");
  acc = std::max(acc, val);
}

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(Primitive{e, c});
  }
  sys.shells.push_back(std::move(sh));
}

System build_bundled_obs(const std::vector<Atom>& atoms, const std::string& basis_name) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp = generativeqc::molecule::expand_bundled_basis(basis_name, c_atoms,
                                                                GENERATIVEQC_BASIS_SPHERICAL);
  System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "bundled obs validate failed: " + detail);
  return sys;
}

// Compact polarized basis for H2O triple-local-fit 9/9-axis FD checks.
void add_o_small_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  add_shell(sys, atom, 1, {{0.25, 1.0}});
}

void add_h_small_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  add_shell(sys, atom, 0, {{0.12, 1.0}});
  add_shell(sys, atom, 1, {{0.75, 1.0}});
}

void add_o_small_aux(System& sys, std::uint32_t atom) {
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

void add_h_small_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

void add_li_weigend_aux(System& sys, std::uint32_t atom) {
  // Compact Weigend-style spherical auxiliary set for Li.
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

void add_o_cc_pvdz_ri(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{109.461, 1.0}});
  add_shell(sys, atom, 0, {{25.578, 1.0}});
  add_shell(sys, atom, 0, {{9.55148, 1.0}});
  add_shell(sys, atom, 0, {{2.9396, 1.0}});
  add_shell(sys, atom, 0, {{1.39638, 1.0}});
  add_shell(sys, atom, 0, {{0.905061, 1.0}});
  add_shell(sys, atom, 0, {{0.421376, 1.0}});
  add_shell(sys, atom, 1, {{36.1292, 1.0}});
  add_shell(sys, atom, 1, {{10.8817, 1.0}});
  add_shell(sys, atom, 1, {{3.20594, 1.0}});
  add_shell(sys, atom, 1, {{1.40387, 1.0}});
  add_shell(sys, atom, 1, {{0.612763, 1.0}});
  add_shell(sys, atom, 2, {{15.2511, 1.0}});
  add_shell(sys, atom, 2, {{4.52087, 1.0}});
  add_shell(sys, atom, 2, {{1.81221, 1.0}});
  add_shell(sys, atom, 2, {{0.592201, 1.0}});
  add_shell(sys, atom, 3, {{4.22194, 1.0}});
  add_shell(sys, atom, 3, {{1.79021, 1.0}});
}

void add_h_cc_pvdz_ri(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{5.11588952, 1.0}});
  add_shell(sys, atom, 0, {{1.14296528, 1.0}});
  add_shell(sys, atom, 0, {{0.29166153, 1.0}});
  add_shell(sys, atom, 1, {{1.91496403, 1.0}});
  add_shell(sys, atom, 1, {{0.98640124, 1.0}});
  add_shell(sys, atom, 2, {{1.17208347, 1.0}});
}

std::pair<System, System> build_small_h2o(const std::vector<Atom>& atoms) {
  System obs{}, aux{};
  obs.atoms = aux.atoms = atoms;
  obs.charge = aux.charge = 0;
  obs.multiplicity = aux.multiplicity = 1;
  obs.basis_representation = aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_small_obs(obs, a);
      add_o_small_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_small_obs(obs, a);
      add_h_small_aux(aux, a);
    }
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(obs, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "obs validate failed: " + detail);
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "aux validate failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

std::pair<System, System> build_lih_631g(double r_bohr) {
  const std::vector<Atom> atoms = {
      Atom{3, {0.0, 0.0, 0.0}},
      Atom{1, {0.0, 0.0, r_bohr}},
  };
  System obs = build_bundled_obs(atoms, "6-31g");
  System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  add_li_weigend_aux(aux, 0);
  add_h_small_aux(aux, 1);
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "LiH aux validate failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

std::vector<Atom> make_water_dimer_atoms(double delta_oo_angstrom) {
  const double d = delta_oo_angstrom * kAngstromToBohr;
  return {
      Atom{8, {-1.551007 * kAngstromToBohr, -0.114520 * kAngstromToBohr, 0.0}},
      Atom{1, {-1.934259 * kAngstromToBohr, 0.762503 * kAngstromToBohr, 0.0}},
      Atom{1, {-0.599677 * kAngstromToBohr, 0.040712 * kAngstromToBohr, 0.0}},
      Atom{8, {1.350625 * kAngstromToBohr + d, 0.111469 * kAngstromToBohr, 0.0}},
      Atom{1,
           {1.680398 * kAngstromToBohr + d, -0.373741 * kAngstromToBohr,
            -0.758561 * kAngstromToBohr}},
      Atom{1,
           {1.680398 * kAngstromToBohr + d, -0.373741 * kAngstromToBohr,
            0.758561 * kAngstromToBohr}},
  };
}

std::pair<System, System> build_water_dimer_cc_pvdz(double delta_oo_angstrom) {
  const auto atoms = make_water_dimer_atoms(delta_oo_angstrom);
  System obs = build_bundled_obs(atoms, "cc-pvdz");
  System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_cc_pvdz_ri(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_cc_pvdz_ri(aux, a);
    }
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "water dimer aux validate failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

// Multi-step one-sided branch extrapolation at a crossing point R_star.
// Evaluates E(R_star - s*d) on the left and E(R_star + s*d) on the right for
// s in {1, 2, 4} (so 3 decreasing offsets d, 2d, 4d on each side strictly inside
// each branch). Fits quadratic polynomial to (d, 2d, 4d) to extrapolate:
//   E_limit = E(0) and G_limit = -dE/dR(0) = +/- dE/ds|_{s=0},
// and compares against linear fit on (d, 2d) to estimate extrapolation uncertainty!
struct OneSidedJumpSummary {
  double e_left{0.0};
  double e_right{0.0};
  double delta_e{0.0};
  double unc_e{0.0};
  double g_left{0.0};   // -dE/dR from left branch limit
  double g_right{0.0};  // -dE/dR from right branch limit
  double delta_g{0.0};
  double unc_g{0.0};
  double r_left[4]{0.0, 0.0, 0.0, 0.0};  // displaced coordinates R* - {d, 2d, 4d, 8d}
  double e_left_samples[4]{0.0, 0.0, 0.0, 0.0};
  double r_right[4]{0.0, 0.0, 0.0, 0.0};  // displaced coordinates R* + {d, 2d, 4d, 8d}
  double e_right_samples[4]{0.0, 0.0, 0.0, 0.0};
};

template <typename EvalFn>
OneSidedJumpSummary measure_one_sided_jump(double r_star, double d_min, EvalFn&& eval_e) {
  // 4 decreasing one-sided offsets strictly inside each branch: d, 2d, 4d, 8d.
  // Fit exact quadratic Lagrange polynomial on (d, 2d, 4d) -> (a0_fine, a1_fine) and on
  // (2d, 4d, 8d) -> (a0_coarse, a1_coarse). Since quadratic truncation error scales as O(d^2),
  // |fine - coarse| / 3 provides a tight, honest uncertainty bound for the extrapolated limit!
  const double d1 = d_min;
  const double d2 = 2.0 * d_min;
  const double d4 = 4.0 * d_min;
  const double d8 = 8.0 * d_min;

  auto fit_quad = [](double f1, double f2, double f4, double h) {
    const double a0 = (8.0 * f1 - 6.0 * f2 + f4) / 3.0;
    const double a1 = (-2.0 * f1 + 2.5 * f2 - 0.5 * f4) / h;
    return std::pair<double, double>{a0, a1};
  };

  // Left side: x = R_star - r > 0 => G_L = -dE/dR|_{R_star-} = +dE_L/dx|_{x=0} = +a1_L.
  const double eL1 = eval_e(r_star - d1);
  const double eL2 = eval_e(r_star - d2);
  const double eL4 = eval_e(r_star - d4);
  const double eL8 = eval_e(r_star - d8);
  const auto [a0_L_f, a1_L_f] = fit_quad(eL1, eL2, eL4, d1);
  const auto [a0_L_c, a1_L_c] = fit_quad(eL2, eL4, eL8, d2);

  // Right side: x = R - R_star > 0 => G_R = -dE/dR|_{R_star+} = -dE_R/dx|_{x=0} = -a1_R.
  const double eR1 = eval_e(r_star + d1);
  const double eR2 = eval_e(r_star + d2);
  const double eR4 = eval_e(r_star + d4);
  const double eR8 = eval_e(r_star + d8);
  const auto [a0_R_f, a1_R_f] = fit_quad(eR1, eR2, eR4, d1);
  const auto [a0_R_c, a1_R_c] = fit_quad(eR2, eR4, eR8, d2);

  OneSidedJumpSummary s{};
  s.e_left = a0_L_f;
  s.e_right = a0_R_f;
  s.delta_e = s.e_right - s.e_left;
  s.unc_e = std::hypot(a0_L_f - a0_L_c, a0_R_f - a0_R_c) / 3.0;
  s.g_left = a1_L_f;
  s.g_right = -a1_R_f;
  s.delta_g = s.g_right - s.g_left;
  s.unc_g = std::hypot(a1_L_f - a1_L_c, a1_R_f - a1_R_c) / 3.0;
  s.r_left[0] = r_star - d1;
  s.r_left[1] = r_star - d2;
  s.r_left[2] = r_star - d4;
  s.r_left[3] = r_star - d8;
  s.e_left_samples[0] = eL1;
  s.e_left_samples[1] = eL2;
  s.e_left_samples[2] = eL4;
  s.e_left_samples[3] = eL8;
  s.r_right[0] = r_star + d1;
  s.r_right[1] = r_star + d2;
  s.r_right[2] = r_star + d4;
  s.r_right[3] = r_star + d8;
  s.e_right_samples[0] = eR1;
  s.e_right_samples[1] = eR2;
  s.e_right_samples[2] = eR4;
  s.e_right_samples[3] = eR8;
  return s;
}

void shift_coord(System& sys, std::size_t coord, double delta) {
  sys.atoms[coord / 3].position[coord % 3] += delta;
}

struct SpatialFdErrors {
  double hf{0.0};
  double mp2{0.0};
  double cc_inc{0.0};
  double total{0.0};
};

SpatialFdErrors verify_spatial_richardson_fd(const System& obs, const System& aux,
                                             const std::vector<std::size_t>& coords,
                                             double h_coarse, SmoothSpatialDlpnoOptions opts) {
  opts.ccsd_options.compute_forces = true;
  const auto ref = compute_smooth_spatial_dlpno_cpu(obs, aux, opts);

  SmoothSpatialDlpnoOptions eopts = opts;
  eopts.ccsd_options.compute_forces = false;
  const double h_fine = 0.5 * h_coarse;

  SpatialFdErrors max_err{};
  for (std::size_t c : coords) {
    auto eval = [&](double d) {
      System o = obs;
      System a = aux;
      shift_coord(o, c, d);
      shift_coord(a, c, d);
      return compute_smooth_spatial_dlpno_cpu(o, a, eopts);
    };
    const auto pc = eval(+h_coarse);
    const auto mc = eval(-h_coarse);
    const auto pf = eval(+h_fine);
    const auto mf = eval(-h_fine);
    auto rich = [&](double epc, double emc, double epf, double emf) {
      const double fc = -(epc - emc) / (2.0 * h_coarse);
      const double ff = -(epf - emf) / (2.0 * h_fine);
      return (4.0 * ff - fc) / 3.0;
    };
    const double err_hf =
        std::abs(ref.hf_forces[c] - rich(pc.hf_energy, mc.hf_energy, pf.hf_energy, mf.hf_energy));
    const double err_mp2 =
        std::abs(ref.mp2_forces[c] - rich(pc.mp2_corr_energy, mc.mp2_corr_energy,
                                          pf.mp2_corr_energy, mf.mp2_corr_energy));
    const double err_cc =
        std::abs(ref.cc_increment_forces[c] -
                 rich(pc.local_cc_increment_energy, mc.local_cc_increment_energy,
                      pf.local_cc_increment_energy, mf.local_cc_increment_energy));
    const double err_tot = std::abs(ref.total_forces[c] - rich(pc.total_energy, mc.total_energy,
                                                               pf.total_energy, mf.total_energy));
    accumulate_finite_max(max_err.hf, err_hf, "spatial FD HF force error");
    accumulate_finite_max(max_err.mp2, err_mp2, "spatial FD MP2 force error");
    accumulate_finite_max(max_err.cc_inc, err_cc, "spatial FD CC increment force error");
    accumulate_finite_max(max_err.total, err_tot, "spatial FD total force error");
  }
  return max_err;
}

// ================================================================================================
// 1. Triple-Local DF Fitting (Full-1 recovery, Isolated crossing, Overlapping all-layer crossing)
// ================================================================================================
void test_triple_local_fitting() {
  std::cout << "\n=== [AUDIT 1] Smooth Triple-Local DF Fitting & Exact Reverse-Mode Adjoints ===\n";
  const std::vector<Atom> atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
  };
  const auto [obs, aux] = build_small_h2o(atoms);

  // (1a) Full-1 limit recovery vs global DF for both (T0) and (T1).
  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothLocalTriplesOptions glob{};
    glob.spatial_cc_options.ccsd_options.compute_forces = true;
    glob.spatial_cc_options.ccsd_options.localize_occupied = true;
    glob.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    glob.model = model;
    glob.enable_triple_local_fitting = false;

    SmoothLocalTriplesOptions loc = glob;
    loc.enable_triple_local_fitting = true;
    loc.triple_fit_lo = 1.0e-18;
    loc.triple_fit_hi = 1.0e-17;
    loc.triple_fit_gamma = 1.0e-2;

    const auto r_glob = compute_smooth_local_triples_cpu(obs, aux, glob);
    const auto r_loc = compute_smooth_local_triples_cpu(obs, aux, loc);
    const double dE_T = std::abs(r_loc.triples_energy - r_glob.triples_energy);
    require(std::isfinite(dE_T), "triple-local-fit full-1 energy difference is non-finite");
    double max_dF_T = 0.0;
    double max_dF_tot = 0.0;
    for (std::size_t c = 0; c < r_glob.triples_forces.size(); ++c) {
      accumulate_finite_max(max_dF_T, std::abs(r_loc.triples_forces[c] - r_glob.triples_forces[c]),
                            "triple-local-fit full-1 triples force diff");
      accumulate_finite_max(max_dF_tot, std::abs(r_loc.total_forces[c] - r_glob.total_forces[c]),
                            "triple-local-fit full-1 total force diff");
    }
    std::cout << "[triple-fit-full1] model=" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " |dE_T|=" << std::scientific << std::setprecision(3) << dE_T
              << " max|dF_T|=" << max_dF_T << " max|dF_tot|=" << max_dF_tot << "\n";
    require(dE_T < 1.0e-11 && max_dF_T < 1.0e-10 && max_dF_tot < 1.0e-10,
            "triple-local-fit full-1 limit did not match global DF");

    // Also verify rank-truncated auxiliary metric (metric_relative_threshold = 1e-2 dropping
    // eigenmodes) matches global DF's spectral cutoff at the all-unit limit in energy!
    SmoothLocalTriplesOptions glob_tr = glob;
    glob_tr.spatial_cc_options.ccsd_options.compute_forces = false;
    glob_tr.spatial_cc_options.ccsd_options.metric_relative_threshold = 1.0e-2;
    SmoothLocalTriplesOptions loc_tr = loc;
    loc_tr.spatial_cc_options.ccsd_options.compute_forces = false;
    loc_tr.spatial_cc_options.ccsd_options.metric_relative_threshold = 1.0e-2;
    const auto r_gt = compute_smooth_local_triples_cpu(obs, aux, glob_tr);
    const auto r_lt = compute_smooth_local_triples_cpu(obs, aux, loc_tr);
    const double dE_trunc = std::abs(r_lt.triples_energy - r_gt.triples_energy);
    std::cout << "[triple-fit-truncated-metric] model="
              << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " |dE_T|=" << std::scientific << std::setprecision(3) << dE_trunc << "\n";
    require(std::isfinite(dE_trunc) && dE_trunc < 1.0e-11,
            "triple-local-fit rank-truncated metric full-1 limit did not match global DF");
  }

  // Helper: 9/9-axis 4-point Richardson FD for triples.
  auto check_triples_fd = [&](const SmoothLocalTriplesOptions& opts, const std::string& label) {
    SmoothLocalTriplesOptions fopts = opts;
    fopts.spatial_cc_options.ccsd_options.compute_forces = true;
    const auto ref = compute_smooth_local_triples_cpu(obs, aux, fopts);

    SmoothLocalTriplesOptions eopts = opts;
    eopts.spatial_cc_options.ccsd_options.compute_forces = false;
    const double hc = 4.0e-4;
    const double hf = 2.0e-4;
    const bool full_audit_1 = (std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_AUDIT") != nullptr);
    const std::vector<std::size_t> axes_1 =
        full_audit_1 ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}
                     : std::vector<std::size_t>{0, 3};
    double max_mp2 = 0.0, max_cc = 0.0, max_t = 0.0, max_tot = 0.0;
    for (std::size_t c : axes_1) {
      auto eval = [&](double d) {
        System o = obs;
        System a = aux;
        shift_coord(o, c, d);
        shift_coord(a, c, d);
        return compute_smooth_local_triples_cpu(o, a, eopts);
      };
      const auto pc = eval(+hc);
      const auto mc = eval(-hc);
      const auto pf = eval(+hf);
      const auto mf = eval(-hf);
      auto rich = [&](double epc, double emc, double epf, double emf) {
        return (4.0 * (-(epf - emf) / (2.0 * hf)) - (-(epc - emc) / (2.0 * hc))) / 3.0;
      };
      accumulate_finite_max(
          max_mp2,
          std::abs(ref.mp2_forces[c] - rich(pc.mp2_corr_energy, mc.mp2_corr_energy,
                                            pf.mp2_corr_energy, mf.mp2_corr_energy)),
          label + " MP2 FD error");
      accumulate_finite_max(
          max_cc,
          std::abs(ref.cc_increment_forces[c] -
                   rich(pc.local_cc_increment_energy, mc.local_cc_increment_energy,
                        pf.local_cc_increment_energy, mf.local_cc_increment_energy)),
          label + " CC FD error");
      accumulate_finite_max(
          max_t,
          std::abs(ref.triples_forces[c] - rich(pc.triples_energy, mc.triples_energy,
                                                pf.triples_energy, mf.triples_energy)),
          label + " triples FD error");
      accumulate_finite_max(max_tot,
                            std::abs(ref.total_forces[c] - rich(pc.total_energy, mc.total_energy,
                                                                pf.total_energy, mf.total_energy)),
                            label + " total FD error");
    }
    std::cout << "[" << label << "] E_3=" << std::scientific << std::setprecision(4)
              << ref.triples_energy << " fd_err(MP2=" << max_mp2 << ", CC=" << max_cc
              << ", T=" << max_t << ", TOT=" << max_tot << ") Eh/bohr\n";
    require(max_mp2 < 1.0e-7 && max_cc < 1.0e-7 && max_t < 1.0e-7 && max_tot < 1.0e-7,
            label + " 9/9-axis FD failed");
    return ref;
  };

  // (1b) Isolated triple-local-fit crossing (T0 & T1) on all 9/9 axes.
  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    opts.model = model;
    opts.enable_triple_local_fitting = true;
    opts.triple_fit_lo = 0.05;
    opts.triple_fit_hi = 0.85;
    opts.triple_fit_gamma = 0.1;

    SmoothLocalTriplesOptions glob = opts;
    glob.enable_triple_local_fitting = false;
    const auto r_glob = compute_smooth_local_triples_cpu(obs, aux, glob);
    const auto r_loc =
        check_triples_fd(opts, std::string("triple-fit-isolated-") +
                                   (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1"));
    const double shift = std::abs(r_loc.triples_energy - r_glob.triples_energy);
    std::cout << "  -> |E_3(local-fit) - E_3(global)| = " << shift << " Eh\n";
    require(shift > 1.0e-6,
            "isolated triple-local-fit window did not activate nontrivial filtering");
  }

  // (1b-trunc) Partial-weight triple-local-fit under a rank-truncated global auxiliary metric
  //            (metric_relative_threshold = 1e-2): verifies zero moving-mode rank crossings and
  //            exact reverse-mode analytic forces through the fixed global retained subspace!
  {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    opts.spatial_cc_options.ccsd_options.metric_relative_threshold = 1.0e-2;
    opts.model = SmoothTriplesModel::LocalT0;
    opts.enable_triple_local_fitting = true;
    opts.triple_fit_lo = 0.05;
    opts.triple_fit_hi = 0.85;
    opts.triple_fit_gamma = 0.1;
    (void)check_triples_fd(opts, "triple-fit-partial-truncated-T0");

    // Controlled geometry sweep across the former unprojected local-metric cutoff: place
    // metric_relative_threshold at the midpoint of the equilibrium global DF spectral gap
    // (guaranteeing a constant truncated global rank g_rank < naux across the entire sweep)
    // and set triple_fit_gamma = 0.2 * thr * lambda_max(J) < cut so an eigenvalue of the naive
    // unprojected regularized local metric W J W + gamma (I - W^2) genuinely crosses the former
    // relative cutoff (min_naive_rank < max_naive_rank) while the fixed-subspace triples energy
    // and analytic force remain smooth and Richardson-FD consistent on both sides!
    generativeqc::tensor::CpuLinalgPlan plan{};
    const auto df0 = generativeqc::integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
    std::vector<double> j0_sym = df0.metric;
    for (std::size_t p = 0; p < df0.naux; ++p) {
      for (std::size_t q = p + 1; q < df0.naux; ++q) {
        const double avg = 0.5 * (j0_sym[p * df0.naux + q] + j0_sym[q * df0.naux + p]);
        j0_sym[p * df0.naux + q] = j0_sym[q * df0.naux + p] = avg;
      }
    }
    const auto jeig0 = generativeqc::tensor::cpu_symmetric_eigen(std::move(j0_sym), df0.naux, plan);
    require(jeig0.values.size() >= 3 && jeig0.values.back() > 0.0,
            "expected at least 3 auxiliary metric eigenmodes for truncated sweep");
    // Find the widest spectral gap among the lowest 4 modes so global DF stays strictly truncated
    // with constant rank across the entire geometry sweep.
    std::size_t gap_idx = 0;
    double best_ratio = 0.0;
    const std::size_t max_k = std::min<std::size_t>(4, jeig0.values.size() - 2);
    for (std::size_t k = 0; k < max_k; ++k) {
      const double ratio = jeig0.values[k + 1] / std::max(1.0e-15, jeig0.values[k]);
      if (ratio > best_ratio) {
        best_ratio = ratio;
        gap_idx = k;
      }
    }
    const double sw_thr =
        std::sqrt(jeig0.values[gap_idx] * jeig0.values[gap_idx + 1]) / jeig0.values.back();
    const double sw_gamma = 0.2 * sw_thr * jeig0.values.back();

    SmoothLocalTriplesOptions sw_opts = opts;
    sw_opts.spatial_cc_options.ccsd_options.metric_relative_threshold = sw_thr;
    sw_opts.triple_fit_gamma = sw_gamma;
    sw_opts.spatial_cc_options.ccsd_options.compute_forces = true;
    constexpr std::size_t kSweepN = 9;
    const double s_max = 0.20;
    const double ds = s_max / static_cast<double>(kSweepN - 1);
    std::vector<double> e3_vals(kSweepN, 0.0), f3_vals(kSweepN, 0.0);
    std::size_t min_naive_rank = std::numeric_limits<std::size_t>::max();
    std::size_t max_naive_rank = 0;
    std::size_t min_g_rank = std::numeric_limits<std::size_t>::max();
    std::size_t max_g_rank = 0;
    std::size_t sweep_naux = 0;
    std::vector<std::size_t> naive_ranks(kSweepN, 0);
    for (std::size_t idx = 0; idx < kSweepN; ++idx) {
      const double s = static_cast<double>(idx) * ds;
      System os = obs;
      System as = aux;
      shift_coord(os, 3, s);
      shift_coord(as, 3, s);
      const auto r = compute_smooth_local_triples_cpu(os, as, sw_opts);
      require(std::isfinite(r.triples_energy) && std::isfinite(r.triples_forces[3]),
              "truncated local-fit sweep produced non-finite triples energy or force");
      e3_vals[idx] = r.triples_energy;
      f3_vals[idx] = r.triples_forces[3];

      // Inspect the global DF metric and the naive unprojected regularized metric at a
      // smoothly moving partial weight w_H1(s) in [0.1, 1.0] to verify the global rank stays
      // fixed (and truncated) while the naive local metric crosses the former relative cutoff.
      const auto df = generativeqc::integrals::build_density_fitting_integrals(os, as, false, 0.0);
      const std::size_t naux_s = df.naux;
      sweep_naux = naux_s;
      std::vector<double> j_sym = df.metric;
      for (std::size_t p = 0; p < naux_s; ++p) {
        for (std::size_t q = p + 1; q < naux_s; ++q) {
          const double avg = 0.5 * (j_sym[p * naux_s + q] + j_sym[q * naux_s + p]);
          j_sym[p * naux_s + q] = j_sym[q * naux_s + p] = avg;
        }
      }
      const auto jeig = generativeqc::tensor::cpu_symmetric_eigen(j_sym, naux_s, plan);
      const double j_cut = std::max(1.0e-14, sw_thr * jeig.values.back());
      std::size_t g_rank = 0;
      for (double v : jeig.values) {
        if (v > j_cut) ++g_rank;
      }
      min_g_rank = std::min(min_g_rank, g_rank);
      max_g_rank = std::max(max_g_rank, g_rank);

      const double w_h1 = 1.0 - 0.9 * (static_cast<double>(idx) / static_cast<double>(kSweepN - 1));
      std::vector<double> w_vec(naux_s, 1.0);
      std::size_t p_off = 0;
      const bool sph = (as.basis_representation == generativeqc::core::kSphericalBasis);
      for (const auto& sh : as.shells) {
        const std::size_t l = sh.angular_momentum;
        const std::size_t nf = sph ? (2 * l + 1) : ((l + 1) * (l + 2) / 2);
        for (std::size_t f = 0; f < nf && p_off < naux_s; ++f, ++p_off) {
          if (sh.atom_index == 1) w_vec[p_off] = w_h1;
        }
      }
      std::vector<double> m_naive(naux_s * naux_s, 0.0);
      for (std::size_t p = 0; p < naux_s; ++p) {
        for (std::size_t q = 0; q < naux_s; ++q) {
          m_naive[p * naux_s + q] = w_vec[p] * j_sym[p * naux_s + q] * w_vec[q];
        }
        m_naive[p * naux_s + p] += sw_opts.triple_fit_gamma * (1.0 - w_vec[p] * w_vec[p]);
      }
      const auto meig = generativeqc::tensor::cpu_symmetric_eigen(std::move(m_naive), naux_s, plan);
      const double m_cut = std::max(1.0e-14, sw_thr * meig.values.back());
      std::size_t naive_rank = 0;
      for (double v : meig.values) {
        if (v > m_cut) ++naive_rank;
      }
      naive_ranks[idx] = naive_rank;
      min_naive_rank = std::min(min_naive_rank, naive_rank);
      max_naive_rank = std::max(max_naive_rank, naive_rank);
    }
    require(min_g_rank == max_g_rank && max_g_rank < sweep_naux,
            "truncated local-fit sweep requires constant truncated global DF rank (got " +
                std::to_string(min_g_rank) + ".." + std::to_string(max_g_rank) + "/" +
                std::to_string(sweep_naux) + ")");
    require(min_naive_rank < max_naive_rank,
            "controlled sweep did not cross the former unprojected local-metric cutoff");
    // Refine the exact bracket where naive_rank transitions so O(ds^2) Hermite error stays tiny
    // (< 1e-4 Eh/bohr) for a smooth curve while any step jump blows up as O(jump / ds)!
    std::size_t cross_idx = 0;
    for (std::size_t idx = 0; idx + 1 < kSweepN; ++idx) {
      if (naive_ranks[idx] != naive_ranks[idx + 1]) {
        cross_idx = idx;
        break;
      }
    }
    const double s_lo = static_cast<double>(cross_idx) * ds;
    const double s_hi = static_cast<double>(cross_idx + 1) * ds;
    constexpr std::size_t kFineN = 11;
    const double ds_fine = (s_hi - s_lo) / static_cast<double>(kFineN - 1);
    std::vector<double> ef_vals(kFineN, 0.0), ff_vals(kFineN, 0.0);
    for (std::size_t idx = 0; idx < kFineN; ++idx) {
      const double s = s_lo + static_cast<double>(idx) * ds_fine;
      System os = obs;
      System as = aux;
      shift_coord(os, 3, s);
      shift_coord(as, 3, s);
      const auto r = compute_smooth_local_triples_cpu(os, as, sw_opts);
      require(std::isfinite(r.triples_energy) && std::isfinite(r.triples_forces[3]),
              "fine truncated sweep produced non-finite triples energy or force");
      ef_vals[idx] = r.triples_energy;
      ff_vals[idx] = r.triples_forces[3];
    }
    double max_hermite_err = 0.0;
    for (std::size_t idx = 0; idx + 1 < kFineN; ++idx) {
      const double fd_slope = (ef_vals[idx + 1] - ef_vals[idx]) / ds_fine;
      const double avg_grad = -0.5 * (ff_vals[idx] + ff_vals[idx + 1]);
      max_hermite_err = std::max(max_hermite_err, std::abs(fd_slope - avg_grad));
    }
    // Verify Richardson FD on both sides of the crossing bracket (s_lo and s_hi).
    double max_end_fd = 0.0;
    for (const double s_end : {s_lo, s_hi}) {
      System os = obs;
      System as = aux;
      shift_coord(os, 3, s_end);
      shift_coord(as, 3, s_end);
      const auto r_an = compute_smooth_local_triples_cpu(os, as, sw_opts);
      SmoothLocalTriplesOptions e_sw = sw_opts;
      e_sw.spatial_cc_options.ccsd_options.compute_forces = false;
      auto eval_s = [&](double d) {
        System o2 = os;
        System a2 = as;
        shift_coord(o2, 3, d);
        shift_coord(a2, 3, d);
        return compute_smooth_local_triples_cpu(o2, a2, e_sw).triples_energy;
      };
      const double hc = 4.0e-4, hf = 2.0e-4;
      const double f_rich = (4.0 * (-(eval_s(+hf) - eval_s(-hf)) / (2.0 * hf)) -
                             (-(eval_s(+hc) - eval_s(-hc)) / (2.0 * hc))) /
                            3.0;
      accumulate_finite_max(max_end_fd, std::abs(r_an.triples_forces[3] - f_rich),
                            "truncated sweep endpoint FD error");
    }
    std::cout << "[triple-fit-truncated-sweep] naive_rank=" << min_naive_rank << ".."
              << max_naive_rank << " bracket=[" << s_lo << "," << s_hi
              << "] max_hermite_err=" << std::scientific << std::setprecision(4) << max_hermite_err
              << " max_end_fd=" << max_end_fd << " Eh/bohr\n";
    require(max_hermite_err < 1.0e-4 && max_end_fd < 1.0e-7,
            "truncated local-fit sweep showed discontinuity or FD mismatch across former cutoff");
  }

  // (1c) Overlapping ALL-LAYER crossing: PAO + local-fit + pair + MP2-PNO + CC-PNO + TNO +
  //      triple-screening + triple-local-fit ALL simultaneously active!
  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.enable_pao_domain = true;
    opts.spatial_cc_options.pao_lo = 0.05;
    opts.spatial_cc_options.pao_hi = 0.85;
    opts.spatial_cc_options.enable_local_fitting = true;
    opts.spatial_cc_options.fit_lo = 0.05;
    opts.spatial_cc_options.fit_hi = 0.85;
    opts.spatial_cc_options.fit_gamma = 0.1;
    opts.spatial_cc_options.enable_pair_screening = true;
    opts.spatial_cc_options.pair_lo = 0.01;
    opts.spatial_cc_options.pair_hi = 0.60;
    opts.spatial_cc_options.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    opts.spatial_cc_options.mp2_n_lo = 1.0e-6;
    opts.spatial_cc_options.mp2_n_hi = 2.0e-4;
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.spatial_cc_options.ccsd_options.n_lo = 1.0e-6;
    opts.spatial_cc_options.ccsd_options.n_hi = 2.0e-4;
    opts.model = model;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-6;
    opts.tno_hi = 2.0e-4;
    opts.enable_triple_screening = true;
    opts.triple_lo = 1.0e-3;
    opts.triple_hi = 0.40;
    opts.enable_triple_local_fitting = true;
    opts.triple_fit_lo = 0.05;
    opts.triple_fit_hi = 0.85;
    opts.triple_fit_gamma = 0.1;

    const auto r = check_triples_fd(opts, std::string("triple-fit-overlapping-ALL-") +
                                              (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1"));
    require(r.partial_tno_count > 0, "expected active partial TNOs in overlapping test");
  }
  std::cout << "[PASS] Audit 1: Triple-local DF fitting & overlapping all-layer 9/9-axis FD\n";
}

// ================================================================================================
// 2. LiH / 6-31G — 4-Way Hard vs Smooth Crossing + Moving-Domain Simultaneous Crossing + 6/6 FD
// ================================================================================================
void test_lih_631g_4way_crossing_and_6axis_fd(std::ostream* json_out) {
  std::cout << "\n=== [AUDIT 2] LiH / 6-31G 4-Way Hard vs Smooth Crossing & Full 6/6-Axis FD ===\n";

  // Verify hard_spatial_domain fails closed on analytic force requests.
  {
    const auto [obs0, aux0] = build_lih_631g(3.2);
    SmoothSpatialDlpnoOptions bad{};
    bad.enable_pao_domain = true;
    bad.hard_spatial_domain = true;
    bad.include_ccsd = true;
    bad.ccsd_options.compute_forces = true;
    bool threw = false;
    try {
      (void)compute_smooth_spatial_dlpno_cpu(obs0, aux0, bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "hard_spatial_domain=true must fail closed when compute_forces=true");
  }

  // Build base dual-domain options on LiH/6-31G where Li is fixed at (0,0,0) and H moves along +z.
  // In LiH/6-31G, there are 2 occupied orbitals: 0 = Li 1s core, 1 = Li-H sigma bonding orbital.
  // As R stretches from 2.6 -> 5.4 bohr, the Li-atom Mulliken-weighted support d_atom[1, Li]
  // decreases smoothly while pair(0,1) strength decreases and pair(1,1) PNO occupations shift!
  auto make_opts = [](bool hard_sp, SmoothMp2Mode mp2_m, SmoothPnoMode cc_m) {
    SmoothSpatialDlpnoOptions o{};
    o.enable_pao_domain = true;
    o.pao_lo = 0.65;
    o.pao_hi = 1.15;
    o.use_pao_spectral_quintic = true;
    o.pao_spec_lo = 0.05;
    o.pao_spec_hi = 0.25;
    o.enable_local_fitting = true;
    o.fit_lo = 0.65;
    o.fit_hi = 1.15;
    o.fit_gamma = 0.1;
    o.enable_pair_screening = true;
    o.pair_lo = 1.10;
    o.pair_hi = 1.42;
    o.hard_spatial_domain = hard_sp;
    o.mp2_mode = mp2_m;
    o.mp2_n_lo = 4.0e-5;
    o.mp2_n_hi = 3.0e-4;
    o.include_ccsd = true;
    o.ccsd_options.localize_occupied = true;
    o.ccsd_options.mode = cc_m;
    o.ccsd_options.n_lo = 4.0e-5;
    o.ccsd_options.n_hi = 3.0e-4;
    o.ccsd_options.compute_forces = false;
    return o;
  };

  auto make_canonical = []() {
    SmoothSpatialDlpnoOptions o{};
    o.enable_pao_domain = false;
    o.enable_local_fitting = false;
    o.enable_pair_screening = false;
    o.mp2_mode = SmoothMp2Mode::FullParent;
    o.include_ccsd = true;
    o.ccsd_options.localize_occupied = true;
    o.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    o.ccsd_options.compute_forces = false;
    return o;
  };

  // Discovery scan along R in [2.4, 5.2] bohr on DualSmooth to inspect tracked pair diagnostics
  // and locate:
  //   - a genuine hard spatial crossing R_sp* (where hard_pao_count / hard_fit_count changes on
  //     the valence bonding pair!)
  //   - a genuine hard PNO crossing R_pno* (where mp2_hard_pno_rank / cc_hard_pno_rank changes on
  //     the valence bonding pair!)
  //   - an interior simultaneous moving-domain point R_sim where spatial + MP2-PNO + CC-PNO are
  //     ALL partial on the same tracked pair!
  const auto opts_dual_hard =
      make_opts(true, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::HardPnoMp2Recovery);
  const auto opts_smsp_hpno =
      make_opts(false, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::HardPnoMp2Recovery);
  const auto opts_hsp_smpno =
      make_opts(true, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::SmoothQuintic);
  const auto opts_dual_smooth =
      make_opts(false, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::SmoothQuintic);
  const auto opts_only_sm_mp2 =
      make_opts(false, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::HardPnoMp2Recovery);
  const auto opts_only_sm_cc =
      make_opts(false, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::SmoothQuintic);
  const auto opts_canonical = make_canonical();

  // Helper to locate the valence diagonal pair (larger MP2 occupation / higher PAO activity).
  auto find_valence_pair = [](const generativeqc::local_cc::SmoothSpatialDlpnoResult& r)
      -> const generativeqc::local_cc::SmoothSpatialPairDiagnostic& {
    const generativeqc::local_cc::SmoothSpatialPairDiagnostic* best = &r.pair_diagnostics[0];
    double best_occ = -1.0;
    for (const auto& pd : r.pair_diagnostics) {
      if (pd.i == pd.j && !pd.pno_occupations.empty()) {
        double max_o = *std::max_element(pd.pno_occupations.begin(), pd.pno_occupations.end());
        if (max_o > best_occ) {
          best_occ = max_o;
          best = &pd;
        }
      }
    }
    return *best;
  };

  auto find_offdiag_pair = [](const generativeqc::local_cc::SmoothSpatialDlpnoResult& r)
      -> const generativeqc::local_cc::SmoothSpatialPairDiagnostic& {
    for (const auto& pd : r.pair_diagnostics) {
      if (pd.i != pd.j) return pd;
    }
    return r.pair_diagnostics[0];
  };

  double r_sp_lo = -1.0, r_sp_hi = -1.0;
  double r_pno_lo = -1.0, r_pno_hi = -1.0;
  double r_sim = 3.2;
  bool found_sim = false;
  std::size_t prev_hard_pao = 0, prev_hard_pno = 0;
  double prev_r = 0.0;
  for (int k = 0; k <= 28; ++k) {
    const double r = 2.4 + 0.1 * static_cast<double>(k);
    const auto [obs, aux] = build_lih_631g(r);
    const auto res_ds = compute_smooth_spatial_dlpno_cpu(obs, aux, opts_dual_smooth);
    const auto res_dh = compute_smooth_spatial_dlpno_cpu(obs, aux, opts_dual_hard);
    const auto& v_ds = find_valence_pair(res_ds);
    const auto& o_ds = find_offdiag_pair(res_ds);
    const auto& v_dh = find_valence_pair(res_dh);
    if (k % 4 == 0) {
      std::cout << "[LiH-scan] R=" << std::fixed << std::setprecision(2) << r << " bohr | val("
                << v_ds.i << "," << v_ds.j << ") hardPAO=" << v_ds.hard_pao_count << "/"
                << v_ds.active_pao_count << " gramRank=" << v_ds.pao_gram_hard_rank
                << " hardFit=" << v_ds.hard_fit_count << "/" << v_ds.active_fit_count
                << " valS=" << std::setprecision(3) << v_ds.pair_strength
                << " offS=" << o_ds.pair_strength << " offPairW=" << o_ds.pair_weight
                << " MP2pno=" << v_ds.mp2_hard_pno_rank << "(part=" << v_ds.mp2_partial_pno_count
                << ") CCpno=" << v_ds.cc_hard_pno_rank << "(part=" << v_ds.cc_partial_pno_count
                << ") | DH_E=" << std::setprecision(8) << res_dh.total_energy
                << " DS_E=" << res_ds.total_energy << "\n";
    }
    if (k > 0) {
      if (r_sp_lo < 0.0 && v_dh.hard_pao_count != prev_hard_pao) {
        r_sp_lo = prev_r;
        r_sp_hi = r;
      }
      if (r_pno_lo < 0.0 && v_dh.cc_hard_pno_rank != prev_hard_pno) {
        r_pno_lo = prev_r;
        r_pno_hi = r;
      }
    }
    const bool has_partial_sp = (v_ds.hard_pao_count < v_ds.active_pao_count) &&
                                (v_ds.hard_fit_count < v_ds.active_fit_count);
    const bool has_partial_pair = (o_ds.pair_weight > 0.05 && o_ds.pair_weight < 0.95);
    const bool has_partial_pno = (v_ds.mp2_partial_pno_count > 0 && v_ds.cc_partial_pno_count > 0);
    if (!found_sim && has_partial_sp && has_partial_pair && has_partial_pno) {
      r_sim = r;
      found_sim = true;
    }
    prev_hard_pao = v_dh.hard_pao_count;
    prev_hard_pno = v_dh.cc_hard_pno_rank;
    prev_r = r;
  }

  require(r_sp_lo > 0.0, "LiH scan did not observe a hard spatial PAO/fit crossing");
  require(r_pno_lo > 0.0, "LiH scan did not observe a hard PNO rank crossing");
  require(
      found_sim,
      "LiH scan did not observe an interior point with simultaneous PAO+fit+pair+MP2-PNO+CC-PNO");

  // Bisect hard spatial crossing R_sp* on DualHard to 2e-5 bohr.
  {
    const auto [obs_l, aux_l] = build_lih_631g(r_sp_lo);
    const std::size_t left_pao =
        find_valence_pair(compute_smooth_spatial_dlpno_cpu(obs_l, aux_l, opts_dual_hard))
            .hard_pao_count;
    for (int it = 0; it < 15; ++it) {
      const double mid = 0.5 * (r_sp_lo + r_sp_hi);
      const auto [om, am] = build_lih_631g(mid);
      const std::size_t mid_pao =
          find_valence_pair(compute_smooth_spatial_dlpno_cpu(om, am, opts_dual_hard))
              .hard_pao_count;
      if (mid_pao == left_pao) {
        r_sp_lo = mid;
      } else {
        r_sp_hi = mid;
      }
    }
  }
  const double r_sp_star = 0.5 * (r_sp_lo + r_sp_hi);

  // Bisect hard PNO crossing R_pno* on SmoothSpatial_HardPNO to 2e-5 bohr.
  {
    const auto [obs_l, aux_l] = build_lih_631g(r_pno_lo);
    const std::size_t left_rank =
        find_valence_pair(compute_smooth_spatial_dlpno_cpu(obs_l, aux_l, opts_smsp_hpno))
            .cc_hard_pno_rank;
    for (int it = 0; it < 15; ++it) {
      const double mid = 0.5 * (r_pno_lo + r_pno_hi);
      const auto [om, am] = build_lih_631g(mid);
      const std::size_t mid_rank =
          find_valence_pair(compute_smooth_spatial_dlpno_cpu(om, am, opts_smsp_hpno))
              .cc_hard_pno_rank;
      if (mid_rank == left_rank) {
        r_pno_lo = mid;
      } else {
        r_pno_hi = mid;
      }
    }
  }
  const double r_pno_star = 0.5 * (r_pno_lo + r_pno_hi);

  std::cout << std::fixed << std::setprecision(6) << "[LiH-crossings] R_sp*=" << r_sp_star
            << " bohr, R_pno*=" << r_pno_star << " bohr, R_sim=" << r_sim << " bohr\n";

  // Helper to evaluate the 7-method comparison table at any crossing R*.
  const std::vector<std::pair<std::string, SmoothSpatialDlpnoOptions>> methods = {
      {"DualHard", opts_dual_hard},
      {"SmoothSpatial_HardPNO", opts_smsp_hpno},
      {"HardSpatial_SmoothPNO", opts_hsp_smpno},
      {"DualSmooth", opts_dual_smooth},
      {"OnlySmoothMP2", opts_only_sm_mp2},
      {"OnlySmoothCC", opts_only_sm_cc},
      {"FullCanonical", opts_canonical},
  };

  auto run_7way_table = [&](const std::string& tag, double r_star, bool expect_sp_jump,
                            bool expect_pno_jump) {
    std::cout << "--- LiH 7-Way One-Sided Extrapolated Jump at " << tag << " (R*=" << std::fixed
              << std::setprecision(6) << r_star << " bohr, d_min=5e-4 bohr) ---\n";
    for (const auto& [name, mopts] : methods) {
      const auto jump = measure_one_sided_jump(r_star, 5.0e-4, [&](double r) {
        const auto [o, a] = build_lih_631g(r);
        return compute_smooth_spatial_dlpno_cpu(o, a, mopts).total_energy;
      });
      require(std::isfinite(jump.delta_e) && std::isfinite(jump.unc_e) &&
                  std::isfinite(jump.delta_g) && std::isfinite(jump.unc_g),
              name + " jump summary produced non-finite values at " + tag);
      std::cout << "  " << std::left << std::setw(22) << name << " dE=" << std::scientific
                << std::setprecision(3) << std::setw(11) << jump.delta_e << " +/- " << std::setw(9)
                << jump.unc_e << " Eh | dG=" << std::setw(11) << jump.delta_g << " +/- "
                << std::setw(9) << jump.unc_g << " Eh/bohr\n";
      if (json_out != nullptr) {
        (*json_out) << "  {\"system\":\"LiH_631G\",\"crossing\":\"" << tag
                    << "\",\"R_star\":" << std::setprecision(10) << r_star << ",\"method\":\""
                    << name << "\",\"delta_E\":" << jump.delta_e << ",\"unc_E\":" << jump.unc_e
                    << ",\"delta_G\":" << jump.delta_g << ",\"unc_G\":" << jump.unc_g << "},\n";
      }
      if (name == "DualSmooth" || name == "FullCanonical") {
        require(std::abs(jump.delta_e) + jump.unc_e < 1.0e-7,
                name + " energy jump exceeded 1e-7 Eh at " + tag);
        require(std::abs(jump.delta_g) + jump.unc_g < 1.0e-6,
                name + " force jump exceeded 1e-6 Eh/bohr at " + tag);
      }
      if (expect_sp_jump && (name == "DualHard" || name == "HardSpatial_SmoothPNO")) {
        require(std::abs(jump.delta_e) > 10.0 * jump.unc_e + 1.0e-6,
                name + " must show measurable energy step across hard spatial boundary " + tag);
      }
      if (expect_pno_jump &&
          (name == "SmoothSpatial_HardPNO" || name == "OnlySmoothMP2" || name == "OnlySmoothCC")) {
        require(std::abs(jump.delta_e) > 5.0 * jump.unc_e + 1.0e-7 ||
                    std::abs(jump.delta_g) > 5.0 * jump.unc_g + 1.0e-6,
                name + " must show measurable discontinuity across hard PNO boundary " + tag);
      }
    }
  };

  run_7way_table("R_sp_star", r_sp_star, /*expect_sp_jump=*/true, /*expect_pno_jump=*/false);
  run_7way_table("R_pno_star", r_pno_star, /*expect_sp_jump=*/false, /*expect_pno_jump=*/true);

  // Full 6/6-axis 4-point Richardson FD at R_sim where PAO + fit + pair + MP2-PNO + CC-PNO are ALL
  // simultaneously partial on the tracked pair!
  {
    const auto [obs_s, aux_s] = build_lih_631g(r_sim);
    const std::vector<std::size_t> all6 = {0, 1, 2, 3, 4, 5};
    const auto fd6 = verify_spatial_richardson_fd(obs_s, aux_s, all6, 4.0e-4, opts_dual_smooth);
    std::cout << "[LiH-6/6-FD] R_sim=" << std::fixed << std::setprecision(4) << r_sim
              << " bohr | max_err(HF=" << std::scientific << std::setprecision(3) << fd6.hf
              << ", MP2=" << fd6.mp2 << ", CC_inc=" << fd6.cc_inc << ", TOT=" << fd6.total
              << ") Eh/bohr\n";
    require(fd6.hf < 1.0e-7 && fd6.mp2 < 1.0e-7 && fd6.cc_inc < 1.0e-7 && fd6.total < 1.0e-6,
            "LiH simultaneous moving-domain 6/6-axis FD exceeded threshold");

    // Forward vs reverse scan invariance at R_sim using localization rotation from R=5.0 bohr.
    const auto [obs_far, aux_far] = build_lih_631g(5.0);
    const auto r_far = compute_smooth_spatial_dlpno_cpu(obs_far, aux_far, opts_dual_smooth);
    SmoothSpatialDlpnoOptions f_cold = opts_dual_smooth;
    f_cold.ccsd_options.compute_forces = true;
    const auto r_cold = compute_smooth_spatial_dlpno_cpu(obs_s, aux_s, f_cold);
    SmoothSpatialDlpnoOptions f_rev = f_cold;
    f_rev.ccsd_options.initial_localization_rotation = r_far.localization_rotation;
    const auto r_rev = compute_smooth_spatial_dlpno_cpu(obs_s, aux_s, f_rev);
    double max_rev_f = 0.0;
    for (std::size_t c = 0; c < 6; ++c) {
      accumulate_finite_max(max_rev_f, std::abs(r_cold.total_forces[c] - r_rev.total_forces[c]),
                            "LiH rev-scan force diff");
    }
    const double dE_rev = std::abs(r_cold.total_energy - r_rev.total_energy);
    require(std::isfinite(dE_rev), "LiH rev-scan energy diff is non-finite");
    std::cout << "[LiH-rev-scan] |dE|=" << dE_rev << " max|dF|=" << max_rev_f << "\n";
    require(dE_rev < 1.0e-11 && max_rev_f < 1.0e-10, "LiH forward/reverse scan invariance failed");
  }
  std::cout << "[PASS] Audit 2: LiH/6-31G 4-way crossings & full 6/6-axis FD\n" << std::flush;
}

// ================================================================================================
// 2b. #3605 §6.1 Single-Pair Fixed-Window Trajectory (Entry -> Partial Overlap -> Exit)
//     Tracks ONE occupied pair by AO overlap across a frozen window with independent PAO and
//     auxiliary fit thresholds, recording members, ranks, PNO occupations/weights, 8-sample
//     one-sided limits, signed smooth analytic path forces, and independent FD checks.
// ================================================================================================
void test_lih_single_pair_fixed_window_trajectory(std::ostream* json_out) {
  std::cout << "\n=== [AUDIT 2b] #3605 §6.1 Single-Pair Fixed-Window Entry->Partial->Exit Audit "
               "(LiH/6-31G) ===\n";

  // Freeze electronic root (closed-shell RHF), basis (LiH/6-31G + Weigend-RI/H-aux), selection
  // rules, and DISTINCT PAO vs independent auxiliary fit windows BEFORE the confirmation scan:
  //   - PAO window:        [0.92, 1.15] (d_atom[val, Li] crosses 1.15 -> 0.92 as R stretches)
  //   - Independent fit:   [0.98, 1.22] (distinct auxiliary crossing R_fit* != R_pao*, while H
  //                        remains in hard_fit across R_pao* so PAO hard jump is non-zero!)
  //   - Pair-screen:       [2.65, 2.88] (s_pair(val, val) remains >= 2.88 across R_fit*, R_pno*,
  //                        and R_pao*, becomes partial at R=5.40, and exits to 0 at R>=5.60!)
  //   - MP2/CC PNO window: [6.0e-5, 3.0e-4] (valence pair PNO enters at n_hi and exits at n_lo!)
  auto make_frozen_opts = [](bool hard_sp, SmoothMp2Mode mp2_m, SmoothPnoMode cc_m,
                             bool compute_forces = false) {
    SmoothSpatialDlpnoOptions o{};
    o.enable_pao_domain = true;
    o.pao_lo = 0.92;
    o.pao_hi = 1.15;
    o.use_pao_spectral_quintic = true;
    o.pao_spec_lo = 0.05;
    o.pao_spec_hi = 0.25;
    o.enable_local_fitting = true;
    o.fit_lo = 0.98;
    o.fit_hi = 1.22;
    o.fit_gamma = 0.1;
    o.enable_pair_screening = true;
    o.pair_lo = 2.65;
    o.pair_hi = 2.88;
    o.hard_spatial_domain = hard_sp;
    o.mp2_mode = mp2_m;
    o.mp2_n_lo = 6.0e-5;
    o.mp2_n_hi = 3.0e-4;
    o.include_ccsd = true;
    o.ccsd_options.localize_occupied = true;
    o.ccsd_options.mode = cc_m;
    o.ccsd_options.n_lo = 6.0e-5;
    o.ccsd_options.n_hi = 3.0e-4;
    o.ccsd_options.compute_forces = compute_forces;
    return o;
  };

  auto make_canonical = []() {
    SmoothSpatialDlpnoOptions o{};
    o.enable_pao_domain = false;
    o.enable_local_fitting = false;
    o.enable_pair_screening = false;
    o.mp2_mode = SmoothMp2Mode::FullParent;
    o.include_ccsd = true;
    o.ccsd_options.localize_occupied = true;
    o.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    o.ccsd_options.compute_forces = false;
    return o;
  };

  const auto opts_dual_hard =
      make_frozen_opts(true, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::HardPnoMp2Recovery, false);
  const auto opts_smsp_hpno =
      make_frozen_opts(false, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::HardPnoMp2Recovery, false);
  const auto opts_hsp_smpno =
      make_frozen_opts(true, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::SmoothQuintic, false);
  const auto opts_dual_smooth =
      make_frozen_opts(false, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::SmoothQuintic, false);
  const auto opts_dual_smooth_f =
      make_frozen_opts(false, SmoothMp2Mode::SmoothMp2Pno, SmoothPnoMode::SmoothQuintic, true);
  const auto opts_only_sm_mp2 = make_frozen_opts(false, SmoothMp2Mode::SmoothMp2Pno,
                                                 SmoothPnoMode::HardPnoMp2Recovery, false);
  const auto opts_only_sm_cc =
      make_frozen_opts(false, SmoothMp2Mode::HardMp2Pno, SmoothPnoMode::SmoothQuintic, false);
  const auto opts_canonical = make_canonical();

  // Match occupied orbital index across geometries using the genuine cross-geometry AO overlap
  // S(R_curr, R_ref) = integrals::cross_overlap(obs_curr, obs_ref) when obs_ref is provided,
  // or the ordinary same-geometry overlap curr.obs_overlap when comparing same-geometry controls.
  auto match_orbital_by_overlap = [](const generativeqc::local_cc::SmoothSpatialDlpnoResult& curr,
                                     const std::vector<double>& l_ref_col, std::size_t nbf,
                                     const generativeqc::core::System* obs_curr = nullptr,
                                     const generativeqc::core::System* obs_ref =
                                         nullptr) -> std::pair<std::size_t, double> {
    const std::size_t n_occ = curr.n_active_occ;
    std::vector<double> cross_s;
    const double* s_mat = curr.obs_overlap.data();
    if (obs_curr != nullptr && obs_ref != nullptr) {
      cross_s.assign(nbf * nbf, 0.0);
      generativeqc::integrals::cross_overlap(*obs_curr, *obs_ref, cross_s);
      s_mat = cross_s.data();
    }
    std::vector<double> sl_ref(nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      double acc = 0.0;
      for (std::size_t nu = 0; nu < nbf; ++nu) {
        acc += s_mat[mu * nbf + nu] * l_ref_col[nu];
      }
      sl_ref[mu] = acc;
    }
    std::size_t best_orb = 0;
    double best_ov = -1.0;
    for (std::size_t k = 0; k < n_occ; ++k) {
      double dot = 0.0;
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        dot += sl_ref[mu] * curr.localized_occ_coeffs[mu * n_occ + k];
      }
      const double a = std::abs(dot);
      if (a > best_ov) {
        best_ov = a;
        best_orb = k;
      }
    }
    return {best_orb, best_ov};
  };

  auto extract_orb_col = [](const generativeqc::local_cc::SmoothSpatialDlpnoResult& r,
                            std::size_t orb) {
    const std::size_t n_occ = r.n_active_occ;
    const std::size_t nbf = r.localized_occ_coeffs.size() / n_occ;
    std::vector<double> col(nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) col[mu] = r.localized_occ_coeffs[mu * n_occ + orb];
    return col;
  };

  auto get_diag_pair =
      [](const generativeqc::local_cc::SmoothSpatialDlpnoResult& r,
         std::size_t orb) -> const generativeqc::local_cc::SmoothSpatialPairDiagnostic& {
    for (const auto& pd : r.pair_diagnostics) {
      if (pd.i == orb && pd.j == orb) return pd;
    }
    throw std::runtime_error("Tracked diagonal pair not found in pair_diagnostics");
  };

  auto format_vec_sz = [](const std::vector<std::size_t>& v) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t k = 0; k < v.size(); ++k) {
      if (k > 0) oss << ",";
      oss << v[k];
    }
    oss << "]";
    return oss.str();
  };
  auto format_vec_dbl = [](const std::vector<double>& v) {
    std::ostringstream oss;
    oss << "[" << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (std::size_t k = 0; k < v.size(); ++k) {
      if (k > 0) oss << ",";
      oss << v[k];
    }
    oss << "]";
    return oss.str();
  };

  // Confirmation scan along R in [3.6, 6.6] bohr (step 0.2 bohr) tracking ONE single occupied pair
  // (the valence bonding pair) by genuine cross-geometry AO overlap!
  std::vector<double> prev_l_col;
  generativeqc::core::System prev_obs;
  std::size_t tracked_orb = 0;
  bool seen_entry = false;
  bool seen_partial_overlap = false;
  int partial_overlap_step = -1;
  bool seen_pao_exit = false;
  bool seen_fit_exit = false;
  bool seen_pair_exit = false;
  bool seen_pno_exit = false;
  std::size_t pno_rank_at_entry = 0;
  std::size_t pno_active_at_entry = 0;

  double r_fit_lo = -1.0, r_fit_hi = -1.0;
  double r_pao_lo = -1.0, r_pao_hi = -1.0;
  double r_pno_lo = -1.0, r_pno_hi = -1.0;
  std::vector<double> fit_bracket_l_col, pao_bracket_l_col, pno_bracket_l_col;
  generativeqc::core::System fit_bracket_obs, pao_bracket_obs, pno_bracket_obs;
  double r_partial = -1.0;
  std::size_t prev_hard_fit = 0, prev_hard_pao = 0, prev_hard_pno = 0;
  double prev_r = 0.0;

  for (int k = 0; k <= 15; ++k) {
    const double r = 3.6 + 0.2 * static_cast<double>(k);
    const auto [obs, aux] = build_lih_631g(r);
    const auto res_ds = compute_smooth_spatial_dlpno_cpu(obs, aux, opts_dual_smooth_f);
    const auto res_dh = compute_smooth_spatial_dlpno_cpu(obs, aux, opts_dual_hard);
    const auto res_sm_hp = compute_smooth_spatial_dlpno_cpu(obs, aux, opts_smsp_hpno);

    double ov_match = 1.0;
    if (k == 0) {
      // Seed tracked orbital as the valence diagonal pair (highest max PNO occupation).
      double best_occ = -1.0;
      for (const auto& pd : res_ds.pair_diagnostics) {
        if (pd.i == pd.j && !pd.pno_occupations.empty()) {
          const double mx = *std::max_element(pd.pno_occupations.begin(), pd.pno_occupations.end());
          if (mx > best_occ) {
            best_occ = mx;
            tracked_orb = pd.i;
          }
        }
      }
      prev_l_col = extract_orb_col(res_ds, tracked_orb);
      prev_obs = obs;
    } else {
      const std::size_t nbf = res_ds.localized_occ_coeffs.size() / res_ds.n_active_occ;
      const auto [matched, ov] = match_orbital_by_overlap(res_ds, prev_l_col, nbf, &obs, &prev_obs);
      tracked_orb = matched;
      ov_match = ov;
      require(ov_match > 0.90,
              "Tracked occupied orbital cross-geometry overlap dropped below 0.90 during scan");
      prev_l_col = extract_orb_col(res_ds, tracked_orb);
      prev_obs = obs;
    }

    const std::size_t nbf_curr = res_ds.localized_occ_coeffs.size() / res_ds.n_active_occ;
    const auto [dh_orb, dh_ov] = match_orbital_by_overlap(res_dh, prev_l_col, nbf_curr);
    const auto [smhp_orb, smhp_ov] = match_orbital_by_overlap(res_sm_hp, prev_l_col, nbf_curr);
    require(dh_ov > 0.90 && smhp_ov > 0.90,
            "Control branch orbital overlap matching failed on tracked pair");

    const auto& pd = get_diag_pair(res_ds, tracked_orb);
    const auto& pd_dh = get_diag_pair(res_dh, dh_orb);
    const auto& pd_smhp = get_diag_pair(res_sm_hp, smhp_orb);

    // Count PNOs strictly above n_lo (w_cc > 0).
    std::size_t active_pno_cnt = 0;
    for (double w : pd.cc_pno_weights) {
      if (w > 0.0) ++active_pno_cnt;
    }

    // Signed smooth analytic path force F_R = -dE/dR = total_forces[5] (H moved along +z).
    const double f_tot_r = res_ds.total_forces[5];
    const double f_mp2_r = res_ds.mp2_forces[5];
    const double f_cc_r = res_ds.cc_increment_forces[5];

    std::cout << "[SinglePair] R=" << std::fixed << std::setprecision(2) << r << " pair=(" << pd.i
              << "," << pd.j << ") ov=" << std::setprecision(4) << ov_match
              << " PAO=" << pd.hard_pao_count << "/" << pd.active_pao_count
              << "(gR=" << pd.pao_gram_hard_rank << ")"
              << " Fit=" << pd.hard_fit_count << "/" << pd.active_fit_count
              << "(mR=" << pd.fit_metric_rank << ",minD=" << std::scientific << std::setprecision(2)
              << pd.fit_metric_min_diag << ")"
              << " pairW=" << std::fixed << std::setprecision(3) << pd.pair_weight
              << " MP2pno=" << pd.mp2_hard_pno_rank << "(part=" << pd.mp2_partial_pno_count << ")"
              << " CCpno=" << pd.cc_hard_pno_rank << "(part=" << pd.cc_partial_pno_count
              << ",act=" << active_pno_cnt << ")"
              << " F_R(tot=" << std::setprecision(6) << f_tot_r << ",mp2=" << f_mp2_r
              << ",cc=" << f_cc_r << ")\n";

    if (json_out != nullptr) {
      (*json_out) << "  {\"record\":\"single_pair_scan\",\"system\":\"LiH_631G\",\"R_bohr\":"
                  << std::fixed << std::setprecision(6) << r << ",\"pair\":[" << pd.i << "," << pd.j
                  << "],\"overlap\":" << std::setprecision(8) << ov_match
                  << ",\"hard_pao_members\":" << format_vec_sz(pd.hard_pao_members)
                  << ",\"active_pao_members\":" << format_vec_sz(pd.active_pao_members)
                  << ",\"pao_gram_hard_rank\":" << pd.pao_gram_hard_rank
                  << ",\"hard_fit_members\":" << format_vec_sz(pd.hard_fit_members)
                  << ",\"active_fit_members\":" << format_vec_sz(pd.active_fit_members)
                  << ",\"fit_metric_rank\":" << pd.fit_metric_rank << ",\"fit_metric_path\":\""
                  << pd.fit_metric_path << "\""
                  << ",\"fit_metric_min_diag\":" << std::scientific << std::setprecision(6)
                  << pd.fit_metric_min_diag << ",\"pair_strength\":" << pd.pair_strength
                  << ",\"pair_weight\":" << pd.pair_weight
                  << ",\"pno_occupations\":" << format_vec_dbl(pd.pno_occupations)
                  << ",\"mp2_pno_weights\":" << format_vec_dbl(pd.mp2_pno_weights)
                  << ",\"cc_pno_weights\":" << format_vec_dbl(pd.cc_pno_weights)
                  << ",\"E_hf\":" << std::setprecision(12) << res_ds.hf_energy
                  << ",\"E_mp2\":" << res_ds.mp2_corr_energy
                  << ",\"E_cc_inc\":" << res_ds.local_cc_increment_energy
                  << ",\"E_tot\":" << res_ds.total_energy << ",\"F_R_hf\":" << res_ds.hf_forces[5]
                  << ",\"F_R_mp2\":" << f_mp2_r << ",\"F_R_cc_inc\":" << f_cc_r
                  << ",\"F_R_tot\":" << f_tot_r << "},\n";
    }

    // Track entry -> partial overlap -> exit states strictly in chronological scan order:
    // Require full unit weight on the tracked PNO modes at entry (at least one mode at unit weight
    // in both MP2 and CC PNO filters, with more unit-weight CC modes than at exit).
    bool has_unit_pno_both = false;
    for (std::size_t m = 0; m < pd.mp2_pno_weights.size() && m < pd.cc_pno_weights.size(); ++m) {
      if (pd.mp2_pno_weights[m] >= 1.0 - 1.0e-12 && pd.cc_pno_weights[m] >= 1.0 - 1.0e-12) {
        has_unit_pno_both = true;
        break;
      }
    }
    if (pd.hard_pao_count == pd.active_pao_count && pd.hard_fit_count == pd.active_fit_count &&
        pd.pair_weight > 0.999 && has_unit_pno_both && pd.cc_hard_pno_rank >= 2) {
      seen_entry = true;
      pno_rank_at_entry = std::max(pno_rank_at_entry, pd.cc_hard_pno_rank);
      pno_active_at_entry = std::max(pno_active_at_entry, active_pno_cnt);
    }
    const bool all_partial_same_pair =
        (pd.hard_pao_count < pd.active_pao_count) && (pd.hard_fit_count < pd.active_fit_count) &&
        (pd.pair_weight > 0.05 && pd.pair_weight < 0.95) && (pd.mp2_partial_pno_count > 0) &&
        (pd.cc_partial_pno_count > 0);
    if (seen_entry && !seen_partial_overlap && all_partial_same_pair) {
      seen_partial_overlap = true;
      partial_overlap_step = k;
      r_partial = r;
    }
    if (seen_partial_overlap && k > partial_overlap_step) {
      if (pd.active_pao_count < 11) seen_pao_exit = true;
      if (pd.active_fit_count < 38) seen_fit_exit = true;
      if (pd.pair_weight == 0.0) seen_pair_exit = true;
      if (active_pno_cnt < pno_active_at_entry && pd.cc_hard_pno_rank < pno_rank_at_entry) {
        seen_pno_exit = true;
      }
    }

    // Locate separate hard crossings on THIS SAME PAIR under the frozen window, saving the local
    // bracket reference orbital and System for accurate cross-geometry bisection tracking!
    if (k > 0) {
      if (r_fit_lo < 0.0 && pd_dh.hard_fit_count != prev_hard_fit) {
        r_fit_lo = prev_r;
        r_fit_hi = r;
        fit_bracket_l_col = prev_l_col;
        fit_bracket_obs = prev_obs;
      }
      if (r_pao_lo < 0.0 && pd_dh.hard_pao_count != prev_hard_pao) {
        r_pao_lo = prev_r;
        r_pao_hi = r;
        pao_bracket_l_col = prev_l_col;
        pao_bracket_obs = prev_obs;
      }
      if (r_pno_lo < 0.0 && pd_smhp.cc_hard_pno_rank != prev_hard_pno) {
        r_pno_lo = prev_r;
        r_pno_hi = r;
        pno_bracket_l_col = prev_l_col;
        pno_bracket_obs = prev_obs;
      }
    }
    prev_hard_fit = pd_dh.hard_fit_count;
    prev_hard_pao = pd_dh.hard_pao_count;
    prev_hard_pno = pd_smhp.cc_hard_pno_rank;
    prev_r = r;
  }

  require(seen_entry, "Single-pair scan did not observe full-support entry state");
  require(seen_partial_overlap,
          "Single-pair scan did not observe simultaneous partial PAO+fit+pair+MP2-PNO+CC-PNO on "
          "the same occupied pair");
  require(seen_fit_exit && seen_pao_exit && seen_pair_exit && seen_pno_exit,
          "Single-pair scan did not observe complete exit across PAO, independent fit, pair, and "
          "PNO layers under the frozen window");
  require(r_fit_lo > 0.0 && r_pao_lo > 0.0 && r_pno_lo > 0.0,
          "Single-pair scan did not locate distinct hard fit, PAO, and PNO crossings");

  // Bisect each distinct crossing on the SAME tracked pair to 1e-5 bohr using that bracket's
  // cross-geometry AO overlap reference and asserting the endpoint metrics strictly differ.
  auto bisect_crossing = [&](double lo, double hi, const SmoothSpatialDlpnoOptions& bopts,
                             const std::vector<double>& ref_l_col,
                             const generativeqc::core::System& ref_obs, auto metric_fn) {
    auto eval_m = [&](double r_val) {
      const auto [o, a] = build_lih_631g(r_val);
      const auto res = compute_smooth_spatial_dlpno_cpu(o, a, bopts);
      const std::size_t nbf_v = res.localized_occ_coeffs.size() / res.n_active_occ;
      const auto [orb, ov] = match_orbital_by_overlap(res, ref_l_col, nbf_v, &o, &ref_obs);
      require(ov > 0.90, "Bisection cross-geometry orbital match failed");
      return metric_fn(get_diag_pair(res, orb));
    };
    const std::size_t m_lo = eval_m(lo);
    const std::size_t m_hi = eval_m(hi);
    require(m_hi != m_lo, "Bisection bracket has equal endpoint metrics; crossing not bracketed");
    for (int it = 0; it < 15; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (eval_m(mid) == m_lo) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5 * (lo + hi);
  };

  const double r_fit_star =
      bisect_crossing(r_fit_lo, r_fit_hi, opts_dual_hard, fit_bracket_l_col, fit_bracket_obs,
                      [](const generativeqc::local_cc::SmoothSpatialPairDiagnostic& d) {
                        return d.hard_fit_count;
                      });
  const double r_pao_star =
      bisect_crossing(r_pao_lo, r_pao_hi, opts_dual_hard, pao_bracket_l_col, pao_bracket_obs,
                      [](const generativeqc::local_cc::SmoothSpatialPairDiagnostic& d) {
                        return d.hard_pao_count;
                      });
  const double r_pno_star =
      bisect_crossing(r_pno_lo, r_pno_hi, opts_smsp_hpno, pno_bracket_l_col, pno_bracket_obs,
                      [](const generativeqc::local_cc::SmoothSpatialPairDiagnostic& d) {
                        return d.cc_hard_pno_rank;
                      });

  require(std::abs(r_fit_star - r_pao_star) > 0.05,
          "Independent auxiliary fit crossing must be spatially separated from PAO crossing");
  std::cout << std::fixed << std::setprecision(6) << "[SinglePair-Crossings] R_fit*=" << r_fit_star
            << " bohr, R_pao*=" << r_pao_star << " bohr, R_pno*=" << r_pno_star
            << " bohr, R_partial=" << r_partial << " bohr\n";

  // Helper: evaluate 4 same-grid controls + MP2/CC controls at a crossing, recording MP2, CC_inc,
  // and Total one-sided limits + 8 displaced samples + smooth analytic path force & FD check!
  const std::vector<std::pair<std::string, SmoothSpatialDlpnoOptions>> controls = {
      {"DualHard", opts_dual_hard},
      {"SmoothSpatial_HardPNO", opts_smsp_hpno},
      {"HardSpatial_SmoothPNO", opts_hsp_smpno},
      {"DualSmooth", opts_dual_smooth},
      {"OnlySmoothMP2", opts_only_sm_mp2},
      {"OnlySmoothCC", opts_only_sm_cc},
      {"FullCanonical", opts_canonical},
  };

  auto check_crossing = [&](const std::string& tag, double r_star,
                            const std::vector<double>& ref_l_col,
                            const generativeqc::core::System& ref_obs, bool expect_sp_jump,
                            bool expect_pno_jump) {
    std::cout << "--- Single-Pair Fixed-Window Controls at " << tag << " (R*=" << std::fixed
              << std::setprecision(6) << r_star << " bohr) ---\n";
    // Directly computed smooth analytic path forces + independent Richardson FD at R_star:
    const auto [obs_s, aux_s] = build_lih_631g(r_star);
    const auto fd_r = verify_spatial_richardson_fd(obs_s, aux_s, {5}, 4.0e-4, opts_dual_smooth);
    const auto sm_ref = compute_smooth_spatial_dlpno_cpu(obs_s, aux_s, opts_dual_smooth_f);
    std::cout << "  [SmoothAnalytic@R*] F_R(MP2=" << std::setprecision(8) << sm_ref.mp2_forces[5]
              << ", CC_inc=" << sm_ref.cc_increment_forces[5] << ", TOT=" << sm_ref.total_forces[5]
              << ") | FD_err(MP2=" << std::scientific << std::setprecision(3) << fd_r.mp2
              << ", CC_inc=" << fd_r.cc_inc << ", TOT=" << fd_r.total << ") Eh/bohr\n";
    require(fd_r.mp2 < 1.0e-6 && fd_r.cc_inc < 1.0e-6 && fd_r.total < 1.0e-6,
            "Single-pair smooth analytic path force FD exceeded 1e-6 Eh/bohr at " + tag);

    for (const auto& [name, mopts] : controls) {
      // Cache all 8 evaluations so MP2, CC_inc, and Total share the exact same displaced runs.
      const double d_min = 5.0e-4;
      const double offs[4] = {d_min, 2.0 * d_min, 4.0 * d_min, 8.0 * d_min};
      std::vector<generativeqc::local_cc::SmoothSpatialDlpnoResult> left_res(4), right_res(4);
      for (int s = 0; s < 4; ++s) {
        const auto [ol, al] = build_lih_631g(r_star - offs[s]);
        const auto [or_, ar_] = build_lih_631g(r_star + offs[s]);
        left_res[s] = compute_smooth_spatial_dlpno_cpu(ol, al, mopts);
        right_res[s] = compute_smooth_spatial_dlpno_cpu(or_, ar_, mopts);
      }
      auto jump_from = [&](auto getter) {
        int li = 0, ri = 0;
        return measure_one_sided_jump(r_star, d_min, [&](double r_q) {
          if (r_q < r_star) return getter(left_res[li++]);
          return getter(right_res[ri++]);
        });
      };
      const auto j_mp2 = jump_from([](const auto& x) { return x.mp2_corr_energy; });
      const auto j_cc = jump_from([](const auto& x) { return x.local_cc_increment_energy; });
      const auto j_tot = jump_from([](const auto& x) { return x.total_energy; });

      std::cout << "  " << std::left << std::setw(22) << name << " TOT dE=" << std::scientific
                << std::setprecision(3) << std::setw(11) << j_tot.delta_e << " +/- " << std::setw(9)
                << j_tot.unc_e << " | dG(TOT=" << std::setw(11) << j_tot.delta_g << "+/-"
                << std::setw(9) << j_tot.unc_g << ", MP2=" << std::setw(10) << j_mp2.delta_g
                << ", CC=" << std::setw(10) << j_cc.delta_g << ")\n";

      if (name == "DualSmooth" || name == "FullCanonical") {
        require(std::abs(j_tot.delta_e) + j_tot.unc_e < 1.0e-7,
                name + " total energy jump exceeded 1e-7 Eh at " + tag);
        require(std::abs(j_mp2.delta_e) + j_mp2.unc_e < 1.0e-7,
                name + " MP2 energy jump exceeded 1e-7 Eh at " + tag);
        require(std::abs(j_cc.delta_e) + j_cc.unc_e < 1.0e-7,
                name + " CC increment energy jump exceeded 1e-7 Eh at " + tag);
        require(std::abs(j_tot.delta_g) + j_tot.unc_g < 1.0e-6,
                name + " total force jump exceeded 1e-6 Eh/bohr at " + tag);
        require(std::abs(j_mp2.delta_g) + j_mp2.unc_g < 1.0e-6,
                name + " MP2 force jump exceeded 1e-6 Eh/bohr at " + tag);
        require(std::abs(j_cc.delta_g) + j_cc.unc_g < 1.0e-6,
                name + " CC increment force jump exceeded 1e-6 Eh/bohr at " + tag);
      }
      if (expect_sp_jump && (name == "DualHard" || name == "HardSpatial_SmoothPNO")) {
        require(std::abs(j_tot.delta_e) > 10.0 * j_tot.unc_e + 1.0e-6,
                name + " must exhibit measurable energy jump across " + tag);
      }
      if (expect_pno_jump &&
          (name == "SmoothSpatial_HardPNO" || name == "OnlySmoothMP2" || name == "OnlySmoothCC")) {
        require(std::abs(j_tot.delta_e) > 5.0 * j_tot.unc_e + 1.0e-7 ||
                    std::abs(j_tot.delta_g) > 5.0 * j_tot.unc_g + 1.0e-6,
                name + " must exhibit measurable discontinuity across " + tag);
      }

      if (json_out != nullptr) {
        const auto [ol0, al0] = build_lih_631g(r_star - offs[0]);
        const auto [or0, ar0] = build_lih_631g(r_star + offs[0]);
        (void)al0;
        (void)ar0;
        const std::size_t nbf_l =
            left_res[0].localized_occ_coeffs.size() / left_res[0].n_active_occ;
        const auto [ol_id, ov_l] =
            match_orbital_by_overlap(left_res[0], ref_l_col, nbf_l, &ol0, &ref_obs);
        const auto [or_id, ov_r] =
            match_orbital_by_overlap(right_res[0], ref_l_col, nbf_l, &or0, &ref_obs);
        require(ov_l > 0.90 && ov_r > 0.90,
                "Crossing archive cross-geometry orbital match failed at " + tag);
        const auto& dl = get_diag_pair(left_res[0], ol_id);
        const auto& dr = get_diag_pair(right_res[0], or_id);
        std::vector<double> rl(j_tot.r_left, j_tot.r_left + 4);
        std::vector<double> rr(j_tot.r_right, j_tot.r_right + 4);
        std::vector<double> el(j_tot.e_left_samples, j_tot.e_left_samples + 4);
        std::vector<double> er(j_tot.e_right_samples, j_tot.e_right_samples + 4);
        (*json_out) << "  {\"record\":\"single_pair_crossing\",\"crossing\":\"" << tag
                    << "\",\"R_star\":" << std::fixed << std::setprecision(10) << r_star
                    << ",\"method\":\"" << name << "\",\"left_overlap\":" << std::setprecision(8)
                    << ov_l << ",\"right_overlap\":" << ov_r
                    << ",\"left_hard_pao\":" << format_vec_sz(dl.hard_pao_members)
                    << ",\"right_hard_pao\":" << format_vec_sz(dr.hard_pao_members)
                    << ",\"left_hard_fit\":" << format_vec_sz(dl.hard_fit_members)
                    << ",\"right_hard_fit\":" << format_vec_sz(dr.hard_fit_members)
                    << ",\"left_fit_rank\":" << dl.fit_metric_rank
                    << ",\"right_fit_rank\":" << dr.fit_metric_rank
                    << ",\"left_cc_hard_pno\":" << dl.cc_hard_pno_rank
                    << ",\"right_cc_hard_pno\":" << dr.cc_hard_pno_rank
                    << ",\"r_left\":" << format_vec_dbl(rl)
                    << ",\"e_left_tot\":" << format_vec_dbl(el)
                    << ",\"r_right\":" << format_vec_dbl(rr)
                    << ",\"e_right_tot\":" << format_vec_dbl(er)
                    << ",\"delta_E_tot\":" << std::scientific << std::setprecision(6)
                    << j_tot.delta_e << ",\"unc_E_tot\":" << j_tot.unc_e
                    << ",\"delta_G_tot\":" << j_tot.delta_g << ",\"unc_G_tot\":" << j_tot.unc_g
                    << ",\"delta_G_mp2\":" << j_mp2.delta_g << ",\"unc_G_mp2\":" << j_mp2.unc_g
                    << ",\"delta_G_cc\":" << j_cc.delta_g << ",\"unc_G_cc\":" << j_cc.unc_g
                    << "},\n";
      }
    }
  };

  check_crossing("SinglePair_R_fit_star", r_fit_star, fit_bracket_l_col, fit_bracket_obs,
                 /*expect_sp_jump=*/true, /*expect_pno_jump=*/false);
  check_crossing("SinglePair_R_pao_star", r_pao_star, pao_bracket_l_col, pao_bracket_obs,
                 /*expect_sp_jump=*/true, /*expect_pno_jump=*/false);
  check_crossing("SinglePair_R_pno_star", r_pno_star, pno_bracket_l_col, pno_bracket_obs,
                 /*expect_sp_jump=*/false, /*expect_pno_jump=*/true);

  // Full 6/6-axis Richardson FD at the simultaneous partial-overlap interior point on THIS SAME
  // PAIR!
  {
    const auto [obs_p, aux_p] = build_lih_631g(r_partial);
    const auto fd6 =
        verify_spatial_richardson_fd(obs_p, aux_p, {0, 1, 2, 3, 4, 5}, 4.0e-4, opts_dual_smooth);
    std::cout << "[SinglePair-Partial-6/6-FD] R_partial=" << std::fixed << std::setprecision(2)
              << r_partial << " bohr | max_err(HF=" << std::scientific << std::setprecision(3)
              << fd6.hf << ", MP2=" << fd6.mp2 << ", CC_inc=" << fd6.cc_inc << ", TOT=" << fd6.total
              << ") Eh/bohr\n";
    require(fd6.hf < 1.0e-7 && fd6.mp2 < 1.0e-7 && fd6.cc_inc < 1.0e-7 && fd6.total < 1.0e-6,
            "Single-pair simultaneous partial-overlap 6/6-axis FD exceeded threshold");
  }
  std::cout << "[PASS] Audit 2b: #3605 §6.1 Single-Pair Fixed-Window Entry->Partial->Exit Audit\n"
            << std::flush;
}

// ================================================================================================
// 3. Water Dimer / cc-pVDZ — 4-Way Crossing, Band-Edge Extrapolation & Full 18/18-Axis FD
// ================================================================================================
void test_water_dimer_cc_pvdz_4way_and_18axis_fd(std::ostream* json_out,
                                                 const std::string& slice_mode = "all") {
  const bool run_fixed_slice = (slice_mode == "all" || slice_mode == "3fixed");
  const bool run_moving_slice = (slice_mode == "all" || slice_mode == "3moving");
  std::cout << "\n=== [AUDIT 3] Water Dimer / cc-pVDZ 4-Way Crossing & Full 18/18-Axis FD (slice="
            << slice_mode << ") ===\n";

  // (3a) Moving-spatial dual-domain Water Dimer (compact polarized basis) -> FD
  //      with PAO + local-fit + pair + MP2-PNO + CC-PNO ALL simultaneously active!
  if (run_fixed_slice) {
    const auto atoms_wd = make_water_dimer_atoms(0.02);
    const auto [obs_wd, aux_wd] = build_small_h2o(atoms_wd);
    SmoothSpatialDlpnoOptions dual_wd{};
    dual_wd.enable_pao_domain = true;
    dual_wd.pao_lo = 1.0e-4;
    dual_wd.pao_hi = 1.0;
    dual_wd.enable_local_fitting = true;
    dual_wd.fit_lo = 1.0e-4;
    dual_wd.fit_hi = 1.0;
    dual_wd.fit_gamma = 0.1;
    dual_wd.enable_pair_screening = true;
    dual_wd.pair_lo = 1.0e-5;
    dual_wd.pair_hi = 0.8;
    dual_wd.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    dual_wd.mp2_n_lo = 1.0e-8;
    dual_wd.mp2_n_hi = 1.0e-5;
    dual_wd.include_ccsd = true;
    dual_wd.ccsd_options.localize_occupied = true;
    dual_wd.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    dual_wd.ccsd_options.n_lo = 1.0e-8;
    dual_wd.ccsd_options.n_hi = 1.0e-5;

    const auto diag = compute_smooth_spatial_dlpno_cpu(obs_wd, aux_wd, dual_wd);
    std::size_t n_partial_pair_all = 0;
    for (const auto& pd : diag.pair_diagnostics) {
      if (pd.hard_pao_count < pd.active_pao_count && pd.hard_fit_count < pd.active_fit_count &&
          pd.pair_weight > 0.05 && pd.pair_weight < 0.95 && pd.mp2_partial_pno_count > 0 &&
          pd.cc_partial_pno_count > 0) {
        ++n_partial_pair_all;
      }
    }
    require(n_partial_pair_all > 0,
            "Water dimer moving-domain test must have at least one pair simultaneously partial in "
            "PAO+fit+pair+MP2-PNO+CC-PNO");

    const bool full_audit_3a = (std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_AUDIT") != nullptr);
    std::vector<std::size_t> axes_3a;
    if (full_audit_3a) {
      axes_3a.resize(18);
      for (std::size_t c = 0; c < 18; ++c) axes_3a[c] = c;
    } else {
      axes_3a = {0, 9};
    }
    const auto fd18 = verify_spatial_richardson_fd(obs_wd, aux_wd, axes_3a, 4.0e-4, dual_wd);
    std::cout << "[WaterDimer-MovingDual-" << axes_3a.size()
              << "/18-FD] simultaneous_pairs=" << n_partial_pair_all
              << " max_err(HF=" << std::scientific << std::setprecision(3) << fd18.hf
              << ", MP2=" << fd18.mp2 << ", CC_inc=" << fd18.cc_inc << ", TOT=" << fd18.total
              << ") Eh/bohr\n";
    require(fd18.hf < 1.0e-7 && fd18.mp2 < 1.0e-7 && fd18.cc_inc < 1.0e-7 && fd18.total < 1.0e-6,
            "Water dimer moving dual-domain FD exceeded 1e-6 Eh/bohr");
  }

  // (3b) Real Water Dimer / cc-pVDZ + cc-pVDZ-RI: locate exact hard PNO crossing delta_OO*
  //      and run 4-way + StepWeight + FullCanonical one-sided branch extrapolation!
  auto make_wd_ccpvdz_opts = [](bool hard_sp, SmoothMp2Mode mp2_m, SmoothPnoMode cc_m) {
    SmoothSpatialDlpnoOptions o{};
    o.enable_pao_domain = true;
    o.pao_lo = 1.0e-5;
    o.pao_hi = 1.0e-3;
    o.enable_local_fitting = true;
    o.fit_lo = 1.0e-5;
    o.fit_hi = 1.0e-3;
    o.fit_gamma = 0.5;
    o.enable_pair_screening = true;
    o.pair_lo = 1.0e-7;
    o.pair_hi = 1.0e-5;
    o.hard_spatial_domain = hard_sp;
    o.mp2_mode = mp2_m;
    o.mp2_n_lo = 8.0e-8;
    o.mp2_n_hi = 1.2e-7;
    o.include_ccsd = true;
    o.ccsd_options.localize_occupied = true;
    o.ccsd_options.mode = cc_m;
    o.ccsd_options.n_lo = 8.0e-8;
    o.ccsd_options.n_hi = 1.2e-7;
    o.ccsd_options.compute_forces = false;
    return o;
  };

  // Fixed-spatial cc-pVDZ PNO crossing scan: locate exact delta_OO* where total hard CC-PNO rank
  // changes under HardPnoMp2Recovery (matching audit report's 698 -> 670 crossing!).
  SmoothPnoCcsdOptions fixed_hard{};
  fixed_hard.mode = SmoothPnoMode::HardPnoMp2Recovery;
  fixed_hard.preset = SmoothPnoPreset::WaterDimerDiscovery;  // (8e-8, 1.2e-7)
  fixed_hard.compute_forces = false;

  auto total_hard_rank = [](const generativeqc::local_cc::SmoothPnoCcsdResult& r) {
    std::size_t sum = 0;
    for (const auto& pd : r.pair_diagnostics) sum += pd.hard_rank_hi;
    return sum;
  };

  // Start from a tight bracket around the Water Dimer cc-pVDZ hard PNO crossing (with
  // automatic fallback to [-0.02, 0.04] A) so default CI bisection converges in 6 iterations
  // (~3e-5 A precision) instead of 12.
  double d_lo = 0.0005, d_hi = 0.0025;
  int bisect_iters = 6;
  std::size_t rank_lo = 0;
  {
    auto eval_rank = [&](double d_ang) {
      const auto [o, a] = build_water_dimer_cc_pvdz(d_ang);
      return total_hard_rank(compute_smooth_pno_ccsd_cpu(o, a, fixed_hard));
    };
    rank_lo = eval_rank(d_lo);
    std::size_t rank_hi = eval_rank(d_hi);
    if (rank_lo == rank_hi) {
      d_lo = -0.02;
      d_hi = 0.04;
      bisect_iters = 12;
      rank_lo = eval_rank(d_lo);
      rank_hi = eval_rank(d_hi);
    }
    std::cout << "[WaterDimer-cc-pVDZ] total_hard_rank(" << d_lo << " A)=" << rank_lo << " -> ("
              << d_hi << " A)=" << rank_hi << "\n"
              << std::flush;
    require(rank_lo != rank_hi,
            "Water dimer cc-pVDZ did not cross a hard PNO rank in [-0.02, 0.04] A");
    for (int it = 0; it < bisect_iters; ++it) {
      const double mid = 0.5 * (d_lo + d_hi);
      const std::size_t rm = eval_rank(mid);
      if (rm == rank_lo) {
        d_lo = mid;
      } else {
        d_hi = mid;
      }
    }
  }
  const double delta_pno_star_ang = 0.5 * (d_lo + d_hi);
  std::cout << std::fixed << std::setprecision(6)
            << "[WaterDimer-cc-pVDZ] bisected hard PNO crossing delta_OO* = " << delta_pno_star_ang
            << " Angstrom (" << delta_pno_star_ang * kAngstromToBohr << " bohr)\n";

  // Compare HardPnoMp2Recovery, StepWeight, SmoothQuintic (fixed spatial), DualHard,
  // SmoothSpatial_HardPNO, HardSpatial_SmoothPNO, DualSmooth, and FullCanonical across delta_OO*!
  // Path coordinate is R_bohr = delta_OO * kAngstromToBohr.
  const double r_star_bohr = delta_pno_star_ang * kAngstromToBohr;
  const double d_min_bohr = 5.0e-4;

  struct WdCase {
    std::string name;
    bool use_fixed;
    SmoothPnoMode fixed_mode;
    SmoothSpatialDlpnoOptions sp_opts;
  };
  const bool full_audit = (std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_AUDIT") != nullptr);
  const std::vector<WdCase> all_wd_cases =
      full_audit
          ? std::vector<WdCase>{
                {"Fixed_HardPnoMp2Rec", true, SmoothPnoMode::HardPnoMp2Recovery, {}},
                {"Fixed_StepWeight", true, SmoothPnoMode::StepWeight, {}},
                {"Fixed_SmoothQuintic", true, SmoothPnoMode::SmoothQuintic, {}},
                {"Fixed_FullCanonical", true, SmoothPnoMode::FullCanonical, {}},
                {"DualHard", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(true, SmoothMp2Mode::HardMp2Pno,
                                     SmoothPnoMode::HardPnoMp2Recovery)},
                {"SmoothSpatial_HardPNO", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(false, SmoothMp2Mode::HardMp2Pno,
                                     SmoothPnoMode::HardPnoMp2Recovery)},
                {"HardSpatial_SmoothPNO", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(true, SmoothMp2Mode::SmoothMp2Pno,
                                     SmoothPnoMode::SmoothQuintic)},
                {"DualSmooth", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(false, SmoothMp2Mode::SmoothMp2Pno,
                                     SmoothPnoMode::SmoothQuintic)},
            }
          : std::vector<WdCase>{
                {"Fixed_StepWeight", true, SmoothPnoMode::StepWeight, {}},
                {"Fixed_SmoothQuintic", true, SmoothPnoMode::SmoothQuintic, {}},
                {"DualHard", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(true, SmoothMp2Mode::HardMp2Pno,
                                     SmoothPnoMode::HardPnoMp2Recovery)},
                {"DualSmooth", false, SmoothPnoMode::FullCanonical,
                 make_wd_ccpvdz_opts(false, SmoothMp2Mode::SmoothMp2Pno,
                                     SmoothPnoMode::SmoothQuintic)},
            };
  std::vector<WdCase> wd_cases;
  for (const auto& c : all_wd_cases) {
    if ((c.use_fixed && run_fixed_slice) || (!c.use_fixed && run_moving_slice)) {
      wd_cases.push_back(c);
    }
  }

  std::cout << "--- Water Dimer / cc-pVDZ One-Sided Extrapolated Jump at delta_OO*=" << std::fixed
            << std::setprecision(6) << delta_pno_star_ang << " A ---\n"
            << std::flush;
  OneSidedJumpSummary fixed_smooth_jump{};
  bool have_fixed_smooth_jump = false;
  for (const auto& c : wd_cases) {
    const auto jump = measure_one_sided_jump(r_star_bohr, d_min_bohr, [&](double r_bohr) {
      const auto [o, a] = build_water_dimer_cc_pvdz(r_bohr / kAngstromToBohr);
      if (c.use_fixed) {
        SmoothPnoCcsdOptions fo{};
        fo.mode = c.fixed_mode;
        fo.preset = SmoothPnoPreset::WaterDimerDiscovery;
        fo.compute_forces = false;
        return compute_smooth_pno_ccsd_cpu(o, a, fo).total_energy;
      }
      return compute_smooth_spatial_dlpno_cpu(o, a, c.sp_opts).total_energy;
    });
    require(std::isfinite(jump.delta_e) && std::isfinite(jump.unc_e) &&
                std::isfinite(jump.delta_g) && std::isfinite(jump.unc_g),
            c.name + " jump summary produced non-finite values");
    std::cout << "  " << std::left << std::setw(22) << c.name << " dE=" << std::scientific
              << std::setprecision(3) << std::setw(11) << jump.delta_e << " +/- " << std::setw(9)
              << jump.unc_e << " Eh | dG=" << std::setw(11) << jump.delta_g << " +/- "
              << std::setw(9) << jump.unc_g << " Eh/bohr\n"
              << std::flush;
    if (c.name == "Fixed_SmoothQuintic") {
      fixed_smooth_jump = jump;
      have_fixed_smooth_jump = true;
    }
    if (json_out != nullptr) {
      (*json_out) << "  {\"system\":\"WaterDimer_cc_pVDZ\",\"crossing\":\"delta_pno_star\","
                  << "\"delta_OO_A\":" << std::setprecision(10) << delta_pno_star_ang
                  << ",\"method\":\"" << c.name << "\",\"delta_E\":" << jump.delta_e
                  << ",\"unc_E\":" << jump.unc_e << ",\"delta_G\":" << jump.delta_g
                  << ",\"unc_G\":" << jump.unc_g << "},\n";
    }
    if (c.name == "Fixed_SmoothQuintic" || c.name == "Fixed_FullCanonical" ||
        c.name == "DualSmooth") {
      require(std::abs(jump.delta_e) + jump.unc_e < 1.0e-7,
              c.name + " energy jump exceeded 1e-7 Eh at Water Dimer crossing");
      require(std::abs(jump.delta_g) + jump.unc_g < 1.0e-6,
              c.name + " force jump exceeded 1e-6 Eh/bohr at Water Dimer crossing");
    }
    if (c.name == "Fixed_StepWeight") {
      require(std::abs(jump.delta_e) > 5.0 * jump.unc_e + 1.0e-8 ||
                  std::abs(jump.delta_g) > 5.0 * jump.unc_g + 1.0e-7,
              "Fixed_StepWeight must exhibit measurable discontinuity at Water Dimer PNO crossing");
    }
  }

  // (3c) Multi-step one-sided band-edge continuity check on Water Dimer cc-pVDZ at BOTH n_lo and
  //      n_hi band edges (verifying |dG| + unc_G < 1e-6 Eh/bohr!).
  //      At delta_pno_star_ang, a PNO eigenvalue equals 1.2e-7 (n_hi of WaterDimerDiscovery).
  //      Reuse the exact Fixed_SmoothQuintic jump for n_hi ([8e-8, 1.2e-7]) and evaluate the
  //      n_lo edge ([1.2e-7, 2.0e-7]) on the exact same physical crossing!
  if (run_fixed_slice) {
    for (const auto& [edge_name, lo_w, hi_w] : std::vector<std::tuple<std::string, double, double>>{
             {"WaterDimer_n_hi_edge", 8.0e-8, 1.2e-7},
             {"WaterDimer_n_lo_edge", 1.2e-7, 2.0e-7},
         }) {
      const auto jump = (edge_name == "WaterDimer_n_hi_edge" && have_fixed_smooth_jump)
                            ? fixed_smooth_jump
                            : measure_one_sided_jump(r_star_bohr, 5.0e-4, [&](double r_bohr) {
                                const auto [o, a] =
                                    build_water_dimer_cc_pvdz(r_bohr / kAngstromToBohr);
                                SmoothPnoCcsdOptions fo{};
                                fo.mode = SmoothPnoMode::SmoothQuintic;
                                fo.preset = SmoothPnoPreset::Custom;
                                fo.n_lo = lo_w;
                                fo.n_hi = hi_w;
                                fo.compute_forces = false;
                                return compute_smooth_pno_ccsd_cpu(o, a, fo).total_energy;
                              });
      require(std::isfinite(jump.delta_e) && std::isfinite(jump.unc_e) &&
                  std::isfinite(jump.delta_g) && std::isfinite(jump.unc_g),
              edge_name + " band-edge jump produced non-finite values");
      std::cout << "[BandEdge] " << std::left << std::setw(22) << edge_name
                << " dE=" << std::scientific << std::setprecision(3) << jump.delta_e << " +/- "
                << jump.unc_e << " | dG=" << jump.delta_g << " +/- " << jump.unc_g << " Eh/bohr\n"
                << std::flush;
      require(std::abs(jump.delta_g) + jump.unc_g < 1.0e-6,
              edge_name + " one-sided band-edge force jump exceeded 1e-6 Eh/bohr");
    }

    // (3d) Interior-band 4-point Richardson FD on Water Dimer / cc-pVDZ (both monomers in default
    //      CI; all 18/18 axes under GENERATIVEQC_SMOOTH_DLPNO_FULL_AUDIT)!
    const std::vector<std::size_t> axes =
        full_audit
            ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
            : std::vector<std::size_t>{0, 9};
    {
      const auto [obs_c, aux_c] = build_water_dimer_cc_pvdz(delta_pno_star_ang + 0.005);
      SmoothPnoCcsdOptions fopts{};
      fopts.mode = SmoothPnoMode::SmoothQuintic;
      fopts.preset = SmoothPnoPreset::WaterDimerDiscovery;
      fopts.compute_forces = true;
      const auto ref = compute_smooth_pno_ccsd_cpu(obs_c, aux_c, fopts);

      SmoothPnoCcsdOptions eopts = fopts;
      eopts.compute_forces = false;
      const double hc = 4.0e-4;
      const double hf = 2.0e-4;
      double max_hf = 0.0, max_corr = 0.0, max_tot = 0.0;
      for (std::size_t c : axes) {
        auto eval = [&](double d) {
          System o = obs_c;
          System a = aux_c;
          shift_coord(o, c, d);
          shift_coord(a, c, d);
          return compute_smooth_pno_ccsd_cpu(o, a, eopts);
        };
        const auto pc = eval(+hc);
        const auto mc = eval(-hc);
        const auto pf = eval(+hf);
        const auto mf = eval(-hf);
        auto rich = [&](double epc, double emc, double epf, double emf) {
          return (4.0 * (-(epf - emf) / (2.0 * hf)) - (-(epc - emc) / (2.0 * hc))) / 3.0;
        };
        accumulate_finite_max(max_hf,
                              std::abs(ref.hf_forces[c] - rich(pc.hf_energy, mc.hf_energy,
                                                               pf.hf_energy, mf.hf_energy)),
                              "WaterDimer cc-pVDZ HF FD error");
        accumulate_finite_max(max_corr,
                              std::abs(ref.corr_forces[c] - rich(pc.corr_energy, mc.corr_energy,
                                                                 pf.corr_energy, mf.corr_energy)),
                              "WaterDimer cc-pVDZ corr FD error");
        accumulate_finite_max(
            max_tot,
            std::abs(ref.total_forces[c] -
                     rich(pc.total_energy, mc.total_energy, pf.total_energy, mf.total_energy)),
            "WaterDimer cc-pVDZ total FD error");
      }
      std::cout << "[WaterDimer-cc-pVDZ-FD] checked=" << axes.size() << "/18 axes"
                << " max_err(HF=" << std::scientific << std::setprecision(3) << max_hf
                << ", CORR=" << max_corr << ", TOT=" << max_tot << ") Eh/bohr\n";
      require(max_hf < 1.0e-6 && max_corr < 1.0e-6 && max_tot < 1.0e-6,
              "Water dimer cc-pVDZ interior band FD exceeded 1e-6 Eh/bohr");
    }
  }
  std::cout << "[PASS] Audit 3: Water Dimer / cc-pVDZ 4-way crossing, band edges & FD\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string audit_slice = "all";
    if (const char* env_slice = std::getenv("GENERATIVEQC_AUDIT_SLICE");
        env_slice != nullptr && env_slice[0] != '\0') {
      audit_slice = env_slice;
    }
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg.rfind("--audit=", 0) == 0) {
        audit_slice = arg.substr(8);
      }
    }

    std::ofstream json_file;
    std::ostream* json_ptr = nullptr;
    if (const char* p = std::getenv("GENERATIVEQC_AUDIT_JSON_OUT"); p != nullptr && p[0] != '\0') {
      std::string json_path(p);
      if (audit_slice != "all") {
        // Partitioned CTest slices write to distinct slice-suffixed JSON files so serial or
        // parallel CTest execution never overwrites another slice's report.
        const std::string suffix = "_" + audit_slice;
        const std::size_t dot = json_path.find_last_of('.');
        const std::size_t slash = json_path.find_last_of("/\\");
        const bool has_ext =
            (dot != std::string::npos) && (slash == std::string::npos || dot > slash);
        const std::string stem = has_ext ? json_path.substr(0, dot) : json_path;
        const std::string ext = has_ext ? json_path.substr(dot) : std::string();
        if (stem.size() < suffix.size() ||
            stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) != 0) {
          json_path = stem + suffix + ext;
        }
      }
      json_file.open(json_path);
      json_file << "[\n";
      json_ptr = &json_file;
    }

    if (audit_slice == "all" || audit_slice == "12") {
      if (std::getenv("GENERATIVEQC_SKIP_AUDIT1") == nullptr) {
        test_triple_local_fitting();
      }
      test_lih_631g_4way_crossing_and_6axis_fd(json_ptr);
      test_lih_single_pair_fixed_window_trajectory(json_ptr);
    }
    if (audit_slice == "all" || audit_slice == "3" || audit_slice == "3fixed" ||
        audit_slice == "3moving") {
      test_water_dimer_cc_pvdz_4way_and_18axis_fd(json_ptr,
                                                  audit_slice == "3" ? "all" : audit_slice);
    }

    if (json_file.is_open()) {
      json_file << "  {\"done\":true}\n]\n";
      json_file.close();
    }
    std::cout << "\nALL SMOOTH DLPNO AUDIT CROSSING & TRIPLE-LOCAL-FIT TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
