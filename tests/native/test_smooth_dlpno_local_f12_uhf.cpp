#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "posthf/smooth_dlpno_local_f12_uhf.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>

#include "posthf/f12_ccsd_cuda_kernels.hpp"
#endif

namespace {

namespace f12 = generativeqc::f12;
namespace lcc = generativeqc::local_cc;
namespace molecule = generativeqc::molecule;
using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_local_f12_uhf failure: " + msg);
  }
}

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) sh.primitives.push_back(Primitive{e, c});
  sys.shells.push_back(std::move(sh));
}

void add_n_obs(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0,
            {{99.106169, 0.15432897}, {18.052312, 0.53532814}, {4.8856602, 0.44463454}});
  add_shell(sys, atom, 0,
            {{3.7804559, -0.09996723}, {0.8784966, 0.39951283}, {0.2857144, 0.70011547}});
  add_shell(sys, atom, 1,
            {{3.7804559, 0.15591627}, {0.8784966, 0.60768372}, {0.2857144, 0.39195739}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 1, {{0.22, 1.0}});
    add_shell(sys, atom, 0, {{0.11, 1.0}});
  }
}

void add_n_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{14.0, 1.0}});
  add_shell(sys, atom, 1, {{2.6, 1.0}});
  add_shell(sys, atom, 2, {{1.4, 1.0}});
}

void add_n_aux_corr(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{32.0, 1.0}});
  add_shell(sys, atom, 0, {{8.5, 1.0}});
  add_shell(sys, atom, 0, {{2.1, 1.0}});
  add_shell(sys, atom, 0, {{0.52, 1.0}});
  add_shell(sys, atom, 1, {{6.4, 1.0}});
  add_shell(sys, atom, 1, {{1.7, 1.0}});
  add_shell(sys, atom, 1, {{0.42, 1.0}});
  add_shell(sys, atom, 2, {{2.8, 1.0}});
  add_shell(sys, atom, 2, {{0.75, 1.0}});
}

void add_n_aux_jk(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{48.0, 1.0}});
  add_shell(sys, atom, 0, {{13.0, 1.0}});
  add_shell(sys, atom, 0, {{3.4, 1.0}});
  add_shell(sys, atom, 0, {{0.9, 1.0}});
  add_shell(sys, atom, 0, {{0.24, 1.0}});
  add_shell(sys, atom, 1, {{9.0, 1.0}});
  add_shell(sys, atom, 1, {{2.4, 1.0}});
  add_shell(sys, atom, 1, {{0.62, 1.0}});
  add_shell(sys, atom, 2, {{3.6, 1.0}});
  add_shell(sys, atom, 2, {{1.0, 1.0}});
}

void add_h_obs(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 0, {{0.12, 1.0}});
    add_shell(sys, atom, 1, {{0.75, 1.0}});
  }
}

void add_h_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{2.2, 1.0}});
  add_shell(sys, atom, 1, {{1.3, 1.0}});
}

void add_h_aux_corr(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

void add_h_aux_jk(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{6.2, 1.0}});
  add_shell(sys, atom, 0, {{1.6, 1.0}});
  add_shell(sys, atom, 0, {{0.42, 1.0}});
  add_shell(sys, atom, 1, {{2.1, 1.0}});
  add_shell(sys, atom, 1, {{0.58, 1.0}});
}

void add_br_obs(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0, {{18.5, 0.35}, {6.2, 0.65}});
  add_shell(sys, atom, 0, {{2.1, 1.0}});
  add_shell(sys, atom, 0, {{0.55, 1.0}});
  add_shell(sys, atom, 0, {{0.16, 1.0}});
  add_shell(sys, atom, 1, {{12.4, 0.4}, {4.1, 0.6}});
  add_shell(sys, atom, 1, {{1.35, 1.0}});
  add_shell(sys, atom, 1, {{0.35, 1.0}});
  add_shell(sys, atom, 2, {{6.8, 0.45}, {2.1, 0.55}});
  add_shell(sys, atom, 2, {{0.62, 1.0}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 1, {{0.12, 1.0}});
  }
}

void add_br_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.2, 1.0}});
  add_shell(sys, atom, 1, {{2.8, 1.0}});
  add_shell(sys, atom, 3, {{1.8, 1.0}});
}

void add_br_aux_corr(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{36.0, 1.0}});
  add_shell(sys, atom, 0, {{11.0, 1.0}});
  add_shell(sys, atom, 0, {{3.4, 1.0}});
  add_shell(sys, atom, 0, {{1.0, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{16.0, 1.0}});
  add_shell(sys, atom, 1, {{4.8, 1.0}});
  add_shell(sys, atom, 1, {{1.4, 1.0}});
  add_shell(sys, atom, 1, {{0.38, 1.0}});
  add_shell(sys, atom, 2, {{10.0, 1.0}});
  add_shell(sys, atom, 2, {{3.0, 1.0}});
  add_shell(sys, atom, 2, {{0.85, 1.0}});
  add_shell(sys, atom, 3, {{4.2, 1.0}});
  add_shell(sys, atom, 3, {{1.2, 1.0}});
  // Explicit l=6 (i-type) auxiliary shell exercising l <= 6 ECP F12/CABS parity (#3621 §2c).
  add_shell(sys, atom, 6, {{2.4, 1.0}});
}

struct UhfFixture {
  System obs;
  System cabs;
  System aux_corr;
  System aux_jk;
};

UhfFixture build_fixture(const std::vector<Atom>& atoms, int charge, unsigned mult, int cardinal,
                         bool attach_ecp, bool distinct_jk) {
  UhfFixture fx{};
  fx.obs.atoms = atoms;
  fx.obs.charge = charge;
  fx.obs.multiplicity = mult;
  fx.obs.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  fx.cabs = fx.obs;
  fx.aux_corr = fx.obs;
  fx.aux_jk = fx.obs;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    const int z = atoms[a].atomic_number;
    if (z == 7) {
      add_n_obs(fx.obs, a, cardinal);
      add_n_cabs(fx.cabs, a);
      add_n_aux_corr(fx.aux_corr, a);
      if (distinct_jk) {
        add_n_aux_jk(fx.aux_jk, a);
      } else {
        add_n_aux_corr(fx.aux_jk, a);
      }
    } else if (z == 1) {
      add_h_obs(fx.obs, a, cardinal);
      add_h_cabs(fx.cabs, a);
      add_h_aux_corr(fx.aux_corr, a);
      if (distinct_jk) {
        add_h_aux_jk(fx.aux_jk, a);
      } else {
        add_h_aux_corr(fx.aux_jk, a);
      }
    } else if (z == 35) {
      add_br_obs(fx.obs, a, cardinal);
      add_br_cabs(fx.cabs, a);
      add_br_aux_corr(fx.aux_corr, a);
      add_br_aux_corr(fx.aux_jk, a);
    }
  }
  std::string detail;
  const std::uint32_t max_l = attach_ecp ? 6U : 4U;
  require(generativeqc::molecule::validate_and_normalize(fx.obs, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "obs validate failed: " + detail);
  require(generativeqc::molecule::validate_and_normalize(fx.cabs, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "cabs validate failed: " + detail);
  require(generativeqc::molecule::validate_and_normalize(fx.aux_corr, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "aux_corr validate failed: " + detail);
  require(generativeqc::molecule::validate_and_normalize(fx.aux_jk, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "aux_jk validate failed: " + detail);
  if (attach_ecp) {
    require(generativeqc::integrals::attach_small_core_mdf_ecp(fx.obs) > 0,
            "ECP attachment failed");
  }
  return fx;
}

// Asymmetric bent NH2 radical (mult=2, frz=1 -> n_act_a=4, n_act_b=3; no C2v symmetry degeneracy).
std::vector<Atom> nh2_atoms(double delta = 0.0) {
  return {
      Atom{7, {0.0, 0.0, 0.0}},
      Atom{1, {1.52 + delta, 1.18, 0.14}},
      Atom{1, {-1.64, 1.29 - 0.5 * delta, -0.19}},
  };
}

// Asymmetric bent BrH2 radical (mult=2, Br small-core MDF ECP -> 25 valence + 2 H = 27 e- ->
// n_occ_a=14, n_occ_b=13; with n_frozen_core=9 -> n_act_a=5, n_act_b=4).
std::vector<Atom> brh2_atoms(double delta = 0.0) {
  return {
      Atom{35, {0.0, 0.0, 0.0}},
      Atom{1, {2.72 + delta, 0.95, 0.12}},
      Atom{1, {-2.58, 1.08 - 0.5 * delta, -0.16}},
  };
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

double directional_force(const std::vector<double>& forces, const std::vector<double>& dir) {
  require(forces.size() == dir.size(), "force/dir size mismatch");
  double s = 0.0;
  for (std::size_t i = 0; i < forces.size(); ++i) s += forces[i] * dir[i];
  return s;
}

void test_radical_parity_and_fd() {
  std::cout << "[Test 1] All-electron asymmetric NH2 radical (frz=1, distinct JK/corr aux)...\n";
  const auto fx = build_fixture(nh2_atoms(0.0), 0, 2, 2, false, true);

  f12::MolecularDfCcsdF12Options can_opts{};
  can_opts.mp2_f12.df_jk_aux_system = &fx.aux_jk;
  can_opts.mp2_f12.n_frozen_core = 1;
  can_opts.mp2_f12.compute_forces = true;
  can_opts.mp2_f12.unrestricted = true;
  can_opts.enable_f12 = true;
  can_opts.triples_model = f12::F12TriplesModel::TPlus;
  const auto can_f12 =
      f12::compute_molecular_df_ccsd_f12b_cpu(fx.obs, fx.cabs, fx.aux_corr, can_opts);

  f12::MolecularDfCcsdF12Options can_conv_opts = can_opts;
  can_conv_opts.triples_model = f12::F12TriplesModel::TPlusConventionalAmplitudes;
  const auto can_conv_tp =
      f12::compute_molecular_df_ccsd_f12b_cpu(fx.obs, fx.cabs, fx.aux_corr, can_conv_opts);

  lcc::SmoothPairLocalF12UhfOptions opt_can{};
  opt_can.df_jk_aux_system = &fx.aux_jk;
  opt_can.n_frozen_core = 1;
  opt_can.enable_f12 = true;
  opt_can.enable_f12_ccsd_coupling = true;
  opt_can.include_ccsd = true;
  opt_can.compute_forces = true;
  opt_can.localize_occupied = false;
  opt_can.triples_model = lcc::SmoothTriplesModel::LocalT0;
  opt_can.enable_tplus_scaling = true;
  const auto r_can =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_can);

  require(r_can.effective_triples_model == f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes,
          "expected TPlusF12CoupledAmplitudes");
  const double dE_mp2_can =
      std::abs(r_can.local_mp2_f12_energy -
               (can_f12.mp2_ordinary_energy + can_f12.mp2_f12_correction_energy));
  const double dE_cc_can =
      std::abs(r_can.delta_local_ccsd_f12b_energy - can_f12.delta_ccsd_f12b_energy);
  const double dE_tp_can = std::abs(r_can.triples_energy - can_f12.triples_energy);
  const double dF_tot_can = max_abs_diff(r_can.total_forces, can_f12.total_forces);
  const double dF_tp_can = max_abs_diff(r_can.triples_forces, can_f12.triples_forces);
  std::cout << std::scientific << std::setprecision(3)
            << "  1A canonical parity: dE(MP2-F12)=" << dE_mp2_can << " dE(dCC)=" << dE_cc_can
            << " dE(T+_F12)=" << dE_tp_can << " dF(T+)=" << dF_tp_can << " dF(tot)=" << dF_tot_can
            << "\n";
  require(dE_mp2_can < 1.0e-12, "canonical MP2-F12 energy parity failed");
  require(dE_cc_can < 1.0e-12, "canonical dCCSD-F12b energy parity failed");
  require(dE_tp_can < 1.0e-12, "canonical T+ (F12-coupled) energy parity failed");
  require(dF_tp_can < 1.0e-10, "canonical T+ (F12-coupled) force parity failed");
  require(dF_tot_can < 1.0e-10, "canonical total force parity failed");

  lcc::SmoothPairLocalF12UhfOptions opt_conv_tp = opt_can;
  opt_conv_tp.enable_f12_ccsd_coupling = false;
  const auto r_conv_tp =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_conv_tp);
  require(r_conv_tp.effective_triples_model ==
              f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes,
          "expected TPlusConventionalAmplitudes");
  const double dE_tp_conv = std::abs(r_conv_tp.triples_energy - can_conv_tp.triples_energy);
  const double dF_tp_conv = max_abs_diff(r_conv_tp.triples_forces, can_conv_tp.triples_forces);
  std::cout << "  1C TPlusConventionalAmplitudes parity: dE=" << dE_tp_conv << " dF=" << dF_tp_conv
            << "\n";
  require(dE_tp_conv < 1.0e-12, "TPlusConventionalAmplitudes energy parity failed");
  require(dF_tp_conv < 1.0e-10, "TPlusConventionalAmplitudes force parity failed");

  lcc::SmoothPairLocalF12UhfOptions opt_loc = opt_can;
  opt_loc.localize_occupied = true;
  opt_loc.triples_model = lcc::SmoothTriplesModel::None;
  opt_loc.enable_tplus_scaling = false;
  const auto r_loc =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_loc);
  const double dE_mp2_rot = std::abs(r_loc.local_mp2_f12_energy - r_can.local_mp2_f12_energy);
  const double dE_cc_rot =
      std::abs(r_loc.delta_local_ccsd_f12b_energy - r_can.delta_local_ccsd_f12b_energy);
  const double dF_mp2_rot = max_abs_diff(r_loc.local_mp2_f12_forces, r_can.local_mp2_f12_forces);
  const double dF_cc_rot =
      max_abs_diff(r_loc.delta_local_ccsd_f12b_forces, r_can.delta_local_ccsd_f12b_forces);
  std::cout << "  1B rotation invariance (loc vs can): dE(MP2-F12)=" << dE_mp2_rot
            << " dE(dCC)=" << dE_cc_rot << " dF(MP2-F12)=" << dF_mp2_rot << " dF(dCC)=" << dF_cc_rot
            << "\n";
  require(dE_mp2_rot < 1.0e-12, "localized UHF MP2-F12 rotation invariance energy failed");
  require(dE_cc_rot < 1.0e-12, "localized UHF dCCSD-F12b rotation invariance energy failed");
  require(dF_mp2_rot < 1.0e-10, "localized UHF MP2-F12 rotation invariance force failed");
  require(dF_cc_rot < 1.0e-10, "localized UHF dCCSD-F12b rotation invariance force failed");

  lcc::SmoothPairLocalF12UhfOptions opt_z = opt_loc;
  opt_z.enable_pno_filter = true;
  opt_z.pno_n_lo = 1.0;
  opt_z.pno_n_hi = 2.0;
  const auto r_z = lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_z);
  const double max_fz = max_abs_diff(r_z.delta_local_ccsd_f12b_forces, std::vector<double>(9, 0.0));
  std::cout << "  1D zero-PNO limit: |dE_CC|=" << std::abs(r_z.delta_local_ccsd_f12b_energy)
            << " max|dF_CC|=" << max_fz << "\n";
  require(std::abs(r_z.delta_local_ccsd_f12b_energy) < 1.0e-12, "zero-PNO energy failed");
  require(max_fz < 1.0e-10, "zero-PNO force failed");

  for (bool use_scalar : {false, true}) {
    lcc::SmoothPairLocalF12UhfOptions opt_fd{};
    opt_fd.df_jk_aux_system = &fx.aux_jk;
    opt_fd.n_frozen_core = 1;
    opt_fd.enable_f12 = true;
    opt_fd.enable_f12_ccsd_coupling = true;
    opt_fd.include_ccsd = true;
    opt_fd.localize_occupied = true;
    opt_fd.enable_pair_screening = true;
    opt_fd.pair_lo = 0.01;
    opt_fd.pair_hi = 0.40;
    opt_fd.enable_pao_domain = true;
    opt_fd.pao_lo = 0.05;
    opt_fd.pao_hi = 0.45;
    opt_fd.enable_local_fitting = true;
    opt_fd.fit_lo = 0.05;
    opt_fd.fit_hi = 0.45;
    opt_fd.enable_local_cabs = true;
    opt_fd.cabs_lo = 0.05;
    opt_fd.cabs_hi = 0.45;
    opt_fd.enable_mp2_pno = true;
    opt_fd.mp2_n_lo = 1.0e-7;
    opt_fd.mp2_n_hi = 5.0e-5;
    opt_fd.enable_pno_filter = true;
    opt_fd.pno_n_lo = 1.0e-4;
    opt_fd.pno_n_hi = 5.0e-3;
    opt_fd.triples_model = lcc::SmoothTriplesModel::LocalT0;
    opt_fd.enable_tplus_scaling = true;
    if (use_scalar) opt_fd.linalg_plan.provider = generativeqc::tensor::CpuLinalgProvider::scalar;

    opt_fd.compute_forces = true;
    const auto r0 =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_fd);
    require(std::abs(r0.local_mp2_f12_energy) > 1.0e-3, "expected nonzero local MP2-F12");
    require(std::abs(r0.delta_local_ccsd_f12b_energy) > 1.0e-5, "expected nonzero dCCSD-F12b");
    require(std::abs(r0.triples_energy) > 1.0e-6, "expected nonzero (T+)");

    const std::vector<double> dir = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5, 0.0};
    const double h = 5.0e-4;
    opt_fd.compute_forces = false;
    auto eval_shifted = [&](double delta) {
      const auto fxs = build_fixture(nh2_atoms(delta), 0, 2, 2, false, true);
      auto o = opt_fd;
      o.df_jk_aux_system = &fxs.aux_jk;
      return lcc::compute_smooth_pair_local_f12_uhf_cpu(fxs.obs, fxs.cabs, fxs.aux_corr, o);
    };
    const auto rp1 = eval_shifted(+h);
    const auto rm1 = eval_shifted(-h);
    const auto rp2 = eval_shifted(+2.0 * h);
    const auto rm2 = eval_shifted(-2.0 * h);
    auto richardson_f = [&](double ep1, double em1, double ep2, double em2) {
      return -(8.0 * (ep1 - em1) - (ep2 - em2)) / (12.0 * h);
    };

    const double err_mp2 =
        std::abs(directional_force(r0.local_mp2_f12_forces, dir) -
                 richardson_f(rp1.local_mp2_f12_energy, rm1.local_mp2_f12_energy,
                              rp2.local_mp2_f12_energy, rm2.local_mp2_f12_energy));
    const double err_cc =
        std::abs(directional_force(r0.delta_local_ccsd_f12b_forces, dir) -
                 richardson_f(rp1.delta_local_ccsd_f12b_energy, rm1.delta_local_ccsd_f12b_energy,
                              rp2.delta_local_ccsd_f12b_energy, rm2.delta_local_ccsd_f12b_energy));
    const double err_tp = std::abs(directional_force(r0.triples_forces, dir) -
                                   richardson_f(rp1.triples_energy, rm1.triples_energy,
                                                rp2.triples_energy, rm2.triples_energy));
    const double err_tot = std::abs(
        directional_force(r0.total_forces, dir) -
        richardson_f(rp1.total_energy, rm1.total_energy, rp2.total_energy, rm2.total_energy));
    std::cout << "  1E partial-weight FD (" << (use_scalar ? "scalar" : "auto")
              << "): err(MP2-F12)=" << err_mp2 << " err(dCC)=" << err_cc << " err(T+)=" << err_tp
              << " err(tot)=" << err_tot << "\n";
    require(err_mp2 < 1.0e-8, "partial-weight UHF MP2-F12 FD failed");
    require(err_cc < 1.0e-8, "partial-weight UHF dCCSD-F12b FD failed");
    require(err_tp < 1.0e-8, "partial-weight UHF (T+) FD failed");
    require(err_tot < 1.0e-8, "partial-weight UHF total FD failed");
  }

  // (1F) Truncated DF metric (metric_relative_threshold=0.05) full-support local-fit recovery +
  //      exact Daleckii-Krein spectral pullback directional FD (#3621 §2c).
  {
    lcc::SmoothPairLocalF12UhfOptions opt_glob{};
    opt_glob.df_jk_aux_system = &fx.aux_jk;
    opt_glob.slater_beta = 1.0;
    opt_glob.n_frozen_core = 1;
    opt_glob.enable_f12 = true;
    opt_glob.include_ccsd = false;
    opt_glob.compute_forces = true;
    opt_glob.enable_local_fitting = false;
    opt_glob.metric_relative_threshold = 0.05;
    const auto rg =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_glob);

    auto opt_loc = opt_glob;
    opt_loc.enable_local_fitting = true;
    opt_loc.fit_lo = 0.0;
    opt_loc.fit_hi = 1.0e-6;  // saturated weights: w_aux == 1 everywhere
    const auto rl =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_loc);
    const double dE_trunc = std::abs(rl.total_energy - rg.total_energy);
    const double dF_trunc = max_abs_diff(rl.total_forces, rg.total_forces);

    auto opt_part = opt_glob;
    opt_part.enable_local_fitting = true;
    opt_part.fit_lo = 0.1;
    opt_part.fit_hi = 0.9;
    const auto rp0 =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx.obs, fx.cabs, fx.aux_corr, opt_part);
    opt_part.compute_forces = false;
    const double h = 1.0e-4;
    const std::vector<double> dir = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5, 0.0};
    auto eval_trunc = [&](double step) {
      const auto fxs = build_fixture(nh2_atoms(step), 0, 2, 2, false, true);
      auto o = opt_part;
      o.df_jk_aux_system = &fxs.aux_jk;
      return lcc::compute_smooth_pair_local_f12_uhf_cpu(fxs.obs, fxs.cabs, fxs.aux_corr, o);
    };
    const auto rpp1 = eval_trunc(+h);
    const auto rpm1 = eval_trunc(-h);
    const auto rpp2 = eval_trunc(+2.0 * h);
    const auto rpm2 = eval_trunc(-2.0 * h);
    const double rich_e =
        -(8.0 * (rpp1.total_energy - rpm1.total_energy) - (rpp2.total_energy - rpm2.total_energy)) /
        (12.0 * h);
    const double rich_mp2 = -(8.0 * (rpp1.local_mp2_f12_energy - rpm1.local_mp2_f12_energy) -
                              (rpp2.local_mp2_f12_energy - rpm2.local_mp2_f12_energy)) /
                            (12.0 * h);
    const double fd_trunc = std::abs(directional_force(rp0.total_forces, dir) - rich_e);
    const double fd_mp2 = std::abs(directional_force(rp0.local_mp2_f12_forces, dir) - rich_mp2);
    std::cout << std::scientific << std::setprecision(3)
              << "  1F truncated-metric local fit: full-support |dE|=" << dE_trunc
              << " max|dF|=" << dF_trunc << " partial-weight Richardson FD err(tot)=" << fd_trunc
              << " err(MP2-F12)=" << fd_mp2 << "\n";
    require(dE_trunc < 1.0e-12 && dF_trunc < 1.0e-10,
            "Full-support truncated-metric local fit diverged from global fit");
    require(fd_trunc < 1.0e-8 && fd_mp2 < 1.0e-9,
            "Partial-weight truncated-metric local-fit FD failed");
  }
}

void test_separated_fragment_and_zero_denom() {
  std::cout
      << "[Test 2] Separated-fragment additivity & zero-denominator boundary for UHF (T+)...\n";
  {
    const std::vector<double> mp2 = {-0.02, 0.0};
    const std::vector<double> f12v = {-0.005, 0.0};
    const std::vector<double> tr = {-0.001, 0.0};
    const std::array<bool, 2> active_all = {false, false};
    bool threw = false;
    try {
      (void)f12::compute_tplus_correction_cpu(mp2, f12v, tr, active_all);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "active orbital with M_i == 0 must throw std::invalid_argument");
    const std::array<bool, 2> second_inactive = {false, true};
    const auto ok = f12::compute_tplus_correction_cpu(mp2, f12v, tr, second_inactive);
    require(std::abs(ok.energy - (-0.001 * (-0.025 / -0.02))) < 1.0e-14,
            "structurally inactive orbital scaling mismatch");
  }

  const auto a_atoms = nh2_atoms(0.0);
  const std::vector<Atom> b_atoms = {Atom{1, {45.0, 0.0, 0.0}}, Atom{1, {46.42, 0.0, 0.0}}};
  std::vector<Atom> ab_atoms = a_atoms;
  ab_atoms.insert(ab_atoms.end(), b_atoms.begin(), b_atoms.end());

  const auto fx_a = build_fixture(a_atoms, 0, 2, 2, false, false);
  const auto fx_b = build_fixture(b_atoms, 0, 1, 2, false, false);
  const auto fx_ab = build_fixture(ab_atoms, 0, 2, 2, false, false);

  lcc::SmoothPairLocalF12UhfOptions opt{};
  opt.n_frozen_core = 1;
  opt.enable_f12 = true;
  opt.include_ccsd = true;
  opt.localize_occupied = false;
  opt.triples_model = lcc::SmoothTriplesModel::LocalT0;
  opt.enable_tplus_scaling = true;
  const auto ra =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx_a.obs, fx_a.cabs, fx_a.aux_corr, opt);
  opt.n_frozen_core = 0;
  const auto rb =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx_b.obs, fx_b.cabs, fx_b.aux_corr, opt);
  opt.n_frozen_core = 1;
  const auto rab =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx_ab.obs, fx_ab.cabs, fx_ab.aux_corr, opt);
  const double dE_add = std::abs(rab.triples_energy - (ra.triples_energy + rb.triples_energy));
  std::cout << std::scientific << std::setprecision(3)
            << "  2B separated-fragment UHF (T+) additivity: E(AB)=" << rab.triples_energy
            << " E(A)+E(B)=" << (ra.triples_energy + rb.triples_energy) << " |diff|=" << dE_add
            << "\n";
  require(std::abs(rab.triples_energy) > 1.0e-5, "expected nonzero separated-fragment (T+)");
  require(dE_add < 1.0e-9, "separated-fragment UHF (T+) additivity failed");
}

void test_ecp_brh2_local_f12_and_fd() {
  std::cout << "[Test 3] ECP-bearing heavy-center BrH2 (ECP10MDF, l <= 6 aux/CABS)...\n";
  const auto fx0 = build_fixture(brh2_atoms(0.0), 0, 2, 2, true, false);
  lcc::SmoothPairLocalF12UhfOptions opt{};
  opt.n_frozen_core = 9;
  opt.enable_f12 = true;
  opt.enable_f12_ccsd_coupling = true;
  opt.include_ccsd = true;
  opt.localize_occupied = true;
  opt.enable_pair_screening = true;
  opt.pair_lo = 0.005;
  opt.pair_hi = 0.35;
  opt.enable_local_fitting = true;
  opt.fit_lo = 0.02;
  opt.fit_hi = 0.35;
  opt.enable_local_cabs = true;
  opt.cabs_lo = 0.02;
  opt.cabs_hi = 0.35;
  opt.enable_pno_filter = true;
  opt.pno_n_lo = 1.0e-4;
  opt.pno_n_hi = 5.0e-3;
  opt.compute_forces = true;

  const auto r0 = lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr, opt);
  require(std::abs(r0.mp2_f12_correction_energy) > 1.0e-3, "expected nonzero ECP F12 energy");
  require(std::abs(r0.delta_local_ccsd_f12b_energy) > 1.0e-4, "expected nonzero ECP dCC energy");

  const std::vector<double> dir = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5, 0.0};
  const double h = 1.0e-4;
  opt.compute_forces = false;
  const auto fxp = build_fixture(brh2_atoms(+h), 0, 2, 2, true, false);
  const auto fxm = build_fixture(brh2_atoms(-h), 0, 2, 2, true, false);
  const auto rp = lcc::compute_smooth_pair_local_f12_uhf_cpu(fxp.obs, fxp.cabs, fxp.aux_corr, opt);
  const auto rm = lcc::compute_smooth_pair_local_f12_uhf_cpu(fxm.obs, fxm.cabs, fxm.aux_corr, opt);

  const double err_mp2 =
      std::abs(directional_force(r0.local_mp2_f12_forces, dir) -
               (-(rp.local_mp2_f12_energy - rm.local_mp2_f12_energy) / (2.0 * h)));
  const double err_cc =
      std::abs(directional_force(r0.delta_local_ccsd_f12b_forces, dir) -
               (-(rp.delta_local_ccsd_f12b_energy - rm.delta_local_ccsd_f12b_energy) / (2.0 * h)));
  const double err_tot = std::abs(directional_force(r0.total_forces, dir) -
                                  (-(rp.total_energy - rm.total_energy) / (2.0 * h)));
  std::cout << std::scientific << std::setprecision(3)
            << "  3 ECP BrH2 FD: E_F12=" << r0.mp2_f12_correction_energy
            << " dE_CC=" << r0.delta_local_ccsd_f12b_energy << " err(MP2-F12)=" << err_mp2
            << " err(dCC)=" << err_cc << " err(tot)=" << err_tot << "\n";
  require(err_mp2 < 1.0e-8, "ECP BrH2 MP2-F12 FD failed");
  require(err_cc < 1.0e-8, "ECP BrH2 dCCSD-F12b FD failed");
  require(err_tot < 1.0e-8, "ECP BrH2 total FD failed");
}

void test_two_cardinal_public_focal_and_warm_start() {
  std::cout << "[Test 4] Two-cardinal public focal + UHF cross_basis_warm_start (NH2 & BrH2)...\n";
  auto run_focal_case = [&](const char* label, const std::vector<Atom>& atoms0,
                            const std::vector<Atom>& atomsp, const std::vector<Atom>& atomsm,
                            bool attach_ecp, bool distinct_jk, std::size_t n_frz,
                            bool enable_tplus) {
    auto build_req = [&](const std::vector<Atom>& atoms, bool warm, bool forces) {
      const auto fx2 = build_fixture(atoms, 0, 2, 2, attach_ecp, distinct_jk);
      const auto fx3 = build_fixture(atoms, 0, 2, 3, attach_ecp, distinct_jk);
      f12::F12FocalRequest req{};
      req.primary_slot.obs_system = fx2.obs;
      req.primary_slot.cabs_system = fx2.cabs;
      req.primary_slot.df_aux_system = fx2.aux_corr;
      if (distinct_jk) req.primary_slot.df_jk_aux_system = fx2.aux_jk;
      req.primary_slot.cardinal = 2;
      req.high_cardinal_slot = f12::F12BasisSlot{};
      req.high_cardinal_slot->obs_system = fx3.obs;
      req.high_cardinal_slot->cabs_system = fx3.cabs;
      req.high_cardinal_slot->df_aux_system = fx3.aux_corr;
      if (distinct_jk) req.high_cardinal_slot->df_jk_aux_system = fx3.aux_jk;
      req.high_cardinal_slot->cardinal = 3;
      req.ccsd_slot = req.primary_slot;
      req.unrestricted = true;
      req.ccsd_enable_f12 = true;
      req.triples_model = enable_tplus ? f12::F12TriplesModel::TPlus : f12::F12TriplesModel::None;
      req.n_frozen_core = n_frz;
      req.cross_basis_warm_start = warm;
      req.compute_forces = forces;
      req.smooth_dlpno.enabled = true;
      req.smooth_dlpno.full_canonical = false;
      req.smooth_dlpno.use_pair_local_f12 = true;
      req.smooth_dlpno.localize_occupied = true;
      req.smooth_dlpno.enable_pair_screening = true;
      req.smooth_dlpno.pair_lo = 0.005;
      req.smooth_dlpno.pair_hi = 0.35;
      req.smooth_dlpno.pno_n_lo = 1.0e-4;
      req.smooth_dlpno.pno_n_hi = 5.0e-3;
      return req;
    };

    const auto r_warm = f12::execute_f12_focal_cpu(build_req(atoms0, true, true));
    const auto r_cold = f12::execute_f12_focal_cpu(build_req(atoms0, false, false));

    require(r_warm.is_unrestricted && r_warm.used_smooth_dlpno && r_warm.is_pair_local_f12,
            std::string(label) + ": expected UHF smooth pair-local F12 provenance");
    require(std::abs(r_warm.total_energy - r_cold.total_energy) < 1.0e-10,
            std::string(label) + ": warm vs cold focal total energy mismatch");

    double e_sum = 0.0;
    for (const auto& c : r_warm.components) e_sum += c.weight * c.energy;
    require(std::abs(e_sum - r_warm.total_energy) < 1.0e-12,
            std::string(label) + ": component energy reconstruction mismatch");

    require(r_warm.diagnostics.slot_stability_reports.size() >= 2,
            std::string(label) + ": missing slot_stability_reports");
    const auto& hi_warm = r_warm.diagnostics.slot_stability_reports[1];
    const auto& hi_cold = r_cold.diagnostics.slot_stability_reports[1];
    require(hi_warm.slot_name == "high_cardinal" && hi_warm.warm_started &&
                hi_warm.projection_min_singular_value > 0.5 &&
                hi_warm.projection_min_singular_value_beta > 0.5,
            std::string(label) + ": upper cardinal UHF warm-start provenance failed");
    require(!hi_cold.warm_started && hi_cold.projection_min_singular_value == 0.0 &&
                hi_cold.projection_min_singular_value_beta == 0.0,
            std::string(label) + ": cold-start toggle provenance failed");

    const auto fx2 = build_fixture(atoms0, 0, 2, 2, attach_ecp, distinct_jk);
    const auto fx3 = build_fixture(atoms0, 0, 2, 3, attach_ecp, distinct_jk);
    lcc::SmoothDlpnoFocalRequest sreq{};
    sreq.primary_slot = {fx2.obs,
                         fx2.cabs,
                         fx2.aux_corr,
                         distinct_jk ? std::optional<System>(fx2.aux_jk) : std::nullopt,
                         2,
                         1.0};
    sreq.high_cardinal_slot =
        lcc::SmoothDlpnoFocalSlot{fx3.obs,
                                  fx3.cabs,
                                  fx3.aux_corr,
                                  distinct_jk ? std::optional<System>(fx3.aux_jk) : std::nullopt,
                                  3,
                                  1.0};
    sreq.force_uhf = true;
    sreq.enable_f12 = true;
    sreq.use_pair_local_f12 = true;
    sreq.include_ccsd = false;
    sreq.cross_basis_warm_start = true;
    sreq.uhf_options.n_frozen_core = n_frz;
    const auto sres = lcc::execute_smooth_dlpno_focal_cpu(sreq);
    require(sres.slot_warm_start_records.size() >= 2, "missing slot_warm_start_records");
    const auto& wrec = sres.slot_warm_start_records[1];
    require(wrec.initial_guess_mode == "projected_warm_start" &&
                wrec.post_scf_occupied_overlap_alpha > 0.9 &&
                wrec.post_scf_occupied_overlap_beta > 0.9,
            std::string(label) + ": post-SCF alpha/beta occupied overlap failed");

    const std::vector<double> dir = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5, 0.0};
    const double h = 1.0e-4;
    const auto rp = f12::execute_f12_focal_cpu(build_req(atomsp, true, false));
    const auto rm = f12::execute_f12_focal_cpu(build_req(atomsm, true, false));
    const double fd_err = std::abs(directional_force(r_warm.total_forces, dir) -
                                   (-(rp.total_energy - rm.total_energy) / (2.0 * h)));
    std::cout << std::scientific << std::setprecision(3) << "  4 " << label
              << ": E_tot=" << r_warm.total_energy << " sv_proj=("
              << hi_warm.projection_min_singular_value << ","
              << hi_warm.projection_min_singular_value_beta << ") post_scf_ov=("
              << wrec.post_scf_occupied_overlap_alpha << "," << wrec.post_scf_occupied_overlap_beta
              << ") fd_err=" << fd_err << "\n";
    require(fd_err < 1.0e-7, std::string(label) + ": two-cardinal public focal FD failed");
  };

  const double h = 1.0e-4;
  run_focal_case("NH2-radical", nh2_atoms(0.0), nh2_atoms(+h), nh2_atoms(-h), false, true, 1, true);
  run_focal_case("BrH2-ECP", brh2_atoms(0.0), brh2_atoms(+h), brh2_atoms(-h), true, false, 9,
                 false);
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_uhf_pair_local_f12() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cout << "[Test 5] Skipping CUDA UHF check (no CUDA device visible).\n";
    return;
  }
  std::cout << "[Test 5] Live CUDA UHF pair-local F12b + (T+) parity & FD...\n";
  const auto fx0 = build_fixture(nh2_atoms(0.0), 0, 2, 2, false, true);
  lcc::SmoothPairLocalF12UhfOptions opt{};
  opt.df_jk_aux_system = &fx0.aux_jk;
  opt.n_frozen_core = 1;
  opt.enable_f12 = true;
  opt.enable_f12_ccsd_coupling = true;
  opt.include_ccsd = true;
  opt.compute_forces = true;
  opt.localize_occupied = true;
  opt.enable_pair_screening = true;
  opt.pair_lo = 0.01;
  opt.pair_hi = 0.40;
  opt.enable_pno_filter = true;
  opt.pno_n_lo = 1.0e-4;
  opt.pno_n_hi = 5.0e-3;
  opt.triples_model = lcc::SmoothTriplesModel::LocalT0;
  opt.enable_tplus_scaling = true;

  const auto r_cpu =
      lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr, opt);
  const auto r_gpu =
      lcc::compute_smooth_pair_local_f12_uhf_cuda_device(fx0.obs, fx0.cabs, fx0.aux_corr, 0, opt);
  require(r_gpu.cuda_forward_batches > 0 && r_gpu.cuda_reverse_batches > 0,
          "expected live CUDA batches on UHF pair-local F12b");
  const double dE = std::abs(r_gpu.total_energy - r_cpu.total_energy);
  const double dF = max_abs_diff(r_gpu.total_forces, r_cpu.total_forces);

  const std::vector<double> dir = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.5, 0.0};
  const double h = 1.0e-4;
  opt.compute_forces = false;
  const auto fxp = build_fixture(nh2_atoms(+h), 0, 2, 2, false, true);
  const auto fxm = build_fixture(nh2_atoms(-h), 0, 2, 2, false, true);
  opt.df_jk_aux_system = &fxp.aux_jk;
  const auto rp =
      lcc::compute_smooth_pair_local_f12_uhf_cuda_device(fxp.obs, fxp.cabs, fxp.aux_corr, 0, opt);
  opt.df_jk_aux_system = &fxm.aux_jk;
  const auto rm =
      lcc::compute_smooth_pair_local_f12_uhf_cuda_device(fxm.obs, fxm.cabs, fxm.aux_corr, 0, opt);
  const double fd_err = std::abs(directional_force(r_gpu.total_forces, dir) -
                                 (-(rp.total_energy - rm.total_energy) / (2.0 * h)));
  std::cout << std::scientific << std::setprecision(3) << "  5 CUDA UHF parity: |dE|=" << dE
            << " max|dF|=" << dF << " gpu_fd_err=" << fd_err
            << " fwd_batches=" << r_gpu.cuda_forward_batches
            << " rev_batches=" << r_gpu.cuda_reverse_batches << "\n";
  require(dE < 1.0e-12, "CUDA UHF energy parity failed");
  require(dF < 1.0e-10, "CUDA UHF force parity failed");
  require(fd_err < 1.0e-8, "CUDA UHF directional FD failed");
  require(r_gpu.cc_backend_name == "cuda" && r_gpu.cuda_peak_device_bytes > 0,
          "Expected CUDA CC backend and positive peak device bytes");

  // Independent device-memory lower bound: subtract the fixed cuBLAS optional workspace allowance
  // before checking live NH2 buffers, and verify on a moderately virtual-rich UccsdIntegralsView
  // that omitting either retained tau buffers or mixed-spin triples slabs would fail the bound.
  {
    // Fixed overhead = CudaContractionContext::kOptionalWorkspaceBytes (4 MiB) + sizeof(int).
    constexpr std::size_t kFixedOverheadBytes = (4ULL << 20) + sizeof(int);
    require(r_gpu.cuda_peak_device_bytes > kFixedOverheadBytes,
            "CUDA device preflight must exceed fixed cuBLAS workspace overhead");
    const std::size_t oa = r_gpu.n_occ_alpha_full - r_gpu.n_frozen_core;
    const std::size_t ob = r_gpu.n_occ_beta_full - r_gpu.n_frozen_core;
    const std::size_t va = r_gpu.n_obs_ao - r_gpu.n_occ_alpha_full;
    const std::size_t vb = r_gpu.n_obs_ao - r_gpu.n_occ_beta_full;
    const std::size_t n_aux = molecule::ao_count(fx0.aux_corr);
    const std::size_t doubles = oa * oa * va * va + ob * ob * vb * vb + oa * ob * va * vb;
    const std::size_t amps = oa * va + ob * vb + doubles;
    const std::size_t vmax = std::max(va, vb);
    const std::size_t mixed_slabs_rev =
        4 * (va * va * va + va * vb * vb) + va * va * vb + 2 * (oa * ob * va * vb);
    const std::size_t df_factors = n_aux * (oa * va + ob * vb + va * va + vb * vb);
    const std::size_t indep_floor_bytes =
        (2 * df_factors + 2 * amps + doubles + 2 * vmax * vmax * vmax + mixed_slabs_rev) *
        sizeof(double);
    require(r_gpu.cuda_peak_device_bytes - kFixedOverheadBytes >= indep_floor_bytes,
            "CUDA device preflight (net of fixed workspace) must exceed live NH2 buffer floor");

    // Sensitivity check with V >> O (oa=4, ob=3, va=12, vb=13, n_aux=32) so mixed-spin triples
    // slabs strictly dominate the 4*amp reverse CC differential.
    const std::size_t soa = 4, sob = 3, sva = 12, svb = 13, snaux = 32;
    std::vector<double> foo_a(soa * soa, 0.0), fov_a(soa * sva, 0.0), fvv_a(sva * sva, 0.0);
    std::vector<double> foo_b(sob * sob, 0.0), fov_b(sob * svb, 0.0), fvv_b(svb * svb, 0.0);
    std::vector<double> goooo_aa(soa * soa * soa * soa, 0.0), goooo_bb(sob * sob * sob * sob, 0.0),
        goooo_ab(soa * sob * soa * sob, 0.0);
    std::vector<double> gooov_aa(soa * soa * soa * sva, 0.0), gooov_bb(sob * sob * sob * svb, 0.0),
        gooov_ab(soa * sob * soa * svb, 0.0), gooov_ba(sob * soa * sob * sva, 0.0);
    std::vector<double> goovv_aa(soa * soa * sva * sva, 0.0), goovv_bb(sob * sob * svb * svb, 0.0),
        goovv_ab(soa * sob * sva * svb, 0.0);
    std::vector<double> govov_aa(soa * sva * soa * sva, 0.0), govov_bb(sob * svb * sob * svb, 0.0),
        govov_ab(soa * svb * soa * svb, 0.0), govov_ba(sob * sva * sob * sva, 0.0);
    std::vector<double> ba_ov(snaux * soa * sva, 0.0), ba_vv(snaux * sva * sva, 0.0);
    std::vector<double> bb_ov(snaux * sob * svb, 0.0), bb_vv(snaux * svb * svb, 0.0);
    f12::detail::UccsdIntegralsView sv{};
    sv.oa = soa;
    sv.ob = sob;
    sv.va = sva;
    sv.vb = svb;
    sv.n_aux = snaux;
    sv.foo_a = foo_a;
    sv.fov_a = fov_a;
    sv.fvv_a = fvv_a;
    sv.foo_b = foo_b;
    sv.fov_b = fov_b;
    sv.fvv_b = fvv_b;
    sv.goooo_aa = goooo_aa;
    sv.goooo_bb = goooo_bb;
    sv.goooo_ab = goooo_ab;
    sv.gooov_aa = gooov_aa;
    sv.gooov_bb = gooov_bb;
    sv.gooov_ab = gooov_ab;
    sv.gooov_ba = gooov_ba;
    sv.goovv_aa = goovv_aa;
    sv.goovv_bb = goovv_bb;
    sv.goovv_ab = goovv_ab;
    sv.govov_aa = govov_aa;
    sv.govov_bb = govov_bb;
    sv.govov_ab = govov_ab;
    sv.govov_ba = govov_ba;
    sv.ba_ov = ba_ov;
    sv.ba_vv = ba_vv;
    sv.bb_ov = bb_ov;
    sv.bb_vv = bb_vv;
    const std::size_t s_doubles = goovv_aa.size() + goovv_bb.size() + goovv_ab.size();
    const std::size_t s_amps = soa * sva + sob * svb + s_doubles;
    const std::size_t s_ints =
        foo_a.size() + fov_a.size() + fvv_a.size() + foo_b.size() + fov_b.size() + fvv_b.size() +
        goooo_aa.size() + goooo_bb.size() + goooo_ab.size() + gooov_aa.size() + gooov_bb.size() +
        gooov_ab.size() + gooov_ba.size() + goovv_aa.size() + goovv_bb.size() + goovv_ab.size() +
        govov_aa.size() + govov_bb.size() + govov_ab.size() + govov_ba.size() + ba_ov.size() +
        ba_vv.size() + bb_ov.size() + bb_vv.size();
    const std::size_t est_fwd =
        f12::detail::UhfCcsdCudaEngine::estimate_device_bytes(sv, 32, false, false);
    require(est_fwd - kFixedOverheadBytes >= (s_ints + 2 * s_amps + s_doubles) * sizeof(double),
            "Forward CUDA estimate must charge retained tau buffers when n_aux > 0");
    const std::size_t est_rev_cc =
        f12::detail::UhfCcsdCudaEngine::estimate_device_bytes(sv, 32, true, false);
    const std::size_t est_rev_tri =
        f12::detail::UhfCcsdCudaEngine::estimate_device_bytes(sv, 32, true, true);
    const std::size_t abb_slabs =
        4 * (svb * svb * svb) + 4 * (svb * sva * sva) + (svb * svb * sva) + 6 * goovv_ab.size();
    const std::size_t min_tri_payload =
        (2 * s_ints + 2 * s_amps + s_doubles + 2 * (svb * svb * svb) + abb_slabs) * sizeof(double);
    require(est_rev_tri > est_rev_cc && est_rev_tri - kFixedOverheadBytes >= min_tri_payload,
            "Triples CUDA estimate must price mixed-spin slabs, spin-flip buffers, and tau");
  }

  // Tight device_memory_budget_bytes (including 1 byte below the exact forces+triples preflight)
  // falls back cleanly to CPU CC with exact energy and force parity.
  auto opt_tight_dev = opt;
  opt_tight_dev.compute_forces = true;
  opt_tight_dev.df_jk_aux_system = &fx0.aux_jk;
  opt_tight_dev.device_memory_budget_bytes = r_gpu.cuda_peak_device_bytes - 1;
  const auto r_fb = lcc::compute_smooth_pair_local_f12_uhf_cuda_device(
      fx0.obs, fx0.cabs, fx0.aux_corr, 0, opt_tight_dev);
  require(r_fb.cc_backend_name == "cpu" &&
              std::abs(r_fb.total_energy - r_cpu.total_energy) < 1e-12 &&
              max_abs_diff(r_fb.total_forces, r_cpu.total_forces) < 1e-10,
          "Near-budget CUDA forces+triples device_memory_budget_bytes should fall back cleanly "
          "to CPU with exact energy and force parity");
}
#endif

void test_host_budget_and_gmres_headroom() {
  std::cout << "[Test 6] Host budget (non-F12 local-fit + zero GMRES headroom)...\n";
  const auto fx0 = build_fixture(nh2_atoms(0.0), 0, 2, 2, false, true);
  lcc::SmoothPairLocalF12UhfOptions opt{};
  opt.df_jk_aux_system = &fx0.aux_jk;
  opt.n_frozen_core = 1;
  opt.enable_f12 = true;
  opt.enable_f12_ccsd_coupling = true;
  opt.include_ccsd = true;
  opt.compute_forces = true;
  opt.localize_occupied = true;
  opt.enable_pair_screening = true;
  opt.pair_lo = 0.01;
  opt.pair_hi = 0.40;
  opt.enable_pno_filter = true;
  opt.pno_n_lo = 1.0e-4;
  opt.pno_n_hi = 5.0e-3;
  opt.triples_model = lcc::SmoothTriplesModel::LocalT0;
  opt.enable_tplus_scaling = true;

  auto opt_tiny_host = opt;
  opt_tiny_host.host_memory_budget_bytes = 256;
  bool threw_host = false;
  try {
    (void)lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr,
                                                     opt_tiny_host);
  } catch (const std::runtime_error&) {
    threw_host = true;
  }
  require(threw_host, "Tiny host_memory_budget_bytes must fail closed on UHF pair-local F12");

  // Non-F12 local-fit pair slice accounting: pass an empty CABS system so n_ri == n_obs exactly,
  // compute the full dense MP2 working set (including s_pao_ord + t2_seed + s_ord + t2_mp2_ord +
  // g_loc) plus 4-slice vs 13-slice retained caches independently, and verify:
  //   (1) MP2-only non-local-fit rejects a budget below the 5-doubles-set dense MP2 footprint,
  //   (2) a budget strictly between exact 4-slice and exact 13-slice requirements fails at the
  //       retained-cache preflight (restoring 4-slice would let it pass and fail the test), and
  //   (3) a budget just above the 13-slice requirement succeeds.
  System empty_cabs = fx0.obs;
  empty_cabs.shells.clear();
  auto opt_nof12_fit = opt;
  opt_nof12_fit.enable_f12 = false;
  opt_nof12_fit.enable_f12_ccsd_coupling = false;
  opt_nof12_fit.enable_tplus_scaling = false;
  opt_nof12_fit.enable_local_fitting = true;
  opt_nof12_fit.compute_forces = true;
  {
    const std::size_t n_obs = molecule::ao_count(fx0.obs);
    const std::size_t n_aux = molecule::ao_count(fx0.aux_corr);
    // NH2 neutral doublet (9 electrons => 5 alpha, 4 beta) with n_frozen_core = 1 => oa=4, ob=3.
    const std::size_t oa = 4, ob = 3;
    const std::size_t va = n_obs - 5, vb = n_obs - 4;
    const std::size_t s2aa = oa * oa * va * va, s2bb = ob * ob * vb * vb, s2ab = oa * ob * va * vb;
    const std::size_t doubles = s2aa + s2bb + s2ab;
    const std::size_t goooo = oa * oa * oa * oa + ob * ob * ob * ob + oa * ob * oa * ob;
    const std::size_t gooov =
        oa * oa * oa * va + ob * ob * ob * vb + oa * ob * oa * vb + ob * oa * ob * va;
    const std::size_t g_int =
        goooo + gooov + 2 * doubles + s2ab + n_aux * (oa * va + ob * vb + va * va + vb * vb);
    const std::size_t mp2_base_elems =
        4 * n_obs * n_obs + n_aux * n_aux + 2 * n_aux * n_obs * n_obs + g_int + 5 * doubles;
    const std::size_t mp2_base_bytes = mp2_base_elems * sizeof(double);

    // (1) Pure MP2-only (non-F12, non-local-fit) must reject budget == mp2_base_bytes - 1.
    auto opt_mp2_only = opt_nof12_fit;
    opt_mp2_only.enable_local_fitting = false;
    opt_mp2_only.include_ccsd = false;
    opt_mp2_only.triples_model = lcc::SmoothTriplesModel::None;
    opt_mp2_only.compute_forces = false;
    opt_mp2_only.host_memory_budget_bytes = mp2_base_bytes - 1;
    bool rejected_mp2_base = false;
    try {
      (void)lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, empty_cabs, fx0.aux_corr,
                                                       opt_mp2_only);
    } catch (const f12::HostBudgetCapacityError&) {
      // MolecularUhfF12ForceSession::prepare enforces host_memory_budget_bytes before 3c panel
      // allocation and may fail closed earlier when resident MO tensors already exceed the budget.
      rejected_mp2_base = true;
    } catch (const std::runtime_error& ex) {
      rejected_mp2_base =
          std::string(ex.what()).find("host_memory_budget_bytes exceeded") != std::string::npos;
    }
    require(rejected_mp2_base,
            "MP2-only non-F12 run must reject budget 1 byte below dense MP2 + seed working set");

    // (2) & (3) Exact 4-slice vs 13-slice bracket with n_ri == n_obs.
    const std::size_t n_pairs_act = oa * (oa - 1) / 2 + ob * (ob - 1) / 2 + oa * ob;
    const std::size_t exact_4slice_bytes =
        (mp2_base_elems + n_pairs_act * (4 * n_aux * n_aux + 4 * n_aux * n_obs)) * sizeof(double);
    const std::size_t exact_13slice_bytes =
        (mp2_base_elems + n_pairs_act * (4 * n_aux * n_aux + 13 * n_aux * n_obs)) * sizeof(double);
    require(exact_13slice_bytes > exact_4slice_bytes,
            "Test invariant: 13-slice retained cache must strictly exceed 4-slice baseline");
    const std::size_t mid_budget = (exact_4slice_bytes + exact_13slice_bytes) / 2;
    auto opt_mid = opt_nof12_fit;
    opt_mid.include_ccsd = false;
    opt_mid.triples_model = lcc::SmoothTriplesModel::None;
    opt_mid.compute_forces = false;
    opt_mid.host_memory_budget_bytes = mid_budget;
    bool rejected_at_retained_preflight = false;
    try {
      (void)lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, empty_cabs, fx0.aux_corr, opt_mid);
    } catch (const std::runtime_error& ex) {
      rejected_at_retained_preflight =
          std::string(ex.what()).find("retained pair fit/CABS caches") != std::string::npos;
    }
    require(rejected_at_retained_preflight,
            "Budget strictly between exact 4-slice and 13-slice caches must fail at preflight");

    opt_mid.host_memory_budget_bytes = exact_13slice_bytes;
    const auto r_exact_13 =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, empty_cabs, fx0.aux_corr, opt_mid);
    require(std::isfinite(r_exact_13.total_energy),
            "Exact 13-slice budget with empty CABS should pass preflight cleanly");
  }

  // Zero-GMRES-headroom test: with include_ccsd=true and compute_forces=true, a budget that fits
  // forward CCSD/DIIS peak plus retained working set minus GMRES workspace (or zero headroom on an
  // exact tight budget when retained == peak) must throw std::runtime_error (never
  // std::invalid_argument). Probe with include_ccsd=true and small pack_dim: set budget just above
  // forward peak so Lambda GMRES has tiny headroom < restart=1 workspace, and also test exact
  // retained-working-set headroom via the preflight message.
  auto opt_gmres = opt_nof12_fit;
  opt_gmres.enable_local_fitting = true;
  opt_gmres.triples_model = lcc::SmoothTriplesModel::None;
  std::size_t parsed_peak_bytes = 0;
  for (std::size_t probe_b = 256ULL * 1024ULL; probe_b <= (64ULL << 20); probe_b *= 2) {
    opt_gmres.host_memory_budget_bytes = probe_b;
    try {
      (void)lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr, opt_gmres);
      break;
    } catch (const std::runtime_error& ex) {
      const std::string msg = ex.what();
      const std::string tag = "retained pair fit/CABS caches): required ~";
      const auto pos = msg.find(tag);
      if (pos != std::string::npos) {
        parsed_peak_bytes = std::stoull(msg.substr(pos + tag.size()));
        break;
      }
    }
  }
  require(parsed_peak_bytes > 0, "Expected CCSD preflight to report required host peak bytes");
  // Budget 1 byte below forward CCSD+DIIS peak must fail closed at preflight.
  opt_gmres.host_memory_budget_bytes = parsed_peak_bytes - 1;
  bool threw_peak_runtime = false;
  try {
    (void)lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr, opt_gmres);
  } catch (const std::runtime_error& ex) {
    threw_peak_runtime =
        std::string(ex.what()).find("host_memory_budget_bytes exceeded") != std::string::npos;
  }
  require(threw_peak_runtime, "Budget 1 byte below CCSD+DIIS peak must fail at host preflight");

  // Budget at exact peak must never throw std::invalid_argument in Lambda GMRES (either completes
  // cleanly with bounded GMRES restart or fails closed with a Lambda GMRES std::runtime_error).
  opt_gmres.host_memory_budget_bytes = parsed_peak_bytes;
  bool threw_invalid_arg = false;
  bool gmres_ok_or_bounded = false;
  try {
    const auto r_bounded =
        lcc::compute_smooth_pair_local_f12_uhf_cpu(fx0.obs, fx0.cabs, fx0.aux_corr, opt_gmres);
    gmres_ok_or_bounded = std::isfinite(r_bounded.total_energy);
  } catch (const std::invalid_argument&) {
    threw_invalid_arg = true;
  } catch (const std::runtime_error& ex) {
    gmres_ok_or_bounded = std::string(ex.what()).find("Lambda GMRES") != std::string::npos;
  }
  require(!threw_invalid_arg && gmres_ok_or_bounded,
          "Exact-peak GMRES headroom must never throw std::invalid_argument");

  // Focal slot electronic-state validation: reject mismatched charge/multiplicity between slots.
  {
    lcc::SmoothDlpnoFocalRequest bad_req{};
    bad_req.primary_slot.obs_system = fx0.obs;
    bad_req.primary_slot.df_aux_system = fx0.aux_corr;
    bad_req.primary_slot.cardinal = 2;
    lcc::SmoothDlpnoFocalSlot bad_hi = bad_req.primary_slot;
    bad_hi.cardinal = 3;
    bad_hi.obs_system.charge = fx0.obs.charge + 1;
    bad_hi.obs_system.multiplicity = 1;
    bad_req.high_cardinal_slot = bad_hi;
    bool rejected_mismatch = false;
    try {
      (void)lcc::execute_smooth_dlpno_focal_cpu(bad_req);
    } catch (const std::invalid_argument&) {
      rejected_mismatch = true;
    }
    require(rejected_mismatch, "Focal validate_slot must reject electronic state mismatch");
  }
  std::cout << "  6 Host budget & slot validation: non-F12 13-slice preflight verified; CCSD peak="
            << parsed_peak_bytes << " bytes; bounded GMRES & slot-state checks passed\n";
}

}  // namespace

int main() {
  try {
    test_radical_parity_and_fd();
    test_separated_fragment_and_zero_denom();
    test_ecp_brh2_local_f12_and_fd();
    test_two_cardinal_public_focal_and_warm_start();
#if GENERATIVEQC_HAS_CUDA
    if (lcc::has_visible_cuda_device_sparse()) {
      test_cuda_uhf_pair_local_f12();
    } else {
      std::cout << "[Test 5] Skipped live CUDA UHF pair-local F12 test (no visible CUDA device).\n";
    }
#endif
    test_host_budget_and_gmres_headroom();
    std::cout << "ALL test_smooth_dlpno_local_f12_uhf checks PASSED.\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
