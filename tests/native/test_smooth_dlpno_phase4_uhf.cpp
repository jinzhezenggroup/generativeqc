#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/grid.hpp"
#include "dft/xc.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "posthf/smooth_dlpno_uhf.hpp"
#include "scf/fock_build.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "dft/cuda_ks.hpp"
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_smooth_uhf_dlpno_cpu;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothTriplesModel;
using generativeqc::local_cc::SmoothUhfDlpnoOptions;
using generativeqc::local_cc::SmoothUhfDlpnoResult;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_phase4_uhf failure: " + msg);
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

void add_o_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  add_shell(sys, atom, 1, {{0.25, 1.0}});
}

void add_c_sto3g(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{71.616837, 0.15432897}, {13.045096, 0.53532814}, {3.5305122, 0.44463454}});
  add_shell(sys, atom, 0,
            {{2.9412494, -0.09996723}, {0.6834831, 0.39951283}, {0.2222899, 0.70011547}});
  add_shell(sys, atom, 1,
            {{2.9412494, 0.15591627}, {0.6834831, 0.60768372}, {0.2222899, 0.39195739}});
}

void add_h_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  add_shell(sys, atom, 0, {{0.12, 1.0}});
  add_shell(sys, atom, 1, {{0.75, 1.0}});
}

void add_h_sto3g(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
}

void add_heavy_halogen_obs(System& sys, std::uint32_t atom) {
  // Compact valence basis for 25 valence electrons on Br (ECP10MDF) / I (ECP28MDF).
  add_shell(sys, atom, 0, {{18.5, 0.35}, {6.2, 0.65}});
  add_shell(sys, atom, 0, {{2.1, 1.0}});
  add_shell(sys, atom, 0, {{0.55, 1.0}});
  add_shell(sys, atom, 0, {{0.16, 1.0}});
  add_shell(sys, atom, 1, {{12.4, 0.4}, {4.1, 0.6}});
  add_shell(sys, atom, 1, {{1.35, 1.0}});
  add_shell(sys, atom, 1, {{0.35, 1.0}});
  add_shell(sys, atom, 2, {{6.8, 0.45}, {2.1, 0.55}});
  add_shell(sys, atom, 2, {{0.62, 1.0}});
}

void add_o_aux(System& sys, std::uint32_t atom) {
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

void add_c_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{25.0, 1.0}});
  add_shell(sys, atom, 0, {{6.0, 1.0}});
  add_shell(sys, atom, 0, {{1.5, 1.0}});
  add_shell(sys, atom, 0, {{0.4, 1.0}});
  add_shell(sys, atom, 1, {{5.0, 1.0}});
  add_shell(sys, atom, 1, {{1.2, 1.0}});
  add_shell(sys, atom, 1, {{0.35, 1.0}});
  add_shell(sys, atom, 2, {{2.0, 1.0}});
}

void add_h_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

void add_heavy_halogen_aux(System& sys, std::uint32_t atom) {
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
}

std::pair<System, System> build_system(const std::vector<Atom>& atoms, int charge,
                                       unsigned multiplicity, bool attach_ecp = false,
                                       bool sto3g_light = false) {
  System obs{}, aux{};
  obs.atoms = atoms;
  aux.atoms = atoms;
  obs.charge = aux.charge = charge;
  obs.multiplicity = aux.multiplicity = multiplicity;
  obs.basis_representation = aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    const int z = atoms[a].atomic_number;
    if (z == 8) {
      add_o_obs(obs, a);
      add_o_aux(aux, a);
    } else if (z == 6) {
      add_c_sto3g(obs, a);
      add_c_aux(aux, a);
    } else if (z == 1) {
      if (sto3g_light)
        add_h_sto3g(obs, a);
      else
        add_h_obs(obs, a);
      add_h_aux(aux, a);
    } else if (z == 35 || z == 53) {
      add_heavy_halogen_obs(obs, a);
      add_heavy_halogen_aux(aux, a);
    } else {
      throw std::invalid_argument("Unsupported atomic number in Phase 4 test");
    }
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(obs, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "obs validate failed: " + detail);
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "aux validate failed: " + detail);
  if (attach_ecp) {
    const std::size_t n_ecp = generativeqc::integrals::attach_small_core_mdf_ecp(obs);
    require(n_ecp > 0, "expected small-core MDF ECP attachment on Br/I");
  }
  return {std::move(obs), std::move(aux)};
}

struct UhfFdErrors {
  double hf{0.0};
  double mp2{0.0};
  double cc_inc{0.0};
  double triples{0.0};
  double total{0.0};
};

UhfFdErrors check_uhf_richardson_fd(const std::vector<Atom>& atoms, int charge, unsigned mult,
                                    const SmoothUhfDlpnoOptions& opts, bool attach_ecp,
                                    const std::vector<std::size_t>& coords, double step = 1.0e-3,
                                    bool sto3g_light = false, bool central_2pt = false) {
  auto [obs0, aux0] = build_system(atoms, charge, mult, attach_ecp, sto3g_light);
  const auto r0 = compute_smooth_uhf_dlpno_cpu(obs0, aux0, opts);

  SmoothUhfDlpnoOptions e_opts = opts;
  e_opts.compute_forces = false;

  UhfFdErrors errs{};
  for (std::size_t c : coords) {
    const std::size_t atom = c / 3;
    const std::size_t axis = c % 3;
    auto eval = [&](double delta) {
      auto disp = atoms;
      disp[atom].position[axis] += delta;
      auto [ob, ax] = build_system(disp, charge, mult, attach_ecp, sto3g_light);
      return compute_smooth_uhf_dlpno_cpu(ob, ax, e_opts);
    };
    const auto rp1 = eval(+step);
    const auto rm1 = eval(-step);
    const auto rp2 = central_2pt ? rp1 : eval(+2.0 * step);
    const auto rm2 = central_2pt ? rm1 : eval(-2.0 * step);
    auto rich = [&](double ep1, double em1, double ep2, double em2) {
      return central_2pt ? -(ep1 - em1) / (2.0 * step)
                         : -(-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * step);
    };
    auto upd_finite = [&](double& acc, double analytic, double fd_val, const char* label) {
      require(std::isfinite(analytic) && std::isfinite(fd_val),
              std::string("non-finite force in check_uhf_richardson_fd for ") + label);
      acc = std::max(acc, std::abs(analytic - fd_val));
    };
    upd_finite(errs.hf, r0.hf_forces[c],
               rich(rp1.hf_energy, rm1.hf_energy, rp2.hf_energy, rm2.hf_energy), "hf");
    upd_finite(
        errs.mp2, r0.mp2_forces[c],
        rich(rp1.mp2_corr_energy, rm1.mp2_corr_energy, rp2.mp2_corr_energy, rm2.mp2_corr_energy),
        "mp2");
    upd_finite(errs.cc_inc, r0.cc_increment_forces[c],
               rich(rp1.local_cc_increment_energy, rm1.local_cc_increment_energy,
                    rp2.local_cc_increment_energy, rm2.local_cc_increment_energy),
               "cc_inc");
    upd_finite(errs.triples, r0.triples_forces[c],
               rich(rp1.triples_energy, rm1.triples_energy, rp2.triples_energy, rm2.triples_energy),
               "triples");
    upd_finite(errs.total, r0.total_forces[c],
               rich(rp1.total_energy, rm1.total_energy, rp2.total_energy, rm2.total_energy),
               "total");
  }
  return errs;
}

void test_empty_spin_h2_triplet() {
  // H2 triplet (multiplicity = 3 => n_occ_a = 2, n_occ_b = 0: empty beta spin channel!).
  const std::vector<Atom> atoms = {
      Atom{1, {0.0, 0.0, 0.0}},
      Atom{1, {0.0, 0.0, 1.4 * kAngstromToBohr}},
  };
  auto [obs, aux] = build_system(atoms, 0, 3);

  // 1. Canonical all-on parity against independent PySCF DF-UHF + GCCSD!
  SmoothUhfDlpnoOptions can_opts{};
  can_opts.mode = SmoothPnoMode::FullCanonical;
  can_opts.localize_occupied = false;
  can_opts.triples_model = SmoothTriplesModel::LocalT0;  // must safely yield 0 with n_occ=2!
  can_opts.compute_forces = true;
  const auto r_can = compute_smooth_uhf_dlpno_cpu(obs, aux, can_opts);

  constexpr double kPyscfH2TripletUhf = -0.941283954213769;
  constexpr double kPyscfH2TripletCc = -0.001459659250804;
  std::cout << std::scientific << std::setprecision(4) << "[H2-triplet] n_occ=("
            << r_can.n_occ_alpha << "," << r_can.n_occ_beta << ") <S^2>=" << r_can.spin_squared
            << " |dE_UHF|=" << std::abs(r_can.hf_energy - kPyscfH2TripletUhf)
            << " |dE_CC|=" << std::abs(r_can.ccsd_corr_energy - kPyscfH2TripletCc)
            << " |E_T|=" << std::abs(r_can.triples_energy) << "\n";
  require(r_can.n_occ_alpha == 2 && r_can.n_occ_beta == 0, "H2 triplet must have n_occ_beta == 0");
  require(std::abs(r_can.hf_energy - kPyscfH2TripletUhf) < 1.0e-10,
          "H2 triplet DF-UHF mismatch vs PySCF");
  require(std::abs(r_can.ccsd_corr_energy - kPyscfH2TripletCc) < 1.0e-10,
          "H2 triplet DF-UCCSD mismatch vs PySCF");
  require(std::abs(r_can.triples_energy) < 1.0e-15, "H2 triplet must have zero triples energy");

  // 2. Smooth PNO crossing + PM localization + exact analytic forces vs 4-point Richardson FD!
  SmoothUhfDlpnoOptions sm_opts{};
  sm_opts.mode = SmoothPnoMode::SmoothQuintic;
  sm_opts.n_lo = 1.0e-6;
  sm_opts.n_hi = 5.0e-4;
  sm_opts.enable_pair_screening = true;
  sm_opts.pair_lo = 1.0e-4;
  sm_opts.pair_hi = 5.0e-2;
  sm_opts.localize_occupied = true;
  sm_opts.compute_forces = true;
  const auto r_sm = compute_smooth_uhf_dlpno_cpu(obs, aux, sm_opts);
  const auto fd = check_uhf_richardson_fd(atoms, 0, 3, sm_opts, false, {0, 1, 2, 3, 4, 5}, 1.0e-3);
  std::cout << "[H2-triplet-smooth-FD] partial_pno=" << r_sm.partial_pno_count << " HF=" << fd.hf
            << " MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc << " TOT=" << fd.total << "\n";
  require(r_sm.partial_pno_count > 0, "H2 triplet must have active smooth PNOs");
  require(fd.hf < 1.0e-8 && fd.mp2 < 1.0e-8 && fd.cc_inc < 1.0e-8 && fd.total < 1.0e-7,
          "H2 triplet empty-spin smooth PNO FD failed");
}

void test_oh_doublet_pno_crossing_and_triples() {
  const std::vector<Atom> atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.10 * kAngstromToBohr, 0.05 * kAngstromToBohr, 0.97 * kAngstromToBohr}},
  };
  auto [obs, aux] = build_system(atoms, 0, 2);

  // 1. Canonical (T0) vs Per-Spin PM Localized (T1) orbital-rotation invariance!
  SmoothUhfDlpnoOptions can_t0{};
  can_t0.mode = SmoothPnoMode::FullCanonical;
  can_t0.localize_occupied = false;
  can_t0.triples_model = SmoothTriplesModel::LocalT0;
  can_t0.compute_forces = true;
  const auto r_can = compute_smooth_uhf_dlpno_cpu(obs, aux, can_t0);

  SmoothUhfDlpnoOptions loc_t1 = can_t0;
  loc_t1.localize_occupied = true;
  loc_t1.triples_model = SmoothTriplesModel::LocalT1;
  const auto r_loc_t1 = compute_smooth_uhf_dlpno_cpu(obs, aux, loc_t1);

  SmoothUhfDlpnoOptions loc_t0 = loc_t1;
  loc_t0.triples_model = SmoothTriplesModel::LocalT0;
  const auto r_loc_t0 = compute_smooth_uhf_dlpno_cpu(obs, aux, loc_t0);

  double max_df_inv = 0.0;
  for (std::size_t c = 0; c < 6; ++c) {
    max_df_inv = std::max(max_df_inv, std::abs(r_can.total_forces[c] - r_loc_t1.total_forces[c]));
  }
  std::cout << "[OH-doublet-invariance] E_UHF=" << std::setprecision(12) << r_can.hf_energy
            << " E_CC=" << r_can.ccsd_corr_energy << " E_T_can=" << r_can.triples_energy
            << std::setprecision(3)
            << " |dE_inv|=" << std::abs(r_can.total_energy - r_loc_t1.total_energy)
            << " max|dF_inv|=" << max_df_inv
            << " |loc(T0)-loc(T1)|=" << std::abs(r_loc_t0.triples_energy - r_loc_t1.triples_energy)
            << "\n";
  constexpr double kPyscfOhUhf = -74.483865535879488;
  constexpr double kPyscfOhCc = -0.070158198860368;
  constexpr double kPyscfOhEt = -0.000946681390381;
  require(std::abs(r_can.hf_energy - kPyscfOhUhf) < 1.0e-10, "OH doublet DF-UHF mismatch vs PySCF");
  require(std::abs(r_can.ccsd_corr_energy - kPyscfOhCc) < 1.0e-9,
          "OH doublet DF-UCCSD mismatch vs PySCF");
  require(std::abs(r_can.triples_energy - kPyscfOhEt) < 1.0e-9,
          "OH doublet DF-UCCSD(T) mismatch vs PySCF");
  require(std::abs(r_can.total_energy - r_loc_t1.total_energy) < 1.0e-10,
          "OH doublet localized (T1) must match canonical (T0) energy");
  require(max_df_inv < 1.0e-9, "OH doublet localized (T1) must match canonical (T0) forces");
  require(std::abs(r_loc_t0.triples_energy - r_loc_t1.triples_energy) > 1.0e-6,
          "OH doublet localized (T0) must differ from iterative (T1)");

  // 2. Smooth UHF PNO + pair + TNO + triple-screening crossing for BOTH (T0) and (T1) + ablation!
  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothUhfDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.n_lo = 1.0e-6;
    opts.n_hi = 2.5e-4;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 5.0e-2;
    opts.localize_occupied = true;
    opts.triples_model = model;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-6;
    opts.tno_hi = 2.5e-4;
    opts.enable_triple_screening = true;
    opts.triple_lo = 1.0e-5;
    opts.triple_hi = 2.0e-2;
    opts.compute_forces = true;

    const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
    const std::vector<std::size_t> oh_coords =
        full_fd ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5}
                : ((model == SmoothTriplesModel::LocalT0) ? std::vector<std::size_t>{0, 2, 5}
                                                          : std::vector<std::size_t>{2, 5});
    const auto r0 = compute_smooth_uhf_dlpno_cpu(obs, aux, opts);
    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, opts, false, oh_coords,
                                            full_fd ? 1.0e-3 : 2.5e-4, false, !full_fd);
    std::cout << "[OH-doublet-smooth-FD] model="
              << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " partial_pno=" << r0.partial_pno_count << " partial_tno=" << r0.partial_tno_count
              << " E_T=" << r0.triples_energy << " HF=" << fd.hf << " MP2=" << fd.mp2
              << " CC_inc=" << fd.cc_inc << " T=" << fd.triples << " TOT=" << fd.total << "\n";
    require(r0.partial_pno_count > 0 && r0.partial_tno_count > 0 &&
                std::abs(r0.triples_energy) > 1.0e-6,
            "OH doublet must have active PNOs, TNOs, and nontrivial triples");
    require(fd.hf < 1.0e-7 && fd.mp2 < 1.0e-7 && fd.cc_inc < 5.0e-7 && fd.triples < 1.0e-7 &&
                fd.total < 5.0e-7,
            "OH doublet smooth UHF PNO+TNO+triples FD failed");

    if (model == SmoothTriplesModel::LocalT0) {
      SmoothUhfDlpnoOptions abl = opts;
      abl.omit_filter_response_for_test = true;
      const auto fd_abl = check_uhf_richardson_fd(atoms, 0, 2, abl, false, {5},
                                                  full_fd ? 1.0e-3 : 2.5e-4, false, !full_fd);
      std::cout << "[OH-doublet-ablation] ablated_total_err=" << fd_abl.total << "\n";
      require(fd_abl.total > 1.0e-5, "OH doublet omitting Fréchet response must fail FD");
    }
  }
}

void test_heavy_halogen_ecp_closed_and_open_shell() {
  // 1. Closed-shell bent H2Br+ (ECP10MDF) and H2I+ (ECP28MDF) (non-linear C1 geometry avoids
  //    exact C_inf_v lone-pair occupied degeneracy) with heavy-atom ECP center motion!
  for (const auto& [label, z_heavy, bond] : std::vector<std::tuple<std::string, int, double>>{
           {"H2Br+(ECP10MDF)", 35, 2.75},
           {"H2I+(ECP28MDF)", 53, 3.10},
       }) {
    const std::vector<Atom> atoms = {
        Atom{z_heavy, {0.0, 0.0, 0.0}},
        Atom{1, {0.18, 0.07, bond}},
        Atom{1, {-0.14, -0.09, bond + 1.45}},
    };
    SmoothUhfDlpnoOptions opts{};
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.n_lo = 1.0e-5;
    opts.n_hi = 1.0e-3;
    opts.n_frozen_core = 9;  // Freeze 3s3p3d (Br) / 4s4p4d (I) semi-core; correlate 4s4p/5s5p+H!
    opts.localize_occupied = true;
    opts.triples_model = SmoothTriplesModel::LocalT0;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-5;
    opts.tno_hi = 1.0e-3;
    opts.compute_forces = true;

    // Check heavy-atom ECP center and H coordinates (full 4-coord 4-pt Richardson under FULL_FD).
    const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
    const std::vector<std::size_t> h_coords =
        full_fd ? std::vector<std::size_t>{0, 2, 5, 8} : std::vector<std::size_t>{2};
    const auto fd = check_uhf_richardson_fd(atoms, /*charge=*/1, /*mult=*/1, opts,
                                            /*attach_ecp=*/true, h_coords, 5.0e-4, false, false);
    std::cout << "[" << label << "-ECP-FD] HF=" << fd.hf << " MP2=" << fd.mp2
              << " CC_inc=" << fd.cc_inc << " T0=" << fd.triples << " TOT=" << fd.total << "\n";
    require(fd.hf < 1.0e-7 && fd.mp2 < 1.0e-7 && fd.cc_inc < 5.0e-7 && fd.triples < 1.0e-7 &&
                fd.total < 5.0e-7,
            label + " closed-shell ECP smooth DLPNO FD failed");
  }

  // 2. Open-shell BrH2 doublet (UHF + ECP10MDF) and IH2 doublet (UHF + ECP28MDF) with heavy-atom
  //    ECP center motion, smooth PNO+TNO crossing, and (T0)/(T1) forces!
  for (const auto& [label, z_heavy, bond] : std::vector<std::tuple<std::string, int, double>>{
           {"BrH2-doublet(ECP10MDF)", 35, 2.80},
           {"IH2-doublet(ECP28MDF)", 53, 3.15},
       }) {
    const std::vector<Atom> atoms = {
        Atom{z_heavy, {0.0, 0.0, 0.0}},
        Atom{1, {0.15, 0.08, bond}},
        Atom{1, {-0.10, -0.06, bond + 1.50}},
    };
    const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
    const std::vector<SmoothTriplesModel> models =
        full_fd ? std::vector<SmoothTriplesModel>{SmoothTriplesModel::LocalT0,
                                                  SmoothTriplesModel::LocalT1}
                : ((z_heavy == 35) ? std::vector<SmoothTriplesModel>{SmoothTriplesModel::LocalT0}
                                   : std::vector<SmoothTriplesModel>{SmoothTriplesModel::LocalT1});
    for (const auto model : models) {
      SmoothUhfDlpnoOptions opts{};
      opts.mode = SmoothPnoMode::SmoothQuintic;
      opts.n_lo = 1.0e-5;
      opts.n_hi = 1.0e-3;
      opts.n_frozen_core = 9;
      opts.localize_occupied = true;
      opts.triples_model = model;
      opts.enable_tno_filter = true;
      opts.tno_lo = 1.0e-5;
      opts.tno_hi = 1.0e-3;
      opts.compute_forces = true;

      // Default CI checks heavy-atom ECP center (2) for BrH2(T0) and IH2(T1); set
      // GENERATIVEQC_SMOOTH_DLPNO_FULL_FD=1 to sweep both T0 and T1 across ALL 9/9 Cartesian axes!
      const std::vector<std::size_t> test_coords =
          full_fd ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}
                  : std::vector<std::size_t>{2};
      const auto fd = check_uhf_richardson_fd(atoms, 0, 2, opts, /*attach_ecp=*/true, test_coords,
                                              5.0e-4, false, false);
      std::cout << "[" << label << "-" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
                << "-FD] HF=" << fd.hf << " MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc
                << " T=" << fd.triples << " TOT=" << fd.total << "\n";
      require(fd.hf < 1.0e-7 && fd.mp2 < 1.0e-7 && fd.cc_inc < 5.0e-7 && fd.triples < 5.0e-7 &&
                  fd.total < 5.0e-7,
              label + " open-shell UHF+ECP FD failed");
    }
  }
}

void test_distorted_benzene_near_degeneracy() {
  // Distorted C6H6 ring testing near-degenerate pi/pi* PNO eigenvalues & smooth Fréchet stability!
  std::vector<Atom> atoms;
  constexpr double kRC = 1.395 * kAngstromToBohr;
  constexpr double kRH = 2.480 * kAngstromToBohr;
  for (int k = 0; k < 6; ++k) {
    const double ang = static_cast<double>(k) * (3.14159265358979323846 / 3.0);
    // Gentle non-symmetric distortion (0.015 bohr) keeping near-degeneracy intact!
    const double dr = (k == 0) ? 0.015 : ((k == 3) ? -0.012 : 0.0);
    const double dz = (k % 2 == 0) ? 0.008 : -0.008;
    atoms.push_back(Atom{6, {(kRC + dr) * std::cos(ang), (kRC + dr) * std::sin(ang), dz}});
  }
  for (int k = 0; k < 6; ++k) {
    const double ang = static_cast<double>(k) * (3.14159265358979323846 / 3.0);
    atoms.push_back(Atom{1, {kRH * std::cos(ang), kRH * std::sin(ang), 0.0}});
  }
  auto [obs, aux] = build_system(atoms, 0, 1, /*attach_ecp=*/false, /*sto3g_light=*/true);

  SmoothPnoCcsdOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.n_lo = 1.0e-5;
  opts.n_hi = 1.0e-3;
  opts.localize_occupied = true;
  opts.localization_max_sweeps = 3000;
  opts.compute_forces = true;
  const auto r0 = compute_smooth_pno_ccsd_cpu(obs, aux, opts);
  require(std::isfinite(r0.total_energy) && r0.cpl_residual_norm < 1.0e-9,
          "distorted benzene SmoothPnoCcsd failed stability check");

  // Verify central 2-point FD on distorted carbon atom 0 (x); set FULL_FD for {0, 2, 18}.
  const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
  const std::vector<std::size_t> benz_coords =
      full_fd ? std::vector<std::size_t>{0, 2, 18} : std::vector<std::size_t>{0};
  SmoothPnoCcsdOptions eopts = opts;
  eopts.compute_forces = false;
  double max_err = 0.0;
  constexpr double h = 4.0e-4;
  for (std::size_t c : benz_coords) {
    auto dp = atoms, dm = atoms;
    dp[c / 3].position[c % 3] += h;
    dm[c / 3].position[c % 3] -= h;
    auto [obp, axp] = build_system(dp, 0, 1, false, true);
    auto [obm, axm] = build_system(dm, 0, 1, false, true);
    const double ep = compute_smooth_pno_ccsd_cpu(obp, axp, eopts).total_energy;
    const double em = compute_smooth_pno_ccsd_cpu(obm, axm, eopts).total_energy;
    const double f_fd = -(ep - em) / (2.0 * h);
    max_err = std::max(max_err, std::abs(r0.total_forces[c] - f_fd));
  }
  std::cout << "[distorted-benzene] E_tot=" << std::setprecision(12) << r0.total_energy
            << std::setprecision(3) << " cpl_res=" << r0.cpl_residual_norm
            << " max_fd_err=" << max_err << "\n";
  require(max_err < 1.0e-6, "distorted benzene near-degeneracy FD failed");
}

void test_uhf_size_consistency_and_dm0_handoff() {
  // 1. UHF zero-weight distant partner / fragment additivity inside active PNO + pair-screening
  //    transition band (proves W_singles normalization is independent of distant fragments!).
  //    Non-symmetric bent H3 doublet (2a, 1b) has a unique PM localization minimum and active
  //    singles/doubles/triples; adding distant H2@5000 must leave H3 energy & forces invariant.
  const std::vector<Atom> h3_atoms = {
      Atom{1, {0.0, 0.0, 0.0}},
      Atom{1, {1.65, 0.18, 0.05}},
      Atom{1, {0.42, 1.52, -0.10}},
  };
  const std::vector<Atom> h2_atoms = {
      Atom{1, {0.0, 0.0, 5000.0}},
      Atom{1, {0.0, 0.0, 5001.40}},
  };
  std::vector<Atom> super_atoms = h3_atoms;
  super_atoms.insert(super_atoms.end(), h2_atoms.begin(), h2_atoms.end());

  SmoothUhfDlpnoOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.n_lo = 1.0e-5;
  opts.n_hi = 1.0e-3;
  opts.enable_pair_screening = true;
  opts.pair_lo = 1.0e-6;
  opts.pair_hi = 1.0e-3;
  opts.filter_singles = true;
  opts.localize_occupied = true;
  opts.include_ccsd = true;
  opts.triples_model = SmoothTriplesModel::LocalT0;
  opts.compute_forces = true;

  auto [obs_h3, aux_h3] = build_system(h3_atoms, 0, 2, false, /*sto3g_light=*/false);
  auto [obs_h2, aux_h2] = build_system(h2_atoms, 0, 1, false, /*sto3g_light=*/false);
  auto [obs_sup, aux_sup] = build_system(super_atoms, 0, 2, false, /*sto3g_light=*/false);
  const auto r_h3 = compute_smooth_uhf_dlpno_cpu(obs_h3, aux_h3, opts);
  const auto r_h2 = compute_smooth_uhf_dlpno_cpu(obs_h2, aux_h2, opts);
  // Seed the supermolecule with the block-diagonal neutral density dm0(H3) (+) dm0(H2).
  const std::size_t nbf_h3 = r_h3.n_occ_alpha + r_h3.n_vir_alpha;
  const std::size_t nbf_h2 = r_h2.n_occ_alpha + r_h2.n_vir_alpha;
  const std::size_t nbf_sup = nbf_h3 + nbf_h2;
  SmoothUhfDlpnoOptions sup_opts = opts;
  sup_opts.initial_density_alpha.assign(nbf_sup * nbf_sup, 0.0);
  sup_opts.initial_density_beta.assign(nbf_sup * nbf_sup, 0.0);
  for (std::size_t r = 0; r < nbf_h3; ++r) {
    for (std::size_t c = 0; c < nbf_h3; ++c) {
      sup_opts.initial_density_alpha[r * nbf_sup + c] = r_h3.scf_density_alpha[r * nbf_h3 + c];
      sup_opts.initial_density_beta[r * nbf_sup + c] = r_h3.scf_density_beta[r * nbf_h3 + c];
    }
  }
  for (std::size_t r = 0; r < nbf_h2; ++r) {
    for (std::size_t c = 0; c < nbf_h2; ++c) {
      sup_opts.initial_density_alpha[(nbf_h3 + r) * nbf_sup + (nbf_h3 + c)] =
          r_h2.scf_density_alpha[r * nbf_h2 + c];
      sup_opts.initial_density_beta[(nbf_h3 + r) * nbf_sup + (nbf_h3 + c)] =
          r_h2.scf_density_beta[r * nbf_h2 + c];
    }
  }
  const auto r_sup = compute_smooth_uhf_dlpno_cpu(obs_sup, aux_sup, sup_opts);

  const double de_hf = std::abs(r_sup.hf_energy - (r_h3.hf_energy + r_h2.hf_energy));
  const double de_mp2 =
      std::abs(r_sup.mp2_corr_energy - (r_h3.mp2_corr_energy + r_h2.mp2_corr_energy));
  const double de_tot = std::abs(r_sup.total_energy - (r_h3.total_energy + r_h2.total_energy));
  const double de_cc = std::abs(r_sup.local_cc_increment_energy -
                                (r_h3.local_cc_increment_energy + r_h2.local_cc_increment_energy));
  const double de_t = std::abs(r_sup.triples_energy - (r_h3.triples_energy + r_h2.triples_energy));
  double max_df_h3_corr = 0.0, max_df_h3_tot = 0.0;
  for (std::size_t c = 0; c < 9; ++c) {
    const double f_corr_sup =
        r_sup.mp2_forces[c] + r_sup.cc_increment_forces[c] + r_sup.triples_forces[c];
    const double f_corr_h3 =
        r_h3.mp2_forces[c] + r_h3.cc_increment_forces[c] + r_h3.triples_forces[c];
    max_df_h3_corr = std::max(max_df_h3_corr, std::abs(f_corr_sup - f_corr_h3));
    max_df_h3_tot = std::max(max_df_h3_tot, std::abs(r_sup.total_forces[c] - r_h3.total_forces[c]));
  }
  std::cout << "[uhf-size-consistency] H3+H2@5000 dE(HF=" << de_hf << ", MP2=" << de_mp2
            << ", CC=" << de_cc << ", T0=" << de_t << ", tot=" << de_tot
            << ") max_dF_H3(corr=" << max_df_h3_corr << ", tot=" << max_df_h3_tot << ")\n";
  require(de_mp2 < 1.0e-8 && de_cc < 1.0e-8 && de_t < 1.0e-8 && de_tot < 1.0e-7 &&
              max_df_h3_corr < 1.0e-8 && max_df_h3_tot < 1.0e-7,
          "UHF smooth singles/PNO violated fragment additivity with distant zero-weight partner");

  // 2. External dm0 (initial_density_alpha/beta) warm-start handoff (e.g., from UKS -> DF-UHF).
  {
    std::vector<double> dm_a(nbf_h3 * nbf_h3, 0.0), dm_b(nbf_h3 * nbf_h3, 0.0);
    for (std::size_t mu = 0; mu < nbf_h3; ++mu) {
      dm_a[mu * nbf_h3 + mu] = static_cast<double>(r_h3.n_occ_alpha) / static_cast<double>(nbf_h3);
      dm_b[mu * nbf_h3 + mu] = static_cast<double>(r_h3.n_occ_beta) / static_cast<double>(nbf_h3);
    }
    SmoothUhfDlpnoOptions dm0_opts = opts;
    dm0_opts.initial_density_alpha = dm_a;
    dm0_opts.initial_density_beta = dm_b;
    const auto r_dm0 = compute_smooth_uhf_dlpno_cpu(obs_h3, aux_h3, dm0_opts);
    const double de_dm0 = std::abs(r_dm0.total_energy - r_h3.total_energy);
    double max_df_dm0 = 0.0;
    for (std::size_t c = 0; c < 9; ++c) {
      max_df_dm0 = std::max(max_df_dm0, std::abs(r_dm0.total_forces[c] - r_h3.total_forces[c]));
    }
    std::cout << "[uhf-dm0-handoff] dE=" << de_dm0 << " max_dF=" << max_df_dm0 << "\n";
    require(de_dm0 < 1.0e-10 && max_df_dm0 < 1.0e-9,
            "UHF external dm0 warm-start failed to converge to identical DF-UHF root/forces");
  }
}

void test_uhf_full_dual_domain_forces() {
  // Open-shell OH doublet: verify spin-resolved moving PAO domain, regularized local DF fitting,
  // independent smooth UMP2-PNO compression, and ALL-COUPLED UHF dual-domain + (T0)/(T1) forces
  // across ALL 6/6 Cartesian axes!
  const std::vector<Atom> atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.12, -0.08, 1.85}},
  };
  const auto [obs, aux] = build_system(atoms, 0, 2, /*attach_ecp=*/false, /*sto3g_light=*/false);
  const std::vector<std::size_t> all6 = {0, 1, 2, 3, 4, 5};

  // (1) Full-1 limit recovery: PAO + local-fit (1e-18, 1e-17) must match global DF to < 1e-11!
  {
    SmoothUhfDlpnoOptions glob{};
    glob.mode = SmoothPnoMode::SmoothQuintic;
    glob.n_lo = 1.0e-5;
    glob.n_hi = 1.0e-3;
    glob.include_ccsd = true;
    glob.compute_forces = true;
    const auto rg = compute_smooth_uhf_dlpno_cpu(obs, aux, glob);

    SmoothUhfDlpnoOptions loc = glob;
    loc.enable_pao_domain = true;
    loc.pao_lo = 1.0e-18;
    loc.pao_hi = 1.0e-17;
    loc.enable_local_fitting = true;
    loc.fit_lo = 1.0e-18;
    loc.fit_hi = 1.0e-17;
    loc.fit_gamma = 0.05;
    const auto rl = compute_smooth_uhf_dlpno_cpu(obs, aux, loc);
    const double dE = std::abs(rl.total_energy - rg.total_energy);
    double max_dF = 0.0;
    for (std::size_t c = 0; c < 6; ++c) {
      max_dF = std::max(max_dF, std::abs(rl.total_forces[c] - rg.total_forces[c]));
    }
    std::cout << "[uhf-dual-full1] |dE|=" << dE << " max|dF|=" << max_dF << "\n";
    require(dE < 1.0e-11 && max_dF < 1.0e-10, "UHF dual-domain full-1 limit mismatch vs global DF");
  }

  // (1b) Rank-truncated auxiliary metric (metric_relative_threshold = 1e-2 dropping real modes):
  //      local fit at w = 1 must match global DF's spectral cutoff in energy, and its analytic
  //      forces (using Daleckii-Krein spectral pullback) must match 4-point Richardson FD!
  {
    SmoothUhfDlpnoOptions glob{};
    glob.mode = SmoothPnoMode::FullCanonical;
    glob.include_ccsd = false;
    glob.metric_relative_threshold = 1.0e-2;
    glob.compute_forces = false;
    const auto rg = compute_smooth_uhf_dlpno_cpu(obs, aux, glob);

    SmoothUhfDlpnoOptions loc = glob;
    loc.enable_local_fitting = true;
    loc.fit_lo = 1.0e-18;
    loc.fit_hi = 1.0e-17;
    loc.fit_gamma = 0.05;
    loc.compute_forces = true;
    const auto rl = compute_smooth_uhf_dlpno_cpu(obs, aux, loc);
    const double dE = std::abs(rl.mp2_corr_energy - rg.mp2_corr_energy);
    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, loc, false, {0, 5}, 4.0e-4, false, false);
    std::cout << "[uhf-lfit-truncated-metric] |dE_mp2|=" << dE << " fd_mp2=" << fd.mp2 << "\n";
    require(std::isfinite(dE) && dE < 1.0e-11 && fd.mp2 < 1.0e-7,
            "UHF local-fit rank-truncated auxiliary metric parity/FD failed");

    // Partial-weight (0 < w < 1) local fit on the same rank-truncated auxiliary metric: verifies
    // smooth C^infinity behavior with zero moving-mode rank crossings and exact reverse-mode FD!
    SmoothUhfDlpnoOptions loc_part = loc;
    loc_part.fit_lo = 0.05;
    loc_part.fit_hi = 0.85;
    loc_part.fit_gamma = 0.1;
    const auto fd_part =
        check_uhf_richardson_fd(atoms, 0, 2, loc_part, false, {0, 5}, 4.0e-4, false, false);
    std::cout << "[uhf-lfit-partial-truncated] fd_mp2=" << fd_part.mp2 << "\n";
    require(fd_part.mp2 < 1.0e-7,
            "UHF partial-weight local-fit rank-truncated auxiliary metric FD failed");
  }

  // (2) Isolated moving PAO domain on OH doublet (6/6 axes):
  {
    SmoothUhfDlpnoOptions o{};
    o.mode = SmoothPnoMode::FullCanonical;
    o.enable_pao_domain = true;
    o.pao_lo = 0.05;
    o.pao_hi = 0.85;
    o.include_ccsd = true;
    o.compute_forces = true;
    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, o, false, all6, 4.0e-4, false, false);
    std::cout << "[uhf-pao-only-6/6] MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc
              << " TOT=" << fd.total << "\n";
    require(fd.mp2 < 1.0e-7 && fd.cc_inc < 1.0e-7 && fd.total < 1.0e-7,
            "UHF isolated moving PAO 6/6-axis FD failed");
  }

  // (3) Isolated regularized local DF fitting on OH doublet (6/6 axes):
  {
    SmoothUhfDlpnoOptions o{};
    o.mode = SmoothPnoMode::FullCanonical;
    o.enable_local_fitting = true;
    o.fit_lo = 0.05;
    o.fit_hi = 0.85;
    o.fit_gamma = 0.1;
    o.include_ccsd = true;
    o.compute_forces = true;
    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, o, false, all6, 4.0e-4, false, false);
    std::cout << "[uhf-lfit-only-6/6] MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc
              << " TOT=" << fd.total << "\n";
    require(fd.mp2 < 1.0e-7 && fd.cc_inc < 1.0e-7 && fd.total < 1.0e-7,
            "UHF isolated local DF fitting 6/6-axis FD failed");
  }

  // (4) Isolated independent Smooth UMP2-PNO on OH doublet (6/6 axes):
  {
    SmoothUhfDlpnoOptions o{};
    o.mode = SmoothPnoMode::FullCanonical;
    o.mp2_mode = generativeqc::local_cc::SmoothMp2Mode::SmoothMp2Pno;
    o.mp2_n_lo = 1.0e-5;
    o.mp2_n_hi = 1.0e-3;
    o.include_ccsd = true;
    o.compute_forces = true;
    const auto r0 = compute_smooth_uhf_dlpno_cpu(obs, aux, o);
    require(r0.mp2_partial_pno_count > 0, "expected active partial MP2-PNOs in UHF SmoothMp2Pno");
    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, o, false, all6, 4.0e-4, false, false);
    std::cout << "[uhf-mp2-pno-only-6/6] mp2_partial=" << r0.mp2_partial_pno_count
              << " MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc << " TOT=" << fd.total << "\n";
    require(fd.mp2 < 1.0e-7 && fd.cc_inc < 1.0e-7 && fd.total < 1.0e-7,
            "UHF isolated SmoothMp2Pno 6/6-axis FD failed");
  }

  // (5) ALL-COUPLED UHF Dual-Domain (PAO + LocalFit + Pair + SmoothMp2Pno + SmoothQuintic CC-PNO
  //     + LocalT0/T1 + TNO + TripleScreening) across ALL 6/6 axes + pure-MP2 endpoint vanishing!
  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothUhfDlpnoOptions o{};
    o.mode = SmoothPnoMode::SmoothQuintic;
    o.n_lo = 1.0e-5;
    o.n_hi = 1.0e-3;
    o.enable_pao_domain = true;
    o.pao_lo = 0.05;
    o.pao_hi = 0.85;
    o.enable_local_fitting = true;
    o.fit_lo = 0.05;
    o.fit_hi = 0.85;
    o.fit_gamma = 0.1;
    o.enable_pair_screening = true;
    o.pair_lo = 0.01;
    o.pair_hi = 0.60;
    o.mp2_mode = generativeqc::local_cc::SmoothMp2Mode::SmoothMp2Pno;
    o.mp2_n_lo = 5.0e-6;
    o.mp2_n_hi = 5.0e-4;
    o.include_ccsd = true;
    o.triples_model = model;
    o.enable_tno_filter = true;
    o.tno_lo = 1.0e-5;
    o.tno_hi = 1.0e-3;
    o.enable_triple_screening = true;
    o.triple_lo = 1.0e-3;
    o.triple_hi = 0.40;
    o.compute_forces = true;

    const auto fd = check_uhf_richardson_fd(atoms, 0, 2, o, false, all6, 4.0e-4, false, false);
    std::cout << "[uhf-ALL-DUAL-6/6-" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << "] HF=" << fd.hf << " MP2=" << fd.mp2 << " CC_inc=" << fd.cc_inc
              << " T=" << fd.triples << " TOT=" << fd.total << "\n";
    require(fd.hf < 1.0e-7 && fd.mp2 < 1.0e-7 && fd.cc_inc < 1.0e-7 && fd.triples < 1.0e-7 &&
                fd.total < 1.0e-7,
            "UHF ALL-COUPLED dual-domain 6/6-axis FD failed");
  }

  // (6) Pure-MP2 endpoint with independent SmoothMp2Pno active: CC increment energy & forces must
  //     vanish identically even though E_mp2 != E_mp2_anchor!
  {
    SmoothUhfDlpnoOptions o{};
    o.mode = SmoothPnoMode::SmoothQuintic;
    o.n_lo = 10.0;
    o.n_hi = 20.0;
    o.enable_pao_domain = true;
    o.pao_lo = 0.05;
    o.pao_hi = 0.85;
    o.enable_local_fitting = true;
    o.fit_lo = 0.05;
    o.fit_hi = 0.85;
    o.fit_gamma = 0.1;
    o.mp2_mode = generativeqc::local_cc::SmoothMp2Mode::SmoothMp2Pno;
    o.mp2_n_lo = 5.0e-6;
    o.mp2_n_hi = 5.0e-4;
    o.include_ccsd = true;
    o.compute_forces = true;
    const auto r = compute_smooth_uhf_dlpno_cpu(obs, aux, o);
    double max_fcc = 0.0;
    for (double v : r.cc_increment_forces) max_fcc = std::max(max_fcc, std::abs(v));
    std::cout << "[uhf-dual-pure-mp2-endpoint] E_mp2=" << r.mp2_corr_energy
              << " |E_cc_inc|=" << std::abs(r.local_cc_increment_energy)
              << " max|F_cc_inc|=" << max_fcc << "\n";
    require(std::abs(r.local_cc_increment_energy) < 1.0e-13 && max_fcc < 1.0e-12,
            "UHF dual-domain CC increment must vanish identically at pure-MP2 endpoint");
  }
}

void test_native_df_uks_to_smooth_uhf_handoff() {
  // End-to-end native DF-UKS (CUDA DF-GPU UKS via CudaKsPlan when built with CUDA + GPU visible,
  // otherwise CPU DF-UKS via scf::run_uks) -> converged spin density dm0_{alpha,beta} handoff into
  // dual-domain Smooth UHF-DLPNO-CCSD(T0) with analytic forces and same-root verification vs cold
  // DF-UHF start. Use non-degenerate bent H3 doublet (2 alpha, 1 beta) with unambiguous ground
  // state so cold DF-UHF and DF-UKS-seeded DF-UHF must reach the identical root.
  const std::vector<Atom> h3_atoms = {
      Atom{1, {0.0, 0.0, 0.0}},
      Atom{1, {1.75, 0.0, 0.0}},
      Atom{1, {0.82, 1.62, 0.14}},
  };
  const auto [obs, aux] = build_system(h3_atoms, /*charge=*/0, /*multiplicity=*/2);

  generativeqc::scf::FockBuildSpec spec;
  spec.spin = generativeqc::scf::FockSpin::Unrestricted;
  spec.derivative_order = 0;
  spec.coulomb.approximation = generativeqc::scf::FockApproximation::DensityFitted;
  spec.exchange.present = false;

  const generativeqc::dft::AoBasis ao_basis(obs);
  const generativeqc::dft::GridSpec grid_spec{1, 24, 12, 24, 3, 1.0e-12};
  const generativeqc::dft::MolecularGrid grid(obs, grid_spec);
  generativeqc::scf::ScfOptions scf_opts;
  scf_opts.compute_forces = false;
  scf_opts.max_iterations = 200;
  scf_opts.energy_tolerance = 1.0e-12;
  scf_opts.density_tolerance = 1.0e-10;

  std::string backend_name = "CPU-DF-UKS";
  generativeqc::scf::ScfResult uks_result;
#if GENERATIVEQC_HAS_CUDA
  int cuda_count = 0;
  if (cudaGetDeviceCount(&cuda_count) == cudaSuccess && cuda_count > 0) {
    backend_name = "CUDA-DF-GPU-UKS";
    const auto gpu_strategy =
        generativeqc::scf::resolve_fock_build(spec, generativeqc::scf::FockBackend::Cuda, 0.0);
    const generativeqc::scf::PreparedFockPlan gpu_plan(obs, &aux, gpu_strategy, 0);
    generativeqc::dft::CudaKsPlan ks_plan(gpu_plan, ao_basis, grid, scf_opts,
                                          generativeqc::dft::SemilocalFamily::Pbe);
    const auto gpu_summary = ks_plan.run(nullptr, false, false);
    require(gpu_summary.converged && !ks_plan.failed(),
            "native CUDA DF-GPU UKS failed to converge for Smooth-UHF handoff");
    uks_result = ks_plan.result();
  } else
#endif
  {
    const auto cpu_strategy =
        generativeqc::scf::resolve_fock_build(spec, generativeqc::scf::FockBackend::Cpu, 0.0);
    const generativeqc::scf::PreparedFockPlan cpu_plan(obs, &aux, cpu_strategy);
    uks_result = generativeqc::scf::run_uks(cpu_plan, ao_basis, grid, scf_opts, /*pbe=*/true);
  }
  require(uks_result.converged && uks_result.dft_diagnostic.physical_residual < 1.0e-9,
          "native DF-UKS did not reach stationary residual < 1e-9");
  const auto [dm0_alpha, dm0_beta] = generativeqc::scf::reference::split_spin_matrices(
      uks_result.density, uks_result.density.size() / 2);

  SmoothUhfDlpnoOptions cold_opts{};
  cold_opts.mode = SmoothPnoMode::SmoothQuintic;
  cold_opts.n_lo = 1.0e-5;
  cold_opts.n_hi = 1.0e-3;
  cold_opts.enable_pao_domain = true;
  cold_opts.pao_lo = 0.05;
  cold_opts.pao_hi = 0.85;
  cold_opts.enable_local_fitting = true;
  cold_opts.fit_lo = 0.05;
  cold_opts.fit_hi = 0.85;
  cold_opts.fit_gamma = 0.1;
  cold_opts.enable_pair_screening = true;
  cold_opts.pair_lo = 0.01;
  cold_opts.pair_hi = 0.60;
  cold_opts.mp2_mode = generativeqc::local_cc::SmoothMp2Mode::SmoothMp2Pno;
  cold_opts.mp2_n_lo = 5.0e-6;
  cold_opts.mp2_n_hi = 5.0e-4;
  cold_opts.include_ccsd = true;
  cold_opts.triples_model = SmoothTriplesModel::LocalT0;
  cold_opts.enable_tno_filter = true;
  cold_opts.tno_lo = 1.0e-5;
  cold_opts.tno_hi = 1.0e-3;
  cold_opts.compute_forces = true;

  SmoothUhfDlpnoOptions warm_opts = cold_opts;
  warm_opts.initial_density_alpha = dm0_alpha;
  warm_opts.initial_density_beta = dm0_beta;

  const auto r_cold = compute_smooth_uhf_dlpno_cpu(obs, aux, cold_opts);
  const auto r_warm = compute_smooth_uhf_dlpno_cpu(obs, aux, warm_opts);
  const double d_hf = std::abs(r_warm.hf_energy - r_cold.hf_energy);
  const double d_tot = std::abs(r_warm.total_energy - r_cold.total_energy);
  double max_df = 0.0;
  for (std::size_t c = 0; c < r_cold.total_forces.size(); ++c) {
    max_df = std::max(max_df, std::abs(r_warm.total_forces[c] - r_cold.total_forces[c]));
  }
  std::cout << std::scientific << std::setprecision(3)
            << "[uks-to-smooth-uhf-handoff] backend=" << backend_name
            << " E_uks=" << std::setprecision(10) << uks_result.energy << std::setprecision(3)
            << " uks_res=" << uks_result.dft_diagnostic.physical_residual
            << " E_uhf=" << std::setprecision(10) << r_warm.hf_energy << std::setprecision(3)
            << " |dE_hf|=" << d_hf << " |dE_tot|=" << d_tot << " max|dF|=" << max_df << "\n";
  require(d_hf < 1.0e-11 && d_tot < 1.0e-11 && max_df < 1.0e-9,
          "DF-UKS dm0 handoff into Smooth UHF diverged from same-root cold DF-UHF");
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_uhf_pno_aot_parity() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[cuda-uhf-pno-aot] skipped (no CUDA device visible)\n";
    return;
  }
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
  require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
  require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream failed");
  const double err =
      generativeqc::local_cc::verify_smooth_uhf_pno_cuda_kernels_device(handle, stream, 6, 8);
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
  std::cout << "[cuda-uhf-pno-aot] max_diff=" << err << "\n";
  require(err < 1.0e-12, "CUDA UHF smooth PNO AOT parity failed");
}
#endif

}  // namespace

int main() {
  try {
    test_empty_spin_h2_triplet();
    test_oh_doublet_pno_crossing_and_triples();
    test_heavy_halogen_ecp_closed_and_open_shell();
    test_distorted_benzene_near_degeneracy();
    test_uhf_size_consistency_and_dm0_handoff();
    test_uhf_full_dual_domain_forces();
    test_native_df_uks_to_smooth_uhf_handoff();
#if GENERATIVEQC_HAS_CUDA
    test_cuda_uhf_pno_aot_parity();
#endif
    std::cout << "ALL PHASE 4A UHF + ECP + NEAR-DEGENERACY TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
