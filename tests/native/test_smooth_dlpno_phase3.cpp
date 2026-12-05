#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_local_triples_cpu;
using generativeqc::local_cc::SmoothLocalTriplesOptions;
using generativeqc::local_cc::SmoothLocalTriplesResult;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothTriplesModel;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_phase3 failure: " + msg);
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

void add_o_sto3g(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
}

void add_h_sto3g(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
}

void add_o_obs_dz(System& sys, std::uint32_t atom) {
  add_o_sto3g(sys, atom);
  add_shell(sys, atom, 1, {{0.25, 1.0}});
}

void add_h_obs_dz(System& sys, std::uint32_t atom) {
  add_h_sto3g(sys, atom);
  add_shell(sys, atom, 0, {{0.12, 1.0}});
  add_shell(sys, atom, 1, {{0.75, 1.0}});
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

void add_h_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

std::pair<System, System> build_system_pair(const std::vector<Atom>& atoms, bool compact_sto3g) {
  System obs{}, aux{};
  obs.atoms = atoms;
  aux.atoms = atoms;
  obs.charge = aux.charge = 0;
  obs.multiplicity = aux.multiplicity = 1;
  obs.basis_representation = aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      if (compact_sto3g)
        add_o_sto3g(obs, a);
      else
        add_o_obs_dz(obs, a);
      add_o_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      if (compact_sto3g)
        add_h_sto3g(obs, a);
      else
        add_h_obs_dz(obs, a);
      add_h_aux(aux, a);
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

std::vector<Atom> make_h2o_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
  };
}

std::vector<Atom> make_h2o_h2_atoms(double sep_bohr) {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
      Atom{1, {0.20, -0.15, sep_bohr}},
      Atom{1, {0.20 + 1.40, -0.10, sep_bohr + 0.15}},
  };
}

struct TriplesFdErrors {
  double max_mp2_err{0.0};
  double max_cc_inc_err{0.0};
  double max_triples_err{0.0};
  double max_total_err{0.0};
};

TriplesFdErrors check_triples_richardson_fd(const std::vector<Atom>& atoms,
                                            const SmoothLocalTriplesOptions& opts,
                                            bool compact_sto3g, double step = 2.0e-3,
                                            std::size_t max_coords = 0) {
  auto [obs0, aux0] = build_system_pair(atoms, compact_sto3g);
  const auto res0 = compute_smooth_local_triples_cpu(obs0, aux0, opts);

  SmoothLocalTriplesOptions e_opts = opts;
  e_opts.spatial_cc_options.ccsd_options.compute_forces = false;

  TriplesFdErrors errs{};
  const std::size_t ncoords =
      (max_coords > 0) ? std::min(max_coords, atoms.size() * 3) : (atoms.size() * 3);
  for (std::size_t c = 0; c < ncoords; ++c) {
    const std::size_t atom = c / 3;
    const std::size_t axis = c % 3;
    auto eval = [&](double delta) {
      auto displaced = atoms;
      displaced[atom].position[axis] += delta;
      auto [ob, ax] = build_system_pair(displaced, compact_sto3g);
      return compute_smooth_local_triples_cpu(ob, ax, e_opts);
    };
    const auto rp1 = eval(+step);
    const auto rm1 = eval(-step);
    const auto rp2 = eval(+2.0 * step);
    const auto rm2 = eval(-2.0 * step);
    auto richardson_force = [&](double ep1, double em1, double ep2, double em2) {
      const double deriv = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * step);
      return -deriv;
    };
    const double f_mp2_fd = richardson_force(rp1.mp2_corr_energy, rm1.mp2_corr_energy,
                                             rp2.mp2_corr_energy, rm2.mp2_corr_energy);
    const double f_cc_fd =
        richardson_force(rp1.local_cc_increment_energy, rm1.local_cc_increment_energy,
                         rp2.local_cc_increment_energy, rm2.local_cc_increment_energy);
    const double f_t_fd = richardson_force(rp1.triples_energy, rm1.triples_energy,
                                           rp2.triples_energy, rm2.triples_energy);
    const double f_tot_fd =
        richardson_force(rp1.total_energy, rm1.total_energy, rp2.total_energy, rm2.total_energy);
    const double mp2_err = std::abs(res0.mp2_forces[c] - f_mp2_fd);
    const double cc_err = std::abs(res0.cc_increment_forces[c] - f_cc_fd);
    const double t_err = std::abs(res0.triples_forces[c] - f_t_fd);
    const double tot_err = std::abs(res0.total_forces[c] - f_tot_fd);
    require(std::isfinite(mp2_err) && std::isfinite(cc_err) && std::isfinite(t_err) &&
                std::isfinite(tot_err),
            "nonfinite Richardson FD force error in check_triples_richardson_fd");
    errs.max_mp2_err = std::max(errs.max_mp2_err, mp2_err);
    errs.max_cc_inc_err = std::max(errs.max_cc_inc_err, cc_err);
    errs.max_triples_err = std::max(errs.max_triples_err, t_err);
    errs.max_total_err = std::max(errs.max_total_err, tot_err);
  }
  return errs;
}

void test_canonical_invariance_and_t0_vs_t1() {
  const auto atoms = make_h2o_atoms();
  auto [obs, aux] = build_system_pair(atoms, /*compact_sto3g=*/false);

  // 1. Canonical all-on (T0) == Localized all-on (T1) in both energy AND relaxed forces!
  SmoothLocalTriplesOptions can_t0{};
  can_t0.spatial_cc_options.ccsd_options.compute_forces = true;
  can_t0.spatial_cc_options.ccsd_options.localize_occupied = false;
  can_t0.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
  can_t0.model = SmoothTriplesModel::LocalT0;
  const auto r_can_t0 = compute_smooth_local_triples_cpu(obs, aux, can_t0);

  SmoothLocalTriplesOptions loc_t1 = can_t0;
  loc_t1.spatial_cc_options.ccsd_options.localize_occupied = true;
  loc_t1.model = SmoothTriplesModel::LocalT1;
  const auto r_loc_t1 = compute_smooth_local_triples_cpu(obs, aux, loc_t1);

  SmoothLocalTriplesOptions loc_t0 = loc_t1;
  loc_t0.model = SmoothTriplesModel::LocalT0;
  const auto r_loc_t0 = compute_smooth_local_triples_cpu(obs, aux, loc_t0);

  const double d_e_inv = std::abs(r_can_t0.triples_energy - r_loc_t1.triples_energy);
  double max_df_inv = 0.0;
  for (std::size_t c = 0; c < r_can_t0.triples_forces.size(); ++c) {
    max_df_inv =
        std::max(max_df_inv, std::abs(r_can_t0.triples_forces[c] - r_loc_t1.triples_forces[c]));
  }
  const double d_t0_t1 = std::abs(r_loc_t0.triples_energy - r_loc_t1.triples_energy);

  std::cout << std::scientific << std::setprecision(3)
            << "[canonical-invariance] E_can(T0)=" << r_can_t0.triples_energy
            << " E_loc(T1)=" << r_loc_t1.triples_energy << " E_loc(T0)=" << r_loc_t0.triples_energy
            << " |dE_inv|=" << d_e_inv << " max|dF_inv|=" << max_df_inv
            << " |loc(T0)-loc(T1)|=" << d_t0_t1 << " t1_iters=" << r_loc_t1.triples_iterations
            << " lam3_iters=" << r_loc_t1.triples_lambda_iterations << "\n";

  // Independent PySCF dfccsd.RCCSD.ccsd_t() reference on this exact H2O geometry & basis:
  constexpr double kPyscfRefEt = -0.00187764855232138;
  const double d_e_pyscf = std::abs(r_can_t0.triples_energy - kPyscfRefEt);
  std::cout << "[pyscf-parity] E_can(T0)=" << std::setprecision(12) << r_can_t0.triples_energy
            << " PySCF=" << kPyscfRefEt << " |diff|=" << std::setprecision(3) << d_e_pyscf << "\n";
  require(d_e_pyscf < 1.0e-9, "canonical all-on (T0) must match independent PySCF DF-CCSD(T)");
  require(r_can_t0.triples_energy < -1.0e-4, "expected nontrivial negative triples energy");
  require(d_e_inv < 1.0e-10, "localized all-on (T1) must match canonical (T0) energy");
  require(max_df_inv < 1.0e-9, "localized all-on (T1) must match canonical (T0) forces");
  require(d_t0_t1 > 1.0e-6, "localized semicanonical (T0) must differ from iterative (T1)");

  // Verify FD of localized (T0) and canonical (T0) / localized (T1) forces!
  const auto fd_loc_t0 = check_triples_richardson_fd(atoms, loc_t0, /*compact_sto3g=*/false);
  const auto fd_loc_t1 = check_triples_richardson_fd(atoms, loc_t1, /*compact_sto3g=*/false);
  std::cout << "[all-on-fd] loc(T0): T_err=" << fd_loc_t0.max_triples_err
            << " tot_err=" << fd_loc_t0.max_total_err
            << " | loc(T1): T_err=" << fd_loc_t1.max_triples_err
            << " tot_err=" << fd_loc_t1.max_total_err << "\n";
  require(fd_loc_t0.max_triples_err < 1.0e-8 && fd_loc_t0.max_total_err < 1.0e-7,
          "localized all-on (T0) FD failed");
  require(fd_loc_t1.max_triples_err < 1.0e-8 && fd_loc_t1.max_total_err < 1.0e-7,
          "localized all-on (T1) FD failed");
}

void test_pure_mp2_endpoint_vanishing() {
  const auto atoms = make_h2o_atoms();
  auto [obs, aux] = build_system_pair(atoms, /*compact_sto3g=*/false);

  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.ccsd_options.compute_forces = true;
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.spatial_cc_options.ccsd_options.n_lo = 10.0;
    opts.spatial_cc_options.ccsd_options.n_hi = 20.0;
    opts.model = model;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-4;
    opts.tno_hi = 1.0e-2;
    const auto res = compute_smooth_local_triples_cpu(obs, aux, opts);
    double max_f_cc = 0.0, max_f_t = 0.0;
    for (std::size_t c = 0; c < res.triples_forces.size(); ++c) {
      max_f_cc = std::max(max_f_cc, std::abs(res.cc_increment_forces[c]));
      max_f_t = std::max(max_f_t, std::abs(res.triples_forces[c]));
    }
    std::cout << "[pure-mp2-endpoint] model="
              << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " E_mp2=" << res.mp2_corr_energy
              << " |E_cc_inc|=" << std::abs(res.local_cc_increment_energy)
              << " |E_3|=" << std::abs(res.triples_energy) << " max|F_3|=" << max_f_t << "\n";
    require(res.mp2_corr_energy < -1.0e-2, "expected nonzero MP2 correlation at pure-MP2 endpoint");
    require(std::abs(res.local_cc_increment_energy) < 1.0e-14 && max_f_cc < 1.0e-13,
            "CC increment must vanish at pure-MP2 endpoint");
    require(std::abs(res.triples_energy) < 1.0e-14 && max_f_t < 1.0e-13,
            "triples energy and forces must vanish identically at pure-MP2 endpoint");
  }
}

void test_isolated_tno_crossing_and_ablation() {
  const auto atoms = make_h2o_atoms();
  auto [obs, aux] = build_system_pair(atoms, /*compact_sto3g=*/false);

  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.ccsd_options.compute_forces = true;
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    opts.model = model;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-6;
    opts.tno_hi = 2.0e-4;

    const auto r0 = compute_smooth_local_triples_cpu(obs, aux, opts);
    require(r0.partial_tno_count > 0, "expected active partial TNOs in transition band");

    const auto fd =
        check_triples_richardson_fd(atoms, opts, /*compact_sto3g=*/false, /*step=*/5.0e-4);
    std::cout << "[tno-only] model=" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " partial_tno=" << r0.partial_tno_count << " hard_tno_sum=" << r0.hard_tno_rank_sum
              << " T_err=" << fd.max_triples_err << " tot_err=" << fd.max_total_err << "\n";
    require(fd.max_triples_err < 1.0e-7 && fd.max_total_err < 1.0e-7,
            "isolated TNO crossing FD failed");

    // Ablation: omitting TNO filter response must break FD significantly!
    SmoothLocalTriplesOptions ablated = opts;
    ablated.spatial_cc_options.ccsd_options.omit_filter_response_for_test = true;
    const auto fd_abl = check_triples_richardson_fd(atoms, ablated, /*compact_sto3g=*/false,
                                                    /*step=*/5.0e-4, /*max_coords=*/3);
    std::cout << "[tno-ablation] model=" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " ablated_T_err=" << fd_abl.max_triples_err << "\n";
    require(fd_abl.max_triples_err > 1.0e-6 && fd_abl.max_triples_err > 1.0e3 * fd.max_triples_err,
            "omitting TNO filter response must cause measurable triples force error");
  }
}

void test_simultaneous_spatial_pno_tno_and_triple_crossing() {
  // 1. All-coupled H2O (PAO + LocalFit + Pair + MP2-PNO + CC-PNO + TripleScreen + TNO)
  {
    const auto atoms = make_h2o_atoms();
    for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
      SmoothLocalTriplesOptions opts{};
      opts.spatial_cc_options.enable_pao_domain = true;
      opts.spatial_cc_options.pao_lo = 1.0e-3;
      opts.spatial_cc_options.pao_hi = 0.15;
      opts.spatial_cc_options.use_pao_spectral_quintic = true;
      opts.spatial_cc_options.pao_spec_lo = 0.1;
      opts.spatial_cc_options.pao_spec_hi = 0.85;
      opts.spatial_cc_options.enable_local_fitting = true;
      opts.spatial_cc_options.fit_lo = 0.01;
      opts.spatial_cc_options.fit_hi = 0.5;
      opts.spatial_cc_options.fit_gamma = 1.0;
      opts.spatial_cc_options.enable_pair_screening = true;
      opts.spatial_cc_options.pair_lo = 0.01;
      opts.spatial_cc_options.pair_hi = 0.4;
      opts.spatial_cc_options.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
      opts.spatial_cc_options.mp2_n_lo = 5.0e-6;
      opts.spatial_cc_options.mp2_n_hi = 5.0e-4;
      opts.spatial_cc_options.ccsd_options.compute_forces = true;
      opts.spatial_cc_options.ccsd_options.localize_occupied = true;
      opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
      opts.spatial_cc_options.ccsd_options.n_lo = 1.0e-6;
      opts.spatial_cc_options.ccsd_options.n_hi = 3.0e-4;
      opts.model = model;
      opts.enable_tno_filter = true;
      opts.tno_lo = 1.0e-6;
      opts.tno_hi = 3.0e-4;
      opts.enable_triple_screening = true;
      opts.triple_lo = 1.0e-4;
      opts.triple_hi = 5.0e-2;

      auto [obs0, aux0] = build_system_pair(atoms, /*compact_sto3g=*/false);
      const auto r0 = compute_smooth_local_triples_cpu(obs0, aux0, opts);
      const auto fd =
          check_triples_richardson_fd(atoms, opts, /*compact_sto3g=*/false, /*step=*/4.0e-4);
      std::cout << "[all-coupled-H2O] model="
                << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
                << " E_cc_inc=" << r0.local_cc_increment_energy << " E_3=" << r0.triples_energy
                << " partial_tno=" << r0.partial_tno_count << " MP2_err=" << fd.max_mp2_err
                << " CC_inc_err=" << fd.max_cc_inc_err << " T_err=" << fd.max_triples_err
                << " tot_err=" << fd.max_total_err << "\n";
      require(std::abs(r0.local_cc_increment_energy) > 1.0e-4 &&
                  std::abs(r0.triples_energy) > 1.0e-6 && r0.partial_tno_count > 0,
              "all-coupled H2O must have nontrivial CC increment, triples energy, and active TNOs");
      require(fd.max_mp2_err < 1.0e-7 && fd.max_cc_inc_err < 1.0e-7 &&
                  fd.max_triples_err < 1.0e-7 && fd.max_total_err < 1.0e-7,
              "all-coupled H2O spatial+PNO+TNO+triple FD failed");
    }
  }

  // 2. Simultaneous Spatial + PNO + Triple + TNO crossing on H2O + H2 (compact sto-3g obs + aux)
  {
    SmoothLocalTriplesOptions opts{};
    opts.spatial_cc_options.enable_pao_domain = true;
    opts.spatial_cc_options.pao_lo = 1.0e-3;
    opts.spatial_cc_options.pao_hi = 0.08;
    opts.spatial_cc_options.enable_local_fitting = true;
    opts.spatial_cc_options.fit_lo = 5.0e-3;
    opts.spatial_cc_options.fit_hi = 0.15;
    opts.spatial_cc_options.fit_gamma = 1.0;
    opts.spatial_cc_options.enable_pair_screening = true;
    opts.spatial_cc_options.pair_lo = 1.0e-4;
    opts.spatial_cc_options.pair_hi = 0.02;
    opts.spatial_cc_options.ccsd_options.compute_forces = true;
    opts.spatial_cc_options.ccsd_options.localize_occupied = true;
    opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.spatial_cc_options.ccsd_options.n_lo = 1.0e-6;
    opts.spatial_cc_options.ccsd_options.n_hi = 5.0e-5;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-6;
    opts.tno_hi = 5.0e-5;
    opts.enable_triple_screening = true;
    opts.triple_lo = 1.0e-6;
    opts.triple_hi = 2.0e-3;

    // Verify real hard triple & TNO rank drops across separation scan 2.8 -> 5.5 bohr.
    SmoothLocalTriplesOptions scan_opts = opts;
    scan_opts.model = SmoothTriplesModel::LocalT0;
    scan_opts.spatial_cc_options.ccsd_options.compute_forces = false;
    auto [obs_near, aux_near] = build_system_pair(make_h2o_h2_atoms(2.8), /*compact_sto3g=*/true);
    auto [obs_far, aux_far] = build_system_pair(make_h2o_h2_atoms(5.5), /*compact_sto3g=*/true);
    const auto r_near = compute_smooth_local_triples_cpu(obs_near, aux_near, scan_opts);
    const auto r_far = compute_smooth_local_triples_cpu(obs_far, aux_far, scan_opts);
    std::cout << "[H2O+H2-crossing-scan] hard_triples: " << r_near.hard_triple_count << " -> "
              << r_far.hard_triple_count << " | hard_tno_sum: " << r_near.hard_tno_rank_sum
              << " -> " << r_far.hard_tno_rank_sum << "\n";
    require(r_near.hard_triple_count > r_far.hard_triple_count,
            "expected hard triple count drop across H2O+H2 separation scan");
    require(r_near.hard_tno_rank_sum > r_far.hard_tno_rank_sum,
            "expected hard TNO rank drop across H2O+H2 separation scan");

    const auto atoms_mid = make_h2o_h2_atoms(3.5);
    for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
      opts.model = model;
      auto [obs_m, aux_m] = build_system_pair(atoms_mid, /*compact_sto3g=*/true);
      const auto rm = compute_smooth_local_triples_cpu(obs_m, aux_m, opts);
      const auto fd =
          check_triples_richardson_fd(atoms_mid, opts, /*compact_sto3g=*/true, /*step=*/2.0e-3);
      std::cout << "[H2O+H2-crossing-FD] model="
                << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
                << " E_3=" << rm.triples_energy << " partial_tno=" << rm.partial_tno_count
                << " MP2_err=" << fd.max_mp2_err << " CC_inc_err=" << fd.max_cc_inc_err
                << " T_err=" << fd.max_triples_err << " tot_err=" << fd.max_total_err << "\n";
      require(std::abs(rm.triples_energy) > 1.0e-6 && rm.partial_tno_count > 0,
              "H2O+H2 crossing must have nontrivial triples energy and active partial TNOs");
      require(fd.max_mp2_err < 1.0e-7 && fd.max_cc_inc_err < 1.0e-7 &&
                  fd.max_triples_err < 1.0e-7 && fd.max_total_err < 1.0e-7,
              "H2O+H2 simultaneous spatial+PNO+triple+TNO crossing FD failed");
    }
  }
}

void test_triples_so3_rotation_and_frozen_core() {
  // 1. SO(3) rigid-rotation invariance for (T0) and (T1) with full spatial + triple + TNO active.
  const auto atoms = make_h2o_h2_atoms(3.5);
  const double ax = 0.61, ay = -0.37, az = 0.94;
  const double cx = std::cos(ax), sx = std::sin(ax);
  const double cy = std::cos(ay), sy = std::sin(ay);
  const double cz = std::cos(az), sz = std::sin(az);
  const std::array<std::array<double, 3>, 3> rot = {{
      {cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx},
      {sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx},
      {-sy, cy * sx, cy * cx},
  }};
  std::vector<Atom> atoms_rot = atoms;
  for (auto& a : atoms_rot) {
    const auto p = a.position;
    for (int r = 0; r < 3; ++r) {
      a.position[r] = rot[r][0] * p[0] + rot[r][1] * p[1] + rot[r][2] * p[2];
    }
  }

  SmoothLocalTriplesOptions opts{};
  opts.spatial_cc_options.enable_pao_domain = true;
  opts.spatial_cc_options.pao_lo = 1.0e-3;
  opts.spatial_cc_options.pao_hi = 0.35;
  opts.spatial_cc_options.enable_local_fitting = true;
  opts.spatial_cc_options.fit_lo = 5.0e-3;
  opts.spatial_cc_options.fit_hi = 0.35;
  opts.spatial_cc_options.fit_gamma = 1.0;
  opts.spatial_cc_options.enable_pair_screening = true;
  opts.spatial_cc_options.pair_lo = 1.0e-4;
  opts.spatial_cc_options.pair_hi = 0.25;
  opts.spatial_cc_options.ccsd_options.n_frozen_core = 1;
  opts.spatial_cc_options.ccsd_options.compute_forces = true;
  opts.spatial_cc_options.ccsd_options.localize_occupied = true;
  opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
  opts.spatial_cc_options.ccsd_options.n_lo = 1.0e-6;
  opts.spatial_cc_options.ccsd_options.n_hi = 5.0e-5;
  opts.enable_tno_filter = true;
  opts.tno_lo = 1.0e-6;
  opts.tno_hi = 5.0e-5;
  opts.enable_triple_screening = true;
  opts.triple_lo = 1.0e-6;
  opts.triple_hi = 0.2;

  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    opts.model = model;
    auto [obs0, aux0] = build_system_pair(atoms, /*compact_sto3g=*/true);
    auto [obs1, aux1] = build_system_pair(atoms_rot, /*compact_sto3g=*/true);
    const auto r0 = compute_smooth_local_triples_cpu(obs0, aux0, opts);
    const auto r1 = compute_smooth_local_triples_cpu(obs1, aux1, opts);
    require(r0.n_frozen_core == 1 && r0.n_active_occ == 5,
            "expected n_frozen_core=1 and n_active_occ=5 on H2O+H2");
    double sum_t_orb = 0.0;
    for (double v : r0.orbital_triples_energies) sum_t_orb += v;
    require(std::abs(sum_t_orb - r0.triples_energy) < 1.0e-13,
            "orbital_triples_energies must sum to triples_energy");

    const double de3 = std::abs(r1.triples_energy - r0.triples_energy);
    require(std::isfinite(de3), "nonfinite triples rotation energy difference");
    double max_df3 = 0.0;
    for (std::size_t a = 0; a < atoms.size(); ++a) {
      for (int r = 0; r < 3; ++r) {
        double f0_rot = 0.0;
        for (int c = 0; c < 3; ++c) f0_rot += rot[r][c] * r0.triples_forces[3 * a + c];
        const double df3 = std::abs(r1.triples_forces[3 * a + r] - f0_rot);
        require(std::isfinite(df3), "nonfinite triples rotation force difference");
        max_df3 = std::max(max_df3, df3);
      }
    }
    const auto fd =
        check_triples_richardson_fd(atoms, opts, /*compact_sto3g=*/true, /*step=*/2.0e-3);
    std::cout << "[triples-SO3-fc] model=" << (model == SmoothTriplesModel::LocalT0 ? "T0" : "T1")
              << " dE3_rot=" << de3 << " dF3_rot=" << max_df3 << " T_fd_err=" << fd.max_triples_err
              << " tot_fd_err=" << fd.max_total_err << "\n";
    require(de3 < 1.0e-10 && max_df3 < 1.0e-9, "triples SO(3) rigid-rotation invariance failed");
    require(fd.max_triples_err < 1.0e-7 && fd.max_total_err < 1.0e-7,
            "frozen-core local triples analytic force FD failed");
  }
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_triples_aot_parity() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[cuda-triples-aot] skipped (no CUDA device visible)\n";
    return;
  }
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
  require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
  require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream failed");
  const double err =
      generativeqc::local_cc::verify_smooth_local_triples_cuda_kernels_device(handle, stream, 6);
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
  std::cout << "[cuda-triples-aot] max_diff=" << err << "\n";
  require(err < 1.0e-12, "CUDA smooth local triples AOT parity failed");
}
#endif

}  // namespace

int main() {
  try {
    test_canonical_invariance_and_t0_vs_t1();
    test_pure_mp2_endpoint_vanishing();
    test_isolated_tno_crossing_and_ablation();
    test_simultaneous_spatial_pno_tno_and_triple_crossing();
    test_triples_so3_rotation_and_frozen_core();
#if GENERATIVEQC_HAS_CUDA
    test_cuda_triples_aot_parity();
#endif
    std::cout << "ALL PHASE 3 SMOOTH LOCAL (T0)/(T1) TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
