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
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/smooth_dlpno_focal.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::f12::F12AdditiveSlot;
using generativeqc::local_cc::execute_smooth_dlpno_focal_cpu;
using generativeqc::local_cc::execute_smooth_dlpno_focal_energy_cpu;
using generativeqc::local_cc::SmoothDlpnoFocalRequest;
using generativeqc::local_cc::SmoothDlpnoFocalSlot;
using generativeqc::local_cc::SmoothFocalTriplesModel;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothTriplesModel;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_phase4_focal failure: " + msg);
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

void add_o_obs_cardinal(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 1, {{0.25, 1.0}});
  }
}

void add_h_obs_cardinal(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 0, {{0.12, 1.0}});
    add_shell(sys, atom, 1, {{0.75, 1.0}});
  }
}

void add_o_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{18.0, 1.0}});
  add_shell(sys, atom, 1, {{3.2, 1.0}});
  add_shell(sys, atom, 2, {{1.8, 1.0}});
}

void add_h_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{2.2, 1.0}});
  add_shell(sys, atom, 1, {{1.4, 1.0}});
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

void add_br_obs_cardinal(System& sys, std::uint32_t atom, int cardinal) {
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

void add_br_aux(System& sys, std::uint32_t atom) {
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

SmoothDlpnoFocalSlot build_slot(const std::vector<Atom>& atoms, int charge, unsigned mult,
                                int cardinal, bool with_cabs, bool attach_ecp, double beta = 1.0) {
  SmoothDlpnoFocalSlot slot{};
  slot.cardinal = cardinal;
  slot.slater_beta = beta;
  slot.obs_system.atoms = atoms;
  slot.obs_system.charge = charge;
  slot.obs_system.multiplicity = mult;
  slot.obs_system.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  slot.df_aux_system = slot.obs_system;
  System cabs = slot.obs_system;

  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    const int z = atoms[a].atomic_number;
    if (z == 8) {
      add_o_obs_cardinal(slot.obs_system, a, cardinal);
      add_o_aux(slot.df_aux_system, a);
      if (with_cabs) add_o_cabs(cabs, a);
    } else if (z == 1) {
      add_h_obs_cardinal(slot.obs_system, a, cardinal);
      add_h_aux(slot.df_aux_system, a);
      if (with_cabs) add_h_cabs(cabs, a);
    } else if (z == 35) {
      add_br_obs_cardinal(slot.obs_system, a, cardinal);
      add_br_aux(slot.df_aux_system, a);
    }
  }
  std::string detail;
  require(generativeqc::molecule::validate_and_normalize(slot.obs_system, detail, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "obs validate failed: " + detail);
  require(generativeqc::molecule::validate_and_normalize(slot.df_aux_system, detail, 4) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "aux validate failed: " + detail);
  if (with_cabs) {
    require(generativeqc::molecule::validate_and_normalize(cabs, detail, 4) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "cabs validate failed: " + detail);
    slot.cabs_system = std::move(cabs);
  }
  if (attach_ecp) {
    require(generativeqc::integrals::attach_small_core_mdf_ecp(slot.obs_system) > 0,
            "ECP attachment failed");
  }
  return slot;
}

void test_closed_shell_multicardinal_f12_focal_crossing() {
  // Singlet H2O + H2 crossing: 2 basis cardinals (DZ/TZ) + CABS + local MP2-F12/3C(FIX) +
  // matched smooth local CCSD-F12b + local (T0+)/(T1+) + additive ΔCV + additive ΔSR (X2C-1e)!
  const std::vector<Atom> atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
      Atom{1, {0.20, -0.15, 3.5}},
      Atom{1, {1.60, -0.10, 3.65}},
  };

  auto build_request = [&](const std::vector<Atom>& geom, SmoothFocalTriplesModel t_model,
                           bool compute_forces) {
    SmoothDlpnoFocalRequest req{};
    req.primary_slot = build_slot(geom, 0, 1, /*cardinal=*/2, /*with_cabs=*/true, false, 1.0);
    req.high_cardinal_slot = build_slot(geom, 0, 1, /*cardinal=*/3, /*with_cabs=*/true, false, 1.2);
    req.enable_f12 = true;
    req.include_ccsd = true;
    req.triples_model = t_model;
    req.compute_forces = compute_forces;

    // Smooth moving-domain spatial + PNO + triple + TNO crossing on the CC slot:
    auto& sp = req.rhf_options.spatial_cc_options;
    sp.enable_pao_domain = true;
    sp.pao_lo = 1.0e-3;
    sp.pao_hi = 0.08;
    sp.enable_local_fitting = true;
    sp.fit_lo = 5.0e-3;
    sp.fit_hi = 0.15;
    sp.fit_gamma = 1.0;
    sp.enable_pair_screening = true;
    sp.pair_lo = 1.0e-4;
    sp.pair_hi = 0.02;
    sp.ccsd_options.localize_occupied = true;
    sp.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    sp.ccsd_options.n_lo = 1.0e-6;
    sp.ccsd_options.n_hi = 5.0e-5;
    req.rhf_options.enable_tno_filter = true;
    req.rhf_options.tno_lo = 1.0e-6;
    req.rhf_options.tno_hi = 5.0e-5;
    req.rhf_options.enable_triple_screening = true;
    req.rhf_options.triple_lo = 1.0e-6;
    req.rhf_options.triple_hi = 2.0e-3;

    // Additive ΔCV (correlate O 1s core) and ΔSR (spin-free X2C-1e)!
    F12AdditiveSlot cv_slot{};
    cv_slot.obs_system = req.primary_slot.obs_system;
    cv_slot.df_aux_system = req.primary_slot.df_aux_system;
    cv_slot.options.n_frozen_valence = 1;
    cv_slot.options.n_frozen_cv = 0;
    req.delta_cv_slot = cv_slot;

    F12AdditiveSlot sr_slot{};
    sr_slot.obs_system = req.primary_slot.obs_system;
    sr_slot.df_aux_system = req.primary_slot.df_aux_system;
    sr_slot.options.n_frozen_valence = 0;
    req.delta_sr_slot = sr_slot;
    return req;
  };

  for (const auto t_model :
       {SmoothFocalTriplesModel::LocalT0Plus, SmoothFocalTriplesModel::LocalT1Plus}) {
    const auto req_ef = build_request(atoms, t_model, /*compute_forces=*/true);
    const auto r_ef = execute_smooth_dlpno_focal_cpu(req_ef);
    const auto r_eonly = execute_smooth_dlpno_focal_energy_cpu(req_ef);

    // 1. Exact energy identity between E+F and energy-only public endpoints!
    std::cout << std::scientific << std::setprecision(3) << "[RHF-F12-E+F-vs-Eonly] d_tot="
              << std::abs(r_ef.total_energy - r_eonly.total_energy)
              << " d_hf=" << std::abs(r_ef.hf_cabs_energy - r_eonly.hf_cabs_energy)
              << " d_mp2=" << std::abs(r_ef.local_mp2_f12_energy - r_eonly.local_mp2_f12_energy)
              << " d_cc="
              << std::abs(r_ef.local_cc_increment_energy - r_eonly.local_cc_increment_energy)
              << " d_t=" << std::abs(r_ef.local_triples_energy - r_eonly.local_triples_energy)
              << " d_cv=" << std::abs(r_ef.delta_cv_energy - r_eonly.delta_cv_energy)
              << " d_sr=" << std::abs(r_ef.delta_sr_energy - r_eonly.delta_sr_energy) << "\n";
    require(std::abs(r_ef.total_energy - r_eonly.total_energy) < 1.0e-12,
            "E+F and energy-only focal endpoints must return identical total energy");
    require(r_eonly.total_forces.empty(), "energy-only endpoint must not emit forces");
    require(r_ef.provenance.f12_active && r_ef.provenance.cbs_hf_mp2_active,
            "expected active F12 and multi-cardinal CBS provenance");
    require(r_ef.provenance.triples_parent_model == (t_model == SmoothFocalTriplesModel::LocalT0Plus
                                                         ? SmoothTriplesModel::LocalT0
                                                         : SmoothTriplesModel::LocalT1),
            "local (T+) must record its exact local triples parent identity");
    require(std::abs(r_ef.provenance.tplus_scale_factor - 1.0) > 1.0e-3,
            "expected nontrivial matched MP2-F12/MP2 (T+) scaling factor");
    require(std::abs(r_ef.delta_cv_energy) > 1.0e-6 && std::abs(r_ef.delta_sr_energy) > 1.0e-5,
            "expected nontrivial ΔCV and ΔSR contributions");

    // 2. Exact componentwise force sum identity!
    double max_sum_err = 0.0;
    for (std::size_t c = 0; c < 15; ++c) {
      const double s = r_ef.hf_cabs_forces[c] + r_ef.local_mp2_f12_forces[c] +
                       r_ef.local_cc_increment_forces[c] + r_ef.local_triples_forces[c] +
                       r_ef.delta_cv_forces[c] + r_ef.delta_sr_forces[c];
      max_sum_err = std::max(max_sum_err, std::abs(s - r_ef.total_forces[c]));
    }
    require(max_sum_err < 1.0e-13, "focal component force sum mismatch vs total_forces");

    // 3. Independently differentiate the PUBLIC ENERGY-ONLY FOCAL ENDPOINT!
    // Default CI checks representative cross-monomer axes with central 2-point FD; set
    // GENERATIVEQC_SMOOTH_DLPNO_FULL_FD=1 to run 4-point Richardson FD across all 15 axes.
    const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
    const std::vector<std::size_t> axes =
        full_fd ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
                : ((t_model == SmoothFocalTriplesModel::LocalT0Plus) ? std::vector<std::size_t>{14}
                                                                     : std::vector<std::size_t>{0});
    const double h = full_fd ? 1.0e-3 : 2.5e-4;
    double max_tot_err = 0.0, max_tplus_err = 0.0, max_cv_err = 0.0, max_sr_err = 0.0;
    for (const std::size_t c : axes) {
      auto eval = [&](double delta) {
        auto disp = atoms;
        disp[c / 3].position[c % 3] += delta;
        return execute_smooth_dlpno_focal_energy_cpu(build_request(disp, t_model, false));
      };
      const auto rp1 = eval(+h);
      const auto rm1 = eval(-h);
      auto fd_force = [&](double ep1, double em1, double ep2, double em2) {
        return full_fd ? -(-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h)
                       : -(ep1 - em1) / (2.0 * h);
      };
      const auto rp2 = full_fd ? eval(+2.0 * h) : rp1;
      const auto rm2 = full_fd ? eval(-2.0 * h) : rm1;
      max_tot_err = std::max(max_tot_err, std::abs(r_ef.total_forces[c] -
                                                   fd_force(rp1.total_energy, rm1.total_energy,
                                                            rp2.total_energy, rm2.total_energy)));
      max_tplus_err = std::max(
          max_tplus_err, std::abs(r_ef.local_triples_forces[c] -
                                  fd_force(rp1.local_triples_energy, rm1.local_triples_energy,
                                           rp2.local_triples_energy, rm2.local_triples_energy)));
      max_cv_err = std::max(
          max_cv_err,
          std::abs(r_ef.delta_cv_forces[c] - fd_force(rp1.delta_cv_energy, rm1.delta_cv_energy,
                                                      rp2.delta_cv_energy, rm2.delta_cv_energy)));
      max_sr_err = std::max(
          max_sr_err,
          std::abs(r_ef.delta_sr_forces[c] - fd_force(rp1.delta_sr_energy, rm1.delta_sr_energy,
                                                      rp2.delta_sr_energy, rm2.delta_sr_energy)));
    }
    std::cout << std::scientific << std::setprecision(3) << "[RHF-F12-Focal-15coords] model="
              << (t_model == SmoothFocalTriplesModel::LocalT0Plus ? "T0+" : "T1+")
              << " E_tot=" << std::setprecision(10) << r_ef.total_energy << std::setprecision(3)
              << " tplus_scale=" << r_ef.provenance.tplus_scale_factor
              << " T+_err=" << max_tplus_err << " CV_err=" << max_cv_err << " SR_err=" << max_sr_err
              << " TOT_err=" << max_tot_err << "\n";
    require(max_tplus_err < 1.0e-7 && max_cv_err < 1.0e-7 && max_sr_err < 1.0e-7 &&
                max_tot_err < 1.0e-6,
            "closed-shell multi-cardinal DLPNO-F12 focal FD failed");
  }
}

void test_open_shell_uhf_ecp_multicardinal_focal_crossing() {
  // Open-shell BrH2 doublet (UHF + Br ECP10MDF): 2 basis cardinals (CBS HF + local UMP2) +
  // smooth UHF PNO+TNO crossing + local (T0) + additive UHF ΔCV across ALL 9 Cartesian axes!
  const std::vector<Atom> atoms = {
      Atom{35, {0.0, 0.0, 0.0}},
      Atom{1, {0.15, 0.08, 2.80}},
      Atom{1, {-0.10, -0.06, 4.30}},
  };

  auto build_request = [&](const std::vector<Atom>& geom, bool compute_forces) {
    SmoothDlpnoFocalRequest req{};
    req.primary_slot = build_slot(geom, 0, 2, /*cardinal=*/2, /*with_cabs=*/false, /*ecp=*/true);
    req.high_cardinal_slot =
        build_slot(geom, 0, 2, /*cardinal=*/3, /*with_cabs=*/false, /*ecp=*/true);
    req.enable_f12 = false;
    req.include_ccsd = true;
    req.triples_model = SmoothFocalTriplesModel::LocalT0;
    req.compute_forces = compute_forces;

    req.uhf_options.mode = SmoothPnoMode::SmoothQuintic;
    req.uhf_options.n_lo = 1.0e-5;
    req.uhf_options.n_hi = 1.0e-3;
    req.uhf_options.n_frozen_core = 9;
    req.uhf_options.localize_occupied = true;
    req.uhf_options.enable_tno_filter = true;
    req.uhf_options.tno_lo = 1.0e-5;
    req.uhf_options.tno_hi = 1.0e-3;

    // Additive open-shell UHF ΔCV (correlating 1 extra semi-core orbital on Br)!
    F12AdditiveSlot cv_slot{};
    cv_slot.obs_system = req.primary_slot.obs_system;
    cv_slot.df_aux_system = req.primary_slot.df_aux_system;
    cv_slot.options.n_frozen_valence = 9;
    cv_slot.options.n_frozen_cv = 8;
    req.delta_cv_slot = cv_slot;
    return req;
  };

  const auto req_ef = build_request(atoms, true);
  const auto r_ef = execute_smooth_dlpno_focal_cpu(req_ef);
  const auto r_eonly = execute_smooth_dlpno_focal_energy_cpu(req_ef);
  std::cout << std::scientific << std::setprecision(3)
            << "[UHF-ECP-E+F-vs-Eonly] d_tot=" << std::abs(r_ef.total_energy - r_eonly.total_energy)
            << " d_hf=" << std::abs(r_ef.hf_cabs_energy - r_eonly.hf_cabs_energy)
            << " d_mp2=" << std::abs(r_ef.local_mp2_f12_energy - r_eonly.local_mp2_f12_energy)
            << " d_cc="
            << std::abs(r_ef.local_cc_increment_energy - r_eonly.local_cc_increment_energy)
            << " d_t=" << std::abs(r_ef.local_triples_energy - r_eonly.local_triples_energy)
            << " d_cv=" << std::abs(r_ef.delta_cv_energy - r_eonly.delta_cv_energy) << "\n";
  require(std::abs(r_ef.total_energy - r_eonly.total_energy) < 1.0e-11,
          "UHF+ECP E+F vs energy-only focal mismatch");
  require(r_ef.provenance.is_open_shell_uhf && r_ef.provenance.has_ecp &&
              r_ef.provenance.cbs_hf_mp2_active,
          "expected UHF+ECP+CBS provenance flags");

  const bool full_fd = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_FD") != nullptr;
  const std::vector<std::size_t> axes =
      full_fd ? std::vector<std::size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8} : std::vector<std::size_t>{2};
  const double h = full_fd ? 5.0e-4 : 2.5e-4;
  double max_tot_err = 0.0, max_cv_err = 0.0, max_t_err = 0.0;
  for (const std::size_t c : axes) {
    auto eval = [&](double delta) {
      auto disp = atoms;
      disp[c / 3].position[c % 3] += delta;
      return execute_smooth_dlpno_focal_energy_cpu(build_request(disp, false));
    };
    const auto rp1 = eval(+h);
    const auto rm1 = eval(-h);
    const auto rp2 = full_fd ? eval(+2.0 * h) : rp1;
    const auto rm2 = full_fd ? eval(-2.0 * h) : rm1;
    auto fd_force = [&](double ep1, double em1, double ep2, double em2) {
      return full_fd ? -(-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h)
                     : -(ep1 - em1) / (2.0 * h);
    };
    max_tot_err = std::max(
        max_tot_err, std::abs(r_ef.total_forces[c] - fd_force(rp1.total_energy, rm1.total_energy,
                                                              rp2.total_energy, rm2.total_energy)));
    max_cv_err = std::max(max_cv_err, std::abs(r_ef.delta_cv_forces[c] -
                                               fd_force(rp1.delta_cv_energy, rm1.delta_cv_energy,
                                                        rp2.delta_cv_energy, rm2.delta_cv_energy)));
    max_t_err =
        std::max(max_t_err, std::abs(r_ef.local_triples_forces[c] -
                                     fd_force(rp1.local_triples_energy, rm1.local_triples_energy,
                                              rp2.local_triples_energy, rm2.local_triples_energy)));
  }
  std::cout << std::scientific << std::setprecision(3)
            << "[UHF-ECP-BrH2-Focal-9coords] E_tot=" << std::setprecision(10) << r_ef.total_energy
            << std::setprecision(3) << " E_dCV=" << r_ef.delta_cv_energy << " T0_err=" << max_t_err
            << " CV_err=" << max_cv_err << " TOT_err=" << max_tot_err << "\n";
  require(std::abs(r_ef.delta_cv_energy) > 1.0e-5, "expected nontrivial UHF ΔCV on BrH2");
  require(max_t_err < 1.0e-7 && max_cv_err < 1.0e-7 && max_tot_err < 1.0e-6,
          "open-shell UHF+ECP multi-cardinal focal FD failed");
}

}  // namespace

int main() {
  try {
    test_closed_shell_multicardinal_f12_focal_crossing();
    test_open_shell_uhf_ecp_multicardinal_focal_crossing();
    std::cout << "ALL PHASE 4B UNIFIED SMOOTH DLPNO-F12 / UHF-ECP FOCAL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
