#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_focal.hpp"

namespace {

namespace f12 = generativeqc::f12;
using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::f12::F12AdditiveSlot;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::execute_smooth_dlpno_focal_cpu;
using generativeqc::local_cc::execute_smooth_dlpno_focal_energy_cpu;
using generativeqc::local_cc::SmoothDlpnoFocalRequest;
using generativeqc::local_cc::SmoothDlpnoFocalSlot;
using generativeqc::local_cc::SmoothFocalTriplesModel;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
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

void add_li_obs_cardinal(System& sys, std::uint32_t atom, int cardinal) {
  add_shell(sys, atom, 0,
            {{16.119575, 0.15432897}, {2.9362007, 0.53532814}, {0.7946505, 0.44463454}});
  add_shell(sys, atom, 0,
            {{0.6362897, -0.09996723}, {0.1478601, 0.39951283}, {0.0480887, 0.70011547}});
  add_shell(sys, atom, 1,
            {{0.6362897, 0.15591627}, {0.1478601, 0.60768372}, {0.0480887, 0.39195739}});
  if (cardinal >= 3) {
    add_shell(sys, atom, 0, {{0.025, 1.0}});
  }
}

void add_li_cabs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.0, 1.0}});
  add_shell(sys, atom, 1, {{1.2, 1.0}});
}

void add_li_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{12.0, 1.0}});
  add_shell(sys, atom, 0, {{3.0, 1.0}});
  add_shell(sys, atom, 0, {{0.7, 1.0}});
  add_shell(sys, atom, 0, {{0.18, 1.0}});
  add_shell(sys, atom, 1, {{2.0, 1.0}});
  add_shell(sys, atom, 1, {{0.5, 1.0}});
  add_shell(sys, atom, 2, {{1.0, 1.0}});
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
    if (z == 3) {
      add_li_obs_cardinal(slot.obs_system, a, cardinal);
      add_li_aux(slot.df_aux_system, a);
      if (with_cabs) add_li_cabs(cabs, a);
    } else if (z == 8) {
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

    // Smooth moving-domain spatial + PNO + triple + TNO crossing on the CC slot (O 1s frozen
    // to match delta_cv_slot.options.n_frozen_valence = 1 and prevent core double counting):
    auto& sp = req.rhf_options.spatial_cc_options;
    sp.enable_pao_domain = true;
    sp.pao_lo = 1.0e-3;
    sp.pao_hi = 0.35;
    sp.enable_local_fitting = true;
    sp.fit_lo = 5.0e-3;
    sp.fit_hi = 0.35;
    sp.fit_gamma = 1.0;
    sp.enable_pair_screening = true;
    sp.pair_lo = 1.0e-4;
    sp.pair_hi = 0.25;
    sp.ccsd_options.n_frozen_core = 1;
    sp.ccsd_options.localize_occupied = true;
    sp.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    sp.ccsd_options.n_lo = 1.0e-6;
    sp.ccsd_options.n_hi = 5.0e-5;
    req.rhf_options.enable_tno_filter = true;
    req.rhf_options.tno_lo = 1.0e-6;
    req.rhf_options.tno_hi = 5.0e-5;
    req.rhf_options.enable_triple_screening = true;
    req.rhf_options.triple_lo = 1.0e-6;
    req.rhf_options.triple_hi = 0.2;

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
    require(r_ef.provenance.f12_active && r_ef.provenance.cbs_hf_mp2_active &&
                r_ef.provenance.is_hybrid_f12_conventional_cc,
            "expected active F12, multi-cardinal CBS, and explicit hybrid F12/CC provenance");
    require(r_ef.provenance.n_frozen_core == 1 && !r_ef.provenance.cabs_ranks.empty() &&
                r_ef.provenance.same_root_max_hf_diff < 1.0e-9 &&
                r_ef.provenance.same_root_max_subspace_error < 1.0e-8,
            "expected verified frozen-core, CABS rank, and same-root subspace provenance");
    require(r_ef.provenance.tplus_orbital_scales.size() == 5,
            "expected per-active-orbital Kállay (T+) scales (5 active orbitals on H2O+H2 fc=1)");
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
  // 4. Fail-closed guards: mismatched n_frozen_core vs delta_cv n_frozen_valence, and separate
  //    df_jk_aux_system on closed-shell Smooth F12 slots must throw std::invalid_argument.
  {
    auto bad_cv = build_request(atoms, SmoothFocalTriplesModel::LocalT0Plus, false);
    bad_cv.rhf_options.spatial_cc_options.ccsd_options.n_frozen_core = 0;
    bool threw_cv = false;
    try {
      (void)execute_smooth_dlpno_focal_energy_cpu(bad_cv);
    } catch (const std::invalid_argument&) {
      threw_cv = true;
    }
    require(threw_cv, "mismatched n_frozen_core vs delta_cv n_frozen_valence must throw");

    auto bad_jk = build_request(atoms, SmoothFocalTriplesModel::LocalT0, false);
    bad_jk.primary_slot.df_jk_aux_system = bad_jk.primary_slot.df_aux_system;
    bool threw_jk = false;
    try {
      (void)execute_smooth_dlpno_focal_energy_cpu(bad_jk);
    } catch (const std::invalid_argument&) {
      threw_jk = true;
    }
    require(threw_jk, "separate df_jk_aux_system on closed-shell Smooth F12 slot must throw");
  }
}

void test_per_orbital_tplus_fragment_additivity_and_high_ccsd_cbs() {
  // 1. Strict fragment additivity (size-consistency) of per-occupied-orbital Kállay (T+):
  //    LiH (equil, fragment A, 2 active occ) + LiH-stretched (fragment B, 2 active occ, distinct q)
  //    at 5000 bohr separation! A single global-ratio (T+) would mix q_A and q_B and create
  //    spurious forces on A proportional to (dq/dR_A) * T_B.
  const std::vector<Atom> frag_a = {
      Atom{3, {0.0, 0.0, 0.0}},
      Atom{1, {0.0, 0.0, 2.60}},
  };
  const std::vector<Atom> frag_b = {
      Atom{3, {0.0, 0.0, 5000.0}},
      Atom{1, {0.0, 0.0, 5003.25}},
  };
  std::vector<Atom> super_atoms = frag_a;
  super_atoms.insert(super_atoms.end(), frag_b.begin(), frag_b.end());

  auto make_tplus_req = [&](const std::vector<Atom>& geom, bool forces) {
    SmoothDlpnoFocalRequest req{};
    req.primary_slot = build_slot(geom, 0, 1, /*cardinal=*/2, /*with_cabs=*/true, false, 1.0);
    req.enable_f12 = true;
    req.include_ccsd = true;
    req.triples_model = SmoothFocalTriplesModel::LocalT0Plus;
    req.compute_forces = forces;
    auto& sp = req.rhf_options.spatial_cc_options;
    sp.enable_pair_screening = true;
    sp.pair_lo = 1.0e-6;
    sp.pair_hi = 1.0e-3;
    sp.ccsd_options.n_frozen_core = 0;
    sp.ccsd_options.localize_occupied = true;
    sp.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    sp.ccsd_options.n_lo = 1.0e-6;
    sp.ccsd_options.n_hi = 5.0e-5;
    req.rhf_options.enable_triple_screening = true;
    req.rhf_options.triple_lo = 1.0e-6;
    req.rhf_options.triple_hi = 1.0e-3;
    return req;
  };

  const auto ra = execute_smooth_dlpno_focal_cpu(make_tplus_req(frag_a, true));
  const auto rb = execute_smooth_dlpno_focal_cpu(make_tplus_req(frag_b, true));
  const auto rab = execute_smooth_dlpno_focal_cpu(make_tplus_req(super_atoms, true));

  const double de_tp =
      std::abs(rab.local_triples_energy - (ra.local_triples_energy + rb.local_triples_energy));
  const double de_tot = std::abs(rab.total_energy - (ra.total_energy + rb.total_energy));
  require(std::isfinite(de_tp) && std::isfinite(de_tot),
          "nonfinite fragment-additivity energy difference");
  double max_df_tp_a = 0.0, max_df_tot_a = 0.0;
  for (std::size_t c = 0; c < 6; ++c) {
    const double df_tp = std::abs(rab.local_triples_forces[c] - ra.local_triples_forces[c]);
    const double df_tot = std::abs(rab.total_forces[c] - ra.total_forces[c]);
    require(std::isfinite(df_tp) && std::isfinite(df_tot),
            "nonfinite fragment-additivity force difference");
    max_df_tp_a = std::max(max_df_tp_a, df_tp);
    max_df_tot_a = std::max(max_df_tot_a, df_tot);
  }
  std::cout << std::scientific << std::setprecision(3)
            << "[per-orbital-(T+)-size-consistency] E_T+(A)=" << ra.local_triples_energy
            << " E_T+(B)=" << rb.local_triples_energy << " q_A=" << ra.provenance.tplus_scale_factor
            << " q_B=" << rb.provenance.tplus_scale_factor << " dE_T+=" << de_tp
            << " dE_tot=" << de_tot << " max_dF_T+(A)=" << max_df_tp_a
            << " max_dF_tot(A)=" << max_df_tot_a << "\n";
  require(
      std::abs(ra.local_triples_energy) > 5.0e-8 && std::abs(rb.local_triples_energy) > 5.0e-8 &&
          std::abs(ra.provenance.tplus_scale_factor - rb.provenance.tplus_scale_factor) > 1.0e-3,
      "fragments A and B must have nontrivial triples and distinct (T+) ratios");
  require(de_tp < 1.0e-8 && de_tot < 1.0e-8 && max_df_tp_a < 1.0e-8 && max_df_tot_a < 1.0e-8,
          "per-orbital Kállay (T+) failed fragment additivity for energy or forces");

  // 2. Two-cardinal high_ccsd_slot CC+triples CBS analytic force FD check on LiH!
  {
    auto build_hi_cc = [&](const std::vector<Atom>& geom, bool forces) {
      SmoothDlpnoFocalRequest req = make_tplus_req(geom, forces);
      req.high_cardinal_slot =
          build_slot(geom, 0, 1, /*cardinal=*/3, /*with_cabs=*/true, false, 1.2);
      req.high_ccsd_slot = build_slot(geom, 0, 1, /*cardinal=*/3, /*with_cabs=*/true, false, 1.2);
      return req;
    };
    const auto r0 = execute_smooth_dlpno_focal_cpu(build_hi_cc(frag_a, true));
    require(r0.provenance.cbs_ccsd_active && !r0.provenance.tplus_high_orbital_scales.empty(),
            "expected high_ccsd_slot CBS and high-cardinal (T+) provenance");
    constexpr double h = 2.5e-4;
    const std::size_t axis = 5;
    auto dp = frag_a, dm = frag_a;
    dp[axis / 3].position[axis % 3] += h;
    dm[axis / 3].position[axis % 3] -= h;
    const auto rp = execute_smooth_dlpno_focal_energy_cpu(build_hi_cc(dp, false));
    const auto rm = execute_smooth_dlpno_focal_energy_cpu(build_hi_cc(dm, false));
    const double f_tot_fd = -(rp.total_energy - rm.total_energy) / (2.0 * h);
    const double f_tp_fd = -(rp.local_triples_energy - rm.local_triples_energy) / (2.0 * h);
    const double err_tot = std::abs(r0.total_forces[axis] - f_tot_fd);
    const double err_tp = std::abs(r0.local_triples_forces[axis] - f_tp_fd);
    std::cout << "[high-ccsd-slot-CBS-FD] err_T+=" << err_tp << " err_tot=" << err_tot << "\n";
    require(err_tp < 1.0e-6 && err_tot < 1.0e-6, "high_ccsd_slot CBS (T0+) FD failed");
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

void test_f12_rotation_and_guard_regressions() {
  // Two-active-orbital RHF case (LiH, n_occ = 2, nondegenerate 1sigma/2sigma).
  const std::vector<Atom> lih = {{3, {0.0, 0.0, 0.0}}, {1, {0.0, 0.0, 3.015}}};
  const auto slot = build_slot(lih, 0, 1, /*cardinal=*/2, /*with_cabs=*/true, false, 1.0);
  const auto& obs = slot.obs_system;
  const auto& cabs = *slot.cabs_system;
  const auto& aux = slot.df_aux_system;

  // 1. Identity vs 45-degree occupied rotation for orbital_f12_energies vs f12_correction_energy.
  f12::MolecularDfMp2F12Options base_opts{};
  base_opts.n_frozen_core = 0;
  base_opts.active_occupied_rotation = {1.0, 0.0, 0.0, 1.0};
  const auto r_id = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, base_opts);
  require(r_id.orbital_f12_energies.size() == 2, "expected 2 active orbital F12 energies");
  const double sum_id = r_id.orbital_f12_energies[0] + r_id.orbital_f12_energies[1];
  require(std::isfinite(sum_id) && std::abs(sum_id - r_id.f12_correction_energy) < 1.0e-12,
          "identity rotation orbital_f12_energies must sum to canonical f12_correction_energy");

  const double c45 = std::sqrt(0.5);
  f12::MolecularDfMp2F12Options rot_opts = base_opts;
  rot_opts.active_occupied_rotation = {c45, -c45, c45, c45};
  const auto r_rot = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, rot_opts);
  const double sum_rot = r_rot.orbital_f12_energies[0] + r_rot.orbital_f12_energies[1];
  require(std::isfinite(sum_rot) &&
              std::abs(r_rot.f12_correction_energy - r_id.f12_correction_energy) < 1.0e-12,
          "canonical f12_correction_energy must remain unchanged under active_occupied_rotation");
  // Under nondegenerate 45-degree mixing, semicanonical diagonal-Fock orbital_f12_energies
  // are a separate localized approximation whose sum differs from canonical f12_correction_energy.
  require(std::abs(sum_rot - r_rot.f12_correction_energy) > 1.0e-6,
          "expected semicanonical rotated F12 sum to reflect diagonal-Fock non-invariance");

  // 2. Callback-only path preserves canonical orbital order even with swapped reference columns.
  const std::size_t n_obs = r_id.n_obs_ao;
  const std::size_t n_mo_obs = r_id.n_occ + r_id.n_vir;
  std::vector<double> swapped_ref(n_obs * 2, 0.0);
  for (std::size_t mu = 0; mu < n_obs; ++mu) {
    swapped_ref[mu * 2 + 0] = r_id.mo_coefficients_obs[mu * n_mo_obs + 1];
    swapped_ref[mu * 2 + 1] = r_id.mo_coefficients_obs[mu * n_mo_obs + 0];
  }
  std::vector<double> seen_cb;
  f12::MolecularDfMp2F12Options cb_opts{};
  cb_opts.compute_forces = true;
  cb_opts.reference_active_occ_mo = swapped_ref;
  cb_opts.f12_orbital_weight_callback = [&](const std::vector<double>& e_orb) {
    seen_cb = e_orb;
    return std::vector<double>{1.0, 0.0};
  };
  const auto r_cb = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, cb_opts);
  f12::MolecularDfMp2F12Options cb_plain{};
  cb_plain.compute_forces = true;
  cb_plain.f12_orbital_weight_callback = [](const std::vector<double>&) {
    return std::vector<double>{1.0, 0.0};
  };
  const auto r_cb_plain = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, cb_plain);
  require(seen_cb.size() == 2 && r_cb.orbital_f12_energies.size() == 2 &&
              std::abs(seen_cb[0] - r_id.orbital_f12_energies[0]) < 1.0e-12 &&
              std::abs(seen_cb[1] - r_id.orbital_f12_energies[1]) < 1.0e-12,
          "callback-only F12 weights must stay in canonical order");
  require(r_cb.weighted_f12_forces.size() == r_cb_plain.weighted_f12_forces.size() &&
              r_cb.weighted_f12_forces.size() == 6,
          "expected weighted F12 forces for 2-atom LiH");
  for (std::size_t k = 0; k < r_cb.weighted_f12_forces.size(); ++k) {
    require(std::isfinite(r_cb.weighted_f12_forces[k]) &&
                std::abs(r_cb.weighted_f12_forces[k] - r_cb_plain.weighted_f12_forces[k]) < 1.0e-10,
            "swapped reference_active_occ_mo must not permute callback-only weighted F12 forces");
  }

  // 3. Nonfinite reference_active_occ_mo must be rejected.
  bool nan_rejected = false;
  try {
    f12::MolecularDfMp2F12Options nan_opts{};
    nan_opts.reference_active_occ_mo = swapped_ref;
    nan_opts.reference_active_occ_mo[0] = std::numeric_limits<double>::quiet_NaN();
    (void)f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, nan_opts);
  } catch (const std::runtime_error&) {
    nan_rejected = true;
  }
  require(nan_rejected, "nonfinite reference_active_occ_mo must throw");

  // 4. Open-shell UHF F12 now supports frozen-core (#3588 1.2) while still rejecting unsupported
  // localization/rotation options; standalone compute_smooth_pno_ccsd_cpu still rejects
  // n_frozen_core.
  bool uhf_f12_rejected = false;
  try {
    f12::MolecularDfMp2F12Options uopts{};
    uopts.unrestricted = true;
    uopts.active_occupied_rotation = {1.0};
    (void)f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, uopts);
  } catch (const std::invalid_argument&) {
    uhf_f12_rejected = true;
  }
  require(uhf_f12_rejected,
          "open-shell UHF F12 must reject unsupported active_occupied_rotation option");

  bool standalone_fc_rejected = false;
  try {
    SmoothPnoCcsdOptions sopts{};
    sopts.n_frozen_core = 1;
    (void)compute_smooth_pno_ccsd_cpu(obs, aux, sopts);
  } catch (const std::invalid_argument&) {
    standalone_fc_rejected = true;
  }
  require(standalone_fc_rejected,
          "standalone compute_smooth_pno_ccsd_cpu must reject n_frozen_core");

  // 5. Conventional ccsd_slot carrying CABS with LocalT0 must not set f12_active/hybrid flag.
  SmoothDlpnoFocalRequest non_hybrid{};
  non_hybrid.primary_slot = build_slot(lih, 0, 1, /*cardinal=*/2, /*with_cabs=*/false, false, 1.0);
  non_hybrid.ccsd_slot = build_slot(lih, 0, 1, /*cardinal=*/2, /*with_cabs=*/true, false, 1.0);
  non_hybrid.enable_f12 = true;
  non_hybrid.include_ccsd = true;
  non_hybrid.triples_model = SmoothFocalTriplesModel::LocalT0;
  const auto r_nh = execute_smooth_dlpno_focal_energy_cpu(non_hybrid);
  require(!r_nh.provenance.f12_active && !r_nh.provenance.is_hybrid_f12_conventional_cc,
          "unused CABS on conventional ccsd_slot must not mark result as F12/hybrid");
}

void test_uhf_f12_sr_and_upstream_f12_focal_integration() {
  // 1. Open-shell UHF bent H2O+ doublet (non-degenerate ground state, avoiding diatomic pi_x/pi_y
  //    orbital degeneracy!): F12/CABS + X2C-1e ΔSR + dual-domain Smooth UHF (PAO + local-fit
  //    + SmoothMp2Pno + SmoothQuintic CC-PNO + LocalT0) with ALL 9/9-axis FD!
  const std::vector<Atom> h2o_plus_atoms = {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {1.42, 1.12, 0.06}},
      Atom{1, {-1.38, 1.15, -0.05}},
  };
  auto build_uhf_f12_sr_req = [&](const std::vector<Atom>& geom, bool forces) {
    SmoothDlpnoFocalRequest req{};
    req.primary_slot =
        build_slot(geom, /*charge=*/1, /*mult=*/2, /*cardinal=*/2, /*with_cabs=*/true,
                   /*ecp=*/false);
    req.enable_f12 = true;
    req.include_ccsd = true;
    req.triples_model = SmoothFocalTriplesModel::LocalT0;
    req.compute_forces = forces;
    req.uhf_options.mode = SmoothPnoMode::SmoothQuintic;
    req.uhf_options.n_lo = 1.0e-5;
    req.uhf_options.n_hi = 1.0e-3;
    req.uhf_options.enable_pao_domain = true;
    req.uhf_options.pao_lo = 0.05;
    req.uhf_options.pao_hi = 0.85;
    req.uhf_options.enable_local_fitting = true;
    req.uhf_options.fit_lo = 0.05;
    req.uhf_options.fit_hi = 0.85;
    req.uhf_options.fit_gamma = 0.1;
    req.uhf_options.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    req.uhf_options.mp2_n_lo = 5.0e-6;
    req.uhf_options.mp2_n_hi = 5.0e-4;
    req.uhf_options.n_frozen_core = 0;

    F12AdditiveSlot sr_slot{};
    sr_slot.obs_system = req.primary_slot.obs_system;
    sr_slot.df_aux_system = req.primary_slot.df_aux_system;
    sr_slot.options.n_frozen_valence = 0;
    req.delta_sr_slot = sr_slot;
    return req;
  };

  const auto r_uhf_ef = execute_smooth_dlpno_focal_cpu(build_uhf_f12_sr_req(h2o_plus_atoms, true));
  const auto r_uhf_e =
      execute_smooth_dlpno_focal_energy_cpu(build_uhf_f12_sr_req(h2o_plus_atoms, true));
  require(r_uhf_ef.provenance.is_open_shell_uhf && r_uhf_ef.provenance.f12_active &&
              r_uhf_ef.provenance.is_hybrid_f12_conventional_cc &&
              !r_uhf_ef.provenance.cabs_ranks.empty() && r_uhf_ef.provenance.cabs_ranks[0] > 0 &&
              r_uhf_ef.provenance.same_root_max_hf_diff < 1.0e-9 &&
              r_uhf_ef.provenance.same_root_max_subspace_error < 1.0e-7,
          "UHF F12+ΔSR provenance/same-root verification failed");
  require(std::abs(r_uhf_ef.delta_sr_energy) > 1.0e-6, "expected nonzero open-shell X2C ΔSR");
  require(std::abs(r_uhf_ef.total_energy - r_uhf_e.total_energy) < 1.0e-11,
          "UHF F12+ΔSR E+F vs E-only energy mismatch");

  const double h = 4.0e-4;
  double max_tot_err = 0.0, max_sr_err = 0.0, max_mp2_err = 0.0;
  for (std::size_t c = 0; c < 9; ++c) {
    auto eval = [&](double d) {
      auto g = h2o_plus_atoms;
      g[c / 3].position[c % 3] += d;
      return execute_smooth_dlpno_focal_energy_cpu(build_uhf_f12_sr_req(g, false));
    };
    const auto pc = eval(+h);
    const auto mc = eval(-h);
    const auto pf = eval(+0.5 * h);
    const auto mf = eval(-0.5 * h);
    auto rich = [&](double epc, double emc, double epf, double emf) {
      return (4.0 * (-(epf - emf) / h) - (-(epc - emc) / (2.0 * h))) / 3.0;
    };
    max_tot_err = std::max(
        max_tot_err, std::abs(r_uhf_ef.total_forces[c] - rich(pc.total_energy, mc.total_energy,
                                                              pf.total_energy, mf.total_energy)));
    max_sr_err = std::max(max_sr_err, std::abs(r_uhf_ef.delta_sr_forces[c] -
                                               rich(pc.delta_sr_energy, mc.delta_sr_energy,
                                                    pf.delta_sr_energy, mf.delta_sr_energy)));
    max_mp2_err =
        std::max(max_mp2_err, std::abs(r_uhf_ef.local_mp2_f12_forces[c] -
                                       rich(pc.local_mp2_f12_energy, mc.local_mp2_f12_energy,
                                            pf.local_mp2_f12_energy, mf.local_mp2_f12_energy)));
  }
  std::cout << std::scientific << std::setprecision(3)
            << "[UHF-F12+SR-Focal-9/9] cabs_rank=" << r_uhf_ef.provenance.cabs_ranks[0]
            << " E_sr=" << r_uhf_ef.delta_sr_energy << " MP2F12_err=" << max_mp2_err
            << " SR_err=" << max_sr_err << " TOT_err=" << max_tot_err << "\n";
  require(max_mp2_err < 1.0e-7 && max_sr_err < 1.0e-7 && max_tot_err < 1.0e-7,
          "open-shell UHF F12 + X2C ΔSR 9/9-axis focal FD failed");

  // 2. Upstream P4 `f12::execute_f12_focal_cpu` Smooth DLPNO integration:
  //    (a) FullCanonical regression parity vs canonical `execute_f12_focal_cpu`
  //    (HF+CABS+MP2-F12+ΔSR)
  const std::vector<Atom> lih = {
      Atom{3, {0.0, 0.0, 0.0}},
      Atom{1, {0.0, 0.0, 3.05}},
  };
  auto to_f12_slot = [](const SmoothDlpnoFocalSlot& s) {
    f12::F12BasisSlot out{};
    out.obs_system = s.obs_system;
    out.cabs_system = *s.cabs_system;
    out.df_aux_system = s.df_aux_system;
    out.cardinal = s.cardinal;
    out.slater_beta = s.slater_beta;
    return out;
  };
  const auto slot2 = build_slot(lih, 0, 1, /*cardinal=*/2, /*with_cabs=*/true, false, 1.0);
  const auto slot3 = build_slot(lih, 0, 1, /*cardinal=*/3, /*with_cabs=*/true, false, 1.1);
  {
    f12::F12FocalRequest can_req{};
    can_req.primary_slot = to_f12_slot(slot2);
    can_req.high_cardinal_slot = to_f12_slot(slot3);
    can_req.compute_forces = true;
    F12AdditiveSlot sr{};
    sr.obs_system = slot2.obs_system;
    sr.df_aux_system = slot2.df_aux_system;
    can_req.delta_sr_slot = sr;
    const auto r_can = f12::execute_f12_focal_cpu(can_req);

    f12::F12FocalRequest sm_req = can_req;
    sm_req.smooth_dlpno.enabled = true;
    sm_req.smooth_dlpno.full_canonical = true;
    const auto r_sm = f12::execute_f12_focal_cpu(sm_req);
    const double dE = std::abs(r_sm.total_energy - r_can.total_energy);
    double max_dF = 0.0;
    for (std::size_t c = 0; c < 6; ++c) {
      max_dF = std::max(max_dF, std::abs(r_sm.total_forces[c] - r_can.total_forces[c]));
    }
    std::cout << "[upstream-f12-focal-canonical-parity] |dE|=" << dE << " max|dF|=" << max_dF
              << "\n";
    require(r_sm.used_smooth_dlpno && !r_can.used_smooth_dlpno && dE < 1.0e-10 && max_dF < 1.0e-9,
            "upstream execute_f12_focal_cpu Smooth FullCanonical parity mismatch");
  }

  //    (b) Dual-cardinal high_ccsd_slot + TPlus directly through upstream `execute_f12_focal_cpu`!
  {
    f12::F12FocalRequest req{};
    req.primary_slot = to_f12_slot(slot2);
    req.high_cardinal_slot = to_f12_slot(slot3);
    req.ccsd_slot = to_f12_slot(slot2);
    req.high_ccsd_slot = to_f12_slot(slot3);
    req.triples_model = f12::F12TriplesModel::TPlus;
    req.compute_forces = true;
    req.smooth_dlpno.enabled = true;
    req.smooth_dlpno.full_canonical = false;
    req.smooth_dlpno.pno_n_lo = 1.0e-5;
    req.smooth_dlpno.pno_n_hi = 1.0e-3;
    req.smooth_dlpno.enable_pao_domain = true;
    req.smooth_dlpno.pao_lo = 0.05;
    req.smooth_dlpno.pao_hi = 0.85;
    req.smooth_dlpno.enable_local_fitting = true;
    req.smooth_dlpno.fit_lo = 0.05;
    req.smooth_dlpno.fit_hi = 0.85;
    req.smooth_dlpno.fit_gamma = 0.1;
    req.smooth_dlpno.enable_mp2_pno = true;
    req.smooth_dlpno.mp2_n_lo = 5.0e-6;
    req.smooth_dlpno.mp2_n_hi = 5.0e-4;
    const auto r_ef = f12::execute_f12_focal_cpu(req);
    require(r_ef.used_smooth_dlpno && r_ef.is_hybrid_f12_conventional_cc,
            "expected Smooth hybrid provenance through upstream execute_f12_focal_cpu");

    const std::vector<std::size_t> all6 = {0, 1, 2, 3, 4, 5};
    const double hc = 4.0e-4;
    double max_err = 0.0;
    for (std::size_t c : all6) {
      auto eval = [&](double d) {
        auto g = lih;
        g[c / 3].position[c % 3] += d;
        f12::F12FocalRequest r = req;
        r.compute_forces = false;
        const auto s2 = build_slot(g, 0, 1, 2, true, false, 1.0);
        const auto s3 = build_slot(g, 0, 1, 3, true, false, 1.1);
        r.primary_slot = to_f12_slot(s2);
        r.high_cardinal_slot = to_f12_slot(s3);
        r.ccsd_slot = to_f12_slot(s2);
        r.high_ccsd_slot = to_f12_slot(s3);
        return f12::execute_f12_focal_cpu(r).total_energy;
      };
      const double f_fd = (4.0 * (-(eval(+0.5 * hc) - eval(-0.5 * hc)) / hc) -
                           (-(eval(+hc) - eval(-hc)) / (2.0 * hc))) /
                          3.0;
      max_err = std::max(max_err, std::abs(r_ef.total_forces[c] - f_fd));
    }
    std::cout << "[upstream-f12-focal-Smooth-highCCSD-CBS-6/6] E_tot=" << std::setprecision(10)
              << r_ef.total_energy << std::setprecision(3) << " max_fd_err=" << max_err << "\n";
    require(max_err < 1.0e-7,
            "upstream execute_f12_focal_cpu Smooth dual-cardinal high_ccsd_slot FD failed");
    // Verify stability diagnostics and slot_continuity_states (including high_ccsd) are populated!
    require(r_ef.diagnostics.primary_internal_stability.has_value(),
            "expected primary_internal_stability diagnostic on Smooth execute_f12_focal_cpu");
    require(r_ef.slot_continuity_states.size() == 4,
            "expected 4 slot_continuity_states (primary, high_cardinal, ccsd, high_ccsd)");
    const auto fd_cont = f12::evaluate_focal_richardson_fd_forces_cpu(req, {5}, 4.0e-4, 0.99);
    require(fd_cont.min_observed_singular_value > 0.99 &&
                std::abs(fd_cont.forces[5] - r_ef.total_forces[5]) < 1.0e-7,
            "evaluate_focal_richardson_fd_forces_cpu same-root continuity check failed on Smooth");
  }

  //    (c) Regression guards: extreme CBS alpha stability, high_ccsd_slot without ccsd_slot,
  //        canonical rejection of high_ccsd_slot, TPlus with ccsd_enable_f12=false, UHF
  //        df_jk_aux_system rejection when do_f12=false, and delta_sr_slot.options.unrestricted.
  {
    // Extreme hf_cbs_alpha=1000 must stay finite (no 0/0 underflow).
    f12::F12FocalRequest ext_req{};
    ext_req.primary_slot = to_f12_slot(slot2);
    ext_req.high_cardinal_slot = to_f12_slot(slot3);
    ext_req.hf_cbs_alpha = 1000.0;
    ext_req.corr_cbs_exponent = 1000.0;
    ext_req.smooth_dlpno.enabled = true;
    ext_req.smooth_dlpno.full_canonical = true;
    const auto r_ext = f12::execute_f12_focal_cpu(ext_req);
    require(std::isfinite(r_ext.total_energy) && std::isfinite(r_ext.hf_cabs_energy),
            "extreme CBS alpha/exponent produced non-finite Smooth focal energy");

    // high_ccsd_slot without ccsd_slot must run CC CBS on Smooth, and throw on canonical!
    f12::F12FocalRequest hi_only{};
    hi_only.primary_slot = to_f12_slot(slot2);
    hi_only.high_ccsd_slot = to_f12_slot(slot3);
    hi_only.triples_model = f12::F12TriplesModel::TPlus;
    hi_only.ccsd_enable_f12 = false;
    bool can_rejected_hi = false;
    try {
      (void)f12::execute_f12_focal_cpu(hi_only);
    } catch (const std::invalid_argument&) {
      can_rejected_hi = true;
    }
    require(can_rejected_hi, "canonical execute_f12_focal_cpu must reject high_ccsd_slot");

    hi_only.smooth_dlpno.enabled = true;
    hi_only.smooth_dlpno.full_canonical = true;
    const auto r_hi_tplus_nof12 = f12::execute_f12_focal_cpu(hi_only);
    f12::F12FocalRequest hi_conv = hi_only;
    hi_conv.triples_model = f12::F12TriplesModel::ConventionalT;
    const auto r_hi_conv = f12::execute_f12_focal_cpu(hi_conv);
    require(std::abs(r_hi_tplus_nof12.delta_ccsd_f12b_energy) > 1.0e-6 &&
                std::abs(r_hi_tplus_nof12.triples_energy - r_hi_conv.triples_energy) < 1.0e-12,
            "high_ccsd_slot without ccsd_slot or TPlus with ccsd_enable_f12=false mismatch");
    bool saw_cc_lo = false, saw_cc_hi = false, saw_t_lo = false, saw_t_hi = false;
    const double exp_w_hi = 27.0 / 19.0;
    const double exp_w_lo = -8.0 / 19.0;
    for (const auto& c : r_hi_tplus_nof12.components) {
      if (c.name == "local_cc_increment_low") {
        saw_cc_lo = (std::abs(c.weight - exp_w_lo) < 1.0e-12);
      } else if (c.name == "local_cc_increment_high") {
        saw_cc_hi = (std::abs(c.weight - exp_w_hi) < 1.0e-12);
      } else if (c.name == "local_triples_low") {
        saw_t_lo = (std::abs(c.weight - exp_w_lo) < 1.0e-12);
      } else if (c.name == "local_triples_high") {
        saw_t_hi = (std::abs(c.weight - exp_w_hi) < 1.0e-12);
      }
    }
    require(saw_cc_lo && saw_cc_hi && saw_t_lo && saw_t_hi,
            "high_ccsd_slot-only Smooth request must emit CBS low/high CC and triples components");
    require(r_hi_tplus_nof12.sanity_report.n_valence_electrons > 0,
            "Smooth dispatch must evaluate sanity_report rather than returning a default struct");

    // Native SmoothDlpnoFocalRequest with caller-supplied primary initial_density and
    // cross_basis_warm_start=false must keep the primary density for the primary solve (and any
    // same-OBS secondary slot) while clearing it on a different-basis high_cardinal_slot instead
    // of failing with a basis-size mismatch.
    {
      const auto base_rhf = compute_smooth_pno_ccsd_cpu(slot2.obs_system, slot2.df_aux_system,
                                                        SmoothPnoCcsdOptions{});
      const std::size_t nbf_prim = base_rhf.n_occ + base_rhf.n_vir;
      std::vector<double> valid_seed(nbf_prim * nbf_prim, 0.0);
      for (std::size_t mu = 0; mu < nbf_prim; ++mu) valid_seed[mu * nbf_prim + mu] = 0.1;

      SmoothDlpnoFocalRequest seed_req{};
      seed_req.primary_slot = slot2;
      seed_req.high_cardinal_slot = slot3;
      seed_req.ccsd_slot = slot2;
      seed_req.include_ccsd = true;
      seed_req.cross_basis_warm_start = false;
      seed_req.rhf_options.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
      seed_req.rhf_options.spatial_cc_options.ccsd_options.initial_density = valid_seed;
      const auto r_seeded = execute_smooth_dlpno_focal_energy_cpu(seed_req);
      require(std::isfinite(r_seeded.total_energy) && r_seeded.high_cardinal_hf_energy.has_value(),
              "explicit primary initial_density must not leak into larger high_cardinal_slot and "
              "must expose high_cardinal_hf_energy");
    }

    // MP2-only UHF Smooth request with triples_model=TPlus must skip triples (not throw).
    f12::F12FocalRequest mp2_uhf_tplus{};
    mp2_uhf_tplus.primary_slot = to_f12_slot(slot2);
    mp2_uhf_tplus.unrestricted = true;
    mp2_uhf_tplus.triples_model = f12::F12TriplesModel::TPlus;
    mp2_uhf_tplus.smooth_dlpno.enabled = true;
    mp2_uhf_tplus.smooth_dlpno.full_canonical = true;
    const auto r_mp2_uhf = f12::execute_f12_focal_cpu(mp2_uhf_tplus);
    require(std::isfinite(r_mp2_uhf.total_energy) && r_mp2_uhf.triples_energy == 0.0,
            "MP2-only UHF Smooth request with triples_model=TPlus must skip triples");

    // UHF dedicated CC slot with separate df_jk_aux_system is now supported natively (#3621 §2c)
    // and must match the identical combined-aux run cleanly even when enable_f12=false.
    SmoothDlpnoFocalRequest uhf_jk_req{};
    uhf_jk_req.primary_slot = build_slot(lih, 0, 1, 2, false, false, 1.0);
    uhf_jk_req.ccsd_slot = build_slot(lih, 0, 1, 2, false, false, 1.0);
    uhf_jk_req.ccsd_slot->df_jk_aux_system = uhf_jk_req.ccsd_slot->df_aux_system;
    uhf_jk_req.enable_f12 = false;
    uhf_jk_req.force_uhf = true;
    uhf_jk_req.include_ccsd = true;
    uhf_jk_req.uhf_options.mode = SmoothPnoMode::FullCanonical;
    const auto r_uhf_jk = execute_smooth_dlpno_focal_energy_cpu(uhf_jk_req);
    uhf_jk_req.ccsd_slot->df_jk_aux_system.reset();
    const auto r_uhf_no_jk = execute_smooth_dlpno_focal_energy_cpu(uhf_jk_req);
    std::cout << "[uhf-jk-parity] E_jk=" << std::setprecision(12) << r_uhf_jk.total_energy
              << " E_nojk=" << r_uhf_no_jk.total_energy
              << " diff=" << std::abs(r_uhf_jk.total_energy - r_uhf_no_jk.total_energy) << "\n";
    require(std::isfinite(r_uhf_jk.total_energy) &&
                std::abs(r_uhf_jk.total_energy - r_uhf_no_jk.total_energy) < 1.0e-10,
            "UHF Smooth slot with df_jk_aux_system must match combined-aux energy (#3621 §2c)");

    // delta_sr_slot.options.unrestricted=true on closed-shell primary preserves delta_sr_uhf.
    SmoothDlpnoFocalRequest sr_uhf_req{};
    sr_uhf_req.primary_slot = slot2;
    sr_uhf_req.include_ccsd = false;
    sr_uhf_req.rhf_options.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    F12AdditiveSlot sr_slot{};
    sr_slot.obs_system = slot2.obs_system;
    sr_slot.df_aux_system = slot2.df_aux_system;
    sr_slot.options.unrestricted = true;
    sr_uhf_req.delta_sr_slot = sr_slot;
    const auto r_sr_uhf = execute_smooth_dlpno_focal_energy_cpu(sr_uhf_req);
    bool found_sr_uhf = false;
    for (const auto& c : r_sr_uhf.components) {
      if (c.name == "delta_sr_uhf") found_sr_uhf = true;
    }
    require(found_sr_uhf, "delta_sr_slot.options.unrestricted=true must preserve delta_sr_uhf");
  }
}

}  // namespace

int main() {
  try {
    test_closed_shell_multicardinal_f12_focal_crossing();
    test_per_orbital_tplus_fragment_additivity_and_high_ccsd_cbs();
    test_open_shell_uhf_ecp_multicardinal_focal_crossing();
    test_f12_rotation_and_guard_regressions();
    test_uhf_f12_sr_and_upstream_f12_focal_integration();
    std::cout << "ALL PHASE 4B UNIFIED SMOOTH DLPNO-F12 / UHF-ECP FOCAL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
