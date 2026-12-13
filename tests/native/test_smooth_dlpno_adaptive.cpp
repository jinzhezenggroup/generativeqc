#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_adaptive.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::AdaptiveLocalCcOptions;
using generativeqc::local_cc::AdaptiveLocalCcStopReason;
using generativeqc::local_cc::apply_local_cc_profile;
using generativeqc::local_cc::compute_adaptive_sparse_dlpno;
using generativeqc::local_cc::compute_sparse_dlpno_cpu;
using generativeqc::local_cc::estimate_discarded_space_error;
using generativeqc::local_cc::LocalCcErrorChannel;
using generativeqc::local_cc::LocalCcThresholdProfile;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothTriplesModel;
using generativeqc::local_cc::SparseDlpnoOptions;
using generativeqc::local_cc::SparseDlpnoResult;
using generativeqc::local_cc::SparsePairDiagnostic;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_smooth_dlpno_adaptive failure: " + msg);
}

template <typename Fn>
void require_throws(Fn&& fn, const std::string& label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "expected std::invalid_argument for " + label);
}

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) sh.primitives.push_back(Primitive{e, c});
  sys.shells.push_back(std::move(sh));
}

void add_o_obs_dz(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  add_shell(sys, atom, 1, {{0.25, 1.0}});
}

void add_c_obs_dz(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{71.61683735, 0.15432897}, {13.04509632, 0.53532814}, {3.53051216, 0.44463454}});
  add_shell(sys, atom, 0,
            {{2.94124936, -0.09996723}, {0.68348310, 0.39951283}, {0.22228992, 0.70011547}});
  add_shell(sys, atom, 1,
            {{2.94124936, 0.15591628}, {0.68348310, 0.60768372}, {0.22228992, 0.39195739}});
  add_shell(sys, atom, 1, {{0.18, 1.0}});
}

void add_h_obs_dz(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}});
  add_shell(sys, atom, 0, {{0.12, 1.0}});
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
  add_shell(sys, atom, 0, {{0.38, 1.0}});
  add_shell(sys, atom, 1, {{5.0, 1.0}});
  add_shell(sys, atom, 1, {{1.25, 1.0}});
  add_shell(sys, atom, 1, {{0.32, 1.0}});
  add_shell(sys, atom, 2, {{1.6, 1.0}});
}

void add_h_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{3.5, 1.0}});
  add_shell(sys, atom, 0, {{0.85, 1.0}});
  add_shell(sys, atom, 1, {{0.9, 1.0}});
}

std::pair<System, System> build_system_pair(const std::vector<Atom>& atoms) {
  System obs{}, aux{};
  obs.atoms = atoms;
  aux.atoms = atoms;
  obs.charge = aux.charge = 0;
  obs.multiplicity = aux.multiplicity = 1;
  obs.basis_representation = aux.basis_representation = generativeqc::core::kSphericalBasis;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_obs_dz(obs, a);
      add_o_aux(aux, a);
    } else if (atoms[a].atomic_number == 6) {
      add_c_obs_dz(obs, a);
      add_c_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_obs_dz(obs, a);
      add_h_aux(aux, a);
    } else {
      throw std::invalid_argument("Unsupported Z in test_smooth_dlpno_adaptive");
    }
  }
  return {std::move(obs), std::move(aux)};
}

std::vector<Atom> water_monomer() {
  return {
      {8, {0.0, 0.0, 0.0}},
      {1, {0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr, 0.0}},
      {1, {-0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr, 0.0}},
  };
}

std::vector<Atom> water_dimer() {
  return {
      {8, {0.0, 0.0, 0.0}},
      {1, {0.957 * kAngstromToBohr, 0.0, 0.0}},
      {1, {-0.239 * kAngstromToBohr, 0.927 * kAngstromToBohr, 0.0}},
      {8, {2.91 * kAngstromToBohr, 0.0, 0.0}},
      {1, {3.28 * kAngstromToBohr, 0.76 * kAngstromToBohr, 0.45 * kAngstromToBohr}},
      {1, {3.28 * kAngstromToBohr, -0.76 * kAngstromToBohr, 0.45 * kAngstromToBohr}},
  };
}

std::vector<Atom> hydrogen_peroxide() {
  return {
      {8, {0.0, 0.0, 0.0}},
      {8, {1.45 * kAngstromToBohr, 0.0, 0.0}},
      {1, {-0.25 * kAngstromToBohr, 0.93 * kAngstromToBohr, 0.0}},
      {1, {1.70 * kAngstromToBohr, -0.45 * kAngstromToBohr, 0.81 * kAngstromToBohr}},
  };
}

std::vector<Atom> methanol() {
  return {
      {6, {0.0, 0.0, 0.0}},
      {8, {1.43 * kAngstromToBohr, 0.0, 0.0}},
      {1, {1.75 * kAngstromToBohr, 0.91 * kAngstromToBohr, 0.0}},
      {1, {-0.38 * kAngstromToBohr, 1.02 * kAngstromToBohr, 0.0}},
      {1, {-0.38 * kAngstromToBohr, -0.51 * kAngstromToBohr, 0.89 * kAngstromToBohr}},
      {1, {-0.38 * kAngstromToBohr, -0.51 * kAngstromToBohr, -0.89 * kAngstromToBohr}},
  };
}

void test_fail_closed_validation_and_cancellation_diagnostics() {
  std::cout
      << "[1/5] Fail-closed contracts, cancellation visibility, and rank-crossing checks...\n";
  const auto [obs, aux] = build_system_pair(water_monomer());

  {
    AdaptiveLocalCcOptions bad{};
    bad.target_energy_error_eh = 0.0;
    require_throws([&] { (void)compute_adaptive_sparse_dlpno(obs, aux, bad); },
                   "zero target_energy_error_eh");
  }
  {
    AdaptiveLocalCcOptions bad{};
    bad.target_energy_error_eh = std::numeric_limits<double>::quiet_NaN();
    require_throws([&] { (void)compute_adaptive_sparse_dlpno(obs, aux, bad); },
                   "NaN target_energy_error_eh");
  }
  {
    AdaptiveLocalCcOptions bad{};
    bad.target_force_error_eh_per_bohr = 1.0e-4;
    bad.base_options.compute_forces = false;
    require_throws([&] { (void)compute_adaptive_sparse_dlpno(obs, aux, bad); },
                   "force target without compute_forces");
  }
  {
    AdaptiveLocalCcOptions bad{};
    bad.base_options.compute_forces = true;
    bad.base_options.hard_spatial_domain = true;
    require_throws([&] { (void)compute_adaptive_sparse_dlpno(obs, aux, bad); },
                   "hard_spatial_domain with compute_forces");
  }
  {
    AdaptiveLocalCcOptions bad{};
    bad.max_refinement_steps = 0;
    require_throws([&] { (void)compute_adaptive_sparse_dlpno(obs, aux, bad); },
                   "max_refinement_steps == 0");
  }

  // Synthetic diagnostic unit test: cancellation visibility + boundary near-degeneracy + roundoff.
  SparseDlpnoResult synth{};
  synth.stats.total_unique_pairs = 2;
  SparsePairDiagnostic p0{};
  p0.i = 0;
  p0.j = 0;
  p0.d_pao = 3;
  p0.r_pno = 1;
  p0.raw_pno_occ = {-1.0e-13, 0.05, 0.05001};  // near-degenerate boundary at 0.05 vs 0.05001
  p0.pno_occ = {0.05001};
  p0.w_pno = {1.0};
  p0.mp2_pair_energy_pao = -0.20;
  p0.mp2_pair_energy_pno = -0.15;  // delta = -0.05
  SparsePairDiagnostic p1{};
  p1.i = 0;
  p1.j = 1;
  p1.d_pao = 2;
  p1.r_pno = 1;
  p1.raw_pno_occ = {0.01, 0.40};
  p1.pno_occ = {0.40};
  p1.w_pno = {1.0};
  p1.mp2_pair_energy_pao = -0.10;
  p1.mp2_pair_energy_pno = -0.15;  // delta = +0.05 (cancels p0!)
  synth.pair_diagnostics = {p0, p1};

  const auto report =
      estimate_discarded_space_error(synth, LocalCcThresholdProfile::Loose, nullptr);
  require(std::abs(report.perturbative.pno_mp2_delta_signed_eh) < 1.0e-12,
          "expected signed pairwise cancellation near zero");
  require(std::abs(report.perturbative.pno_mp2_delta_abs_sum_eh - 0.10) < 1.0e-12,
          "expected pairwise abs sum to keep cancellation visible");
  require(report.perturbative.cancellation_ratio > 1.0e6,
          "expected large cancellation_ratio when opposite-sign errors cancel");
  require(report.composite_energy_error_proxy_eh >= 0.0099,
          "expected composite proxy to guard against accidental sign cancellation");
  require(report.occupation.near_degenerate_boundary_pairs == 1,
          "expected boundary near-degeneracy detection");
  require(std::abs(report.occupation.total_discarded_pno_weight - 0.06) < 1.0e-12,
          "expected negative roundoff -1e-13 clamped to zero");

  // Strongly negative eigenvalue must fail closed.
  synth.pair_diagnostics[0].raw_pno_occ[0] = -1.0e-3;
  require_throws(
      [&] { (void)estimate_discarded_space_error(synth, LocalCcThresholdProfile::Loose); },
      "strongly negative PNO occupation");
}

void test_three_estimator_calibration_and_interaction_energy() {
  std::cout
      << "[2/5] Held-out profile calibration & water-dimer interaction energy (DF-CCSD(T0))...\n";
  const auto [dimer_obs, dimer_aux] = build_system_pair(water_dimer());
  const auto [mono_obs, mono_aux] = build_system_pair(water_monomer());

  SparseDlpnoOptions canon_opts{};
  canon_opts.triples_model = SmoothTriplesModel::LocalT0;
  canon_opts.n_frozen_core = 2;
  apply_local_cc_profile(canon_opts, LocalCcThresholdProfile::Canonical);
  const auto dimer_canon = compute_sparse_dlpno_cpu(dimer_obs, dimer_aux, canon_opts);

  SparseDlpnoOptions mono_canon_opts = canon_opts;
  mono_canon_opts.n_frozen_core = 1;
  const auto mono_canon = compute_sparse_dlpno_cpu(mono_obs, mono_aux, mono_canon_opts);
  const double dE_int_canon = dimer_canon.total_energy - 2.0 * mono_canon.total_energy;

  double prev_occ_weight = std::numeric_limits<double>::infinity();
  for (LocalCcThresholdProfile prof :
       {LocalCcThresholdProfile::Loose, LocalCcThresholdProfile::Normal,
        LocalCcThresholdProfile::Tight}) {
    SparseDlpnoOptions d_opts = canon_opts;
    d_opts.mode = SmoothPnoMode::SmoothQuintic;
    d_opts.export_pair_diagnostics = true;
    apply_local_cc_profile(d_opts, prof);
    const auto d_res = compute_sparse_dlpno_cpu(dimer_obs, dimer_aux, d_opts);

    SparseDlpnoOptions m_opts = d_opts;
    m_opts.n_frozen_core = 1;
    const auto m_res = compute_sparse_dlpno_cpu(mono_obs, mono_aux, m_opts);

    const auto err_rep = estimate_discarded_space_error(d_res, prof, &dimer_canon,
                                                        LocalCcThresholdProfile::Canonical);
    const double true_err = std::abs(d_res.total_energy - dimer_canon.total_energy);
    const double dE_int = d_res.total_energy - 2.0 * m_res.total_energy;
    const double dE_int_err = std::abs(dE_int - dE_int_canon);

    std::cout << "  profile=" << generativeqc::local_cc::local_cc_profile_name(prof)
              << " true_dE=" << std::scientific << std::setprecision(3) << true_err
              << " Eh  dE_int_err=" << dE_int_err << " Eh"
              << "  occ_disc=" << err_rep.occupation.total_discarded_pno_weight
              << "  pert_mp2=" << std::abs(err_rep.perturbative.pno_mp2_delta_signed_eh)
              << "  dominant="
              << generativeqc::local_cc::local_cc_error_channel_name(err_rep.dominant_channel)
              << "\n";

    require(err_rep.occupation.total_discarded_pno_weight <= prev_occ_weight + 1.0e-12,
            "discarded PNO weight should not grow when tightening profile");
    prev_occ_weight = err_rep.occupation.total_discarded_pno_weight;
    if (prof == LocalCcThresholdProfile::Normal) {
      require(true_err < 2.0e-3, "Normal total-energy error vs canonical exceeded 2 mHa");
      require(dE_int_err < 1.5e-3, "Normal water-dimer interaction-energy error exceeded 1.5 mHa");
    }
    if (prof == LocalCcThresholdProfile::Tight) {
      require(true_err < 5.0e-4, "Tight total-energy error vs canonical exceeded 0.5 mHa");
      require(dE_int_err < 5.0e-4, "Tight water-dimer interaction-energy error exceeded 0.5 mHa");
    }
  }
}

void test_adaptive_energy_refinement_reaches_target_on_methanol() {
  std::cout << "[3/5] Adaptive energy refinement (Loose -> target) on held-out CH3OH CCSD(T0)...\n";
  const auto [obs, aux] = build_system_pair(methanol());

  SparseDlpnoOptions canon_opts{};
  canon_opts.triples_model = SmoothTriplesModel::LocalT0;
  canon_opts.n_frozen_core = 2;
  apply_local_cc_profile(canon_opts, LocalCcThresholdProfile::Canonical);
  const auto canon = compute_sparse_dlpno_cpu(obs, aux, canon_opts);

  AdaptiveLocalCcOptions adapt_opts{};
  adapt_opts.base_options.mode = SmoothPnoMode::SmoothQuintic;
  adapt_opts.base_options.triples_model = SmoothTriplesModel::LocalT0;
  adapt_opts.base_options.n_frozen_core = 2;
  adapt_opts.initial_profile = LocalCcThresholdProfile::Loose;
  adapt_opts.target_energy_error_eh = 5.0e-4;
  adapt_opts.max_refinement_steps = 5;

  const auto adapt = compute_adaptive_sparse_dlpno(obs, aux, adapt_opts);
  const double true_err = std::abs(adapt.final_result.total_energy - canon.total_energy);
  std::cout << "  final_profile="
            << generativeqc::local_cc::local_cc_profile_name(adapt.final_profile)
            << " stop=" << generativeqc::local_cc::adaptive_stop_reason_name(adapt.stop_reason)
            << " steps=" << adapt.steps.size() << " true_err=" << std::scientific
            << std::setprecision(3) << true_err << " Eh\n";

  require(adapt.target_met, "adaptive controller failed to meet 0.5 mHa target on CH3OH");
  require(adapt.steps.size() >= 2, "expected at least one refinement step from Loose");
  require(true_err < 1.0e-3, "adaptive final energy differed from canonical by >= 1 mHa");
  for (const auto& step : adapt.steps) {
    require(std::isfinite(step.total_energy_eh) && step.wall_seconds >= 0.0,
            "invalid step telemetry");
  }
}

void test_force_aware_adaptive_refinement_and_fd_parity() {
  std::cout
      << "[4/5] Force-aware adaptive refinement (#185 handoff) & central-FD parity on H2O2...\n";
  const auto atoms = hydrogen_peroxide();
  const auto [obs, aux] = build_system_pair(atoms);

  SparseDlpnoOptions canon_opts{};
  canon_opts.triples_model = SmoothTriplesModel::None;
  canon_opts.n_frozen_core = 2;
  canon_opts.compute_forces = true;
  apply_local_cc_profile(canon_opts, LocalCcThresholdProfile::Canonical);
  const auto canon = compute_sparse_dlpno_cpu(obs, aux, canon_opts);

  AdaptiveLocalCcOptions adapt_opts{};
  adapt_opts.base_options.mode = SmoothPnoMode::SmoothQuintic;
  adapt_opts.base_options.triples_model = SmoothTriplesModel::None;
  adapt_opts.base_options.n_frozen_core = 2;
  adapt_opts.base_options.compute_forces = true;
  adapt_opts.initial_profile = LocalCcThresholdProfile::Loose;
  adapt_opts.target_energy_error_eh = 5.0e-4;
  adapt_opts.target_force_error_eh_per_bohr = 2.0e-4;
  adapt_opts.max_refinement_steps = 5;

  const auto adapt = compute_adaptive_sparse_dlpno(obs, aux, adapt_opts);
  require(adapt.target_met, "force-aware adaptive controller failed to meet target on H2O2");
  require(adapt.final_result.total_forces.size() == 3 * atoms.size(),
          "missing analytic forces on adaptive final result");

  double max_f_err_canon = 0.0;
  for (std::size_t idx = 0; idx < adapt.final_result.total_forces.size(); ++idx) {
    max_f_err_canon = std::max(
        max_f_err_canon, std::abs(adapt.final_result.total_forces[idx] - canon.total_forces[idx]));
  }
  require(max_f_err_canon < 5.0e-4,
          "adaptive force differed from canonical DF-CCSD force by >= 5e-4 Eh/bohr");

  // Same-profile central finite-difference force verification on atom 0 x-coordinate.
  constexpr double h = 1.0e-4;
  auto atoms_plus = atoms;
  auto atoms_minus = atoms;
  atoms_plus[0].position[0] += h;
  atoms_minus[0].position[0] -= h;
  const auto [obs_p, aux_p] = build_system_pair(atoms_plus);
  const auto [obs_m, aux_m] = build_system_pair(atoms_minus);
  SparseDlpnoOptions fd_opts = adapt_opts.base_options;
  fd_opts.compute_forces = false;
  apply_local_cc_profile(fd_opts, adapt.final_profile);
  const double e_plus = compute_sparse_dlpno_cpu(obs_p, aux_p, fd_opts).total_energy;
  const double e_minus = compute_sparse_dlpno_cpu(obs_m, aux_m, fd_opts).total_energy;
  const double f_fd = -(e_plus - e_minus) / (2.0 * h);
  const double fd_err = std::abs(adapt.final_result.total_forces[0] - f_fd);
  std::cout << "  final_profile="
            << generativeqc::local_cc::local_cc_profile_name(adapt.final_profile)
            << " max_f_err_canon=" << std::scientific << std::setprecision(3) << max_f_err_canon
            << " fd_err=" << fd_err << " Eh/bohr\n";
  require(fd_err < 1.0e-6, "final adaptive analytic force failed central-FD check (< 1e-6)");
}

void test_cuda_adaptive_parity_if_visible() {
#if GENERATIVEQC_HAS_CUDA
  if (!generativeqc::local_cc::has_visible_cuda_device_sparse()) {
    std::cout << "[5/5] CUDA adaptive parity skipped (no visible CUDA device).\n";
    return;
  }
  std::cout << "[5/5] CUDA bucketed adaptive refinement parity on water dimer (CCSD(T0))...\n";
  const auto [obs, aux] = build_system_pair(water_dimer());
  AdaptiveLocalCcOptions opts{};
  opts.base_options.mode = SmoothPnoMode::SmoothQuintic;
  opts.base_options.triples_model = SmoothTriplesModel::LocalT0;
  opts.base_options.n_frozen_core = 2;
  opts.initial_profile = LocalCcThresholdProfile::Loose;
  opts.target_energy_error_eh = 5.0e-4;
  opts.max_refinement_steps = 4;

  const auto cpu = compute_adaptive_sparse_dlpno(obs, aux, opts);
  opts.base_options.use_cuda = true;
  const auto gpu = compute_adaptive_sparse_dlpno(obs, aux, opts);

  require(gpu.final_result.stats.used_cuda, "expected CUDA execution when use_cuda == true");
  require(gpu.final_profile == cpu.final_profile,
          "CPU and CUDA adaptive trajectories diverged in final profile");
  const double diff = std::abs(gpu.final_result.total_energy - cpu.final_result.total_energy);
  std::cout << "  CUDA final_profile="
            << generativeqc::local_cc::local_cc_profile_name(gpu.final_profile)
            << " |E_gpu - E_cpu|=" << std::scientific << std::setprecision(3) << diff << " Eh\n";
  require(diff < 1.0e-10, "CUDA adaptive energy diverged from CPU");
#else
  std::cout << "[5/5] CUDA adaptive parity skipped (CPU-only build).\n";
#endif
}

}  // namespace

int main() {
  try {
    test_fail_closed_validation_and_cancellation_diagnostics();
    test_three_estimator_calibration_and_interaction_energy();
    test_adaptive_energy_refinement_reaches_target_on_methanol();
    test_force_aware_adaptive_refinement_and_fd_parity();
    test_cuda_adaptive_parity_if_visible();
    std::cout << "ALL test_smooth_dlpno_adaptive TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "FAILED: " << exc.what() << "\n";
    return 1;
  }
}
