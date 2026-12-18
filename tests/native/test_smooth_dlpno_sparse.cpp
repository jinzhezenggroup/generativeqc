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
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_local_triples_cpu;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_smooth_spatial_dlpno_cpu;
using generativeqc::local_cc::compute_sparse_dlpno_cpu;
using generativeqc::local_cc::SmoothLocalTriplesOptions;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothSpatialDlpnoOptions;
using generativeqc::local_cc::SmoothTriplesModel;
using generativeqc::local_cc::SparseDlpnoOptions;
using generativeqc::local_cc::SparseDlpnoResult;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_sparse failure: " + msg);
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
      throw std::invalid_argument("Unsupported atomic number in test_smooth_dlpno_sparse");
    }
  }
  return {obs, aux};
}

std::vector<Atom> h2o_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.0, 0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr}},
      Atom{1, {0.0, -0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr}},
  };
}

std::vector<Atom> h2_atoms(double z_shift_bohr) {
  return {
      Atom{1, {0.0, 0.0, z_shift_bohr}},
      Atom{1, {0.0, 0.0, z_shift_bohr + 0.74 * kAngstromToBohr}},
  };
}

/** Build an all-trans linear alkane C_n H_{2n+2} with tetrahedral C-C (1.54 A) and C-H (1.09 A). */
std::vector<Atom> linear_alkane_atoms(std::size_t n_carbons) {
  const double r_cc = 1.54 * kAngstromToBohr;
  const double r_ch = 1.09 * kAngstromToBohr;
  const double sin_half = std::sqrt(2.0 / 3.0);  // sin(109.4712 deg / 2)
  const double cos_half = std::sqrt(1.0 / 3.0);  // cos(109.4712 deg / 2)
  const double dx = r_cc * sin_half;
  const double dy = r_cc * cos_half;

  std::vector<Atom> atoms;
  atoms.reserve(3 * n_carbons + 2);
  for (std::size_t m = 0; m < n_carbons; ++m) {
    const double cx = static_cast<double>(m) * dx;
    const double cy = (m % 2 == 0) ? 0.0 : dy;
    atoms.push_back(Atom{6, {cx, cy, 0.0}});
    const double h_y_dir = (m % 2 == 0) ? -1.0 : 1.0;
    atoms.push_back(Atom{1, {cx, cy + h_y_dir * r_ch * cos_half, r_ch * sin_half}});
    atoms.push_back(Atom{1, {cx, cy + h_y_dir * r_ch * cos_half, -r_ch * sin_half}});
  }
  // Terminal H on C_0 (along -x, +y) and on C_{n-1}.
  atoms.push_back(Atom{1, {-r_ch * sin_half, r_ch * cos_half, 0.0}});
  const double last_x = static_cast<double>(n_carbons - 1) * dx;
  const double last_y = ((n_carbons - 1) % 2 == 0) ? 0.0 : dy;
  const double last_dir = ((n_carbons - 1) % 2 == 0) ? 1.0 : -1.0;
  atoms.push_back(Atom{1, {last_x + r_ch * sin_half, last_y + last_dir * r_ch * cos_half, 0.0}});
  return atoms;
}

SparseDlpnoOptions make_full_canonical_options(bool localize, SmoothTriplesModel triples_model) {
  SparseDlpnoOptions o{};
  o.mode = SmoothPnoMode::FullCanonical;
  o.localize_occupied = localize;
  o.enable_pao_domain = false;
  o.enable_local_fitting = false;
  o.enable_pair_screening = false;
  o.enable_pair_energy_screening = false;
  o.enable_tno_filter = false;
  o.enable_triple_screening = false;
  o.filter_singles = false;
  o.triples_model = triples_model;
  o.ccsd_amplitude_tolerance = 1.0e-11;
  o.ccsd_energy_tolerance = 1.0e-12;
  o.lmp2_tolerance = 1.0e-12;
  o.t1_tolerance = 1.0e-11;
  return o;
}

SparseDlpnoOptions make_local_sparse_options(SmoothPnoMode mode, double pno_hi,
                                             SmoothTriplesModel triples_model) {
  SparseDlpnoOptions o{};
  o.mode = mode;
  o.pno_lo = 0.3 * pno_hi;
  o.pno_hi = pno_hi;
  o.localize_occupied = true;
  o.enable_pao_domain = true;
  o.pao_lo = 1.0e-4;
  o.pao_hi = 1.0e-2;
  o.enable_local_fitting = true;
  o.fit_lo = 1.0e-4;
  o.fit_hi = 1.0e-2;
  o.enable_pair_screening = true;
  o.pair_lo = 1.0e-6;
  o.pair_hi = 1.0e-3;
  o.enable_pair_energy_screening = true;
  o.pair_energy_lo = 3.0e-5;
  o.pair_energy_hi = 1.0e-4;
  o.enable_tno_filter = true;
  o.tno_lo = 3.0e-9;
  o.tno_hi = 1.0e-8;
  o.enable_triple_screening = true;
  o.triple_lo = 1.0e-7;
  o.triple_hi = 1.0e-4;
  o.filter_singles = true;
  o.triples_model = triples_model;
  return o;
}

void test_canonical_parity() {
  std::cout << "[Test 1] Full-space canonical DF-MP2 / DF-CCSD / (T0) / (T1) parity on H2O...\n";
  const auto [obs, aux] = build_system_pair(h2o_atoms());

  // Reference: existing dense canonical DF-CCSD(T) driver.
  SmoothLocalTriplesOptions ref_opts{};
  ref_opts.model = SmoothTriplesModel::LocalT0;
  ref_opts.enable_tno_filter = false;
  ref_opts.enable_triple_screening = false;
  ref_opts.spatial_cc_options.enable_pao_domain = false;
  ref_opts.spatial_cc_options.enable_local_fitting = false;
  ref_opts.spatial_cc_options.enable_pair_screening = false;
  ref_opts.spatial_cc_options.ccsd_options.mode = SmoothPnoMode::FullCanonical;
  ref_opts.spatial_cc_options.ccsd_options.localize_occupied = false;
  ref_opts.spatial_cc_options.ccsd_options.filter_singles = false;
  ref_opts.spatial_cc_options.ccsd_options.ccsd_amplitude_tolerance = 1.0e-11;
  ref_opts.spatial_cc_options.ccsd_options.ccsd_energy_tolerance = 1.0e-12;
  const auto ref_can = compute_smooth_local_triples_cpu(obs, aux, ref_opts);

  // Sparse engine in canonical occupied basis (T0):
  const auto sp_can = compute_sparse_dlpno_cpu(
      obs, aux, make_full_canonical_options(false, SmoothTriplesModel::LocalT0));

  // Sparse engine in Pipek-Mezey localized occupied basis (T1) must recover identical canonical
  // DF-MP2, DF-CCSD, and DF-CCSD(T) energies!
  const auto sp_loc_t1 = compute_sparse_dlpno_cpu(
      obs, aux, make_full_canonical_options(true, SmoothTriplesModel::LocalT1));

  const double d_hf = std::abs(sp_can.hf_energy - ref_can.hf_energy);
  const double d_mp2_can = std::abs(sp_can.mp2_corr_energy - ref_can.mp2_corr_energy);
  const double d_cc_can = std::abs(sp_can.ccsd_corr_energy - ref_can.ccsd_corr_energy);
  const double d_t0_can = std::abs(sp_can.triples_energy - ref_can.triples_energy);

  const double d_mp2_loc = std::abs(sp_loc_t1.mp2_corr_energy - ref_can.mp2_corr_energy);
  const double d_cc_loc = std::abs(sp_loc_t1.ccsd_corr_energy - ref_can.ccsd_corr_energy);
  const double d_t1_loc = std::abs(sp_loc_t1.triples_energy - ref_can.triples_energy);

  std::cout << std::scientific << std::setprecision(3) << "  canonical (T0) diffs: dHF=" << d_hf
            << " dMP2=" << d_mp2_can << " dCCSD=" << d_cc_can << " dT0=" << d_t0_can << "\n"
            << "  localized (T1) diffs: dMP2=" << d_mp2_loc << " dCCSD=" << d_cc_loc
            << " dT1=" << d_t1_loc << " (LMP2 it=" << sp_loc_t1.lmp2_iterations
            << ", CCSD it=" << sp_loc_t1.ccsd_iterations
            << ", T1 it=" << sp_loc_t1.triples_iterations << ")\n";

  require(d_hf < 1.0e-12, "HF canonical parity failed");
  require(d_mp2_can < 1.0e-11, "MP2 canonical parity failed");
  require(d_cc_can < 1.0e-10, "CCSD canonical parity failed");
  require(d_t0_can < 1.0e-10, "(T0) canonical parity failed");
  require(d_mp2_loc < 1.0e-10, "Localized LMP2 canonical recovery failed");
  require(d_cc_loc < 1.0e-10, "Localized CCSD canonical recovery failed");
  require(d_t1_loc < 1.0e-10, "Localized (T1) canonical recovery failed");
}

void test_smooth_and_hard_convergence() {
  std::cout
      << "[Test 2] SmoothQuintic & HardPnoMp2Recovery convergence toward canonical DF-CCSD(T)...\n";
  const auto [obs, aux] = build_system_pair(h2o_atoms());
  const auto ref = compute_sparse_dlpno_cpu(
      obs, aux, make_full_canonical_options(false, SmoothTriplesModel::LocalT0));

  for (const SmoothPnoMode mode :
       {SmoothPnoMode::SmoothQuintic, SmoothPnoMode::HardPnoMp2Recovery}) {
    const char* name = (mode == SmoothPnoMode::SmoothQuintic) ? "SmoothQuintic" : "HardPnoMp2";
    double prev_err = 1.0e9;
    for (const double pno_hi : {1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10}) {
      auto opts = make_local_sparse_options(mode, pno_hi, SmoothTriplesModel::LocalT1);
      opts.enable_pao_domain = false;
      opts.enable_local_fitting = false;
      opts.enable_pair_screening = false;
      opts.enable_pair_energy_screening = false;
      opts.enable_triple_screening = false;
      opts.tno_lo = 0.3 * pno_hi;
      opts.tno_hi = pno_hi;
      const auto r = compute_sparse_dlpno_cpu(obs, aux, opts);
      const double err_cc = std::abs(r.ccsd_corr_energy - ref.ccsd_corr_energy);
      const double err_tot = std::abs(r.total_corr_energy - ref.total_corr_energy);
      std::cout << "  " << name << " pno_hi=" << std::scientific << std::setprecision(1) << pno_hi
                << " mean_pno=" << std::fixed << std::setprecision(2) << r.stats.mean_pno_rank
                << " mean_tno=" << r.stats.mean_tno_rank << " |dCCSD|=" << std::scientific
                << std::setprecision(2) << err_cc << " |dCCSD(T)|=" << err_tot
                << " mp2_rec=" << r.mp2_pno_recovery_energy << "\n";
      require(err_tot <= prev_err + 1.0e-6,
              "Total correlation error failed to decrease monotonically");
      prev_err = err_tot;
    }
    require(prev_err < 1.0e-5, "Tight PNO/TNO did not converge within 1e-5 Eh of canonical");
  }
}

void test_fragment_additivity() {
  std::cout << "[Test 3] Fragment size consistency (H2O + H2 @ 1e7 bohr)...\n";
  const auto a = h2o_atoms();
  const auto b = h2_atoms(1.0e7);
  std::vector<Atom> ab = a;
  ab.insert(ab.end(), b.begin(), b.end());

  const auto [obs_a, aux_a] = build_system_pair(a);
  const auto [obs_b, aux_b] = build_system_pair(b);
  const auto [obs_ab, aux_ab] = build_system_pair(ab);

  for (const auto model : {SmoothTriplesModel::LocalT0, SmoothTriplesModel::LocalT1}) {
    auto opts = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, model);
    opts.lmp2_tolerance = 1.0e-12;
    opts.ccsd_amplitude_tolerance = 1.0e-11;
    opts.ccsd_energy_tolerance = 1.0e-12;
    opts.t1_tolerance = 1.0e-11;
    const auto ra = compute_sparse_dlpno_cpu(obs_a, aux_a, opts);
    const auto rb = compute_sparse_dlpno_cpu(obs_b, aux_b, opts);
    const auto rab = compute_sparse_dlpno_cpu(obs_ab, aux_ab, opts);

    const double d_hf = std::abs(rab.hf_energy - (ra.hf_energy + rb.hf_energy));
    const double d_mp2 = std::abs(rab.mp2_corr_energy - (ra.mp2_corr_energy + rb.mp2_corr_energy));
    const double d_cc =
        std::abs(rab.ccsd_corr_energy - (ra.ccsd_corr_energy + rb.ccsd_corr_energy));
    const double d_tr = std::abs(rab.triples_energy - (ra.triples_energy + rb.triples_energy));
    const char* mname = (model == SmoothTriplesModel::LocalT0) ? "(T0)" : "(T1)";
    std::cout << "  " << mname << " additivity: dHF=" << std::scientific << std::setprecision(2)
              << d_hf << " dMP2=" << d_mp2 << " dCCSD=" << d_cc << " dT=" << d_tr
              << " pairs(A+B)=" << (ra.stats.active_unique_pairs + rb.stats.active_unique_pairs)
              << " vs AB=" << rab.stats.active_unique_pairs << " triples(A+B)="
              << (ra.stats.active_unique_triples + rb.stats.active_unique_triples)
              << " vs AB=" << rab.stats.active_unique_triples << "\n";

    require(d_hf < 1.0e-9, "HF additivity failed");
    require(d_mp2 < 1.0e-9, "MP2 additivity failed");
    require(d_cc < 1.0e-9, "CCSD additivity failed");
    require(d_tr < 1.0e-9, "Triples additivity failed");
    require(rab.stats.active_unique_pairs ==
                ra.stats.active_unique_pairs + rb.stats.active_unique_pairs,
            "Cross-fragment pairs were not screened out");
    require(rab.stats.active_unique_triples ==
                ra.stats.active_unique_triples + rb.stats.active_unique_triples,
            "Cross-fragment triples were not screened out");
  }
}

void test_host_memory_budget_fail_closed() {
  std::cout << "[Test 4] Host memory budget preflight fail-closed enforcement...\n";
  const auto [obs, aux] = build_system_pair(h2o_atoms());

  auto opts =
      make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, SmoothTriplesModel::LocalT0);
  opts.host_memory_budget_bytes = 1024;
  bool threw = false;
  try {
    (void)compute_sparse_dlpno_cpu(obs, aux, opts);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("host memory budget exceeded") != std::string::npos;
  }
  require(threw, "Expected fail-closed host_memory_budget_bytes exception");
  std::cout << "  fail-closed budget check passed.\n";
}

void test_alkane_chain_scaling_and_memory() {
  std::cout
      << "[Test 5] Linear alkane chain scaling & memory-boundedness (C4..C10 DZ, frozen C 1s)...\n";

  // First measure sparse vs full-canonical accuracy and speedup on C4H10.
  {
    const auto [obs4, aux4] = build_system_pair(linear_alkane_atoms(4));
    auto can_opts = make_full_canonical_options(false, SmoothTriplesModel::LocalT0);
    can_opts.n_frozen_core = 4;
    const auto r_can = compute_sparse_dlpno_cpu(obs4, aux4, can_opts);

    auto sp_opts = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                             SmoothTriplesModel::LocalT0);
    sp_opts.n_frozen_core = 4;
    const auto r_sp = compute_sparse_dlpno_cpu(obs4, aux4, sp_opts);

    const double cc_rec_pct = 100.0 * r_sp.ccsd_corr_energy / r_can.ccsd_corr_energy;
    const double t0_rec_pct = 100.0 * r_sp.triples_energy / r_can.triples_energy;
    const double speedup_corr = (r_can.timing.ccsd_sec + r_can.timing.triples_sec) /
                                std::max(1.0e-9, r_sp.timing.ccsd_sec + r_sp.timing.triples_sec);
    std::cout << std::fixed << std::setprecision(3)
              << "  C4H10 accuracy vs canonical: CCSD recovery=" << cc_rec_pct
              << "% (dE=" << (r_sp.ccsd_corr_energy - r_can.ccsd_corr_energy) * 1.0e3
              << " mEh), (T0) recovery=" << t0_rec_pct << "% | CCSD+(T0) speedup=" << speedup_corr
              << "x (" << (r_can.timing.ccsd_sec + r_can.timing.triples_sec) << "s -> "
              << (r_sp.timing.ccsd_sec + r_sp.timing.triples_sec) << "s)\n";
    require(cc_rec_pct > 99.0 && cc_rec_pct < 101.0,
            "C4H10 CCSD correlation recovery out of range");
  }

  std::vector<std::size_t> chain_lengths = {4, 6, 8, 10};
  std::vector<SparseDlpnoResult> results;
  results.reserve(chain_lengths.size());

  std::cout << "  Chain | nbf  naux  O_act  V  | cc_pairs/cand  triples(act/cand) | "
               "meanPNO meanTNO | pairMB  tripMB | scf(s) lmp2(s) ccsd(s) t0(s) tot(s)\n";
  for (std::size_t n_c : chain_lengths) {
    const auto [obs, aux] = build_system_pair(linear_alkane_atoms(n_c));
    auto opts = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                          SmoothTriplesModel::LocalT0);
    opts.n_frozen_core = n_c;  // Freeze the n_c Carbon 1s core orbitals.
    opts.allow_scf_fp64_floor_fallback = true;
    const auto r = compute_sparse_dlpno_cpu(obs, aux, opts);
    results.push_back(r);

    const double pair_mb = static_cast<double>(r.stats.peak_pair_state_bytes) / (1024.0 * 1024.0);
    const double trip_mb = static_cast<double>(r.stats.peak_triples_bytes) / (1024.0 * 1024.0);
    std::cout << "  C" << std::setw(2) << n_c << "   | " << std::setw(4) << r.stats.n_bf << " "
              << std::setw(4) << r.stats.n_aux << " " << std::setw(5) << r.stats.n_act_occ << " "
              << std::setw(3) << r.stats.n_vir << " | " << std::setw(4) << r.stats.strong_ccsd_pairs
              << "/" << std::setw(4) << r.stats.candidate_unique_pairs << "     " << std::setw(5)
              << r.stats.active_unique_triples << "/" << std::setw(5)
              << r.stats.candidate_unique_triples << "      | " << std::fixed
              << std::setprecision(2) << std::setw(6) << r.stats.mean_pno_rank << "  "
              << std::setw(6) << r.stats.mean_tno_rank << "  | " << std::setw(6) << pair_mb << "  "
              << std::setw(6) << trip_mb << " | " << std::setprecision(3) << r.timing.df_rhf_sec
              << "  " << r.timing.lmp2_and_pno_sec << "   " << r.timing.ccsd_sec << "   "
              << r.timing.triples_sec << "  " << r.timing.total_sec << "\n";
  }

  // Verify locality & bounded-memory invariants across C4 -> C10:
  const auto& r4 = results.front();
  const auto& r10 = results.back();
  const double frac_pairs_4 = static_cast<double>(r4.stats.strong_ccsd_pairs) /
                              static_cast<double>(r4.stats.candidate_unique_pairs);
  const double frac_pairs_10 = static_cast<double>(r10.stats.strong_ccsd_pairs) /
                               static_cast<double>(r10.stats.candidate_unique_pairs);
  const double triple_ratio =
      static_cast<double>(r10.stats.active_unique_triples) /
      static_cast<double>(std::max<std::size_t>(1, r4.stats.active_unique_triples));
  const double dense_triple_ratio = std::pow(
      static_cast<double>(r10.stats.n_act_occ) / static_cast<double>(r4.stats.n_act_occ), 3.0);
  const double exp_corr = std::log((r10.timing.ccsd_sec + r10.timing.triples_sec) /
                                   std::max(1.0e-9, r4.timing.ccsd_sec + r4.timing.triples_sec)) /
                          std::log(10.0 / 4.0);

  std::cout << std::fixed << std::setprecision(2)
            << "  C4->C10 pair active fraction: " << (100.0 * frac_pairs_4) << "% -> "
            << (100.0 * frac_pairs_10) << "% | active triples ratio=" << triple_ratio
            << "x (dense O^3=" << dense_triple_ratio
            << "x) | CCSD+(T0) scaling exponent p=" << exp_corr << "\n";

  require(frac_pairs_10 < frac_pairs_4, "Active pair fraction did not decrease on longer chain");
  require(triple_ratio < 0.5 * dense_triple_ratio,
          "Active triples did not scale sub-cubically on linear alkane chain");
  require(r10.stats.peak_triples_bytes < 64ULL * 1024ULL * 1024ULL,
          "C10H22 streaming (T0) exceeded 64 MB triples memory bound");
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_bucketed_parity_and_budget() {
  std::cout << "[Test 6] Live CUDA bucketed PP-ladder & triples batch parity + budget checks...\n";
  const auto [obs, aux] = build_system_pair(linear_alkane_atoms(4));

  auto opts_cpu =
      make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, SmoothTriplesModel::LocalT0);
  opts_cpu.n_frozen_core = 4;
  opts_cpu.use_cuda = false;
  const auto r_cpu = compute_sparse_dlpno_cpu(obs, aux, opts_cpu);

  auto opts_gpu = opts_cpu;
  opts_gpu.use_cuda = true;
  opts_gpu.gpu_bucket_alignment = 4;
  const auto r_gpu = compute_sparse_dlpno_cpu(obs, aux, opts_gpu);

  const double d_cc = std::abs(r_gpu.ccsd_corr_energy - r_cpu.ccsd_corr_energy);
  const double d_t0 = std::abs(r_gpu.triples_energy - r_cpu.triples_energy);
  std::cout << "  C4H10 CPU vs CUDA: dCCSD=" << std::scientific << std::setprecision(3) << d_cc
            << " dT0=" << d_t0 << " buckets=" << r_gpu.stats.gpu_bucket_count
            << " fwd_batches=" << r_gpu.stats.cuda_forward_batches
            << " fwd_kernels=" << r_gpu.stats.cuda_forward_kernels
            << " h2d_B=" << r_gpu.stats.cuda_h2d_bytes << " d2h_B=" << r_gpu.stats.cuda_d2h_bytes
            << " syncs=" << r_gpu.stats.cuda_sync_count
            << " dev_peak_B=" << r_gpu.stats.cuda_peak_device_bytes
            << " pad_overhead=" << std::fixed << std::setprecision(2)
            << r_gpu.stats.gpu_padding_overhead_ratio
            << "x | CCSD time CPU=" << std::setprecision(3) << r_cpu.timing.ccsd_sec
            << "s GPU=" << r_gpu.timing.ccsd_sec << "s\n";

  require(r_gpu.stats.used_cuda && r_gpu.stats.execution_backend == "cuda",
          "CUDA execution backend/flag not set");
  require(r_gpu.stats.gpu_bucket_count > 0, "Expected non-zero GPU bucket count");
  require(r_gpu.stats.gpu_triples_batches > 0, "Expected molecular CUDA triples batch dispatch");
  require(r_gpu.stats.cuda_forward_batches > 0 && r_gpu.stats.cuda_forward_kernels > 0 &&
              r_gpu.stats.cuda_forward_flops > 0 && r_gpu.stats.cuda_h2d_bytes > 0 &&
              r_gpu.stats.cuda_d2h_bytes > 0 && r_gpu.stats.cuda_sync_count > 0 &&
              r_gpu.stats.cuda_peak_device_bytes > 0 && !r_gpu.stats.cpu_reference_stages.empty(),
          "Expected complete forward CUDA telemetry counters on C4H10");
  require(d_cc < 1.0e-11, "CPU vs CUDA CCSD parity exceeded 1e-11 Eh");
  require(d_t0 < 1.0e-11, "CPU vs CUDA (T0) parity exceeded 1e-11 Eh");

  // Test device_memory_budget_bytes chunking parity (8 MB forces multi-chunk GPU execution).
  auto opts_chunk = opts_gpu;
  opts_chunk.device_memory_budget_bytes = 8ULL * 1024ULL * 1024ULL;
  const auto r_chunk = compute_sparse_dlpno_cpu(obs, aux, opts_chunk);
  require(std::abs(r_chunk.ccsd_corr_energy - r_cpu.ccsd_corr_energy) < 1.0e-11,
          "Chunked GPU device budget parity failed");

  // Tight host_memory_budget_bytes multi-triple parity for both LocalT0 and LocalT1 on CUDA:
  // exercises dynamic preparation+batch subchunking and overlap accounting (#3621 §5).
  {
    auto opts_t0_hb = opts_gpu;
    opts_t0_hb.host_memory_budget_bytes = 132ULL * 1024ULL * 1024ULL;
    const auto r_t0_hb = compute_sparse_dlpno_cpu(obs, aux, opts_t0_hb);
    require(r_t0_hb.stats.gpu_triples_batches > 1,
            "Expected multi-batch CUDA triples under tight LocalT0 host budget");
    require(std::abs(r_t0_hb.ccsd_corr_energy - r_cpu.ccsd_corr_energy) < 1.0e-11 &&
                std::abs(r_t0_hb.triples_energy - r_cpu.triples_energy) < 1.0e-11,
            "Tight host-budget CUDA LocalT0 parity failed");

    auto opts_t1_cpu = opts_cpu;
    opts_t1_cpu.triples_model = SmoothTriplesModel::LocalT1;
    opts_t1_cpu.t1_tolerance = 1.0e-12;
    const auto r_t1_cpu = compute_sparse_dlpno_cpu(obs, aux, opts_t1_cpu);
    auto opts_t1_hb = opts_gpu;
    opts_t1_hb.triples_model = SmoothTriplesModel::LocalT1;
    opts_t1_hb.t1_tolerance = 1.0e-12;
    opts_t1_hb.host_memory_budget_bytes = 356ULL * 1024ULL * 1024ULL;
    const auto r_t1_hb = compute_sparse_dlpno_cpu(obs, aux, opts_t1_hb);
    const double d_t1_hb = std::abs(r_t1_hb.triples_energy - r_t1_cpu.triples_energy);
    std::cout << "  Tight host-budget CUDA triples: LocalT0 |dT0|=" << std::scientific
              << std::setprecision(3) << std::abs(r_t0_hb.triples_energy - r_cpu.triples_energy)
              << " batches=" << r_t0_hb.stats.gpu_triples_batches << " | LocalT1 |dT1|=" << d_t1_hb
              << " batches=" << r_t1_hb.stats.gpu_triples_batches << "\n";
    require(r_t1_hb.stats.gpu_triples_batches > 1,
            "Expected multi-batch CUDA triples under tight LocalT1 host budget");
    require(r_t0_hb.stats.peak_triples_bytes <= opts_t0_hb.host_memory_budget_bytes &&
                r_t1_hb.stats.peak_triples_bytes <= opts_t1_hb.host_memory_budget_bytes,
            "Recorded peak_triples_bytes (including CUDA staging) must remain within host budget");
    require(d_t1_hb < 1.0e-11, "Tight host-budget CUDA LocalT1 parity failed");
  }

  // Reused unbounded SparseCudaContext must discard optional cuBLAS workspace before rejecting a
  // tight-budget scalar triples GEMM call (#3621 §5).
  {
    auto reused_ctx = generativeqc::local_cc::create_sparse_cuda_context();
    generativeqc::local_cc::SparseCudaTriplesContractionBatch scalar_b{};
    scalar_b.n_triples = 1;
    scalar_b.r_pad = 1;
    scalar_b.r_pair_pad = 1;
    scalar_b.lhs = {2.0};
    scalar_b.rhs = {3.0};
    const std::size_t sf = generativeqc::local_cc::run_sparse_dlpno_triples_gemm_batch_cuda(
        scalar_b, /*device_memory_budget_bytes=*/28, reused_ctx.get());
    require(sf == 2 && scalar_b.out.size() == 1 && std::abs(scalar_b.out[0] - 6.0) < 1.0e-12,
            "Tight-budget scalar triples GEMM on reused unbounded context failed");
  }

  // Test fail-closed tiny device budget.
  auto opts_tiny = opts_gpu;
  opts_tiny.device_memory_budget_bytes = 64;
  bool threw_gpu = false;
  try {
    (void)compute_sparse_dlpno_cpu(obs, aux, opts_tiny);
  } catch (const std::runtime_error& e) {
    threw_gpu = std::string(e.what()).find("device_memory_budget_bytes") != std::string::npos;
  }
  require(threw_gpu, "Expected fail-closed device_memory_budget_bytes exception");

  // Direct test of batched GPU triples GEMM helper against CPU reference.
  generativeqc::local_cc::SparseCudaTriplesContractionBatch batch{};
  batch.n_triples = 8;
  batch.r_pad = 8;
  batch.r_pair_pad = 6;
  const std::size_t m_dim = batch.r_pad * batch.r_pad;
  batch.lhs.resize(batch.n_triples * m_dim * batch.r_pair_pad);
  batch.rhs.resize(batch.n_triples * batch.r_pair_pad * batch.r_pad);
  for (std::size_t idx = 0; idx < batch.lhs.size(); ++idx) {
    batch.lhs[idx] = std::sin(0.13 * static_cast<double>(idx + 1));
  }
  for (std::size_t idx = 0; idx < batch.rhs.size(); ++idx) {
    batch.rhs[idx] = std::cos(0.17 * static_cast<double>(idx + 1));
  }
  const std::size_t flops =
      generativeqc::local_cc::run_sparse_dlpno_triples_gemm_batch_cuda(batch, 64ULL * 1024ULL);
  require(flops == 2 * batch.n_triples * m_dim * batch.r_pair_pad * batch.r_pad,
          "Unexpected triples GPU batch FLOP count");
  double max_diff = 0.0;
  for (std::size_t t = 0; t < batch.n_triples; ++t) {
    for (std::size_t r = 0; r < m_dim; ++r) {
      for (std::size_t c = 0; c < batch.r_pad; ++c) {
        double ref_val = 0.0;
        for (std::size_t k = 0; k < batch.r_pair_pad; ++k) {
          ref_val += batch.lhs[(t * m_dim + r) * batch.r_pair_pad + k] *
                     batch.rhs[(t * batch.r_pair_pad + k) * batch.r_pad + c];
        }
        const double got = batch.out[(t * m_dim + r) * batch.r_pad + c];
        require(std::isfinite(got), "Non-finite output from batched triples CUDA GEMM");
        max_diff = std::max(max_diff, std::abs(got - ref_val));
      }
    }
  }
  std::cout << "  Batched triples CUDA GEMM max_diff=" << std::scientific << std::setprecision(2)
            << max_diff << "\n";
  require(max_diff < 1.0e-12, "Batched triples CUDA GEMM parity failed");

  // Overflow guard for pathological gpu_bucket_alignment (e.g. 2^32 on 64-bit).
  auto opts_ovf = opts_gpu;
  opts_ovf.gpu_bucket_alignment = (std::size_t{1} << 32);
  bool threw_ovf = false;
  try {
    (void)compute_sparse_dlpno_cpu(obs, aux, opts_ovf);
  } catch (const std::overflow_error&) {
    threw_ovf = true;
  }
  require(threw_ovf, "Expected overflow_error for pathological gpu_bucket_alignment");
}
#endif

void test_review_guard_and_invariance_regressions() {
  std::cout << "[Test 7] Entry validation, triple permutation invariance, and smooth screening "
               "continuity...\n";
  const auto [obs, aux] = build_system_pair(h2o_atoms());

  // 1. StepWeight is explicitly rejected.
  {
    auto o = make_local_sparse_options(SmoothPnoMode::StepWeight, 1.0e-6, SmoothTriplesModel::None);
    bool threw = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux, o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "StepWeight must be rejected with std::invalid_argument");
  }

  // 2. include_ccsd=false with non-None triples_model is rejected; triples_model=None succeeds.
  {
    auto o = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                       SmoothTriplesModel::LocalT1);
    o.include_ccsd = false;
    bool threw = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux, o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "include_ccsd=false with LocalT1 must throw std::invalid_argument");

    o.triples_model = SmoothTriplesModel::None;
    const auto r_mp2 = compute_sparse_dlpno_cpu(obs, aux, o);
    require(std::isfinite(r_mp2.mp2_corr_energy) && r_mp2.triples_iterations == 0,
            "MP2-only path with triples_model=None must succeed");
  }

  // 3. Enabled smooth screening windows with equal endpoints (lo == hi) must be rejected;
  //    disabled filters with equal endpoints remain accepted.
  {
    auto check_bad = [&](auto mutator, const char* label) {
      auto o = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                         SmoothTriplesModel::LocalT0);
      mutator(o);
      bool threw = false;
      try {
        (void)compute_sparse_dlpno_cpu(obs, aux, o);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, std::string("expected invalid_argument for ") + label);
    };
    check_bad([](SparseDlpnoOptions& o) { o.pao_hi = o.pao_lo; }, "pao_lo == pao_hi");
    check_bad([](SparseDlpnoOptions& o) { o.fit_hi = o.fit_lo; }, "fit_lo == fit_hi");
    check_bad([](SparseDlpnoOptions& o) { o.pair_hi = o.pair_lo; }, "pair_lo == pair_hi");
    check_bad([](SparseDlpnoOptions& o) { o.pair_energy_hi = o.pair_energy_lo; },
              "pair_energy_lo == pair_energy_hi");
    check_bad([](SparseDlpnoOptions& o) { o.tno_hi = o.tno_lo; }, "tno_lo == tno_hi");
    check_bad([](SparseDlpnoOptions& o) { o.triple_hi = o.triple_lo; }, "triple_lo == triple_hi");

    auto ok_disabled = make_full_canonical_options(false, SmoothTriplesModel::None);
    ok_disabled.pair_hi = ok_disabled.pair_lo;
    ok_disabled.tno_hi = ok_disabled.tno_lo;
    ok_disabled.triple_hi = ok_disabled.triple_lo;
    const auto r_ok = compute_sparse_dlpno_cpu(obs, aux, ok_disabled);
    require(std::isfinite(r_ok.ccsd_corr_energy), "disabled equal-endpoint filters must succeed");
  }

  // 4. Screened triple set & energy invariance under orbital relabeling on a 3-H2 chain
  //    explicitly verifying the two-edge strong-pair graph (3 diagonals + A-B + B-C = 5 pairs,
  //    with A-C screened out) under both [A, B, C] and [A, C, B] orderings.
  {
    std::vector<Atom> chain_abc;
    for (double z : {0.0, 4.5, 9.0}) {
      auto h2 = h2_atoms(z);
      chain_abc.insert(chain_abc.end(), h2.begin(), h2.end());
    }
    // Reorder fragments as [A, C, B] so the central hub B has the largest orbital index (2)!
    std::vector<Atom> chain_acb;
    for (double z : {0.0, 9.0, 4.5}) {
      auto h2 = h2_atoms(z);
      chain_acb.insert(chain_acb.end(), h2.begin(), h2.end());
    }
    const auto [obs_abc, aux_abc] = build_system_pair(chain_abc);
    const auto [obs_acb, aux_acb] = build_system_pair(chain_acb);
    auto o = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                       SmoothTriplesModel::LocalT0);
    o.enable_pair_screening = false;
    o.enable_pao_domain = false;
    o.enable_local_fitting = false;
    o.triple_lo = 1.0e-18;
    o.triple_hi = 1.0e-15;
    o.ccsd_amplitude_tolerance = 1.0e-11;
    o.ccsd_energy_tolerance = 1.0e-12;
    // Choose pair_energy_lo strictly between |E_MP2(A,C)| and |E_MP2(A,B)| so ONLY A-B & B-C
    // survive as off-diagonal strong pairs (exact 2-edge star graph with hub B!).
    double lo_pe = 1.0e-12, hi_pe = 1.0e-2;
    for (int step = 0; step < 30; ++step) {
      const double mid = std::sqrt(lo_pe * hi_pe);
      auto o_try = o;
      o_try.triples_model = SmoothTriplesModel::None;
      o_try.pair_energy_lo = mid;
      o_try.pair_energy_hi = mid * 2.0;
      const auto r_try = compute_sparse_dlpno_cpu(obs_abc, aux_abc, o_try);
      if (r_try.stats.strong_ccsd_pairs == 5) {
        o.pair_energy_lo = mid;
        o.pair_energy_hi = mid * 2.0;
        break;
      }
      if (r_try.stats.strong_ccsd_pairs > 5) {
        lo_pe = mid;
      } else {
        hi_pe = mid;
      }
    }
    const auto r_abc = compute_sparse_dlpno_cpu(obs_abc, aux_abc, o);
    const auto r_acb = compute_sparse_dlpno_cpu(obs_acb, aux_acb, o);
    require(r_abc.stats.strong_ccsd_pairs == 5 && r_acb.stats.strong_ccsd_pairs == 5,
            "expected two-edge 3-H2 strong-pair graph (3 diagonals + A-B + B-C = 5 pairs)");
    // Connected-subgraph triples on 3 orbitals with 2-edge star A-B, B-C are uniquely the 8
    // triples {(A,A,A),(B,B,B),(C,C,C),(A,A,B),(A,B,B),(B,B,C),(B,C,C),(A,B,C)}, excluding the
    // disconnected pairs (A,A,C) and (A,C,C). Thus active_unique_triples == 8 certifies that the
    // all-distinct triple {A,B,C} survived in BOTH orderings!
    require(r_abc.stats.active_unique_triples == 8 && r_acb.stats.active_unique_triples == 8,
            "expected all 8 connected triples including {A,B,C} under both orbital orderings");
    require(std::abs(r_abc.triples_energy) > 1.0e-7,
            "expected nontrivial triples energy in 3-H2 permutation test");
    require(std::abs(r_abc.triples_energy - r_acb.triples_energy) < 1.0e-10,
            "screened triples_energy changed under orbital permutation");
  }

  // 5. Verified pair_energy_lo cutoff crossing (both CCSD and TNO LocalT0) on a 2-H2 dimer:
  //    bisect to the exact inter-fragment |E_MP2| cutoff and assert strong_ccsd_pairs changes
  //    by 1 while CCSD and (T0) energies remain continuous across +-1e-6 of the threshold.
  {
    std::vector<Atom> dimer = h2_atoms(0.0);
    auto h2b = h2_atoms(5.5);
    dimer.insert(dimer.end(), h2b.begin(), h2b.end());
    const auto [obs_d, aux_d] = build_system_pair(dimer);
    auto o_base = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                            SmoothTriplesModel::LocalT0);
    o_base.enable_pair_screening = false;
    o_base.enable_pao_domain = false;
    o_base.enable_local_fitting = false;
    o_base.enable_triple_screening = false;
    o_base.ccsd_amplitude_tolerance = 1.0e-11;
    o_base.ccsd_energy_tolerance = 1.0e-12;

    double lo_t = 0.0, hi_t = 1.0e-2;
    for (int step = 0; step < 30; ++step) {
      const double mid = 0.5 * (lo_t + hi_t);
      auto o_try = o_base;
      o_try.include_ccsd = true;
      o_try.triples_model = SmoothTriplesModel::None;
      o_try.pair_energy_lo = mid;
      o_try.pair_energy_hi = mid + 1.0e-3;
      const auto r_try = compute_sparse_dlpno_cpu(obs_d, aux_d, o_try);
      if (r_try.stats.strong_ccsd_pairs == 3) {
        lo_t = mid;  // Inter-fragment pair still active.
      } else {
        hi_t = mid;  // Inter-fragment pair dropped to weak MP2.
      }
    }
    auto o_below = o_base;
    o_below.pair_energy_lo = std::max(0.0, lo_t - 1.0e-7);
    o_below.pair_energy_hi = o_below.pair_energy_lo + 1.0e-3;
    auto o_above = o_base;
    o_above.pair_energy_lo = hi_t + 1.0e-7;
    o_above.pair_energy_hi = o_above.pair_energy_lo + 1.0e-3;
    const auto r_below = compute_sparse_dlpno_cpu(obs_d, aux_d, o_below);
    const auto r_above = compute_sparse_dlpno_cpu(obs_d, aux_d, o_above);
    require(r_below.stats.strong_ccsd_pairs == 3 && r_above.stats.strong_ccsd_pairs == 2,
            "pair_energy_lo continuity test did not cross the inter-fragment pair cutoff");
    require(std::abs(r_below.ccsd_corr_energy - r_above.ccsd_corr_energy) < 1.0e-6,
            "CCSD energy jumped across pair_energy_lo boundary");
    require(std::abs(r_below.triples_energy - r_above.triples_energy) < 1.0e-6,
            "TNO (T0) energy jumped across pair_energy_lo boundary");
  }

  // 6. Verified pair_lo crossing with strong nonzero off-diagonal occupied Fock coupling
  //    (LMP2 continuity on localized H2O where O-H bonds and lone pairs couple strongly).
  {
    auto o_mp2 =
        make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, SmoothTriplesModel::None);
    o_mp2.include_ccsd = false;
    o_mp2.enable_pao_domain = false;
    o_mp2.enable_local_fitting = false;
    o_mp2.lmp2_tolerance = 1.0e-12;
    auto o_all = o_mp2;
    o_all.enable_pair_screening = false;
    const std::size_t n_all = compute_sparse_dlpno_cpu(obs, aux, o_all).stats.active_unique_pairs;

    double lo_s = 0.0, hi_s = 5.0;
    for (int step = 0; step < 36; ++step) {
      const double mid = 0.5 * (lo_s + hi_s);
      auto o_try = o_mp2;
      o_try.pair_lo = mid;
      o_try.pair_hi = mid + 0.25;
      const auto r_try = compute_sparse_dlpno_cpu(obs, aux, o_try);
      if (r_try.stats.active_unique_pairs == n_all) {
        lo_s = mid;
      } else {
        hi_s = mid;
      }
    }
    auto o_below = o_mp2;
    o_below.pair_lo = std::max(0.0, lo_s - 1.0e-5);
    o_below.pair_hi = o_below.pair_lo + 0.25;
    auto o_above = o_mp2;
    o_above.pair_lo = hi_s + 1.0e-5;
    o_above.pair_hi = o_above.pair_lo + 0.25;
    const auto r_below = compute_sparse_dlpno_cpu(obs, aux, o_below);
    const auto r_above = compute_sparse_dlpno_cpu(obs, aux, o_above);
    require(r_below.stats.active_unique_pairs == n_all && r_above.stats.active_unique_pairs < n_all,
            "pair_lo continuity test did not cross a pair screening boundary");
    require(std::abs(r_below.mp2_corr_energy - r_above.mp2_corr_energy) < 1.0e-6,
            "LMP2 energy jumped across pair_lo boundary");
  }

  // 7. Reordered df_aux_system atoms must be rejected with std::invalid_argument.
  {
    auto aux_reordered = aux;
    std::swap(aux_reordered.atoms[0], aux_reordered.atoms[1]);
    auto o_chk =
        make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, SmoothTriplesModel::None);
    bool threw_ord = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux_reordered, o_chk);
    } catch (const std::invalid_argument&) {
      threw_ord = true;
    }
    require(threw_ord, "reordered df_aux_system atoms must throw std::invalid_argument");
  }

  // 8. Stage-specific host-budget boundary checks: bisect to confirm LocalT1 specifically rejects
  //    at the LocalT1 workspace preflight (after DF-RHF, PAO, LMP2, and CCSD pass), and verify a
  //    nearby passing budget reproduces unlimited energy.
  {
    auto o_t1 = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                          SmoothTriplesModel::LocalT1);
    o_t1.ccsd_amplitude_tolerance = 1.0e-11;
    o_t1.ccsd_energy_tolerance = 1.0e-12;
    o_t1.t1_tolerance = 1.0e-11;
    const auto r_unlim = compute_sparse_dlpno_cpu(obs, aux, o_t1);
    // Find minimal budget that passes LocalT0 (DF-RHF + PAO + LMP2 + CCSD + TNO), then probe
    // between that budget and 64 MB for the LocalT1-specific rejection.
    std::size_t lo_b = 1024;
    std::size_t hi_b = 64ULL * 1024ULL * 1024ULL;
    for (int step = 0; step < 24; ++step) {
      const std::size_t mid = lo_b + (hi_b - lo_b) / 2;
      auto o_try = o_t1;
      o_try.host_memory_budget_bytes = mid;
      try {
        (void)compute_sparse_dlpno_cpu(obs, aux, o_try);
        hi_b = mid;
      } catch (const std::runtime_error&) {
        lo_b = mid;
      }
    }
    auto o_fail_t1 = o_t1;
    o_fail_t1.host_memory_budget_bytes = lo_b;
    bool threw_t1_stage = false;
    try {
      (void)compute_sparse_dlpno_cpu(obs, aux, o_fail_t1);
    } catch (const std::runtime_error& e) {
      threw_t1_stage =
          std::string(e.what()).find("iterative (T1) compressed T3 blocks") != std::string::npos;
    }
    require(threw_t1_stage, "Expected host budget rejection specifically at LocalT1 stage");

    auto o_pass_t1 = o_t1;
    o_pass_t1.host_memory_budget_bytes = hi_b;
    const auto r_pass = compute_sparse_dlpno_cpu(obs, aux, o_pass_t1);
    require(std::abs(r_pass.triples_energy - r_unlim.triples_energy) < 1.0e-9,
            "LocalT1 at minimal passing host budget must match unlimited budget");
  }

  // 9. Triples local-fit continuity across non-unit weights (no discontinuous 75% support jump):
  //    stretching a single H2O O-H bond continuously moves H-atom fitting weights across 0 -> 1
  //    while O-atom auxiliaries remain active (~60%-100% of naux, crossing 75% support!).
  {
    auto eval_t0 = [&](double r_oh_bohr) {
      const std::vector<Atom> geom = {
          Atom{8, {0.0, 0.0, 0.0}},
          Atom{1, {0.0, 1.43, 1.11}},
          Atom{1, {0.0, -r_oh_bohr, 1.11}},
      };
      const auto [o_sys, a_sys] = build_system_pair(geom);
      auto opts = make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6,
                                            SmoothTriplesModel::LocalT0);
      opts.enable_local_fitting = true;
      opts.fit_lo = 0.05;
      opts.fit_hi = 0.85;
      opts.fit_gamma = 0.1;
      opts.enable_tno_filter = false;
      opts.enable_triple_screening = false;
      opts.enable_pair_screening = false;
      opts.enable_pao_domain = false;
      return compute_sparse_dlpno_cpu(o_sys, a_sys, opts).triples_energy;
    };
    const double e_m = eval_t0(1.80 - 1.0e-3);
    const double e_0 = eval_t0(1.80);
    const double e_p = eval_t0(1.80 + 1.0e-3);
    const double second_diff = std::abs(e_p - 2.0 * e_0 + e_m);
    require(std::isfinite(second_diff) && second_diff < 1.0e-6,
            "Sparse triples local-fit energy showed discontinuity across partial support");
  }

  // 10. Empty triple local-fitting domain (w_fit == 0 for every auxiliary on every active triple)
  //     must remain on the local-fitting path and return zero triples energy rather than falling
  //     back to global DF numerators.
  {
    auto o_empty = make_full_canonical_options(true, SmoothTriplesModel::LocalT0);
    o_empty.enable_local_fitting = true;
    o_empty.fit_lo = 1.0e4;
    o_empty.fit_hi = 2.0e4;
    o_empty.enable_tno_filter = false;
    o_empty.enable_triple_screening = false;
    o_empty.enable_pair_screening = false;
    o_empty.enable_pao_domain = false;
    const auto r_empty = compute_sparse_dlpno_cpu(obs, aux, o_empty);
    require(r_empty.stats.max_fit_dim == 0 && std::isfinite(r_empty.triples_energy) &&
                std::abs(r_empty.triples_energy) < 1.0e-14,
            "Empty triple local-fitting domain must return zero triples energy (got " +
                std::to_string(r_empty.triples_energy) +
                ", max_fit_dim=" + std::to_string(r_empty.stats.max_fit_dim) +
                ", active_triples=" + std::to_string(r_empty.stats.active_unique_triples) + ")");
  }
}

/** Verify #3605 §6.2: conservative candidate generation, local 3-center provider block/LMP2/
 *  pair-energy/weak-recovery parity against matched dense evaluation, standalone MP2 == CC-off
 *  baseline with zero CC weights preserving nonzero MP2, and zero-weight pruning value + 1st
 *  derivative invariance. */
void test_local_candidates_3c_provider_and_zero_weight_invariance() {
  std::cout << "[Test 7] #3605 §6.2: Conservative candidates, local 3c blocks, MP2 baseline & "
               "zero-weight pruning...\n";

  // (7a) Fixed-domain H2O with active local fitting: compare sparse integral blocks K_p, LMP2
  //      amplitudes T0_p, per-pair MP2 energies, weak/discarded recovery, and total MP2 against a
  //      matched dense reference (compute_smooth_spatial_dlpno_cpu) & standalone vs CC-off.
  {
    const auto [obs, aux] = build_system_pair(h2o_atoms());

    // Matched dense evaluation with local fitting ON, PAO domain OFF, full-parent MP2.
    SmoothSpatialDlpnoOptions dense_mp2_opts{};
    dense_mp2_opts.enable_pao_domain = false;
    dense_mp2_opts.enable_local_fitting = true;
    dense_mp2_opts.fit_lo = 0.05;
    dense_mp2_opts.fit_hi = 0.85;
    dense_mp2_opts.fit_gamma = 0.25;
    dense_mp2_opts.enable_pair_screening = false;
    dense_mp2_opts.mp2_mode = SmoothMp2Mode::FullParent;
    dense_mp2_opts.include_ccsd = false;
    dense_mp2_opts.ccsd_options.localize_occupied = true;
    dense_mp2_opts.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    dense_mp2_opts.ccsd_options.compute_forces = true;
    const auto dense_ref = compute_smooth_spatial_dlpno_cpu(obs, aux, dense_mp2_opts);

    // Standalone sparse local MP2 (include_ccsd=false): skips b_can and all global post-HF 3c!
    SparseDlpnoOptions sp_mp2_opts{};
    sp_mp2_opts.mode = SmoothPnoMode::SmoothQuintic;
    sp_mp2_opts.pno_lo = 1.0e-5;
    sp_mp2_opts.pno_hi = 1.0e-4;
    sp_mp2_opts.localize_occupied = true;
    sp_mp2_opts.enable_pao_domain = false;
    sp_mp2_opts.enable_local_fitting = true;
    sp_mp2_opts.fit_lo = 0.05;
    sp_mp2_opts.fit_hi = 0.85;
    sp_mp2_opts.fit_gamma = 0.25;
    sp_mp2_opts.enable_pair_screening = false;
    sp_mp2_opts.enable_pair_energy_screening = true;
    sp_mp2_opts.pair_energy_lo = 1.0e-3;
    sp_mp2_opts.pair_energy_hi = 3.0e-3;
    sp_mp2_opts.include_ccsd = false;
    sp_mp2_opts.export_pair_diagnostics = true;
    sp_mp2_opts.lmp2_tolerance = 1.0e-12;
    const auto sp_mp2 = compute_sparse_dlpno_cpu(obs, aux, sp_mp2_opts);

    require(
        sp_mp2.stats.global_setup_bytes == 0,
        "Standalone local MP2 with full-rank metric must allocate 0 global post-HF setup bytes");
    require(sp_mp2.stats.local_3c_blocks_built > 0 && sp_mp2.stats.local_3c_storage_bytes > 0,
            "Standalone local MP2 must record non-zero local 3-center block storage");

    const double d_mp2_dense = std::abs(sp_mp2.mp2_corr_energy - dense_ref.mp2_corr_energy);
    require(d_mp2_dense < 1.0e-11,
            "Sparse local-fit MP2 baseline differed from matched dense MP2 by " +
                std::to_string(d_mp2_dense));

    // Verify per-orbital MP2 energy sum and exact weak/discarded PNO recovery accounting.
    std::vector<double> sp_orb_mp2(sp_mp2.stats.n_act_occ, 0.0);
    double sum_pair_pao = 0.0;
    double sum_pair_pno = 0.0;
    std::size_t n_weak_pairs = 0;
    for (const auto& pd : sp_mp2.pair_diagnostics) {
      sum_pair_pao += pd.mp2_pair_energy_pao;
      sum_pair_pno += pd.mp2_pair_energy_pno;
      sp_orb_mp2[pd.i] += 0.5 * pd.mp2_pair_energy_pao;
      sp_orb_mp2[pd.j] += 0.5 * pd.mp2_pair_energy_pao;
      if (pd.is_weak_mp2_only) ++n_weak_pairs;
      require(!pd.k_pao.empty() && !pd.t0_pao.empty(),
              "Exported pair diagnostic missing K_pao or T0_pao block");
    }
    require(n_weak_pairs > 0, "Expected at least one weak MP2-only pair under pair_energy_lo=1e-3");
    require(std::abs(sum_pair_pao - sp_mp2.mp2_corr_energy) < 1.0e-12,
            "Pair MP2 energies failed to sum to total MP2 correlation energy");
    require(std::abs((sum_pair_pao - sum_pair_pno) - sp_mp2.mp2_pno_recovery_energy) < 1.0e-12,
            "MP2 weak/discarded recovery energy mismatch");
    double max_orb_diff = 0.0;
    for (std::size_t i = 0; i < sp_mp2.stats.n_act_occ; ++i) {
      max_orb_diff =
          std::max(max_orb_diff, std::abs(sp_orb_mp2[i] - dense_ref.orbital_mp2_energies[i]));
    }
    require(max_orb_diff < 1.0e-10,
            "Sparse vs dense per-orbital MP2 energy mismatch: " + std::to_string(max_orb_diff));

    // Verify sparse-path K_pao and T0_pao consistency between standalone local-fit MP2 and the
    // CC-enabled zero-CC-weight path (independent dense energy/orbital/force parity is verified
    // above against compute_smooth_spatial_dlpno_cpu).
    SparseDlpnoOptions sp_zero_cc = sp_mp2_opts;
    sp_zero_cc.include_ccsd = true;
    sp_zero_cc.pno_lo = 1.0e2;  // above every PNO occupation => w_pno == 0 everywhere
    sp_zero_cc.pno_hi = 2.0e2;
    sp_zero_cc.pair_energy_lo = 1.0e2;
    sp_zero_cc.pair_energy_hi = 2.0e2;
    sp_zero_cc.ccsd_amplitude_tolerance = 1.0e-11;
    sp_zero_cc.ccsd_energy_tolerance = 1.0e-12;
    const auto sp_zcc = compute_sparse_dlpno_cpu(obs, aux, sp_zero_cc);

    require(std::abs(sp_zcc.mp2_corr_energy - sp_mp2.mp2_corr_energy) < 1.0e-12,
            "CC-enabled zero-weight run changed MP2 baseline");
    require(std::abs(sp_zcc.ccsd_corr_energy - sp_mp2.mp2_corr_energy) < 1.0e-11,
            "Zero CC weight failed to preserve nonzero MP2 correlation energy");
    require(std::abs(sp_zcc.local_cc_increment_energy) < 1.0e-11,
            "Zero CC weight produced nonzero CC increment");

    double max_k_diff = 0.0;
    double max_t0_diff = 0.0;
    require(sp_zcc.pair_diagnostics.size() == sp_mp2.pair_diagnostics.size(),
            "Pair count mismatch between standalone MP2 and zero-CC run");
    for (std::size_t p = 0; p < sp_mp2.pair_diagnostics.size(); ++p) {
      const auto& a = sp_mp2.pair_diagnostics[p];
      const auto& b = sp_zcc.pair_diagnostics[p];
      require(a.i == b.i && a.j == b.j && a.k_pao.size() == b.k_pao.size() &&
                  a.t0_pao.size() == b.t0_pao.size(),
              "Pair block shape mismatch");
      for (std::size_t idx = 0; idx < a.k_pao.size(); ++idx) {
        max_k_diff = std::max(max_k_diff, std::abs(a.k_pao[idx] - b.k_pao[idx]));
        max_t0_diff = std::max(max_t0_diff, std::abs(a.t0_pao[idx] - b.t0_pao[idx]));
      }
    }
    require(max_k_diff < 1.0e-13 && max_t0_diff < 1.0e-12,
            "Local 3c provider K_pao/T0_pao differed between standalone and CC paths");

    // (7b) Verify zero-weight pruning preserves BOTH energy AND directional first derivative
    //      against matched dense analytic force (drop_zero_weight_sparse=false vs true AND sparse).
    auto shift_z = [](std::vector<Atom> a, std::size_t atom_idx, double dz) {
      a[atom_idx].position[2] += dz;
      return build_system_pair(a);
    };
    SmoothSpatialDlpnoOptions dense_no_drop = dense_mp2_opts;
    dense_no_drop.drop_zero_weight_sparse = false;
    const auto dense_full_w = compute_smooth_spatial_dlpno_cpu(obs, aux, dense_no_drop);
    require(std::abs(dense_full_w.total_energy - dense_ref.total_energy) < 1.0e-13,
            "drop_zero_weight_sparse changed dense energy");
    double max_df_prune = 0.0;
    for (std::size_t c = 0; c < dense_ref.total_forces.size(); ++c) {
      max_df_prune = std::max(max_df_prune,
                              std::abs(dense_full_w.total_forces[c] - dense_ref.total_forces[c]));
    }
    require(max_df_prune < 1.0e-12, "drop_zero_weight_sparse changed dense analytic force by " +
                                        std::to_string(max_df_prune));

    // Directional Richardson FD on sparse standalone local MP2 energy (which prunes exact-zero
    // auxiliaries in LocalThreeCenterProvider) vs dense analytic MP2+HF force on O_z (coord 2).
    const double h1 = 1.0e-3;
    const double h2 = 5.0e-4;
    auto eval_sp_e = [&](double dz) {
      const auto [o, a] = shift_z(h2o_atoms(), 0, dz);
      SparseDlpnoOptions o_e = sp_mp2_opts;
      o_e.export_pair_diagnostics = false;
      return compute_sparse_dlpno_cpu(o, a, o_e);
    };
    const auto ep1 = eval_sp_e(+h1), em1 = eval_sp_e(-h1);
    const auto ep2 = eval_sp_e(+h2), em2 = eval_sp_e(-h2);
    const double f_mp2_rich = (4.0 * (-(ep2.mp2_corr_energy - em2.mp2_corr_energy) / (2.0 * h2)) -
                               (-(ep1.mp2_corr_energy - em1.mp2_corr_energy) / (2.0 * h1))) /
                              3.0;
    const double f_tot_rich = (4.0 * (-(ep2.total_energy - em2.total_energy) / (2.0 * h2)) -
                               (-(ep1.total_energy - em1.total_energy) / (2.0 * h1))) /
                              3.0;
    const double err_f_mp2 = std::abs(f_mp2_rich - dense_ref.mp2_forces[2]);
    const double err_f_tot = std::abs(f_tot_rich - dense_ref.total_forces[2]);
    require(err_f_mp2 < 1.0e-8 && err_f_tot < 1.0e-8,
            "Sparse zero-weight-pruned directional derivative disagreed with dense analytic force "
            "(err_mp2=" +
                std::to_string(err_f_mp2) + ", err_tot=" + std::to_string(err_f_tot) + ")");

    std::cout << std::scientific << std::setprecision(3)
              << "  H2O local-fit MP2 parity: |dE|=" << d_mp2_dense << " max|dOrb|=" << max_orb_diff
              << " max|dK|=" << max_k_diff << " max|dT0|=" << max_t0_diff
              << " zero-wt |dF_mp2|=" << err_f_mp2 << " |dF_tot|=" << err_f_tot
              << " local_3c_blocks=" << sp_mp2.stats.local_3c_blocks_built << " ("
              << sp_mp2.stats.local_3c_storage_bytes
              << " B, global_setup=" << sp_mp2.stats.global_setup_bytes << " B)\n";
  }

  // (7c) Conservative candidate generator on C6 alkane: strictly fewer visited pairs than
  //      O*(O+1)/2 while matching the exact retained (i, j) pair set of an exhaustive dense
  //      scoring reference with the same pair_lo and pair_hi (zero false negatives)!
  {
    const auto [obs_c6, aux_c6] = build_system_pair(linear_alkane_atoms(6));
    auto opts_c6 =
        make_local_sparse_options(SmoothPnoMode::SmoothQuintic, 1.0e-6, SmoothTriplesModel::None);
    opts_c6.include_ccsd = false;
    opts_c6.pair_lo = 1.0e-3;
    opts_c6.pair_hi = 1.0e-2;
    opts_c6.export_pair_diagnostics = true;
    const auto r_c6 = compute_sparse_dlpno_cpu(obs_c6, aux_c6, opts_c6);
    require(r_c6.stats.visited_candidate_pairs < r_c6.stats.total_unique_pairs,
            "Conservative candidate generator did not prune distant C6 pairs");
    require(r_c6.stats.active_unique_pairs <= r_c6.stats.visited_candidate_pairs,
            "Active pair count exceeded visited candidates");
    require(r_c6.stats.global_setup_bytes == 0,
            "C6 standalone local MP2 should have zero global post-HF setup bytes");

    // Exhaustive reference scoring all O*(O+1)/2 pairs with identical pair_lo/pair_hi.
    // Spatial pair_weight depends solely on localized occupied Mulliken populations d_atom
    // and pair_lo/pair_hi (independent of PAO/local-fit domains), so keep PAO/local-fit off
    // in the dense reference to avoid 325 dense O(naux^3 + V^3) decompositions under coverage CI.
    SmoothSpatialDlpnoOptions ref_c6_opts{};
    ref_c6_opts.enable_pao_domain = false;
    ref_c6_opts.enable_local_fitting = false;
    ref_c6_opts.enable_pair_screening = true;
    ref_c6_opts.pair_lo = opts_c6.pair_lo;
    ref_c6_opts.pair_hi = opts_c6.pair_hi;
    ref_c6_opts.mp2_mode = SmoothMp2Mode::FullParent;
    ref_c6_opts.include_ccsd = false;
    ref_c6_opts.ccsd_options.localize_occupied = true;
    ref_c6_opts.ccsd_options.compute_forces = false;
    const auto ref_c6 = compute_smooth_spatial_dlpno_cpu(obs_c6, aux_c6, ref_c6_opts);

    std::vector<std::pair<std::size_t, std::size_t>> sparse_pairs, dense_pairs;
    for (const auto& pd : r_c6.pair_diagnostics) sparse_pairs.emplace_back(pd.i, pd.j);
    for (const auto& pd : ref_c6.pair_diagnostics) {
      if (pd.i <= pd.j && pd.pair_weight > 0.0) dense_pairs.emplace_back(pd.i, pd.j);
    }
    std::sort(sparse_pairs.begin(), sparse_pairs.end());
    std::sort(dense_pairs.begin(), dense_pairs.end());
    require(sparse_pairs == dense_pairs,
            "C6 conservative candidate generator retained pair set differed from exhaustive "
            "dense pair-screening reference (sparse=" +
                std::to_string(sparse_pairs.size()) +
                ", dense=" + std::to_string(dense_pairs.size()) + ")");
    std::cout << "  C6 candidate pruning: visited=" << r_c6.stats.visited_candidate_pairs << "/"
              << r_c6.stats.total_unique_pairs << " active=" << r_c6.stats.active_unique_pairs
              << " max_occ_nbrs=" << r_c6.stats.max_occ_neighbors << " mean_pao=" << std::fixed
              << std::setprecision(2) << r_c6.stats.mean_pao_dim
              << " mean_fit=" << r_c6.stats.mean_fit_dim
              << " local_3c_blocks=" << r_c6.stats.local_3c_blocks_built << " ("
              << (static_cast<double>(r_c6.stats.local_3c_storage_bytes) / 1024.0)
              << " KiB, global_setup=" << r_c6.stats.global_setup_bytes << " B)\n";
  }
}

// ------------------------------------------------------------------------------------------------
// Test 8 (#3605 §6.3): Compiler-owned localized CCSD iterations with nonzero singles —
//   1. Asymmetric stretched H2O with finite SmoothQuintic PNO window & nonzero T1:
//      compare converged correlation energy, MP2 anchor, residuals, and adjoint state against
//      matched dense Smooth PNO DF-CCSD (compute_smooth_pno_ccsd_cpu).
//   2. Finite-domain (PAO + local fit + pair screening + filtered singles) asymmetric H2O:
//      verify nonzero singles, localized dressing telemetry (active aux/occ_loc/overlap extents,
//      transferred elements, local contraction work, iterations, sec/iter), adjoint state export,
//      quantified local-fit vs global-fit dressing difference, and preserved MP2 anchor/weak-pair
//      recovery.
// ------------------------------------------------------------------------------------------------
void test_localized_ccsd_nonzero_singles_parity_and_telemetry() {
  std::cout << "[Test 8] Localized compiler-driven CCSD nonzero-singles parity & telemetry...\n";

  // Asymmetric stretched H2O geometry guarantees large nonzero T1 amplitudes!
  std::vector<Atom> asym_h2o = h2o_atoms();
  asym_h2o[1].position[0] += 0.25;
  asym_h2o[1].position[2] += 0.30;
  const auto [obs, aux] = build_system_pair(asym_h2o);

  // (8a) Stretched asymmetric H2O with large nonzero T1 singles in FullCanonical localized mode:
  //      verify exact algebraic parity of the compiler-owned localized dressing (no global bt_vv,
  //      x_r1, or f_vv) against dense compute_smooth_pno_ccsd_cpu under identical definitions!
  {
    SparseDlpnoOptions sp_opts{};
    sp_opts.mode = SmoothPnoMode::FullCanonical;
    sp_opts.localize_occupied = true;
    sp_opts.enable_pao_domain = false;
    sp_opts.enable_local_fitting = false;
    sp_opts.enable_pair_screening = false;
    sp_opts.enable_pair_energy_screening = false;
    sp_opts.include_ccsd = true;
    sp_opts.filter_singles = false;
    sp_opts.triples_model = SmoothTriplesModel::None;
    sp_opts.lmp2_tolerance = 1.0e-12;
    sp_opts.ccsd_amplitude_tolerance = 1.0e-10;
    sp_opts.ccsd_energy_tolerance = 1.0e-11;
    sp_opts.export_ccsd_adjoint_state = true;
    const auto sp = compute_sparse_dlpno_cpu(obs, aux, sp_opts);

    SmoothPnoCcsdOptions dense_opts{};
    dense_opts.mode = SmoothPnoMode::FullCanonical;
    dense_opts.localize_occupied = true;
    dense_opts.filter_singles = false;
    dense_opts.compute_forces = false;
    dense_opts.ccsd_amplitude_tolerance = 1.0e-10;
    dense_opts.ccsd_energy_tolerance = 1.0e-11;
    const auto dense = compute_smooth_pno_ccsd_cpu(obs, aux, dense_opts);

    double max_t1 = 0.0;
    for (double v : sp.ccsd_adjoint_state.t1) max_t1 = std::max(max_t1, std::abs(v));
    double max_r1 = 0.0;
    for (double v : sp.ccsd_adjoint_state.r1_final) max_r1 = std::max(max_r1, std::abs(v));
    const double d_mp2 = std::abs(sp.mp2_corr_energy - dense.mp2_corr_energy);
    const double d_ccsd = std::abs(sp.ccsd_corr_energy - dense.corr_energy);

    std::cout << std::scientific << std::setprecision(3)
              << "  Stretched H2O matched-dense nonzero-T1 CCSD: max|T1|=" << max_t1
              << " max|R1|=" << max_r1 << " |dE_MP2|=" << d_mp2 << " |dE_CCSD|=" << d_ccsd
              << " iters=" << sp.ccsd_iterations << " sec/iter=" << sp.stats.ccsd_sec_per_iter
              << " local_flops=" << sp.stats.ccsd_local_contraction_flops
              << " xfer_elems=" << sp.stats.ccsd_transferred_elements << "\n";

    require(max_t1 > 1.0e-3,
            "Expected large nonzero T1 singles on stretched H2O, got " + std::to_string(max_t1));
    require(max_r1 < 1.0e-8,
            "Converged unfiltered R1 residual too large: " + std::to_string(max_r1));
    require(d_mp2 < 1.0e-11, "Matched-dense MP2 mismatch: " + std::to_string(d_mp2));
    require(d_ccsd < 1.0e-10,
            "Matched-dense nonzero-singles CCSD mismatch: " + std::to_string(d_ccsd));
    require(sp.stats.ccsd_used_localized_dressing, "Expected localized CCSD dressing flag");
    require(sp.stats.ccsd_local_contraction_flops > 0 && sp.stats.ccsd_transferred_elements > 0 &&
                sp.stats.ccsd_sec_per_iter > 0.0,
            "Missing localized CCSD telemetry counters");
    require(sp.ccsd_adjoint_state.f_oo_final.size() ==
                sp.ccsd_adjoint_state.n_occ * sp.ccsd_adjoint_state.n_occ,
            "Adjoint state missing converged F_oo");
    require(sp.ccsd_adjoint_state.f_vv_pairs.size() == sp.stats.active_unique_pairs &&
                sp.ccsd_adjoint_state.t2_pno.size() == sp.stats.active_unique_pairs &&
                sp.ccsd_adjoint_state.r2_pno_final.size() == sp.stats.active_unique_pairs &&
                sp.ccsd_adjoint_state.q_pno.size() == sp.stats.active_unique_pairs &&
                sp.ccsd_adjoint_state.overlapping_pairs.size() == sp.stats.active_unique_pairs,
            "Adjoint state pair maps misaligned with active pair count");
  }

  // (8b) Finite SmoothQuintic PNO window with nonzero singles: verify exact zero-weight PNO
  //      pruning invariance (zero_weight_threshold=0 vs keeping all zero-weight PNOs) and
  //      quantify the sparse cross-pair coupling attenuation vs dense unattenuated SmoothQuintic.
  {
    SparseDlpnoOptions sq_opts{};
    sq_opts.mode = SmoothPnoMode::SmoothQuintic;
    sq_opts.pno_lo = 1.0e-5;
    sq_opts.pno_hi = 1.0e-4;
    sq_opts.kappa = 1.0;
    sq_opts.localize_occupied = true;
    sq_opts.enable_pao_domain = false;
    sq_opts.enable_local_fitting = false;
    sq_opts.enable_pair_screening = false;
    sq_opts.enable_pair_energy_screening = false;
    sq_opts.include_ccsd = true;
    sq_opts.filter_singles = false;
    sq_opts.triples_model = SmoothTriplesModel::None;
    sq_opts.lmp2_tolerance = 1.0e-12;
    sq_opts.ccsd_amplitude_tolerance = 1.0e-12;
    sq_opts.ccsd_energy_tolerance = 1.0e-13;
    sq_opts.export_ccsd_adjoint_state = true;
    const auto sp_pruned = compute_sparse_dlpno_cpu(obs, aux, sq_opts);

    SparseDlpnoOptions sq_keep_zero = sq_opts;
    sq_keep_zero.zero_weight_threshold = -1.0;
    const auto sp_kept = compute_sparse_dlpno_cpu(obs, aux, sq_keep_zero);

    SmoothPnoCcsdOptions dense_sq{};
    dense_sq.mode = SmoothPnoMode::SmoothQuintic;
    dense_sq.n_lo = sq_opts.pno_lo;
    dense_sq.n_hi = sq_opts.pno_hi;
    dense_sq.kappa = sq_opts.kappa;
    dense_sq.localize_occupied = true;
    dense_sq.filter_singles = false;
    dense_sq.compute_forces = false;
    dense_sq.ccsd_amplitude_tolerance = 1.0e-10;
    dense_sq.ccsd_energy_tolerance = 1.0e-11;
    const auto dense = compute_smooth_pno_ccsd_cpu(obs, aux, dense_sq);

    const double d_zero_prune = std::abs(sp_pruned.ccsd_corr_energy - sp_kept.ccsd_corr_energy);
    const double d_coup_atten = std::abs(sp_pruned.ccsd_corr_energy - dense.corr_energy);
    std::cout << std::scientific << std::setprecision(3)
              << "  SmoothQuintic nonzero-T1 pruning & coupling delta: |dE_zero_prune|="
              << d_zero_prune << " |E_sparse-E_dense_unattenuated|=" << d_coup_atten
              << " mean_pno=" << sp_pruned.stats.mean_pno_rank
              << " (kept_all=" << sp_kept.stats.mean_pno_rank << ")\n";
    require(d_zero_prune < 1.0e-10,
            "Removing strictly zero-weight PNOs changed sparse SmoothQuintic CCSD energy: " +
                std::to_string(d_zero_prune));
  }

  // (8b) Finite-domain local PAO + local fit + pair screening + filtered singles on stretched H2O:
  //      verify nonzero singles, local extents, adjoint state, and quantify local-fit dressing!
  {
    SparseDlpnoOptions loc_opts{};
    loc_opts.mode = SmoothPnoMode::SmoothQuintic;
    loc_opts.pno_lo = 1.0e-5;
    loc_opts.pno_hi = 1.0e-4;
    loc_opts.enable_pao_domain = true;
    loc_opts.pao_lo = 1.0e-4;
    loc_opts.pao_hi = 1.0e-2;
    loc_opts.enable_local_fitting = true;
    loc_opts.fit_lo = 1.0e-4;
    loc_opts.fit_hi = 1.0e-2;
    loc_opts.enable_pair_screening = true;
    loc_opts.pair_lo = 1.0e-6;
    loc_opts.pair_hi = 1.0e-3;
    loc_opts.enable_pair_energy_screening = true;
    loc_opts.pair_energy_lo = 1.0e-4;
    loc_opts.pair_energy_hi = 5.0e-4;
    loc_opts.include_ccsd = true;
    loc_opts.filter_singles = true;
    loc_opts.triples_model = SmoothTriplesModel::None;
    loc_opts.ccsd_amplitude_tolerance = 1.0e-10;
    loc_opts.ccsd_energy_tolerance = 1.0e-11;
    loc_opts.export_ccsd_adjoint_state = true;
    const auto r_loc = compute_sparse_dlpno_cpu(obs, aux, loc_opts);

    SparseDlpnoOptions glob_fit_opts = loc_opts;
    glob_fit_opts.enable_local_fitting = false;
    glob_fit_opts.export_ccsd_adjoint_state = false;
    const auto r_gfit = compute_sparse_dlpno_cpu(obs, aux, glob_fit_opts);

    SparseDlpnoOptions mp2_only_opts = loc_opts;
    mp2_only_opts.include_ccsd = false;
    mp2_only_opts.export_ccsd_adjoint_state = false;
    const auto r_mp2 = compute_sparse_dlpno_cpu(obs, aux, mp2_only_opts);

    double max_t1_loc = 0.0;
    for (double v : r_loc.ccsd_adjoint_state.t1) max_t1_loc = std::max(max_t1_loc, std::abs(v));
    require(max_t1_loc > 1.0e-3, "Expected nonzero filtered T1 in finite-domain CCSD, got " +
                                     std::to_string(max_t1_loc));
    require(std::abs(r_loc.mp2_corr_energy - r_mp2.mp2_corr_energy) < 1.0e-12,
            "Localized CCSD altered standalone local-fit MP2 anchor");
    require(r_loc.stats.ccsd_used_localized_dressing && r_loc.stats.ccsd_max_active_aux > 0 &&
                r_loc.stats.ccsd_max_active_occ_loc > 0 &&
                r_loc.stats.ccsd_max_pno_overlap_neighbors > 0 &&
                r_loc.stats.ccsd_transferred_elements > 0 &&
                r_loc.stats.ccsd_local_contraction_flops > 0,
            "Incomplete localized finite-domain CCSD telemetry");
    const double d_loc_fit = std::abs(r_loc.ccsd_corr_energy - r_gfit.ccsd_corr_energy);
    require(
        std::isfinite(d_loc_fit) && d_loc_fit < 5.0e-3,
        "Unexpectedly large local-fit vs global-fit CCSD difference: " + std::to_string(d_loc_fit));

    std::cout << std::scientific << std::setprecision(3)
              << "  Finite-domain local-fit CCSD: max|T1|=" << max_t1_loc
              << " E_CCSD=" << r_loc.ccsd_corr_energy << " |E_locfit - E_globfit|=" << d_loc_fit
              << " max_aux=" << r_loc.stats.ccsd_max_active_aux << "/" << r_loc.stats.n_aux
              << " max_occ_loc=" << r_loc.stats.ccsd_max_active_occ_loc
              << " max_ov_nbrs=" << r_loc.stats.ccsd_max_pno_overlap_neighbors
              << " iters=" << r_loc.ccsd_iterations << " sec/iter=" << r_loc.stats.ccsd_sec_per_iter
              << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string slice = "all";
  if (const char* env_slice = std::getenv("GENERATIVEQC_SPARSE_SLICE");
      env_slice != nullptr && env_slice[0] != '\0') {
    slice = env_slice;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--slice=", 0) == 0) {
      slice = arg.substr(8);
    } else {
      std::cerr << "ERROR: unknown argument: " << arg << "\n";
      return 2;
    }
  }
  const bool run_all = (slice == "all");
  const bool run_core = run_all || (slice == "core");
  const bool run_local = run_all || (slice == "local");
  const bool run_scaling = run_all || (slice == "scaling");
  if (!run_core && !run_local && !run_scaling) {
    std::cerr << "ERROR: unknown --slice value '" << slice
              << "' (expected all, core, local, or scaling)\n";
    return 2;
  }
  try {
    if (run_core) {
      test_canonical_parity();
      test_smooth_and_hard_convergence();
      test_fragment_additivity();
      test_host_memory_budget_fail_closed();
      test_review_guard_and_invariance_regressions();
#if GENERATIVEQC_HAS_CUDA
      if (generativeqc::local_cc::has_visible_cuda_device_sparse()) {
        test_cuda_bucketed_parity_and_budget();
      } else {
        std::cout << "[Test 6] Skipped CUDA bucketed parity (no visible CUDA device).\n";
      }
#endif
    }
    if (run_local) {
      test_local_candidates_3c_provider_and_zero_weight_invariance();
      test_localized_ccsd_nonzero_singles_parity_and_telemetry();
    }
    if (run_scaling) {
      test_alkane_chain_scaling_and_memory();
    }
    std::cout << "ALL test_smooth_dlpno_sparse (" << slice << ") TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
