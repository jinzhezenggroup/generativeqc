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
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_local_triples_cpu;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_sparse_dlpno_cpu;
using generativeqc::local_cc::SmoothLocalTriplesOptions;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoMode;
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
            << " pad_overhead=" << std::fixed << std::setprecision(2)
            << r_gpu.stats.gpu_padding_overhead_ratio
            << "x | CCSD time CPU=" << std::setprecision(3) << r_cpu.timing.ccsd_sec
            << "s GPU=" << r_gpu.timing.ccsd_sec << "s\n";

  require(r_gpu.stats.used_cuda, "CUDA execution flag not set");
  require(r_gpu.stats.gpu_bucket_count > 0, "Expected non-zero GPU bucket count");
  require(r_gpu.stats.gpu_triples_batches > 0, "Expected molecular CUDA triples batch dispatch");
  require(d_cc < 1.0e-11, "CPU vs CUDA CCSD parity exceeded 1e-11 Eh");
  require(d_t0 < 1.0e-11, "CPU vs CUDA (T0) parity exceeded 1e-11 Eh");

  // Test device_memory_budget_bytes chunking parity (8 MB forces multi-chunk GPU execution).
  auto opts_chunk = opts_gpu;
  opts_chunk.device_memory_budget_bytes = 8ULL * 1024ULL * 1024ULL;
  const auto r_chunk = compute_sparse_dlpno_cpu(obs, aux, opts_chunk);
  require(std::abs(r_chunk.ccsd_corr_energy - r_cpu.ccsd_corr_energy) < 1.0e-11,
          "Chunked GPU device budget parity failed");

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

}  // namespace

int main() {
  try {
    test_canonical_parity();
    test_smooth_and_hard_convergence();
    test_fragment_additivity();
    test_host_memory_budget_fail_closed();
    test_review_guard_and_invariance_regressions();
    test_alkane_chain_scaling_and_memory();
#if GENERATIVEQC_HAS_CUDA
    if (generativeqc::local_cc::has_visible_cuda_device_sparse()) {
      test_cuda_bucketed_parity_and_budget();
    } else {
      std::cout << "[Test 6] Skipped CUDA bucketed parity (no visible CUDA device).\n";
    }
#endif
    std::cout << "ALL test_smooth_dlpno_sparse TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
