/**
 * Paired Multi-Size Scaling Qualification Benchmark for Smooth DLPNO (#3605 §6.8).
 *
 * Runs matched all-off vs dual-on comparisons across three comparably capped
 * molecular fragment sizes for:
 *   1. Ordinary Sparse DLPNO-CCSD(T0) E-only & E+F on CPU and CUDA (C2H6, C4H10, C6H14).
 *   2. Public Focal P4 Pair-Local CCSD-F12b + local ΔCV E-only & E+F on CPU (H2O, (H2O)2, (H2O)3).
 */

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"

namespace {

using namespace generativeqc;
using namespace generativeqc::local_cc;
using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double>(t1 - t0).count();
}

double process_max_rss_mib() {
  struct rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

void add_shell(core::System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  core::Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) sh.primitives.push_back(core::Primitive{e, c});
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
  if (molecule::validate_and_normalize(sys, detail) != GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error("OBS validate failed: " + detail);
  }
  return sys;
}

core::System build_compact_aux(const std::vector<core::Atom>& atoms) {
  core::System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t idx = 0; idx < atoms.size(); ++idx) {
    const int z = atoms[idx].atomic_number;
    if (z == 6) {
      add_shell(sys, idx, 0, {{22.0, 1.0}});
      add_shell(sys, idx, 0, {{5.5, 1.0}});
      add_shell(sys, idx, 0, {{1.4, 1.0}});
      add_shell(sys, idx, 0, {{0.35, 1.0}});
      add_shell(sys, idx, 1, {{4.8, 1.0}});
      add_shell(sys, idx, 1, {{1.2, 1.0}});
      add_shell(sys, idx, 1, {{0.32, 1.0}});
      add_shell(sys, idx, 2, {{1.8, 1.0}});
    } else if (z == 8) {
      add_shell(sys, idx, 0, {{38.0, 1.0}});
      add_shell(sys, idx, 0, {{9.5, 1.0}});
      add_shell(sys, idx, 0, {{2.4, 1.0}});
      add_shell(sys, idx, 0, {{0.62, 1.0}});
      add_shell(sys, idx, 1, {{7.5, 1.0}});
      add_shell(sys, idx, 1, {{1.9, 1.0}});
      add_shell(sys, idx, 1, {{0.48, 1.0}});
      add_shell(sys, idx, 2, {{3.2, 1.0}});
      add_shell(sys, idx, 2, {{0.85, 1.0}});
    } else if (z == 1) {
      add_shell(sys, idx, 0, {{4.2, 1.0}});
      add_shell(sys, idx, 0, {{1.05, 1.0}});
      add_shell(sys, idx, 0, {{0.26, 1.0}});
      add_shell(sys, idx, 1, {{1.45, 1.0}});
      add_shell(sys, idx, 1, {{0.42, 1.0}});
    }
  }
  std::string detail;
  if (molecule::validate_and_normalize(sys, detail) != GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error("AUX validate failed: " + detail);
  }
  return sys;
}

core::System build_compact_cabs(const std::vector<core::Atom>& atoms) {
  core::System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t idx = 0; idx < atoms.size(); ++idx) {
    if (atoms[idx].atomic_number == 8) {
      add_shell(sys, idx, 0, {{3.2, 1.0}});
      add_shell(sys, idx, 1, {{1.8, 1.0}});
      add_shell(sys, idx, 2, {{1.1, 1.0}});
    } else if (atoms[idx].atomic_number == 1) {
      add_shell(sys, idx, 0, {{1.6, 1.0}});
      add_shell(sys, idx, 1, {{0.9, 1.0}});
    }
  }
  std::string detail;
  if (molecule::validate_and_normalize(sys, detail) != GENERATIVEQC_STATUS_SUCCESS) {
    throw std::runtime_error("CABS validate failed: " + detail);
  }
  return sys;
}

std::vector<core::Atom> linear_alkane_atoms(std::size_t n_c) {
  constexpr double kDx = 2.38;
  constexpr double kDy = 1.65;
  std::vector<core::Atom> atoms;
  for (std::size_t k = 0; k < n_c; ++k) {
    const double x = static_cast<double>(k) * kDx;
    const double y = (k % 2 == 0) ? 0.0 : kDy;
    const double sgn = (k % 2 == 0) ? -1.0 : 1.0;
    atoms.push_back(core::Atom{6, {x, y, 0.0}});
    atoms.push_back(core::Atom{1, {x, y + sgn * 1.18, +1.68}});
    atoms.push_back(core::Atom{1, {x, y + sgn * 1.18, -1.68}});
    if (k == 0) {
      atoms.push_back(core::Atom{1, {x - 1.75, y + 1.10, 0.0}});
    }
    if (k + 1 == n_c) {
      atoms.push_back(core::Atom{1, {x + 1.75, y - sgn * 1.10, 0.0}});
    }
  }
  return atoms;
}

std::vector<core::Atom> water_chain_atoms(std::size_t n_w, double sep = 5.45) {
  std::vector<core::Atom> atoms;
  for (std::size_t m = 0; m < n_w; ++m) {
    const double x0 = static_cast<double>(m) * sep;
    const double y_flip = (m % 2 == 0) ? 1.0 : -1.0;
    atoms.push_back(core::Atom{8, {x0, 0.0, 0.0}});
    atoms.push_back(core::Atom{1, {x0 + 1.81, 0.0, 0.0}});
    atoms.push_back(core::Atom{1, {x0 - 0.45, y_flip * 1.75, 0.0}});
  }
  return atoms;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t k = 0; k < n; ++k) m = std::max(m, std::abs(a[k] - b[k]));
  return m;
}

double scaling_exponent(double t1, double t2, double n1, double n2) {
  if (t1 <= 0.0 || t2 <= 0.0 || n1 <= 0.0 || n2 <= 0.0 || n1 == n2) return 0.0;
  return std::log(t2 / t1) / std::log(n2 / n1);
}

struct TrialStats {
  double median{0.0};
  double mean{0.0};
  double min_v{0.0};
  double max_v{0.0};
  double stddev{0.0};
  double sem{0.0};
  std::size_t n{0};
};

TrialStats summarize_trials(std::vector<double> vals) {
  TrialStats st{};
  if (vals.empty()) return st;
  st.n = vals.size();
  std::sort(vals.begin(), vals.end());
  st.min_v = vals.front();
  st.max_v = vals.back();
  st.median = (vals.size() % 2 == 1) ? vals[vals.size() / 2]
                                     : 0.5 * (vals[vals.size() / 2 - 1] + vals[vals.size() / 2]);
  double sum = 0.0;
  for (double v : vals) sum += v;
  st.mean = sum / static_cast<double>(vals.size());
  if (vals.size() > 1) {
    double sq = 0.0;
    for (double v : vals) {
      const double d = v - st.mean;
      sq += d * d;
    }
    st.stddev = std::sqrt(sq / static_cast<double>(vals.size() - 1));
    st.sem = st.stddev / std::sqrt(static_cast<double>(vals.size()));
  }
  return st;
}

double exponent_sem_upper_bound(const TrialStats& a, const TrialStats& b, double n1, double n2) {
  const double p = scaling_exponent(a.median, b.median, n1, n2);
  if (a.n <= 1 || b.n <= 1 || a.median <= 0.0 || b.median <= 0.0 || n2 <= n1) return p;
  const double rel1 = a.sem / a.median;
  const double rel2 = b.sem / b.median;
  const double sigma_p = std::sqrt(rel1 * rel1 + rel2 * rel2) / std::log(n2 / n1);
  return p + 1.96 * sigma_p;
}

struct OrdinaryRow {
  std::size_t n_c{0};
  std::string backend;
  std::string mode;
  bool with_forces{false};
  SparseDlpnoResult res;
  double wall_sec{0.0};
  double wall_jitter_sec{0.0};
  TrialStats wall_stats;
  TrialStats posthf_stats;
  double rss_mib{0.0};
};

SparseDlpnoOptions make_ordinary_options(std::size_t n_c, bool dual_on, bool with_forces,
                                         bool use_cuda) {
  SparseDlpnoOptions opts{};
  opts.n_frozen_core = n_c;
  opts.localize_occupied = true;
  opts.include_ccsd = true;
  opts.triples_model = SmoothTriplesModel::LocalT0;
  opts.compute_forces = with_forces;
  opts.use_cuda = use_cuda;
  opts.ccsd_amplitude_tolerance = 1.0e-9;
  opts.ccsd_energy_tolerance = 1.0e-10;
  opts.ccsd_lambda_tolerance = 1.0e-9;
  opts.lmp2_tolerance = 1.0e-11;
  if (dual_on) {
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.pno_lo = 3.33e-7;
    opts.pno_hi = 1.0e-6;
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 1.0e-2;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-3;
    opts.fit_hi = 1.0e-2;
    opts.fit_gamma = 1.0;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-5;
    opts.pair_hi = 1.0e-3;
    opts.enable_pair_energy_screening = false;
    opts.enable_tno_filter = true;
    opts.tno_lo = 1.0e-6;
    opts.tno_hi = 1.0e-5;
    opts.enable_triple_screening = true;
    opts.triple_lo = 1.0e-5;
    opts.triple_hi = 1.0e-3;
    opts.filter_singles = true;
  } else {
    opts.mode = SmoothPnoMode::FullCanonical;
    opts.enable_pao_domain = false;
    opts.enable_local_fitting = false;
    opts.enable_pair_screening = false;
    opts.enable_pair_energy_screening = false;
    opts.enable_tno_filter = false;
    opts.enable_triple_screening = false;
    opts.filter_singles = false;
  }
  return opts;
}

std::vector<core::Atom> antiparallel_water_chain_atoms(std::size_t n_w, double sep = 7.5) {
  std::vector<core::Atom> atoms;
  for (std::size_t m = 0; m < n_w; ++m) {
    const double x0 = static_cast<double>(m) * sep;
    const double sgn = (m % 2 == 0) ? 1.0 : -1.0;
    // Alternating transverse dipole (+/-y) eliminates macroscopic electric field while preserving
    // identical nearest-neighbor O...H/H...H contact geometry along the 1D chain.
    atoms.push_back(core::Atom{8, {x0, 0.0, 0.0}});
    atoms.push_back(core::Atom{1, {x0 + 1.43, sgn * 1.11, 0.0}});
    atoms.push_back(core::Atom{1, {x0 - 1.43, sgn * 1.11, 0.0}});
  }
  return atoms;
}

std::vector<core::Atom> stacked_water_chain_atoms(std::size_t n_w, double sep = 7.5) {
  std::vector<core::Atom> atoms;
  for (std::size_t m = 0; m < n_w; ++m) {
    const double x0 = static_cast<double>(m) * sep;
    const double sgn = (m % 2 == 0) ? 1.0 : -1.0;
    // Alternating antiparallel transverse water planes (in yz, separated along x by `sep`):
    // zero net dipole field, non-trivial inter-water dipole-dipole & dispersion correlation,
    // and clean exponential OBS/RI overlap decay along the 1D chain.
    atoms.push_back(core::Atom{8, {x0, 0.0, 0.0}});
    atoms.push_back(core::Atom{1, {x0, sgn * 1.11, +1.43}});
    atoms.push_back(core::Atom{1, {x0, sgn * 1.11, -1.43}});
  }
  return atoms;
}

OrdinaryRow run_ordinary_case(std::size_t n_c, bool dual_on, bool with_forces, bool use_cuda,
                              const std::string& chain_kind = "alkane", double water_sep = 5.45,
                              int n_trials = 1) {
  const auto atoms = (chain_kind == "apwater")
                         ? antiparallel_water_chain_atoms(n_c, water_sep)
                         : ((chain_kind == "water") ? water_chain_atoms(n_c, water_sep)
                                                    : linear_alkane_atoms(n_c));
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto aux = build_compact_aux(atoms);
  const auto opts = make_ordinary_options(n_c, dual_on, with_forces, use_cuda);

  const int reps_init = std::max(1, n_trials);
  std::vector<double> wall_ts;
  std::vector<double> post_ts;
  std::vector<SparseDlpnoResult> results;
  wall_ts.reserve(static_cast<std::size_t>(std::max(reps_init, 3)));
  post_ts.reserve(static_cast<std::size_t>(std::max(reps_init, 3)));
  results.reserve(static_cast<std::size_t>(std::max(reps_init, 3)));

  auto run_once = [&]() {
    const auto t0 = Clock::now();
    auto r = compute_sparse_dlpno_cpu(obs, aux, opts);
    const double dt = elapsed_sec(t0, Clock::now());
    const double post = std::max(1.0e-9, dt - r.timing.df_rhf_sec - r.timing.reverse_cphf_cpl_sec);
    wall_ts.push_back(dt);
    post_ts.push_back(post);
    results.push_back(std::move(r));
  };

  run_once();
  const int total_reps = (n_trials > 1) ? n_trials : ((wall_ts[0] < 0.25) ? 3 : 1);
  for (int rep = 1; rep < total_reps; ++rep) run_once();

  // Select the trial closest to median wall time as representative breakdown.
  const TrialStats wst = summarize_trials(wall_ts);
  const TrialStats pst = summarize_trials(post_ts);
  std::size_t best_idx = 0;
  double best_dist = std::abs(wall_ts[0] - wst.median);
  for (std::size_t k = 1; k < wall_ts.size(); ++k) {
    const double d = std::abs(wall_ts[k] - wst.median);
    if (d < best_dist) {
      best_dist = d;
      best_idx = k;
    }
  }

  OrdinaryRow row{};
  row.n_c = n_c;
  row.backend = use_cuda ? "RTX5090" : "CPU";
  row.mode = dual_on ? "dual_on" : "all_off";
  row.with_forces = with_forces;
  row.res = std::move(results[best_idx]);
  row.wall_sec = wst.median;
  row.wall_jitter_sec = wst.max_v - wst.min_v;
  row.wall_stats = wst;
  row.posthf_stats = pst;
  row.rss_mib = process_max_rss_mib();
  return row;
}

void print_ordinary_summary(const std::vector<OrdinaryRow>& rows,
                            const std::string& chain_kind = "alkane") {
  const std::string unit_pfx = (chain_kind == "alkane") ? "C" : "W";
  const std::string chain_label = (chain_kind == "alkane") ? "Linear Alkanes, 6-31G, frz=C1s"
                                                           : "1D Water Chain, 6-31G, frz=O1s";
  std::cout << "\n=== ORDINARY SPARSE DLPNO-CCSD(T0) PAIRED SCALING (" << chain_label << ") ===\n";
  std::cout << "Size | Backend | Mode    | EF |  nAO nAux Oact  V | "
            << "HF(s)  Dom(s) MP2(s)  CC(s)  T0(s) Rev(s) Tot(s) Jitter | T/AO(ms) | "
            << "Vis/Tot  StrP  Tri(act/c) | mPAO/x  mFit/x  mPNO/x  mTNO/x | "
            << "CCit ms/it  LamIt | loc3cKB pairMB revMB devMB | "
            << "gpuFB/RB gpuH2DMB gpuD2HMB syncs\n";
  for (const auto& r : rows) {
    const auto& s = r.res.stats;
    const auto& t = r.res.timing;
    const double dom_s = t.localization_sec + t.candidate_gen_sec + t.global_setup_sec +
                         t.local_3c_build_sec + t.domain_and_fit_sec;
    std::cout << unit_pfx << std::setw(2) << r.n_c << "  | " << std::setw(7) << r.backend << " | "
              << std::setw(7) << r.mode << " | " << (r.with_forces ? "EF" : "E ") << " | "
              << std::setw(4) << s.n_bf << " " << std::setw(4) << s.n_aux << " " << std::setw(4)
              << s.n_act_occ << " " << std::setw(2) << s.n_vir << " | " << std::fixed
              << std::setprecision(3) << std::setw(6) << t.df_rhf_sec << " " << std::setw(6)
              << dom_s << " " << std::setw(6) << t.lmp2_and_pno_sec << " " << std::setw(6)
              << t.ccsd_sec << " " << std::setw(6) << t.triples_sec << " " << std::setw(6)
              << t.reverse_total_sec << " " << std::setw(6) << r.wall_sec << " " << std::setw(6)
              << r.wall_jitter_sec << " | " << std::setw(8) << (1000.0 * r.wall_sec / s.n_bf)
              << " | " << std::setw(3) << s.visited_candidate_pairs << "/" << std::setw(3)
              << s.total_unique_pairs << " " << std::setw(5) << s.strong_ccsd_pairs << " "
              << std::setw(4) << s.active_unique_triples << "/" << std::setw(4)
              << s.candidate_unique_triples << " | " << std::setprecision(1) << std::setw(4)
              << s.mean_pao_dim << "/" << std::setw(2) << s.max_pao_dim << " " << std::setw(5)
              << s.mean_fit_dim << "/" << std::setw(3) << s.max_fit_dim << " " << std::setw(4)
              << s.mean_pno_rank << "/" << std::setw(2) << s.max_pno_rank << " " << std::setw(4)
              << s.mean_tno_rank << "/" << std::setw(2) << s.max_tno_rank << " | " << std::setw(4)
              << r.res.ccsd_iterations << " " << std::setw(5) << (1000.0 * s.ccsd_sec_per_iter)
              << " " << std::setw(6) << r.res.ccsd_lambda_iterations << " | "
              << std::setprecision(1) << std::setw(7)
              << (static_cast<double>(s.local_3c_storage_bytes) / 1024.0) << " " << std::setw(6)
              << (static_cast<double>(s.peak_pair_state_bytes) / (1024.0 * 1024.0)) << " "
              << std::setw(5) << (static_cast<double>(s.reverse_peak_bytes) / (1024.0 * 1024.0))
              << " " << std::setw(5)
              << (static_cast<double>(s.cuda_peak_device_bytes) / (1024.0 * 1024.0)) << " | "
              << s.cuda_forward_batches << "/" << s.cuda_reverse_batches << " "
              << std::setprecision(2) << (static_cast<double>(s.cuda_h2d_bytes) / (1024.0 * 1024.0))
              << " " << (static_cast<double>(s.cuda_d2h_bytes) / (1024.0 * 1024.0)) << " "
              << s.cuda_sync_count << "\n";
  }

  std::cout << "\n--- Detailed Work, Reverse Stage Breakdown & Local Extents ---\n";
  std::cout << "Size | Backend | Mode    | EF | globKB  loc3cKB  triMB  | occN(m/x) auxCC(m/x) | "
            << "ccXfer   ccFlop  fwdFlop  revFlop | revTri  revLam  revMP2  revCPL | "
            << "gpuFK/RK padX | H2D(s) Kern(s) D2H(s) Sync(s)\n";
  for (const auto& r : rows) {
    const auto& s = r.res.stats;
    const auto& t = r.res.timing;
    std::cout << unit_pfx << std::setw(2) << r.n_c << "  | " << std::setw(7) << r.backend << " | "
              << std::setw(7) << r.mode << " | " << (r.with_forces ? "EF" : "E ") << " | "
              << std::fixed << std::setprecision(1) << std::setw(6)
              << (static_cast<double>(s.global_setup_bytes) / 1024.0) << " " << std::setw(8)
              << (static_cast<double>(s.local_3c_storage_bytes) / 1024.0) << " " << std::setw(6)
              << (static_cast<double>(s.peak_triples_bytes) / (1024.0 * 1024.0)) << " | "
              << std::setw(4) << s.mean_occ_neighbors << "/" << std::setw(2) << s.max_occ_neighbors
              << " " << std::setw(5) << s.ccsd_mean_active_aux << "/" << std::setw(3)
              << s.ccsd_max_active_aux << " | " << std::scientific << std::setprecision(2)
              << std::setw(8) << static_cast<double>(s.ccsd_transferred_elements) << " "
              << std::setw(8) << static_cast<double>(s.ccsd_local_contraction_flops) << " "
              << std::setw(8) << static_cast<double>(s.contraction_flops) << " " << std::setw(8)
              << static_cast<double>(s.reverse_contraction_flops) << " | " << std::fixed
              << std::setprecision(3) << std::setw(6) << t.reverse_triples_sec << " "
              << std::setw(7) << t.reverse_ccsd_lambda_sec << " " << std::setw(7)
              << t.reverse_lmp2_sec << " " << std::setw(7) << t.reverse_cphf_cpl_sec << " | "
              << s.cuda_forward_kernels << "/" << s.cuda_reverse_kernels << " "
              << std::setprecision(2) << s.gpu_padding_overhead_ratio << " | "
              << std::setprecision(3) << t.cuda_h2d_sec << " " << t.cuda_kernel_sec << " "
              << t.cuda_d2h_sec << " " << t.cuda_sync_sec << "\n";
    if (r.with_forces && t.reverse_triples_sec > 0.0) {
      std::cout << "  [revTri substeps] C" << r.n_c << " " << r.mode << " total=" << std::fixed
                << std::setprecision(3) << t.reverse_triples_sec << "s lfit=" << t.rev_tri_lfit_sec
                << "s ov=" << t.rev_tri_ov_sec << "s vv=" << t.rev_tri_vv_sec
                << "s oo=" << t.rev_tri_oo_sec << "s tno=" << t.rev_tri_tno_sec
                << "s ao_sweep=" << t.rev_tri_ao_sweep_sec << "s\n";
    }
  }

  std::cout << "\n--- Paired Off/On Speedup & Accuracy Deviations (Pre-declared budget: "
               "|dE|/unit <= 2.0 mEh/unit, max|dF| <= 5.0e-3 Eh/bohr) ---\n";
  for (const auto& on : rows) {
    if (on.mode != "dual_on") continue;
    for (const auto& off : rows) {
      if (off.mode == "all_off" && off.n_c == on.n_c && off.backend == on.backend &&
          off.with_forces == on.with_forces) {
        const double de_meh = 1000.0 * std::abs(on.res.total_energy - off.res.total_energy);
        const double de_per_unit = de_meh / static_cast<double>(std::max<std::size_t>(1, on.n_c));
        const double df_max =
            on.with_forces ? max_abs_diff(on.res.total_forces, off.res.total_forces) : 0.0;
        const double spd = off.wall_sec / std::max(1.0e-9, on.wall_sec);
        const double post_off = off.posthf_stats.median;
        const double post_on = on.posthf_stats.median;
        const bool acc_ok = (de_per_unit <= 2.0) && (!on.with_forces || df_max <= 5.0e-3);
        std::cout << std::fixed << std::setprecision(3) << "C" << on.n_c << " " << on.backend << " "
                  << (on.with_forces ? "E+F" : "E  ") << ": speedup_tot=" << spd
                  << "x speedup_postHF=" << (post_off / std::max(1.0e-9, post_on)) << "x"
                  << " |dE|=" << de_meh << " mEh (" << de_per_unit << " mEh/unit)"
                  << " max|dF|=" << std::scientific << std::setprecision(3) << df_max
                  << " Eh/bohr [" << (acc_ok ? "BUDGET PASS" : "BUDGET EXCEEDED") << "]\n";
      }
    }
  }

  std::cout << "\n--- Paired CPU vs RTX5090 Speedup & Parity ---\n";
  for (const auto& gpu : rows) {
    if (gpu.backend != "RTX5090") continue;
    for (const auto& cpu : rows) {
      if (cpu.backend == "CPU" && cpu.n_c == gpu.n_c && cpu.mode == gpu.mode &&
          cpu.with_forces == gpu.with_forces) {
        const double de = std::abs(gpu.res.total_energy - cpu.res.total_energy);
        const double df =
            gpu.with_forces ? max_abs_diff(gpu.res.total_forces, cpu.res.total_forces) : 0.0;
        std::cout << unit_pfx << gpu.n_c << " " << gpu.mode << " "
                  << (gpu.with_forces ? "E+F" : "E  ") << ": CPU=" << std::fixed
                  << std::setprecision(3) << cpu.wall_sec << "s RTX5090=" << gpu.wall_sec
                  << "s speedup=" << (cpu.wall_sec / std::max(1.0e-9, gpu.wall_sec)) << "x"
                  << " |dE|=" << std::scientific << std::setprecision(2) << de
                  << " Eh max|dF|=" << df << " Eh/bohr\n";
      }
    }
  }

  std::cout << "\n--- Adjacent Exponents p = ln(T2/T1)/ln(N2/N1) (N = orbital AOs) ---\n";
  for (const std::string& bk : {"CPU", "RTX5090"}) {
    for (const std::string& md : {"all_off", "dual_on"}) {
      for (bool wf : {false, true}) {
        std::vector<const OrdinaryRow*> ser;
        for (const auto& r : rows) {
          if (r.backend == bk && r.mode == md && r.with_forces == wf) ser.push_back(&r);
        }
        for (std::size_t k = 0; k + 1 < ser.size(); ++k) {
          const auto& a = *ser[k];
          const auto& b = *ser[k + 1];
          const double n1 = static_cast<double>(a.res.stats.n_bf);
          const double n2 = static_cast<double>(b.res.stats.n_bf);
          const double da = a.res.timing.localization_sec + a.res.timing.candidate_gen_sec +
                            a.res.timing.global_setup_sec + a.res.timing.local_3c_build_sec +
                            a.res.timing.domain_and_fit_sec;
          const double db = b.res.timing.localization_sec + b.res.timing.candidate_gen_sec +
                            b.res.timing.global_setup_sec + b.res.timing.local_3c_build_sec +
                            b.res.timing.domain_and_fit_sec;
          const double rev_corr_a = a.res.timing.reverse_triples_sec +
                                    a.res.timing.reverse_ccsd_lambda_sec +
                                    a.res.timing.reverse_lmp2_sec;
          const double rev_corr_b = b.res.timing.reverse_triples_sec +
                                    b.res.timing.reverse_ccsd_lambda_sec +
                                    b.res.timing.reverse_lmp2_sec;
          const double hf_cphf_a = a.res.timing.df_rhf_sec + a.res.timing.reverse_cphf_cpl_sec;
          const double hf_cphf_b = b.res.timing.df_rhf_sec + b.res.timing.reverse_cphf_cpl_sec;
          const double pa = a.posthf_stats.median;
          const double pb = b.posthf_stats.median;
          const double p_post = scaling_exponent(pa, pb, n1, n2);
          const double p_post_ub = exponent_sem_upper_bound(a.posthf_stats, b.posthf_stats, n1, n2);
          const double p_post_hi =
              scaling_exponent(a.posthf_stats.min_v, b.posthf_stats.max_v, n1, n2);
          std::cout << std::fixed << std::setprecision(2) << bk << " " << std::setw(7) << md << " "
                    << (wf ? "E+F" : "E  ") << " C" << a.n_c << "->C" << b.n_c << ": "
                    << "p_HF+CPHF=" << scaling_exponent(hf_cphf_a, hf_cphf_b, n1, n2)
                    << " p_Dom=" << scaling_exponent(da, db, n1, n2) << " p_MP2="
                    << scaling_exponent(a.res.timing.lmp2_and_pno_sec,
                                        b.res.timing.lmp2_and_pno_sec, n1, n2)
                    << " p_CC="
                    << scaling_exponent(a.res.timing.ccsd_sec, b.res.timing.ccsd_sec, n1, n2)
                    << " p_T0="
                    << scaling_exponent(a.res.timing.triples_sec, b.res.timing.triples_sec, n1, n2)
                    << " p_RevCorr=" << scaling_exponent(rev_corr_a, rev_corr_b, n1, n2)
                    << " p_PostHF=" << p_post;
          if (a.posthf_stats.n > 1 && b.posthf_stats.n > 1) {
            std::cout << " (ub95=" << p_post_ub << ", max_env=" << p_post_hi << ")";
          }
          std::cout << " p_Tot=" << scaling_exponent(a.wall_sec, b.wall_sec, n1, n2) << "\n";
        }
        if (ser.size() >= 3) {
          const auto& a = *ser.front();
          const auto& b = *ser.back();
          const double n1 = static_cast<double>(a.res.stats.n_bf);
          const double n2 = static_cast<double>(b.res.stats.n_bf);
          const double p_post =
              scaling_exponent(a.posthf_stats.median, b.posthf_stats.median, n1, n2);
          const double p_post_ub = exponent_sem_upper_bound(a.posthf_stats, b.posthf_stats, n1, n2);
          std::cout << std::fixed << std::setprecision(2) << "  [span] " << bk << " " << md << " "
                    << (wf ? "E+F" : "E  ") << " C" << a.n_c << "->C" << b.n_c
                    << ": p_PostHF=" << p_post;
          if (a.posthf_stats.n > 1 && b.posthf_stats.n > 1) {
            std::cout << " (ub95=" << p_post_ub << ")";
          }
          std::cout << " p_Tot=" << scaling_exponent(a.wall_sec, b.wall_sec, n1, n2) << "\n";
        }
      }
    }
  }
}

struct FocalRow {
  std::size_t n_w{0};
  std::string backend;
  std::string mode;
  bool with_forces{false};
  std::size_t n_ao_hi{0};
  std::size_t n_cabs{0};
  f12::F12FocalResult res;
  double wall_sec{0.0};
  double wall_jitter_sec{0.0};
  TrialStats wall_stats;
  TrialStats posthf_stats;
  double rss_mib{0.0};
};

FocalRow run_focal_case(std::size_t n_w, bool dual_on, bool with_forces, bool use_cuda,
                        double water_sep, const std::string& chain_kind = "apwater",
                        bool focal_pao = false, int n_trials = 1) {
  (void)use_cuda;
  const auto atoms =
      (chain_kind == "water")
          ? water_chain_atoms(n_w, water_sep)
          : ((chain_kind == "stacked_water") ? stacked_water_chain_atoms(n_w, water_sep)
                                             : antiparallel_water_chain_atoms(n_w, water_sep));
  f12::F12FocalRequest req{};
  req.primary_slot.obs_system = build_bundled_obs(atoms, "STO-3G");
  req.primary_slot.cabs_system = build_compact_cabs(atoms);
  req.primary_slot.df_aux_system = build_compact_aux(atoms);
  req.primary_slot.cardinal = 2;
  req.primary_slot.slater_beta = 0.9;

  f12::F12BasisSlot hi{};
  hi.obs_system = build_bundled_obs(atoms, "6-31G");
  hi.cabs_system = build_compact_cabs(atoms);
  hi.df_aux_system = build_compact_aux(atoms);
  hi.cardinal = 3;
  hi.slater_beta = 1.0;
  req.high_cardinal_slot = hi;

  f12::F12BasisSlot cc_slot = hi;
  cc_slot.cardinal = 2;
  req.ccsd_slot = cc_slot;
  req.ccsd_enable_f12 = true;
  req.n_frozen_core = n_w;
  req.compute_forces = with_forces;
  req.enforce_internal_stability = false;
  req.cross_basis_warm_start = true;

  f12::F12AdditiveSlot cv{};
  cv.obs_system = build_bundled_obs(atoms, "6-31G");
  cv.df_aux_system = build_compact_aux(atoms);
  cv.options.n_frozen_cv = 0;
  cv.options.n_frozen_valence = n_w;
  req.delta_cv_slot = cv;

  req.smooth_dlpno.enabled = true;
  req.smooth_dlpno.use_pair_local_f12 = true;
  req.smooth_dlpno.use_local_delta_cv = true;
  req.smooth_dlpno.full_canonical = !dual_on;
  req.smooth_dlpno.localize_occupied = dual_on;
  req.smooth_dlpno.enable_pair_screening = dual_on;
  req.smooth_dlpno.pair_lo = 1.0e-4;
  req.smooth_dlpno.pair_hi = 1.0e-2;
  req.smooth_dlpno.enable_pao_domain = dual_on && focal_pao;
  req.smooth_dlpno.pao_lo = 1.0e-3;
  req.smooth_dlpno.pao_hi = 1.0e-2;
  req.smooth_dlpno.enable_local_fitting = dual_on;
  req.smooth_dlpno.fit_lo = 1.0e-3;
  req.smooth_dlpno.fit_hi = 1.0e-2;
  req.smooth_dlpno.fit_gamma = 1.0;
  req.smooth_dlpno.enable_local_cabs = dual_on;
  req.smooth_dlpno.cabs_lo = 1.0e-3;
  req.smooth_dlpno.cabs_hi = 1.0e-2;
  req.smooth_dlpno.pno_n_lo = 1.0e-5;
  req.smooth_dlpno.pno_n_hi = 1.0e-4;

  std::vector<double> wall_ts;
  std::vector<double> post_ts;
  std::vector<f12::F12FocalResult> results;
  auto run_once = [&]() {
    const auto t0 = Clock::now();
    auto r =
#if GENERATIVEQC_HAS_CUDA
        use_cuda ? f12::execute_f12_focal_cuda_device(req, 0) :
#endif
                 f12::execute_f12_focal_cpu(req);
    const double dt = elapsed_sec(t0, Clock::now());
    const double post = std::max(1.0e-9, dt - r.smooth_df_rhf_session_sec -
                                             r.smooth_cabs_singles_sec - r.smooth_reverse_cphf_sec);
    wall_ts.push_back(dt);
    post_ts.push_back(post);
    results.push_back(std::move(r));
  };
  run_once();
  const int total_reps = (n_trials > 1) ? n_trials : ((wall_ts[0] < 0.25) ? 3 : 1);
  for (int rep = 1; rep < total_reps; ++rep) run_once();

  const TrialStats wst = summarize_trials(wall_ts);
  const TrialStats pst = summarize_trials(post_ts);
  std::size_t best_idx = 0;
  double best_dist = std::abs(wall_ts[0] - wst.median);
  for (std::size_t k = 1; k < wall_ts.size(); ++k) {
    const double d = std::abs(wall_ts[k] - wst.median);
    if (d < best_dist) {
      best_dist = d;
      best_idx = k;
    }
  }

  std::size_t n_ao_hi = 0;
  for (const auto& sh : hi.obs_system.shells) n_ao_hi += 2 * sh.angular_momentum + 1;
  FocalRow row{};
  row.n_w = n_w;
  row.backend = use_cuda ? "RTX5090" : "CPU";
  row.mode = dual_on ? "dual_on" : "all_off";
  row.with_forces = with_forces;
  row.n_ao_hi = n_ao_hi;
  row.n_cabs = results[best_idx].primary_n_cabs;
  row.res = std::move(results[best_idx]);
  row.wall_sec = wst.median;
  row.wall_jitter_sec = wst.max_v - wst.min_v;
  row.wall_stats = wst;
  row.posthf_stats = pst;
  row.rss_mib = process_max_rss_mib();
  return row;
}

void print_focal_summary(const std::vector<FocalRow>& rows) {
  std::cout << "\n=== PUBLIC FOCAL P4 PAIR-LOCAL CCSD-F12b + LOCAL ΔCV SCALING ===\n";
  std::cout
      << "Size    | Backend | Mode    | EF | nAO_hi nCABS | Wall(s) Jit(s) Sess   CABS   DomFit "
         "MP2F12 CC     revMP2 revCC  CPHFL  PostHF Post/u | CorrWork   CW/u      | mFit  "
         "rCABS rPNO  | devMB gpuFB/RB gpuFK/RK H2DMB D2HMB syncs | RSS(MiB)\n";
  for (const auto& r : rows) {
    const double posthf = r.posthf_stats.median;
    const double nw = static_cast<double>(std::max<std::size_t>(1, r.n_w));
    std::cout << "(H2O)" << std::left << std::setw(2) << r.n_w << std::right << " | "
              << std::setw(7) << r.backend << " | " << std::setw(7) << r.mode << " | "
              << (r.with_forces ? "EF" : "E ") << " | " << std::setw(6) << r.n_ao_hi << " "
              << std::setw(5) << r.n_cabs << " | " << std::fixed << std::setprecision(3)
              << std::setw(7) << r.wall_sec << " " << std::setw(6) << r.wall_jitter_sec << " "
              << std::setw(6) << r.res.smooth_df_rhf_session_sec << " " << std::setw(6)
              << r.res.smooth_cabs_singles_sec << " " << std::setw(6)
              << r.res.smooth_domain_and_fit_sec << " " << std::setw(6) << r.res.smooth_mp2_f12_sec
              << " " << std::setw(6) << r.res.smooth_ccsd_f12_sec << " " << std::setw(6)
              << r.res.smooth_reverse_mp2_f12_sec << " " << std::setw(6)
              << r.res.smooth_reverse_ccsd_lambda_sec << " " << std::setw(6)
              << r.res.smooth_reverse_cphf_sec << " " << std::setw(6) << posthf << " "
              << std::setw(6) << (posthf / nw) << " | " << std::setw(10)
              << r.res.smooth_correlation_work << " " << std::setprecision(0) << std::setw(9)
              << (static_cast<double>(r.res.smooth_correlation_work) / nw) << " | "
              << std::setprecision(1) << std::setw(5) << r.res.smooth_mean_local_fit_rank << " "
              << std::setw(5) << r.res.smooth_mean_local_cabs_rank << " " << std::setw(5)
              << r.res.smooth_mean_pno_rank << " | " << std::setw(5)
              << (static_cast<double>(r.res.smooth_cuda_peak_device_bytes) / (1024.0 * 1024.0))
              << " " << r.res.smooth_cuda_forward_batches << "/"
              << r.res.smooth_cuda_reverse_batches << " " << r.res.smooth_cuda_forward_kernels
              << "/" << r.res.smooth_cuda_reverse_kernels << " " << std::setprecision(2)
              << (static_cast<double>(r.res.smooth_cuda_h2d_bytes) / (1024.0 * 1024.0)) << " "
              << (static_cast<double>(r.res.smooth_cuda_d2h_bytes) / (1024.0 * 1024.0)) << " "
              << r.res.smooth_cuda_sync_count << " | " << std::setprecision(1) << std::setw(8)
              << r.rss_mib << "\n";
  }
  std::cout << "\n--- Paired CPU vs RTX5090 Focal Speedup & Parity ---\n";
  for (const auto& gpu : rows) {
    if (gpu.backend != "RTX5090") continue;
    for (const auto& cpu : rows) {
      if (cpu.backend == "CPU" && cpu.n_w == gpu.n_w && cpu.mode == gpu.mode &&
          cpu.with_forces == gpu.with_forces) {
        const double de = std::abs(gpu.res.total_energy - cpu.res.total_energy);
        const double df =
            gpu.with_forces ? max_abs_diff(gpu.res.total_forces, cpu.res.total_forces) : 0.0;
        std::cout << "(H2O)" << gpu.n_w << " " << gpu.mode << " "
                  << (gpu.with_forces ? "E+F" : "E  ") << ": CPU=" << std::fixed
                  << std::setprecision(3) << cpu.wall_sec << "s RTX5090=" << gpu.wall_sec
                  << "s speedup=" << (cpu.wall_sec / std::max(1.0e-9, gpu.wall_sec)) << "x"
                  << " |dE|=" << std::scientific << std::setprecision(2) << de
                  << " Eh max|dF|=" << df << " Eh/bohr\n";
      }
    }
  }
  std::cout << "\n--- Per-Cardinal / Per-Component Focal Timings ---\n";
  for (const auto& r : rows) {
    std::cout << "(H2O)" << r.n_w << " " << r.backend << " " << r.mode << " "
              << (r.with_forces ? "E+F" : "E  ") << ":";
    for (const auto& c : r.res.components) {
      std::cout << " [" << c.name << " X=" << c.cardinal << " wall=" << std::fixed
                << std::setprecision(3) << c.wall_sec << "s post=" << c.posthf_sec << "s]";
    }
    std::cout << "\n";
  }
  std::cout << "\n--- Focal Off/On Deviations & Exponents (Pre-declared budget: "
               "|dE|/unit <= 2.0 mEh/unit, max|dF| <= 5.0e-3 Eh/bohr) ---\n";
  for (const auto& on : rows) {
    if (on.mode != "dual_on") continue;
    for (const auto& off : rows) {
      if (off.mode == "all_off" && off.n_w == on.n_w && off.backend == on.backend &&
          off.with_forces == on.with_forces) {
        const double de_meh = 1000.0 * std::abs(on.res.total_energy - off.res.total_energy);
        const double de_per_unit = de_meh / static_cast<double>(std::max<std::size_t>(1, on.n_w));
        const double df_max =
            on.with_forces ? max_abs_diff(on.res.total_forces, off.res.total_forces) : 0.0;
        const bool acc_ok = (de_per_unit <= 2.0) && (!on.with_forces || df_max <= 5.0e-3);
        std::cout << std::fixed << std::setprecision(3) << "(H2O)" << on.n_w << " " << on.backend
                  << " " << (on.with_forces ? "E+F" : "E  ")
                  << ": off/on_tot=" << (off.wall_sec / std::max(1.0e-9, on.wall_sec))
                  << "x off/on_postHF="
                  << (off.posthf_stats.median / std::max(1.0e-9, on.posthf_stats.median))
                  << "x |dE|=" << de_meh << " mEh (" << de_per_unit << " mEh/unit)"
                  << " max|dF|=" << std::scientific << std::setprecision(3) << df_max
                  << " Eh/bohr [" << (acc_ok ? "BUDGET PASS" : "BUDGET EXCEEDED") << "]\n";
      }
    }
  }
  for (const std::string& bk : {"CPU", "RTX5090"}) {
    for (const std::string& md : {"all_off", "dual_on"}) {
      for (bool wf : {false, true}) {
        std::vector<const FocalRow*> ser;
        for (const auto& r : rows) {
          if (r.backend == bk && r.mode == md && r.with_forces == wf) ser.push_back(&r);
        }
        for (std::size_t k = 0; k + 1 < ser.size(); ++k) {
          const auto& a = *ser[k];
          const auto& b = *ser[k + 1];
          const double n1 = static_cast<double>(a.n_ao_hi);
          const double n2 = static_cast<double>(b.n_ao_hi);
          const double mf_a = a.res.smooth_df_rhf_session_sec + a.res.smooth_cabs_singles_sec +
                              a.res.smooth_reverse_cphf_sec;
          const double mf_b = b.res.smooth_df_rhf_session_sec + b.res.smooth_cabs_singles_sec +
                              b.res.smooth_reverse_cphf_sec;
          const double p_post =
              scaling_exponent(a.posthf_stats.median, b.posthf_stats.median, n1, n2);
          const double p_post_ub = exponent_sem_upper_bound(a.posthf_stats, b.posthf_stats, n1, n2);
          const double p_post_hi =
              scaling_exponent(a.posthf_stats.min_v, b.posthf_stats.max_v, n1, n2);
          std::cout << std::fixed << std::setprecision(2) << "Focal " << bk << " " << md << " "
                    << (wf ? "E+F" : "E  ") << " (H2O)" << a.n_w << "->(H2O)" << b.n_w
                    << ": p_HF+CABS+CPHF=" << scaling_exponent(mf_a, mf_b, n1, n2) << " p_DomFit="
                    << scaling_exponent(a.res.smooth_domain_and_fit_sec,
                                        b.res.smooth_domain_and_fit_sec, n1, n2)
                    << " p_MP2F12="
                    << scaling_exponent(a.res.smooth_mp2_f12_sec, b.res.smooth_mp2_f12_sec, n1, n2)
                    << " p_CC="
                    << scaling_exponent(a.res.smooth_ccsd_f12_sec, b.res.smooth_ccsd_f12_sec, n1,
                                        n2)
                    << " p_PostHF=" << p_post;
          if (a.posthf_stats.n > 1 && b.posthf_stats.n > 1) {
            std::cout << " (ub95=" << p_post_ub << ", max_env=" << p_post_hi << ")";
          }
          std::cout << " p_Tot=" << scaling_exponent(a.wall_sec, b.wall_sec, n1, n2)
                    << " p_CorrWork="
                    << scaling_exponent(static_cast<double>(a.res.smooth_correlation_work),
                                        static_cast<double>(b.res.smooth_correlation_work), n1, n2)
                    << " p_Work="
                    << scaling_exponent(static_cast<double>(a.res.contraction_work),
                                        static_cast<double>(b.res.contraction_work), n1, n2)
                    << "\n";
        }
        if (ser.size() >= 3) {
          const auto& a = *ser.front();
          const auto& b = *ser.back();
          const double n1 = static_cast<double>(a.n_ao_hi);
          const double n2 = static_cast<double>(b.n_ao_hi);
          const double p_post =
              scaling_exponent(a.posthf_stats.median, b.posthf_stats.median, n1, n2);
          const double p_post_ub = exponent_sem_upper_bound(a.posthf_stats, b.posthf_stats, n1, n2);
          std::cout << std::fixed << std::setprecision(2) << "  [span] Focal " << bk << " " << md
                    << " " << (wf ? "E+F" : "E  ") << " (H2O)" << a.n_w << "->(H2O)" << b.n_w
                    << ": p_PostHF=" << p_post;
          if (a.posthf_stats.n > 1 && b.posthf_stats.n > 1) {
            std::cout << " (ub95=" << p_post_ub << ")";
          }
          std::cout << " p_CorrWork="
                    << scaling_exponent(static_cast<double>(a.res.smooth_correlation_work),
                                        static_cast<double>(b.res.smooth_correlation_work), n1, n2)
                    << " p_Tot=" << scaling_exponent(a.wall_sec, b.wall_sec, n1, n2) << "\n";
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string suite = "all";
  std::string backend = "both";
  std::string chain_kind = "alkane";
  double water_sep = 5.45;
  std::vector<std::size_t> alkane_sizes{2, 3, 4};
  bool run_forces = true;
  bool forces_only = false;
  bool run_all_off = true;
  bool focal_pao = false;
  int n_trials = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--suite" && i + 1 < argc) {
      suite = argv[++i];
    } else if (arg == "--backend" && i + 1 < argc) {
      backend = argv[++i];
    } else if (arg == "--chain" && i + 1 < argc) {
      chain_kind = argv[++i];
    } else if (arg == "--sep" && i + 1 < argc) {
      water_sep = std::stod(argv[++i]);
    } else if (arg == "--trials" && i + 1 < argc) {
      n_trials = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--sizes" && i + 1 < argc) {
      alkane_sizes.clear();
      std::string s = argv[++i];
      std::size_t pos = 0;
      while (pos < s.size()) {
        std::size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        alkane_sizes.push_back(std::stoull(s.substr(pos, comma - pos)));
        pos = comma + 1;
      }
    } else if (arg == "--energy-only") {
      run_forces = false;
    } else if (arg == "--forces-only") {
      forces_only = true;
    } else if (arg == "--dual-only") {
      run_all_off = false;
    } else if (arg == "--focal-pao") {
      focal_pao = true;
    }
  }

  try {
    if (suite == "ordinary" || suite == "all") {
      std::vector<OrdinaryRow> rows;
      const std::vector<bool> backends =
          (backend == "cpu")
              ? std::vector<bool>{false}
              : ((backend == "cuda") ? std::vector<bool>{true} : std::vector<bool>{false, true});
      const std::vector<bool> modes =
          run_all_off ? std::vector<bool>{false, true} : std::vector<bool>{true};
      const std::vector<bool> force_flags =
          forces_only ? std::vector<bool>{true}
                      : (run_forces ? std::vector<bool>{false, true} : std::vector<bool>{false});
      for (bool use_cuda : backends) {
#if !GENERATIVEQC_HAS_CUDA
        if (use_cuda) continue;
#endif
        for (std::size_t n_c : alkane_sizes) {
          for (bool dual_on : modes) {
            for (bool wf : force_flags) {
              auto row =
                  run_ordinary_case(n_c, dual_on, wf, use_cuda, chain_kind, water_sep, n_trials);
              std::cerr << "[done] C" << n_c << " " << row.backend << " " << row.mode << " "
                        << (wf ? "E+F" : "E  ") << " wall=" << std::fixed << std::setprecision(3)
                        << row.wall_sec << "s (jit=" << row.wall_jitter_sec
                        << "s n=" << row.wall_stats.n << ")\n"
                        << std::flush;
              rows.push_back(std::move(row));
            }
          }
        }
      }
      print_ordinary_summary(rows, chain_kind);
    }

    if (suite == "focal" || suite == "all") {
      std::vector<FocalRow> frows;
      const std::vector<bool> backends =
          (backend == "cpu")
              ? std::vector<bool>{false}
              : ((backend == "cuda") ? std::vector<bool>{true} : std::vector<bool>{false, true});
      const std::vector<std::size_t> focal_sizes =
          (suite == "focal") ? alkane_sizes : std::vector<std::size_t>{1, 2, 3};
      const std::vector<bool> modes =
          run_all_off ? std::vector<bool>{false, true} : std::vector<bool>{true};
      const std::vector<bool> force_flags =
          forces_only ? std::vector<bool>{true}
                      : (run_forces ? std::vector<bool>{false, true} : std::vector<bool>{false});
      for (bool use_cuda : backends) {
#if !GENERATIVEQC_HAS_CUDA
        if (use_cuda) continue;
#endif
        for (std::size_t n_w : focal_sizes) {
          for (bool dual_on : modes) {
            for (bool wf : force_flags) {
              auto row = run_focal_case(n_w, dual_on, wf, use_cuda, water_sep, chain_kind,
                                        focal_pao, n_trials);
              std::cerr << "[done] (H2O)" << n_w << " " << row.backend << " " << row.mode << " "
                        << (wf ? "E+F" : "E  ") << " wall=" << std::fixed << std::setprecision(3)
                        << row.wall_sec << "s (jit=" << row.wall_jitter_sec
                        << "s n=" << row.wall_stats.n << ")\n"
                        << std::flush;
              frows.push_back(std::move(row));
            }
          }
        }
      }
      print_focal_summary(frows);
    }

    std::cout << "\nProcess peak RSS: " << std::fixed << std::setprecision(1)
              << process_max_rss_mib() << " MiB\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "BENCHMARK FAILED: " << ex.what() << "\n";
    return 1;
  }
}
