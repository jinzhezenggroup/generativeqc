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
#include "molecule/basis.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::compute_smooth_spatial_dlpno_cpu;
using generativeqc::local_cc::resolve_smooth_mp2_window;
using generativeqc::local_cc::SmoothMp2Mode;
using generativeqc::local_cc::SmoothMp2Preset;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothSpatialDlpnoOptions;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_phase2 failure: " + msg);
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

void add_h_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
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

std::pair<System, System> build_pair(const std::vector<Atom>& atoms) {
  System obs{}, aux{};
  obs.atoms = atoms;
  aux.atoms = atoms;
  obs.charge = aux.charge = 0;
  obs.multiplicity = aux.multiplicity = 1;
  obs.basis_representation = aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      add_o_obs(obs, a);
      add_o_aux(aux, a);
    } else if (atoms[a].atomic_number == 1) {
      add_h_obs(obs, a);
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

// H2O + H2 interacting complex at separation r_sep (bohr) along Z for spatial+PNO crossing scans.
std::vector<Atom> make_h2o_h2_complex(double r_sep_bohr) {
  auto atoms = make_h2o_atoms();
  atoms.push_back(Atom{1, {0.15, -0.1, r_sep_bohr}});
  atoms.push_back(Atom{1, {-0.15, 0.1, r_sep_bohr + 1.45}});
  return atoms;
}

void shift_coord(System& sys, std::size_t coord, double delta) {
  sys.atoms[coord / 3].position[coord % 3] += delta;
}

struct FdSpatial {
  double hf{0.0};
  double mp2{0.0};
  double cc_inc{0.0};
  double corr{0.0};
  double total{0.0};
};

FdSpatial richardson_fd(const System& obs, const System& aux, std::size_t coord, double h_coarse,
                        SmoothSpatialDlpnoOptions opts) {
  opts.ccsd_options.compute_forces = false;
  auto eval = [&](double d) {
    System o = obs, a = aux;
    shift_coord(o, coord, d);
    shift_coord(a, coord, d);
    return compute_smooth_spatial_dlpno_cpu(o, a, opts);
  };
  const double h = h_coarse / 2.0;
  const auto em2 = eval(-2.0 * h);
  const auto em1 = eval(-h);
  const auto ep1 = eval(h);
  const auto ep2 = eval(2.0 * h);
  auto diff = [h](double fm2, double fm1, double fp1, double fp2) {
    return -(fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
  };
  return FdSpatial{
      diff(em2.hf_energy, em1.hf_energy, ep1.hf_energy, ep2.hf_energy),
      diff(em2.mp2_corr_energy, em1.mp2_corr_energy, ep1.mp2_corr_energy, ep2.mp2_corr_energy),
      diff(em2.local_cc_increment_energy, em1.local_cc_increment_energy,
           ep1.local_cc_increment_energy, ep2.local_cc_increment_energy),
      diff(em2.corr_energy, em1.corr_energy, ep1.corr_energy, ep2.corr_energy),
      diff(em2.total_energy, em1.total_energy, ep1.total_energy, ep2.total_energy),
  };
}

void update_max_finite_diff(double& acc, double lhs, double rhs, const std::string& label) {
  require(std::isfinite(lhs) && std::isfinite(rhs), label + " produced non-finite value");
  acc = std::max(acc, std::abs(lhs - rhs));
}

void verify_forces_vs_fd(const std::string& label, const System& obs, const System& aux,
                         const SmoothSpatialDlpnoOptions& opts,
                         const std::vector<std::size_t>& coords, double tol = 1.0e-7) {
  SmoothSpatialDlpnoOptions ana = opts;
  ana.ccsd_options.compute_forces = true;
  const auto res = compute_smooth_spatial_dlpno_cpu(obs, aux, ana);
  double e_hf = 0.0, e_mp2 = 0.0, e_cc = 0.0, e_tot = 0.0;
  for (std::size_t c : coords) {
    const auto fd = richardson_fd(obs, aux, c, 4.0e-4, opts);
    update_max_finite_diff(e_hf, res.hf_forces[c], fd.hf, label + " HF");
    update_max_finite_diff(e_mp2, res.mp2_forces[c], fd.mp2, label + " MP2");
    update_max_finite_diff(e_cc, res.cc_increment_forces[c], fd.cc_inc, label + " CC_inc");
    update_max_finite_diff(e_tot, res.total_forces[c], fd.total, label + " TOT");
  }
  std::cout << "[INFO] " << label << " E_mp2=" << std::defaultfloat << std::setprecision(10)
            << res.mp2_corr_energy << " E_cc_inc=" << res.local_cc_increment_energy
            << " fd_err(HF=" << std::scientific << std::setprecision(3) << e_hf << ", MP2=" << e_mp2
            << ", CC_inc=" << e_cc << ", TOT=" << e_tot << ") Eh/bohr" << std::defaultfloat << "\n";
  require(e_mp2 < tol && e_cc < tol && e_tot < tol,
          label + " exceeded FD tolerance " + std::to_string(tol));
}

void test_presets_and_sparse_dropping_invariance() {
  const auto [n_lo_n, n_hi_n] = resolve_smooth_mp2_window(SmoothMp2Preset::SmoothNormal, 0, 0);
  const auto [n_lo_t, n_hi_t] = resolve_smooth_mp2_window(SmoothMp2Preset::SmoothTight, 0, 0);
  require(std::abs(n_lo_n - 5.0e-9) < 1e-18 && std::abs(n_hi_n - 1.0e-8) < 1e-18,
          "SmoothNormal MP2 preset mismatch");
  require(std::abs(n_lo_t - 5.0e-10) < 1e-18 && std::abs(n_hi_t - 1.0e-9) < 1e-18,
          "SmoothTight MP2 preset mismatch");

  // H2O + H2 at 6.0 bohr has exact zero-weight PAOs and exact zero-weight auxiliaries on distant
  // atoms! Verify dropping zero-weight entries from sparse lists leaves energy and ALL forces
  // invariant to < 1e-13!
  const auto [obs, aux] = build_pair(make_h2o_h2_complex(6.0));
  SmoothSpatialDlpnoOptions opts{};
  opts.enable_pao_domain = true;
  opts.pao_lo = 1.0e-3;
  opts.pao_hi = 5.0e-2;
  opts.enable_local_fitting = true;
  opts.fit_lo = 1.0e-3;
  opts.fit_hi = 5.0e-2;
  opts.fit_gamma = 1.0;
  opts.enable_pair_screening = true;
  opts.pair_lo = 1.0e-5;
  opts.pair_hi = 1.0e-2;
  opts.include_ccsd = true;
  opts.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
  opts.ccsd_options.n_lo = 1.0e-5;
  opts.ccsd_options.n_hi = 2.0e-3;
  opts.ccsd_options.compute_forces = true;

  opts.drop_zero_weight_sparse = false;
  const auto r_dense = compute_smooth_spatial_dlpno_cpu(obs, aux, opts);
  opts.drop_zero_weight_sparse = true;
  const auto r_sparse = compute_smooth_spatial_dlpno_cpu(obs, aux, opts);

  std::size_t total_ao_count = 0;
  const bool spherical = (obs.basis_representation == GENERATIVEQC_BASIS_SPHERICAL);
  for (const auto& shell : obs.shells) {
    const std::size_t l = shell.angular_momentum;
    total_ao_count += spherical ? (2 * l + 1) : ((l + 1) * (l + 2) / 2);
  }
  bool had_dropped_pao = false, had_dropped_fit = false;
  for (const auto& d : r_sparse.pair_diagnostics) {
    if (d.active_pao_count < total_ao_count) had_dropped_pao = true;
    if (d.active_fit_count < r_sparse.n_aux) had_dropped_fit = true;
  }
  require(had_dropped_pao && had_dropped_fit,
          "Sparse-dropping test requires strictly zero-weight PAOs and auxiliaries");

  double de = 0.0;
  update_max_finite_diff(de, r_dense.total_energy, r_sparse.total_energy,
                         "sparse-dropping total_energy");
  double df_mp2 = 0.0, df_cc = 0.0, df_tot = 0.0;
  for (std::size_t c = 0; c < r_dense.total_forces.size(); ++c) {
    update_max_finite_diff(df_mp2, r_dense.mp2_forces[c], r_sparse.mp2_forces[c],
                           "sparse-dropping mp2_forces");
    update_max_finite_diff(df_cc, r_dense.cc_increment_forces[c], r_sparse.cc_increment_forces[c],
                           "sparse-dropping cc_increment_forces");
    update_max_finite_diff(df_tot, r_dense.total_forces[c], r_sparse.total_forces[c],
                           "sparse-dropping total_forces");
  }
  std::cout << "[INFO] Zero-weight sparse-dropping invariance: dE=" << std::scientific
            << std::setprecision(3) << de << " dF_mp2=" << df_mp2 << " dF_cc=" << df_cc
            << " dF_tot=" << df_tot << std::defaultfloat << "\n";
  require(de < 1.0e-13 && df_mp2 < 1.0e-12 && df_cc < 1.0e-12 && df_tot < 1.0e-12,
          "Zero-weight sparse-dropping invariance violated");
  std::cout << "[PASS] Presets and zero-weight sparse-dropping invariance (< 1e-13)\n";
}

void test_isolated_spatial_and_mp2_pno_crossings() {
  const auto [obs, aux] = build_pair(make_h2o_atoms());
  const std::vector<std::size_t> all9 = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  // 1. Isolated PAO-only (linear F_sp = A_ij) on standalone local DF-MP2.
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.2;
    verify_forces_vs_fd("H2O MP2 PAO-only (linear F_sp=A)", obs, aux, opts, all9);
  }

  // 2. Isolated PAO-only WITH quintic spectral filter f_sp(A_ij) on standalone local DF-MP2.
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.2;
    opts.use_pao_spectral_quintic = true;
    opts.pao_spec_lo = 0.1;
    opts.pao_spec_hi = 0.9;
    verify_forces_vs_fd("H2O MP2 PAO-only (quintic spectral F_sp)", obs, aux, opts, all9);
  }

  // 3. Isolated local fitting-domain-only on standalone local DF-MP2.
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.01;
    opts.fit_hi = 0.6;
    opts.fit_gamma = 0.75;
    verify_forces_vs_fd("H2O MP2 local-fitting-only (W M^{-1} W)", obs, aux, opts, all9);
  }

  // 4. Isolated occupied-pair-only screening on standalone local DF-MP2.
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pair_screening = true;
    opts.pair_lo = 0.01;
    opts.pair_hi = 0.5;
    verify_forces_vs_fd("H2O MP2 occupied-pair-only", obs, aux, opts, all9);
  }

  // 5. Standalone smooth MP2-PNO compression on full spatial parent.
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    opts.mp2_n_lo = 1.0e-5;
    opts.mp2_n_hi = 2.0e-3;
    verify_forces_vs_fd("H2O standalone SmoothMp2Pno (interior band)", obs, aux, opts, all9);
  }
  std::cout << "[PASS] All 5 isolated spatial & smooth MP2-PNO analytic force checks\n";
}

void test_coupled_simultaneous_spatial_and_pno_crossing() {
  // 1. All-on limit: spatial off + FullCanonical must match Phase 1 compute_smooth_pno_ccsd_cpu!
  const auto [obs_h2o, aux_h2o] = build_pair(make_h2o_atoms());
  {
    SmoothSpatialDlpnoOptions sopts{};
    sopts.include_ccsd = true;
    sopts.ccsd_options.mode = SmoothPnoMode::FullCanonical;
    sopts.ccsd_options.compute_forces = true;
    const auto r_sp = compute_smooth_spatial_dlpno_cpu(obs_h2o, aux_h2o, sopts);
    const auto r_p1 = compute_smooth_pno_ccsd_cpu(obs_h2o, aux_h2o, sopts.ccsd_options);
    require(std::abs(r_sp.total_energy - r_p1.total_energy) < 1.0e-10,
            "Phase 2 all-on energy mismatch vs Phase 1 FullCanonical");
    double df = 0.0;
    for (std::size_t c = 0; c < 9; ++c) {
      update_max_finite_diff(df, r_sp.total_forces[c], r_p1.total_forces[c],
                             "Phase 2 all-on force parity");
    }
    require(df < 1.0e-9, "Phase 2 all-on force mismatch vs Phase 1 FullCanonical");
  }

  // 2. Simultaneous PAO + local-fitting + occupied-pair + MP2-PNO + CC-PNO on H2O (all 9 coords!):
  //    independently verify mp2_forces, cc_increment_forces, AND total_forces vs FD!
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.15;
    opts.use_pao_spectral_quintic = true;
    opts.pao_spec_lo = 0.1;
    opts.pao_spec_hi = 0.85;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.01;
    opts.fit_hi = 0.5;
    opts.fit_gamma = 1.0;
    opts.enable_pair_screening = true;
    opts.pair_lo = 0.01;
    opts.pair_hi = 0.4;
    opts.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    opts.mp2_n_lo = 5.0e-6;
    opts.mp2_n_hi = 5.0e-4;
    opts.include_ccsd = true;
    opts.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.ccsd_options.n_lo = 1.0e-5;
    opts.ccsd_options.n_hi = 2.0e-3;
    verify_forces_vs_fd("H2O ALL-COUPLED (PAO+Fit+Pair+MP2-PNO+CC-PNO)", obs_h2o, aux_h2o, opts,
                        {0, 1, 2, 3, 4, 5, 6, 7, 8});

    // Verify CC-off limit (n_lo > max occ) recovers exact local MP2 baseline energy & forces!
    SmoothSpatialDlpnoOptions off_opts = opts;
    off_opts.ccsd_options.n_lo = 10.0;
    off_opts.ccsd_options.n_hi = 20.0;
    off_opts.ccsd_options.compute_forces = true;
    const auto r_cc_off = compute_smooth_spatial_dlpno_cpu(obs_h2o, aux_h2o, off_opts);
    SmoothSpatialDlpnoOptions mp2_only = opts;
    mp2_only.include_ccsd = false;
    mp2_only.ccsd_options.compute_forces = true;
    const auto r_mp2_only = compute_smooth_spatial_dlpno_cpu(obs_h2o, aux_h2o, mp2_only);
    require(std::abs(r_cc_off.local_cc_increment_energy) < 1.0e-12,
            "CC-off coupled spatial model must have zero CC increment");
    require(std::abs(r_cc_off.total_energy - r_mp2_only.total_energy) < 1.0e-12,
            "CC-off coupled spatial model must equal standalone local MP2 energy");
    double max_fdiff = 0.0;
    for (std::size_t c = 0; c < 9; ++c) {
      update_max_finite_diff(max_fdiff, r_cc_off.cc_increment_forces[c], 0.0,
                             "CC-off cc_increment_forces");
    }
    require(max_fdiff < 1.0e-10, "CC-off coupled spatial model must have zero CC increment forces");
  }

  // 3. Moving-domain H2O + H2 separation scan demonstrating real hard PAO, fitting, pair, AND PNO
  //    rank crossings simultaneously + forward/reverse invariance + interior-point FD check!
  {
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 2.0e-4;
    opts.pao_hi = 8.0e-3;
    opts.enable_local_fitting = true;
    opts.fit_lo = 5.0e-4;
    opts.fit_hi = 2.0e-2;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-5;
    opts.pair_hi = 5.0e-3;
    opts.include_ccsd = true;
    opts.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.ccsd_options.n_lo = 1.0e-7;
    opts.ccsd_options.n_hi = 2.0e-5;

    std::size_t first_pao = 0, last_pao = 0;
    std::size_t first_fit = 0, last_fit = 0;
    std::size_t first_pair = 0, last_pair = 0;
    std::size_t first_pno = 0, last_pno = 0;
    const std::vector<double> seps = {3.5, 4.5, 5.5, 7.0};
    for (std::size_t idx = 0; idx < seps.size(); ++idx) {
      const auto [o, a] = build_pair(make_h2o_h2_complex(seps[idx]));
      const auto r = compute_smooth_spatial_dlpno_cpu(o, a, opts);
      std::size_t spao = 0, sfit = 0, spair = 0, spno = 0;
      for (const auto& d : r.pair_diagnostics) {
        spao += d.hard_pao_count;
        sfit += d.hard_fit_count;
        spair += d.hard_pair_kept ? 1 : 0;
        spno += d.cc_hard_pno_rank;
      }
      std::cout << "[INFO] H2O+H2 scan R=" << seps[idx] << " bohr: E_tot=" << std::setprecision(10)
                << r.total_energy << " hard(PAO=" << spao << ", fit=" << sfit << ", pairs=" << spair
                << ", PNO=" << spno << ")\n";
      if (idx == 0) {
        first_pao = spao;
        first_fit = sfit;
        first_pair = spair;
        first_pno = spno;
      }
      last_pao = spao;
      last_fit = sfit;
      last_pair = spair;
      last_pno = spno;
    }
    require(first_pao > last_pao && first_fit > last_fit && first_pair > last_pair &&
                first_pno > last_pno,
            "Scan must cross ALL FOUR hard boundaries (PAO, fitting, pair, PNO)");

    // Check forces at interior crossing geometry R = 4.5 bohr across both fragments (all 3 axes)
    // and forward vs reverse scan invariance!
    const auto [obs_mid, aux_mid] = build_pair(make_h2o_h2_complex(4.5));
    verify_forces_vs_fd("H2O+H2 R=4.5 bohr simultaneous spatial+PNO crossing", obs_mid, aux_mid,
                        opts, {0, 4, 8, 9, 14});

    SmoothSpatialDlpnoOptions fopts = opts;
    fopts.ccsd_options.compute_forces = true;
    const auto r_cold = compute_smooth_spatial_dlpno_cpu(obs_mid, aux_mid, fopts);
    const auto [obs_far, aux_far] = build_pair(make_h2o_h2_complex(5.5));
    const auto r_far = compute_smooth_spatial_dlpno_cpu(obs_far, aux_far, opts);
    fopts.ccsd_options.initial_localization_rotation = r_far.localization_rotation;
    const auto r_rev = compute_smooth_spatial_dlpno_cpu(obs_mid, aux_mid, fopts);
    require(std::abs(r_cold.total_energy - r_rev.total_energy) < 1.0e-10,
            "Simultaneous crossing cold-start vs reverse-scan energy mismatch");
    double max_fr = 0.0;
    for (std::size_t c = 0; c < r_cold.total_forces.size(); ++c) {
      update_max_finite_diff(max_fr, r_cold.total_forces[c], r_rev.total_forces[c],
                             "reverse-scan force parity");
    }
    require(max_fr < 1.0e-9, "Simultaneous crossing cold-start vs reverse-scan force mismatch");
  }
  std::cout << "[PASS] Coupled moving spatial+PNO crossing, endpoints, and scan invariance\n";
}

void test_review_edge_cases() {
  const auto [obs, aux] = build_pair(make_h2o_atoms());

  // 1. Validate kappa > 0 and finite SmoothQuintic window when include_ccsd=true.
  {
    SmoothSpatialDlpnoOptions bad = {};
    bad.include_ccsd = true;
    bad.ccsd_options.kappa = 0.0;
    bool threw = false;
    try {
      (void)compute_smooth_spatial_dlpno_cpu(obs, aux, bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "include_ccsd=true with kappa=0 must throw");
  }
  {
    SmoothSpatialDlpnoOptions bad = {};
    bad.include_ccsd = true;
    bad.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    bad.ccsd_options.preset = generativeqc::local_cc::SmoothPnoPreset::Custom;
    bad.ccsd_options.n_lo = std::numeric_limits<double>::quiet_NaN();
    bad.ccsd_options.n_hi = 1.0e-3;
    bool threw = false;
    try {
      (void)compute_smooth_spatial_dlpno_cpu(obs, aux, bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "include_ccsd=true SmoothQuintic with NaN n_lo must throw");
  }

  // 2. Truncated global DF metric inverse J^+ Daleckii-Krein pullback vs Richardson FD!
  {
    SmoothSpatialDlpnoOptions opts = {};
    opts.enable_local_fitting = false;
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.2;
    opts.ccsd_options.metric_relative_threshold = 0.05;
    verify_forces_vs_fd("H2O truncated global J^+ spatial MP2", obs, aux, opts, {0, 2, 5});
  }
  std::cout << "[PASS] Spatial review edge cases (validation + truncated global J^+ FD)\n";
}

void test_so3_rotation_invariance_and_frozen_core() {
  // 1. Strict SO(3) rigid-body rotation invariance inside active PAO + fit + pair + MP2-PNO +
  //    CC-PNO transition bands.
  {
    const auto atoms = make_h2o_h2_complex(4.2);
    // Orthonormal 3D rotation matrix R = Rz(1.12) * Ry(-0.49) * Rx(0.73).
    const double ax = 0.73, ay = -0.49, az = 1.12;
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

    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.35;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-3;
    opts.fit_hi = 0.35;
    opts.fit_gamma = 1.0;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 0.25;
    opts.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    opts.mp2_n_lo = 1.0e-5;
    opts.mp2_n_hi = 2.0e-3;
    opts.include_ccsd = true;
    opts.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.ccsd_options.n_lo = 1.0e-5;
    opts.ccsd_options.n_hi = 2.0e-3;
    opts.ccsd_options.compute_forces = true;

    const auto [obs0, aux0] = build_pair(atoms);
    const auto [obs1, aux1] = build_pair(atoms_rot);
    const auto r0 = compute_smooth_spatial_dlpno_cpu(obs0, aux0, opts);
    const auto r1 = compute_smooth_spatial_dlpno_cpu(obs1, aux1, opts);

    const double de_tot = std::abs(r1.total_energy - r0.total_energy);
    const double de_mp2 = std::abs(r1.mp2_corr_energy - r0.mp2_corr_energy);
    const double de_cc = std::abs(r1.local_cc_increment_energy - r0.local_cc_increment_energy);
    double max_df_tot = 0.0, max_df_mp2 = 0.0, max_df_cc = 0.0;
    for (std::size_t a = 0; a < atoms.size(); ++a) {
      for (int r = 0; r < 3; ++r) {
        double f0_rot_tot = 0.0, f0_rot_mp2 = 0.0, f0_rot_cc = 0.0;
        for (int c = 0; c < 3; ++c) {
          f0_rot_tot += rot[r][c] * r0.total_forces[3 * a + c];
          f0_rot_mp2 += rot[r][c] * r0.mp2_forces[3 * a + c];
          f0_rot_cc += rot[r][c] * r0.cc_increment_forces[3 * a + c];
        }
        update_max_finite_diff(max_df_tot, r1.total_forces[3 * a + r], f0_rot_tot, "SO3 tot");
        update_max_finite_diff(max_df_mp2, r1.mp2_forces[3 * a + r], f0_rot_mp2, "SO3 mp2");
        update_max_finite_diff(max_df_cc, r1.cc_increment_forces[3 * a + r], f0_rot_cc, "SO3 cc");
      }
    }
    std::cout << "[INFO] SO(3) rigid-rotation invariance (spatial+PNO active): dE(tot="
              << std::scientific << std::setprecision(3) << de_tot << ", mp2=" << de_mp2
              << ", cc=" << de_cc << ") max_dF(tot=" << max_df_tot << ", mp2=" << max_df_mp2
              << ", cc=" << max_df_cc << ")" << std::defaultfloat << "\n";
    require(de_tot < 1.0e-10 && de_mp2 < 1.0e-10 && de_cc < 1.0e-10,
            "SO(3) rigid rotation energy invariance failed");
    require(max_df_tot < 1.0e-9 && max_df_mp2 < 1.0e-9 && max_df_cc < 1.0e-9,
            "SO(3) rigid rotation force covariance failed");
  }

  // 2. Closed-shell RHF frozen-core (n_frozen_core = 1, O 1s frozen) coupled analytic forces vs FD!
  {
    const auto [obs, aux] = build_pair(make_h2o_atoms());
    SmoothSpatialDlpnoOptions opts{};
    opts.enable_pao_domain = true;
    opts.pao_lo = 1.0e-3;
    opts.pao_hi = 0.35;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-3;
    opts.fit_hi = 0.35;
    opts.fit_gamma = 1.0;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 0.25;
    opts.mp2_mode = SmoothMp2Mode::SmoothMp2Pno;
    opts.mp2_n_lo = 1.0e-5;
    opts.mp2_n_hi = 2.0e-3;
    opts.include_ccsd = true;
    opts.ccsd_options.n_frozen_core = 1;
    opts.ccsd_options.mode = SmoothPnoMode::SmoothQuintic;
    opts.ccsd_options.n_lo = 1.0e-5;
    opts.ccsd_options.n_hi = 2.0e-3;

    const auto r_fc = compute_smooth_spatial_dlpno_cpu(obs, aux, opts);
    require(r_fc.n_occ == 5 && r_fc.n_frozen_core == 1 && r_fc.n_active_occ == 4,
            "unexpected frozen-core orbital counts on H2O");
    require(r_fc.orbital_mp2_energies.size() == 4,
            "orbital_mp2_energies must have length n_active_occ");
    double sum_orb = 0.0;
    for (double v : r_fc.orbital_mp2_energies) sum_orb += v;
    require(std::abs(sum_orb - r_fc.mp2_corr_energy) < 1.0e-13,
            "orbital_mp2_energies must sum to mp2_corr_energy");

    verify_forces_vs_fd("H2O frozen-core (n_frozen=1) spatial+MP2-PNO+CC-PNO", obs, aux, opts,
                        {0, 1, 2, 3, 4, 5, 6, 7, 8});
  }
  std::cout << "[PASS] SO(3) rigid-rotation invariance and RHF frozen-core analytic forces\n";
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_spatial_aot_parity() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[SKIP] No visible CUDA device; skipping spatial CUDA AOT parity\n";
    return;
  }
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
  require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
  require(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS,
          "cublasSetPointerMode failed");
  require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream failed");
  const double err =
      generativeqc::local_cc::verify_smooth_spatial_cuda_kernels_device(handle, stream, 16, 12);
  (void)cublasDestroy(handle);
  (void)cudaStreamDestroy(stream);
  require(err < 1.0e-12, "CUDA smooth spatial AOT parity exceeded 1e-12");
  std::cout << "[PASS] CUDA smooth spatial AOT parity on GPU (err=" << err << ")\n";
}
#endif

}  // namespace

int main() {
  try {
    test_presets_and_sparse_dropping_invariance();
    test_isolated_spatial_and_mp2_pno_crossings();
    test_coupled_simultaneous_spatial_and_pno_crossing();
    test_review_edge_cases();
    test_so3_rotation_invariance_and_frozen_core();
#if GENERATIVEQC_HAS_CUDA
    test_cuda_spatial_aot_parity();
#endif
    std::cout << "ALL PHASE 2 SMOOTH SPATIAL DLPNO TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << "\n";
    return 1;
  }
}
