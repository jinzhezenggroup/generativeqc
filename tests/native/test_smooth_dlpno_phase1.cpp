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
#include "molecule/basis.hpp"
#include "posthf/smooth_dlpno.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::BasisRepresentation;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_smooth_pno_ccsd_cpu;
using generativeqc::local_cc::localize_pipek_mezey_mulliken;
using generativeqc::local_cc::quintic_smoothstep;
using generativeqc::local_cc::quintic_smoothstep_deriv;
using generativeqc::local_cc::SmoothPnoCcsdOptions;
using generativeqc::local_cc::SmoothPnoCcsdResult;
using generativeqc::local_cc::SmoothPnoMode;
using generativeqc::local_cc::SmoothPnoPreset;

constexpr double kAngstromToBohr = 1.8897261246257702;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_phase1 failure: " + msg);
  }
}

void add_shell(System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(Primitive{e, c});
  }
  sys.shells.push_back(std::move(sh));
}

void add_o_cc_pvdz(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{11720.0, 0.00071},
             {1759.0, 0.00547},
             {400.8, 0.027837},
             {113.7, 0.1048},
             {37.03, 0.283062},
             {13.27, 0.448719},
             {5.025, 0.270952},
             {1.013, 0.015458}});
  add_shell(sys, atom, 0,
            {{11720.0, -0.00016},
             {1759.0, -0.001263},
             {400.8, -0.006267},
             {113.7, -0.025716},
             {37.03, -0.070924},
             {13.27, -0.165411},
             {5.025, -0.116955},
             {1.013, 0.557368}});
  add_shell(sys, atom, 0, {{0.3023, 1.0}});
  add_shell(sys, atom, 1, {{17.7, 0.043018}, {3.854, 0.228913}, {1.046, 0.508728}});
  add_shell(sys, atom, 1, {{0.2753, 1.0}});
  add_shell(sys, atom, 2, {{1.185, 1.0}});
}

void add_h_cc_pvdz(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}});
  add_shell(sys, atom, 0, {{0.122, 1.0}});
  add_shell(sys, atom, 1, {{0.727, 1.0}});
}

void add_o_cc_pvdz_ri(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{109.461, 1.0}});
  add_shell(sys, atom, 0, {{25.578, 1.0}});
  add_shell(sys, atom, 0, {{9.55148, 1.0}});
  add_shell(sys, atom, 0, {{2.9396, 1.0}});
  add_shell(sys, atom, 0, {{1.39638, 1.0}});
  add_shell(sys, atom, 0, {{0.905061, 1.0}});
  add_shell(sys, atom, 0, {{0.421376, 1.0}});
  add_shell(sys, atom, 1, {{36.1292, 1.0}});
  add_shell(sys, atom, 1, {{10.8817, 1.0}});
  add_shell(sys, atom, 1, {{3.20594, 1.0}});
  add_shell(sys, atom, 1, {{1.40387, 1.0}});
  add_shell(sys, atom, 1, {{0.612763, 1.0}});
  add_shell(sys, atom, 2, {{15.2511, 1.0}});
  add_shell(sys, atom, 2, {{4.52087, 1.0}});
  add_shell(sys, atom, 2, {{1.81221, 1.0}});
  add_shell(sys, atom, 2, {{0.592201, 1.0}});
  add_shell(sys, atom, 3, {{4.22194, 1.0}});
  add_shell(sys, atom, 3, {{1.79021, 1.0}});
}

void add_h_cc_pvdz_ri(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{5.11588952, 1.0}});
  add_shell(sys, atom, 0, {{1.14296528, 1.0}});
  add_shell(sys, atom, 0, {{0.29166153, 1.0}});
  add_shell(sys, atom, 1, {{1.91496403, 1.0}});
  add_shell(sys, atom, 1, {{0.98640124, 1.0}});
  add_shell(sys, atom, 2, {{1.17208347, 1.0}});
}

// Compact minimal-ish polarized basis for super-fast full-3N FD unit tests (e.g. H2O/H2).
void add_o_small_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(sys, atom, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.380389, 0.70011547}});
  add_shell(sys, atom, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.380389, 0.39195739}});
  add_shell(sys, atom, 1, {{0.25, 1.0}});
}

void add_h_small_obs(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0,
            {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.1688554, 0.44463454}});
  add_shell(sys, atom, 0, {{0.12, 1.0}});
  add_shell(sys, atom, 1, {{0.75, 1.0}});
}

void add_o_small_aux(System& sys, std::uint32_t atom) {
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

void add_h_small_aux(System& sys, std::uint32_t atom) {
  add_shell(sys, atom, 0, {{4.5, 1.0}});
  add_shell(sys, atom, 0, {{1.1, 1.0}});
  add_shell(sys, atom, 0, {{0.28, 1.0}});
  add_shell(sys, atom, 1, {{1.5, 1.0}});
  add_shell(sys, atom, 1, {{0.45, 1.0}});
  add_shell(sys, atom, 2, {{1.1, 1.0}});
}

std::pair<System, System> build_system_pair(const std::vector<Atom>& atoms, bool cc_pvdz) {
  System obs{};
  System aux{};
  obs.atoms = atoms;
  aux.atoms = atoms;
  obs.charge = 0;
  obs.multiplicity = 1;
  aux.charge = 0;
  aux.multiplicity = 1;
  obs.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t a = 0; a < atoms.size(); ++a) {
    if (atoms[a].atomic_number == 8) {
      if (cc_pvdz) {
        add_o_cc_pvdz(obs, a);
        add_o_cc_pvdz_ri(aux, a);
      } else {
        add_o_small_obs(obs, a);
        add_o_small_aux(aux, a);
      }
    } else if (atoms[a].atomic_number == 1) {
      if (cc_pvdz) {
        add_h_cc_pvdz(obs, a);
        add_h_cc_pvdz_ri(aux, a);
      } else {
        add_h_small_obs(obs, a);
        add_h_small_aux(aux, a);
      }
    } else {
      throw std::invalid_argument("Unsupported test element");
    }
  }
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(obs, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "obs validate_and_normalize failed: " + detail);
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "aux validate_and_normalize failed: " + detail);
  return {std::move(obs), std::move(aux)};
}

std::vector<Atom> make_h2o_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr, 0.0}},
      Atom{1, {-0.757 * kAngstromToBohr, 0.586 * kAngstromToBohr, 0.0}},
  };
}

std::vector<Atom> make_h2o_asymmetric_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {0.76 * kAngstromToBohr, 0.59 * kAngstromToBohr, 0.05 * kAngstromToBohr}},
      Atom{1, {-0.72 * kAngstromToBohr, 0.62 * kAngstromToBohr, -0.04 * kAngstromToBohr}},
  };
}

// Reference 6-atom water dimer from the Feishu draft, with optional monomer-2 translation
// along the O1 -> O2 unit vector (delta_oo_angstrom in Angstrom).
std::vector<Atom> make_water_dimer_atoms(double delta_oo_angstrom) {
  std::vector<Atom> atoms = {
      Atom{8, {-1.485163346097 * kAngstromToBohr, -0.114724564047 * kAngstromToBohr, 0.0}},
      Atom{1, {-1.868415346097 * kAngstromToBohr, 0.762298435953 * kAngstromToBohr, 0.0}},
      Atom{1, {-0.533833346097 * kAngstromToBohr, 0.040507435953 * kAngstromToBohr, 0.0}},
      Atom{8, {1.416468653903 * kAngstromToBohr, 0.111264435953 * kAngstromToBohr, 0.0}},
      Atom{1,
           {1.746241653903 * kAngstromToBohr, -0.373945564047 * kAngstromToBohr,
            -0.758561 * kAngstromToBohr}},
      Atom{1,
           {1.746241653903 * kAngstromToBohr, -0.373945564047 * kAngstromToBohr,
            0.758561 * kAngstromToBohr}},
  };
  double dx = atoms[3].position[0] - atoms[0].position[0];
  double dy = atoms[3].position[1] - atoms[0].position[1];
  double dz = atoms[3].position[2] - atoms[0].position[2];
  const double norm = std::sqrt(dx * dx + dy * dy + dz * dz);
  const double shift = delta_oo_angstrom * kAngstromToBohr;
  dx = dx / norm * shift;
  dy = dy / norm * shift;
  dz = dz / norm * shift;
  for (std::size_t a = 3; a < 6; ++a) {
    atoms[a].position[0] += dx;
    atoms[a].position[1] += dy;
    atoms[a].position[2] += dz;
  }
  return atoms;
}

void shift_coord(System& sys, std::size_t coord, double delta) {
  sys.atoms[coord / 3].position[coord % 3] += delta;
}

struct FdComponents {
  double hf{0.0};
  double mp2{0.0};
  double cc_inc{0.0};
  double corr{0.0};
  double total{0.0};
};

// 4-point Richardson FD (-dE/dR) at steps h and h/2 (independent energy-only evaluations).
FdComponents richardson_fd_force(const System& obs, const System& aux, std::size_t coord,
                                 double h_coarse, SmoothPnoCcsdOptions opts) {
  opts.compute_forces = false;
  auto eval = [&](double delta) {
    System o = obs;
    System a = aux;
    shift_coord(o, coord, delta);
    shift_coord(a, coord, delta);
    return compute_smooth_pno_ccsd_cpu(o, a, opts);
  };
  const double h = h_coarse / 2.0;
  const auto em2 = eval(-2.0 * h);
  const auto em1 = eval(-h);
  const auto ep1 = eval(h);
  const auto ep2 = eval(2.0 * h);
  auto diff = [h](double fm2, double fm1, double fp1, double fp2) {
    return -(fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
  };
  return FdComponents{
      diff(em2.hf_energy, em1.hf_energy, ep1.hf_energy, ep2.hf_energy),
      diff(em2.mp2_corr_energy, em1.mp2_corr_energy, ep1.mp2_corr_energy, ep2.mp2_corr_energy),
      diff(em2.local_cc_increment_energy, em1.local_cc_increment_energy,
           ep1.local_cc_increment_energy, ep2.local_cc_increment_energy),
      diff(em2.corr_energy, em1.corr_energy, ep1.corr_energy, ep2.corr_energy),
      diff(em2.total_energy, em1.total_energy, ep1.total_energy, ep2.total_energy),
  };
}

void update_max_finite_diff(double& acc, double a, double b, const char* context) {
  require(std::isfinite(a) && std::isfinite(b),
          std::string("Non-finite force value encountered in ") + context);
  const double d = std::abs(a - b);
  require(std::isfinite(d), std::string("Non-finite force difference encountered in ") + context);
  acc = std::max(acc, d);
}

double max_force_fd_error(const std::string& label, const System& obs, const System& aux,
                          const SmoothPnoCcsdOptions& opts, const std::vector<std::size_t>& coords,
                          double h_coarse = 4.0e-4) {
  SmoothPnoCcsdOptions ana_opts = opts;
  ana_opts.compute_forces = true;
  const auto res = compute_smooth_pno_ccsd_cpu(obs, aux, ana_opts);
  double max_hf = 0.0;
  double max_corr = 0.0;
  double max_tot = 0.0;
  for (std::size_t c : coords) {
    const auto fd = richardson_fd_force(obs, aux, c, h_coarse, opts);
    update_max_finite_diff(max_hf, res.hf_forces[c], fd.hf, "max_force_fd_error(hf)");
    update_max_finite_diff(max_corr, res.corr_forces[c], fd.corr, "max_force_fd_error(corr)");
    update_max_finite_diff(max_tot, res.total_forces[c], fd.total, "max_force_fd_error(total)");
  }
  std::cout << "[INFO] " << label << " E_tot=" << std::defaultfloat << std::setprecision(12)
            << res.total_energy << " E_corr=" << res.corr_energy << " iters=("
            << res.ccsd_iterations << "," << res.lambda_iterations << ")"
            << " fd_err(HF=" << std::scientific << std::setprecision(3) << max_hf
            << ", corr=" << max_corr << ", tot=" << max_tot << ") Eh/bohr" << std::defaultfloat
            << "\n";
  return max_tot;
}

void test_smoothstep_properties() {
  require(quintic_smoothstep(0.0, 1.0, 2.0) == 0.0, "below n_lo must be 0");
  require(quintic_smoothstep(1.0, 1.0, 2.0) == 0.0, "at n_lo must be 0");
  require(quintic_smoothstep(1.5, 1.0, 2.0) == 0.5, "midpoint must be 0.5");
  require(quintic_smoothstep(2.0, 1.0, 2.0) == 1.0, "at n_hi must be 1");
  require(quintic_smoothstep(3.0, 1.0, 2.0) == 1.0, "above n_hi must be 1");
  require(quintic_smoothstep_deriv(1.0, 1.0, 2.0) == 0.0, "df/dn at n_lo must be 0");
  require(quintic_smoothstep_deriv(2.0, 1.0, 2.0) == 0.0, "df/dn at n_hi must be 0");
  const double n = 1.37;
  const double h = 1.0e-4;
  const double fd =
      (quintic_smoothstep(n - 2.0 * h, 1.0, 2.0) - 8.0 * quintic_smoothstep(n - h, 1.0, 2.0) +
       8.0 * quintic_smoothstep(n + h, 1.0, 2.0) - quintic_smoothstep(n + 2.0 * h, 1.0, 2.0)) /
      (12.0 * h);
  require(std::abs(quintic_smoothstep_deriv(n, 1.0, 2.0) - fd) < 1.0e-11,
          "quintic smoothstep derivative FD mismatch");
  std::cout << "[PASS] quintic_smoothstep endpoints and derivative\n";
}

void test_h2o_canonical_and_smooth_pno_forces() {
  const auto [obs, aux] = build_system_pair(make_h2o_asymmetric_atoms(), false);
  const std::vector<std::size_t> all_coords = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  // 1. Canonical DF-RCCSD (no localization) vs 4-point Richardson FD (3 axes).
  {
    SmoothPnoCcsdOptions opts{};
    opts.mode = SmoothPnoMode::FullCanonical;
    opts.localize_occupied = false;
    const double err =
        max_force_fd_error("H2O-small FullCanonical (canonical occ)", obs, aux, opts, {0, 4, 8});
    require(err < 1.0e-7, "H2O canonical DF-RCCSD FD force mismatch");
  }

  // 2. FullCanonical WITH Pipek-Mezey localization: energy and forces must be INVARIANT
  //    to occupied rotation U!
  {
    SmoothPnoCcsdOptions opts_can{};
    opts_can.mode = SmoothPnoMode::FullCanonical;
    opts_can.localize_occupied = false;
    opts_can.compute_forces = true;
    const auto r_can = compute_smooth_pno_ccsd_cpu(obs, aux, opts_can);

    SmoothPnoCcsdOptions opts_loc = opts_can;
    opts_loc.localize_occupied = true;
    const auto r_loc = compute_smooth_pno_ccsd_cpu(obs, aux, opts_loc);
    require(std::abs(r_can.total_energy - r_loc.total_energy) < 1.0e-10,
            "FullCanonical energy must be invariant to Pipek-Mezey localization");
    double max_fdiff = 0.0;
    for (std::size_t c = 0; c < 9; ++c) {
      update_max_finite_diff(max_fdiff, r_can.total_forces[c], r_loc.total_forces[c],
                             "PM invariance");
    }
    std::cout << "[INFO] H2O FullCanonical canonical-vs-PM force diff=" << max_fdiff << "\n";
    require(max_fdiff < 1.0e-9, "FullCanonical forces must be invariant to PM localization");
  }

  // 3. SmoothQuintic with a window deliberately bisecting H2O's PNO spectrum (tests full chain:
  //    weighted singles + weighted doubles + Fréchet dW/dD + pair density VJP + MP2 VJP + CPL +
  //    CPHF!).
  {
    // First inspect spectrum to pick an interior band bracketing active PNO occupations.
    SmoothPnoCcsdOptions probe_opts{};
    probe_opts.mode = SmoothPnoMode::SmoothQuintic;
    probe_opts.n_lo = 1.0e-5;
    probe_opts.n_hi = 2.0e-3;
    const auto probe = compute_smooth_pno_ccsd_cpu(obs, aux, probe_opts);
    std::size_t partial_count = 0;
    for (const auto& pd : probe.pair_diagnostics) {
      for (double w : pd.weights) {
        if (w > 1.0e-3 && w < 1.0 - 1.0e-3) {
          ++partial_count;
        }
      }
    }
    require(partial_count > 0, "Expected partial-weight PNOs inside chosen band");

    // 3a. Exact analytic force vs 4-point Richardson FD (all 9 Cartesian coordinates!).
    SmoothPnoCcsdOptions exact_opts = probe_opts;
    exact_opts.compute_forces = true;
    const auto res_exact = compute_smooth_pno_ccsd_cpu(obs, aux, exact_opts);
    SmoothPnoCcsdOptions ablated = probe_opts;
    ablated.omit_filter_response_for_test = true;
    ablated.compute_forces = true;
    const auto res_abl = compute_smooth_pno_ccsd_cpu(obs, aux, ablated);

    double max_hf = 0.0, max_corr = 0.0, max_tot = 0.0, max_abl_err = 0.0;
    for (std::size_t c : all_coords) {
      const auto fd = richardson_fd_force(obs, aux, c, 4.0e-4, probe_opts);
      update_max_finite_diff(max_hf, res_exact.hf_forces[c], fd.hf, "SmoothQuintic(hf)");
      update_max_finite_diff(max_corr, res_exact.corr_forces[c], fd.corr, "SmoothQuintic(corr)");
      update_max_finite_diff(max_tot, res_exact.total_forces[c], fd.total, "SmoothQuintic(total)");
      update_max_finite_diff(max_abl_err, res_abl.total_forces[c], fd.total, "SmoothQuintic(abl)");
    }
    std::cout << "[INFO] H2O-small SmoothQuintic (interior band, PM+CPL+Frechet) E_tot="
              << std::setprecision(12) << res_exact.total_energy
              << " E_corr=" << res_exact.corr_energy << " fd_err(HF=" << std::setprecision(3)
              << max_hf << ", corr=" << max_corr << ", tot=" << max_tot << ") Eh/bohr\n";
    require(max_tot < 1.0e-7, "H2O SmoothQuintic analytic force FD error >= 1e-7");
    std::cout << "[INFO] H2O-small SmoothQuintic ablation (omit dW/dD) max_fd_err=" << max_abl_err
              << " Eh/bohr\n";
    require(max_abl_err > 1.0e-5,
            "Ablation test expected noticeable FD error when Fréchet filter derivative is omitted");

    // 3c. All-off limit (n_lo > max occupation): must recover exact DF-MP2 energy & forces!
    SmoothPnoCcsdOptions off_opts = probe_opts;
    off_opts.n_lo = 10.0;
    off_opts.n_hi = 20.0;
    off_opts.compute_forces = true;
    const auto r_off = compute_smooth_pno_ccsd_cpu(obs, aux, off_opts);
    require(std::abs(r_off.local_cc_increment_energy) < 1.0e-12,
            "All-off SmoothQuintic must have zero CC increment");
    const double err_off = max_force_fd_error("H2O-small SmoothQuintic all-off (MP2 limit)", obs,
                                              aux, off_opts, {0, 4, 8});
    require(err_off < 1.0e-7, "All-off SmoothQuintic MP2 limit FD error >= 1e-7");

    // 3d. All-on limit (n_hi strictly below every pair eigenvalue, including numerical zeros):
    //     must recover FullCanonical energy & forces identically!
    SmoothPnoCcsdOptions on_opts = probe_opts;
    on_opts.n_lo = -1.0;
    on_opts.n_hi = -0.5;
    on_opts.compute_forces = true;
    const auto r_on = compute_smooth_pno_ccsd_cpu(obs, aux, on_opts);
    SmoothPnoCcsdOptions full_opts{};
    full_opts.mode = SmoothPnoMode::FullCanonical;
    full_opts.compute_forces = true;
    const auto r_full = compute_smooth_pno_ccsd_cpu(obs, aux, full_opts);
    std::cout << "[INFO] H2O-small all-on E_on-E_full="
              << std::abs(r_on.total_energy - r_full.total_energy)
              << " iters=" << r_on.ccsd_iterations << " res=" << r_on.ccsd_residual_norm << "\n";
    require(std::abs(r_on.total_energy - r_full.total_energy) < 1.0e-10,
            "All-on SmoothQuintic must match FullCanonical energy");
    double max_on_fdiff = 0.0;
    for (std::size_t c = 0; c < 9; ++c) {
      update_max_finite_diff(max_on_fdiff, r_on.total_forces[c], r_full.total_forces[c],
                             "all-on endpoint");
    }
    require(max_on_fdiff < 1.0e-9, "All-on SmoothQuintic must match FullCanonical forces");
  }
  std::cout << "[PASS] H2O canonical, PM+CPL, SmoothQuintic FD, ablation, and endpoint limits\n";
}

void test_separated_fragments_size_consistency() {
  // Fragment A: asymmetric H2O with active PNO transition band.
  // Fragment B: H2 displaced 5000 bohr away along Z (suppresses global DF residual-charge 1/R
  // tail).
  const auto atoms_a = make_h2o_asymmetric_atoms();
  const std::vector<Atom> atoms_b = {
      Atom{1, {0.0, 0.0, 5000.0}},
      Atom{1, {0.0, 0.0, 5001.4}},
  };
  std::vector<Atom> atoms_ab = atoms_a;
  atoms_ab.insert(atoms_ab.end(), atoms_b.begin(), atoms_b.end());

  const auto [obs_a, aux_a] = build_system_pair(atoms_a, false);
  const auto [obs_b, aux_b] = build_system_pair(atoms_b, false);
  const auto [obs_ab, aux_ab] = build_system_pair(atoms_ab, false);

  SmoothPnoCcsdOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.n_lo = 1.0e-5;
  opts.n_hi = 2.0e-3;
  opts.compute_forces = true;

  const auto ra = compute_smooth_pno_ccsd_cpu(obs_a, aux_a, opts);
  const auto rb = compute_smooth_pno_ccsd_cpu(obs_b, aux_b, opts);
  const auto rab = compute_smooth_pno_ccsd_cpu(obs_ab, aux_ab, opts);

  const double hf_add_err = std::abs(rab.hf_energy - (ra.hf_energy + rb.hf_energy));
  const double corr_add_err = std::abs(rab.corr_energy - (ra.corr_energy + rb.corr_energy));
  const double e_add_err = std::abs(rab.total_energy - (ra.total_energy + rb.total_energy));
  double max_fa_corr_diff = 0.0;
  double max_fa_tot_diff = 0.0;
  for (std::size_t c = 0; c < 9; ++c) {
    update_max_finite_diff(max_fa_corr_diff, rab.corr_forces[c], ra.corr_forces[c],
                           "size-consistency(corr)");
    update_max_finite_diff(max_fa_tot_diff, rab.total_forces[c], ra.total_forces[c],
                           "size-consistency(total)");
  }
  double interfrag_z = 0.0;
  double interfrag_corr_z = 0.0;
  for (std::size_t a = 3; a < 5; ++a) {
    interfrag_z += rab.total_forces[a * 3 + 2];
    interfrag_corr_z += rab.corr_forces[a * 3 + 2];
  }
  std::cout << "[INFO] Separated fragments (H2O + H2 @ 5000 bohr): corr_add_err=" << corr_add_err
            << " hf_add_err=" << hf_add_err << " max_F_A_corr_diff=" << max_fa_corr_diff
            << " max_F_A_tot_diff=" << max_fa_tot_diff
            << " interfrag_corr_Fz=" << std::abs(interfrag_corr_z)
            << " interfrag_tot_Fz=" << std::abs(interfrag_z) << "\n";
  require(corr_add_err < 5.0e-9, "Separated fragments correlation energy additivity failed");
  require(max_fa_corr_diff < 5.0e-9,
          "Separated fragments correlation force on A changed in presence of B");
  require(e_add_err < 1.0e-7 && max_fa_tot_diff < 1.0e-7,
          "Separated fragments total DF energy/force exceeded 1e-7 tail bound at 5000 bohr");
  require(std::abs(interfrag_corr_z) < 1.0e-11 && std::abs(interfrag_z) < 1.0e-10,
          "Interfragment force did not vanish");
  std::cout << "[PASS] Separated fragments size consistency and force additivity\n";
}

void test_water_dimer_cc_pvdz_crossing() {
  // Scan water dimer along O...O across the discovery crossing (delta_oo in [-0.04, +0.12]
  // Angstrom). Verify PNO rank crossing on the inter-monomer pair, compare all 4 modes, and check
  // all 18 Cartesian analytic forces inside the transition band against 4-point Richardson FD!
  SmoothPnoCcsdOptions opts{};
  opts.mode = SmoothPnoMode::SmoothQuintic;
  opts.preset = SmoothPnoPreset::WaterDimerDiscovery;  // (8e-8, 1.2e-7)
  opts.compute_forces = false;

  std::size_t prev_total_hard = 0;
  bool observed_rank_change = false;
  double crossing_delta = 0.02;
  bool found_crossing_point = false;

  const bool full_18 = std::getenv("GENERATIVEQC_SMOOTH_DLPNO_FULL_18_FD") != nullptr;
  const std::vector<double> deltas = full_18 ? std::vector<double>{-0.04, 0.0, 0.02, 0.05, 0.10}
                                             : std::vector<double>{-0.04, 0.10};
  std::vector<double> last_loc_rot;
  for (double d : deltas) {
    const auto [obs, aux] = build_system_pair(make_water_dimer_atoms(d), true);
    const auto r = compute_smooth_pno_ccsd_cpu(obs, aux, opts);
    last_loc_rot = r.localization_rotation;
    std::size_t total_hard = 0;
    std::size_t n_partial = 0;
    for (const auto& pd : r.pair_diagnostics) {
      total_hard += pd.hard_rank_hi;
      for (double w : pd.weights) {
        if (w > 0.05 && w < 0.95) {
          ++n_partial;
        }
      }
    }
    std::cout << "[INFO] Water dimer cc-pVDZ delta_OO=" << std::fixed << std::setprecision(3) << d
              << " A: E_tot=" << std::setprecision(10) << r.total_energy
              << " total_hard_rank=" << total_hard << " partial_pnos=" << n_partial << "\n";
    if (prev_total_hard != 0 && total_hard != prev_total_hard) {
      observed_rank_change = true;
    }
    prev_total_hard = total_hard;
    if (!found_crossing_point && n_partial > 0) {
      crossing_delta = d;
      found_crossing_point = true;
    }
  }
  require(observed_rank_change, "Water dimer O...O scan did not observe a hard PNO rank crossing");
  require(found_crossing_point, "Water dimer O...O scan did not hit interior smooth band");

  // Compare all 4 modes at crossing_delta and check analytic forces against FD!
  const auto [obs_c, aux_c] = build_system_pair(make_water_dimer_atoms(crossing_delta), true);
  std::vector<std::size_t> all18(18);
  for (std::size_t c = 0; c < 18; ++c) {
    all18[c] = c;
  }

  // Forward vs reverse scan / cold-start invariance at crossing_delta (reuse last_loc_rot!).
  SmoothPnoCcsdOptions fopts = opts;
  fopts.compute_forces = true;
  const auto r_cold = compute_smooth_pno_ccsd_cpu(obs_c, aux_c, fopts);
  {
    fopts.initial_localization_rotation = last_loc_rot;
    const auto r_rev = compute_smooth_pno_ccsd_cpu(obs_c, aux_c, fopts);
    require(std::abs(r_cold.total_energy - r_rev.total_energy) < 1.0e-10,
            "Water dimer cold-start vs reverse-scan energy mismatch");
    double max_f = 0.0;
    for (std::size_t c = 0; c < 18; ++c) {
      update_max_finite_diff(max_f, r_cold.total_forces[c], r_rev.total_forces[c],
                             "water-dimer reverse-scan");
    }
    require(max_f < 1.0e-9, "Water dimer cold-start vs reverse-scan force mismatch");
  }

  // Compare energies of the 4 controls at crossing_delta.
  {
    for (const auto& [name, mode] : std::vector<std::pair<const char*, SmoothPnoMode>>{
             {"FullCanonical", SmoothPnoMode::FullCanonical},
             {"HardPnoMp2Recovery", SmoothPnoMode::HardPnoMp2Recovery},
             {"StepWeight", SmoothPnoMode::StepWeight},
         }) {
      SmoothPnoCcsdOptions mopts = opts;
      mopts.mode = mode;
      const auto mr = compute_smooth_pno_ccsd_cpu(obs_c, aux_c, mopts);
      std::cout << "[INFO] Water dimer mode=" << name << " E_tot=" << std::defaultfloat
                << std::setprecision(12) << mr.total_energy << " E_corr=" << mr.corr_energy
                << " iters=" << mr.ccsd_iterations << "\n";
      if (mode == SmoothPnoMode::FullCanonical && std::abs(crossing_delta + 0.04) < 1.0e-9) {
        // Independent PySCF dfccsd.RCCSD(cc-pvdz / cc-pvdz-ri) oracle at delta_OO = -0.04 A.
        constexpr double kPyscfWaterDimerTot = -152.493546626276;
        require(std::abs(mr.total_energy - kPyscfWaterDimerTot) < 1.0e-9,
                "Water dimer FullCanonical energy mismatch vs independent PySCF dfccsd.RCCSD");
      }
    }
    std::cout << "[INFO] Water dimer mode=SmoothQuintic E_tot=" << std::defaultfloat
              << std::setprecision(12) << r_cold.total_energy << " E_corr=" << r_cold.corr_energy
              << " iters=(" << r_cold.ccsd_iterations << "," << r_cold.lambda_iterations << ")\n";
  }

  // Verify one-sided force continuity across BOTH band edges (n_lo and n_hi) on H2O-small
  // by bracketing an exact pair occupation eigenvalue n* with tiny +/- delta shifts of the window
  // (and geometry step approach along bond stretch).
  {
    const auto [obs_h, aux_h] = build_system_pair(make_h2o_asymmetric_atoms(), false);
    SmoothPnoCcsdOptions base_opts{};
    base_opts.mode = SmoothPnoMode::SmoothQuintic;
    base_opts.n_lo = 1.0e-5;
    base_opts.n_hi = 2.0e-3;
    const auto probe_h = compute_smooth_pno_ccsd_cpu(obs_h, aux_h, base_opts);
    // Pick an interior occupation n_star from pair_diagnostics and place band edge right at n_star.
    double n_star = 0.0;
    for (const auto& pd : probe_h.pair_diagnostics) {
      for (double n : pd.occupations) {
        if (n > 2.0e-4 && n < 1.5e-3) {
          n_star = n;
          break;
        }
      }
      if (n_star > 0.0) break;
    }
    require(n_star > 0.0, "Failed to locate test occupation for band-edge continuity check");
    auto check_edge = [&](const char* edge_label, double n_lo_edge, double n_hi_edge) {
      SmoothPnoCcsdOptions eopts = base_opts;
      eopts.n_lo = n_lo_edge;
      eopts.n_hi = n_hi_edge;
      eopts.compute_forces = true;
      const double eps_geom = 1.0e-6;
      auto eval_shift = [&](double delta) {
        System o = obs_h, a = aux_h;
        shift_coord(o, 3, delta);
        shift_coord(a, 3, delta);
        return compute_smooth_pno_ccsd_cpu(o, a, eopts);
      };
      const auto rm = eval_shift(-eps_geom);
      const auto rp = eval_shift(+eps_geom);
      const auto rm2 = eval_shift(-2.0 * eps_geom);
      const auto rp2 = eval_shift(+2.0 * eps_geom);
      double max_fjump = 0.0;
      double max_extrap_fjump = 0.0;
      for (std::size_t c = 0; c < 9; ++c) {
        update_max_finite_diff(max_fjump, rp.total_forces[c], rm.total_forces[c],
                               "band-edge continuity");
        const double f_left_lim = 2.0 * rm.total_forces[c] - rm2.total_forces[c];
        const double f_right_lim = 2.0 * rp.total_forces[c] - rp2.total_forces[c];
        update_max_finite_diff(max_extrap_fjump, f_right_lim, f_left_lim,
                               "band-edge extrapolated continuity");
      }
      const double ejump = std::abs(rp.total_energy - rm.total_energy);
      std::cout << "[INFO] Band-edge one-sided continuity (" << edge_label
                << ", +/-1e-6 bohr): dE=" << std::scientific << std::setprecision(3) << ejump
                << " raw_dF=" << max_fjump << " extrap_dF=" << max_extrap_fjump << " Eh/bohr"
                << std::defaultfloat << "\n";
      require(max_fjump < 1.0e-6, std::string("Raw force jump across ") + edge_label + " >= 1e-6");
      require(max_extrap_fjump < 1.0e-6,
              std::string("Extrapolated force jump across ") + edge_label + " >= 1e-6");
    };
    check_edge("n_lo", n_star, n_star * 2.0);
    check_edge("n_hi", n_star * 0.5, n_star);
  }

  // Check representative cross-monomer Cartesian coordinates by default (central 2-point FD keeps
  // CTest well under CI runners' CPU budgets); set GENERATIVEQC_SMOOTH_DLPNO_FULL_18_FD=1 to run
  // 4-point Richardson FD across all 18 Cartesian coordinates.
  const std::vector<std::size_t> fd_coords = full_18 ? all18 : std::vector<std::size_t>{0, 14};
  double max_hf = 0.0, max_corr = 0.0, max_tot = 0.0;
  for (std::size_t c : fd_coords) {
    if (full_18) {
      const auto fd = richardson_fd_force(obs_c, aux_c, c, 4.0e-4, opts);
      update_max_finite_diff(max_hf, r_cold.hf_forces[c], fd.hf, "water-dimer(hf)");
      update_max_finite_diff(max_corr, r_cold.corr_forces[c], fd.corr, "water-dimer(corr)");
      update_max_finite_diff(max_tot, r_cold.total_forces[c], fd.total, "water-dimer(total)");
    } else {
      constexpr double h = 2.0e-4;
      System op = obs_c, ap = aux_c, om = obs_c, am = aux_c;
      shift_coord(op, c, +h);
      shift_coord(ap, c, +h);
      shift_coord(om, c, -h);
      shift_coord(am, c, -h);
      const auto rp = compute_smooth_pno_ccsd_cpu(op, ap, opts);
      const auto rm = compute_smooth_pno_ccsd_cpu(om, am, opts);
      const double f_hf = -(rp.hf_energy - rm.hf_energy) / (2.0 * h);
      const double f_corr = -(rp.corr_energy - rm.corr_energy) / (2.0 * h);
      const double f_tot = -(rp.total_energy - rm.total_energy) / (2.0 * h);
      update_max_finite_diff(max_hf, r_cold.hf_forces[c], f_hf, "water-dimer(hf)");
      update_max_finite_diff(max_corr, r_cold.corr_forces[c], f_corr, "water-dimer(corr)");
      update_max_finite_diff(max_tot, r_cold.total_forces[c], f_tot, "water-dimer(total)");
    }
  }
  std::cout << "[INFO] Water dimer cc-pVDZ SmoothQuintic ("
            << (full_18 ? "all 18 forces" : "cross-monomer FD") << ") fd_err(HF=" << std::scientific
            << std::setprecision(3) << max_hf << ", corr=" << max_corr << ", tot=" << max_tot
            << ") Eh/bohr" << std::defaultfloat << "\n";
  require(max_tot < 1.0e-6, "Water dimer SmoothQuintic FD force error >= 1e-6 Eh/bohr");
  std::cout << "[PASS] Water dimer cc-pVDZ PNO crossing & analytic forces (max_err="
            << std::scientific << std::setprecision(3) << max_tot << " Eh/bohr)"
            << std::defaultfloat << "\n";
}

void test_review_edge_cases() {
  // 1. Pipek-Mezey must escape a 45-degree stationary minimum on two orthonormal AOs.
  {
    System two_ao{};
    two_ao.atoms = {Atom{1, {0.0, 0.0, 0.0}}, Atom{1, {0.0, 0.0, 5.0}}};
    add_shell(two_ao, 0, 0, {{1.0, 1.0}});
    add_shell(two_ao, 1, 0, {{1.0, 1.0}});
    const std::vector<double> c_occ = {1.0, 0.0, 0.0, 1.0};
    const std::vector<double> overlap = {1.0, 0.0, 0.0, 1.0};
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const std::vector<double> rot45 = {inv_sqrt2, -inv_sqrt2, inv_sqrt2, inv_sqrt2};
    const auto pm = localize_pipek_mezey_mulliken(two_ao, c_occ, overlap, 2, 1.0e-12, 100, rot45);
    require(std::abs(pm.initial_objective - 1.0) < 1.0e-12,
            "Expected 45-degree initial PM objective of 1.0");
    require(std::abs(pm.objective - 2.0) < 1.0e-12,
            "Pipek-Mezey failed to escape 45-degree stationary minimum to objective 2.0");
  }

  // 2. Truncated DF metric spectral pullback: verify analytic HF + correlated forces match FD
  //    when auxiliary metric modes are discarded by metric_relative_threshold.
  {
    const auto [obs, aux] = build_system_pair(make_h2o_asymmetric_atoms(), false);
    SmoothPnoCcsdOptions opts{};
    opts.mode = SmoothPnoMode::SmoothQuintic;
    opts.n_lo = 1.0e-5;
    opts.n_hi = 2.0e-3;
    opts.metric_relative_threshold = 0.05;
    const double err =
        max_force_fd_error("H2O-small truncated-DF-metric SmoothQuintic", obs, aux, opts, {0, 4});
    require(err < 1.0e-7, "Truncated DF metric SmoothQuintic FD force error >= 1e-7");
  }

  // 3. Narrow custom PNO window (span << 1e-11): verify divided difference across edges matches FD.
  {
    const auto [obs, aux] = build_system_pair(make_h2o_asymmetric_atoms(), false);
    SmoothPnoCcsdOptions probe{};
    probe.mode = SmoothPnoMode::SmoothQuintic;
    probe.n_lo = 1.0e-5;
    probe.n_hi = 2.0e-3;
    const auto p = compute_smooth_pno_ccsd_cpu(obs, aux, probe);
    double n_mid = 0.0;
    for (const auto& pd : p.pair_diagnostics) {
      for (double n : pd.occupations) {
        if (n > 1.0e-6 && n < 1.0e-3) {
          n_mid = n;
          break;
        }
      }
      if (n_mid > 0.0) break;
    }
    require(n_mid > 0.0, "Failed to find interior occupation for narrow-window test");
    SmoothPnoCcsdOptions narrow{};
    narrow.mode = SmoothPnoMode::SmoothQuintic;
    narrow.n_lo = n_mid * 0.5;
    narrow.n_hi = narrow.n_lo + 1.0e-13;
    const double err =
        max_force_fd_error("H2O-small narrow-window SmoothQuintic", obs, aux, narrow, {0});
    require(err < 1.0e-7, "Narrow-window SmoothQuintic FD force error >= 1e-7");
  }
  std::cout << "[PASS] Review edge cases (PM saddle escape, truncated DF metric, narrow window)\n";
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_aot_parity() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count <= 0) {
    std::cout << "[SKIP] No visible CUDA device; skipping GPU AOT parity check\n";
    return;
  }
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate failed");
  require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
  require(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) == CUBLAS_STATUS_SUCCESS,
          "cublasSetPointerMode failed");
  require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream failed");
  double err = 0.0;
  try {
    err = generativeqc::local_cc::verify_smooth_pno_cuda_kernels_device(handle, stream, 12);
  } catch (...) {
    (void)cublasDestroy(handle);
    (void)cudaStreamDestroy(stream);
    throw;
  }
  (void)cublasDestroy(handle);
  (void)cudaStreamDestroy(stream);
  std::cout << "[INFO] CUDA smooth PNO AOT max discrepancy vs CPU=" << err << "\n";
  require(err < 1.0e-12, "CUDA smooth PNO AOT parity exceeded 1e-12");
  std::cout << "[PASS] CUDA smooth PNO AOT parity on GPU\n";
}
#endif

}  // namespace

int main() {
  std::cout << std::unitbuf;
  try {
    test_smoothstep_properties();
    test_h2o_canonical_and_smooth_pno_forces();
    test_separated_fragments_size_consistency();
    test_water_dimer_cc_pvdz_crossing();
    test_review_edge_cases();
#if GENERATIVEQC_HAS_CUDA
    test_cuda_aot_parity();
#endif
    std::cout << "ALL PHASE 1 SMOOTH DLPNO TESTS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << "\n";
    return 1;
  }
}
