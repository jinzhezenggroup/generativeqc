#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/generativeqc.hpp"
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "posthf/smooth_dlpno_local_f12.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"

namespace {

using namespace generativeqc;
using namespace generativeqc::local_cc;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_smooth_dlpno_local_f12 failure: " + msg);
  }
}

void add_shell(core::System& sys, std::uint32_t atom, std::uint32_t l,
               const std::vector<std::pair<double, double>>& prims) {
  core::Shell sh{};
  sh.atom_index = atom;
  sh.angular_momentum = l;
  for (const auto& [e, c] : prims) {
    sh.primitives.push_back(core::Primitive{e, c});
  }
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
  require(molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "bundled obs validate failed: " + detail);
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
  require(molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "cabs validate failed: " + detail);
  return sys;
}

core::System build_aux_system(const std::vector<core::Atom>& atoms, double scale = 1.0) {
  core::System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t idx = 0; idx < atoms.size(); ++idx) {
    if (atoms[idx].atomic_number == 8) {
      add_shell(sys, idx, 0, {{38.0 * scale, 1.0}});
      add_shell(sys, idx, 0, {{9.5 * scale, 1.0}});
      add_shell(sys, idx, 0, {{2.4 * scale, 1.0}});
      add_shell(sys, idx, 0, {{0.62 * scale, 1.0}});
      add_shell(sys, idx, 1, {{7.5 * scale, 1.0}});
      add_shell(sys, idx, 1, {{1.9 * scale, 1.0}});
      add_shell(sys, idx, 1, {{0.48 * scale, 1.0}});
      add_shell(sys, idx, 2, {{3.2 * scale, 1.0}});
      add_shell(sys, idx, 2, {{0.85 * scale, 1.0}});
    } else if (atoms[idx].atomic_number == 1) {
      add_shell(sys, idx, 0, {{4.2 * scale, 1.0}});
      add_shell(sys, idx, 0, {{1.05 * scale, 1.0}});
      add_shell(sys, idx, 0, {{0.26 * scale, 1.0}});
      add_shell(sys, idx, 1, {{1.45 * scale, 1.0}});
      add_shell(sys, idx, 1, {{0.42 * scale, 1.0}});
      add_shell(sys, idx, 2, {{1.05 * scale, 1.0}});
    }
  }
  std::string detail;
  require(molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "aux validate failed: " + detail);
  return sys;
}

std::vector<core::Atom> make_asymmetric_h2o() {
  return {
      core::Atom{8, {0.0, 0.0, 0.0}},
      core::Atom{1, {1.48, 0.0, 1.12}},
      core::Atom{1, {-1.39, 0.25, 1.24}},
  };
}

std::vector<core::Atom> shift_coord(const std::vector<core::Atom>& atoms, std::size_t coord,
                                    double delta) {
  auto out = atoms;
  out[coord / 3].position[coord % 3] += delta;
  return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch in max_abs_diff");
  double m = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    m = std::max(m, std::abs(a[k] - b[k]));
  }
  return m;
}

/** Test 1 (#3605 §6.6): All-one full-support RHF recovery of canonical molecular DF-MP2-F12/3C(FIX)
 * (energy + force, distinct JK & corr fits) and ordinary MP2 limit when enable_f12 == false. */
void test_mp2_f12_full_support_and_ordinary_limit() {
  std::cout
      << "[Test 1] #3605 §6.6 Pair-Local MP2-F12 all-one recovery & enable_f12=false limit...\n";
  const auto atoms = make_asymmetric_h2o();
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto cabs = build_compact_cabs(atoms);
  const auto corr_aux = build_aux_system(atoms, 1.0);
  const auto jk_aux = build_aux_system(atoms, 1.15);

  f12::MolecularDfMp2F12Options ref_opts{};
  ref_opts.slater_beta = 1.0;
  ref_opts.df_jk_aux_system = &jk_aux;
  ref_opts.compute_forces = true;
  ref_opts.n_frozen_core = 1;
  const auto ref = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, corr_aux, ref_opts);

  SmoothPairLocalF12Options loc_opts{};
  loc_opts.slater_beta = 1.0;
  loc_opts.df_jk_aux_system = &jk_aux;
  loc_opts.compute_forces = true;
  loc_opts.n_frozen_core = 1;
  loc_opts.enable_f12 = true;
  loc_opts.include_ccsd = false;
  loc_opts.localize_occupied = false;
  const auto loc = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, loc_opts);

  const double de_hf = std::abs(loc.hf_energy - ref.hf_energy);
  const double de_cabs = std::abs(loc.cabs_singles_energy - ref.cabs_singles_energy);
  const double de_mp2 = std::abs(loc.mp2_ordinary_energy - ref.mp2_ordinary_energy);
  const double de_f12 = std::abs(loc.mp2_f12_correction_energy - ref.f12_correction_energy);
  const double df_hf = max_abs_diff(loc.hf_forces, ref.hf_forces);
  const double df_cabs = max_abs_diff(loc.cabs_singles_forces, ref.cabs_singles_forces);
  const double df_mp2 = max_abs_diff(loc.mp2_ordinary_forces, ref.mp2_ordinary_forces);
  const double df_f12 = max_abs_diff(loc.mp2_f12_correction_forces, ref.f12_correction_forces);

  std::cout << std::scientific << std::setprecision(3)
            << "  Full-support MP2-F12 parity (distinct JK/corr, frz=1): "
            << "dE(HF=" << de_hf << ", CABS=" << de_cabs << ", MP2=" << de_mp2 << ", F12=" << de_f12
            << ") | dF(HF=" << df_hf << ", CABS=" << df_cabs << ", MP2=" << df_mp2
            << ", F12=" << df_f12 << ") Eh/bohr\n";
  require(loc.separate_jk_fit, "expected separate_jk_fit == true");
  require(loc.method_identity == "pair_local_mp2_f12_3c_fix", "unexpected method identity");
  require(std::abs(loc.mp2_f12_correction_energy) > 1.0e-3, "expected nonzero F12 correction");
  require(de_hf < 1.0e-12 && de_cabs < 1.0e-12 && de_mp2 < 1.0e-12 && de_f12 < 1.0e-12,
          "full-support MP2-F12 energy recovery exceeded 1e-12 Eh");
  require(df_hf < 1.0e-10 && df_cabs < 1.0e-10 && df_mp2 < 1.0e-10 && df_f12 < 1.0e-10,
          "full-support MP2-F12 force recovery exceeded 1e-10 Eh/bohr");

  // Switch F12 off: CABS singles and F12 correction must vanish identically, leaving ordinary MP2.
  SmoothPairLocalF12Options off_opts = loc_opts;
  off_opts.enable_f12 = false;
  const auto off = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, off_opts);
  const double df_off_mp2 = max_abs_diff(off.local_mp2_f12_forces, ref.mp2_ordinary_forces);
  double max_f12_f = 0.0;
  for (double v : off.mp2_f12_correction_forces) max_f12_f = std::max(max_f12_f, std::abs(v));
  std::cout << "  enable_f12=false limit: E_cabs=" << off.cabs_singles_energy
            << " E_f12=" << off.mp2_f12_correction_energy << " max|F_f12|=" << max_f12_f
            << " |dE_mp2|=" << std::abs(off.local_mp2_f12_energy - ref.mp2_ordinary_energy)
            << " |dF_mp2|=" << df_off_mp2 << "\n";
  require(!off.f12_active, "expected f12_active == false");
  require(off.cabs_singles_energy == 0.0 && off.mp2_f12_correction_energy == 0.0,
          "F12/CABS energies must vanish when enable_f12=false");
  require(max_f12_f == 0.0, "F12 correction force must vanish when enable_f12=false");
  require(std::abs(off.local_mp2_f12_energy - ref.mp2_ordinary_energy) < 1.0e-12,
          "enable_f12=false MP2 energy mismatch");
  require(df_off_mp2 < 1.0e-10, "enable_f12=false MP2 force mismatch");
}

/** Test 2 (#3605 §6.6): Finite local domain Pair-Local MP2-F12/3C(FIX) directional FD with
 * distinct JK/corr fits, Pipek-Mezey localization, moving pair weights, local fitting, moving
 * basis-invariant local CABS+ projector, and smooth PNOs. */
void test_mp2_f12_finite_local_domain_fd() {
  std::cout << "[Test 2] #3605 §6.6 Finite local domain MP2-F12/3C(FIX) directional FD...\n";
  const auto atoms = make_asymmetric_h2o();
  const std::size_t coord = 3;  // H1 x-displacement (asymmetric nonzero force)
  const double h = 1.0e-4;

  auto run_at = [&](const std::vector<core::Atom>& geom, bool with_forces) {
    const auto obs = build_bundled_obs(geom, "6-31G");
    const auto cabs = build_compact_cabs(geom);
    const auto corr_aux = build_aux_system(geom, 1.0);
    const auto jk_aux = build_aux_system(geom, 1.15);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.df_jk_aux_system = &jk_aux;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = false;
    opts.compute_forces = with_forces;
    opts.localize_occupied = true;
    opts.enable_pair_screening = true;
    opts.pair_lo = 0.05;
    opts.pair_hi = 0.65;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.05;
    opts.fit_hi = 0.55;
    opts.fit_gamma = 1.0;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 0.05;
    opts.cabs_hi = 0.55;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    return compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, opts);
  };

  const auto r0 = run_at(atoms, true);
  const auto rp = run_at(shift_coord(atoms, coord, +h), false);
  const auto rm = run_at(shift_coord(atoms, coord, -h), false);

  auto fd = [&](double ep, double em) { return -(ep - em) / (2.0 * h); };
  const double err_hf = std::abs(r0.hf_forces[coord] - fd(rp.hf_energy, rm.hf_energy));
  const double err_cabs =
      std::abs(r0.cabs_singles_forces[coord] - fd(rp.cabs_singles_energy, rm.cabs_singles_energy));
  const double err_mp2 =
      std::abs(r0.mp2_ordinary_forces[coord] - fd(rp.mp2_ordinary_energy, rm.mp2_ordinary_energy));
  const double err_f12 = std::abs(r0.mp2_f12_correction_forces[coord] -
                                  fd(rp.mp2_f12_correction_energy, rm.mp2_f12_correction_energy));
  const double err_tot = std::abs(r0.total_forces[coord] - fd(rp.total_energy, rm.total_energy));

  std::cout << std::scientific << std::setprecision(3)
            << "  Finite-domain MP2-F12 (mean w_pair=" << r0.mean_pair_weight
            << ", fit_rank=" << r0.mean_local_fit_rank << "/" << r0.n_aux
            << ", cabs_rank=" << r0.mean_local_cabs_rank << "/" << r0.n_cabs
            << ", pno_rank=" << r0.mean_pno_rank << "/" << r0.n_vir
            << ", cpl_res=" << r0.cpl_residual_norm
            << "): F_f12=" << r0.mp2_f12_correction_forces[coord] << " | FD_err(HF=" << err_hf
            << ", CABS=" << err_cabs << ", MP2=" << err_mp2 << ", F12=" << err_f12
            << ", TOT=" << err_tot << ") Eh/bohr\n";
  require(
      r0.mean_pair_weight < 0.99 && r0.mean_local_fit_rank < static_cast<double>(r0.n_aux) - 0.5,
      "expected genuinely active partial pair & local-fit domains");
  require(r0.mean_local_cabs_rank < static_cast<double>(r0.n_cabs) - 0.2,
          "expected genuinely active partial local CABS+ domain");
  require(r0.mean_pno_rank < static_cast<double>(r0.n_vir) - 0.2,
          "expected genuinely active partial PNO domain");
  require(std::abs(r0.mp2_f12_correction_energy) > 1.0e-3 &&
              std::abs(r0.mp2_f12_correction_forces[coord]) > 1.0e-4,
          "expected nonzero finite-domain F12 energy and force");
  require(err_hf < 1.0e-6 && err_cabs < 1.0e-6 && err_mp2 < 1.0e-6 && err_f12 < 1.0e-6 &&
              err_tot < 1.0e-6,
          "finite-domain MP2-F12 FD error exceeded 1e-6 Eh/bohr");
}

/** Test 3 (#3605 §6.7): Local CCSD-F12b three physical limits:
 * (a) CC-off vanishes high-order E & F while preserving local MP2-F12;
 * (b) Full-support unit weights recover canonical DF-CCSD-F12b E & F (distinct JK/corr);
 * (c) Partial-weight finite-domain nonzero ΔE_local_CCSD-F12b directional FD < 1e-6 Eh/bohr. */
void test_local_ccsd_f12b_limits_and_fd() {
  std::cout << "[Test 3] #3605 §6.7 Local CCSD-F12b three limits & partial-weight FD...\n";
  const auto atoms = make_asymmetric_h2o();
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto cabs = build_compact_cabs(atoms);
  const auto corr_aux = build_aux_system(atoms, 1.0);
  const auto jk_aux = build_aux_system(atoms, 1.15);

  // (a) CC-off check: delta_local_ccsd_f12b E & F vanish, MP2-F12 survives.
  SmoothPairLocalF12Options off_opts{};
  off_opts.slater_beta = 1.0;
  off_opts.df_jk_aux_system = &jk_aux;
  off_opts.n_frozen_core = 1;
  off_opts.enable_f12 = true;
  off_opts.include_ccsd = false;
  off_opts.compute_forces = true;
  const auto r_off = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, off_opts);
  double max_dcc_f = 0.0;
  for (double v : r_off.delta_local_ccsd_f12b_forces) max_dcc_f = std::max(max_dcc_f, std::abs(v));
  require(r_off.delta_local_ccsd_f12b_energy == 0.0 && max_dcc_f == 0.0,
          "CC-off high-order energy/force must vanish identically");
  require(std::abs(r_off.local_mp2_f12_energy) > 1.0e-2,
          "CC-off must preserve local MP2-F12 energy");

  // (b) Full-support unit-weight recovery of canonical compute_molecular_df_ccsd_f12b_cpu.
  f12::MolecularDfCcsdF12Options can_opts{};
  can_opts.mp2_f12.slater_beta = 1.0;
  can_opts.mp2_f12.df_jk_aux_system = &jk_aux;
  can_opts.mp2_f12.n_frozen_core = 1;
  can_opts.mp2_f12.compute_forces = true;
  can_opts.enable_f12 = true;
  const auto can = f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, corr_aux, can_opts);

  SmoothPairLocalF12Options full_opts = off_opts;
  full_opts.include_ccsd = true;
  const auto full = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, full_opts);
  const double de_dcc = std::abs(full.delta_local_ccsd_f12b_energy - can.delta_ccsd_f12b_energy);
  const double de_tot = std::abs(full.total_energy - can.total_energy);
  const double df_dcc = max_abs_diff(full.delta_local_ccsd_f12b_forces, can.delta_ccsd_f12b_forces);
  const double df_tot = max_abs_diff(full.total_forces, can.total_forces);
  std::cout << std::scientific << std::setprecision(3)
            << "  Full-support CCSD-F12b recovery (distinct JK/corr, frz=1): "
            << "dE(dCC=" << de_dcc << ", TOT=" << de_tot << ") | dF(dCC=" << df_dcc
            << ", TOT=" << df_tot << ") Eh/bohr\n";
  require(full.method_identity == "pair_local_ccsd_f12b_3c_fix", "unexpected CC method identity");
  require(de_dcc < 1.0e-10 && de_tot < 1.0e-10, "full-support CCSD-F12b energy mismatch");
  require(df_dcc < 1.0e-8 && df_tot < 1.0e-8, "full-support CCSD-F12b force mismatch");

  // (c) Partial-weight finite-domain nonzero ΔE_local_CCSD-F12b directional FD.
  const std::size_t coord = 3;
  const double h = 1.0e-4;
  auto run_cc = [&](const std::vector<core::Atom>& geom, bool with_forces) {
    const auto g_obs = build_bundled_obs(geom, "6-31G");
    const auto g_cabs = build_compact_cabs(geom);
    const auto g_corr = build_aux_system(geom, 1.0);
    const auto g_jk = build_aux_system(geom, 1.15);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.df_jk_aux_system = &g_jk;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = with_forces;
    opts.localize_occupied = true;
    opts.enable_pair_screening = true;
    opts.pair_lo = 0.05;
    opts.pair_hi = 0.65;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.05;
    opts.fit_hi = 0.55;
    opts.fit_gamma = 1.0;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 0.05;
    opts.cabs_hi = 0.55;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    return compute_smooth_pair_local_f12_cpu(g_obs, g_cabs, g_corr, opts);
  };
  const auto c0 = run_cc(atoms, true);
  const auto cp = run_cc(shift_coord(atoms, coord, +h), false);
  const auto cm = run_cc(shift_coord(atoms, coord, -h), false);
  auto fd = [&](double ep, double em) { return -(ep - em) / (2.0 * h); };
  const double err_mp2f12 = std::abs(c0.local_mp2_f12_forces[coord] -
                                     fd(cp.local_mp2_f12_energy, cm.local_mp2_f12_energy));
  const double err_dcc =
      std::abs(c0.delta_local_ccsd_f12b_forces[coord] -
               fd(cp.delta_local_ccsd_f12b_energy, cm.delta_local_ccsd_f12b_energy));
  const double err_tot = std::abs(c0.total_forces[coord] - fd(cp.total_energy, cm.total_energy));
  std::cout << "  Partial-weight CCSD-F12b (cc_it=" << c0.ccsd_iterations
            << ", lam_it=" << c0.lambda_iterations << "): dCC_E=" << c0.delta_local_ccsd_f12b_energy
            << " dCC_F=" << c0.delta_local_ccsd_f12b_forces[coord]
            << " | FD_err(MP2F12=" << err_mp2f12 << ", dCC=" << err_dcc << ", TOT=" << err_tot
            << ") Eh/bohr\n";
  require(std::abs(c0.delta_local_ccsd_f12b_energy) > 1.0e-4 &&
              std::abs(c0.delta_local_ccsd_f12b_forces[coord]) > 1.0e-4,
          "expected nonzero partial-weight ΔCCSD-F12b energy and force");
  require(err_mp2f12 < 1.0e-6 && err_dcc < 1.0e-6 && err_tot < 1.0e-6,
          "partial-weight CCSD-F12b FD error exceeded 1e-6 Eh/bohr");
}

/** Test 4 (#3605 §6.7): Two-cardinal native public P4 focal reconstruction (E-only and E+F),
 * distinct provenance vs hybrid mode, matched two-sided local ΔCV (core counted once), and ΔSR. */
void test_public_p4_two_cardinal_pair_local_f12() {
  std::cout << "[Test 4] #3605 §6.7 Public P4 two-cardinal pair-local F12b + local ΔCV + ΔSR...\n";
  const auto atoms = make_asymmetric_h2o();
  const std::size_t coord = 3;
  const double h = 1.0e-4;

  auto build_p4_req = [&](const std::vector<core::Atom>& geom, bool pair_local, bool with_forces,
                          bool with_local_cv) {
    f12::F12FocalRequest req{};
    req.primary_slot.obs_system = build_bundled_obs(geom, "STO-3G");
    req.primary_slot.cabs_system = build_compact_cabs(geom);
    req.primary_slot.df_aux_system = build_aux_system(geom, 1.0);
    req.primary_slot.cardinal = 2;
    req.primary_slot.slater_beta = 0.9;

    f12::F12BasisSlot hi{};
    hi.obs_system = build_bundled_obs(geom, "6-31G");
    hi.cabs_system = build_compact_cabs(geom);
    hi.df_aux_system = build_aux_system(geom, 1.0);
    hi.cardinal = 3;
    hi.slater_beta = 1.0;
    req.high_cardinal_slot = hi;

    f12::F12BasisSlot cc_slot = hi;
    cc_slot.cardinal = 2;
    req.ccsd_slot = cc_slot;
    req.ccsd_enable_f12 = true;
    req.n_frozen_core = 1;
    req.compute_forces = with_forces;
    req.enforce_internal_stability = false;
    req.cross_basis_warm_start = true;

    f12::F12AdditiveSlot cv{};
    cv.obs_system = build_bundled_obs(geom, "6-31G");
    cv.df_aux_system = build_aux_system(geom, 1.0);
    cv.options.n_frozen_cv = 0;
    cv.options.n_frozen_valence = 1;
    req.delta_cv_slot = cv;

    f12::F12AdditiveSlot sr{};
    sr.obs_system = build_bundled_obs(geom, "STO-3G");
    sr.df_aux_system = build_aux_system(geom, 1.0);
    sr.options.n_frozen_valence = 1;
    req.delta_sr_slot = sr;

    req.smooth_dlpno.enabled = true;
    req.smooth_dlpno.use_pair_local_f12 = pair_local;
    req.smooth_dlpno.use_local_delta_cv = with_local_cv;
    req.smooth_dlpno.localize_occupied = true;
    req.smooth_dlpno.enable_pair_screening = true;
    req.smooth_dlpno.pair_lo = 0.05;
    req.smooth_dlpno.pair_hi = 0.65;
    req.smooth_dlpno.enable_local_fitting = true;
    req.smooth_dlpno.fit_lo = 0.05;
    req.smooth_dlpno.fit_hi = 0.55;
    req.smooth_dlpno.fit_gamma = 1.0;
    req.smooth_dlpno.enable_local_cabs = pair_local;
    req.smooth_dlpno.cabs_lo = 0.05;
    req.smooth_dlpno.cabs_hi = 0.55;
    req.smooth_dlpno.pno_n_lo = 1.0e-4;
    req.smooth_dlpno.pno_n_hi = 1.0e-2;
    return req;
  };

  // Verify #3602/#3621 §3a frozen-core contract: COUNT(0) on an additive slot inherits primary
  // frozen core, while an explicit nonzero mismatch throws std::invalid_argument.
  {
    auto inherit_req = build_p4_req(atoms, true, false, true);
    inherit_req.delta_cv_slot->options.n_frozen_valence = 0;
    const auto inherit_res = f12::execute_f12_focal_cpu(inherit_req);
    const auto explicit_res = f12::execute_f12_focal_cpu(build_p4_req(atoms, true, false, true));
    require(std::abs(inherit_res.total_energy - explicit_res.total_energy) < 1.0e-12,
            "COUNT(0) additive delta_cv slot must inherit primary frozen core");

    auto bad_req = build_p4_req(atoms, true, false, true);
    bad_req.delta_cv_slot->options.n_frozen_valence = 2;
    bool threw = false;
    try {
      (void)f12::execute_f12_focal_cpu(bad_req);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "mismatched nonzero delta_cv n_frozen_valence must throw std::invalid_argument");
  }

  const auto res_f = f12::execute_f12_focal_cpu(build_p4_req(atoms, true, true, true));
  const auto res_e = f12::execute_f12_focal_cpu(build_p4_req(atoms, true, false, true));
  const auto res_hyb = f12::execute_f12_focal_cpu(build_p4_req(atoms, false, false, false));

  require(
      res_f.used_smooth_dlpno && res_f.is_pair_local_f12 && !res_f.is_hybrid_f12_conventional_cc,
      "pair-local P4 provenance flags mismatch");
  require(res_f.used_local_delta_cv, "expected used_local_delta_cv == true");
  require(res_f.smooth_f12_method_identity == "pair_local_ccsd_f12b_3c_fix",
          "unexpected pair-local P4 method identity");
  require(res_hyb.used_smooth_dlpno && res_hyb.is_hybrid_f12_conventional_cc &&
              !res_hyb.is_pair_local_f12,
          "hybrid P4 provenance flags must remain distinct from pair-local");
  require(std::abs(res_f.total_energy - res_e.total_energy) < 1.0e-12,
          "P4 E-only vs E+F energy mismatch");
  require(std::abs(res_f.delta_cv_energy) > 1.0e-5, "expected nonzero local ΔCV energy");
  require(std::abs(res_f.delta_sr_energy) > 1.0e-5, "expected nonzero ΔSR energy");

  // Reconstruct weighted energy and force sums directly from component records.
  double recon_e = 0.0;
  std::vector<double> recon_f(atoms.size() * 3, 0.0);
  bool saw_local_cv = false;
  for (const auto& comp : res_f.components) {
    recon_e += comp.weight * comp.energy;
    require(comp.forces.size() == recon_f.size(), "component force size mismatch");
    for (std::size_t c = 0; c < recon_f.size(); ++c) recon_f[c] += comp.weight * comp.forces[c];
    if (comp.name == "delta_cv_local") saw_local_cv = true;
  }
  require(saw_local_cv, "expected delta_cv_local component record");
  require(std::abs(recon_e - res_f.total_energy) < 1.0e-13, "weighted component energy mismatch");
  require(max_abs_diff(recon_f, res_f.total_forces) < 1.0e-13, "weighted component force mismatch");

  // Directional E-only FD verification of the full two-cardinal public P4 total + local ΔCV force.
  const auto rp =
      f12::execute_f12_focal_cpu(build_p4_req(shift_coord(atoms, coord, +h), true, false, true));
  const auto rm =
      f12::execute_f12_focal_cpu(build_p4_req(shift_coord(atoms, coord, -h), true, false, true));
  const double fd_tot = -(rp.total_energy - rm.total_energy) / (2.0 * h);
  const double fd_cv = -(rp.delta_cv_energy - rm.delta_cv_energy) / (2.0 * h);
  double ana_cv_f = 0.0;
  for (const auto& comp : res_f.components) {
    if (comp.name == "delta_cv_local") ana_cv_f = comp.forces[coord];
  }
  const double err_tot = std::abs(res_f.total_forces[coord] - fd_tot);
  const double err_cv = std::abs(ana_cv_f - fd_cv);
  std::cout << std::scientific << std::setprecision(3) << "  Two-cardinal Public P4 ("
            << res_f.smooth_f12_method_identity << "): E_tot=" << res_f.total_energy
            << " dCV=" << res_f.delta_cv_energy << " dSR=" << res_f.delta_sr_energy
            << " | FD_err(TOT=" << err_tot << ", local_dCV=" << err_cv << ") Eh/bohr\n";
  require(err_tot < 1.0e-6 && err_cv < 1.0e-6,
          "two-cardinal public P4 directional FD error exceeded 1e-6 Eh/bohr");
}

/** Test 5 (#3621 §4): Multi-unit AO-factorized compressed-RI (d < n_orb on occ/vir/cabs)
 * directional FD for both Pair-Local MP2-F12 and Sparse PNO CCSD-F12b + BLAS-GEMM LMP2. */
void test_ao_factorized_compressed_ri_trimer_fd() {
  std::cout << "[Test 5] #3621 §4 AO-factorized compressed-RI (H2O)3 directional FD...\n";
  // Non-planar asymmetric water trimer (breaks C_s mirror-plane and outer-monomer reflection
  // degeneracies so Pipek-Mezey has a strictly well-conditioned Hessian under every eigensolver).
  const std::vector<core::Atom> atoms = {
      core::Atom{8, {0.00, 0.00, 0.00}},    core::Atom{1, {1.46, 1.08, 0.18}},
      core::Atom{1, {-1.38, 1.19, -0.14}},  core::Atom{8, {5.75, 0.22, 0.35}},
      core::Atom{1, {7.12, -0.92, 0.56}},   core::Atom{1, {4.35, -0.84, 0.08}},
      core::Atom{8, {11.85, -0.18, -0.25}}, core::Atom{1, {13.29, 0.89, -0.05}},
      core::Atom{1, {10.44, 0.96, -0.52}},
  };
  const std::size_t coord = 9;  // central O x-coordinate
  const double h = 1.0e-4;
  auto run_trimer = [&](const std::vector<core::Atom>& geom, bool with_forces) {
    const auto g_obs = build_bundled_obs(geom, "6-31G");
    const auto g_cabs = build_compact_cabs(geom);
    const auto g_aux = build_aux_system(geom, 1.0);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 3;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = with_forces;
    opts.localize_occupied = true;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 1.0e-2;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-2;
    opts.fit_hi = 1.0e-1;
    opts.fit_gamma = 1.0;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 1.0e-2;
    opts.cabs_hi = 1.0e-1;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    return compute_smooth_pair_local_f12_cpu(g_obs, g_cabs, g_aux, opts);
  };
  const auto r0 = run_trimer(atoms, true);
  const auto rp = run_trimer(shift_coord(atoms, coord, +h), false);
  const auto rm = run_trimer(shift_coord(atoms, coord, -h), false);
  auto fd = [&](double ep, double em) { return -(ep - em) / (2.0 * h); };
  const double err_mp2 = std::abs(r0.local_mp2_f12_forces[coord] -
                                  fd(rp.local_mp2_f12_energy, rm.local_mp2_f12_energy));
  const double err_dcc =
      std::abs(r0.delta_local_ccsd_f12b_forces[coord] -
               fd(rp.delta_local_ccsd_f12b_energy, rm.delta_local_ccsd_f12b_energy));
  const double err_tot = std::abs(r0.total_forces[coord] - fd(rp.total_energy, rm.total_energy));
  std::cout << std::scientific << std::setprecision(3)
            << "  (H2O)3 AO-factorized compressed-RI: E_mp2f12=" << r0.local_mp2_f12_energy
            << " E_dCC=" << r0.delta_local_ccsd_f12b_energy << " | FD_err(MP2F12=" << err_mp2
            << ", dCC=" << err_dcc << ", TOT=" << err_tot << ") Eh/bohr\n";
  require(err_mp2 < 1.0e-6 && err_dcc < 1.0e-6 && err_tot < 1.0e-6,
          "AO-factorized compressed-RI (H2O)3 directional FD error exceeded 1e-6 Eh/bohr");
}

#if GENERATIVEQC_HAS_CUDA
/** Test 6 (#3621 §5): End-to-end CUDA acceleration & public focal device dispatch qualification:
 *  (a) RHF P4 H2O two-cardinal pair-local E+F CPU-vs-GPU parity (<1e-11 Eh, <1e-10 Eh/bohr),
 *      exact per-stage & per-component execution_backends, and GPU 4-point Richardson FD (<1e-8);
 *  (b) Dedicated nonzero GPU parity + 4-point Richardson FD for delta_cv_local, canonical delta_cv,
 *      and delta_sr;
 *  (c) Compressed-RI (H2O)3 sparse PNO CCSD-F12b E+F CPU-vs-GPU parity;
 *  (d) Explicit device_memory_budget_bytes fail-closed enforcement and bounded-budget parity. */
void test_cuda_pair_local_f12_and_focal_parity_fd_and_budget() {
  std::cout << "[Test 6] #3621 §5 End-to-end CUDA Pair-Local F12 & Public P4 Focal parity, FD & "
               "budget...\n";
  const auto atoms = make_asymmetric_h2o();
  const std::size_t coord = 4;  // H1 y-coordinate
  const double h1 = 2.0e-4;
  const double h2 = 1.0e-4;

  auto build_p4_req = [&](const std::vector<core::Atom>& geom, bool with_forces, bool with_local_cv,
                          bool with_sr) {
    f12::F12FocalRequest req{};
    req.primary_slot.obs_system = build_bundled_obs(geom, "STO-3G");
    req.primary_slot.cabs_system = build_compact_cabs(geom);
    req.primary_slot.df_aux_system = build_aux_system(geom, 1.0);
    req.primary_slot.cardinal = 2;
    req.primary_slot.slater_beta = 0.9;

    f12::F12BasisSlot hi{};
    hi.obs_system = build_bundled_obs(geom, "6-31G");
    hi.cabs_system = build_compact_cabs(geom);
    hi.df_aux_system = build_aux_system(geom, 1.0);
    hi.cardinal = 3;
    hi.slater_beta = 1.0;
    req.high_cardinal_slot = hi;

    f12::F12BasisSlot cc_slot = hi;
    cc_slot.cardinal = 2;
    req.ccsd_slot = cc_slot;
    req.ccsd_enable_f12 = true;
    req.n_frozen_core = 1;
    req.compute_forces = with_forces;
    req.enforce_internal_stability = false;
    req.cross_basis_warm_start = true;

    f12::F12AdditiveSlot cv{};
    cv.obs_system = build_bundled_obs(geom, "6-31G");
    cv.df_aux_system = build_aux_system(geom, 1.0);
    cv.options.n_frozen_cv = 0;
    cv.options.n_frozen_valence = 1;
    req.delta_cv_slot = cv;

    if (with_sr) {
      f12::F12AdditiveSlot sr{};
      sr.obs_system = build_bundled_obs(geom, "STO-3G");
      sr.df_aux_system = build_aux_system(geom, 1.0);
      sr.options.n_frozen_valence = 1;
      req.delta_sr_slot = sr;
    }

    req.smooth_dlpno.enabled = true;
    req.smooth_dlpno.use_pair_local_f12 = true;
    req.smooth_dlpno.use_local_delta_cv = with_local_cv;
    req.smooth_dlpno.localize_occupied = true;
    req.smooth_dlpno.enable_pair_screening = true;
    req.smooth_dlpno.pair_lo = 0.05;
    req.smooth_dlpno.pair_hi = 0.65;
    req.smooth_dlpno.enable_local_fitting = true;
    req.smooth_dlpno.fit_lo = 0.05;
    req.smooth_dlpno.fit_hi = 0.55;
    req.smooth_dlpno.fit_gamma = 1.0;
    req.smooth_dlpno.enable_local_cabs = true;
    req.smooth_dlpno.cabs_lo = 0.05;
    req.smooth_dlpno.cabs_hi = 0.55;
    req.smooth_dlpno.pno_n_lo = 1.0e-4;
    req.smooth_dlpno.pno_n_hi = 1.0e-2;
    return req;
  };

  auto richardson_fd = [&](auto eval_e) {
    const double ep1 = eval_e(shift_coord(atoms, coord, +h1));
    const double em1 = eval_e(shift_coord(atoms, coord, -h1));
    const double ep2 = eval_e(shift_coord(atoms, coord, +h2));
    const double em2 = eval_e(shift_coord(atoms, coord, -h2));
    const double d1 = -(ep1 - em1) / (2.0 * h1);
    const double d2 = -(ep2 - em2) / (2.0 * h2);
    return (4.0 * d2 - d1) / 3.0;
  };

  // (a) Full two-cardinal Public P4 pair-local F12b + delta_cv_local + delta_sr: E-only & E+F.
  const auto cpu_e = f12::execute_f12_focal_cpu(build_p4_req(atoms, false, true, true));
  const auto gpu_e = f12::execute_f12_focal_cuda_device(build_p4_req(atoms, false, true, true), 0);
  require(std::abs(gpu_e.mp2_f12_corr_energy) > 1.0e-3 &&
              std::abs(gpu_e.delta_ccsd_f12b_energy) > 1.0e-4 &&
              std::abs(gpu_e.delta_cv_energy) > 1.0e-5 && std::abs(gpu_e.delta_sr_energy) > 1.0e-5,
          "expected nonzero F12, dCC, local dCV, and dSR in CUDA P4 test");
  require(std::abs(gpu_e.total_energy - cpu_e.total_energy) < 1.0e-11,
          "CUDA vs CPU P4 E-only total_energy parity exceeded 1e-11 Eh");
  require(gpu_e.execution_backends.overall_backend == core::kCudaBackend &&
              gpu_e.execution_backends.energy_backend == core::kCudaBackend &&
              gpu_e.execution_backends.force_backend == core::kCpuReferenceBackend,
          "CUDA P4 E-only execution_backends mismatch");
  require(gpu_e.smooth_cuda_forward_kernels > 0 && gpu_e.smooth_cuda_peak_device_bytes > 0,
          "expected positive CUDA forward telemetry on P4 E-only");

  const auto cpu_f = f12::execute_f12_focal_cpu(build_p4_req(atoms, true, true, true));
  const auto gpu_f = f12::execute_f12_focal_cuda_device(build_p4_req(atoms, true, true, true), 0);
  const double de_tot = std::abs(gpu_f.total_energy - cpu_f.total_energy);
  const double de_f12 = std::abs(gpu_f.mp2_f12_corr_energy - cpu_f.mp2_f12_corr_energy);
  const double de_dcc = std::abs(gpu_f.delta_ccsd_f12b_energy - cpu_f.delta_ccsd_f12b_energy);
  const double de_lcv = std::abs(gpu_f.delta_cv_energy - cpu_f.delta_cv_energy);
  const double de_sr = std::abs(gpu_f.delta_sr_energy - cpu_f.delta_sr_energy);
  const double df_tot = max_abs_diff(gpu_f.total_forces, cpu_f.total_forces);
  require(de_tot < 1.0e-11 && de_f12 < 1.0e-11 && de_dcc < 1.0e-11 && de_lcv < 1.0e-11 &&
              de_sr < 1.0e-11,
          "CUDA vs CPU P4 E+F energy parity exceeded 1e-11 Eh");
  require(df_tot < 1.0e-10, "CUDA vs CPU P4 E+F total force parity exceeded 1e-10 Eh/bohr");
  require(gpu_f.execution_backends.energy_backend == core::kCudaBackend &&
              gpu_f.execution_backends.overall_backend == core::kHybridCudaBackend,
          "CUDA P4 E+F execution_backends must report energy=CUDA, overall=HYBRID_CUDA");
  require(gpu_f.smooth_cuda_forward_kernels > 0 && gpu_f.smooth_cuda_reverse_kernels > 0 &&
              gpu_f.smooth_cuda_peak_device_bytes > 0,
          "expected positive CUDA forward & reverse telemetry on P4 E+F");

  // Component-level parity & GPU 4-point Richardson FD for total, delta_cv_local, and delta_sr.
  const auto gp1 = f12::execute_f12_focal_cuda_device(
      build_p4_req(shift_coord(atoms, coord, +h1), false, true, true), 0);
  const auto gm1 = f12::execute_f12_focal_cuda_device(
      build_p4_req(shift_coord(atoms, coord, -h1), false, true, true), 0);
  const auto gp2 = f12::execute_f12_focal_cuda_device(
      build_p4_req(shift_coord(atoms, coord, +h2), false, true, true), 0);
  const auto gm2 = f12::execute_f12_focal_cuda_device(
      build_p4_req(shift_coord(atoms, coord, -h2), false, true, true), 0);
  auto rich = [&](double ep1, double em1, double ep2, double em2) {
    const double d1 = -(ep1 - em1) / (2.0 * h1);
    const double d2 = -(ep2 - em2) / (2.0 * h2);
    return (4.0 * d2 - d1) / 3.0;
  };
  double ana_lcv_f = 0.0, ana_sr_f = 0.0;
  double df_lcv_cpu_gpu = 0.0, df_sr_cpu_gpu = 0.0;
  for (std::size_t k = 0; k < gpu_f.components.size(); ++k) {
    const auto& gc = gpu_f.components[k];
    const auto& cc = cpu_f.components[k];
    require(gc.execution_backends.energy_backend == core::kCudaBackend,
            "expected CUDA energy_backend on GPU focal component " + gc.name);
    if (gc.name == "delta_cv_local") {
      ana_lcv_f = gc.forces[coord];
      df_lcv_cpu_gpu = max_abs_diff(gc.forces, cc.forces);
    } else if (gc.name == "delta_sr") {
      ana_sr_f = gc.forces[coord];
      df_sr_cpu_gpu = max_abs_diff(gc.forces, cc.forces);
    }
  }
  const double fd_gpu_tot =
      rich(gp1.total_energy, gm1.total_energy, gp2.total_energy, gm2.total_energy);
  const double fd_gpu_lcv =
      rich(gp1.delta_cv_energy, gm1.delta_cv_energy, gp2.delta_cv_energy, gm2.delta_cv_energy);
  const double fd_gpu_sr =
      rich(gp1.delta_sr_energy, gm1.delta_sr_energy, gp2.delta_sr_energy, gm2.delta_sr_energy);
  const double err_gpu_tot = std::abs(gpu_f.total_forces[coord] - fd_gpu_tot);
  const double err_gpu_lcv = std::abs(ana_lcv_f - fd_gpu_lcv);
  const double err_gpu_sr = std::abs(ana_sr_f - fd_gpu_sr);
  std::cout << std::scientific << std::setprecision(3) << "  (a) P4 H2O GPU parity: |dE|=" << de_tot
            << " max|dF|=" << df_tot << " | GPU FD err(TOT=" << err_gpu_tot
            << ", local_dCV=" << err_gpu_lcv << ", dSR=" << err_gpu_sr
            << ") Eh/bohr | kernels(F/R)=" << gpu_f.smooth_cuda_forward_kernels << "/"
            << gpu_f.smooth_cuda_reverse_kernels << " syncs=" << gpu_f.smooth_cuda_sync_count
            << "\n";
  require(df_lcv_cpu_gpu < 1.0e-10 && df_sr_cpu_gpu < 1.0e-10,
          "delta_cv_local / delta_sr GPU vs CPU force parity exceeded 1e-10 Eh/bohr");
  require(err_gpu_tot < 1.0e-8 && err_gpu_lcv < 1.0e-8 && err_gpu_sr < 1.0e-8,
          "GPU P4 / local_dCV / dSR 4-point Richardson FD error exceeded 1e-8 Eh/bohr");

  // (b) Dedicated canonical delta_cv GPU parity + GPU 4-point Richardson FD.
  {
    const auto cpu_cv = f12::execute_f12_focal_cpu(build_p4_req(atoms, true, false, false));
    const auto gpu_cv =
        f12::execute_f12_focal_cuda_device(build_p4_req(atoms, true, false, false), 0);
    require(std::abs(gpu_cv.delta_cv_energy) > 1.0e-5, "expected nonzero canonical delta_cv");
    const double de_cv = std::abs(gpu_cv.delta_cv_energy - cpu_cv.delta_cv_energy);
    double ana_cv = 0.0, df_cv = 0.0;
    for (std::size_t k = 0; k < gpu_cv.components.size(); ++k) {
      if (gpu_cv.components[k].name == "delta_cv") {
        ana_cv = gpu_cv.components[k].forces[coord];
        df_cv = max_abs_diff(gpu_cv.components[k].forces, cpu_cv.components[k].forces);
        require(gpu_cv.components[k].execution_backends.energy_backend == core::kCudaBackend,
                "canonical delta_cv must report CUDA energy_backend");
      }
    }
    const double fd_cv = richardson_fd([&](const std::vector<core::Atom>& g) {
      return f12::execute_f12_focal_cuda_device(build_p4_req(g, false, false, false), 0)
          .delta_cv_energy;
    });
    const double err_cv_fd = std::abs(ana_cv - fd_cv);
    std::cout << std::scientific << std::setprecision(3)
              << "  (b) Canonical delta_cv GPU: |dE|=" << de_cv << " max|dF|=" << df_cv
              << " GPU FD err=" << err_cv_fd << " Eh/bohr\n";
    require(de_cv < 1.0e-11 && df_cv < 1.0e-10 && err_cv_fd < 1.0e-8,
            "canonical delta_cv GPU parity or FD failed");
  }

  // (c) Compressed-RI (H2O)3 sparse PNO CCSD-F12b E+F CPU-vs-GPU parity.
  {
    std::vector<core::Atom> tri_atoms;
    for (int m = 0; m < 3; ++m) {
      const double x0 = static_cast<double>(m) * 6.0;
      const double sgn = (m % 2 == 0) ? 1.0 : -1.0;
      tri_atoms.push_back(core::Atom{8, {x0, 0.0, 0.0}});
      tri_atoms.push_back(core::Atom{1, {x0 + 1.43, sgn * 1.11, 0.0}});
      tri_atoms.push_back(core::Atom{1, {x0 - 1.43, sgn * 1.11, 0.0}});
    }
    const auto g_obs = build_bundled_obs(tri_atoms, "6-31G");
    const auto g_cabs = build_compact_cabs(tri_atoms);
    const auto g_aux = build_aux_system(tri_atoms, 1.0);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 3;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = true;
    opts.localize_occupied = true;
    opts.enable_pair_screening = true;
    opts.pair_lo = 1.0e-4;
    opts.pair_hi = 1.0e-2;
    opts.enable_local_fitting = true;
    opts.fit_lo = 1.0e-2;
    opts.fit_hi = 1.0e-1;
    opts.fit_gamma = 1.0;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 1.0e-2;
    opts.cabs_hi = 1.0e-1;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    const auto r_cpu = compute_smooth_pair_local_f12_cpu(g_obs, g_cabs, g_aux, opts);
    const auto r_gpu = compute_smooth_pair_local_f12_cuda_device(g_obs, g_cabs, g_aux, 0, opts);
    const double de_t = std::abs(r_gpu.total_energy - r_cpu.total_energy);
    const double de_c =
        std::abs(r_gpu.delta_local_ccsd_f12b_energy - r_cpu.delta_local_ccsd_f12b_energy);
    const double df_t = max_abs_diff(r_gpu.total_forces, r_cpu.total_forces);
    std::cout << std::scientific << std::setprecision(3)
              << "  (c) (H2O)3 compressed-RI sparse CCSD-F12b GPU: |dE_tot|=" << de_t
              << " |dE_dCC|=" << de_c << " max|dF|=" << df_t
              << " kernels(F/R)=" << r_gpu.cuda_forward_kernels << "/" << r_gpu.cuda_reverse_kernels
              << "\n";
    require(de_t < 1.0e-11 && de_c < 1.0e-11 && df_t < 1.0e-10,
            "(H2O)3 compressed-RI sparse CCSD-F12b GPU parity failed");
    require(r_gpu.cuda_forward_kernels > 0 && r_gpu.cuda_reverse_kernels > 0,
            "expected positive forward/reverse CUDA kernels on (H2O)3 sparse CCSD-F12b");
  }

  // (d) Explicit device_memory_budget_bytes fail-closed enforcement and bounded-chunk parity.
  {
    const auto obs = build_bundled_obs(atoms, "6-31G");
    const auto cabs = build_compact_cabs(atoms);
    const auto aux = build_aux_system(atoms, 1.0);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = true;
    opts.localize_occupied = true;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.05;
    opts.fit_hi = 0.55;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 0.05;
    opts.cabs_hi = 0.55;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;

    SmoothPairLocalF12Options tiny_opts = opts;
    tiny_opts.device_memory_budget_bytes = 256;
    bool threw_oom = false;
    try {
      (void)compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, tiny_opts);
    } catch (const generativeqc::Error& err) {
      threw_oom = (err.status() == GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    } catch (const std::runtime_error&) {
      threw_oom = true;
    }
    require(threw_oom, "tiny device_memory_budget_bytes must fail closed");

    SmoothPairLocalF12Options tiny_host = opts;
    tiny_host.host_memory_budget_bytes = 256;
    bool threw_host = false;
    try {
      (void)compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, tiny_host);
    } catch (const std::runtime_error&) {
      threw_host = true;
    }
    require(threw_host, "tiny host_memory_budget_bytes must fail closed");

    SmoothPairLocalF12Options bounded_opts = opts;
    bounded_opts.device_memory_budget_bytes = 2ULL * 1024ULL * 1024ULL;
    bounded_opts.host_memory_budget_bytes = 8ULL * 1024ULL * 1024ULL;
    const auto r_unb = compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, opts);
    const auto r_bnd = compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, bounded_opts);
    const double de_b = std::abs(r_bnd.total_energy - r_unb.total_energy);
    const double df_b = max_abs_diff(r_bnd.total_forces, r_unb.total_forces);

    // Also test dense-CC path (enable_local_fitting=false, enable_pno_filter=false) at:
    //  (i) 2 MiB: forces CPU dense-CC fallback cleanly and reports it on cc_execution_backends;
    //  (ii) 6 MiB: admits RhfCcsdCudaEngine (~4 MiB workspace + integrals) and releases it before
    //       session.pullback_forces so combined peak stays <= 6 MiB.
    SmoothPairLocalF12Options dense_opts = opts;
    dense_opts.enable_local_fitting = false;
    dense_opts.enable_pno_filter = false;
    SmoothPairLocalF12Options dense_2m = dense_opts;
    dense_2m.device_memory_budget_bytes = 2ULL * 1024ULL * 1024ULL;
    SmoothPairLocalF12Options dense_6m = dense_opts;
    dense_6m.device_memory_budget_bytes = 6ULL * 1024ULL * 1024ULL;
    const auto r_dunb = compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, dense_opts);
    const auto r_dfall = compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, dense_2m);
    const auto r_dmid = compute_smooth_pair_local_f12_cuda_device(obs, cabs, aux, 0, dense_6m);
    const double de_df = std::abs(r_dfall.total_energy - r_dunb.total_energy);
    const double df_df = max_abs_diff(r_dfall.total_forces, r_dunb.total_forces);
    const double de_dm = std::abs(r_dmid.total_energy - r_dunb.total_energy);
    const double df_dm = max_abs_diff(r_dmid.total_forces, r_dunb.total_forces);
    std::cout << std::scientific << std::setprecision(3)
              << "  (d) device_memory_budget_bytes: tiny OOM OK | sparse 2 MiB + 8 MiB host |dE|="
              << de_b << " max|dF|=" << df_b << " peak=" << r_bnd.cuda_peak_device_bytes
              << " B | dense 2 MiB fallback |dE|=" << de_df << " max|dF|=" << df_df
              << " peak=" << r_dfall.cuda_peak_device_bytes
              << " B (F=" << r_dfall.cuda_forward_batches << "/" << r_dfall.cuda_forward_kernels
              << ",R=" << r_dfall.cuda_reverse_batches << "/" << r_dfall.cuda_reverse_kernels
              << ",h2d=" << r_dfall.cuda_h2d_bytes << ") | dense 6 MiB CUDA+pullback |dE|=" << de_dm
              << " max|dF|=" << df_dm << " peak=" << r_dmid.cuda_peak_device_bytes
              << " B (F=" << r_dmid.cuda_forward_batches << "/" << r_dmid.cuda_forward_kernels
              << ",R=" << r_dmid.cuda_reverse_batches << "/" << r_dmid.cuda_reverse_kernels
              << ",h2d=" << r_dmid.cuda_h2d_bytes << ")\n";
    require(de_b < 1.0e-11 && df_b < 1.0e-10,
            "2 MiB bounded sparse GPU run diverged from unbounded");
    require(r_bnd.cuda_peak_device_bytes <= bounded_opts.device_memory_budget_bytes,
            "2 MiB bounded sparse run exceeded device_memory_budget_bytes");
    require(de_df < 1.0e-11 && df_df < 1.0e-10,
            "2 MiB dense CPU-fallback run diverged from unbounded");
    require(r_dfall.cuda_peak_device_bytes <= dense_2m.device_memory_budget_bytes,
            "2 MiB dense CPU-fallback run exceeded device_memory_budget_bytes");
    require(r_dfall.cc_execution_backends.energy_backend == core::kCpuReferenceBackend,
            "2 MiB tight budget should report CPU dense-CC fallback on cc_execution_backends");
    require(de_dm < 1.0e-11 && df_dm < 1.0e-10,
            "6 MiB dense-CUDA+pullback bounded run diverged from unbounded");
    require(r_dmid.cuda_peak_device_bytes <= dense_6m.device_memory_budget_bytes,
            "6 MiB dense-CUDA+pullback run exceeded device_memory_budget_bytes");
    require(r_dmid.cc_execution_backends.energy_backend == core::kCudaBackend,
            "6 MiB budget should admit dense CUDA CC engine and release it before pullback");
    require(r_dmid.cuda_forward_kernels > r_dfall.cuda_forward_kernels &&
                r_dmid.cuda_reverse_kernels > r_dfall.cuda_reverse_kernels &&
                r_dmid.cuda_h2d_bytes > r_dfall.cuda_h2d_bytes &&
                r_dmid.cuda_d2h_bytes > r_dfall.cuda_d2h_bytes,
            "Dense CUDA CC engine must publish forward/reverse kernels and transfers");
  }
}
#endif

/** Regression test:
 * 1. Analytic vs central FD forces when include_ccsd=true, enable_pao_domain=true,
 *    and enable_pno_filter=false (verifies bar_w_cc -> bar_f_pao pullback is not dropped).
 * 2. Dense CCSD-F12b with enable_local_fitting=true when a pair has zero active auxiliary
 *    weight (m_aux == 0) must not dereference empty v_{vv,vo,ov}_raw buffers. */
void test_pao_without_pno_cc_force_fd_and_zero_fit_guard() {
  std::cout << "[Test 7] PAO-only CCSD-F12b force FD & dense zero-fit-pair guard...\n";
  const auto atoms = make_asymmetric_h2o();
  const std::size_t coord = 3;  // H1 x-displacement
  const double h = 1.0e-4;

  auto run_pao_only = [&](const std::vector<core::Atom>& geom, bool with_forces) {
    const auto obs = build_bundled_obs(geom, "6-31G");
    const auto cabs = build_compact_cabs(geom);
    const auto aux = build_aux_system(geom, 1.0);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = with_forces;
    opts.localize_occupied = true;
    opts.enable_pao_domain = true;
    opts.pao_lo = 0.05;
    opts.pao_hi = 0.55;
    opts.enable_pno_filter = false;
    opts.enable_mp2_pno = false;
    opts.enable_pair_screening = false;
    opts.enable_local_fitting = false;
    return compute_smooth_pair_local_f12_cpu(obs, cabs, aux, opts);
  };

  const auto r0 = run_pao_only(atoms, true);
  auto gp = atoms;
  auto gm = atoms;
  gp[coord / 3].position[coord % 3] += h;
  gm[coord / 3].position[coord % 3] -= h;
  const auto rp = run_pao_only(gp, false);
  const auto rm = run_pao_only(gm, false);
  const double fd_tot = -(rp.total_energy - rm.total_energy) / (2.0 * h);
  const double fd_cc =
      -(rp.delta_local_ccsd_f12b_energy - rm.delta_local_ccsd_f12b_energy) / (2.0 * h);
  const double err_tot = std::abs(r0.total_forces[coord] - fd_tot);
  const double err_cc = std::abs(r0.delta_local_ccsd_f12b_forces[coord] - fd_cc);
  std::cout << std::scientific << std::setprecision(3)
            << "  PAO-only CCSD-F12b FD: |dF_tot|=" << err_tot << " |dF_dCC|=" << err_cc
            << " Eh/bohr\n";
  require(std::isfinite(r0.total_energy) && std::isfinite(r0.delta_local_ccsd_f12b_energy),
          "PAO-only CCSD-F12b energy must be finite");
  require(err_tot < 5.0e-7 && err_cc < 5.0e-7,
          "PAO-only CCSD-F12b analytic force diverged from central FD");

  // Trigger m_aux == 0 in dense CCSD-F12b (use_sparse_cc == false when triples != None,
  // or with enable_local_fitting=true and fit_lo above every orbital's atom weight).
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto cabs = build_compact_cabs(atoms);
  const auto aux = build_aux_system(atoms, 1.0);
  SmoothPairLocalF12Options zfit{};
  zfit.slater_beta = 1.0;
  zfit.n_frozen_core = 1;
  zfit.enable_f12 = true;
  zfit.include_ccsd = true;
  zfit.compute_forces = true;
  zfit.localize_occupied = true;
  zfit.enable_pair_screening = false;
  zfit.enable_pao_domain = false;
  zfit.enable_pno_filter = false;
  zfit.enable_local_fitting = true;
  zfit.fit_lo = 1.5;
  zfit.fit_hi = 2.0;
  const auto rz = compute_smooth_pair_local_f12_cpu(obs, cabs, aux, zfit);
  require(std::isfinite(rz.total_energy) && std::isfinite(rz.delta_local_ccsd_f12b_energy),
          "dense CCSD-F12b with m_aux==0 pairs must produce finite energy");
  for (double f : rz.total_forces) {
    require(std::isfinite(f), "dense CCSD-F12b with m_aux==0 pairs must produce finite forces");
  }
}

}  // namespace

int main() {
  try {
    test_mp2_f12_full_support_and_ordinary_limit();
    test_mp2_f12_finite_local_domain_fd();
    test_local_ccsd_f12b_limits_and_fd();
    test_public_p4_two_cardinal_pair_local_f12();
    test_ao_factorized_compressed_ri_trimer_fd();
    test_pao_without_pno_cc_force_fd_and_zero_fit_guard();
#if GENERATIVEQC_HAS_CUDA
    if (generativeqc::local_cc::has_visible_cuda_device_sparse()) {
      test_cuda_pair_local_f12_and_focal_parity_fd_and_budget();
    } else {
      std::cout << "[Test 6] Skipped live CUDA pair-local F12/focal test (no visible CUDA "
                   "device).\n";
    }
#endif
    std::cout << "ALL test_smooth_dlpno_local_f12 TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
