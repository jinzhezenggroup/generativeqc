#include <algorithm>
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
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_focal.hpp"
#include "posthf/smooth_dlpno_local_f12.hpp"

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

}  // namespace

int main() {
  try {
    test_mp2_f12_full_support_and_ordinary_limit();
    test_mp2_f12_finite_local_domain_fd();
    test_local_ccsd_f12b_limits_and_fd();
    test_public_p4_two_cardinal_pair_local_f12();
    test_ao_factorized_compressed_ri_trimer_fd();
    std::cout << "ALL test_smooth_dlpno_local_f12 TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
