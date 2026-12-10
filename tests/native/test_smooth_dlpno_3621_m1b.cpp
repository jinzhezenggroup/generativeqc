#include <algorithm>
#include <array>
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
    throw std::runtime_error("test_smooth_dlpno_3621_m1b failure: " + msg);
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
    } else if (atoms[idx].atomic_number == 3) {
      add_shell(sys, idx, 0, {{1.9, 1.0}});
      add_shell(sys, idx, 1, {{1.1, 1.0}});
      add_shell(sys, idx, 2, {{0.75, 1.0}});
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
    } else if (atoms[idx].atomic_number == 3) {
      add_shell(sys, idx, 0, {{12.0 * scale, 1.0}});
      add_shell(sys, idx, 0, {{3.0 * scale, 1.0}});
      add_shell(sys, idx, 0, {{0.75 * scale, 1.0}});
      add_shell(sys, idx, 0, {{0.20 * scale, 1.0}});
      add_shell(sys, idx, 1, {{2.2 * scale, 1.0}});
      add_shell(sys, idx, 1, {{0.55 * scale, 1.0}});
      add_shell(sys, idx, 2, {{0.95 * scale, 1.0}});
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
    require(std::isfinite(a[k]) && std::isfinite(b[k]), "nonfinite entry in max_abs_diff");
    m = std::max(m, std::abs(a[k] - b[k]));
  }
  return m;
}

double max_abs_val(const std::vector<double>& a) {
  double m = 0.0;
  for (double v : a) {
    require(std::isfinite(v), "nonfinite entry in max_abs_val");
    m = std::max(m, std::abs(v));
  }
  return m;
}

f12::F12BasisSlot make_slot(const std::vector<core::Atom>& atoms, const std::string& basis,
                            int cardinal, bool with_cabs, double aux_scale = 1.0,
                            bool separate_jk = false) {
  f12::F12BasisSlot slot{};
  slot.obs_system = build_bundled_obs(atoms, basis);
  slot.cabs_system = with_cabs ? build_compact_cabs(atoms) : core::System{};
  slot.df_aux_system = build_aux_system(atoms, aux_scale);
  if (separate_jk) {
    slot.df_jk_aux_system = build_aux_system(atoms, aux_scale * 1.15);
  }
  slot.cardinal = cardinal;
  slot.slater_beta = 1.0;
  return slot;
}

/** Test 1 (#3621 §2a): Localized orbital invariance of full-support Pair-Local MP2-F12/3C(FIX)
 * and CCSD-F12b (off-diagonal occupied Fock-X coupling), both standalone and via public P4
 * `full_canonical=true`, plus localized finite-domain directional FD verification. */
void test_2a_localized_full_support_invariance_and_fd() {
  std::cout << "[Test 1] #3621 §2a Localized full-support MP2-F12 & CCSD-F12b invariance + FD...\n";
  const auto atoms = make_asymmetric_h2o();
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto cabs = build_compact_cabs(atoms);
  const auto corr_aux = build_aux_system(atoms, 1.0);
  const auto jk_aux = build_aux_system(atoms, 1.15);

  // Independent canonical reference: DF-MP2-F12 + DF-CCSD-F12b with distinct JK/corr fits & frz=1.
  f12::MolecularDfMp2F12Options mp2_ref_opts{};
  mp2_ref_opts.slater_beta = 1.0;
  mp2_ref_opts.df_jk_aux_system = &jk_aux;
  mp2_ref_opts.compute_forces = true;
  mp2_ref_opts.n_frozen_core = 1;
  const auto mp2_ref = f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, corr_aux, mp2_ref_opts);

  f12::MolecularDfCcsdF12Options cc_ref_opts{};
  cc_ref_opts.mp2_f12 = mp2_ref_opts;
  cc_ref_opts.enable_f12 = true;
  const auto cc_ref = f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, corr_aux, cc_ref_opts);

  for (bool localize : {false, true}) {
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.df_jk_aux_system = &jk_aux;
    opts.compute_forces = true;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.localize_occupied = localize;
    const auto res = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, opts);

    const double de_f12 = std::abs(res.mp2_f12_correction_energy - mp2_ref.f12_correction_energy);
    const double df_f12 =
        max_abs_diff(res.mp2_f12_correction_forces, mp2_ref.f12_correction_forces);
    const double de_cc = std::abs(res.local_ccsd_f12b_corr_energy - cc_ref.ccsd_f12b_corr_energy);
    const double df_tot = max_abs_diff(res.total_forces, cc_ref.total_forces);

    std::cout << std::scientific << std::setprecision(3)
              << "  localize=" << (localize ? "true " : "false") << " dE_f12=" << de_f12
              << " dF_f12=" << df_f12 << " dE_cc=" << de_cc << " dF_tot=" << df_tot << "\n";
    require(de_f12 < 1.0e-12, "full-support MP2-F12 energy failed localized invariance");
    require(df_f12 < 1.0e-10, "full-support MP2-F12 force failed localized invariance");
    require(de_cc < 1.0e-12, "full-support CCSD-F12b energy failed localized invariance");
    require(df_tot < 1.0e-10, "full-support CCSD-F12b total force failed localized invariance");
  }

  // Public execute_f12_focal_cpu with full_canonical=true & localize_occupied=true must match
  // both canonical execute_f12_focal_cpu (with cross_basis_warm_start=true) and standalone cc_ref.
  f12::F12FocalRequest p4_can{};
  p4_can.primary_slot = make_slot(atoms, "6-31G", 2, true, 1.0, true);
  p4_can.ccsd_slot = p4_can.primary_slot;
  p4_can.n_frozen_core = 1;
  p4_can.compute_forces = true;
  p4_can.enforce_internal_stability = false;
  const auto p4_canon_ref = f12::execute_f12_focal_cpu(p4_can);
  p4_can.smooth_dlpno.enabled = true;
  p4_can.smooth_dlpno.use_pair_local_f12 = true;
  p4_can.smooth_dlpno.full_canonical = true;
  p4_can.smooth_dlpno.localize_occupied = true;
  const auto p4_res = f12::execute_f12_focal_cpu(p4_can);
  const double p4_de = std::abs(p4_res.total_energy - p4_canon_ref.total_energy);
  const double p4_df = max_abs_diff(p4_res.total_forces, p4_canon_ref.total_forces);
  std::cout << "  Public P4 full_canonical=true localize=true vs canonical P4: dE=" << p4_de
            << " dF=" << p4_df << "\n";
  require(p4_de < 1.0e-12, "public P4 full_canonical localized energy mismatch");
  require(p4_df < 1.0e-10, "public P4 full_canonical localized force mismatch");

  // Finite localized partial-weight directional FD (exercises off-diagonal FX VJP with w_ij < 1).
  const std::size_t coord = 3;
  const double h = 1.0e-4;
  auto run_loc_fd = [&](const std::vector<core::Atom>& geom, bool forces) {
    const auto g_obs = build_bundled_obs(geom, "6-31G");
    const auto g_cabs = build_compact_cabs(geom);
    const auto g_aux = build_aux_system(geom, 1.0);
    const auto g_jk = build_aux_system(geom, 1.15);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.df_jk_aux_system = &g_jk;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = forces;
    opts.localize_occupied = true;
    opts.enable_pair_screening = true;
    opts.pair_lo = 0.05;
    opts.pair_hi = 0.65;
    opts.enable_local_fitting = true;
    opts.fit_lo = 0.05;
    opts.fit_hi = 0.55;
    opts.enable_local_cabs = true;
    opts.cabs_lo = 0.05;
    opts.cabs_hi = 0.55;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    return compute_smooth_pair_local_f12_cpu(g_obs, g_cabs, g_aux, opts);
  };
  const auto r0 = run_loc_fd(atoms, true);
  const auto rp = run_loc_fd(shift_coord(atoms, coord, +h), false);
  const auto rm = run_loc_fd(shift_coord(atoms, coord, -h), false);
  const double fd_f12 = -(rp.mp2_f12_correction_energy - rm.mp2_f12_correction_energy) / (2.0 * h);
  const double fd_tot = -(rp.total_energy - rm.total_energy) / (2.0 * h);
  const double err_f12 = std::abs(r0.mp2_f12_correction_forces[coord] - fd_f12);
  const double err_tot = std::abs(r0.total_forces[coord] - fd_tot);
  std::cout << "  Finite localized partial-weight FD: err_f12=" << err_f12 << " err_tot=" << err_tot
            << " Eh/bohr\n";
  require(r0.min_pair_weight < 0.99, "expected nontrivial pair weight < 1 in localized FD test");
  require(err_f12 < 1.0e-8 && err_tot < 1.0e-8, "finite localized FX/CCSD-F12b FD exceeded 1e-8");
}

/** Test 2 (#3621 §2b): Dimensionally consistent anchored singles residual: zero-PNO-weight limit
 * converges cleanly to exact ΔE_CC = 0, ΔF_CC = 0 for multiple kappa values; partial-weight FD. */
void test_2b_anchored_singles_zero_weight_and_fd() {
  std::cout << "[Test 2] #3621 §2b Anchored singles zero-PNO-weight limit & partial-weight FD...\n";
  const auto atoms = make_asymmetric_h2o();
  const auto obs = build_bundled_obs(atoms, "6-31G");
  const auto cabs = build_compact_cabs(atoms);
  const auto corr_aux = build_aux_system(atoms, 1.0);
  const auto jk_aux = build_aux_system(atoms, 1.15);

  SmoothPairLocalF12Options mp2_opts{};
  mp2_opts.slater_beta = 1.0;
  mp2_opts.df_jk_aux_system = &jk_aux;
  mp2_opts.n_frozen_core = 1;
  mp2_opts.enable_f12 = true;
  mp2_opts.include_ccsd = false;
  mp2_opts.compute_forces = true;
  mp2_opts.localize_occupied = true;
  const auto mp2_only = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, mp2_opts);

  for (double kappa : {1.0, 2.5}) {
    SmoothPairLocalF12Options zero_opts = mp2_opts;
    zero_opts.include_ccsd = true;
    zero_opts.enable_pno_filter = true;
    zero_opts.pno_n_lo = 1.0;
    zero_opts.pno_n_hi = 2.0;
    zero_opts.kappa = kappa;
    const auto zres = compute_smooth_pair_local_f12_cpu(obs, cabs, corr_aux, zero_opts);
    const double max_df_cc = max_abs_val(zres.delta_local_ccsd_f12b_forces);
    const double mp2_match_e = std::abs(zres.local_mp2_f12_energy - mp2_only.local_mp2_f12_energy);
    const double mp2_match_f =
        max_abs_diff(zres.local_mp2_f12_forces, mp2_only.local_mp2_f12_forces);
    std::cout << std::scientific << std::setprecision(3) << "  Zero-PNO limit (kappa=" << kappa
              << "): iters=" << zres.ccsd_iterations << "/" << zres.lambda_iterations
              << " |dE_cc|=" << std::abs(zres.delta_local_ccsd_f12b_energy)
              << " max|dF_cc|=" << max_df_cc << " |dE_mp2|=" << mp2_match_e
              << " max|dF_mp2|=" << mp2_match_f << "\n";
    require(std::abs(zres.delta_local_ccsd_f12b_energy) < 1.0e-12,
            "zero-PNO ΔE_CC must vanish to < 1e-12 Eh");
    require(max_df_cc < 1.0e-10, "zero-PNO ΔF_CC must vanish to < 1e-10 Eh/bohr");
    require(mp2_match_e < 1.0e-13 && mp2_match_f < 1.0e-12,
            "zero-PNO low-order MP2-F12 must remain invariant vs include_ccsd=false");
  }

  // Non-default kappa partial-weight FD test (verifies kappa derivative chain rule in VJP).
  const std::size_t coord = 4;  // H1 y-displacement
  const double h = 1.0e-4;
  auto run_kappa = [&](const std::vector<core::Atom>& geom, bool forces) {
    const auto g_obs = build_bundled_obs(geom, "6-31G");
    const auto g_cabs = build_compact_cabs(geom);
    const auto g_aux = build_aux_system(geom, 1.0);
    SmoothPairLocalF12Options opts{};
    opts.slater_beta = 1.0;
    opts.n_frozen_core = 1;
    opts.enable_f12 = true;
    opts.include_ccsd = true;
    opts.compute_forces = forces;
    opts.localize_occupied = true;
    opts.enable_pno_filter = true;
    opts.pno_n_lo = 1.0e-4;
    opts.pno_n_hi = 1.0e-2;
    opts.kappa = 1.75;
    return compute_smooth_pair_local_f12_cpu(g_obs, g_cabs, g_aux, opts);
  };
  const auto r0 = run_kappa(atoms, true);
  const auto rp = run_kappa(shift_coord(atoms, coord, +h), false);
  const auto rm = run_kappa(shift_coord(atoms, coord, -h), false);
  const double fd =
      -(rp.delta_local_ccsd_f12b_energy - rm.delta_local_ccsd_f12b_energy) / (2.0 * h);
  const double err = std::abs(r0.delta_local_ccsd_f12b_forces[coord] - fd);
  std::cout << "  Partial-weight anchored singles FD (kappa=1.75): err=" << err << " Eh/bohr\n";
  require(err < 1.0e-8, "anchored singles partial-weight FD exceeded 1e-8 Eh/bohr");
}

/** Test 3 (#3621 §3a): Public C++ focal contract parity (4-layer CBS weights/laws, ccsd_enable_f12,
 * independent triples_slot, single-pass (T+) / TPlusConventionalAmplitudes, ConventionalT +
 * full_canonical + forces, PAO & MP2-PNO knobs + CC-window low-order invariance,
 * frozen_core_policy, sanity-gate tri-state stability + effective frozen core, component metadata,
 * fail-closed guards). */
void test_3a_public_focal_contract_parity() {
  std::cout << "[Test 3] #3621 §3a Public C++ focal contract parity...\n";
  const auto atoms = make_asymmetric_h2o();
  const std::size_t coord = 3;
  const double h = 1.0e-4;

  // (a) Two-cardinal explicit weights on all 4 layers simultaneously + InversePower HF CBS law.
  {
    const auto s2 = make_slot(atoms, "STO-3G", 2, true, 1.0, false);
    const auto s3 = make_slot(atoms, "6-31G", 3, true, 1.0, false);

    // Reference individual slot evaluations via pair-local solver (matches P4 slot evaluations).
    auto run_single_slot = [&](const f12::F12BasisSlot& slot) {
      f12::F12FocalRequest r{};
      r.primary_slot = slot;
      r.ccsd_slot = slot;
      r.triples_model = f12::F12TriplesModel::ConventionalT;
      r.n_frozen_core = 1;
      r.compute_forces = true;
      r.enforce_internal_stability = false;
      r.smooth_dlpno.enabled = true;
      r.smooth_dlpno.use_pair_local_f12 = true;
      r.smooth_dlpno.full_canonical = true;
      r.smooth_dlpno.localize_occupied = true;
      return f12::execute_f12_focal_cpu(r);
    };
    const auto r2 = run_single_slot(s2);
    const auto r3 = run_single_slot(s3);

    const std::array<double, 2> w_hf{-0.25, 1.25};
    const std::array<double, 2> w_mp2{-0.35, 1.35};
    const std::array<double, 2> w_cc{-0.15, 1.15};
    const std::array<double, 2> w_t{-0.40, 1.40};

    f12::F12FocalRequest req{};
    req.primary_slot = s2;
    req.high_cardinal_slot = s3;
    req.ccsd_slot = s2;
    req.high_ccsd_slot = s3;
    req.triples_slot = s2;
    req.high_triples_slot = s3;
    req.triples_enable_f12 = true;
    req.triples_model = f12::F12TriplesModel::ConventionalT;
    req.hf_cbs_weights = w_hf;
    req.corr_cbs_weights = w_mp2;
    req.ccsd_cbs_weights = w_cc;
    req.triples_cbs_weights = w_t;
    req.n_frozen_core = 1;
    req.compute_forces = true;
    req.enforce_internal_stability = false;
    req.smooth_dlpno.enabled = true;
    req.smooth_dlpno.use_pair_local_f12 = true;
    req.smooth_dlpno.full_canonical = true;
    req.smooth_dlpno.localize_occupied = true;
    const auto comb = f12::execute_f12_focal_cpu(req);

    const double exp_hf = w_hf[0] * r2.hf_cabs_energy + w_hf[1] * r3.hf_cabs_energy;
    const double exp_mp2 = w_mp2[0] * r2.mp2_f12_corr_energy + w_mp2[1] * r3.mp2_f12_corr_energy;
    const double exp_cc = w_cc[0] * r2.delta_ccsd_f12b_energy + w_cc[1] * r3.delta_ccsd_f12b_energy;
    const double exp_t = w_t[0] * r2.triples_energy + w_t[1] * r3.triples_energy;
    const double exp_tot = exp_hf + exp_mp2 + exp_cc + exp_t;

    std::vector<double> exp_f(atoms.size() * 3, 0.0);
    auto extract_layer_f = [](const f12::F12FocalResult& r, const std::string& prefix) {
      std::vector<double> out(r.total_forces.size(), 0.0);
      for (const auto& c : r.components) {
        if (c.name.rfind(prefix, 0) == 0) {
          for (std::size_t k = 0; k < out.size(); ++k) out[k] += c.weight * c.forces[k];
        }
      }
      return out;
    };
    const auto f2_hf = extract_layer_f(r2, "hf_cabs");
    const auto f3_hf = extract_layer_f(r3, "hf_cabs");
    const auto f2_mp2 = extract_layer_f(r2, "local_mp2");
    const auto f3_mp2 = extract_layer_f(r3, "local_mp2");
    const auto f2_cc = extract_layer_f(r2, "local_cc");
    const auto f3_cc = extract_layer_f(r3, "local_cc");
    const auto f2_t = extract_layer_f(r2, "local_triples");
    const auto f3_t = extract_layer_f(r3, "local_triples");
    for (std::size_t k = 0; k < exp_f.size(); ++k) {
      exp_f[k] = (w_hf[0] * f2_hf[k] + w_hf[1] * f3_hf[k]) +
                 (w_mp2[0] * f2_mp2[k] + w_mp2[1] * f3_mp2[k]) +
                 (w_cc[0] * f2_cc[k] + w_cc[1] * f3_cc[k]) + (w_t[0] * f2_t[k] + w_t[1] * f3_t[k]);
    }

    const double de = std::abs(comb.total_energy - exp_tot);
    const double df = max_abs_diff(comb.total_forces, exp_f);
    std::cout << std::scientific << std::setprecision(3)
              << "  (a) 4-layer explicit CBS weights: dE=" << de << " dF=" << df << "\n";
    require(de < 1.0e-12 && df < 1.0e-10, "4-layer explicit CBS weights mismatch");

    // Verify component metadata & execution_backends are populated on every component.
    require(!comb.components.empty(), "expected non-empty component records");
    for (const auto& c : comb.components) {
      require(c.cardinal == 2 || c.cardinal == 3, "component cardinal not populated");
      require(c.n_obs_ao > 0 && c.n_aux > 0 && c.n_aux_jk > 0, "component basis sizes missing");
      require(!c.method_identity.empty(), "component method_identity missing");
      require(c.execution_backends.overall_backend == core::kCpuReferenceBackend &&
                  c.execution_backends.energy_backend == core::kCpuReferenceBackend &&
                  c.execution_backends.force_backend == core::kCpuReferenceBackend,
              "component execution_backends not populated");
    }
    require(comb.execution_backends.overall_backend == core::kCpuReferenceBackend &&
                comb.execution_backends.energy_backend == core::kCpuReferenceBackend &&
                comb.execution_backends.force_backend == core::kCpuReferenceBackend,
            "aggregated execution_backends not populated");

    // Verify InversePower HF CBS law (n=2,3, p=5 => w_low = -32/211, w_high = 243/211).
    f12::F12FocalRequest ip_req = req;
    ip_req.hf_cbs_weights.reset();
    ip_req.corr_cbs_weights.reset();
    ip_req.ccsd_cbs_weights.reset();
    ip_req.triples_cbs_weights.reset();
    ip_req.hf_cbs_law = f12::F12HfExtrapolationLaw::InversePower;
    ip_req.hf_cbs_exponent = 5.0;
    ip_req.corr_cbs_exponent = 3.0;
    ip_req.ccsd_cbs_exponent = 4.0;
    ip_req.triples_cbs_exponent = 2.5;
    ip_req.compute_forces = false;
    const auto ip_res = f12::execute_f12_focal_cpu(ip_req);
    const double exp_ip_hf =
        (-32.0 / 211.0) * r2.hf_cabs_energy + (243.0 / 211.0) * r3.hf_cabs_energy;
    require(std::abs(ip_res.hf_cabs_energy - exp_ip_hf) < 1.0e-12,
            "InversePower(p=5) HF CBS law mismatch");
  }

  // (b) ccsd_enable_f12=false with primary CABS active + (c) independent triples_slot (6-31G
  //     decoupled from cc-pVDZ ccsd_slot).
  {
    auto build_bc = [&](const std::vector<core::Atom>& geom, bool forces) {
      f12::F12FocalRequest r{};
      r.primary_slot = make_slot(geom, "cc-pVDZ", 3, true, 1.0, true);
      r.ccsd_slot = make_slot(geom, "cc-pVDZ", 3, true, 1.0, true);
      r.ccsd_enable_f12 = false;
      r.triples_slot = make_slot(geom, "6-31G", 2, false, 1.0, false);
      r.triples_enable_f12 = false;
      r.triples_model = f12::F12TriplesModel::ConventionalT;
      r.n_frozen_core = 1;
      r.compute_forces = forces;
      r.enforce_internal_stability = false;
      r.smooth_dlpno.enabled = true;
      r.smooth_dlpno.use_pair_local_f12 = true;
      r.smooth_dlpno.localize_occupied = true;
      r.smooth_dlpno.pno_n_lo = 1.0e-5;
      r.smooth_dlpno.pno_n_hi = 1.0e-3;
      return r;
    };
    const auto r0 = f12::execute_f12_focal_cpu(build_bc(atoms, true));
    const auto rp = f12::execute_f12_focal_cpu(build_bc(shift_coord(atoms, coord, +h), false));
    const auto rm = f12::execute_f12_focal_cpu(build_bc(shift_coord(atoms, coord, -h), false));
    const double fd = -(rp.total_energy - rm.total_energy) / (2.0 * h);
    const double err = std::abs(r0.total_forces[coord] - fd);
    std::cout << "  (b,c) ccsd_enable_f12=false + independent 6-31G triples_slot: "
              << "E_t=" << r0.triples_energy << " FD err=" << err << " Eh/bohr\n";
    require(std::abs(r0.triples_energy) > 1.0e-5,
            "independent 6-31G triples energy must be nonzero");
    require(err < 1.0e-8, "ccsd_enable_f12=false + independent triples_slot FD exceeded 1e-8");

    // Verify independent triples_slot cardinal == 2 while ccsd_slot cardinal == 3.
    bool saw_t_card2 = false;
    bool saw_cc_card3 = false;
    for (const auto& c : r0.components) {
      if (c.name.find("triples") != std::string::npos && c.cardinal == 2) saw_t_card2 = true;
      if (c.name.find("local_cc") != std::string::npos && c.cardinal == 3) saw_cc_card3 = true;
    }
    require(saw_t_card2 && saw_cc_card3,
            "expected independent triples cardinal=2 and CC cardinal=3");
  }

  // (d) Single-pass TPlus (F12-coupled) & TPlusConventionalAmplitudes: full-support canonical
  // parity
  //     + finite-domain separate-JK FD.
  for (auto tmodel :
       {f12::F12TriplesModel::TPlus, f12::F12TriplesModel::TPlusConventionalAmplitudes}) {
    const bool conv_amp = (tmodel == f12::F12TriplesModel::TPlusConventionalAmplitudes);
    f12::F12FocalRequest can_req{};
    can_req.primary_slot = make_slot(atoms, "6-31G", 2, true, 1.0, true);
    can_req.ccsd_slot = can_req.primary_slot;
    can_req.triples_model = tmodel;
    can_req.n_frozen_core = 1;
    can_req.compute_forces = true;
    can_req.enforce_internal_stability = false;
    const auto can_ref = f12::execute_f12_focal_cpu(can_req);

    f12::F12FocalRequest loc_req = can_req;
    loc_req.smooth_dlpno.enabled = true;
    loc_req.smooth_dlpno.use_pair_local_f12 = true;
    loc_req.smooth_dlpno.full_canonical = true;
    loc_req.smooth_dlpno.localize_occupied = false;
    const auto loc_res = f12::execute_f12_focal_cpu(loc_req);

    const double de = std::abs(loc_res.total_energy - can_ref.total_energy);
    const double df = max_abs_diff(loc_res.total_forces, can_ref.total_forces);
    const auto exp_eff = conv_amp ? f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes
                                  : f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes;
    std::cout << "  (d) " << (conv_amp ? "TPlusConventionalAmplitudes" : "TPlus (F12-coupled)")
              << " full-support parity: dE=" << de << " dF=" << df << "\n";
    require(loc_res.effective_triples_model == exp_eff, "unexpected effective_triples_model");
    require(loc_res.tplus_mp2_occ_alpha.size() == 4 && loc_res.tplus_f12_occ_alpha.size() == 4 &&
                loc_res.tplus_triples_occ_alpha.size() == 4 &&
                loc_res.tplus_scale_factors_alpha.size() == 4,
            "expected populated per-orbital (T+) arrays for H2O (n_act=4)");
    require(de < 1.0e-12 && df < 1.0e-10,
            "(T+) full-support parity vs canonical exceeded tolerance");

    // Finite-domain localized separate-JK FD.
    auto run_tp_fd = [&](const std::vector<core::Atom>& geom, bool forces) {
      f12::F12FocalRequest r{};
      r.primary_slot = make_slot(geom, "6-31G", 2, true, 1.0, true);
      r.ccsd_slot = r.primary_slot;
      r.triples_model = tmodel;
      r.n_frozen_core = 1;
      r.compute_forces = forces;
      r.enforce_internal_stability = false;
      r.smooth_dlpno.enabled = true;
      r.smooth_dlpno.use_pair_local_f12 = true;
      r.smooth_dlpno.localize_occupied = true;
      r.smooth_dlpno.enable_pair_screening = true;
      r.smooth_dlpno.pair_lo = 0.05;
      r.smooth_dlpno.pair_hi = 0.65;
      r.smooth_dlpno.enable_local_fitting = true;
      r.smooth_dlpno.fit_lo = 0.05;
      r.smooth_dlpno.fit_hi = 0.55;
      r.smooth_dlpno.enable_local_cabs = true;
      r.smooth_dlpno.cabs_lo = 0.05;
      r.smooth_dlpno.cabs_hi = 0.55;
      r.smooth_dlpno.pno_n_lo = 1.0e-5;
      r.smooth_dlpno.pno_n_hi = 1.0e-3;
      return f12::execute_f12_focal_cpu(r);
    };
    const auto r0 = run_tp_fd(atoms, true);
    const auto rp = run_tp_fd(shift_coord(atoms, coord, +h), false);
    const auto rm = run_tp_fd(shift_coord(atoms, coord, -h), false);
    const double fd_t = -(rp.triples_energy - rm.triples_energy) / (2.0 * h);
    const double fd_tot = -(rp.total_energy - rm.total_energy) / (2.0 * h);
    double ana_t = 0.0;
    for (const auto& c : r0.components) {
      if (c.name.find("triples") != std::string::npos) ana_t += c.weight * c.forces[coord];
    }
    const double err_t = std::abs(ana_t - fd_t);
    const double err_tot = std::abs(r0.total_forces[coord] - fd_tot);
    std::cout << "      finite-domain separate-JK FD: dE_t/dR_fd=" << fd_t
              << " triples_err=" << err_t << " total_err=" << err_tot << " Eh/bohr\n";
    // With pair weights w_pair folded into the triples virtual filter, the finite-domain (T+)
    // force is ~7.9e-6 Eh/bohr (still >10^6x above the ~1e-12 Eh/bohr analytic-vs-FD residual).
    require(std::abs(fd_t) > 1.0e-6, "expected nontrivial finite-domain (T+) triples force");
    require(err_t < 1.0e-8 && err_tot < 1.0e-8,
            "single-pass (T+) finite-domain FD exceeded 1e-8 Eh/bohr");
  }

  // (e) ConventionalT + full_canonical=true + compute_forces=true (both localize=false/true)
  //     with n_frozen_core=1 (regression for smooth_dlpno_spatial.cpp n_occ vs n_occ_tot NaN).
  for (bool loc : {false, true}) {
    auto run_e = [&](const std::vector<core::Atom>& geom, bool forces) {
      f12::F12FocalRequest r{};
      r.primary_slot = make_slot(geom, "6-31G", 2, true, 1.0, false);
      r.ccsd_slot = r.primary_slot;
      r.triples_model = f12::F12TriplesModel::ConventionalT;
      r.n_frozen_core = 1;
      r.compute_forces = forces;
      r.enforce_internal_stability = false;
      r.smooth_dlpno.enabled = true;
      r.smooth_dlpno.use_pair_local_f12 = false;  // exercises smooth_dlpno_spatial.cpp directly
      r.smooth_dlpno.full_canonical = true;
      r.smooth_dlpno.localize_occupied = loc;
      return f12::execute_f12_focal_cpu(r);
    };
    const auto r0 = run_e(atoms, true);
    for (double f : r0.total_forces) {
      require(std::isfinite(f),
              "ConventionalT + full_canonical + forces produced non-finite force");
    }
    const auto rp = run_e(shift_coord(atoms, coord, +h), false);
    const auto rm = run_e(shift_coord(atoms, coord, -h), false);
    const double fd = -(rp.total_energy - rm.total_energy) / (2.0 * h);
    const double err = std::abs(r0.total_forces[coord] - fd);
    std::cout << "  (e) ConventionalT + full_canonical (frz=1, loc=" << (loc ? "true" : "false")
              << "): FD err=" << err << " Eh/bohr\n";
    require(err < 1.0e-8, "ConventionalT + full_canonical FD exceeded 1e-8 Eh/bohr");
  }

  // (f) Public P4 enable_mp2_pno & enable_pao_domain independent sensitivity + CC-window low-order
  //     MP2/MP2-F12 invariance + FD.
  {
    auto build_f = [&](const std::vector<core::Atom>& geom, bool use_pao, bool use_mp2_pno,
                       double cc_lo, double cc_hi, bool forces) {
      f12::F12FocalRequest r{};
      r.primary_slot = make_slot(geom, "6-31G", 2, true, 1.0, false);
      r.ccsd_slot = r.primary_slot;
      r.n_frozen_core = 1;
      r.compute_forces = forces;
      r.enforce_internal_stability = false;
      r.smooth_dlpno.enabled = true;
      r.smooth_dlpno.use_pair_local_f12 = true;
      r.smooth_dlpno.localize_occupied = true;
      r.smooth_dlpno.enable_pao_domain = use_pao;
      r.smooth_dlpno.pao_lo = 0.05;
      r.smooth_dlpno.pao_hi = 0.55;
      r.smooth_dlpno.enable_mp2_pno = use_mp2_pno;
      r.smooth_dlpno.mp2_n_lo = 1.0e-3;
      r.smooth_dlpno.mp2_n_hi = 2.0e-2;
      r.smooth_dlpno.pno_n_lo = cc_lo;
      r.smooth_dlpno.pno_n_hi = cc_hi;
      return r;
    };
    const auto base = f12::execute_f12_focal_cpu(build_f(atoms, false, false, 1e-4, 1e-2, false));
    const auto with_pao =
        f12::execute_f12_focal_cpu(build_f(atoms, true, false, 1e-4, 1e-2, false));
    const auto with_mp2 =
        f12::execute_f12_focal_cpu(build_f(atoms, false, true, 1e-4, 1e-2, false));
    const auto both_a = f12::execute_f12_focal_cpu(build_f(atoms, true, true, 1e-4, 1e-2, true));
    const auto both_b = f12::execute_f12_focal_cpu(build_f(atoms, true, true, 5e-3, 5e-2, true));

    require(with_pao.smooth_pao_domain_active && !with_pao.smooth_mp2_pno_active,
            "PAO provenance flag mismatch");
    require(with_mp2.smooth_mp2_pno_active && !with_mp2.smooth_pao_domain_active,
            "MP2-PNO provenance flag mismatch");
    require(std::abs(with_pao.mp2_f12_corr_energy - base.mp2_f12_corr_energy) > 1.0e-6,
            "enable_pao_domain must change low-order MP2-F12 energy");
    require(std::abs(with_mp2.mp2_f12_corr_energy - base.mp2_f12_corr_energy) > 1.0e-6,
            "enable_mp2_pno must change low-order MP2-F12 energy");
    // Shifting CC-PNO window must leave low-order MP2-F12 energy and forces invariant while
    // changing delta_ccsd_f12b_energy.
    const double lo_de = std::abs(both_a.mp2_f12_corr_energy - both_b.mp2_f12_corr_energy);
    const double cc_de = std::abs(both_a.delta_ccsd_f12b_energy - both_b.delta_ccsd_f12b_energy);
    std::vector<double> fa_mp2(atoms.size() * 3, 0.0), fb_mp2(atoms.size() * 3, 0.0);
    for (const auto& c : both_a.components)
      if (c.name.rfind("local_mp2", 0) == 0)
        for (std::size_t k = 0; k < fa_mp2.size(); ++k) fa_mp2[k] += c.weight * c.forces[k];
    for (const auto& c : both_b.components)
      if (c.name.rfind("local_mp2", 0) == 0)
        for (std::size_t k = 0; k < fb_mp2.size(); ++k) fb_mp2[k] += c.weight * c.forces[k];
    const double lo_df = max_abs_diff(fa_mp2, fb_mp2);

    const auto rp = f12::execute_f12_focal_cpu(
        build_f(shift_coord(atoms, coord, +h), true, true, 1e-4, 1e-2, false));
    const auto rm = f12::execute_f12_focal_cpu(
        build_f(shift_coord(atoms, coord, -h), true, true, 1e-4, 1e-2, false));
    const double fd = -(rp.total_energy - rm.total_energy) / (2.0 * h);
    const double err = std::abs(both_a.total_forces[coord] - fd);
    std::cout << "  (f) PAO+MP2-PNO CC-window invariance: lo_dE=" << lo_de << " lo_dF=" << lo_df
              << " cc_shift=" << cc_de << " FD err=" << err << "\n";
    require(lo_de < 1.0e-13 && lo_df < 1.0e-12,
            "CC-PNO window shift must not alter low-order MP2-F12 E/F");
    require(cc_de > 1.0e-6, "CC-PNO window shift must change delta_ccsd_f12b_energy");
    require(err < 1.0e-8, "public P4 PAO+MP2-PNO FD exceeded 1e-8 Eh/bohr");
  }

  // (g) frozen_core_policy, effective frozen core in sanity_report, tri-state external stability,
  //     and fail-closed invalid_argument guards.
  {
    f12::F12FocalRequest pol_req{};
    pol_req.primary_slot = make_slot(atoms, "6-31G", 2, true, 1.0, false);
    pol_req.frozen_core_policy = f12::F12FrozenCorePolicy::ValenceFrozenCore;
    pol_req.enforce_internal_stability = false;
    pol_req.smooth_dlpno.enabled = true;
    pol_req.smooth_dlpno.use_pair_local_f12 = true;
    pol_req.smooth_dlpno.full_canonical = true;
    pol_req.smooth_dlpno.localize_occupied = false;
    const auto pol_res = f12::execute_f12_focal_cpu(pol_req);

    f12::F12FocalRequest num_req = pol_req;
    num_req.frozen_core_policy.reset();
    num_req.n_frozen_core = 1;
    const auto num_res = f12::execute_f12_focal_cpu(num_req);
    require(std::abs(pol_res.total_energy - num_res.total_energy) < 1.0e-12,
            "ValenceFrozenCore policy must match n_frozen_core=1 on H2O");
    require(pol_res.sanity_report.n_valence_electrons == 8,
            "sanity_report.n_valence_electrons must reflect effective frozen core (8 for H2O)");

    // Tri-state external stability checks in evaluate_f12_focal_sanity_gates.
    {
      f12::F12FocalSanityGateInput gi{};
      gi.n_valence_electrons = 8;
      gi.external_stability_status = scf::OrbitalStabilityStatus::CertifiedStable;
      const auto rep_ok = f12::evaluate_f12_focal_sanity_gates(gi);
      bool saw_stable = false;
      for (const auto& cs : rep_ok.check_statuses) {
        if (cs.check_name == "gate_d_external_stability") {
          saw_stable = (cs.executed && cs.passed && cs.detail == "external_stable");
        }
      }
      require(saw_stable && rep_ok.gate_d_warnings.empty(),
              "CertifiedStable must report external_stable with no warnings");

      gi.external_stability_status = scf::OrbitalStabilityStatus::Unstable;
      gi.external_lowest_eigenvalue = -0.04;
      const auto rep_un = f12::evaluate_f12_focal_sanity_gates(gi);
      bool saw_unstable = false;
      for (const auto& cs : rep_un.check_statuses) {
        if (cs.check_name == "gate_d_external_stability") {
          saw_unstable = (cs.executed && cs.detail.find("unstable") != std::string::npos);
        }
      }
      require(saw_unstable && !rep_un.gate_d_warnings.empty(),
              "Unstable must emit gate_d_rhf_to_uhf_external_unstable warning");

      gi.external_stability_status = scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit;
      const auto rep = f12::evaluate_f12_focal_sanity_gates(gi);
      bool saw_inconclusive = false;
      for (const auto& cs : rep.check_statuses) {
        if (cs.check_name == "gate_d_external_stability") {
          saw_inconclusive = (cs.executed && cs.detail.find("inconclusive") != std::string::npos);
        }
      }
      require(saw_inconclusive && !rep.gate_d_warnings.empty(),
              "InconclusiveSubspaceLimit must not silently collapse to CertifiedStable");
    }
    {
      f12::F12FocalSanityGateInput gi{};
      gi.n_valence_electrons = 7;
      gi.is_unrestricted = true;
      const auto rep = f12::evaluate_f12_focal_sanity_gates(gi);
      bool saw_na_uhf = false;
      for (const auto& cs : rep.check_statuses) {
        if (cs.check_name == "gate_d_external_stability") {
          saw_na_uhf = (!cs.executed && cs.passed && cs.detail == "not_applicable_uhf");
        }
      }
      require(saw_na_uhf, "UHF gate_d_external_stability must report not_applicable_uhf");
    }

    // Fail-closed guard: KohnTf12EnergyOnly + compute_forces must throw std::invalid_argument.
    f12::F12FocalRequest bad = pol_req;
    bad.triples_model = f12::F12TriplesModel::KohnTf12EnergyOnly;
    bad.compute_forces = true;
    bool threw = false;
    try {
      (void)f12::execute_f12_focal_cpu(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "KohnTf12EnergyOnly with compute_forces=true must throw std::invalid_argument");
  }
}

/** Test 4 (#3621 §1): Public focal-point P4 F12/CABS & local-fit boundary crossing on asymmetric
 * stretched H2O/6-31G. Pulls H2 along +z across an actual local CABS + local fitting support
 * boundary R* (where the O-H2 localized bond's Mulliken weight on H2 crosses cabs_lo/fit_lo),
 * evaluates symmetric offsets R* ± {1,2,4,8}*d via public execute_f12_focal_cpu (with nonzero F12
 * and ΔCC), and checks active rank change, E-only vs E+F consistency, linear-extrapolated E/F
 * continuity, and 1-sided FD.
 */
void test_1_public_p4_f12_cabs_boundary_crossing() {
  std::cout
      << "[Test 4] #3621 §1 Public P4 F12/CABS & local-fit boundary crossing (H2O/6-31G)...\n";

  auto make_stretched_h2o = [](double r_oh2_z) -> std::vector<core::Atom> {
    return {
        core::Atom{8, {0.0, 0.0, 0.0}},
        core::Atom{1, {1.48, 0.22, -1.12}},
        core::Atom{1, {0.15, -0.10, r_oh2_z}},
    };
  };

  auto eval_h2o_p4 = [&](double r_bohr, bool forces, bool with_f12 = true) {
    const auto atoms = make_stretched_h2o(r_bohr);
    f12::F12FocalRequest req{};
    req.primary_slot = make_slot(atoms, "6-31G", 2, with_f12, 1.0, false);
    if (!with_f12) {
      req.primary_slot.cabs_system = req.primary_slot.obs_system;
      req.primary_slot.cabs_system.shells.clear();
    }
    req.ccsd_slot = req.primary_slot;
    req.ccsd_enable_f12 = with_f12;
    req.n_frozen_core = 1;
    req.compute_forces = forces;
    req.enforce_internal_stability = false;
    req.smooth_dlpno.enabled = true;
    req.smooth_dlpno.use_pair_local_f12 = true;
    req.smooth_dlpno.localize_occupied = true;
    req.smooth_dlpno.enable_local_cabs = with_f12;
    req.smooth_dlpno.cabs_lo = 0.38;
    req.smooth_dlpno.cabs_hi = 0.44;
    req.smooth_dlpno.enable_local_fitting = true;
    req.smooth_dlpno.fit_lo = 0.38;
    req.smooth_dlpno.fit_hi = 0.44;
    req.smooth_dlpno.fit_gamma = 1.0;
    req.smooth_dlpno.pno_n_lo = 1.0e-5;
    req.smooth_dlpno.pno_n_hi = 1.0e-3;
    return f12::execute_f12_focal_cpu(req);
  };

  // Scan R in [1.4, 5.5] bohr to bracket an actual local CABS / fit support boundary R* where
  // the O-H2 localized bond crosses cabs_lo/fit_lo = 0.38.
  double r_lo = 1.4;
  double r_hi = 5.5;
  const auto res_lo = eval_h2o_p4(r_lo, false);
  const auto res_hi = eval_h2o_p4(r_hi, false);
  std::cout << std::fixed << std::setprecision(4) << "  Scan endpoints: R=" << r_lo
            << " cabs_rank=" << res_lo.smooth_mean_local_cabs_rank
            << " fit_rank=" << res_lo.smooth_mean_local_fit_rank << " | R=" << r_hi
            << " cabs_rank=" << res_hi.smooth_mean_local_cabs_rank
            << " fit_rank=" << res_hi.smooth_mean_local_fit_rank << "\n";
  require(std::abs(res_hi.smooth_mean_local_cabs_rank - res_lo.smooth_mean_local_cabs_rank) > 0.5,
          "expected stretched H2O to cross local CABS rank");
  require(std::abs(res_hi.smooth_mean_local_fit_rank - res_lo.smooth_mean_local_fit_rank) > 0.5,
          "expected stretched H2O to cross local fitting rank");

  // Locate the exact support-entry/exit boundary R* using smooth_mean_local_fit_rank, which equals
  // the pair-averaged sum of smoothstep atom weights (identically constant on the zero-support
  // plateau, unlike trace(C_cabs^T W S C_cabs) which also has smooth geometric metric variation).
  // Because cabs_lo == fit_lo and cabs_hi == fit_hi use the identical d_atom Mulliken weights,
  // this exact R* is simultaneously the local-fit and local-CABS support boundary.
  const double low_plateau_fit =
      std::min(res_lo.smooth_mean_local_fit_rank, res_hi.smooth_mean_local_fit_rank);
  const bool fit_increases = res_hi.smooth_mean_local_fit_rank > res_lo.smooth_mean_local_fit_rank;
  double a = r_lo;
  double b = r_hi;
  for (int it = 0; it < 26; ++it) {
    const double mid = 0.5 * (a + b);
    const auto rm = eval_h2o_p4(mid, false);
    const bool above_plateau = rm.smooth_mean_local_fit_rank > low_plateau_fit + 1.0e-12;
    if (fit_increases ? above_plateau : !above_plateau) {
      b = mid;
    } else {
      a = mid;
    }
  }
  const double r_star = 0.5 * (a + b);
  const double d = 2.0e-5;

  // Evaluate symmetric offsets R* ± {1, 2, 4, 8} * d (coord 8 = H2 z-coordinate).
  const std::array<int, 4> mults{1, 2, 4, 8};
  std::array<double, 4> em{}, ep{}, fm{}, fp{};
  double cabs_rank_minus = 0.0;
  double cabs_rank_plus = 0.0;
  double fit_rank_minus = 0.0;
  double fit_rank_plus = 0.0;
  for (std::size_t idx = 0; idx < mults.size(); ++idx) {
    const double off = static_cast<double>(mults[idx]) * d;
    const auto rm_f = eval_h2o_p4(r_star - off, true);
    const auto rp_f = eval_h2o_p4(r_star + off, true);
    if (idx == 0) {
      const auto rm_e = eval_h2o_p4(r_star - off, false);
      const auto rp_e = eval_h2o_p4(r_star + off, false);
      require(std::abs(rm_f.total_energy - rm_e.total_energy) < 1.0e-12,
              "P4 crossing E-only vs E+F mismatch (minus side)");
      require(std::abs(rp_f.total_energy - rp_e.total_energy) < 1.0e-12,
              "P4 crossing E-only vs E+F mismatch (plus side)");
      const auto rm_nof12 = eval_h2o_p4(r_star - off, false, false);
      const double isolated_f12_inc = rm_f.mp2_f12_corr_energy - rm_nof12.mp2_f12_corr_energy;
      require(std::isfinite(isolated_f12_inc) && std::abs(isolated_f12_inc) > 1.0e-4 &&
                  std::abs(rm_f.delta_ccsd_f12b_energy) > 1.0e-5,
              "expected nonzero isolated F12 increment and ΔCC at crossing");
    }
    if (idx + 1 == mults.size()) {
      cabs_rank_minus = rm_f.smooth_mean_local_cabs_rank;
      cabs_rank_plus = rp_f.smooth_mean_local_cabs_rank;
      fit_rank_minus = rm_f.smooth_mean_local_fit_rank;
      fit_rank_plus = rp_f.smooth_mean_local_fit_rank;
    }
    em[idx] = rm_f.total_energy;
    ep[idx] = rp_f.total_energy;
    fm[idx] = rm_f.total_forces[8];
    fp[idx] = rp_f.total_forces[8];
  }
  std::cout << std::scientific << std::setprecision(4)
            << "  Active ranks at R* ± 8d: cabs=" << cabs_rank_minus << " -> " << cabs_rank_plus
            << " | fit=" << fit_rank_minus << " -> " << fit_rank_plus << "\n";
  // Verify R* truly straddles the exact zero->positive support boundary (identical constant
  // plateau on the zero-support side vs strictly positive support increment on the active side)
  // for local fitting and consequently local CABS (which share identical d_atom and lo/hi window),
  // and that local CABS effective rank also changes across R*.
  const auto r_far = eval_h2o_p4(fit_increases ? (r_star - 16.0 * d) : (r_star + 16.0 * d), false);
  const double fit_zero_side = fit_increases ? fit_rank_minus : fit_rank_plus;
  const double fit_pos_side = fit_increases ? fit_rank_plus : fit_rank_minus;
  require(std::abs(fit_zero_side - low_plateau_fit) <= 1.0e-12 &&
              std::abs(fit_zero_side - r_far.smooth_mean_local_fit_rank) <= 1.0e-12 &&
              fit_pos_side > low_plateau_fit + 1.0e-11,
          "expected R* to bracket exact zero->positive local-fit/CABS support boundary");
  require(std::abs(cabs_rank_plus - cabs_rank_minus) > 1.0e-11,
          "expected active local CABS effective rank change across R*");

  // Linear extrapolation to R* from {1d, 2d} and uncertainty from {2d, 4d}:
  const double e_left_12 = 2.0 * em[0] - em[1];
  const double e_right_12 = 2.0 * ep[0] - ep[1];
  const double e_left_24 = 2.0 * em[1] - em[2];
  const double e_right_24 = 2.0 * ep[1] - ep[2];
  const double e_jump = std::abs(e_right_12 - e_left_12);
  const double e_unc = std::abs(e_left_12 - e_left_24) + std::abs(e_right_12 - e_right_24);

  const double f_left_12 = 2.0 * fm[0] - fm[1];
  const double f_right_12 = 2.0 * fp[0] - fp[1];
  const double f_left_24 = 2.0 * fm[1] - fm[2];
  const double f_right_24 = 2.0 * fp[1] - fp[2];
  const double f_jump = std::abs(f_right_12 - f_left_12);
  const double f_unc = std::abs(f_left_12 - f_left_24) + std::abs(f_right_12 - f_right_24);

  // One-sided FD at R* - 2d (using R* - 1d and R* - 3d approximated via 4d/2d/1d central-3pt):
  // Using {1d, 2d, 4d} on each side: exact derivative at R* - 2d from 3-point Lagrange polynomial.
  // Nodes x = {-4d, -2d, -1d}; derivative at x = -2d:
  // dE/dR(-2d) = (-1/(6d))*E(-4d) - (1/(2d))*E(-2d) + (2/(3d))*E(-1d), force = -dE/dR.
  const double fd_left =
      -((-1.0 / (6.0 * d)) * em[2] - (1.0 / (2.0 * d)) * em[1] + (2.0 / (3.0 * d)) * em[0]);
  // Nodes x = {+1d, +2d, +4d}; derivative at x = +2d:
  // dE/dR(+2d) = (-2/(3d))*E(+1d) + (1/(2d))*E(+2d) + (1/(6d))*E(+4d), force = -dE/dR.
  const double fd_right =
      -((-2.0 / (3.0 * d)) * ep[0] + (1.0 / (2.0 * d)) * ep[1] + (1.0 / (6.0 * d)) * ep[2]);
  const double err_left = std::abs(fm[1] - fd_left);
  const double err_right = std::abs(fp[1] - fd_right);

  std::cout << std::scientific << std::setprecision(3) << "  R*=" << r_star
            << " |dE|+unc=" << (e_jump + e_unc) << " Eh | |dF|+unc=" << (f_jump + f_unc)
            << " Eh/bohr | side FD err=(" << err_left << ", " << err_right << ") Eh/bohr\n";
  require(e_jump + e_unc < 1.0e-8, "public P4 F12/CABS crossing |dE|+unc exceeded 1e-8 Eh");
  require(f_jump + f_unc < 1.0e-6, "public P4 F12/CABS crossing |dF|+unc exceeded 1e-6 Eh/bohr");
  require(err_left < 1.0e-6 && err_right < 1.0e-6,
          "public P4 F12/CABS crossing side FD exceeded 1e-6 Eh/bohr");
}

}  // namespace

int main() {
  try {
    test_2a_localized_full_support_invariance_and_fd();
    test_2b_anchored_singles_zero_weight_and_fd();
    test_3a_public_focal_contract_parity();
    test_1_public_p4_f12_cabs_boundary_crossing();
    std::cout << "PASS: all #3621 M1-PR2 (§1 P4 F12 crossing, §2a, §2b, §3a) tests passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
