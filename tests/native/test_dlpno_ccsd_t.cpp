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
#include "molecule/basis.hpp"
#include "molecule/basis_catalog.hpp"
#include "posthf/dlpno_ccsd_t.hpp"
#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

using generativeqc::core::Atom;
using generativeqc::core::Primitive;
using generativeqc::core::Shell;
using generativeqc::core::System;
using generativeqc::local_cc::compute_dlpno_ccsd_t;
using generativeqc::local_cc::dlpno_method_name;
using generativeqc::local_cc::dlpno_preset_name;
using generativeqc::local_cc::DlpnoCcsdTOptions;
using generativeqc::local_cc::DlpnoCcsdTResult;
using generativeqc::local_cc::DlpnoMethod;
using generativeqc::local_cc::DlpnoPreset;
using generativeqc::local_cc::resolve_dlpno_thresholds;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_dlpno_ccsd_t failure: " + msg);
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

System build_bundled_obs(const std::vector<Atom>& atoms, const std::string& basis_name,
                         bool normalize = true) {
  std::vector<generativeqc_atom> c_atoms;
  c_atoms.reserve(atoms.size());
  for (const auto& a : atoms) {
    c_atoms.push_back(generativeqc_atom{static_cast<int>(a.atomic_number), a.position[0],
                                        a.position[1], a.position[2]});
  }
  const auto exp = generativeqc::molecule::expand_bundled_basis(basis_name, c_atoms,
                                                                GENERATIVEQC_BASIS_SPHERICAL);
  System sys{};
  sys.atoms = atoms;
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (const auto& sh : exp.shells) {
    Shell out{};
    out.atom_index = sh.atom_index;
    out.angular_momentum = sh.angular_momentum;
    for (std::size_t k = 0; k < sh.primitive_count; ++k) {
      const auto& p = exp.primitives[sh.primitive_offset + k];
      out.primitives.push_back(Primitive{p.exponent, p.coefficient});
    }
    sys.shells.push_back(std::move(out));
  }
  if (normalize) {
    std::string detail;
    require(generativeqc::molecule::validate_and_normalize(sys, detail, 5) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "bundled obs validate failed (" + basis_name + "): " + detail);
  }
  return sys;
}

// Exact BSE / PySCF cc-pVDZ-RI spherical auxiliary basis for H, C, O.
void add_cc_pvdz_ri_atom(System& sys, std::uint32_t atom, int z) {
  if (z == 1) {
    add_shell(sys, atom, 0, {{5.11588952, 1.0}});
    add_shell(sys, atom, 0, {{1.14296528, 1.0}});
    add_shell(sys, atom, 0, {{0.29166153, 1.0}});
    add_shell(sys, atom, 1, {{1.91496403, 1.0}});
    add_shell(sys, atom, 1, {{0.98640124, 1.0}});
    add_shell(sys, atom, 2, {{1.17208347, 1.0}});
  } else if (z == 6) {
    add_shell(sys, atom, 0, {{62.7453, 1.0}});
    add_shell(sys, atom, 0, {{13.8045, 1.0}});
    add_shell(sys, atom, 0, {{4.77277, 1.0}});
    add_shell(sys, atom, 0, {{1.51333, 1.0}});
    add_shell(sys, atom, 0, {{0.782697, 1.0}});
    add_shell(sys, atom, 0, {{0.409072, 1.0}});
    add_shell(sys, atom, 0, {{0.206796, 1.0}});
    add_shell(sys, atom, 1, {{20.8851, 1.0}});
    add_shell(sys, atom, 1, {{6.00523, 1.0}});
    add_shell(sys, atom, 1, {{1.7206, 1.0}});
    add_shell(sys, atom, 1, {{0.754465, 1.0}});
    add_shell(sys, atom, 1, {{0.321667, 1.0}});
    add_shell(sys, atom, 2, {{10.1715, 1.0}});
    add_shell(sys, atom, 2, {{2.67844, 1.0}});
    add_shell(sys, atom, 2, {{0.922515, 1.0}});
    add_shell(sys, atom, 2, {{0.340842, 1.0}});
    add_shell(sys, atom, 3, {{2.74293, 1.0}});
    add_shell(sys, atom, 3, {{0.895756, 1.0}});
  } else if (z == 8) {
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
  } else {
    throw std::invalid_argument("unsupported Z for cc-pVDZ-RI");
  }
}

std::pair<System, System> build_cc_pvdz_pair(const std::vector<Atom>& atoms,
                                             bool normalize = true) {
  System obs = build_bundled_obs(atoms, "cc-pvdz", normalize);
  System aux{};
  aux.atoms = atoms;
  aux.charge = 0;
  aux.multiplicity = 1;
  aux.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  for (std::uint32_t i = 0; i < atoms.size(); ++i) {
    add_cc_pvdz_ri_atom(aux, i, atoms[i].atomic_number);
  }
  if (normalize) {
    std::string detail;
    require(generativeqc::molecule::validate_and_normalize(aux, detail, 5) ==
                GENERATIVEQC_STATUS_SUCCESS,
            "cc-pVDZ-RI aux validate failed: " + detail);
  }
  return {std::move(obs), std::move(aux)};
}

std::vector<Atom> h2o_monomer_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},
      Atom{1, {1.81, 0.0, 0.0}},
      Atom{1, {-0.45, 1.75, 0.0}},
  };
}

std::vector<Atom> h2o_dimer_atoms() {
  return {
      Atom{8, {0.0, 0.0, 0.0}},  Atom{1, {1.81, 0.0, 0.0}},  Atom{1, {-0.45, 1.75, 0.0}},
      Atom{8, {5.45, 0.0, 0.0}}, Atom{1, {6.20, 1.50, 0.0}}, Atom{1, {6.20, -1.50, 0.0}},
  };
}

std::vector<Atom> h2co_atoms() {
  return {
      Atom{6, {0.0, 0.0, -0.996}},
      Atom{8, {0.0, 0.0, 1.281}},
      Atom{1, {0.0, 1.773, -2.104}},
      Atom{1, {0.0, -1.773, -2.104}},
  };
}

std::vector<Atom> c2h4_atoms() {
  return {
      Atom{6, {0.0, 0.0, -1.265}},    Atom{6, {0.0, 0.0, 1.265}},   Atom{1, {0.0, 1.745, -2.337}},
      Atom{1, {0.0, -1.745, -2.337}}, Atom{1, {0.0, 1.745, 2.337}}, Atom{1, {0.0, -1.745, 2.337}},
  };
}

std::vector<Atom> ch3oh_atoms() {
  return {
      Atom{6, {-1.33, 0.0, 0.0}},  Atom{8, {1.36, 0.0, 0.0}},     Atom{1, {2.02, 1.66, 0.0}},
      Atom{1, {-2.04, 1.94, 0.0}}, Atom{1, {-2.04, -0.97, 1.68}}, Atom{1, {-2.04, -0.97, -1.68}},
  };
}

// 1. Fail-closed contract checks, distinct provenance, and strict budget enforcement.
void test_fail_closed_contracts_and_provenance() {
  std::cout << "[1/5] Fail-closed scope contracts, distinct provenance, and budget enforcement..."
            << std::endl;
  auto [obs, aux] = build_cc_pvdz_pair(h2o_monomer_atoms());

  // Analytic forces must fail closed on hard-cutoff DLPNO endpoint.
  {
    DlpnoCcsdTOptions opts{};
    opts.compute_forces = true;
    bool threw = false;
    try {
      (void)compute_dlpno_ccsd_t(obs, aux, opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "compute_forces=true must fail closed");
  }

  // Open-shell systems must fail closed.
  {
    System open_obs = obs;
    System open_aux = aux;
    open_obs.multiplicity = 3;
    open_aux.multiplicity = 3;
    bool threw = false;
    try {
      (void)compute_dlpno_ccsd_t(open_obs, open_aux, DlpnoCcsdTOptions{});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "open-shell multiplicity != 1 must fail closed");
  }

  // ECP systems must fail closed.
  {
    System ecp_obs = obs;
    ecp_obs.atoms[0].ecp_core = 2;
    bool threw = false;
    try {
      (void)compute_dlpno_ccsd_t(ecp_obs, aux, DlpnoCcsdTOptions{});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "ECP system must fail closed");
  }

  // Tight host memory budget must fail closed without falling back to canonical CC.
  {
    DlpnoCcsdTOptions opts{};
    opts.method = DlpnoMethod::CcsdT0;
    opts.preset = DlpnoPreset::NormalPNO;
    opts.host_memory_budget_bytes = 1024;
    bool threw = false;
    try {
      (void)compute_dlpno_ccsd_t(obs, aux, opts);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "tight host_memory_budget_bytes must fail closed");
  }

  // Custom threshold overrides must label preset_name as "Custom".
  {
    DlpnoCcsdTOptions opts{};
    opts.method = DlpnoMethod::Ccsd;
    opts.preset = DlpnoPreset::NormalPNO;
    opts.use_custom_thresholds = true;
    opts.custom_thresholds = resolve_dlpno_thresholds(DlpnoPreset::NormalPNO, true);
    opts.custom_thresholds.t_cut_pno = 2.0e-7;
    const auto res = compute_dlpno_ccsd_t(obs, aux, opts);
    require(res.provenance.method_name == "DLPNO-CCSD", "expected DLPNO-CCSD method name");
    require(res.provenance.preset_name == "Custom",
            "custom threshold overrides must not advertise NormalPNO preset name");
    require(std::abs(res.provenance.thresholds.t_cut_pno - 2.0e-7) < 1.0e-15,
            "expanded threshold record must match effective t_cut_pno");
    require(std::abs(res.triples_energy) < 1.0e-15, "Ccsd must have zero triples_energy");
  }

  require(dlpno_method_name(DlpnoMethod::Ccsd) == "DLPNO-CCSD", "method name Ccsd");
  require(dlpno_method_name(DlpnoMethod::CcsdT0) == "DLPNO-CCSD(T0)", "method name CcsdT0");
  require(dlpno_method_name(DlpnoMethod::CcsdT1) == "DLPNO-CCSD(T1)", "method name CcsdT1");
  require(dlpno_preset_name(DlpnoPreset::LoosePNO) == "LoosePNO", "preset name LoosePNO");
  require(dlpno_preset_name(DlpnoPreset::NormalPNO) == "NormalPNO", "preset name NormalPNO");
  require(dlpno_preset_name(DlpnoPreset::TightPNO) == "TightPNO", "preset name TightPNO");
}

// 2. Full-space canonical recovery & independent PySCF 2.14.0 DF-CCSD(T) parity on H2CO & C2H4,
//    plus explicit (T1) vs (T0) separation on localized orbitals.
void test_canonical_recovery_and_pyscf_oracle_parity() {
  std::cout << "[2/5] Full-space recovery, PySCF 2.14.0 DF-CCSD(T) parity, & (T1) vs (T0) "
               "separation..."
            << std::endl;

  // Independent PySCF 2.14.0 spherical cc-pVDZ / cc-pVDZ-RI canonical DF-CCSD(T) references:
  struct OracleCase {
    std::string name;
    std::vector<Atom> atoms;
    double pyscf_hf;
    double pyscf_ccsd_corr;
    double pyscf_t;
  };
  const std::vector<OracleCase> cases = {
      {"H2CO", h2co_atoms(), -113.877912478897, -0.336884829388, -0.009986519272},
      {"C2H4", c2h4_atoms(), -78.041241252257, -0.310151947194, -0.009954735327},
  };

  for (const auto& tc : cases) {
    auto [obs, aux] = build_cc_pvdz_pair(tc.atoms);

    DlpnoCcsdTOptions opt_t0{};
    opt_t0.method = DlpnoMethod::CcsdT0;
    opt_t0.preset = DlpnoPreset::CanonicalReference;
    opt_t0.localize_occupied = true;
    const auto res_t0 = compute_dlpno_ccsd_t(obs, aux, opt_t0);

    DlpnoCcsdTOptions opt_t1 = opt_t0;
    opt_t1.method = DlpnoMethod::CcsdT1;
    const auto res_t1 = compute_dlpno_ccsd_t(obs, aux, opt_t1);

    const double hf_err = std::abs(res_t1.hf_energy - tc.pyscf_hf);
    const double ccsd_err = std::abs(res_t1.ccsd_corr_energy - tc.pyscf_ccsd_corr);
    const double t1_err = std::abs(res_t1.triples_energy - tc.pyscf_t);
    const double t1_vs_t0 = std::abs(res_t1.triples_energy - res_t0.triples_energy);

    std::cout << "  " << tc.name << " CanonicalReference (localized): "
              << "dHF=" << std::scientific << std::setprecision(3) << hf_err
              << " dCCSD=" << ccsd_err << " d(T1)=" << t1_err << " |E(T1)-E(T0)|=" << t1_vs_t0
              << " T1_iters=" << res_t1.triples_iterations << std::endl;

    require(hf_err < 1.0e-8, tc.name + " DF-RHF must match PySCF 2.14.0 within 1e-8 Eh");
    require(ccsd_err < 1.0e-7, tc.name + " localized full-space CCSD must match PySCF within 1e-7");
    require(t1_err < 1.0e-7,
            tc.name + " localized iterative (T1) must recover PySCF canonical (T) within 1e-7");
    require(res_t1.triples_iterations > 1,
            tc.name + " iterative (T1) must execute >1 iteration on localized orbitals");
    require(res_t0.triples_iterations == 1, tc.name + " semicanonical (T0) must be single-pass");
    require(t1_vs_t0 > 1.0e-4,
            tc.name + " (T1) must differ meaningfully from semicanonical (T0) on localized MOs");
    require(res_t0.provenance.method_name == "DLPNO-CCSD(T0)" &&
                res_t1.provenance.method_name == "DLPNO-CCSD(T1)",
            "distinct method provenance names required");
  }
}

// 3. Held-out calibrated LoosePNO -> NormalPNO -> TightPNO -> VeryTightPNO validation on
//    H2O dimer (total + interaction energy + weak-pair handling) and CH3OH vs PySCF oracle.
void test_calibrated_presets_held_out_molecules() {
  std::cout << "[3/5] Calibrated LoosePNO/NormalPNO/TightPNO/VeryTightPNO on held-out H2O_dimer "
               "and CH3OH..."
            << std::endl;

  // PySCF 2.14.0 cc-pVDZ / cc-pVDZ-RI canonical DF-CCSD(T) references:
  constexpr double kPyscfH2oTot = -76.244343536295;
  constexpr double kPyscfDimerCcsd = -0.422858927464;
  constexpr double kPyscfDimerT = -0.005985775876;
  constexpr double kPyscfDimerTot = -152.475186614716;
  constexpr double kPyscfDimerInt = kPyscfDimerTot - 2.0 * kPyscfH2oTot;

  constexpr double kPyscfCh3ohCcsd = -0.367027850616;
  constexpr double kPyscfCh3ohT = -0.007688258991;
  constexpr double kPyscfCh3ohTot = -115.423339495458;

  auto [mono_obs, mono_aux] = build_cc_pvdz_pair(h2o_monomer_atoms());
  auto [dimer_obs, dimer_aux] = build_cc_pvdz_pair(h2o_dimer_atoms());
  auto [ch3oh_obs, ch3oh_aux] = build_cc_pvdz_pair(ch3oh_atoms());

  const std::vector<DlpnoPreset> presets = {DlpnoPreset::LoosePNO, DlpnoPreset::NormalPNO,
                                            DlpnoPreset::TightPNO, DlpnoPreset::VeryTightPNO};
  double dimer_normal_err = 0.0;
  double dimer_tight_err = 0.0;
  double dimer_vtight_err = 0.0;
  double dimer_normal_int_err = 0.0;
  double dimer_tight_int_err = 0.0;

  for (DlpnoPreset preset : presets) {
    DlpnoCcsdTOptions opts{};
    opts.method = DlpnoMethod::CcsdT1;
    opts.preset = preset;
    opts.export_diagnostics = true;
    const auto r_mono = compute_dlpno_ccsd_t(mono_obs, mono_aux, opts);
    const auto r_dimer = compute_dlpno_ccsd_t(dimer_obs, dimer_aux, opts);
    const double d_ccsd = std::abs(r_dimer.ccsd_corr_energy - kPyscfDimerCcsd);
    const double d_t = std::abs(r_dimer.triples_energy - kPyscfDimerT);
    const double d_tot = std::abs(r_dimer.total_energy - kPyscfDimerTot);
    const double d_int =
        std::abs((r_dimer.total_energy - 2.0 * r_mono.total_energy) - kPyscfDimerInt);
    const double rec_pct = 100.0 * r_dimer.total_corr_energy / (kPyscfDimerCcsd + kPyscfDimerT);

    std::cout << "  H2O_dimer " << std::setw(12) << dlpno_preset_name(preset)
              << " (T1): dCCSD=" << std::scientific << std::setprecision(3) << d_ccsd
              << " d(T1)=" << d_t << " dTot=" << d_tot << " dInt=" << d_int << " rec=" << std::fixed
              << std::setprecision(3) << rec_pct << "%"
              << " strong=" << r_dimer.stats.strong_ccsd_pairs
              << " weak=" << r_dimer.stats.weak_mp2_pairs << " meanPNO=" << std::setprecision(1)
              << r_dimer.stats.mean_pno_rank << " meanTNO=" << r_dimer.stats.mean_tno_rank
              << std::endl;

    require(r_dimer.ccsd_residual_norm < 1.0e-8, "DLPNO-CCSD residual must converge < 1e-8");
    if (preset == DlpnoPreset::LoosePNO || preset == DlpnoPreset::NormalPNO) {
      require(r_dimer.stats.weak_mp2_pairs > 0,
              "H2O dimer Loose/NormalPNO should classify inter-monomer weak pairs");
      require(std::abs(r_dimer.weak_pair_and_pno_recovery_energy) > 1.0e-5,
              "weak-pair + PNO MP2 recovery energy must be non-zero");
    }
    if (preset == DlpnoPreset::NormalPNO) {
      dimer_normal_err = d_tot;
      dimer_normal_int_err = d_int;
    } else if (preset == DlpnoPreset::TightPNO) {
      dimer_tight_err = d_tot;
      dimer_tight_int_err = d_int;
    } else if (preset == DlpnoPreset::VeryTightPNO) {
      dimer_vtight_err = d_tot;
    }
  }

  require(dimer_normal_err < 2.0e-3, "H2O_dimer NormalPNO total error must be < 2.0 mHa");
  require(dimer_tight_err < 6.0e-4, "H2O_dimer TightPNO total error must be < 0.6 mHa");
  require(dimer_vtight_err < dimer_tight_err,
          "VeryTightPNO must tighten error below TightPNO on H2O_dimer");
  require(dimer_normal_int_err < 6.0e-4, "H2O_dimer NormalPNO interaction error < 0.6 mHa");
  require(dimer_tight_int_err < 2.0e-4, "H2O_dimer TightPNO interaction error < 0.2 mHa");

  // Also check held-out CH3OH for both (T0) and (T1) at NormalPNO and TightPNO:
  for (DlpnoPreset preset : {DlpnoPreset::NormalPNO, DlpnoPreset::TightPNO}) {
    DlpnoCcsdTOptions opt_t0{};
    opt_t0.method = DlpnoMethod::CcsdT0;
    opt_t0.preset = preset;
    const auto r_t0 = compute_dlpno_ccsd_t(ch3oh_obs, ch3oh_aux, opt_t0);

    DlpnoCcsdTOptions opt_t1 = opt_t0;
    opt_t1.method = DlpnoMethod::CcsdT1;
    const auto r_t1 = compute_dlpno_ccsd_t(ch3oh_obs, ch3oh_aux, opt_t1);

    const double err_ccsd = std::abs(r_t1.ccsd_corr_energy - kPyscfCh3ohCcsd);
    const double err_t0 = std::abs(r_t0.triples_energy - kPyscfCh3ohT);
    const double err_t1 = std::abs(r_t1.triples_energy - kPyscfCh3ohT);
    const double err_tot_t1 = std::abs(r_t1.total_energy - kPyscfCh3ohTot);
    std::cout << "  CH3OH     " << std::setw(12) << dlpno_preset_name(preset)
              << ": dCCSD=" << std::scientific << std::setprecision(3) << err_ccsd
              << " d(T0)=" << err_t0 << " d(T1)=" << err_t1 << " dTot(T1)=" << err_tot_t1
              << std::endl;

    require(std::abs(r_t0.ccsd_corr_energy - r_t1.ccsd_corr_energy) < 1.0e-12,
            "(T0) and (T1) must share identical underlying DLPNO-CCSD energy");
    if (preset == DlpnoPreset::NormalPNO) {
      require(err_tot_t1 < 1.5e-3, "CH3OH NormalPNO (T1) error must be < 1.5 mHa");
    } else {
      require(err_tot_t1 < 5.0e-4, "CH3OH TightPNO (T1) error must be < 0.5 mHa");
      require(err_t1 < err_t0, "CH3OH TightPNO (T1) triples error must beat semicanonical (T0)");
    }
  }
}

// 4. Difficult case with diffuse functions and unequal pair ranks (Issue #245 Step 10).
void test_diffuse_basis_and_unequal_pair_ranks() {
  std::cout << "[4/5] Diffuse-augmented H2CO with unequal pair ranks and (T1) vs (T0)..."
            << std::endl;
  // Build unnormalized shells first so validate_and_normalize runs exactly once after augmentation.
  auto [obs, aux] = build_cc_pvdz_pair(h2co_atoms(), /*normalize=*/false);
  // Augment C and O with diffuse s and p shells to exercise low-overlap PAOs & unequal PNO ranks.
  add_shell(obs, 0, 0, {{0.0469, 1.0}});
  add_shell(obs, 0, 1, {{0.0404, 1.0}});
  add_shell(obs, 1, 0, {{0.0789, 1.0}});
  add_shell(obs, 1, 1, {{0.0685, 1.0}});
  add_shell(aux, 0, 0, {{0.08, 1.0}});
  add_shell(aux, 0, 1, {{0.10, 1.0}});
  add_shell(aux, 1, 0, {{0.12, 1.0}});
  add_shell(aux, 1, 1, {{0.14, 1.0}});
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(obs, detail, 5) == GENERATIVEQC_STATUS_SUCCESS,
      "diffuse obs validate failed: " + detail);
  require(
      generativeqc::molecule::validate_and_normalize(aux, detail, 5) == GENERATIVEQC_STATUS_SUCCESS,
      "diffuse aux validate failed: " + detail);

  DlpnoCcsdTOptions opt_canon{};
  opt_canon.method = DlpnoMethod::CcsdT0;
  opt_canon.preset = DlpnoPreset::CanonicalReference;
  opt_canon.localize_occupied = false;
  opt_canon.ccsd_amplitude_tolerance = 1.0e-8;
  opt_canon.ccsd_energy_tolerance = 1.0e-9;
  opt_canon.ccsd_max_iterations = 160;
  const auto r_canon = compute_dlpno_ccsd_t(obs, aux, opt_canon);

  DlpnoCcsdTOptions opt_norm{};
  opt_norm.method = DlpnoMethod::CcsdT1;
  opt_norm.preset = DlpnoPreset::NormalPNO;
  opt_norm.localize_occupied = true;
  opt_norm.ccsd_amplitude_tolerance = 1.0e-8;
  opt_norm.ccsd_energy_tolerance = 1.0e-9;
  opt_norm.ccsd_max_iterations = 160;
  const auto r_norm = compute_dlpno_ccsd_t(obs, aux, opt_norm);

  DlpnoCcsdTOptions opt_tight = opt_norm;
  opt_tight.preset = DlpnoPreset::TightPNO;
  const auto r_tight = compute_dlpno_ccsd_t(obs, aux, opt_tight);

  const double err_norm = std::abs(r_norm.total_energy - r_canon.total_energy);
  const double err_tight = std::abs(r_tight.total_energy - r_canon.total_energy);
  std::cout << "  Diffuse H2CO: maxPNO=" << r_norm.stats.max_pno_rank << " meanPNO=" << std::fixed
            << std::setprecision(1) << r_norm.stats.mean_pno_rank << " dNorm=" << std::scientific
            << std::setprecision(3) << err_norm << " dTight=" << err_tight << std::endl;

  require(r_norm.stats.max_pno_rank > r_norm.stats.mean_pno_rank * 1.15,
          "diffuse H2CO must exhibit unequal pair PNO ranks");
  require(err_norm < 1.5e-3, "diffuse H2CO NormalPNO error must be < 1.5 mHa");
  require(err_tight < 5.0e-4 && err_tight < err_norm,
          "diffuse H2CO TightPNO must tighten cleanly below NormalPNO and 0.5 mHa");
}

// 5. Bucketed CUDA execution parity & bounded device telemetry for both (T0) and (T1).
void test_cuda_dlpno_t0_and_t1_parity() {
  std::cout << "[5/5] Bucketed CUDA DLPNO-CCSD(T0) & (T1) parity and bounded memory telemetry..."
            << std::endl;
#if GENERATIVEQC_HAS_CUDA
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    std::cout << "  CUDA compiled but no visible GPU; skipping live GPU parity check." << std::endl;
    return;
  }
  auto [obs, aux] = build_cc_pvdz_pair(h2o_dimer_atoms());
  for (DlpnoMethod method : {DlpnoMethod::CcsdT0, DlpnoMethod::CcsdT1}) {
    DlpnoCcsdTOptions cpu_opts{};
    cpu_opts.method = method;
    cpu_opts.preset = DlpnoPreset::NormalPNO;
    cpu_opts.use_cuda = false;
    const auto r_cpu = compute_dlpno_ccsd_t(obs, aux, cpu_opts);

    DlpnoCcsdTOptions gpu_opts = cpu_opts;
    gpu_opts.use_cuda = true;
    gpu_opts.device_memory_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    const auto r_gpu = compute_dlpno_ccsd_t(obs, aux, gpu_opts);

    const double d_ccsd = std::abs(r_gpu.ccsd_corr_energy - r_cpu.ccsd_corr_energy);
    const double d_trip = std::abs(r_gpu.triples_energy - r_cpu.triples_energy);
    const double d_tot = std::abs(r_gpu.total_energy - r_cpu.total_energy);
    std::cout << "  CUDA " << dlpno_method_name(method) << " NormalPNO: "
              << "|dCCSD|=" << std::scientific << std::setprecision(3) << d_ccsd
              << " |dTrip|=" << d_trip << " |dTot|=" << d_tot
              << " buckets=" << r_gpu.stats.gpu_bucket_count << " peak_dev_MB=" << std::fixed
              << std::setprecision(2)
              << (static_cast<double>(r_gpu.stats.cuda_peak_device_bytes) / (1024.0 * 1024.0))
              << " pad_ratio=" << r_gpu.stats.gpu_padding_overhead_ratio << std::endl;

    require(r_gpu.stats.used_cuda, "CUDA run must execute on GPU backend");
    require(r_gpu.stats.cuda_peak_device_bytes > 0, "CUDA run must record peak device memory");
    require(r_gpu.stats.cuda_peak_device_bytes <= gpu_opts.device_memory_budget_bytes,
            "CUDA peak device memory must obey explicit device_memory_budget_bytes");
    require(d_ccsd < 1.0e-10, "CUDA vs CPU DLPNO-CCSD energy mismatch > 1e-10 Eh");
    require(d_trip < 1.0e-10, "CUDA vs CPU DLPNO triples energy mismatch > 1e-10 Eh");
    require(d_tot < 1.0e-10, "CUDA vs CPU DLPNO total energy mismatch > 1e-10 Eh");
  }
#else
  std::cout << "  CPU-only build; skipping live CUDA parity check." << std::endl;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string slice = "all";
  if (const char* env_slice = std::getenv("GENERATIVEQC_DLPNO_CCSDT_SLICE");
      env_slice != nullptr && env_slice[0] != '\0') {
    slice = env_slice;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--slice=", 0) == 0) {
      slice = arg.substr(8);
    } else {
      std::cerr << "FAIL: unknown argument: " << arg << std::endl;
      return 2;
    }
  }
  const bool run_all = (slice == "all");
  const bool run_core = run_all || (slice == "core");
  const bool run_heldout = run_all || (slice == "heldout");
  if (!run_core && !run_heldout) {
    std::cerr << "FAIL: unknown --slice value '" << slice << "' (expected all, core, or heldout)"
              << std::endl;
    return 2;
  }
  try {
    if (run_core) {
      test_fail_closed_contracts_and_provenance();
      test_canonical_recovery_and_pyscf_oracle_parity();
      test_diffuse_basis_and_unequal_pair_ranks();
      test_cuda_dlpno_t0_and_t1_parity();
    }
    if (run_heldout) {
      test_calibrated_presets_held_out_molecules();
    }
    std::cout << "ALL test_dlpno_ccsd_t (" << slice << ") TESTS PASSED!" << std::endl;
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << std::endl;
    return 1;
  }
}
