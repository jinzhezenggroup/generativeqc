#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3588_part3_track_d failure: " + message);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "test_f12_3588_part3_track_d mismatch for "
        << label << ": actual=" << actual << " expected=" << expected << " err=" << err
        << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells,
                                       generativeqc::core::BasisRepresentation rep, int charge = 0,
                                       int multiplicity = 1) {
  generativeqc::core::System sys{};
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.basis_representation = rep;
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

generativeqc::core::System shift_coord(const generativeqc::core::System& sys, std::size_t coord,
                                       double delta) {
  generativeqc::core::System out = sys;
  out.atoms[coord / 3].position[coord % 3] += delta;
  return out;
}

const char* variant_name(generativeqc::integrals::X2c1eVariant v) {
  switch (v) {
    case generativeqc::integrals::X2c1eVariant::DluLocalR:
      return "dlu_local_r";
    case generativeqc::integrals::X2c1eVariant::DluMolecularR:
      return "dlu_molecular_r";
    case generativeqc::integrals::X2c1eVariant::FullX2c1e:
      return "full_x2c_1e";
  }
  return "unknown";
}

void build_h2o_systems(generativeqc::core::System& obs, generativeqc::core::System& aux,
                       int charge = 0, int multiplicity = 1) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
}

void build_halide_fluoride_ecp(int heavy_z, double bond_bohr, generativeqc::core::System& obs,
                               generativeqc::core::System& aux) {
  // Compact mixed AE/ECP BrF (Z=35, ECP10MDF) or FI (Z=53, ECP28MDF) systems.
  const std::vector<generativeqc::core::Atom> atoms{
      {heavy_z, {0.0, 0.0, 0.0}, 0},
      {9, {0.0, 0.0, bond_bohr}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{18.5, 0.4}, {6.2, 0.6}}},
      {0, 0, {{1.8, 1.0}}},
      {0, 0, {{0.42, 1.0}}},
      {0, 1, {{12.4, 0.5}, {3.8, 0.5}}},
      {0, 1, {{1.15, 1.0}}},
      {0, 1, {{0.31, 1.0}}},
      {0, 2, {{5.2, 0.6}, {1.65, 0.4}}},
      {0, 2, {{0.55, 1.0}}},
      // All-electron F atom (Z=9):
      {1, 0, {{166.67913, 0.15432897}, {30.360812, 0.53532814}, {8.2168207, 0.44463454}}},
      {1, 0, {{6.4648032, -0.09996723}, {1.5022812, 0.39951283}, {0.4885885, 0.70011547}}},
      {1, 1, {{6.4648032, 0.15591627}, {1.5022812, 0.60768372}, {0.4885885, 0.39195739}}},
      {1, 1, {{0.24, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{24.0, 1.0}}}, {0, 0, {{7.0, 1.0}}},   {0, 0, {{2.0, 1.0}}},  {0, 0, {{0.5, 1.0}}},
      {0, 1, {{10.0, 1.0}}}, {0, 1, {{2.6, 1.0}}},   {0, 1, {{0.7, 1.0}}},  {0, 2, {{4.0, 1.0}}},
      {0, 2, {{1.1, 1.0}}},  {1, 0, {{100.0, 1.0}}}, {1, 0, {{20.0, 1.0}}}, {1, 0, {{4.2, 1.0}}},
      {1, 0, {{0.9, 1.0}}},  {1, 1, {{8.0, 1.0}}},   {1, 1, {{2.0, 1.0}}},  {1, 1, {{0.5, 1.0}}},
      {1, 2, {{3.0, 1.0}}},  {1, 2, {{0.85, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, 0, 1);
  require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1,
          "must attach small-core MDF ECP to Br/I");
  const unsigned expected_ecp_core = (heavy_z == 35) ? 10u : 28u;
  require(obs.atoms[0].ecp_core == expected_ecp_core && obs.atoms[1].ecp_core == 0u,
          "mixed AE/ECP core electron count mismatch");
}

void verify_x2c_hcore_derivative_fd(const std::string& label, const generativeqc::core::System& obs,
                                    generativeqc::integrals::X2c1eVariant variant,
                                    const std::vector<std::size_t>& coords, double tol) {
  generativeqc::integrals::X2c1eOptions opts{};
  opts.variant = variant;
  opts.uncontract = true;
  const auto st0 = generativeqc::integrals::build_x2c_1e_state(obs, true, opts);
  const std::size_t n_sq = st0.nbf * st0.nbf;
  require(st0.hcore_x2c_derivative.size() == 3 * obs.atoms.size() * n_sq,
          label + " (" + variant_name(variant) + ") unexpected hcore_x2c_derivative size");
  constexpr double kH = 1.0e-3;
  double max_err = 0.0;
  for (std::size_t c : coords) {
    const auto sp1 =
        generativeqc::integrals::build_x2c_1e_state(shift_coord(obs, c, kH), false, opts);
    const auto sm1 =
        generativeqc::integrals::build_x2c_1e_state(shift_coord(obs, c, -kH), false, opts);
    const auto sp2 =
        generativeqc::integrals::build_x2c_1e_state(shift_coord(obs, c, 2.0 * kH), false, opts);
    const auto sm2 =
        generativeqc::integrals::build_x2c_1e_state(shift_coord(obs, c, -2.0 * kH), false, opts);
    for (std::size_t k = 0; k < n_sq; ++k) {
      const double analytic = st0.hcore_x2c_derivative[c * n_sq + k];
      const double fd =
          (-sp2.hcore_x2c[k] + 8.0 * sp1.hcore_x2c[k] - 8.0 * sm1.hcore_x2c[k] + sm2.hcore_x2c[k]) /
          (12.0 * kH);
      const double err = std::abs(analytic - fd);
      if (!std::isfinite(analytic) || !std::isfinite(fd) || !std::isfinite(err)) {
        std::ostringstream oss;
        oss << label << " (" << variant_name(variant) << ") non-finite dh/dR at coord=" << c
            << " idx=" << k << ": analytic=" << analytic << " fd=" << fd;
        throw std::runtime_error("test_f12_3588_part3_track_d failure: " + oss.str());
      }
      max_err = std::max(max_err, err);
    }
  }
  if (max_err >= tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(4) << label << " (" << variant_name(variant)
        << ") dh/dR FD mismatch: " << max_err << " >= " << tol;
    throw std::runtime_error("test_f12_3588_part3_track_d failure: " + oss.str());
  }
  std::cout << std::scientific << std::setprecision(2) << "[PASS] #3588 Track D " << label << " ("
            << variant_name(variant) << ") dh/dR Richardson FD max_err=" << max_err << "\n";
}

void verify_delta_sr_forces_fd(const std::string& label, const generativeqc::core::System& obs,
                               const generativeqc::core::System& aux,
                               generativeqc::integrals::X2c1eVariant variant,
                               std::size_t n_frozen_val, bool unrestricted,
                               const std::vector<std::size_t>& coords, double tol) {
  generativeqc::f12::F12CorrectionOptions opts{};
  opts.n_frozen_valence = n_frozen_val;
  opts.unrestricted = unrestricted;
  opts.x2c.variant = variant;
  opts.x2c.uncontract = true;
  opts.compute_forces = true;

  const auto sr0 = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, opts);
  const std::size_t expected_coords = 3 * obs.atoms.size();
  require(sr0.delta_sr_hf_forces.size() == expected_coords &&
              sr0.delta_sr_total_forces.size() == expected_coords,
          label + " (" + variant_name(variant) + ") unexpected ΔSR force vector size");
  auto e_opts = opts;
  e_opts.compute_forces = false;
  constexpr double kH = 1.0e-3;
  double max_hf_err = 0.0, max_tot_err = 0.0;
  for (std::size_t c : coords) {
    auto ev = [&](double d) {
      return generativeqc::f12::compute_delta_sr_df_mp2_cpu(shift_coord(obs, c, d),
                                                            shift_coord(aux, c, d), e_opts);
    };
    const auto pm2 = ev(-kH), pp2 = ev(+kH), pm1 = ev(-0.5 * kH), pp1 = ev(+0.5 * kH);
    auto rich = [](double fm2, double fm1, double fp1, double fp2) {
      const double fh = -(fp2 - fm2) / (2.0 * kH);
      const double f2 = -(fp1 - fm1) / kH;
      return (4.0 * f2 - fh) / 3.0;
    };
    const double fd_hf = rich(pm2.delta_sr_hf_energy, pm1.delta_sr_hf_energy,
                              pp1.delta_sr_hf_energy, pp2.delta_sr_hf_energy);
    const double fd_tot = rich(pm2.delta_sr_total_energy, pm1.delta_sr_total_energy,
                               pp1.delta_sr_total_energy, pp2.delta_sr_total_energy);
    require_near(
        sr0.delta_sr_hf_forces[c], fd_hf, tol,
        label + " (" + variant_name(variant) + ") ΔSR HF force coord=" + std::to_string(c));
    require_near(
        sr0.delta_sr_total_forces[c], fd_tot, tol,
        label + " (" + variant_name(variant) + ") ΔSR total force coord=" + std::to_string(c));
    max_hf_err = std::max(max_hf_err, std::abs(sr0.delta_sr_hf_forces[c] - fd_hf));
    max_tot_err = std::max(max_tot_err, std::abs(sr0.delta_sr_total_forces[c] - fd_tot));
  }
  require(max_hf_err < tol && max_tot_err < tol,
          label + " ΔSR force FD mismatch: hf=" + std::to_string(max_hf_err) +
              " tot=" + std::to_string(max_tot_err));
  std::cout << std::setprecision(10) << "[PASS] #3588 Track D " << label << " ("
            << variant_name(variant) << "): dHF=" << sr0.delta_sr_hf_energy
            << " dMP2_corr=" << (sr0.delta_sr_total_energy - sr0.delta_sr_hf_energy)
            << " dSR_tot=" << sr0.delta_sr_total_energy << " Ha, FD err=" << std::scientific
            << std::setprecision(2) << max_tot_err << " Eh/bohr\n";
}

void test_all_electron_variants() {
  generativeqc::core::System obs, aux;
  build_h2o_systems(obs, aux, 0, 1);

  verify_x2c_hcore_derivative_fd("H2O", obs, generativeqc::integrals::X2c1eVariant::DluLocalR,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 8}, 1.0e-9);
  verify_x2c_hcore_derivative_fd("H2O", obs, generativeqc::integrals::X2c1eVariant::DluMolecularR,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 8}, 1.0e-9);
  verify_x2c_hcore_derivative_fd("H2O", obs, generativeqc::integrals::X2c1eVariant::FullX2c1e,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 8}, 1.0e-9);

  // Verify DluLocalR, DluMolecularR, and FullX2c1e all give distinct, physical ΔSR on RHF H2O
  // and exact two-step Richardson FD forces across all 9 coordinates!
  for (auto v : {generativeqc::integrals::X2c1eVariant::DluLocalR,
                 generativeqc::integrals::X2c1eVariant::DluMolecularR,
                 generativeqc::integrals::X2c1eVariant::FullX2c1e}) {
    verify_delta_sr_forces_fd("RHF H2O", obs, aux, v, 1, false, {0, 1, 2, 3, 4, 5, 6, 7, 8},
                              1.0e-8);
  }

  // Distinctness check: DluMolecularR differs cleanly from DluLocalR via inter-atomic S_nesc!
  generativeqc::f12::F12CorrectionOptions o_loc{}, o_mol{}, o_full{};
  o_loc.n_frozen_valence = o_mol.n_frozen_valence = o_full.n_frozen_valence = 1;
  o_loc.x2c.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
  o_mol.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
  o_full.x2c.variant = generativeqc::integrals::X2c1eVariant::FullX2c1e;
  const auto r_loc = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, o_loc);
  const auto r_mol = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, o_mol);
  const auto r_full = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, o_full);
  const double mol_vs_full = std::abs(r_mol.delta_sr_total_energy - r_full.delta_sr_total_energy);
  const double loc_vs_full = std::abs(r_loc.delta_sr_total_energy - r_full.delta_sr_total_energy);
  require(std::abs(r_mol.delta_sr_total_energy - r_loc.delta_sr_total_energy) > 1.0e-7,
          "DluMolecularR must differ from DluLocalR via molecular R renormalization");
  require(mol_vs_full > 1.0e-9, "DluMolecularR must remain distinct from FullX2c1e on H2O");
  require(mol_vs_full < loc_vs_full,
          "DluMolecularR must be closer to FullX2c1e than DluLocalR on H2O");

  // Open-shell UHF H2O+ doublet across all 3 variants.
  generativeqc::core::System obs_p, aux_p;
  build_h2o_systems(obs_p, aux_p, 1, 2);
  for (auto v : {generativeqc::integrals::X2c1eVariant::DluLocalR,
                 generativeqc::integrals::X2c1eVariant::DluMolecularR,
                 generativeqc::integrals::X2c1eVariant::FullX2c1e}) {
    verify_delta_sr_forces_fd("UHF H2O+", obs_p, aux_p, v, 1, true, {2, 4, 5}, 1.0e-8);
  }

#if GENERATIVEQC_HAS_CUDA
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    o_mol.compute_forces = true;
    const auto cpu_mol = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, o_mol);
    const auto gpu_mol = generativeqc::f12::compute_delta_sr_df_mp2_cuda_device(obs, aux, 0, o_mol);
    require(gpu_mol.executed_on_cuda,
            "CUDA H2O dlu_molecular_r must execute on CUDA rather than CPU fallback");
    const std::size_t expected_coords = 3 * obs.atoms.size();
    require(cpu_mol.delta_sr_total_forces.size() == expected_coords &&
                gpu_mol.delta_sr_total_forces.size() == expected_coords,
            "CUDA H2O dlu_molecular_r force vector size mismatch");
    require_near(gpu_mol.delta_sr_hf_energy, cpu_mol.delta_sr_hf_energy, 1.0e-12,
                 "CUDA H2O dlu_molecular_r dHF");
    require_near(gpu_mol.delta_sr_total_energy, cpu_mol.delta_sr_total_energy, 1.0e-12,
                 "CUDA H2O dlu_molecular_r dSR_tot");
    for (std::size_t c = 0; c < expected_coords; ++c) {
      require_near(gpu_mol.delta_sr_total_forces[c], cpu_mol.delta_sr_total_forces[c], 1.0e-11,
                   "CUDA H2O dlu_molecular_r force");
    }
    std::cout << "[PASS] #3588 Track D CUDA H2O dlu_molecular_r E+F parity vs CPU (<1e-11)\n";
  }
#endif
}

void test_mixed_ae_ecp_brf_and_fi() {
  struct Case {
    const char* name;
    int heavy_z;
    double bond_bohr;
  };
  const std::vector<Case> cases{
      {"BrF (ECP10MDF)", 35, 3.318},
      {"FI (ECP28MDF)", 53, 3.609},
  };
  for (const auto& tc : cases) {
    generativeqc::core::System obs, aux;
    build_halide_fluoride_ecp(tc.heavy_z, tc.bond_bohr, obs, aux);

    // 1. Mixed AE/ECP must explicitly reject FullX2c1e to avoid double-counting ECP relativity!
    bool threw_full = false;
    try {
      generativeqc::integrals::X2c1eOptions bad{};
      bad.variant = generativeqc::integrals::X2c1eVariant::FullX2c1e;
      (void)generativeqc::integrals::build_x2c_1e_state(obs, false, bad);
    } catch (const std::invalid_argument&) {
      threw_full = true;
    }
    require(threw_full, std::string(tc.name) + " must reject FullX2c1e on mixed AE/ECP system");

    // 2. Verify DLU modes keep scalar-ECP centers contracted (1-to-1 identity block in
    // contraction) while decontracting all-electron centers (#3602 §3b):
    // Atom 0 (Br/I ECP): 3s + 3p + 2d = 22 contracted AOs (must stay 22, not 31 decontracted).
    // Atom 1 (F AE): 6 unique s primitives + 4 unique p primitives = 18 decontracted AOs.
    // Total working dimension = 22 + 18 = 40.
    for (auto v : {generativeqc::integrals::X2c1eVariant::DluLocalR,
                   generativeqc::integrals::X2c1eVariant::DluMolecularR}) {
      generativeqc::integrals::X2c1eOptions xopts{};
      xopts.variant = v;
      xopts.uncontract = true;
      const auto st = generativeqc::integrals::build_x2c_1e_state(obs, false, xopts);
      require(st.nbf == 30 && st.nbf_decoupled == 40,
              std::string(tc.name) + " (" + variant_name(v) +
                  ") expected nbf=30 and contracted-ECP nbf_decoupled=40, got nbf=" +
                  std::to_string(st.nbf) + " nbf_decoupled=" + std::to_string(st.nbf_decoupled));
    }

    // 3. Exact dh/dR and ΔSR forces for BOTH DluLocalR and DluMolecularR!
    for (auto v : {generativeqc::integrals::X2c1eVariant::DluLocalR,
                   generativeqc::integrals::X2c1eVariant::DluMolecularR}) {
      verify_x2c_hcore_derivative_fd(tc.name, obs, v, {2, 5}, 1.0e-9);
      verify_delta_sr_forces_fd(tc.name, obs, aux, v, 10, false, {2, 5}, 1.0e-8);
    }

#if GENERATIVEQC_HAS_CUDA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
      generativeqc::f12::F12CorrectionOptions o_mol{};
      o_mol.n_frozen_valence = 10;
      o_mol.x2c.variant = generativeqc::integrals::X2c1eVariant::DluMolecularR;
      o_mol.compute_forces = true;
      const auto cpu_mol = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, o_mol);
      const auto gpu_mol =
          generativeqc::f12::compute_delta_sr_df_mp2_cuda_device(obs, aux, 0, o_mol);
      require(gpu_mol.executed_on_cuda,
              std::string("CUDA ") + tc.name +
                  " dlu_molecular_r must execute on CUDA rather than CPU fallback");
      const std::size_t expected_coords = 3 * obs.atoms.size();
      require(cpu_mol.delta_sr_total_forces.size() == expected_coords &&
                  gpu_mol.delta_sr_total_forces.size() == expected_coords,
              std::string("CUDA ") + tc.name + " dlu_molecular_r force vector size mismatch");
      require_near(gpu_mol.delta_sr_total_energy, cpu_mol.delta_sr_total_energy, 1.0e-10,
                   std::string("CUDA ") + tc.name + " dlu_molecular_r dSR_tot");
      for (std::size_t c = 0; c < expected_coords; ++c) {
        require_near(gpu_mol.delta_sr_total_forces[c], cpu_mol.delta_sr_total_forces[c], 1.0e-9,
                     std::string("CUDA ") + tc.name + " dlu_molecular_r force");
      }
      std::cout << "[PASS] #3588 Track D CUDA " << tc.name
                << " dlu_molecular_r E+F parity vs CPU (<1e-9)\n";
    }
#endif
  }
}

}  // namespace

int main() {
  test_all_electron_variants();
  test_mixed_ae_ecp_brf_and_fi();
  std::cout << "All #3588 Part 3 (Track D dlu_molecular_r & mixed AE/ECP ΔSR) tests passed!\n";
  return 0;
}
