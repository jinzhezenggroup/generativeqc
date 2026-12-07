#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/s_integrals.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_corrections.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3205_3202 failure: " + message);
  }
}

void update_max_finite_err(double& max_err, double analytic, double fd, const char* label) {
  require(std::isfinite(analytic) && std::isfinite(fd),
          std::string("non-finite derivative/FD value in ") + label);
  const double err = std::abs(analytic - fd);
  require(std::isfinite(err), std::string("non-finite error in ") + label);
  max_err = std::max(max_err, err);
}

generativeqc::core::System make_system(std::vector<generativeqc::core::Atom> atoms,
                                       std::vector<generativeqc::core::Shell> shells,
                                       generativeqc::core::BasisRepresentation rep) {
  generativeqc::core::System sys;
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.basis_representation = rep;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

std::pair<generativeqc::core::System, generativeqc::core::System> make_h2o_sto3g_df(
    double ox = 0.0, double oy = 0.0, double oz = 0.0, double h1y = 1.43, double h1z = 1.11,
    double h2y = -1.43, double h2z = 1.11) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {ox, oy, oz}, 0},
      {1, {0.0, h1y, h1z}, 0},
      {1, {0.0, h2y, h2z}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {2, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
  };
  std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{180.0, 1.0}}}, {0, 0, {{42.0, 1.0}}}, {0, 0, {{10.5, 1.0}}}, {0, 0, {{2.8, 1.0}}},
      {0, 0, {{0.72, 1.0}}},  {0, 1, {{12.0, 1.0}}}, {0, 1, {{3.0, 1.0}}},  {0, 1, {{0.8, 1.0}}},
      {0, 2, {{2.2, 1.0}}},   {1, 0, {{10.0, 1.0}}}, {1, 0, {{2.2, 1.0}}},  {1, 0, {{0.48, 1.0}}},
      {1, 1, {{1.4, 1.0}}},   {2, 0, {{10.0, 1.0}}}, {2, 0, {{2.2, 1.0}}},  {2, 0, {{0.48, 1.0}}},
      {2, 1, {{1.4, 1.0}}},
  };
  return {make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis),
          make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis)};
}

void test_3205_x2c_pyscf_oracle_and_derivatives() {
  const auto [obs, aux] = make_h2o_sto3g_df();

  // 1. Exact parity against independent PySCF sfx2c1e() oracle on H2O STO-3G:
  //    PySCF trace(h_nr)  = -74.822710718153402
  //    PySCF trace(h_x2c) = -74.840814889867332
  //    PySCF ||h_x2c - h_nr||_F = 0.017294952922126
  generativeqc::integrals::X2c1eOptions full_opts{};
  full_opts.variant = generativeqc::integrals::X2c1eVariant::FullX2c1e;
  full_opts.uncontract = true;
  const auto st_full = generativeqc::integrals::build_x2c_1e_state(obs, true, full_opts);
  const std::size_t n = st_full.nbf;
  double tr_nr = 0.0, tr_x2c = 0.0, fro_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    tr_nr += st_full.hcore_nonrel[i * n + i];
    tr_x2c += st_full.hcore_x2c[i * n + i];
    for (std::size_t j = 0; j < n; ++j) {
      const double diff = st_full.hcore_x2c[i * n + j] - st_full.hcore_nonrel[i * n + j];
      fro_sq += diff * diff;
    }
  }
  const double fro = std::sqrt(fro_sq);
  constexpr double kPyscfTrNr = -74.822710718153402;
  constexpr double kPyscfTrX2c = -74.840814889867332;
  constexpr double kPyscfFro = 0.017294952922126;
  require(std::abs(tr_nr - kPyscfTrNr) < 1.0e-10,
          "h_nr trace vs PySCF mismatch: " + std::to_string(std::abs(tr_nr - kPyscfTrNr)));
  require(
      std::abs(tr_x2c - kPyscfTrX2c) < 1.0e-10,
      "h_x2c trace vs PySCF sfx2c1e mismatch: " + std::to_string(std::abs(tr_x2c - kPyscfTrX2c)));
  require(std::abs(fro - kPyscfFro) < 1.0e-10, "||h_x2c - h_nr||_F vs PySCF sfx2c1e mismatch: " +
                                                   std::to_string(std::abs(fro - kPyscfFro)));

  // Verify `include_pvp = false` omits W and dW without altering S/T/V.
  const auto rel_no_pvp =
      generativeqc::integrals::build_relativistic_one_electron_integrals(obs, true, false);
  require(rel_no_pvp.pvp.empty() && rel_no_pvp.pvp_derivative.empty(),
          "include_pvp=false must omit pvp and pvp_derivative");
  require(rel_no_pvp.overlap.size() == n * n && rel_no_pvp.nuclear_derivative.size() == 9 * n * n,
          "include_pvp=false must retain nonrelativistic one-electron integrals and derivatives");

  // 2. Verify analytic dh^{X2C}/dR against 4-point Richardson FD for BOTH full X2C-1e and
  // DLU-X2C-1e! Use h = 1e-3 bohr: 4-point Richardson truncation is O(h^4) ~ 1e-12 while
  // avoiding the O(c^2 * eps / h) Dirac-eigensolver roundoff amplification seen at h = 1e-4.
  constexpr double kStep = 1.0e-3;
  for (bool use_dlu : {false, true}) {
    generativeqc::integrals::X2c1eOptions opts{};
    opts.variant = use_dlu ? generativeqc::integrals::X2c1eVariant::DluLocalR
                           : generativeqc::integrals::X2c1eVariant::FullX2c1e;
    opts.uncontract = true;
    const auto st0 = generativeqc::integrals::build_x2c_1e_state(obs, true, opts);
    double max_err = 0.0;
    for (std::size_t coord = 0; coord < 9; ++coord) {
      auto make_disp = [&](double delta) {
        auto copy = obs;
        copy.atoms[coord / 3].position[coord % 3] += delta;
        return generativeqc::integrals::build_x2c_1e_state(copy, false, opts);
      };
      const auto st_p1 = make_disp(kStep);
      const auto st_m1 = make_disp(-kStep);
      const auto st_p2 = make_disp(2.0 * kStep);
      const auto st_m2 = make_disp(-2.0 * kStep);
      for (std::size_t k = 0; k < n * n; ++k) {
        const double d1 = (st_p1.hcore_x2c[k] - st_m1.hcore_x2c[k]) / (2.0 * kStep);
        const double d2 = (st_p2.hcore_x2c[k] - st_m2.hcore_x2c[k]) / (4.0 * kStep);
        const double fd = (4.0 * d1 - d2) / 3.0;
        const double analytic = st0.hcore_x2c_derivative[coord * n * n + k];
        update_max_finite_err(max_err, analytic, fd, "X2C dh/dR");
      }
    }
    std::cout << "[INFO] #3205 " << (use_dlu ? "DLU-X2C-1e" : "Full X2C-1e")
              << " dh/dR Richardson FD max_err=" << max_err << "\n";
    require(max_err < 1.0e-7, std::string(use_dlu ? "DLU-X2C-1e" : "Full X2C-1e") +
                                  " dh^{X2C}/dR Richardson FD mismatch");
    std::cout << "[PASS] #3205 " << (use_dlu ? "DLU-X2C-1e" : "Full X2C-1e")
              << " H2O PySCF sfx2c1e err=" << std::abs(tr_x2c - kPyscfTrX2c)
              << ", dh/dR FD max_err=" << max_err << "\n";
  }
}

void test_3205_delta_sr_and_delta_cv_forces_fd() {
  const auto [obs, aux] = make_h2o_sto3g_df();
  constexpr double kStep = 5.0e-4;

  // 1. ΔCV (all-active n_frozen_cv=0 minus frozen-core n_frozen_valence=1) on H2O!
  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  cv_opts.compute_forces = true;
  const auto cv0 = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obs, aux, cv_opts);
  require(cv0.n_occ == 5, "H2O must have 5 occupied orbitals");
  require(cv0.delta_cv_energy < -1.0e-6,
          "H2O ΔCV must be negative and non-trivial: got " + std::to_string(cv0.delta_cv_energy));

  double max_cv_err = 0.0, max_val_err = 0.0, max_all_err = 0.0;
  cv_opts.compute_forces = false;
  for (std::size_t coord = 0; coord < 9; ++coord) {
    auto obsp = obs, auxp = aux, obsm = obs, auxm = aux;
    obsp.atoms[coord / 3].position[coord % 3] += kStep;
    auxp.atoms[coord / 3].position[coord % 3] += kStep;
    obsm.atoms[coord / 3].position[coord % 3] -= kStep;
    auxm.atoms[coord / 3].position[coord % 3] -= kStep;
    const auto cvp = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obsp, auxp, cv_opts);
    const auto cvm = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obsm, auxm, cv_opts);
    const double fd_val = -(cvp.mp2_valence_energy - cvm.mp2_valence_energy) / (2.0 * kStep);
    const double fd_all = -(cvp.mp2_cv_energy - cvm.mp2_cv_energy) / (2.0 * kStep);
    const double fd_dcv = -(cvp.delta_cv_energy - cvm.delta_cv_energy) / (2.0 * kStep);
    update_max_finite_err(max_val_err, cv0.mp2_valence_forces[coord], fd_val, "ΔCV valence");
    update_max_finite_err(max_all_err, cv0.mp2_cv_forces[coord], fd_all, "ΔCV all-active");
    update_max_finite_err(max_cv_err, cv0.delta_cv_forces[coord], fd_dcv, "ΔCV diff");
  }
  require(max_val_err < 1.0e-7 && max_all_err < 1.0e-7 && max_cv_err < 1.0e-7,
          "H2O ΔCV analytic force FD mismatch: val=" + std::to_string(max_val_err) +
              " cv=" + std::to_string(max_all_err) + " dCV=" + std::to_string(max_cv_err));
  std::cout << "[PASS] #3205 H2O ΔCV=" << cv0.delta_cv_energy
            << " Ha, all 9 force axes FD max_err=" << max_cv_err << " Eh/bohr\n";

  // 2. ΔSR (both Full X2C-1e and DLU-X2C-1e) at DF-HF and total DF-MP2 on H2O!
  for (bool use_dlu : {false, true}) {
    generativeqc::f12::F12CorrectionOptions sr_opts{};
    sr_opts.n_frozen_valence = 1;
    sr_opts.compute_forces = true;
    sr_opts.x2c.variant = use_dlu ? generativeqc::integrals::X2c1eVariant::DluLocalR
                                  : generativeqc::integrals::X2c1eVariant::FullX2c1e;
    sr_opts.x2c.uncontract = true;
    const auto sr0 = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, sr_opts);
    require(sr0.delta_sr_hf_energy < -0.03 && sr0.delta_sr_hf_energy > -0.05,
            "H2O ΔSR(HF) should be near -0.0393 Ha");

    double max_sr_hf_err = 0.0, max_sr_tot_err = 0.0;
    sr_opts.compute_forces = false;
    for (std::size_t coord = 0; coord < 9; ++coord) {
      auto obsp = obs, auxp = aux, obsm = obs, auxm = aux;
      obsp.atoms[coord / 3].position[coord % 3] += kStep;
      auxp.atoms[coord / 3].position[coord % 3] += kStep;
      obsm.atoms[coord / 3].position[coord % 3] -= kStep;
      auxm.atoms[coord / 3].position[coord % 3] -= kStep;
      const auto srp = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obsp, auxp, sr_opts);
      const auto srm = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obsm, auxm, sr_opts);
      const double fd_hf = -(srp.delta_sr_hf_energy - srm.delta_sr_hf_energy) / (2.0 * kStep);
      const double fd_tot =
          -(srp.delta_sr_total_energy - srm.delta_sr_total_energy) / (2.0 * kStep);
      update_max_finite_err(max_sr_hf_err, sr0.delta_sr_hf_forces[coord], fd_hf, "ΔSR HF");
      update_max_finite_err(max_sr_tot_err, sr0.delta_sr_total_forces[coord], fd_tot, "ΔSR total");
    }
    require(max_sr_hf_err < 1.0e-7 && max_sr_tot_err < 1.0e-7,
            std::string(use_dlu ? "DLU-X2C-1e" : "Full X2C-1e") +
                " H2O ΔSR force FD mismatch: hf=" + std::to_string(max_sr_hf_err) +
                " tot=" + std::to_string(max_sr_tot_err));
    std::cout << "[PASS] #3205 " << (use_dlu ? "DLU-X2C-1e" : "Full X2C-1e")
              << " H2O ΔSR_HF=" << sr0.delta_sr_hf_energy
              << " ΔSR_tot=" << sr0.delta_sr_total_energy
              << " Ha, 9-axis force FD max_err=" << max_sr_tot_err << " Eh/bohr\n";
  }

  // 3. Mixed DLU-X2C-1e + scalar ECP10MDF on HBr (Br carries ECP10MDF identically on both sides,
  //    while H is treated with atomic DLU-X2C-1e).
  const std::vector<generativeqc::core::Atom> hbr_atoms{{35, {0.0, 0.0, 0.0}, 0},
                                                        {1, {0.0, 0.0, 2.67}, 0}};
  const std::vector<generativeqc::core::Shell> hbr_obs_shells{
      {0, 0, {{18.5, 0.4}, {6.2, 0.6}}},
      {0, 0, {{1.8, 1.0}}},
      {0, 0, {{0.42, 1.0}}},
      {0, 1, {{12.4, 0.5}, {3.8, 0.5}}},
      {0, 1, {{1.15, 1.0}}},
      {0, 1, {{0.31, 1.0}}},
      {0, 2, {{5.2, 0.6}, {1.65, 0.4}}},
      {0, 2, {{0.55, 1.0}}},
      {1, 0, {{3.42, 0.5}, {0.62, 0.5}}},
      {1, 0, {{0.17, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> hbr_aux_shells{
      {0, 0, {{24.0, 1.0}}}, {0, 0, {{7.0, 1.0}}}, {0, 0, {{2.0, 1.0}}}, {0, 0, {{0.5, 1.0}}},
      {0, 1, {{10.0, 1.0}}}, {0, 1, {{2.6, 1.0}}}, {0, 1, {{0.7, 1.0}}}, {0, 2, {{4.0, 1.0}}},
      {0, 2, {{1.1, 1.0}}},  {1, 0, {{8.0, 1.0}}}, {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},
  };
  auto hbr_obs = make_system(hbr_atoms, hbr_obs_shells, generativeqc::core::kSphericalBasis);
  auto hbr_aux = make_system(hbr_atoms, hbr_aux_shells, generativeqc::core::kSphericalBasis);
  require(generativeqc::integrals::attach_small_core_mdf_ecp(hbr_obs) == 1,
          "must attach Br ECP10MDF");

  generativeqc::f12::F12CorrectionOptions mixed_opts{};
  mixed_opts.n_frozen_valence = 9;
  mixed_opts.compute_forces = true;
  mixed_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
  mixed_opts.x2c.uncontract = true;
  const auto hbr0 = generativeqc::f12::compute_delta_sr_df_mp2_cpu(hbr_obs, hbr_aux, mixed_opts);
  mixed_opts.compute_forces = false;
  auto hbr_obsp = hbr_obs, hbr_auxp = hbr_aux, hbr_obsm = hbr_obs, hbr_auxm = hbr_aux;
  hbr_obsp.atoms[1].position[2] += kStep;
  hbr_auxp.atoms[1].position[2] += kStep;
  hbr_obsm.atoms[1].position[2] -= kStep;
  hbr_auxm.atoms[1].position[2] -= kStep;
  const auto hbrp = generativeqc::f12::compute_delta_sr_df_mp2_cpu(hbr_obsp, hbr_auxp, mixed_opts);
  const auto hbrm = generativeqc::f12::compute_delta_sr_df_mp2_cpu(hbr_obsm, hbr_auxm, mixed_opts);
  const double fd_hbr_hf = -(hbrp.delta_sr_hf_energy - hbrm.delta_sr_hf_energy) / (2.0 * kStep);
  const double fd_hbr = -(hbrp.delta_sr_total_energy - hbrm.delta_sr_total_energy) / (2.0 * kStep);
  const double err_hbr_hf = std::abs(hbr0.delta_sr_hf_forces[5] - fd_hbr_hf);
  const double err_hbr = std::abs(hbr0.delta_sr_total_forces[5] - fd_hbr);
  std::cout << "[INFO] HBr mixed DLU+ECP: hf_ana=" << hbr0.delta_sr_hf_forces[5]
            << " hf_fd=" << fd_hbr_hf << " err_hf=" << err_hbr_hf
            << " tot_ana=" << hbr0.delta_sr_total_forces[5] << " tot_fd=" << fd_hbr
            << " err_tot=" << err_hbr << "\n";
  require(std::isfinite(err_hbr_hf) && err_hbr_hf < 1.0e-7,
          "Mixed DLU-X2C-1e + ECP10MDF HBr ΔSR HF force FD mismatch");
  require(std::isfinite(err_hbr) && err_hbr < 1.0e-7,
          "Mixed DLU-X2C-1e + ECP10MDF HBr ΔSR force FD mismatch");
  std::cout << "[PASS] #3205 Mixed DLU-X2C-1e + Br ECP10MDF HBr ΔSR_tot="
            << hbr0.delta_sr_total_energy << " Ha, H-z force FD err=" << err_hbr << " Eh/bohr\n";

  // 4. Larger-basis validation (split-valence + polarization H2O, nbf=19, n_ov=70) verifying
  //    the shared matrix-free GMRES CPHF response and weighted DF derivative contraction.
  const std::vector<generativeqc::core::Atom> dz_atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.43, 1.11}, 0},
      {1, {0.0, -1.43, 1.11}, 0},
  };
  const std::vector<generativeqc::core::Shell> dz_obs_shells{
      {0,
       0,
       {{5484.6717, 0.0018311},
        {825.23495, 0.0139501},
        {188.04696, 0.0684451},
        {52.9645, 0.2327143},
        {16.89757, 0.4701929},
        {5.7996353, 0.3585209}}},
      {0, 0, {{15.539616, -0.1107775}, {3.5999336, -0.1480263}, {1.0137618, 1.1307670}}},
      {0, 0, {{0.2700058, 1.0}}},
      {0, 1, {{15.539616, 0.0708743}, {3.5999336, 0.3397528}, {1.0137618, 0.7271586}}},
      {0, 1, {{0.2700058, 1.0}}},
      {0, 2, {{0.80, 1.0}}},
      {1, 0, {{18.731137, 0.0334946}, {2.8253937, 0.23472695}, {0.6401217, 0.81375733}}},
      {1, 0, {{0.1612778, 1.0}}},
      {2, 0, {{18.731137, 0.0334946}, {2.8253937, 0.23472695}, {0.6401217, 0.81375733}}},
      {2, 0, {{0.1612778, 1.0}}},
  };
  const auto dz_obs = make_system(dz_atoms, dz_obs_shells, generativeqc::core::kSphericalBasis);
  const auto dz_aux = make_system(dz_atoms, aux.shells, generativeqc::core::kSphericalBasis);
  generativeqc::f12::F12CorrectionOptions dz_opts{};
  dz_opts.n_frozen_valence = 1;
  dz_opts.n_frozen_cv = 0;
  dz_opts.compute_forces = true;
  const auto dz0 = generativeqc::f12::compute_delta_cv_df_mp2_cpu(dz_obs, dz_aux, dz_opts);
  dz_opts.compute_forces = false;
  auto dz_obsp = dz_obs, dz_auxp = dz_aux, dz_obsm = dz_obs, dz_auxm = dz_aux;
  dz_obsp.atoms[1].position[2] += kStep;
  dz_auxp.atoms[1].position[2] += kStep;
  dz_obsm.atoms[1].position[2] -= kStep;
  dz_auxm.atoms[1].position[2] -= kStep;
  const auto dzp = generativeqc::f12::compute_delta_cv_df_mp2_cpu(dz_obsp, dz_auxp, dz_opts);
  const auto dzm = generativeqc::f12::compute_delta_cv_df_mp2_cpu(dz_obsm, dz_auxm, dz_opts);
  double dz_err = 0.0;
  update_max_finite_err(dz_err, dz0.delta_cv_forces[5],
                        -(dzp.delta_cv_energy - dzm.delta_cv_energy) / (2.0 * kStep),
                        "larger-basis H2O ΔCV");
  require(dz_err < 1.0e-7, "larger-basis H2O ΔCV force FD mismatch: " + std::to_string(dz_err));
  std::cout << "[PASS] #3205 Larger-basis H2O (nbf=19, n_ov=70) ΔCV=" << dz0.delta_cv_energy
            << " Ha, H1-z force FD err=" << dz_err << " Eh/bohr\n";

  // 5. Validation guards: reject metric_relative_threshold outside [0, 1) and reject splitting
  //    degenerate occupied orbitals (Ne 2p shell).
  for (double bad_thresh : {1.0, 2.5, -1.0e-3, std::numeric_limits<double>::quiet_NaN()}) {
    generativeqc::f12::F12CorrectionOptions bad_opts{};
    bad_opts.metric_relative_threshold = bad_thresh;
    bad_opts.compute_forces = false;
    bool threw = false;
    try {
      (void)generativeqc::f12::compute_delta_cv_df_mp2_cpu(obs, aux, bad_opts);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "must reject invalid metric_relative_threshold");
  }
  {
    const std::vector<generativeqc::core::Atom> ne_atoms{{10, {0.0, 0.0, 0.0}, 0}};
    const std::vector<generativeqc::core::Shell> ne_obs_shells{
        {0, 0, {{209.5, 0.15}, {38.2, 0.54}, {10.3, 0.44}}},
        {0, 0, {{8.5, -0.10}, {2.0, 0.40}, {0.65, 0.70}}},
        {0, 0, {{0.22, 1.0}}},
        {0, 1, {{8.5, 0.16}, {2.0, 0.61}, {0.65, 0.39}}},
        {0, 1, {{0.22, 1.0}}},
    };
    const std::vector<generativeqc::core::Shell> ne_aux_shells{
        {0, 0, {{120.0, 1.0}}}, {0, 0, {{25.0, 1.0}}}, {0, 0, {{5.0, 1.0}}}, {0, 0, {{1.0, 1.0}}},
        {0, 1, {{6.0, 1.0}}},   {0, 1, {{1.5, 1.0}}},  {0, 2, {{2.0, 1.0}}},
    };
    const auto ne_obs = make_system(ne_atoms, ne_obs_shells, generativeqc::core::kSphericalBasis);
    const auto ne_aux = make_system(ne_atoms, ne_aux_shells, generativeqc::core::kSphericalBasis);
    generativeqc::f12::F12CorrectionOptions split_opts{};
    split_opts.n_frozen_valence = 3;  // Splits 3-fold degenerate Ne 2p shell (orbitals 2, 3, 4).
    split_opts.n_frozen_cv = 1;
    split_opts.compute_forces = true;
    bool threw_deg = false;
    try {
      (void)generativeqc::f12::compute_delta_cv_df_mp2_cpu(ne_obs, ne_aux, split_opts);
    } catch (const std::invalid_argument&) {
      threw_deg = true;
    }
    require(threw_deg, "must reject frozen-core boundary splitting degenerate occupied orbitals");
  }
  std::cout
      << "[PASS] #3205 Input validation guards (metric threshold & degenerate frozen split)\n";
}

void test_3202_tplus_and_kohn_tf12() {
  // 1. Native AOT (T+) energy + exact cotangent FD verification + guards!
  const std::vector<double> mp2{0.0, -0.045, -0.062, -0.051};
  const std::vector<double> f12{0.0, -0.018, -0.021, -0.015};
  const std::vector<double> trip{0.0, -0.0012, -0.0024, -0.0018};
  const std::array<bool, 4> inactive{true, false, false, false};

  const auto tp = generativeqc::f12::compute_tplus_correction_cpu(mp2, f12, trip, inactive);
  double expected_e = 0.0;
  for (std::size_t i = 1; i < 4; ++i) {
    expected_e += ((mp2[i] + f12[i]) / mp2[i]) * trip[i];
  }
  require(std::abs(tp.energy - expected_e) < 1.0e-14, "(T+) energy formula mismatch");
  require(
      tp.mp2_cotangent[0] == 0.0 && tp.f12_cotangent[0] == 0.0 && tp.triples_cotangent[0] == 0.0,
      "(T+) inactive slot must have zero cotangents");

  constexpr double kH = 1.0e-6;
  for (std::size_t i = 1; i < 4; ++i) {
    auto mp2p = mp2, mp2m = mp2;
    mp2p[i] += kH;
    mp2m[i] -= kH;
    const double dm =
        (generativeqc::f12::compute_tplus_correction_cpu(mp2p, f12, trip, inactive).energy -
         generativeqc::f12::compute_tplus_correction_cpu(mp2m, f12, trip, inactive).energy) /
        (2.0 * kH);
    auto f12p = f12, f12m = f12;
    f12p[i] += kH;
    f12m[i] -= kH;
    const double df =
        (generativeqc::f12::compute_tplus_correction_cpu(mp2, f12p, trip, inactive).energy -
         generativeqc::f12::compute_tplus_correction_cpu(mp2, f12m, trip, inactive).energy) /
        (2.0 * kH);
    auto tp_p = trip, tp_m = trip;
    tp_p[i] += kH;
    tp_m[i] -= kH;
    const double dt =
        (generativeqc::f12::compute_tplus_correction_cpu(mp2, f12, tp_p, inactive).energy -
         generativeqc::f12::compute_tplus_correction_cpu(mp2, f12, tp_m, inactive).energy) /
        (2.0 * kH);
    require(std::abs(tp.mp2_cotangent[i] - dm) < 1.0e-10 &&
                std::abs(tp.f12_cotangent[i] - df) < 1.0e-10 &&
                std::abs(tp.triples_cotangent[i] - dt) < 1.0e-10,
            "(T+) cotangent FD mismatch");
  }

  // Guard: active zero MP2 denominator must throw.
  bool threw_zero = false;
  try {
    (void)generativeqc::f12::compute_tplus_correction_cpu(mp2, f12, trip);
  } catch (const std::invalid_argument&) {
    threw_zero = true;
  }
  require(threw_zero, "(T+) must reject active zero MP2 denominator");
  std::cout << "[PASS] #3202 Native AOT (T+) E=" << tp.energy
            << " Ha, all 3 cotangents match FD (<1e-10), guards verified\n";

  // 2. Native AOT energy-only Köhn (T)-F12 (RHF singlets):
  constexpr std::size_t kNo = 2, kNv = 3, kNx = 2;
  const std::vector<double> eps_o{-0.95, -0.45};
  const std::vector<double> eps_v{0.35, 0.72, 1.25};
  const std::vector<double> eps_x{2.10, 3.40};
  std::vector<double> t1(kNo * kNv, 0.0);
  std::vector<double> t2(kNo * kNo * kNv * kNv, 0.0);
  std::vector<double> v_ovov(kNo * kNv * kNo * kNv, 0.0);
  std::vector<double> v_vvvo(kNv * kNv * kNv * kNo, 0.0);
  std::vector<double> v_ooov(kNo * kNo * kNo * kNv, 0.0);
  std::vector<double> f_vc(kNo * kNv * kNv * kNx, 0.0);
  std::vector<double> c_til(kNo * kNo * kNx * kNv, 0.0);
  std::vector<double> w_cabs(kNo * kNo * kNo * kNv * kNv * kNx, 0.0);
  std::vector<double> v_cabs(kNo * kNo * kNo * kNv * kNv * kNx, 0.0);

  auto fill_det = [](std::vector<double>& v, double scale, double freq) {
    for (std::size_t idx = 0; idx < v.size(); ++idx) {
      v[idx] = scale * std::sin(freq * static_cast<double>(idx + 1));
    }
  };
  fill_det(t1, 0.03, 0.71);
  fill_det(t2, 0.05, 0.43);
  // Symmetrize t2[i,j,a,b] = t2[j,i,b,a].
  for (std::size_t i = 0; i < kNo; ++i)
    for (std::size_t j = 0; j < kNo; ++j)
      for (std::size_t a = 0; a < kNv; ++a)
        for (std::size_t b = 0; b < kNv; ++b) {
          const std::size_t p1 = ((i * kNo + j) * kNv + a) * kNv + b;
          const std::size_t p2 = ((j * kNo + i) * kNv + b) * kNv + a;
          const double sym = 0.5 * (t2[p1] + t2[p2]);
          t2[p1] = t2[p2] = sym;
        }
  fill_det(v_ovov, 0.12, 0.37);
  fill_det(v_vvvo, 0.09, 0.53);
  fill_det(v_ooov, 0.08, 0.61);
  fill_det(f_vc, 0.04, 0.29);
  fill_det(c_til, 0.06, 0.83);
  fill_det(w_cabs, 0.02, 0.47);
  fill_det(v_cabs, 0.02, 0.47);

  // Guard checks: reject UHF and reject force requests (#3202).
  bool threw_uhf = false, threw_force = false;
  try {
    (void)generativeqc::f12::compute_kohn_tf12_energy_cpu(
        kNo, kNv, kNx, eps_o, eps_v, eps_x, t1, t2, v_ovov, v_vvvo, v_ooov, f_vc, c_til, w_cabs,
        v_cabs, /*is_closed_shell_singlet=*/false, /*request_forces=*/false);
  } catch (const std::invalid_argument&) {
    threw_uhf = true;
  }
  try {
    (void)generativeqc::f12::compute_kohn_tf12_energy_cpu(
        kNo, kNv, kNx, eps_o, eps_v, eps_x, t1, t2, v_ovov, v_vvvo, v_ooov, f_vc, c_til, w_cabs,
        v_cabs, /*is_closed_shell_singlet=*/true, /*request_forces=*/true);
  } catch (const std::invalid_argument&) {
    threw_force = true;
  }
  require(threw_uhf && threw_force, "Köhn (T)-F12 must enforce RHF-singlet and energy-only guards");

  // Zero-geminal reduction check: must match conventional (T) identically!
  const auto res_zero = generativeqc::f12::compute_kohn_tf12_energy_cpu(
      kNo, kNv, 0, eps_o, eps_v, {}, t1, t2, v_ovov, v_vvvo, v_ooov);
  require(res_zero.f12_virtual_coupling_energy == 0.0 && res_zero.f12_cabs_triples_energy == 0.0 &&
              res_zero.total_tf12_energy == res_zero.conventional_triples_energy,
          "zero-geminal Köhn (T)-F12 must reduce identically to conventional (T)");

  // Full Köhn (T)-F12 with nonzero virtual coupling + CABS block:
  const auto res_full = generativeqc::f12::compute_kohn_tf12_energy_cpu(
      kNo, kNv, kNx, eps_o, eps_v, eps_x, t1, t2, v_ovov, v_vvvo, v_ooov, f_vc, c_til, w_cabs,
      v_cabs);
  require(std::abs(res_full.conventional_triples_energy - res_zero.conventional_triples_energy) <
              1.0e-15,
          "conventional (T) baseline must be unchanged");
  require(std::abs(res_full.f12_virtual_coupling_energy) > 1.0e-7 &&
              std::abs(res_full.f12_cabs_triples_energy) > 1.0e-7,
          "nonzero geminal coupling must produce nonzero virtual and CABS (T)-F12 increments");
  require(res_full.contraction_work > 0, "Köhn (T)-F12 must report AOT contraction work");

  // Independent direct-formula component reference (no AOT kernels) for both F12 increments.
  {
    constexpr std::array<std::array<std::size_t, 3>, 6> kPerms{{
        {0, 1, 2},
        {0, 2, 1},
        {1, 0, 2},
        {1, 2, 0},
        {2, 0, 1},
        {2, 1, 0},
    }};
    double ref_conv = 0.0;
    double ref_tot_vir = 0.0;
    double ref_cabs = 0.0;
    const std::size_t vv = kNv * kNv;
    const std::size_t vvv = vv * kNv;
    for (std::size_t i = 0; i < kNo; ++i) {
      for (std::size_t j = 0; j < kNo; ++j) {
        for (std::size_t k = 0; k < kNo; ++k) {
          const std::array<std::size_t, 3> occ{i, j, k};
          std::vector<double> w0(vvv, 0.0), dw(vvv, 0.0), v0(vvv, 0.0), vt(vvv, 0.0);
          for (const auto& perm : kPerms) {
            const std::size_t pi = occ[perm[0]], pj = occ[perm[1]], pk = occ[perm[2]];
            for (std::size_t ap = 0; ap < kNv; ++ap) {
              for (std::size_t bp = 0; bp < kNv; ++bp) {
                for (std::size_t cp = 0; cp < kNv; ++cp) {
                  double val0 = 0.0;
                  for (std::size_t d = 0; d < kNv; ++d) {
                    val0 += v_vvvo[((bp * kNv + d) * kNv + ap) * kNo + pi] *
                            t2[((pj * kNo + pk) * kNv + d) * kNv + cp];
                  }
                  for (std::size_t l = 0; l < kNo; ++l) {
                    val0 -= v_ooov[((l * kNo + pj) * kNo + pk) * kNv + cp] *
                            t2[((pi * kNo + l) * kNv + ap) * kNv + bp];
                  }
                  double val_f12 = 0.0;
                  for (std::size_t x = 0; x < kNx; ++x) {
                    val_f12 += f_vc[((pi * kNv + ap) * kNv + bp) * kNx + x] *
                               c_til[((pj * kNo + pk) * kNx + x) * kNv + cp];
                  }
                  std::array<std::size_t, 3> dst{};
                  dst[perm[0]] = ap;
                  dst[perm[1]] = bp;
                  dst[perm[2]] = cp;
                  const std::size_t idx = (dst[0] * kNv + dst[1]) * kNv + dst[2];
                  w0[idx] += val0;
                  dw[idx] += val_f12;
                }
              }
            }
          }
          const double e_ijk = eps_o[i] + eps_o[j] + eps_o[k];
          for (std::size_t a = 0; a < kNv; ++a) {
            for (std::size_t b = 0; b < kNv; ++b) {
              for (std::size_t c = 0; c < kNv; ++c) {
                const std::size_t idx = (a * kNv + b) * kNv + c;
                const double disc =
                    v_ovov[(i * kNv + a) * (kNo * kNv) + (j * kNv + b)] * t1[k * kNv + c] +
                    v_ovov[(i * kNv + a) * (kNo * kNv) + (k * kNv + c)] * t1[j * kNv + b] +
                    v_ovov[(j * kNv + b) * (kNo * kNv) + (k * kNv + c)] * t1[i * kNv + a];
                v0[idx] = w0[idx] + disc;
                vt[idx] = w0[idx] + dw[idx] + disc;
              }
            }
          }
          for (std::size_t a = 0; a < kNv; ++a) {
            for (std::size_t b = 0; b < kNv; ++b) {
              for (std::size_t c = 0; c < kNv; ++c) {
                const double denom = e_ijk - eps_v[a] - eps_v[b] - eps_v[c];
                const std::size_t abc = (a * kNv + b) * kNv + c;
                const std::size_t bca = (b * kNv + c) * kNv + a;
                const std::size_t cab = (c * kNv + a) * kNv + b;
                const std::size_t cba = (c * kNv + b) * kNv + a;
                ref_conv +=
                    (1.0 / 3.0) * (4.0 * w0[abc] + w0[bca] + w0[cab]) * (v0[abc] - v0[cba]) / denom;
                const double wt_abc = w0[abc] + dw[abc];
                const double wt_bca = w0[bca] + dw[bca];
                const double wt_cab = w0[cab] + dw[cab];
                ref_tot_vir +=
                    (1.0 / 3.0) * (4.0 * wt_abc + wt_bca + wt_cab) * (vt[abc] - vt[cba]) / denom;
              }
              for (std::size_t x = 0; x < kNx; ++x) {
                const std::size_t off = ((i * kNo + j) * kNo + k) * vv * kNx;
                const double w_abx = w_cabs[off + (a * kNv + b) * kNx + x];
                const double w_bax = w_cabs[off + (b * kNv + a) * kNx + x];
                const double v_abx = v_cabs[off + (a * kNv + b) * kNx + x];
                const double d_cabs = e_ijk - eps_v[a] - eps_v[b] - eps_x[x];
                ref_cabs += (2.0 * w_abx - w_bax) * v_abx / d_cabs;
              }
            }
          }
        }
      }
    }
    const double ref_vir_inc = ref_tot_vir - ref_conv;
    require(std::abs(res_full.f12_virtual_coupling_energy - ref_vir_inc) < 1.0e-13,
            "Köhn (T)-F12 virtual coupling increment must match independent reference");
    require(std::abs(res_full.f12_cabs_triples_energy - ref_cabs) < 1.0e-13,
            "Köhn (T)-F12 CABS triples increment must match independent reference");
  }

  // Guard checks: reject singular virtual and CABS triples denominators before dividing.
  {
    const std::vector<double> deg_o{0.5};
    const std::vector<double> deg_v{0.5};
    const std::vector<double> zero_t1(1, 0.0), zero_t2(1, 0.0), zero_ovov(1, 0.0),
        zero_vvvo(1, 0.0), zero_ooov(1, 0.0);
    bool threw_vir_denom = false;
    try {
      (void)generativeqc::f12::compute_kohn_tf12_energy_cpu(
          1, 1, 0, deg_o, deg_v, {}, zero_t1, zero_t2, zero_ovov, zero_vvvo, zero_ooov);
    } catch (const std::invalid_argument&) {
      threw_vir_denom = true;
    }
    require(threw_vir_denom, "Köhn (T)-F12 must reject singular virtual triples denominator");

    const std::vector<double> ok_o{-0.5}, ok_v{0.5}, bad_x{-2.5};
    // e_ijk - eps_v - eps_v - eps_x = -1.5 - 0.5 - 0.5 - (-2.5) = 0.0
    const std::vector<double> zero_cabs(1, 0.0);
    bool threw_cabs_denom = false;
    try {
      (void)generativeqc::f12::compute_kohn_tf12_energy_cpu(
          1, 1, 1, ok_o, ok_v, bad_x, zero_t1, zero_t2, zero_ovov, zero_vvvo, zero_ooov, {}, {},
          zero_cabs, zero_cabs);
    } catch (const std::invalid_argument&) {
      threw_cabs_denom = true;
    }
    require(threw_cabs_denom, "Köhn (T)-F12 must reject singular CABS triples denominator");
  }

  // Independent PySCF 2.14.0 molecular CCSD(T) oracle on LiH STO-3G (R = 3.015 bohr, no=2, nv=4):
  // directly validates native `compute_kohn_tf12_energy_cpu` zero-geminal reduction against
  // `pyscf.cc.CCSD(mf).ccsd_t()` to < 1e-12 Ha (cross-checked in test_f12_tf12_kohn_compiler.py).
  {
    constexpr double kPyscfLihCcsdT = -8.3934469146367228e-06;
    const std::vector<double> lih_eps_o{-2.3486572281423133, -0.28565635435054959};
    const std::vector<double> lih_eps_v{0.07825682448912874, 0.16393878777655535,
                                        0.16393878777655546, 0.54897093229146632};
    const std::vector<double> lih_t1{0.00030381208645912944,  2.7733008151453425e-17,
                                     -4.392895520573889e-17,  -0.00048425552956516191,
                                     0.038952326766871277,    -1.8845498133499245e-15,
                                     -3.6858615074171487e-17, 0.0036788333984649922};
    const std::vector<double> lih_t2{
        -0.0038089882030668386,  -6.9255518630314337e-18, 6.6164683696336474e-19,
        0.00016918915206115155,  -6.9255518630314337e-18, -0.0018138305057181763,
        -2.6750740265728878e-19, 2.1652158982504487e-19,  6.6164683696336474e-19,
        -2.6750740265728878e-19, -0.0018138305057181763,  4.7260522818750335e-19,
        0.00016918915206115155,  2.1652158982504487e-19,  4.7260522818750335e-19,
        -0.0010695264718716142,  -0.00020406066026120828, 8.6105803102582021e-18,
        8.8136079887916684e-19,  -0.00033975917160793438, 9.0641294283156175e-18,
        -0.0031143650234840003,  -4.8242136167823703e-19, -1.4885869491256759e-18,
        1.3586783022224496e-18,  -4.7581251445127578e-19, -0.0031143650234840003,
        1.3250500680229316e-19,  -0.0010556073440137564,  -2.1932423282719829e-18,
        4.2505939320829155e-19,  -0.00027009963466522201, -0.00020406066026120828,
        9.0641294283156175e-18,  1.3586783022224496e-18,  -0.0010556073440137564,
        8.6105803102582021e-18,  -0.0031143650234840003,  -4.7581251445127578e-19,
        -2.1932423282719829e-18, 8.8136079887916684e-19,  -4.8242136167823703e-19,
        -0.0031143650234840003,  4.2505939320829155e-19,  -0.00033975917160793438,
        -1.4885869491256759e-18, 1.3250500680229316e-19,  -0.00027009963466522201,
        -0.036358995559574982,   -3.6697178404035855e-17, 1.8595896522122804e-17,
        0.059894206043099335,    -3.6697178404035855e-17, -0.027470782224734706,
        -5.0883080838331344e-18, 2.0019141249728227e-16,  1.8595896522122804e-17,
        -5.0883080838331344e-18, -0.027470782224734709,   -1.3351432631279847e-17,
        0.059894206043099335,    2.0019141249728227e-16,  -1.3351432631279847e-17,
        -0.11511183572338946};
    const std::vector<double> lih_v_ovov{
        0.021656277458563414,    1.5144733044072836e-17,  2.4067544396457856e-18,
        -0.002313134336132297,   0.00017895166609038429,  -1.5418287654709839e-18,
        -1.1100783812899512e-18, 0.00050706136725118926,  1.514473304407283e-17,
        0.0098179355178464652,   1.2555668586525594e-18,  1.3558805631229802e-17,
        4.3849319150450895e-18,  0.0074921395353380422,   1.0689662473257809e-18,
        -1.9112855310608673e-17, 2.4067544396457779e-18,  2.3567388749175275e-18,
        0.0098179355178464687,   -4.4537053055385755e-18, -2.9091295311680296e-18,
        8.81814925212439e-19,    0.0074921395353380431,   2.4426628392665365e-19,
        -0.0023131343361323031,  1.355880563122979e-17,   -4.4537053055385801e-18,
        0.0084971885240087402,   0.0016717066891780606,   2.1821807269624476e-17,
        -1.6834219168147474e-18, 0.00012675760838477403,  0.00017895166609036884,
        4.3849319150450718e-18,  -2.9091295311680331e-18, 0.0016717066891780614,
        0.01301864216177903,     1.1590046922618835e-16,  -8.9315230693345135e-18,
        -0.034546571746188727,   -1.5418287654710056e-18, 0.0074921395353380396,
        1.1061300187743418e-18,  2.182180726962443e-17,   1.1590046922618847e-16,
        0.023447536962583303,    1.6885485213619582e-18,  -4.349049443182895e-16,
        -1.1100783812899446e-18, 8.6553455803502341e-19,  0.0074921395353380413,
        -1.6834219168147449e-18, -8.9315230693345197e-18, 3.1691062815736154e-18,
        0.023447536962583306,    6.078082970850712e-18,   0.00050706136725119609,
        -1.9112855310608664e-17, 2.4426628392666342e-19,  0.00012675760838476988,
        -0.034546571746188789,   -4.349049443182898e-16,  6.0780829708507289e-18,
        0.12387738625002112};
    const std::vector<double> lih_v_vvvo{
        0.0018324352760217587,   0.0074243899236909076,   -2.5703138943412879e-17,
        2.9359018080216855e-17,  -2.7792260912767772e-17, -4.8705765611422414e-17,
        0.010411442121653321,    -0.012296617631214202,   -1.0503791077263956e-17,
        2.5726662816099216e-18,  0.010256955320484731,    0.019273009665334118,
        1.0148065656297197e-18,  2.0756721711079153e-18,  3.2184673167533657e-17,
        5.6369734835265939e-17,  -2.8278787302914964e-18, -8.6955743015107659e-18,
        1.3568098747360326e-18,  3.2195837070804844e-18,  0.010256955320484732,
        0.019273009665334122,    -3.4416636212921012e-18, -4.4812639456500113e-18,
        0.004400394004283866,    0.0093622364366329428,   4.4356598854362603e-17,
        2.0467542841173991e-16,  -3.6050094565769971e-18, -7.0666097431204073e-18,
        0.0043025595282687353,   -0.031861383193221203,   -1.0503791077263881e-17,
        2.5726662816099378e-18,  0.010256955320484731,    0.019273009665334118,
        1.4446081589835667e-18,  1.9928820640675036e-18,  3.2184673167533614e-17,
        5.6369734835265976e-17,  -0.0049738903253232492,  0.0057180155339184744,
        4.3983629624399443e-17,  1.5537562663226658e-16,  -2.573772386781225e-17,
        -4.483818020097853e-17,  0.00057476520892455493,  -0.016060924710610731,
        1.4118948599950401e-18,  -3.0052076903209697e-18, -2.202353799648953e-18,
        -5.6469829575329557e-18, 2.0118941687072865e-17,  5.326625299687149e-17,
        -1.1311908030385993e-18, 6.1509212587389158e-18,  3.2139198705652871e-17,
        1.3682369258579059e-16,  -0.0061085938838089339,  -0.019574777913452902,
        -7.5534555688401471e-19, -1.8431472513656333e-18, 1.3037600300702039e-17,
        -3.2492368433269451e-16, -2.8278787302915064e-18, -8.6955743015107444e-18,
        1.3755951846269085e-18,  3.0723629105904386e-18,  0.010256955320484734,
        0.019273009665334122,    -3.4416636212920974e-18, -4.4812639456500113e-18,
        4.3389137344013704e-20,  3.2181650508905649e-18,  -2.2023537996489553e-18,
        -5.6469829575329403e-18, 2.0118941687072868e-17,  5.3266252996871508e-17,
        -2.3481652458386084e-19, -3.5896554484720028e-18, -0.0049738903253232405,
        0.0057180155339184822,   3.7457462502537314e-18,  4.8843120638523702e-17,
        -3.0142431467110176e-17, -5.613214611604456e-17,  0.00057476520892454214,
        -0.016060924710610734,   2.0170766031316871e-18,  -1.2749938206900231e-18,
        -1.0774347395438181e-18, -2.2978062202838676e-18, -0.0061085938838089356,
        -0.019574777913452909,   4.4174548127963696e-19,  2.073707470901316e-17,
        0.0044003940042838642,   0.0093622364366329706,   4.4356598854362603e-17,
        2.0467542841173996e-16,  -3.6050094565769971e-18, -7.0666097431204073e-18,
        0.0043025595282687379,   -0.03186138319322121,    3.2139198705652877e-17,
        1.3682369258579064e-16,  -0.0061085938838089347,  -0.019574777913452898,
        -7.9533049494946891e-19, -2.5806820017912346e-18, 1.3037600300702039e-17,
        -3.2492368433269456e-16, 2.0170766031316886e-18,  -1.2749938206900261e-18,
        -1.1036111456073599e-18, -2.6391944203287192e-18, -0.0061085938838089356,
        -0.019574777913452902,   4.41745481279636e-19,    2.0737074709013185e-17,
        -0.011337296523215534,   -0.04329967171658846,    -3.6720501878526724e-17,
        -5.1366115389487267e-16, -1.9582122950770294e-17, -1.7501815134686574e-17,
        -0.0030318588738243927,  0.13449842353418553};
    const std::vector<double> lih_v_ooov{
        -0.13853595227990162,    -1.9536292872153107e-16, -6.6622023988724216e-17,
        0.052676648680811317,    0.013355961271105303,    1.1682442583690267e-16,
        -6.161606362287277e-17,  -0.040969076667103983,   0.011228986048382459,
        2.7880305061351244e-17,  1.2911701084560251e-18,  -0.0088810728227016796,
        -0.0033618988978761952,  -1.7050156829778241e-17, -1.3984650671702851e-18,
        0.0047366718691502236,   0.011228986048382478,    2.7880305061351281e-17,
        1.2911701084560263e-18,  -0.0088810728227016918,  -0.003361898897876196,
        -1.7050156829778238e-17, -1.3984650671702859e-18, 0.0047366718691502305,
        -0.015920270994577566,   -2.4227768617770077e-17, -2.6524533733857516e-17,
        -0.0068079875489266859,  -0.048502876617262422,   -4.8782233503381776e-16,
        -3.9590426321447653e-17, 0.12702806437232209};
    const auto lih_res = generativeqc::f12::compute_kohn_tf12_energy_cpu(
        2, 4, 0, lih_eps_o, lih_eps_v, {}, lih_t1, lih_t2, lih_v_ovov, lih_v_vvvo, lih_v_ooov);
    const double lih_err = std::abs(lih_res.conventional_triples_energy - kPyscfLihCcsdT);
    require(std::isfinite(lih_err) && lih_err < 1.0e-12 &&
                lih_res.total_tf12_energy == lih_res.conventional_triples_energy,
            "Native Köhn (T)-F12 LiH STO-3G mismatch vs PySCF ccsd_t(): err=" +
                std::to_string(lih_err));
    std::cout << "[PASS] #3202 Native Köhn (T)-F12 LiH STO-3G matches PySCF ccsd_t() err="
              << lih_err << " Ha\n";
  }
  std::cout << "[PASS] #3202 Native AOT Köhn (T)-F12 E_(T)=" << res_full.conventional_triples_energy
            << " dE_vir=" << res_full.f12_virtual_coupling_energy
            << " dE_cabs=" << res_full.f12_cabs_triples_energy
            << " work=" << res_full.contraction_work << "\n";

  // Verify X2C-1e uncontracted working shells preserve radial normalization for steep l=4
  // primitives and reject negative/NaN eigenvalue_threshold.
  {
    const auto g_sys =
        make_system({{6, {0.0, 0.0, 0.0}, 0}}, {{0, 0, {{10.0, 1.0}}}, {0, 4, {{100.0, 1.0}}}},
                    generativeqc::core::kSphericalBasis);
    generativeqc::integrals::X2c1eOptions xopts{};
    xopts.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
    xopts.uncontract = true;
    const auto g_state = generativeqc::integrals::build_x2c_1e_state(g_sys, false, xopts);
    require(g_state.nbf == 10 && std::all_of(g_state.hcore_x2c.begin(), g_state.hcore_x2c.end(),
                                             [](double v) { return std::isfinite(v); }),
            "Uncontracted X2C-1e must handle steep l=4 primitives with radial normalization");
    xopts.eigenvalue_threshold = -1.0;
    bool threw_neg_thresh = false;
    try {
      (void)generativeqc::integrals::build_x2c_1e_state(g_sys, false, xopts);
    } catch (const std::invalid_argument&) {
      threw_neg_thresh = true;
    }
    require(threw_neg_thresh, "X2C-1e must reject negative eigenvalue_threshold");
  }
}

}  // namespace

int main() {
  test_3205_x2c_pyscf_oracle_and_derivatives();
  test_3205_delta_sr_and_delta_cv_forces_fd();
  test_3202_tplus_and_kohn_tf12();
  std::cout << "All #3205 and #3202 native tests passed!\n";
  return 0;
}
