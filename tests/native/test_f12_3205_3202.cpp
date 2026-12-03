#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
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
  full_opts.dlu = false;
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

  // 2. Verify analytic dh^{X2C}/dR against 4-point Richardson FD for BOTH full X2C-1e and
  // DLU-X2C-1e! Use h = 1e-3 bohr: 4-point Richardson truncation is O(h^4) ~ 1e-12 while
  // avoiding the O(c^2 * eps / h) Dirac-eigensolver roundoff amplification seen at h = 1e-4.
  constexpr double kStep = 1.0e-3;
  for (bool use_dlu : {false, true}) {
    generativeqc::integrals::X2c1eOptions opts{};
    opts.dlu = use_dlu;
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
        max_err = std::max(max_err, std::abs(analytic - fd));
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
    max_val_err = std::max(max_val_err, std::abs(cv0.mp2_valence_forces[coord] - fd_val));
    max_all_err = std::max(max_all_err, std::abs(cv0.mp2_cv_forces[coord] - fd_all));
    max_cv_err = std::max(max_cv_err, std::abs(cv0.delta_cv_forces[coord] - fd_dcv));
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
    sr_opts.x2c.dlu = use_dlu;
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
      max_sr_hf_err = std::max(max_sr_hf_err, std::abs(sr0.delta_sr_hf_forces[coord] - fd_hf));
      max_sr_tot_err =
          std::max(max_sr_tot_err, std::abs(sr0.delta_sr_total_forces[coord] - fd_tot));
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
  mixed_opts.x2c.dlu = true;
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
  require(err_hbr < 1.0e-7, "Mixed DLU-X2C-1e + ECP10MDF HBr ΔSR force FD mismatch");
  std::cout << "[PASS] #3205 Mixed DLU-X2C-1e + Br ECP10MDF HBr ΔSR_tot="
            << hbr0.delta_sr_total_energy << " Ha, H-z force FD err=" << err_hbr << " Eh/bohr\n";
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
  std::cout << "[PASS] #3202 Native AOT Köhn (T)-F12 E_(T)=" << res_full.conventional_triples_energy
            << " dE_vir=" << res_full.f12_virtual_coupling_energy
            << " dE_cabs=" << res_full.f12_cabs_triples_energy
            << " work=" << res_full.contraction_work << "\n";
}

}  // namespace

int main() {
  test_3205_x2c_pyscf_oracle_and_derivatives();
  test_3205_delta_sr_and_delta_cv_forces_fd();
  test_3202_tplus_and_kohn_tf12();
  std::cout << "All #3205 and #3202 native tests passed!\n";
  return 0;
}
