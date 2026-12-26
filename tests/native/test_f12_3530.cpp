#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3530 failure: " + message);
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

void verify_translational_and_rotational_invariance(const std::string& label,
                                                    const generativeqc::core::System& sys,
                                                    const std::vector<double>& forces, double tol) {
  require(forces.size() == sys.atoms.size() * 3, label + " force vector length mismatch");
  std::array<double, 3> net_f{0.0, 0.0, 0.0};
  std::array<double, 3> net_tau{0.0, 0.0, 0.0};
  for (std::size_t a = 0; a < sys.atoms.size(); ++a) {
    const auto& r = sys.atoms[a].position;
    const double fx = forces[3 * a + 0];
    const double fy = forces[3 * a + 1];
    const double fz = forces[3 * a + 2];
    net_f[0] += fx;
    net_f[1] += fy;
    net_f[2] += fz;
    net_tau[0] += r[1] * fz - r[2] * fy;
    net_tau[1] += r[2] * fx - r[0] * fz;
    net_tau[2] += r[0] * fy - r[1] * fx;
  }
  const double max_f = std::max({std::abs(net_f[0]), std::abs(net_f[1]), std::abs(net_f[2])});
  const double max_t = std::max({std::abs(net_tau[0]), std::abs(net_tau[1]), std::abs(net_tau[2])});
  require(max_f < tol && max_t < tol, label + " translational/rotational invariance violated");
}

void build_h2o_systems(generativeqc::core::System& obs, generativeqc::core::System& obs_hi,
                       generativeqc::core::System& cabs, generativeqc::core::System& aux,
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
  std::vector<generativeqc::core::Shell> obs_hi_shells = obs_shells;
  obs_hi_shells.push_back({0, 1, {{0.22, 1.0}}});
  obs_hi_shells.push_back({1, 1, {{0.80, 1.0}}});
  obs_hi_shells.push_back({2, 1, {{0.80, 1.0}}});

  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
      {2, 0, {{1.6, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  obs_hi =
      make_system(atoms, obs_hi_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
}

void build_oh_doublet_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                              generativeqc::core::System& aux) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 0.0, 1.83}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {0, 1, {{0.24, 1.0}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, 0, 2);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, 0, 2);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, 0, 2);
}

void verify_ccsd_forces_vs_fd(const std::string& label, const generativeqc::core::System& obs,
                              const generativeqc::core::System& cabs,
                              const generativeqc::core::System& aux,
                              generativeqc::f12::MolecularDfCcsdF12Options opts,
                              const std::vector<std::size_t>& coords, double h, double tol) {
  opts.mp2_f12.compute_forces = true;
  const auto ana = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
  verify_translational_and_rotational_invariance(label + " total", obs, ana.total_forces, 1.0e-10);
  verify_translational_and_rotational_invariance(label + " dCCSD", obs, ana.delta_ccsd_f12b_forces,
                                                 1.0e-10);
  if (opts.triples_model != generativeqc::f12::F12TriplesModel::None) {
    verify_translational_and_rotational_invariance(label + " triples", obs, ana.triples_forces,
                                                   1.0e-10);
  }
  auto e_opts = opts;
  e_opts.mp2_f12.compute_forces = false;

  double max_hf = 0.0, max_cabs = 0.0, max_mp2 = 0.0, max_f12 = 0.0, max_dcc = 0.0, max_t = 0.0,
         max_tot = 0.0;
  for (std::size_t c : coords) {
    auto eval = [&](double d) {
      return generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
          shift_coord(obs, c, d), shift_coord(cabs, c, d), shift_coord(aux, c, d), e_opts);
    };
    const auto r_p1 = eval(+h);
    const auto r_m1 = eval(-h);
    const auto r_p2 = eval(+2.0 * h);
    const auto r_m2 = eval(-2.0 * h);
    auto fd = [&](auto getter) {
      return -(-getter(r_p2) + 8.0 * getter(r_p1) - 8.0 * getter(r_m1) + getter(r_m2)) / (12.0 * h);
    };
    max_hf = std::max(max_hf,
                      std::abs(ana.hf_forces[c] - fd([](const auto& r) { return r.hf_energy; })));
    max_cabs = std::max(max_cabs, std::abs(ana.cabs_singles_forces[c] - fd([](const auto& r) {
                                             return r.cabs_singles_energy;
                                           })));
    max_mp2 = std::max(max_mp2, std::abs(ana.mp2_ordinary_forces[c] -
                                         fd([](const auto& r) { return r.mp2_ordinary_energy; })));
    max_f12 = std::max(max_f12, std::abs(ana.mp2_f12_correction_forces[c] - fd([](const auto& r) {
                                           return r.mp2_f12_correction_energy;
                                         })));
    max_dcc = std::max(max_dcc, std::abs(ana.delta_ccsd_f12b_forces[c] - fd([](const auto& r) {
                                           return r.delta_ccsd_f12b_energy;
                                         })));
    max_t = std::max(max_t, std::abs(ana.triples_forces[c] -
                                     fd([](const auto& r) { return r.triples_energy; })));
    max_tot = std::max(
        max_tot, std::abs(ana.total_forces[c] - fd([](const auto& r) { return r.total_energy; })));
  }
  std::cout << std::scientific << std::setprecision(2) << "[INFO] " << label
            << " max FD err: HF=" << max_hf << " CABS=" << max_cabs << " MP2=" << max_mp2
            << " F12=" << max_f12 << " dCCSD=" << max_dcc << " (T/T+)=" << max_t
            << " TOT=" << max_tot << " Eh/bohr\n";
  require(max_hf < tol && max_cabs < tol && max_mp2 < tol && max_f12 < tol && max_dcc < tol &&
              max_t < tol && max_tot < tol,
          label + " analytic vs Richardson FD force error exceeded tolerance");
}

generativeqc::f12::F12FocalRequest make_full_focal_request(const generativeqc::core::System& obs_lo,
                                                           const generativeqc::core::System& obs_hi,
                                                           const generativeqc::core::System& cabs,
                                                           const generativeqc::core::System& aux,
                                                           bool unrestricted,
                                                           generativeqc::f12::F12TriplesModel tm) {
  generativeqc::f12::F12FocalRequest req{};
  req.primary_slot = {obs_lo, cabs, aux, std::nullopt, 2, 1.0};
  req.high_cardinal_slot = generativeqc::f12::F12BasisSlot{obs_hi, cabs, aux, std::nullopt, 3, 1.1};
  req.hf_cbs_alpha = 1.63;
  req.corr_cbs_exponent = 3.0;
  req.ccsd_slot = generativeqc::f12::F12BasisSlot{obs_lo, cabs, aux, std::nullopt, 2, 1.0};
  req.ccsd_enable_f12 = true;
  req.triples_model = tm;
  req.n_frozen_core = 1;
  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  cv_opts.unrestricted = unrestricted;
  req.delta_cv_slot = generativeqc::f12::F12AdditiveSlot{obs_lo, aux, cv_opts};
  generativeqc::f12::F12CorrectionOptions sr_opts{};
  sr_opts.n_frozen_valence = 1;
  sr_opts.unrestricted = unrestricted;
  sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
  req.delta_sr_slot = generativeqc::f12::F12AdditiveSlot{obs_lo, aux, sr_opts};
  req.unrestricted = unrestricted;
  req.compute_forces = true;
  return req;
}

void test_rhf_ccsdf12b_and_focal_forces() {
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux);

  // 1. RHF H2O CCSD-F12b(T) and (T+) analytic forces vs Richardson FD.
  generativeqc::f12::MolecularDfCcsdF12Options opts{};
  opts.enable_f12 = true;
  opts.ladder_aux_tile = 5;
  opts.v_tile_size = 2;
  opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  verify_ccsd_forces_vs_fd("RHF H2O DF-CCSD-F12b(T)", obs, cabs, aux, opts, {2, 4, 5}, 5.0e-4,
                           1.0e-8);
  opts.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  verify_ccsd_forces_vs_fd("RHF H2O DF-CCSD-F12b(T+)", obs, cabs, aux, opts, {2, 4, 5}, 5.0e-4,
                           1.0e-8);

  // 2. Full RHF componentwise focal assembly WITH analytic ΔCCSD-F12b + (T+) forces vs FD!
  auto focal_req = make_full_focal_request(obs, obs_hi, cabs, aux, false,
                                           generativeqc::f12::F12TriplesModel::TPlus);
  const auto focal_ana = generativeqc::f12::execute_f12_focal_cpu(focal_req);
  verify_translational_and_rotational_invariance("RHF H2O focal", obs, focal_ana.total_forces,
                                                 1.0e-10);
  const auto focal_fd =
      generativeqc::f12::evaluate_focal_richardson_fd_forces_cpu(focal_req, {2, 5}, 5.0e-4, 0.99);
  double max_focal_err = 0.0;
  for (std::size_t c : {std::size_t{2}, std::size_t{5}}) {
    max_focal_err =
        std::max(max_focal_err, std::abs(focal_ana.total_forces[c] - focal_fd.forces[c]));
  }
  std::cout << "[PASS] RHF H2O full CBS+ΔCCSD-F12b+(T+)+ΔCV+ΔSR focal analytic vs FD max_err="
            << max_focal_err << " Eh/bohr (min_sigma=" << focal_fd.min_observed_singular_value
            << ")\n";
  require(max_focal_err < 1.0e-8 && focal_fd.min_observed_singular_value > 0.999,
          "RHF full focal analytic vs Richardson FD exceeded tolerance");

  // 3. Guard: Köhn (T)-F12 remains explicitly energy-only in focal assembly too.
  auto kohn_req = focal_req;
  kohn_req.triples_model = generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly;
  bool threw_kohn = false;
  try {
    (void)generativeqc::f12::execute_f12_focal_cpu(kohn_req);
  } catch (const std::invalid_argument&) {
    threw_kohn = true;
  }
  require(threw_kohn, "Köhn (T)-F12 must remain energy-only in execute_f12_focal_cpu");
}

void test_closed_shell_uhf_vs_rhf_invariance() {
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux);

  // 1. CCSD-F12b(T+) RHF vs UHF invariance.
  generativeqc::f12::MolecularDfCcsdF12Options opts{};
  opts.enable_f12 = true;
  opts.ladder_aux_tile = 5;
  opts.v_tile_size = 2;
  opts.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  opts.mp2_f12.compute_forces = true;
  const auto rhf = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
  auto uhf_opts = opts;
  uhf_opts.mp2_f12.unrestricted = true;
  const auto uhf = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, uhf_opts);
  require(uhf.is_unrestricted, "UHF flag must be true");
  double max_df_cc = 0.0;
  for (std::size_t c = 0; c < rhf.total_forces.size(); ++c) {
    max_df_cc = std::max(max_df_cc, std::abs(rhf.hf_forces[c] - uhf.hf_forces[c]));
    max_df_cc =
        std::max(max_df_cc, std::abs(rhf.cabs_singles_forces[c] - uhf.cabs_singles_forces[c]));
    max_df_cc =
        std::max(max_df_cc, std::abs(rhf.mp2_ordinary_forces[c] - uhf.mp2_ordinary_forces[c]));
    max_df_cc = std::max(
        max_df_cc, std::abs(rhf.mp2_f12_correction_forces[c] - uhf.mp2_f12_correction_forces[c]));
    max_df_cc = std::max(max_df_cc,
                         std::abs(rhf.delta_ccsd_f12b_forces[c] - uhf.delta_ccsd_f12b_forces[c]));
    max_df_cc = std::max(max_df_cc, std::abs(rhf.triples_forces[c] - uhf.triples_forces[c]));
    max_df_cc = std::max(max_df_cc, std::abs(rhf.total_forces[c] - uhf.total_forces[c]));
  }
  require(std::abs(rhf.total_energy - uhf.total_energy) < 1.0e-10 && max_df_cc < 1.0e-9 &&
              std::abs(rhf.t1_diagnostic - uhf.t1_diagnostic) < 1.0e-10 &&
              std::abs(rhf.d1_diagnostic - uhf.d1_diagnostic) < 1.0e-10,
          "Closed-shell CCSD-F12b(T+) UHF vs RHF invariance failed");

  // 2. Full focal assembly (CBS + ΔCCSD-F12b + (T+) + ΔCV + ΔSR) RHF vs UHF invariance!
  const auto f_rhf = generativeqc::f12::execute_f12_focal_cpu(make_full_focal_request(
      obs, obs_hi, cabs, aux, false, generativeqc::f12::F12TriplesModel::TPlus));
  const auto f_uhf = generativeqc::f12::execute_f12_focal_cpu(make_full_focal_request(
      obs, obs_hi, cabs, aux, true, generativeqc::f12::F12TriplesModel::TPlus));
  require(f_uhf.is_unrestricted && !f_rhf.is_unrestricted, "Focal unrestricted metadata mismatch");
  double max_df_focal = 0.0;
  for (std::size_t c = 0; c < f_rhf.total_forces.size(); ++c) {
    max_df_focal = std::max(max_df_focal, std::abs(f_rhf.total_forces[c] - f_uhf.total_forces[c]));
  }
  const double de_cv = std::abs(f_rhf.delta_cv_energy - f_uhf.delta_cv_energy);
  const double de_sr = std::abs(f_rhf.delta_sr_energy - f_uhf.delta_sr_energy);
  const double de_tot = std::abs(f_rhf.total_energy - f_uhf.total_energy);
  std::cout << "[PASS] Closed-shell H2O RHF==UHF invariance: dE_tot=" << de_tot
            << " dE_CV=" << de_cv << " dE_SR=" << de_sr << " max_dF_cc=" << max_df_cc
            << " max_dF_focal=" << max_df_focal << "\n";
  require(de_tot < 1.0e-10 && de_cv < 1.0e-10 && de_sr < 1.0e-10 && max_df_focal < 1.0e-9,
          "Closed-shell full focal UHF vs RHF invariance failed");
}

void test_uhf_h2o_cation_pyscf_oracle_and_full_focal_forces() {
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux, /*charge=*/+1, /*multiplicity=*/2);

  // 1. Independent PySCF 2.14.0 oracle for open-shell H2O+ doublet: DF-UHF, DF-UMP2, ΔCV,
  // DF-UCCSD(T).
  generativeqc::f12::MolecularDfCcsdF12Options conv_opts{};
  conv_opts.enable_f12 = false;
  conv_opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  conv_opts.ladder_aux_tile = 4;
  const auto cc_conv =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, conv_opts);
  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = 1;
  cv_opts.n_frozen_cv = 0;
  cv_opts.compute_forces = true;
  const auto cv_res = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obs, aux, cv_opts);

  constexpr double kPyscfHf = -74.67147420066117;
  constexpr double kPyscfMp2All = -0.02844110639951;
  constexpr double kPyscfMp2Val = -0.02835362343716;
  constexpr double kPyscfDcv = -0.00008748296235;
  constexpr double kPyscfUccsd = -0.03983521080163;
  constexpr double kPyscfT = -0.00013515071366;
  const double err_hf = std::abs(cc_conv.hf_energy - kPyscfHf);
  const double err_mp2 = std::abs(cv_res.mp2_cv_energy - kPyscfMp2All);
  const double err_val = std::abs(cv_res.mp2_valence_energy - kPyscfMp2Val);
  const double err_dcv = std::abs(cv_res.delta_cv_energy - kPyscfDcv);
  const double err_cc = std::abs(cc_conv.ccsd_conventional_corr_energy - kPyscfUccsd);
  const double err_t = std::abs(cc_conv.triples_energy - kPyscfT);
  std::cout << "[PASS] H2O+ doublet vs PySCF 2.14.0 oracle: dHF=" << err_hf << " dUMP2=" << err_mp2
            << " dVal=" << err_val << " dDCV=" << err_dcv << " dUCCSD=" << err_cc
            << " d(T)=" << err_t << " Ha\n";
  require(err_hf < 1.0e-10 && err_mp2 < 1.0e-10 && err_val < 1.0e-10 && err_dcv < 1.0e-10 &&
              err_cc < 1.0e-10 && err_t < 1.0e-10,
          "H2O+ doublet PySCF oracle parity exceeded 1e-10 Ha");

  // 2. Open-shell H2O+ doublet ΔCV and ΔSR (Full X2C-1e + DLU-X2C-1e) analytic forces vs FD.
  const double h = 5.0e-4;
  {
    auto cv_e_opts = cv_opts;
    cv_e_opts.compute_forces = false;
    double max_cv_err = 0.0;
    for (std::size_t c : {std::size_t{2}, std::size_t{5}}) {
      auto ev = [&](double d) {
        return generativeqc::f12::compute_delta_cv_df_mp2_cpu(shift_coord(obs, c, d),
                                                              shift_coord(aux, c, d), cv_e_opts)
            .delta_cv_energy;
      };
      const double fd = -(-ev(+2 * h) + 8 * ev(+h) - 8 * ev(-h) + ev(-2 * h)) / (12 * h);
      max_cv_err = std::max(max_cv_err, std::abs(cv_res.delta_cv_forces[c] - fd));
    }
    require(max_cv_err < 1.0e-8, "UHF H2O+ ΔCV analytic vs FD force error exceeded tolerance");

    for (bool use_dlu : {false, true}) {
      generativeqc::f12::F12CorrectionOptions sr_opts{};
      sr_opts.n_frozen_valence = 1;
      sr_opts.x2c.variant = use_dlu ? generativeqc::integrals::X2c1eVariant::DluLocalR
                                    : generativeqc::integrals::X2c1eVariant::FullX2c1e;
      sr_opts.compute_forces = true;
      const auto sr_ana = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, sr_opts);
      require(sr_ana.is_unrestricted, "UHF ΔSR must report is_unrestricted=true");
      auto sr_e_opts = sr_opts;
      sr_e_opts.compute_forces = false;
      double max_sr_hf = 0.0, max_sr_tot = 0.0;
      for (std::size_t c : {std::size_t{2}, std::size_t{5}}) {
        auto ev = [&](double d) {
          return generativeqc::f12::compute_delta_sr_df_mp2_cpu(shift_coord(obs, c, d),
                                                                shift_coord(aux, c, d), sr_e_opts);
        };
        const auto p1 = ev(+h), m1 = ev(-h), p2 = ev(+2 * h), m2 = ev(-2 * h);
        const double fd_hf = -(-p2.delta_sr_hf_energy + 8 * p1.delta_sr_hf_energy -
                               8 * m1.delta_sr_hf_energy + m2.delta_sr_hf_energy) /
                             (12 * h);
        const double fd_tot = -(-p2.delta_sr_total_energy + 8 * p1.delta_sr_total_energy -
                                8 * m1.delta_sr_total_energy + m2.delta_sr_total_energy) /
                              (12 * h);
        max_sr_hf = std::max(max_sr_hf, std::abs(sr_ana.delta_sr_hf_forces[c] - fd_hf));
        max_sr_tot = std::max(max_sr_tot, std::abs(sr_ana.delta_sr_total_forces[c] - fd_tot));
      }
      std::cout << "[PASS] UHF H2O+ ΔSR (" << (use_dlu ? "DLU-X2C" : "Full-X2C")
                << ") FD err: dHF=" << max_sr_hf << " dTOT=" << max_sr_tot
                << " (ΔCV err=" << max_cv_err << ") Eh/bohr\n";
      require(max_sr_hf < 1.0e-8 && max_sr_tot < 1.0e-8,
              "UHF H2O+ ΔSR analytic vs FD force error exceeded tolerance");
    }
  }

  // 3. Full open-shell UHF componentwise focal assembly (CBS + ΔCCSD-F12b + (T+) + ΔCV + ΔSR)!
  const auto focal_req = make_full_focal_request(obs, obs_hi, cabs, aux, true,
                                                 generativeqc::f12::F12TriplesModel::TPlus);
  const auto focal_ana = generativeqc::f12::execute_f12_focal_cpu(focal_req);
  require(focal_ana.is_unrestricted && focal_ana.primary_n_occ == 5 &&
              focal_ana.primary_n_occ_beta == 4,
          "UHF H2O+ focal metadata mismatch");
  verify_translational_and_rotational_invariance("UHF H2O+ focal", obs, focal_ana.total_forces,
                                                 1.0e-10);
  const auto focal_fd =
      generativeqc::f12::evaluate_focal_richardson_fd_forces_cpu(focal_req, {2, 5}, 5.0e-4, 0.99);
  double max_focal_err = 0.0;
  for (std::size_t c : {std::size_t{2}, std::size_t{5}}) {
    max_focal_err =
        std::max(max_focal_err, std::abs(focal_ana.total_forces[c] - focal_fd.forces[c]));
  }
  std::cout << "[PASS] UHF H2O+ full CBS+ΔCCSD-F12b+(T+)+ΔCV+ΔSR focal analytic vs FD max_err="
            << max_focal_err
            << " Eh/bohr (alpha+beta min_sigma=" << focal_fd.min_observed_singular_value << ")\n";
  require(max_focal_err < 1.0e-8 && focal_fd.min_observed_singular_value > 0.999,
          "UHF full focal analytic vs Richardson FD exceeded tolerance");
}

void test_uhf_oh_doublet_and_heavy_ecp_uhf_forces() {
  // 1. Open-shell OH doublet DF-UCCSD-F12b(T) & (T+) analytic forces + 16-slot telemetry.
  {
    generativeqc::core::System obs, cabs, aux;
    build_oh_doublet_systems(obs, cabs, aux);
    generativeqc::f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = true;
    opts.ladder_aux_tile = 5;
    opts.v_tile_size = 2;
    opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
    verify_ccsd_forces_vs_fd("UHF OH doublet DF-UCCSD-F12b(T)", obs, cabs, aux, opts, {2, 5},
                             5.0e-4, 1.0e-8);
    opts.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
    verify_ccsd_forces_vs_fd("UHF OH doublet DF-UCCSD-F12b(T+)", obs, cabs, aux, opts, {2, 5},
                             5.0e-4, 1.0e-8);

    opts.mp2_f12.compute_forces = true;
    const auto res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);
    require(res.is_unrestricted && res.n_occ_alpha == 5 && res.n_occ_beta == 4 &&
                res.t1_diagnostic > 0.0 && res.d1_diagnostic >= res.t1_diagnostic &&
                res.triples_telemetry[10] == 1.0 && res.triples_telemetry[11] == 1.0 &&
                std::abs(res.triples_telemetry[12] - res.t1_diagnostic) < 1.0e-15 &&
                std::abs(res.triples_telemetry[13] - res.d1_diagnostic) < 1.0e-15,
            "UHF OH doublet diagnostics & 16-slot telemetry mismatch");
  }

  // 2. Heavy small-core ECP10MDF open-shell HBr+ (charge=+1, mult=2) DF-UMP2-F12 + ΔCV + ΔSR!
  {
    const std::vector<generativeqc::core::Atom> atoms{{35, {0.0, 0.0, 0.0}, 0},
                                                      {1, {0.0, 0.0, 2.67}, 0}};
    auto obs = make_system(atoms,
                           {{0, 0, {{18.5, 0.4}, {6.2, 0.6}}},
                            {0, 0, {{1.8, 1.0}}},
                            {0, 0, {{0.42, 1.0}}},
                            {0, 1, {{12.4, 0.5}, {3.8, 0.5}}},
                            {0, 1, {{1.15, 1.0}}},
                            {0, 1, {{0.31, 1.0}}},
                            {0, 2, {{5.2, 0.6}, {1.65, 0.4}}},
                            {0, 2, {{0.55, 1.0}}},
                            {1, 0, {{3.42, 0.5}, {0.62, 0.5}}},
                            {1, 0, {{0.17, 1.0}}}},
                           generativeqc::core::kSphericalBasis, /*charge=*/+1, /*multiplicity=*/2);
    const auto cabs = make_system(
        atoms,
        {{0, 0, {{0.9, 1.0}}}, {0, 1, {{0.65, 1.0}}}, {1, 0, {{1.6, 1.0}}}, {1, 1, {{0.9, 1.0}}}},
        generativeqc::core::kSphericalBasis, +1, 2);
    const auto aux = make_system(atoms,
                                 {{0, 0, {{24.0, 1.0}}},
                                  {0, 0, {{7.0, 1.0}}},
                                  {0, 0, {{2.0, 1.0}}},
                                  {0, 0, {{0.5, 1.0}}},
                                  {0, 1, {{10.0, 1.0}}},
                                  {0, 1, {{2.6, 1.0}}},
                                  {0, 1, {{0.7, 1.0}}},
                                  {0, 2, {{4.0, 1.0}}},
                                  {0, 2, {{1.1, 1.0}}},
                                  {1, 0, {{8.0, 1.0}}},
                                  {1, 0, {{1.8, 1.0}}},
                                  {1, 0, {{0.4, 1.0}}},
                                  {1, 1, {{1.2, 1.0}}}},
                                 generativeqc::core::kSphericalBasis, +1, 2);
    require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1,
            "must attach Br ECP10MDF");

    const double h = 5.0e-4;
    // 2a. HBr+ (ECP10MDF) DF-UMP2-F12/3C(FIX) forces vs FD.
    generativeqc::f12::MolecularDfMp2F12Options mp2_opts{};
    mp2_opts.compute_forces = true;
    const auto mp2_ana =
        generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, mp2_opts);
    auto mp2_e_opts = mp2_opts;
    mp2_e_opts.compute_forces = false;
    auto eval_mp2 = [&](double d) {
      return generativeqc::f12::compute_molecular_df_mp2_f12_cpu(
          shift_coord(obs, 5, d), shift_coord(cabs, 5, d), shift_coord(aux, 5, d), mp2_e_opts);
    };
    const auto mp1 = eval_mp2(+h), mm1 = eval_mp2(-h), mp2 = eval_mp2(+2 * h),
               mm2 = eval_mp2(-2 * h);
    const double fd_tot =
        -(-mp2.total_energy + 8 * mp1.total_energy - 8 * mm1.total_energy + mm2.total_energy) /
        (12 * h);
    const double err_mp2_f12 = std::abs(mp2_ana.total_forces[5] - fd_tot);

    // 2b. HBr+ (ECP10MDF) UHF ΔSR (DLU-X2C-1e + ECP10MDF) & ΔCV forces vs FD.
    generativeqc::f12::F12CorrectionOptions sr_opts{};
    sr_opts.n_frozen_valence = 4;  // freeze Br 3s, 3p (4 orbitals)
    sr_opts.x2c.variant = generativeqc::integrals::X2c1eVariant::DluLocalR;
    sr_opts.compute_forces = true;
    const auto sr_ana = generativeqc::f12::compute_delta_sr_df_mp2_cpu(obs, aux, sr_opts);
    auto sr_e_opts = sr_opts;
    sr_e_opts.compute_forces = false;
    auto eval_sr = [&](double d) {
      return generativeqc::f12::compute_delta_sr_df_mp2_cpu(shift_coord(obs, 5, d),
                                                            shift_coord(aux, 5, d), sr_e_opts)
          .delta_sr_total_energy;
    };
    const double fd_sr =
        -(-eval_sr(+2 * h) + 8 * eval_sr(+h) - 8 * eval_sr(-h) + eval_sr(-2 * h)) / (12 * h);
    const double err_sr = std::abs(sr_ana.delta_sr_total_forces[5] - fd_sr);

    std::cout << "[PASS] Heavy-ECP UHF HBr+ (ECP10MDF) FD err: MP2-F12=" << err_mp2_f12
              << " ΔSR(DLU-X2C+ECP)=" << err_sr << " Eh/bohr\n";
    require(err_mp2_f12 < 1.0e-8 && err_sr < 1.0e-8,
            "Heavy-ECP UHF HBr+ analytic vs FD force error exceeded tolerance");
  }
}

void test_pr3542_contract_guards() {
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux);

  // 1. enable_f12=false with TPlus must reduce identically to ConventionalT (energy & forces).
  generativeqc::f12::MolecularDfCcsdF12Options conv_opts{};
  conv_opts.enable_f12 = false;
  conv_opts.mp2_f12.compute_forces = true;
  conv_opts.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  auto tplus_nof12_opts = conv_opts;
  tplus_nof12_opts.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  const auto r_conv =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, conv_opts);
  const auto r_tplus =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, tplus_nof12_opts);
  require(std::abs(r_tplus.triples_energy - r_conv.triples_energy) < 1.0e-13,
          "enable_f12=false TPlus energy must equal ConventionalT");
  require(r_tplus.triples_forces.size() == r_conv.triples_forces.size(),
          "enable_f12=false TPlus force size mismatch");
  for (std::size_t k = 0; k < r_conv.triples_forces.size(); ++k) {
    require(std::abs(r_tplus.triples_forces[k] - r_conv.triples_forces[k]) < 1.0e-12,
            "enable_f12=false TPlus force must equal ConventionalT");
  }

  // 2. compute_forces=true with triples_model=None must leave triples_telemetry[10] == 0.
  auto notrip_opts = conv_opts;
  notrip_opts.triples_model = generativeqc::f12::F12TriplesModel::None;
  const auto r_notrip =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, notrip_opts);
  require(r_notrip.triples_telemetry[10] == 0.0,
          "triples_telemetry[10] must be 0 when triples_model == None");

  // 3. Energy-only RHF and UHF force sessions must reject hf_forces() and pullback_forces().
  {
    const auto rhf_sess =
        generativeqc::f12::MolecularF12ForceSession::prepare(obs, cabs, aux, false);
    bool threw = false;
    try {
      (void)rhf_sess.hf_forces();
    } catch (const std::logic_error&) {
      threw = true;
    }
    require(threw, "energy-only MolecularF12ForceSession::hf_forces must throw");

    generativeqc::core::System obs_u, obs_hi_u, cabs_u, aux_u;
    build_h2o_systems(obs_u, obs_hi_u, cabs_u, aux_u, 1, 2);
    const auto uhf_sess =
        generativeqc::f12::MolecularUhfF12ForceSession::prepare(obs_u, cabs_u, aux_u, false);
    threw = false;
    try {
      (void)uhf_sess.hf_forces();
    } catch (const std::logic_error&) {
      threw = true;
    }
    require(threw, "energy-only MolecularUhfF12ForceSession::hf_forces must throw");

    // 4. Focal slot electronic-state mismatch (singlet primary vs doublet high-cardinal) must fail.
    auto bad_req = make_full_focal_request(obs, obs_hi, cabs, aux, false,
                                           generativeqc::f12::F12TriplesModel::None);
    bad_req.high_cardinal_slot->obs_system = obs_hi_u;
    bool state_threw = false;
    try {
      (void)generativeqc::f12::execute_f12_focal_cpu(bad_req);
    } catch (const std::invalid_argument&) {
      state_threw = true;
    }
    require(state_threw, "focal slot charge/multiplicity mismatch must be rejected");

    // 5. Negative cabs_eigenvalue_threshold must be rejected on UHF path.
    generativeqc::f12::MolecularDfMp2F12Options bad_cabs_opts{};
    bad_cabs_opts.cabs_eigenvalue_threshold = -1.0e-6;
    bool cabs_threw = false;
    try {
      (void)generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs_u, cabs_u, aux_u,
                                                                bad_cabs_opts);
    } catch (const std::invalid_argument&) {
      cabs_threw = true;
    }
    require(cabs_threw, "negative cabs_eigenvalue_threshold must be rejected on UHF");
  }
  std::cout << "[PASS] #3530 PR review contract guards verified\n";
}

}  // namespace

int main() {
  test_rhf_ccsdf12b_and_focal_forces();
  test_closed_shell_uhf_vs_rhf_invariance();
  test_uhf_h2o_cation_pyscf_oracle_and_full_focal_forces();
  test_uhf_oh_doublet_and_heavy_ecp_uhf_forces();
  test_pr3542_contract_guards();
  std::cout << "All #3530 CCSD-F12b & open-shell UHF force tests passed!\n";
  return 0;
}
