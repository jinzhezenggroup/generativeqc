#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3588_part2_triples failure: " + message);
  }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
  const double err = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || err > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "test_f12_3588_part2_triples mismatch for "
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

generativeqc::core::System transform_rigid(const generativeqc::core::System& sys,
                                           const std::array<std::array<double, 3>, 3>& rot,
                                           const std::array<double, 3>& trans) {
  generativeqc::core::System out = sys;
  for (auto& atom : out.atoms) {
    const auto p = atom.position;
    for (std::size_t r = 0; r < 3; ++r) {
      atom.position[r] = rot[r][0] * p[0] + rot[r][1] * p[1] + rot[r][2] * p[2] + trans[r];
    }
  }
  return out;
}

void build_bh_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                      generativeqc::core::System& aux) {
  // Exact BH bond length R = 5.0 / E_nuc(2.1469378798252468) = 2.3288982807 bohr from Track C.
  const double r_bh = 5.0 / 2.1469378798252468;
  const std::vector<generativeqc::core::Atom> atoms{
      {5, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 0.0, r_bh}, 0},
  };
  const std::vector<generativeqc::core::Shell> obs_shells{
      {0, 0, {{48.791113, 0.15432897}, {8.8873622, 0.53532814}, {2.405267, 0.44463454}}},
      {0, 0, {{2.2369561, -0.09996723}, {0.5198205, 0.39951283}}},
      {0, 0, {{0.1690618, 1.0}}},
      {0, 1, {{2.2369561, 0.15591627}, {0.5198205, 0.60768372}}},
      {0, 1, {{0.1690618, 1.0}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}}},
      {1, 0, {{0.16885540, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> cabs_shells{
      {0, 0, {{1.1, 1.0}}}, {0, 1, {{1.1, 1.0}}}, {0, 2, {{0.65, 1.0}}},
      {1, 0, {{0.8, 1.0}}}, {1, 1, {{0.9, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> aux_shells{
      {0, 0, {{19.0, 1.0}}}, {0, 0, {{4.8, 1.0}}},  {0, 0, {{1.2, 1.0}}}, {0, 0, {{0.32, 1.0}}},
      {0, 1, {{2.7, 1.0}}},  {0, 1, {{0.68, 1.0}}}, {0, 2, {{1.0, 1.0}}}, {1, 0, {{5.2, 1.0}}},
      {1, 0, {{1.2, 1.0}}},  {1, 0, {{0.32, 1.0}}}, {1, 1, {{1.2, 1.0}}},
  };
  obs = make_system(atoms, obs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, 0, 1);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, 0, 1);
}

void build_h2o_systems(generativeqc::core::System& obs, generativeqc::core::System& cabs,
                       generativeqc::core::System& aux, int charge = 0, int multiplicity = 1) {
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
  cabs = make_system(atoms, cabs_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
  aux = make_system(atoms, aux_shells, generativeqc::core::kSphericalBasis, charge, multiplicity);
}

void test_track_c_kohn_tf12_nonzero_cabs_and_invariance() {
  // 1. BH molecular RHF singlet at archived R = 2.3288982807 bohr, beta = 0.9.
  generativeqc::core::System bh_obs, bh_cabs, bh_aux;
  build_bh_systems(bh_obs, bh_cabs, bh_aux);

  generativeqc::f12::MolecularDfCcsdF12Options opts{};
  opts.enable_f12 = true;
  opts.mp2_f12.slater_beta = 0.9;
  opts.triples_model = generativeqc::f12::F12TriplesModel::KohnTf12EnergyOnly;

  const auto bh_res =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(bh_obs, bh_cabs, bh_aux, opts);
  require(bh_res.kohn_tf12_truncation == "truncated_vir_and_1cabs_coupling",
          "Köhn (T)-F12 must report explicit truncation name");
  require(std::abs(bh_res.kohn_tf12_vir_coupling_energy) > 1.0e-7,
          "BH Köhn (T)-F12 virtual coupling must be nonzero");
  require(std::abs(bh_res.kohn_tf12_cabs_triples_energy) > 1.0e-6,
          "BH Köhn (T)-F12 1-CABS triples block must be strictly nonzero");
  require_near(bh_res.triples_energy,
               bh_res.conventional_triples_energy + bh_res.kohn_tf12_vir_coupling_energy +
                   bh_res.kohn_tf12_cabs_triples_energy,
               1.0e-14, "BH Köhn (T)-F12 additive decomposition");

  // 2. Rigid 3D rotation + translation invariance (validates CABS-CABS Fock canonicalization!).
  const double th = 0.73;
  const double ph = -0.41;
  const double ct = std::cos(th), st = std::sin(th);
  const double cp = std::cos(ph), sp = std::sin(ph);
  const std::array<std::array<double, 3>, 3> rot{{
      {ct * cp, -sp, st * cp},
      {ct * sp, cp, st * sp},
      {-st, 0.0, ct},
  }};
  const std::array<double, 3> trans{1.25, -0.85, 2.10};
  const auto bh_rot = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
      transform_rigid(bh_obs, rot, trans), transform_rigid(bh_cabs, rot, trans),
      transform_rigid(bh_aux, rot, trans), opts);
  require_near(bh_rot.kohn_tf12_vir_coupling_energy, bh_res.kohn_tf12_vir_coupling_energy, 1.0e-11,
               "BH Köhn vir coupling SO(3)+T(3) invariance");
  require_near(bh_rot.kohn_tf12_cabs_triples_energy, bh_res.kohn_tf12_cabs_triples_energy, 1.0e-11,
               "BH Köhn CABS triples SO(3)+T(3) invariance");
  require_near(bh_rot.triples_energy, bh_res.triples_energy, 1.0e-11,
               "BH Köhn total (T)-F12 SO(3)+T(3) invariance");

  // 3. Zero-coupling degeneration (enable_f12=false) reduces identically to conventional (T).
  auto zero_opts = opts;
  zero_opts.enable_f12 = false;
  const auto bh_zero =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(bh_obs, bh_cabs, bh_aux, zero_opts);
  require(bh_zero.kohn_tf12_truncation == "conventional_t_zero_f12",
          "zero-F12 Köhn (T)-F12 must report conventional_t_zero_f12");
  require_near(bh_zero.kohn_tf12_vir_coupling_energy, 0.0, 1.0e-15, "zero-F12 vir coupling == 0");
  require_near(bh_zero.kohn_tf12_cabs_triples_energy, 0.0, 1.0e-15, "zero-F12 CABS block == 0");
  require_near(bh_zero.triples_energy, bh_zero.conventional_triples_energy, 1.0e-15,
               "zero-F12 Köhn == conventional (T)");

  // 4. Frozen-core H2O RHF singlet + SO(3)/T(3) invariance + explicit UHF & force rejection.
  generativeqc::core::System h2o_obs, h2o_cabs, h2o_aux;
  build_h2o_systems(h2o_obs, h2o_cabs, h2o_aux, 0, 1);
  auto h2o_opts = opts;
  h2o_opts.mp2_f12.n_frozen_core = 1;
  const auto w_res =
      generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(h2o_obs, h2o_cabs, h2o_aux, h2o_opts);
  const auto w_rot = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
      transform_rigid(h2o_obs, rot, trans), transform_rigid(h2o_cabs, rot, trans),
      transform_rigid(h2o_aux, rot, trans), h2o_opts);
  require(std::abs(w_res.kohn_tf12_cabs_triples_energy) > 1.0e-6,
          "H2O FC Köhn (T)-F12 CABS triples block must be nonzero");
  require_near(w_rot.triples_energy, w_res.triples_energy, 1.0e-11,
               "H2O FC Köhn (T)-F12 SO(3)+T(3) invariance");

  bool threw_uhf = false;
  try {
    auto bad = h2o_opts;
    bad.mp2_f12.unrestricted = true;
    (void)generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(h2o_obs, h2o_cabs, h2o_aux, bad);
  } catch (const std::invalid_argument&) {
    threw_uhf = true;
  }
  require(threw_uhf, "Köhn (T)-F12 must reject UHF");

  bool threw_force = false;
  try {
    auto bad = h2o_opts;
    bad.mp2_f12.compute_forces = true;
    (void)generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(h2o_obs, h2o_cabs, h2o_aux, bad);
  } catch (const std::invalid_argument&) {
    threw_force = true;
  }
  require(threw_force, "Köhn (T)-F12 must reject analytic forces");

  std::cout << std::setprecision(10) << "[PASS] #3588 1.3a Track C BH Köhn (T)-F12 ("
            << bh_res.kohn_tf12_truncation << "): E_(T)_conv=" << bh_res.conventional_triples_energy
            << " dE_vir=" << bh_res.kohn_tf12_vir_coupling_energy
            << " dE_cabs=" << bh_res.kohn_tf12_cabs_triples_energy
            << " E_tot=" << bh_res.triples_energy << " Ha\n";
}

void verify_tplus_partitions_and_scale_derivative_forces(
    const std::string& label, const generativeqc::core::System& obs,
    const generativeqc::core::System& cabs, const generativeqc::core::System& aux,
    const generativeqc::f12::MolecularDfCcsdF12Options& opts,
    const std::vector<std::size_t>& coords) {
  auto ana_opts = opts;
  ana_opts.mp2_f12.compute_forces = true;
  const auto res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, ana_opts);

  // 1. Exact per-occupied-orbital partition & scale factor identities.
  const std::size_t n = res.tplus_scale_factors.size();
  require(n > 0 && res.tplus_mp2_occ.size() == n && res.tplus_f12_occ.size() == n &&
              res.tplus_triples_occ.size() == n,
          label + " (T+) orbital vectors length mismatch");
  double sum_mp2 = 0.0, sum_f12 = 0.0, sum_t = 0.0, sum_tp = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_mp2 += res.tplus_mp2_occ[i];
    sum_f12 += res.tplus_f12_occ[i];
    sum_t += res.tplus_triples_occ[i];
    const double expected_s = (std::abs(res.tplus_mp2_occ[i]) > 0.0)
                                  ? (1.0 + res.tplus_f12_occ[i] / res.tplus_mp2_occ[i])
                                  : 1.0;
    require_near(res.tplus_scale_factors[i], expected_s, 1.0e-12, label + " scale factor s_i");
    sum_tp += res.tplus_scale_factors[i] * res.tplus_triples_occ[i];
  }
  require_near(sum_mp2, res.mp2_ordinary_energy, 1.0e-12, label + " sum e_mp2_occ");
  require_near(sum_f12, res.mp2_f12_correction_energy, 1.0e-12, label + " sum e_f12_occ");
  require_near(sum_t, res.conventional_triples_energy, 1.0e-12, label + " sum e_t_occ");
  require_near(sum_tp, res.triples_energy, 1.0e-12, label + " sum s_i * e_t_occ");

  // 2. Decompose two-step Richardson FD triples force into:
  //      F_total_(T+) = F_fixed_scale(-sum s_i(R0) d e_i^(T)/dR) + F_scale_deriv(-sum e_i^(T)(R0) d
  //      s_i/dR)
  //    and verify BOTH total (T+) force and non-trivial scale-derivative contribution!
  require(res.triples_forces.size() == 3 * obs.atoms.size(),
          label + " triples_forces length mismatch");
  auto e_opts = opts;
  e_opts.mp2_f12.compute_forces = false;
  const double h = 1.0e-3;
  double max_tot_err = 0.0;
  double max_decomp_err = 0.0;
  double max_scale_force = 0.0;
  for (std::size_t coord : coords) {
    auto eval = [&](double d) {
      return generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
          shift_coord(obs, coord, d), shift_coord(cabs, coord, d), shift_coord(aux, coord, d),
          e_opts);
    };
    const auto rm2 = eval(-h);
    const auto rp2 = eval(+h);
    const auto rm1 = eval(-0.5 * h);
    const auto rp1 = eval(+0.5 * h);
    auto rich = [h](double fm2, double fm1, double fp1, double fp2) {
      const double fh = -(fp2 - fm2) / (2.0 * h);
      const double f2 = -(fp1 - fm1) / h;
      return (4.0 * f2 - fh) / 3.0;
    };

    const double f_tp_fd =
        rich(rm2.triples_energy, rm1.triples_energy, rp1.triples_energy, rp2.triples_energy);
    double f_fixed_scale = 0.0;
    double f_scale_deriv = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double de_t = rich(rm2.tplus_triples_occ[i], rm1.tplus_triples_occ[i],
                               rp1.tplus_triples_occ[i], rp2.tplus_triples_occ[i]);
      const double ds_i = rich(rm2.tplus_scale_factors[i], rm1.tplus_scale_factors[i],
                               rp1.tplus_scale_factors[i], rp2.tplus_scale_factors[i]);
      f_fixed_scale += res.tplus_scale_factors[i] * de_t;
      f_scale_deriv += res.tplus_triples_occ[i] * ds_i;
    }
    require(std::isfinite(f_scale_deriv), label + " non-finite scale-derivative FD force");
    require_near(res.triples_forces[coord], f_tp_fd, 1.0e-8,
                 label + " (T+) analytic vs two-step FD force");
    require_near(res.triples_forces[coord], f_fixed_scale + f_scale_deriv, 1.0e-8,
                 label + " (T+) analytic vs decomposed FD force");
    max_tot_err = std::max(max_tot_err, std::abs(res.triples_forces[coord] - f_tp_fd));
    max_decomp_err = std::max(
        max_decomp_err, std::abs(res.triples_forces[coord] - (f_fixed_scale + f_scale_deriv)));
    max_scale_force = std::max(max_scale_force, std::abs(f_scale_deriv));
  }
  require(max_tot_err < 1.0e-8 && max_decomp_err < 1.0e-8,
          label + " (T+) analytic vs two-step FD force error exceeded 1e-8");
  require(max_scale_force > 1.0e-7,
          label + " expected nonzero scale-factor derivative force contribution");
  std::cout << std::scientific << std::setprecision(2) << "[PASS] #3588 1.3b Track B " << label
            << " (T+) FD err=" << max_tot_err << " decomp_err=" << max_decomp_err
            << " |F_scale_deriv|=" << max_scale_force << " Eh/bohr\n";
}

void test_track_b_kallay_tplus_rhf_and_uhf() {
  generativeqc::core::System obs, cabs, aux;
  build_h2o_systems(obs, cabs, aux, 0, 1);
  generativeqc::core::System obs_p, cabs_p, aux_p;
  build_h2o_systems(obs_p, cabs_p, aux_p, 1, 2);

  // 1. Frozen-core RHF H2O (T+) and closed-shell RHF == UHF orbital-by-orbital parity!
  generativeqc::f12::MolecularDfCcsdF12Options rhf_o{};
  rhf_o.enable_f12 = true;
  rhf_o.mp2_f12.n_frozen_core = 1;
  rhf_o.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  verify_tplus_partitions_and_scale_derivative_forces("RHF H2O frozen=1", obs, cabs, aux, rhf_o,
                                                      {2, 4, 5});

  auto uhf_cs_o = rhf_o;
  uhf_cs_o.mp2_f12.unrestricted = true;
  auto rhf_f = rhf_o;
  rhf_f.mp2_f12.compute_forces = true;
  auto uhf_f = uhf_cs_o;
  uhf_f.mp2_f12.compute_forces = true;
  const auto r_res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, rhf_f);
  const auto u_res = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, uhf_f);
  const std::size_t n_act = r_res.tplus_scale_factors.size();
  require(u_res.tplus_scale_factors.size() == 2 * n_act, "UHF closed-shell (T+) vector size");
  for (std::size_t i = 0; i < n_act; ++i) {
    require_near(u_res.tplus_mp2_occ[i], 0.5 * r_res.tplus_mp2_occ[i], 1.0e-11, "UHF==RHF e_mp2_a");
    require_near(u_res.tplus_mp2_occ[n_act + i], 0.5 * r_res.tplus_mp2_occ[i], 1.0e-11,
                 "UHF==RHF e_mp2_b");
    require_near(u_res.tplus_f12_occ[i], 0.5 * r_res.tplus_f12_occ[i], 1.0e-11, "UHF==RHF e_f12_a");
    require_near(u_res.tplus_triples_occ[i], 0.5 * r_res.tplus_triples_occ[i], 1.0e-11,
                 "UHF==RHF e_t_a");
    require_near(u_res.tplus_scale_factors[i], r_res.tplus_scale_factors[i], 1.0e-8,
                 "UHF==RHF scale_a");
    require_near(u_res.tplus_scale_factors[n_act + i], r_res.tplus_scale_factors[i], 1.0e-8,
                 "UHF==RHF scale_b");
  }
  require(r_res.triples_forces.size() == 3 * obs.atoms.size() &&
              u_res.triples_forces.size() == r_res.triples_forces.size(),
          "UHF==RHF (T+) triples_forces length mismatch");
  for (std::size_t c = 0; c < r_res.triples_forces.size(); ++c) {
    require_near(u_res.triples_forces[c], r_res.triples_forces[c], 1.0e-10,
                 "UHF==RHF (T+) triples force");
  }
  std::cout << "[PASS] #3588 1.3b Track B closed-shell H2O RHF==UHF (T+) orbital partitions, "
               "scale factors, and forces verified\n";

  // 2. Open-shell UHF H2O+ doublet frozen=1 (T+) partitions + scale-factor derivative forces!
  generativeqc::f12::MolecularDfCcsdF12Options uhf_p{};
  uhf_p.enable_f12 = true;
  uhf_p.mp2_f12.unrestricted = true;
  uhf_p.mp2_f12.n_frozen_core = 1;
  uhf_p.triples_model = generativeqc::f12::F12TriplesModel::TPlus;
  verify_tplus_partitions_and_scale_derivative_forces("UHF H2O+ frozen=1", obs_p, cabs_p, aux_p,
                                                      uhf_p, {2, 4, 5});
}

}  // namespace

int main() {
  test_track_c_kohn_tf12_nonzero_cabs_and_invariance();
  test_track_b_kallay_tplus_rhf_and_uhf();
  std::cout
      << "All #3588 Part 2 (1.3a Track C & 1.3b Track B) triples verification tests passed!\n";
  return 0;
}
