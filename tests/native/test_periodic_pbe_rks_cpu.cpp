#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "dft/periodic_rks.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "molecule/basis.hpp"

using namespace generativeqc;

namespace {

int g_failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    std::cerr << "FAIL: " << label << "\n";
    ++g_failures;
  }
}

core::System make_h2_sto3g_periodic() {
  core::System sys;
  sys.atoms = {
      {1, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 0.0, 1.4}, 0},
  };
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.electron_count = 2;
  sys.basis_representation = core::kSphericalBasis;
  sys.periodic.enabled = true;
  sys.periodic.pbc = {true, true, true};
  sys.periodic.lattice = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};

  // Standard STO-3G H 1s primitives (unnormalized; validate_and_normalize normalizes).
  const std::vector<core::Primitive> h_sto3g = {
      {3.425250914, 0.1543289673},
      {0.6239137298, 0.5353281423},
      {0.1688554040, 0.4446345422},
  };
  sys.shells = {
      {0u, 0u, h_sto3g},
      {1u, 0u, h_sto3g},
  };
  return sys;
}

core::System make_triclinic_h2o_sto3g_periodic() {
  core::System sys;
  sys.atoms = {
      {8, {1.0, 1.0, 1.0}, 0},
      {1, {2.43, 2.11, 1.0}, 0},
      {1, {-0.43, 2.11, 1.0}, 0},
  };
  sys.charge = 0;
  sys.multiplicity = 1;
  sys.electron_count = 10;
  sys.basis_representation = core::kSphericalBasis;
  sys.periodic.enabled = true;
  sys.periodic.pbc = {true, true, true};
  sys.periodic.lattice = {9.0, 0.5, 0.2, 0.3, 8.5, 0.4, 0.1, 0.2, 9.2};

  const std::vector<core::Primitive> o_1s = {
      {130.7093214, 0.1543289673},
      {23.80886605, 0.5353281423},
      {6.443608313, 0.4446345422},
  };
  const std::vector<core::Primitive> o_2s = {
      {5.033151319, -0.09996722919},
      {1.169596125, 0.3995128261},
      {0.3803889600, 0.7001154689},
  };
  const std::vector<core::Primitive> o_2p = {
      {5.033151319, 0.1559162750},
      {1.169596125, 0.6076837186},
      {0.3803889600, 0.3919573931},
  };
  const std::vector<core::Primitive> h_1s = {
      {3.425250914, 0.1543289673},
      {0.6239137298, 0.5353281423},
      {0.1688554040, 0.4446345422},
  };
  sys.shells = {
      {0u, 0u, o_1s}, {0u, 0u, o_2s}, {0u, 1u, o_2p}, {1u, 0u, h_1s}, {2u, 0u, h_1s},
  };
  return sys;
}

void test_ewald_and_rsgdf_invariances() {
  core::System h2 = make_h2_sto3g_periodic();
  std::string err;
  check(molecule::validate_and_normalize(h2, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2 validate_and_normalize: " + err);

  core::PeriodicCell cell;
  check(core::PeriodicCell::create(h2.periodic.lattice, h2.periodic.pbc, cell, err),
        "H2 PeriodicCell::create: " + err);

  // 1. Ewald splitting eta invariance for E_ion and V_nuc.
  integrals::PeriodicGaussianOptions opt1;
  opt1.ewald_eta_override = 0.35;
  integrals::PeriodicOneElectronGamma oe1;
  check(integrals::build_periodic_one_electron_gamma(cell, h2, opt1, oe1, err),
        "H2 one-electron eta=0.35: " + err);

  integrals::PeriodicGaussianOptions opt2;
  opt2.ewald_eta_override = 0.60;
  integrals::PeriodicOneElectronGamma oe2;
  check(integrals::build_periodic_one_electron_gamma(cell, h2, opt2, oe2, err),
        "H2 one-electron eta=0.60: " + err);

  check(std::abs(oe1.ion_ewald_energy - oe2.ion_ewald_energy) < 1.0e-11,
        "E_ion Ewald eta invariance < 1e-11");
  double max_vnuc_diff = 0.0;
  for (std::size_t i = 0; i < oe1.nuclear.size(); ++i) {
    max_vnuc_diff = std::max(max_vnuc_diff, std::abs(oe1.nuclear[i] - oe2.nuclear[i]));
  }
  check(max_vnuc_diff < 1.0e-11, "V_nuc Ewald eta invariance < 1e-11");

  // Verify exact symmetry of S, T, V_nuc.
  const std::size_t nbf = oe1.nbf;
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      check(std::abs(oe1.overlap[i * nbf + j] - oe1.overlap[j * nbf + i]) < 1.0e-14, "S symmetry");
      check(std::abs(oe1.kinetic[i * nbf + j] - oe1.kinetic[j * nbf + i]) < 1.0e-14, "T symmetry");
      check(std::abs(oe1.nuclear[i * nbf + j] - oe1.nuclear[j * nbf + i]) < 1.0e-14,
            "V_nuc symmetry");
    }
  }

  // 2. RS-GDF range-separation omega invariance on triclinic H2O (includes s and p shells).
  core::System h2o = make_triclinic_h2o_sto3g_periodic();
  check(molecule::validate_and_normalize(h2o, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2O validate_and_normalize: " + err);
  core::PeriodicCell h2o_cell;
  check(core::PeriodicCell::create(h2o.periodic.lattice, h2o.periodic.pbc, h2o_cell, err),
        "H2O PeriodicCell::create: " + err);
  integrals::PeriodicOneElectronGamma h2o_1e;
  check(integrals::build_periodic_one_electron_gamma(h2o_cell, h2o, {}, h2o_1e, err),
        "H2O one-electron build: " + err);

  core::System h2o_aux;
  check(integrals::make_even_tempered_auxiliary_basis(h2o, h2o_aux, err),
        "H2O ETB aux build: " + err);

  integrals::PeriodicGaussianOptions df_opt1;
  df_opt1.df_omega_override = 0.28;
  integrals::PeriodicGaussianOptions df_opt2;
  df_opt2.df_omega_override = 0.52;
  integrals::PeriodicRsGdfGamma df1, df2;
  check(integrals::build_periodic_rs_gdf_gamma(h2o_cell, h2o, h2o_aux, h2o_1e.overlap, df_opt1, df1,
                                               err),
        "H2O RS-GDF omega=0.28: " + err);
  check(integrals::build_periodic_rs_gdf_gamma(h2o_cell, h2o, h2o_aux, h2o_1e.overlap, df_opt2, df2,
                                               err),
        "H2O RS-GDF omega=0.52: " + err);

  double max_m_diff = 0.0;
  for (std::size_t i = 0; i < df1.metric.size(); ++i) {
    max_m_diff = std::max(max_m_diff, std::abs(df1.metric[i] - df2.metric[i]));
  }
  double max_3c_diff = 0.0;
  for (std::size_t i = 0; i < df1.three_center_packed.size(); ++i) {
    max_3c_diff =
        std::max(max_3c_diff, std::abs(df1.three_center_packed[i] - df2.three_center_packed[i]));
  }
  check(max_m_diff < 1.0e-8, "RS-GDF 2c metric omega invariance < 1e-8");
  check(max_3c_diff < 1.0e-8, "RS-GDF 3c integral omega invariance < 1e-8");
  check(df1.retained_bytes > 0u, "RS-GDF reports positive retained_bytes");

  // 3. Strictly PSD Coulomb J[D] check and memory budget enforcement.
  std::vector<double> test_d(h2o_1e.nbf * h2o_1e.nbf, 0.0);
  for (std::size_t i = 0; i < h2o_1e.nbf; ++i) test_d[i * h2o_1e.nbf + i] = 0.5;
  std::vector<double> j1, j2;
  check(df1.build_coulomb_j(test_d, j1, err) && df2.build_coulomb_j(test_d, j2, err),
        "RS-GDF build_coulomb_j: " + err);
  double ej1 = 0.0;
  double max_j_diff = 0.0;
  for (std::size_t i = 0; i < j1.size(); ++i) {
    ej1 += 0.5 * test_d[i] * j1[i];
    max_j_diff = std::max(max_j_diff, std::abs(j1[i] - j2[i]));
  }
  check(ej1 >= 0.0 && std::isfinite(ej1), "RS-GDF Hartree energy non-negative and finite");
  check(max_j_diff < 1.0e-8, "RS-GDF J[D] omega invariance < 1e-8");

  integrals::PeriodicGaussianOptions tiny_budget;
  tiny_budget.df_memory_budget_bytes = 64u;
  integrals::PeriodicRsGdfGamma df_small;
  std::string budget_err;
  check(!integrals::build_periodic_rs_gdf_gamma(h2o_cell, h2o, h2o_aux, h2o_1e.overlap, tiny_budget,
                                                df_small, budget_err),
        "RS-GDF enforces df_memory_budget_bytes");
}

void test_periodic_pbe_rks_convergence_and_guards() {
  core::System h2 = make_h2_sto3g_periodic();
  std::string err;
  check(molecule::validate_and_normalize(h2, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2 normalize: " + err);

  dft::PeriodicRksOptions ropt;
  ropt.energy_tolerance = 1.0e-10;
  ropt.density_tolerance = 1.0e-8;
  dft::PeriodicRksResult res;
  check(dft::run_periodic_pbe_rks_cpu(h2, nullptr, ropt, res, err),
        "H2 run_periodic_pbe_rks_cpu: " + err);
  check(res.converged, "H2 periodic PBE converged");
  check(std::abs(res.electron_count - 2.0) < 1.0e-10, "H2 Tr(D S) == 2");
  check(std::abs(res.quadrature_electrons - 2.0) < 1.0e-4, "H2 periodic Becke quad_e ~ 2");
  check(std::abs(res.total_energy - (-1.1606780578)) < 1.0e-6, "H2 total energy regression");

  core::System h2o = make_triclinic_h2o_sto3g_periodic();
  check(molecule::validate_and_normalize(h2o, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2O normalize: " + err);
  dft::PeriodicRksResult h2o_res;
  check(dft::run_periodic_pbe_rks_cpu(h2o, nullptr, ropt, h2o_res, err),
        "H2O run_periodic_pbe_rks_cpu: " + err);
  check(h2o_res.converged, "triclinic H2O periodic PBE converged");
  check(std::abs(h2o_res.electron_count - 10.0) < 1.0e-10, "H2O Tr(D S) == 10");
  check(std::abs(h2o_res.quadrature_electrons - 10.0) < 2.0e-3, "H2O periodic Becke quad_e ~ 10");
  check(std::abs(h2o_res.total_energy - (-75.2245533993)) < 1.0e-5,
        "triclinic H2O total energy regression");

  // Fail-closed guards.
  core::System non_periodic = h2;
  non_periodic.periodic.enabled = false;
  check(!dft::run_periodic_pbe_rks_cpu(non_periodic, nullptr, ropt, res, err),
        "rejects non-periodic system");

  core::System charged = h2;
  charged.charge = 1;
  charged.electron_count = 1;
  check(!dft::run_periodic_pbe_rks_cpu(charged, nullptr, ropt, res, err), "rejects charged cell");

  core::System triplet = h2;
  triplet.multiplicity = 3;
  check(!dft::run_periodic_pbe_rks_cpu(triplet, nullptr, ropt, res, err),
        "rejects non-singlet cell");

  core::System ecp_sys = h2;
  ecp_sys.atoms[0].ecp_core = 2;
  check(!dft::run_periodic_pbe_rks_cpu(ecp_sys, nullptr, ropt, res, err), "rejects ECP atoms");
}

void test_periodic_pbe_rks_gradient_invariances_and_forces() {
  core::System h2o = make_triclinic_h2o_sto3g_periodic();
  std::string err;
  check(molecule::validate_and_normalize(h2o, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2O grad normalize: " + err);
  core::PeriodicCell cell;
  check(core::PeriodicCell::create(h2o.periodic.lattice, h2o.periodic.pbc, cell, err),
        "H2O grad PeriodicCell::create: " + err);

  // 1. Ion Ewald and one-electron gradient eta invariance.
  integrals::PeriodicGaussianOptions gopt1;
  gopt1.ewald_eta_override = 0.32;
  integrals::PeriodicGaussianOptions gopt2;
  gopt2.ewald_eta_override = 0.56;

  std::vector<double> g_ion1, g_ion2;
  check(
      integrals::evaluate_periodic_ion_ewald_gradient(cell, h2o.atoms, 0.32, 1.0e-13, g_ion1, err),
      "ion gradient eta=0.32: " + err);
  check(
      integrals::evaluate_periodic_ion_ewald_gradient(cell, h2o.atoms, 0.56, 1.0e-13, g_ion2, err),
      "ion gradient eta=0.56: " + err);
  double max_ion_diff = 0.0;
  for (std::size_t i = 0; i < g_ion1.size(); ++i) {
    max_ion_diff = std::max(max_ion_diff, std::abs(g_ion1[i] - g_ion2[i]));
  }
  check(max_ion_diff < 1.0e-10, "ion Ewald gradient eta invariance < 1e-10");

  // Run converged SCF to obtain realistic D and approximate W for 1e and RS-GDF gradient checks.
  dft::PeriodicRksOptions ropt;
  ropt.energy_tolerance = 1.0e-11;
  ropt.density_tolerance = 1.0e-9;
  ropt.compute_forces = true;
  dft::PeriodicRksResult h2o_res;
  check(dft::run_periodic_pbe_rks_cpu(h2o, nullptr, ropt, h2o_res, err),
        "H2O periodic PBE forces: " + err);
  check(h2o_res.converged, "H2O periodic PBE forces converged");
  check(h2o_res.forces.size() == h2o.atoms.size() * 3u, "H2O force vector length == 3 * nat");

  // Check translational net-force conservation |sum_I F_I| < 1e-11.
  for (int axis = 0; axis < 3; ++axis) {
    double sum_f = 0.0;
    for (std::size_t a = 0; a < h2o.atoms.size(); ++a) {
      sum_f += h2o_res.forces[3u * a + static_cast<std::size_t>(axis)];
    }
    check(std::abs(sum_f) < 1.0e-11, "H2O analytic net force zero-sum");
  }

  std::vector<double> g_1e1, g_1e2;
  check(integrals::evaluate_periodic_one_electron_gamma_gradient(
            cell, h2o, h2o_res.density, h2o_res.density, gopt1, g_1e1, err),
        "1e gradient eta=0.32: " + err);
  check(integrals::evaluate_periodic_one_electron_gamma_gradient(
            cell, h2o, h2o_res.density, h2o_res.density, gopt2, g_1e2, err),
        "1e gradient eta=0.56: " + err);
  double max_1e_diff = 0.0;
  for (std::size_t i = 0; i < g_1e1.size(); ++i) {
    max_1e_diff = std::max(max_1e_diff, std::abs(g_1e1[i] - g_1e2[i]));
  }
  check(max_1e_diff < 1.0e-10, "1e gradient Ewald eta invariance < 1e-10");

  // 2. RS-GDF gradient omega invariance.
  integrals::PeriodicOneElectronGamma oe;
  check(integrals::build_periodic_one_electron_gamma(cell, h2o, {}, oe, err),
        "H2O 1e for RS-GDF grad: " + err);
  core::System aux;
  check(integrals::make_even_tempered_auxiliary_basis(h2o, aux, err), "H2O ETB aux: " + err);
  integrals::PeriodicGaussianOptions df_opt1, df_opt2;
  df_opt1.df_omega_override = 0.28;
  df_opt2.df_omega_override = 0.52;
  integrals::PeriodicRsGdfGamma df1, df2;
  check(integrals::build_periodic_rs_gdf_gamma(cell, h2o, aux, oe.overlap, df_opt1, df1, err),
        "RS-GDF build omega=0.28: " + err);
  check(integrals::build_periodic_rs_gdf_gamma(cell, h2o, aux, oe.overlap, df_opt2, df2, err),
        "RS-GDF build omega=0.52: " + err);
  std::vector<double> g_df1, g_df2;
  check(integrals::evaluate_periodic_rs_gdf_gamma_gradient(cell, h2o, aux, df1, h2o_res.density,
                                                           df_opt1, g_df1, err),
        "RS-GDF grad omega=0.28: " + err);
  check(integrals::evaluate_periodic_rs_gdf_gamma_gradient(cell, h2o, aux, df2, h2o_res.density,
                                                           df_opt2, g_df2, err),
        "RS-GDF grad omega=0.52: " + err);
  double max_df_diff = 0.0;
  for (std::size_t i = 0; i < g_df1.size(); ++i) {
    max_df_diff = std::max(max_df_diff, std::abs(g_df1[i] - g_df2[i]));
  }
  check(max_df_diff < 1.0e-8, "RS-GDF gradient omega invariance < 1e-8");

  // 3. Centered finite-difference check on H2 z-coordinate.
  core::System h2 = make_h2_sto3g_periodic();
  check(molecule::validate_and_normalize(h2, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2 grad normalize: " + err);
  dft::PeriodicRksResult h2_res;
  check(dft::run_periodic_pbe_rks_cpu(h2, nullptr, ropt, h2_res, err), "H2 PBE forces: " + err);
  check(h2_res.converged && h2_res.forces.size() == 6u, "H2 PBE forces converged");
  const double h = 1.0e-4;
  dft::PeriodicRksOptions eopt = ropt;
  eopt.compute_forces = false;
  core::System h2_p = h2;
  core::System h2_m = h2;
  h2_p.atoms[1].position[2] += h;
  h2_m.atoms[1].position[2] -= h;
  dft::PeriodicRksResult res_p, res_m;
  check(dft::run_periodic_pbe_rks_cpu(h2_p, nullptr, eopt, res_p, err) &&
            dft::run_periodic_pbe_rks_cpu(h2_m, nullptr, eopt, res_m, err),
        "H2 FD energy solves: " + err);
  const double fz_fd = -(res_p.total_energy - res_m.total_energy) / (2.0 * h);
  check(std::abs(h2_res.forces[5] - fz_fd) < 1.0e-5,
        "H2 analytic force matches centered FD < 1e-5");
  check(std::abs(h2_res.forces[2] + h2_res.forces[5]) < 1.0e-12, "H2 net force zero-sum < 1e-12");

  // 4. Analytic Cauchy stress eta/omega invariances, symmetry, and finite-strain check.
  std::array<double, 9> s_ion1{}, s_ion2{};
  check(integrals::evaluate_periodic_ion_ewald_derivatives(cell, h2o.atoms, 0.32, 1.0e-13, nullptr,
                                                           &s_ion1, err) &&
            integrals::evaluate_periodic_ion_ewald_derivatives(cell, h2o.atoms, 0.56, 1.0e-13,
                                                               nullptr, &s_ion2, err),
        "ion strain eta invariance calls: " + err);
  double max_sion_diff = 0.0;
  for (std::size_t i = 0; i < 9u; ++i)
    max_sion_diff = std::max(max_sion_diff, std::abs(s_ion1[i] - s_ion2[i]));
  check(max_sion_diff < 1.0e-10, "ion Ewald strain eta invariance < 1e-10");

  std::array<double, 9> s_1e1{}, s_1e2{};
  check(integrals::evaluate_periodic_one_electron_gamma_derivatives(
            cell, h2o, h2o_res.density, h2o_res.density, gopt1, nullptr, &s_1e1, err) &&
            integrals::evaluate_periodic_one_electron_gamma_derivatives(
                cell, h2o, h2o_res.density, h2o_res.density, gopt2, nullptr, &s_1e2, err),
        "1e strain eta invariance calls: " + err);
  double max_s1e_diff = 0.0;
  for (std::size_t i = 0; i < 9u; ++i)
    max_s1e_diff = std::max(max_s1e_diff, std::abs(s_1e1[i] - s_1e2[i]));
  check(max_s1e_diff < 1.0e-10, "1e strain Ewald eta invariance < 1e-10");

  std::array<double, 9> s_df1{}, s_df2{};
  check(integrals::evaluate_periodic_rs_gdf_gamma_derivatives(cell, h2o, aux, df1, h2o_res.density,
                                                              df_opt1, nullptr, &s_df1, err) &&
            integrals::evaluate_periodic_rs_gdf_gamma_derivatives(
                cell, h2o, aux, df2, h2o_res.density, df_opt2, nullptr, &s_df2, err),
        "RS-GDF strain omega invariance calls: " + err);
  double max_sdf_diff = 0.0;
  for (std::size_t i = 0; i < 9u; ++i)
    max_sdf_diff = std::max(max_sdf_diff, std::abs(s_df1[i] - s_df2[i]));
  check(max_sdf_diff < 1.0e-8, "RS-GDF strain omega invariance < 1e-8");

  dft::PeriodicRksOptions sopt = ropt;
  sopt.compute_forces = false;
  sopt.compute_stress = true;
  dft::PeriodicRksResult h2_sres;
  check(dft::run_periodic_pbe_rks_cpu(h2, nullptr, sopt, h2_sres, err), "H2 PBE stress: " + err);
  check(h2_sres.converged && h2_sres.has_stress, "H2 PBE stress converged and populated");
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      check(std::abs(h2_sres.stress[3u * a + b] - h2_sres.stress[3u * b + a]) < 1.0e-12,
            "H2 Cauchy stress symmetry");
    }
  }
  const double eps = 1.0e-4;
  core::System h2_sp = h2;
  core::System h2_sm = h2;
  h2_sp.periodic.lattice[8] *= (1.0 + eps);
  h2_sp.atoms[1].position[2] *= (1.0 + eps);
  h2_sm.periodic.lattice[8] *= (1.0 - eps);
  h2_sm.atoms[1].position[2] *= (1.0 - eps);
  dft::PeriodicRksResult srp, srm;
  check(dft::run_periodic_pbe_rks_cpu(h2_sp, nullptr, eopt, srp, err) &&
            dft::run_periodic_pbe_rks_cpu(h2_sm, nullptr, eopt, srm, err),
        "H2 finite-strain energy solves: " + err);
  const double vol_h2 = 8.0 * 8.0 * 8.0;
  const double szz_fd = (srp.total_energy - srm.total_energy) / (2.0 * eps * vol_h2);
  check(std::abs(h2_sres.stress[8] - szz_fd) < 1.0e-7,
        "H2 analytic stress zz matches centered finite strain < 1e-7");
}

void test_periodic_kpoints_parity_and_invariances() {
  core::System h2o = make_triclinic_h2o_sto3g_periodic();
  std::string err;
  check(molecule::validate_and_normalize(h2o, err, 4u) == GENERATIVEQC_STATUS_SUCCESS,
        "H2O kpt normalize: " + err);

  // 1. Force complex Bloch k-point path at Gamma and verify exact parity with real Gamma path.
  dft::PeriodicRksOptions gopt;
  gopt.energy_tolerance = 1.0e-11;
  gopt.density_tolerance = 1.0e-9;
  gopt.compute_forces = true;
  gopt.compute_stress = true;

  dft::PeriodicRksOptions kopt = gopt;
  kopt.force_kpoint_path = true;

  dft::PeriodicRksResult gamma_res, kgamma_res;
  check(dft::run_periodic_pbe_rks_cpu(h2o, nullptr, gopt, gamma_res, err),
        "H2O Gamma path: " + err);
  check(dft::run_periodic_pbe_rks_cpu(h2o, nullptr, kopt, kgamma_res, err),
        "H2O forced k-point path at Gamma: " + err);
  check(gamma_res.converged && kgamma_res.converged, "H2O Gamma vs k-point converged");
  check(std::abs(gamma_res.total_energy - kgamma_res.total_energy) < 1.0e-11,
        "H2O forced k-point Gamma energy parity < 1e-11");
  double max_fdiff = 0.0;
  for (std::size_t i = 0; i < gamma_res.forces.size(); ++i) {
    const double diff = std::abs(gamma_res.forces[i] - kgamma_res.forces[i]);
    check(std::isfinite(diff), "H2O forced k-point Gamma force diff finite");
    max_fdiff = std::max(max_fdiff, diff);
  }
  check(max_fdiff < 1.0e-10, "H2O forced k-point Gamma force parity < 1e-10");
  double max_sdiff = 0.0;
  for (std::size_t i = 0; i < 9u; ++i) {
    const double diff = std::abs(gamma_res.stress[i] - kgamma_res.stress[i]);
    check(std::isfinite(diff), "H2O forced k-point Gamma stress diff finite");
    max_sdiff = std::max(max_sdiff, diff);
  }
  check(max_sdiff < 1.0e-11, "H2O forced k-point Gamma stress parity < 1e-11");

  // 2. General k-point (0.25, 0.125, -0.375): k -> k + G invariance and time-reversal invariance.
  core::System h2o_k = h2o;
  h2o_k.periodic.kpoints = {{{0.25, 0.125, -0.375}, 1.0}};
  core::System h2o_k_shift = h2o;
  h2o_k_shift.periodic.kpoints = {{{1.25, -0.875, 1.625}, 1.0}};
  core::System h2o_mk = h2o;
  h2o_mk.periodic.kpoints = {{{-0.25, -0.125, 0.375}, 1.0}};

  dft::PeriodicRksResult rk, rk_shift, rmk;
  check(dft::run_periodic_pbe_rks_cpu(h2o_k, nullptr, gopt, rk, err) &&
            dft::run_periodic_pbe_rks_cpu(h2o_k_shift, nullptr, gopt, rk_shift, err) &&
            dft::run_periodic_pbe_rks_cpu(h2o_mk, nullptr, gopt, rmk, err),
        "H2O general k-point invariance solves: " + err);
  check(std::abs(rk.total_energy - rk_shift.total_energy) < 1.0e-11,
        "H2O k -> k + G energy invariance < 1e-11");
  check(std::abs(rk.total_energy - rmk.total_energy) < 1.0e-11,
        "H2O k -> -k energy invariance < 1e-11");
  for (std::size_t i = 0; i < rk.forces.size(); ++i) {
    check(std::abs(rk.forces[i] - rk_shift.forces[i]) < 1.0e-10, "H2O k -> k + G force invariance");
    check(std::abs(rk.forces[i] - rmk.forces[i]) < 1.0e-10, "H2O k -> -k force invariance");
  }
  for (std::size_t i = 0; i < 9u; ++i) {
    check(std::abs(rk.stress[i] - rk_shift.stress[i]) < 1.0e-10,
          "H2O k -> k + G stress invariance");
    check(std::abs(rk.stress[i] - rmk.stress[i]) < 1.0e-10, "H2O k -> -k stress invariance");
  }

  // 3. Ewald eta and RS-GDF omega invariance at general k-point.
  core::PeriodicCell cell;
  check(core::PeriodicCell::create(h2o_k.periodic.lattice, h2o_k.periodic.pbc, cell, err),
        "H2O kpt PeriodicCell::create: " + err);
  integrals::PeriodicGaussianOptions o1, o2;
  o1.ewald_eta_override = 0.34;
  o2.ewald_eta_override = 0.58;
  integrals::PeriodicOneElectronKPoints oe1, oe2;
  check(integrals::build_periodic_one_electron_kpoints(cell, h2o_k, h2o_k.periodic.kpoints, o1, oe1,
                                                       err) &&
            integrals::build_periodic_one_electron_kpoints(cell, h2o_k, h2o_k.periodic.kpoints, o2,
                                                           oe2, err),
        "H2O kpt 1e eta invariance: " + err);
  double max_v_diff = 0.0;
  for (std::size_t i = 0; i < oe1.nuclear_k[0].size(); ++i) {
    const double diff = std::abs(oe1.nuclear_k[0][i] - oe2.nuclear_k[0][i]);
    check(std::isfinite(diff), "H2O kpt V_nuc(k) Ewald eta diff finite");
    max_v_diff = std::max(max_v_diff, diff);
  }
  check(max_v_diff < 1.0e-11, "H2O kpt V_nuc(k) Ewald eta invariance < 1e-11");

  core::System aux;
  check(integrals::make_even_tempered_auxiliary_basis(h2o_k, aux, err), "H2O kpt aux: " + err);
  integrals::PeriodicGaussianOptions d1, d2;
  d1.df_omega_override = 0.28;
  d2.df_omega_override = 0.52;
  integrals::PeriodicRsGdfKPoints df1, df2;
  check(integrals::build_periodic_rs_gdf_kpoints(cell, h2o_k, aux, h2o_k.periodic.kpoints,
                                                 oe1.overlap_k, d1, df1, err) &&
            integrals::build_periodic_rs_gdf_kpoints(cell, h2o_k, aux, h2o_k.periodic.kpoints,
                                                     oe1.overlap_k, d2, df2, err),
        "H2O kpt RS-GDF omega invariance: " + err);
  std::vector<std::vector<std::complex<double>>> d_k(
      1, std::vector<std::complex<double>>(oe1.nbf * oe1.nbf, {0.0, 0.0}));
  for (std::size_t i = 0; i < oe1.nbf; ++i) d_k[0][i * oe1.nbf + i] = {0.5, 0.0};
  std::vector<std::vector<std::complex<double>>> j1_k, j2_k;
  check(df1.build_coulomb_j(d_k, j1_k, err) && df2.build_coulomb_j(d_k, j2_k, err),
        "H2O kpt RS-GDF build_coulomb_j: " + err);
  double max_jk_diff = 0.0;
  for (std::size_t i = 0; i < j1_k[0].size(); ++i) {
    const double diff = std::abs(j1_k[0][i] - j2_k[0][i]);
    check(std::isfinite(diff), "H2O kpt RS-GDF J(k) omega diff finite");
    max_jk_diff = std::max(max_jk_diff, diff);
  }
  check(max_jk_diff < 1.0e-7, "H2O kpt RS-GDF J(k) omega invariance < 1e-7");
}

void test_periodic_xc_hessian_analytic_parity() {
  using dft::PeriodicXcFunctional;
  using dft::detail::compute_periodic_xc_hessian_5x5_rks_cpu;
  using dft::detail::evaluate_periodic_xc_point_rks_pub;

  struct Sample {
    const char* label;
    PeriodicXcFunctional func;
    bool needs_tau;
    double omega;
    double rho, gx, gy, gz, tk;
    double tol;
  };
  const Sample samples[] = {
      {"PBE interior", PeriodicXcFunctional::Pbe, false, 0.11, 0.35, 0.12, -0.07, 0.05, 0.0,
       1.0e-9},
      {"PBE zero-grad", PeriodicXcFunctional::Pbe, false, 0.11, 0.42, 0.0, 0.0, 0.0, 0.0, 1.0e-9},
      {"PBE0 interior", PeriodicXcFunctional::Pbe0, false, 0.11, 0.28, -0.09, 0.14, 0.06, 0.0,
       1.0e-9},
      {"HSE06 small-w small-s", PeriodicXcFunctional::Hse06, false, 0.11, 0.50, 0.08, -0.05, 0.03,
       0.0, 1.0e-9},
      {"HSE06 mid-w small-s", PeriodicXcFunctional::Hse06, false, 0.11, 1.0e-4, 2.0e-6, -1.0e-6,
       1.5e-6, 0.0, 1.0e-9},
      {"HSE06 large-w (w>14)", PeriodicXcFunctional::Hse06, false, 0.11, 1.0e-8, 2.0e-11, -1.0e-11,
       1.5e-11, 0.0, 1.0e-8},
      {"HSE06 ramp-s (1<s<15)", PeriodicXcFunctional::Hse06, false, 0.11, 0.15, 0.85, -0.45, 0.30,
       0.0, 1.0e-9},
      {"HSE06 sat-s (s>15)", PeriodicXcFunctional::Hse06, false, 0.11, 0.02, 1.20, -0.80, 0.60, 0.0,
       1.0e-9},
      {"HSE06 zero-grad", PeriodicXcFunctional::Hse06, false, 0.11, 0.30, 0.0, 0.0, 0.0, 0.0,
       1.0e-9},
      {"r2SCAN interior", PeriodicXcFunctional::R2scan, true, 0.11, 0.32, 0.11, -0.06, 0.04, 0.45,
       1.0e-8},
  };

  for (const auto& s : samples) {
    double h5[5][5]{};
    compute_periodic_xc_hessian_5x5_rks_cpu(s.func, s.omega, nullptr, s.needs_tau, s.rho, s.gx,
                                            s.gy, s.gz, s.tk, h5);
    const int ndim = s.needs_tau ? 5 : 4;
    for (int i = 0; i < ndim; ++i) {
      for (int j = 0; j < ndim; ++j) {
        check(std::isfinite(h5[i][j]), std::string(s.label) + " finite Hessian");
        check(std::abs(h5[i][j] - h5[j][i]) == 0.0, std::string(s.label) + " symmetric Hessian");
      }
    }

    // Independent 4th-order Richardson centered finite difference reference of first derivatives.
    const double base[5]{s.rho, s.gx, s.gy, s.gz, s.tk};
    const double gnorm = std::sqrt(s.gx * s.gx + s.gy * s.gy + s.gz * s.gz);
    const double g_scale = std::max(gnorm, 1.0e-3 * s.rho);
    const double steps[5]{
        std::max(1.0e-16, 1.0e-3 * s.rho),
        std::max(1.0e-16, 1.0e-3 * g_scale),
        std::max(1.0e-16, 1.0e-3 * g_scale),
        std::max(1.0e-16, 1.0e-3 * g_scale),
        std::max(1.0e-16, 1.0e-3 * std::max(s.tk, 1.0e-3 * s.rho)),
    };
    double fd[5][5]{};
    for (int j = 0; j < ndim; ++j) {
      const double h = steps[j];
      double xp1[5]{base[0], base[1], base[2], base[3], base[4]};
      double xm1[5]{base[0], base[1], base[2], base[3], base[4]};
      double xp2[5]{base[0], base[1], base[2], base[3], base[4]};
      double xm2[5]{base[0], base[1], base[2], base[3], base[4]};
      xp1[j] += h;
      xm1[j] -= h;
      xp2[j] += 0.5 * h;
      xm2[j] -= 0.5 * h;
      double e0 = 0.0, vp1[5]{}, vm1[5]{}, vp2[5]{}, vm2[5]{};
      check(evaluate_periodic_xc_point_rks_pub(s.func, s.omega, nullptr, xp1[0], xp1[1], xp1[2],
                                               xp1[3], 0.5 * xp1[4], e0, vp1[0], vp1[1], vp1[2],
                                               vp1[3], vp1[4]),
            std::string(s.label) + " FD +h eval");
      check(evaluate_periodic_xc_point_rks_pub(s.func, s.omega, nullptr, xm1[0], xm1[1], xm1[2],
                                               xm1[3], 0.5 * xm1[4], e0, vm1[0], vm1[1], vm1[2],
                                               vm1[3], vm1[4]),
            std::string(s.label) + " FD -h eval");
      check(evaluate_periodic_xc_point_rks_pub(s.func, s.omega, nullptr, xp2[0], xp2[1], xp2[2],
                                               xp2[3], 0.5 * xp2[4], e0, vp2[0], vp2[1], vp2[2],
                                               vp2[3], vp2[4]),
            std::string(s.label) + " FD +h/2 eval");
      check(evaluate_periodic_xc_point_rks_pub(s.func, s.omega, nullptr, xm2[0], xm2[1], xm2[2],
                                               xm2[3], 0.5 * xm2[4], e0, vm2[0], vm2[1], vm2[2],
                                               vm2[3], vm2[4]),
            std::string(s.label) + " FD -h/2 eval");
      for (int i = 0; i < ndim; ++i) {
        const double d1 = (vp1[i] - vm1[i]) / (2.0 * h);
        const double d2 = (vp2[i] - vm2[i]) / h;
        fd[i][j] = (4.0 * d2 - d1) / 3.0;
      }
    }
    double max_rel_err = 0.0;
    for (int i = 0; i < ndim; ++i) {
      for (int j = 0; j < ndim; ++j) {
        const double ref = 0.5 * (fd[i][j] + fd[j][i]);
        const double scale = std::max(1.0, std::abs(ref));
        max_rel_err = std::max(max_rel_err, std::abs(h5[i][j] - ref) / scale);
      }
    }
    char err_buf[64];
    std::snprintf(err_buf, sizeof(err_buf), "%.3e", max_rel_err);
    check(max_rel_err < s.tol,
          std::string(s.label) + " analytic f_xc Hessian vs FD err=" + err_buf);
  }
}

}  // namespace

int main() {
  std::cout << std::setprecision(12) << std::fixed;
  test_ewald_and_rsgdf_invariances();
  test_periodic_pbe_rks_convergence_and_guards();
  test_periodic_pbe_rks_gradient_invariances_and_forces();
  test_periodic_kpoints_parity_and_invariances();
  test_periodic_xc_hessian_analytic_parity();
  if (g_failures != 0) {
    std::cerr << g_failures << " periodic PBE RKS CPU native test check(s) failed\n";
    return 1;
  }
  std::cout << "PASS: periodic PBE RKS CPU native tests\n";
  return 0;
}
