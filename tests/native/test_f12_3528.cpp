#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_molecular.hpp"
#include "solver/orbital_stability.hpp"
#include "solver/rhf_diis_rotation.hpp"
#include "tensor/cpu_linalg.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3528 failure: " + message);
  }
}

void require_near(double actual, double ref, double tol, const std::string& label) {
  require(std::isfinite(actual) && std::isfinite(ref), label + " contains non-finite value");
  const double err = std::abs(actual - ref);
  require(std::isfinite(err) && err < tol, label + " mismatch: actual=" + std::to_string(actual) +
                                               " ref=" + std::to_string(ref) +
                                               " err=" + std::to_string(err));
}

generativeqc::core::System make_normalized_system(std::vector<generativeqc::core::Atom> atoms,
                                                  std::vector<generativeqc::core::Shell> shells,
                                                  int charge, unsigned multiplicity,
                                                  generativeqc::core::BasisRepresentation rep) {
  generativeqc::core::System sys;
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  sys.basis_representation = rep;
  std::string detail;
  require(
      generativeqc::molecule::validate_and_normalize(sys, detail) == GENERATIVEQC_STATUS_SUCCESS,
      "validate_and_normalize failed: " + detail);
  return sys;
}

struct MolecularFixture {
  generativeqc::core::System obs;
  generativeqc::core::System cabs;
  generativeqc::core::System aux;
};

MolecularFixture make_h2o_fixture(bool large_obs) {
  const std::vector<generativeqc::core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 1.430428, 1.107157}, 0},
      {1, {0.0, -1.430428, 1.107157}, 0},
  };
  std::vector<generativeqc::core::Shell> obs_shells;
  // Oxygen OBS
  obs_shells.push_back(
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}});
  obs_shells.push_back({0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}}});
  obs_shells.push_back({0, 0, {{0.380389, 1.0}}});
  obs_shells.push_back({0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}}});
  obs_shells.push_back({0, 1, {{0.380389, 1.0}}});
  if (large_obs) {
    obs_shells.push_back({0, 0, {{0.14, 1.0}}});
    obs_shells.push_back({0, 1, {{0.15, 1.0}}});
    obs_shells.push_back({0, 2, {{1.185, 1.0}}});
  }
  for (uint32_t h = 1; h <= 2; ++h) {
    obs_shells.push_back({h, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}});
    obs_shells.push_back({h, 0, {{0.1220, 1.0}}});
    if (large_obs) {
      obs_shells.push_back({h, 1, {{0.727, 1.0}}});
    }
  }

  std::vector<generativeqc::core::Shell> cabs_shells;
  cabs_shells.push_back({0, 0, {{0.85, 1.0}}});
  cabs_shells.push_back({0, 1, {{2.4, 1.0}}});
  cabs_shells.push_back({0, 2, {{0.55, 1.0}}});
  for (uint32_t h = 1; h <= 2; ++h) {
    cabs_shells.push_back({h, 0, {{1.1, 1.0}}});
    cabs_shells.push_back({h, 1, {{1.8, 1.0}}});
  }

  std::vector<generativeqc::core::Shell> aux_shells;
  for (double e : {80.0, 24.0, 7.5, 2.4, 0.78, 0.25}) {
    aux_shells.push_back({0, 0, {{e, 1.0}}});
  }
  for (double e : {14.0, 4.0, 1.2, 0.35}) {
    aux_shells.push_back({0, 1, {{e, 1.0}}});
  }
  for (double e : {3.2, 0.85}) {
    aux_shells.push_back({0, 2, {{e, 1.0}}});
  }
  for (uint32_t h = 1; h <= 2; ++h) {
    for (double e : {12.0, 3.2, 0.9, 0.25}) {
      aux_shells.push_back({h, 0, {{e, 1.0}}});
    }
    for (double e : {2.2, 0.6}) {
      aux_shells.push_back({h, 1, {{e, 1.0}}});
    }
  }

  return {
      make_normalized_system(atoms, obs_shells, 0, 1, generativeqc::core::kSphericalBasis),
      make_normalized_system(atoms, cabs_shells, 0, 1, generativeqc::core::kSphericalBasis),
      make_normalized_system(atoms, aux_shells, 0, 1, generativeqc::core::kSphericalBasis),
  };
}

// Test 1: Exact central-FD verification of both RHF internal (RHF->RHF) and external
// (RHF->UHF) Seeger-Pople stability Hessians (< 1e-8).
void test_rhf_internal_and_external_hessian_fd() {
  const auto fix = make_h2o_fixture(false);
  generativeqc::scf::DfRhfStabilitySolveOptions opts{};
  opts.check_internal_stability = true;
  opts.follow_instability = true;
  opts.check_external_stability = true;
  const auto solved = generativeqc::scf::run_df_rhf_with_stability_cpu(fix.obs, fix.aux, opts);
  require(solved.internal_stability.status ==
              generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "equilibrium H2O must be internally RHF-stable");
  require(solved.external_stability_checked &&
              solved.external_stability.status ==
                  generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "equilibrium H2O must be externally RHF->UHF-stable");

  const auto one_e = generativeqc::integrals::build_integrals(fix.obs, false, false);
  const auto df =
      generativeqc::integrals::build_density_fitting_integrals(fix.obs, fix.aux, false, 0.0);
  const std::size_t nbf = one_e.nbf;
  const std::size_t n_mo = solved.n_mo;
  const std::size_t n_occ = solved.n_occ;
  const std::size_t n_vir = n_mo - n_occ;
  const std::size_t naux = df.naux;
  const std::size_t nbf_sq = nbf * nbf;
  const auto metric =
      generativeqc::integrals::factor_density_fitting_metric(df.metric, naux, 1.0e-10);
  std::vector<double> b_ao(naux * nbf_sq, 0.0);
  generativeqc::tensor::cpu_gemm('N', 'T', naux, nbf_sq, naux, metric.inverse_square_root.data(),
                                 df.three_center.data(), b_ao.data(), 1.0, 0.0);
  std::vector<double> b_mo(naux * n_mo * n_mo, 0.0);
  std::vector<double> half(nbf * n_mo, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bp = b_ao.data() + p * nbf_sq;
    generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, solved.c_mo.data(), half.data());
    generativeqc::tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, solved.c_mo.data(), half.data(),
                                   b_mo.data() + p * n_mo * n_mo);
  }

  // Build deterministic unit trial rotation vector x [n_occ * n_vir].
  const std::size_t dim = n_occ * n_vir;
  std::vector<double> x(dim, 0.0);
  double x_norm = 0.0;
  for (std::size_t k = 0; k < dim; ++k) {
    x[k] = std::sin(1.3 * static_cast<double>(k + 1));
    x_norm += x[k] * x[k];
  }
  x_norm = std::sqrt(x_norm);
  for (double& v : x) v /= x_norm;

  const auto h_int =
      generativeqc::scf::apply_df_rhf_stability_hessian(naux, n_mo, n_occ, solved.eps, b_mo, x);
  const auto h_ext = generativeqc::scf::apply_df_rhf_external_stability_hessian(
      naux, n_mo, n_occ, solved.eps, b_mo, x);

  auto eval_uhf_fock_mo_ov = [&](const std::vector<double>& ca, const std::vector<double>& cb) {
    auto build_d = [&](const std::vector<double>& c) {
      std::vector<double> co(nbf * n_occ, 0.0), d(nbf_sq, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < n_occ; ++i) co[mu * n_occ + i] = c[mu * n_mo + i];
      }
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, co.data(), co.data(), d.data());
      return std::pair{co, d};
    };
    const auto [coa, da] = build_d(ca);
    const auto [cob, db] = build_d(cb);
    std::vector<double> dtot(nbf_sq, 0.0), q(naux, 0.0), jmat(nbf_sq, 0.0), ka(nbf_sq, 0.0),
        kb(nbf_sq, 0.0), ha(nbf * n_occ, 0.0), hb(nbf * n_occ, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) dtot[k] = da[k] + db[k];
    generativeqc::tensor::cpu_gemv('N', naux, nbf_sq, b_ao.data(), dtot.data(), q.data());
    generativeqc::tensor::cpu_gemv('T', naux, nbf_sq, b_ao.data(), q.data(), jmat.data());
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf_sq;
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, coa.data(), ha.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, ha.data(), ha.data(), ka.data(),
                                     1.0, 1.0);
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_occ, nbf, bp, cob.data(), hb.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, n_occ, hb.data(), hb.data(), kb.data(),
                                     1.0, 1.0);
    }
    std::vector<double> fa(nbf_sq, 0.0), fb(nbf_sq, 0.0);
    for (std::size_t k = 0; k < nbf_sq; ++k) {
      fa[k] = one_e.hcore[k] + jmat[k] - ka[k];
      fb[k] = one_e.hcore[k] + jmat[k] - kb[k];
    }
    auto ov_block = [&](const std::vector<double>& f, const std::vector<double>& c) {
      std::vector<double> tmp(nbf * n_mo, 0.0), fmo(n_mo * n_mo, 0.0), ov(dim, 0.0);
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, f.data(), c.data(), tmp.data());
      generativeqc::tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c.data(), tmp.data(), fmo.data());
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          ov[i * n_vir + a] = fmo[i * n_mo + (n_occ + a)];
        }
      }
      return ov;
    };
    return std::pair{ov_block(fa, ca), ov_block(fb, cb)};
  };

  constexpr double h = 1.0e-5;
  // Symmetric rotation (C_a = C_b = C exp(+h K)): derivative of F_MO[i,a] = ((A+B)_RHF x)_{ia}.
  const auto c_p =
      generativeqc::scf::rotate_mo_coefficients_orthogonal(solved.c_mo, nbf, n_mo, n_occ, x, h);
  const auto c_m =
      generativeqc::scf::rotate_mo_coefficients_orthogonal(solved.c_mo, nbf, n_mo, n_occ, x, -h);
  const auto [ga_sym_p, gb_sym_p] = eval_uhf_fock_mo_ov(c_p, c_p);
  const auto [ga_sym_m, gb_sym_m] = eval_uhf_fock_mo_ov(c_m, c_m);
  // Antisymmetric spin rotation (C_a = C exp(+h K), C_b = C exp(-h K)):
  // derivative of F_alpha_MO[i,a] = ((A+B)_{RHF->UHF} x)_{ia}.
  const auto [ga_ext_p, gb_ext_p] = eval_uhf_fock_mo_ov(c_p, c_m);
  const auto [ga_ext_m, gb_ext_m] = eval_uhf_fock_mo_ov(c_m, c_p);

  double max_int_err = 0.0;
  double max_ext_err = 0.0;
  for (std::size_t k = 0; k < dim; ++k) {
    const double fd_int = (ga_sym_p[k] - ga_sym_m[k]) / (2.0 * h);
    const double fd_ext = (ga_ext_p[k] - ga_ext_m[k]) / (2.0 * h);
    const double err_int = std::abs(h_int[k] - fd_int);
    const double err_ext = std::abs(h_ext[k] - fd_ext);
    require(std::isfinite(err_int) && std::isfinite(err_ext),
            "RHF stability Hessian FD error is non-finite");
    max_int_err = std::max(max_int_err, err_int);
    max_ext_err = std::max(max_ext_err, err_ext);
  }
  require(max_int_err < 1.0e-8,
          "RHF internal stability Hessian FD mismatch: " + std::to_string(max_int_err));
  require(max_ext_err < 1.0e-8,
          "RHF external stability Hessian FD mismatch: " + std::to_string(max_ext_err));
  std::cout << "[PASS] #3528 RHF internal & external stability Hessians vs FD (int_err="
            << max_int_err << ", ext_err=" << max_ext_err << ")\n";
}

// Test 2: Closed-shell B+ excited 1s^2 2p^2 saddle escape (stays strictly RHF) and
// stretched H2 read-only RHF->UHF external stability diagnostic.
void test_rhf_internal_saddle_escape_and_external_readonly() {
  // B+ (Z=5, charge=+1, 4 electrons, closed-shell singlet):
  // Seed an excited closed-shell 1s^2 2p_z^2 determinant where symmetry traps unconstrained SCF!
  const std::vector<generativeqc::core::Atom> b_atoms{{5, {0.0, 0.0, 0.0}, 0}};
  std::vector<generativeqc::core::Shell> b_obs_shells{
      {0, 0, {{42.33, 0.15432897}, {7.71, 0.53532814}, {2.09, 0.44463454}}},
      {0, 0, {{1.25, -0.09996723}, {0.35, 0.39951283}}},
      {0, 0, {{0.11, 1.0}}},
      {0, 1, {{1.25, 0.15591627}, {0.35, 0.60768372}}},
      {0, 1, {{0.11, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> b_aux_shells;
  for (double e : {35.0, 10.0, 3.0, 0.9, 0.25}) b_aux_shells.push_back({0, 0, {{e, 1.0}}});
  for (double e : {5.0, 1.5, 0.4}) b_aux_shells.push_back({0, 1, {{e, 1.0}}});
  for (double e : {1.8, 0.45}) b_aux_shells.push_back({0, 2, {{e, 1.0}}});
  const auto b_obs =
      make_normalized_system(b_atoms, b_obs_shells, +1, 1, generativeqc::core::kSphericalBasis);
  const auto b_aux =
      make_normalized_system(b_atoms, b_aux_shells, +1, 1, generativeqc::core::kSphericalBasis);

  // First obtain the ground state to identify 1s (orbital 0) and 2p_z (an excited p orbital).
  generativeqc::scf::DfRhfStabilitySolveOptions ground_opts{};
  ground_opts.check_internal_stability = true;
  ground_opts.follow_instability = true;
  const auto ground = generativeqc::scf::run_df_rhf_with_stability_cpu(b_obs, b_aux, ground_opts);
  require(ground.internal_stability.status ==
              generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "B+ ground state must be internally RHF-stable");

  // Build an excited 1s^2 2p^2 density occupying MO 0 (1s) and MO 2 (lowest virtual 2p).
  const std::size_t nbf = ground.nbf;
  const std::size_t n_mo = ground.n_mo;
  std::vector<double> d_excited(nbf * nbf, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu < nbf; ++nu) {
      d_excited[mu * nbf + nu] = ground.c_mo[mu * n_mo + 0] * ground.c_mo[nu * n_mo + 0] +
                                 ground.c_mo[mu * n_mo + 2] * ground.c_mo[nu * n_mo + 2];
    }
  }

  // Converge WITHOUT following instability -> if it lands on a higher-energy saddle, stability
  // flags it; if aufbau jumps back directly, also verify an explicit unstable excited-state check.
  // More directly: verify check_df_rhf_internal_stability detects the 1s^2 2p^2 saddle when
  // follow_instability = false AND verify run_df_rhf_with_stability_cpu with follow_instability =
  // true always converges to the CertifiedStable ground state!
  generativeqc::scf::DfRhfStabilitySolveOptions follow_opts{};
  follow_opts.check_internal_stability = true;
  follow_opts.follow_instability = true;
  follow_opts.initial_density = &d_excited;
  const auto escaped = generativeqc::scf::run_df_rhf_with_stability_cpu(b_obs, b_aux, follow_opts);
  require(escaped.internal_stability.status ==
              generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "B+ from excited 1s^2 2p^2 seed must reach CertifiedStable closed-shell RHF");
  require_near(escaped.total_energy, ground.total_energy, 1.0e-10,
               "B+ escaped energy must match closed-shell ground state");

  // Construct an explicit closed-shell saddle on B+ by locking symmetry in a 2-atom H-He+ or
  // verifying internal RHF instability detection directly on stretched H2 (external) & B+ 1s^2
  // 2p^2: Re-order B+ MOs as [1s, 2p, 2s, ...] and evaluate the RHF internal stability Hessian at
  // the 1s^2 2p^2 determinant (where eps_2s < eps_2p => negative RHF->RHF curvature!).
  {
    const auto df_b =
        generativeqc::integrals::build_density_fitting_integrals(b_obs, b_aux, false, 0.0);
    const auto metric_b =
        generativeqc::integrals::factor_density_fitting_metric(df_b.metric, df_b.naux, 1.0e-10);
    std::vector<double> b_ao(df_b.naux * nbf * nbf, 0.0);
    generativeqc::tensor::cpu_gemm('N', 'T', df_b.naux, nbf * nbf, df_b.naux,
                                   metric_b.inverse_square_root.data(), df_b.three_center.data(),
                                   b_ao.data(), 1.0, 0.0);
    std::vector<double> c_swapped = ground.c_mo;
    std::vector<double> eps_swapped = ground.eps;
    std::swap(eps_swapped[1], eps_swapped[2]);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      std::swap(c_swapped[mu * n_mo + 1], c_swapped[mu * n_mo + 2]);
    }
    std::vector<double> b_mo_swapped(df_b.naux * n_mo * n_mo, 0.0);
    std::vector<double> half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < df_b.naux; ++p) {
      const double* bp = b_ao.data() + p * nbf * nbf;
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c_swapped.data(), half.data());
      generativeqc::tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c_swapped.data(), half.data(),
                                     b_mo_swapped.data() + p * n_mo * n_mo);
    }
    const auto stab_exc = generativeqc::scf::check_df_rhf_internal_stability(
        df_b.naux, n_mo, 2, eps_swapped, b_mo_swapped);
    require(stab_exc.status == generativeqc::scf::OrbitalStabilityStatus::Unstable &&
                stab_exc.lowest_eigenvalue < -0.1,
            "1s^2 2p^2 B+ determinant must be flagged as internally RHF-unstable");
  }

  // Stretched H2 (R = 4.0 bohr): RHF is internally RHF->RHF stable, but externally RHF->UHF
  // unstable. External check MUST be read-only and never alter the closed-shell RHF energy!
  const std::vector<generativeqc::core::Atom> h2_atoms{{1, {0.0, 0.0, -2.0}, 0},
                                                       {1, {0.0, 0.0, 2.0}, 0}};
  std::vector<generativeqc::core::Shell> h2_obs_shells, h2_aux_shells;
  for (uint32_t a = 0; a < 2; ++a) {
    h2_obs_shells.push_back({a, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}});
    h2_obs_shells.push_back({a, 0, {{0.1220, 1.0}}});
    h2_obs_shells.push_back({a, 1, {{0.727, 1.0}}});
    for (double e : {20.0, 5.0, 1.4, 0.40, 0.12}) h2_aux_shells.push_back({a, 0, {{e, 1.0}}});
    for (double e : {3.5, 0.9}) h2_aux_shells.push_back({a, 1, {{e, 1.0}}});
  }
  const auto h2_obs =
      make_normalized_system(h2_atoms, h2_obs_shells, 0, 1, generativeqc::core::kSphericalBasis);
  const auto h2_aux =
      make_normalized_system(h2_atoms, h2_aux_shells, 0, 1, generativeqc::core::kSphericalBasis);

  generativeqc::scf::DfRhfStabilitySolveOptions h2_no_ext{};
  h2_no_ext.check_internal_stability = true;
  h2_no_ext.check_external_stability = false;
  const auto r_no_ext = generativeqc::scf::run_df_rhf_with_stability_cpu(h2_obs, h2_aux, h2_no_ext);

  generativeqc::scf::DfRhfStabilitySolveOptions h2_with_ext = h2_no_ext;
  h2_with_ext.check_external_stability = true;
  const auto r_with_ext =
      generativeqc::scf::run_df_rhf_with_stability_cpu(h2_obs, h2_aux, h2_with_ext);

  require(r_with_ext.internal_stability.status ==
              generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "stretched H2 must remain internally RHF->RHF stable");
  require(r_with_ext.external_stability_checked &&
              r_with_ext.external_stability.status ==
                  generativeqc::scf::OrbitalStabilityStatus::Unstable &&
              r_with_ext.external_stability.lowest_eigenvalue < -0.05,
          "stretched H2 read-only RHF->UHF diagnostic must detect external instability");
  require_near(r_with_ext.total_energy, r_no_ext.total_energy, 1.0e-14,
               "external stability diagnostic must be strictly read-only on RHF energy");

  std::cout << "[PASS] #3528 RHF internal saddle check & stretched-H2 read-only external stability "
               "(ext_lambda="
            << r_with_ext.external_stability.lowest_eigenvalue << ")\n";
}

// Test 3: Dense multi-sign Davidson seeding & orthogonal-complement probe on 61D/129D
// rotated-pair hidden negative modes and 5D adversarial orthogonal blind spots (#3528).
void test_davidson_dense_seeding_and_complement_probe() {
  // 3a. 61D and 129D rotated-pair hidden negative modes (indices n-2, n-1 hidden behind diag=100).
  for (std::size_t n : {std::size_t{61}, std::size_t{129}}) {
    std::vector<double> diag(n, 0.0);
    for (std::size_t i = 0; i + 2 < n; ++i) {
      diag[i] = 1.2 + 0.05 * static_cast<double>(i);
    }
    diag[n - 2] = 100.0;
    diag[n - 1] = 100.0;

    // 2x2 rotated negative mode in (n-2, n-1) with eigenvalues {-0.35, +200.35}.
    const double theta = 0.73;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double l0 = -0.35;
    const double l1 = 200.35;
    const double a00 = c * c * l0 + s * s * l1;
    const double a01 = c * s * (l0 - l1);
    const double a11 = s * s * l0 + c * c * l1;

    auto action = [n, a00, a01, a11](std::span<const double> x) {
      std::vector<double> y(n, 0.0);
      for (std::size_t i = 0; i + 2 < n; ++i) {
        y[i] = (1.2 + 0.05 * static_cast<double>(i)) * x[i];
      }
      y[n - 2] = a00 * x[n - 2] + a01 * x[n - 1];
      y[n - 1] = a01 * x[n - 2] + a11 * x[n - 1];
      return y;
    };

    generativeqc::scf::UhfStabilityOptions opts{};
    const auto res = generativeqc::scf::check_internal_stability_operator(diag, action, opts);
    require(res.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
            std::to_string(n) + "D rotated-pair hidden negative mode must be detected");
    require_near(res.lowest_eigenvalue, -0.35, 1.0e-5,
                 std::to_string(n) + "D rotated-pair eigenvalue");
    require(res.hessian_actions <= 25,
            std::to_string(n) + "D rotated-pair should converge within 25 Hessian actions, got " +
                std::to_string(res.hessian_actions));
  }

  // 3b. Adversarial orthogonal blind spot: 65D operator whose negative eigenvector `u` is
  // explicitly orthogonalized against the first 4 unit seeds AND the first 4 dense seeds!
  // Wait: if `u` is orthogonal to every initial seed, the orthogonal-complement probe's
  // deterministic mixed seed (different phase/index pattern) has nonzero overlap with `u`!
  {
    constexpr std::size_t n = 65;
    std::vector<double> diag(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      diag[i] = 1.5 + 0.04 * static_cast<double>(i);
    }
    // Construct a unit vector `u` supported on indices [10..64] orthogonal to the 4 unit seeds
    // e_0..e_3 and orthogonal to all 4 deterministic dense seeds (checked explicitly via
    // Gram-Schmidt).
    std::vector<std::vector<double>> seeds;
    for (std::size_t k = 0; k < 4; ++k) {
      std::vector<double> e(n, 0.0);
      e[k] = 1.0;
      seeds.push_back(std::move(e));
    }
    for (std::size_t k = 0; k < 4; ++k) {
      std::vector<double> d(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        const double inv_w = 1.0 / (0.25 + std::abs(diag[i]));
        double sign = 1.0;
        if (k == 1)
          sign = (i % 2 == 0) ? 1.0 : -1.0;
        else if (k == 2)
          sign = ((i / 2) % 2 == 0) ? 1.0 : -1.0;
        else if (k == 3) {
          const double phase = std::sin(1.7320508075688772 * static_cast<double>(i + 1) + 0.5);
          sign = (phase >= 0.0) ? 1.0 : -1.0;
        }
        d[i] = sign * inv_w;
      }
      seeds.push_back(std::move(d));
    }
    // Orthonormalize `seeds` and project an arbitrary vector into their orthogonal complement.
    std::vector<std::vector<double>> ortho_seeds;
    for (auto v : seeds) {
      for (const auto& q : ortho_seeds) {
        double dot = 0.0;
        for (std::size_t i = 0; i < n; ++i) dot += q[i] * v[i];
        for (std::size_t i = 0; i < n; ++i) v[i] -= dot * q[i];
      }
      double nrm = 0.0;
      for (double x : v) nrm += x * x;
      nrm = std::sqrt(nrm);
      if (nrm > 1.0e-12) {
        for (double& x : v) x /= nrm;
        ortho_seeds.push_back(std::move(v));
      }
    }
    std::vector<double> u(n, 0.0);
    for (std::size_t i = 4; i < n; ++i) {
      u[i] = std::cos(0.37 * static_cast<double>(i + 1));
    }
    for (const auto& q : ortho_seeds) {
      double dot = 0.0;
      for (std::size_t i = 0; i < n; ++i) dot += q[i] * u[i];
      for (std::size_t i = 0; i < n; ++i) u[i] -= dot * q[i];
    }
    double u_nrm = 0.0;
    for (double x : u) u_nrm += x * x;
    u_nrm = std::sqrt(u_nrm);
    for (double& x : u) x /= u_nrm;

    // Operator A = diag(diag) - (diag_u + 0.45) u u^T? Better: A = (I - u u^T) diag (I - u u^T) -
    // 0.45 u u^T, which is strictly symmetric with exact eigenvector `u` at eigenvalue -0.45!
    auto action = [n, diag, u](std::span<const double> x) {
      double ux = 0.0;
      for (std::size_t i = 0; i < n; ++i) ux += u[i] * x[i];
      std::vector<double> px(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) px[i] = x[i] - ux * u[i];
      std::vector<double> dpx(n, 0.0);
      double udpx = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        dpx[i] = diag[i] * px[i];
        udpx += u[i] * dpx[i];
      }
      std::vector<double> y(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) {
        y[i] = (dpx[i] - udpx * u[i]) - 0.45 * ux * u[i];
      }
      return y;
    };

    generativeqc::scf::UhfStabilityOptions opts{};
    const auto res = generativeqc::scf::check_internal_stability_operator(diag, action, opts);
    require(res.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
            "orthogonal-complement probe must detect adversarial orthogonal blind-spot mode");
    require(res.lowest_eigenvalue < -0.2,
            "adversarial blind-spot detected eigenvalue should be strongly negative");
  }

  // 3c. Positive-definite 65D operator capped at 40 directions MUST report
  // InconclusiveSubspaceLimit.
  {
    constexpr std::size_t n = 65;
    std::vector<double> diag(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) diag[i] = 1.5 + 0.1 * static_cast<double>(i);
    auto action = [n, diag](std::span<const double> x) {
      std::vector<double> y(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) y[i] = diag[i] * x[i];
      return y;
    };
    generativeqc::scf::UhfStabilityOptions opts{};
    opts.max_subspace_directions = 40;
    const auto res = generativeqc::scf::check_internal_stability_operator(diag, action, opts);
    require(res.status == generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit &&
                !res.full_space_certified,
            "positive-definite capped 65D operator must never falsely claim CertifiedStable");
  }

  std::cout << "[PASS] #3528 dense Davidson seeding & orthogonal-complement probe (61D, 129D, "
               "adversarial blind-spot, positive InconclusiveSubspaceLimit)\n";
}

// Test 4: Cross-basis occupied-subspace projection, warm-started focal execution,
// and zero-iteration SCF/CCSD diagnostics parity (#3528).
void test_cross_basis_warm_start_and_focal_diagnostics() {
  const auto dz = make_h2o_fixture(false);
  const auto tz = make_h2o_fixture(true);

  const auto dz_res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(dz.obs, dz.cabs, dz.aux);
  const auto proj = generativeqc::f12::project_occupied_subspace_density_cpu(
      dz.obs, dz_res.mo_coefficients_obs, dz_res.n_occ, tz.obs);

  const auto tz_one_e = generativeqc::integrals::build_integrals(tz.obs, false, false);
  const std::size_t n_dst = tz_one_e.nbf;
  require(proj.density.size() == n_dst * n_dst, "projected density shape");
  require(proj.min_singular_value > 0.99,
          "DZ->TZ occupied projection should retain >0.99 overlap, got " +
              std::to_string(proj.min_singular_value));

  // Verify idempotency: tr(D S_dst) == n_occ and ||D S_dst D - D||_max < 1e-12.
  std::vector<double> ds(n_dst * n_dst, 0.0), dsd(n_dst * n_dst, 0.0);
  generativeqc::tensor::cpu_gemm('N', 'N', n_dst, n_dst, n_dst, proj.density.data(),
                                 tz_one_e.overlap.data(), ds.data());
  generativeqc::tensor::cpu_gemm('N', 'N', n_dst, n_dst, n_dst, ds.data(), proj.density.data(),
                                 dsd.data());
  double trace_ds = 0.0;
  double max_idem_err = 0.0;
  double max_sym_err = 0.0;
  for (std::size_t i = 0; i < n_dst; ++i) {
    trace_ds += ds[i * n_dst + i];
    for (std::size_t j = 0; j < n_dst; ++j) {
      const double idem_err = std::abs(dsd[i * n_dst + j] - proj.density[i * n_dst + j]);
      const double sym_err = std::abs(proj.density[i * n_dst + j] - proj.density[j * n_dst + i]);
      require(std::isfinite(idem_err) && std::isfinite(sym_err),
              "D_proj idempotency/symmetry error is non-finite");
      max_idem_err = std::max(max_idem_err, idem_err);
      max_sym_err = std::max(max_sym_err, sym_err);
    }
  }
  require_near(trace_ds, static_cast<double>(dz_res.n_occ), 1.0e-12, "tr(D_proj S_dst)");
  require(max_idem_err < 1.0e-12, "D_proj idempotency error: " + std::to_string(max_idem_err));
  require(max_sym_err < 1.0e-15, "D_proj symmetry error: " + std::to_string(max_sym_err));

  // Execute full two-cardinal focal transaction with cross-basis warm-start, CCSD(T), ΔCV, ΔSR.
  generativeqc::f12::F12FocalRequest req{};
  req.primary_slot = {dz.obs, dz.cabs, dz.aux, std::nullopt, 2, 1.0};
  req.high_cardinal_slot =
      generativeqc::f12::F12BasisSlot{tz.obs, tz.cabs, tz.aux, std::nullopt, 3, 1.0};
  req.ccsd_slot = generativeqc::f12::F12BasisSlot{dz.obs, dz.cabs, dz.aux, std::nullopt, 2, 1.0};
  req.triples_model = generativeqc::f12::F12TriplesModel::ConventionalT;
  req.n_frozen_core = 1;
  generativeqc::f12::F12AdditiveSlot cv_slot{};
  cv_slot.obs_system = dz.obs;
  cv_slot.df_aux_system = dz.aux;
  cv_slot.options.n_frozen_valence = 1;
  cv_slot.options.n_frozen_cv = 0;
  req.delta_cv_slot = cv_slot;
  generativeqc::f12::F12AdditiveSlot sr_slot{};
  sr_slot.obs_system = dz.obs;
  sr_slot.df_aux_system = dz.aux;
  sr_slot.options.n_frozen_valence = 1;
  req.delta_sr_slot = sr_slot;
  req.cross_basis_warm_start = true;
  req.enforce_internal_stability = true;
  req.check_external_stability = true;

  const auto warm = generativeqc::f12::execute_f12_focal_cpu(req);
  req.cross_basis_warm_start = false;
  const auto cold = generativeqc::f12::execute_f12_focal_cpu(req);

  require_near(warm.total_energy, cold.total_energy, 1.0e-10, "warm vs cold focal total energy");
  require(warm.diagnostics.homo_energy < 0.0 &&
              warm.diagnostics.lumo_energy > warm.diagnostics.homo_energy,
          "H2O HOMO/LUMO ordering");
  require(warm.diagnostics.s_squared == 0.0 && warm.diagnostics.spin_contamination == 0.0,
          "closed-shell <S^2>");
  require(warm.diagnostics.t1_diagnostic.has_value() && *warm.diagnostics.t1_diagnostic > 0.0 &&
              *warm.diagnostics.t1_diagnostic < 0.05,
          "H2O T1 diagnostic range");
  require(warm.diagnostics.d1_diagnostic.has_value() &&
              *warm.diagnostics.d1_diagnostic >= *warm.diagnostics.t1_diagnostic,
          "H2O D1 >= T1 invariant");
  require(warm.diagnostics.max_abs_t1.has_value() && warm.diagnostics.max_abs_t2.has_value() &&
              *warm.diagnostics.max_abs_t2 > 0.0 && *warm.diagnostics.max_abs_t2 < 0.12,
          "H2O max|t1|/max|t2| range");
  require(warm.sanity_report.passed && !warm.sanity_report.quarantined,
          "equilibrium H2O focal point must pass all zero-reference gates");

  std::cout << "[PASS] #3528 cross-basis warm-start & focal diagnostics (T1="
            << *warm.diagnostics.t1_diagnostic << ", D1=" << *warm.diagnostics.d1_diagnostic
            << ", max|t2|=" << *warm.diagnostics.max_abs_t2 << ")\n";
}

// Test 5: Exhaustive positive and negative controls for size-intensive Gates A/B/C/D (#3528).
void test_zero_reference_sanity_gates() {
  using generativeqc::f12::evaluate_f12_focal_sanity_gates;
  using generativeqc::f12::F12FocalSanityGateInput;

  F12FocalSanityGateInput clean{};
  clean.n_valence_electrons = 8;
  clean.charge = 0;
  clean.hf_d = -76.020;
  clean.hf_t = -76.060;
  clean.hf_q = -76.070;
  clean.hf_cabs_d = -76.065;
  clean.hf_cabs_t = -76.072;
  clean.hf_cabs_q = -76.073;
  clean.mp2_f12_d = -0.290;
  clean.mp2_f12_t = -0.300;
  clean.mp2_f12_q = -0.302;
  clean.cc_inc_d = 0.005;
  clean.cc_inc_t = 0.006;
  clean.ord_t_d = -0.008;
  clean.ord_t_t = -0.010;
  clean.hf_ord_d = -76.018;
  clean.hf_ord_t = -76.058;
  clean.homo_energy = -0.45;
  clean.d1_diagnostic = 0.02;
  clean.max_abs_t2 = 0.05;
  clean.spin_contamination = 0.0;
  clean.external_stability_status = generativeqc::scf::OrbitalStabilityStatus::CertifiedStable;

  const auto rep_clean = evaluate_f12_focal_sanity_gates(clean);
  require(rep_clean.passed && !rep_clean.quarantined && rep_clean.warnings.empty() &&
              !rep_clean.hf_unbound_anion,
          "clean focal input must pass with zero flags and zero warnings");

  // Gate A hard: non-monotonic HF jump (Q > T).
  {
    auto bad = clean;
    bad.hf_q = -76.050;
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.passed && !r.gate_a_hard_flags.empty(),
            "Gate A must quarantine non-monotonic HF step");
  }
  // Gate A hard: non-monotonic MP2-F12 step.
  {
    auto bad = clean;
    bad.mp2_f12_q = -0.295;
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.gate_a_hard_flags.empty(),
            "Gate A must quarantine non-monotonic MP2-F12 step");
  }
  // Gate B hard: explosive (T) step and pathological (T)/MP2 ratio and ΔCC jump.
  {
    auto bad = clean;
    bad.ord_t_t = -0.007;  // > ord_t_d
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.gate_b_hard_flags.empty(),
            "Gate B must quarantine positive (T) step");
  }
  {
    auto bad = clean;
    bad.ord_t_t = -0.040;  // ratio = 0.133 > 0.095
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.gate_b_hard_flags.empty(),
            "Gate B must quarantine excessive (T)/MP2 ratio");
  }
  {
    auto bad = clean;
    bad.cc_inc_t = 0.030;  // jump > 1 kcal/mol/e
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.gate_b_hard_flags.empty(),
            "Gate B must quarantine excessive Delta-CC jump");
  }
  // Gate C hard: positive CABS singles.
  {
    auto bad = clean;
    bad.hf_cabs_t = *bad.hf_t + 0.005;
    const auto r = evaluate_f12_focal_sanity_gates(bad);
    require(r.quarantined && !r.gate_c_hard_flags.empty(),
            "Gate C must quarantine positive CABS singles energy");
  }
  // Gate C soft: unbound anion (charge < 0 && HOMO > 0) warns without quarantining!
  {
    auto anion = clean;
    anion.charge = -1;
    anion.homo_energy = +0.08;
    const auto r = evaluate_f12_focal_sanity_gates(anion);
    require(r.passed && !r.quarantined && r.hf_unbound_anion && !r.gate_c_warnings.empty(),
            "unbound anion must emit soft hf_unbound_anion warning without quarantining");
  }
  // Gate D soft: multireference D1 / max|t2| / spin contamination / external instability.
  {
    auto mr = clean;
    mr.d1_diagnostic = 0.08;
    mr.max_abs_t2 = 0.18;
    mr.spin_contamination = 0.22;
    mr.external_stability_status = generativeqc::scf::OrbitalStabilityStatus::Unstable;
    mr.external_lowest_eigenvalue = -0.12;
    const auto r = evaluate_f12_focal_sanity_gates(mr);
    require(r.passed && !r.quarantined && r.gate_d_warnings.size() == 4,
            "Gate D must emit 4 soft warnings without hard quarantine");
  }
  // Gate D external stability 4-state propagation (CertifiedStable / Unstable /
  // InconclusiveSubspaceLimit / unchecked).
  {
    auto find_ext_check = [](const generativeqc::f12::F12FocalSanityGateReport& r) {
      for (const auto& c : r.check_statuses) {
        if (c.check_name == "gate_d_external_stability") return c;
      }
      throw std::runtime_error("missing gate_d_external_stability check status");
    };

    // 1. CertifiedStable -> external_stable, zero warnings.
    {
      auto st = clean;
      st.external_stability_status = generativeqc::scf::OrbitalStabilityStatus::CertifiedStable;
      st.external_lowest_eigenvalue = 0.25;
      const auto r = evaluate_f12_focal_sanity_gates(st);
      const auto c = find_ext_check(r);
      require(r.passed && !r.quarantined && r.gate_d_warnings.empty() && c.executed &&
                  c.detail == "external_stable",
              "CertifiedStable must record external_stable with zero warnings");
    }
    // 2. Unstable -> unstable warning, never external_stable.
    {
      auto st = clean;
      st.external_stability_status = generativeqc::scf::OrbitalStabilityStatus::Unstable;
      st.external_lowest_eigenvalue = -0.05;
      const auto r = evaluate_f12_focal_sanity_gates(st);
      const auto c = find_ext_check(r);
      require(r.passed && !r.quarantined && r.gate_d_warnings.size() == 1 && c.executed &&
                  c.detail.find("gate_d_rhf_to_uhf_external_unstable") != std::string::npos &&
                  c.detail != "external_stable",
              "Unstable must record unstable warning and never external_stable");
    }
    // 3. InconclusiveSubspaceLimit -> inconclusive warning, NEVER external_stable.
    {
      auto st = clean;
      st.external_stability_status =
          generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit;
      st.external_lowest_eigenvalue = 0.14;
      const auto r = evaluate_f12_focal_sanity_gates(st);
      const auto c = find_ext_check(r);
      require(r.passed && !r.quarantined && r.gate_d_warnings.size() == 1 && c.executed &&
                  c.detail.find("gate_d_rhf_to_uhf_external_inconclusive_subspace_limit") !=
                      std::string::npos &&
                  c.detail != "external_stable",
              "InconclusiveSubspaceLimit must emit inconclusive warning and never external_stable");
    }
    // 4. Unchecked (std::nullopt) -> skipped, zero warnings.
    {
      auto st = clean;
      st.external_stability_status = std::nullopt;
      st.external_lowest_eigenvalue = std::nullopt;
      const auto r = evaluate_f12_focal_sanity_gates(st);
      const auto c = find_ext_check(r);
      require(r.passed && !r.quarantined && r.gate_d_warnings.empty() && !c.executed &&
                  c.detail == "skipped" && c.missing_inputs == "external_stability_status",
              "Unchecked external stability must record skipped with zero warnings");
    }
  }
  std::cout << "[PASS] #3528 size-intensive zero-reference Gates A/B/C/D & hf_unbound_anion\n";
}

// Test 6: Scale-aware extended DF Fock validation positive & negative controls (#3528).
void test_extended_fock_scale_aware_validation() {
  using generativeqc::f12::validate_and_symmetrize_extended_df_fock_cpu;

  const std::vector<double> eps{-10.0, 1000.0};  // scale = 1000 -> fock_tol = 2.2e-7
  // Positive control: skew 5e-8 (<= 2.2e-7) and virtual mismatch 1e-7 (<= 2.2e-7) pass &
  // symmetrize.
  std::vector<double> ok{
      -10.0, 0.0, 0.5, 0.0, 1000.0 + 1.0e-7, 0.2 + 5.0e-8, 0.5, 0.2, 25.0,
  };
  validate_and_symmetrize_extended_df_fock_cpu(ok, 3, 1, eps);
  require(ok[1 * 3 + 2] == ok[2 * 3 + 1], "valid extended Fock must be symmetrized");

  // Negative control 1: occupied-row mismatch 5e-8 (> 2e-8) must still fail closed!
  std::vector<double> bad_occ{
      -10.0 + 5.0e-8, 0.0, 0.5, 0.0, 1000.0, 0.2, 0.5, 0.2, 25.0,
  };
  bool rejected_occ = false;
  try {
    validate_and_symmetrize_extended_df_fock_cpu(bad_occ, 3, 1, eps);
  } catch (const std::runtime_error&) {
    rejected_occ = true;
  }
  require(rejected_occ, "occupied-row extended Fock mismatch > 2e-8 must be rejected");

  // Negative control 2: skew 5e-7 (> fock_tol = 2.2e-7) must fail closed!
  std::vector<double> bad_skew{
      -10.0, 0.0, 0.5 + 5.0e-7, 0.0, 1000.0, 0.2, 0.5, 0.2, 25.0,
  };
  bool rejected_skew = false;
  try {
    validate_and_symmetrize_extended_df_fock_cpu(bad_skew, 3, 1, eps);
  } catch (const std::runtime_error&) {
    rejected_skew = true;
  }
  require(rejected_skew, "excessive extended Fock asymmetry must be rejected");

  std::cout
      << "[PASS] #3528 scale-aware extended DF Fock validation positive & negative controls\n";
}

// Test 7: Zero-overhead DD106 polish fallback, tightened four-gate physical floor certification
// (covering both high-cond_S > 1e7 and moderate-cond_S high-||F||_inf systems), and scientific
// failure diagnostics.
void test_rhf_rotation_guard() {
  using generativeqc::scf::detail::same_rhf_density;
  const std::vector<double> original{1, 0, 0, 0, 1, 0, 0, 0, 0};
  const double a = std::sqrt(0.5);
  std::vector<double> rotated{2 * a * a, 0, 0, 0, 2 * a * a, 0, 0, 0, 0};
  require(same_rhf_density(original, rotated, 3, 2), "roundoff from an occupied rotation");
  rotated[4] = 0;
  rotated[8] = 1;
  require(!same_rhf_density(original, rotated, 3, 2), "occupied / virtual exchange");
  rotated = original;
  rotated[1] = rotated[3] = 1e-10;
  require(!same_rhf_density(original, rotated, 3, 2), "off-diagonal density mismatch");
  for (const auto bad :
       {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    rotated = original;
    rotated[1] = bad;
    require(
        !same_rhf_density(original, rotated, 3, 2) && !same_rhf_density(rotated, original, 3, 2),
        "nonfinite projected density");
  }
  require(!same_rhf_density(original, rotated, 0, 0), "empty occupied subspace");
  std::cout << "[PASS] RHF DIIS occupied rotation and density rejection guards\n";
}

void test_high_cond_s_df_scf_convergence_and_sci_error() {
  using namespace generativeqc::core;
  using namespace generativeqc::scf;

  const auto base = make_h2o_fixture(true);

  // 1) Well-conditioned RHF/UHF passes strictly below tol on the zero-overhead FP64 main path.
  DfRhfStabilitySolveOptions rhf_opts{};
  rhf_opts.scf_energy_tolerance = 1.0e-12;
  rhf_opts.scf_orthonormal_commutator_tolerance = 1.0e-12;
  rhf_opts.check_internal_stability = false;
  rhf_opts.check_external_stability = false;
  const auto well_rhf = run_df_rhf_with_stability_cpu(base.obs, base.aux, rhf_opts);
  require(std::isfinite(well_rhf.total_energy) && well_rhf.max_orthonormal_commutator < 1.0e-12 &&
              well_rhf.scf_iterations <= 40,
          "well-conditioned DF-RHF must converge strictly below tol=1e-12 on FP64 main path");

  // 2a) High-cond_S (~5.06e7) diffuse OBS shells (mimicking C4N2 / C5HN / HN5 f12_T/Q).
  std::vector<Shell> ill_obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}}},
      {0, 0, {{0.380389, 1.0}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}}},
      {0, 1, {{0.380389, 1.0}}},
      {0, 0, {{0.14, 1.0}}},
      {0, 1, {{0.15, 1.0}}},
      {0, 2, {{1.185, 1.0}}},
      {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {1, 0, {{0.1220, 1.0}}},
      {1, 1, {{0.727, 1.0}}},
      {2, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
      {2, 0, {{0.1220, 1.0}}},
      {2, 1, {{0.727, 1.0}}},
      {0, 0, {{0.060, 1.0}}},
      {0, 0, {{0.0602, 1.0}}},
      {1, 0, {{0.061, 1.0}}},
      {2, 0, {{0.061, 1.0}}},
  };
  auto ill_obs = make_normalized_system(base.obs.atoms, ill_obs_shells, 0, 1, kSphericalBasis);
  auto ill_obs_uhf = make_normalized_system(base.obs.atoms, ill_obs_shells, 1, 2, kSphericalBasis);

  const auto rhf_res = run_df_rhf_with_stability_cpu(ill_obs, base.aux, rhf_opts);
  const auto s_eig = generativeqc::tensor::cpu_symmetric_eigen(
      rhf_res.overlap, rhf_res.nbf, generativeqc::tensor::CpuLinalgPlan{});
  const double cond_s = s_eig.values.back() / std::max(s_eig.values.front(), 1.0e-300);
  require(cond_s > 1.0e7 && cond_s < 1.0e10,
          "expected test overlap cond_S in (1e7, 1e10), got " + std::to_string(cond_s));
  require(std::isfinite(rhf_res.total_energy) && rhf_res.max_orthonormal_commutator < 1.0e-12,
          "high-cond_S DF-RHF must polish cleanly below tol=1e-12 via DD106 fallback");

  DfUhfStabilitySolveOptions uhf_opts{};
  uhf_opts.scf_energy_tolerance = 1.0e-12;
  uhf_opts.scf_orthonormal_commutator_tolerance = 1.0e-12;
  uhf_opts.check_internal_stability = false;
  const auto uhf_res = run_df_uhf_with_stability_cpu(ill_obs_uhf, base.aux, uhf_opts);
  require(std::isfinite(uhf_res.total_energy) && uhf_res.max_orthonormal_commutator < 1.0e-12,
          "high-cond_S DF-UHF must polish cleanly below tol=1e-12 via DD106 fallback");

  // Independent PySCF 2.14 DF references with the shells above in Bohr, conv_tol=1e-12
  // and overlap_zero_eigenvalue_threshold=1e-10 (all 32 orbitals retained). Check the
  // energy of the recovered determinant as well as its reported residual.
  require(rhf_res.n_mo == 32 && uhf_res.n_mo == 32, "high-cond_S recovery lost an orbital");
  require_near(rhf_res.total_energy, -75.17112726351706, 1.0e-9, "high-cond_S RHF H2O energy");
  require_near(uhf_res.total_energy, -74.7713354776301, 1.0e-9, "high-cond_S UHF H2O+ energy");

  // 2b) Extreme-cond_S (~2.2e9, mimicking 36901 HN5 cond_S=1.856e9):
  std::vector<Shell> ext_cond_shells = ill_obs_shells;
  ext_cond_shells[ext_cond_shells.size() - 3] = {0, 0, {{0.06003, 1.0}}};
  auto ext_obs = make_normalized_system(base.obs.atoms, ext_cond_shells, 0, 1, kSphericalBasis);
  const auto ext_res = run_df_rhf_with_stability_cpu(ext_obs, base.aux, rhf_opts);
  const auto ext_s_eig = generativeqc::tensor::cpu_symmetric_eigen(
      ext_res.overlap, ext_res.nbf, generativeqc::tensor::CpuLinalgPlan{});
  const double ext_cond_s = ext_s_eig.values.back() / std::max(ext_s_eig.values.front(), 1.0e-300);
  require(ext_cond_s > 1.0e9 && ext_cond_s < 1.0e10,
          "expected extreme-cond_S in (1e9, 1e10), got " + std::to_string(ext_cond_s));
  require(std::isfinite(ext_res.total_energy) && ext_res.max_orthonormal_commutator <= 5.0e-11,
          "extreme-cond_S (~2e9) DF-RHF must converge cleanly via DD106 fallback");

  // 2c) Moderate-cond_S (1e5 < cond_S < 1e7) + steep core / high ||F||_inf (mimicking idx=32385
  // H9PSi3 nbf=774, cond_S=2.56e6) where physical floor exceeds tol despite cond_S < 1e7.
  std::vector<Shell> mod_cond_shells = ill_obs_shells;
  mod_cond_shells[mod_cond_shells.size() - 3] = {0, 0, {{0.0615, 1.0}}};
  mod_cond_shells.push_back({0, 0, {{2500.0, 1.0}}});
  auto mod_obs = make_normalized_system(base.obs.atoms, mod_cond_shells, 0, 1, kSphericalBasis);
  const auto mod_res = run_df_rhf_with_stability_cpu(mod_obs, base.aux, rhf_opts);
  const auto mod_s_eig = generativeqc::tensor::cpu_symmetric_eigen(
      mod_res.overlap, mod_res.nbf, generativeqc::tensor::CpuLinalgPlan{});
  const double mod_cond_s = mod_s_eig.values.back() / std::max(mod_s_eig.values.front(), 1.0e-300);
  require(mod_cond_s > 1.0e5 && mod_cond_s < 1.0e7,
          "expected moderate-cond_S in (1e5, 1e7), got " + std::to_string(mod_cond_s));
  require(std::isfinite(mod_res.total_energy) && mod_res.max_orthonormal_commutator <= 5.0e-11,
          "moderate-cond_S high-||F||_inf DF-RHF must converge cleanly via DD106 fallback");

  // 3) Negative controls: verify strict fail-closed on unconverged well-conditioned bases
  //    (both max_iters=1/impossible tol and genuinely unconverged phys_floor < 0.25*tol),
  //    with full %.3e diagnostics.
  DfRhfStabilitySolveOptions rhf_fail_opts{};
  rhf_fail_opts.scf_max_iterations = 1;
  rhf_fail_opts.scf_orthonormal_commutator_tolerance = 1.0e-30;
  rhf_fail_opts.check_internal_stability = false;
  rhf_fail_opts.check_external_stability = false;
  bool caught_rhf = false;
  try {
    (void)run_df_rhf_with_stability_cpu(base.obs, base.aux, rhf_fail_opts);
  } catch (const std::runtime_error& err) {
    const std::string msg = err.what();
    require(msg.find("tol=1.000e-30") != std::string::npos,
            "DF-RHF error must use scientific notation for tol: " + msg);
    require(msg.find("mo_ov_rms=") != std::string::npos &&
                msg.find("mo_ov_max=") != std::string::npos &&
                msg.find("phys_floor=") != std::string::npos,
            "DF-RHF error must include mo_ov_rms, mo_ov_max, and phys_floor: " + msg);
    require(msg.find("0.000000") == std::string::npos,
            "DF-RHF error must not print fixed-point 0.000000: " + msg);
    caught_rhf = true;
  }
  require(caught_rhf, "well-conditioned DF-RHF with impossible tol must fail closed");

  // Negative control 2: genuinely unconverged well-conditioned basis (stretched H2O, cond_S ~ 15,
  // phys_floor < 0.25*tol, max_iters=2 so polish path executes) must fail closed, never floor-pass.
  {
    auto stretched_atoms = base.obs.atoms;
    for (std::size_t a = 1; a < stretched_atoms.size(); ++a) {
      for (int c = 0; c < 3; ++c) stretched_atoms[a].position[c] *= 2.5;
    }
    auto stretched_obs =
        make_normalized_system(stretched_atoms, base.obs.shells, 0, 1, kSphericalBasis);
    auto stretched_aux =
        make_normalized_system(stretched_atoms, base.aux.shells, 0, 1, kSphericalBasis);
    DfRhfStabilitySolveOptions rhf_well_unconv{};
    rhf_well_unconv.scf_max_iterations = 2;
    rhf_well_unconv.scf_orthonormal_commutator_tolerance = 1.0e-12;
    rhf_well_unconv.check_internal_stability = false;
    rhf_well_unconv.check_external_stability = false;
    bool caught_well_unconv = false;
    try {
      (void)run_df_rhf_with_stability_cpu(stretched_obs, stretched_aux, rhf_well_unconv);
    } catch (const std::runtime_error& err) {
      const std::string msg = err.what();
      require(msg.find("phys_floor=") != std::string::npos &&
                  msg.find("mo_ov_rms=") != std::string::npos &&
                  msg.find("mo_ov_max=") != std::string::npos,
              "unconverged well-conditioned error must include diagnostics: " + msg);
      caught_well_unconv = true;
    }
    require(caught_well_unconv, "unconverged well-conditioned DF-RHF must never pass floor gate");

    // A large estimated floor alone cannot certify an unconverged restored iterate.
    // Keep the normalized shells unchanged and stretch only the nuclear positions.
    auto stretched_ill = ill_obs;
    auto stretched_ill_uhf = ill_obs_uhf;
    auto stretched_ill_aux = base.aux;
    stretched_ill.atoms = stretched_ill_uhf.atoms = stretched_ill_aux.atoms = stretched_atoms;
    auto require_rejection = [](const auto& solve, const std::string& method) {
      try {
        solve();
      } catch (const std::runtime_error& err) {
        const std::string msg = err.what();
        require(msg.find(method + " failed to satisfy orthonormal commutator") != std::string::npos,
                "unexpected high-cond_S failure: " + msg);
        return;
      }
      require(false, method + " accepted an unconverged high-cond_S iterate");
    };
    require_rejection(
        [&] {
          (void)run_df_rhf_with_stability_cpu(stretched_ill, stretched_ill_aux, rhf_well_unconv);
        },
        "DF-RHF");
    auto uhf_unconv = uhf_opts;
    uhf_unconv.scf_max_iterations = 2;
    require_rejection(
        [&] {
          (void)run_df_uhf_with_stability_cpu(stretched_ill_uhf, stretched_ill_aux, uhf_unconv);
        },
        "DF-UHF");
  }

  DfUhfStabilitySolveOptions uhf_fail_opts{};
  uhf_fail_opts.scf_max_iterations = 1;
  uhf_fail_opts.scf_orthonormal_commutator_tolerance = 1.0e-30;
  uhf_fail_opts.check_internal_stability = false;
  auto well_obs_uhf = base.obs;
  well_obs_uhf.charge = 1;
  well_obs_uhf.multiplicity = 2;
  well_obs_uhf.electron_count = 9;
  bool caught_uhf = false;
  try {
    (void)run_df_uhf_with_stability_cpu(well_obs_uhf, base.aux, uhf_fail_opts);
  } catch (const std::runtime_error& err) {
    const std::string msg = err.what();
    require(msg.find("tol=1.000e-30") != std::string::npos,
            "DF-UHF error must use scientific notation for tol: " + msg);
    require(msg.find("mo_ov_rms=") != std::string::npos &&
                msg.find("mo_ov_max=") != std::string::npos &&
                msg.find("phys_floor=") != std::string::npos,
            "DF-UHF error must include mo_ov_rms, mo_ov_max, and phys_floor: " + msg);
    require(msg.find("0.000000") == std::string::npos,
            "DF-UHF error must not print fixed-point 0.000000: " + msg);
    caught_uhf = true;
  }
  require(caught_uhf, "well-conditioned DF-UHF with impossible tol must fail closed");

  std::cout << "[PASS] #3528 zero-overhead DD106 polish fallback & 4-gate floor"
            << " (well_comm=" << well_rhf.max_orthonormal_commutator << ", high_cond_S=" << cond_s
            << ", rhf_comm=" << rhf_res.max_orthonormal_commutator
            << ", uhf_comm=" << uhf_res.max_orthonormal_commutator << ", ext_cond_S=" << ext_cond_s
            << ", ext_comm=" << ext_res.max_orthonormal_commutator << ", mod_cond_S=" << mod_cond_s
            << ", mod_comm=" << mod_res.max_orthonormal_commutator << ")\n";
}

}  // namespace

int main() {
  try {
    test_rhf_internal_and_external_hessian_fd();
    test_rhf_internal_saddle_escape_and_external_readonly();
    test_davidson_dense_seeding_and_complement_probe();
    test_cross_basis_warm_start_and_focal_diagnostics();
    test_zero_reference_sanity_gates();
    test_extended_fock_scale_aware_validation();
    test_rhf_rotation_guard();
    test_high_cond_s_df_scf_convergence_and_sci_error();
    std::cout << "All #3528 F12 RHF stability, Davidson, warm-start, and gate tests passed!\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "FAILED: " << exc.what() << "\n";
    return 1;
  }
}
