#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/electronic_properties.h"
#include "generativeqc/f12.h"
#include "generativeqc/fock.h"
#include "generativeqc/generativeqc.h"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/ecp.hpp"
#include "integrals/ecp_cuda.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_molecular.hpp"
#include "scf/mean_field.hpp"
#include "solver/orbital_stability.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3203_3204 failure: " + message);
  }
}

void update_max_finite(double& worst, double value, const char* label) {
  require(std::isfinite(value), std::string("non-finite value in ") + label);
  worst = std::max(worst, std::abs(value));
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
                                                  generativeqc::core::BasisRepresentation rep,
                                                  unsigned max_l = 4) {
  generativeqc::core::System sys;
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  sys.basis_representation = rep;
  std::string detail;
  require(generativeqc::molecule::validate_and_normalize(sys, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "validate_and_normalize failed: " + detail);
  return sys;
}

void test_3203_counterexample_61_directions() {
  // #3203 negative control: a 61-direction operator whose first 60 directions
  // have eigenvalues +1.5..+60.5 and whose 61st direction has eigenvalue -1.0.
  // A 60-direction search MUST report InconclusiveSubspaceLimit (never CertifiedStable);
  // a 61-direction search MUST detect the -1.0 instability.
  constexpr std::size_t kDim = 61;
  std::vector<double> diag(kDim, 0.0);
  for (std::size_t i = 0; i < 60; ++i) {
    diag[i] = 1.5 + static_cast<double>(i);
  }
  // Hide the negative mode behind a larger diagonal entry so lowest-diagonal
  // seeding inspects the first 60 modes before the 61st mode.
  diag[60] = 100.0;

  // Build an exact diagonal operator whose 61st eigenvalue is -1.0 (uncoupled from 0..59).
  auto action = [](std::span<const double> x) {
    std::vector<double> y(x.size(), 0.0);
    for (std::size_t i = 0; i < 60; ++i) {
      y[i] = (1.5 + static_cast<double>(i)) * x[i];
    }
    y[60] = -1.0 * x[60];
    return y;
  };

  generativeqc::scf::UhfStabilityOptions capped_opts{};
  capped_opts.max_subspace_directions = 60;
  // Disable dense seeding / complement probe first to verify the #3203 contract that
  // an uncertified proper subspace search MUST report InconclusiveSubspaceLimit (never
  // CertifiedStable).
  capped_opts.dense_seed_count = 0;
  capped_opts.complement_probe_iterations = 0;
  const auto capped =
      generativeqc::scf::check_internal_stability_operator(diag, action, capped_opts);
  require(
      capped.status == generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit,
      "60-direction unit-only cap on 61-dim counterexample must report InconclusiveSubspaceLimit");
  require(!capped.full_space_certified, "capped search must not claim full_space_certified");
  require(std::abs(capped.lowest_eigenvalue - 1.5) < 1e-10,
          "capped lowest Ritz value should be +1.5");

  // With #3528 dense multi-sign seeding enabled (default), the 60-direction cap actively
  // detects the hidden 61st negative mode instead of remaining blind to it!
  generativeqc::scf::UhfStabilityOptions dense_capped_opts{};
  dense_capped_opts.max_subspace_directions = 60;
  const auto dense_capped =
      generativeqc::scf::check_internal_stability_operator(diag, action, dense_capped_opts);
  require(dense_capped.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
          "dense-seeded 60-direction search must detect the hidden 61st negative mode");
  require(std::abs(dense_capped.lowest_eigenvalue - (-1.0)) < 1e-6,
          "dense-seeded search should converge onto the -1.0 mode");

  generativeqc::scf::UhfStabilityOptions full_opts{};
  full_opts.max_subspace_directions = 61;
  full_opts.complete_space_limit = 61;
  const auto full = generativeqc::scf::check_internal_stability_operator(diag, action, full_opts);
  require(full.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
          "full 61-direction search must detect the -1.0 instability");
  require(full.full_space_certified, "full search must certify full space");
  require(full.searched_subspace_dim == 61, "full search should report searched_subspace_dim=61");
  require(std::abs(full.lowest_eigenvalue - (-1.0)) < 1e-10,
          "full lowest eigenvalue should be -1.0");

  // Also test genuine direction-cap exhaustion (with nonzero residual at the cap)
  // using a 60-site tridiagonal positive-definite Toeplitz block (lowest mode spans
  // all 60 sites, so Davidson from e_0..e_3 must propagate across sites) plus a
  // hidden 61st negative mode at -1.0.
  std::vector<double> coupled_diag(kDim, 0.0);
  for (std::size_t i = 0; i < 60; ++i) {
    coupled_diag[i] = 2.0 + 1e-4 * static_cast<double>(i);
  }
  coupled_diag[60] = 100.0;
  auto coupled_action = [](std::span<const double> x) {
    std::vector<double> y(x.size(), 0.0);
    for (std::size_t i = 0; i < 60; ++i) {
      y[i] = (2.0 + 1e-4 * static_cast<double>(i)) * x[i];
      if (i > 0) y[i] -= 0.45 * x[i - 1];
      if (i + 1 < 60) y[i] -= 0.45 * x[i + 1];
    }
    y[60] = -1.0 * x[60];
    return y;
  };
  generativeqc::scf::UhfStabilityOptions exhaust_opts{};
  exhaust_opts.max_subspace_directions = 50;
  exhaust_opts.max_davidson_iterations = 100;
  exhaust_opts.davidson_residual_tolerance = 1e-12;
  exhaust_opts.dense_seed_count = 0;
  exhaust_opts.complement_probe_iterations = 0;
  const auto exhausted = generativeqc::scf::check_internal_stability_operator(
      coupled_diag, coupled_action, exhaust_opts);
  require(exhausted.status == generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit,
          "coupled 50-direction cap must report InconclusiveSubspaceLimit");
  require(!exhausted.full_space_certified, "exhausted cap must not claim full_space_certified");
  require(exhausted.searched_subspace_dim == 50,
          "exhausted search must inspect all 50 allowed directions, got " +
              std::to_string(exhausted.searched_subspace_dim));
  require(std::isfinite(exhausted.residual_norm) && exhausted.residual_norm > 1e-4,
          "exhausted cap test must still have nonzero residual at cap, got " +
              std::to_string(exhausted.residual_norm));

  // Edge checks: zero iterations report 0 searched directions; short Hessian spans
  // and overflowing rotation generators throw std::invalid_argument.
  generativeqc::scf::UhfStabilityOptions zero_iter_opts{};
  zero_iter_opts.max_subspace_directions = 10;
  zero_iter_opts.max_davidson_iterations = 0;
  const auto zero_iter =
      generativeqc::scf::check_internal_stability_operator(diag, action, zero_iter_opts);
  require(zero_iter.searched_subspace_dim == 0 && !zero_iter.full_space_certified &&
              zero_iter.lowest_eigenvector.empty(),
          "zero Davidson iterations must report 0 searched directions and no Ritz pair");

  bool bad_hess_rejected = false;
  try {
    const std::vector<double> short_eps{0.0};
    const std::vector<double> dummy_b(4, 0.0);
    (void)generativeqc::scf::check_df_uhf_internal_stability(1, 2, 1, 1, short_eps, short_eps,
                                                             dummy_b, dummy_b);
  } catch (const std::invalid_argument&) {
    bad_hess_rejected = true;
  }
  require(bad_hess_rejected, "short orbital energy span must throw std::invalid_argument");

  bool bad_rot_rejected = false;
  try {
    const std::vector<double> eye{1.0, 0.0, 0.0, 1.0};
    const std::vector<double> rot{2.0};
    (void)generativeqc::scf::rotate_mo_coefficients_orthogonal(eye, 2, 2, 1, rot, 1.0e308);
  } catch (const std::invalid_argument&) {
    bad_rot_rejected = true;
  }
  require(bad_rot_rejected, "overflowing orbital rotation step must throw std::invalid_argument");

  std::cout << "[PASS] #3203 61-direction negative-curvature counterexample (capped=Inconclusive "
               "+1.5, exhausted=50, full=Unstable -1.0)\n";
}

void test_3203_stretched_h2_stability_and_hessian_fd() {
  // Stretched H2 singlet (R = 4.0 bohr): the symmetric closed-shell RHF solution
  // has a genuine internal UHF singlet->broken-symmetry instability.
  const std::vector<generativeqc::core::Atom> atoms{{1, {0.0, 0.0, -2.0}, 0},
                                                    {1, {0.0, 0.0, 2.0}, 0}};
  std::vector<generativeqc::core::Shell> obs_shells;
  std::vector<generativeqc::core::Shell> aux_shells;
  for (uint32_t a = 0; a < 2; ++a) {
    obs_shells.push_back({a, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}});
    obs_shells.push_back({a, 0, {{0.1220, 1.0}}});
    obs_shells.push_back({a, 1, {{0.727, 1.0}}});
    for (double exp : {20.0, 5.0, 1.4, 0.40, 0.12}) {
      aux_shells.push_back({a, 0, {{exp, 1.0}}});
    }
    for (double exp : {3.5, 0.9}) {
      aux_shells.push_back({a, 1, {{exp, 1.0}}});
    }
  }
  const auto obs =
      make_normalized_system(atoms, obs_shells, 0, 1, generativeqc::core::kSphericalBasis);
  const auto aux =
      make_normalized_system(atoms, aux_shells, 0, 1, generativeqc::core::kSphericalBasis);

  // 1. Converge WITHOUT stability restart -> lands on the symmetric RHF saddle point.
  generativeqc::scf::DfUhfStabilitySolveOptions saddle_opts{};
  saddle_opts.check_internal_stability = true;
  saddle_opts.follow_instability = false;
  const auto saddle = generativeqc::scf::run_df_uhf_with_stability_cpu(obs, aux, saddle_opts);
  require(saddle.max_orthonormal_commutator < 1e-9, "saddle orthonormal commutator");
  require(saddle.stability.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
          "stretched H2 RHF saddle point must be detected as internally unstable");
  require(saddle.stability.lowest_eigenvalue < -0.05,
          "stretched H2 instability eigenvalue should be strongly negative");

  // 2. Verify apply_df_uhf_stability_hessian against central FD of the MO orbital gradient
  //    g(kappa) = F_MO[i, a](C exp(kappa)) at the saddle point!
  const auto one_e = generativeqc::integrals::build_integrals(obs, false, false);
  const auto df = generativeqc::integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
  const std::size_t nbf = one_e.nbf;
  const std::size_t n_mo = saddle.n_mo;
  const std::size_t naux = df.naux;
  const auto metric =
      generativeqc::integrals::factor_density_fitting_metric(df.metric, naux, 1e-10);
  std::vector<double> b_ao(naux * nbf * nbf, 0.0);
  generativeqc::tensor::cpu_gemm('N', 'T', naux, nbf * nbf, naux, metric.inverse_square_root.data(),
                                 df.three_center.data(), b_ao.data(), 1.0, 0.0);

  // Verify the reported orthonormal commutator directly against the returned
  // saddle orbitals (self-consistency between returned C_a/C_b and diagnostics).
  {
    const auto sym_inv_sqrt =
        generativeqc::scf::symmetric_overlap_inv_sqrt(one_e.overlap, nbf, 1e-10);
    auto build_spin_d = [&](const std::vector<double>& c, std::size_t nocc) {
      std::vector<double> co(nbf * nocc, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < nocc; ++i) co[mu * nocc + i] = c[mu * n_mo + i];
      }
      std::vector<double> d(nbf * nbf, 0.0);
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, nocc, co.data(), co.data(), d.data());
      return std::pair{co, d};
    };
    const auto [coa, da] = build_spin_d(saddle.c_alpha, saddle.n_occ_a);
    const auto [cob, db] = build_spin_d(saddle.c_beta, saddle.n_occ_b);
    std::vector<double> dtot(nbf * nbf, 0.0), q(naux, 0.0), jmat(nbf * nbf, 0.0),
        ka(nbf * nbf, 0.0), kb(nbf * nbf, 0.0), ha(nbf * saddle.n_occ_a, 0.0),
        hb(nbf * saddle.n_occ_b, 0.0), fa(nbf * nbf, 0.0), fb(nbf * nbf, 0.0);
    for (std::size_t k = 0; k < nbf * nbf; ++k) dtot[k] = da[k] + db[k];
    generativeqc::tensor::cpu_gemv('N', naux, nbf * nbf, b_ao.data(), dtot.data(), q.data());
    generativeqc::tensor::cpu_gemv('T', naux, nbf * nbf, b_ao.data(), q.data(), jmat.data());
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf * nbf;
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, saddle.n_occ_a, nbf, bp, coa.data(), ha.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, saddle.n_occ_a, ha.data(), ha.data(),
                                     ka.data(), 1.0, 1.0);
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, saddle.n_occ_b, nbf, bp, cob.data(), hb.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, saddle.n_occ_b, hb.data(), hb.data(),
                                     kb.data(), 1.0, 1.0);
    }
    for (std::size_t k = 0; k < nbf * nbf; ++k) {
      fa[k] = one_e.hcore[k] + jmat[k] - ka[k];
      fb[k] = one_e.hcore[k] + jmat[k] - kb[k];
    }
    const double recomputed_comm = std::max(generativeqc::scf::orthonormal_physical_commutator_norm(
                                                fa, da, one_e.overlap, sym_inv_sqrt, nbf),
                                            generativeqc::scf::orthonormal_physical_commutator_norm(
                                                fb, db, one_e.overlap, sym_inv_sqrt, nbf));
    require(std::isfinite(recomputed_comm) && recomputed_comm < 1e-9,
            "recomputed commutator for returned saddle orbitals exceeded 1e-9: " +
                std::to_string(recomputed_comm));
    require_near(saddle.max_orthonormal_commutator, recomputed_comm, 1e-12,
                 "reported vs recomputed saddle commutator");
  }

  auto eval_mo_grad = [&](const std::vector<double>& ca, const std::vector<double>& cb) {
    const std::size_t oa = saddle.n_occ_a;
    const std::size_t ob = saddle.n_occ_b;
    const std::size_t va = n_mo - oa;
    const std::size_t vb = n_mo - ob;
    auto build_d = [&](const std::vector<double>& c, std::size_t nocc) {
      std::vector<double> co(nbf * nocc, 0.0);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t i = 0; i < nocc; ++i) co[mu * nocc + i] = c[mu * n_mo + i];
      }
      std::vector<double> d(nbf * nbf, 0.0);
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, nocc, co.data(), co.data(), d.data());
      return std::pair{co, d};
    };
    const auto [coa, da] = build_d(ca, oa);
    const auto [cob, db] = build_d(cb, ob);
    std::vector<double> dtot(nbf * nbf, 0.0);
    for (std::size_t k = 0; k < nbf * nbf; ++k) dtot[k] = da[k] + db[k];
    std::vector<double> q(naux, 0.0), jmat(nbf * nbf, 0.0), ka(nbf * nbf, 0.0), kb(nbf * nbf, 0.0);
    generativeqc::tensor::cpu_gemv('N', naux, nbf * nbf, b_ao.data(), dtot.data(), q.data());
    generativeqc::tensor::cpu_gemv('T', naux, nbf * nbf, b_ao.data(), q.data(), jmat.data());
    std::vector<double> ha(nbf * oa, 0.0), hb(nbf * ob, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf * nbf;
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, oa, nbf, bp, coa.data(), ha.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, oa, ha.data(), ha.data(), ka.data(), 1.0,
                                     1.0);
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, ob, nbf, bp, cob.data(), hb.data());
      generativeqc::tensor::cpu_gemm('N', 'T', nbf, nbf, ob, hb.data(), hb.data(), kb.data(), 1.0,
                                     1.0);
    }
    std::vector<double> fa(nbf * nbf, 0.0), fb(nbf * nbf, 0.0);
    for (std::size_t k = 0; k < nbf * nbf; ++k) {
      fa[k] = one_e.hcore[k] + jmat[k] - ka[k];
      fb[k] = one_e.hcore[k] + jmat[k] - kb[k];
    }
    auto ov_block = [&](const std::vector<double>& f, const std::vector<double>& c,
                        std::size_t nocc, std::size_t nvir) {
      std::vector<double> tmp(nbf * n_mo, 0.0), fmo(n_mo * n_mo, 0.0);
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, f.data(), c.data(), tmp.data());
      generativeqc::tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c.data(), tmp.data(), fmo.data());
      std::vector<double> g(nocc * nvir, 0.0);
      for (std::size_t i = 0; i < nocc; ++i) {
        for (std::size_t a = 0; a < nvir; ++a) g[i * nvir + a] = fmo[i * n_mo + (nocc + a)];
      }
      return g;
    };
    auto ga = ov_block(fa, ca, oa, va);
    auto gb = ov_block(fb, cb, ob, vb);
    ga.insert(ga.end(), gb.begin(), gb.end());
    return ga;
  };

  const std::size_t dim_a = saddle.n_occ_a * (n_mo - saddle.n_occ_a);
  const std::size_t dim_b = saddle.n_occ_b * (n_mo - saddle.n_occ_b);
  std::vector<double> dir(dim_a + dim_b, 0.0);
  for (std::size_t i = 0; i < dir.size(); ++i) {
    dir[i] = std::sin(0.73 * static_cast<double>(i + 1));
  }
  auto transform_b = [&](const std::vector<double>& c) {
    std::vector<double> bmo(naux * n_mo * n_mo, 0.0), half(nbf * n_mo, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      const double* bp = b_ao.data() + p * nbf * nbf;
      generativeqc::tensor::cpu_gemm('N', 'N', nbf, n_mo, nbf, bp, c.data(), half.data());
      generativeqc::tensor::cpu_gemm('T', 'N', n_mo, n_mo, nbf, c.data(), half.data(),
                                     bmo.data() + p * n_mo * n_mo);
    }
    return bmo;
  };
  const auto bmo_a = transform_b(saddle.c_alpha);
  const auto bmo_b = transform_b(saddle.c_beta);
  const auto hx = generativeqc::scf::apply_df_uhf_stability_hessian(
      naux, n_mo, saddle.n_occ_a, saddle.n_occ_b, saddle.eps_alpha, saddle.eps_beta, bmo_a, bmo_b,
      dir);

  constexpr double kStep = 1e-6;
  const auto ca_p = generativeqc::scf::rotate_mo_coefficients_orthogonal(
      saddle.c_alpha, nbf, n_mo, saddle.n_occ_a, std::span<const double>(dir.data(), dim_a), kStep);
  const auto cb_p = generativeqc::scf::rotate_mo_coefficients_orthogonal(
      saddle.c_beta, nbf, n_mo, saddle.n_occ_b, std::span<const double>(dir.data() + dim_a, dim_b),
      kStep);
  const auto ca_m = generativeqc::scf::rotate_mo_coefficients_orthogonal(
      saddle.c_alpha, nbf, n_mo, saddle.n_occ_a, std::span<const double>(dir.data(), dim_a),
      -kStep);
  const auto cb_m = generativeqc::scf::rotate_mo_coefficients_orthogonal(
      saddle.c_beta, nbf, n_mo, saddle.n_occ_b, std::span<const double>(dir.data() + dim_a, dim_b),
      -kStep);
  const auto gp = eval_mo_grad(ca_p, cb_p);
  const auto gm = eval_mo_grad(ca_m, cb_m);
  double max_hess_err = 0.0;
  for (std::size_t k = 0; k < dir.size(); ++k) {
    const double fd = (gp[k] - gm[k]) / (2.0 * kStep);
    require(std::isfinite(hx[k]) && std::isfinite(fd), "non-finite stability Hessian FD operand");
    update_max_finite(max_hess_err, hx[k] - fd, "DF-UHF stability Hessian FD");
  }
  require(max_hess_err < 1e-9,
          "DF-UHF stability Hessian FD mismatch: " + std::to_string(max_hess_err));

  // 3. Converge WITH automatic downhill stability restart -> strictly lower stable determinant!
  generativeqc::scf::DfUhfStabilitySolveOptions stable_opts{};
  stable_opts.check_internal_stability = true;
  stable_opts.follow_instability = true;
  const auto stable = generativeqc::scf::run_df_uhf_with_stability_cpu(obs, aux, stable_opts);
  require(stable.stability_restarts >= 1, "must perform downhill stability restart");
  require(stable.total_energy < saddle.total_energy - 0.01,
          "stable broken-symmetry determinant must be strictly lower in energy: saddle=" +
              std::to_string(saddle.total_energy) +
              " stable=" + std::to_string(stable.total_energy) +
              " restarts=" + std::to_string(stable.stability_restarts));
  require(stable.stability.status == generativeqc::scf::OrbitalStabilityStatus::CertifiedStable,
          "restarted determinant must be CertifiedStable");
  std::cout << "[PASS] #3203 DF-UHF stability Hessian FD (max_err=" << max_hess_err
            << ") + downhill restart: E_saddle=" << saddle.total_energy
            << " -> E_stable=" << stable.total_energy
            << " (lambda_min=" << stable.stability.lowest_eigenvalue << ")\n";
}

#if GENERATIVEQC_HAS_CUDA
void test_3203_cuda_spherical_g_h_uhf_gradient_fd() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    std::cout << "[SKIP] #3203 CUDA spherical g/h DF-UHF gradient FD (no GPU visible)\n";
    return;
  }
  // Open-shell doublet OH (Z=8, 1; 9 electrons, multiplicity=2) with real-spherical
  // orbital g shell (l=4) on O and auxiliary h shell (l=5) on O.
  auto make_oh = [](double r_z) {
    const std::vector<generativeqc::core::Atom> atoms{{8, {0.0, 0.0, 0.0}, 0},
                                                      {1, {0.0, 0.0, r_z}, 0}};
    std::vector<generativeqc::core::Shell> obs_shells{
        {0, 0, {{130.7, 0.1543}, {23.81, 0.5353}, {6.44, 0.4446}}},
        {0, 0, {{5.03, -0.0999}, {1.17, 0.3995}, {0.38, 0.7001}}},
        {0, 1, {{5.03, 0.1559}, {1.17, 0.6077}, {0.38, 0.3920}}},
        {0, 2, {{1.20, 1.0}}},
        {0, 4, {{1.45, 1.0}}},  // Spherical g orbital shell!
        {1, 0, {{3.42, 0.1543}, {0.62, 0.5353}, {0.17, 0.4446}}},
        {1, 1, {{0.75, 1.0}}},
    };
    std::vector<generativeqc::core::Shell> aux_shells{
        {0, 0, {{180.0, 1.0}}}, {0, 0, {{45.0, 1.0}}}, {0, 0, {{12.0, 1.0}}}, {0, 0, {{3.2, 1.0}}},
        {0, 0, {{0.85, 1.0}}},  {0, 0, {{0.24, 1.0}}}, {0, 1, {{14.0, 1.0}}}, {0, 1, {{3.6, 1.0}}},
        {0, 1, {{0.95, 1.0}}},  {0, 2, {{6.0, 1.0}}},  {0, 2, {{1.6, 1.0}}},  {0, 3, {{2.4, 1.0}}},
        {0, 4, {{2.0, 1.0}}},   {0, 5, {{1.8, 1.0}}},  // Spherical h auxiliary shell!
        {1, 0, {{12.0, 1.0}}},  {1, 0, {{2.8, 1.0}}},  {1, 0, {{0.65, 1.0}}}, {1, 1, {{2.2, 1.0}}},
        {1, 2, {{1.3, 1.0}}},
    };
    auto obs =
        make_normalized_system(atoms, obs_shells, 0, 2, generativeqc::core::kSphericalBasis, 4);
    auto aux =
        make_normalized_system(atoms, aux_shells, 0, 2, generativeqc::core::kSphericalBasis, 5);
    return std::pair{obs, aux};
  };

  generativeqc::scf::ScfOptions opts{};
  opts.energy_tolerance = 1e-12;
  opts.density_tolerance = 1e-10;
  opts.max_iterations = 128;
  opts.compute_forces = true;

  constexpr double kR0 = 1.832;
  const auto [obs0, aux0] = make_oh(kR0);
  const auto res_cpu = generativeqc::scf::run_uhf_density_fitting(obs0, aux0, opts);
  const auto res0 = generativeqc::scf::run_uhf_density_fitting_cuda(obs0, aux0, opts, 0);
  require(res_cpu.converged, "CPU spherical g/h DF-UHF must converge");
  require(res_cpu.forces.size() == 6, "CPU OH must produce 6 force components");
  require(res0.converged, "CUDA spherical g/h DF-UHF must converge");
  require(res0.forces.size() == 6, "CUDA OH must produce 6 force components");
  require_near(res0.energy, res_cpu.energy, 1e-10, "CUDA vs CPU spherical g/h DF-UHF energy");
  for (std::size_t c = 0; c < 6; ++c) {
    require_near(res0.forces[c], res_cpu.forces[c], 1e-8,
                 "CUDA vs CPU spherical g/h DF-UHF force coord " + std::to_string(c));
  }

  // Central finite difference along H-z (coord 5, force = -dE/dR).
  opts.compute_forces = false;
  constexpr double kStep = 5e-4;
  const auto [obsp, auxp] = make_oh(kR0 + kStep);
  const auto [obsm, auxm] = make_oh(kR0 - kStep);
  const auto resp = generativeqc::scf::run_uhf_density_fitting_cuda(obsp, auxp, opts, 0);
  const auto resm = generativeqc::scf::run_uhf_density_fitting_cuda(obsm, auxm, opts, 0);
  require(resp.converged && resm.converged,
          "CUDA spherical g/h DF-UHF displaced geometries must both converge");
  const double fd_force_hz = -(resp.energy - resm.energy) / (2.0 * kStep);
  require(std::isfinite(fd_force_hz) && std::isfinite(res0.forces[5]),
          "CUDA spherical g/h DF-UHF H-z force must be finite");
  const double err = std::abs(res0.forces[5] - fd_force_hz);
  require(err < 1e-7, "CUDA spherical g/h DF-UHF H-z force FD error: " + std::to_string(err) +
                          " analytic=" + std::to_string(res0.forces[5]) +
                          " fd=" + std::to_string(fd_force_hz));
  std::cout << "[PASS] #3203 CUDA RTX 5090 all-electron spherical g/h DF-UHF OH energy="
            << res0.energy << " Ha, H-z force FD err=" << err << " Eh/bohr\n";
}
#endif

void test_3204_br_i_ecp_obs_cabs_and_f12() {
  // Verify #3204 Br (ECP10MDF, 10 core, Z_eff=25) and I (ECP28MDF, 28 core, Z_eff=25)
  // in OBS + CABS spaces:
  // 1) ECP-free auxiliary guard rejects ECP on CABS/aux;
  // 2) Combined OBS+CABS one-electron H_core nuclear derivatives match central FD (<1e-8);
  // 3) End-to-end native DF-MP2-F12/3C(FIX) runs on HBr and HI (CPU + CUDA parity <1e-12)!
  // Independent PySCF 2.14.0 references (gto.M + ECPscalar + DF-RHF) for HBr
  // (ECP10MDF) and HI (ECP28MDF) covering OBS-CABS and CABS-CABS H_core blocks,
  // their H-z nuclear derivatives, and DF-RHF total energies.
  struct HxEcpReference {
    double ref_hf_energy;
    double ref_h_oc_frob;
    double ref_h_cc_frob;
    double ref_h_cc_trace;
    double ref_dh_oc_hz_frob;
    double ref_dh_cc_hz_frob;
  };
  auto run_hx = [](const std::string& label, int z_heavy, int expected_core, double bond_bohr,
                   const HxEcpReference& ref) {
    const std::vector<generativeqc::core::Atom> atoms{{z_heavy, {0.0, 0.0, 0.0}, 0},
                                                      {1, {0.0, 0.0, bond_bohr}, 0}};
    // Compact valence basis for 25 valence electrons on Br/I (3s, 3p, 3d, 4s, 4p) + H.
    std::vector<generativeqc::core::Shell> obs_shells{
        {0, 0, {{18.5, 0.35}, {6.2, 0.65}}},
        {0, 0, {{2.1, 1.0}}},
        {0, 0, {{0.55, 1.0}}},
        {0, 0, {{0.16, 1.0}}},
        {0, 1, {{12.4, 0.4}, {4.1, 0.6}}},
        {0, 1, {{1.35, 1.0}}},
        {0, 1, {{0.35, 1.0}}},
        {0, 2, {{6.8, 0.45}, {2.1, 0.55}}},
        {0, 2, {{0.62, 1.0}}},
        {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
        {1, 0, {{0.1220, 1.0}}},
        {1, 1, {{0.727, 1.0}}},
    };
    std::vector<generativeqc::core::Shell> cabs_shells{
        {0, 0, {{4.0, 1.0}}}, {0, 1, {{2.5, 1.0}}}, {0, 2, {{1.4, 1.0}}},
        {1, 0, {{2.6, 1.0}}}, {1, 1, {{1.8, 1.0}}},
    };
    std::vector<generativeqc::core::Shell> aux_shells{
        {0, 0, {{36.0, 1.0}}}, {0, 0, {{11.0, 1.0}}}, {0, 0, {{3.4, 1.0}}},  {0, 0, {{1.0, 1.0}}},
        {0, 0, {{0.28, 1.0}}}, {0, 1, {{16.0, 1.0}}}, {0, 1, {{4.8, 1.0}}},  {0, 1, {{1.4, 1.0}}},
        {0, 1, {{0.38, 1.0}}}, {0, 2, {{10.0, 1.0}}}, {0, 2, {{3.0, 1.0}}},  {0, 2, {{0.85, 1.0}}},
        {0, 3, {{4.2, 1.0}}},  {0, 3, {{1.2, 1.0}}},  {1, 0, {{14.0, 1.0}}}, {1, 0, {{3.5, 1.0}}},
        {1, 0, {{0.85, 1.0}}}, {1, 0, {{0.22, 1.0}}}, {1, 1, {{2.4, 1.0}}},  {1, 1, {{0.65, 1.0}}},
        {1, 2, {{1.5, 1.0}}},
    };

    auto obs = make_normalized_system(atoms, obs_shells, 0, 1, generativeqc::core::kSphericalBasis);
    auto cabs =
        make_normalized_system(atoms, cabs_shells, 0, 1, generativeqc::core::kSphericalBasis);
    auto aux = make_normalized_system(atoms, aux_shells, 0, 1, generativeqc::core::kSphericalBasis);

    const std::size_t attached = generativeqc::integrals::attach_small_core_mdf_ecp(obs);
    require(attached == 1, label + " should attach 1 heavy-atom ECP");
    require(obs.atoms[0].ecp_core == expected_core, label + " ecp_core count");
    require(obs.atoms[0].ionic_charge() == 25, label + " Z_eff must be 25");

    // Auxiliary ECP guard: attaching ECP to CABS must be rejected.
    auto bad_cabs = cabs;
    generativeqc::integrals::attach_small_core_mdf_ecp(bad_cabs);
    bool rejected = false;
    try {
      generativeqc::integrals::validate_f12_ecp_assignment(obs, bad_cabs, aux);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, label + " must reject ECP terms attached to CABS/OptRI");

    // Incomplete OBS ECP guard: nonzero ecp_core with missing ecp_terms must be rejected.
    auto incomplete_obs = obs;
    incomplete_obs.ecp_terms.clear();
    bool rejected_incomplete = false;
    try {
      generativeqc::integrals::validate_f12_ecp_assignment(incomplete_obs, cabs, aux);
    } catch (const std::invalid_argument&) {
      rejected_incomplete = true;
    }
    require(rejected_incomplete,
            label + " must reject OBS atom with nonzero ecp_core and missing ECP terms");

    // Combined OBS+CABS one-electron H_core nuclear derivative FD check + independent
    // PySCF ECPscalar block norms/traces (proving single-contribution OBS-CABS & CABS-CABS ECP).
    const std::size_t n_obs = generativeqc::integrals::build_integrals(obs, false, false).nbf;
    auto ri = obs;
    ri.shells.insert(ri.shells.end(), cabs.shells.begin(), cabs.shells.end());
    const auto base_1e = generativeqc::integrals::build_integrals(ri, true, false);
    const std::size_t n_ri = base_1e.nbf;
    double h_oc_sq = 0.0, h_cc_sq = 0.0, h_cc_tr = 0.0;
    double dh_oc_sq = 0.0, dh_cc_sq = 0.0;
    for (std::size_t mu = 0; mu < n_obs; ++mu) {
      for (std::size_t nu = n_obs; nu < n_ri; ++nu) {
        const double h = base_1e.hcore[mu * n_ri + nu];
        const double dh = base_1e.hcore_derivative[5 * n_ri * n_ri + mu * n_ri + nu];
        require(std::isfinite(h) && std::isfinite(dh), label + " non-finite OBS-CABS H_core");
        h_oc_sq += h * h;
        dh_oc_sq += dh * dh;
      }
    }
    for (std::size_t mu = n_obs; mu < n_ri; ++mu) {
      h_cc_tr += base_1e.hcore[mu * n_ri + mu];
      for (std::size_t nu = n_obs; nu < n_ri; ++nu) {
        const double h = base_1e.hcore[mu * n_ri + nu];
        const double dh = base_1e.hcore_derivative[5 * n_ri * n_ri + mu * n_ri + nu];
        require(std::isfinite(h) && std::isfinite(dh), label + " non-finite CABS-CABS H_core");
        h_cc_sq += h * h;
        dh_cc_sq += dh * dh;
      }
    }
    require_near(std::sqrt(h_oc_sq), ref.ref_h_oc_frob, 1e-8, label + " ||H_oc||_F vs PySCF");
    require_near(std::sqrt(h_cc_sq), ref.ref_h_cc_frob, 1e-8, label + " ||H_cc||_F vs PySCF");
    require_near(h_cc_tr, ref.ref_h_cc_trace, 1e-8, label + " tr(H_cc) vs PySCF");
    require_near(std::sqrt(dh_oc_sq), ref.ref_dh_oc_hz_frob, 1e-6,
                 label + " ||dH_oc/dHz||_F vs PySCF");
    require_near(std::sqrt(dh_cc_sq), ref.ref_dh_cc_hz_frob, 1e-6,
                 label + " ||dH_cc/dHz||_F vs PySCF");

    constexpr double kStep = 1e-5;
    double worst_hcore_fd = 0.0;
    for (const std::size_t coord : {std::size_t{2}, std::size_t{5}}) {
      auto ri_p = ri;
      auto ri_m = ri;
      ri_p.atoms[coord / 3].position[coord % 3] += kStep;
      ri_m.atoms[coord / 3].position[coord % 3] -= kStep;
      const auto p1e = generativeqc::integrals::build_integrals(ri_p, false, false);
      const auto m1e = generativeqc::integrals::build_integrals(ri_m, false, false);
      for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
        const double fd = (p1e.hcore[k] - m1e.hcore[k]) / (2.0 * kStep);
        const double an = base_1e.hcore_derivative[coord * n_ri * n_ri + k];
        require(std::isfinite(fd) && std::isfinite(an),
                label + " non-finite H_core nuclear derivative FD operand");
        update_max_finite(worst_hcore_fd, an - fd, "OBS+CABS ECP H_core nuclear derivative FD");
      }
    }
    require(worst_hcore_fd < 1e-7, label + " OBS+CABS ECP H_core nuclear derivative FD error: " +
                                       std::to_string(worst_hcore_fd));

    // End-to-end native DF-MP2-F12/3C(FIX) on ECP molecule (13 occupied spatial orbitals!).
    generativeqc::f12::MolecularDfMp2F12Options f12_opts{};
    f12_opts.slater_beta = 1.0;
    const auto cpu = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, f12_opts);
    require(cpu.n_occ == 13, label + " must have 13 valence occupied orbitals ((25+1)/2)");
    require_near(cpu.hf_energy, ref.ref_hf_energy, 1e-8, label + " DF-RHF E_HF vs PySCF");
    require(cpu.cabs_singles_energy < 0.0, label + " CABS singles should lower energy");
    require(cpu.mp2_ordinary_energy < 0.0, label + " MP2 should be negative");
    require(cpu.f12_correction_energy < 0.0, label + " F12 increment should be negative");

    bool ran_cuda = false;
    double gpu_diff = 0.0;
#if GENERATIVEQC_HAS_CUDA
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
      ran_cuda = true;
      const auto gpu =
          generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, f12_opts);
      update_max_finite(gpu_diff, cpu.hf_energy - gpu.hf_energy, "ECP CUDA parity hf_energy");
      update_max_finite(gpu_diff, cpu.cabs_singles_energy - gpu.cabs_singles_energy,
                        "ECP CUDA parity cabs_singles_energy");
      update_max_finite(gpu_diff, cpu.mp2_ordinary_energy - gpu.mp2_ordinary_energy,
                        "ECP CUDA parity mp2_ordinary_energy");
      update_max_finite(gpu_diff, cpu.f12_correction_energy - gpu.f12_correction_energy,
                        "ECP CUDA parity f12_correction_energy");
      update_max_finite(gpu_diff, cpu.total_energy - gpu.total_energy,
                        "ECP CUDA parity total_energy");
      require(gpu_diff < 1e-11,
              label + " CPU vs CUDA DF-MP2-F12 ECP mismatch: " + std::to_string(gpu_diff));
    }
#endif
    std::cout << "[PASS] #3204 " << label << " (ECP" << expected_core << "MDF, n_occ=" << cpu.n_occ
              << ", OBS+CABS H_core d/dR FD=" << worst_hcore_fd << "): E_HF=" << cpu.hf_energy
              << ", E_CABS=" << cpu.cabs_singles_energy << ", E_MP2=" << cpu.mp2_ordinary_energy
              << ", E_F12=" << cpu.f12_correction_energy;
    if (ran_cuda) {
      std::cout << ", CUDA_diff=" << gpu_diff << "\n";
    } else {
      std::cout << ", CUDA_parity=skipped\n";
    }
  };

  // Atomic staging check: failed attach on a later atom must not mutate earlier Br atom.
  {
    generativeqc::core::System br_i;
    br_i.atoms = {{35, {0.0, 0.0, 0.0}, 0}, {53, {0.0, 0.0, 4.5}, 28}};
    br_i.ecp_terms.push_back(generativeqc::core::EcpTerm{1U, 0, 2, 10.0, 1.0});
    br_i.electron_count = 60;
    bool threw = false;
    try {
      (void)generativeqc::integrals::attach_small_core_mdf_ecp(br_i);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "attach_small_core_mdf_ecp must fail on pre-existing I terms");
    require(br_i.atoms[0].ecp_core == 0 && br_i.ecp_terms.size() == 1 && br_i.electron_count == 60,
            "failed attach_small_core_mdf_ecp must leave system completely unchanged");
  }

  run_hx("HBr", 35, 10, 2.673,
         HxEcpReference{-385.633373796635851, 105.369070165105086, 83.416272380739315,
                        -266.252635828573034, 13.678777254240808, 9.064880820440363});
  run_hx("HI", 53, 28, 3.041,
         HxEcpReference{-280.800349390032636, 78.263064170764636, 64.705099795616903,
                        -201.701603519868939, 8.357536294519001, 5.822895773036540});

  // ============================================================================
  // #3602 §1: Complete l <= 6 (h/i) Br (ECP10MDF) & I (ECP28MDF) elementwise
  // ECPscalar + derivatives (CPU & CUDA), complete RI-space i-shell integrals
  // (S, T+V, Coulomb 2c/3c, all 4 Slater geminals 2c/3c + FD derivatives),
  // RHF & UHF DF-MP2-F12 E+F parity with h/i CABS & h/i MP2Fit, and fail-closed
  // C API & non-MDF ECP boundaries.
  // ============================================================================
  struct HiElementwiseRef {
    std::string label;
    int z_heavy;
    int expected_core;
    double bond;
    std::array<double, 11> ecp_s_fh;
    std::array<double, 13> ecp_s_fi;
    std::array<double, 11> ecp_fh_fh_diag;
    std::array<double, 13> ecp_fi_fi_diag;
    std::array<double, 13> ecp_p_fi;
    std::array<double, 13> ecp_fh3_fi;
    std::array<double, 6> s_symi6_fi;
    std::array<double, 6> tv_symi6_fi;
    std::array<double, 6> j2c_symi6_fi;
    std::array<double, 6> j3c_symi6_fi6_symiaux;
    std::array<double, 6> j3c_symh5_fi6_fiaux;
  };

  const std::array<HiElementwiseRef, 2> hi_refs{{
      {"BrF(ECP10MDF,h/i)",
       35,
       10,
       2.673,
       {7.711013279392212e-06, 1.152646368225167e-03, 1.041070504213990e-02, 3.757153693523522e-02,
        4.838014392638174e-02, -3.964773667631303e-02, -6.773220149693442e-02,
        -1.288166980636635e-02, 3.106144783064693e-03, 1.483346100061198e-03,
        1.910220910707564e-04},
       {2.252064909601563e-05, -1.784402683876340e-05, -1.779691480775690e-03,
        -1.225127530261277e-02, -3.507464490388507e-02, -3.530421571271478e-02,
        1.559876632010905e-02, 4.942590199780066e-02, 1.202559253847489e-02, -3.655298532910687e-03,
        -2.290293441331572e-03, -4.420435027615422e-04, -3.438101039439283e-05},
       {7.757455965798186e-08, 3.290957415200356e-06, 4.847329455545291e-05, 3.005532390862077e-04,
        4.575556330359361e-04, 4.663698473578374e-04, 7.166825212192394e-04, 1.790653612780257e-04,
        3.946293239020227e-05, 3.367751532665670e-06, 8.071462460310480e-08},
       {7.109417959060577e-09, 3.980579547792103e-07, 7.653917033469375e-06, 6.836052002923771e-05,
        2.859135587467121e-04, 2.998975835102963e-04, 2.516186877538654e-04, 4.711096718208141e-04,
        1.688311514675991e-04, 5.507384466322384e-05, 7.845379877595987e-06, 4.154628028384098e-07,
        7.168350822578451e-09},
       {1.106828945339015e-06, 2.810942490204116e-05, 1.646414488586369e-04, 2.660419337916467e-04,
        -6.177946386512849e-04, -1.804582047812715e-03, 1.871068680412920e-03,
        1.236716958446642e-03, -7.557055935713487e-04, -4.146017271237323e-04,
        -2.148016739340430e-05, 1.950759301486621e-05, 3.864571750281900e-06},
       {5.999076808382264e-07, 1.570521213340906e-06, -1.509846676251814e-05,
        -1.138030856805362e-04, -2.825706420043671e-04, -2.142391313518876e-04,
        -1.988064593996903e-05, 2.404035504462367e-04, 4.585759416295783e-05,
        -6.261382460070393e-05, -3.410789598684578e-05, -6.846781054130138e-06,
        -5.148127730848420e-07},
       {1.950751821118313e-03, -8.008778462077875e-04, -3.706749658568255e-02,
        -9.974080903028647e-02, -7.697758231726359e-02, 1.135163401171335e-02},
       {1.800062335957386e-02 - 4.032354499583818e-02,
        -7.938916710968131e-03 + 1.690518715982619e-02,
        -3.981623091650168e-01 + 8.030880508371958e-01,
        -1.168939354596319e+00 + 2.231893514765237e+00,
        -9.811954156342602e-01 + 1.790391952702111e+00,
        1.449139727872388e-01 - 2.603698048064890e-01},
       {5.345110230924287e-04, -2.304237234544038e-04, -1.138592453548587e-02,
        -3.345133940413846e-02, -2.907276586809326e-02, 3.945527985967961e-03},
       {4.884802787766394e-05, -1.480770828062014e-06, 1.472168919078064e-03, 9.149691184592084e-03,
        9.645478573535394e-03, 1.083305767892892e-03},
       {2.888874873893512e-05, -7.804126514148941e-06, 4.710657957321192e-04, 6.160361650541790e-03,
        1.011107415109595e-02, -9.286208901484816e-04}},
      {"IF(ECP28MDF,h/i)",
       53,
       28,
       3.041,
       {1.173480337728940e-06, 1.995620303192728e-04, 2.056708393725845e-03, 8.523845630205728e-03,
        1.284106093895499e-02, -1.400952901173057e-02, -1.797748531453697e-02,
        -2.922461358927679e-03, 6.136408650132845e-04, 2.568173271132547e-04,
        2.907019607169748e-05},
       {2.495840118560887e-06, -2.249811782118604e-06, -2.558867137519032e-04,
        -2.017630555812732e-03, -6.680748827429197e-03, -8.016897414700033e-03,
        5.766443850024236e-03, 1.122365638058005e-02, 2.290542455118581e-03, -6.019815756687179e-04,
        -3.293018304354848e-04, -5.573375840039852e-05, -3.810258962481065e-06},
       {2.976521927796887e-10, 2.805362830545094e-08, 1.226255190396542e-06, 1.669402548931757e-05,
        3.620907417399612e-05, 4.442117240223866e-05, 6.605367599356688e-05, 4.974477808867687e-06,
        5.308667035322886e-07, 3.273563613076612e-08, 4.481438598307737e-10},
       {1.879139145152111e-11, 1.560168370433939e-09, 6.672427579369929e-08, 1.732439386243846e-06,
        1.521589785360717e-05, 2.136566414208246e-05, 1.457634378611039e-05, 3.903768239396630e-05,
        4.492877711870446e-06, 7.421979601351953e-07, 7.807761269753278e-08, 2.374395175907971e-09,
        2.095793199753808e-11},
       {4.313608004038387e-07, 1.327962599617872e-05, 9.142358411192198e-05, 1.884854265281283e-04,
        -3.426734397444863e-04, -1.351899972377335e-03, 1.698516895852897e-03,
        7.973431607354183e-04, -5.717420243665850e-04, -2.480200305820586e-04,
        -7.833273202282931e-06, 9.810662588901864e-06, 1.643636823998685e-06},
       {9.675270313618845e-09, 1.497632256979770e-08, -5.995904040484060e-07,
        -4.968146963738296e-06, -1.582688066257139e-05, -1.748302537199850e-05,
        8.987597548515784e-06, 2.275686601713565e-05, 4.322457951356239e-06, -1.977873116951669e-06,
        -9.792221018658277e-07, -1.649700576281519e-07, -1.084810480408972e-08},
       {5.755342488565431e-04, -2.997815635193534e-04, -1.818409871199748e-02,
        -6.777362217270969e-02, -8.408453322181453e-02, -1.179249304035944e-02},
       {3.868089102715455e-03 - 1.098216645687495e-02,
        -2.179502994010452e-03 + 5.805665333069854e-03,
        -1.439022662886479e-01 + 3.584525974256128e-01,
        -5.872077847279626e-01 + 1.364810721358750e+00,
        -8.003191564548839e-01 + 1.737638803345129e+00,
        -1.259230957547839e-01 + 2.555032936470678e-01},
       {1.292659530262334e-04, -6.863718667261866e-05, -4.285847081325383e-03,
        -1.667401732253679e-02, -2.205033421710204e-02, -3.642218151680969e-03},
       {2.950203159913779e-06, 5.662119096060834e-06, 8.787777735187313e-04, 4.943296562599703e-03,
        5.913590715770259e-03, -1.578099756490078e-04},
       {5.697981633065935e-06, -1.004955459254411e-07, 3.484061671694304e-04, 3.166868971005505e-03,
        5.388822685821539e-03, -1.253342600678088e-03}},
  }};

  for (const auto& hr : hi_refs) {
    const std::vector<generativeqc::core::Atom> atoms{
        {hr.z_heavy, {0.0, 0.0, 0.0}, 0},
        {9, {0.7, -0.5, hr.bond}, 0},
    };
    const std::vector<generativeqc::core::Shell> obs_sh{
        {0, 0, {{2.1, 1.0}}},  {0, 1, {{1.35, 1.0}}}, {0, 2, {{0.85, 1.0}}}, {0, 3, {{0.95, 1.0}}},
        {0, 4, {{1.15, 1.0}}}, {1, 0, {{1.8, 1.0}}},  {1, 1, {{1.2, 1.0}}},
    };
    const std::vector<generativeqc::core::Shell> cabs_sh{
        {0, 5, {{1.35, 1.0}}},
        {0, 6, {{1.55, 1.0}}},
        {1, 5, {{1.45, 1.0}}},
        {1, 6, {{1.65, 1.0}}},
    };
    const std::vector<generativeqc::core::Shell> aux_sh{
        {0, 0, {{3.0, 1.0}}}, {0, 5, {{1.8, 1.0}}}, {0, 6, {{2.1, 1.0}}},
        {1, 0, {{2.0, 1.0}}}, {1, 6, {{2.4, 1.0}}},
    };
    auto obs = make_normalized_system(atoms, obs_sh, 0, 1, generativeqc::core::kSphericalBasis, 4);
    auto cabs =
        make_normalized_system(atoms, cabs_sh, 0, 1, generativeqc::core::kSphericalBasis, 6);
    auto aux = make_normalized_system(atoms, aux_sh, 0, 1, generativeqc::core::kSphericalBasis, 6);
    require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1, hr.label + " attach ECP");
    require(obs.atoms[0].ecp_core == hr.expected_core, hr.label + " ecp_core");

    auto ri = obs;
    ri.shells.insert(ri.shells.end(), cabs.shells.begin(), cabs.shells.end());

    // 1. CPU & CUDA elementwise ECPscalar check against PySCF 2.14.0 (h/i OBS-CABS & CABS-CABS).
    const auto cpu_ecp = generativeqc::integrals::checked_ecp_integrals(ri, true);
    const std::size_t n_ri = cpu_ecp.nbf;
    require(n_ri == 77, hr.label + " n_ri must be 77");
    auto ecp_val = [&](const generativeqc::integrals::EcpData& d, std::size_t i, std::size_t j) {
      return d.local[i * n_ri + j] + d.nonlocal[i * n_ri + j];
    };
    double max_ecp_err = 0.0;
    for (std::size_t k = 0; k < 11; ++k) {
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 0, 53 + k) - hr.ecp_s_fh[k], "ECP(s,F_h)");
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 53 + k, 53 + k) - hr.ecp_fh_fh_diag[k],
                        "ECP(F_h,F_h)");
    }
    for (std::size_t k = 0; k < 13; ++k) {
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 0, 64 + k) - hr.ecp_s_fi[k], "ECP(s,F_i)");
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 64 + k, 64 + k) - hr.ecp_fi_fi_diag[k],
                        "ECP(F_i,F_i)");
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 1, 64 + k) - hr.ecp_p_fi[k], "ECP(p,F_i)");
      update_max_finite(max_ecp_err, ecp_val(cpu_ecp, 56, 64 + k) - hr.ecp_fh3_fi[k],
                        "ECP(F_h3,F_i)");
    }
    require(max_ecp_err < 1.0e-9, hr.label + " CPU elementwise h/i ECPscalar vs PySCF err=" +
                                      std::to_string(max_ecp_err));

    // Two-step Richardson FD for CPU h/i ECP first nuclear derivatives (coord 5 = F-z).
    constexpr double kEcpH = 5.0e-4;
    auto shift_sys = [](const generativeqc::core::System& s, std::size_t coord, double d) {
      auto out = s;
      out.atoms[coord / 3].position[coord % 3] += d;
      return out;
    };
    const auto ecp_p1 =
        generativeqc::integrals::checked_ecp_integrals(shift_sys(ri, 5, kEcpH), false);
    const auto ecp_m1 =
        generativeqc::integrals::checked_ecp_integrals(shift_sys(ri, 5, -kEcpH), false);
    const auto ecp_p2 =
        generativeqc::integrals::checked_ecp_integrals(shift_sys(ri, 5, 2.0 * kEcpH), false);
    const auto ecp_m2 =
        generativeqc::integrals::checked_ecp_integrals(shift_sys(ri, 5, -2.0 * kEcpH), false);
    double max_ecp_fd_err = 0.0;
    for (std::size_t idx = 0; idx < n_ri * n_ri; ++idx) {
      const double vp1 = ecp_p1.local[idx] + ecp_p1.nonlocal[idx];
      const double vm1 = ecp_m1.local[idx] + ecp_m1.nonlocal[idx];
      const double vp2 = ecp_p2.local[idx] + ecp_p2.nonlocal[idx];
      const double vm2 = ecp_m2.local[idx] + ecp_m2.nonlocal[idx];
      const double d1 = (vp1 - vm1) / (2.0 * kEcpH);
      const double d2 = (vp2 - vm2) / (4.0 * kEcpH);
      const double rich = (4.0 * d1 - d2) / 3.0;
      const double an = cpu_ecp.local_derivative[5 * n_ri * n_ri + idx] +
                        cpu_ecp.nonlocal_derivative[5 * n_ri * n_ri + idx];
      update_max_finite(max_ecp_fd_err, an - rich, "h/i ECP Richardson FD");
    }
    require(max_ecp_fd_err < 1.0e-8, hr.label + " CPU h/i ECP derivative Richardson FD err=" +
                                         std::to_string(max_ecp_fd_err));

    // CUDA elementwise h/i ECP + derivative parity over the full 77x77 matrix & all 6 coords!
    double max_cuda_ecp_err = 0.0;
    bool checked_cuda_ecp = false;
#if GENERATIVEQC_HAS_CUDA
    int dev_count_hi = 0;
    if (cudaGetDeviceCount(&dev_count_hi) == cudaSuccess && dev_count_hi > 0) {
      checked_cuda_ecp = true;
      generativeqc::integrals::EcpData gpu_ecp;
      std::string ecp_detail;
      require(generativeqc::integrals::ecp_integrals_cuda(0, ri, 224, 44, true, gpu_ecp, ecp_detail,
                                                          /*convergence=*/true) ==
                  GENERATIVEQC_STATUS_SUCCESS,
              hr.label + " CUDA h/i ECP failed: " + ecp_detail);
      for (std::size_t idx = 0; idx < n_ri * n_ri; ++idx) {
        update_max_finite(max_cuda_ecp_err,
                          (gpu_ecp.local[idx] + gpu_ecp.nonlocal[idx]) -
                              (cpu_ecp.local[idx] + cpu_ecp.nonlocal[idx]),
                          "CUDA vs CPU h/i ECP val");
      }
      for (std::size_t idx = 0; idx < 6 * n_ri * n_ri; ++idx) {
        update_max_finite(max_cuda_ecp_err,
                          (gpu_ecp.local_derivative[idx] + gpu_ecp.nonlocal_derivative[idx]) -
                              (cpu_ecp.local_derivative[idx] + cpu_ecp.nonlocal_derivative[idx]),
                          "CUDA vs CPU h/i ECP deriv");
      }
      require(max_cuda_ecp_err < 1.0e-11,
              hr.label + " CUDA vs CPU h/i ECP parity err=" + std::to_string(max_cuda_ecp_err));
    }
#endif

    // 2. Complete RI-space i-shell integrals (S, T+V, Coulomb 2c/3c, all 4 geminals 2c/3c)
    //    against PySCF elementwise AND two-step Richardson FD for first derivatives!
    auto ri_noecp = ri;
    ri_noecp.ecp_terms.clear();
    const auto one_e = generativeqc::integrals::build_integrals(ri_noecp, false, false);
    const auto df_coul =
        generativeqc::integrals::build_density_fitting_integrals(ri_noecp, aux, false, 0.0);
    double max_1e_df_err = 0.0;
    for (std::size_t k = 0; k < 6; ++k) {
      update_max_finite(max_1e_df_err, one_e.overlap[46 * n_ri + 64 + k] - hr.s_symi6_fi[k],
                        "S(i,i)");
      update_max_finite(max_1e_df_err, one_e.hcore[46 * n_ri + 64 + k] - hr.tv_symi6_fi[k],
                        "T+V(i,i)");
      update_max_finite(max_1e_df_err,
                        df_coul.metric[18 * df_coul.naux + 26 + k] - hr.j2c_symi6_fi[k],
                        "J2c(i,i)");
      update_max_finite(max_1e_df_err,
                        df_coul.three_center[(46 * n_ri + 70) * df_coul.naux + 12 + k] -
                            hr.j3c_symi6_fi6_symiaux[k],
                        "J3c(i,i|i)");
      update_max_finite(max_1e_df_err,
                        df_coul.three_center[(34 * n_ri + 70) * df_coul.naux + 26 + k] -
                            hr.j3c_symh5_fi6_fiaux[k],
                        "J3c(h,i|i)");
    }
    require(max_1e_df_err < 1.0e-11,
            hr.label + " i-shell S/T+V/J2c/J3c vs PySCF err=" + std::to_string(max_1e_df_err));

    // Compact i-shell subsystem for fast two-step FD across ALL 4 Slater geminal operators +
    // Coulomb + S/T+V (includes (i,i|i) metric & 3c derivatives!).
    const std::vector<generativeqc::core::Shell> compact_i_orb{
        {0, 6, {{1.55, 1.0}}},
        {1, 6, {{1.65, 1.0}}},
    };
    const std::vector<generativeqc::core::Shell> compact_i_aux{
        {0, 6, {{2.1, 1.0}}},
        {1, 6, {{2.4, 1.0}}},
    };
    const auto ci_orb =
        make_normalized_system(atoms, compact_i_orb, 0, 1, generativeqc::core::kSphericalBasis, 6);
    const auto ci_aux =
        make_normalized_system(atoms, compact_i_aux, 0, 1, generativeqc::core::kSphericalBasis, 6);
    generativeqc::integrals::FittedSlater slater{};
    require(
        generativeqc::integrals::make_fitted_slater(
            1.0, generativeqc::integrals::SlaterFitNormalization::negative_exponential_over_beta,
            slater),
        "make_fitted_slater failed");

    double max_gem_fd_err = 0.0;
    const auto ci_1e = generativeqc::integrals::build_integrals(ci_orb, true, false);
    const auto ci_1e_p1 =
        generativeqc::integrals::build_integrals(shift_sys(ci_orb, 5, kEcpH), false, false);
    const auto ci_1e_m1 =
        generativeqc::integrals::build_integrals(shift_sys(ci_orb, 5, -kEcpH), false, false);
    const auto ci_1e_p2 =
        generativeqc::integrals::build_integrals(shift_sys(ci_orb, 5, 2.0 * kEcpH), false, false);
    const auto ci_1e_m2 =
        generativeqc::integrals::build_integrals(shift_sys(ci_orb, 5, -2.0 * kEcpH), false, false);
    const std::size_t ci_n = ci_1e.nbf;
    for (std::size_t idx = 0; idx < ci_n * ci_n; ++idx) {
      auto check_fd = [&](const std::vector<double>& d_an, const std::vector<double>& vp1,
                          const std::vector<double>& vm1, const std::vector<double>& vp2,
                          const std::vector<double>& vm2, const char* tag) {
        const double d1 = (vp1[idx] - vm1[idx]) / (2.0 * kEcpH);
        const double d2 = (vp2[idx] - vm2[idx]) / (4.0 * kEcpH);
        const double rich = (4.0 * d1 - d2) / 3.0;
        update_max_finite(max_gem_fd_err, d_an[5 * ci_n * ci_n + idx] - rich, tag);
      };
      check_fd(ci_1e.overlap_derivative, ci_1e_p1.overlap, ci_1e_m1.overlap, ci_1e_p2.overlap,
               ci_1e_m2.overlap, "i-shell S FD");
      check_fd(ci_1e.hcore_derivative, ci_1e_p1.hcore, ci_1e_m1.hcore, ci_1e_p2.hcore,
               ci_1e_m2.hcore, "i-shell T+V FD");
    }

    auto check_df_fd = [&](const generativeqc::integrals::DensityFittingIntegralData& an,
                           const generativeqc::integrals::DensityFittingIntegralData& p1,
                           const generativeqc::integrals::DensityFittingIntegralData& m1,
                           const generativeqc::integrals::DensityFittingIntegralData& p2,
                           const generativeqc::integrals::DensityFittingIntegralData& m2,
                           const char* tag) {
      const std::size_t msz = an.metric.size();
      for (std::size_t idx = 0; idx < msz; ++idx) {
        const double d1 = (p1.metric[idx] - m1.metric[idx]) / (2.0 * kEcpH);
        const double d2 = (p2.metric[idx] - m2.metric[idx]) / (4.0 * kEcpH);
        update_max_finite(max_gem_fd_err,
                          an.metric_derivative[5 * msz + idx] - (4.0 * d1 - d2) / 3.0, tag);
      }
      const std::size_t tsz = an.three_center.size();
      for (std::size_t idx = 0; idx < tsz; ++idx) {
        const double d1 = (p1.three_center[idx] - m1.three_center[idx]) / (2.0 * kEcpH);
        const double d2 = (p2.three_center[idx] - m2.three_center[idx]) / (4.0 * kEcpH);
        update_max_finite(max_gem_fd_err,
                          an.three_center_derivative[5 * tsz + idx] - (4.0 * d1 - d2) / 3.0, tag);
      }
    };
    check_df_fd(
        generativeqc::integrals::build_density_fitting_integrals(ci_orb, ci_aux, true, 0.0),
        generativeqc::integrals::build_density_fitting_integrals(
            shift_sys(ci_orb, 5, kEcpH), shift_sys(ci_aux, 5, kEcpH), false, 0.0),
        generativeqc::integrals::build_density_fitting_integrals(
            shift_sys(ci_orb, 5, -kEcpH), shift_sys(ci_aux, 5, -kEcpH), false, 0.0),
        generativeqc::integrals::build_density_fitting_integrals(
            shift_sys(ci_orb, 5, 2.0 * kEcpH), shift_sys(ci_aux, 5, 2.0 * kEcpH), false, 0.0),
        generativeqc::integrals::build_density_fitting_integrals(
            shift_sys(ci_orb, 5, -2.0 * kEcpH), shift_sys(ci_aux, 5, -2.0 * kEcpH), false, 0.0),
        "i-shell Coulomb 2c/3c FD");
    for (const auto op : {generativeqc::integrals::GeminalProduct::factor,
                          generativeqc::integrals::GeminalProduct::factor_over_distance,
                          generativeqc::integrals::GeminalProduct::product,
                          generativeqc::integrals::GeminalProduct::gradient_product}) {
      check_df_fd(
          generativeqc::integrals::build_f12_density_fitting_integrals(ci_orb, ci_aux, op, slater,
                                                                       slater, true),
          generativeqc::integrals::build_f12_density_fitting_integrals(
              shift_sys(ci_orb, 5, kEcpH), shift_sys(ci_aux, 5, kEcpH), op, slater, slater, false),
          generativeqc::integrals::build_f12_density_fitting_integrals(shift_sys(ci_orb, 5, -kEcpH),
                                                                       shift_sys(ci_aux, 5, -kEcpH),
                                                                       op, slater, slater, false),
          generativeqc::integrals::build_f12_density_fitting_integrals(
              shift_sys(ci_orb, 5, 2.0 * kEcpH), shift_sys(ci_aux, 5, 2.0 * kEcpH), op, slater,
              slater, false),
          generativeqc::integrals::build_f12_density_fitting_integrals(
              shift_sys(ci_orb, 5, -2.0 * kEcpH), shift_sys(ci_aux, 5, -2.0 * kEcpH), op, slater,
              slater, false),
          "i-shell geminal 2c/3c FD");
    }
    require(max_gem_fd_err < 1.0e-8,
            hr.label + " i-shell 1e/Coulomb/4-geminals FD err=" + std::to_string(max_gem_fd_err));

    std::cout << "[PASS] #3602 §1 " << hr.label << " elementwise ECP vs PySCF=" << max_ecp_err
              << ", ECP FD=" << max_ecp_fd_err << ", 1e/DF vs PySCF=" << max_1e_df_err
              << ", i-shell 1e/DF/4-geminals FD=" << max_gem_fd_err;
    if (checked_cuda_ecp) {
      std::cout << ", CUDA_ECP_parity=" << max_cuda_ecp_err << "\n";
    } else {
      std::cout << ", CUDA_ECP_parity=skipped\n";
    }
  }

  // 3. End-to-end RHF (HBr/HI) & UHF (HBr+/HI+) DF-MP2-F12 energies + analytic forces with
  //    h (l=5) and i (l=6) shells in BOTH CABS and MP2Fit, on CPU and CUDA!
  for (const auto& [label, z_heavy, bond] : std::array<std::tuple<std::string, int, double>, 2>{
           {{"HBr(h/i)", 35, 2.673}, {"HI(h/i)", 53, 3.041}}}) {
    for (bool is_uhf : {false, true}) {
      const int charge = is_uhf ? 1 : 0;
      const unsigned mult = is_uhf ? 2U : 1U;
      const std::vector<generativeqc::core::Atom> atoms{{z_heavy, {0.0, 0.0, 0.0}, 0},
                                                        {1, {0.0, 0.0, bond}, 0}};
      const std::vector<generativeqc::core::Shell> obs_sh{
          {0, 0, {{18.5, 0.35}, {6.2, 0.65}}},
          {0, 0, {{2.1, 1.0}}},
          {0, 0, {{0.55, 1.0}}},
          {0, 0, {{0.16, 1.0}}},
          {0, 1, {{12.4, 0.4}, {4.1, 0.6}}},
          {0, 1, {{1.35, 1.0}}},
          {0, 1, {{0.35, 1.0}}},
          {0, 2, {{6.8, 0.45}, {2.1, 0.55}}},
          {0, 2, {{0.62, 1.0}}},
          {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
          {1, 0, {{0.1220, 1.0}}},
          {1, 1, {{0.727, 1.0}}},
      };
      const std::vector<generativeqc::core::Shell> cabs_sh{
          {0, 0, {{4.0, 1.0}}},  {0, 1, {{2.5, 1.0}}},  {0, 2, {{1.4, 1.0}}},
          {0, 5, {{1.35, 1.0}}}, {0, 6, {{1.55, 1.0}}},  // h and i shells on Br/I!
          {1, 0, {{2.6, 1.0}}},  {1, 1, {{1.8, 1.0}}},
      };
      const std::vector<generativeqc::core::Shell> aux_sh{
          {0, 0, {{36.0, 1.0}}}, {0, 0, {{11.0, 1.0}}}, {0, 0, {{3.4, 1.0}}},
          {0, 0, {{1.0, 1.0}}},  {0, 0, {{0.28, 1.0}}}, {0, 1, {{16.0, 1.0}}},
          {0, 1, {{4.8, 1.0}}},  {0, 1, {{1.4, 1.0}}},  {0, 1, {{0.38, 1.0}}},
          {0, 2, {{10.0, 1.0}}}, {0, 2, {{3.0, 1.0}}},  {0, 2, {{0.85, 1.0}}},
          {0, 3, {{4.2, 1.0}}},  {0, 3, {{1.2, 1.0}}},  {0, 5, {{1.8, 1.0}}},
          {0, 6, {{2.1, 1.0}}},  {1, 0, {{14.0, 1.0}}}, {1, 0, {{3.5, 1.0}}},
          {1, 0, {{0.85, 1.0}}}, {1, 0, {{0.22, 1.0}}}, {1, 1, {{2.4, 1.0}}},
          {1, 1, {{0.65, 1.0}}}, {1, 2, {{1.5, 1.0}}},
      };
      auto obs = make_normalized_system(atoms, obs_sh, charge, mult,
                                        generativeqc::core::kSphericalBasis, 4);
      auto cabs = make_normalized_system(atoms, cabs_sh, charge, mult,
                                         generativeqc::core::kSphericalBasis, 6);
      auto aux = make_normalized_system(atoms, aux_sh, charge, mult,
                                        generativeqc::core::kSphericalBasis, 6);
      require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1, label + " attach ECP");
      generativeqc::f12::MolecularDfMp2F12Options opts{};
      opts.slater_beta = 1.0;
      opts.unrestricted = is_uhf;
      // Run full E+F on HBr(ECP10MDF) RHF and HI(ECP28MDF) UHF so both ECPs and both spin
      // channels get complete h/i analytic forces within CI time budgets, while still verifying
      // all 4 (Br/I x RHF/UHF) energy paths on CPU and CUDA.
      const bool run_forces = (z_heavy == 35 && !is_uhf) || (z_heavy == 53 && is_uhf);
      opts.compute_forces = run_forces;
      opts.n_frozen_core = 9;
      const auto cpu_res =
          generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, opts);
      require(std::isfinite(cpu_res.total_energy) && cpu_res.f12_correction_energy < 0.0 &&
                  (!run_forces || cpu_res.total_forces.size() == 6),
              label + " CPU h/i DF-MP2-F12 failed");
      if (run_forces) {
        // Transverse force components must vanish by axial symmetry!
        require(std::abs(cpu_res.total_forces[0]) < 1.0e-11 &&
                    std::abs(cpu_res.total_forces[1]) < 1.0e-11 &&
                    std::abs(cpu_res.total_forces[3]) < 1.0e-11 &&
                    std::abs(cpu_res.total_forces[4]) < 1.0e-11,
                label + " transverse forces must vanish");
        require_near(cpu_res.total_forces[2] + cpu_res.total_forces[5], 0.0, 1.0e-10,
                     label + " translational force sum == 0");
      }
#if GENERATIVEQC_HAS_CUDA
      int dev_count_f12 = 0;
      if (cudaGetDeviceCount(&dev_count_f12) == cudaSuccess && dev_count_f12 > 0) {
        const auto gpu_res =
            generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, opts);
        require_near(gpu_res.total_energy, cpu_res.total_energy, 1.0e-10,
                     label + (is_uhf ? " UHF" : " RHF") + " CUDA E_tot");
        if (run_forces) {
          for (std::size_t c = 0; c < 6; ++c) {
            require_near(gpu_res.total_forces[c], cpu_res.total_forces[c], 1.0e-9,
                         label + (is_uhf ? " UHF" : " RHF") + " CUDA F[" + std::to_string(c) + "]");
          }
        }
      }
#endif
    }
  }

  // 4. Fail-closed checks: C API generativeqc_f12_auxiliary_system_create_v1 (l<=6 OK, l=7
  //    rejected, forbidden as orbital_system) and non-small-core-MDF ECP rejecting l>=4.
  {
    generativeqc_context_descriptor cdesc{};
    cdesc.struct_size = sizeof(cdesc);
    cdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    cdesc.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    generativeqc_context* ctx = nullptr;
    require(
        generativeqc_context_create(&cdesc, &ctx) == GENERATIVEQC_STATUS_SUCCESS && ctx != nullptr,
        "context create failed");
    generativeqc_atom atom{2, 0.0, 0.0, 0.0};
    generativeqc_primitive prim{1.5, 1.0};
    generativeqc_shell sh_i{0, 6, 0, 1};
    generativeqc_shell sh_k{0, 7, 0, 1};
    generativeqc_system_descriptor sdesc{sizeof(sdesc),
                                         GENERATIVEQC_ABI_VERSION,
                                         &atom,
                                         1,
                                         &sh_i,
                                         1,
                                         &prim,
                                         1,
                                         0,
                                         1,
                                         GENERATIVEQC_BASIS_SPHERICAL};
    generativeqc_system* aux_i = nullptr;
    require(generativeqc_f12_auxiliary_system_create_v1(ctx, &sdesc, &aux_i) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                aux_i != nullptr,
            "generativeqc_f12_auxiliary_system_create_v1 must accept l=6 (i)");
    // Passing l=7 must fail closed with NOT_IMPLEMENTED!
    sdesc.shells = &sh_k;
    generativeqc_system* aux_k = nullptr;
    require(generativeqc_f12_auxiliary_system_create_v1(ctx, &sdesc, &aux_k) ==
                    GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
                aux_k == nullptr,
            "generativeqc_f12_auxiliary_system_create_v1 must reject l=7");
    // Passing f12_auxiliary as orbital_system in DF-MP2-F12 v2 must be rejected!
    generativeqc_df_mp2_f12_descriptor_v2 fdesc{};
    fdesc.struct_size = sizeof(fdesc);
    fdesc.abi_version = GENERATIVEQC_ABI_VERSION;
    fdesc.orbital_system = aux_i;
    fdesc.cabs_system = aux_i;
    fdesc.auxiliary_system = aux_i;
    generativeqc_df_mp2_f12_result_v2 fres{};
    fres.struct_size = sizeof(fres);
    fres.abi_version = GENERATIVEQC_ABI_VERSION;
    require(generativeqc_df_mp2_f12_energy_v2(ctx, &fdesc, &fres) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "f12_auxiliary handle must be rejected in orbital_system slot");
    // Passing f12_auxiliary to non-F12 C API endpoints must also be rejected!
    double dummy_buf[4]{};
    require(generativeqc_system_ecp_integrals(ctx, aux_i, 32, 16, 0, dummy_buf, 4) ==
                GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "f12_auxiliary handle must be rejected by generativeqc_system_ecp_integrals");
    require(
        generativeqc_system_position_integrals_cpu_v1(ctx, aux_i, dummy_buf, 4) ==
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
        "f12_auxiliary handle must be rejected by generativeqc_system_position_integrals_cpu_v1");
    generativeqc_fock_spec fock_spec{};
    fock_spec.struct_size = sizeof(fock_spec);
    fock_spec.abi_version = GENERATIVEQC_ABI_VERSION;
    generativeqc_fock_plan* fock_plan = nullptr;
    require(generativeqc_fock_plan_create(ctx, aux_i, nullptr, &fock_spec, nullptr, &fock_plan) ==
                    GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                fock_plan == nullptr,
            "f12_auxiliary handle must be rejected by generativeqc_fock_plan_create");
    generativeqc_system_destroy(aux_i);
    generativeqc_context_destroy(ctx);

    // Non-small-core-MDF ECP with h/i shell must fail closed on CPU (and CUDA if present)!
    auto non_mdf = make_normalized_system({{35, {0.0, 0.0, 0.0}, 0}}, {{0, 5, {{1.5, 1.0}}}}, 0, 1,
                                          generativeqc::core::kSphericalBasis, 6);
    non_mdf.atoms[0].ecp_core = 10;
    non_mdf.ecp_terms.push_back(generativeqc::core::EcpTerm{0U, -1, 2, 1.0, -5.0});
    bool cpu_threw = false;
    try {
      (void)generativeqc::integrals::checked_ecp_integrals(non_mdf, false);
    } catch (const std::invalid_argument&) {
      cpu_threw = true;
    }
    require(cpu_threw, "non-small-core-MDF ECP must reject h/i shells fail-closed on CPU");
  }
  std::cout << "[PASS] #3602 §1 Complete l<=6 (h/i) Br/I ECP + RI-space + RHF/UHF F12 E+F + "
               "fail-closed C API boundaries verified!\n";
}

}  // namespace

int main() {
  try {
    test_3203_counterexample_61_directions();
    test_3203_stretched_h2_stability_and_hessian_fd();
#if GENERATIVEQC_HAS_CUDA
    test_3203_cuda_spherical_g_h_uhf_gradient_fd();
#endif
    test_3204_br_i_ecp_obs_cabs_and_f12();
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
  }
}
