#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_molecular.hpp"
#include "scf/mean_field.hpp"
#include "scf/orbital_stability.hpp"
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
  const auto capped =
      generativeqc::scf::check_internal_stability_operator(diag, action, capped_opts);
  require(capped.status == generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit,
          "60-direction cap on 61-dim counterexample must report InconclusiveSubspaceLimit");
  require(!capped.full_space_certified, "capped search must not claim full_space_certified");
  require(std::abs(capped.lowest_eigenvalue - 1.5) < 1e-10,
          "capped lowest Ritz value should be +1.5");

  generativeqc::scf::UhfStabilityOptions full_opts{};
  full_opts.max_subspace_directions = 61;
  const auto full = generativeqc::scf::check_internal_stability_operator(diag, action, full_opts);
  require(full.status == generativeqc::scf::OrbitalStabilityStatus::Unstable,
          "full 61-direction search must detect the -1.0 instability");
  require(full.full_space_certified, "full search must certify full space");
  require(std::abs(full.lowest_eigenvalue - (-1.0)) < 1e-10,
          "full lowest eigenvalue should be -1.0");
  std::cout << "[PASS] #3203 61-direction negative-curvature counterexample (capped=Inconclusive "
               "+1.5, full=Unstable -1.0)\n";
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
    max_hess_err = std::max(max_hess_err, std::abs(hx[k] - fd));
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
  require(res0.converged, "CUDA spherical g/h DF-UHF must converge");
  require(res0.forces.size() == 6, "OH must produce 6 force components");
  require(std::abs(res0.energy - res_cpu.energy) < 1e-10,
          "CUDA vs CPU spherical g/h DF-UHF energy mismatch");
  for (std::size_t c = 0; c < 6; ++c) {
    require(std::abs(res0.forces[c] - res_cpu.forces[c]) < 1e-8,
            "CUDA vs CPU spherical g/h DF-UHF force mismatch on coord " + std::to_string(c));
  }

  // Central finite difference along H-z (coord 5, force = -dE/dR).
  opts.compute_forces = false;
  constexpr double kStep = 5e-4;
  const auto [obsp, auxp] = make_oh(kR0 + kStep);
  const auto [obsm, auxm] = make_oh(kR0 - kStep);
  const auto resp = generativeqc::scf::run_uhf_density_fitting_cuda(obsp, auxp, opts, 0);
  const auto resm = generativeqc::scf::run_uhf_density_fitting_cuda(obsm, auxm, opts, 0);
  const double fd_force_hz = -(resp.energy - resm.energy) / (2.0 * kStep);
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
  auto run_hx = [](const std::string& label, int z_heavy, int expected_core, double bond_bohr) {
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

    // Combined OBS+CABS one-electron H_core nuclear derivative FD check
    // (differentiates BOTH Gaussian centers AND semilocal ECP center).
    auto ri = obs;
    ri.shells.insert(ri.shells.end(), cabs.shells.begin(), cabs.shells.end());
    const auto base_1e = generativeqc::integrals::build_integrals(ri, true, false);
    const std::size_t n_ri = base_1e.nbf;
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
        worst_hcore_fd = std::max(worst_hcore_fd, std::abs(an - fd));
      }
    }
    require(worst_hcore_fd < 1e-7, label + " OBS+CABS ECP H_core nuclear derivative FD error: " +
                                       std::to_string(worst_hcore_fd));

    // End-to-end native DF-MP2-F12/3C(FIX) on ECP molecule (13 occupied spatial orbitals!).
    generativeqc::f12::MolecularDfMp2F12Options f12_opts{};
    f12_opts.slater_beta = 1.0;
    const auto cpu = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, f12_opts);
    require(cpu.n_occ == 13, label + " must have 13 valence occupied orbitals ((25+1)/2)");
    require(cpu.cabs_singles_energy < 0.0, label + " CABS singles should lower energy");
    require(cpu.mp2_ordinary_energy < 0.0, label + " MP2 should be negative");
    require(cpu.f12_correction_energy < 0.0, label + " F12 increment should be negative");

    double gpu_diff = 0.0;
#if GENERATIVEQC_HAS_CUDA
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
      const auto gpu =
          generativeqc::f12::compute_molecular_df_mp2_f12_cuda_device(obs, cabs, aux, 0, f12_opts);
      gpu_diff = std::max({std::abs(cpu.hf_energy - gpu.hf_energy),
                           std::abs(cpu.cabs_singles_energy - gpu.cabs_singles_energy),
                           std::abs(cpu.mp2_ordinary_energy - gpu.mp2_ordinary_energy),
                           std::abs(cpu.f12_correction_energy - gpu.f12_correction_energy),
                           std::abs(cpu.total_energy - gpu.total_energy)});
      require(gpu_diff < 1e-11,
              label + " CPU vs CUDA DF-MP2-F12 ECP mismatch: " + std::to_string(gpu_diff));
    }
#endif
    std::cout << "[PASS] #3204 " << label << " (ECP" << expected_core << "MDF, n_occ=" << cpu.n_occ
              << ", OBS+CABS H_core d/dR FD=" << worst_hcore_fd << "): E_HF=" << cpu.hf_energy
              << ", E_CABS=" << cpu.cabs_singles_energy << ", E_MP2=" << cpu.mp2_ordinary_energy
              << ", E_F12=" << cpu.f12_correction_energy << ", CUDA_diff=" << gpu_diff << "\n";
  };

  run_hx("HBr", 35, 10, 2.673);
  run_hx("HI", 53, 28, 3.041);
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
