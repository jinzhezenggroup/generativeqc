#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"

namespace {

using namespace generativeqc;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3602_part4_scaling failure: " + message);
  }
}

void require_close(double actual, double expected, double tol, const std::string& label) {
  const double diff = std::abs(actual - expected);
  if (!std::isfinite(actual) || !std::isfinite(expected) || diff > tol) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(12) << "mismatch for " << label
        << ": actual=" << actual << " expected=" << expected << " diff=" << diff << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

double vec_norm(std::span<const double> v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}

// Compact closed-shell H2O or open-shell H2O+ test fixture (OBS, CABS, DF aux).
struct CompactWaterFixture {
  core::System obs;
  core::System cabs;
  core::System df_aux;
};

CompactWaterFixture make_water_fixture(double oh_scale, int charge, int multiplicity) {
  CompactWaterFixture fx;
  const std::vector<core::Atom> atoms = {
      {8, {0.0, 0.0, 0.0}},
      {1, {0.0, 1.430 * oh_scale, 1.107 * oh_scale}},
      {1, {0.0, -1.430 * oh_scale, 1.107 * oh_scale}},
  };
  auto init_sys = [&](core::System& s) {
    s.atoms = atoms;
    s.charge = charge;
    s.multiplicity = multiplicity;
    s.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
  };
  init_sys(fx.obs);
  init_sys(fx.cabs);
  init_sys(fx.df_aux);

  auto add_shell = [](core::System& sys, std::size_t atom_idx, int l,
                      const std::vector<std::pair<double, double>>& prims) {
    core::Shell sh{};
    sh.atom_index = atom_idx;
    sh.angular_momentum = l;
    for (const auto& [exp, coeff] : prims) {
      sh.primitives.push_back(core::Primitive{exp, coeff});
    }
    sys.shells.push_back(std::move(sh));
  };

  // Compact split-valence oxygen + hydrogen OBS.
  add_shell(fx.obs, 0, 0,
            {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}});
  add_shell(fx.obs, 0, 0,
            {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}});
  add_shell(fx.obs, 0, 1,
            {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}});
  add_shell(fx.obs, 0, 2, {{0.85, 1.0}});
  for (std::size_t h = 1; h <= 2; ++h) {
    add_shell(fx.obs, h, 0,
              {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}});
    add_shell(fx.obs, h, 1, {{0.75, 1.0}});
  }

  add_shell(fx.cabs, 0, 0, {{1.8, 1.0}});
  add_shell(fx.cabs, 0, 1, {{1.6, 1.0}});
  add_shell(fx.cabs, 0, 2, {{2.1, 1.0}});
  for (std::size_t h = 1; h <= 2; ++h) {
    add_shell(fx.cabs, h, 0, {{1.2, 1.0}});
    add_shell(fx.cabs, h, 1, {{1.5, 1.0}});
  }

  for (double a : {48.0, 14.0, 4.5, 1.4, 0.45}) add_shell(fx.df_aux, 0, 0, {{a, 1.0}});
  for (double a : {12.0, 3.6, 1.1, 0.35}) add_shell(fx.df_aux, 0, 1, {{a, 1.0}});
  for (double a : {4.2, 1.3, 0.42}) add_shell(fx.df_aux, 0, 2, {{a, 1.0}});
  for (std::size_t h = 1; h <= 2; ++h) {
    for (double a : {9.0, 2.6, 0.75}) add_shell(fx.df_aux, h, 0, {{a, 1.0}});
    for (double a : {3.2, 0.95}) add_shell(fx.df_aux, h, 1, {{a, 1.0}});
  }

  std::string detail;
  require(molecule::validate_and_normalize(fx.obs, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "obs validate failed: " + detail);
  require(molecule::validate_and_normalize(fx.cabs, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "cabs validate failed: " + detail);
  require(molecule::validate_and_normalize(fx.df_aux, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "df_aux validate failed: " + detail);
  return fx;
}

// 1. Exact adjacent 64 MiB CPHF GMRES boundary: dim = 59,887 vs 59,888 at restart = 64 (#3602
// §5.2).
void test_cphf_64mib_boundary_lifted() {
  constexpr std::size_t kLastFittingDim = 59887;
  constexpr std::size_t kFirstExceedingDim = 59888;
  constexpr std::size_t kLegacyDefaultBytes = 64ULL << 20;

  auto make_symmetric_tridiag = [](std::size_t dim) {
    return response::LinearResponseProblem(
        dim,
        [dim](std::span<const double> x, std::span<double> y) {
          for (std::size_t i = 0; i < dim; ++i) {
            const double d = 2.0 + 0.5 * static_cast<double>(i % 17) / 16.0;
            double acc = d * x[i];
            if (i > 0) acc += 0.08 * x[i - 1];
            if (i + 1 < dim) acc += 0.08 * x[i + 1];
            y[i] = acc;
          }
        },
        response::LinearResponseSymmetry::Symmetric);
  };

  // Confirm the exact legacy 64 MiB GMRES boundary at restart = 64.
  {
    response::GmresOptions legacy_opts{};
    legacy_opts.restart = 64;
    legacy_opts.max_iterations = 256;
    require(legacy_opts.max_workspace_bytes == kLegacyDefaultBytes,
            "GmresOptions default max_workspace_bytes must remain 64 MiB for boundary audit");
    const auto p_fit = make_symmetric_tridiag(kLastFittingDim);
    const auto p_over = make_symmetric_tridiag(kFirstExceedingDim);
    const auto plan_fit = response::prepare_response(p_fit, legacy_opts);
    const auto plan_over = response::prepare_response(p_over, legacy_opts);
    require(plan_fit.workspace_bytes <= kLegacyDefaultBytes,
            "dim=59,887 at restart=64 must fit within 64 MiB");
    require(plan_over.workspace_bytes > kLegacyDefaultBytes,
            "dim=59,888 at restart=64 must exceed 64 MiB");

    std::vector<double> rhs_dummy(kFirstExceedingDim, 1.0);
    std::vector<double> diag_dummy(kFirstExceedingDim, 2.0);
    const auto legacy_fail = response::solve_response(plan_over, p_over, rhs_dummy, {}, diag_dummy);
    require(legacy_fail.status == response::GmresStatus::workspace_limit,
            "legacy 64 MiB GMRES must reject dim=59,888 with workspace_limit");
  }

  // Now verify our lifted CPHF solver converges cleanly at dim = 59,888 on BOTH:
  // (a) explicit GMRES branch (use_minres_primary = false, auto-sized workspace > 64 MiB), and
  // (b) primary MINRES branch (use_minres_primary = true, O(9 * dim) workspace).
  const auto problem = make_symmetric_tridiag(kFirstExceedingDim);
  std::vector<double> rhs(kFirstExceedingDim, 0.0);
  std::vector<double> diag(kFirstExceedingDim, 0.0);
  for (std::size_t i = 0; i < kFirstExceedingDim; ++i) {
    diag[i] = 2.0 + 0.5 * static_cast<double>(i % 17) / 16.0;
    rhs[i] = std::sin(0.013 * static_cast<double>(i + 1));
  }
  const double rhs_norm = vec_norm(rhs);

  for (bool use_minres : {false, true}) {
    const auto res = f12::detail::solve_symmetric_cphf_host(problem, diag, rhs, 0, use_minres);
    require(res.converged, std::string("CPHF dim=59,888 did not converge for use_minres=") +
                               (use_minres ? "true" : "false"));
    require(res.used_minres == use_minres, "CPHF solver selected unexpected branch");
    std::vector<double> ax(kFirstExceedingDim, 0.0);
    problem.apply()(res.solution, ax);
    for (std::size_t i = 0; i < kFirstExceedingDim; ++i) ax[i] -= rhs[i];
    const double rel_true_res = vec_norm(ax) / rhs_norm;
    require(rel_true_res <= 1.0e-11, "CPHF dim=59,888 true relative residual exceeded 1e-11: " +
                                         std::to_string(rel_true_res));
  }
  std::cout << "[PASS] CPHF 64 MiB boundary (dim=59,887 vs 59,888) verified and lifted\n";
}

// 2. Lambda convergence at pack_dim = 5,000,000 whose GMRES plan exceeds 1 GiB (#3602 §5.1).
void test_lambda_1gib_ceiling_lifted() {
  constexpr std::size_t kBigDim = 5000000;
  constexpr std::size_t kLegacyLambdaCapBytes = 1024ULL << 20;

  auto make_nonsym_lambda = [](std::size_t dim) {
    return response::LinearResponseProblem(
        dim, [dim](std::span<const double> x, std::span<double> y) {
          for (std::size_t i = 0; i < dim; ++i) {
            const double d = 1.5 + 0.25 * static_cast<double>(i & 7);
            double acc = d * x[i];
            if (i > 0) acc += 0.05 * x[i - 1];
            if (i + 1 < dim) acc -= 0.03 * x[i + 1];
            y[i] = acc;
          }
        });
  };

  const auto big_prob = make_nonsym_lambda(kBigDim);

  // Verify legacy 1 GiB GMRES plan at restart = 8 would exceed 1 GiB and fail with workspace_limit.
  {
    response::GmresOptions legacy_opts{};
    legacy_opts.restart = 8;
    legacy_opts.max_workspace_bytes = kLegacyLambdaCapBytes;
    const auto plan = response::prepare_response(big_prob, legacy_opts);
    require(plan.workspace_bytes > kLegacyLambdaCapBytes,
            "pack_dim=5,000,000 at restart=8 must exceed legacy 1 GiB GMRES cap");
  }

  std::vector<double> rhs(kBigDim, 0.0);
  std::vector<double> diag(kBigDim, 0.0);
  for (std::size_t i = 0; i < kBigDim; ++i) {
    diag[i] = 1.5 + 0.25 * static_cast<double>(i & 7);
    rhs[i] = ((i & 1) == 0 ? 1.0 : -0.5) / static_cast<double>(1 + (i % 97));
  }
  const double rhs_norm = vec_norm(rhs);

  // (a) Budget-scaled DIIS under 512 MiB (half of legacy 1 GiB cap).
  {
    const auto res = f12::detail::solve_lambda_budgeted_diis_or_gmres(
        big_prob, rhs, diag, 512ULL << 20, 40, 1.0e-12, 1.0e-14);
    require(res.converged, "Lambda pack_dim=5e6 (512 MiB DIIS) failed: " + res.status_detail);
    require(!res.used_gmres_fallback, "Lambda pack_dim=5e6 should converge via DIIS");
    require(res.diis_history_depth >= 2, "512 MiB budget should enable DIIS history >= 2");
    std::vector<double> ax(kBigDim, 0.0);
    big_prob.apply()(res.solution, ax);
    for (std::size_t i = 0; i < kBigDim; ++i) ax[i] -= rhs[i];
    const double rel_res = vec_norm(ax) / rhs_norm;
    require(rel_res <= 1.0e-11, "Lambda 5e6 DIIS true residual too large");
  }

  // (b) Tight 180 MiB budget -> graceful DIIS disable (m_diis == 0, 3 vectors = 120 MiB).
  {
    const auto res = f12::detail::solve_lambda_budgeted_diis_or_gmres(
        big_prob, rhs, diag, 180ULL << 20, 60, 1.0e-12, 1.0e-14);
    require(res.converged, "Lambda pack_dim=5e6 (graceful m_diis=0) failed: " + res.status_detail);
    require(res.diis_history_depth == 0, "180 MiB budget must gracefully disable DIIS (m_diis=0)");
    require(!res.used_gmres_fallback, "graceful m_diis=0 should converge without GMRES");
  }

  // (c) Impossibly small explicit budget (64 MiB < 120 MiB core vectors) -> structured refusal.
  {
    const auto res = f12::detail::solve_lambda_budgeted_diis_or_gmres(
        big_prob, rhs, diag, 64ULL << 20, 10, 1.0e-12, 1.0e-14);
    require(!res.converged && res.status_detail == "workspace_limit",
            "explicit budget below 3*dim*8 must return workspace_limit");
  }

  // (d) Strongly skew-coupled operator where Jacobi/DIIS stalls -> budgeted GMRES fallback works.
  {
    constexpr std::size_t kSmall = 32;
    const response::LinearResponseProblem skew_prob(
        kSmall, [kSmall](std::span<const double> x, std::span<double> y) {
          for (std::size_t i = 0; i < kSmall; ++i) {
            double acc = 0.5 * x[i];
            if (i > 0) acc += 2.5 * x[i - 1];
            if (i + 1 < kSmall) acc -= 2.5 * x[i + 1];
            y[i] = acc;
          }
        });
    std::vector<double> srhs(kSmall, 0.0), sdiag(kSmall, 0.5);
    for (std::size_t i = 0; i < kSmall; ++i) srhs[i] = std::cos(0.3 * static_cast<double>(i + 1));
    const auto res = f12::detail::solve_lambda_budgeted_diis_or_gmres(skew_prob, srhs, sdiag, 0, 10,
                                                                      1.0e-12, 1.0e-14);
    require(res.converged && res.used_gmres_fallback,
            "strongly skew operator must converge via budgeted GMRES fallback");
    std::vector<double> ax(kSmall, 0.0);
    skew_prob.apply()(res.solution, ax);
    for (std::size_t i = 0; i < kSmall; ++i) ax[i] -= srhs[i];
    require(vec_norm(ax) / vec_norm(srhs) <= 1.0e-11, "GMRES fallback true residual too large");
  }

  std::cout << "[PASS] Lambda 1 GiB ceiling lifted (pack_dim=5,000,000 DIIS + graceful disable + "
               "GMRES fallback)\n";
}

// 3. Tiled auxiliary rows (host_budget_mib / max_aux_tile_rows) for RHF CCSD-F12b + (T) E+F (#3602
// §5.4).
void test_tiled_ccsd_triples_parity() {
  const auto fx = make_water_fixture(1.0, 0, 1);

  f12::MolecularDfCcsdF12Options opts_untiled{};
  opts_untiled.enable_f12 = true;
  opts_untiled.triples_model = f12::F12TriplesModel::ConventionalT;
  opts_untiled.mp2_f12.compute_forces = true;
  opts_untiled.mp2_f12.n_frozen_core = 1;
  opts_untiled.mp2_f12.slater_beta = 1.0;

  f12::MolecularDfCcsdF12Options opts_tiled = opts_untiled;
  opts_tiled.mp2_f12.max_aux_tile_rows = 8;  // Force multiple correlation auxiliary tiles!

  const auto ref =
      f12::compute_molecular_df_ccsd_f12b_cpu(fx.obs, fx.cabs, fx.df_aux, opts_untiled);
  const auto tiled =
      f12::compute_molecular_df_ccsd_f12b_cpu(fx.obs, fx.cabs, fx.df_aux, opts_tiled);

  require_close(tiled.hf_energy, ref.hf_energy, 1.0e-11, "tiled hf_energy");
  require_close(tiled.cabs_singles_energy, ref.cabs_singles_energy, 1.0e-11, "tiled cabs_singles");
  require_close(tiled.mp2_ordinary_energy, ref.mp2_ordinary_energy, 1.0e-11, "tiled mp2_ord");
  require_close(tiled.mp2_f12_correction_energy, ref.mp2_f12_correction_energy, 1.0e-11,
                "tiled mp2_f12");
  require_close(tiled.delta_ccsd_f12b_energy, ref.delta_ccsd_f12b_energy, 1.0e-11,
                "tiled delta_ccsd_f12b");
  require_close(tiled.triples_energy, ref.triples_energy, 1.0e-11, "tiled triples_energy");
  require_close(tiled.total_energy, ref.total_energy, 1.0e-11, "tiled total_energy");

  require(tiled.total_forces.size() == ref.total_forces.size() && ref.total_forces.size() == 9,
          "expected 9 force components for H2O");
  for (std::size_t c = 0; c < 9; ++c) {
    require_close(tiled.delta_ccsd_f12b_forces[c], ref.delta_ccsd_f12b_forces[c], 1.0e-10,
                  "tiled delta_ccsd_f12b_force[" + std::to_string(c) + "]");
    require_close(tiled.triples_forces[c], ref.triples_forces[c], 1.0e-10,
                  "tiled triples_force[" + std::to_string(c) + "]");
    require_close(tiled.total_forces[c], ref.total_forces[c], 1.0e-10,
                  "tiled total_force[" + std::to_string(c) + "]");
  }
  std::cout << "[PASS] Tiled max_aux_tile_rows=8 RHF CCSD-F12b+(T) E+F matches untiled to <1e-10\n";
}

// 4. Zero-O(OV^3) RHF & UHF CCSD-F12b + (T)/(T+) analytic force FD verification (#3602 §5.3).
void test_zero_ovvv_rhf_uhf_force_fd() {
  constexpr double kStep = 1.0e-4;
  auto check_case = [&](int charge, int mult, f12::F12TriplesModel model, const std::string& tag) {
    const auto fx0 = make_water_fixture(1.0, charge, mult);
    f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = true;
    opts.triples_model = model;
    opts.mp2_f12.compute_forces = true;
    opts.mp2_f12.n_frozen_core = 1;
    opts.mp2_f12.slater_beta = 1.0;
    opts.mp2_f12.unrestricted = (mult != 1);

    const auto r0 = f12::compute_molecular_df_ccsd_f12b_cpu(fx0.obs, fx0.cabs, fx0.df_aux, opts);

    // Perturb oxygen z coordinate (coord index 2).
    auto eval_energy_at_oz = [&](double dz) {
      auto fx = make_water_fixture(1.0, charge, mult);
      fx.obs.atoms[0].position[2] += dz;
      fx.cabs.atoms[0].position[2] += dz;
      fx.df_aux.atoms[0].position[2] += dz;
      auto eopts = opts;
      eopts.mp2_f12.compute_forces = false;
      return f12::compute_molecular_df_ccsd_f12b_cpu(fx.obs, fx.cabs, fx.df_aux, eopts);
    };
    const auto rp = eval_energy_at_oz(+kStep);
    const auto rm = eval_energy_at_oz(-kStep);

    const double fd_cc = -(rp.delta_ccsd_f12b_energy - rm.delta_ccsd_f12b_energy) / (2.0 * kStep);
    const double fd_t = -(rp.triples_energy - rm.triples_energy) / (2.0 * kStep);
    const double fd_tot = -(rp.total_energy - rm.total_energy) / (2.0 * kStep);

    require_close(r0.delta_ccsd_f12b_forces[2], fd_cc, 5.0e-7, tag + " delta_ccsd_f12b_force[Oz]");
    require_close(r0.triples_forces[2], fd_t, 5.0e-7, tag + " triples_force[Oz]");
    require_close(r0.total_forces[2], fd_tot, 5.0e-7, tag + " total_force[Oz]");
    std::cout << "[PASS] Zero-O(OV^3) " << tag << " analytic forces match central FD: |dF_cc|="
              << std::abs(r0.delta_ccsd_f12b_forces[2] - fd_cc)
              << " |dF_t|=" << std::abs(r0.triples_forces[2] - fd_t)
              << " |dF_tot|=" << std::abs(r0.total_forces[2] - fd_tot) << "\n";
  };

  check_case(0, 1, f12::F12TriplesModel::ConventionalT, "RHF H2O CCSD-F12b+(T)");
  check_case(0, 1, f12::F12TriplesModel::TPlus, "RHF H2O CCSD-F12b+(T+)");
  check_case(1, 2, f12::F12TriplesModel::ConventionalT, "UHF H2O+ UCCSD-F12b+(T)");
  check_case(1, 2, f12::F12TriplesModel::TPlus, "UHF H2O+ UCCSD-F12b+(T+)");
}

}  // namespace

int main() {
  try {
    test_cphf_64mib_boundary_lifted();
    test_lambda_1gib_ceiling_lifted();
    test_tiled_ccsd_triples_parity();
    test_zero_ovvv_rhf_uhf_force_fd();
    std::cout << "All test_f12_3602_part4_scaling tests PASSED.\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAILED: " << ex.what() << "\n";
    return 1;
  }
}
