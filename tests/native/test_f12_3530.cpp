#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#include "core/types.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_diis_gram.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_trial_amplitudes.hpp"

namespace {

using generativeqc::f12::detail::use_large_uhf_ccsd_primal;
static_assert(!use_large_uhf_ccsd_primal(4, 3, 97, 98));
static_assert(!use_large_uhf_ccsd_primal(8, 0, 127, 127));
static_assert(use_large_uhf_ccsd_primal(9, 0, 127, 127));
static_assert(use_large_uhf_ccsd_primal(4, 8, 64, 64));
static_assert(use_large_uhf_ccsd_primal(4, 3, 128, 97));
static_assert(use_large_uhf_ccsd_primal(3, 4, 97, 128));

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3530 failure: " + message);
  }
}

void test_rhf_trial_pairs() {
  using generativeqc::f12::detail::project_late_rhf_trial;
  for (std::size_t o : {0, 1, 2, 3}) {
    for (std::size_t v : {0, 1, 2, 5}) {
      std::vector<double> t(o * o * v * v);
      for (std::size_t k = 0; k < t.size(); ++k) t[k] = double(k * k) - 7.0;
      const auto raw = t;
      project_late_rhf_trial(31, o, v, t);
      require(t == raw, "short RHF solve must retain its original trial");
      project_late_rhf_trial(32, o, v, t);
      for (std::size_t p = 0; p < o * v; ++p) {
        for (std::size_t q = 0; q < o * v; ++q) {
          const auto index = [&](std::size_t x, std::size_t y) {
            return (x / v * o + y / v) * v * v + x % v * v + y % v;
          };
          const auto x = index(p, q), y = index(q, p);
          require(t[x] == t[y] && 2 * t[x] == raw[x] + raw[y], "RHF trial pair symmetry");
        }
      }
      const auto once = t;
      project_late_rhf_trial(32, o, v, t);
      require(t == once, "RHF trial projection idempotence");
    }
  }
}

void test_uhf_same_spin_subspace() {
  using generativeqc::f12::detail::project_late_uhf_trial;
  for (std::size_t o : {0, 1, 2, 3, 4}) {
    for (std::size_t v : {0, 1, 2, 5}) {
      std::vector<double> original(o * o * v * v);
      for (std::size_t k = 0; k < original.size(); ++k) {
        original[k] = std::sin(0.39 * (k + 1));
      }
      auto projected = original;
      project_late_uhf_trial(31, o, v, projected);
      require(projected == original, "short UHF solve must retain its original trial");
      project_late_uhf_trial(32, o, v, projected);
      // Independent dense formula, evaluated separately for every permutation.
      for (std::size_t k = 0; k < original.size(); ++k) {
        const auto b = k % v, a = k / v % v, j = k / v / v % o, i = k / v / v / o;
        const auto read = [&](auto m, auto n, auto x, auto y) -> long double {
          return original[m * (o * v * v) + n * (v * v) + x * v + y];
        };
        const long double expected =
            (read(i, j, a, b) + read(j, i, b, a) - read(j, i, a, b) - read(i, j, b, a)) / 4;
        require(std::abs(projected[k] - expected) < 4e-16L, "same-spin projector permutation");
        if (i == j || a == b) require(projected[k] == 0.0, "repeated index in UHF trial");
      }
      const auto once = projected;
      project_late_uhf_trial(32, o, v, projected);
      require(once == projected, "UHF trial projection must be idempotent");
    }
  }
  std::vector<double> extreme(16);
  extreme[5] = extreme[10] = std::numeric_limits<double>::max();
  extreme[6] = extreme[9] = -extreme[5];
  const auto unchanged = extreme;
  project_late_uhf_trial(63, 2, 2, extreme);
  require(extreme == unchanged, "finite antisymmetric trial must not overflow");
  for (std::size_t index : {0, 5, 6, 9, 10, 15}) {
    std::vector<double> bad(16, 0.0);
    bad[index] = std::numeric_limits<double>::quiet_NaN();
    bool rejected = false;
    try {
      project_late_uhf_trial(33, 2, 2, bad);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    require(rejected, "projection must not hide non-finite amplitudes");
  }
  for (std::size_t o : {std::size_t{0}, std::size_t{2}, std::numeric_limits<std::size_t>::max()}) {
    std::vector<double> wrong(1);
    bool rejected = false;
    try {
      project_late_uhf_trial(32, o, 3, wrong);
    } catch (const std::logic_error&) {
      rejected = true;
    }
    require(rejected, "UHF trial shape and overflow checks");
  }
}

void test_diis_gram_against_full_reduction() {
  using generativeqc::f12::detail::DiisGram;
  for (const bool sliding : {false, true}) {
    DiisGram gram;
    std::vector<std::vector<double>> history;
    for (std::size_t it = 0; it < 45; ++it) {
      if (it == 19) {  // discard the mixed-precision warmup
        history.clear();
        gram = {};
      }
      const std::size_t depth = sliding ? DiisGram::capacity : 5;
      if (sliding && history.size() == depth) {
        history.erase(history.begin());
        gram.discard_oldest();
      }
      const auto slot = history.size() < depth ? history.size() : (it % depth);
      if (slot == history.size()) history.emplace_back(19);
      for (std::size_t i = 0; i < 19; ++i) {
        history[slot][i] =
            std::ldexp(static_cast<double>((i + 3) * (it + 1)) - 51.0, -static_cast<int>(it));
      }
      gram.update(history, slot);
      const auto m = history.size(), dim = m + 1;
      std::vector<double> mat(dim * dim, 1.0);
      const double scale = gram.fill_augmented(mat);
      double diag = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
          double expected = 0.0;
          for (std::size_t k = 0; k < 19; ++k) expected += history[i][k] * history[j][k];
          require(mat[i * dim + j] == expected, "stale DIIS cross term");
        }
        diag = std::max(diag, mat[i * dim + i]);
        require(mat[i * dim + m] == -1 && mat[m * dim + i] == -1, "DIIS constraint");
      }
      require(diag == scale && mat.back() == 0.0, "DIIS diagonal or multiplier");
    }
  }
}

void test_anchored_delta_policy() {
  using generativeqc::f12::detail::AnchoredDeltaPolicy;

  // 1. Multi-anchor re-anchoring beyond 4 FP64 steps + mandatory FP64 certification on
  // primal_ready.
  {
    AnchoredDeltaPolicy p{};
    // Early FP64 iterations above entry threshold (5e-3) snapshot best state without enabling
    // delta.
    for (int iter = 0; iter < 6; ++iter) {
      const double res = 2.0e-2 / static_cast<double>(iter + 1);  // drops to 3.33e-3 at iter=5
      const auto obs = p.observe_fp64(res);
      require(obs.snapshot_best && !obs.rollback_to_best, "monotone FP64 snapshots best");
      const bool enabled = p.try_enable_from_fp64(true, res, false);
      if (res >= AnchoredDeltaPolicy::kEntryResidualL2) {
        require(!enabled && !p.active, "above 5e-3 must stay in FP64");
      } else {
        require(enabled && p.active, "late FP64 below 5e-3 must enable multi-anchor delta");
      }
    }
    require(p.active, "delta should be active after iter 5");

    // Run 3 full re-anchor cycles (> 30 delta steps, well past legacy fp64_iters <= 4 cutoff).
    double anchor_res = p.anchor_res_l2;
    for (int cycle = 0; cycle < 3; ++cycle) {
      for (std::size_t step = 0; step < AnchoredDeltaPolicy::kMaxDeltaPerAnchor; ++step) {
        require(p.active, "delta active inside anchor window");
        const double step_res = anchor_res * (0.85 - 0.05 * static_cast<double>(step));
        const auto d_obs = p.observe_delta(-10.0, step_res, false);
        require(d_obs.accepted && !d_obs.rollback_to_best, "bounded delta step accepted");
      }
      require(!p.active && !p.certify_fp64_next, "kMaxDeltaPerAnchor must force FP64 re-anchor");
      const double next_fp64 = anchor_res * 0.25;
      const auto obs = p.observe_fp64(next_fp64);
      require(obs.snapshot_best && !obs.rollback_to_best, "improving FP64 certifies new anchor");
      require(p.try_enable_from_fp64(true, next_fp64, false), "re-anchor must succeed");
      anchor_res = next_fp64;
    }

    // Trigger primal_ready during delta: must deactivate delta and set certify_fp64_next.
    const auto ready_obs = p.observe_delta(-10.0, 1.0e-13, true);
    require(ready_obs.accepted && !ready_obs.rollback_to_best, "primal_ready delta step accepted");
    require(!p.active && p.certify_fp64_next, "primal_ready must demand exact FP64 certification");
    const auto final_obs = p.observe_fp64(1.0e-13);
    require(final_obs.snapshot_best && !p.certify_fp64_next, "exact FP64 clears cert flag");
    require(!p.try_enable_from_fp64(true, 1.0e-13, true), "primal_ready never re-enables delta");
  }

  // 2. Single isolated finite reject preserves DIIS (no rollback); non-finite / 2nd consecutive
  //    reject / FP64 certification blowup triggers rollback + DIIS clear; 3rd disables delta.
  {
    AnchoredDeltaPolicy p{};
    require(p.observe_fp64(1.0e-3).snapshot_best, "initial FP64 snapshot");
    require(p.try_enable_from_fp64(true, 1.0e-3, false), "enable anchor 1");

    // First isolated finite reject (>5x anchor): retry current point in FP64 without wiping DIIS.
    const auto rej1 = p.observe_delta(-5.0, 6.0e-3, false);
    require(!rej1.accepted && !rej1.rollback_to_best,
            "isolated finite reject must preserve DIIS and avoid rollback");
    require(!p.active && p.consecutive_rejects == 1, "reject count increments to 1");
    // Exact FP64 re-evaluation at the current iterate immediately refreshes anchor and re-enables.
    require(p.observe_fp64(8.0e-4).snapshot_best, "in-place FP64 retry improves best");
    require(p.try_enable_from_fp64(true, 8.0e-4, false),
            "delta immediately re-enables on refreshed exact FP64 anchor");

    // Clean delta burst + certified FP64 descent resets consecutive_rejects to 0.
    for (std::size_t s = 0; s < AnchoredDeltaPolicy::kMaxDeltaPerAnchor; ++s) {
      require(p.observe_delta(-5.0, 5.0e-4, false).accepted, "clean delta burst");
    }
    const auto clean_obs = p.observe_fp64(3.0e-4);
    require(clean_obs.snapshot_best && !clean_obs.rollback_to_best, "clean FP64 cert");
    require(p.consecutive_rejects == 0, "certified descent resets consecutive_rejects");

    // Non-finite reject immediately triggers rollback + DIIS clear even on reject #1.
    require(p.try_enable_from_fp64(true, 3.0e-4, false), "enable before non-finite reject");
    const auto nan_rej = p.observe_delta(std::numeric_limits<double>::quiet_NaN(), 1.0e-4, false);
    require(!nan_rej.accepted && nan_rej.rollback_to_best && p.consecutive_rejects == 1,
            "non-finite delta reject must immediately roll back");
    (void)p.observe_fp64(3.0e-4);
    require(!p.try_enable_from_fp64(true, 3.0e-4, false),
            "skip immediate re-enable after rollback");

    // Second consecutive reject (even if finite) must roll back and clear DIIS.
    (void)p.observe_fp64(2.9e-4);
    require(p.try_enable_from_fp64(true, 2.9e-4, false), "enable before reject 2");
    const auto rej2 = p.observe_delta(-5.0, 2.0e-3, false);
    require(!rej2.accepted && rej2.rollback_to_best && p.consecutive_rejects == 2,
            "second consecutive reject must roll back");
    (void)p.observe_fp64(2.9e-4);
    require(!p.try_enable_from_fp64(true, 2.9e-4, false), "post-rollback skip 2");

    // Third consecutive reject via post-delta FP64 certification blowup permanently disables delta.
    (void)p.observe_fp64(2.8e-4);
    require(p.try_enable_from_fp64(true, 2.8e-4, false), "enable before reject 3");
    for (std::size_t s = 0; s < AnchoredDeltaPolicy::kMaxDeltaPerAnchor; ++s) {
      require(p.observe_delta(-5.0, 2.8e-4, false).accepted, "delta stays inside 5x");
    }
    const auto blowup_obs = p.observe_fp64(2.0e-3);  // exact FP64 certification > 5 * 2.8e-4
    require(blowup_obs.rollback_to_best && p.consecutive_rejects == 3 && p.permanently_disabled(),
            "post-delta FP64 blowup triggers rollback and permanent FP64 fallback at 3 rejects");
    (void)p.observe_fp64(2.8e-4);
    require(!p.try_enable_from_fp64(true, 2.8e-4, false), "skip after reject 3");
    (void)p.observe_fp64(1.0e-4);
    require(!p.try_enable_from_fp64(true, 1.0e-4, false),
            "3 consecutive rejects permanently disable FP32-delta");
  }

  {
    using generativeqc::f12::detail::DeviceNonfinite;
    AnchoredDeltaPolicy p{};
    std::size_t fp32 = 0, delta = 0, restores = 0;
    auto restore = [&] { ++restores; };
    for (std::size_t n = 1; n <= 3; ++n) {
      (void)p.observe_fp64(1.e-3);
      require(p.try_enable_from_fp64(true, 1.e-3, false), "enable before flagged trial");
      require(!p.run_device_delta([]() -> bool { throw DeviceNonfinite("injected"); }, restore,
                                  fp32, delta),
              "flagged device trial must retry in FP64");
      require(!p.active && restores == n && fp32 == n && delta == n && p.consecutive_rejects == n,
              "flagged device trial must roll back and consume a rejection");
      (void)p.observe_fp64(1.e-3);
      require(!p.try_enable_from_fp64(true, 1.e-3, false), "do not immediately retry FP32");
    }
    require(p.permanently_disabled() && !p.try_enable_from_fp64(true, 1.e-3, false),
            "three flagged trials must force FP64");
    p = {};
    (void)p.observe_fp64(1.e-3);
    require(p.try_enable_from_fp64(true, 1.e-3, false) &&
                p.run_device_delta([] { return true; }, restore, fp32, delta) &&
                p.observe_delta(-1., 8.e-4, false).accepted,
            "expected one accepted device trial");
    require(!p.run_device_delta([] { return false; }, restore, fp32, delta) && restores == 3 &&
                delta == 3 && fp32 == 3 && p.consecutive_rejects == 0 &&
                p.observe_fp64(6.e-3).rollback_to_best,
            "missing plan after provisional steps must preserve exact certification");
    std::cout << "[PASS] Device delta rollback and exact certification\n";
  }

  // 3. Bounded delta iteration quota: preserves full FP64 max_iterations while capping
  //    fp32_delta_iters strictly below 3 * max_iterations without overflow.
  {
    require(!AnchoredDeltaPolicy::has_delta_budget(0, 0), "zero max_iterations allows no delta");
    require(AnchoredDeltaPolicy::has_delta_budget(0, 100), "delta allowed at 0");
    require(AnchoredDeltaPolicy::has_delta_budget(135, 100),
            "hard frames needing >100 total steps retain delta budget");
    require(AnchoredDeltaPolicy::has_delta_budget(299, 100), "299 < 3*100 allowed");
    require(!AnchoredDeltaPolicy::has_delta_budget(300, 100), "300 >= 3*100 capped");
    require(AnchoredDeltaPolicy::has_delta_budget(1000, std::numeric_limits<std::size_t>::max()),
            "large max_iterations must not overflow");
  }
  std::cout << "[PASS] Multi-anchor FP32-delta refinement & rollback policy verified\n";
}

void test_mixed_precision_lambda_ir() {
  using generativeqc::f12::detail::accept_anchored_delta;
  using generativeqc::f12::detail::solve_lambda_mixed_precision_ir;
  using generativeqc::response::LinearResponseProblem;

  // 1. Verify anchored-delta rejection guard.
  require(accept_anchored_delta(-1.25, 0.0, 0.0), "zero anchor accepts zero residual");
  require(accept_anchored_delta(-1.25, 5.0e-4, 1.0e-4), "exact 5x anchor boundary accepted");
  require(!accept_anchored_delta(-1.25, 5.0001e-4, 1.0e-4), "above 5x anchor rejected");
  require(!accept_anchored_delta(std::numeric_limits<double>::quiet_NaN(), 1.0e-6, 1.0e-4),
          "nonfinite energy rejected");
  require(!accept_anchored_delta(-1.25, std::numeric_limits<double>::infinity(), 1.0e-4),
          "nonfinite residual rejected");

  // 2. Build a nonsymmetric diagonally-dominant-plus-coupling 32x32 linear system.
  constexpr std::size_t n = 32;
  std::vector<double> mat(n * n, 0.0);
  std::vector<double> diag(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    diag[i] = 1.2 + 0.17 * static_cast<double>(i);
    mat[i * n + i] = diag[i];
    for (std::size_t j = 0; j < n; ++j) {
      if (i == j) continue;
      const double dist = static_cast<double>(i > j ? i - j : j - i);
      const double sign = ((i + 2 * j) % 2 == 0) ? 1.0 : -1.0;
      mat[i * n + j] = sign * 0.08 / (dist + 1.0) + (i < j ? 0.015 : -0.01) / (dist + 2.0);
    }
  }
  const auto exact_apply = [&](std::span<const double> x, std::span<double> y) {
    for (std::size_t i = 0; i < n; ++i) {
      double s = 0.0;
      for (std::size_t j = 0; j < n; ++j) s += mat[i * n + j] * x[j];
      y[i] = s;
    }
  };
  const auto fp32_apply = [&](std::span<const double> x, std::span<double> y) -> bool {
    for (std::size_t i = 0; i < n; ++i) {
      float s = 0.0f;
      for (std::size_t j = 0; j < n; ++j) {
        s += static_cast<float>(mat[i * n + j]) * static_cast<float>(x[j]);
      }
      y[i] = static_cast<double>(s);
    }
    return true;
  };
  const LinearResponseProblem exact_prob(n, exact_apply);

  auto verify_true_residual = [&](std::span<const double> sol, std::span<const double> rhs,
                                  double rel_tol, double abs_tol, const std::string& tag) {
    std::vector<double> ax(n, 0.0);
    exact_apply(sol, ax);
    double rsq = 0.0, bsq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = ax[i] - rhs[i];
      rsq += d * d;
      bsq += rhs[i] * rhs[i];
    }
    const double rn = std::sqrt(rsq);
    const double bn = std::sqrt(bsq);
    require(std::isfinite(rn) && rn <= abs_tol + rel_tol * bn,
            tag + " exact FP64 residual check failed");
  };

  // 2a. Normal scale RHS: certifies in <= 4 exact FP64 outer evals.
  std::vector<double> rhs(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) rhs[i] = std::sin(0.7 * static_cast<double>(i + 1));
  {
    const auto res = solve_lambda_mixed_precision_ir(exact_prob, fp32_apply, rhs, diag, 0);
    require(res.converged, "normal-scale mixed-precision IR must converge");
    require(res.used_mixed_precision_ir && res.status_detail == "converged_ir_fp32",
            "normal-scale IR should certify via FP32 defect correction");
    require(res.iterations <= 4, "normal-scale IR should need <= 4 exact FP64 calls");
    verify_true_residual(res.solution, rhs, 1.0e-12, 1.0e-14, "normal-scale IR");
  }

  // 2b. Tiny RHS (1e-10 and 1e-25) where unnormalized FP32 would degrade/underflow.
  for (double scale : {1.0e-10, 1.0e-25}) {
    std::vector<double> tiny_rhs(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) tiny_rhs[i] = scale * rhs[i];
    const double abs_t = (scale < 1.0e-14) ? 0.0 : 1.0e-14;
    const auto res = solve_lambda_mixed_precision_ir(exact_prob, fp32_apply, tiny_rhs, diag, 0, 100,
                                                     1.0e-12, abs_t);
    require(res.converged && res.used_mixed_precision_ir && res.iterations <= 4,
            "normalized tiny-RHS IR must converge without FP32 underflow");
    verify_true_residual(res.solution, tiny_rhs, 1.0e-12, abs_t, "tiny-RHS IR");
  }

  // 2c. Lossless fallbacks: budget/oom refusal (false), NaN output, and non-contracting approx.
  {
    const auto res_refuse = solve_lambda_mixed_precision_ir(
        exact_prob, [](std::span<const double>, std::span<double>) { return false; }, rhs, diag, 0);
    require(res_refuse.converged, "refused FP32 approx must fall back cleanly to FP64");
    verify_true_residual(res_refuse.solution, rhs, 1.0e-12, 1.0e-14, "refusal fallback");
  }
  {
    const auto res_nan = solve_lambda_mixed_precision_ir(
        exact_prob,
        [](std::span<const double>, std::span<double> y) {
          std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN());
          return true;
        },
        rhs, diag, 0);
    require(res_nan.converged, "NaN FP32 approx must fall back cleanly to FP64");
    verify_true_residual(res_nan.solution, rhs, 1.0e-12, 1.0e-14, "NaN fallback");
  }
  {
    const auto res_bad = solve_lambda_mixed_precision_ir(
        exact_prob,
        [&](std::span<const double> x, std::span<double> y) {
          for (std::size_t i = 0; i < n; ++i) y[i] = 0.05 * diag[i] * x[i];
          return true;
        },
        rhs, diag, 0);
    require(res_bad.converged, "non-contracting approx must fall back cleanly to FP64");
    verify_true_residual(res_bad.solution, rhs, 1.0e-12, 1.0e-14, "non-contracting fallback");
  }
  std::cout << "[PASS] Mixed-precision Lambda defect-correction IR & fallback tests verified\n";
}

#if GENERATIVEQC_HAS_CUDA

std::vector<double> uhf_vjp_values(std::size_t size, std::size_t offset) {
  std::vector<double> values(size);
  for (std::size_t i = 0; i < size; ++i) {
    values[i] = (static_cast<double>((37 * i + 19 * offset) % 53) - 26.0) / 512.0;
  }
  return values;
}

std::vector<double> uhf_lambda_same_spin_seed(std::size_t o, std::size_t v, std::size_t offset) {
  std::vector<double> seed(o * o * v * v, 0.0);
  const auto index = [=](std::size_t i, std::size_t j, std::size_t a, std::size_t b) {
    return ((i * o + j) * v + a) * v + b;
  };
  const auto packed = uhf_vjp_values(seed.size(), offset);
  for (std::size_t i = 0; i < o; ++i) {
    for (std::size_t j = i + 1; j < o; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = a + 1; b < v; ++b) {
          const double x = packed[index(i, j, a, b)];
          seed[index(i, j, a, b)] = seed[index(j, i, b, a)] = x;
          seed[index(i, j, b, a)] = seed[index(j, i, a, b)] = -x;
        }
      }
    }
  }
  return seed;
}

void require_uhf_vjp_close(const std::string& label, std::span<const std::vector<double>> reference,
                           std::span<const std::vector<double>> actual) {
  require(actual.size() == reference.size(), label + " block count");
  for (std::size_t block = 0; block < reference.size(); ++block) {
    require(actual[block].size() == reference[block].size(), label + " block shape");
    for (std::size_t i = 0; i < reference[block].size(); ++i) {
      const double want = reference[block][i];
      const double got = actual[block][i];
      const double tolerance = 1.0e-11 * std::max(1.0, std::abs(want));
      if (!std::isfinite(want) || !std::isfinite(got) || std::abs(got - want) > tolerance) {
        std::cerr << std::setprecision(17) << "Expected " << want << ", got " << got << '\n';
        require(false, label + " block " + std::to_string(block) + " entry " + std::to_string(i));
      }
    }
  }
}

std::size_t test_uhf_packed_lambda_cuda_case(const std::string& label, std::size_t oa,
                                             std::size_t ob, std::size_t va, std::size_t vb,
                                             std::size_t q, bool expect_less_work,
                                             bool check_parameter_vjp = false,
                                             std::size_t memory_budget = 0) {
  using G = generativeqc::f12::detail::UccsdIntegralsView;
  using BG = generativeqc::f12::detail::UccsdIntegralCotangentsView;
  using Amplitudes = std::array<std::vector<double>, 5>;

  struct Block {
    std::span<const double> G::* integral;
    std::span<double> BG::* cotangent;
    std::size_t size;
  };
  const std::array blocks{
      Block{&G::foo_a, &BG::bar_foo_a, oa * oa},
      Block{&G::fov_a, &BG::bar_fov_a, oa * va},
      Block{&G::fvv_a, &BG::bar_fvv_a, va * va},
      Block{&G::foo_b, &BG::bar_foo_b, ob * ob},
      Block{&G::fov_b, &BG::bar_fov_b, ob * vb},
      Block{&G::fvv_b, &BG::bar_fvv_b, vb * vb},
      Block{&G::goooo_aa, &BG::bar_goooo_aa, oa * oa * oa * oa},
      Block{&G::goooo_ab, &BG::bar_goooo_ab, oa * ob * oa * ob},
      Block{&G::goooo_bb, &BG::bar_goooo_bb, ob * ob * ob * ob},
      Block{&G::gooov_aa, &BG::bar_gooov_aa, oa * oa * oa * va},
      Block{&G::gooov_ab, &BG::bar_gooov_ab, oa * ob * oa * vb},
      Block{&G::gooov_ba, &BG::bar_gooov_ba, ob * oa * ob * va},
      Block{&G::gooov_bb, &BG::bar_gooov_bb, ob * ob * ob * vb},
      Block{&G::goovv_aa, &BG::bar_goovv_aa, oa * oa * va * va},
      Block{&G::goovv_ab, &BG::bar_goovv_ab, oa * ob * va * vb},
      Block{&G::goovv_bb, &BG::bar_goovv_bb, ob * ob * vb * vb},
      Block{&G::govov_aa, &BG::bar_govov_aa, oa * va * oa * va},
      Block{&G::govov_ab, &BG::bar_govov_ab, oa * vb * oa * vb},
      Block{&G::govov_ba, &BG::bar_govov_ba, ob * va * ob * va},
      Block{&G::govov_bb, &BG::bar_govov_bb, ob * vb * ob * vb},
      Block{&G::ba_ov, &BG::bar_ba_ov, q * oa * va},
      Block{&G::ba_vv, &BG::bar_ba_vv, q * va * va},
      Block{&G::bb_ov, &BG::bar_bb_ov, q * ob * vb},
      Block{&G::bb_vv, &BG::bar_bb_vv, q * vb * vb},
  };
  std::vector<std::vector<double>> integrals(blocks.size());
  G g{.oa = oa, .ob = ob, .va = va, .vb = vb, .n_aux = q};
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    integrals[i] = uhf_vjp_values(blocks[i].size, i);
    g.*blocks[i].integral = integrals[i];
  }

  const std::array sizes{oa * va, ob * vb, oa * oa * va * va, oa * ob * va * vb, ob * ob * vb * vb};
  Amplitudes amplitudes, full_seed;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    amplitudes[i] = uhf_vjp_values(sizes[i], i + 3);
    full_seed[i] = uhf_vjp_values(sizes[i], i + 9);
  }
  auto lambda_seed = full_seed;
  lambda_seed[2] = uhf_lambda_same_spin_seed(oa, va, 17);
  lambda_seed[4] = uhf_lambda_same_spin_seed(ob, vb, 23);

  generativeqc::f12::detail::UhfCcsdCudaEngine engine(0, g, memory_budget);
  struct Result {
    Amplitudes bar_t;
    std::vector<std::vector<double>> bar_g;
    std::size_t work = 0;
  };
  const auto vjp = [&](const Amplitudes& seed, bool packed_lambda, bool parameters = false,
                       double energy_seed = 1.0, double initial = 0.0,
                       bool parameters_only = false) {
    Result result;
    if (parameters_only) {
      for (auto& block : result.bar_t) block.assign(1, -3.5);
    }
    BG bg{};
    if (parameters) {
      result.bar_g.resize(blocks.size());
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        result.bar_g[i].resize(blocks[i].size, initial);
        bg.*blocks[i].cotangent = result.bar_g[i];
      }
    }
    engine.eval_residual_vjp(
        amplitudes[0], amplitudes[1], amplitudes[2], amplitudes[3], amplitudes[4],
        parameters ? energy_seed : 0.0, seed[0], seed[1], seed[2], seed[3], seed[4], 3,
        result.bar_t[0], result.bar_t[1], result.bar_t[2], result.bar_t[3], result.bar_t[4],
        parameters ? &bg : nullptr, result.work, packed_lambda, parameters_only);
    return result;
  };

  const auto compare_integral_pullback = [&](const Amplitudes& seed, bool hoisted,
                                             bool report = false) {
    const auto slim = vjp(seed, false, true, 0.0, -0.125, true);
    const auto both = vjp(seed, false, true, 0.0, -0.125);
    for (const auto& block : slim.bar_t) require(block.empty(), label + " stale amplitude output");
    require_uhf_vjp_close(label + " integral-only pullback", both.bar_g, slim.bar_g);
    require(hoisted ? slim.work < both.work : slim.work == both.work,
            label + " unexpected integral-only VJP work");
    if (report) {
      std::cout << "[PASS] UHF parameter-only CUDA VJP, work " << slim.work << " vs " << both.work
                << '\n';
    }
  };
  if (check_parameter_vjp) {
    // Start on a cold engine, then make the residual path build its own cache.
    // Linearity isolates the energy term from two full (nonzero residual) VJPs.
    Amplitudes zero_seed;
    for (std::size_t i = 0; i < sizes.size(); ++i) zero_seed[i].assign(sizes[i], 0.0);
    constexpr double weight = -0.625, initial = 0.25;
    const auto energy = vjp(zero_seed, false, true, weight, initial);
    for (int invalid = 0; invalid < 3; ++invalid) {
      bool rejected = false;
      try {
        (void)vjp(full_seed, invalid == 1, invalid != 0, invalid == 2 ? 1.0 : 0.0, 0.0, true);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, label + " accepted incompatible integral-only arguments");
    }
    compare_integral_pullback(full_seed, true, /*report=*/true);
    compare_integral_pullback(lambda_seed, true);
    amplitudes[0][0] += 0.125;
    compare_integral_pullback(lambda_seed, true);
    amplitudes[0][0] -= 0.125;
    const auto residual = vjp(full_seed, false, true, 0.0);
    auto difference = vjp(full_seed, false, true, weight, initial);
    require(energy.work < residual.work && residual.work == difference.work,
            label + " exact zero residual did not save contraction work");
    const auto subtract = [](auto& dst, const auto& rhs) {
      for (std::size_t i = 0; i < dst.size(); ++i) {
        for (std::size_t j = 0; j < dst[i].size(); ++j) dst[i][j] -= rhs[i][j];
      }
    };
    subtract(difference.bar_t, residual.bar_t);
    subtract(difference.bar_g, residual.bar_g);
    require_uhf_vjp_close(label + " energy amplitude VJP", difference.bar_t, energy.bar_t);
    require_uhf_vjp_close(label + " energy integral VJP", difference.bar_g, energy.bar_g);
    const auto warm = vjp(zero_seed, false, true, weight, initial);
    require_uhf_vjp_close(label + " cached energy VJP", energy.bar_t, warm.bar_t);
    require_uhf_vjp_close(label + " cached integral VJP", energy.bar_g, warm.bar_g);
    for (auto& block : zero_seed) {
      block.back() = 1.0e-20;
      require(vjp(zero_seed, false, true).work == residual.work,
              label + " small nonzero residual was dropped");
      block.back() = 0.0;
    }
    std::cout << "[PASS] UHF energy seed CUDA VJP and residual linearity, work " << energy.work
              << " vs " << residual.work << '\n';
  }

  if (memory_budget == 1 || q == 0) compare_integral_pullback(full_seed, false);
  if (q > 0 && !expect_less_work && memory_budget == 0) {
    compare_integral_pullback(lambda_seed, true);
  }
  const auto general_before = vjp(full_seed, false);
  const auto reference = vjp(lambda_seed, false);
  const auto packed = vjp(lambda_seed, true);
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    require(reference.bar_t[i].size() == sizes[i], label + " VJP amplitude shape");
  }
  require_uhf_vjp_close(label + " amplitude VJP", reference.bar_t, packed.bar_t);
  require(expect_less_work ? packed.work < reference.work : packed.work == reference.work,
          label + " packed Lambda VJP contraction work differs from expected path");
  const auto general_after = vjp(full_seed, false);
  require_uhf_vjp_close(label + " subsequent general VJP", general_before.bar_t,
                        general_after.bar_t);

  if (check_parameter_vjp) {
    const auto general = vjp(lambda_seed, false, true);
    const auto flagged = vjp(lambda_seed, true, true);
    require(general.work == flagged.work, label + " parameter VJP selected the Lambda-only path");
    require_uhf_vjp_close(label + " parameter VJP amplitudes", general.bar_t, flagged.bar_t);
    require_uhf_vjp_close(label + " integral cotangents", general.bar_g, flagged.bar_g);

    // Check all four spin sectors with the ordinary and occupied-weighted seeds.
    using Pass = generativeqc::f12::detail::UhfTriplesPass;
    struct TripleResult {
      Result adjoint;
      double energy{};
      std::array<double, 4> sectors{}, counts{};
      std::vector<double> occ_a, occ_b;
    };
    const std::vector<double> eo_a(oa, -0.8), eo_b(ob, -0.6), ev_a(va, 0.3), ev_b(vb, 0.7);
    const auto triples = [&](Pass pass, bool weighted) {
      TripleResult out;
      Result& r = out.adjoint;
      BG bg{};
      r.bar_g.resize(blocks.size());
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        r.bar_g[i].assign(blocks[i].size, 0.0);
        bg.*blocks[i].cotangent = r.bar_g[i];
      }
      for (std::size_t i = 0; i < sizes.size(); ++i) r.bar_t[i].assign(sizes[i], 0.0);
      const auto wa = weighted ? uhf_vjp_values(oa, 13) : std::vector<double>{};
      const auto wb = weighted ? uhf_vjp_values(ob, 19) : std::vector<double>{};
      engine.eval_triples(eo_a, ev_a, eo_b, ev_b, amplitudes[0], amplitudes[1], amplitudes[2],
                          amplitudes[3], amplitudes[4], g.fov_a, g.fov_b, pass, wa, wb, out.energy,
                          out.sectors, out.counts, out.occ_a, out.occ_b, &r.bar_t[0], &r.bar_t[1],
                          &r.bar_t[2], &r.bar_t[3], &r.bar_t[4], &bg, r.work);
      return out;
    };
    for (const bool weighted : {false, true}) {
      const auto reverse = triples(Pass::WeightedAdjoint, weighted);
      const auto forward = triples(Pass::Energy, weighted);
      const auto both = triples(Pass::EnergyAndWeightedAdjoint, weighted);
      require(
          forward.counts == both.counts && reverse.counts == both.counts &&
              std::all_of(both.counts.begin(), both.counts.end(), [](double n) { return n > 0; }),
          label + " triples spin sector coverage");
      require(std::isfinite(both.energy) && both.energy != 0.0 && forward.energy == both.energy &&
                  forward.sectors == both.sectors && forward.occ_a == both.occ_a &&
                  forward.occ_b == both.occ_b && reverse.energy == 0.0,
              label + " split triples energies");
      require_uhf_vjp_close(label + " triples amplitudes", both.adjoint.bar_t,
                            reverse.adjoint.bar_t);
      require_uhf_vjp_close(label + " triples integrals", both.adjoint.bar_g,
                            reverse.adjoint.bar_g);
      require(
          forward.adjoint.work > 0 && reverse.adjoint.work > 0 &&
              both.adjoint.work == reverse.adjoint.work &&
              both.adjoint.work < forward.adjoint.work + reverse.adjoint.work,
          label + " single-pass EnergyAndWeightedAdjoint must eliminate duplicated primal work");
    }

    // Verify full-cache, partial-slot cache, and zero-cache fallback UHF (T) parity across all 4
    // sectors.
    const std::size_t approx_res_bytes =
        (g.foo_a.size() + g.fov_a.size() + g.fvv_a.size() + g.foo_b.size() + g.fov_b.size() +
         g.fvv_b.size() + g.goooo_aa.size() + g.goooo_bb.size() + g.goooo_ab.size() +
         g.gooov_aa.size() + g.gooov_bb.size() + g.gooov_ab.size() + g.gooov_ba.size() +
         g.goovv_aa.size() + g.goovv_bb.size() + g.goovv_ab.size() + g.govov_aa.size() +
         g.govov_bb.size() + g.govov_ab.size() + g.govov_ba.size() + g.ba_ov.size() +
         g.ba_vv.size() + g.bb_ov.size() + g.bb_vv.size()) *
        sizeof(double);
    const std::size_t vmax_t = std::max(va, vb);
    const std::size_t partial_budget =
        approx_res_bytes + (12 * vmax_t * vmax_t * vmax_t + 65536) * sizeof(double);
    const auto ref_tri = triples(Pass::EnergyAndWeightedAdjoint, true);
    for (const std::size_t b_cap : {partial_budget, std::size_t{1}}) {
      generativeqc::f12::detail::UhfCcsdCudaEngine b_engine(0, g, b_cap);
      TripleResult out;
      Result& r = out.adjoint;
      BG bg{};
      r.bar_g.resize(blocks.size());
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        r.bar_g[i].assign(blocks[i].size, 0.0);
        bg.*blocks[i].cotangent = r.bar_g[i];
      }
      for (std::size_t i = 0; i < sizes.size(); ++i) r.bar_t[i].assign(sizes[i], 0.0);
      const auto wa = uhf_vjp_values(oa, 13);
      const auto wb = uhf_vjp_values(ob, 19);
      b_engine.eval_triples(eo_a, ev_a, eo_b, ev_b, amplitudes[0], amplitudes[1], amplitudes[2],
                            amplitudes[3], amplitudes[4], g.fov_a, g.fov_b,
                            Pass::EnergyAndWeightedAdjoint, wa, wb, out.energy, out.sectors,
                            out.counts, out.occ_a, out.occ_b, &r.bar_t[0], &r.bar_t[1], &r.bar_t[2],
                            &r.bar_t[3], &r.bar_t[4], &bg, r.work);
      require(std::abs(out.energy - ref_tri.energy) < 1.0e-12,
              label + " budgeted UHF (T) energy parity");
      require_uhf_vjp_close(label + " budgeted UHF (T) amplitudes", ref_tri.adjoint.bar_t,
                            out.adjoint.bar_t);
      require_uhf_vjp_close(label + " budgeted UHF (T) integrals", ref_tri.adjoint.bar_g,
                            out.adjoint.bar_g);
    }
  }
  return reference.work - packed.work;
}

// Enforce the physical RHF DF-CCSD integral symmetries declared in the AOT TensorSpecs
// (symmetric Fock/DF blocks, 8-fold oooo, 4-fold oovv, (2,3) ovoo, (01<->23) ovov, (3210) ovvo).
void symmetrize_rhf_test_integrals(std::size_t o, std::size_t v, std::size_t n_aux,
                                   std::vector<double>& foo, std::vector<double>& fvv,
                                   std::vector<double>& oooo, std::vector<double>& oovv,
                                   std::vector<double>& ovoo, std::vector<double>& ovov,
                                   std::vector<double>& ovvo, std::vector<double>& b_oo,
                                   std::vector<double>& b_vv) {
  const std::size_t oo = o * o, ov = o * v, vv = v * v;
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i + 1; j < o; ++j) {
      const double s = 0.5 * (foo[i * o + j] + foo[j * o + i]);
      foo[i * o + j] = foo[j * o + i] = s;
    }
  for (std::size_t a = 0; a < v; ++a)
    for (std::size_t b = a + 1; b < v; ++b) {
      const double s = 0.5 * (fvv[a * v + b] + fvv[b * v + a]);
      fvv[a * v + b] = fvv[b * v + a] = s;
    }
  for (std::size_t q = 0; q < n_aux; ++q) {
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = i + 1; j < o; ++j) {
        const double s = 0.5 * (b_oo[q * oo + i * o + j] + b_oo[q * oo + j * o + i]);
        b_oo[q * oo + i * o + j] = b_oo[q * oo + j * o + i] = s;
      }
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = a + 1; b < v; ++b) {
        const double s = 0.5 * (b_vv[q * vv + a * v + b] + b_vv[q * vv + b * v + a]);
        b_vv[q * vv + a * v + b] = b_vv[q * vv + b * v + a] = s;
      }
  }
  {
    const auto orig = oooo;
    auto idx = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
      return ((i * o + j) * o + k) * o + l;
    };
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t k = 0; k < o; ++k)
          for (std::size_t l = 0; l < o; ++l) {
            oooo[idx(i, j, k, l)] =
                0.125 * (orig[idx(i, j, k, l)] + orig[idx(j, i, k, l)] + orig[idx(i, j, l, k)] +
                         orig[idx(j, i, l, k)] + orig[idx(k, l, i, j)] + orig[idx(l, k, i, j)] +
                         orig[idx(k, l, j, i)] + orig[idx(l, k, j, i)]);
          }
  }
  {
    const auto orig = oovv;
    auto idx = [&](std::size_t i, std::size_t j, std::size_t a, std::size_t b) {
      return ((i * o + j) * v + a) * v + b;
    };
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            oovv[idx(i, j, a, b)] = 0.25 * (orig[idx(i, j, a, b)] + orig[idx(j, i, a, b)] +
                                            orig[idx(i, j, b, a)] + orig[idx(j, i, b, a)]);
          }
  }
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t k = j + 1; k < o; ++k) {
          const std::size_t p1 = ((i * v + a) * o + j) * o + k;
          const std::size_t p2 = ((i * v + a) * o + k) * o + j;
          const double s = 0.5 * (ovoo[p1] + ovoo[p2]);
          ovoo[p1] = ovoo[p2] = s;
        }
  for (std::size_t ia = 0; ia < ov; ++ia)
    for (std::size_t jb = ia + 1; jb < ov; ++jb) {
      const double s = 0.5 * (ovov[ia * ov + jb] + ovov[jb * ov + ia]);
      ovov[ia * ov + jb] = ovov[jb * ov + ia] = s;
    }
  {
    const auto orig = ovvo;
    auto idx = [&](std::size_t i, std::size_t a, std::size_t b, std::size_t j) {
      return ((i * v + a) * v + b) * o + j;
    };
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b)
          for (std::size_t j = 0; j < o; ++j) {
            ovvo[idx(i, a, b, j)] = 0.5 * (orig[idx(i, a, b, j)] + orig[idx(j, b, a, i)]);
          }
  }
}

void test_rhf_lambda_fp32_cuda() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) return;

  constexpr std::size_t o = 3, v = 8, n_aux = 12;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
  auto foo = uhf_vjp_values(oo, 1);
  const auto fov = uhf_vjp_values(ov, 2);
  auto fvv = uhf_vjp_values(vv, 3);
  auto oooo = uhf_vjp_values(oo * oo, 4);
  auto oovv_int = uhf_vjp_values(oovv, 5);
  auto ovoo = uhf_vjp_values(ov * oo, 6);
  auto ovov = uhf_vjp_values(ov * ov, 7);
  auto ovvo = uhf_vjp_values(ov * ov, 8);
  auto b_oo = uhf_vjp_values(n_aux * oo, 9);
  const auto b_ov = uhf_vjp_values(n_aux * ov, 10);
  auto b_vv = uhf_vjp_values(n_aux * vv, 11);
  symmetrize_rhf_test_integrals(o, v, n_aux, foo, fvv, oooo, oovv_int, ovoo, ovov, ovvo, b_oo,
                                b_vv);
  const auto t1 = uhf_vjp_values(ov, 12);
  auto t2 = uhf_vjp_values(oovv, 13);
  const auto bar_r1 = uhf_vjp_values(ov, 14);
  auto bar_r2 = uhf_vjp_values(oovv, 15);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b) {
          const std::size_t ij = (i * o + j) * vv + a * v + b;
          const std::size_t ji = (j * o + i) * vv + b * v + a;
          t2[ji] = t2[ij];
          bar_r2[ji] = bar_r2[ij];
        }

  generativeqc::f12::detail::RccsdDfIntegralsView g{};
  g.n_occ = o;
  g.n_vir = v;
  g.n_aux = n_aux;
  g.foo = foo;
  g.fov = fov;
  g.fvv = fvv;
  g.oooo = oooo;
  g.oovv = oovv_int;
  g.ovoo = ovoo;
  g.ovov = ovov;
  g.ovvo = ovvo;
  g.b_oo = b_oo;
  g.b_ov = b_ov;
  g.b_vv = b_vv;

  generativeqc::f12::detail::RhfCcsdCudaEngine engine(0, g, 0);
  std::vector<double> bt1_ref(ov, 0.0), bt2_ref(oovv, 0.0);
  std::vector<double> bt1_f32(ov, 0.0), bt2_f32(oovv, 0.0);
  std::size_t work_ref = 0, work_f32 = 0;
  const std::vector<std::size_t> act_occ = {0, 1, 2};
  generativeqc::tensor::CpuLinalgPlan plan{};
  engine.eval_residual_vjp(t1, t2, 0.0, bar_r1, bar_r2, bt1_ref, bt2_ref, nullptr, act_occ, o,
                           o + v, o + v, plan, work_ref);
  const bool ok =
      engine.eval_residual_vjp_fp32(t1, t2, bar_r1, bar_r2, bt1_f32, bt2_f32, work_f32, false);
  require(ok, "RHF FP32 Lambda VJP must succeed on unbounded budget");
  double diff_sq = 0.0, ref_sq = 0.0;
  for (std::size_t k = 0; k < ov; ++k) {
    const double d = bt1_f32[k] - bt1_ref[k];
    diff_sq += d * d;
    ref_sq += bt1_ref[k] * bt1_ref[k];
  }
  for (std::size_t k = 0; k < oovv; ++k) {
    const double d = bt2_f32[k] - bt2_ref[k];
    diff_sq += d * d;
    ref_sq += bt2_ref[k] * bt2_ref[k];
  }
  const double rel_err = std::sqrt(diff_sq) / std::max(1.0, std::sqrt(ref_sq));
  require(std::isfinite(rel_err) && rel_err < 1.0e-5,
          "RHF FP32 Lambda VJP relative error vs FP64 exceeded 1e-5");
  engine.release_lambda_fp32_cache();

  // Verify coupled amplitude+parameter VJP (with short_q/pair_q active) and parameter-only VJP
  // (empty amplitude spans) produce bit-consistent integral cotangents while skipping redundant amp
  // work.
  {
    generativeqc::f12::MolecularF12RiCotangents cot_both(o, o + v, n_aux);
    generativeqc::f12::MolecularF12RiCotangents cot_param(o, o + v, n_aux);
    cot_both.bar_b_mo_corr.assign(n_aux * (o + v) * (o + v), 0.0);
    cot_param.bar_b_mo_corr.assign(n_aux * (o + v) * (o + v), 0.0);
    std::vector<double> bt1_both(ov, 0.0), bt2_both(oovv, 0.0);
    std::size_t work_both = 0, work_param = 0;
    engine.eval_residual_vjp(t1, t2, 0.0, bar_r1, bar_r2, bt1_both, bt2_both, &cot_both, act_occ, o,
                             o + v, o + v, plan, work_both);
    engine.eval_residual_vjp(t1, t2, 0.0, bar_r1, bar_r2, {}, {}, &cot_param, act_occ, o, o + v,
                             o + v, plan, work_param);
    for (std::size_t k = 0; k < ov; ++k) {
      require(std::abs(bt1_both[k] - bt1_ref[k]) < 1.0e-12, "RHF param+amp VJP bar_t1 parity");
    }
    for (std::size_t k = 0; k < oovv; ++k) {
      require(std::abs(bt2_both[k] - bt2_ref[k]) < 1.0e-12, "RHF param+amp VJP bar_t2 parity");
    }
    for (std::size_t k = 0; k < cot_both.bar_fock.size(); ++k) {
      require(std::abs(cot_both.bar_fock[k] - cot_param.bar_fock[k]) < 1.0e-13,
              "RHF param-only VJP bar_fock parity");
    }
    for (std::size_t k = 0; k < cot_both.bar_b_mo_corr.size(); ++k) {
      require(std::abs(cot_both.bar_b_mo_corr[k] - cot_param.bar_b_mo_corr[k]) < 1.0e-13,
              "RHF param-only VJP bar_b_mo_corr parity");
    }
    require(work_param > 0 && work_param < work_both,
            "RHF param-only VJP must skip redundant amplitude VJP work");
  }

  // Tight device budget must refuse FP32 gracefully without poisoning exact FP64 VJP.
  const std::size_t tiny_budget =
      (foo.size() + fov.size() + fvv.size() + oooo.size() + oovv_int.size() + ovoo.size() +
       ovov.size() + ovvo.size() + b_oo.size() + b_ov.size() + b_vv.size() + 64) *
      sizeof(double);
  generativeqc::f12::detail::RhfCcsdCudaEngine tight_engine(0, g, tiny_budget);
  const bool ok_tight = tight_engine.eval_residual_vjp_fp32(t1, t2, bar_r1, bar_r2, bt1_f32,
                                                            bt2_f32, work_f32, false);
  require(!ok_tight,
          "RHF FP32 Lambda VJP must refuse when device_memory_budget_bytes is too small");
  std::cout << "[PASS] RHF FP32 Lambda CUDA VJP parity (rel_err=" << rel_err
            << ") & budget guard verified\n";
}

// Parity regression: hoisted zero-transpose symmetric D05_vv_ladder RHF VJP vs legacy
// pair_q_amp_vjp / tiled_fac_vjp on medium-sized tensors (FP64 < 1e-13, FP32 < 1e-6, param_vjp <
// 1e-13).
void test_rhf_hoisted_vjp_parity_cuda() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) return;

  constexpr std::size_t o = 5, v = 18, n_aux = 24;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
  auto foo = uhf_vjp_values(oo, 31);
  const auto fov = uhf_vjp_values(ov, 32);
  auto fvv = uhf_vjp_values(vv, 33);
  auto oooo = uhf_vjp_values(oo * oo, 34);
  auto oovv_int = uhf_vjp_values(oovv, 35);
  auto ovoo = uhf_vjp_values(ov * oo, 36);
  auto ovov = uhf_vjp_values(ov * ov, 37);
  auto ovvo = uhf_vjp_values(ov * ov, 38);
  auto b_oo = uhf_vjp_values(n_aux * oo, 39);
  const auto b_ov = uhf_vjp_values(n_aux * ov, 40);
  auto b_vv = uhf_vjp_values(n_aux * vv, 41);
  symmetrize_rhf_test_integrals(o, v, n_aux, foo, fvv, oooo, oovv_int, ovoo, ovov, ovvo, b_oo,
                                b_vv);
  const auto t1 = uhf_vjp_values(ov, 42);
  auto t2 = uhf_vjp_values(oovv, 43);
  const auto bar_r1 = uhf_vjp_values(ov, 44);
  auto bar_r2 = uhf_vjp_values(oovv, 45);
  const auto bar_r1_b = uhf_vjp_values(ov, 46);
  auto bar_r2_b = uhf_vjp_values(oovv, 47);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b) {
          const std::size_t ij = (i * o + j) * vv + a * v + b;
          const std::size_t ji = (j * o + i) * vv + b * v + a;
          t2[ji] = t2[ij];
          bar_r2[ji] = bar_r2[ij];
          bar_r2_b[ji] = bar_r2_b[ij];
        }

  generativeqc::f12::detail::RccsdDfIntegralsView g{};
  g.n_occ = o;
  g.n_vir = v;
  g.n_aux = n_aux;
  g.foo = foo;
  g.fov = fov;
  g.fvv = fvv;
  g.oooo = oooo;
  g.oovv = oovv_int;
  g.ovoo = ovoo;
  g.ovov = ovov;
  g.ovvo = ovvo;
  g.b_oo = b_oo;
  g.b_ov = b_ov;
  g.b_vv = b_vv;

  generativeqc::f12::detail::RhfCcsdCudaEngine engine(0, g, 0);
  const std::vector<std::size_t> act_occ = {0, 1, 2, 3, 4};
  generativeqc::tensor::CpuLinalgPlan plan{};

  // 1. FP64 amplitude VJP: hoisted vs legacy pair_q_amp_vjp (cold + warm T-cache hit).
  std::vector<double> bt1_leg(ov, 0.0), bt2_leg(oovv, 0.0);
  std::vector<double> bt1_hst(ov, 0.0), bt2_hst(oovv, 0.0);
  std::size_t work_leg = 0, work_hst = 0;
  engine.eval_residual_vjp(t1, t2, 0.0, bar_r1, bar_r2, bt1_leg, bt2_leg, nullptr, act_occ, o,
                           o + v, o + v, plan, work_leg, /*allow_hoisted=*/false);
  engine.eval_residual_vjp(t1, t2, 0.0, bar_r1, bar_r2, bt1_hst, bt2_hst, nullptr, act_occ, o,
                           o + v, o + v, plan, work_hst, /*allow_hoisted=*/true);

  auto max_rel_err = [](const std::vector<double>& a, const std::vector<double>& b) {
    double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
      const double d = a[k] - b[k];
      max_abs = std::max(max_abs, std::abs(d));
      diff_sq += d * d;
      ref_sq += b[k] * b[k];
    }
    return std::pair<double, double>{max_abs,
                                     std::sqrt(diff_sq) / std::max(1.0, std::sqrt(ref_sq))};
  };
  const auto [e1_abs, e1_rel] = max_rel_err(bt1_hst, bt1_leg);
  const auto [e2_abs, e2_rel] = max_rel_err(bt2_hst, bt2_leg);
  require(e1_abs < 1.0e-13 && e1_rel < 1.0e-13,
          "hoisted RHF FP64 VJP bar_t1 parity vs pair_q_amp_vjp exceeded 1e-13");
  require(e2_abs < 1.0e-13 && e2_rel < 1.0e-13,
          "hoisted RHF FP64 VJP bar_t2 parity vs pair_q_amp_vjp exceeded 1e-13");

  // Warm T-cache hit on a second cotangent vector (bar_r1_b, bar_r2_b) with non-zero bar_energy:
  std::vector<double> bt1_leg_b(ov, 0.0), bt2_leg_b(oovv, 0.0);
  std::vector<double> bt1_hst_b(ov, 0.0), bt2_hst_b(oovv, 0.0);
  std::size_t work_leg_b = 0, work_hst_b = 0;
  engine.eval_residual_vjp(t1, t2, 1.0, bar_r1_b, bar_r2_b, bt1_hst_b, bt2_hst_b, nullptr, act_occ,
                           o, o + v, o + v, plan, work_hst_b, /*allow_hoisted=*/true);
  engine.eval_residual_vjp(t1, t2, 1.0, bar_r1_b, bar_r2_b, bt1_leg_b, bt2_leg_b, nullptr, act_occ,
                           o, o + v, o + v, plan, work_leg_b, /*allow_hoisted=*/false);
  const auto [e1b_abs, e1b_rel] = max_rel_err(bt1_hst_b, bt1_leg_b);
  const auto [e2b_abs, e2b_rel] = max_rel_err(bt2_hst_b, bt2_leg_b);
  require(e1b_abs < 1.0e-13 && e1b_rel < 1.0e-13 && e2b_abs < 1.0e-13 && e2b_rel < 1.0e-13,
          "warm-cache hoisted RHF FP64 VJP parity exceeded 1e-13");
  require(work_hst_b < work_leg_b,
          "hoisted RHF FP64 VJP must perform strictly less contraction work than legacy pair_q");

  // 2. FP32 hoisted VJP (cold + reuse_t_cache=true) vs FP64 legacy reference (< 1e-6).
  std::vector<double> bt1_f32(ov, 0.0), bt2_f32(oovv, 0.0);
  std::vector<double> bt1_f32_b(ov, 0.0), bt2_f32_b(oovv, 0.0);
  std::size_t work_f32 = 0, work_f32_b = 0;
  require(engine.eval_residual_vjp_fp32(t1, t2, bar_r1, bar_r2, bt1_f32, bt2_f32, work_f32,
                                        /*reuse_t_cache=*/false, /*allow_hoisted=*/true),
          "hoisted RHF FP32 VJP cold call must succeed");
  require(engine.eval_residual_vjp_fp32(t1, t2, bar_r1_b, bar_r2_b, bt1_f32_b, bt2_f32_b,
                                        work_f32_b, /*reuse_t_cache=*/true, /*allow_hoisted=*/true),
          "hoisted RHF FP32 VJP warm-cache call must succeed");
  const auto [f1_abs, f1_rel] = max_rel_err(bt1_f32, bt1_leg);
  const auto [f2_abs, f2_rel] = max_rel_err(bt2_f32, bt2_leg);
  require(f1_rel < 1.0e-6 && f2_rel < 1.0e-6 && f1_abs < 1.0e-5 && f2_abs < 1.0e-5,
          "hoisted RHF FP32 VJP error vs FP64 exceeded 1e-6 relative");
  engine.release_lambda_fp32_cache();

  // 3. Coupled amp+param VJP & param-only VJP: hoisted vs legacy tiled_fac_vjp (< 1e-13).
  generativeqc::f12::MolecularF12RiCotangents cot_leg(o, o + v, n_aux);
  generativeqc::f12::MolecularF12RiCotangents cot_hst_both(o, o + v, n_aux);
  generativeqc::f12::MolecularF12RiCotangents cot_hst_param(o, o + v, n_aux);
  cot_leg.bar_b_mo_corr.assign(n_aux * (o + v) * (o + v), 0.0);
  cot_hst_both.bar_b_mo_corr.assign(n_aux * (o + v) * (o + v), 0.0);
  cot_hst_param.bar_b_mo_corr.assign(n_aux * (o + v) * (o + v), 0.0);
  std::vector<double> bt1_pb_leg(ov, 0.0), bt2_pb_leg(oovv, 0.0);
  std::vector<double> bt1_pb_hst(ov, 0.0), bt2_pb_hst(oovv, 0.0);
  std::size_t w_pl = 0, w_ph = 0, w_pp = 0;
  engine.eval_residual_vjp(t1, t2, 1.0, bar_r1, bar_r2, bt1_pb_leg, bt2_pb_leg, &cot_leg, act_occ,
                           o, o + v, o + v, plan, w_pl, /*allow_hoisted=*/false);
  engine.eval_residual_vjp(t1, t2, 1.0, bar_r1, bar_r2, bt1_pb_hst, bt2_pb_hst, &cot_hst_both,
                           act_occ, o, o + v, o + v, plan, w_ph, /*allow_hoisted=*/true);
  engine.eval_residual_vjp(t1, t2, 1.0, bar_r1, bar_r2, {}, {}, &cot_hst_param, act_occ, o, o + v,
                           o + v, plan, w_pp, /*allow_hoisted=*/true);

  const auto [pb1_abs, pb1_rel] = max_rel_err(bt1_pb_hst, bt1_pb_leg);
  const auto [pb2_abs, pb2_rel] = max_rel_err(bt2_pb_hst, bt2_pb_leg);
  const auto [pf_abs, pf_rel] = max_rel_err(cot_hst_both.bar_fock, cot_leg.bar_fock);
  const auto [pb_abs, pb_rel] = max_rel_err(cot_hst_both.bar_b_mo_corr, cot_leg.bar_b_mo_corr);
  const auto [pp_abs, pp_rel] = max_rel_err(cot_hst_param.bar_b_mo_corr, cot_leg.bar_b_mo_corr);
  require(pb1_abs < 1.0e-13 && pb1_rel < 1.0e-13 && pb2_abs < 1.0e-13 && pb2_rel < 1.0e-13,
          "hoisted RHF param+amp VJP amplitude parity exceeded 1e-13");
  require(pf_abs < 1.0e-13 && pf_rel < 1.0e-13 && pb_abs < 1.0e-13 && pb_rel < 1.0e-13 &&
              pp_abs < 1.0e-13 && pp_rel < 1.0e-13,
          "hoisted RHF param_vjp cotangent parity vs legacy tiled_fac_vjp exceeded 1e-13");

  std::cout << "[PASS] RHF hoisted zero-transpose symmetric D05_vv_ladder VJP parity verified"
            << " (f64_max=" << std::max(e1_abs, e2_abs) << ", f32_rel=" << std::max(f1_rel, f2_rel)
            << ", param_max=" << std::max({pf_abs, pb_abs, pp_abs}) << ", work_ratio="
            << static_cast<double>(work_leg_b) /
                   std::max<double>(1.0, static_cast<double>(work_hst_b))
            << "x)\n";
}

void test_uhf_lambda_fp32_cuda() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) return;

  constexpr std::size_t oa = 3, ob = 2, va = 8, vb = 7, q = 12;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;

  const auto foo_a = uhf_vjp_values(oa * oa, 1), fov_a = uhf_vjp_values(oa * va, 2),
             fvv_a = uhf_vjp_values(va * va, 3);
  const auto foo_b = uhf_vjp_values(ob * ob, 4), fov_b = uhf_vjp_values(ob * vb, 5),
             fvv_b = uhf_vjp_values(vb * vb, 6);
  const auto goooo_aa = uhf_vjp_values(oa * oa * oa * oa, 7),
             goooo_bb = uhf_vjp_values(ob * ob * ob * ob, 8),
             goooo_ab = uhf_vjp_values(oa * ob * oa * ob, 9);
  const auto gooov_aa = uhf_vjp_values(oa * oa * oa * va, 10),
             gooov_bb = uhf_vjp_values(ob * ob * ob * vb, 11),
             gooov_ab = uhf_vjp_values(oa * ob * oa * vb, 12),
             gooov_ba = uhf_vjp_values(ob * oa * ob * va, 13);
  const auto goovv_aa = uhf_vjp_values(s2aa, 14), goovv_bb = uhf_vjp_values(s2bb, 15),
             goovv_ab = uhf_vjp_values(s2ab, 16);
  const auto govov_aa = uhf_vjp_values(oa * va * oa * va, 17),
             govov_bb = uhf_vjp_values(ob * vb * ob * vb, 18),
             govov_ab = uhf_vjp_values(oa * vb * oa * vb, 19),
             govov_ba = uhf_vjp_values(ob * va * ob * va, 20);
  const auto ba_ov = uhf_vjp_values(q * s1a, 21), ba_vv = uhf_vjp_values(q * va * va, 22),
             bb_ov = uhf_vjp_values(q * s1b, 23), bb_vv = uhf_vjp_values(q * vb * vb, 24);

  const auto t1a = uhf_vjp_values(s1a, 25), t1b = uhf_vjp_values(s1b, 26);
  const auto t2aa = uhf_lambda_same_spin_seed(oa, va, 27);
  const auto t2ab = uhf_vjp_values(s2ab, 28);
  const auto t2bb = uhf_lambda_same_spin_seed(ob, vb, 29);

  const auto br1a = uhf_vjp_values(s1a, 30), br1b = uhf_vjp_values(s1b, 31);
  const auto br2aa = uhf_lambda_same_spin_seed(oa, va, 32);
  const auto br2ab = uhf_vjp_values(s2ab, 33);
  const auto br2bb = uhf_lambda_same_spin_seed(ob, vb, 34);

  generativeqc::f12::detail::UccsdIntegralsView g{};
  g.oa = oa;
  g.ob = ob;
  g.va = va;
  g.vb = vb;
  g.n_aux = q;
  g.foo_a = foo_a;
  g.fov_a = fov_a;
  g.fvv_a = fvv_a;
  g.foo_b = foo_b;
  g.fov_b = fov_b;
  g.fvv_b = fvv_b;
  g.goooo_aa = goooo_aa;
  g.goooo_bb = goooo_bb;
  g.goooo_ab = goooo_ab;
  g.gooov_aa = gooov_aa;
  g.gooov_bb = gooov_bb;
  g.gooov_ab = gooov_ab;
  g.gooov_ba = gooov_ba;
  g.goovv_aa = goovv_aa;
  g.goovv_bb = goovv_bb;
  g.goovv_ab = goovv_ab;
  g.govov_aa = govov_aa;
  g.govov_bb = govov_bb;
  g.govov_ab = govov_ab;
  g.govov_ba = govov_ba;
  g.ba_ov = ba_ov;
  g.ba_vv = ba_vv;
  g.bb_ov = bb_ov;
  g.bb_vv = bb_vv;

  generativeqc::f12::detail::UhfCcsdCudaEngine engine(0, g, 0);
  std::vector<double> r1a, r1b, r2aa, r2ab, r2bb;
  std::vector<double> f1a, f1b, f2aa, f2ab, f2bb;
  std::size_t w64 = 0, w32 = 0;
  engine.eval_residual_vjp(t1a, t1b, t2aa, t2ab, t2bb, 0.0, br1a, br1b, br2aa, br2ab, br2bb, 8, r1a,
                           r1b, r2aa, r2ab, r2bb, nullptr, w64, /*packed_lambda=*/true);
  const bool ok = engine.eval_residual_vjp_fp32(t1a, t1b, t2aa, t2ab, t2bb, br1a, br1b, br2aa,
                                                br2ab, br2bb, f1a, f1b, f2aa, f2ab, f2bb, w32,
                                                /*packed_lambda=*/true);
  require(ok, "UHF FP32 Lambda VJP must succeed on unbounded budget");
  double diff_sq = 0.0, ref_sq = 0.0;
  auto acc = [&](const std::vector<double>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), "UHF FP32 VJP output block shape");
    for (std::size_t k = 0; k < a.size(); ++k) {
      const double d = a[k] - b[k];
      diff_sq += d * d;
      ref_sq += b[k] * b[k];
    }
  };
  acc(f1a, r1a);
  acc(f1b, r1b);
  acc(f2aa, r2aa);
  acc(f2ab, r2ab);
  acc(f2bb, r2bb);
  const double rel_err = std::sqrt(diff_sq) / std::max(1.0, std::sqrt(ref_sq));
  require(std::isfinite(rel_err) && rel_err < 1.0e-5,
          "UHF FP32 Lambda VJP relative error vs FP64 exceeded 1e-5");
  engine.release_lambda_fp32_cache();

  // Tight device budget must refuse FP32 gracefully.
  generativeqc::f12::detail::UhfCcsdCudaEngine tight_engine(0, g, 1024);
  const bool ok_tight = tight_engine.eval_residual_vjp_fp32(
      t1a, t1b, t2aa, t2ab, t2bb, br1a, br1b, br2aa, br2ab, br2bb, f1a, f1b, f2aa, f2ab, f2bb, w32,
      /*packed_lambda=*/true);
  require(!ok_tight, "UHF FP32 Lambda VJP must refuse on tiny budget");
  std::cout << "[PASS] UHF FP32 Lambda CUDA VJP parity (rel_err=" << rel_err
            << ") & budget guard verified\n";
}

void test_rhf_and_uhf_delta_anchored_tiny_step_cuda() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) return;

  // 1. RHF delta_anchored tiny-step (||dt||_inf ~ 1e-5) vs exact FP64 residual parity.
  // Exercises production v >= 32, n_aux >= 48 path and guards against O(1e-7) C_fp32(t)
  // cancellation.
  {
    constexpr std::size_t o = 4, v = 32, n_aux = 48;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const auto foo = uhf_vjp_values(oo, 101);
    const auto fov = uhf_vjp_values(ov, 102);
    const auto fvv = uhf_vjp_values(vv, 103);
    const auto oooo = uhf_vjp_values(oo * oo, 104);
    const auto oovv_int = uhf_vjp_values(oovv, 105);
    const auto ovoo = uhf_vjp_values(ov * oo, 106);
    const auto ovov = uhf_vjp_values(ov * ov, 107);
    const auto ovvo = uhf_vjp_values(ov * ov, 108);
    const auto b_oo = uhf_vjp_values(n_aux * oo, 109);
    const auto b_ov = uhf_vjp_values(n_aux * ov, 110);
    const auto b_vv = uhf_vjp_values(n_aux * vv, 111);

    auto t1_0 = uhf_vjp_values(ov, 112);
    auto t2_0 = uhf_vjp_values(oovv, 113);
    auto dt1_raw = uhf_vjp_values(ov, 114);
    auto dt2_raw = uhf_vjp_values(oovv, 115);
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = i; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t ij = (i * o + j) * vv + a * v + b;
            const std::size_t ji = (j * o + i) * vv + b * v + a;
            t2_0[ji] = t2_0[ij];
            dt2_raw[ji] = dt2_raw[ij];
          }
    double dt_raw_sq = 0.0;
    for (double x : dt1_raw) dt_raw_sq += x * x;
    for (double x : dt2_raw) dt_raw_sq += x * x;
    const double dt_raw_norm = std::sqrt(dt_raw_sq);

    generativeqc::f12::detail::RccsdDfIntegralsView g{};
    g.n_occ = o;
    g.n_vir = v;
    g.n_aux = n_aux;
    g.foo = foo;
    g.fov = fov;
    g.fvv = fvv;
    g.oooo = oooo;
    g.oovv = oovv_int;
    g.ovoo = ovoo;
    g.ovov = ovov;
    g.ovvo = ovvo;
    g.b_oo = b_oo;
    g.b_ov = b_ov;
    g.b_vv = b_vv;

    generativeqc::f12::detail::RhfCcsdCudaEngine eng_delta(0, g, 0);
    generativeqc::f12::detail::RhfCcsdCudaEngine eng_ref(0, g, 0);
    double e0 = 0.0;
    std::vector<double> r1_0, r2_0;
    std::size_t w = 0;
    eng_delta.eval_residuals(t1_0, t2_0, e0, r1_0, r2_0, w);

    auto eval_step = [&](double target_dt_l2, double& dl2_out, double& dinf_out) {
      const double sc = target_dt_l2 / dt_raw_norm;
      std::vector<double> t1_s(ov), t2_s(oovv);
      for (std::size_t k = 0; k < ov; ++k) t1_s[k] = t1_0[k] + sc * dt1_raw[k];
      for (std::size_t k = 0; k < oovv; ++k) t2_s[k] = t2_0[k] + sc * dt2_raw[k];
      double e_d = 0.0, e_ref = 0.0;
      std::vector<double> r1_d, r2_d, r1_ref, r2_ref;
      const bool ok = eng_delta.eval_residuals_fp32_delta_anchored(t1_s, t2_s, e_d, r1_d, r2_d, w);
      require(ok, "RHF delta_anchored must execute on v=32, n_aux=48");
      eng_ref.eval_residuals(t1_s, t2_s, e_ref, r1_ref, r2_ref, w);
      require(std::abs(e_d - e_ref) < 1.0e-13, "RHF delta_anchored energy mismatch vs FP64");
      double d2 = 0.0, dinf = 0.0;
      for (std::size_t k = 0; k < ov; ++k) {
        const double d = std::abs(r1_d[k] - r1_ref[k]);
        d2 += d * d;
        dinf = std::max(dinf, d);
      }
      for (std::size_t k = 0; k < oovv; ++k) {
        const double d = std::abs(r2_d[k] - r2_ref[k]);
        d2 += d * d;
        dinf = std::max(dinf, d);
      }
      dl2_out = std::sqrt(d2);
      dinf_out = dinf;
    };
    double l2_1e3 = 0.0, inf_1e3 = 0.0, l2_1e5 = 0.0, inf_1e5 = 0.0;
    eval_step(1.0e-3, l2_1e3, inf_1e3);
    eval_step(1.0e-5, l2_1e5, inf_1e5);
    require(std::isfinite(l2_1e5) && l2_1e5 < 1.0e-11 && inf_1e5 < 1.0e-12,
            "RHF delta_anchored ||dt||_2=1e-5 residual error exceeded 1e-11 (l2=" +
                std::to_string(l2_1e5) + ", max=" + std::to_string(inf_1e5) + ")");
    require(l2_1e5 < 0.05 * l2_1e3,
            "RHF delta_anchored error failed to contract linearly with ||dt|| (l2_1e3=" +
                std::to_string(l2_1e3) + ", l2_1e5=" + std::to_string(l2_1e5) + ")");

    // Replace a used anchor, including the T1-dependent cross terms. The next trial
    // must track the new exact point even when all output buffers have been reused.
    for (double& x : t1_0) x *= -0.5;
    for (double& x : t2_0) x *= 0.5;
    std::fill(r1_0.begin(), r1_0.end(), std::numeric_limits<double>::quiet_NaN());
    std::fill(r2_0.begin(), r2_0.end(), std::numeric_limits<double>::quiet_NaN());
    eng_delta.eval_residuals(t1_0, t2_0, e0, r1_0, r2_0, w);
    double e_refreshed = 0.0;
    std::vector<double> r1_refreshed, r2_refreshed;
    eng_ref.eval_residuals(t1_0, t2_0, e_refreshed, r1_refreshed, r2_refreshed, w);
    require(e0 == e_refreshed && r1_0 == r1_refreshed && r2_0 == r2_refreshed,
            "RHF refreshed FP64 residual must overwrite all previous outputs");
    double refresh_l2 = 0.0, refresh_inf = 0.0;
    eval_step(1.0e-5, refresh_l2, refresh_inf);
    require(refresh_l2 < 1.0e-11 && refresh_inf < 1.0e-12,
            "RHF delta trial lost accuracy after anchor refresh");
    eng_delta.release_fp32_cache();
    require(!eng_delta.eval_residuals_fp32_delta_anchored(t1_0, t2_0, e0, r1_0, r2_0, w),
            "RHF released anchor must be unavailable");
    require(e0 == e_refreshed && r1_0 == r1_refreshed && r2_0 == r2_refreshed,
            "RHF unavailable delta must leave exact outputs intact");
    std::cout << "[PASS] RHF delta_anchored linear contraction vs FP64 (||dt||=1e-3 l2=" << l2_1e3
              << ", ||dt||=1e-5 l2=" << l2_1e5 << " < 1e-11, max=" << inf_1e5 << ")\n";
  }

  // 2. UHF delta_anchored tiny-step (||dt||_2 = 1e-5) vs exact FP64 residual parity.
  // oa=6, ob=6 (oa*ob=36 >= 32 -> use_large_uhf_ccsd_primal=true), va=vb=32, n_aux=48.
  {
    constexpr std::size_t oa = 6, ob = 6, va = 32, vb = 32, q = 48;
    const std::size_t s1a = oa * va, s1b = ob * vb;
    const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;

    const auto foo_a = uhf_vjp_values(oa * oa, 201), fov_a = uhf_vjp_values(s1a, 202),
               fvv_a = uhf_vjp_values(va * va, 203);
    const auto foo_b = uhf_vjp_values(ob * ob, 204), fov_b = uhf_vjp_values(s1b, 205),
               fvv_b = uhf_vjp_values(vb * vb, 206);
    const auto goooo_aa = uhf_vjp_values(oa * oa * oa * oa, 207),
               goooo_bb = uhf_vjp_values(ob * ob * ob * ob, 208),
               goooo_ab = uhf_vjp_values(oa * ob * oa * ob, 209);
    const auto gooov_aa = uhf_vjp_values(oa * oa * oa * va, 210),
               gooov_bb = uhf_vjp_values(ob * ob * ob * vb, 211),
               gooov_ab = uhf_vjp_values(oa * ob * oa * vb, 212),
               gooov_ba = uhf_vjp_values(ob * oa * ob * va, 213);
    const auto goovv_aa = uhf_vjp_values(s2aa, 214), goovv_bb = uhf_vjp_values(s2bb, 215),
               goovv_ab = uhf_vjp_values(s2ab, 216);
    const auto govov_aa = uhf_vjp_values(oa * va * oa * va, 217),
               govov_bb = uhf_vjp_values(ob * vb * ob * vb, 218),
               govov_ab = uhf_vjp_values(oa * vb * oa * vb, 219),
               govov_ba = uhf_vjp_values(ob * va * ob * va, 220);
    const auto ba_ov = uhf_vjp_values(q * s1a, 221), ba_vv = uhf_vjp_values(q * va * va, 222),
               bb_ov = uhf_vjp_values(q * s1b, 223), bb_vv = uhf_vjp_values(q * vb * vb, 224);

    const auto t1a_0 = uhf_vjp_values(s1a, 225), t1b_0 = uhf_vjp_values(s1b, 226);
    const auto t2aa_0 = uhf_lambda_same_spin_seed(oa, va, 227);
    const auto t2ab_0 = uhf_vjp_values(s2ab, 228);
    const auto t2bb_0 = uhf_lambda_same_spin_seed(ob, vb, 229);

    const auto dt1a_raw = uhf_vjp_values(s1a, 230), dt1b_raw = uhf_vjp_values(s1b, 231);
    const auto dt2aa_raw = uhf_lambda_same_spin_seed(oa, va, 232);
    const auto dt2ab_raw = uhf_vjp_values(s2ab, 233);
    const auto dt2bb_raw = uhf_lambda_same_spin_seed(ob, vb, 234);
    double dt_raw_sq = 0.0;
    for (const auto* vec : {&dt1a_raw, &dt1b_raw, &dt2aa_raw, &dt2ab_raw, &dt2bb_raw}) {
      for (double x : *vec) dt_raw_sq += x * x;
    }
    const double dt_raw_norm = std::sqrt(dt_raw_sq);

    generativeqc::f12::detail::UccsdIntegralsView g{};
    g.oa = oa;
    g.ob = ob;
    g.va = va;
    g.vb = vb;
    g.n_aux = q;
    g.foo_a = foo_a;
    g.fov_a = fov_a;
    g.fvv_a = fvv_a;
    g.foo_b = foo_b;
    g.fov_b = fov_b;
    g.fvv_b = fvv_b;
    g.goooo_aa = goooo_aa;
    g.goooo_bb = goooo_bb;
    g.goooo_ab = goooo_ab;
    g.gooov_aa = gooov_aa;
    g.gooov_bb = gooov_bb;
    g.gooov_ab = gooov_ab;
    g.gooov_ba = gooov_ba;
    g.goovv_aa = goovv_aa;
    g.goovv_bb = goovv_bb;
    g.goovv_ab = goovv_ab;
    g.govov_aa = govov_aa;
    g.govov_bb = govov_bb;
    g.govov_ab = govov_ab;
    g.govov_ba = govov_ba;
    g.ba_ov = ba_ov;
    g.ba_vv = ba_vv;
    g.bb_ov = bb_ov;
    g.bb_vv = bb_vv;

    generativeqc::f12::detail::UhfCcsdCudaEngine eng_delta(0, g, 0);
    generativeqc::f12::detail::UhfCcsdCudaEngine eng_ref(0, g, 0);
    double e0 = 0.0;
    std::vector<double> r1a_0, r1b_0, r2aa_0, r2ab_0, r2bb_0;
    std::size_t w = 0;
    eng_delta.eval_residuals(t1a_0, t1b_0, t2aa_0, t2ab_0, t2bb_0, /*aux_tile=*/8, e0, r1a_0, r1b_0,
                             r2aa_0, r2ab_0, r2bb_0, w);

    auto eval_step = [&](double target_dt_l2, double& dl2_out, double& dinf_out) {
      const double sc = target_dt_l2 / dt_raw_norm;
      std::vector<double> t1a_s(s1a), t1b_s(s1b), t2aa_s(s2aa), t2ab_s(s2ab), t2bb_s(s2bb);
      for (std::size_t k = 0; k < s1a; ++k) t1a_s[k] = t1a_0[k] + sc * dt1a_raw[k];
      for (std::size_t k = 0; k < s1b; ++k) t1b_s[k] = t1b_0[k] + sc * dt1b_raw[k];
      for (std::size_t k = 0; k < s2aa; ++k) t2aa_s[k] = t2aa_0[k] + sc * dt2aa_raw[k];
      for (std::size_t k = 0; k < s2ab; ++k) t2ab_s[k] = t2ab_0[k] + sc * dt2ab_raw[k];
      for (std::size_t k = 0; k < s2bb; ++k) t2bb_s[k] = t2bb_0[k] + sc * dt2bb_raw[k];

      double e_d = 0.0, e_ref = 0.0;
      std::vector<double> r1a_d, r1b_d, r2aa_d, r2ab_d, r2bb_d;
      std::vector<double> r1a_ref, r1b_ref, r2aa_ref, r2ab_ref, r2bb_ref;
      const bool ok = eng_delta.eval_residuals_fp32_delta_anchored(
          t1a_s, t1b_s, t2aa_s, t2ab_s, t2bb_s, /*aux_tile=*/8, e_d, r1a_d, r1b_d, r2aa_d, r2ab_d,
          r2bb_d, w);
      require(ok, "UHF delta_anchored must execute on oa=ob=6, va=vb=32, n_aux=48");
      eng_ref.eval_residuals(t1a_s, t1b_s, t2aa_s, t2ab_s, t2bb_s, /*aux_tile=*/8, e_ref, r1a_ref,
                             r1b_ref, r2aa_ref, r2ab_ref, r2bb_ref, w);
      require(std::abs(e_d - e_ref) < 1.0e-13, "UHF delta_anchored energy mismatch vs FP64");

      double d2 = 0.0, dinf = 0.0;
      auto acc = [&](const std::vector<double>& a, const std::vector<double>& b) {
        require(a.size() == b.size(), "UHF residual block size mismatch");
        for (std::size_t k = 0; k < a.size(); ++k) {
          const double d = std::abs(a[k] - b[k]);
          d2 += d * d;
          dinf = std::max(dinf, d);
        }
      };
      acc(r1a_d, r1a_ref);
      acc(r1b_d, r1b_ref);
      acc(r2aa_d, r2aa_ref);
      acc(r2ab_d, r2ab_ref);
      acc(r2bb_d, r2bb_ref);
      dl2_out = std::sqrt(d2);
      dinf_out = dinf;
    };
    double l2_1e3 = 0.0, inf_1e3 = 0.0, l2_1e5 = 0.0, inf_1e5 = 0.0;
    eval_step(1.0e-3, l2_1e3, inf_1e3);
    eval_step(1.0e-5, l2_1e5, inf_1e5);
    require(std::isfinite(l2_1e5) && l2_1e5 < 1.0e-11 && inf_1e5 < 1.0e-12,
            "UHF delta_anchored ||dt||_2=1e-5 residual error exceeded 1e-11 (l2=" +
                std::to_string(l2_1e5) + ", max=" + std::to_string(inf_1e5) + ")");
    require(l2_1e5 < 0.05 * l2_1e3,
            "UHF delta_anchored error failed to contract linearly with ||dt|| (l2_1e3=" +
                std::to_string(l2_1e3) + ", l2_1e5=" + std::to_string(l2_1e5) + ")");
    std::cout << "[PASS] UHF delta_anchored linear contraction vs FP64 (||dt||=1e-3 l2=" << l2_1e3
              << ", ||dt||=1e-5 l2=" << l2_1e5 << " < 1e-11, max=" << inf_1e5 << ")\n";
  }
}

void test_uhf_packed_lambda_cuda() {
  int devices = 0;
  const auto status = cudaGetDeviceCount(&devices);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      (status == cudaSuccess && devices == 0)) {
    std::cout << "[SKIP] Packed UHF Lambda CUDA VJP requires a CUDA device\n";
    return;
  }
  require(status == cudaSuccess, cudaGetErrorString(status));

  // Both same-spin blocks and the opposite-spin block are active, with a partial Q tile.
  test_uhf_packed_lambda_cuda_case("heavy UHF Lambda", 7, 5, 9, 7, 129, true, true);
  constexpr std::size_t oa = 4, ob = 3, va = 131, vb = 145, q = 129;
  const std::size_t savings =
      test_uhf_packed_lambda_cuda_case("large virtual UHF Lambda", oa, ob, va, vb, q, true);
  const std::size_t paa = oa * (oa - 1) / 2, pbb = ob * (ob - 1) / 2;
  const std::size_t singles_savings = 3 * q * (paa * oa * va * va + pbb * ob * vb * vb);
  require(savings > singles_savings, "large same-spin Lambda VJP must reduce cubic virtual work");
  // The second full Q block must preserve the first contribution. Also exercise
  // the last short beta panel and the dense Q tail in the same adjoint.
  test_uhf_packed_lambda_cuda_case("rectangular Lambda accumulation", 3, 2, 141, 143, 257, true);
  // Reversing the spin dimensions exercises different physical row pitches
  // in the alpha and beta singles terms. The odd pair count needs no padding.
  test_uhf_packed_lambda_cuda_case("reversed rectangular spins", 3, 5, 145, 131, 128, true);
  test_uhf_packed_lambda_cuda_case("small UHF Lambda", 3, 2, 4, 3, 5, false);
  test_uhf_packed_lambda_cuda_case("one alpha occupied orbital", 1, 9, 4, 3, 3, true);
  test_uhf_packed_lambda_cuda_case("one beta virtual orbital", 9, 2, 3, 1, 3, true);
  test_uhf_packed_lambda_cuda_case("no auxiliary orbitals", 7, 5, 4, 3, 0, false);
  test_uhf_packed_lambda_cuda_case("workspace fallback", 7, 5, 4, 3, 3, false, false, 1);
  std::cout << "[PASS] Packed UHF Lambda CUDA VJPs agree with the general VJP\n";
}

#endif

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
  auto check_primal = [&](const auto& result) {
    if (result.is_unrestricted) return;
    const auto ov = (result.n_occ - result.n_frozen_core) * result.n_vir;
    const double l2 = result.final_residual_norm * std::sqrt(static_cast<double>(ov + ov * ov));
    require(l2 < 1.0e-12, label + " RHF CCSD final FP64 L2 residual exceeds 1e-12");
  };
  check_primal(ana);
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
      auto result = generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(
          shift_coord(obs, c, d), shift_coord(cabs, c, d), shift_coord(aux, c, d), e_opts);
      check_primal(result);
      return result;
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

// A separate CCSD slot retains the MP2 subtraction inside delta CC, while
// another basis supplies the standalone MP2 and CABS force components.
void test_independent_uhf_ccsd_slot(bool cuda) {
  using namespace generativeqc::f12;
  generativeqc::core::System obs, obs_hi, cabs, aux;
  build_h2o_systems(obs, obs_hi, cabs, aux, 1, 2);
  MolecularDfCcsdF12Options opts{};
  opts.mp2_f12.unrestricted = true;
  opts.mp2_f12.n_frozen_core = 1;
  opts.mp2_f12.slater_beta = 0.9;
  opts.mp2_f12.compute_forces = true;
  opts.triples_model = F12TriplesModel::None;
  auto evaluate = [&](double displacement) {
    const auto x = shift_coord(obs, 5, displacement);
    const auto y = shift_coord(cabs, 5, displacement);
    const auto z = shift_coord(aux, 5, displacement);
#if GENERATIVEQC_HAS_CUDA
    if (cuda) return compute_molecular_df_ccsd_f12b_cuda_device(x, y, z, opts, 0);
#else
    require(!cuda, "CUDA slot requested without device support");
#endif
    return compute_molecular_df_ccsd_f12b_cpu(x, y, z, opts);
  };
  const auto full = evaluate(0.0);
  opts.skip_mp2_cabs_force_pullback = true;
  const auto cc = evaluate(0.0);
  constexpr double weight = -8.0 / 19.0;  // Low D coefficient of the cubic D/T extrapolation.
  opts.fused_force_weights = MolecularDfCcsdF12Options::FusedForceWeights{0, 0, 0, 0, weight, 0};
  const auto fused = evaluate(0.0);
  auto check_dimensions = [&](const MolecularDfCcsdF12Result& r) {
    require(r.is_unrestricted && r.n_occ_alpha == 5 && r.n_occ_beta == 4 &&
                r.n_cabs == full.n_cabs && r.n_cabs > 0 &&
                r.frozen_occupied_indices == full.frozen_occupied_indices &&
                r.frozen_occupied_indices_beta == full.frozen_occupied_indices_beta,
            "independent UHF CCSD reference dimensions");
  };
  for (const auto* row : {&cc, &fused}) {
    check_dimensions(*row);
    for (auto member : {&MolecularDfCcsdF12Result::mp2_ordinary_energy,
                        &MolecularDfCcsdF12Result::mp2_f12_correction_energy,
                        &MolecularDfCcsdF12Result::delta_ccsd_f12b_energy,
                        &MolecularDfCcsdF12Result::total_energy})
      require(std::abs(row->*member - full.*member) < 1e-11, "independent UHF CCSD energy");
  }
  const std::size_t n = 3 * obs.atoms.size();
  require(full.delta_ccsd_f12b_forces.size() == n && cc.delta_ccsd_f12b_forces.size() == n &&
              fused.total_forces.size() == n,
          "independent UHF CCSD force size");
  for (const auto* omitted :
       {&cc.cabs_singles_forces, &cc.mp2_ordinary_forces, &cc.mp2_f12_correction_forces}) {
    require(omitted->size() == n &&
                std::all_of(omitted->begin(), omitted->end(), [](double x) { return x == 0.0; }),
            "unused low-order force must be zero");
  }
  for (std::size_t k = 0; k < n; ++k) {
    const double ref = full.delta_ccsd_f12b_forces[k];
    require(std::abs(cc.delta_ccsd_f12b_forces[k] - ref) < 1e-10 &&
                std::abs(fused.total_forces[k] - weight * ref) < 1e-10,
            "independent UHF CCSD component or fused force");
  }
  opts.fused_force_weights.reset();
  opts.mp2_f12.compute_forces = false;
  auto energy = [&](double dz) {
    const auto row = evaluate(dz);
    check_dimensions(row);
    return row.delta_ccsd_f12b_energy;
  };
  constexpr double h = 8.0e-4;
  const double fd = (8 * (energy(-h) - energy(h)) - (energy(-2 * h) - energy(2 * h))) / (12 * h);
  require(std::abs(fd) > 1e-7 && std::abs(cc.delta_ccsd_f12b_forces[5] - fd) < 1e-8,
          "independent UHF CCSD increment must match the energy derivative");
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

  // The skew part of a Fock/Gram seed differentiates an identically zero
  // scalar. Discard it before transforming to a poorly conditioned basis.
  {
    const auto session = generativeqc::f12::MolecularF12ForceSession::prepare(obs, cabs, aux, true);
    const auto& state = session.state();
    const auto n = state.n_ri;
    require(n > 1, "skew adjoint test requires two RI orbitals");
    for (bool exchange : {false, true}) {
      generativeqc::f12::MolecularF12RiCotangents cot(state.n_occ, n, state.n_aux);
      auto& seed = exchange ? cot.bar_exchange : cot.bar_fock;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
          seed[i * n + j] = 0.25 * static_cast<double>(i + j + 1);
          seed[j * n + i] = -seed[i * n + j];
        }
      }
      std::size_t work = 0;
      const auto f = session.pullback_forces(cot, work);
      require(f.size() == 3 * obs.atoms.size(), "skew seed must produce the full gradient");
      for (double x : f) {
        require(x == 0.0, exchange ? "skew exchange seed leaked into forces"
                                   : "skew Fock seed leaked into forces");
      }
    }

    // C^T S C = I. The extra seed S C[:,last] in the adjacent CABS
    // column cannot be the derivative of a rotation-invariant scalar.
    require(state.n_cabs >= 2, "need two retained CABS columns");
    generativeqc::f12::MolecularF12RiCotangents cot(state.n_occ, n, state.n_aux);
    const auto nao = session.n_ri_ao();
    cot.bar_c_ri_extra.assign(nao * n, 0.);
    for (std::size_t i = 0; i < nao; ++i) {
      for (std::size_t j = 0; j < nao; ++j) {
        cot.bar_c_ri_extra[i * n + n - 2] +=
            session.s_ri()[i * nao + j] * session.c_ri()[j * n + n - 1];
      }
    }
    bool rejected = false;
    std::size_t work = 0;
    try {
      (void)session.pullback_subspace_forces(cot, work);
    } catch (const std::runtime_error& e) {
      rejected = std::string(e.what()).find("retained subspace invariance") != std::string::npos;
    }
    require(rejected, "scalar CABS pullback must reject a non-invariant source");
  }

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

void test_forward_ccsd_rescue_and_guarded_diis() {
  using generativeqc::f12::detail::DiisGram;
  using generativeqc::f12::detail::ForwardCcsdRescuePolicy;
  using generativeqc::f12::detail::solve_guarded_pulay_diis;

  auto dense_solve = [](std::vector<double> a, std::vector<double>& b, std::size_t n) -> bool {
    for (std::size_t col = 0; col < n; ++col) {
      std::size_t piv = col;
      double best = std::abs(a[col * n + col]);
      for (std::size_t r = col + 1; r < n; ++r) {
        const double v = std::abs(a[r * n + col]);
        if (v > best) {
          best = v;
          piv = r;
        }
      }
      if (!std::isfinite(best) || best < 1.0e-14) return false;
      if (piv != col) {
        for (std::size_t j = col; j < n; ++j) std::swap(a[col * n + j], a[piv * n + j]);
        std::swap(b[col], b[piv]);
      }
      const double d = a[col * n + col];
      for (std::size_t r = col + 1; r < n; ++r) {
        const double f = a[r * n + col] / d;
        for (std::size_t j = col + 1; j < n; ++j) a[r * n + j] -= f * a[col * n + j];
        b[r] -= f * b[col];
      }
    }
    for (std::size_t col = n; col-- > 0;) {
      double s = b[col];
      for (std::size_t j = col + 1; j < n; ++j) s -= a[col * n + j] * b[j];
      b[col] = s / a[col * n + col];
    }
    return true;
  };

  // 1. Guarded Pulay DIIS must trim ill-conditioned / nearly collinear history to keep sum(|w|)
  // <= 10.
  {
    DiisGram gram;
    std::vector<std::vector<double>> vecs, errs;
    // Two nearly parallel error vectors that induce huge cancellation weights (~1e4) if unguarded.
    const std::vector<std::vector<double>> bad_errs = {
        {1.0, 0.0},
        {1.0 + 1.0e-4, 1.0e-8},
        {0.2, -0.5},
    };
    for (std::size_t i = 0; i < bad_errs.size(); ++i) {
      vecs.push_back({static_cast<double>(i), static_cast<double>(i) * 0.5});
      errs.push_back(bad_errs[i]);
      gram.update(errs, i);
    }
    std::vector<double> w;
    const bool ok = solve_guarded_pulay_diis(gram, vecs, errs, /*guarded=*/true, dense_solve, w,
                                             ForwardCcsdRescuePolicy::kMaxWeightL1);
    require(ok && w.size() == vecs.size() && vecs.size() == 2,
            "guarded DIIS must trim collinear oldest history vector");
    double wsum = 0.0, wl1 = 0.0;
    for (double x : w) {
      wsum += x;
      wl1 += std::abs(x);
    }
    require(std::abs(wsum - 1.0) < 1.0e-12 && wl1 <= ForwardCcsdRescuePolicy::kMaxWeightL1,
            "guarded DIIS weights must sum to 1 and stay bounded");
  }

  // 2. Normal fast-converging trajectories must leave rescue inactive (zero overhead/change).
  {
    ForwardCcsdRescuePolicy p;
    for (std::size_t it = 1; it <= 25; ++it) {
      const double r = std::pow(0.3, static_cast<double>(it));
      require(!p.observe_fp64(it, r), "fast convergence must not flush DIIS");
      require(!p.active && !p.use_damped_precond() && !p.use_guarded_diis(),
              "fast convergence must keep rescue policy inactive");
      require(p.preconditioned_step(0.1, -0.5, false) == 0.1 / (-0.5),
              "inactive rescue must preserve exact raw Jacobi step");
    }
    require(!p.try_extend_budget(128, 5.0e-2, 128),
            "budget extension must reject large residual >= 1e-2");
    require(!p.try_extend_budget(128, std::numeric_limits<double>::quiet_NaN(), 128),
            "budget extension must reject non-finite residual");

    // Anchor-stagnation early-exit: 1 stagnant anchor stays inactive; 2 consecutive stagnant
    // anchors (> 0.5x prev) above 1e-5 immediately activate rescue so oscillating frames do not
    // waste hundreds of FP32-delta steps.
    ForwardCcsdRescuePolicy ap;
    require(!ap.observe_anchor_refresh(1.0e-3, 1.0e-4), "10x anchor drop must reset stagnation");
    require(!ap.active && ap.stagnant_anchors == 0, "converging anchor must keep rescue inactive");
    require(!ap.observe_anchor_refresh(1.0e-4, 8.0e-5), "single stagnant anchor waits for confirm");
    require(!ap.active && ap.stagnant_anchors == 1, "first stagnant anchor counts to 1");
    require(ap.observe_anchor_refresh(8.0e-5, 7.0e-5),
            "second stagnant anchor must trigger rescue");
    require(ap.active && ap.use_damped_precond() && ap.level_shift == 0.2,
            "anchor-stagnation early-exit must activate level-shift + damping rescue");
  }

  // 3. Stagnation + level-shift + unshifted polish must reach the exact same fixed point r(t*)=0.
  {
    // Stiff near-degenerate 2-mode residual: r_k(t) = (d_k) * (t_k - t*_k) + coupling, with tiny
    // d_0 = -0.02 and strong off-diagonal repulsion that destabilizes undamped Jacobi (r / d_0).
    constexpr double t_star[2] = {0.35, -0.22};
    constexpr double d_raw[2] = {-0.02, -0.15};
    auto eval_r = [&](double t0, double t1, double& r0, double& r1) {
      const double u0 = t0 - t_star[0], u1 = t1 - t_star[1];
      r0 = -0.09 * u0 + 0.04 * u1 + 0.02 * u0 * u0;
      r1 = 0.03 * u0 - 0.18 * u1 - 0.01 * u1 * u1;
    };

    ForwardCcsdRescuePolicy rescue;
    DiisGram gram;
    std::vector<std::vector<double>> vecs, errs;
    double t[2] = {0.0, 0.0};
    bool converged = false;
    std::size_t it = 0;
    while (it < rescue.effective_max_iterations(128)) {
      double r[2];
      eval_r(t[0], t[1], r[0], r[1]);
      const double res_l2 = std::hypot(r[0], r[1]);
      ++it;
      if (res_l2 < 1.0e-13) {
        converged = true;
        break;
      }
      if (rescue.observe_fp64(it, res_l2)) {
        gram = {};
        vecs.clear();
        errs.clear();
      }
      if (it >= 128 && !rescue.extended && rescue.try_extend_budget(it, res_l2, 128)) {
        gram = {};
        vecs.clear();
        errs.clear();
      }
      std::vector<double> step(2);
      step[0] = rescue.preconditioned_step(r[0], d_raw[0], false);
      step[1] = rescue.preconditioned_step(r[1], d_raw[1], true);
      const double max_dt = std::max(std::abs(step[0]), std::abs(step[1]));
      if (!rescue.use_damped_precond() && max_dt > ForwardCcsdRescuePolicy::kOvershootTrigger) {
        if (rescue.activate_overshoot()) {
          gram = {};
          vecs.clear();
          errs.clear();
        }
      }
      if (rescue.use_damped_precond() && rescue.trust_cap > 0.0 && max_dt > rescue.trust_cap) {
        const double sc = rescue.trust_cap / max_dt;
        step[0] *= sc;
        step[1] *= sc;
      }
      t[0] += step[0];
      t[1] += step[1];
      if (vecs.size() == DiisGram::capacity) {
        gram.discard_oldest();
        vecs.erase(vecs.begin());
        errs.erase(errs.begin());
      }
      vecs.push_back({t[0], t[1]});
      errs.push_back(step);
      gram.update(errs, errs.size() - 1);
      std::vector<double> w;
      if (solve_guarded_pulay_diis(gram, vecs, errs, rescue.use_guarded_diis(), dense_solve, w,
                                   ForwardCcsdRescuePolicy::kMaxWeightL1)) {
        t[0] = t[1] = 0.0;
        for (std::size_t p = 0; p < w.size(); ++p) {
          t[0] += w[p] * vecs[p][0];
          t[1] += w[p] * vecs[p][1];
        }
      }
    }
    require(
        converged && rescue.active && rescue.polishing && rescue.level_shift == 0.0,
        "stiff model must trigger rescue, release shift to 0 for polish, and converge to 1e-13");
    require(std::abs(t[0] - t_star[0]) < 1.0e-11 && std::abs(t[1] - t_star[1]) < 1.0e-11,
            "level-shifted rescue must converge to the exact unshifted fixed point");
  }
  std::cout << "[PASS] Forward CCSD stagnation self-rescue & guarded DIIS verified\n";
}

}  // namespace

int main() {
  test_rhf_trial_pairs();
  test_uhf_same_spin_subspace();
  test_diis_gram_against_full_reduction();
  test_anchored_delta_policy();
  test_forward_ccsd_rescue_and_guarded_diis();
  test_mixed_precision_lambda_ir();
#if GENERATIVEQC_HAS_CUDA
  test_rhf_lambda_fp32_cuda();
  test_rhf_hoisted_vjp_parity_cuda();
  test_uhf_lambda_fp32_cuda();
  test_rhf_and_uhf_delta_anchored_tiny_step_cuda();
  test_uhf_packed_lambda_cuda();
  int devices = 0;
  if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0)
    test_independent_uhf_ccsd_slot(true);
#endif
  test_independent_uhf_ccsd_slot(false);
  test_rhf_ccsdf12b_and_focal_forces();
  test_closed_shell_uhf_vs_rhf_invariance();
  test_uhf_h2o_cation_pyscf_oracle_and_full_focal_forces();
  test_uhf_oh_doublet_and_heavy_ecp_uhf_forces();
  test_pr3542_contract_guards();
  std::cout << "All #3530 CCSD-F12b & open-shell UHF force tests passed!\n";
  return 0;
}
