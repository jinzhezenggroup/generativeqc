#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

#include "posthf/f12_device_nonfinite.hpp"

namespace generativeqc::f12::detail {

inline constexpr std::size_t kUnprojectedFullSteps = 32;

// An anchored FP32 trial is provisional. Reject it before changing the
// previous energy, amplitudes or DIIS history. Retry the same point in FP64.
inline bool accept_anchored_delta(double energy, double residual_l2, double anchor_l2) noexcept {
  return std::isfinite(energy) && std::isfinite(residual_l2) && std::isfinite(anchor_l2) &&
         residual_l2 >= 0.0 && residual_l2 <= 5.0 * anchor_l2;
}

struct AnchoredDeltaFp64Decision {
  bool snapshot_best{false};
  bool rollback_to_best{false};
};

struct AnchoredDeltaStepDecision {
  bool accepted{false};
  bool rollback_to_best{false};
};

// Bounded multi-anchor FP32-delta refinement policy shared by forward RHF and UHF CCSD.
// Preserves exact FP64 certification for convergence, refreshes anchors after at most
// `kMaxDeltaPerAnchor` delta steps, preserves DIIS continuity on a single isolated finite
// rejection by retrying the current point in exact FP64, rolls back to the best certified
// FP64 state on non-finite steps / repeated rejections / certification divergence, and
// permanently switches to pure FP64 after `kMaxConsecutiveRejects` consecutive rejections.
struct AnchoredDeltaPolicy {
  static constexpr std::size_t kMaxDeltaPerAnchor = 10;
  static constexpr std::size_t kMaxConsecutiveRejects = 3;
  static constexpr std::size_t kMaxDeltaMultiplier = 3;
  static constexpr double kEntryResidualL2 = 5.0e-3;

  static bool has_delta_budget(std::size_t fp32_delta_iters, std::size_t max_iterations) noexcept {
    return (fp32_delta_iters / kMaxDeltaMultiplier) < max_iterations;
  }

  bool active{false};
  bool used_delta_since_cert{false};
  bool certify_fp64_next{false};
  bool skip_next_delta_enable{false};
  std::size_t delta_since_anchor{0};
  std::size_t consecutive_rejects{0};
  double anchor_res_l2{std::numeric_limits<double>::infinity()};
  double best_fp64_res_l2{std::numeric_limits<double>::infinity()};
  bool have_best_fp64{false};

  AnchoredDeltaFp64Decision observe_fp64(double res_l2) noexcept {
    AnchoredDeltaFp64Decision decision{};
    certify_fp64_next = false;
    if (used_delta_since_cert) {
      used_delta_since_cert = false;
      if (!std::isfinite(res_l2) || res_l2 > 5.0 * anchor_res_l2) {
        active = false;
        delta_since_anchor = 0;
        skip_next_delta_enable = true;
        ++consecutive_rejects;
        decision.rollback_to_best = have_best_fp64;
        return decision;
      }
      if (res_l2 < anchor_res_l2) {
        consecutive_rejects = 0;
      }
    }
    if (std::isfinite(res_l2) && (!have_best_fp64 || res_l2 < best_fp64_res_l2)) {
      best_fp64_res_l2 = res_l2;
      have_best_fp64 = true;
      decision.snapshot_best = true;
    }
    return decision;
  }

  bool try_enable_from_fp64(bool eligible, double res_l2, bool primal_ready) noexcept {
    if (skip_next_delta_enable) {
      skip_next_delta_enable = false;
      return false;
    }
    if (!eligible || primal_ready || !std::isfinite(res_l2)) return false;
    if (consecutive_rejects >= kMaxConsecutiveRejects) return false;
    if (res_l2 >= kEntryResidualL2) return false;
    active = true;
    delta_since_anchor = 0;
    anchor_res_l2 = res_l2;
    used_delta_since_cert = true;
    return true;
  }

  AnchoredDeltaStepDecision observe_delta(double energy, double res_l2,
                                          bool primal_ready) noexcept {
    AnchoredDeltaStepDecision decision{};
    if (!accept_anchored_delta(energy, res_l2, anchor_res_l2)) {
      active = false;
      delta_since_anchor = 0;
      used_delta_since_cert = false;
      certify_fp64_next = false;
      ++consecutive_rejects;
      const bool finite_trial = std::isfinite(energy) && std::isfinite(res_l2);
      if (!finite_trial || consecutive_rejects >= 2) {
        skip_next_delta_enable = true;
        decision.rollback_to_best = have_best_fp64;
      }
      return decision;
    }
    decision.accepted = true;
    ++delta_since_anchor;
    if (primal_ready) {
      active = false;
      certify_fp64_next = true;
    } else if (delta_since_anchor >= kMaxDeltaPerAnchor) {
      active = false;
    }
    return decision;
  }

  // A rejected GPU step consumes one attempt just like an explicit nonfinite
  // residual. Never expose partial device outputs to the F12 coupling or DIIS.
  template <class Trial, class Restore>
  bool run_device_delta(Trial trial, Restore restore, std::size_t& fp32_iters,
                        std::size_t& fp32_delta_iters) {
    try {
      if (trial()) return true;
    } catch (const DeviceNonfinite&) {
      ++fp32_iters;
      ++fp32_delta_iters;
      const auto nan = std::numeric_limits<double>::quiet_NaN();
      const auto rejected = observe_delta(nan, nan, false);
      if (rejected.rollback_to_best) restore();
      return false;
    } catch (...) {
      // Existing exact fallback for unavailable resources.
    }
    // A plan may disappear after one or more accepted approximate steps.
    // Their next exact residual must still be certified against this anchor.
    used_delta_since_cert = delta_since_anchor != 0;
    active = false;
    delta_since_anchor = 0;
    certify_fp64_next = false;
    return false;
  }

  bool permanently_disabled() const noexcept {
    return consecutive_rejects >= kMaxConsecutiveRejects;
  }
};

// Zero-overhead stagnation & overshoot self-rescue state machine for forward RHF/UHF CCSD.
// Inactive on well-behaved frames (bit-identical trajectory, zero extra work). On stagnation
// (fp64_iters >= 24 without 2x residual drop over 12 steps) or step overshoot (max|dt| > 0.5),
// activates preconditioner denominator level-shift + damping + trust-region cap + guarded DIIS,
// releases shift/damping below 1e-5 for exact unshifted FP64 DIIS polishing to full tolerance,
// and grants at most one bounded +96-step rescue window if finite residual < 1e-2 at max_iters.
struct ForwardCcsdRescuePolicy {
  static constexpr std::size_t kStagnationStartIter = 24;
  static constexpr std::size_t kStagnationWindow = 12;
  static constexpr std::size_t kMaxStagnantAnchors = 2;
  static constexpr std::size_t kRescueExtraIters = 96;
  static constexpr double kOvershootTrigger = 0.5;
  static constexpr double kTrustCap = 0.25;
  static constexpr double kPolishThreshold = 1.0e-5;
  static constexpr double kPolishReengageThreshold = 1.0e-3;
  static constexpr double kExtendMaxResL2 = 1.0e-2;
  static constexpr double kMaxWeightL1 = 10.0;

  bool active{false};
  bool polishing{false};
  bool extended{false};
  double level_shift{0.0};
  double damping{1.0};
  double trust_cap{0.0};
  std::size_t extra_budget{0};
  std::size_t window_steps{0};
  std::size_t stagnant_anchors{0};
  double window_start_res{std::numeric_limits<double>::infinity()};
  double window_best_res{std::numeric_limits<double>::infinity()};

  bool use_damped_precond() const noexcept { return active && !polishing; }
  bool use_guarded_diis() const noexcept { return active; }

  std::size_t effective_max_iterations(std::size_t base_max_iters) const noexcept {
    return base_max_iters + extra_budget;
  }

  double preconditioned_step(double residual, double raw_denom, bool is_doubles) const noexcept {
    if (!use_damped_precond()) {
      return residual / raw_denom;
    }
    const double shift = is_doubles ? (2.0 * level_shift) : level_shift;
    double denom = raw_denom - shift;
    if (std::abs(denom) < 1.0e-3) {
      denom = std::copysign(1.0e-3, denom == 0.0 ? -1.0 : denom);
    }
    return damping * (residual / denom);
  }

  bool activate_overshoot() noexcept {
    if (active && !polishing) return false;
    active = true;
    polishing = false;
    level_shift = std::max(level_shift, 0.2);
    damping = 0.5;
    trust_cap = kTrustCap;
    window_steps = 0;
    stagnant_anchors = 0;
    window_start_res = std::numeric_limits<double>::infinity();
    window_best_res = std::numeric_limits<double>::infinity();
    return true;  // caller flushes stale DIIS history
  }

  // Early-exit FP32-delta on oscillating/stiff frames: if 2 consecutive FP64 anchor refreshes
  // fail to reduce residual_l2 by >= 2x while still above kPolishThreshold, immediately exit
  // FP32-delta and activate level-shift + damping rescue instead of burning hundreds of delta
  // steps.
  bool observe_anchor_refresh(double prev_anchor_res, double new_res_l2) noexcept {
    if (active || !std::isfinite(prev_anchor_res) || !std::isfinite(new_res_l2)) return false;
    if (new_res_l2 <= kPolishThreshold) {
      stagnant_anchors = 0;
      return false;
    }
    if (new_res_l2 > 0.5 * prev_anchor_res) {
      ++stagnant_anchors;
      if (stagnant_anchors >= kMaxStagnantAnchors) {
        active = true;
        polishing = false;
        level_shift = 0.2;
        damping = 0.5;
        trust_cap = kTrustCap;
        window_steps = 0;
        stagnant_anchors = 0;
        window_start_res = new_res_l2;
        window_best_res = new_res_l2;
        return true;
      }
    } else {
      stagnant_anchors = 0;
    }
    return false;
  }

  // Returns true if caller should flush the DIIS history before continuing.
  bool observe_fp64(std::size_t fp64_iters, double res_l2) noexcept {
    if (!std::isfinite(res_l2)) return false;

    if (active && !polishing && res_l2 < kPolishThreshold) {
      polishing = true;
      level_shift = 0.0;
      damping = 1.0;
      trust_cap = 0.0;
      window_steps = 0;
      window_start_res = res_l2;
      window_best_res = res_l2;
      return true;
    }
    if (active && polishing && res_l2 > kPolishReengageThreshold) {
      polishing = false;
      level_shift = 0.2;
      damping = 0.5;
      trust_cap = kTrustCap;
      window_steps = 0;
      window_start_res = res_l2;
      window_best_res = res_l2;
      return true;
    }

    if (!active && fp64_iters < kStagnationStartIter) return false;

    if (window_steps == 0 || !std::isfinite(window_start_res)) {
      window_start_res = res_l2;
      window_best_res = res_l2;
      window_steps = 1;
      return false;
    }
    window_best_res = std::min(window_best_res, res_l2);
    ++window_steps;
    if (window_steps < kStagnationWindow) return false;

    const bool stagnated = (window_best_res > 0.5 * window_start_res);
    window_steps = 0;
    window_start_res = res_l2;
    window_best_res = res_l2;
    if (!stagnated) return false;

    if (!active) {
      active = true;
      polishing = false;
      level_shift = 0.2;
      damping = 0.5;
      trust_cap = kTrustCap;
      return true;
    }
    if (!polishing) {
      level_shift = std::min(0.4, level_shift + 0.2);
      damping = 0.5;
      trust_cap = kTrustCap;
      return true;
    }
    return false;
  }

  // Returns true if a single bounded rescue extension (+96 FP64 steps) was granted.
  bool try_extend_budget(std::size_t fp64_iters, double res_l2,
                         std::size_t base_max_iters) noexcept {
    if (extended || fp64_iters < base_max_iters) return false;
    if (!std::isfinite(res_l2) || res_l2 >= kExtendMaxResL2) return false;
    extended = true;
    extra_budget = kRescueExtraIters;
    if (!active) {
      active = true;
      polishing = (res_l2 < kPolishThreshold);
      level_shift = polishing ? 0.0 : 0.2;
      damping = polishing ? 1.0 : 0.5;
      trust_cap = polishing ? 0.0 : kTrustCap;
      window_steps = 0;
      window_start_res = res_l2;
      window_best_res = res_l2;
    }
    return true;
  }
};

inline void check_trial_shape(std::size_t occ, std::size_t vir, std::span<const double> t) {
  if (occ == 0 || vir == 0) {
    if (!t.empty()) throw std::invalid_argument("nonempty CCSD trial for empty spin sector");
    return;
  }
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  if (occ > limit / vir || occ * vir > limit / (occ * vir)) {
    throw std::length_error("CCSD trial size overflow");
  }
  if (t.size() != (occ * vir) * (occ * vir)) {
    throw std::invalid_argument("CCSD trial shape mismatch");
  }
}

// RHF doubles are invariant under simultaneous exchange (ia) <-> (jb).
inline void symmetrize_rhf_doubles(std::size_t o, std::size_t v, std::span<double> t2) {
  check_trial_shape(o, v, t2);
  if (t2.empty()) return;
  for (std::size_t i = 0; i < o; ++i) {
    for (std::size_t j = i; j < o; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = i == j ? a + 1 : 0; b < v; ++b) {
          auto& x = t2[((i * o + j) * v + a) * v + b];
          auto& y = t2[((j * o + i) * v + b) * v + a];
          const double mean = 0.5 * x + 0.5 * y;
          x = y = mean;
        }
      }
    }
  }
}

// Project the next trial only after kUnprojectedFullSteps. A full residual must still certify
// convergence.
inline void project_late_rhf_trial(std::size_t completed_fp64, std::size_t o, std::size_t v,
                                   std::span<double> t2) {
  if (completed_fp64 < kUnprojectedFullSteps) return;
  symmetrize_rhf_doubles(o, v, t2);
}

// Restore (1 - Pij)(1 - Pab)/4 in a dense [i,j,a,b] trial. A repeated
// index is identically zero. A non-finite entry there must still fail.
inline void project_late_uhf_trial(std::size_t completed_fp64, std::size_t occ, std::size_t vir,
                                   std::span<double> t) {
  if (completed_fp64 < kUnprojectedFullSteps) return;
  check_trial_shape(occ, vir, t);
  if (t.empty()) return;
  const auto index = [=](auto i, auto j, auto a, auto b) {
    return ((i * occ + j) * vir + a) * vir + b;
  };
  for (std::size_t i = 0; i < occ; ++i) {
    for (std::size_t j = i; j < occ; ++j) {
      for (std::size_t a = 0; a < vir; ++a) {
        for (std::size_t b = a; b < vir; ++b) {
          const auto p = index(i, j, a, b), q = index(i, j, b, a);
          const auto r = index(j, i, a, b), s = index(j, i, b, a);
          double value = 0.25 * ((t[p] - t[q]) + (t[s] - t[r]));
          if (!std::isfinite(value)) {
            // Avoid intermediate overflow for large but finite amplitudes.
            if (!std::isfinite(t[p]) || !std::isfinite(t[q]) || !std::isfinite(t[r]) ||
                !std::isfinite(t[s])) {
              throw std::runtime_error("non-finite UHF trial");
            }
            value = std::midpoint(std::midpoint(t[p], -t[q]), std::midpoint(t[s], -t[r]));
          }
          if (i == j || a == b) {
            t[p] = t[q] = t[r] = t[s] = 0.0;
          } else {
            t[p] = t[s] = value;
            t[q] = t[r] = -value;
          }
        }
      }
    }
  }
}

}  // namespace generativeqc::f12::detail
