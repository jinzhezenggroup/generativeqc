#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::adaptive {

/** Bounded maximum number of candidate source stages in one adaptive HF transaction. */
inline constexpr std::size_t kMaxCandidateSources = 4;

/** High-level disposition of one adaptive progressive HF execution. */
enum class Decision : std::uint32_t {
  target_only = 0,
  single_source = 1,
  promoted_source = 2,
  fallback_target_only = 3,
};

/** Machine-readable reason for the adaptive schedule selection or fallback. */
enum class Reason : std::uint32_t {
  none = 0,
  no_sources = 1,
  tiny_target = 2,
  cost_ratio = 3,
  overlap_conditioning = 4,
  estimator_conditioning = 5,
  budget_exceeded = 6,
  projection_unsupported = 7,
  source_failed = 8,
  projection_rejected = 9,
  stopped_within_hysteresis = 10,
  promoted_beyond_hysteresis = 11,
  promotion_stopped_by_budget = 12,
};

/** Per-candidate source disposition recorded in adaptive provenance. */
enum class SourceDisposition : std::uint32_t {
  not_evaluated = 0,
  skipped_cost = 1,
  skipped_conditioning = 2,
  skipped_budget = 3,
  skipped_unsupported = 4,
  skipped_stopped_earlier = 5,
  executed_seeded_target = 6,
  executed_promoted = 7,
  executed_failed = 8,
  executed_projection_rejected = 9,
};

/** Caller-owned bounds, conditioning limits, cost-ratio threshold, and hysteresis band.
 *
 * This policy only governs whether candidate HF initialization stages are skipped,
 * stopped early, or promoted before the mandatory exact target solve. It never
 * relaxes target tolerances or replaces native target verification.
 */
struct Controls {
  bool fock_budget_present{false};
  bool cost_budget_present{false};
  bool target_cost_present{false};
  bool start_active{false};
  std::uint32_t minimum_target_ao{16};
  std::uint64_t maximum_total_iterations{200};
  std::uint64_t maximum_total_fock_builds{0};
  std::uint64_t reserved_target_iterations{10};
  double maximum_estimated_cost_units{0.0};
  double target_estimated_cost_units{0.0};
  double maximum_source_cost_fraction{0.35};
  double maximum_overlap_condition{1.0e6};
  double maximum_condition_estimate{10.0};
  double enter_ratio{1.2};
  double release_ratio{0.8};
  double promotion_residual_target{0.08};
};

/** Optional cost and typed error/conditioning evidence attached to one candidate source. */
struct SourceEvidence {
  bool cost_present{false};
  bool error_present{false};
  bool evidence_observed{false};
  bool condition_present{false};
  double estimated_cost_units{0.0};
  double error_estimate{0.0};
  double error_allowance{0.0};
  double estimator_condition{0.0};
};

/** Measured overlap-metric spectrum and condition number kappa(S) = lambda_max / lambda_min. */
struct OverlapConditioning {
  bool ok{false};
  double min_eigenvalue{0.0};
  double max_eigenvalue{0.0};
  double condition_number{0.0};
  std::string reason;
};

/** Estimator conditioning admission result mirroring progressive_guard semantics. */
struct ConditioningCheck {
  bool usable{true};
  std::string reason;
};

/** Hysteretic promotion decision for stepping from one source stage to the next. */
struct HysteresisDecision {
  bool promote{false};
  bool next_active{false};
  double ratio{0.0};
};

/** Cumulative work charged across all executed candidate sources so far. */
struct BudgetUsage {
  std::uint64_t iterations{0};
  std::uint64_t fock_builds{0};
  bool fock_builds_valid{true};
  double cost_units{0.0};
};

/** Admission check for executing one candidate source while preserving target headroom. */
struct BudgetCheck {
  bool admitted{true};
  std::string reason;
};

inline bool valid_controls(const Controls& c) noexcept {
  if (c.maximum_total_iterations == 0 || c.reserved_target_iterations == 0 ||
      c.reserved_target_iterations > c.maximum_total_iterations) {
    return false;
  }
  if (c.fock_budget_present && c.maximum_total_fock_builds == 0) return false;
  if (c.cost_budget_present &&
      (!std::isfinite(c.maximum_estimated_cost_units) || c.maximum_estimated_cost_units <= 0.0)) {
    return false;
  }
  if (c.target_cost_present &&
      (!std::isfinite(c.target_estimated_cost_units) || c.target_estimated_cost_units <= 0.0)) {
    return false;
  }
  if (!std::isfinite(c.maximum_source_cost_fraction) || c.maximum_source_cost_fraction <= 0.0 ||
      c.maximum_source_cost_fraction > 1.0) {
    return false;
  }
  if (!std::isfinite(c.maximum_overlap_condition) || c.maximum_overlap_condition <= 1.0) {
    return false;
  }
  if (!std::isfinite(c.maximum_condition_estimate) || c.maximum_condition_estimate <= 0.0) {
    return false;
  }
  if (!std::isfinite(c.enter_ratio) || c.enter_ratio <= 1.0) return false;
  if (!std::isfinite(c.release_ratio) || c.release_ratio <= 0.0 || c.release_ratio >= 1.0) {
    return false;
  }
  if (!std::isfinite(c.promotion_residual_target) || c.promotion_residual_target <= 0.0 ||
      c.promotion_residual_target > 1.0) {
    return false;
  }
  return true;
}

inline bool valid_source_evidence(const SourceEvidence& e) noexcept {
  if (e.cost_present && (!std::isfinite(e.estimated_cost_units) || e.estimated_cost_units <= 0.0)) {
    return false;
  }
  if (e.error_present && (!std::isfinite(e.error_estimate) || e.error_estimate < 0.0 ||
                          !std::isfinite(e.error_allowance) || e.error_allowance < 0.0)) {
    return false;
  }
  if (e.condition_present &&
      (!std::isfinite(e.estimator_condition) || e.estimator_condition <= 0.0)) {
    return false;
  }
  return true;
}

/** Compute the overlap matrix S and its spectral condition number on CPU without ERI work.
 *
 * Uses bounded host memory checks before allocating the dense AO overlap matrix.
 * Non-positive-definite or nonfinite metrics fail closed with ok=false.
 */
inline OverlapConditioning measure_overlap_condition(const core::System& system,
                                                     std::size_t maximum_ao,
                                                     std::size_t maximum_host_bytes) {
  const std::size_t n = molecule::ao_count(system);
  if (n == 0 || n > maximum_ao) {
    return {false, 0.0, 0.0, std::numeric_limits<double>::infinity(),
            "system AO count is empty or exceeds projection maximum_ao"};
  }
  std::size_t required_bytes = 0;
  try {
    const std::size_t elements = runtime::size_mul(n, n);
    // Charge overlap matrix plus symmetric eigensolver output and workspace conservatively.
    required_bytes = runtime::size_mul(4u * sizeof(double), elements);
  } catch (const std::overflow_error&) {
    return {false, 0.0, 0.0, std::numeric_limits<double>::infinity(),
            "overlap conditioning workspace size overflows"};
  }
  if (maximum_host_bytes == 0 || required_bytes > maximum_host_bytes) {
    return {false, 0.0, 0.0, std::numeric_limits<double>::infinity(),
            "overlap conditioning check exceeds maximum_host_bytes"};
  }

  std::vector<double> overlap(n * n, 0.0);
  integrals::cross_overlap(system, system, overlap);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t col = row + 1; col < n; ++col) {
      const double sym = 0.5 * (overlap[row * n + col] + overlap[col * n + row]);
      overlap[row * n + col] = sym;
      overlap[col * n + row] = sym;
    }
  }
  for (const double value : overlap) {
    if (!std::isfinite(value)) {
      return {false, 0.0, 0.0, std::numeric_limits<double>::infinity(),
              "overlap matrix contains nonfinite entries"};
    }
  }
  const auto spectrum = tensor::cpu_symmetric_eigen(std::move(overlap), n);
  if (spectrum.values.empty()) {
    return {false, 0.0, 0.0, std::numeric_limits<double>::infinity(),
            "overlap eigensolve produced an empty spectrum"};
  }
  const double min_ev = spectrum.values.front();
  const double max_ev = spectrum.values.back();
  if (!std::isfinite(min_ev) || !std::isfinite(max_ev) || max_ev <= 0.0 || min_ev <= 0.0) {
    return {false, min_ev, max_ev, std::numeric_limits<double>::infinity(),
            "overlap metric is not strictly positive definite"};
  }
  const double cond = max_ev / min_ev;
  if (!std::isfinite(cond)) {
    return {false, min_ev, max_ev, std::numeric_limits<double>::infinity(),
            "overlap condition number overflowed finite precision"};
  }
  return {true, min_ev, max_ev, cond, ""};
}

/** Asymptotic per-Fock-build operator cost proxy: N_ao^2 * N_aux for DF, N_ao^4 for Direct. */
inline double estimate_operator_cost(std::size_t ao_count, std::size_t aux_count,
                                     bool density_fitted) noexcept {
  const double n = static_cast<double>(ao_count);
  if (density_fitted) {
    const double naux = aux_count ? static_cast<double>(aux_count) : n;
    return n * n * naux;
  }
  return n * n * n * n;
}

/** Relative source-to-target cost ratio from explicit caller costs or operator scaling. */
inline double compute_relative_cost(const SourceEvidence& source_evidence, std::size_t source_ao,
                                    std::size_t source_aux_ao, bool source_fitted,
                                    const Controls& controls, std::size_t target_ao,
                                    std::size_t target_aux_ao, bool target_fitted) noexcept {
  if (source_evidence.cost_present && controls.target_cost_present &&
      controls.target_estimated_cost_units > 0.0) {
    return source_evidence.estimated_cost_units / controls.target_estimated_cost_units;
  }
  const double target_cost = estimate_operator_cost(target_ao, target_aux_ao, target_fitted);
  if (!(target_cost > 0.0)) return std::numeric_limits<double>::infinity();
  const double source_cost = estimate_operator_cost(source_ao, source_aux_ao, source_fitted);
  return source_cost / target_cost;
}

/** Validate estimator conditioning on non-observed evidence before trusting its ratio. */
inline ConditioningCheck check_estimator_conditioning(const SourceEvidence& evidence,
                                                      const Controls& controls) {
  if (!evidence.error_present || evidence.evidence_observed) {
    return {true, "observed or absent error evidence satisfies estimator conditioning"};
  }
  if (!evidence.condition_present || !std::isfinite(evidence.estimator_condition) ||
      evidence.estimator_condition <= 0.0) {
    return {false, "estimated evidence has no conditioning estimate"};
  }
  if (evidence.estimator_condition > controls.maximum_condition_estimate) {
    return {false, "estimated evidence exceeds maximum_condition_estimate"};
  }
  return {true, "estimated evidence satisfies maximum_condition_estimate"};
}

/** Dimensionless error/residual ratio with zero-allowance positive-error saturation. */
inline double compute_normalized_ratio(double numerator, double denominator) noexcept {
  if (!std::isfinite(numerator) || numerator < 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  if (denominator <= 0.0) {
    return numerator > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
  }
  return numerator / denominator;
}

/** Hysteretic enter/release decision matching RefinementGuard semantics.
 *
 * Inactive promotion requires ratio > enter_ratio (> 1.0) to start.
 * Active promotion continues while ratio > release_ratio (< 1.0) and releases at or below.
 */
inline HysteresisDecision evaluate_hysteresis(double ratio, bool active,
                                              const Controls& controls) noexcept {
  const double threshold = active ? controls.release_ratio : controls.enter_ratio;
  const bool promote = std::isnan(ratio) ? false : (ratio > threshold);
  return {promote, promote, ratio};
}

/** Check whether remaining iteration, Fock-build, and cost budgets admit a candidate source. */
inline BudgetCheck check_source_budget(const BudgetUsage& usage,
                                       std::uint64_t source_max_iterations,
                                       const SourceEvidence& source_evidence,
                                       const Controls& controls, bool audit_enabled) {
  if (source_max_iterations == 0) {
    return {false, "candidate source has zero maximum iterations"};
  }
  if (source_max_iterations > controls.maximum_total_iterations ||
      usage.iterations > controls.maximum_total_iterations - source_max_iterations ||
      controls.reserved_target_iterations >
          controls.maximum_total_iterations - usage.iterations - source_max_iterations) {
    return {false, "source stage plus reserved target iterations exceed maximum_total_iterations"};
  }
  if (controls.fock_budget_present) {
    const std::uint64_t reserved_target_fock =
        controls.reserved_target_iterations + (audit_enabled ? 1u : 0u);
    if (!usage.fock_builds_valid || reserved_target_fock >= controls.maximum_total_fock_builds ||
        usage.fock_builds >= controls.maximum_total_fock_builds - reserved_target_fock) {
      return {false, "remaining Fock-build budget cannot accommodate another source stage"};
    }
  }
  if (controls.cost_budget_present) {
    if (!source_evidence.cost_present || !controls.target_cost_present) {
      return {false, "cost-limited adaptive schedule requires source and target cost estimates"};
    }
    const double projected_total = usage.cost_units + source_evidence.estimated_cost_units +
                                   controls.target_estimated_cost_units;
    if (!std::isfinite(projected_total) ||
        projected_total > controls.maximum_estimated_cost_units) {
      return {false, "projected total estimated cost exceeds maximum_estimated_cost_units"};
    }
  }
  return {true, ""};
}

}  // namespace generativeqc::scf::adaptive
