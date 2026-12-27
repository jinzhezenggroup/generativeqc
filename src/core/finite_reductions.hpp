#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace generativeqc::core {

/** Return true iff every element in `values` is finite (neither NaN nor +/-Inf). */
[[nodiscard]] inline bool all_finite(std::span<const double> values) noexcept {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

/** Update a non-negative max-abs accumulator while refusing to swallow NaN/Inf.
 *
 * In C++, `std::max(acc, std::abs(x))` evaluates to `acc` whenever `x` is NaN,
 * which silently defeats downstream `acc <= tolerance` convergence, replay, and
 * stationarity gates. This helper instead poisons `accumulator` with quiet_NaN()
 * and returns false on any nonfinite input (or already-nonfinite accumulator).
 */
[[nodiscard]] inline bool update_finite_max_abs(double& accumulator, double value) noexcept {
  if (!std::isfinite(value) || !std::isfinite(accumulator)) {
    accumulator = std::numeric_limits<double>::quiet_NaN();
    return false;
  }
  const double magnitude = std::abs(value);
  if (magnitude > accumulator) accumulator = magnitude;
  return true;
}

/** Throwing variant of `update_finite_max_abs` for residual/stationarity loops. */
inline void update_finite_max_abs_or_throw(
    double& accumulator, double value,
    const char* error_message = "nonfinite value in max-abs reduction") {
  if (!update_finite_max_abs(accumulator, value)) {
    throw std::runtime_error(error_message);
  }
}

/** Compute max_i |values[i]| without swallowing NaN/Inf.
 *
 * Returns true and stores the finite maximum in `out` (0.0 for an empty span),
 * or returns false and sets `out = quiet_NaN()` if any element is nonfinite.
 */
[[nodiscard]] inline bool finite_max_abs(std::span<const double> values, double& out) noexcept {
  double best = 0.0;
  for (double value : values) {
    if (!update_finite_max_abs(best, value)) {
      out = best;
      return false;
    }
  }
  out = best;
  return true;
}

/** Compute max_i |values[i]|, throwing `std::runtime_error` on any NaN or Inf. */
[[nodiscard]] inline double finite_max_abs(
    std::span<const double> values,
    const char* error_message = "nonfinite value in max-abs reduction") {
  double best = 0.0;
  if (!finite_max_abs(values, best)) {
    throw std::runtime_error(error_message);
  }
  return best;
}

}  // namespace generativeqc::core
