#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

#include "runtime/bounded_workspace.hpp"

namespace generativeqc::scf {

struct DirectResponseRowCapacity {
  std::size_t pairs{}, stride{}, products{}, row_bytes{}, canonical_values{}, certificate_bytes{},
      window_values{}, peak_bytes{};

  bool replaces_overlapping_tables(std::size_t allowance) const noexcept {
    return row_bytes > allowance || canonical_values > (allowance - row_bytes) / sizeof(double);
  }
};

/** Resource contract for full-range J rows. The temporary producer writes at
 * most one window; the complete aligned pair matrix is charged throughout. */
inline bool direct_response_row_capacity(std::size_t order, std::size_t allowance,
                                         std::size_t max_products,
                                         DirectResponseRowCapacity& result) noexcept {
  using runtime::checked_add;
  using runtime::checked_multiply;
  DirectResponseRowCapacity plan;
  std::size_t twice_pairs{}, next{}, two_values{}, row_values{}, certificate_values{};
  if (order < 32 || order > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      !checked_multiply(order, order + 1, twice_pairs))
    return false;
  plan.pairs = twice_pairs / 2;
  if (!checked_add(plan.pairs, 31, next) ||
      !checked_multiply(plan.pairs, plan.pairs, plan.products) || plan.products > max_products ||
      !checked_add(plan.pairs, 1, next) || !checked_multiply(plan.pairs, next, two_values))
    return false;
  plan.canonical_values = two_values / 2;
  plan.stride = (plan.pairs + 31) / 32 * 32;
  if (!checked_multiply(plan.pairs, plan.stride, row_values) ||
      !checked_multiply(row_values, sizeof(double), plan.row_bytes) ||
      !checked_multiply(order, order, certificate_values) ||
      !checked_multiply(certificate_values, sizeof(double), plan.certificate_bytes) ||
      !checked_add(plan.row_bytes, plan.certificate_bytes, plan.peak_bytes) ||
      plan.peak_bytes >= allowance)
    return false;
  constexpr std::size_t preferred_window = (8ULL << 20) / sizeof(double);
  plan.window_values = std::min(
      {preferred_window, plan.canonical_values, (allowance - plan.peak_bytes) / sizeof(double)});
  // Do not make a nearly exhausted lease submit an unbounded sequence of tiny
  // CUDA launches. The same finite launch census admits a short final window.
  constexpr std::size_t max_windows = 4096;
  constexpr std::size_t extra_bucket_tails = 28 - 1;
  if (!plan.window_values ||
      (plan.canonical_values - 1) / plan.window_values >= max_windows - extra_bucket_tails)
    return false;
  plan.peak_bytes += plan.window_values * sizeof(double);
  result = plan;
  return true;
}

/** For a general signed density, every AO output has at most order² omitted
 * terms. A binary threshold makes the FP64 comparison conservative and keeps
 * their aggregate below 2^-54 ||D||_max. Never loosen the incumbent floor. */
inline double direct_response_zero_bound(std::size_t order) noexcept {
  const auto ceil_log_order = order ? static_cast<int>(std::bit_width(order - 1)) : 0;
  return std::ldexp(1.0, std::min(-70, -54 - 2 * ceil_log_order));
}

}  // namespace generativeqc::scf
