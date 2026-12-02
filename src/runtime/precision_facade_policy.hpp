#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "api/precision_facade_policy.h"

namespace generativeqc::runtime {

/** Shared strict reference recipe and model-default merge. Tolerances are
 * solver controls, never residual-to-observable error estimates. */
inline bool precision_facade_controls(std::uint32_t role, std::uint32_t override_mask,
                                      const std::array<double, 3>& defaults,
                                      const std::array<double, 3>& requested,
                                      std::array<double, 3>& controls) noexcept {
  if (role > GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_VERIFY || override_mask > 7) return false;
  constexpr std::array<double, 3> strict{1e-12, 1e-10, 1e-14};
  const auto& ceilings =
      role == GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_DEFAULT ? defaults : strict;
  std::array<double, 3> selected{};
  for (unsigned i = 0; i < selected.size(); ++i) {
    if (!std::isfinite(ceilings[i]) || ceilings[i] <= 0) return false;
    if (override_mask & (1U << i)) {
      if (!std::isfinite(requested[i]) || requested[i] <= 0) return false;
      selected[i] = std::min(ceilings[i], requested[i]);
    } else {
      selected[i] = ceilings[i];
    }
    if (role == GENERATIVEQC_INTERNAL_PRECISION_CONTROLS_VERIFY) selected[i] *= 0.1;
    if (!std::isfinite(selected[i]) || selected[i] <= 0) return false;
  }
  controls = selected;
  return true;
}

inline generativeqc_internal_precision_facade_route_result_v1 precision_facade_route(
    std::uint32_t flags) noexcept {
  generativeqc_internal_precision_facade_route_result_v1 result{
      sizeof(result),
      GENERATIVEQC_ABI_VERSION,
      GENERATIVEQC_INTERNAL_PRECISION_KEEP,
      GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_NONE,
      0,
      {}};
  const auto has = [flags](auto bit) { return (flags & bit) != 0; };
  const auto append = [&](auto mode) { result.modes[result.attempt_count++] = mode; };
  const bool method = has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_METHOD_TRANSPORT);
  if (has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_PROPERTY_QUERY)) {
    if (has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_MISSING_PROPERTY)) {
      result.route = GENERATIVEQC_INTERNAL_PRECISION_PROPERTY_FALLBACK;
      if (method) result.transport = GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_METHOD;
      append(GENERATIVEQC_PRECISION_FP64);
    }
    return result;
  }
  const bool cuda = has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_CUDA);
  const bool ks = has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_KS);
  if (has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_HAS_BUDGET)) {
    if (!cuda || (!ks && !method)) {
      result.route = GENERATIVEQC_INTERNAL_PRECISION_BUDGET_BACKEND_UNAVAILABLE;
      return result;
    }
    result.route = GENERATIVEQC_INTERNAL_PRECISION_BUDGET_ATTEMPTS;
    result.transport = method ? GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_METHOD
                              : GENERATIVEQC_INTERNAL_PRECISION_TRANSPORT_LEGACY_KS;
    if (!method || (ks && (has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_FOCK) ||
                           !has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_NONLOCAL))))
      append(GENERATIVEQC_PRECISION_AUTO);
    if (method) append(GENERATIVEQC_PRECISION_FP64);
    return result;
  }
  if (has(GENERATIVEQC_INTERNAL_PRECISION_ROUTE_AUDIT_AUTO)) {
    result.route = cuda ? GENERATIVEQC_INTERNAL_PRECISION_AUTO_ATTEMPT
                        : GENERATIVEQC_INTERNAL_PRECISION_AUTO_BACKEND_UNAVAILABLE;
    if (cuda) append(GENERATIVEQC_PRECISION_AUTO);
  }
  return result;
}

}  // namespace generativeqc::runtime
