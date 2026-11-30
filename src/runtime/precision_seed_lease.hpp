#pragma once

#include <cstdint>

#include "generativeqc/precision_admission.h"

namespace generativeqc::runtime {

/** Check whether required and optional seed bytes fit without overflowing. */
inline bool precision_seed_lease_bytes_fit(std::uint64_t required_bytes,
                                           std::uint64_t optional_bytes,
                                           std::uint64_t maximum_bytes) noexcept {
  return required_bytes <= maximum_bytes && optional_bytes <= maximum_bytes - required_bytes;
}

inline std::uint32_t precision_audit_seed_action(
    const generativeqc_precision_audit_seed_action_context_v1& context) noexcept {
  if (!context.seed_present) return GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_COLD;
  if (!context.identity_matches) return GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_DROP_STALE;
  if (context.role == GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT)
    return GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_RESTORE;
  return GENERATIVEQC_PRECISION_AUDIT_SEED_ACTION_KEEP_COLD;
}

/** Select optional history capture without changing audit or failure outcomes. */
inline std::uint32_t precision_audit_seed_capture(
    const generativeqc_precision_audit_seed_capture_context_v1& context) noexcept {
  if (context.role != GENERATIVEQC_PRECISION_AUDIT_SEED_ROLE_AUDIT || !context.audit_succeeded ||
      !context.warm_start_updates)
    return GENERATIVEQC_PRECISION_AUDIT_SEED_CAPTURE_SKIP;
  return GENERATIVEQC_PRECISION_AUDIT_SEED_CAPTURE_RETAIN;
}

}  // namespace generativeqc::runtime
