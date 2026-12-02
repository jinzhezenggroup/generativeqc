#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

#include "api/precision_fleet_execution.h"
#include "generativeqc/precision_admission.h"

namespace generativeqc::runtime {

inline std::uint32_t precision_candidate_action(
    const generativeqc_precision_candidate_action_context_v1& context) noexcept {
  if (context.candidate_status == GENERATIVEQC_STATUS_SUCCESS)
    return GENERATIVEQC_PRECISION_CANDIDATE_ACTION_VALIDATE;
  if (context.retry_policy == GENERATIVEQC_PRECISION_CANDIDATE_RETRY_BUDGET_FOCK &&
      context.candidate_status == GENERATIVEQC_STATUS_NUMERICAL_FAILURE)
    return GENERATIVEQC_PRECISION_CANDIDATE_ACTION_RETRY_FP64;
  return GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE;
}

/** Run per-item validation as native-owned control, isolating recoverable item
 * failures while preserving fatal callback errors and exact event progress. */
inline generativeqc_status run_precision_fleet_execution(
    const generativeqc_internal_precision_fleet_context_v1& context,
    std::uint32_t* candidate_statuses, generativeqc_internal_precision_fleet_callback_v1 callback,
    void* state, generativeqc_internal_precision_fleet_item_v1* output) noexcept {
  if (!context.item_count) return GENERATIVEQC_STATUS_SUCCESS;
  std::fill_n(candidate_statuses, context.item_count, ~std::uint32_t{});
  std::uint32_t decision{};
  int callback_status{};
  try {
    callback_status =
        callback(state, ~std::uint32_t{}, GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE_BATCH,
                 &decision, candidate_statuses);
  } catch (...) {
    callback_status = GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_FATAL;
  }
  if (callback_status != GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_SUCCESS)
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  if (decision) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (std::uint32_t index = 0; index != context.item_count; ++index)
    if (candidate_statuses[index] > GENERATIVEQC_STATUS_RESOURCE_LIMIT)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  bool candidate_suspended = false;
  bool suspension_failed = false;
  for (std::uint32_t index = 0; index != context.item_count; ++index) {
    auto& item = output[index];
    item = {sizeof(item),
            GENERATIVEQC_ABI_VERSION,
            1,
            GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE,
            GENERATIVEQC_INTERNAL_PRECISION_FLEET_ITEM_FAILED,
            0,
            0,
            0};
    const generativeqc_precision_candidate_action_context_v1 action_context{
        sizeof(action_context), GENERATIVEQC_ABI_VERSION, context.retry_policy,
        candidate_statuses[index]};
    item.action = precision_candidate_action(action_context);
    if (item.action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_PRESERVE_FAILURE) {
      item.outcome = GENERATIVEQC_INTERNAL_PRECISION_FLEET_PRESERVED_FAILURE;
      continue;
    }

    bool item_failed = false;
    bool fatal = false;
    generativeqc_status failure_status = GENERATIVEQC_STATUS_SUCCESS;
    const auto invoke = [&](std::uint32_t event, bool decision) {
      const auto bit = std::uint32_t{1} << event;
      item.attempted_events |= bit;
      std::uint32_t value{};
      int callback_status{};
      try {
        callback_status = callback(state, index, event, &value, nullptr);
      } catch (...) {
        callback_status = GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_FATAL;
      }
      if (callback_status == GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_ITEM_FAILURE) {
        item_failed = true;
        return std::uint32_t{};
      }
      if (callback_status != GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_SUCCESS) {
        fatal = true;
        failure_status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
        return std::uint32_t{};
      }
      if (value > (decision ? 1u : 0u)) {
        fatal = true;
        failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        return std::uint32_t{};
      }
      item.completed_events |= bit;
      return value;
    };

    const auto suspend_candidate = [&] {
      if (candidate_suspended) return;
      const auto event = suspension_failed
                             ? GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPENSION_FAILURE
                             : GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPEND_CANDIDATE;
      invoke(event, false);
      if (suspension_failed && !item_failed && !fatal) {
        fatal = true;
        failure_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (item_failed) suspension_failed = true;
      if (!item_failed && !fatal) candidate_suspended = true;
    };
    const auto initial_event = item.action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_RETRY_FP64
                                   ? GENERATIVEQC_INTERNAL_PRECISION_FLEET_FP64_FALLBACK
                                   : GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE;
    if (item.action == GENERATIVEQC_PRECISION_CANDIDATE_ACTION_RETRY_FP64) {
      suspend_candidate();
      if (fatal) return failure_status;
      if (item_failed) continue;
    }
    invoke(initial_event, false);
    if (item_failed || fatal) {
      if (fatal) return failure_status;
      continue;
    }
    const auto needs_audit = invoke(GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY, true);
    if (item_failed || fatal) {
      if (fatal) return failure_status;
      continue;
    }
    if (!needs_audit) {
      item.outcome = GENERATIVEQC_INTERNAL_PRECISION_FLEET_QUALIFIED;
      continue;
    }
    invoke(GENERATIVEQC_INTERNAL_PRECISION_FLEET_RELEASE, false);
    if (item_failed || fatal) {
      if (fatal) return failure_status;
      continue;
    }
    suspend_candidate();
    if (fatal) return failure_status;
    if (item_failed) continue;
    const auto audit_met = invoke(GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT, true);
    if (item_failed || fatal) {
      if (fatal) return failure_status;
      continue;
    }
    if (audit_met) {
      item.outcome = GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDITED;
      continue;
    }
    const auto verification_met = invoke(GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFY, true);
    if (item_failed || fatal) {
      if (fatal) return failure_status;
      continue;
    }
    item.outcome = verification_met ? GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFIED
                                    : GENERATIVEQC_INTERNAL_PRECISION_FLEET_REJECTED;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Own the bounded candidate/auditor execution order, not numerical admission
 * or observable measurement. Callbacks preserve their prepared/candidate leases
 * and release transient auditor owners themselves, including on failure. */
inline generativeqc_status run_precision_execution(
    const generativeqc_precision_execution_context_v1& context,
    generativeqc_precision_execution_callback_v1 callback, void* state,
    generativeqc_precision_execution_receipt_v1& receipt) noexcept {
  receipt = {
      sizeof(receipt), GENERATIVEQC_ABI_VERSION, 1, 0, 0, GENERATIVEQC_PRECISION_EXECUTION_FAILED};
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  auto invoke = [&](std::uint32_t event, bool decision) -> std::pair<int, std::uint32_t> {
    const auto bit = std::uint32_t{1} << event;
    receipt.attempted_events |= bit;
    std::uint32_t result{};
    int callback_status{};
    try {
      callback_status = callback(state, event, &result);
    } catch (...) {
      callback_status = GENERATIVEQC_PRECISION_CALLBACK_ERROR;
    }
    if (callback_status != GENERATIVEQC_PRECISION_CALLBACK_SUCCESS) {
      status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
      return {callback_status, 0};
    }
    if (result > (decision ? 1u : 0u)) {
      status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      return {GENERATIVEQC_PRECISION_CALLBACK_ERROR, 0};
    }
    receipt.completed_events |= bit;
    return {GENERATIVEQC_PRECISION_CALLBACK_SUCCESS, result};
  };

  const auto candidate = invoke(GENERATIVEQC_PRECISION_EXECUTE_CANDIDATE, false);
  if (candidate.first == GENERATIVEQC_PRECISION_CALLBACK_RETRY && context.retry_candidate) {
    status = GENERATIVEQC_STATUS_SUCCESS;
    invoke(GENERATIVEQC_PRECISION_EXECUTE_FP64_FALLBACK, false);
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto classification = invoke(GENERATIVEQC_PRECISION_CLASSIFY_CANDIDATE, true);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (classification.second) {
    receipt.outcome = GENERATIVEQC_PRECISION_EXECUTION_QUALIFIED;
    return status;
  }
  invoke(GENERATIVEQC_PRECISION_RELEASE_CANDIDATE, false);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto audit = invoke(GENERATIVEQC_PRECISION_EXECUTE_AUDIT, true);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (audit.second) {
    receipt.outcome = GENERATIVEQC_PRECISION_EXECUTION_AUDITED;
    return status;
  }
  const auto verification = invoke(GENERATIVEQC_PRECISION_VERIFY_FALLBACK, true);
  if (status == GENERATIVEQC_STATUS_SUCCESS)
    receipt.outcome = verification.second ? GENERATIVEQC_PRECISION_EXECUTION_VERIFIED
                                          : GENERATIVEQC_PRECISION_EXECUTION_REJECTED;
  return status;
}

}  // namespace generativeqc::runtime
