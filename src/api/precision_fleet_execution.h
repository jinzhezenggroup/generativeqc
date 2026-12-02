#ifndef GENERATIVEQC_INTERNAL_PRECISION_FLEET_EXECUTION_H
#define GENERATIVEQC_INTERNAL_PRECISION_FLEET_EXECUTION_H

#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_SUCCESS = 0,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_ITEM_FAILURE = 1,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CALLBACK_FATAL = 2
};

enum {
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE_BATCH = 6,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CANDIDATE = 0,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_FP64_FALLBACK = 1,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_CLASSIFY = 2,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_RELEASE = 3,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDIT = 4,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFY = 5,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPEND_CANDIDATE = 7,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_SUSPENSION_FAILURE = 8
};

enum {
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_QUALIFIED = 0,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_AUDITED = 1,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_VERIFIED = 2,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_REJECTED = 3,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_PRESERVED_FAILURE = 4,
  GENERATIVEQC_INTERNAL_PRECISION_FLEET_ITEM_FAILED = 5
};

typedef struct generativeqc_internal_precision_fleet_context_v1 {
  uint32_t struct_size, abi_version, item_count, retry_policy;
} generativeqc_internal_precision_fleet_context_v1;

typedef struct generativeqc_internal_precision_fleet_item_v1 {
  uint32_t struct_size, abi_version, policy_version, action;
  uint32_t outcome, attempted_events, completed_events, reserved;
} generativeqc_internal_precision_fleet_item_v1;

typedef int (*generativeqc_internal_precision_fleet_callback_v1)(void* state, uint32_t index,
                                                                 uint32_t event, uint32_t* decision,
                                                                 uint32_t* candidate_statuses);

/** @internal-contract generativeqc_internal_precision_fleet_execute_v2
 * @behavior Invoke the prepared candidate fleet once, then own each candidate's
 * bounded retry/classify/audit/verify state machine in source order. Suspend
 * the candidate once before the first independent owner; a failed suspension
 * is sticky and its failure is delivered to subsequent affected items without
 * another suspension attempt.
 * @inputs Item count, a disabled or budget-Fock retry policy, and a synchronous
 * event callback. The first callback executes the candidate fleet and supplies
 * its native status per item. Later decisions are only the native candidate
 * classifier's audit requirement and measured comparison pass/fail results.
 * @outputs One action, final selection outcome, and exact event progress receipt
 * per item. Recoverable item failures do not prevent later independent items.
 * Invalid descriptors dispatch no callback; invalid returned statuses prevent
 * all per-item operations.
 * @errors INVALID_ARGUMENT for invalid policy, status or callback decision;
 * ABI_MISMATCH for incompatible descriptors; INTERNAL_ERROR for fatal callback
 * failure. C++ exceptions are contained at the callback boundary.
 * @lifetime Callback/state are borrowed synchronously; no owner or pointer is
 * retained. Per-item callback errors are isolated and recorded as failed.
 * @execution Allocation-free host policy; backend operations and their resource
 * leases are invoked only for native-selected events.
 * @units Status/action/outcome/event values are enum codes; masks are event bits.
 */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_fleet_execute_v2(
    const generativeqc_internal_precision_fleet_context_v1* context, uint32_t* candidate_statuses,
    generativeqc_internal_precision_fleet_callback_v1 callback, void* state,
    generativeqc_internal_precision_fleet_item_v1* output);

#ifdef __cplusplus
}
#endif

#endif
