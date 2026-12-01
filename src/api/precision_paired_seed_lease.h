#pragma once

#include "generativeqc/precision_admission.h"
#include "generativeqc/warm_seed.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct generativeqc_precision_seed_history generativeqc_precision_seed_history;

enum {
  GENERATIVEQC_PRECISION_SEED_QUERY = 0,
  GENERATIVEQC_PRECISION_SEED_CAPTURE = 1,
  GENERATIVEQC_PRECISION_SEED_RESTORE = 2,
  GENERATIVEQC_PRECISION_SEED_DROP = 3,
};

typedef struct generativeqc_precision_seed_receipt_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t numeric_bytes;
  uint64_t largest_density_bytes;
  uint64_t total_numeric_bytes;
  uint32_t present;
  uint32_t identity_matches;
} generativeqc_precision_seed_receipt_v1;

/* Private binding for the precision facade. Slot 0 is the candidate fleet;
 * slot 1+i is the ordinary auditor for item i. Fallback verification has no
 * slot. The caller serializes access and supplies a NUL-terminated identity
 * binding the solver configuration, input topology and reference geometry. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_create_v1(
    uint32_t audit_slots, uint64_t maximum_numeric_bytes,
    generativeqc_precision_seed_history** out);

GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_apply_v1(
    generativeqc_precision_seed_history* history, uint32_t action, uint32_t slot,
    generativeqc_batch* batch, const char* identity, uint64_t capture_envelope,
    generativeqc_precision_seed_receipt_v1* receipt);

/* Derive an auditor-slot action from its stored identity without mutating the
 * history. Slot 0 is reserved for the candidate and is not an audit slot. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_audit_action_v1(
    generativeqc_precision_seed_history* history, uint32_t slot, uint32_t role,
    const char* identity, generativeqc_precision_audit_seed_action_v1* output);

GENERATIVEQC_API void generativeqc_internal_precision_seed_history_destroy_v1(
    generativeqc_precision_seed_history* history);

#ifdef __cplusplus
}
#endif
