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

typedef struct generativeqc_precision_audit_controls_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t role;
  uint32_t reserved;
  double energy_tolerance;
  double density_tolerance;
  double screening_tolerance;
} generativeqc_precision_audit_controls_v1;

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

/* Restore and consume slot 0 only on success. The caller supplies whether its
 * staged facade metadata expects a populated slot. A cold slot needs no restore. */
GENERATIVEQC_API generativeqc_status
generativeqc_internal_precision_seed_history_restore_candidate_consume_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch* batch, const char* identity,
    uint32_t expected_present);

/* Capture the warm-enabled candidate into slot 0, stage its per-item transport
 * diagnostics, then consume and destroy the native batch. All output descriptors
 * must be initialized by the caller. Failures preserve the prior slot, batch
 * handle and output storage. The caller serializes history access and guarantees
 * exclusive ownership of the batch with no live sidecars. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_suspend_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch** batch, const char* identity,
    uint64_t capture_envelope, generativeqc_precision_seed_receipt_v1* receipt,
    generativeqc_ks_transport_diagnostic* transport, uint32_t count);

/* Optional candidate replay for a provider-free, host-priced KS recipe. A zero
 * quote denotes a batch that cannot detach such a recipe. The original context
 * must stay alive through replay; the batch and all providers are destroyed. */
GENERATIVEQC_API uint64_t
generativeqc_internal_precision_seed_history_replay_bytes_v1(const generativeqc_batch* batch);
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_suspend_replay_v1(
    generativeqc_precision_seed_history* history, generativeqc_batch** batch, const char* identity,
    uint64_t capture_envelope, uint64_t replay_envelope,
    generativeqc_precision_seed_receipt_v1* receipt,
    generativeqc_ks_transport_diagnostic* transport, uint32_t count);
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_resume_v1(
    generativeqc_precision_seed_history* history, generativeqc_context* context,
    const char* identity, uint32_t expected_present, uint32_t warm_updates,
    generativeqc_batch** batch);

/* Build one independent FP64 KS auditor from the detached candidate recipe.
 * The recipe identity is the one used to suspend that candidate. Coordinates
 * are mandatory and become the reference geometry; no Python method plan is
 * consulted. On failure both output descriptors are unchanged. */
GENERATIVEQC_API generativeqc_status
generativeqc_internal_precision_seed_history_prepare_auditor_v1(
    generativeqc_precision_seed_history* history, generativeqc_context* context,
    const char* candidate_identity, uint32_t index, uint32_t role, const double* coordinates,
    uint64_t coordinate_count, generativeqc_precision_audit_controls_v1* controls,
    generativeqc_batch** batch);

/* Capture one independent auditor into its nonzero slot, then consume and
 * destroy its warm-enabled native batch. The paired lease preserves candidate
 * capacity and other auditor slots. Failure leaves the old slot and batch
 * handle intact. The caller stages facade metadata first and guarantees that
 * this batch is exclusive and has no live sidecars. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_precision_seed_history_suspend_audit_v1(
    generativeqc_precision_seed_history* history, uint32_t slot, generativeqc_batch** batch,
    const char* identity, uint64_t capture_envelope,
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
