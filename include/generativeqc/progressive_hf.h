#ifndef GENERATIVEQC_PROGRESSIVE_HF_H
#define GENERATIVEQC_PROGRESSIVE_HF_H

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Request flags for generativeqc_progressive_hf_execute_v1. */
enum {
  GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES = 1u << 0,
  GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT = 1u << 1,
};

/** Projection disposition codes published by generativeqc_progressive_hf_execute_v1. */
enum {
  GENERATIVEQC_PROGRESSIVE_PROJECTION_NOT_ATTEMPTED = 0u,
  GENERATIVEQC_PROGRESSIVE_PROJECTION_ACCEPTED = 1u,
  GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED = 2u,
  GENERATIVEQC_PROGRESSIVE_PROJECTION_SKIPPED_FAILED_SOURCE = 3u,
};

/** Independent target physical residual audit disposition codes. */
enum {
  GENERATIVEQC_PROGRESSIVE_AUDIT_UNAVAILABLE = 0u,
  GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED = 1u,
  GENERATIVEQC_PROGRESSIVE_AUDIT_BUDGET_EXHAUSTED = 2u,
  GENERATIVEQC_PROGRESSIVE_AUDIT_FAILED = 3u,
};

/** Detached per-stage HF execution receipt for one progressive stage. */
typedef struct generativeqc_progressive_hf_stage_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_status status;
  generativeqc_backend executed_backend;
  uint32_t bucket_id;
  uint32_t converged;
  uint32_t iterations;
  uint32_t warm_start_used;
  uint32_t warm_start_fallback;
  uint32_t fock_builds_available;
  uint32_t precision_available;
  uint32_t initial_guess_available;
  uint32_t incremental_direct_jk_available;
  uint32_t physical_residual_available;
  double energy;
  double energy_change;
  double density_rms;
  double physical_residual_rms;
  uint64_t fock_builds;
  generativeqc_precision_provenance precision;
  generativeqc_initial_guess_diagnostic initial_guess;
  generativeqc_incremental_direct_jk_diagnostic incremental_direct_jk;
  char status_detail[512];
} generativeqc_progressive_hf_stage_result_v1;

/** Borrowed descriptors and caller-owned publication buffers for end-to-end
 * native two-stage progressive HF execution (source -> projection -> target ->
 * cleanup -> optional independent fixed-density physical audit). */
typedef struct generativeqc_progressive_hf_request_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const generativeqc_context_descriptor* source_context;
  const generativeqc_system* source_system;
  const generativeqc_system* source_auxiliary;
  const generativeqc_method_descriptor* source_method;
  const generativeqc_context_descriptor* target_context;
  const generativeqc_system* target_system;
  const generativeqc_system* target_auxiliary;
  const generativeqc_method_descriptor* target_method;
  const double* target_coordinates;
  uint64_t target_coordinate_count;
  const generativeqc_hf_fleet_projection_controls_v1* projection_controls;
  const generativeqc_hf_physical_audit_controls_v1* audit_controls;
  uint64_t audit_min_provider_host_bytes;
  uint64_t audit_device_budget_bytes;
  double* target_forces;
  uint64_t target_force_capacity;
  double* target_density;
  uint64_t target_density_capacity;
  double* audit_overlap;
  uint64_t audit_overlap_capacity;
} generativeqc_progressive_hf_request_v1;

/** Detached end-to-end progressive HF execution, projection, and audit receipt. */
typedef struct generativeqc_progressive_hf_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t projection_status;
  uint32_t audit_status;
  uint32_t target_density_retained;
  uint32_t target_spin_count;
  uint64_t target_ao_count;
  uint64_t receipt[2];
  double source_setup_seconds;
  double source_execution_seconds;
  double target_setup_seconds;
  double projection_seconds;
  double target_execution_seconds;
  double target_cleanup_seconds;
  double source_cleanup_seconds;
  double verification_seconds;
  generativeqc_progressive_hf_stage_result_v1 source;
  generativeqc_progressive_hf_stage_result_v1 target;
  generativeqc_hf_fleet_projection_item_v1 projection_item;
  double audit_energy;
  double audit_energy_difference;
  double audit_maximum_commutator;
  double audit_rms_commutator;
  uint64_t audit_fock_builds;
  uint64_t audit_auxiliary_rank;
  char audit_error[512];
  char error_detail[512];
} generativeqc_progressive_hf_result_v1;

/** @native-contract generativeqc_progressive_hf_execute_v1
 * @behavior Execute the built-in two-stage progressive HF controller natively
 * in one synchronous transaction: prepare and run the source basis stage,
 * project the converged source density into the target basis when admitted,
 * run the target basis stage, close target then source owners in reverse order,
 * and optionally run an independent fixed-density physical residual audit.
 * @inputs Current-ABI request and output pointers (set struct_size and
 * abi_version on both), borrowed source/target context, system, optional
 * auxiliary, and RHF/UHF method descriptors, projection controls, optional
 * target coordinate overrides, optional audit controls and caps, and optional
 * caller-owned output buffers for target forces, retained target density, and
 * target overlap matrix.
 * @outputs Detached per-stage execution receipts, projection disposition and
 * item receipt, lifecycle event receipt bitmasks, phase timings, optional
 * target forces and retained density, and optional physical audit diagnostics.
 * @lifetime Borrows all descriptor and buffer pointers synchronously; source
 * and target native contexts and prepared batches are created inside the call
 * and destroyed before returning (and strictly before any physical audit runs).
 * @errors Pre-execution validation failures (null or ABI-mismatched
 * descriptors, unknown or reserved flags, malformed capacities, aliased
 * buffers, or invalid control values) return non-SUCCESS before modifying
 * output, leaving error_detail untouched; native setup or stage execution
 * failures return non-SUCCESS with error_detail populated while still closing
 * every opened native owner in reverse order.
 * @execution Synchronous CPU or CUDA native HF execution using the supplied
 * source and target context descriptors with no Python stage callbacks.
 * @units Coordinates in Bohr, energies in Hartree, forces in Hartree/Bohr,
 * timings in seconds, capacities in element counts, and budgets in bytes.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_progressive_hf_execute_v1(const generativeqc_progressive_hf_request_v1* request,
                                       generativeqc_progressive_hf_result_v1* output);

#ifdef __cplusplus
}
#endif
#endif
