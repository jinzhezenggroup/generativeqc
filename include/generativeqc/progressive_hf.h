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

/** Bounded maximum number of candidate source stages for adaptive progressive HF. */
enum {
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_MAX_SOURCES = 4u,
};

/** Candidate source evidence flags for generativeqc_progressive_hf_execute_adaptive_v1. */
enum {
  GENERATIVEQC_PROGRESSIVE_SOURCE_COST_PRESENT = 1u << 0,
  GENERATIVEQC_PROGRESSIVE_SOURCE_ERROR_PRESENT = 1u << 1,
  GENERATIVEQC_PROGRESSIVE_SOURCE_EVIDENCE_OBSERVED = 1u << 2,
  GENERATIVEQC_PROGRESSIVE_SOURCE_CONDITION_PRESENT = 1u << 3,
};

/** Adaptive control flags for generativeqc_progressive_hf_execute_adaptive_v1. */
enum {
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FOCK_BUDGET_PRESENT = 1u << 0,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_COST_BUDGET_PRESENT = 1u << 1,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_COST_PRESENT = 1u << 2,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_START_ACTIVE = 1u << 3,
};

/** High-level adaptive schedule decision codes. */
enum {
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY = 0u,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_SINGLE_SOURCE = 1u,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_PROMOTED_SOURCE = 2u,
  GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY = 3u,
};

/** Machine-readable adaptive decision and fallback reason codes. */
enum {
  GENERATIVEQC_PROGRESSIVE_REASON_NONE = 0u,
  GENERATIVEQC_PROGRESSIVE_REASON_NO_SOURCES = 1u,
  GENERATIVEQC_PROGRESSIVE_REASON_TINY_TARGET = 2u,
  GENERATIVEQC_PROGRESSIVE_REASON_COST_RATIO = 3u,
  GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING = 4u,
  GENERATIVEQC_PROGRESSIVE_REASON_ESTIMATOR_CONDITIONING = 5u,
  GENERATIVEQC_PROGRESSIVE_REASON_BUDGET_EXCEEDED = 6u,
  GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_UNSUPPORTED = 7u,
  GENERATIVEQC_PROGRESSIVE_REASON_SOURCE_FAILED = 8u,
  GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_REJECTED = 9u,
  GENERATIVEQC_PROGRESSIVE_REASON_STOPPED_WITHIN_HYSTERESIS = 10u,
  GENERATIVEQC_PROGRESSIVE_REASON_PROMOTED_BEYOND_HYSTERESIS = 11u,
  GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET = 12u,
};

/** Per-candidate source disposition codes. */
enum {
  GENERATIVEQC_PROGRESSIVE_SOURCE_NOT_EVALUATED = 0u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_COST = 1u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING = 2u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET = 3u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_UNSUPPORTED = 4u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_STOPPED_EARLIER = 5u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_SEEDED_TARGET = 6u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_PROMOTED = 7u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_FAILED = 8u,
  GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_PROJECTION_REJECTED = 9u,
};

/** One candidate source stage specification for bounded adaptive progressive HF. */
typedef struct generativeqc_progressive_hf_source_spec_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  const generativeqc_context_descriptor* context;
  const generativeqc_system* system;
  const generativeqc_system* auxiliary;
  const generativeqc_method_descriptor* method;
  double estimated_cost_units;
  double error_estimate;
  double error_allowance;
  double estimator_condition;
} generativeqc_progressive_hf_source_spec_v1;

/** Caller-owned bounds, conditioning limits, cost ratio, and hysteresis thresholds. */
typedef struct generativeqc_progressive_hf_adaptive_controls_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t minimum_target_ao;
  uint64_t maximum_total_iterations;
  uint64_t maximum_total_fock_builds;
  uint64_t reserved_target_iterations;
  double maximum_estimated_cost_units;
  double target_estimated_cost_units;
  double maximum_source_cost_fraction;
  double maximum_overlap_condition;
  double maximum_condition_estimate;
  double enter_ratio;
  double release_ratio;
  double promotion_residual_target;
} generativeqc_progressive_hf_adaptive_controls_v1;

/** Borrowed descriptors and caller-owned output buffers for bounded adaptive
 * native progressive HF execution with mandatory exact target verification. */
typedef struct generativeqc_progressive_hf_adaptive_request_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t source_count;
  const generativeqc_progressive_hf_source_spec_v1* sources;
  const generativeqc_progressive_hf_adaptive_controls_v1* adaptive_controls;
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
} generativeqc_progressive_hf_adaptive_request_v1;

/** Detached per-candidate source decision, diagnostics, and execution receipt. */
typedef struct generativeqc_progressive_hf_adaptive_source_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t disposition;
  uint32_t reason_code;
  uint32_t executed;
  uint32_t hysteresis_active_after;
  uint32_t trial_projection_available;
  uint32_t reserved;
  uint64_t ao_count;
  double overlap_condition_number;
  double relative_cost_ratio;
  double trial_projection_residual;
  double decision_ratio;
  double setup_seconds;
  double execution_seconds;
  double projection_seconds;
  double cleanup_seconds;
  generativeqc_progressive_hf_stage_result_v1 stage;
  generativeqc_hf_fleet_projection_item_v1 projection_item;
  char reason_detail[256];
} generativeqc_progressive_hf_adaptive_source_result_v1;

/** Detached end-to-end adaptive progressive HF decision, stage provenance, and audit receipt. */
typedef struct generativeqc_progressive_hf_adaptive_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t decision;
  uint32_t reason_code;
  uint32_t source_count;
  uint32_t executed_source_count;
  int32_t selected_source_index;
  uint32_t projection_status;
  uint32_t audit_status;
  uint32_t target_density_retained;
  uint32_t target_spin_count;
  uint32_t hysteresis_active_final;
  uint32_t total_fock_builds_available;
  uint32_t reserved;
  uint64_t target_ao_count;
  uint64_t total_iterations;
  uint64_t total_fock_builds;
  double target_overlap_condition_number;
  double preflight_seconds;
  double target_setup_seconds;
  double final_projection_seconds;
  double target_execution_seconds;
  double target_cleanup_seconds;
  double verification_seconds;
  generativeqc_progressive_hf_adaptive_source_result_v1
      sources[GENERATIVEQC_PROGRESSIVE_ADAPTIVE_MAX_SOURCES];
  generativeqc_progressive_hf_stage_result_v1 target;
  generativeqc_hf_fleet_projection_item_v1 final_projection_item;
  double audit_energy;
  double audit_energy_difference;
  double audit_maximum_commutator;
  double audit_rms_commutator;
  uint64_t audit_fock_builds;
  uint64_t audit_auxiliary_rank;
  char decision_detail[512];
  char audit_error[512];
  char error_detail[512];
} generativeqc_progressive_hf_adaptive_result_v1;

/** @native-contract generativeqc_progressive_hf_execute_adaptive_v1
 * @behavior Execute the bounded adaptive native progressive HF controller in
 * one synchronous transaction: preflight target and candidate source overlap
 * conditioning, cost ratios, estimator conditioning, and remaining work/cost
 * budgets; adaptively skip staging (target-only), stop at a cheaper
 * intermediate source, or promote through up to four ordered candidate sources
 * using overlap-projection diagnostics and enter/release hysteresis; always
 * finish by executing the exact target model with strict cold fallback on any
 * source failure, conditioning refusal, or projection rejection; close all
 * prepared owners before running the optional independent fixed-density target
 * physical residual audit.
 * @inputs Current-ABI adaptive request and output pointers (set struct_size
 * and abi_version on both), zero to four ordered candidate source descriptors,
 * caller-owned adaptive controls (conditioning, cost, budget, and hysteresis
 * thresholds), borrowed target context, system, optional auxiliary, and RHF/UHF
 * method descriptors, projection controls, optional target coordinate
 * overrides, optional audit controls and caps, and optional caller-owned output
 * buffers for target forces, retained target density, and target overlap.
 * @outputs Detached adaptive decision and reason codes, per-candidate source
 * conditioning/cost/projection/hysteresis provenance and stage receipts,
 * selected source index (-1 for target-only or cold fallback), total executed
 * iterations and Fock builds, exact target stage receipt, final projection
 * disposition, phase timings, optional target forces and retained density, and
 * optional independent physical audit diagnostics.
 * @lifetime Borrows all descriptor and buffer pointers synchronously; candidate
 * source and target native contexts and prepared batches are owned inside the
 * call via RAII, at most two prepared HF owners are live simultaneously, and
 * every prepared owner is destroyed before the independent physical audit runs
 * or before returning on error.
 * @errors Pre-execution validation failures (null or ABI-mismatched
 * descriptors, source_count above four, unknown or reserved flags, invalid
 * hysteresis or conditioning bounds, malformed capacities, aliased buffers, or
 * method mismatches) return non-SUCCESS before modifying output; native setup
 * or unrecoverable execution failures return non-SUCCESS with error_detail
 * populated while closing every opened native owner; conditioning refusals,
 * budget limits, source nonconvergence, and projection rejections fail closed
 * to strict cold target execution and report honest provenance.
 * @execution Synchronous CPU or CUDA native HF execution using the supplied
 * source and target context descriptors with no Python stage callbacks.
 * @units Coordinates in Bohr, energies in Hartree, forces in Hartree/Bohr,
 * timings in seconds, capacities in element counts, condition numbers and
 * hysteresis ratios dimensionless, and memory budgets in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_progressive_hf_execute_adaptive_v1(
    const generativeqc_progressive_hf_adaptive_request_v1* request,
    generativeqc_progressive_hf_adaptive_result_v1* output);

#ifdef __cplusplus
}
#endif
#endif
