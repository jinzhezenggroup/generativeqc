#ifndef GENERATIVEQC_CBS_EXECUTION_H
#define GENERATIVEQC_CBS_EXECUTION_H

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Borrowed native inputs for one canonical basis slot in the CBS schedule. */
typedef struct generativeqc_cbs_group_input_v1 {
  const generativeqc_system* system;
  const generativeqc_method_descriptor* method;
} generativeqc_cbs_group_input_v1;

/** Inputs for one synchronous execution of the native CBS schedule. */
typedef struct generativeqc_cbs_execution_descriptor_v1 {
  uint32_t struct_size, abi_version;
  const generativeqc_cbs_schedule_descriptor_v1* schedule;
  const generativeqc_cbs_extrapolation_plan_v1* extrapolation;
  /** One entry per unique schedule group, in schedule order. */
  const generativeqc_cbs_group_input_v1* groups;
  size_t group_count;
  generativeqc_property_flags properties;
  /** Force requests need at least fourteen xyz blocks of staging capacity. */
  uint64_t maximum_staging_bytes;
  /** Optional shared CUDA resource ledger for every sequential basis group. */
  const generativeqc_device_resources* device_resources;
} generativeqc_cbs_execution_descriptor_v1;

/** Detached summary for one observable role; repeated roles share one endpoint. */
typedef struct generativeqc_cbs_component_summary_v1 {
  generativeqc_method method;
  uint32_t basis_slot, iterations;
  generativeqc_backend executed_backend;
  double energy, energy_change, density_rms;
} generativeqc_cbs_component_summary_v1;

/** Diagnostics copied from one group owner before that owner is released. */
typedef struct generativeqc_cbs_group_diagnostic_v1 {
  double elapsed_seconds;
  generativeqc_correlation_diagnostic primary_correlation, mp2_companion;
  generativeqc_cc_performance_diagnostic cc_performance;
  generativeqc_scf_diagnostic scf;
  generativeqc_initial_guess_diagnostic initial_guess;
  generativeqc_precision_provenance precision;
  generativeqc_precision_work_detail precision_work;
  int32_t precision_work_status;
  const generativeqc_precision_work_event* precision_work_events;
  const generativeqc_precision_operator_record* precision_work_operators;
  generativeqc_incremental_direct_jk_diagnostic incremental_direct_jk;
  int32_t cc_precision_status;
  uint64_t cc_precision[6];
  int32_t df_response_status;
  uint64_t df_response_counters[12];
  double df_response_seconds[3];
  int32_t gradient_precision_status;
  uint64_t gradient_precision[10];
} generativeqc_cbs_group_diagnostic_v1;

/** Complete composite energies and six component roles.
 * If forces were requested, force_blocks has ten xyz blocks in order: total,
 * HF limit, MP2 correlation limit, CCSD(T) correction, then the six CBS roles.
 * force_capacity counts doubles, not bytes.
 */
typedef struct generativeqc_cbs_execution_result_v1 {
  uint32_t struct_size, abi_version;
  double energy[4];
  generativeqc_cbs_component_summary_v1 components[6];
  double* force_blocks;
  size_t force_capacity;
  uint64_t staging_bytes;
  uint32_t group_count;
  generativeqc_cbs_group_diagnostic_v1 groups[3];
} generativeqc_cbs_execution_result_v1;

/** @native-contract generativeqc_cbs_execute_v1
 * @behavior Execute one prepared same-reference owner per scheduled basis group,
 * release it before preparing the next, and compose completed observables with
 * generativeqc_cbs_compose_v1. No component equations are reimplemented.
 * @inputs Current-ABI schedule, extrapolation plan, context, and one validated
 * system plus primary method descriptor per unique group in schedule order. Each
 * method and fitting mode must match the native schedule. CPU fitting is limited
 * to unrestricted correlation-fitted groups with a conventional UHF reference;
 * restricted fitted CCSD(T) and fitted HF references are not admitted. CUDA
 * retains its existing fitted modes. Systems must share
 * geometry, charge, multiplicity, basis representation, and scalar ECP Hamiltonian;
 * basis identities and basis-family consistency remain caller attestations. The
 * context selects the existing CPU or CUDA correlated path. CPU/CUDA methods,
 * fitting support, and per-group correlation budgets retain ordinary prepare
 * semantics. Request energy, or energy and forces. Force mode needs ten output
 * xyz blocks disjoint from the result descriptor and a staging cap for fourteen
 * xyz blocks. Optional device_resources binds every group to the same CUDA ledger.
 * @outputs Atomically publishes four composite energies, six role summaries,
 * detached group diagnostics, elapsed group times, and optional composite plus
 * component forces. Diagnostics are copied before each group owner is destroyed.
 * Variable-length precision-work rows remain owned by the result until
 * generativeqc_cbs_execution_result_release_v1 is called exactly once.
 * @errors INVALID_ARGUMENT for inconsistent inputs, ABI_MISMATCH for incompatible
 * descriptor headers, OUT_OF_MEMORY for insufficient force staging, and the first
 * native preparation/execution/composition failure otherwise. Nonconvergence and
 * backend substitution fail the transaction. Result and force storage are unchanged
 * on every failure.
 * @lifetime Borrows inputs and output only for the call. Each calculation and its
 * isolated context workspace are destroyed before the next group. No callback,
 * Python execution, retry, or group owner survives the call.
 * @execution Synchronous and serialized by the supplied context lock. The native
 * schedule and composer perform host planning/composition; existing method owners
 * perform all electronic work.
 * @units Energies are Hartree, forces Hartree/Bohr, staging bytes, and timing seconds.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cbs_execute_v1(
    generativeqc_context* context, const generativeqc_cbs_execution_descriptor_v1* descriptor,
    generativeqc_cbs_execution_result_v1* output);

/** Release variable-length diagnostic rows returned by one successful CBS transaction.
 * Fixed-size summaries and caller-owned force storage are not freed. A result may be
 * released once; initialize pointer fields to NULL before execution. */
/** @native-contract generativeqc_cbs_execution_result_release_v1
 * @behavior Release variable-length CBS precision-work rows owned by a completed result.
 * @inputs A full-size current-ABI result previously returned by generativeqc_cbs_execute_v1.
 * @outputs All library-owned row pointers are cleared. Fixed diagnostic summaries remain.
 * @errors ABI_MISMATCH for an incompatible result descriptor; INVALID_ARGUMENT for NULL.
 * @lifetime Call exactly once for each successful transaction before reusing or discarding
 * the result descriptor. Force buffers remain caller-owned.
 * @execution Synchronous; releases only detached telemetry and no native calculation owner.
 * @units Event/operator row counts follow the embedded precision-work detail descriptor.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_cbs_execution_result_release_v1(generativeqc_cbs_execution_result_v1* result);

#ifdef __cplusplus
}
#endif

#endif
