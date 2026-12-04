#ifndef GENERATIVEQC_C_API_RESOURCES_CBS_H
#define GENERATIVEQC_C_API_RESOURCES_CBS_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error \
    "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/resources_cbs.h> directly."
#endif

/* Device/host resource descriptors and CBS/HF-verification C APIs. */

/** One selected inventory capacity. Atomic spaces are 2=pinned host,
 * 3=pageable host and 4=device. Host entries require device=0. Inclusive
 * lifetime phases may be sparse. runtime_allowance is exactly 0 or 1;
 * allowances count toward declared peaks but cannot fund numeric allocations. */
typedef struct generativeqc_device_resource_buffer_v1 {
  uint64_t bytes, space, device, first_phase, last_phase, runtime_allowance;
} generativeqc_device_resource_buffer_v1;

/** Authority behind the capacity rows. Zero preserves selected-inventory
 * behavior, including consumers outside the prepared native method. */
typedef enum generativeqc_device_resource_admission {
  GENERATIVEQC_DEVICE_RESOURCE_SELECTED_INVENTORY = 0,
  GENERATIVEQC_DEVICE_RESOURCE_NUMERIC_CAP = 1
} generativeqc_device_resource_admission;

/** Caller-selected capacities for one visible CUDA device: selected buffers
 * from an externally admitted plan, or an explicitly identified numeric cap.
 * Construction copies metadata only. Neither form is global-plan/model identity
 * validation, physical allocation coverage, provider capability or an RSS cap. */
typedef struct generativeqc_device_resource_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_device_resource_buffer_v1* buffers;
  uint32_t buffer_count;
  /** NUMERIC_CAP requires exactly one positive device row with zero phases and
   * no runtime allowance. Row count never implies the admission mode. */
  generativeqc_device_resource_admission admission;
} generativeqc_device_resource_descriptor;

/** Actual native-owned numeric charges and distinct provider reservations.
 * Zero counts describe only this instrumented owner, not complete device work.
 * requested_bytes is unavailable when requested_bytes_available is zero. */
typedef struct generativeqc_device_resource_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t numeric_limit, declared_device_peak;
  uint64_t numeric_live_bytes, numeric_peak_bytes, allocations, rejected_allocations;
  uint64_t requested_bytes, provider_reserved_bytes, provider_reservation_peak_bytes;
  uint64_t combined_peak_bytes;
  uint64_t sampled_host_peak_bytes, host_samples;
  uint64_t sampled_cuda_arena_peak_bytes, cuda_arena_samples;
  int32_t device;
  int32_t requested_bytes_available;
  /** Unspent native owner promises, excluded from numeric/provider charges and
   * combined_peak_bytes. Live numeric + provider + unused promises <= limit. */
  uint64_t capacity_reserved_bytes;
  generativeqc_device_resource_admission admission;
} generativeqc_device_resource_diagnostic;

/** Live modeled host reservations, not allocated bytes or process RSS. */
typedef struct generativeqc_host_resource_snapshot {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t maximum_bytes;
  uint64_t retained_bytes;
  uint64_t workspace_bytes;
  uint64_t owner_count;
} generativeqc_host_resource_snapshot;

/** @native-contract generativeqc_host_resources_create_v1
 * @behavior Create an explicit shared cap for modeled native host reservations.
 * Supported owners sum retained capacity and serialize their setup/replay workspace.
 * @inputs maximum_bytes is the effective cap after any caller margins; zero is valid.
 * @outputs Clears the output slot and publishes one metadata handle on success.
 * @lifetime Destroy the metadata handle with generativeqc_host_resources_destroy_v1.
 * Successfully prepared owners retain their reservations independently.
 * @errors A null output returns INVALID_ARGUMENT; allocation failure returns OUT_OF_MEMORY.
 * @execution Synchronous metadata operation, with no context or backend initialization.
 * @units Bytes of modeled capacity, excluding opaque library allocations and process RSS.
 */
GENERATIVEQC_API generativeqc_status generativeqc_host_resources_create_v1(
    uint64_t maximum_bytes, generativeqc_host_resources** resources);

/** @native-contract generativeqc_host_resources_destroy_v1
 * @behavior Close the shared cap's metadata handle without revoking outstanding leases.
 * @inputs A live matching handle, or NULL for a no-op.
 * @lifetime No further use of the handle is allowed. Prepared owners stay valid.
 * @execution Must not race another call borrowing this metadata handle.
 */
GENERATIVEQC_API void generativeqc_host_resources_destroy_v1(
    generativeqc_host_resources* resources);

/** @native-contract generativeqc_host_resources_snapshot_v1
 * @behavior Return the sum of retained reservations, the largest serialized workspace
 * reservation and the count of active owners (including in-flight preparations).
 * @inputs A live handle and output tagged with sizeof and GENERATIVEQC_ABI_VERSION.
 * @outputs One coherent snapshot; no fields are changed on failure.
 * @errors Null inputs return INVALID_ARGUMENT; incompatible output tags return ABI_MISMATCH.
 * @execution May run during preparation or replay on another context using this cap.
 * @units The limit, retained and workspace fields are modeled bytes, not allocator telemetry.
 */
GENERATIVEQC_API generativeqc_status generativeqc_host_resources_snapshot_v1(
    const generativeqc_host_resources* resources, generativeqc_host_resource_snapshot* output);

/** @native-contract generativeqc_device_resources_create
 * @behavior Derive allowance-separated numeric admission from selected capacity lifetimes.
 * @inputs Initialize descriptor with sizeof and GENERATIVEQC_ABI_VERSION. buffers contains
 * buffer_count valid entries; count is positive. admission explicitly selects an external
 * inventory or raw numeric cap; unknown values are rejected. resources points to a NULL handle and
 * is disjoint from descriptor and buffers. Any global selection/admission remains caller-owned; an
 * explicit numeric cap does not assert complete-plan feasibility.
 * @outputs Publish one owning metadata handle only after all admission/allocation succeeds.
 * @lifetime Copies all input metadata. Destroy the returned handle with the matching function.
 * Prepared batches retain the underlying owner independently of this metadata handle.
 * @errors Invalid fields/overflow return INVALID_ARGUMENT, incompatible descriptors return
 * ABI_MISMATCH, missing/multiple devices return NOT_IMPLEMENTED, metadata allocation failure
 * returns OUT_OF_MEMORY. Every rejection leaves the output slot and inputs unchanged.
 * @execution Synchronous, CUDA-context-free metadata operation; no Python or runtime compiler.
 * @units Capacities are bytes; device is the scheduler-visible ordinal, not a physical GPU ID.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_device_resources_create(const generativeqc_device_resource_descriptor* descriptor,
                                     generativeqc_device_resources** resources);

/** @native-contract generativeqc_device_resources_destroy
 * @behavior Release one metadata handle without detaching retained native buffers or leases.
 * @inputs Pass a matching live handle, or NULL for a no-op; never a dangling/foreign handle.
 * @lifetime Batches and actual allocation/provider owners keep their own shared lifetime.
 * @errors No status is returned; double destruction or concurrent use of this handle is invalid.
 * @execution Synchronous metadata release; no CUDA operation or Python dependency.
 */
GENERATIVEQC_API void generativeqc_device_resources_destroy(
    generativeqc_device_resources* resources);

/** @native-contract generativeqc_device_resources_read
 * @behavior Read one locked snapshot of actual instrumented charges and admission reservations.
 * @inputs A live metadata handle and initialized diagnostic with sizeof/GENERATIVEQC_ABI_VERSION.
 * @outputs Publish the complete diagnostic on success; requested-byte overflow is explicitly
 * unavailable, not a fabricated zero-byte replay. Failure leaves the output unchanged.
 * @lifetime The copied snapshot belongs to the caller; do not destroy/use the metadata handle
 * concurrently. Native batch execution may independently update the shared owner.
 * @errors NULL inputs return INVALID_ARGUMENT; incompatible output returns ABI_MISMATCH.
 * @execution Synchronous locked metadata snapshot; no device synchronization or allocation.
 * @units Byte capacities exclude context/graph/pool/runtime and uninstrumented library storage.
 * Iteration-boundary host/arena samples are unavailable when their sample count is zero;
 * they are not complete endpoint allocation peaks. Existing outer observers remain independent.
 */
GENERATIVEQC_API generativeqc_status generativeqc_device_resources_read(
    const generativeqc_device_resources* resources, generativeqc_device_resource_diagnostic* out);

/** Return the ABI version implemented by the loaded shared library. */
/** @native-contract generativeqc_get_abi_version
 * @behavior Return the ABI implemented by the loaded library.
 * @outputs Returns a scalar version, not a capability guarantee or an owned resource.
 * @execution Pure synchronous query; no context, allocation, or device initialization is
 * required.
 */
GENERATIVEQC_API uint32_t generativeqc_get_abi_version(void);

/** Source/codegen identity, independent of checkout paths and selected kernels. */
/** @native-contract generativeqc_get_source_identity
 * @behavior Return the compiled source/code-generation identity independent of checkout paths.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_get_source_identity(void);

/** Hardware and runtime identity for safe user-local schedule reuse.
 * Device ordinals use the CUDA runtime's scheduler-assigned visibility. No
 * probe changes CUDA_VISIBLE_DEVICES. UUID/PCI address are intentionally absent
 * because matching GPUs on different cluster nodes may share a tuned profile.
 */
typedef struct generativeqc_cuda_tuning_device_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  char name[256];
  char official_profile[128];
  int32_t major, minor, warp_size;
  int32_t maximum_threads_per_block, maximum_threads_per_sm, maximum_blocks_per_sm;
  int32_t registers_per_sm, maximum_registers_per_thread, sm_count;
  uint64_t shared_memory_per_block, shared_memory_per_block_optin, shared_memory_per_sm;
  int32_t runtime_version, driver_version, toolkit_version;
  int32_t release_build, fast_compile;
  int32_t portable;
  /** Selection diagnostics, not hardware identity or numerical qualification.
   * registry_status is "matched", "no_matching_kernel_set", or "aot_disabled".
   * Masks describe environment-enabled generated exact classes, not every
   * runtime admission condition; uncovered work retains the native fallback.
   */
  char registry_status[32];
  int32_t tuned, compatible;
  uint64_t enabled_force_shell_class_mask;
  uint64_t enabled_fock_shell_class_mask;
  uint64_t enabled_mixed_fock_shell_class_mask;
  /** Route inventories and preferences remain separate. Only the final field
   * additionally applies the streaming companion's device-resource check.
   * No field bypasses consumer-specific precision or workload admission.
   */
  uint64_t enabled_rys_value_fock_shell_class_mask;
  uint64_t enabled_k_block_fock_shell_class_mask;
  uint64_t enabled_rys_task_fock_shell_class_mask;
  uint64_t enabled_shared_rys_xy_fock_shell_class_mask;
  uint64_t enabled_shared_rys_weighted_z_fock_shell_class_mask;
  uint64_t preferred_streaming_fock_shell_class_mask;
  uint64_t preferred_rys_task_fock_shell_class_mask;
  uint64_t available_shared_rys_xy_streaming_fock_shell_class_mask;
} generativeqc_cuda_tuning_device_descriptor;

/** Probe an allocated GPU; CPU builds return NOT_IMPLEMENTED without probing. */
/** @native-contract generativeqc_cuda_tuning_device
 * @behavior Probe the selected visible CUDA device for safe tuning-profile reuse.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. device_id is
 * a CUDA-runtime visible ordinal; output is required.
 * @outputs On success copies hardware/runtime fields and NUL-terminated name/profile arrays.
 * @errors CPU-only builds return NOT_IMPLEMENTED without a device probe; invalid ordinals, ABI,
 * or runtime errors return native status. Do not consume output after failure.
 * @lifetime Borrows the output descriptor for this call and retains no caller storage.
 * @execution Synchronous CUDA-runtime probe, restoring the previous device when probing
 * completes. Caller must coordinate concurrent changes to its runtime device selection.
 * @units Resource quantities are bytes or hardware counts, as named; version fields are CUDA
 * integer versions.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cuda_tuning_device(
    int32_t device_id, generativeqc_cuda_tuning_device_descriptor* output);

/** Native empirical SCF-effort selection; the final supplied level is strict. */
typedef enum {
  GENERATIVEQC_SCF_EFFORT_STRICT = 0,
  GENERATIVEQC_SCF_EFFORT_STRICT_FALLBACK = 1,
  GENERATIVEQC_SCF_EFFORT_HOLD = 2,
  GENERATIVEQC_SCF_EFFORT_RELAX = 3,
  GENERATIVEQC_SCF_EFFORT_TIGHTEN = 4
} generativeqc_scf_effort_action;

typedef enum {
  GENERATIVEQC_SCF_EFFORT_REPRODUCIBLE = 0,
  GENERATIVEQC_SCF_EFFORT_MISSING_FORCE = 1,
  GENERATIVEQC_SCF_EFFORT_NEAR_STATIONARY = 2,
  GENERATIVEQC_SCF_EFFORT_CALIBRATION_DOMAIN = 3,
  GENERATIVEQC_SCF_EFFORT_ENERGY_FORECAST = 4,
  GENERATIVEQC_SCF_EFFORT_FORCE_MAX_FORECAST = 5,
  GENERATIVEQC_SCF_EFFORT_FORCE_RMS_FORECAST = 6,
  GENERATIVEQC_SCF_EFFORT_NO_ADMISSIBLE_LEVEL = 7,
  GENERATIVEQC_SCF_EFFORT_RELAXATION_WAIT = 8,
  GENERATIVEQC_SCF_EFFORT_RELAXATION_MARGIN = 9,
  GENERATIVEQC_SCF_EFFORT_TIGHTER_ALLOWANCE = 10,
  GENERATIVEQC_SCF_EFFORT_CURRENT_ALLOWANCE = 11
} generativeqc_scf_effort_reason;

/** Immutable call-local policy/calibration values, not scientific model identity.
 * flags: bit 0 requests strict reproducibility; bit 1 supplies current_force_max.
 * calibration_domain: 0 is a caller-verified joint method/basis domain, 1 an
 * uncalibrated method, 2 an uncalibrated joint pair. No unseen-domain promotion.
 */
typedef struct {
  uint32_t struct_size, abi_version;
  uint32_t flags, calibration_domain;
  uint64_t level_count, level_index, safe_streak, relax_after;
  const double* density_tolerances;
  double optimizer_force_tolerance, intermediate_energy_error;
  double intermediate_force_fraction, max_intermediate_force_error;
  double near_stationary_factor;
  double energy_scale, force_max_scale, force_rms_scale, diagnostic_floor;
  double current_force_max;
} generativeqc_scf_effort_descriptor_v1;

/** Detached next state and optional empirical estimate. reserved is zero.
 * has_estimate is 0/1; estimate fields are zero when no estimate is published.
 */
typedef struct {
  uint32_t struct_size, abi_version;
  uint32_t action, reason, has_estimate, reserved;
  uint64_t level_index, safe_streak;
  double allowed_energy_error, allowed_force_error;
  double energy_abs, force_max_abs, force_rms, diagnostic_value;
} generativeqc_scf_effort_decision_v1;

/** @native-contract generativeqc_scf_effort_decide_v1
 * @behavior Select strict/hold/relax/tighten effort and next hysteresis state from
 * an empirical diagnostic-to-error calibration; this is not a rigorous bound.
 * @inputs Initialize complete descriptor/output ABI headers. Both pointers and
 * level_count positive finite tightening density_tolerances are required; the
 * last level is strict. Controls/floor are positive finite; scales nonnegative
 * finite, force fraction <1, stationarity factor >=1, relax_after >0, and state
 * index < level_count. Only flags bits 0/1 and domain codes 0/1/2 are supported.
 * A supplied force is nonnegative finite unless strict reproducibility ignores
 * it. The caller owns calibration provenance, physical model and level validity.
 * @outputs On success atomically replaces output with a detached next state and
 * optional selected-level estimate. Missing force/reproducibility/stationarity
 * gates precede forecasts. Domain or nonfinite-forecast fallback is SUCCESS with
 * STRICT_FALLBACK, not permission to execute an unqualified calculation.
 * @errors Invalid metadata, counts/overflow or pointers return INVALID_ARGUMENT;
 * incompatible headers return ABI_MISMATCH. Output stays unchanged on failure.
 * @lifetime Borrows immutable descriptors/level values only for this call; retains
 * no pointers and owns no physical calculation, device, lease or transition log.
 * @execution Synchronous host metadata operation with linear level work and
 * constant native numeric storage; performs no SCF, provider or device operation.
 * @units Energy/force thresholds and forecasts use the supplied calibration's
 * Hartree and Hartree/Bohr units; density RMS is not a physical residual metric.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_scf_effort_decide_v1(const generativeqc_scf_effort_descriptor_v1* descriptor,
                                  generativeqc_scf_effort_decision_v1* output);

/** Flags bits 0/1/2 declare matching model identity, strict level and convergence.
 * All other bits and reserved must be zero. Identity metadata is not attested.
 */
typedef struct {
  uint32_t struct_size, abi_version;
  uint32_t flags, reserved;
  double energy, energy_change, density_rms, force_max_abs;
  double energy_tolerance, density_tolerance, optimizer_force_tolerance;
} generativeqc_scf_effort_final_descriptor_v1;

/** status: 0 observed_met, 1 observed_unmet, 2 unverified. unmet_gates bits:
 * model=1, strict level=2, convergence=4, energy change=8, density=16, force=32.
 */
typedef struct {
  uint32_t struct_size, abi_version;
  uint32_t status, unmet_gates;
} generativeqc_scf_effort_verification_v1;

/** @native-contract generativeqc_scf_effort_verify_v1
 * @behavior Verify all final strict-SCF and optimizer termination gates without
 * treating empirical forecasts as a substitute for measured final observables.
 * @inputs Initialize both complete ABI headers. Both pointers are required.
 * flags use only bits 0/1/2 and reserved=0. Energy is finite; change/density/force
 * are finite nonnegative, thresholds finite positive. Caller supplies exact
 * physical-model and strict-level equality and actual SCF convergence metadata.
 * @outputs On success atomically publishes status and every unmet gate. Equality
 * meets a numeric gate. Any model mismatch is unverified; otherwise unmet gates
 * produce observed_unmet. All measured gates passing produces observed_met only.
 * @errors Invalid pointers/metadata/numeric values return INVALID_ARGUMENT;
 * incompatible complete headers return ABI_MISMATCH. Failed output is unchanged.
 * @lifetime Borrows immutable inputs for this call and retains no model, result,
 * device, calculation or borrowed storage; publication belongs to the caller.
 * @execution Synchronous constant-storage host metadata verification; performs
 * no scientific reevaluation, provider/device work or fallback SCF solve.
 * @units Energy/change/tolerance are Hartree; forces Hartree/Bohr. Density RMS
 * remains the selected SCF diagnostic, not a physical commutator residual.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_scf_effort_verify_v1(const generativeqc_scf_effort_final_descriptor_v1* descriptor,
                                  generativeqc_scf_effort_verification_v1* output);

/** Correlated stopping allowances shared with native prepared solvers.
 * All-zero budgets preserve strict controls. Otherwise energy and maximum force
 * must be positive; zero RMS omits that optional gate. Values must be finite. */
typedef struct generativeqc_correlation_budget_v1 {
  uint32_t struct_size, abi_version;
  double energy_abs, force_max_abs, force_rms;
} generativeqc_correlation_budget_v1;

/** Detached policy ceilings; callers may always request tighter controls.
 * These are solver stopping limits, not measured observable-error certificates.
 * CBS additionally applies its canonical-frame and CC residual ceilings. */
typedef struct generativeqc_correlation_limits_v1 {
  uint32_t struct_size, abi_version;
  double scale;
  double energy_tolerance, density_tolerance;
  double ccsd_energy_tolerance, ccsd_residual_tolerance;
  double lambda_residual_tolerance, response_absolute_tolerance;
  double orbital_residual_tolerance, stationarity_tolerance;
} generativeqc_correlation_limits_v1;

/** @native-contract generativeqc_correlation_convergence_query_v1
 * @behavior Query the existing correlated solver's budget-scaled stopping
 * policy. All-zero allowances select strict controls. A scale below the supported
 * bracket also selects strict controls; this is not observable qualification.
 * @inputs Current-ABI descriptor headers and nonnegative finite allowances;
 * energy and maximum force must both be positive unless all allowances are zero.
 * Zero RMS denotes no RMS constraint, not a zero-error request.
 * @outputs Atomically publishes the scale and eight solver ceilings. Explicit
 * tighter caller settings and independent scientific admission still apply.
 * @errors Null pointers or malformed allowances return INVALID_ARGUMENT;
 * incompatible headers return ABI_MISMATCH. Errors leave output unchanged.
 * @lifetime Borrows input for this call only; retains no pointers or state.
 * @execution Synchronous host metadata through the same policy used by native
 * correlated solvers. No solver, device, Python/compiler, allocation on success,
 * callback or implicit retry. Input and output storage may overlap.
 * @units Energy allowances/tolerances are Hartree; force allowances are
 * Hartree/Bohr. Density, amplitude and response gates retain their solver units.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_correlation_convergence_query_v1(const generativeqc_correlation_budget_v1* descriptor,
                                              generativeqc_correlation_limits_v1* output);

/** Geometry-independent two-point CBS inputs. Cardinal numbers are scientific
 * inputs in [2,100], strictly increasing; exponents are finite and positive.
 * hf_extrapolation is 0 for exponential and 1 for highest-basis HF; reserved=0.
 * Distinct, compatible all-electron basis snapshots remain a caller contract. */
typedef struct generativeqc_cbs_extrapolation_descriptor_v1 {
  uint32_t struct_size, abi_version;
  uint32_t low_cardinal, high_cardinal, hf_extrapolation, reserved;
  double correlation_exponent, hf_exponent;
} generativeqc_cbs_extrapolation_descriptor_v1;

/** Stable coefficient ordering: HF(low), HF(high), MP2(low), MP2(high),
 * CCSD(T)(correction), MP2(correction). Repeated method/basis roles may share one
 * completed endpoint, but every energy and force uses these same coefficients.
 * Weight arrays retain low/high order. No component execution is implied. */
typedef struct generativeqc_cbs_extrapolation_plan_v1 {
  uint32_t struct_size, abi_version;
  double hf_weights[2], mp2_weights[2], coefficients[6];
} generativeqc_cbs_extrapolation_plan_v1;

/** @native-contract generativeqc_cbs_extrapolation_query_v1
 * @behavior Plan the shared geometry-independent MP2-assisted CCSD(T)/CBS
 * extrapolation, using exponential or highest-basis HF and inverse-power MP2.
 * This does not certify basis completeness, observable errors or an endpoint.
 * @inputs Required complete current-ABI descriptors, increasing cardinal numbers
 * in [2,100], finite positive exponents, hf_extrapolation=0/1 and reserved=0.
 * Caller owns actual basis-family, identity, representation and execution admission.
 * @outputs Atomically publishes two weight pairs and six ordered coefficients.
 * Singular or nonfinite weights reject; finite-input underflow of the decaying
 * exponential is its valid limiting weight pair. Errors leave output unchanged.
 * @errors INVALID_ARGUMENT for null or malformed inputs and singular weights;
 * ABI_MISMATCH for incompatible headers. Other mapped C-boundary failures return
 * INTERNAL_ERROR without publishing a partial plan.
 * @lifetime Borrows input/output only during the call and retains no storage.
 * Input/output buffers may overlap; all inputs are consumed before publication.
 * @execution Synchronous constant-storage host planning; no context, electronic
 * solve, basis lookup, Python/compiler, device work, callback or implicit retry.
 * @units Exponents, cardinal numbers, weights and coefficients are dimensionless.
 * Complete component energies/forces retain Hartree and Hartree/Bohr units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cbs_extrapolation_query_v1(
    const generativeqc_cbs_extrapolation_descriptor_v1* descriptor,
    generativeqc_cbs_extrapolation_plan_v1* output);

/** Snapshot identities in low, high and correction order. The first two must
 * differ; correction may reuse either identity. Spin channels is 1 or 2.
 * fitted_reference requires fitted correlation. */
typedef struct generativeqc_cbs_schedule_descriptor_v1 {
  uint32_t struct_size, abi_version;
  const char* basis_identity[3];
  uint32_t spin_channels, fitted, fitted_reference;
} generativeqc_cbs_schedule_descriptor_v1;

/** One native method endpoint and the extrapolation roles it supplies. The
 * six role bits follow the coefficient order in the CBS extrapolation plan. */
typedef struct generativeqc_cbs_scheduled_component_v1 {
  generativeqc_method method;
  uint32_t role_mask;
  double coefficient;
} generativeqc_cbs_scheduled_component_v1;

/** One basis group. Component zero is the primary calculation, followed by
 * same-reference companions in native execution order. */
typedef struct generativeqc_cbs_scheduled_group_v1 {
  uint32_t basis_slot, component_count;
  generativeqc_density_fitting_mode density_fitting;
  generativeqc_cbs_scheduled_component_v1 components[3];
} generativeqc_cbs_scheduled_group_v1;

typedef struct generativeqc_cbs_schedule_v1 {
  uint32_t struct_size, abi_version;
  uint32_t correction_slot, group_count;
  generativeqc_cbs_scheduled_group_v1 groups[3];
} generativeqc_cbs_schedule_v1;

/** @native-contract generativeqc_cbs_schedule_query_v1
 * @behavior Build the sequential CBS component schedule from the extrapolation
 * plan. A method is emitted once per basis even when it supplies multiple roles
 * or its combined coefficient is zero. The correction slot uses the same basis
 * identity decision as CBS convergence allocation.
 * @inputs Current-ABI descriptors; three lowercase SHA-256 identities, distinct
 * low and high; spin_channels is 1 or 2; fitted and fitted_reference are Boolean,
 * and a fitted reference requires fitted correlation. Plan weights and
 * coefficients must be finite and agree under the six-role ordering.
 * @outputs Atomically publishes primary-first basis groups, fitting modes, six
 * observable role assignments, and their combined coefficients.
 * @errors INVALID_ARGUMENT for invalid descriptor values or inconsistent plan
 * weights; ABI_MISMATCH for incompatible headers; NUMERICAL_FAILURE for nonfinite
 * plan values or combined coefficients. Errors leave output unchanged.
 * @lifetime Borrows descriptors and identity strings for this call only; the
 * result retains no pointers.
 * @execution Synchronous constant-storage host planning only. It performs no
 * electronic solve, basis lookup, resource admission, compiler or device work.
 * @units Coefficients, role masks, basis slots and spin channel counts are
 * dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cbs_schedule_query_v1(
    const generativeqc_cbs_schedule_descriptor_v1* descriptor,
    const generativeqc_cbs_extrapolation_plan_v1* plan, generativeqc_cbs_schedule_v1* output);

/** Six completed component observables in extrapolation-plan role order.
 * Each forces pointer is NULL for energy only, or points to force_count
 * contiguous xyz values. A shared component may supply the same input twice.
 */
typedef struct generativeqc_cbs_observables_v1 {
  uint32_t struct_size, abi_version;
  double energy[6];
  const double* forces[6];
  size_t force_count;
} generativeqc_cbs_observables_v1;

/** Four outputs in order: total, HF limit, MP2 correlation limit, CCSD(T)
 * correction. force_blocks has four consecutive blocks of force_count values
 * each, or is NULL for energy only. force_capacity counts values, not bytes.
 */
typedef struct generativeqc_cbs_composition_v1 {
  uint32_t struct_size, abi_version;
  double energy[4];
  double* force_blocks;
  size_t force_capacity;
} generativeqc_cbs_composition_v1;

/** @native-contract generativeqc_cbs_compose_v1
 * @behavior Assemble completed focal-point energy and analytic force components
 * with the selected extrapolation plan. Form correlation differences before
 * weighting. No component execution or convergence certification is implied.
 * @inputs Current-ABI plan, six finite completed components, and output header.
 * Forces are all omitted (count and capacity zero) or match one nonzero xyz
 * extent. Caller authenticates model, geometry, backend and convergence.
 * @outputs Four energies and, if requested, four equal contiguous force blocks.
 * On failure all output bytes remain unchanged.
 * @errors INVALID_ARGUMENT for missing data or invalid dimensions;
 * ABI_MISMATCH for incompatible headers; NUMERICAL_FAILURE for nonfinite
 * values or intermediates; OUT_OF_MEMORY if force staging cannot be allocated.
 * @lifetime No storage retained. The force output and output descriptor must
 * be disjoint. Input component arrays may share storage with one another.
 * @execution Synchronous host composition with at most four force blocks of
 * staging. No electronic solve, device, compiler or implicit retry.
 * @units Hartree and Hartree/Bohr; weights are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cbs_compose_v1(
    const generativeqc_cbs_extrapolation_plan_v1* plan,
    const generativeqc_cbs_observables_v1* components, generativeqc_cbs_composition_v1* output);

/** Stopping-policy inputs using a previously published extrapolation plan.
 * correction_basis is 0 (low), 1 (high), or 2 (distinct). The caller declares
 * basis identity. default_standard is 0 (strict) or 1 (routine Standard),
 * used only when total_budget is NULL. */
typedef struct generativeqc_cbs_convergence_descriptor_v1 {
  uint32_t struct_size, abi_version, correction_basis, default_standard;
  const generativeqc_cbs_extrapolation_plan_v1* extrapolation;
  const generativeqc_correlation_budget_v1* total_budget;
} generativeqc_cbs_convergence_descriptor_v1;

/** Detached correlated stopping plan. Zero budget records mean no allowance.
 * A positive budget can still select strict stopping if below the supported bracket. */
typedef struct generativeqc_cbs_convergence_result_v1 {
  uint32_t struct_size, abi_version;
  double coefficient_l1;
  generativeqc_correlation_budget_v1 total_budget, component_budget;
  generativeqc_correlation_limits_v1 limits;
} generativeqc_cbs_convergence_result_v1;

/** @native-contract generativeqc_cbs_convergence_query_v1
 * @behavior Use the rounded plan coefficients to allocate one observable
 * allowance to each unique correlated component. Combine a reused MP2 role
 * before computing the coefficient L1 amplification. Apply the existing
 * correlated stopping policy to the resulting per-component allowance.
 * @inputs Complete current-ABI input and output headers, a finite native
 * extrapolation plan, and a declared correction basis role. A supplied total
 * budget requires positive energy and max-force allowances; zero omits RMS.
 * @outputs Publishes both budgets, amplification and stopping limits together.
 * Not an observed error or a basis/scientific accuracy certificate.
 * @errors Invalid arguments, unrepresentable amplification or allocation, and
 * incompatible ABI headers reject without publishing any portion of the result.
 * @lifetime Borrows pointers during this call only. Inputs may overlap outputs.
 * @execution Constant-storage host policy query only; no solve, context, basis
 * lookup, callback, compiler or device work.
 * @units Allowances use Hartree and Hartree/Bohr; amplification is dimensionless.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_cbs_convergence_query_v1(const generativeqc_cbs_convergence_descriptor_v1* descriptor,
                                      generativeqc_cbs_convergence_result_v1* output);

/** Explicit caller tolerances, selected by mask; unset slots are ignored.
 * Order: SCF energy, SCF density, CC energy, CC residual. */
typedef struct generativeqc_cbs_solver_overrides_v1 {
  uint32_t struct_size, abi_version, tolerance_mask, reserved;
  double tolerances[4];
} generativeqc_cbs_solver_overrides_v1;

/** Detached CBS solver policy. Configured tolerances preserve explicit inputs
 * and the existing strict/relaxed behavior; convergence.limits and
 * unrestricted_limits report effective ceilings. No solver state is owned. */
typedef struct generativeqc_cbs_solver_policy_v1 {
  uint32_t struct_size, abi_version, max_iterations, ccsd_max_iterations;
  generativeqc_cbs_convergence_result_v1 convergence;
  double restricted_tolerances[4], unrestricted_tolerances[4];
  generativeqc_correlation_limits_v1 unrestricted_limits;
} generativeqc_cbs_solver_policy_v1;

/** @native-contract generativeqc_cbs_solver_policy_query_v1
 * @behavior Resolve CBS solver defaults, explicit tighter controls, physical
 * reference density and CC residual caps, and unrestricted strict admission
 * together with the native CBS budget allocation.
 * @inputs Current ABI headers, a CBS convergence descriptor and caller
 * tolerance overrides. tolerance_mask bits 0 through 3 select the four
 * tolerances in SCF energy, SCF density, CC energy, CC residual order.
 * Present tolerances must be finite and positive; reserved must be zero.
 * @outputs Atomically publishes the allocation, configured restricted and
 * unrestricted tolerances, effective ceilings for both spin paths and default
 * iteration counts. Explicit caller iteration counts remain caller controls.
 * These stopping controls are not an observable-error certificate.
 * @errors Malformed controls or allocation return INVALID_ARGUMENT;
 * incompatible ABI headers return ABI_MISMATCH. Errors leave output unchanged.
 * @lifetime All pointers are borrowed during the call; no state is retained.
 * Input and output storage may overlap.
 * @execution Synchronous host-only policy query. No electronic solve,
 * context, device, compiler or callback.
 * @units Energies are Hartree; other gates retain their native solver units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_cbs_solver_policy_query_v1(
    const generativeqc_cbs_convergence_descriptor_v1* descriptor,
    const generativeqc_cbs_solver_overrides_v1* overrides,
    generativeqc_cbs_solver_policy_v1* output);

/** Optional cost metadata for numerical two-stage HF plan admission. */
enum {
  GENERATIVEQC_HF_PLAN_SOURCE_COST_PRESENT = 1u << 0,
  GENERATIVEQC_HF_PLAN_TARGET_COST_PRESENT = 1u << 1,
  GENERATIVEQC_HF_PLAN_COST_LIMIT_PRESENT = 1u << 2
};

/** Independent numerical planning failures; zero admits the numerical controls.
 * Graph/model identity, strict final arithmetic and actual execution verification
 * remain separate mandatory contracts. */
enum {
  GENERATIVEQC_HF_PLAN_STRICTER_SOURCE = 1u << 0,
  GENERATIVEQC_HF_PLAN_SOURCE_ITERATIONS = 1u << 1,
  GENERATIVEQC_HF_PLAN_TOTAL_ITERATIONS = 1u << 2,
  GENERATIVEQC_HF_PLAN_MISSING_COST = 1u << 3,
  GENERATIVEQC_HF_PLAN_TOTAL_COST = 1u << 4
};

/** Exact requested iteration counts and positive finite convergence controls.
 * Present costs and cost limit must be positive finite binary64 values. Absent
 * cost fields are ignored; reserved must be zero. */
typedef struct generativeqc_hf_plan_descriptor_v1 {
  uint32_t struct_size, abi_version, flags, reserved;
  uint64_t source_iterations, target_iterations, source_iteration_limit, total_iteration_limit;
  double source_energy_tolerance, source_density_tolerance;
  double target_energy_tolerance, target_density_tolerance;
  double source_cost, target_cost, cost_limit;
} generativeqc_hf_plan_descriptor_v1;

/** Detached numerical failure mask; reserved is published as zero. */
typedef struct generativeqc_hf_plan_result_v1 {
  uint32_t struct_size, abi_version, failures, reserved;
} generativeqc_hf_plan_result_v1;

/** @native-contract generativeqc_hf_plan_query_v1
 * @behavior Admit the numerical controls of a fixed source/target HF plan.
 * Source convergence cannot be stricter than target convergence. Source and
 * total iteration limits and optional summed cost must hold; equality passes.
 * A cost-limited plan requires both estimates. This does not admit a model,
 * certify observable accuracy, or replace final physical/work verification.
 * @inputs Complete current-ABI headers, positive exact iteration counts/limits,
 * positive finite energy/density tolerances, declared optional-cost flags and
 * positive finite present costs. Reserved input must be zero.
 * @outputs Atomically publishes all numerical planning failures. SUCCESS means
 * a valid query, not admission: the caller must inspect the failures mask.
 * @errors Null pointers, malformed controls or unknown flags return
 * INVALID_ARGUMENT; incompatible headers return ABI_MISMATCH. Errors leave
 * output unchanged, including when input/output storage overlaps.
 * @lifetime Borrows input for this call only; retains no state or pointers.
 * @execution Synchronous constant-storage host metadata; no allocation, solver,
 * device access, Python/compiler import, callback or implicit fallback.
 * @units Energy tolerance is Hartree; density tolerance follows the HF solver.
 * Costs use one caller-defined common unit; iterations are exact counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_plan_query_v1(
    const generativeqc_hf_plan_descriptor_v1* descriptor, generativeqc_hf_plan_result_v1* output);

/** Observed facts for progressive-HF final verification. Identity comparison,
 * object validation and finite force-array shape checking belong to the typed
 * caller; flags are observations, never permission to skip a numerical gate. */
enum {
  GENERATIVEQC_HF_VERIFY_MODEL_MATCHES = 1u << 0,
  GENERATIVEQC_HF_VERIFY_PROVIDER_MATCHES = 1u << 1,
  GENERATIVEQC_HF_VERIFY_HASHES_MATCH = 1u << 2,
  GENERATIVEQC_HF_VERIFY_SUCCEEDED = 1u << 3,
  GENERATIVEQC_HF_VERIFY_CONVERGED = 1u << 4,
  GENERATIVEQC_HF_VERIFY_RESIDUAL_PRESENT = 1u << 5,
  GENERATIVEQC_HF_VERIFY_AUDIT_PRESENT = 1u << 6,
  GENERATIVEQC_HF_VERIFY_AUDIT_TARGET_MATCHES = 1u << 7,
  GENERATIVEQC_HF_VERIFY_AUDIT_FAILED = 1u << 8,
  GENERATIVEQC_HF_VERIFY_AUDIT_BUDGET_EXHAUSTED = 1u << 9,
  GENERATIVEQC_HF_VERIFY_OBSERVABLES_COMPLETE = 1u << 10,
  GENERATIVEQC_HF_VERIFY_PRECISION_MATCHES = 1u << 11,
  GENERATIVEQC_HF_VERIFY_FINAL_FP64 = 1u << 12,
  GENERATIVEQC_HF_VERIFY_AUTOMATIC_PRECISION = 1u << 13,
  GENERATIVEQC_HF_VERIFY_STRICT_REFINEMENT = 1u << 14,
  GENERATIVEQC_HF_VERIFY_ACCURACY_PRESENT = 1u << 15,
  GENERATIVEQC_HF_VERIFY_ACCURACY_TARGET_MATCHES = 1u << 16,
  GENERATIVEQC_HF_VERIFY_FOCK_LIMIT_PRESENT = 1u << 17,
  GENERATIVEQC_HF_VERIFY_FOCK_COUNT_PRESENT = 1u << 18
};

/** Final observed values and explicit limits; no serialized status is accepted.
 * accuracy: 0 unverified, 1 unconverged, 2 observed_unmet,
 * 3 estimated_above_target, 4 observed_met, 5 estimated_below_target,
 * 6 another non-certifying disposition. Unused optional numeric fields are
 * ignored. Counts are exact nonnegative metadata, without truncating overflow. */
typedef struct generativeqc_hf_verification_descriptor_v1 {
  uint32_t struct_size, abi_version, flags, accuracy;
  uint64_t iterations, iteration_limit, fock_builds, fock_limit;
  double energy, energy_change, density_rms, residual_rms;
  double audit_rms, audit_max, audit_energy_difference;
  double energy_tolerance, density_tolerance, residual_tolerance;
} generativeqc_hf_verification_descriptor_v1;

/** Detached decision. status: 0 unverified, 1 verified, 2 unmet, 3 budget_exhausted.
 * target_reasons bits 0..16: model, provider, provider hashes, convergence,
 * nonfinite energy, energy change, density, audit target, audit energy,
 * failed audit, unavailable residual, residual gate, missing observables,
 * requested precision, final FP64, missing strict cleanup, accuracy target.
 * budget_reasons bits 0..3: audit host budget, iterations, unavailable Fock
 * count, Fock count limit. target_established is equivalent to no target reasons.
 * cleanup: 0 unavailable, 1 missing, 2 applied, 3 not_required_fp64.
 * accuracy retains a matching observation, otherwise becomes unverified (0). */
typedef struct generativeqc_hf_verification_result_v1 {
  uint32_t struct_size, abi_version, status, target_reasons, budget_reasons, cleanup, accuracy;
} generativeqc_hf_verification_result_v1;

/** @native-contract generativeqc_hf_verify_final_v1
 * @behavior Derive progressive-HF final acceptance from observed metadata. Audit
 * maximum commutator takes precedence over native RMS; budget exhaustion takes
 * status precedence without erasing target failures. Empirical/unknown accuracy
 * never becomes verified. Numeric equality meets a gate.
 * @inputs Full current-ABI descriptors; positive finite convergence tolerances,
 * declared flags and accuracy code, exact counts and caller-validated identities.
 * Present audit diagnostics must be finite and nonnegative. Nonfinite actual
 * energy/change/density/native residual are physical failures, not API errors.
 * @outputs Atomically publishes every target/budget failure and final disposition.
 * @errors Null pointers, unknown flags/codes or malformed controls return
 * INVALID_ARGUMENT; incompatible complete headers return ABI_MISMATCH. Failed
 * calls leave output unchanged, including when input and output storage overlap.
 * @lifetime Borrows input only during the call; retains no calculation or device.
 * @execution Constant-storage synchronous host metadata only; no scientific
 * reevaluation, callback, Python/compiler import or retry with a different policy.
 * @units Energy and energy differences are Hartree; density and physical residual
 * retain their target solver definitions. Work counts include declared audit work.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_hf_verify_final_v1(const generativeqc_hf_verification_descriptor_v1* descriptor,
                                generativeqc_hf_verification_result_v1* output);

#endif
