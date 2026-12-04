#ifndef GENERATIVEQC_C_API_DISPERSION_NONLOCAL_H
#define GENERATIVEQC_C_API_DISPERSION_NONLOCAL_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error \
    "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/dispersion_nonlocal.h> directly."
#endif

/* Standalone D3, D4, and nonlocal (VV10) plan/batch C APIs. */

/** Canonical compact-table identities compiled into the D3 production owner. */
/** @native-contract generativeqc_d3_table_sha256
 * @behavior Return the compiled D3 compact-table SHA-256.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d3_table_sha256(void);
/** @native-contract generativeqc_d3_radii_sha256
 * @behavior Return the compiled D3 radii SHA-256.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d3_radii_sha256(void);
/** Stable executable-owner identities, separate from method/parameter identity. */
/** @native-contract generativeqc_d3_provider_identity
 * @behavior Return the compiled D3 executable provider identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d3_provider_identity(void);
/** @native-contract generativeqc_d3_scheduler_identity
 * @behavior Return the compiled D3 scheduler identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d3_scheduler_identity(void);
/** Prepared capability identity: d3.bj-two-body, d3.bj-atm, or d3.zero-two-body. */
/** @native-contract generativeqc_d3_batch_variant_identity
 * @behavior Return the selected prepared D3 damping/ATM capability identity.
 * @inputs A live D3 batch, or NULL.
 * @outputs Returns d3.bj-two-body, d3.bj-atm, or d3.zero-two-body for a prepared variant; NULL
 * returns NULL.
 * @lifetime Borrowed immutable identity string; do not free or modify it.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API const char* generativeqc_d3_batch_variant_identity(
    const generativeqc_d3_batch* batch);

/**
 * Prepare a standalone explicitly selected D3 ragged fleet.
 *
 * The owner copies atomic numbers and prepared geometries. maximum_bytes bounds
 * the plan plus worst-case execution staging and, on CUDA, device ownership.
 */
/** @native-contract generativeqc_d3_batch_prepare
 * @behavior Prepare standalone D3 correction-only ragged execution.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. systems has
 * positive system_count initialized descriptors, each with atom_count atomic numbers and
 * exactly 3*atom_count xyz values. model is required and initialized; its maximum_bytes bounds
 * provider-owned persistent/peak staging.
 * @outputs Writes one owning correction batch; the output is cleared after required
 * pointer/count validation.
 * @lifetime Copies atomic numbers, prepared geometry and model options. Caller arrays may be
 * released after success; context must outlive the batch.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. Required-null/empty input
 * can leave output unchanged. Failed preparation returns no usable plan.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Prepared xyz are Bohr; correction energies Hartree and positive gradients
 * Hartree/Bohr. Resource limits are bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d3_batch_prepare(
    generativeqc_context* context, const generativeqc_d3_system_descriptor* systems,
    uint32_t system_count, const generativeqc_d3_bj_descriptor* model,
    generativeqc_d3_batch** batch);
/** @native-contract generativeqc_d3_batch_destroy
 * @behavior Release the d3 batch exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Keep the associated context alive during destruction. Releases persistent resources
 * and invalidates the handle and all borrowed owner state.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_d3_batch_destroy(generativeqc_d3_batch* batch);
/** @native-contract generativeqc_d3_batch_get_diagnostic
 * @behavior Read D3 prepared-plan resource and execution diagnostics.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. live batch
 * and nonnull diagnostic are required; NULL is not a probe.
 * @outputs Copies current provider plan/capacity/backend evidence; available after successful
 * preparation without a molecular replay.
 * @errors NULL pointers or ABI mismatch return failure without copying.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Capacity/transfer fields are bytes and work quantities are counts; these records do
 * not imply successful scientific results.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d3_batch_get_diagnostic(
    const generativeqc_d3_batch* batch, generativeqc_d3_runtime_diagnostic* diagnostic);

/**
 * Execute correction-only energy / analytic dE/dR with item failure isolation.
 *
 * inputs may be NULL with input_count=0. Otherwise there must be one descriptor
 * per prepared system; coordinates=NULL,count=0 means the original prepared
 * geometry for that member. A successful function return means the replay was
 * structurally valid; inspect each item status for scientific failures.
 */
/** @native-contract generativeqc_d3_batch_execute
 * @behavior Evaluate D3 correction energies and optional positive nuclear gradients.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. results has
 * exactly the prepared system count initialized descriptors. inputs is NULL/0 or exactly one
 * descriptor per system. Each xyz override is exactly 3*N doubles; NULL/0 uses prepared
 * geometry. Each requested gradient has exactly 3*N doubles, otherwise NULL/0.
 * @outputs Whole-call SUCCESS means replay structure accepted. Inspect each item status.
 * Failed-item energy is NaN; failed-item gradient buffers remain unchanged. Successful arrays
 * follow original atom order.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Replay overrides are
 * not retained as new prepared geometry.
 * @errors Bad result-buffer shape rejects the whole call. Bad per-item geometry or scientific
 * failures are isolated in item status. On whole-call failure do not consume result arrays.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units xyz are Bohr; energies Hartree; gradient is +dE/dR in Hartree/Bohr, the negative of
 * force.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d3_batch_execute(
    generativeqc_d3_batch* batch, const generativeqc_d3_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_d3_batch_item_result_descriptor* results,
    uint32_t result_count);

/**
 * Evaluate the canonical r2SCAN-3c gCP correction on CPU.
 *
 * Coordinates are Bohr and gradient, when supplied, is dE/dR. Passing
 * gradient=NULL,gradient_count=0 requests energy only. The supported element
 * domain is the canonical H-Ar r2SCAN-3c profile.
 */
/** @native-contract generativeqc_r2scan3c_gcp_provider_identity
 * @behavior Return the compiled canonical r2SCAN-3c gCP provider identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_r2scan3c_gcp_provider_identity(void);
/** @native-contract generativeqc_r2scan3c_gcp_evaluate
 * @behavior Evaluate the canonical H-Ar r2SCAN-3c gCP correction on CPU.
 * @inputs atomic_numbers has atom_count>0 entries; xyz has exactly 3*atom_count doubles in
 * atom/xyz order; energy is required. gradient is NULL/0 or exactly 3*atom_count writable
 * doubles.
 * @outputs Writes correction energy and optional positive nuclear gradient on success. Omitting
 * gradient omits copy-out, not necessarily gradient work.
 * @errors Unsupported elements, bad counts/nonfinite input or evaluation errors return native
 * status. Do not consume outputs after failure. Outputs can be zeroed or partially accumulated
 * before failure; they are not transactional.
 * @lifetime Borrows atomic-number, coordinate and output buffers only for this synchronous
 * call; retains no owner or caller storage.
 * @execution Synchronous CPU evaluation with no context or device requirement. Distinct calls
 * may use disjoint buffers; callers must not concurrently mutate shared buffers.
 * @units xyz are Bohr; energy Hartree; gradient +dE/dR in Hartree/Bohr.
 */
GENERATIVEQC_API generativeqc_status generativeqc_r2scan3c_gcp_evaluate(
    const int32_t* atomic_numbers, uint32_t atom_count, const double* coordinates,
    uint32_t coordinate_count, double* energy, double* gradient, uint32_t gradient_count);

/** Audited identities compiled into the production D4(BJ)-EEQ provider. */
/** @native-contract generativeqc_d4_table_sha256
 * @behavior Return the compiled D4 compact-table SHA-256.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d4_table_sha256(void);
/** @native-contract generativeqc_d4_charge_parameter_sha256
 * @behavior Return the compiled D4 charge-parameter SHA-256.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d4_charge_parameter_sha256(void);
/** @native-contract generativeqc_d4_derivative_identity
 * @behavior Return the compiled D4 derivative implementation identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d4_derivative_identity(void);
/** @native-contract generativeqc_d4_provider_identity
 * @behavior Return the compiled D4 executable provider identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d4_provider_identity(void);
/** @native-contract generativeqc_d4_scheduler_identity
 * @behavior Return the compiled D4 scheduler identity.
 * @outputs A NUL-terminated identity string; provenance identity does not establish
 * method/device capability.
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no numerical execution.
 */
GENERATIVEQC_API const char* generativeqc_d4_scheduler_identity(void);

/**
 * Prepare a standalone D4(BJ)-EEQ ragged fleet. Atomic numbers, charges and
 * prepared geometries are copied. maximum_bytes bounds all persistent owner
 * state plus worst-case execution staging/workspace.
 */
/** @native-contract generativeqc_d4_batch_prepare
 * @behavior Prepare standalone D4 correction-only ragged execution.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. systems has
 * positive system_count initialized descriptors, each with atom_count atomic numbers and
 * exactly 3*atom_count xyz values. model is required and initialized; its maximum_bytes bounds
 * provider-owned persistent/peak staging.
 * @outputs Writes one owning correction batch; the output is cleared after required
 * pointer/count validation.
 * @lifetime Copies atomic numbers, prepared geometry and model options, including molecular
 * charge. Caller arrays may be released after success; context must outlive the batch.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. Required-null/empty input
 * can leave output unchanged. Failed preparation returns no usable plan.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Prepared xyz are Bohr; correction energies Hartree and positive gradients
 * Hartree/Bohr. Resource limits are bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d4_batch_prepare(
    generativeqc_context* context, const generativeqc_d4_system_descriptor* systems,
    uint32_t system_count, const generativeqc_d4_bj_eeq_descriptor* model,
    generativeqc_d4_batch** batch);
/** @native-contract generativeqc_d4_batch_destroy
 * @behavior Release the d4 batch exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Keep the associated context alive during destruction. Releases persistent resources
 * and invalidates the handle and all borrowed owner state.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_d4_batch_destroy(generativeqc_d4_batch* batch);
/** @native-contract generativeqc_d4_batch_get_diagnostic
 * @behavior Read D4 prepared-plan resource and execution diagnostics.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. live batch
 * and nonnull diagnostic are required; NULL is not a probe.
 * @outputs Copies current provider plan/capacity/backend evidence; available after successful
 * preparation without a molecular replay.
 * @errors NULL pointers or ABI mismatch return failure without copying.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Capacity/transfer fields are bytes and work quantities are counts; these records do
 * not imply successful scientific results.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d4_batch_get_diagnostic(
    const generativeqc_d4_batch* batch, generativeqc_d4_runtime_diagnostic* diagnostic);

/**
 * Execute complete molecular D4(BJ)-EEQ energy and analytic dE/dR.
 * inputs=NULL,input_count=0 replays prepared geometries. Otherwise each input
 * may independently select prepared or changed coordinates. Item scientific
 * failures are isolated; successful function return means the replay itself
 * was structurally valid.
 */
/** @native-contract generativeqc_d4_batch_execute
 * @behavior Evaluate D4 correction energies and optional positive nuclear gradients.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. results has
 * exactly the prepared system count initialized descriptors. inputs is NULL/0 or exactly one
 * descriptor per system. Each xyz override is exactly 3*N doubles; NULL/0 uses prepared
 * geometry. Each requested gradient has exactly 3*N doubles, otherwise NULL/0. Optional
 * atomic-charge outputs have exactly N elements, otherwise NULL/0.
 * @outputs Whole-call SUCCESS means replay structure accepted. Inspect each item status.
 * Failed-item energy is NaN; failed-item gradient/charge buffers remain unchanged. Successful
 * arrays follow original atom order.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Replay overrides are
 * not retained as new prepared geometry.
 * @errors Bad result-buffer shape rejects the whole call. Bad per-item geometry or scientific
 * failures are isolated in item status. On whole-call failure do not consume result arrays.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units xyz are Bohr; energies Hartree; gradient is +dE/dR in Hartree/Bohr, the negative of
 * force. Charges are elementary-charge units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_d4_batch_execute(
    generativeqc_d4_batch* batch, const generativeqc_d4_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_d4_batch_item_result_descriptor* results,
    uint32_t result_count);

/**
 * Prepare a bounded fixed-grid VV10/rVV10 pair evaluator.
 *
 * CPU_REFERENCE and qualified CUDA backends retain O(N_grid) storage and never
 * materialize the full pair matrix. maximum_bytes bounds provider-owned peak
 * host/device workspace, including transactional output staging.
 */
/** @native-contract generativeqc_nonlocal_plan_prepare
 * @behavior Prepare a bounded fixed-grid VV10/rVV10 pair evaluator.
 * @inputs Initialize model with sizeof(its complete type) and GENERATIVEQC_ABI_VERSION.
 * context, model and plan output are required. Backend comes from context; model selects
 * variant, point_count, tile_points and maximum_bytes. Positive finite b/c/coefficient and
 * nonzero point/tile counts are required.
 * @outputs Writes an owning O(N_grid)-storage plan without materializing the full pair matrix.
 * @lifetime Copies model options; does not retain caller descriptor. Context must outlive the
 * plan.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. Output is cleared after
 * required-pointer checks; required-null rejection may preserve the previous slot.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Grid capacity counts points, workspace limits are bytes; model parameters follow the
 * atomic-unit VV10/rVV10 definition.
 */
GENERATIVEQC_API generativeqc_status generativeqc_nonlocal_plan_prepare(
    generativeqc_context* context, const generativeqc_nonlocal_descriptor* model,
    generativeqc_nonlocal_plan** plan);
/** @native-contract generativeqc_nonlocal_plan_destroy
 * @behavior Release the nonlocal plan exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Keep the associated context alive during destruction. Releases persistent resources
 * and invalidates the handle and all borrowed owner state.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_nonlocal_plan_destroy(generativeqc_nonlocal_plan* plan);
/** @native-contract generativeqc_nonlocal_plan_get_diagnostic
 * @behavior Read fixed-grid nonlocal plan execution/resource evidence.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. diagnostic
 * and live plan are required; NULL is not a probe.
 * @outputs Copies current backend and preparation capacity evidence; pair_evaluations is the
 * prepared point_count squared census, not a measured last-execution counter.
 * @errors Null pointers or ABI mismatch leave the output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Capacity fields are bytes, work fields are pair/point counts; recorded evidence is not
 * a molecular-force result.
 */
GENERATIVEQC_API generativeqc_status generativeqc_nonlocal_plan_get_diagnostic(
    const generativeqc_nonlocal_plan* plan, generativeqc_nonlocal_runtime_diagnostic* diagnostic);

/** Evaluate fixed-grid energy and any requested derivative families. */
/** @native-contract generativeqc_nonlocal_plan_execute
 * @behavior Evaluate fixed-grid nonlocal energy and requested derivative families.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. input/result
 * are required. For the prepared point_count=N, coordinates and density_gradient each have 3*N
 * values in point/xyz order, weights and density each N. All four pointers are required;
 * density must be strictly positive and inputs finite. Optional vrho and vsigma must both be
 * provided with count N. Optional point_derivative and weight_derivative must both be provided
 * with counts 3*N and N. Omitted families use NULL/zero counts.
 * @outputs Writes energy plus selected functional-density or independent fixed-grid
 * point/weight derivatives. These are not complete moving-atom/grid nuclear forces.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Input grid/density
 * arrays are not retained; outputs are transactionally staged in provider-owned workspace.
 * @errors Invalid domains, shapes, ABI, capacity or evaluation failures return status and
 * preserve all caller numerical outputs; copy-out occurs only after successful evaluation.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Atomic units: points Bohr, weights Bohr^3, density Bohr^-3, density_gradient Bohr^-4,
 * derived sigma=|grad rho|^2 Bohr^-8; energy Hartree. vrho/vsigma follow the unweighted
 * functional-derivative convention before outer quadrature weights. Point/weight outputs
 * differentiate independent fixed-grid coordinates/weights, not full nuclear motion.
 */
GENERATIVEQC_API generativeqc_status generativeqc_nonlocal_plan_execute(
    generativeqc_nonlocal_plan* plan, const generativeqc_nonlocal_input_descriptor* input,
    generativeqc_nonlocal_result_descriptor* result);

#endif
