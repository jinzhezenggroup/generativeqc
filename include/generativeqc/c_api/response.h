#ifndef GENERATIVEQC_C_API_RESPONSE_H
#define GENERATIVEQC_C_API_RESPONSE_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/response.h> directly."
#endif

/* Orbital response, GMRES workspace, and Krylov recycling C APIs. */

/** Opaque CPU retained response-vector owner; it owns no physical method state. */
typedef struct generativeqc_response_recycle generativeqc_response_recycle;

/** Shape-only recycle limits. Initialize the complete current ABI header.
 * A vector capacity of zero is valid when max_retained_bytes cannot hold one
 * vector; no dimension-sized storage is allocated by creation.
 */
typedef struct generativeqc_response_recycle_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t dimension;
  uint64_t max_vectors;
  uint64_t max_retained_bytes;
} generativeqc_response_recycle_descriptor_v1;

/** Borrowed FP64 columns with signed element strides, including repeated views.
 * storage is the lowest declared address, origin locates logical (0,0), and
 * element_count bounds all addressed elements. Empty columns need no storage.
 * Initialize this complete ABI header even when used as a nested descriptor.
 */
typedef struct generativeqc_response_columns_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* storage;
  uint64_t element_count;
  uint64_t rows;
  uint64_t columns;
  uint64_t origin;
  int64_t row_stride;
  int64_t column_stride;
} generativeqc_response_columns_v1;

/** Numeric capacities in bytes, excluding object/provider/allocator overhead.
 * Workspace bounds are additional to already retained payload; projection
 * includes caller publication, update includes an entire replacement and scratch.
 */
typedef struct generativeqc_response_recycle_capacity_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t dimension;
  uint64_t vector_capacity;
  uint64_t retained_capacity_bytes;
  uint64_t projection_workspace_bytes;
  uint64_t update_workspace_bytes;
} generativeqc_response_recycle_capacity_v1;

/** Actual retained payload and tracked native-array high-water mark.
 * The peak also observes failed attempts; it excludes borrowed inputs, detached
 * caller copies, object/provider/allocator overhead and physical endpoint storage.
 */
typedef struct generativeqc_response_recycle_state_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t dimension;
  uint64_t vector_count;
  uint64_t generation;
  uint64_t storage_bytes;
  uint64_t measured_live_bytes;
  uint64_t measured_peak_bytes;
  uint64_t allocation_count;
} generativeqc_response_recycle_state_v1;

/** @native-contract generativeqc_response_recycle_capacity_v1_get
 * @behavior Query native CPU retained-vector and additional workspace capacities.
 * @inputs Full-size current-ABI descriptor/output headers; positive dimension and limits.
 * @outputs Writes capacity on success only, including a possible zero vector capacity.
 * @errors INVALID_ARGUMENT for invalid/overflowing sizes; ABI_MISMATCH for bad headers.
 * @lifetime Borrows descriptors synchronously and retains no pointers.
 * @execution Allocation-free CPU metadata query; no Python, compiler or device operation.
 * @units All storage/workspace fields are numeric payload bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_capacity_v1_get(
    const generativeqc_response_recycle_descriptor_v1* descriptor,
    generativeqc_response_recycle_capacity_v1* output);

/** @native-contract generativeqc_response_recycle_create_v1
 * @behavior Create an empty native CPU retained response-vector owner.
 * @inputs Full-size current-ABI descriptor with positive dimension/limits and nonnull slot.
 * @outputs Clears the slot after required nonnull checks; publishes an owner on success.
 * @errors Invalid/overflowing counts, ABI mismatch and allocation failure return status.
 * @lifetime Caller owns the handle and must destroy it; descriptors are not retained.
 * @execution Synchronous CPU metadata ownership; no dimension-sized allocation until work.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_create_v1(
    const generativeqc_response_recycle_descriptor_v1* descriptor,
    generativeqc_response_recycle** output);

/** @native-contract generativeqc_response_recycle_state_v1_get
 * @behavior Read generation, retained-vector count and actual native array allocation telemetry.
 * @inputs Live owner and full-size current-ABI output header.
 * @outputs Writes scalar state on success only; telemetry is not full endpoint accounting.
 * @errors INVALID_ARGUMENT for NULL; ABI_MISMATCH for an invalid output header.
 * @lifetime Copies metadata, not vector views; serialize operations/destruction per owner.
 * @execution Synchronous context-free CPU query, without scientific work or allocation.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_state_v1_get(
    const generativeqc_response_recycle* owner, generativeqc_response_recycle_state_v1* output);

/** @native-contract generativeqc_response_recycle_project_v1
 * @behavior Project one RHS onto the native retained orthonormal directions.
 * @inputs Live owner/current generation, full-size current-ABI FP64 one-column RHS descriptor,
 * dimension-sized output and additional workspace budget. RHS may have signed/repeated strides.
 * @outputs Writes a detached guess on success only; output may alias borrowed RHS storage.
 * @errors Stale generation, shape/extent/overflow or nonfinite input are invalid; bad ABI
 * returns ABI_MISMATCH. Insufficient budget returns OUT_OF_MEMORY before numeric allocation.
 * @lifetime Input storage is borrowed only during the call; output remains caller-owned.
 * @execution Synchronous CPU linear algebra. Caller validates physical reference/model leases;
 * this numeric operation does not certify a physical operator or a converged solution.
 * @units max_workspace_bytes excludes existing retained storage and object/provider overhead.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_project_v1(
    const generativeqc_response_recycle* owner, uint64_t expected_generation,
    const generativeqc_response_columns_v1* rhs, double* output, uint64_t output_count,
    uint64_t max_workspace_bytes);

/** @native-contract generativeqc_response_recycle_update_v1
 * @behavior Atomically replace retained directions using old vectors, solution then basis,
 * in that order, with twice-reorthogonalized MGS and cutoff 1e-12*max(1,original norm).
 * @inputs Live owner/current generation and full-size current-ABI borrowed FP64 solution
 * (one column)/basis descriptors with matching dimension, positive next retained limits,
 * plus additional workspace bytes. Limits may change without copying old vectors to the caller.
 * @outputs Success replaces vectors and increments generation. Values beyond reached capacity
 * are not visited; failure preserves logical vectors/generation, not allocation-attempt telemetry.
 * @errors Invalid/stale/overflowing metadata and visited nonfinite input return status; bad ABI
 * returns ABI_MISMATCH. Insufficient budget returns OUT_OF_MEMORY before numeric allocation.
 * @lifetime Inputs are borrowed synchronously and copied as needed; no native views escape.
 * @execution Synchronous CPU linear algebra, with bounded replacement not a full candidate panel.
 * Caller validates physical compatibility and invokes updates only for accepted solves.
 * @units max_workspace_bytes excludes existing retained payload and object/provider overhead.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_update_v1(
    generativeqc_response_recycle* owner, uint64_t expected_generation,
    const generativeqc_response_columns_v1* solution, const generativeqc_response_columns_v1* basis,
    uint64_t max_vectors, uint64_t max_retained_bytes, uint64_t max_workspace_bytes);

/** @native-contract generativeqc_response_recycle_copy_v1
 * @behavior Copy retained directions for explicit diagnostics or transport.
 * @inputs Live owner/current generation, a valid contiguous column range, and
 * output_count=dimension*column_count doubles;
 * output may be NULL only when that count is zero.
 * @outputs Writes detached column-major vectors on success only.
 * @errors Stale generation, invalid pointers or output size return INVALID_ARGUMENT.
 * @lifetime Caller owns the copy, which survives owner replacement/destruction.
 * @execution Synchronous CPU copy, not part of normal solve projection/update scheduling.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycle_copy_v1(
    const generativeqc_response_recycle* owner, uint64_t expected_generation, uint64_t first_column,
    uint64_t column_count, double* output, uint64_t output_count);

/** @native-contract generativeqc_response_recycle_destroy
 * @behavior Release a CPU retained-vector owner and all its array payload.
 * @inputs Owned handle or NULL; NULL is a no-op, repeated destruction is invalid.
 * @lifetime Invalidates the handle, not detached caller-owned diagnostic copies.
 * @execution Synchronous cleanup; no Python/compiler/device or physical callback.
 */
GENERATIVEQC_API void generativeqc_response_recycle_destroy(generativeqc_response_recycle* owner);

/** Return a stable, process-lifetime error string for a status code. */
/** @native-contract generativeqc_status_message
 * @behavior Describe a native status code, including unrecognized values.
 * @inputs Any generativeqc_status integer is accepted.
 * @outputs Returns a NUL-terminated message; unknown codes return "unknown status".
 * @lifetime Borrowed immutable process-lifetime storage; never modify or free it.
 * @execution Synchronous, context-free read; no allocation or execution.
 */
GENERATIVEQC_API const char* generativeqc_status_message(generativeqc_status status);

/** @native-contract generativeqc_response_action_v1
 * @behavior Apply one caller-owned real-FP64 linear action without assuming symmetry.
 * @inputs user_data belongs to the caller; input and output have dimension entries and
 * never alias. Input is read-only; overwrite every output entry.
 * @outputs SUCCESS promises finite output. The physical operator and optional linear right
 * preconditioner remain distinct scientific actions; this callback does not infer a transpose.
 * @lifetime The solver borrows callback/data/vector pointers only for the synchronous call;
 * retaining a temporary vector pointer is invalid. The caller owns scientific state/leases.
 * @errors A failing native status aborts without publishing a solve result. Callbacks must
 * not unwind a foreign-language exception through the C boundary.
 * @execution Synchronous CPU caller action; its allocations/providers have independent budgets.
 * @units Response-vector and operator units are declared by the scientific method adapter.
 */
typedef generativeqc_status (*generativeqc_response_action_v1)(void* user_data, const double* input,
                                                               double* output, size_t dimension);

enum {
  GENERATIVEQC_RESPONSE_COLLECT_HISTORY = 1u,
  GENERATIVEQC_RESPONSE_COLLECT_BASIS = 2u,
  GENERATIVEQC_RESPONSE_COLLECT_TIMING = 4u
};

/** One bounded CPU restarted right-preconditioned GMRES request.
 * Initialize the complete ABI header and every field. dimension, restart,
 * max_iterations, max_workspace_bytes, reorthogonalize, true_residual_every and
 * stagnation_window are positive; rtol is in [0,1), other tolerances are finite
 * and nonnegative. Only the collection bits declared above are accepted.
 * rhs is a finite dimension-vector; initial_guess is NULL or the same shape.
 * apply is required for execution; precondition is an optional linear right
 * preconditioner, not a second physical operator. Both callbacks overwrite their
 * output. GMRES accepts only a fresh unpreconditioned physical residual against
 * max(atol, rtol*norm(rhs)). This does not turn CPHF/CPKS/Lambda/CC into the same
 * scientific equation or infer a transpose from a nonsymmetric primal action.
 */
typedef struct generativeqc_response_gmres_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t dimension;
  const double* rhs;
  const double* initial_guess;
  generativeqc_response_action_v1 apply;
  void* apply_data;
  generativeqc_response_action_v1 precondition;
  void* precondition_data;
  double rtol;
  double atol;
  uint64_t restart;
  uint64_t max_iterations;
  uint64_t max_workspace_bytes;
  uint32_t reorthogonalize;
  uint32_t flags;
  double breakdown_tolerance;
  uint64_t true_residual_every;
  uint64_t stagnation_window;
  double stagnation_tolerance;
} generativeqc_response_gmres_descriptor_v1;

enum {
  GENERATIVEQC_RESPONSE_INITIAL_RESIDUAL = 1,
  GENERATIVEQC_RESPONSE_CONVERGED = 2,
  GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT = 3,
  GENERATIVEQC_RESPONSE_MAX_ITERATIONS = 4,
  GENERATIVEQC_RESPONSE_BREAKDOWN = 5,
  GENERATIVEQC_RESPONSE_STAGNATION = 6,
  GENERATIVEQC_RESPONSE_NONFINITE_INPUT = 7,
  GENERATIVEQC_RESPONSE_NONFINITE_OPERATOR = 8,
  GENERATIVEQC_RESPONSE_NONFINITE_PRECONDITIONER = 9,
  GENERATIVEQC_RESPONSE_ZERO_RHS = 10,
  GENERATIVEQC_RESPONSE_RANK_DEFICIENT_RHS = 11
};

typedef struct generativeqc_response_result generativeqc_response_result;

/** Immutable borrowed response diagnostics; initialize struct_size/abi_version.
 * Every array belongs to the result handle and expires at destruction. basis is
 * column-major (dimension, basis_columns), with Arnoldi vectors corresponding
 * to the published best iterate. Optional arrays are NULL with zero counts when
 * not collected. Workspace refusal has no dimension-sized solution allocation.
 * measured_workspace_peak_bytes covers solver-owned numeric arrays only:
 * input spans, callback/provider allocations, allocator/object overhead and
 * caller-made publication copies are excluded, not a complete endpoint receipt.
 */
typedef struct generativeqc_response_result_view_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t reason;
  int32_t converged;
  uint64_t dimension;
  const double* solution;
  uint64_t solution_count;
  const double* history;
  uint64_t history_count;
  const double* basis;
  uint64_t basis_columns;
  double residual_norm;
  double relative_residual;
  uint64_t iterations;
  uint64_t restarts;
  uint64_t operator_actions;
  uint64_t preconditioner_actions;
  uint64_t workspace_bytes;
  uint64_t measured_workspace_peak_bytes;
  uint64_t workspace_allocation_count;
  double orthogonalization_seconds;
  double operator_seconds;
} generativeqc_response_result_view_v1;

/** @native-contract generativeqc_response_gmres_workspace_v1
 * @behavior Query the existing shared CPU GMRES owner's conservative numeric workspace.
 * @inputs A full-size current-ABI request with valid dimension/options, and nonnull output.
 * Array/callback pointers are ignored and may be NULL; no input vectors are read.
 * @outputs Writes required bytes on success only, even when the request's budget is smaller.
 * @lifetime Borrows descriptors synchronously; retains no caller memory or context.
 * @errors INVALID_ARGUMENT for invalid/overflowing options, ABI_MISMATCH for bad headers.
 * @execution Allocation-free, callback-free CPU metadata query; no device or compiler work.
 * @units Workspace and budget are bytes; dimensions and iteration controls are counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_gmres_workspace_v1(
    const generativeqc_response_gmres_descriptor_v1* descriptor, uint64_t* output);

/** @native-contract generativeqc_response_solve_v1
 * @behavior Execute the shared bounded CPU GMRES controller, preserving the physical
 * operator and optional linear preconditioner supplied by the caller.
 * @inputs A full-size current-ABI request obeying its array/options/callback contracts and
 * a nonnull result slot. No execution context or Python/compiler runtime is required.
 * @outputs Clears the slot after required nonnull checks, then publishes an owning result.
 * SUCCESS means a valid diagnostic result, not convergence: inspect its converged/reason.
 * Workspace shortage returns a WORKSPACE_LIMIT result without invoking callbacks or making
 * dimension-sized allocations. Callback failure aborts without publishing a result.
 * @lifetime Copies required results; borrows inputs/callbacks only during this call. Destroy
 * the returned handle with generativeqc_response_result_destroy. Independent solves are
 * independent.
 * @errors ABI_MISMATCH for bad headers; invalid/overflowing options return INVALID_ARGUMENT;
 * callback status propagates, allocation failure returns OUT_OF_MEMORY. Iteration exhaustion,
 * breakdown and nonfinite action data are explicit result reasons, never false convergence.
 * @execution Synchronous CPU-only solve. This is a controller, not an installed molecular HVP
 * endpoint; caller callbacks retain all method-specific equations and lifetime validation.
 * @units FP64 response-vector units belong to the declared operator; tolerances apply to its
 * unpreconditioned residual norm. Workspace quantities are bytes.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_response_solve_v1(const generativeqc_response_gmres_descriptor_v1* descriptor,
                               generativeqc_response_result** result);

/** @native-contract generativeqc_response_result_view_v1_get
 * @behavior Borrow immutable diagnostics and arrays from a completed response result.
 * @inputs A live result and full-size current-ABI output view with initialized header.
 * @outputs Writes a complete view on success only; consult reason/converged independently
 * of the API status. Optional arrays and refusal output obey the view's contracts.
 * @lifetime The handle owns all referenced arrays; copy any data needed after destruction.
 * @errors INVALID_ARGUMENT for NULL inputs, ABI_MISMATCH for invalid view headers.
 * @execution Synchronous context-free read; no allocation, callbacks or numerical execution.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_result_view_v1_get(
    const generativeqc_response_result* result, generativeqc_response_result_view_v1* output);

/** @native-contract generativeqc_response_result_destroy
 * @behavior Release a response result and its solver-owned diagnostics.
 * @inputs An owned result handle or NULL; NULL is a no-op.
 * @lifetime Invalidates all borrowed views; double destruction or later use is invalid.
 * @execution Synchronous context-free cleanup; no scientific callback or device operation.
 */
GENERATIVEQC_API void generativeqc_response_result_destroy(generativeqc_response_result* result);

/** @native-contract generativeqc_response_validate_v1
 * @behavior Validate a method/provider lease at sequential response boundaries.
 * @inputs user_data is caller-owned scientific state; this callback performs no linear action.
 * @outputs SUCCESS certifies that the current lease still permits the request.
 * @errors A failing status aborts the sequence; do not unwind foreign exceptions through C.
 * @lifetime Borrowed synchronously, including zero-RHS and resource-refused requests.
 * @execution Optional synchronous CPU callback, not a convergence certificate.
 */
typedef generativeqc_status (*generativeqc_response_validate_v1)(void* user_data);

/** @native-contract generativeqc_response_publish_v1
 * @behavior Consume one borrowed sequential response publication, in RHS order.
 * @inputs index is zero-based; view has the same layout as an owned result view. A workspace
 * refusal has no solution allocation. SUCCESS does not imply the individual solve converged.
 * @outputs Copy or consume arrays synchronously; callback side effects are not rolled back.
 * @lifetime The view and every native array expire when this callback returns; retaining them
 * is invalid. Caller-owned copied solution/basis arrays are charged by the sequence.
 * @errors Failing status aborts without publishing the summary; no foreign exception may unwind.
 * @execution Synchronous CPU callback. History copies, publisher object bookkeeping and
 * physical provider allocations have separate budgets, not complete endpoint accounting.
 */
typedef generativeqc_status (*generativeqc_response_publish_v1)(
    void* user_data, size_t index, const generativeqc_response_result_view_v1* view);

/** Independent RHS sequence; initialize both complete ABI headers.
 * gmres supplies common controls/actions; gmres.rhs points to borrowed FP64 matrix storage
 * and gmres.initial_guess must be NULL. Strides/count are in double elements and describe
 * nonnegative offsets within rhs_element_count. row_stride is positive for nonempty input;
 * column_stride may be zero to repeat a column. No input may change during execution.
 * max_numeric_bytes bounds active solver/staging plus earlier published solution/basis
 * arrays. gmres.max_workspace_bytes separately limits each solve. This is a streamed
 * prefix controller, not an atomic all-or-nothing retaining batch or block/recycled solver.
 */
typedef struct generativeqc_response_sequence_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_response_gmres_descriptor_v1 gmres;
  uint64_t rhs_count;
  uint64_t row_stride;
  uint64_t column_stride;
  uint64_t rhs_element_count;
  uint64_t max_numeric_bytes;
  generativeqc_response_validate_v1 validate;
  void* validate_data;
  generativeqc_response_publish_v1 publish;
  void* publish_data;
} generativeqc_response_sequence_descriptor_v1;

/** Caller-owned summary, valid only after API success. Peak workspace is a conservative
 * numeric bound including refused requests' required bytes, not measured physical endpoint
 * memory. Retention covers copied solution/basis arrays, not publisher-owned history or
 * bookkeeping. staging_peak_bytes measures the one native strided-input staging allocation.
 */
typedef struct generativeqc_response_sequence_summary_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t workspace_limited;
  uint64_t published_count;
  uint64_t converged_count;
  uint64_t operator_actions;
  uint64_t preconditioner_actions;
  uint64_t peak_workspace_bytes;
  uint64_t retained_solution_basis_bytes;
  uint64_t staging_peak_bytes;
} generativeqc_response_sequence_summary_v1;

/** @native-contract generativeqc_response_sequence_workspace_v1
 * @behavior Query first-request working storage and a conservative complete-sequence bound.
 * @inputs Full-size current-ABI sequence/nested GMRES descriptors and two nonnull outputs.
 * Only shape/control metadata is read; vector/callback pointers are ignored.
 * @outputs Writes both byte bounds on success only; empty sequences require zero numeric bytes.
 * @errors ABI_MISMATCH for headers; INVALID_ARGUMENT for invalid/overflowing controls,
 * strides or storage extents. No dimension-sized allocation or callback occurs.
 * @execution Synchronous context-free CPU metadata query; no Python/compiler/device required.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_sequence_workspace_v1(
    const generativeqc_response_sequence_descriptor_v1* descriptor, uint64_t* first_workspace_bytes,
    uint64_t* complete_workspace_bytes);

/** @native-contract generativeqc_response_sequence_solve_v1
 * @behavior Execute independent RHS requests through the existing bound native response owner.
 * @inputs Valid sequence and initialized summary header. Nonempty requests require readable
 * gmres.rhs, gmres.apply and publish; initial guesses are unsupported. validate is optional.
 * @outputs Publishes each result in order, then writes summary on API success only. Budget
 * exhaustion preserves an admitted prefix and publishes allocation-free WORKSPACE_LIMIT
 * diagnostics for the tail. Scientific nonconvergence remains a per-request result reason.
 * @lifetime Borrows inputs/callbacks for this call; each published view expires at callback
 * return. No native owner survives the call. Earlier callback side effects are not rolled back.
 * @errors Header/control errors precede callbacks; callback status propagates; allocation
 * failure returns OUT_OF_MEMORY. Never retries another solver on error.
 * @execution Synchronous CPU-only streaming; no method equations/symmetry are inferred.
 * @units FP64 vector units belong to the method; storage bounds are numeric bytes, not a
 * complete callback/provider/publisher physical allocation receipt.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_sequence_solve_v1(
    const generativeqc_response_sequence_descriptor_v1* descriptor,
    generativeqc_response_sequence_summary_v1* summary);

/** Native-owned independent-RHS controller with the existing bounded recycle policy.
 * gmres supplies common controls/actions; gmres.rhs and gmres.initial_guess are ignored and
 * gmres.initial_guess must be NULL. rhs is a signed-stride matrix with dimension rows and
 * one column per request. The recycle space is local to this call and never retains pointers.
 * Per-request output arrays have rhs.columns entries and are written only as requests publish.
 */
typedef struct generativeqc_response_recycled_sequence_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_response_gmres_descriptor_v1 gmres;
  generativeqc_response_columns_v1 rhs;
  uint64_t max_numeric_bytes;
  uint64_t* recycled_vector_counts;
  uint64_t* workspace_bytes;
  double* recycling_seconds;
  generativeqc_response_validate_v1 validate;
  void* validate_data;
  generativeqc_response_publish_v1 publish;
  void* publish_data;
} generativeqc_response_recycled_sequence_descriptor_v1;

/** Output is valid only on API success. Numeric workspace excludes borrowed RHS storage,
 * physical operator callbacks/providers and allocator/object metadata. */
typedef struct generativeqc_response_recycled_sequence_summary_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t workspace_limited;
  int32_t rank_deficient_rhs;
  uint64_t published_count;
  uint64_t converged_count;
  uint64_t operator_actions;
  uint64_t preconditioner_actions;
  uint64_t rhs_rank;
  uint64_t peak_workspace_bytes;
  uint64_t retained_solution_basis_bytes;
  uint64_t rank_workspace_bytes;
  uint64_t staging_peak_bytes;
} generativeqc_response_recycled_sequence_summary_v1;

/** @native-contract generativeqc_response_recycled_sequence_solve_v1
 * @behavior Run independent RHS GMRES requests in order, carrying a bounded native recycle
 * space between converged solves. Rank diagnostics, admission, projection, replacement and
 * the per-RHS controller loop stay inside the response owner; physical actions remain the
 * caller's nonsymmetric method callbacks and every solve accepts only a fresh true residual.
 * @inputs Full-size current-ABI descriptor and initialized summary. RHS is finite FP64 storage
 * matching dimension x request count. max_numeric_bytes bounds the response-side workspace
 * after the caller has accounted for its retained RHS allocation. The nested GMRES workspace
 * remains an independent per-solve cap. The validate callback is run before numeric work and
 * at request/publication boundaries.
 * @outputs Publishes each result in order and writes the summary on API success only. Capacity
 * refusal returns allocation-free WORKSPACE_LIMIT diagnostics, preserving any admitted prefix.
 * Per-request recycle-count/workspace/time arrays are caller-owned diagnostics.
 * @lifetime Borrows arrays and callbacks synchronously. Result views expire when publish
 * returns; the native recycle space and all staging are destroyed before this function exits.
 * Earlier callback side effects are not rolled back on later callback failure.
 * @errors Invalid shapes/strides/options return INVALID_ARGUMENT; bad headers return
 * ABI_MISMATCH; callback statuses propagate; allocation failures return OUT_OF_MEMORY. A
 * failed selected native call never retries a Python controller.
 * @execution Synchronous CPU response control. No method symmetry, physical operator, CUDA
 * execution or complete endpoint allocation is inferred by this generic controller.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycled_sequence_solve_v1(
    const generativeqc_response_recycled_sequence_descriptor_v1* descriptor,
    generativeqc_response_recycled_sequence_summary_v1* summary);

/** Native-owned recycled multi-RHS controller supporting either an automatic local
 * recycle space (recycle == NULL) or a caller-owned host recycle handle updated in place
 * after each converged solve. max_vectors/max_retained_bytes default to 8 / 8 MiB when 0.
 */
typedef struct generativeqc_response_recycled_sequence_descriptor_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_response_gmres_descriptor_v1 gmres;
  generativeqc_response_columns_v1 rhs;
  uint64_t max_numeric_bytes;
  generativeqc_response_recycle* recycle;
  uint64_t expected_generation;
  uint64_t max_vectors;
  uint64_t max_retained_bytes;
  uint64_t* recycled_vector_counts;
  uint64_t* workspace_bytes;
  double* recycling_seconds;
  generativeqc_response_validate_v1 validate;
  void* validate_data;
  generativeqc_response_publish_v1 publish;
  void* publish_data;
} generativeqc_response_recycled_sequence_descriptor_v2;

/** Caller-owned summary for v2 recycled sequences, including final recycle generation. */
typedef struct generativeqc_response_recycled_sequence_summary_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t workspace_limited;
  int32_t rank_deficient_rhs;
  uint64_t published_count;
  uint64_t converged_count;
  uint64_t operator_actions;
  uint64_t preconditioner_actions;
  uint64_t rhs_rank;
  uint64_t peak_workspace_bytes;
  uint64_t retained_solution_basis_bytes;
  uint64_t rank_workspace_bytes;
  uint64_t staging_peak_bytes;
  uint64_t final_recycle_generation;
} generativeqc_response_recycled_sequence_summary_v2;

/** @native-contract generativeqc_response_recycled_sequence_solve_v2
 * @behavior Run independent RHS GMRES requests in order using either a local bounded
 * recycle space or a borrowed caller-owned host recycle handle updated after each converged
 * solve. Rank assessment, workspace admission, projection, replacement and per-RHS control
 * remain native; physical actions remain caller callbacks with fresh true-residual gates.
 * @inputs Full-size current-ABI v2 descriptor and initialized summary. When recycle is
 * nonnull, its dimension must match gmres.dimension and its generation must equal
 * expected_generation; max_vectors and max_retained_bytes default to 8 and 8 MiB when 0.
 * @outputs Publishes each result in order and writes summary on API success only, including
 * final_recycle_generation. Failed/refused solves leave recycle state unchanged.
 * @lifetime Borrows RHS, callbacks, and optional recycle handle synchronously. Result views
 * expire at publish return. Earlier converged updates to a borrowed recycle handle persist.
 * @errors Invalid shapes/strides/generation/options return INVALID_ARGUMENT; bad headers
 * return ABI_MISMATCH; callback statuses propagate; allocation failures return OUT_OF_MEMORY.
 * @execution Synchronous CPU response control. No method symmetry, device residency, or
 * complete endpoint memory accounting is inferred by this controller.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_recycled_sequence_solve_v2(
    const generativeqc_response_recycled_sequence_descriptor_v2* descriptor,
    generativeqc_response_recycled_sequence_summary_v2* summary);

/** Native-owned block-Arnoldi multi-RHS controller; initialize complete ABI headers.
 * gmres supplies common tolerances/iterations/flags and the operator action; gmres.rhs,
 * gmres.initial_guess and gmres.precondition must be NULL (blocked GMRES is unpreconditioned).
 * rhs is a signed-stride FP64 matrix with dimension rows and one column per request.
 */
typedef struct generativeqc_response_block_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_response_gmres_descriptor_v1 gmres;
  generativeqc_response_columns_v1 rhs;
  uint64_t max_numeric_bytes;
  generativeqc_response_validate_v1 validate;
  void* validate_data;
  generativeqc_response_publish_v1 publish;
  void* publish_data;
} generativeqc_response_block_descriptor_v1;

/** Caller-owned summary for block-Arnoldi multi-RHS execution, valid only on API success. */
typedef struct generativeqc_response_block_summary_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t workspace_limited;
  int32_t rank_deficient_rhs;
  uint64_t published_count;
  uint64_t converged_count;
  uint64_t operator_actions;
  uint64_t rhs_rank;
  uint64_t peak_workspace_bytes;
} generativeqc_response_block_summary_v1;

/** @native-contract generativeqc_response_block_workspace_v1
 * @behavior Query the conservative numeric workspace bound of a block-Arnoldi solve.
 * @inputs Full-size current-ABI block/GMRES/column descriptors and a nonnull byte output.
 * Only shape and control metadata are read; data and callback pointers are ignored.
 * @outputs Writes required numeric bytes on API success only; empty RHS requires zero bytes.
 * @errors ABI_MISMATCH for headers; INVALID_ARGUMENT for invalid/overflowing controls or
 * preconditioned requests. No dimension-sized allocation or callback occurs.
 * @execution Synchronous context-free CPU metadata query.
 */
GENERATIVEQC_API generativeqc_status generativeqc_response_block_workspace_v1(
    const generativeqc_response_block_descriptor_v1* descriptor, uint64_t* workspace_bytes);

/** @native-contract generativeqc_response_block_solve_v1
 * @behavior Solve multiple RHS vectors jointly with native block-Arnoldi, thin-QR/SVD range
 * factorization, scale-safe SVD least squares, and fresh true-residual convergence gates.
 * @inputs Full-size current-ABI block descriptor and initialized summary. Nonempty requests
 * require finite FP64 rhs columns, gmres.apply, and publish; gmres.initial_guess and
 * gmres.precondition must be NULL. validate is optional.
 * @outputs Publishes each column result in order (sharing one basis view when requested) and
 * writes summary on API success only. Budget refusal publishes allocation-free WORKSPACE_LIMIT
 * diagnostics with zero operator actions.
 * @lifetime Borrows inputs and callbacks synchronously; published views expire when publish
 * returns. No native solver handle survives this call.
 * @errors Header mismatches return ABI_MISMATCH; invalid shapes/options return INVALID_ARGUMENT;
 * callback statuses propagate; allocation failures return OUT_OF_MEMORY.
 * @execution Synchronous CPU response control; no method symmetry or device execution is inferred.
 * @units FP64 vector units belong to the method; workspace bytes bound solver numeric buffers.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_response_block_solve_v1(const generativeqc_response_block_descriptor_v1* descriptor,
                                     generativeqc_response_block_summary_v1* summary);

/* Seeger-Pople / Davidson orbital-Hessian stability analysis over a real symmetric operator. */

#define GENERATIVEQC_ORBITAL_STABILITY_CERTIFIED_STABLE 1
#define GENERATIVEQC_ORBITAL_STABILITY_UNSTABLE 2
#define GENERATIVEQC_ORBITAL_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT 3

#define GENERATIVEQC_ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS 1u

/** Controls for native Davidson orbital-Hessian stability analysis.
 * Initialize struct_size and abi_version. Zero count fields select the native
 * defaults unless GENERATIVEQC_ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS is set
 * (in which case complete_space_limit, dense_seed_count,
 * complement_probe_iterations, and max_davidson_iterations are honored verbatim).
 */
typedef struct generativeqc_orbital_stability_options_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  uint64_t max_subspace_directions;
  uint64_t complete_space_limit;
  uint64_t unit_seed_count;
  uint64_t dense_seed_count;
  uint64_t complement_probe_iterations;
  uint64_t tracked_roots;
  uint64_t max_davidson_iterations;
  double instability_threshold;
  double davidson_residual_tolerance;
} generativeqc_orbital_stability_options_v1;

/** Caller-owned output record for native Davidson orbital-Hessian stability analysis. */
typedef struct generativeqc_orbital_stability_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t status;
  int32_t full_space_certified;
  double lowest_eigenvalue;
  double residual_norm;
  uint64_t total_rotation_dim;
  uint64_t searched_subspace_dim;
  uint64_t hessian_actions;
} generativeqc_orbital_stability_result_v1;

/** @native-contract generativeqc_orbital_stability_davidson_v1
 * @behavior Run the native Seeger-Pople / preconditioned block-Davidson orbital
 * stability solver (with exact full-space diagonalization up to complete_space_limit
 * and orthogonal-complement confirmation probing) over a caller-supplied real symmetric
 * orbital Hessian matrix-vector product.
 * @inputs dimension, finite FP64 diagonal[dimension], callback action (when dimension > 0),
 * optional current-ABI options (NULL uses native defaults), initialized current-ABI result,
 * and optional lowest_eigenvector[dimension] buffer.
 * @outputs Writes result (and lowest_eigenvector if non-NULL and available) on SUCCESS only.
 * @errors ABI_MISMATCH for bad headers; INVALID_ARGUMENT for invalid pointers/options/nonfinite
 * diagonal; callback statuses propagate; allocation failures return OUT_OF_MEMORY.
 * @lifetime Borrows diagonal, options, callback, and eigenvector buffers synchronously.
 * @execution Synchronous CPU eigensolver; caller owns physical operator and state leases.
 * @units Eigenvalues, diagonal, and tolerances share the caller's orbital-Hessian units (Hartree).
 */
GENERATIVEQC_API generativeqc_status generativeqc_orbital_stability_davidson_v1(
    uint64_t dimension, const double* diagonal, generativeqc_response_action_v1 action,
    void* user_data, const generativeqc_orbital_stability_options_v1* options,
    generativeqc_orbital_stability_result_v1* result, double* lowest_eigenvector);

/** Query whether a method is currently executable. */
/** @native-contract generativeqc_method_available
 * @behavior Query the method registry availability bit, without preparing a calculation.
 * @inputs A generated method ID and a nonnull available pointer.
 * @outputs Writes 0 or 1 on success. This is registry availability, not a promise for every
 * context/basis/property.
 * @errors Unknown IDs or NULL output return INVALID_ARGUMENT without modifying a valid output.
 * @lifetime Copies one scalar into caller-owned storage; no native owner or buffer is retained.
 * @execution Synchronous immutable registry lookup; no numerical execution or device
 * initialization.
 */
GENERATIVEQC_API generativeqc_status generativeqc_method_available(generativeqc_method method,
                                                                   int32_t* available);

/** Resolve an exact canonical native-manifest name (no Python or dynamic Libxc discovery).
 * On invalid arguments or unknown names returns INVALID_ARGUMENT without writing out.
 * An accepted name identifies a provider, not contextual method/backend/property support. */
/** @native-contract generativeqc_method_from_name
 * @behavior Resolve an exact canonical generated native-manifest name to its method identifier.
 * @inputs canonical_name is a readable NUL-terminated string; output is writable for one
 * generativeqc_method. Names are case-sensitive with no alias or whitespace normalization.
 * @outputs Writes the method identifier only on SUCCESS; leaves output unchanged on failure.
 * @lifetime Borrows input/output storage only for this synchronous call; retains neither.
 * @errors Returns INVALID_ARGUMENT for a NULL argument, an empty name, or an unknown name.
 * @execution Immutable registry lookup without a context or numerical execution.
 */
GENERATIVEQC_API generativeqc_status generativeqc_method_from_name(const char* canonical_name,
                                                                   generativeqc_method* output);

/** Borrow the manifest's canonical NUL-terminated name, valid for process lifetime.
 * Unknown method IDs or NULL output return INVALID_ARGUMENT. */
/** @native-contract generativeqc_method_get_name
 * @behavior Look up the canonical generated native-manifest name for a method identifier.
 * @inputs method is a generated native identifier; output is writable for one const char pointer.
 * @outputs Writes the borrowed canonical name only on SUCCESS; leaves output unchanged on failure.
 * @lifetime The immutable returned NUL-terminated string remains valid for the process lifetime;
 * do not modify or free it.
 * @errors Returns INVALID_ARGUMENT for an unknown method identifier or NULL output.
 * @execution Immutable registry lookup without a context or numerical execution.
 */
GENERATIVEQC_API generativeqc_status generativeqc_method_get_name(generativeqc_method method,
                                                                  const char** output);

#endif
