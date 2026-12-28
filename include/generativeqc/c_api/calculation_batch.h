#ifndef GENERATIVEQC_C_API_CALCULATION_BATCH_H
#define GENERATIVEQC_C_API_CALCULATION_BATCH_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error \
    "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/calculation_batch.h> directly."
#endif

/* Calculation and batch preparation, diagnostics, warm states, and execution C APIs. */

/** Prepare one selected method for a valid context and system.
 * The resulting opaque handle retains execution resources until destroyed.
 */
/** @native-contract generativeqc_calculation_prepare
 * @behavior Prepare method execution resources from a copied system.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. context,
 * system, method descriptor and calculation output are required. Initialize nested
 * KS/guess/options descriptors when supplied; registry support remains subject to context,
 * basis, spin, precision and resource admission.
 * @outputs Writes one owning plan; after required-null checks, the output slot is cleared
 * before ABI/admission work.
 * @lifetime The plan retains its context and copies system/method configuration; source system,
 * descriptor and option buffers need not survive successful preparation. Context must outlive
 * the calculation.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. A required-null rejection
 * can leave the output slot unchanged; later failures leave it NULL.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Method energy tolerances use Hartree; geometries use Bohr. Resource limits are bytes,
 * and convergence residuals retain the method-specific descriptor meanings.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_prepare(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, generativeqc_calculation** calculation);

/** @native-contract generativeqc_calculation_prepare_with_host_resources_v1
 * @behavior Prepare one qualified FP64 CPU RHF/UHF provider with a shared modeled host
 * lease covering Direct (all-electron or scalar ECP) and all-electron CPU density-fitted
 * energy and analytic force replay, plus admitted preliminary initial guesses. Derive
 * capacity from the actual system, optional auxiliary basis, and method controls before
 * preparing the provider.
 * @inputs Follow generativeqc_calculation_prepare descriptor rules and provide a live
 * shared host resource handle. Admits Direct FP64 CPU RHF/UHF (including scalar ECP and
 * supported preliminary guesses on RHF) and all-electron CPU-fitted FP64 RHF/UHF (Hcore
 * or Huckel on RHF; Hcore on UHF).
 * @outputs Clears the output slot on entry; success publishes one owning calculation.
 * @lifetime The calculation holds its lease until destruction, even if the host metadata
 * handle is destroyed. No lease survives a failed preparation.
 * @errors Unsupported contexts return NOT_IMPLEMENTED, an insufficient shared cap returns
 * OUT_OF_MEMORY, and invalid input/ABI statuses follow the ordinary prepare contract.
 * @execution Synchronous. Owners sharing a cap serialize numerical workspace across contexts.
 * @units Bytes of modeled capacity, not an allocator, free-memory, or process RSS limit.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_prepare_with_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_host_resources* resources,
    generativeqc_calculation** calculation);

/** @native-contract generativeqc_system_create_named_ks_v1
 * @behavior Create a system with the immutable orbital basis defining a named composite.
 * @inputs context/input/name/output are required with current ABI headers. input supplies
 * atoms, charge and multiplicity; shell/primitive pointers and counts must be zero. The
 * method supplies representation. name follows exact named-program identity admission.
 * @outputs Clears the output on entry; success publishes a normalized owned system.
 * @lifetime Copies atoms and compiled basis data. The ordinary system destroy API applies.
 * @errors Unbound or unavailable programs return NOT_IMPLEMENTED. Invalid atom/basis domains,
 * ABI, allocation and system validation retain the ordinary system-construction statuses.
 * @execution Synchronous native template expansion and normalization; no files or Python.
 * @units Coordinates in Bohr, charge in electron-charge units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_named_ks_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* input,
    const generativeqc_named_ks_descriptor* name, generativeqc_system** system);

/** @native-contract generativeqc_calculation_prepare_named_ks_v1
 * @behavior Prepare a complete compiled KS program, including its dispersion terms.
 * @inputs context/system/descriptor/name/output are required. Both descriptors need ABI
 * headers. descriptor.method must be the PBE_RKS/PBE_UKS transport carrier matching the
 * named program's spin. ks_options, when supplied, contributes execution controls only;
 * the catalog owns every scientific primitive. NULL ks_options selects level-3 quadrature,
 * device-fused XC and a 256 MiB nonlocal budget. The optional CPU DF host limit
 * binds the modeled retained/scratch capacity and the named replay properties.
 * @outputs Clears the output slot on entry and publishes an owned calculation on success.
 * @lifetime Copies all inputs; context must outlive the returned calculation.
 * @errors Unknown/unavailable programs return NOT_IMPLEMENTED; identity/carrier conflicts
 * and changed defining basis data return INVALID_ARGUMENT. Bound composites require their
 * actual normalized orbital snapshot. A short effective CPU DF host limit
 * returns OUT_OF_MEMORY before scientific preparation. Usual ABI and numerical gates apply.
 * @execution Synchronous native preparation, without Python, SCF or reference engines.
 * @units Energy in Hartree, coordinates in Bohr, capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_prepare_named_ks_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_calculation** calculation);

/** @native-contract generativeqc_batch_prepare_named_ks_v1
 * @behavior Prepare a complete named KS program for an input-ordered native batch.
 * @inputs systems/system_count and flags follow generativeqc_batch_prepare. The method and
 * named descriptors follow generativeqc_calculation_prepare_named_ks_v1, including exact
 * identity checks and execution-control-only ks_options. The CPU DF host limit
 * covers the aggregate retained fleet plus the largest serialized workspace.
 * @outputs Clears the output slot on entry; success publishes one owning batch.
 * @lifetime Copies inputs and retains the context, which must outlive the batch.
 * @errors Uses the same fail-closed preparation statuses as the single-system endpoint.
 * @execution Synchronous; replay and failure isolation use the ordinary native batch API.
 * @units Coordinates in Bohr, energies in Hartree and capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_prepare_named_ks_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, generativeqc_batch** batch);

/** @native-contract generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1
 * @behavior Prepare an admitted Direct CPU FP64 named KS fleet (ordinary semilocal,
 * full-range hybrid, named D3/D4, r2SCAN-3c, admitted packed spherical ERIs, uncorrected
 * scalar ECPs, and admitted preliminary initial guesses). Reserve retained capacity and
 * the largest serialized workspace on the supplied host ledger.
 * @inputs Live CPU context, named systems, solver controls, a live host ledger and an effective
 * local byte limit no greater than INT64_MAX. Request ENERGY or ENERGY | FORCES; force
 * admission requires KS export.
 * Only ENABLE_WARM_STARTS and DISABLE_KS_EXPORT batch flags are accepted.
 * @outputs Clears batch on entry; publishes one owning batch on success. An energy-only lease
 * cannot execute forces. Admission checks the prepared force capability of every item.
 * @lifetime Copies inputs and retains the shared ledger; the resource metadata handle may be
 * destroyed before replay. The context must outlive the batch.
 * @errors Rejects unqualified programs, incompatible providers or a short local/shared budget;
 * a refusal publishes no batch or lease and performs no unbudgeted retry.
 * @execution Synchronous preparation and native replay serialize using the shared workspace.
 * @units Coordinates in Bohr, energies in Hartree, forces in Hartree/Bohr, capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, const generativeqc_host_resources* resources,
    uint64_t maximum_bytes, generativeqc_property_flags properties, generativeqc_batch** batch);

/** @native-contract generativeqc_batch_prepare_with_host_resources_v1
 * @behavior Prepare a qualified FP64 CPU RHF/UHF batch under a shared modeled host lease.
 * Reserve summed retained state (including retained preliminary seeds) and the largest
 * serialized workspace across the fleet before copying systems or preparing providers.
 * @inputs Live CPU context, validated systems, HF method descriptor (Direct all-electron
 * or scalar ECP, or all-electron CPU density-fitted, plus admitted preliminary guesses),
 * ordinary HF batch flags, a live host ledger, and a local byte limit <= INT64_MAX.
 * @outputs Clears batch on entry; publishes one owning batch on success covering energy
 * and analytic force replay.
 * @lifetime Copies inputs and retains the shared ledger; destroying the host metadata
 * handle does not close the batch. The context must outlive the batch.
 * @errors Rejects unqualified methods/providers with NOT_IMPLEMENTED, short local or
 * shared budgets with OUT_OF_MEMORY, and invalid inputs/flags with INVALID_ARGUMENT;
 * refusal publishes no batch or lease and performs no unbudgeted retry.
 * @execution Synchronous preparation and replay serialize against the shared workspace.
 * @units Coordinates in Bohr, energies in Hartree, forces in Hartree/Bohr, capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_prepare_with_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, generativeqc_batch_flags flags,
    const generativeqc_host_resources* resources, uint64_t maximum_bytes,
    generativeqc_batch** batch);

/** @native-contract generativeqc_batch_prepare_named_ks_with_host_hessian_resources_v1
 * @behavior Prepare a linked CPU Direct FP64 KS fleet for energy replay and
 * Hessian/HVP. Charge retained providers and serialized primal workspace plus the declared
 * derivative workspace against the local effective limit and the supplied shared host ledger.
 * For Direct restricted semilocal energy prefixes, native automatic initial guesses
 * also charge the sum of seed bytes and the largest serialized preparation scratch.
 * Explicit preliminary providers and automatic-seed force/saddle reservations are
 * not admitted by this entry point.
 * An explicit packed ERI request charges the actual packed value array and independently
 * enforces the named descriptor's fleet-wide packed value cap.
 * Admitted scalar ECP systems include their conservative setup workspace in the lease.
 * For admitted all-electron methods, RESERVE_HOST_HESSIAN_FORCES additionally models
 * the native force workspace and enables force replay on the same batch.
 * @inputs A live CPU context, named systems, a live host ledger, an effective
 * local byte limit and a positive derivative workspace. Only the warm-start and
 * host-Hessian force-reservation batch flags are allowed.
 * @outputs Clears the output slot on entry; success publishes one owning batch.
 * @lifetime The batch outlives the borrowed resources handle; the context must outlive the batch.
 * @errors Refuses insufficient capacity, out-of-scope providers and nonpositive derivative caps.
 * @execution Synchronous; admitted primal replay and derivatives serialize on the same host lease.
 * @units Capacities in bytes; energy and derivatives follow the named KS and Hessian APIs.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_prepare_named_ks_with_host_hessian_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, const generativeqc_host_resources* resources,
    uint64_t maximum_bytes, uint64_t derivative_workspace_bytes, generativeqc_batch** batch);

/** Bounded cold B3LYP RKS orbital proposal policy. The prefix includes the
 * first, unmixed proposal and counts against the ordinary iteration limit.
 * Set struct_size and abi_version as for other versioned descriptors, and
 * leave reserved zero. previous_weight is the fraction of the last proposal
 * in each later prefix step; maximum_bytes bounds the extra FP64 AO matrix. */
typedef struct generativeqc_rks_cold_fock_options_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t prefix_iterations;
  uint32_t reserved;
  double previous_weight;
  uint64_t maximum_bytes;
} generativeqc_rks_cold_fock_options_v1;

/** @native-contract generativeqc_batch_prepare_named_ks_cold_rks_v1
 * @behavior Prepare one direct FP64 CPU B3LYP-D3(BJ) RKS item with optional
 * warm reuse and a bounded Fock-proposal prefix on the initial cold solve.
 * The requested physical Fock and strict final verification are not damped.
 * @inputs Ordinary named KS preparation inputs; system_count is one. The
 * cold options are required; reserved is zero, weight is strictly between
 * zero and one, and the prefix is at least two and shorter than the SCF budget.
 * @outputs Clears the output slot on entry; success publishes an owning batch.
 * @lifetime Copies all controls and requires the context to outlive the batch.
 * @errors A malformed size/version returns ABI mismatch; incompatible methods,
 * invalid cold controls, seeded preliminary stages and insufficient workspace
 * fail without publishing a batch.
 * @execution Synchronous; restores, warm SCF and warm retry use no proposal prefix.
 * @units Coordinates in Bohr, energies in Hartree, the workspace cap in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_prepare_named_ks_cold_rks_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    const generativeqc_rks_cold_fock_options_v1* cold, generativeqc_batch_flags flags,
    generativeqc_batch** batch);

/** @native-contract generativeqc_ks_d3_resource_query_v1
 * @behavior Query the capacities of KS's retained per-system D3 correction owners.
 * @inputs A CPU_REFERENCE or CUDA selector, nonempty uint32 atom counts, and an ABI-headed
 * output are required. Each item's Cartesian replay extent (`3 * atom_count`) must fit
 * `uint32_t`; native allocation and fleet byte extents must also fit.
 * @outputs Publishes summed host/device/table/workspace capacities. maximum_bytes is the
 * minimum aggregate dispersion cap under the named batch's equal-per-item budget rule;
 * it can exceed the sum of retained bytes for ragged inputs. Output is unchanged on failure.
 * @lifetime Borrows inputs only for this call; no owner or pointer is retained.
 * @errors Invalid shape/backend returns INVALID_ARGUMENT; bad output header ABI_MISMATCH.
 * @execution Allocation-free shape query; CUDA is a selector even in CPU-only libraries.
 * This is correction capacity only, not complete KS admission, RSS or vendor-memory sizing.
 * @units Atom counts are dimensionless and all capacities are bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_ks_d3_resource_query_v1(
    generativeqc_backend backend, const uint32_t* atom_counts, uint32_t system_count,
    generativeqc_d3_runtime_diagnostic* output);

/** @native-contract generativeqc_ks_d4_resource_query_v1
 * @behavior Query the capacities of KS's retained per-system D4(BJ)-EEQ correction owners.
 * @inputs A CPU_REFERENCE or CUDA selector, nonempty uint32 atom counts, and an ABI-headed
 * output are required. Each item has 1 through 256 atoms, matching the production EEQ bound.
 * @outputs Publishes summed host/device/table/workspace capacities and per-item worker slots.
 * maximum_bytes is the minimum aggregate correction cap under equal-per-item budget shares.
 * profile, ATM and execution counters are zero (unspecified), not scientific results.
 * Output is unchanged on failure. Composite gCP storage is excluded.
 * @lifetime Borrows inputs only for this call; no owner or pointer is retained.
 * @errors Invalid shape/backend returns INVALID_ARGUMENT; bad output header ABI_MISMATCH.
 * @execution Allocation-free shape query; CUDA is a selector even in CPU-only libraries.
 * This is correction capacity only, not complete KS admission, RSS or vendor-memory sizing.
 * @units Atom and worker counts are dimensionless; all capacities are bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_ks_d4_resource_query_v1(
    generativeqc_backend backend, const uint32_t* atom_counts, uint32_t system_count,
    generativeqc_d4_runtime_diagnostic* output);

/** @native-contract generativeqc_calculation_prepare_named_ks_with_device_resources_v1
 * @behavior Prepare the complete named KS program with retained native device admission.
 * @inputs Named preparation inputs plus a live resources handle on the context's CUDA device.
 * Its selected inventory must include both electronic and correction capacities.
 * @outputs Clears calculation on entry and publishes an owned calculation on success.
 * @lifetime Copies inputs and shares resource ownership; the context must outlive the owner.
 * Closing the caller's resource handle cannot detach admission from execution or destruction.
 * @errors Same named-program validation and device-admission statuses as ordinary preparation.
 * Missing name/resources returns INVALID_ARGUMENT, with no unbudgeted retry.
 * @execution Synchronous; the shared prepared owner binds admission around setup and replay.
 * @units Coordinates in Bohr, energies in Hartree, capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_calculation_prepare_named_ks_with_device_resources_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    const generativeqc_device_resources* resources, generativeqc_calculation** calculation);

/** @native-contract generativeqc_batch_prepare_named_ks_with_device_resources_v1
 * @behavior Prepare a complete input-ordered named KS batch with retained device admission.
 * @inputs Named batch preparation inputs plus a live resources handle on the context's CUDA
 * device. The inventory includes electronic buffers and per-system correction owners.
 * @outputs Clears batch on entry and publishes one owning batch on success.
 * @lifetime Shares resource ownership across replay and geometry rebuild; the context must
 * outlive the batch. The caller may close its resources handle after successful preparation.
 * @errors Same named-program and device-admission validation as scalar preparation; missing
 * name/resources returns INVALID_ARGUMENT. Failure never retries without admission.
 * @execution Synchronous preparation; ordinary native batch replay and item failure isolation.
 * @units Coordinates in Bohr, energies in Hartree, capacities in bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_prepare_named_ks_with_device_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, const generativeqc_device_resources* resources,
    generativeqc_batch** batch);

/** @native-contract generativeqc_calculation_prepare_with_device_resources
 * @behavior Prepare the same scientific calculation with native-owned device admission.
 * The native owner binds around preparation and every execution, including component returns,
 * without Python observation control. Admission owns the serialized host-workspace schedule.
 * @inputs Ordinary calculation_prepare inputs plus a live selected device-resources handle.
 * The context must execute CUDA on the same visible device. The caller owns any matching
 * global-plan admission; an explicit cap is not full-plan or model-identity validation.
 * @outputs Follow calculation_prepare's output contract. Refusal never retries unbudgeted math.
 * @lifetime Retains the underlying resource owner; the metadata handle may close after success.
 * Keep the context alive through calculation destruction. Actual buffers/providers release their
 * charges with their real lifetimes, independently of frontend observation handles.
 * @errors Preserve ordinary preparation statuses. NULL resources/device mismatch/foreign or
 * concurrent resource binding return INVALID_ARGUMENT; CPU contexts return NOT_IMPLEMENTED;
 * numeric allocation shortage returns OUT_OF_MEMORY.
 * @execution Synchronous; serialize this calculation/context. Uses normal device visibility.
 * @units Numeric byte limits exclude separately declared runtime/library allowances, not RSS.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_prepare_with_device_resources(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor,
    const generativeqc_device_resources* resources, generativeqc_calculation** calculation);

/** @native-contract generativeqc_calculation_get_device_resources
 * @behavior Return another metadata handle for this calculation's actual native resource owner.
 * @inputs A live calculation and disjoint NULL output handle; serialize owner destruction.
 * @outputs Publish one owning metadata handle on success; failures leave the output unchanged.
 * @lifetime The metadata handle may outlive the calculation to observe real final releases;
 * it does not keep the scientific calculation or context alive. Destroy it independently.
 * @errors Invalid inputs return INVALID_ARGUMENT; an unbudgeted calculation returns
 * NOT_IMPLEMENTED; metadata allocation failure returns OUT_OF_MEMORY.
 * @execution Synchronous metadata operation under the context lock; no CUDA/Python work.
 * @units Same instrumented numeric/reservation/sample scope as device_resources_read, not RSS.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_device_resources(
    const generativeqc_calculation* calculation, generativeqc_device_resources** resources);
/** Release a prepared calculation and its retained execution resources. */
/** @native-contract generativeqc_calculation_destroy
 * @behavior Release the calculation exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Keep the associated context alive during destruction. Releases persistent resources
 * and invalidates the handle and all borrowed owner state.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_calculation_destroy(generativeqc_calculation* calculation);

/** @native-contract generativeqc_calculation_get_supported_properties_v1
 * @behavior Query context-qualified energy/force properties of an immutable prepared calculation.
 * @inputs A live prepared calculation and non-NULL output pointer; no SCF inputs are needed.
 * @outputs Returns admitted property flags for the exact system, method, backend and provider.
 * @lifetime The output is copied; callers own its value and keep the context alive.
 * @errors INVALID_ARGUMENT for NULL inputs; any failure leaves output unchanged.
 * @execution Synchronous no-work query; serialize against execution and owner destruction.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_supported_properties_v1(
    const generativeqc_calculation* calculation, generativeqc_property_flags* properties);

/**
 * Execute synchronously. To request forces, the caller owns result->forces and
 * provides at least 3 * atom_count doubles. A NULL pointer with force_count=0
 * requests energy and diagnostics only. Coordinates and all reported
 * derivatives use atomic units (Bohr, Hartree, Hartree/Bohr).
 */
/** @native-contract generativeqc_calculation_execute
 * @behavior Run the prepared method and copy its result synchronously.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. result is
 * required. forces=NULL and force_count=0 requests energy only; otherwise forces addresses at
 * least 3*atom_count doubles in atom-major xyz order.
 * @outputs On a completed solve writes energy, iterations, energy_change, density_rms,
 * converged and executed_backend. Copies requested forces only after convergence. The legacy
 * density_rms field is method-specific for correlated methods.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Each attempt
 * invalidates the method result token, precision-work and initial-guess state. Aggregate
 * precision/SCF/KS records reset only after output validation; a rejected output descriptor may
 * leave earlier records available. Copy diagnostics before the next execution.
 * @errors Validation errors return before scalar/force writes. When a native Result returns
 * normally, NOT_CONVERGED publishes its scalar diagnostics without copying forces. A backend
 * may instead throw NOT_CONVERGED before any Result (for example GFN2); the status alone
 * therefore does not guarantee scalar publication. Other failures do not supply a valid
 * scientific result; do not assume all outputs are unchanged. Unsupported force requests return
 * NOT_IMPLEMENTED.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Energy and energy_change are Hartree; forces are -dE/dR in Hartree/Bohr. Coordinates
 * are Bohr; SCF density change and physical commutator residuals are distinct quantities.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_execute(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* result);

/** @native-contract generativeqc_calculation_execute_periodic_v1
 * @behavior Execute a prepared periodic calculation with optional analytic Cauchy stress output.
 * @inputs Initialize result and, when non-NULL, stress with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize fields before setting optional force buffers. Passing
 * stress=NULL omits strain-derivative work and preserves generativeqc_calculation_execute.
 * @outputs Populates energy, convergence diagnostics, optional forces, and when stress is non-NULL
 * and the solve converges, writes the row-major 3x3 Cauchy stress tensor into stress->stress.
 * @errors INVALID_ARGUMENT for NULL calculation/result or invalid force buffers; ABI_MISMATCH for
 * descriptor size/version mismatch; NOT_IMPLEMENTED when stress is requested on a calculation that
 * does not advertise GENERATIVEQC_PROPERTY_STRESS; NOT_CONVERGED leaves stress untouched.
 * @lifetime Borrowed output descriptors and buffers must remain alive for the call; successful
 * copies belong to the caller. Keep calculation and context alive throughout the call.
 * @execution Synchronous; serialize execution, queries, and destruction on this owner/context.
 * @units Energy is Hartree, forces are Hartree/Bohr, and Cauchy stress is Hartree/Bohr^3.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_execute_periodic_v1(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* result,
    generativeqc_periodic_stress_v1* stress);

/** @native-contract generativeqc_calculation_execute_components_v1
 * @behavior Execute MP2 or CCSD(T) with optional same-reference companions.
 * @inputs Initialize every supplied result with its full struct_size and GENERATIVEQC_ABI_VERSION.
 * MP2/UMP2 support HF; RCCSD(T)/UCCSD(T) support HF and MP2. Unrestricted
 * companions use UHF/UMP2 on the selected CPU/CUDA backend and conventional or
 * explicitly fitted operator. NULL companion descriptors omit
 * that work. All supplied descriptors must request the same energy/force mode,
 * have disjoint output storage, and satisfy calculation_execute's buffer rules.
 * One converged RHF/UHF state and interaction owner serve the complete group.
 * Force companions are analytic, not finite differences or reference-oracle work.
 * @outputs With companions requested, outputs are published together only after every
 * requested component succeeds. With neither requested, preserves calculation_execute.
 * @errors With companions requested, nonconvergence and any failure leave every scientific
 * output untouched. Unsupported methods return NOT_IMPLEMENTED; invalid/aliased force
 * storage or inconsistent output modes return INVALID_ARGUMENT.
 * The existing per-endpoint numeric budget also bounds simultaneously live
 * companion inputs, outputs and workspace; it is not a process-RSS limit.
 * @lifetime Borrowed buffers must remain alive for the call. The caller owns successful copies.
 * @execution Synchronous; serialize execution/query/destruction on the owner/context.
 * @units Energy is Hartree; forces are minus the gradient in Hartree/Bohr.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_execute_components_v1(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* result,
    generativeqc_result_descriptor* hf, generativeqc_result_descriptor* mp2);

/** @native-contract generativeqc_calculation_get_mp2_component_diagnostic_v1
 * @behavior Read the completed same-reference MP2 companion diagnostic.
 * @inputs NULL out probes availability; otherwise initialize its full struct_size and abi_version.
 * @outputs Copies only the record from a successful current component execution.
 * @errors NOT_IMPLEMENTED before execution or after a legacy, rejected or failed replay.
 * Invalid owner/ABI returns INVALID_ARGUMENT/ABI_MISMATCH without writes.
 * @lifetime Host-only copy; the owner and context must outlive the query.
 * @execution Synchronous; serialize with execution and destruction.
 * @units Correlation energies are Hartree; force/response units follow the standard diagnostic.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_mp2_component_diagnostic_v1(
    const generativeqc_calculation* calculation, generativeqc_correlation_diagnostic* out);

/** Read separate density-update and physical SCF residual measures.
 * Available after a completed supported solve, including NOT_CONVERGED.
 * Returns NOT_IMPLEMENTED before execution, after a backend execution failure, or
 * when the method does not report a physical residual. Such returns leave
 * out untouched. A NULL out is an availability query; otherwise the caller
 * supplies struct_size and abi_version. Currently populated by LDA/PBE KS.
 */
/** @native-contract generativeqc_calculation_get_scf_diagnostic
 * @behavior Read separate density-update and physical SCF residuals.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies a completed supported record, including normal NOT_CONVERGED solves.
 * @errors NOT_IMPLEMENTED means unavailable/unsupported state; invalid owner/index or ABI
 * mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units density_rms is the density-update measure; physical_residual_rms is the RMS of FDS-SDF
 * in atomic units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_scf_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_scf_diagnostic* out);

/** Read the converged mean-field spin-squared expectation value <S^2>.
 * Returns 0.0 for converged closed-shell restricted RHF/RKS, and
 * S_z(S_z+1) + N_beta - Tr(D_a S D_b S) for converged unrestricted UHF/UKS.
 * Returns NOT_IMPLEMENTED before execution, after an unconverged or failed
 * execution, or for methods where mean-field <S^2> is not defined. A NULL
 * spin_squared probes availability; validation failures leave output untouched.
 */
/** @native-contract generativeqc_calculation_get_spin_squared_v1
 * @behavior Read the converged mean-field spin-squared expectation value <S^2>.
 * @inputs Live calculation handle and optional output double pointer. NULL spin_squared
 * probes availability.
 * @outputs Writes exact 0.0 for converged restricted RHF/RKS or the unrestricted
 * determinant <S^2> for converged UHF/UKS. Leaves output untouched on error.
 * @errors INVALID_ARGUMENT for a NULL calculation handle; NOT_IMPLEMENTED before execution,
 * for unconverged or failed solves, or for methods without a mean-field <S^2> record.
 * @lifetime Output buffer is borrowed only for this call; keep the calculation and its
 * context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Dimensionless spin-squared expectation value in atomic units (hbar = 1).
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_spin_squared_v1(
    const generativeqc_calculation* calculation, double* spin_squared);

/** Read decomposed energy terms from a converged periodic GFN2-xTB calculation.
 * Returns NOT_IMPLEMENTED before execution, after an unconverged or failed
 * solve, or for non-periodic / non-GFN2 methods. NULL diagnostic probes
 * availability; validation failures leave caller output untouched. */
/** @native-contract generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1
 * @behavior Copy decomposed periodic Gamma-point GFN2-xTB energy terms and Ewald parameters.
 * @inputs Live calculation handle and optional initialized versioned diagnostic descriptor. NULL
 * diagnostic probes availability.
 * @outputs Copies core, ES2, ES3, AES2, spin, D4 two-body, D4 ATM, repulsion, entropy, internal,
 * and total energies plus Ewald splitting parameters. Leaves caller output untouched on error.
 * @errors INVALID_ARGUMENT for a NULL calculation handle; ABI_MISMATCH for descriptor size/version
 * mismatch; NOT_IMPLEMENTED when no converged periodic GFN2-xTB diagnostic is retained.
 * @lifetime Output buffer is borrowed only for this call; keep the calculation and its context
 * alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context.
 * @units All energy components are Hartree; Ewald alpha parameters are inverse Bohr.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1(
    const generativeqc_calculation* calculation,
    generativeqc_gfn2_periodic_energy_diagnostic_v1* diagnostic);

/** Read converged metallic smearing thermodynamics from a periodic calculation.
 * Returns NOT_IMPLEMENTED before execution, for fixed-occupation or non-periodic
 * runs, or when the calculation did not produce smeared occupation diagnostics. */
/** @native-contract generativeqc_calculation_get_periodic_occupation_diagnostic_v1
 * @behavior Copy converged chemical potential, electronic entropy, internal energy, and Mermin
 * free energy from a smeared periodic calculation.
 * @inputs Live calculation handle and optional initialized versioned diagnostic descriptor. NULL
 * diagnostic probes availability.
 * @outputs Copies scheme, smearing width, Fermi level, electronic entropy energy, internal
 * energy, and Mermin free energy. Leaves caller output untouched on error.
 * @errors INVALID_ARGUMENT for a NULL calculation handle; ABI_MISMATCH for descriptor size or
 * version mismatch; NOT_IMPLEMENTED when no smeared periodic occupation diagnostic is retained.
 * @lifetime Output buffer is borrowed only for this call; keep the calculation and its context
 * alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context.
 * @units smearing_width_eh, fermi_level_eh, entropy_energy_eh, internal_energy_eh, and
 * free_energy_eh are all in Hartree.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_periodic_occupation_diagnostic_v1(
    const generativeqc_calculation* calculation,
    generativeqc_periodic_occupation_diagnostic_v1* diagnostic);

/** Evaluate non-SCF periodic Kohn-Sham band eigenvalues and optional Mulliken atom
 * projections at arbitrary fractional k-points from a converged periodic calculation.
 * Does not re-run SCF or mutate the retained converged SCF state. */
/** @native-contract generativeqc_calculation_eval_periodic_bands_v1
 * @behavior Evaluate non-SCF periodic Kohn-Sham band eigenvalues and optional Mulliken atom
 * projections from a converged periodic calculation without mutating the converged SCF state.
 * @inputs Live converged periodic calculation handle, initialized output descriptor with
 * reserved == 0, and (when band_capacity > 0) kpoint_count > 0 finite fractional k-points
 * [3 * kpoint_count] plus pre-allocated eigenvalues [kpoint_count * band_capacity] and optional
 * atom_projections [kpoint_count * band_capacity * atom_count]. When band_capacity == 0, queries
 * the upper-bound band_count and atom_count without evaluating bands.
 * @outputs Writes band_count and atom_count; when band_capacity > 0, populates row-major
 * eigenvalues [kpoint_count * band_count] and (when atom_projections != NULL) Mulliken atom
 * projections [kpoint_count * band_count * atom_count] summing to 1.0 per band.
 * @errors INVALID_ARGUMENT for null/invalid pointers, non-finite k-points, nonzero reserved, or
 * insufficient band_capacity; ABI_MISMATCH for descriptor size/version mismatch; NOT_IMPLEMENTED
 * when the calculation has no converged periodic band-capable SCF state.
 * @lifetime Caller buffers are borrowed only for this call; keep the calculation and its context
 * alive throughout the call.
 * @execution Synchronous on the prepared calculation's backend (CPU or CUDA); serialize calls
 * involving the same owner/context. Never mutates the retained SCF state.
 * @units Fractional k-points are dimensionless reciprocal-lattice coordinates; eigenvalues are in
 * Hartree; Mulliken atom projections are dimensionless weights summing to 1.0 per band.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_eval_periodic_bands_v1(
    const generativeqc_calculation* calculation, const double* kpoints_fractional,
    uint32_t kpoint_count, generativeqc_periodic_band_output_v1* output);

/** Query completed KS state and optionally copy its entire iteration history.
 * NULL history/zero capacity queries summary or availability only. To copy
 * history, allocate at least out->history_count initialized descriptors and
 * query again. Every supplied descriptor must have its current size/ABI.
 * Validation failures leave all outputs untouched. NOT_IMPLEMENTED means no
 * completed KS record: unsupported method, not executed, or failed evaluation.
 * Caller serializes all execution/query calls on the prepared owner. */
/** @native-contract generativeqc_calculation_get_ks_diagnostic
 * @behavior Copy a completed KS summary and optional full physical iteration history.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. out may be
 * NULL. history=NULL/history_capacity=0 omits history; otherwise allocate at least
 * history_count rows and initialize each versioned row.
 * @outputs Summary reports history_count; query once, allocate, then copy without an
 * intervening execution. Histories retain normal nonconverged iterations.
 * @errors Validation/availability failure leaves all outputs untouched. NOT_IMPLEMENTED means
 * no completed KS record; insufficient history capacity is INVALID_ARGUMENT.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units All energy terms are Hartree; spin electron counts and residual measures follow the KS
 * descriptor comments, including unavailable-stage energy_change markers.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_ks_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_ks_diagnostic* out,
    generativeqc_ks_iteration* history, uint32_t history_capacity);

/** @native-contract generativeqc_calculation_get_ks_coulomb_exchange_work_v1
 * @behavior Copy observed target-KS value-provider Coulomb/exchange applications.
 * @inputs Initialize out with sizeof(its complete type) and GENERATIVEQC_ABI_VERSION.
 * NULL out probes completed KS-record availability.
 * @outputs Copies the narrow census, including discarded target attempts. Inspect complete
 * before using counts; uninstrumented paths return complete=0 and zero unavailable fields.
 * @errors Invalid owner is INVALID_ARGUMENT; invalid descriptor is ABI_MISMATCH.
 * NOT_IMPLEMENTED means no completed KS record. Failure leaves output untouched.
 * @lifetime The caller owns the copied record. Keep owner/context alive during this call.
 * @execution Synchronous; serialize execution, queries and destruction on this owner/context.
 * @units Logical applications, not recurrences, FLOPs, bytes or time.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_ks_coulomb_exchange_work_v1(
    const generativeqc_calculation* calculation, generativeqc_ks_coulomb_exchange_work_v1* out);

/** Query cumulative prepared-owner CUDA KS transport. Available immediately
 * after CUDA KS preparation so callers can separate setup from phase deltas. */
/** @native-contract generativeqc_calculation_get_ks_transport_diagnostic
 * @behavior Read cumulative transport for a prepared CUDA KS owner.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies measured byte/synchronization/iteration counters, including setup; available
 * immediately after supported preparation.
 * @errors NOT_IMPLEMENTED means the owner has no transport record. Invalid owner/index, ABI and
 * mapped backend errors do not produce a usable record.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Transfer fields are bytes; remaining fields count synchronizations, iterations or
 * proposals.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_ks_transport_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_ks_transport_diagnostic* out);

/**
 * Read the precision policy that resolved for a prepared run. Both the
 * availability query (a NULL \p out) and the copy-out are gated on whether a
 * completed execution has populated the record:
 *
 * - Before any execution, and after an execution that threw, the query returns
 *   \p GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE (and leaves \p out untouched).
 * - After a normal execution return (converged or not) the resolved record is
 *   copied into \p out and SUCCESS is returned.
 *
 * The out-parameter must carry the current complete descriptor size and
 * abi_version. A NULL \p out is a cheap availability probe that never writes.
 */
/** @native-contract generativeqc_calculation_get_precision_provenance
 * @behavior Read the completed execution precision policy and provenance.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies the resolved record only after a completed normal return, including
 * NOT_CONVERGED.
 * @errors PRECISION_UNAVAILABLE means no populated record. Null owner/out-of-range index or
 * incompatible output returns invalid-argument/ABI status without writing.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Bit widths and work counters are dimensionless counts; named thresholds follow the
 * method precision policy.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_precision_provenance(
    const generativeqc_calculation* calculation, generativeqc_precision_provenance* out);
/** Read #990 incremental Direct-J/K work from the same completed calculation. */
/** @native-contract generativeqc_calculation_get_incremental_direct_jk_diagnostic
 * @behavior Read incremental Direct-J/K work from the completed solve.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies the aggregate policy/census counters; query availability is gated by
 * completed precision provenance.
 * @errors PRECISION_UNAVAILABLE means no completed record; invalid owner/index or ABI mismatch
 * leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Work fields count builds, updates, shell quartets or tiles; max_abs_delta_density is
 * an AO-density difference.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_incremental_direct_jk_diagnostic(
    const generativeqc_calculation* calculation,
    generativeqc_incremental_direct_jk_diagnostic* out);
/** Query ordered precision work without changing the aggregate descriptor.
 * Unsupported detail versions return NOT_IMPLEMENTED. Too-small row buffers
 * return INVALID_ARGUMENT without modifying any output descriptor. */
/** @native-contract generativeqc_calculation_get_precision_work
 * @behavior Copy ordered execution-owned precision work and operator records.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options.
 * detail_version must be GENERATIVEQC_PRECISION_WORK_DETAIL_VERSION; each NULL row array
 * requires zero capacity. Nonnull events/operators must hold at least the reported counts with
 * every row initialized.
 * @outputs Optional out reports required event_count/operator_count. Query counts, allocate and
 * copy without an intervening execution. Events retain sequence order; completeness flags
 * distinguish partial instrumentation.
 * @errors PRECISION_UNAVAILABLE means no record; unsupported detail versions return
 * NOT_IMPLEMENTED. Any validation/short-buffer failure leaves every output untouched.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Events/operators count observed logical work, not elapsed time; recurrence counts
 * represent evaluated AO-ERI values.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_precision_work(
    const generativeqc_calculation* calculation, uint32_t detail_version,
    generativeqc_precision_work_detail* out, generativeqc_precision_work_event* events,
    uint32_t event_capacity, generativeqc_precision_operator_record* operators,
    uint32_t operator_capacity);
/** Most recent successful correlated execution; failure/absence is explicit. */
/** @native-contract generativeqc_calculation_get_correlation_diagnostic
 * @behavior Copy the latest available correlated-method state.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. diagnostic
 * is required; NULL is not an availability probe.
 * @outputs Copies reference/correlation energies, residuals, resource evidence, and
 * method-specific fields. A normal nonconverged batch item may retain finite state.
 * @errors NOT_IMPLEMENTED means no supported retained record; invalid owner/index, NULL or ABI
 * mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Energies/denominators are Hartree; *_bytes are bytes, *_ms milliseconds,
 * iteration/work fields counts; residuals are method-defined.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_correlation_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_correlation_diagnostic* diagnostic);
/** Most recent native coupled-cluster phase/work record; NULL out probes availability. */
/** @native-contract generativeqc_calculation_get_cc_performance_diagnostic
 * @behavior Read the latest native coupled-cluster phase and work evidence.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies nested phase timing and operator counts; nested timings must not be added as
 * disjoint phases.
 * @errors NOT_IMPLEMENTED means no supported record; invalid owner/index, ABI or mapped
 * failures do not yield a valid record.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units *_seconds are seconds; other work fields are logical counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_cc_performance_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_cc_performance_diagnostic* out);
/** Most recent converged coupled-cluster singles-amplitude T1 diagnostic; NULL out probes
 * availability. */
/** @native-contract generativeqc_calculation_get_cc_t1_diagnostic_v1
 * @behavior Read the latest converged coupled-cluster singles-amplitude T1 diagnostic.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies the raw singles Frobenius norm, active correlated electron count, derived T1
 * diagnostic, and unrestricted spin-block norms when unrestricted is nonzero. Restricted solves
 * use spatial orbitals (T1 = t1_norm / sqrt(correlated_electrons)); unrestricted solves use spin
 * orbitals (t1_norm = hypot(t1_alpha_norm, t1_beta_norm), T1 = t1_norm / sqrt(2 *
 * correlated_electrons)).
 * @errors NOT_IMPLEMENTED means no converged CC singles diagnostic is available (including MP2,
 * non-converged CC solves, or zero correlated electrons); invalid owner, ABI mismatch, or mapped
 * failures leave output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Norms and T1 diagnostic are dimensionless; correlated_electrons is an integer electron
 * count.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_cc_t1_diagnostic_v1(
    const generativeqc_calculation* calculation, generativeqc_cc_t1_diagnostic_v1* out);

/** Read QM/MM point-charge forces and Mulliken charges from the latest completed run. */
/** @native-contract generativeqc_calculation_get_qmmm_result_v1
 * @behavior Copy converged Mulliken atomic charges and (when forces were computed)
 * external MM point-charge forces from the latest completed HF or DFT calculation.
 * @inputs calculation and result are required; initialize result->struct_size to
 * sizeof(generativeqc_qmmm_result_descriptor_v1) and result->abi_version to
 * GENERATIVEQC_ABI_VERSION. Output buffer pointers may be NULL with zero capacity
 * to query available counts without copying.
 * @outputs Populates point_force_count and mulliken_charge_count and copies into
 * any non-NULL caller buffers whose capacity is sufficient.
 * @errors INVALID_ARGUMENT for NULL handles, undersized non-NULL buffers, or
 * invalid pointer/capacity pairs; ABI_MISMATCH for incompatible descriptors;
 * NOT_IMPLEMENTED when no QM/MM/Mulliken record is available from the latest run.
 * @lifetime Copies into caller-owned buffers; no native storage is borrowed.
 * @execution Synchronous; serialize with all calls on calculation and its context.
 * @units point_forces_hartree_bohr are -dE/dR_mm in Hartree/Bohr; mulliken_charges
 * are elementary charges e.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_qmmm_result_v1(
    const generativeqc_calculation* calculation, generativeqc_qmmm_result_descriptor_v1* result);

/**
 * Read one batch item's precision record by its original input index.
 * The descriptor and NULL availability probe follow the single-calculation
 * query. C-handle slots are cleared before replay validation and populated for
 * native SUCCESS/NOT_CONVERGED items, even if a later force-buffer check fails.
 * A reference NOT_CONVERGED exception can populate default records without a
 * completed native Result. An absent slot returns PRECISION_UNAVAILABLE without
 * writing; an out-of-range index returns INVALID_ARGUMENT.
 */
/** @native-contract generativeqc_batch_get_precision_provenance
 * @behavior Read the input-indexed cached batch precision record.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies the cached precision policy when the slot is populated for native
 * SUCCESS/NOT_CONVERGED. A completed native solve can retain this record even if later
 * force-buffer validation changes the item status to INVALID_ARGUMENT. For MP2/UMP2, reference
 * NOT_CONVERGED can be thrown before a native Result is returned; the batch can then cache
 * default values. Query SUCCESS establishes record availability/copy, not a completed observed
 * execution.
 * @errors PRECISION_UNAVAILABLE means the cached slot is absent. Null owner, out-of-range index
 * or incompatible output returns invalid-argument/ABI status without writing.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Bit widths and work counters are dimensionless counts; named thresholds follow the
 * method precision policy.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_precision_provenance(
    const generativeqc_batch* batch, uint32_t index, generativeqc_precision_provenance* out);
/** Input-indexed #990 incremental Direct-J/K work record. */
/** @native-contract generativeqc_batch_get_incremental_direct_jk_diagnostic
 * @behavior Read the input-indexed cached incremental Direct-J/K record.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies cached aggregate policy/census counters; availability follows slot
 * population, not an independent work-completion check. A completed native solve can retain
 * this record even if later force-buffer validation changes the item status to
 * INVALID_ARGUMENT. For MP2/UMP2, reference NOT_CONVERGED can be thrown before a native Result
 * is returned; the batch can then cache default values. Query SUCCESS establishes record
 * availability/copy, not a completed observed execution.
 * @errors PRECISION_UNAVAILABLE means the cached slot is absent; invalid owner/index or ABI
 * mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Work fields count builds, updates, shell quartets or tiles; max_abs_delta_density is
 * an AO-density difference.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_incremental_direct_jk_diagnostic(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_incremental_direct_jk_diagnostic* out);
/** Original-index batch equivalent of generativeqc_calculation_get_precision_work. */
/** @native-contract generativeqc_batch_get_precision_work
 * @behavior Copy input-indexed cached precision work and operator records.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options.
 * detail_version must be GENERATIVEQC_PRECISION_WORK_DETAIL_VERSION; each NULL row array
 * requires zero capacity. Nonnull events/operators must hold at least the reported counts with
 * every row initialized. index is the zero-based original input index, not a bucket index.
 * @outputs Optional out reports event_count/operator_count. Query counts, allocate and copy
 * without an intervening execution. Work is cached only when the final item status is SUCCESS
 * or NOT_CONVERGED. For MP2/UMP2, reference NOT_CONVERGED can be thrown before a native Result
 * is returned; the batch can then cache default values. Query SUCCESS establishes record
 * availability/copy, not a completed observed execution. In that case the record can be
 * empty/default; inspect complete/operator_inventory_complete before treating it as a complete
 * work census.
 * @errors PRECISION_UNAVAILABLE means no record; unsupported detail versions return
 * NOT_IMPLEMENTED. Any validation/short-buffer failure leaves every output untouched.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Populated events/operators count observed logical work, not elapsed time; recurrence
 * counts represent evaluated AO-ERI values. An empty/default record does not prove that zero
 * work executed.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_precision_work(
    const generativeqc_batch* batch, uint32_t index, uint32_t detail_version,
    generativeqc_precision_work_detail* out, generativeqc_precision_work_event* events,
    uint32_t event_capacity, generativeqc_precision_operator_record* operators,
    uint32_t operator_capacity);

/**
 * Prepare a persistent ragged fleet plan. Systems may have different atom,
 * shell, primitive, and AO counts; no global padding is introduced.
 */
/** @native-contract generativeqc_batch_prepare
 * @behavior Prepare a persistent input-ordered ragged fleet and its workspaces.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. systems
 * contains system_count nonnull system handles; count is positive. descriptor selects the
 * common method; flags control warm state and optional profiling. Ragged atom/basis sizes
 * remain independent.
 * @outputs Writes one owning batch; after required-null/count validation the output slot is
 * cleared before admission.
 * @lifetime Copies every system and method configuration, including geometry; source systems
 * and their pointer array may be destroyed after success. The context must outlive the batch.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. Required-null/empty-fleet
 * failures may leave the output slot unchanged; no successful plan is returned on failure.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Prepared xyz are Bohr, energies Hartree, force buffers Hartree/Bohr; resource options
 * are byte counts.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_prepare(generativeqc_context* context, const generativeqc_system* const* systems,
                           uint32_t system_count, const generativeqc_method_descriptor* descriptor,
                           generativeqc_batch_flags flags, generativeqc_batch** batch);

/** @native-contract generativeqc_batch_prepare_with_device_resources
 * @behavior Prepare the same scientific batch with native-owned device admission and lifetime.
 * The native owner binds around preparation and every execution without a Python observation.
 * @inputs All ordinary batch_prepare inputs plus a live selected device-resources handle.
 * The context must execute CUDA on that same visible device. The caller owns any matching
 * global-plan admission; an explicit cap is not full-plan or model-identity validation.
 * @outputs Use batch_prepare's output/validation contract. No unbudgeted retry follows refusal.
 * @lifetime The batch retains its own resource owner. The metadata handle may close after
 * successful preparation; retained buffers/providers remain charged until their actual release.
 * Keep the context alive until the batch is destroyed, as for the ordinary batch API.
 * @errors Ordinary preparation errors are preserved. NULL resources, device mismatch and
 * foreign/concurrent resource binding return INVALID_ARGUMENT; allocation shortage returns
 * OUT_OF_MEMORY. CPU contexts return NOT_IMPLEMENTED, not unbudgeted CPU execution.
 * @execution Synchronous; serialize the batch/context. Same-owner nesting preserves counters;
 * foreign native owners never silently share one active scope. Normal device visibility applies.
 * @units Numeric limits are bytes, excluding separately declared runtime/library allowances.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_prepare_with_device_resources(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, generativeqc_batch_flags flags,
    const generativeqc_device_resources* resources, generativeqc_batch** batch);

/** @native-contract generativeqc_batch_get_device_resources
 * @behavior Return another metadata handle for the actual prepared resource owner.
 * @inputs A live batch and disjoint NULL output handle; serialize with batch destruction.
 * @outputs Publish one owning handle on success; every failure leaves the slot unchanged.
 * @lifetime Destroy the returned handle independently; it may outlive the batch to observe
 * final buffer/provider releases. It does not keep the scientific batch or context alive.
 * @errors NULL/nonempty outputs return INVALID_ARGUMENT; unbudgeted batches return
 * NOT_IMPLEMENTED. Metadata allocation failure returns OUT_OF_MEMORY.
 * @execution Synchronous metadata operation under the batch context lock; no CUDA/Python work.
 * @units Same numeric capacity/reservation scope as device_resources_read, never RSS coverage.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_device_resources(
    const generativeqc_batch* batch, generativeqc_device_resources** resources);

/** Release a prepared ragged batch and its persistent workspaces/warm state. */
/** @native-contract generativeqc_batch_destroy
 * @behavior Release the batch exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Keep the associated context alive during destruction. Releases persistent resources
 * and invalidates the handle and all borrowed owner state.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_batch_destroy(generativeqc_batch* batch);

/** Return the number of original input systems in this prepared batch. */
/** @native-contract generativeqc_batch_get_system_count
 * @behavior Return the prepared fleet size.
 * @inputs A live batch or NULL.
 * @outputs Returns original input-system count, or zero for NULL.
 * @lifetime The returned scalar is independent of the batch lifetime.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API uint32_t generativeqc_batch_get_system_count(const generativeqc_batch* batch);

/** @native-contract generativeqc_batch_get_item_failure_detail_v1
 * @behavior Read a failed item's native detail from the latest completed batch replay.
 * @inputs A live batch, zero-based original input index, caller-owned byte buffer and capacity,
 * and a nonnull required_size. Use NULL and zero capacity to query the size without copying.
 * @outputs Writes the required byte count including the NUL terminator when detail is available.
 * SUCCESS copies the full string when a buffer is supplied.
 * @errors NOT_IMPLEMENTED means no detail is available and sets required_size to zero.
 * INVALID_ARGUMENT means invalid pointers, index, or capacity. A short buffer stays unchanged
 * and required_size reports the needed capacity.
 * @lifetime Every replay invalidates the previous detail, including a replay rejected during
 * validation. Copied text belongs to the caller and survives replay and destruction.
 * @execution Synchronous; serialize queries, both calls of a size-query/copy pair, and all
 * other operations involving the same batch or context.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_item_failure_detail_v1(
    const generativeqc_batch* batch, uint32_t index, char* detail, size_t detail_capacity,
    size_t* required_size);

/**
 * Copy the most recent final-density shell-class profile.
 *
 * The batch must have been prepared with
 * `GENERATIVEQC_BATCH_ENABLE_SHELL_CLASS_PROFILING`, executed through the CUDA direct
 * J/K path, and `entry_count` must be at least
 * `GENERATIVEQC_DIRECT_SHELL_CLASS_COUNT`. Entries use the canonical triangular class
 * encoding documented by GENERATIVEQC's direct shell scheduler.
 */
/** @native-contract generativeqc_batch_get_last_shell_class_profile
 * @behavior Copy the final-density CUDA direct shell-class profile.
 * @inputs A live profiled batch, nonnull entries and entry_count at least
 * GENERATIVEQC_DIRECT_SHELL_CLASS_COUNT; this unversioned array does not need descriptor
 * initialization.
 * @outputs Copies canonical triangular shell-class entries only when profiling produced a
 * record.
 * @errors INVALID_ARGUMENT for invalid pointers/capacity; NOT_IMPLEMENTED without
 * enabled/available profiling. Failure supplies no usable profile.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Method-owned HF
 * profile records can remain from the preceding execution after an early rejected replay; query
 * success is not proof that the latest attempted replay ran.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Entries contain work/count measures as named, not molecular observables.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_shell_class_profile(
    const generativeqc_batch* batch, generativeqc_shell_class_profile_entry* entries,
    uint32_t entry_count);

/** Copy PPPS queue statistics from the most recent profiled CUDA execution. */
/** @native-contract generativeqc_batch_get_last_ppps_queue_profile
 * @behavior Copy the latest profiled CUDA PPPS queue statistics.
 * @inputs A live profiled batch and nonnull profile. This is an unversioned output structure
 * with no struct_size or abi_version fields.
 * @outputs Copies one queue statistics record; no implicit execution is performed.
 * @errors Invalid arguments or unavailable profiling return native failure status; output is
 * copied only on success.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Method-owned HF
 * profile records can remain from the preceding execution after an early rejected replay; query
 * success is not proof that the latest attempted replay ran.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Queue quantities count descriptors, tasks and primitive work; efficiencies and
 * imbalance ratios are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_ppps_queue_profile(
    const generativeqc_batch* batch, generativeqc_ppps_queue_profile* profile);

/**
 * Copy setup-time eigensolver evidence for every bucket in the last execution.
 *
 * Pass `entries = NULL` and `entry_count = 0` to query the required count in
 * `written_count`. A later warm replay returns the cached setup decision and
 * never performs another capability probe.
 */
/** @native-contract generativeqc_batch_get_last_eigensolver_diagnostics
 * @behavior Copy setup-time per-bucket eigensolver evidence.
 * @inputs A live batch and nonnull written_count. entries=NULL/entry_count=0 queries required
 * count; otherwise provide capacity for all records. These output rows are filled by the
 * library.
 * @outputs Returns native bucket record order. Warm replays reuse recorded setup decisions
 * without probing again. Query count then copy under the same serialization interval.
 * @errors Invalid pointer/capacity returns INVALID_ARGUMENT. Missing records write
 * written_count=0 and return NOT_IMPLEMENTED. Otherwise required count is written before a
 * short-buffer failure; no record array is copied on that failure.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Method-owned HF
 * profile records can remain from the preceding execution after an early rejected replay; query
 * success is not proof that the latest attempted replay ran.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Workspace/available-capacity fields are bytes; dimensions/system counts are integers
 * and capability/probe fields are metadata. Eigenvalue/residual/orthogonality errors
 * characterize the setup probe.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_eigensolver_diagnostics(
    const generativeqc_batch* batch, generativeqc_eigensolver_diagnostic* entries,
    uint32_t entry_count, uint32_t* written_count);

/**
 * Copy CUDA density-fitting metric conditioning and allocation diagnostics
 * from the most recent batch execution. Pass `entries = NULL` and
 * `entry_count = 0` to query the required count in `written_count`.
 */
/** @native-contract generativeqc_batch_get_last_density_fitting_metric_diagnostics
 * @behavior Copy CUDA DF metric conditioning and allocation evidence.
 * @inputs A live batch and nonnull written_count. entries=NULL/entry_count=0 queries required
 * count; otherwise provide capacity for all records. These output rows are filled by the
 * library.
 * @outputs Returns native diagnostic record order; inspect bucket_id/system_index. Resource
 * peaks exclude generated-force staging. Query count then copy under the same serialization
 * interval.
 * @errors Invalid pointer/capacity returns INVALID_ARGUMENT. Missing records write
 * written_count=0 and return NOT_IMPLEMENTED. Otherwise required count is written before a
 * short-buffer failure; no record array is copied on that failure.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Method-owned HF
 * profile records can remain from the preceding execution after an early rejected replay; query
 * success is not proof that the latest attempted replay ran.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Resource fields are bytes; rank, tile, bucket and work fields are counts/indices;
 * conditioning values are dimensionless where named.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_density_fitting_metric_diagnostics(
    const generativeqc_batch* batch, generativeqc_density_fitting_metric_diagnostic* entries,
    uint32_t entry_count, uint32_t* written_count);

/**
 * Copy per-iteration inactive-eigensolver evidence from the last execution.
 *
 * The batch must opt into
 * `GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING`. Pass `entries = NULL`
 * and `entry_count = 0` to query the required count. Records are bucket-major
 * and iteration-ordered within each bucket.
 */
/** @native-contract generativeqc_batch_get_last_inactive_eigensolver_profile
 * @behavior Copy per-iteration inactive-eigensolver evidence.
 * @inputs A live batch and nonnull written_count. entries=NULL/entry_count=0 queries required
 * count; otherwise provide capacity for all records. These output rows are filled by the
 * library.
 * @outputs Returns bucket-major, iteration-ordered records. Requires
 * GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING. Query count then copy under the
 * same serialization interval.
 * @errors Invalid pointer/capacity returns INVALID_ARGUMENT. Missing records write
 * written_count=0 and return NOT_IMPLEMENTED. Otherwise required count is written before a
 * short-buffer failure; no record array is copied on that failure.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call. Method-owned HF
 * profile records can remain from the preceding execution after an early rejected replay; query
 * success is not proof that the latest attempted replay ran.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units solver_elapsed_nanoseconds is nanoseconds; dimensions, physical/active/solver system
 * counts and iteration/bucket fields are integers.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_inactive_eigensolver_profile(
    const generativeqc_batch* batch, generativeqc_inactive_eigensolver_profile_entry* entries,
    uint32_t entry_count, uint32_t* written_count);

/** Portable scientific buffers for an HF seed. This is a live ABI descriptor,
 * never an on-disk representation. Density is row-major RHF total or UHF alpha
 * then beta. Coordinates are the source geometry, in Bohr and input atom order.
 * Source diagnostics do not establish target convergence.
 */
typedef struct generativeqc_hf_warm_state {
  uint32_t struct_size;
  uint32_t abi_version;
  double* density;
  uint64_t density_count;
  double* coordinates;
  uint64_t coordinate_count;
  double energy;
  double energy_change;
  double density_rms;
  int32_t iterations;
  int32_t present;
} generativeqc_hf_warm_state;

/** Query with both buffers null to obtain counts, then copy into owned buffers.
 * A missing retained seed returns present=0 and zero counts. */
/** @native-contract generativeqc_batch_get_hf_warm_state
 * @behavior Export one retained HF scientific seed without transferring ownership.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. state is
 * required; index is the original input index. Both density and coordinates NULL queries
 * counts. To copy, provide both buffers with at least the reported counts.
 * @outputs A missing seed writes present=0 and zero counts. A present seed contains row-major
 * RHF total density or UHF alpha then beta density, source coordinates and diagnostics.
 * @errors Invalid owner/index, ABI, or mismatched/missing copy buffers return failure. Shape
 * rejection of a present seed leaves the output descriptor unchanged; missing-seed success
 * writes presence/counts as described.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Coordinates are Bohr and energy/energy_change Hartree; density is in the public AO
 * basis.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_hf_warm_state(
    const generativeqc_batch* batch, uint32_t index, generativeqc_hf_warm_state* state);

/** Atomically import input-ordered seeds; present=0 preserves a neighbor.
 * The caller MUST verify source/target method, ordered nuclei, basis/AO, core,
 * spin, and provider identities before calling this low-level buffer API.
 * Native validation checks shape, finiteness, Hermiticity and source-metric
 * electron/spin occupations before mutation. Target execution normalizes the
 * warm guess in its current metric and recomputes SCF convergence normally.
 * Requires warm starts enabled; no runtime objects or convergence flags load.
 */
/** @native-contract generativeqc_batch_restore_hf_warm_states
 * @behavior Atomically import input-ordered scientific warm seeds.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. states has
 * exactly the batch size; present=0 preserves that item. Verify source/target method, ordered
 * nuclei, basis/AO, core, spin and provider identities before entry. Present density/coordinate
 * buffers match their reported shapes and contain finite source data.
 * @outputs Copies validated seeds only after all present entries pass; imports no executable
 * objects or target convergence claims.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @errors Requires enabled warm starts. Native validation rejects shape, finiteness,
 * Hermiticity and source-metric occupation failures without partial seed replacement.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Coordinates are Bohr; density is RHF total or UHF alpha-then-beta row-major; source
 * energy fields are Hartree.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_restore_hf_warm_states(
    generativeqc_batch* batch, const generativeqc_hf_warm_state* states, uint32_t count);

/** Discard all retained per-system converged-density warm starts. */
/** @native-contract generativeqc_batch_clear_warm_starts
 * @behavior Discard all retained converged-density warm seeds.
 * @inputs A live batch.
 * @outputs Subsequent executions start without these retained seeds; immutable prepared systems
 * remain available.
 * @lifetime Invalidates retained seed state, not caller-owned exported copies.
 * @errors NULL batch returns INVALID_ARGUMENT; successful clearing returns SUCCESS.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_clear_warm_starts(generativeqc_batch* batch);

/** Input-ordered SCF diagnostics for the latest completed item evaluation.
 * Returns NOT_IMPLEMENTED before execution, without a completed native item, or
 * when the method does not report a physical residual. A later force-buffer
 * rejection can retain the completed native record. A null out queries
 * availability. Every replay clears these C-handle SCF records before validation.
 * This additive query preserves the legacy batch result array's exact stride.
 */
/** @native-contract generativeqc_batch_get_scf_diagnostic
 * @behavior Read separate density-update and physical SCF residuals.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies a completed supported record, including normal NOT_CONVERGED solves.
 * @errors NOT_IMPLEMENTED means unavailable/unsupported state; invalid owner/index or ABI
 * mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units density_rms is the density-update measure; physical_residual_rms is the RMS of FDS-SDF
 * in atomic units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_scf_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_scf_diagnostic* out);

/** Input-ordered mean-field spin-squared expectation value <S^2> for one converged item.
 * Returns 0.0 for converged restricted RHF/RKS, and S_z(S_z+1) + N_beta - Tr(D_a S D_b S)
 * for converged unrestricted UHF/UKS. Returns NOT_IMPLEMENTED before execution, for
 * unconverged or failed items, or for methods without a mean-field <S^2> record. Every
 * batch replay clears cached values before validation. A NULL spin_squared probes availability.
 */
/** @native-contract generativeqc_batch_get_spin_squared_v1
 * @behavior Read the converged mean-field spin-squared expectation value <S^2> for one item.
 * @inputs Live batch handle, zero-based original input index, and optional output double
 * pointer. NULL spin_squared probes availability.
 * @outputs Writes exact 0.0 for converged restricted RHF/RKS or the unrestricted
 * determinant <S^2> for converged UHF/UKS. Leaves output untouched on error.
 * @errors INVALID_ARGUMENT for a NULL batch handle or out-of-range index; NOT_IMPLEMENTED
 * before execution, for unconverged or failed items, or for unsupported methods.
 * @lifetime Output buffer is borrowed only for this call; keep the batch and its context
 * alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Dimensionless spin-squared expectation value in atomic units (hbar = 1).
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_spin_squared_v1(
    const generativeqc_batch* batch, uint32_t index, double* spin_squared);

/** Input-ordered counterpart of generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1. */
/** @native-contract generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1
 * @behavior Copy one batch item's converged periodic Gamma-point GFN2-xTB energy decomposition.
 * @inputs Live batch handle, zero-based original input index, and optional initialized versioned
 * diagnostic descriptor. NULL diagnostic probes availability.
 * @outputs Copies decomposed periodic GFN2-xTB energies and Ewald splitting parameters for the
 * selected converged item; leaves output untouched on error.
 * @errors INVALID_ARGUMENT for NULL batch or out-of-range index; ABI_MISMATCH for descriptor
 * size/version mismatch; NOT_IMPLEMENTED when no converged periodic GFN2-xTB diagnostic exists.
 * @lifetime Output buffer is borrowed only for this call; keep the batch and its context alive.
 * @execution Synchronous; serialize calls involving the same owner/context.
 * @units All energy components are Hartree; Ewald alpha parameters are inverse Bohr.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_gfn2_periodic_energy_diagnostic_v1* diagnostic);

/** Input-ordered correlated-method diagnostic. The current complete descriptor
 * contract matches generativeqc_calculation_get_correlation_diagnostic. Record
 * presence follows the native solve, not final output-buffer validation: a solve
 * that retains no diagnostic has none, while a completed solve followed by force
 * buffer rejection can still expose its record. A normal NOT_CONVERGED solve may
 * retain finite correlation state and physical residual diagnostics. */
/** @native-contract generativeqc_batch_get_correlation_diagnostic
 * @behavior Copy the latest available correlated-method state.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. diagnostic
 * is required; NULL is not an availability probe. index is the zero-based original input index,
 * not a bucket index.
 * @outputs Copies available native reference/correlation energies, residuals, resource evidence
 * and method-specific fields. A normal nonconverged solve may retain finite state. A completed
 * native solve can retain this record even if later force-buffer validation changes the item
 * status to INVALID_ARGUMENT.
 * @errors NOT_IMPLEMENTED means no supported retained record; invalid owner/index, NULL or ABI
 * mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Energies/denominators are Hartree; *_bytes are bytes, *_ms milliseconds,
 * iteration/work fields counts; residuals are method-defined.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_get_correlation_diagnostic(const generativeqc_batch* batch, uint32_t index,
                                              generativeqc_correlation_diagnostic* diagnostic);
/** Input-ordered counterpart of generativeqc_calculation_get_cc_performance_diagnostic. */
/** @native-contract generativeqc_batch_get_cc_performance_diagnostic
 * @behavior Read the latest native coupled-cluster phase and work evidence.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies nested phase timing and operator counts; nested timings must not be added as
 * disjoint phases.
 * @errors NOT_IMPLEMENTED means no supported record; invalid owner/index, ABI or mapped
 * failures do not yield a valid record.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units *_seconds are seconds; other work fields are logical counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_cc_performance_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_cc_performance_diagnostic* out);
/** Input-ordered counterpart of generativeqc_calculation_get_cc_t1_diagnostic_v1. */
/** @native-contract generativeqc_batch_get_cc_t1_diagnostic_v1
 * @behavior Read one batch item's latest converged coupled-cluster singles-amplitude T1 diagnostic.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies the raw singles Frobenius norm, active correlated electron count, derived T1
 * diagnostic, and unrestricted spin-block norms when unrestricted is nonzero. Non-converged
 * batch items never publish partial diagnostic values.
 * @errors NOT_IMPLEMENTED means no converged CC singles diagnostic is available for this item;
 * invalid owner/index, ABI mismatch, or mapped failures leave output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Norms and T1 diagnostic are dimensionless; correlated_electrons is an integer electron
 * count.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_cc_t1_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index, generativeqc_cc_t1_diagnostic_v1* out);

/** Input-ordered counterpart of generativeqc_calculation_get_ks_diagnostic.
 * Solves without a completed KS record have none; normal nonconverged solves
 * retain actual history. A later force-buffer rejection does not remove that
 * history. Every replay clears these C-handle KS records before validation. */
/** @native-contract generativeqc_batch_get_ks_diagnostic
 * @behavior Copy a completed KS summary and optional full physical iteration history.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. out may be
 * NULL. history=NULL/history_capacity=0 omits history; otherwise allocate at least
 * history_count rows and initialize each versioned row. index is the zero-based original input
 * index, not a bucket index.
 * @outputs Summary reports history_count; query once, allocate, then copy without an
 * intervening execution. Histories retain normal nonconverged iterations. A completed native
 * solve can retain this record even if later force-buffer validation changes the item status to
 * INVALID_ARGUMENT.
 * @errors Validation/availability failure leaves all outputs untouched. NOT_IMPLEMENTED means
 * no completed KS record; insufficient history capacity is INVALID_ARGUMENT.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units All energy terms are Hartree; spin electron counts and residual measures follow the KS
 * descriptor comments, including unavailable-stage energy_change markers.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_ks_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_ks_diagnostic* out,
    generativeqc_ks_iteration* history, uint32_t history_capacity);

/** @native-contract generativeqc_batch_get_ks_coulomb_exchange_work_v1
 * @behavior Copy one input item's observed target-KS value-provider J/K applications.
 * @inputs Initialize out with sizeof(its complete type) and GENERATIVEQC_ABI_VERSION.
 * index is the zero-based original input index. NULL out probes completed-record availability.
 * @outputs Copies the narrow census, including discarded target attempts. Inspect complete
 * before using counts; uninstrumented paths return complete=0 and zero unavailable fields.
 * @errors Invalid owner/index is INVALID_ARGUMENT; invalid descriptor is ABI_MISMATCH.
 * NOT_IMPLEMENTED means no completed KS record. Failure leaves output untouched.
 * @lifetime The caller owns the copied record. Keep owner/context alive during this call.
 * @execution Synchronous; serialize execution, queries and destruction on this owner/context.
 * @units Logical applications, not recurrences, FLOPs, bytes or time.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_ks_coulomb_exchange_work_v1(
    const generativeqc_batch* batch, uint32_t index, generativeqc_ks_coulomb_exchange_work_v1* out);

/** Input-ordered cumulative CUDA KS transport. Geometry rebuilds retain the
 * retired owner's counters and add the replacement owner's setup. */
/** @native-contract generativeqc_batch_get_ks_transport_diagnostic
 * @behavior Read cumulative transport for a prepared CUDA KS owner.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies measured byte/synchronization/iteration counters, including setup; available
 * immediately after supported preparation.
 * @errors NOT_IMPLEMENTED means the owner has no transport record. Invalid owner/index, ABI and
 * mapped backend errors do not produce a usable record.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Transfer fields are bytes; remaining fields count synchronizations, iterations or
 * proposals.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_ks_transport_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_ks_transport_diagnostic* out);

/** Host-only query for the current input-ordered KS result. Unexecuted or stale
 * batch items have no record; this never accesses device state or runs AO work. */
/** @native-contract generativeqc_batch_get_ks_ao_selection_diagnostic_v1
 * @behavior Read current input-indexed sampled-AO geometry and solve evidence.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. index is the
 * zero-based original input index; out is required and NULL is invalid.
 * @outputs Copies actual selection, traversal, discovery capacity/time and solve-local XC
 * counters; these are not accuracy certificates. Actual XC submission evidence is required; a
 * zero-initialized empty record is unavailable.
 * @errors Invalid index/ABI returns failure without copying; NOT_IMPLEMENTED denotes failed,
 * stale or unsupported items.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Discovery time is seconds, byte fields are bytes, AO/grid/visit counters are
 * dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_ks_ao_selection_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_ks_ao_selection_diagnostic_v1* out);

/**
 * Enable or disable replacement of retained warm-start densities.
 *
 * Passing zero freezes the current snapshots so every later execution starts
 * from the same per-system dm0. Passing one restores the default behavior in
 * which each successful execution advances its retained density. Existing
 * snapshots are neither cleared nor created by this call.
 */
/** @native-contract generativeqc_batch_set_warm_start_updates
 * @behavior Control replacement of retained warm-density snapshots.
 * @inputs A live batch and enabled equal to 0 or 1.
 * @outputs Zero freezes existing seeds; one resumes advancing seeds after successful execution.
 * Does not create or clear snapshots.
 * @lifetime The setting persists on this batch until changed or destroyed.
 * @errors NULL batch or a value other than 0/1 returns INVALID_ARGUMENT.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_set_warm_start_updates(generativeqc_batch* batch, int32_t enabled);

/**
 * Execute all systems with failure isolation. A successful function return
 * means the batch was structurally valid; inspect each result.status for its
 * scientific outcome. `inputs` may be NULL with input_count=0 to reuse all
 * prepared geometries, otherwise it must contain one descriptor per system.
 * When every result has forces=NULL and force_count=0, execute energy only.
 * If any item requests forces, retain the whole-fleet force schedule and copy
 * only requested outputs. Output selection applies to this replay alone.
 */
/** @native-contract generativeqc_batch_execute
 * @behavior Execute a ragged fleet with input-indexed item failure isolation.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. results
 * contains exactly the prepared system count of initialized descriptors. inputs is NULL/0 or
 * one initialized descriptor per system; optional xyz has exactly 3*N doubles, NULL/0 selects
 * prepared geometry. Each requested forces buffer has at least 3*N doubles; NULL/0 omits it.
 * @outputs SUCCESS reports a structurally accepted replay, not scientific success of all
 * members. Inspect every status/converged field before using energy/forces. Only successful
 * requested force outputs are usable. NOT_CONVERGED can originate from an exception before a
 * native Result assignment (including MP2/UMP2 reference failure), so published scalar
 * diagnostics may be default values and energy may be NaN.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the batch and its context alive. Before descriptor validation, replay
 * clears the C-handle precision-work, initial-guess, Fock-count, aggregate
 * precision/incremental-JK, SCF and KS records. This does not imply every method-owned profile
 * is cleared: HF FleetPlan profiles can survive an early rejected replay. Execution can update
 * warm starts; changed-coordinate arrays are not retained.
 * @errors Whole-call argument/ABI errors and backend errors remain possible; an item can return
 * NOT_CONVERGED or another failure while the whole call returns SUCCESS. Do not rely on output
 * contents after a whole-call failure, or failed-item force buffers. A failed force-buffer
 * validation is item-local and can occur after the native solve, so precision/SCF/KS
 * diagnostics can still describe that solve.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units xyz are Bohr, energies/energy_change Hartree, forces -dE/dR in Hartree/Bohr, flat
 * input atom/xyz order.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_execute(
    generativeqc_batch* batch, const generativeqc_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_batch_item_result_descriptor* results,
    uint32_t result_count);

/** @native-contract generativeqc_batch_execute_periodic_v1
 * @behavior Execute a prepared periodic batch with optional per-item analytic Cauchy stress output.
 * @inputs Follow generativeqc_batch_execute descriptor rules for inputs and results. Pass
 * stresses=NULL and stress_count=0 to omit strain-derivative work, or provide one initialized
 * generativeqc_periodic_stress_v1 descriptor per prepared system (stress_count == result_count).
 * @outputs Populates item-indexed energies, optional forces, and for converged SUCCESS items when
 * stresses is supplied, writes the row-major 3x3 Cauchy stress tensor into stresses[i].stress.
 * @errors INVALID_ARGUMENT for NULL batch/results or mismatched counts; ABI_MISMATCH for any
 * invalid descriptor header; NOT_IMPLEMENTED when stresses is requested on a batch whose items do
 * not all advertise GENERATIVEQC_PROPERTY_STRESS. Failed or unconverged items leave stress unset.
 * @lifetime All input and output buffers are borrowed only for this call; keep batch and context
 * alive throughout the call.
 * @execution Synchronous; serialize execution, queries, and destruction on this owner/context.
 * @units Coordinates are Bohr, energies Hartree, forces Hartree/Bohr, stress Hartree/Bohr^3.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_execute_periodic_v1(
    generativeqc_batch* batch, const generativeqc_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_batch_item_result_descriptor* results, uint32_t result_count,
    generativeqc_periodic_stress_v1* stresses, uint32_t stress_count);

/** Update external MM point charges and periodic embedding terms for one prepared batch item. */
/** @native-contract generativeqc_batch_set_external_electrostatics_v1
 * @behavior Replace or clear the external point-charge and periodic Mulliken embedding
 * environment attached to one item of a prepared QM/MM-capable batch prior to its next replay.
 * @inputs batch must be live and item_index strictly less than the prepared batch size.
 * Pass descriptor=NULL to clear external electrostatics on that item; otherwise initialize
 * descriptor->struct_size to sizeof(generativeqc_external_electrostatics_descriptor_v1) and
 * descriptor->abi_version to GENERATIVEQC_ABI_VERSION. point_xyz_bohr and point_charges must
 * both be NULL when point_count is zero and non-NULL otherwise. Optional periodic shift and
 * symmetric image-response arrays must have lengths N and N*N respectively for that item.
 * @outputs Stores a validated deep copy of the external electrostatics for subsequent batch
 * replays without recreating the batch handle or discarding warm-start state.
 * @errors INVALID_ARGUMENT for NULL batch, out-of-range item_index, nonfinite coordinates or
 * charges, mismatched pointer/count pairs, or asymmetric image-response matrices; ABI_MISMATCH
 * for incompatible descriptor headers; NOT_IMPLEMENTED for batches that do not support dynamic
 * external electrostatics updates.
 * @lifetime Deep-copies all caller arrays before returning; caller buffers need not persist.
 * Keep batch and context alive throughout the call.
 * @execution Synchronous; serialize updates, execution, queries, and destruction on this batch
 * and its context.
 * @units Point coordinates are Bohr, point charges are elementary charges e, periodic MM shifts
 * and image-response matrix elements are Hartree.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_set_external_electrostatics_v1(
    generativeqc_batch* batch, uint32_t item_index,
    const generativeqc_external_electrostatics_descriptor_v1* descriptor);

/** Read QM/MM point-charge forces and Mulliken charges for one item from the latest batch replay.
 */
/** @native-contract generativeqc_batch_get_qmmm_result_v1
 * @behavior Copy converged Mulliken atomic charges and (when forces were computed) external MM
 * point-charge forces for one input-indexed item from the latest completed batch execution.
 * @inputs batch and result are required, and item_index must be strictly less than the prepared
 * batch size. Initialize result->struct_size to sizeof(generativeqc_qmmm_result_descriptor_v1)
 * and result->abi_version to GENERATIVEQC_ABI_VERSION. Output buffer pointers may be NULL with
 * zero capacity to query available counts without copying.
 * @outputs Populates point_force_count and mulliken_charge_count and copies into any non-NULL
 * caller buffers whose capacity is sufficient.
 * @errors INVALID_ARGUMENT for NULL handles, out-of-range item_index, undersized non-NULL
 * buffers, or invalid pointer/capacity pairs; ABI_MISMATCH for incompatible descriptors;
 * NOT_IMPLEMENTED when no QM/MM/Mulliken record is available for that item from the latest run.
 * @lifetime Copies into caller-owned buffers; no native storage is borrowed.
 * @execution Synchronous; serialize with all calls on batch and its context.
 * @units point_forces_hartree_bohr are -dE/dR_mm in Hartree/Bohr; mulliken_charges are
 * elementary charges e.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_batch_get_qmmm_result_v1(const generativeqc_batch* batch, uint32_t item_index,
                                      generativeqc_qmmm_result_descriptor_v1* result);

#endif
