#ifndef GENERATIVEQC_C_API_SYSTEM_HF_H
#define GENERATIVEQC_C_API_SYSTEM_HF_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/system_hf.h> directly."
#endif

/* Method capability, context, system, basis, ECP, and HF projection C APIs. */

/** Query method family, properties, and batch support without preparing work. */
/** @native-contract generativeqc_method_get_capabilities
 * @behavior Copy registry family, property flags, availability and batch support.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. capabilities
 * is required; method must be a generated method ID.
 * @outputs Writes registry metadata only; use context-specific preparation to establish
 * executable support.
 * @errors Unknown IDs, NULL output, or ABI mismatch leave valid output unchanged.
 * @lifetime Copies registry fields into caller-owned storage; no native owner is retained.
 * @execution Synchronous immutable registry lookup; no numerical execution or device
 * initialization.
 */
GENERATIVEQC_API generativeqc_status generativeqc_method_get_capabilities(
    generativeqc_method method, generativeqc_method_capabilities_descriptor* capabilities);

/** Create an opaque execution context from a versioned descriptor.
 * The caller owns the resulting handle and must release dependent owners first.
 */
/** @native-contract generativeqc_context_create
 * @behavior Allocate and initialize the selected native execution context.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. descriptor
 * and context output pointer are required; backend/device select actual admission.
 * @outputs Returns a new owning handle through context on success. A nonnull output slot is set
 * to NULL even when descriptor validation fails.
 * @lifetime Copies configuration; the descriptor is not retained. Destroy the context only
 * after all calculations, batches, D3/D4 and nonlocal plans depending on it.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. A failed call creates no
 * live context.
 * @execution Synchronous initialization may allocate runtime/device resources. Do not race the
 * resulting context with its destruction.
 */
GENERATIVEQC_API generativeqc_status generativeqc_context_create(
    const generativeqc_context_descriptor* descriptor, generativeqc_context** context);
/** Release the context after its dependent native owners are destroyed. */
/** @native-contract generativeqc_context_destroy
 * @behavior Release the context exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Destroy dependent prepared owners first. All borrowed context-detail pointers are
 * invalidated.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_context_destroy(generativeqc_context* context);

/** Borrow native failure detail; copy it before another operation on this
 * context or its destruction. D4/nonlocal calls may clear detail on success. */
/** @native-contract generativeqc_context_get_last_detail
 * @behavior Borrow the context-specific detail from the last recorded failure.
 * @inputs A live context, or NULL.
 * @outputs Returns a NUL-terminated string, empty before any recorded detail; NULL context
 * returns "invalid context". Validation errors need not record new detail.
 * @lifetime Context owns the string until a call changes its detail storage or destroys it.
 * Core successful calls preserve it, but D4/nonlocal preparation and execution may clear it
 * even on success. Copy before another context operation.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API const char* generativeqc_context_get_last_detail(
    const generativeqc_context* context);

/** Backward-compatible alias for generativeqc_context_get_last_detail. */
/** @native-contract generativeqc_context_last_error
 * @behavior Borrow the context-specific detail from the last recorded failure.
 * @inputs A live context, or NULL.
 * @outputs Returns a NUL-terminated string, empty before any recorded detail; NULL context
 * returns "invalid context". Validation errors need not record new detail.
 * @lifetime Context owns the string until a call changes its detail storage or destroys it.
 * Core successful calls preserve it, but D4/nonlocal preparation and execution may clear it
 * even on success. Copy before another context operation.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 */
GENERATIVEQC_API const char* generativeqc_context_last_error(const generativeqc_context* context);

/** One general contraction template, independent of its eventual atom mapping.
 * The primitive_count exponents starting at exponent_offset are shared by contraction_count rows
 * of the row-major coefficients matrix starting at coefficient_offset. Offsets
 * and counts refer to the corresponding arrays in the enclosing v1 descriptor.
 * Coefficients multiply normalized primitives; zeros and row order are retained.
 * This fixed v1 record has no implicit ABI prefix or representation conversion.
 */
typedef struct generativeqc_basis_shell_template_v1 {
  uint32_t angular_momentum;
  uint32_t exponent_offset;
  uint32_t primitive_count;
  uint32_t coefficient_offset;
  uint32_t contraction_count;
} generativeqc_basis_shell_template_v1;

/** One uncontracted scalar ECP radial term before atom/local-channel mapping.
 * angular_momentum is the nonnegative source channel, not the -1 local marker:
 * the largest channel in an element's complete term range is its local residual.
 * The term represents coefficient*r^(power-2)*exp(-exponent*r^2), with positive
 * exponent. Existing scalar ECP execution limits and charge bookkeeping apply.
 */
typedef struct generativeqc_basis_ecp_template_v1 {
  uint32_t angular_momentum;
  uint32_t power;
  double exponent;
  double coefficient;
} generativeqc_basis_ecp_template_v1;

/** Unique element template; atomic_number is the physical nuclear charge.
 * shell_offset/shell_count and ecp_term_offset/ecp_term_count select contiguous
 * ranges in the enclosing descriptor. Every element has at least one shell.
 * ECP core/term data appear together and leave a positive effective ionic charge;
 * all-electron records use zero core, zero terms. Shared source ranges are allowed.
 */
typedef struct generativeqc_basis_element_template_v1 {
  int32_t atomic_number;
  int32_t ecp_core_electrons;
  uint32_t shell_offset;
  uint32_t shell_count;
  uint32_t ecp_term_offset;
  uint32_t ecp_term_count;
} generativeqc_basis_element_template_v1;

/** Borrowed, element-local basis data; it does not authorize scientific execution.
 * Initialize struct_size/abi_version and every pointer/count pair. elements are
 * unique Z=1..118 records; shells, exponents and coefficients are nonempty arrays.
 * ecp_terms may be NULL only with zero ecp_term_count. All values, ranges, positive
 * exponents and nonzero contraction rows are checked. The fixed v1 subrecords
 * remain immutable for the synchronous call; no input storage is retained.
 * No canonical JSON/source provenance is inferred from FP64 arrays: callers keep
 * their own offline immutable data/provenance and select representation in the
 * system descriptor. General rows expand without changing their coefficients.
 */
typedef struct generativeqc_basis_template_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_basis_element_template_v1* elements;
  uint32_t element_count;
  const generativeqc_basis_shell_template_v1* shells;
  uint32_t shell_count;
  const double* exponents;
  uint32_t exponent_count;
  const double* coefficients;
  uint32_t coefficient_count;
  const generativeqc_basis_ecp_template_v1* ecp_terms;
  uint32_t ecp_term_count;
} generativeqc_basis_template_descriptor_v1;

/** Create a system from atom, geometry and basis descriptors in atomic units.
 * Prepared consumers retain their context; this system owns its copied data.
 */
/** @native-contract generativeqc_system_create
 * @behavior Copy atoms and Gaussian basis data into a normalized system.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. atoms has
 * atom_count positive entries; shells and primitives match their counts/offsets. Atom-only
 * systems require both basis counts zero and both basis pointers NULL. Historical ABI prefixes
 * ending before basis_representation are accepted and default to Cartesian.
 * @outputs Writes a new owning system. The output is cleared after required nonnull argument
 * checks, before ABI/scientific validation.
 * @lifetime Copies atom/shell/primitive buffers; caller descriptors may then be released.
 * Prepared calculation/batch consumers copy system data, so the source system may be destroyed
 * after preparation.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. Required-null argument
 * rejection can leave the output slot unchanged; other failures leave it NULL.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Atom xyz are Bohr; Gaussian exponents use inverse Bohr squared and coefficients follow
 * the shell/basis normalization contract.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system);
/** Create a 3-D periodic system from a standard system descriptor and direct lattice in Bohr. */
/** @native-contract generativeqc_system_create_periodic_v1
 * @behavior Validate and copy atoms, optional Gaussian basis data, and a 3-D periodic lattice
 * into an owning periodic system handle.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize reserved fields before assigning options. context,
 * descriptor, descriptor->system, and system output are required. lattice holds nine finite
 * row-major Bohr entries with positive right-handed determinant; pbc must be {1, 1, 1}.
 * @outputs Writes a new owning periodic system handle on success. Clears *system to NULL on
 * entry after required nonnull argument checks, leaving *system NULL on any failure.
 * @lifetime Copies atom, basis, and lattice buffers; caller descriptors need not survive the
 * call. Prepared consumers copy system data, so the source system may be destroyed after prepare.
 * @errors ABI_MISMATCH for version/size mismatch; INVALID_ARGUMENT for NULL pointers, nonzero
 * reserved bytes, non-binary pbc flags, or singular/left-handed lattices; NOT_IMPLEMENTED for
 * partial periodicity (pbc != {1, 1, 1}). Does not itself admit periodic execution for methods
 * without periodic capability.
 * @execution Synchronous; serialize calls involving the same context.
 * @units Atom coordinates and direct lattice vectors are Bohr; basis data follow system_create.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_periodic_v1(
    generativeqc_context* context, const generativeqc_periodic_system_descriptor_v1* descriptor,
    generativeqc_system** system);
/** Attach an explicit Brillouin-zone k-point sampling set to a periodic system handle. */
/** @native-contract generativeqc_system_set_periodic_kpoints_v1
 * @behavior Validate and store fractional reciprocal-space k-points and positive weights
 * (summing to 1.0 within 1e-10) on an existing 3-D periodic system handle.
 * @inputs context, system (created by generativeqc_system_create_periodic_v1),
 * kpoints_fractional (3 * kpoint_count finite doubles in fractional reciprocal coordinates),
 * weights (kpoint_count finite positive doubles summing to 1.0), and kpoint_count >= 1.
 * @outputs Replaces the k-point sampling set stored on system on success; leaves system
 * unchanged on any failure.
 * @lifetime Copies kpoints_fractional and weights; caller arrays need not survive the call.
 * @errors INVALID_ARGUMENT for NULL pointers, non-periodic system handles, zero kpoint_count,
 * non-finite entries, non-positive weights, or weights not summing to 1.0 within 1e-10.
 * Does not itself admit general k-point execution for methods without k-point capability.
 * @execution Synchronous; serialize calls involving the same context.
 * @units kpoints_fractional are dimensionless fractional reciprocal coordinates (k = s * B);
 * weights are dimensionless and sum to 1.0.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_set_periodic_kpoints_v1(
    generativeqc_context* context, generativeqc_system* system, const double* kpoints_fractional,
    const double* weights, uint32_t kpoint_count);
/** Configure metallic electronic occupation smearing on a periodic system handle. */
/** @native-contract generativeqc_system_set_periodic_smearing_v1
 * @behavior Validate and store an electronic occupation scheme and smearing width sigma in
 * Hartree on an existing 3-D periodic system handle.
 * @inputs context, system (created by generativeqc_system_create_periodic_v1), scheme
 * (FIXED=0, FERMI_DIRAC=1, GAUSSIAN=2, or METHFESSEL_PAXTON=3), and smearing_width_eh
 * (0.0 for FIXED; strictly positive finite Hartree width for smeared schemes).
 * @outputs Replaces the occupation scheme and smearing width on system on success; leaves
 * system unchanged on any failure.
 * @lifetime Value-only configuration copied into system; no external buffer is retained.
 * @errors INVALID_ARGUMENT for NULL pointers, non-periodic system handles, unknown scheme IDs,
 * non-finite width, nonzero width with FIXED, or non-positive width with smeared schemes.
 * Does not itself admit metallic smearing for methods without smearing capability.
 * @execution Synchronous; serialize calls involving the same context.
 * @units smearing_width_eh is in Hartree (for Fermi-Dirac, sigma = k_B * T_e).
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_set_periodic_smearing_v1(
    generativeqc_context* context, generativeqc_system* system,
    generativeqc_periodic_occupation_scheme scheme, double smearing_width_eh);
/** @native-contract generativeqc_bundled_basis_catalog_sha256
 * @behavior Query the canonical-JSON SHA-256 of the compiled bundled basis source pack.
 * @outputs Returns a nonnull, lowercase 64-digit NUL-terminated checksum, not a method
 * capability or a checksum of normalized geometry-dependent basis data.
 * @lifetime Borrows immutable library storage; valid until the library is unloaded.
 * @errors No failure status; does not throw or require a context.
 * @execution Synchronous, thread-safe metadata query; no file, Python, compiler or GPU access.
 */
GENERATIVEQC_API const char* generativeqc_bundled_basis_catalog_sha256(void);
/** @native-contract generativeqc_system_create_bundled
 * @behavior Expand a compiled bundled basis and create a normalized owning system through
 * the same validation/normalization owner as generativeqc_system_create.
 * @inputs A live context, full-size current-ABI descriptor, positive atom_count and atoms;
 * shell/primitive pointers and counts must all be zero. Other descriptor fields retain
 * their usual meaning. basis_name is a nonnull NUL-terminated bundled name (ASCII case and
 * underscore aliases accepted). Optional expected_catalog_sha256 must exactly match the
 * catalog query, binding caller provenance to the compiled pack; NULL opts out of this check.
 * @outputs Writes a new owning system; after required nonnull checks, clears the output
 * before validation. Unknown/missing-element bases are rejected, never downloaded or retried.
 * @lifetime Copies atoms and expanded basis; caller buffers/strings may be released on return.
 * Prepared consumers own their copies as for generativeqc_system_create.
 * @errors ABI_MISMATCH for version/size mismatch; INVALID_ARGUMENT for malformed input,
 * unknown names/elements or catalog mismatch. Backend/scientific/allocation errors retain
 * system_create statuses. Required-null rejection may leave output unchanged; other failures
 * leave it NULL. This constructor does not broaden backend or method capability admission.
 * @execution Synchronous; serialize with operations on this context. Compiled constants only:
 * no file/network access, Python import, runtime compiler, or reference-oracle calculation.
 * @units Geometry and Gaussian data follow the system_create atomic-unit contract.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_bundled(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    const char* basis_name, const char* expected_catalog_sha256, generativeqc_system** system);
/** @native-contract generativeqc_system_create_basis_template_v1
 * @behavior Expand element-local general contractions and scalar ECP source channels,
 * then create an owning system through the existing normalization/ECP admission owners.
 * @inputs A live context and full-size current-ABI system and basis-template descriptors.
 * The system has positive atom_count/atoms and zero shell/primitive pointers/counts;
 * its charge, multiplicity and representation retain their usual meaning. Basis arrays
 * follow the v1 record contracts and remain immutable for this call. Every input atom
 * needs one matching element. Cartesian/spherical conventions are not reinterpreted.
 * @outputs Writes a copied normalized system, clearing the slot after required nonnull
 * argument checks. Atom order, shell/row order, exact zeros and ECP local-channel semantics
 * are preserved. No partially expanded system is published on failure.
 * @lifetime Copies all required data; no atom/template/array storage survives by reference.
 * Prepared consumers own their copies, so the source system may be destroyed after prepare.
 * @errors ABI_MISMATCH for descriptor version/size mismatch; INVALID_ARGUMENT for malformed
 * records, ranges, overflow, missing elements or unsupported scalar ECP shapes. Native
 * allocation/backend/scientific errors retain existing system_create[_ecp] statuses.
 * Required-null rejection may leave output unchanged; other failures leave it NULL.
 * @execution Synchronous; serialize operations on this context. No files, network, Python,
 * compiler, reference-oracle work or new method/backend capability admission.
 * @units Coordinates and Gaussian/ECP arrays use the existing system/ECP atomic units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_basis_template_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    const generativeqc_basis_template_descriptor_v1* basis, generativeqc_system** system);

/** Distinct source-only DF auxiliary handle roles; handles cannot be substituted as orbital
 * bases or across incompatible consumer roles. */
enum {
  GENERATIVEQC_AUXILIARY_ROLE_CORRELATION = 1,
  GENERATIVEQC_AUXILIARY_ROLE_KS = 2,
  GENERATIVEQC_AUXILIARY_ROLE_SCF = 3
};

/** @native-contract generativeqc_system_create_basis_template_auxiliary_v1
 * @behavior Expand element-local general contractions into a role-tagged source-only DF
 * auxiliary system without Python shell/primitive expansion. Preserves distinct correlation,
 * KS, and SCF auxiliary handle roles and angular limits.
 * @inputs Live context, full-size current-ABI system and ECP-free basis-template descriptors
 * (with zero shell/primitive pointers/counts), a valid GENERATIVEQC_AUXILIARY_ROLE_* value,
 * and a nonnull system output pointer.
 * @outputs Publishes a newly owned source-only auxiliary system on success; release with
 * generativeqc_system_destroy. Clears *system to NULL on entry whenever system is nonnull,
 * so failures publish NULL rather than preserving a previous pointer.
 * @lifetime Borrows all descriptor arrays synchronously; the returned handle owns detached
 * normalized basis data.
 * @errors ABI_MISMATCH for header versions; INVALID_ARGUMENT for unknown auxiliary_role,
 * ECP terms on an auxiliary basis, malformed inputs, or physical validation failure;
 * NOT_IMPLEMENTED for unsupported angular limits; OUT_OF_MEMORY on allocation failure.
 * @execution Synchronous serialized context use; no files, network, Python, or compiler work.
 * @units Coordinates and Gaussian exponents use the existing system_create atomic units.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_basis_template_auxiliary_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    const generativeqc_basis_template_descriptor_v1* basis, uint32_t auxiliary_role,
    generativeqc_system** system);
/** @native-contract generativeqc_builtin_basis_count_v1
 * @behavior Count immutable AOT basis names shared with the native CLI.
 * @inputs No arguments or context are required.
 * @outputs Returns the number of valid discovery ordinals.
 * @lifetime Catalog storage belongs to the loaded native library.
 * @errors No allocation, provider initialization or failure status occurs.
 * @execution Synchronous immutable lookup, safe without a calculation or device.
 * @units Returns a dimensionless count, not an execution-capability claim.
 */
GENERATIVEQC_API uint32_t generativeqc_builtin_basis_count_v1(void);

/** @native-contract generativeqc_builtin_basis_name_v1
 * @behavior Discover the canonical name at a catalog ordinal.
 * @inputs index is zero-based and less than builtin_basis_count_v1().
 * @outputs Returns a NUL-terminated name, or NULL for an invalid ordinal.
 * @lifetime The borrowed immutable string remains valid while the library is loaded.
 * @errors Invalid indices return NULL without allocation or provider initialization.
 * @execution Synchronous immutable lookup; it does not admit any scientific consumer.
 * @units index is dimensionless; names use the established case/underscore aliases on input.
 */
GENERATIVEQC_API const char* generativeqc_builtin_basis_name_v1(uint64_t index);

/** @native-contract generativeqc_builtin_basis_resolve_name_v1
 * @behavior Resolve an ASCII built-in name using the same catalog and aliases as native CLI.
 * @inputs selector points to selector_count readable bytes, without a required NUL terminator.
 * The supported selector length is 1 to 256 bytes; a name is not a path or system descriptor.
 * @outputs Returns the NUL-terminated canonical name, or NULL for an invalid or unknown selector.
 * @lifetime The returned immutable string belongs to the loaded library; no input is retained.
 * @errors No provider initialization or allocation occurs; a missing name does not admit a
 * fallback.
 * @execution Synchronous metadata lookup without a context, device, compiler or runtime file reads.
 * @units selector_count is in bytes; the return value is not a basis or execution-capability claim.
 */
GENERATIVEQC_API const char* generativeqc_builtin_basis_resolve_name_v1(const char* selector,
                                                                        uint64_t selector_count);

/** @native-contract generativeqc_builtin_basis_query_v1
 * @behavior Query shared AOT basis expansion counts and canonical pack provenance.
 * @inputs Versioned records, a byte-counted name, bounded nonempty atom array and valid
 * representation. reserved is zero. Optional expected_pack_checksum has exactly64 bytes.
 * Charge/spin and coordinate physics are validated only when a system is created.
 * @outputs On success publishes shell/primitive/AO counts, raw expansion bytes and borrowed
 * canonical name/checksum. maximum_expansion_bytes does not limit a metadata query.
 * @lifetime Inputs are borrowed for the call; records must not overlap. Returned strings
 * borrow immutable library storage, not a context or caller input. Extension tails stay intact.
 * @errors ABI_MISMATCH for incompatible records; INVALID_ARGUMENT for malformed dimensions,
 * alias/alignment/overflow, missing data or pack mismatch. Metadata allocation failure maps
 * to OUT_OF_MEMORY. Refusal leaves output unchanged.
 * @execution Synchronous host metadata only; reads atom identities, never coordinates,
 * numerical execution, runtime JSON/Python, an accelerator or a provider.
 * @units Counts are dimensionless and expansion bytes cover only detached raw shell/primitive
 * buffers, excluding allocator metadata, caller atoms and normalized system/provider storage.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_builtin_basis_query_v1(const generativeqc_builtin_basis_descriptor_v1* descriptor,
                                    generativeqc_builtin_basis_capacity_v1* capacity);

/** @native-contract generativeqc_system_create_builtin_basis_v1
 * @behavior Materialize a named shared AOT basis and call the existing system validation/
 * normalization owner; no alternate scientific formula or custom-basis substitution is used.
 * @inputs Live context, versioned descriptor and disjoint nonnull system output slot. Coordinates,
 * charge/spin and backend source limits obey system_create. Optional checksum binds exact pack
 * contents. Zero maximum_expansion_bytes is unbounded; otherwise it bounds raw expansion only.
 * @outputs Publishes a newly owned system only after complete success. Refusal preserves the
 * caller output slot. Release a successful handle with system_destroy; prepared data is copied.
 * @lifetime Descriptor/atom/name/checksum buffers are borrowed only during the call. The returned
 * system owns detached normalized state; its lifetime does not depend on those inputs.
 * @errors ABI_MISMATCH for record versions; INVALID_ARGUMENT for malformed/aliased input,
 * missing data, pack or physical validation; OUT_OF_MEMORY below raw expansion capacity or on
 * allocation failure. Existing backend restrictions propagate; never retry another basis/CPU.
 * @execution Synchronous serialized context use, including destruction. Admission precedes raw
 * expansion allocation and coordinate reads. This constructs metadata, not energy/integrals.
 * @units Coordinates are Bohr, Gaussian exponents inverse Bohr squared, and the native basis
 * normalization contract is unchanged. Raw expansion capacity is not total system/RSS authority.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_builtin_basis_v1(
    generativeqc_context* context, const generativeqc_builtin_basis_descriptor_v1* descriptor,
    generativeqc_system** system);

/** @native-contract generativeqc_system_create_builtin_auxiliary_v1
 * @behavior Materialize a named shared AOT basis into a role-tagged source-only DF auxiliary
 * system through the existing role-specific normalization owners without Python expansion.
 * @inputs Live context, versioned builtin basis descriptor, a valid
 * GENERATIVEQC_AUXILIARY_ROLE_* value, and a disjoint nonnull system output slot. Optional
 * checksum binds exact pack contents; maximum_expansion_bytes bounds raw expansion buffers.
 * @outputs Publishes a newly owned source-only auxiliary handle on complete success only;
 * refusal preserves the caller output slot. Release with generativeqc_system_destroy.
 * @lifetime Descriptor/atom/name/checksum buffers are borrowed synchronously; the returned
 * handle owns detached normalized data.
 * @errors ABI_MISMATCH for record versions; INVALID_ARGUMENT for unknown auxiliary_role,
 * malformed/aliased inputs, checksum mismatch, or validation failure; NOT_IMPLEMENTED for
 * unsupported angular limits; OUT_OF_MEMORY below raw expansion capacity or allocation failure.
 * @execution Synchronous serialized context use; constructs metadata only, never integrals.
 * @units Coordinates are Bohr, Gaussian exponents inverse Bohr squared.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_builtin_auxiliary_v1(
    generativeqc_context* context, const generativeqc_builtin_basis_descriptor_v1* descriptor,
    uint32_t auxiliary_role, generativeqc_system** system);

/** Release a system; prepared consumers retain their own copied system data. */
/** @native-contract generativeqc_system_destroy
 * @behavior Release the system exactly once.
 * @inputs Pass the matching live owning handle, or NULL for a no-op; never pass a
 * dangling/foreign handle.
 * @lifetime Prepared consumers own their copied system data and need not be destroyed first.
 * The destroyed system handle and every alias become invalid.
 * @errors Returns no status; NULL is harmless. Double destruction or concurrent use violates
 * the handle contract.
 * @execution Synchronous release; serialize with every use of this handle and its context.
 */
GENERATIVEQC_API void generativeqc_system_destroy(generativeqc_system* system);

/** Scalar Gaussian residual ECP: c r^(power-2) exp(-exponent r^2).
 * channel=-1 is local, 0..3 is a nonlocal projector difference.
 * Core counts are atom-major and must leave positive effective ionic charges.
 * All buffers are copied; existing all-electron system_create ABI is unchanged. */
typedef struct generativeqc_ecp_term {
  uint32_t atom_index;
  int32_t channel;
  uint32_t power;
  double exponent;
  double coefficient;
} generativeqc_ecp_term;
/** @native-contract generativeqc_system_create_ecp
 * @behavior Create a system with scalar Gaussian residual ECP terms.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options.
 * core_electrons has atom_count entries; terms has term_count entries. Terms use
 * c*r^(power-2)*exp(-exponent*r^2), channel -1 local or 0..3 projector difference, and valid
 * atom indices; effective ionic charges must stay positive.
 * @outputs Returns a new owning system on success, with copied/validated ECP data.
 * @lifetime Copies atoms, basis, core counts and terms; no caller array is retained. Prepared
 * consumers copy the system.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts or options; ABI_MISMATCH denotes
 * incompatible versioned descriptors. Unsupported admitted domains return NOT_IMPLEMENTED;
 * mapped execution/allocation failures use the native status codes. A nonnull output slot is
 * cleared before validating other arguments; no live handle is returned on failure.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Coordinates and ECP radial expressions use atomic units; matrix derivatives are
 * positive energy derivatives, not forces.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_ecp(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    const int32_t* core_electrons, const generativeqc_ecp_term* terms, size_t term_count,
    generativeqc_system** system);
/** @native-contract generativeqc_system_create_periodic_ecp_v1
 * @behavior Create a 3-D periodic system with scalar Gaussian residual ECP terms.
 * @inputs Initialize descriptor with sizeof(generativeqc_periodic_system_descriptor_v1) and
 * GENERATIVEQC_ABI_VERSION, with 3-D pbc={1,1,1} and right-handed direct lattice in Bohr;
 * core_electrons has atom_count entries and terms has term_count entries matching
 * generativeqc_system_create_ecp.
 * @outputs Returns a new owning periodic system handle on success with copied/validated ECP data.
 * @lifetime Copies atoms, basis, lattice, core counts, and ECP terms; no caller array is retained.
 * @errors INVALID_ARGUMENT denotes invalid pointers/counts/lattice or ECP parameters; ABI_MISMATCH
 * denotes incompatible versioned descriptors; NOT_IMPLEMENTED denotes non-3-D periodicity.
 * @execution Synchronous; serialize calls involving the same context.
 * @units Coordinates, lattice vectors, and ECP radial expressions use atomic units (Bohr).
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_create_periodic_ecp_v1(
    generativeqc_context* context, const generativeqc_periodic_system_descriptor_v1* descriptor,
    const int32_t* core_electrons, const generativeqc_ecp_term* terms, size_t term_count,
    generativeqc_system** system);
/** Part-major [local, nonlocal], each containing value then atom/xyz derivatives.
 * Derivatives are positive energy derivatives, not forces. Output is owned by caller. */
/** @native-contract generativeqc_system_ecp_integrals
 * @behavior Evaluate local/nonlocal scalar ECP AO matrices and optional nuclear derivatives.
 * @inputs Live context/system, nonnull output and radial_points/polar_points quadrature
 * controls and derivatives equal to 0 or 1. output_count equals 2*N_AO*N_AO times (1+3*N_atom
 * when derivatives is 1, else 1).
 * @outputs Writes part-major [local, nonlocal], each part value then atom/xyz derivative
 * matrices, each matrix row-major in public AO order.
 * @errors Native pointer/domain/count/quadrature failures return status; do not use output
 * unless SUCCESS.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Matrix values are Hartree and derivatives +dE/dR in Hartree/Bohr, not forces.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_ecp_integrals(
    generativeqc_context* context, const generativeqc_system* system, uint32_t radial_points,
    uint32_t polar_points, int32_t derivatives, double* output, size_t output_count);

/** Numeric staging and explicit transfer counters for the generic CUDA gradient.
 * Caller-owned weights/system and pre-existing HF plans are outside this arena. */
typedef struct generativeqc_one_electron_gradient_resources {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t device_bytes;
  uint64_t host_numeric_bytes;
  uint64_t host_to_device_bytes;
  uint64_t device_to_host_bytes;
  uint64_t synchronous_uploads;
  uint64_t stream_synchronizations;
} generativeqc_one_electron_gradient_resources;

/** Synchronously contract fixed, full row-major public-AO weights with dS/dT/dV.
 * matrix_count must be NAO*NAO; each null weight pointer means a zero channel.
 * Off-diagonal ownership combines W_ij+W_ji, including nonsymmetric weights.
 * Output is a 3*Natom energy gradient in atom/xyz order; nuclear repulsion is
 * excluded. schedule=0 selects AO threads, 1 shell-pair warps, 2 serial per-system
 * diagnostics, and 3 AO-pair warps with lanes owning nuclear centers. maximum_bytes
 * independently bounds numeric host/device staging.
 * A CUDA context is required; failures do not silently fall back to CPU.
 * Optional resources must carry the current struct_size/abi_version.
 */
/** @native-contract generativeqc_system_one_electron_gradient_cuda
 * @behavior Contract fixed row-major public-AO weights with dS/dT/dV on CUDA.
 * @inputs matrix_count equals NAO*NAO even for null zero channels; gradient has exactly 3*Natom
 * doubles. schedule is 0..3. maximum_bytes bounds staging. Optional resources follows
 * descriptor initialization.
 * @outputs Writes one atom/xyz energy gradient, excluding nuclear repulsion; optional resources
 * reports actual staging/transfers. Off-diagonals use W_ij+W_ji.
 * @errors Requires CUDA context and qualified basis/domain. Native
 * validation/admission/execution errors return status without CPU fallback; consume
 * gradient/resources only on SUCCESS. Gradient copy-out occurs only on success; optional
 * resources can be zeroed before backend failure.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units The contracted energy gradient is +dE/dR in atomic units; physical energy weights
 * produce Hartree/Bohr. Resources count bytes, uploads and synchronizations.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_one_electron_gradient_cuda(
    generativeqc_context* context, const generativeqc_system* system, const double* overlap_weights,
    const double* kinetic_weights, const double* attraction_weights, size_t matrix_count,
    unsigned schedule, size_t maximum_bytes, double* gradient, size_t gradient_count,
    generativeqc_one_electron_gradient_resources* resources);

/** Physical Fock builds in the last counted batch execution, including final
 * rebuilds. CPU owners and CUDA KS owners with a complete operator census are
 * supported. Retry-aware ordinary CUDA KS owners include all normally
 * terminated target attempts; preliminary-method work is reported separately.
 * A joint UHF alpha/beta J/K evaluation counts once. Returns
 * NOT_IMPLEMENTED for unexecuted items, uninstrumented CUDA paths (including
 * chunk/replay), or incompletely counted warm-to-cold retries. The result is
 * never inferred from iteration count. */
/** @native-contract generativeqc_batch_get_last_fock_builds
 * @behavior Read actual physical Fock builds from the last counted item execution.
 * @inputs A live batch, zero-based original index and nonnull builds output.
 * @outputs Copies the count only when a complete operator census is available, including final
 * rebuilds.
 * @errors INVALID_ARGUMENT for invalid inputs; NOT_IMPLEMENTED for unavailable/incomplete
 * counting. Missing counting writes zero before NOT_IMPLEMENTED; invalid owner/index/output
 * rejects without a valid count.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Builds count physical operator construction, not SCF iterations.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_last_fock_builds(
    const generativeqc_batch* batch, uint32_t index, uint64_t* builds);

/**
 * Synchronously write the normalized rectangular overlap <target AO|source AO>
 * in row-major order. output_count must equal target_nbf * source_nbf. Both
 * systems may independently select Cartesian/spherical AOs and geometries.
 * This explicit CPU evaluator allocates no ERI or nuclear-derivative tensors.
 * The context supplies error details; its accelerator selection is irrelevant.
 */
/** @native-contract generativeqc_system_cross_overlap_cpu
 * @behavior Evaluate the normalized target/source rectangular overlap on CPU.
 * @inputs Live context and two systems; output_count equals target_NAO*source_NAO, output is
 * nonnull. Each system may independently select Cartesian/spherical AOs.
 * @outputs Writes row-major <target AO|source AO> into caller storage, using the two systems'
 * geometries.
 * @errors Invalid arguments/counts or evaluation errors return status; output is usable only on
 * SUCCESS. The context accelerator selection does not require CUDA.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Overlap is dimensionless; system geometry uses Bohr.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_cross_overlap_cpu(
    generativeqc_context* context, const generativeqc_system* target,
    const generativeqc_system* source, double* output, size_t output_count);

/** Fixed-density HF audit controls. unrestricted and density_fitted are 0/1;
 * reserved is zero. A strictly positive maximum_host_bytes bounds conservative
 * numeric/value metadata, excluding allocator/provider overhead and process RSS.
 * DIIS history preserves the full-HF capacity envelope but no SCF is run.
 * Screening is finite nonnegative; the metric threshold is strictly in (0,1).
 */
typedef struct generativeqc_hf_physical_audit_controls_v1 {
  uint32_t struct_size, abi_version;
  uint32_t unrestricted, density_fitted, diis_history, reserved;
  uint64_t maximum_host_bytes;
  double screening_tolerance, metric_relative_threshold;
} generativeqc_hf_physical_audit_controls_v1;

/** Counts use FP64 elements. Provider and additional audit workspace are
 * separate numeric allowances; required_host_bytes is their checked sum.
 */
typedef struct generativeqc_hf_physical_audit_capacity_v1 {
  uint32_t struct_size, abi_version;
  uint64_t ao_count, spin_count, density_count, overlap_count;
  uint64_t provider_bytes, workspace_bytes, required_host_bytes;
} generativeqc_hf_physical_audit_capacity_v1;

/** Caller-owned square row-major overlap output and detached audit scalars.
 * overlap_capacity is in doubles; only ao_count squared elements are written.
 * Energy includes nuclear repulsion; energy_difference is absolute relative to
 * the supplied target energy. Residual maximum and RMS use all spin entries.
 * A successful call reports exactly one physical Fock build, with no SCF.
 */
typedef struct generativeqc_hf_physical_audit_result_v1 {
  uint32_t struct_size, abi_version;
  double* overlap;
  uint64_t overlap_capacity;
  double energy, energy_difference, maximum_commutator, rms_commutator;
  uint64_t fock_builds, auxiliary_rank;
} generativeqc_hf_physical_audit_result_v1;

/** @native-contract generativeqc_hf_physical_audit_cpu_query_v1
 * @behavior Query a conservative native CPU capacity for an independent
 * fixed-density RHF/UHF Direct/DF physical audit before any provider execution.
 * @inputs Live normalized orbital system, optional auxiliary system and complete
 * controls/output ABI headers. A null auxiliary selects the orbital basis for DF;
 * an unused auxiliary is ignored. Controls/output records must not overlap.
 * @outputs Atomically publishes AO/spin/array counts and provider/workspace/total
 * numeric byte bounds. A below-limit budget still returns the required capacity.
 * @errors Invalid controls/count overflow return INVALID_ARGUMENT; incompatible
 * headers ABI_MISMATCH; ECP or beyond-g topology NOT_IMPLEMENTED. Output is unchanged.
 * @lifetime Borrows systems and records for this call; retains no arrays or owners.
 * @execution Synchronous CPU metadata only, without scientific array allocation,
 * integral evaluation, provider initialization or accelerator access.
 * @units Geometry is Bohr; counts are FP64 elements and capacities are bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_physical_audit_cpu_query_v1(
    const generativeqc_system* system, const generativeqc_system* auxiliary,
    const generativeqc_hf_physical_audit_controls_v1* controls,
    generativeqc_hf_physical_audit_capacity_v1* output);

/** @native-contract generativeqc_hf_physical_audit_cpu_v1
 * @behavior Rebuild one exact requested physical HF Fock at the supplied final
 * density and audit FDS-SDF through shared native mean-field implementations.
 * This does not run SCF, certify convergence or replace the requested model.
 * @inputs CPU context, normalized systems and complete controls/output headers.
 * Density is finite row-major [spin,AO,AO] with the exact queried count; RHF uses
 * double occupation, UHF unit-occupation spin blocks. Target energy is finite.
 * Output overlap meets the queried capacity and does not alias density, controls
 * or output record. Controls, density and the output record are mutually disjoint.
 * @outputs Publishes overlap, fixed-density energy, energy difference, residual
 * maximum/RMS and actual Fock/rank counts only after the entire audit succeeds.
 * Unused output tails and all borrowed inputs remain unchanged.
 * @errors Invalid metadata, ranges, aliasing or nonfinite input return
 * INVALID_ARGUMENT; incompatible headers ABI_MISMATCH; unsupported domain or
 * non-CPU context NOT_IMPLEMENTED. Below-limit admission returns OUT_OF_MEMORY before
 * provider construction. Scientific/provider failures propagate with context
 * details and no partial publication or fallback retry.
 * @lifetime Borrows inputs synchronously. Native provider, density and residual
 * workspaces are destroyed before return; detached outputs belong to the caller.
 * @execution Synchronous CPU FP64 using the existing Direct/DF Fock, energy and
 * physical residual owners. Serialize shared-context calls and destruction.
 * No Python, compiler, new SCF, GPU operation or reference-oracle retry occurs.
 * @units Energy is Hartree, geometry Bohr, overlap dimensionless; commutators
 * use the declared AO convention. Numeric capacities are bytes, not RSS.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_physical_audit_cpu_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_system* auxiliary,
    const generativeqc_hf_physical_audit_controls_v1* controls, const double* density,
    uint64_t density_count, double target_energy, generativeqc_hf_physical_audit_result_v1* output);

/** Borrowed real row-major basis transport. input_kind is 0 for occupied
 * columns (source_AO by occupied), 1 for a pure source_AO-square HF density.
 * A zero workspace limit is unbounded; maximum_ao remains a required bound. */
typedef struct generativeqc_basis_projection_descriptor_v1 {
  uint32_t struct_size, abi_version, input_kind, occupation;
  uint64_t source_ao, target_ao, occupied, maximum_ao, maximum_workspace_bytes;
  double relative_threshold, validation_tolerance, maximum_residual;
  const double* source_overlap;
  const double* target_overlap;
  const double* cross_overlap;
  const double* source_state;
  uint64_t source_overlap_count, target_overlap_count, cross_overlap_count, source_state_count;
} generativeqc_basis_projection_descriptor_v1;

/** Shape-only owner-visible numeric capacity. Caller input/output arrays,
 * metadata, allocator and provider-internal retained overhead are excluded.
 * This conservative declaration is not a complete physical/RSS memory bound. */
typedef struct generativeqc_basis_projection_capacity_v1 {
  uint32_t struct_size, abi_version;
  uint64_t coefficient_count, density_count, numeric_workspace_bytes;
} generativeqc_basis_projection_capacity_v1;

/** Caller-owned detached target coefficients/density and invariant diagnostics.
 * Coefficient gauges may differ across providers; compare density/invariants.
 * Unused output-buffer tails are not written. */
typedef struct generativeqc_basis_projection_output_v1 {
  uint32_t struct_size, abi_version;
  double* coefficients;
  uint64_t coefficient_capacity;
  double* density;
  uint64_t density_capacity;
  uint64_t source_metric_rank, target_metric_rank, occupied_rank;
  double minimum_projected_norm_squared, projection_residual, normal_equation_residual;
  double metric_orthogonality_error, electron_trace, metric_idempotency_error;
} generativeqc_basis_projection_output_v1;

/** System-to-system HF density transfer policy. This operation prepares the
 * overlap metrics itself and projects every RHF/UHF spin channel natively.
 * maximum_host_bytes is required; prepared-fleet storage is a separate budget. */
typedef struct generativeqc_hf_system_projection_controls_v1 {
  uint32_t struct_size, abi_version, unrestricted, reserved;
  uint64_t maximum_ao, maximum_host_bytes;
  double relative_threshold, validation_tolerance, maximum_residual;
} generativeqc_hf_system_projection_controls_v1;

/** Metadata-only shape and conservative live numeric-matrix capacity. */
typedef struct generativeqc_hf_system_projection_capacity_v1 {
  uint32_t struct_size, abi_version;
  uint64_t source_ao, target_ao, spin_count, alpha_occupied, beta_occupied;
  uint64_t source_density_count, target_density_count, numeric_workspace_bytes;
} generativeqc_hf_system_projection_capacity_v1;

/** @native-contract generativeqc_hf_system_projection_query_v1
 * @behavior Validate the system-to-system HF transfer domain and query matrix capacity.
 * @inputs Live all-electron source/target systems with identical ordered nuclei, geometry,
 * charge and spin. Initialize versioned controls/output; unrestricted is 0 or 1, reserved
 * is zero, maximum_ao and maximum_host_bytes are positive. Policy thresholds follow the
 * existing occupied projection contract. Input and output descriptors do not overlap.
 * @outputs Publishes AO/spin dimensions, occupations, density counts and numeric byte bound.
 * A below-bound host budget does not suppress the metadata-only capacity report.
 * @errors Invalid metadata/overflow or ABI mismatch preserve the output. Unsupported ECP
 * or beyond-g domains return NOT_IMPLEMENTED; mismatched model identity is INVALID_ARGUMENT.
 * @lifetime Systems and descriptors are borrowed for the call; nothing is retained.
 * @execution Synchronous metadata-only query without overlap/eigen work or GPU access.
 * Matrix capacity excludes caller buffers, prepared fleets, metadata and opaque overhead.
 * @units Coordinates are Bohr, occupations are electron counts and capacity is bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_system_projection_query_v1(
    const generativeqc_system* target, const generativeqc_system* source,
    const generativeqc_hf_system_projection_controls_v1* controls,
    generativeqc_hf_system_projection_capacity_v1* output);

/** @native-contract generativeqc_hf_system_project_cpu_v1
 * @behavior Own three overlap matrices and all spin projections in one native scope,
 * reusing existing overlap and occupied-projection mathematics. This proposes a seed only.
 * @inputs Explicit CPU context, query-compatible source/target systems and controls, finite
 * spin-major source density with the exact queried count, and one versioned projection
 * output per spin. Each output has target_AO-square density storage and target_AO by occupied
 * coefficient storage. Written ranges are disjoint from all inputs/descriptors and each other.
 * Empty-spin coefficients may be NULL; output descriptor count must equal spin_count.
 * @outputs Publishes every spin's detached density, coefficients and invariant diagnostics
 * only after all channels succeed; output tails and source density remain unchanged.
 * @errors Invalid/aliased/nonfinite/count errors return INVALID_ARGUMENT; insufficient
 * numeric budget returns OUT_OF_MEMORY before overlap work. Unsupported contexts/domains
 * return NOT_IMPLEMENTED. Any failure preserves all output records/buffers; no Python retry.
 * @lifetime Synchronous borrowed inputs and caller-owned outputs; all native scratch closes
 * before return. Serialize operations and destruction sharing the context or system owners.
 * @execution Explicit CPU FP64 overlap/projection; no SCF, device probe or hidden GPU transfer.
 * The numeric bound excludes caller buffers, prepared fleets and opaque provider overhead.
 * @units Densities and coefficients follow each system's public AO normalization; occupation
 * and electron trace count electrons, diagnostic residuals are dimensionless, capacity is bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_system_project_cpu_v1(
    generativeqc_context* context, const generativeqc_system* target,
    const generativeqc_system* source,
    const generativeqc_hf_system_projection_controls_v1* controls, const double* density,
    uint64_t density_count, generativeqc_basis_projection_output_v1* outputs,
    uint64_t output_count);

/** Prepared-fleet CPU projection controls. strict is 0 (reject individual items)
 * or 1 (reject the whole transaction); no failure ever partially installs seeds.
 * Numeric workspace and AO limits are positive; reserved is zero. */
typedef struct generativeqc_hf_fleet_projection_controls_v1 {
  uint32_t struct_size, abi_version, strict, reserved;
  uint64_t maximum_ao, maximum_host_bytes;
  double relative_threshold, validation_tolerance, maximum_residual;
} generativeqc_hf_fleet_projection_controls_v1;

/** Conservative bounds if all structurally eligible projections succeed.
 * Numeric peak includes staged candidates and sequential restore validation.
 * Prepared arenas, caller coordinates, topology metadata and opaque provider
 * allocations remain separate; this is not whole-process RSS. */
typedef struct generativeqc_hf_fleet_projection_capacity_v1 {
  uint32_t struct_size, abi_version;
  uint64_t numeric_peak_bytes, retained_bytes, largest_density_bytes;
} generativeqc_hf_fleet_projection_capacity_v1;

/** One spin's existing metric projection diagnostics, without scientific arrays. */
typedef struct generativeqc_hf_projection_spin_v1 {
  uint64_t source_metric_rank, target_metric_rank, occupied_rank;
  double minimum_projected_norm_squared, projection_residual, normal_equation_residual;
  double metric_orthogonality_error, electron_trace, metric_idempotency_error;
} generativeqc_hf_projection_spin_v1;

/** Detached per-item receipt. accepted is 0 or 1; spin_count is 1 (RHF) or 2
 * (UHF) for accepted proposals, otherwise zero. reason is a NUL-terminated
 * diagnostic excerpt for rejection. Unused diagnostics and reserved are zero.
 * Source energy/iterations describe the source, never target convergence. */
typedef struct generativeqc_hf_fleet_projection_item_v1 {
  uint32_t struct_size, abi_version, accepted, spin_count;
  int32_t source_iterations;
  uint32_t reserved;
  uint64_t numeric_workspace_bytes;
  double source_energy;
  char reason[512];
  generativeqc_hf_projection_spin_v1 spins[2];
} generativeqc_hf_fleet_projection_item_v1;

/** @native-contract generativeqc_hf_fleet_projection_query_v1
 * @behavior Query the shared native prepared HF transfer's numeric capacity and
 * structural eligibility. Both fleets must be distinct, CPU RHF/UHF with matching
 * spin method/count and all-electron through-g topology. The target must have warm
 * starts enabled and no seeds. Only a successful current native source execution
 * with retained density is eligible; imported/stale proposals never qualify.
 * @inputs Live borrowed source/target batches, complete current-ABI controls and
 * output. Optional target coordinates follow ordinary batch descriptors: NULL
 * inputs with count zero use prepared geometry; otherwise one descriptor per item.
 * Controls require positive byte/AO limits and thresholds in (0,1].
 * @outputs Publishes conservative live numeric bounds even below the byte budget.
 * With strict=0, invalid source/geometry/AO items are excluded; numerical rank or
 * residual failure remains unknown until execution. No seed or result is changed.
 * @errors Invalid input or strict rejection returns INVALID_ARGUMENT; bad headers
 * return ABI_MISMATCH. Unsupported owners/backend/ECP/angular domains return
 * NOT_IMPLEMENTED. Errors leave output untouched and never invoke another policy.
 * @lifetime Borrows both owners and coordinates synchronously under both context
 * locks. Callers must keep owners/contexts/buffers alive through the call.
 * @execution CPU metadata only, without overlap, eigensolver, SCF or GPU work.
 * Running/closed owners are rejected; there are no Python/compiler callbacks.
 * @units Coordinates are Bohr; capacities are bytes; policy residuals are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_fleet_projection_query_v1(
    const generativeqc_batch* target, const generativeqc_batch* source,
    const generativeqc_hf_fleet_projection_controls_v1* controls,
    const generativeqc_batch_input_descriptor* inputs, uint32_t input_count,
    generativeqc_hf_fleet_projection_capacity_v1* output);

/** @native-contract generativeqc_hf_fleet_initialize_cpu_v1
 * @behavior Project eligible native retained HF densities and atomically install
 * every accepted target seed through the existing physical warm-state validator.
 * Reuses the system/occupied projection owners; it does not copy equations or
 * execute target SCF. A seed cannot serve as a converged projection source until
 * target execution succeeds. The source owner remains unchanged.
 * @inputs Query-compatible live batches, controls and coordinate descriptors;
 * one current-ABI fixed-stride output record per target item. Keep borrowed
 * buffers alive and serialize owner/context destruction through return.
 * @outputs Publishes input-ordered per-item diagnostics after all accepted seeds
 * validate and commit. With strict=0 an invalid item stays cold without discarding
 * valid neighbors; strict=1 refuses the entire transaction. Output has no density
 * or coefficient payload; those remain inside the native owners.
 * @errors Invalid/strict rejection returns INVALID_ARGUMENT; bad headers return
 * ABI_MISMATCH; insufficient numeric workspace or allocation failure returns
 * OUT_OF_MEMORY. Unsupported domains return NOT_IMPLEMENTED before science. Every
 * failed call preserves target seeds and output records; there is no Python retry.
 * @lifetime Both context locks protect borrowed source state and target commit.
 * All staging/scratch closes before return. No pointer from inputs is retained.
 * @execution Synchronous CPU FP64 overlap/projection/physical seed validation,
 * no SCF, GPU access, Python/compiler import or callback. Numeric budget includes
 * simultaneous candidates and validation; external arenas/metadata stay separate.
 * @units Coordinates are Bohr; density normalization follows the target AO basis;
 * energy is Hartree, trace is electron count, residuals are dimensionless, capacity bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_hf_fleet_initialize_cpu_v1(
    generativeqc_batch* target, const generativeqc_batch* source,
    const generativeqc_hf_fleet_projection_controls_v1* controls,
    const generativeqc_batch_input_descriptor* inputs, uint32_t input_count,
    generativeqc_hf_fleet_projection_item_v1* outputs, uint32_t output_count);

/** @native-contract generativeqc_basis_projection_query_v1
 * @behavior Query the shared occupied transport's conservative numeric capacity, without
 * admitting a target calculation or inspecting numerical inputs.
 * @inputs Initialize descriptor and output struct_size/abi_version. Dimensions and positive
 * finite policy thresholds are required; occupation is 1 or 2, input_kind is 0 or 1.
 * maximum_ao bounds both AO dimensions. Array pointers/counts are ignored by this query.
 * The input and output descriptors must not overlap.
 * @outputs Writes required target coefficient/density counts and numeric working capacity.
 * The supplied workspace limit does not suppress a successful capacity report.
 * @errors Invalid metadata, overflow or ABI mismatch leave output unchanged.
 * @lifetime Borrows descriptors only for the call; no array or native owner is retained.
 * @execution Synchronous metadata-only query, without array reads, provider initialization,
 * numerical allocation, eigensolver execution or accelerator access.
 * @units Counts are FP64 elements; capacity is bytes; metrics and residuals are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_basis_projection_query_v1(
    const generativeqc_basis_projection_descriptor_v1* descriptor,
    generativeqc_basis_projection_capacity_v1* output);

/** @native-contract generativeqc_basis_project_cpu_v1
 * @behavior Validate metric/occupied purity, transport the occupied subspace through the
 * shared native owner, and publish a target seed; this never establishes target SCF convergence.
 * @inputs Live context for error details; versioned descriptor/output. Source/target overlaps
 * have exact square counts, cross_overlap is target_AO by source_AO. Source state follows
 * input_kind. Output capacities meet the query. Written output ranges are mutually disjoint
 * and do not overlap any input array or either descriptor. Empty occupied output may be NULL.
 * @outputs On success copies detached coefficients/density and all diagnostics atomically with
 * respect to refusal; unused buffer tails are unchanged. No input storage is modified.
 * @errors Invalid metadata, aliasing, nonfinite or rejected scientific proposals return
 * INVALID_ARGUMENT; ABI mismatch returns ABI_MISMATCH. A positive workspace limit below the
 * declared capacity returns OUT_OF_MEMORY before reading any numerical array. Provider failures
 * propagate as native errors. Every failure preserves all output buffers and the output record;
 * scientific/allocation errors provide context details, not a Python/reference retry.
 * @lifetime All arrays are borrowed for the synchronous call; output belongs to the caller.
 * @execution Explicit CPU FP64 transport using the shared CPU algebra/eigen provider. Context
 * accelerator selection is irrelevant; no device transfer/probe occurs. Serialize shared-context
 * calls and destruction. Caller input/output and provider overhead are outside the numeric cap.
 * @units Metrics, orbital coefficients, densities and diagnostic residuals follow the supplied
 * AO convention; occupations/electron trace are electron counts and capacity is bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_basis_project_cpu_v1(
    generativeqc_context* context, const generativeqc_basis_projection_descriptor_v1* descriptor,
    generativeqc_basis_projection_output_v1* output);

/** Owned numeric staging and explicit transfers for a generic DF gradient.
 * Caller-owned systems/weights and opaque CUDA allocations are excluded. */
typedef struct generativeqc_df_gradient_resources {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t host_bytes, device_bytes, host_to_device_bytes, device_to_host_bytes;
  uint64_t weight_tile_elements, tiles, uploads, stream_synchronizations;
} generativeqc_df_gradient_resources;

/** Contract fixed external DF weights into an energy gradient on CUDA.
 * bar_a is full row-major [mu,nu,P]; bar_m is full row-major [P,Q]. Every
 * element is counted once; nonsymmetric inputs require no implicit factors.
 * Counts equal NAO*NAO*NAUX and NAUX*NAUX even when a null channel means zero.
 * Orbital/auxiliary systems share physical atom coordinates, with independently
 * assigned shell owners. Output is [atom,xyz], excluding all non-DF terms.
 * maximum_bytes bounds numeric host staging and device allocations separately;
 * maximum_tile_elements=0 selects an automatic bound. schedule=0 uses threads,
 * 1 uses deterministic serial traversal. Failures preserve caller output.
 */
/** @native-contract generativeqc_system_df_gradient_cuda
 * @behavior Contract fixed external three-/two-center DF weights on CUDA.
 * @inputs bar_a is row-major [mu,nu,P], count_a=NAO*NAO*NAUX; bar_m is [P,Q],
 * count_m=NAUX*NAUX. Null channels mean zero. gradient_count=3*Natom. Optional resources is
 * initialized; orbital and auxiliary systems share physical atoms.
 * @outputs Writes atom/xyz gradient excluding non-DF terms and optional resource evidence.
 * schedule=0 threads or 1 serial; maximum_tile_elements=0 chooses automatic tiling.
 * @errors Validation, capacity and backend failures preserve caller gradient; resources may be
 * zeroed before backend failure. maximum_bytes independently bounds host/device staging; no CPU
 * fallback.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Gradient is +dE/dR in atomic units; energy-consistent weights yield Hartree/Bohr.
 * Counts are elements, capacity fields bytes.
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_df_gradient_cuda(
    generativeqc_context* context, const generativeqc_system* orbital,
    const generativeqc_system* auxiliary, const double* bar_a, size_t count_a, const double* bar_m,
    size_t count_m, unsigned schedule, size_t maximum_bytes, size_t maximum_tile_elements,
    double* gradient, size_t gradient_count, generativeqc_df_gradient_resources* resources);

/** Attach or clear an external electrostatic-embedding environment on a system. */
/** @native-contract generativeqc_system_set_external_electrostatics_v1
 * @behavior Copy validated external point charges and optional periodic Mulliken
 * embedding arrays onto an existing orbital system handle, or clear them when
 * descriptor is NULL.
 * @inputs context and system are required; system must be an orbital handle
 * (not a density-fitting auxiliary handle). When descriptor is non-NULL,
 * initialize struct_size to sizeof(generativeqc_external_electrostatics_descriptor_v1)
 * and abi_version to GENERATIVEQC_ABI_VERSION. Point coordinates must not coincide
 * with QM atoms; periodic_image_response_hartree must be symmetric when provided.
 * @outputs Replaces system's external electrostatics only after full validation succeeds.
 * @errors INVALID_ARGUMENT for invalid pointers, nonfinite values, coincident point
 * charges, asymmetric image response, or auxiliary system handles; ABI_MISMATCH for
 * incompatible versioned descriptors. Failed calls leave system unchanged.
 * @lifetime Copies all arrays into system-owned storage; caller buffers may be released
 * immediately after return. Systems already prepared into calculations retain their
 * copied data and are unaffected.
 * @execution Synchronous; serialize with all other operations on context and system.
 * @units Coordinates are Bohr, charges are elementary charge e, periodic shifts and
 * image-response matrices are Hartree (and Hartree/e^2 respectively).
 */
GENERATIVEQC_API generativeqc_status generativeqc_system_set_external_electrostatics_v1(
    generativeqc_context* context, generativeqc_system* system,
    const generativeqc_external_electrostatics_descriptor_v1* descriptor);

#endif
