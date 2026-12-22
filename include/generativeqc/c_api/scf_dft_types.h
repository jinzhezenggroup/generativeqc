#ifndef GENERATIVEQC_C_API_SCF_DFT_TYPES_H
#define GENERATIVEQC_C_API_SCF_DFT_TYPES_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error \
    "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/scf_dft_types.h> directly."
#endif

/* Context, system, KS/XC, initial-guess, correlation, and precision descriptors. */

typedef struct generativeqc_context_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t device_id;
  generativeqc_backend backend;
} generativeqc_context_descriptor;

typedef struct generativeqc_atom {
  int32_t atomic_number;
  double x;
  double y;
  double z;
} generativeqc_atom;

/** Named AOT basis input. name/checksum are byte-counted without a required NUL.
 * expected_pack_checksum is optional (count0), or the canonical JSON SHA256
 * (count64). Query reads atom identities, not coordinates. Expansion admission
 * covers only detached raw basis buffers, not complete normalized system memory. */
typedef struct generativeqc_builtin_basis_descriptor_v1 {
  uint32_t struct_size, abi_version;
  const char* name;
  uint64_t name_count;
  const generativeqc_atom* atoms;
  uint64_t atom_count;
  generativeqc_basis_representation representation;
  int32_t charge;
  uint32_t multiplicity, reserved;
  uint64_t maximum_expansion_bytes;
  const char* expected_pack_checksum;
  uint64_t expected_pack_checksum_count;
} generativeqc_builtin_basis_descriptor_v1;

/** Query publication. Names/checksum borrow immutable loaded-library storage. */
typedef struct generativeqc_builtin_basis_capacity_v1 {
  uint32_t struct_size, abi_version;
  uint64_t shell_count, primitive_count, ao_count, expansion_bytes;
  const char* canonical_name;
  const char* pack_checksum;
} generativeqc_builtin_basis_capacity_v1;

typedef struct generativeqc_primitive {
  double exponent;
  double coefficient;
} generativeqc_primitive;

typedef struct generativeqc_shell {
  uint32_t atom_index;
  uint32_t angular_momentum;
  uint32_t primitive_offset;
  uint32_t primitive_count;
} generativeqc_shell;

typedef struct generativeqc_system_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_atom* atoms;
  uint32_t atom_count;
  const generativeqc_shell* shells;
  uint32_t shell_count;
  const generativeqc_primitive* primitives;
  uint32_t primitive_count;
  int32_t charge;
  uint32_t multiplicity;
  /** Optional in older ABI-0 descriptors; absent fields imply Cartesian. */
  generativeqc_basis_representation basis_representation;
} generativeqc_system_descriptor;

/** 3-D periodic simulation cell wrapping a standard system descriptor.
 * Direct lattice rows (a, b, c) are stored row-major in Bohr and must be
 * finite, right-handed, and nonsingular. Periodic flags use 0/1; currently
 * only full 3-D periodicity {1, 1, 1} is admitted. reserved must be zero. */
typedef struct generativeqc_periodic_system_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_system_descriptor* system;
  double lattice[9];
  uint8_t pbc[3];
  uint8_t reserved[5];
} generativeqc_periodic_system_descriptor_v1;

/** Decomposed periodic Gamma-point GFN2-xTB energy diagnostic (Hartree). */
typedef struct generativeqc_gfn2_periodic_energy_diagnostic_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t available;
  uint32_t reserved;
  double total_energy;
  double core_energy;
  double es2_energy;
  double es3_energy;
  double aes2_energy;
  double spin_energy;
  double d4_two_body_energy;
  double d4_atm_energy;
  double repulsion_energy;
  double entropy_energy;
  double internal_energy;
  double ewald_alpha_es2;
  double ewald_alpha_aes2;
} generativeqc_gfn2_periodic_energy_diagnostic_v1;

/** Periodic 3x3 Cauchy stress tensor output (Hartree / Bohr^3, row-major).
 * Follows sigma_{ab} = (1 / V) * dE / d(epsilon_{ab}) under homogeneous strain
 * A' = A * (I + eps^T), so positive tensile strain increasing energy gives
 * positive stress and hydrostatic pressure is P = -Tr(sigma) / 3. */
typedef struct generativeqc_periodic_stress_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  double stress[9];
} generativeqc_periodic_stress_v1;

/** Periodic electronic occupation / metallic smearing scheme selector. */
typedef uint32_t generativeqc_periodic_occupation_scheme;
enum {
  GENERATIVEQC_PERIODIC_OCCUPATION_FIXED = 0,
  GENERATIVEQC_PERIODIC_OCCUPATION_FERMI_DIRAC = 1,
  GENERATIVEQC_PERIODIC_OCCUPATION_GAUSSIAN = 2,
  GENERATIVEQC_PERIODIC_OCCUPATION_METHFESSEL_PAXTON = 3,
};

/** Converged smeared periodic occupation thermodynamics (Hartree).
 * free_energy_eh == internal_energy_eh + entropy_energy_eh is the variational
 * Mermin free energy differentiated by analytic periodic forces and stress. */
typedef struct generativeqc_periodic_occupation_diagnostic_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t available;
  uint32_t scheme;
  double smearing_width_eh;
  double fermi_level_eh;
  double entropy_energy_eh;
  double internal_energy_eh;
  double free_energy_eh;
} generativeqc_periodic_occupation_diagnostic_v1;

/** Non-SCF periodic band-structure evaluation output descriptor.
 * Initialize struct_size and abi_version before calling
 * generativeqc_calculation_eval_periodic_bands_v1. Set band_capacity == 0 to
 * query the upper-bound band_count and atom_count without evaluating bands.
 * Otherwise supply eigenvalues [kpoint_count * band_capacity] (Hartree) and
 * optional atom_projections [kpoint_count * band_capacity * atom_count]
 * (dimensionless Mulliken weights summing to 1.0 per band). reserved must be 0. */
typedef struct generativeqc_periodic_band_output_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t band_count;
  uint32_t atom_count;
  uint32_t band_capacity;
  uint32_t reserved;
  double* eigenvalues;
  double* atom_projections;
} generativeqc_periodic_band_output_v1;

/** One semilocal XC component from the compiler-owned KS execution plan. */
typedef struct generativeqc_ks_semilocal_component {
  /** Stable compiler component identifier such as GGA_X_PBE. */
  const char* component_id;
  /** Physical coefficient carried by MethodIR. */
  double coefficient;
} generativeqc_ks_semilocal_component;

/** Exact-exchange operator carried by one KS execution-plan contribution. */
typedef int32_t generativeqc_ks_exchange_operator;
enum {
  GENERATIVEQC_KS_EXCHANGE_FULL_RANGE = 1,
  GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE = 2,
  GENERATIVEQC_KS_EXCHANGE_LONG_RANGE = 3,
};

typedef struct generativeqc_ks_exchange_term {
  generativeqc_ks_exchange_operator operator_kind;
  /** Physical exact-exchange fraction. */
  double coefficient;
  /** Range parameter in bohr^-1; zero for full-range exchange. */
  double omega;
  /** Spin-convention-resolved coefficient applied to the native K build. */
  double fock_coefficient;
} generativeqc_ks_exchange_term;

/** Current compiler-to-native KS execution plan.
 *
 * This is intentionally a breaking, single-layout ABI: MethodIR is lowered once
 * into semantic primitive arrays instead of accumulating method-specific v2/v3/...
 * suffixes. Native preparation copies every pointee before returning.
 */
typedef struct generativeqc_ks_options {
  uint32_t struct_size;
  uint32_t abi_version;
  /** Exact compiler-owned numerical-domain identity. */
  const char* scf_domain;
  /** Grid contract version. Version 1 is the deterministic reference
   * prescription with unit-radius fallback. Version 2 is a fully resolved
   * production prescription with sourced element radii. Version 3 requires
   * explicit element radii and uses radial-v1 angular pruning: for radial rank
   * u=(index+1/2)/radial_points, full orders on [1/3,3/4], half outside,
   * quarter for u<1/5 or u>6/7,
   * with orders rounded up and at least three azimuth points. Its maximum
   * angular orders are 128 polar and 512 azimuth. No density pruning is implied. */
  uint32_t grid_version;
  uint32_t radial_points;
  uint32_t angular_polar;
  uint32_t angular_azimuth;
  uint32_t partition_iterations;
  double coincident_tolerance;
  /** Zero requests native automatic SCF tiling; a positive value is explicit.
   * An omitted force tile is resolved independently during preparation. */
  uint64_t tile_points;
  /** Radii [0..118] in Bohr, indexed by atomic number; slot zero is unused. */
  const double* element_radii;
  uint32_t element_radius_count;
  generativeqc_xc_execution_schedule xc_execution_schedule;
  /** 1 for RKS and 2 for UKS, copied directly from MethodIR. */
  uint32_t spin_channels;
  const generativeqc_ks_semilocal_component* semilocal_components;
  uint32_t semilocal_component_count;
  /** Semilocal range parameter in bohr^-1, or zero when absent. */
  double semilocal_range_omega;
  const generativeqc_ks_exchange_term* exchange_terms;
  uint32_t exchange_term_count;
  /** 0/1 optional MethodIR NonlocalCorrelation contribution. */
  uint32_t has_nonlocal_correlation;
  generativeqc_nonlocal_variant nonlocal_variant;
  double nonlocal_b;
  double nonlocal_c;
  double nonlocal_coefficient;
  uint64_t nonlocal_maximum_bytes;
  /** Optional CUDA stationary-force grid tile bound in [1,4096]. Zero inherits an
   * explicit tile_points, or requests automatic force tiling with automatic SCF.
   * This changes force scheduling only: SCF, quadrature and precision are
   * unchanged. The complete force arena and nonlocal budget still apply. */
  uint64_t force_tile_points;
} generativeqc_ks_options;

/** Explicit full-range exchange execution provider, independent of MethodIR. */
typedef int32_t generativeqc_ks_exchange_provider;
enum {
  GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT = 0,
  /** CUDA FP64 PBE0/B3LYP, RI-J and version-1 full-range COSX K. */
  GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1 = 1,
};

/** Size-tagged explicit exchange policy. Set base.struct_size to sizeof this
 * descriptor and reserved to zero. COSX-v1 requires explicit CUDA RI-J. Its
 * independent grid is reference-v1 (6 radial, 4 polar, 8 azimuth nodes,
 * 3 Becke iterations, 1e-12 Bohr coincidence tolerance, unit radii). K is
 * symmetrized, overlap-unfitted and unscreened. This is not an AUTO policy. */
typedef struct generativeqc_ks_exchange_provider_options {
  generativeqc_ks_options base;
  generativeqc_ks_exchange_provider exchange_provider;
  uint32_t reserved;
} generativeqc_ks_exchange_provider_options;

/** Size-tagged execution allowances for KS preparation. base.struct_size is
 * sizeof(generativeqc_ks_precision_options); base.abi_version is unchanged.
 * Zero allowances retain strict FP64 execution. Nonzero finite, nonnegative
 * allowances request the existing context-qualified application-precision
 * policy, not a method/property capability or a force-error guarantee. */
typedef struct generativeqc_ks_precision_options {
  generativeqc_ks_options base;
  double energy;
  double maximum_force;
  double rms_force;
} generativeqc_ks_precision_options;

/** Independently prescribed nonlocal-correlation quadrature. Set
 * base.base.struct_size to sizeof(generativeqc_ks_nonlocal_grid_options),
 * version to 1 and reserved to zero. grid must point to an ordinary
 * generativeqc_ks_options with its own complete size/ABI tags. Preparation
 * copies the grid and its radii before returning; callers retain ownership.
 * Named preparation supplies the nested scientific domain and consumes only
 * quadrature controls. Explicit compositions must supply the same scf_domain
 * as the primary descriptor. The prepared model owns the scientific nonlocal
 * term; a nonlocal grid on a model without that term is rejected.
 * Zero precision allowances preserve the strict-FP64 policy. */
typedef struct generativeqc_ks_nonlocal_grid_options {
  generativeqc_ks_precision_options base;
  uint32_t version;
  uint32_t reserved;
  const generativeqc_ks_options* grid;
} generativeqc_ks_nonlocal_grid_options;

/** Exact allowance for transient CPU RKS AO grid residency. The base size is
 * sizeof(generativeqc_ks_cpu_ao_cache_options). Zero selects streaming. An
 * absent nonlocal grid must have a zero version and reserved field. */
typedef struct generativeqc_ks_cpu_ao_cache_options {
  generativeqc_ks_nonlocal_grid_options base;
  uint64_t ao_cache_bytes;
} generativeqc_ks_cpu_ao_cache_options;

/** @native-contract generativeqc_ks_nonlocal_grid_version_v1
 * @behavior Query support for the size-tagged independent nonlocal grid descriptor.
 * @outputs Returns 1; this is transport support, not scientific force admission.
 * @execution Pure synchronous query; no allocation or device initialization.
 */
GENERATIVEQC_API uint32_t generativeqc_ks_nonlocal_grid_version_v1(void);

/** Select a complete build-time MethodIR program, including geometry-only
 * dispersion. Strings are NUL-terminated and borrowed through preparation.
 * identity may be NULL; otherwise it must match the exact 64-character MethodIR
 * digest. A positive dispersion budget is required by corrected programs. For
 * batches it bounds the aggregate correction owners, divided equally per item.
 * Set struct_size to sizeof this descriptor. The v1 entry points also accept
 * earlier prefixes ending at dispersion_maximum_bytes, cpu_packed_eri_maximum_bytes,
 * reserved, or host_resources; omitted fields are zero. */
typedef struct generativeqc_named_ks_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const char* name;
  const char* identity;
  uint64_t dispersion_maximum_bytes;
  /** Optional aggregate CPU exact packed ERI value storage. Zero preserves
   * the ordinary source. A positive budget requires full-range FP64 CPU
   * values and a real-spherical s/p/d/f basis; no dense retry on refusal. */
  uint64_t cpu_packed_eri_maximum_bytes;
  /** Effective modeled host limit in bytes, after reserve and headroom.
   * Applied to actual CPU FP64 semilocal DF-J systems before preparation.
   * This is not an allocator-wide or process-RSS cap. */
  uint64_t cpu_df_host_maximum_bytes;
  /** ENERGY or ENERGY|FORCES freezes the admitted replay property set.
   * Zero disables host admission and requires a zero maximum. */
  generativeqc_property_flags cpu_df_host_properties;
  uint32_t reserved;
  /** Optional shared reservation for the same modeled capacity. Requires a
   * nonzero admitted property mask. Borrowed only during preparation. */
  const generativeqc_host_resources* host_resources;
  /** Optional aggregate FP64 shell-direct ERI cache. Zero preserves the default
   * source. Positive values opt into screened full-range CPU KS through f
   * (Cartesian or spherical); uncached shell quartets are recomputed. Excludes
   * packed ERIs and explicit host admission. This caps cached values, not RSS. */
  uint64_t cpu_shell_eri_cache_maximum_bytes;
} generativeqc_named_ks_descriptor;

/** Current KS execution-plan ABI schema. No legacy prefix layouts are accepted. */
/** @native-contract generativeqc_ks_options_version
 * @behavior Return the KS options schema version (currently 1).
 * @outputs Returns a scalar version, not a capability guarantee or an owned resource.
 * @execution Pure synchronous query; no context, allocation, or device initialization is
 * required.
 */
GENERATIVEQC_API uint32_t generativeqc_ks_options_version(void);

/** Cold-start provider or positively discovered automatic execution policy. */
typedef int32_t generativeqc_initial_guess_kind;
enum {
  GENERATIVEQC_INITIAL_GUESS_HF = 1,
  GENERATIVEQC_INITIAL_GUESS_LDA = 2,
  GENERATIVEQC_INITIAL_GUESS_MINAO = 3,
  GENERATIVEQC_INITIAL_GUESS_AUTO_CPU = 4,
  GENERATIVEQC_INITIAL_GUESS_HUCKEL = 5,
  GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU = 6
};

/** Bounded cold-start policy. AUTO_CPU resolves MINAO or Hcore independently
 * for each CPU HF/KS system; discover its capability before requesting it.
 * Unsupported MINAO systems retain Hcore without weakening target admission.
 * AUTO_HUCKEL_CPU similarly resolves Huckel or Hcore per CPU exact/DF system.
 * Explicit HF/LDA/MINAO/Huckel choices never silently change provider.
 * HF/LDA retain their CPU FP64,
 * all-electron restricted exact energy-only domain. MINAO is a zero-Fock
 * occupied-ANO projection qualified for all-electron restricted H-Ar targets;
 * it may seed CUDA exact KS and force endpoints. Zero-valued controls select
 * 32 iterations, DIIS 8, tolerances 1e-6/1e-4 and a per-provider byte limit
 * (checked topology capacity for MINAO/Huckel, 256 MiB for HF/LDA). LDA uses an
 * independent v1 coarse grid (defaults 8/6/12); HF/MINAO/Huckel have no grid.
 * Huckel uses native CPU spherical-average atomic RHF and the updated GWH
 * rule, and additionally supports restricted CUDA RHF and CPU/CUDA DF HF/KS.
 * This changes only the cold density, never the target's fitted Hamiltonian.
 * Identical atomic basis problems
 * are reused within preparation; all atomic work is charged to the endpoint.
 * maximum_numeric_bytes bounds preliminary numeric payloads, excluding object
 * headers/allocator/runtime overhead and the retained target owner. Compose
 * both owners through ResourceBudget for a whole-endpoint host capacity bound.
 */
typedef struct generativeqc_initial_guess_options {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_initial_guess_kind kind;
  uint32_t max_iterations;
  uint32_t diis_history;
  double energy_tolerance;
  double density_tolerance;
  uint64_t maximum_numeric_bytes;
  uint32_t radial_points;
  uint32_t angular_polar;
  uint32_t angular_azimuth;
} generativeqc_initial_guess_options;

/** 0 disabled, 1 existing-density bypass, 2 used, 3 preparation failure,
 * 4 preparation budget skipped, 5 seeded target failed and core was retried.
 * Target convergence remains reported by the ordinary result descriptor. */
typedef struct generativeqc_initial_guess_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t requested_kind;
  uint32_t outcome;
  uint32_t preliminary_iterations;
  uint64_t preliminary_fock_builds;
  uint32_t target_attempts;
  uint32_t discarded_target_iterations;
  uint64_t discarded_target_fock_builds;
  uint64_t preparation_numeric_capacity;
  double preparation_seconds;
  /** 0 when an exception prevented counting a discarded attempt completely. */
  uint32_t work_counters_complete;
} generativeqc_initial_guess_diagnostic;

/** @native-contract generativeqc_initial_guess_options_version
 * @behavior Return the initial-guess options schema version (currently 1).
 * @outputs Returns a scalar version, not a capability guarantee or an owned resource.
 * @execution Pure synchronous query; no context, allocation, or device initialization is
 * required.
 */
GENERATIVEQC_API uint32_t generativeqc_initial_guess_options_version(void);
/** Additive provider capabilities, independent of the options-struct schema.
 * A provider bit does not waive its backend, spin, basis or resource admission.
 * Older libraries may omit this query, including schema-1 HF/LDA-only builds.
 * Callers must ignore unknown bits and require positive provider support before
 * automatically selecting a guess. The query does not allocate or initialize
 * a device. */
enum {
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HF = 1U << 0,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_LDA = 1U << 1,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_MINAO = 1U << 2,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_CPU = 1U << 3,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL = 1U << 4,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_CUDA_RHF = 1U << 5,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_DF = 1U << 6,
  GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_HUCKEL_CPU = 1U << 7
};
/** @native-contract generativeqc_initial_guess_capabilities_v1
 * @behavior Return additive provider, target-domain, and CPU automatic-policy capability bits.
 * @outputs Ignore unknown bits. A positive bit does not waive the provider-specific backend,
 * spin, basis, derivative, and resource admission checks documented with
 * generativeqc_initial_guess_options.
 * @execution Synchronous, context-free discovery; no device initialization or allocation.
 */
GENERATIVEQC_API uint32_t generativeqc_initial_guess_capabilities_v1(void);

/** Shape-only request for the version-1 automatic cold-start policy.
 * restricted describes the requested scientific spin model, not the transport
 * carrier ID. has_ecp covers both removed core electrons and ECP terms.
 * NULL atomic_numbers with atom_count=0 queries model admission only; a
 * nonempty list additionally queries the element domain. This does not inspect
 * coordinates, basis coefficients, density, or the preparation memory budget.
 */
typedef struct generativeqc_initial_guess_auto_policy {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_method method;
  generativeqc_backend backend;
  generativeqc_precision_mode precision_mode;
  generativeqc_density_fitting_mode density_fitting_mode;
  uint32_t restricted;
  uint32_t has_ecp;
  const int32_t* atomic_numbers;
  size_t atom_count;
} generativeqc_initial_guess_auto_policy;

/** @native-contract generativeqc_initial_guess_auto_kind_v1
 * @behavior Resolve automatic MINAO eligibility using the native admission policy.
 * @inputs request carries the current struct_size/abi_version, a registered method, CPU or
 * CUDA backend, valid precision and density-fitting modes, Boolean restricted/has_ecp,
 * and either a nonempty atomic-number list (1..118) or NULL with atom_count=0.
 * @outputs On SUCCESS, writes GENERATIVEQC_INITIAL_GUESS_MINAO or zero (Hcore). Model-only
 * admission is not a complete system or execution capability. Explicit initial-guess choices
 * do not use this query; preparation retains its singlet, basis, density, and budget gates.
 * @lifetime Borrows the request and atomic_numbers for this call only; retains nothing.
 * @errors Invalid requests return INVALID_ARGUMENT, descriptor version/size mismatches return
 * ABI_MISMATCH, and unknown methods return NOT_IMPLEMENTED. Preserves output on failure.
 * @execution Synchronous, allocation-free discovery. No context, device initialization,
 * compiler, Python interpreter, or scientific integral evaluation is required.
 */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_auto_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* resolved_kind);

/** @native-contract generativeqc_initial_guess_auto_system_kind_v1
 * @behavior Resolve automatic MINAO or Hcore for one system, including its population.
 * @inputs request has the same contract as generativeqc_initial_guess_auto_kind_v1 but
 * requires a nonempty atomic-number list. electron_count is nonnegative and multiplicity
 * is positive. Neither coordinates nor a prepared scientific owner are required.
 * @outputs On SUCCESS, writes MINAO only for an eligible positive even-electron singlet,
 * otherwise zero (Hcore). This shape query does not waive seed-budget or density gates.
 * @lifetime Borrows the request and atomic_numbers for this call only; retains nothing.
 * @errors Uses the model query's status codes; invalid populations return INVALID_ARGUMENT.
 * Preserves output on failure, including an empty system request.
 * @execution Synchronous, allocation-free, context-free discovery; no device or science work.
 */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_auto_system_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, int64_t electron_count,
    uint32_t multiplicity, uint32_t* resolved_kind);

/** @native-contract generativeqc_initial_guess_auto_kind_v2
 * @behavior Resolve the guarded native Modified Huckel default without changing the v1 policy.
 * @inputs Uses the same request and validation contract as generativeqc_initial_guess_auto_kind_v1.
 * @outputs On SUCCESS, writes HUCKEL for FP64 all-electron restricted CPU/CUDA HF/KS,
 * including density fitting, or zero (Hcore). Model-only admission does not waive basis,
 * population, preparation-budget, or density gates. HF requires the RHF method.
 * @lifetime Borrows the request and atomic_numbers for this call only; retains nothing.
 * @errors Uses the v1 model query status codes and preserves output on failure.
 * @execution Synchronous, allocation-free discovery; no context, device, or scientific work.
 */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_auto_kind_v2(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* resolved_kind);

/** @native-contract generativeqc_initial_guess_default_kind_v1
 * @behavior Select the native automatic cold-start descriptor for a model, preferring
 * HUCKEL over MINAO when supported. Does not alter explicitly supplied descriptors.
 * @inputs Same model facts as generativeqc_initial_guess_auto_kind_v1, but atomic_numbers
 * must be NULL and atom_count zero. Precision describes the seed, not target arithmetic.
 * @outputs On SUCCESS, writes a kind suitable for initial_guess_options.kind: AUTO_HUCKEL_CPU
 * or AUTO_CPU on CPU, HUCKEL or MINAO on CUDA, or zero for a core-density start. CPU automatic
 * kinds still require native per-system admission. CUDA callers must use the corresponding
 * system policy query before installing a nonzero kind to retain automatic fallback.
 * @lifetime Borrows the request for the call; retains no storage.
 * @errors Uses the v1 model query status codes, rejects atom lists, and preserves output on
 * failure.
 * @execution Synchronous, allocation-free and context-free; performs no scientific or device work.
 */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_default_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* descriptor_kind);

/** @native-contract generativeqc_initial_guess_auto_system_kind_v2
 * @behavior Resolve automatic Huckel or Hcore for one system, including its population.
 * @inputs Uses the v1 system query request and population validation contract.
 * @outputs On SUCCESS, writes HUCKEL only for an eligible positive even-electron singlet,
 * otherwise zero (Hcore). This shape query does not waive seed-budget or density gates.
 * @lifetime Borrows the request and atomic_numbers for this call only; retains nothing.
 * @errors Uses the v1 system query status codes and preserves output on failure.
 * @execution Synchronous, allocation-free, context-free discovery; no device or science work.
 */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_auto_system_kind_v2(
    const generativeqc_initial_guess_auto_policy* request, int64_t electron_count,
    uint32_t multiplicity, uint32_t* resolved_kind);

/** @native-contract generativeqc_calculation_get_initial_guess_diagnostic
 * @behavior Read the most recently retained preliminary-guess outcome.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability.
 * @outputs Copies requested kind, outcome, preliminary/discarded work counters, capacity and
 * timing; target convergence remains in the ordinary result.
 * @errors NOT_IMPLEMENTED means no retained preliminary-guess record; invalid owner/index or
 * ABI mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Capacity is bytes and preparation_seconds is seconds; work counters are counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_get_initial_guess_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_initial_guess_diagnostic* out);
/** @native-contract generativeqc_batch_get_initial_guess_diagnostic
 * @behavior Read the most recently retained preliminary-guess outcome.
 * @inputs Initialize every supplied versioned descriptor with sizeof(its complete type) and
 * GENERATIVEQC_ABI_VERSION; zero-initialize other fields before assigning options. NULL out
 * probes availability. index is the zero-based original input index, not a bucket index.
 * @outputs Copies requested kind, outcome, preliminary/discarded work counters, capacity and
 * timing; target convergence remains in the ordinary result.
 * @errors NOT_IMPLEMENTED means no retained preliminary-guess record; invalid owner/index or
 * ABI mismatch leaves output unchanged.
 * @lifetime All input/output buffers are borrowed only for this call; successful copies belong
 * to the caller. Keep the owner and its context alive throughout the call.
 * @execution Synchronous; serialize calls involving the same owner/context, including queries
 * and destruction. No concurrent execute/query or destroy/use is supported.
 * @units Capacity is bytes and preparation_seconds is seconds; work counters are counts.
 */
GENERATIVEQC_API generativeqc_status generativeqc_batch_get_initial_guess_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_initial_guess_diagnostic* out);

/** Current method preparation descriptor. Callers must provide this complete layout. */
typedef struct generativeqc_method_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_method method;
  uint32_t max_iterations;
  uint32_t diis_history;
  double energy_tolerance;
  double density_tolerance;
  double screening_tolerance;
  /** Density-fitting execution mode. */
  generativeqc_density_fitting_mode density_fitting_mode;
  /** Optional prepared system carrying the auxiliary-basis shell topology. */
  const generativeqc_system* density_fitting_auxiliary_basis;
  /** Relative eigenvalue threshold used for the auxiliary metric. */
  double density_fitting_relative_threshold;
  /** Planner budget in bytes. Positive values are hard upper bounds; zero
   * selects the workload/device-aware resource policy. */
  uint64_t density_fitting_memory_budget_bytes;
  /** Floating-point execution policy. FP64 keeps the strict double-precision
   * route; \p auto enables the qualified lower-precision route. */
  generativeqc_precision_mode precision_mode;
  /** Optional combined numeric capacity for correlated reference/energy phases.
   * Zero selects 256 MiB; this is not a process-RSS or CUDA-context bound. */
  uint64_t correlation_memory_budget_bytes;
  /** Positive MP2 absolute denominator threshold in Hartree; zero uses 1e-10. */
  double mp2_denominator_threshold;
  /** Optional KS snapshot. NULL preserves the method's built-in model.
   * The descriptor and pointees need only outlive the prepare call. */
  const generativeqc_ks_options* ks_options;
  /** Restricted/unrestricted CCSD controls. Zero selects the documented default except
   * ccsd_diis_history=0, which explicitly disables DIIS. */
  uint32_t ccsd_max_iterations;
  uint32_t ccsd_diis_history;
  double ccsd_energy_tolerance;
  double ccsd_residual_tolerance;
  double ccsd_denominator_threshold;
  double ccsd_damping;
  double ccsd_level_shift;
  /** Frozen occupied orbitals are not implemented for the native CCSD owners.
   * Zero means all occupied orbitals are correlated. */
  uint32_t ccsd_frozen_core;
  /** Optional execution-only cold-start policy. Pointee is copied at preparation.
   * Existing explicit/imported/retained density always takes precedence. */
  const generativeqc_initial_guess_options* initial_guess;
} generativeqc_method_descriptor;

/**
 * Read-only record of how the requested precision policy resolved. Populated by
 * \p generativeqc_calculation_get_precision_provenance after a prepared run; callers
 * that predate this field never see it because the out-parameter is optional.
 */
typedef struct generativeqc_precision_provenance {
  uint32_t struct_size;
  uint32_t abi_version;
  /** Policy version the resolver honored. */
  uint32_t policy_version;
  /** Requested mode (\p generativeqc_precision_mode). */
  int32_t requested_mode;
  /** Effective Fock precision: 64 for FP64, 32 when a mixed route is active. */
  uint32_t effective_bits;
  /** Tile threshold for \p auto; zero when the mixed route is not active. */
  double mixed_precision_fock_threshold;
  /** The strict FP64 target refinement ran at the end of the run. */
  int32_t strict_refinement_applied;
  /**
   * Accumulated FP32 Fock rounding the \p auto admission budget certified, or
   * zero when the cutoff was uncertified (explicit diagnostic override) or the
   * mixed route did not run. A zero threshold with a zero reserved error means
   * the FP64 operator was kept because no cutoff fit the requested accuracy.
   */
  double mixed_precision_reserved_error;
  /**
   * FP64 target-precision iterations executed after the mixed iterative stage.
   * Zero when the mixed route did not run; the reported \p iterations count
   * includes these refinement iterations.
   */
  int32_t refinement_iterations;
  /** Mixed-stage Fock/operator applications actually executed for this item. */
  uint64_t mixed_stage_fock_builds;
  /** Strict-FP64 SCF-stage Fock/operator applications actually executed. */
  uint64_t strict_stage_fock_builds;
  /** Additional strict physical-Fock builds after SCF convergence. */
  uint64_t post_scf_fock_builds;
  /** Whole-execution provider retries before the returned attempt. */
  uint64_t execution_retries;
  /** Certified mixed-capable work census used by per-item admission. */
  uint64_t mixed_admission_census;
  /** Exact final physical-residual audits executed for this item. */
  uint64_t final_residual_audits;
  /** Final-Fock operator applications skipped by retained-state reuse. */
  uint64_t skipped_final_fock_builds;
  /** Nonzero only when the operator-work counters above are fully instrumented.
   * Numerical failures can leave partially executed stages uncounted; their
   * counters are not certified by this flag. */
  uint32_t operator_work_counters_valid;
} generativeqc_precision_provenance;

/** Read-only #990 incremental Direct-J/K work record for one completed SCF item. */
typedef struct generativeqc_incremental_direct_jk_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t policy_version;
  int32_t requested;
  int32_t active;
  int32_t quartet_work_counters_valid;
  uint64_t anchor_full_builds;
  uint64_t delta_builds;
  uint64_t periodic_rebuilds;
  uint64_t bypass_full_builds;
  uint64_t post_scf_full_builds;
  uint64_t anchor_updates;
  double max_abs_delta_density;
  uint64_t full_candidate_shell_quartets;
  uint64_t full_rejected_shell_quartets;
  uint64_t full_admitted_shell_quartets;
  uint64_t full_admitted_quartet_tiles;
  uint64_t delta_candidate_shell_quartets;
  uint64_t delta_rejected_shell_quartets;
  uint64_t delta_admitted_shell_quartets;
  uint64_t delta_admitted_quartet_tiles;
} generativeqc_incremental_direct_jk_diagnostic;

/** Version of the separate, variable-length precision-work query. */
#define GENERATIVEQC_PRECISION_WORK_DETAIL_VERSION 1u

typedef int32_t generativeqc_precision_work_event_kind;
enum {
  GENERATIVEQC_PRECISION_EVENT_MIXED_FOCK = 1,
  GENERATIVEQC_PRECISION_EVENT_STRICT_FOCK = 2,
  GENERATIVEQC_PRECISION_EVENT_POST_SCF_FOCK = 3,
  GENERATIVEQC_PRECISION_EVENT_FINAL_AUDIT = 4,
  GENERATIVEQC_PRECISION_EVENT_RETRY = 5,
  GENERATIVEQC_PRECISION_EVENT_FALLBACK = 6,
  GENERATIVEQC_PRECISION_EVENT_CONVERSION = 7
};

typedef int32_t generativeqc_precision_work_phase;
enum {
  GENERATIVEQC_PRECISION_PHASE_SCF = 1,
  GENERATIVEQC_PRECISION_PHASE_REFINEMENT = 2,
  GENERATIVEQC_PRECISION_PHASE_FINALIZATION = 3,
  GENERATIVEQC_PRECISION_PHASE_RETRY = 4,
  /** Strict warm-anchor work before the first physical SCF iteration. */
  GENERATIVEQC_PRECISION_PHASE_PREPARATION = 5
};

typedef int32_t generativeqc_precision_operator_kind;
enum {
  GENERATIVEQC_PRECISION_OPERATOR_COULOMB_J = 1,
  GENERATIVEQC_PRECISION_OPERATOR_EXCHANGE_K = 2,
  GENERATIVEQC_PRECISION_OPERATOR_XC = 3,
  GENERATIVEQC_PRECISION_OPERATOR_FOCK_ASSEMBLY = 4,
  GENERATIVEQC_PRECISION_OPERATOR_PHYSICAL_RESIDUAL = 5,
  GENERATIVEQC_PRECISION_OPERATOR_EIGENSOLVER = 6,
  GENERATIVEQC_PRECISION_OPERATOR_DENSITY_BUILD = 7,
  GENERATIVEQC_PRECISION_OPERATOR_DIIS = 8,
  GENERATIVEQC_PRECISION_OPERATOR_MATRIX_PRODUCT = 9,
  GENERATIVEQC_PRECISION_OPERATOR_DIAGNOSTICS = 10,
  GENERATIVEQC_PRECISION_OPERATOR_OCCUPATION_STABILIZATION = 11,
  GENERATIVEQC_PRECISION_OPERATOR_COULOMB_RECURRENCE = 12,
  GENERATIVEQC_PRECISION_OPERATOR_EXCHANGE_RECURRENCE = 13,
  GENERATIVEQC_PRECISION_OPERATOR_NONLOCAL_CORRELATION = 14
};

typedef int32_t generativeqc_precision_dtype;
enum {
  GENERATIVEQC_PRECISION_DTYPE_UNKNOWN = 0,
  GENERATIVEQC_PRECISION_DTYPE_FP64 = 1,
  GENERATIVEQC_PRECISION_DTYPE_FP32 = 2,
  GENERATIVEQC_PRECISION_DTYPE_TF32 = 3,
  GENERATIVEQC_PRECISION_DTYPE_FP16 = 4,
  GENERATIVEQC_PRECISION_DTYPE_BF16 = 5
};

typedef int32_t generativeqc_precision_arithmetic_mode;
enum {
  GENERATIVEQC_PRECISION_ARITHMETIC_STRICT = 1,
  GENERATIVEQC_PRECISION_ARITHMETIC_MIXED = 2,
  GENERATIVEQC_PRECISION_ARITHMETIC_TF32 = 3,
  GENERATIVEQC_PRECISION_ARITHMETIC_FP16 = 4,
  GENERATIVEQC_PRECISION_ARITHMETIC_BF16 = 5
};

/** Summary for one execution-owned precision-work record.
 *
 * Query first with NULL row arrays, allocate exactly event_count and
 * operator_count initialized descriptors, then query again. Calls must be
 * serialized with execution. Each event is one observed logical call and has
 * an implicit count of one. Operator counts are logical applications, except
 * recurrence records count the actually evaluated AO-ERI values.
 *
 * owner_id/returned_solve_epoch/returned_state_generation identify native
 * state within the current process; they are not portable scientific labels.
 * complete and operator_inventory_complete remain zero for uninstrumented or
 * partial execution. In particular, aggregate counters are never expanded into
 * a synthetic timeline by this query. */
typedef struct generativeqc_precision_work_detail {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t detail_version;
  int32_t complete;
  int32_t operator_inventory_complete;
  uint32_t event_count;
  uint32_t operator_count;
  uint64_t conversion_count;
  uint64_t fallback_count;
  uint64_t owner_id;
  uint64_t returned_solve_epoch;
  uint64_t returned_state_generation;
} generativeqc_precision_work_detail;

typedef struct generativeqc_precision_work_event {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_precision_work_event_kind kind;
  generativeqc_precision_work_phase phase;
  uint64_t sequence;
  uint32_t iteration;
  uint64_t owner_id;
  uint64_t solve_epoch;
  uint64_t state_generation;
} generativeqc_precision_work_event;

typedef struct generativeqc_precision_operator_record {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_precision_operator_kind kind;
  generativeqc_precision_dtype storage_dtype;
  generativeqc_precision_dtype compute_dtype;
  generativeqc_precision_dtype accumulation_dtype;
  generativeqc_precision_dtype reduction_dtype;
  generativeqc_precision_arithmetic_mode arithmetic_mode;
  uint64_t count;
} generativeqc_precision_operator_record;

typedef struct generativeqc_correlation_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  double reference_energy;
  double opposite_spin_energy;
  double same_spin_energy;
  double minimum_absolute_denominator;
  double reference_residual;
  uint64_t numeric_capacity_bytes;
  uint64_t energy_tile_count;
  /** Actual MO transfer staging; not an assertion that the whole method is resident. */
  int32_t mo_host_staging;
  uint64_t correlation_owned_device_bytes;
  uint64_t correlation_provider_retained_bytes;
  uint64_t mo_transfer_bytes;
  double host_to_device_ms;
  double device_to_host_ms;
  double transform_library_ms;
  double tensor_kernel_ms;
  char equation_hash[65];
  /** Completed canonical orbital-response solve; zero for energy-only runs. */
  uint64_t response_iterations;
  uint64_t response_restarts;
  double response_absolute_residual;
  double response_relative_residual;
  uint64_t response_workspace_bytes;
  /** Peak numeric staging owned by the force derivative contraction. */
  uint64_t derivative_workspace_bytes;
  /** Conservative simultaneous endpoint numeric-capacity plan. */
  uint64_t planned_endpoint_peak_bytes;
  /** Observed endpoint peak; zero means measurement is unavailable, not zero usage. */
  uint64_t measured_endpoint_peak_bytes;
  /** Bit 0=response converged, 1=shell-streamed derivative, 2=no global derivative tensors. */
  uint64_t force_provenance_flags;
  char response_operator_hash[65];
  /** Actual high-water payload of GMRES-owned arrays, including its result.
   * Excludes input spans, operator callbacks, other MP2 stages and allocator
   * overhead. Zero when unmeasured; never a complete endpoint measurement.
   */
  uint64_t measured_response_workspace_peak_bytes;
  /** Successful allocation events in the same GMRES ownership domain. */
  uint64_t response_workspace_allocation_count;
  /** Iterative restricted/unrestricted CCSD fields. Zero for other methods. */
  uint64_t ccsd_iterations;
  uint64_t ccsd_diis_restarts;
  double ccsd_correlation_energy;
  double ccsd_energy_change;
  double ccsd_singles_residual_max;
  double ccsd_doubles_residual_max;
  double ccsd_replay_singles_residual_max;
  double ccsd_replay_doubles_residual_max;
  uint64_t ccsd_setup_h2d_bytes;
  uint64_t ccsd_scalar_d2h_bytes;
  uint64_t ccsd_amplitude_d2h_bytes;
  uint64_t ccsd_synchronizations;
  char ccsd_replay_equation_hash[65];
  /** Standard canonical noniterative (T) correction; zero for methods without (T). */
  double ccsd_t_triples_energy;
  /** Virtual triples (RCCSD(T)), scalar tiles (UCCSD(T)), or occupied triples (DF-CCSD(T)). */
  uint64_t ccsd_t_virtual_triples;
  /** Peak temporary numeric workspace owned by the native (T) evaluator. */
  uint64_t ccsd_t_workspace_bytes;
  /** Audited restricted/unrestricted standard-(T) inventory; empty without (T). */
  char ccsd_t_equation_hash[65];
  /** Nonzero only when the successful RHF attempt for this complete correlated
   * endpoint used a compatible caller-retained CUDA executable plan. This is
   * independent of warm-density/reference-state reuse. */
  int32_t reference_execution_plan_reused;
  /** Numeric device bytes retained by that CUDA RHF executable owner while
   * post-HF work runs. Zero for CPU/DF or when no CUDA plan is retained. */
  uint64_t reference_execution_plan_owned_device_bytes;
} generativeqc_correlation_diagnostic;

/** Additive observational native coupled-cluster phase/work record.
 * This descriptor does not alter correlation science or convergence contracts.
 * Nested phases are intentionally not additive: source is contained by provider,
 * while iteration/replay/update/DIIS are contained by solver.
 */
typedef struct generativeqc_cc_performance_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  double reference_seconds;
  double problem_seconds;
  double provider_seconds;
  double source_seconds;
  double solver_seconds;
  double iteration_seconds;
  double replay_seconds;
  double update_seconds;
  double diis_seconds;
  double triples_seconds;
  uint64_t source_scans;
  uint64_t source_reads;
  uint64_t source_values;
  uint64_t transform_fmas;
  uint64_t transform_stages;
  uint64_t mo_blocks;
  uint64_t cuda_transform_calls;
  uint64_t cuda_batch_calls;
  uint64_t iteration_graph_calls;
  uint64_t replay_graph_calls;
  uint64_t update_calls;
  uint64_t generated_error_checks;
  uint64_t diis_gram_calls;
  uint64_t diis_coefficient_calls;
  uint64_t diis_combine_calls;
} generativeqc_cc_performance_diagnostic;

/** Documented converged coupled-cluster singles-amplitude T1 diagnostic.
 *
 * Restricted (`unrestricted == 0`):
 *   correlated_electrons = 2 * n_occ_act (excluding frozen-core orbitals),
 *   t1_norm = ||t1||_F in spatial orbitals,
 *   t1_diagnostic = t1_norm / sqrt(correlated_electrons),
 *   t1_alpha_norm = t1_beta_norm = 0.0.
 *
 * Unrestricted (`unrestricted != 0`):
 *   correlated_electrons = n_alpha_act + n_beta_act (including singly occupied
 *   active electrons and excluding frozen-core orbitals),
 *   t1_alpha_norm = ||t1_alpha||_F, t1_beta_norm = ||t1_beta||_F,
 *   t1_norm = sqrt(t1_alpha_norm^2 + t1_beta_norm^2) in spin orbitals,
 *   t1_diagnostic = t1_norm / sqrt(2 * correlated_electrons).
 *
 * Never published for non-converged CC solves, MP2/UMP2, or N_corr == 0.
 */
typedef struct generativeqc_cc_t1_diagnostic_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t unrestricted;
  uint64_t correlated_electrons;
  double t1_norm;
  double t1_diagnostic;
  double t1_alpha_norm;
  double t1_beta_norm;
} generativeqc_cc_t1_diagnostic_v1;

/** Executable capabilities for one method identifier. */
typedef struct generativeqc_method_capabilities_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_method method;
  generativeqc_method_family family;
  generativeqc_property_flags supported_properties;
  int32_t available;
  int32_t supports_batch;
} generativeqc_method_capabilities_descriptor;

typedef struct generativeqc_result_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  double energy;
  double* forces;
  uint32_t force_count;
  uint32_t iterations;
  double energy_change;
  /** Legacy convergence residual: SCF density-update RMS for mean-field
   * methods; iterative correlated methods may report their own physical
   * residual aggregate here and expose method-specific components separately. */
  double density_rms;
  int32_t converged;
  generativeqc_backend executed_backend;
} generativeqc_result_descriptor;

/** Separate SCF measures, queried without extending existing result layouts. */
typedef struct generativeqc_scf_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  double density_rms;
  /** RMS of physical F D S - S D F evaluated for the reported energy.
   * UKS combines the alpha/beta matrix entries in one RMS. */
  double physical_residual_rms;
} generativeqc_scf_diagnostic;

/** A physical KS iteration before any optional final RKS validation rebuild.
 * An initial energy_change of +infinity means no preceding energy exists.
 * At a later CPU RKS stage's first iteration, energy_change is -1.0 when its
 * within-stage baseline is unavailable. This reserved marker is not a measured
 * difference or convergence evidence; actual nonnegative changes are unaltered.
 * Density change and residual are maxima of the spin RMS values (RKS has one
 * total-density matrix), distinct from the joined-spin legacy result RMS. */
typedef struct generativeqc_ks_iteration {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t iteration;
  int32_t occupation_stabilized;
  double nuclear_energy;
  double one_electron_energy;
  double hartree_energy;
  double xc_energy;
  double energy_change;
  double density_change_max;
  double physical_residual_max;
  double electrons[2];
} generativeqc_ks_iteration;

/** Completed KS state, copied without extending legacy result-array strides.
 * Electron counts are Tr(D_s S), not integrated grid densities. Final terms
 * refer to the returned physical state; xc_energy includes exact exchange for
 * hybrids. CPU RKS's post-loop validation can
 * make them differ from the last iteration. All energies are in Hartree. */
typedef struct generativeqc_ks_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t scf_domain_version;
  uint32_t required_ao_order;
  uint32_t history_count;
  int32_t initial_density_used;
  uint64_t occupations[2];
  uint64_t grid_points;
  uint64_t tile_points;
  uint64_t fock_builds;
  double electrons[2];
  double nuclear_energy;
  double one_electron_energy;
  double hartree_energy;
  double xc_energy;
  double density_change_max;
  double physical_residual_max;
} generativeqc_ks_diagnostic;

/** Narrow target-KS value-provider census. A Coulomb application acts on the
 * total density; exchange applications count executed spin contractions,
 * including a zero-density spin if its K contraction actually runs.
 * Counts include discarded target attempts and final physical-Fock rebuilds,
 * but exclude preliminary-method preparation, integral preparation, derivatives,
 * XC, and other linear algebra. They are not timings or ERI/FLOP counts.
 * complete=0 means unavailable; its zero fields are not zero-work evidence.
 * This does not upgrade precision-work or full operator-inventory completeness.
 */
typedef struct generativeqc_ks_coulomb_exchange_work_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t complete;
  uint64_t coulomb_applications;
  uint64_t exchange_applications;
} generativeqc_ks_coulomb_exchange_work_v1;

/** Cumulative transport performed by one prepared CUDA KS owner.
 *
 * Counts are measured at native copy/synchronization sites rather than
 * inferred from SCF iterations. They include immutable setup, explicit seed
 * uploads, scalar iteration records, changed-geometry warm-density exports,
 * discarded warm attempts, and occupation-control proposals. Routine
 * iteration matrices remain resident and do not contribute matrix D2H bytes.
 * CPU and non-KS owners report this diagnostic as unavailable.
 */
typedef struct generativeqc_ks_transport_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t setup_h2d_bytes;
  uint64_t density_h2d_bytes;
  uint64_t scalar_d2h_bytes;
  uint64_t matrix_d2h_bytes;
  uint64_t synchronizations;
  uint64_t iterations;
  uint64_t occupation_stabilized_proposals;
} generativeqc_ks_transport_diagnostic;

/** Optional sampled-AO geometry preparation and actual solve work. Maps are
 * immutable for one prepared geometry. Discovery time/bytes refer to its setup
 * and must not be counted again on warm solves; xc_evaluations is solve-local.
 * Point/AO counts describe ONE complete XC traversal, including every tile.
 * Numeric resource bounds charge full-capacity discovery, never mean AO counts.
 * These counters are evidence, not energy/force accuracy certificates. */
typedef struct generativeqc_ks_ao_selection_diagnostic_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t requested, selected, tiles, empty_tiles, min_active, max_active, active_sum;
  uint64_t discovery_ao_jet_values, point_ao_visits, point_ao_square_sum;
  uint64_t dense_point_ao_square_sum, discovery_d2h_bytes;
  uint64_t reserved_device_bytes, host_peak_bytes, xc_evaluations;
  double cutoff, discovery_seconds;
} generativeqc_ks_ao_selection_diagnostic_v1;

/** Optional per-system coordinates for a prepared ragged batch execution. */
typedef struct generativeqc_batch_input_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  /** Flat xyz coordinates in Bohr, or NULL to use the prepared geometry. */
  const double* coordinates;
  uint32_t coordinate_count;
} generativeqc_batch_input_descriptor;

/** Per-system output. Each item owns an independent status and diagnostics. */
typedef struct generativeqc_batch_item_result_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_status status;
  double energy;
  double* forces;
  uint32_t force_count;
  uint32_t iterations;
  double energy_change;
  double density_rms;
  int32_t converged;
  generativeqc_backend executed_backend;
  uint32_t bucket_id;
  int32_t warm_start_used;
  int32_t warm_start_fallback;
} generativeqc_batch_item_result_descriptor;

#endif
