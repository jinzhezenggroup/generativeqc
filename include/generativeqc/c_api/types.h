#ifndef GENERATIVEQC_C_API_TYPES_H
#define GENERATIVEQC_C_API_TYPES_H

#ifndef GENERATIVEQC_GENERATIVEQC_H
#error "Include <generativeqc/generativeqc.h> instead of <generativeqc/c_api/types.h> directly."
#endif

/* Core C ABI enums, opaque handles, and diagnostic/profile structs. */

/** Broad algorithm family used for capability discovery and dispatch. */
typedef int32_t generativeqc_method_family;
enum {
  GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK = 1,
  GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL = 2,
  GENERATIVEQC_METHOD_FAMILY_COUPLED_CLUSTER = 3,
  GENERATIVEQC_METHOD_FAMILY_PERTURBATION = 4,
  GENERATIVEQC_METHOD_FAMILY_SEMIEMPIRICAL = 5
};

typedef uint32_t generativeqc_property_flags;
enum {
  GENERATIVEQC_PROPERTY_ENERGY = 1u << 0,
  GENERATIVEQC_PROPERTY_FORCES = 1u << 1,
  GENERATIVEQC_PROPERTY_STRESS = 1u << 2
};

typedef int32_t generativeqc_backend;
enum {
  GENERATIVEQC_BACKEND_CPU_REFERENCE = 0,
  GENERATIVEQC_BACKEND_CUDA = 1,
  /** Reserved compatibility tag used by pre-device-resident prototypes. */
  GENERATIVEQC_BACKEND_HYBRID_CUDA = 2
};

/** Density-fitting execution policy for Hartree-Fock methods. */
typedef int32_t generativeqc_density_fitting_mode;
enum {
  /** Preserve the existing direct four-center J/K path (the default). */
  GENERATIVEQC_DENSITY_FITTING_NONE = 0,
  /** Use the independent CPU density-fitting reference implementation. */
  GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE = 1,
  /** Require the accelerator-native density-fitting path. */
  GENERATIVEQC_DENSITY_FITTING_CUDA = 2,
  /** Select CUDA when requested by the context, otherwise use CPU reference. */
  GENERATIVEQC_DENSITY_FITTING_AUTO = 3,
  /** MP2 only: conventional RHF with accelerator-native correlation DF. */
  GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA = 4,
  /** MP2/DF-RCCSD(T): RI-JK reference and correlation with the same auxiliary
   * basis, including fixed-rank metric and orbital response in analytic forces. */
  GENERATIVEQC_DENSITY_FITTING_FULL_CUDA = 5
};

/**
 * Floating-point execution policy for the selected mean-field method.
 *
 * \p fp64 keeps the current bit-for-bit exact execution. \p auto enables the
 * profile-backed lower-precision contraction route, deriving its tile
 * threshold from the requested tolerances and always finishing with a strict
 * FP64 refinement of the converged density.
 */
typedef int32_t generativeqc_precision_mode;
enum {
  /** Preserve the existing double-precision execution (the default). */
  GENERATIVEQC_PRECISION_FP64 = 0,
  /**
   * Select a lower-precision contraction route only when the accumulated-error
   * budget certifies it for the requested accuracy, and always finish with a
   * strict FP64 target refinement that continues exact iterations until the
   * requested criteria are met. When the budget cannot certify a cutoff the
   * policy keeps the FP64 operator instead of accumulating rounding.
   */
  GENERATIVEQC_PRECISION_AUTO = 1
};

/** Semilocal grid/XC execution schedule for native CUDA KS. */
typedef int32_t generativeqc_xc_execution_schedule;
enum { GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED = 0, GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED = 1 };

typedef int32_t generativeqc_basis_representation;
enum {
  /** CCA-ordered Cartesian functions: 1, 3, 6, and 10 AOs for s-p-d-f. */
  GENERATIVEQC_BASIS_CARTESIAN = 0,
  /** Real spherical functions in PySCF/libcint order: 1, 3, 5, and 7 AOs. */
  GENERATIVEQC_BASIS_SPHERICAL = 1
};

/**
 * Setup-time CUDA DF metric and value/J/K plan evidence; peaks are estimates.
 *
 * Plan-slot order: system_index is the original input, bucket_id its owning bucket.
 * Peaks exclude generated-force staging and opaque provider allocations. Whole-HF
 * resource observations separately account for tracked response allocations.
 */
typedef struct generativeqc_density_fitting_metric_diagnostic {
  uint32_t bucket_id;
  uint32_t system_index;
  uint64_t effective_rank;
  double absolute_threshold;
  double condition_number;
  uint64_t solver_device_workspace_bytes;
  uint64_t solver_host_workspace_bytes;
  uint64_t device_resident_bytes;
  uint64_t peak_device_bytes;
  uint64_t host_resident_bytes;
  uint64_t peak_host_bytes;
  uint64_t auxiliary_tile;
  int32_t streamed;
} generativeqc_density_fitting_metric_diagnostic;

typedef struct generativeqc_context generativeqc_context;
typedef struct generativeqc_system generativeqc_system;
typedef struct generativeqc_calculation generativeqc_calculation;
typedef struct generativeqc_batch generativeqc_batch;
typedef struct generativeqc_device_resources generativeqc_device_resources;
typedef struct generativeqc_host_resources generativeqc_host_resources;

typedef struct generativeqc_d3_batch generativeqc_d3_batch;
typedef struct generativeqc_d4_batch generativeqc_d4_batch;
typedef struct generativeqc_nonlocal_plan generativeqc_nonlocal_plan;

typedef int32_t generativeqc_d3_damping;
enum { GENERATIVEQC_D3_DAMPING_BJ = 1, GENERATIVEQC_D3_DAMPING_ZERO = 2 };

/** Geometry-only D3 system. Coordinates are Bohr and copied at prepare. */
typedef struct generativeqc_d3_system_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const int32_t* atomic_numbers;
  const double* coordinates;
  uint32_t atom_count;
} generativeqc_d3_system_descriptor;

/**
 * Explicit molecular D3 model.
 *
 * Callers must provide the current complete descriptor layout. BJ, zero damping,
 * and BJ+ATM are accepted only by their separately qualified capability paths.
 * Zero-damping+ATM is deliberately unsupported.
 */
typedef struct generativeqc_d3_bj_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_d3_damping damping;
  double s6;
  double s8;
  double a1;
  double a2;
  double s9;
  double cn_cutoff;
  double pair_cutoff;
  double pair_switch_width;
  uint64_t maximum_bytes;
  /** Zero-damping radius scalings; ignored for BJ. */
  double rs6;
  double rs8;
  double alp;
  /** BJ-ATM cutoff/switch in bohr; ignored when s9 == 0. */
  double atm_cutoff;
  double atm_switch_width;
} generativeqc_d3_bj_descriptor;

/** Optional changed geometry for one prepared D3 batch member. */
typedef struct generativeqc_d3_batch_input_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* coordinates;
  uint32_t coordinate_count;
} generativeqc_d3_batch_input_descriptor;

/** Caller-owned result buffer; gradient is dE/dR (not force). */
typedef struct generativeqc_d3_batch_item_result_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_status status;
  double energy;
  double* gradient;
  uint32_t gradient_count;
  generativeqc_backend executed_backend;
} generativeqc_d3_batch_item_result_descriptor;

/** Bounded production owner diagnostics. */
typedef struct generativeqc_d3_runtime_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_backend backend;
  uint64_t plan_host_bytes;
  uint64_t execution_host_bytes;
  uint64_t device_bytes;
  uint64_t table_bytes;
  uint64_t workspace_bytes;
  uint64_t maximum_bytes;
  uint64_t total_atoms;
  uint32_t system_count;
  uint32_t maximum_atoms;
} generativeqc_d3_runtime_diagnostic;

typedef int32_t generativeqc_d4_profile;
enum { GENERATIVEQC_D4_PROFILE_STANDARD_EEQ = 1, GENERATIVEQC_D4_PROFILE_R2SCAN3C_EEQ = 2 };

/** Molecular nonperiodic D4(BJ)-EEQ system. Coordinates are Bohr. */
typedef struct generativeqc_d4_system_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const int32_t* atomic_numbers;
  const double* coordinates;
  uint32_t atom_count;
  double total_charge;
} generativeqc_d4_system_descriptor;

/**
 * Explicit D4(BJ)-EEQ model identity. There is deliberately no generic GFN2
 * default: callers must provide the named-method parameters and EEQ profile.
 */
typedef struct generativeqc_d4_bj_eeq_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_d4_profile profile;
  double s6;
  double s8;
  double s9;
  double a1;
  double a2;
  double ga;
  double gc;
  double cn_cutoff;
  double pair_cutoff;
  double atm_cutoff;
  uint64_t maximum_bytes;
} generativeqc_d4_bj_eeq_descriptor;

typedef struct generativeqc_d4_batch_input_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* coordinates;
  uint32_t coordinate_count;
} generativeqc_d4_batch_input_descriptor;

/** Caller-owned D4 result buffers; gradient is dE/dR, charges are EEQ2019. */
typedef struct generativeqc_d4_batch_item_result_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_status status;
  double energy;
  double two_body_energy;
  double atm_energy;
  double* gradient;
  uint32_t gradient_count;
  double* charges;
  uint32_t charge_count;
  generativeqc_backend executed_backend;
} generativeqc_d4_batch_item_result_descriptor;

/** Bounded production owner and replay/scheduling evidence. */
typedef struct generativeqc_d4_runtime_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_backend backend;
  generativeqc_d4_profile profile;
  uint64_t plan_host_bytes;
  uint64_t execution_host_bytes;
  uint64_t device_bytes;
  uint64_t table_bytes;
  uint64_t workspace_bytes;
  uint64_t maximum_bytes;
  uint64_t total_atoms;
  uint32_t system_count;
  uint32_t maximum_atoms;
  uint32_t worker_blocks;
  uint32_t workspace_slots;
  uint64_t execution_count;
  uint64_t unchanged_geometry_replays;
  uint64_t changed_geometry_replays;
  uint64_t coordinate_h2d_bytes;
  uint64_t kernel_launches;
  int32_t atm_enabled;
} generativeqc_d4_runtime_diagnostic;

/** Fixed-grid VV10/rVV10 kernel variant for the native nonlocal plan. */
typedef int32_t generativeqc_nonlocal_variant;
enum { GENERATIVEQC_NONLOCAL_VV10 = 1, GENERATIVEQC_NONLOCAL_RVV10 = 2 };

/**
 * Bounded fixed-grid nonlocal-correlation pair plan.
 *
 * Coordinates are Bohr; density and its Cartesian gradient use atomic units.
 * This low-level primitive does not imply a public KS/method capability.
 */
typedef struct generativeqc_nonlocal_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_nonlocal_variant variant;
  double b;
  double c;
  double coefficient;
  uint32_t point_count;
  uint32_t tile_points;
  uint64_t maximum_bytes;
} generativeqc_nonlocal_descriptor;

/** Caller-owned fixed-grid inputs for one prepared VV10/rVV10 execution. */
typedef struct generativeqc_nonlocal_input_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* coordinates;
  uint32_t coordinate_count;
  const double* weights;
  uint32_t weight_count;
  const double* density;
  uint32_t density_count;
  const double* density_gradient;
  uint32_t density_gradient_count;
} generativeqc_nonlocal_input_descriptor;

/**
 * Optional fixed-grid derivative outputs. vrho/vsigma are dE/d(rho,sigma)
 * before quadrature weights. point_derivative is the explicit pair-distance
 * derivative at fixed density features; weight_derivative differentiates both
 * quadrature legs. Null pointer plus zero count disables an output family.
 */
typedef struct generativeqc_nonlocal_result_descriptor {
  uint32_t struct_size;
  uint32_t abi_version;
  double energy;
  double* vrho;
  uint32_t vrho_count;
  double* vsigma;
  uint32_t vsigma_count;
  double* point_derivative;
  uint32_t point_derivative_count;
  double* weight_derivative;
  uint32_t weight_derivative_count;
  generativeqc_backend executed_backend;
} generativeqc_nonlocal_result_descriptor;

/** Exact owned-capacity and pair-work diagnostics for the prepared plan. */
typedef struct generativeqc_nonlocal_runtime_diagnostic {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_backend backend;
  uint64_t workspace_bytes;
  uint64_t host_workspace_bytes;
  uint64_t device_workspace_bytes;
  uint64_t maximum_bytes;
  uint64_t pair_evaluations;
  uint64_t tiles;
  uint32_t point_count;
  uint32_t tile_points;
} generativeqc_nonlocal_runtime_diagnostic;

typedef uint32_t generativeqc_batch_flags;
enum {
  /** Retain each converged AO density for the next execution of the plan. */
  GENERATIVEQC_BATCH_ENABLE_WARM_STARTS = 1u << 0,
  /**
   * Collect the final density-screened direct-J/K shell-class work profile.
   *
   * This diagnostic adds one untimed-by-default CUDA reduction after the
   * final compaction pass. Leave it disabled for production timing runs.
   */
  GENERATIVEQC_BATCH_ENABLE_SHELL_CLASS_PROFILING = 1u << 1,
  /**
   * Collect one device-timed record for every SCF iteration eigensolve.
   *
   * The instrumentation is inserted into the device-tail CUDA Graph and is
   * intended only for diagnosing divergent fleets. Leave it disabled during
   * production endpoint timing.
   */
  GENERATIVEQC_BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING = 1u << 2,
  /** CPU KS energy-only owner: do not retain or certify a derivative snapshot.
   * Forces and stationary-state export are unavailable for this owner. Ordinary
   * SCF convergence gates remain unchanged, including stabilized occupations. */
  GENERATIVEQC_BATCH_DISABLE_KS_EXPORT = 1u << 3,
  /** Reserve force replay as well as energy/Hessian workspace. Only interpreted
   * by generativeqc_batch_prepare_named_ks_with_host_hessian_resources_v1. */
  GENERATIVEQC_BATCH_RESERVE_HOST_HESSIAN_FORCES = 1u << 4
};

/** Number of pair/pair-exchange-reduced s/p/d/f quartet shell classes. */
#define GENERATIVEQC_DIRECT_SHELL_CLASS_COUNT 55u

/** Work retained for one shell class after final-density screening. */
typedef struct generativeqc_shell_class_profile_entry {
  uint64_t shell_quartets;
  uint64_t tiles;
  uint64_t ao_quartets;
  uint64_t primitive_quartets;
} generativeqc_shell_class_profile_entry;

#define GENERATIVEQC_PPPS_PROFILE_BLOCK_SIZE_COUNT 4u
#define GENERATIVEQC_PPPS_PROFILE_ORIENTATION_COUNT 2u
#define GENERATIVEQC_PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT 65u

/**
 * Final-density statistics for the exact resident PPPS production queue.
 *
 * Block-size arrays are ordered as 32, 64, 128, and 256 threads. Orientation
 * arrays are ordered as 1110 then 1011. Primitive-pair buckets 0..63 are
 * exact; bucket 64 contains 64 or more primitive pairs.
 */
typedef struct generativeqc_ppps_queue_profile {
  uint64_t descriptor_slots;
  uint64_t non_empty_descriptors;
  uint64_t empty_descriptors;
  uint64_t tasks;
  uint64_t primitive_work;
  uint32_t ket_count_min;
  uint32_t ket_count_median;
  uint32_t ket_count_p90;
  uint32_t ket_count_p99;
  uint32_t ket_count_max;
  double lane_efficiency[GENERATIVEQC_PPPS_PROFILE_BLOCK_SIZE_COUNT];
  double primitive_warp_efficiency;
  double task_tail_imbalance[GENERATIVEQC_PPPS_PROFILE_BLOCK_SIZE_COUNT];
  double primitive_tail_imbalance[GENERATIVEQC_PPPS_PROFILE_BLOCK_SIZE_COUNT];
  uint64_t orientation_tasks[GENERATIVEQC_PPPS_PROFILE_ORIENTATION_COUNT];
  uint64_t orientation_primitive_work[GENERATIVEQC_PPPS_PROFILE_ORIENTATION_COUNT];
  uint64_t bra_primitive_tasks[GENERATIVEQC_PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT];
  uint64_t bra_primitive_work[GENERATIVEQC_PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT];
  uint64_t ket_primitive_tasks[GENERATIVEQC_PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT];
  uint64_t ket_primitive_work[GENERATIVEQC_PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT];
} generativeqc_ppps_queue_profile;

typedef int32_t generativeqc_eigensolver_family;
enum {
  GENERATIVEQC_EIGENSOLVER_SMALL_NATIVE = 0,
  GENERATIVEQC_EIGENSOLVER_JACOBI_BATCHED = 1,
  GENERATIVEQC_EIGENSOLVER_XSYEV_BATCHED = 2,
  GENERATIVEQC_EIGENSOLVER_GRAPH_NATIVE = 3
};

typedef int32_t generativeqc_eigensolver_selection_source;
enum {
  GENERATIVEQC_EIGENSOLVER_SELECTION_DIMENSION_POLICY = 0,
  GENERATIVEQC_EIGENSOLVER_SELECTION_EXACT_PROBE = 1,
  GENERATIVEQC_EIGENSOLVER_SELECTION_EXACT_PROBE_FALLBACK = 2,
  /** Explicit benchmark-only override of the Graph eigensolver family. */
  GENERATIVEQC_EIGENSOLVER_SELECTION_BENCHMARK_OVERRIDE = 3
};

typedef int32_t generativeqc_xsyev_eligibility_reason;
enum {
  GENERATIVEQC_XSYEV_ELIGIBLE = 0,
  GENERATIVEQC_XSYEV_ZERO_DIMENSION = 1,
  GENERATIVEQC_XSYEV_INVALID_LEADING_DIMENSION = 2,
  GENERATIVEQC_XSYEV_DOCUMENTED_DIMENSION_LIMIT = 3,
  GENERATIVEQC_XSYEV_SOLVER_BATCH_LIMIT = 4,
  GENERATIVEQC_XSYEV_DOCUMENTED_PRODUCT_LIMIT = 5
};

typedef int32_t generativeqc_xsyev_graph_probe_stage;
enum {
  GENERATIVEQC_XSYEV_PROBE_NONE = 0,
  GENERATIVEQC_XSYEV_PROBE_API_ELIGIBILITY = 1,
  GENERATIVEQC_XSYEV_PROBE_SELECT_DEVICE = 2,
  GENERATIVEQC_XSYEV_PROBE_DEVICE_IDENTITY = 3,
  GENERATIVEQC_XSYEV_PROBE_CREATE_STREAM = 4,
  GENERATIVEQC_XSYEV_PROBE_CREATE_SOLVER = 5,
  GENERATIVEQC_XSYEV_PROBE_CREATE_PARAMETERS = 6,
  GENERATIVEQC_XSYEV_PROBE_ALLOCATE_DATA = 7,
  GENERATIVEQC_XSYEV_PROBE_QUERY_WORKSPACE = 8,
  GENERATIVEQC_XSYEV_PROBE_INSUFFICIENT_DEVICE_MEMORY = 9,
  GENERATIVEQC_XSYEV_PROBE_ALLOCATE_WORKSPACE = 10,
  GENERATIVEQC_XSYEV_PROBE_ORDINARY_EXECUTION = 11,
  GENERATIVEQC_XSYEV_PROBE_ORDINARY_VALIDATION = 12,
  GENERATIVEQC_XSYEV_PROBE_BEGIN_CAPTURE = 13,
  GENERATIVEQC_XSYEV_PROBE_CAPTURE_PROVIDER = 14,
  GENERATIVEQC_XSYEV_PROBE_END_CAPTURE = 15,
  GENERATIVEQC_XSYEV_PROBE_INSTANTIATE_DEVICE_LAUNCH_GRAPH = 16,
  GENERATIVEQC_XSYEV_PROBE_UPLOAD_GRAPH = 17,
  GENERATIVEQC_XSYEV_PROBE_HOST_GRAPH_REPLAY = 18,
  GENERATIVEQC_XSYEV_PROBE_HOST_GRAPH_VALIDATION = 19,
  GENERATIVEQC_XSYEV_PROBE_DEVICE_TAIL_REPLAY = 20,
  GENERATIVEQC_XSYEV_PROBE_DEVICE_TAIL_VALIDATION = 21
};

/** Exact setup-time eigensolver selection evidence for one workload bucket. */
typedef struct generativeqc_eigensolver_diagnostic {
  uint32_t bucket_id;
  generativeqc_eigensolver_family ordinary_family;
  generativeqc_eigensolver_family graph_family;
  generativeqc_eigensolver_selection_source selection_source;
  uint64_t matrix_dimension;
  uint64_t physical_system_count;
  uint64_t solver_batch_count;
  int32_t api_eligible;
  generativeqc_xsyev_eligibility_reason api_reason;
  uint64_t matrix_batch_product;
  generativeqc_xsyev_graph_probe_stage probe_failure_stage;
  uint64_t device_workspace_bytes;
  uint64_t host_workspace_bytes;
  uint64_t available_device_bytes;
  int32_t device_id;
  uint8_t device_uuid[16];
  char device_name[256];
  int32_t compute_capability_major;
  int32_t compute_capability_minor;
  int32_t cuda_runtime_version;
  int32_t cuda_driver_version;
  int32_t cusolver_version;
  int32_t cuda_error;
  int32_t cusolver_error;
  int32_t ordinary_execution_passed;
  int32_t graph_capture_passed;
  int32_t host_graph_replay_passed;
  int32_t device_tail_replay_passed;
  int32_t graph_eligible;
  double maximum_eigenvalue_error;
  double maximum_residual;
  double maximum_orthogonality_error;
} generativeqc_eigensolver_diagnostic;

typedef uint32_t generativeqc_eigensolver_inactive_touch_flags;
enum {
  /** An inactive matrix was copied before the provider call. */
  GENERATIVEQC_EIGENSOLVER_INACTIVE_TOUCH_COPY = 1u << 0,
  /** cuBLAS transformed an inactive matrix before the provider call. */
  GENERATIVEQC_EIGENSOLVER_INACTIVE_TOUCH_CUBLAS_TRANSFORM = 1u << 1,
  /** The provider input was replaced with a finite identity matrix. */
  GENERATIVEQC_EIGENSOLVER_INACTIVE_TOUCH_IDENTITY_SANITIZE = 1u << 2
};

/** Device-timed evidence for one eigensolve in the device-tail SCF loop. */
typedef struct generativeqc_inactive_eigensolver_profile_entry {
  uint32_t bucket_id;
  uint32_t iteration;
  generativeqc_eigensolver_family family;
  uint32_t physical_system_count;
  uint32_t solver_batch_count;
  uint32_t active_physical_count;
  uint32_t active_solver_count;
  uint64_t solver_elapsed_nanoseconds;
  /** Number of inactive matrices found non-finite before identity repair. */
  uint32_t inactive_input_nonfinite_count;
  /** Number of inactive matrices still non-finite when submitted. */
  uint32_t inactive_submission_nonfinite_count;
  uint32_t inactive_info_nonzero_count;
  generativeqc_eigensolver_inactive_touch_flags inactive_touch_flags;
  int32_t provider_invoked;
} generativeqc_inactive_eigensolver_profile_entry;

/** External electrostatic-embedding environment for QM/MM calculations.
 *
 * point_xyz_bohr holds flat [x, y, z] coordinates in Bohr (length 3 * point_count)
 * and point_charges holds elementary charges (length point_count). Both pointers
 * must be NULL when point_count is zero.
 *
 * Optional periodic Mulliken embedding (in Hartree) supplies:
 *   periodic_mm_shift_hartree       length atom_count (or NULL for zero shift)
 *   periodic_image_response_hartree symmetric row-major atom_count x atom_count
 *                                   matrix A (or NULL for zero response)
 * contributing E_per = q^T b + 0.5 * q^T A q self-consistently in SCF, where
 * q_I = Z_I^ion - sum_{mu in I} (D S)_{mu,mu}.
 */
typedef struct generativeqc_external_electrostatics_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* point_xyz_bohr;
  const double* point_charges;
  size_t point_count;
  const double* periodic_mm_shift_hartree;
  const double* periodic_image_response_hartree;
} generativeqc_external_electrostatics_descriptor_v1;

/** QM/MM outputs from a completed HF or DFT calculation.
 *
 * point_forces_hartree_bohr receives -dE/dR_mm in Hartree/Bohr (length 3 * point_count)
 * when forces were computed and point_count > 0. mulliken_charges receives
 * Mulliken atomic charges q_I = Z_I^ion - sum_{mu in I} (D S)_{mu,mu} for non-periodic
 * point-charge embedding, or the variational periodic Lowdin coupling charges
 * q_I = Z_I^ion - sum_{mu in I} (S^{1/2} D S^{1/2})_{mu,mu} when periodic_mm_shift_hartree
 * or periodic_image_response_hartree is active (length atom_count).
 * Either output pointer may be NULL with zero capacity to skip copying that field;
 * the corresponding *_count field still reports the available element count.
 */
typedef struct generativeqc_qmmm_result_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  double* point_forces_hartree_bohr;
  size_t point_force_capacity;
  size_t point_force_count;
  double* mulliken_charges;
  size_t mulliken_charge_capacity;
  size_t mulliken_charge_count;
} generativeqc_qmmm_result_descriptor_v1;

#endif
