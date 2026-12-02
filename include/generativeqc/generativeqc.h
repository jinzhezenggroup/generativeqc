#ifndef GENERATIVEQC_GENERATIVEQC_H
#define GENERATIVEQC_GENERATIVEQC_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(GENERATIVEQC_BUILDING_LIBRARY)
#define GENERATIVEQC_API __declspec(dllexport)
#else
#define GENERATIVEQC_API __declspec(dllimport)
#endif
#else
#define GENERATIVEQC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GENERATIVEQC_ABI_VERSION 0u

typedef int32_t generativeqc_status;
enum {
  GENERATIVEQC_STATUS_SUCCESS = 0,
  GENERATIVEQC_STATUS_INVALID_ARGUMENT = 1,
  GENERATIVEQC_STATUS_ABI_MISMATCH = 2,
  GENERATIVEQC_STATUS_NOT_IMPLEMENTED = 3,
  GENERATIVEQC_STATUS_NOT_CONVERGED = 4,
  /** Compatibility name retained for the original HF-only ABI. */
  GENERATIVEQC_STATUS_SCF_NOT_CONVERGED = GENERATIVEQC_STATUS_NOT_CONVERGED,
  GENERATIVEQC_STATUS_NUMERICAL_FAILURE = 5,
  GENERATIVEQC_STATUS_CUDA_ERROR = 6,
  GENERATIVEQC_STATUS_OUT_OF_MEMORY = 7,
  GENERATIVEQC_STATUS_INTERNAL_ERROR = 8,
  /**
   * A run has been prepared but the precision-provenance query ran before a
   * completed execution (or after one that threw). Not an error in the run
   * itself: the \p fp64 record is simply not yet populated. Serializing callers
   * treat this as "no provenance yet" (e.g. Python returns None).
   */
  GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE = 9,
  /** Explicit finite scalar-work policy refused execution; not memory exhaustion. */
  GENERATIVEQC_STATUS_RESOURCE_LIMIT = 10
};

#include "generativeqc/generated_method_ids.h"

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
enum { GENERATIVEQC_PROPERTY_ENERGY = 1u << 0, GENERATIVEQC_PROPERTY_FORCES = 1u << 1 };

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
  /** Triangular virtual triples for RCCSD(T), ordered scalar tiles for UCCSD(T). */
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

#ifdef __cplusplus
}
#endif

#endif
