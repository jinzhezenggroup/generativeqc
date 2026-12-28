#ifndef GENERATIVEQC_F12_H
#define GENERATIVEQC_F12_H

#include <stddef.h>
#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Descriptor for an end-to-end native closed-shell DF-MP2-F12/3C(FIX) calculation (#3197). */
typedef struct generativeqc_df_mp2_f12_descriptor_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  /** Orbital basis system (OBS); carries molecule geometry, charge, multiplicity. */
  const generativeqc_system* orbital_system;
  /** Complementary auxiliary basis system (CABS+/OptRI) on the same geometry. */
  const generativeqc_system* cabs_system;
  /** Density-fitting auxiliary basis system (RI/MP2Fit) on the same geometry. */
  const generativeqc_system* auxiliary_system;
  /** Slater-type geminal exponent beta in bohr^-1 (0 defaults to 1.0 bohr^-1). */
  double slater_beta;
  /** Relative spectral cutoff for Coulomb DF metric whitening (0 defaults to 1e-10). */
  double metric_relative_threshold;
  /** Eigenvalue threshold for CABS+ canonical orthogonalization (0 defaults to 1e-8). */
  double cabs_eigenvalue_threshold;
} generativeqc_df_mp2_f12_descriptor_v1;

/** Energy breakdown and diagnostics of a native DF-MP2-F12/3C(FIX) calculation. */
typedef struct generativeqc_df_mp2_f12_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_backend executed_backend;
  uint32_t scf_iterations;
  double hf_energy;
  double cabs_singles_energy;
  double mp2_ordinary_energy;
  double f12_correction_energy;
  double total_energy;
  double cabs_max_residual;
  uint64_t n_occ;
  uint64_t n_vir;
  uint64_t n_cabs;
  uint64_t n_aux;
  uint64_t contraction_work;
} generativeqc_df_mp2_f12_result_v1;

/** Result of evaluating the scaled bilinear (T+) triples correction (#3202). */
typedef struct generativeqc_f12_tplus_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  double energy;
  uint64_t active_channels;
  uint64_t contraction_work;
  /** Optional caller-owned buffers of length channel_count (may be NULL). */
  double* mp2_cotangent;
  double* f12_cotangent;
  double* triples_cotangent;
} generativeqc_f12_tplus_result_v1;

/** @native-contract generativeqc_df_mp2_f12_energy_v1
 * @behavior Execute a complete native closed-shell DF-MP2-F12/3C(FIX) calculation
 * (DF-RHF reference, CABS+ orthogonalization, six-Gaussian Slater geminal DF integrals,
 * CABS singles correction, ordinary DF-MP2, and 3C(FIX) pair energies) using build-time
 * compiled CPU/BLAS or CUDA/cuBLAS AOT kernels.
 * @inputs Validated context, current-ABI descriptor with matching OBS, CABS, and DF
 * auxiliary systems, and a current-ABI output struct.
 * @outputs Atomically publishes HF, CABS singles, ordinary MP2, F12 correction, and total
 * energies (Hartree) together with orbital/auxiliary dimensions and semantic work counts.
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, ABI_MISMATCH for incompatible
 * headers, NOT_IMPLEMENTED for unsupported backend or open-shell requests.
 * @lifetime Borrows all inputs and output only for the synchronous call.
 * @execution Synchronous and serialized by the supplied context lock. Zero Python execution.
 * @units Energies are Hartree, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_df_mp2_f12_energy_v1(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v1* descriptor,
    generativeqc_df_mp2_f12_result_v1* output);

/** @native-contract generativeqc_f12_tplus_v1
 * @behavior Evaluate the scale-invariant (T+) scaled bilinear triples correction and
 * optional exact cotangents with respect to MP2, F12 increment, and (T) channel energies.
 * @inputs Channel count > 0, finite arrays mp2/f12_increment/triples, optional inactive
 * byte mask (non-zero entries are structurally inactive with zero cotangents), and
 * current-ABI output struct.
 * @outputs Writes exact (T+) energy, active channel count, work count, and optional
 * cotangents into caller-owned buffers.
 * @errors INVALID_ARGUMENT for NULL, zero length, non-finite inputs, or zero MP2 on an
 * active channel; ABI_MISMATCH for incompatible output header.
 * @lifetime Borrows all buffers for the synchronous call.
 * @execution Synchronous host AOT execution; no context or device state required.
 * @units Energies are Hartree; cotangents are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_tplus_v1(
    size_t channel_count, const double* mp2, const double* f12_increment, const double* triples,
    const uint8_t* inactive, generativeqc_f12_tplus_result_v1* output);

/** @native-contract generativeqc_f12_focal_combine_v1
 * @behavior Linearly combine focal-point component energies and Cartesian forces via the
 * build-time compiled F12 focal AOT kernel (#3206).
 * @inputs Positive component_count and coord_count, finite weights [component_count],
 * component_energies [component_count], component_forces [component_count * coord_count],
 * and caller-owned outputs total_energy (non-NULL) and total_force [coord_count] (non-NULL).
 * @outputs Writes exact linear focal total energy and total Cartesian force vector.
 * @errors INVALID_ARGUMENT for NULL pointers, zero extents, or non-finite inputs.
 * @lifetime Borrows all buffers for the synchronous call.
 * @execution Synchronous host BLAS AOT execution.
 * @units Energies are Hartree, forces are Hartree/Bohr, weights are dimensionless.
 */
GENERATIVEQC_API generativeqc_status
generativeqc_f12_focal_combine_v1(size_t component_count, size_t coord_count, const double* weights,
                                  const double* component_energies, const double* component_forces,
                                  double* total_energy, double* total_force);

/** @native-contract generativeqc_df_mp2_f12_forces_v1
 * @behavior Execute a complete native closed-shell DF-MP2-F12/3C(FIX) energy and
 * analytic Cartesian nuclear force calculation (#3199/#3200), optionally writing
 * per-component force buffers (HF, CABS singles, ordinary MP2, F12 correction)
 * and total forces (-dE/dR, Hartree/Bohr).
 * @inputs Validated context, current-ABI descriptor with matching OBS, CABS, and DF
 * auxiliary systems, current-ABI energy/diagnostic output struct, non-NULL total_forces
 * buffer of length force_count == 3 * natoms, and optional component force buffers. All
 * non-NULL force output buffers must refer to disjoint force_count-double ranges.
 * @outputs Atomically writes energies, diagnostics, total_forces, and any non-NULL
 * per-component force arrays.
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, overlapping force buffers, or
 * wrong force_count; ABI_MISMATCH for incompatible headers; NOT_IMPLEMENTED for
 * unsupported backend.
 * @lifetime Borrows all inputs and caller-owned output buffers for the synchronous call.
 * @execution Synchronous and serialized by the supplied context lock. Zero Python execution.
 * @units Energies are Hartree, forces are Hartree/Bohr, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_df_mp2_f12_forces_v1(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v1* descriptor,
    size_t force_count, generativeqc_df_mp2_f12_result_v1* output, double* total_forces,
    double* hf_forces, double* cabs_singles_forces, double* mp2_ordinary_forces,
    double* f12_correction_forces);

/** Per-stage executed backend record for native F12 workflows (#3588 2.3).
 *
 * Records where each stage actually executed (`CPU_REFERENCE`, `CUDA`, or `HYBRID_CUDA`
 * when GPU contractions/VJPs are combined with host CPHF/integral derivative pullback).
 */
typedef struct generativeqc_f12_execution_backends_v1 {
  generativeqc_backend overall_backend;
  generativeqc_backend energy_backend;
  generativeqc_backend response_backend;
  generativeqc_backend force_backend;
} generativeqc_f12_execution_backends_v1;

/** Frozen-core shell-selection policy for versioned F12 C ABI requests (#3588 2.1b/2.2a). */
typedef int32_t generativeqc_f12_frozen_core_policy;
enum {
  /** Use the explicit `n_frozen_core` (or `n_frozen_valence`/`n_frozen_cv`) count. */
  GENERATIVEQC_F12_FROZEN_CORE_COUNT = 0,
  GENERATIVEQC_F12_FROZEN_CORE_ALL_ACTIVE = 1,
  GENERATIVEQC_F12_FROZEN_CORE_VALENCE = 2,
  GENERATIVEQC_F12_FROZEN_CORE_VALENCE_SPD = 3,
  GENERATIVEQC_F12_FROZEN_CORE_CV_ACTIVE = 4
};

/** Bitflags for `generativeqc_df_mp2_f12_descriptor_v2::flags`. */
enum {
  GENERATIVEQC_F12_FLAG_UNRESTRICTED = 1u << 0,
  GENERATIVEQC_F12_FLAG_SHELL_CHARACTER_FROZEN_CORE = 1u << 1,
  GENERATIVEQC_F12_FLAG_DISABLE_INTERNAL_STABILITY = 1u << 2,
  GENERATIVEQC_F12_FLAG_CHECK_EXTERNAL_STABILITY = 1u << 3,
  GENERATIVEQC_F12_FLAG_DISABLE_SHELL_GAP_GUARD = 1u << 4
};

/** Descriptor for versioned RHF/UHF frozen-core DF-MP2-F12/3C(FIX) calculations (#3588 2.1b). */
typedef struct generativeqc_df_mp2_f12_descriptor_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_system* orbital_system;
  const generativeqc_system* cabs_system;
  const generativeqc_system* auxiliary_system;
  /** Optional separate JK density-fitting auxiliary system (NULL reuses `auxiliary_system`). */
  const generativeqc_system* jk_auxiliary_system;
  /** Slater geminal exponent beta in bohr^-1 (0 defaults to 1.0). */
  double slater_beta;
  /** Relative spectral cutoff for Coulomb DF metric whitening (0 defaults to 1e-10). */
  double metric_relative_threshold;
  /** Eigenvalue threshold for CABS+ canonical orthogonalization (0 defaults to 1e-8). */
  double cabs_eigenvalue_threshold;
  /** Explicit frozen-core spatial orbital count when `frozen_core_policy == COUNT`. */
  uint64_t n_frozen_core;
  generativeqc_f12_frozen_core_policy frozen_core_policy;
  uint32_t flags;
  /** Minimum boundary shell gap in Eh (0 defaults to 0.05 Eh unless disabled by flag). */
  double frozen_core_min_shell_gap_eh;
} generativeqc_df_mp2_f12_descriptor_v2;

/** Result of a versioned RHF/UHF DF-MP2-F12/3C(FIX) calculation (#3588 2.1b/2.3). */
typedef struct generativeqc_df_mp2_f12_result_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_f12_execution_backends_v1 backends;
  uint32_t is_unrestricted;
  uint32_t scf_iterations;
  double hf_energy;
  double cabs_singles_energy;
  double mp2_ordinary_energy;
  double f12_correction_energy;
  double total_energy;
  double cabs_max_residual;
  double s_squared;
  double spin_contamination;
  uint64_t n_occ_alpha;
  uint64_t n_occ_beta;
  uint64_t n_vir_alpha;
  uint64_t n_vir_beta;
  uint64_t n_cabs;
  uint64_t n_aux;
  uint64_t n_aux_jk;
  uint64_t n_obs_ao;
  uint64_t n_frozen_core;
  uint64_t contraction_work;
} generativeqc_df_mp2_f12_result_v2;

/** @native-contract generativeqc_df_mp2_f12_energy_v2
 * @behavior Execute a native RHF or open-shell UHF frozen-core DF-MP2-F12/3C(FIX) energy
 * calculation with optional separate JKFit auxiliary basis and per-stage backend reporting.
 * @inputs Validated context, current-ABI v2 descriptor, and current-ABI v2 result struct.
 * @outputs Atomically writes energies, spin/orbital counts, <S^2>, work counts, and exact
 * per-stage executed backends.
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, ABI_MISMATCH for incompatible
 * headers, NOT_IMPLEMENTED for unsupported backend.
 * @lifetime Borrows all inputs and output only for the synchronous call.
 * @execution Synchronous and serialized by the context lock. Zero Python execution.
 * @units Energies are Hartree, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_df_mp2_f12_energy_v2(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v2* descriptor,
    generativeqc_df_mp2_f12_result_v2* output);

/** @native-contract generativeqc_df_mp2_f12_forces_v2
 * @behavior Execute a native RHF or open-shell UHF frozen-core DF-MP2-F12/3C(FIX) energy
 * and analytic Cartesian nuclear force calculation with accurate per-stage backend reporting.
 * @inputs Validated context, current-ABI v2 descriptor, force_count == 3 * natoms, current-ABI
 * v2 result struct, non-NULL total_forces, and optional disjoint component force buffers.
 * @outputs Atomically writes energies, diagnostics, per-stage backends, and requested forces.
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, overlapping buffers, or wrong
 * force_count; ABI_MISMATCH for incompatible headers; NOT_IMPLEMENTED for unsupported backend.
 * @lifetime Borrows all inputs and caller-owned output buffers for the synchronous call.
 * @execution Synchronous and serialized by the context lock. Zero Python execution.
 * @units Energies are Hartree, forces are Hartree/Bohr, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_df_mp2_f12_forces_v2(
    generativeqc_context* context, const generativeqc_df_mp2_f12_descriptor_v2* descriptor,
    size_t force_count, generativeqc_df_mp2_f12_result_v2* output, double* total_forces,
    double* hf_forces, double* cabs_singles_forces, double* mp2_ordinary_forces,
    double* f12_correction_forces);

/** @native-contract generativeqc_f12_auxiliary_system_create_v1
 * @behavior Create a validated, radially normalized F12 auxiliary or CABS/OptRI system handle
 * supporting angular momentum shells through `i` (`l <= 6`) on both CPU and CUDA contexts (#3602).
 * @inputs Validated context, current-ABI system descriptor carrying auxiliary or CABS/OptRI shells
 * (up to `l = 6`), and non-NULL output handle pointer.
 * @outputs Allocates a caller-owned `generativeqc_system*` marked as an F12 auxiliary/CABS role
 * (usable only in F12 CABS, correlation DF auxiliary, and JK auxiliary slots; rejected in orbital
 * slots and non-F12 SCF/KS endpoints).
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs; ABI_MISMATCH for incompatible headers;
 * NOT_IMPLEMENTED for shells exceeding `l = 6` (`i`).
 * @lifetime Caller owns `*system` and must destroy it with `generativeqc_system_destroy`.
 * @execution Synchronous host metadata validation and radial normalization; zero Python execution.
 * @units Coordinates are Bohr; exponents are bohr^-2.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_auxiliary_system_create_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* descriptor,
    generativeqc_system** system);

/** Two-point HF+CABS extrapolation law for canonical layered F12 focal requests. */
typedef int32_t generativeqc_f12_hf_extrapolation_law;
enum { GENERATIVEQC_F12_HF_EXTRAP_EXPONENTIAL = 0, GENERATIVEQC_F12_HF_EXTRAP_INVERSE_POWER = 1 };

/** Perturbative triples model selector for canonical layered F12 focal requests. */
typedef int32_t generativeqc_f12_triples_model;
enum {
  GENERATIVEQC_F12_TRIPLES_NONE = 0,
  GENERATIVEQC_F12_TRIPLES_CONVENTIONAL_T = 1,
  GENERATIVEQC_F12_TRIPLES_TPLUS = 2,
  GENERATIVEQC_F12_TRIPLES_KOHN_TF12_ENERGY_ONLY = 3,
  /** Kállay (T+) using conventional DF-CCSD amplitudes scaled by same-slot MP2-F12 q_i (#3602). */
  GENERATIVEQC_F12_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES = 4
};

/** Effective perturbative triples model actually executed by a focal transaction (#3602 §2/§6). */
typedef int32_t generativeqc_f12_effective_triples_model;
enum {
  GENERATIVEQC_F12_EFFECTIVE_TRIPLES_NONE = 0,
  GENERATIVEQC_F12_EFFECTIVE_TRIPLES_CONVENTIONAL_T = 1,
  GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_F12_COUPLED = 2,
  GENERATIVEQC_F12_EFFECTIVE_TRIPLES_TPLUS_CONVENTIONAL_AMPLITUDES = 3,
  GENERATIVEQC_F12_EFFECTIVE_TRIPLES_KOHN_TF12_ENERGY_ONLY = 4
};

/** Effective frozen-core selection method recorded per executed focal slot (#3602 §6). */
typedef int32_t generativeqc_f12_frozen_core_selection_method;
enum {
  GENERATIVEQC_F12_FROZEN_SELECT_NUMERIC_COUNT = 0,
  GENERATIVEQC_F12_FROZEN_SELECT_ENERGY_ORDERED_POLICY = 1,
  GENERATIVEQC_F12_FROZEN_SELECT_SHELL_CHARACTER_POLICY = 2,
  GENERATIVEQC_F12_FROZEN_SELECT_EXPLICIT_INDICES = 3
};

/** Seeger-Pople orbital stability status recorded per executed focal slot (#3602 §6). */
typedef int32_t generativeqc_f12_stability_status;
enum {
  GENERATIVEQC_F12_STABILITY_NOT_CHECKED = 0,
  GENERATIVEQC_F12_STABILITY_CERTIFIED_STABLE = 1,
  GENERATIVEQC_F12_STABILITY_UNSTABLE = 2,
  GENERATIVEQC_F12_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT = 3
};

/** Selector for sanity-gate diagnostic message lists in `generativeqc_f12_focal_report_v1`. */
typedef int32_t generativeqc_f12_sanity_list_kind;
enum {
  GENERATIVEQC_F12_SANITY_LIST_QUARANTINE_REASONS = 0,
  GENERATIVEQC_F12_SANITY_LIST_WARNINGS = 1,
  GENERATIVEQC_F12_SANITY_LIST_GATE_A_HARD = 2,
  GENERATIVEQC_F12_SANITY_LIST_GATE_A_WARNINGS = 3,
  GENERATIVEQC_F12_SANITY_LIST_GATE_B_HARD = 4,
  GENERATIVEQC_F12_SANITY_LIST_GATE_B_WARNINGS = 5,
  GENERATIVEQC_F12_SANITY_LIST_GATE_C_HARD = 6,
  GENERATIVEQC_F12_SANITY_LIST_GATE_C_WARNINGS = 7,
  GENERATIVEQC_F12_SANITY_LIST_GATE_D_HARD = 8,
  GENERATIVEQC_F12_SANITY_LIST_GATE_D_WARNINGS = 9
};

/** Spin-free scalar-relativistic X2C-1e Hamiltonian variant for ΔSR slots. */
typedef int32_t generativeqc_f12_x2c_variant;
enum {
  GENERATIVEQC_F12_X2C_DLU_LOCAL_R = 0,
  GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R = 1,
  GENERATIVEQC_F12_X2C_FULL_1E = 2
};

/** Bitflags for `generativeqc_f12_focal_request_v1::flags`. */
enum {
  GENERATIVEQC_F12_FOCAL_COMPUTE_FORCES = 1u << 0,
  GENERATIVEQC_F12_FOCAL_UNRESTRICTED = 1u << 1,
  GENERATIVEQC_F12_FOCAL_CCSD_DISABLE_F12 = 1u << 2,
  GENERATIVEQC_F12_FOCAL_TRIPLES_ENABLE_F12 = 1u << 3,
  GENERATIVEQC_F12_FOCAL_SHELL_CHARACTER_FROZEN_CORE = 1u << 4,
  GENERATIVEQC_F12_FOCAL_DISABLE_WARM_START = 1u << 5,
  GENERATIVEQC_F12_FOCAL_DISABLE_INTERNAL_STABILITY = 1u << 6,
  GENERATIVEQC_F12_FOCAL_CHECK_EXTERNAL_STABILITY = 1u << 7,
  GENERATIVEQC_F12_FOCAL_DISABLE_SHELL_GAP_GUARD = 1u << 8,
  GENERATIVEQC_F12_FOCAL_USE_HF_CBS_WEIGHTS = 1u << 9,
  GENERATIVEQC_F12_FOCAL_USE_CORR_CBS_WEIGHTS = 1u << 10,
  GENERATIVEQC_F12_FOCAL_USE_CCSD_CBS_WEIGHTS = 1u << 11,
  GENERATIVEQC_F12_FOCAL_USE_TRIPLES_CBS_WEIGHTS = 1u << 12
};

/** One F12 basis-set slot (OBS + CABS + correlation DF aux + optional JK DF aux). */
typedef struct generativeqc_f12_basis_slot_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_system* orbital_system;
  const generativeqc_system* cabs_system;
  const generativeqc_system* auxiliary_system;
  const generativeqc_system* jk_auxiliary_system;
  /** Basis cardinal number (e.g. 2=DZ, 3=TZ, 4=QZ; 0 defaults to 3). */
  int32_t cardinal;
  uint32_t reserved;
  /** Slater geminal exponent beta in bohr^-1 (0 defaults to 1.0). */
  double slater_beta;
} generativeqc_f12_basis_slot_v1;

/** Additive ΔCV or ΔSR correction slot (OBS + correlation DF aux + optional JK DF aux). */
typedef struct generativeqc_f12_additive_slot_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_system* orbital_system;
  const generativeqc_system* auxiliary_system;
  const generativeqc_system* jk_auxiliary_system;
  uint64_t n_frozen_valence;
  uint64_t n_frozen_cv;
  generativeqc_f12_frozen_core_policy frozen_core_policy;
  generativeqc_f12_frozen_core_policy cv_frozen_core_policy;
  generativeqc_f12_x2c_variant x2c_variant;
  uint32_t reserved;
  /** Relative spectral cutoff for Coulomb DF metric whitening (0 defaults to 1e-10). */
  double metric_relative_threshold;
  /** Speed of light in atomic units for X2C-1e (0 defaults to CODATA 137.035999084). */
  double speed_of_light_au;
} generativeqc_f12_additive_slot_v1;

/** Canonical layered RHF/UHF F12 focal-point transaction request (#3588 2.1b). */
typedef struct generativeqc_f12_focal_request_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const generativeqc_f12_basis_slot_v1* primary_slot;
  const generativeqc_f12_basis_slot_v1* high_cardinal_slot;
  const generativeqc_f12_basis_slot_v1* ccsd_slot;
  const generativeqc_f12_basis_slot_v1* high_ccsd_slot;
  const generativeqc_f12_basis_slot_v1* triples_slot;
  const generativeqc_f12_basis_slot_v1* high_triples_slot;
  const generativeqc_f12_additive_slot_v1* delta_cv_slot;
  const generativeqc_f12_additive_slot_v1* delta_sr_slot;
  generativeqc_f12_hf_extrapolation_law hf_cbs_law;
  generativeqc_f12_triples_model triples_model;
  generativeqc_f12_frozen_core_policy frozen_core_policy;
  uint32_t flags;
  uint64_t n_frozen_core;
  /** Exponential CBS parameter alpha for HF+CABS (0 defaults to 1.63). */
  double hf_cbs_alpha;
  /** Inverse-power CBS exponent for HF+CABS (0 defaults to 5.0). */
  double hf_cbs_exponent;
  /** Power-law CBS exponent for MP2-F12 correlation (0 defaults to 3.0). */
  double corr_cbs_exponent;
  /** Power-law CBS exponent for two-point ΔCCSD-F12b (0 defaults to 3.0). */
  double ccsd_cbs_exponent;
  /** Power-law CBS exponent for two-point triples (0 defaults to 3.0). */
  double triples_cbs_exponent;
  /** Explicit `[w_low, w_high]` linear weights when the corresponding `USE_*_WEIGHTS` flag is set.
   */
  double hf_cbs_weights[2];
  double corr_cbs_weights[2];
  double ccsd_cbs_weights[2];
  double triples_cbs_weights[2];
  /** Relative spectral cutoff for Coulomb DF metric whitening (0 defaults to 1e-10). */
  double metric_relative_threshold;
  /** Eigenvalue cutoff for CABS+ canonical orthogonalization (0 defaults to 1e-8). */
  double cabs_eigenvalue_threshold;
  /** Minimum frozen-core boundary shell gap in Eh (0 defaults to 0.05 Eh unless disabled). */
  double frozen_core_min_shell_gap_eh;
  /** Optional opt-in D1 multireference quarantine threshold (<= 0 disables quarantine). */
  double d1_quarantine_threshold;
} generativeqc_f12_focal_request_v1;

/** Per-component energy, weight, basis identity, and executed backend telemetry (#3588 2.1b). */
typedef struct generativeqc_f12_focal_component_v1 {
  /** Null-terminated canonical component name (e.g. "hf_cabs_low", "delta_ccsd_f12b_high"). */
  char name[64];
  double weight;
  double energy;
  int32_t cardinal;
  uint32_t reserved;
  uint64_t n_obs_ao;
  uint64_t n_cabs;
  uint64_t n_aux;
  uint64_t n_aux_jk;
  generativeqc_f12_execution_backends_v1 backends;
} generativeqc_f12_focal_component_v1;

/** Summary result of a canonical layered F12 focal-point transaction (#3588 2.1b/2.3). */
typedef struct generativeqc_f12_focal_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_f12_execution_backends_v1 backends;
  uint32_t is_unrestricted;
  uint32_t sanity_passed;
  uint32_t sanity_quarantined;
  uint32_t has_ccsd_diagnostics;
  double total_energy;
  double hf_cabs_energy;
  double mp2_f12_corr_energy;
  double delta_ccsd_f12b_energy;
  double triples_energy;
  double delta_cv_energy;
  double delta_sr_energy;
  double homo_energy;
  double lumo_energy;
  double s_squared;
  double spin_contamination;
  double t1_diagnostic;
  double d1_diagnostic;
  double max_abs_t1;
  double max_abs_t2;
  uint64_t primary_n_occ_alpha;
  uint64_t primary_n_occ_beta;
  uint64_t primary_n_cabs;
  uint64_t primary_n_obs_ao;
  uint64_t contraction_work;
  /** Number of components produced by this focal transaction. */
  size_t component_count;
} generativeqc_f12_focal_result_v1;

/** @native-contract generativeqc_f12_focal_execute_v1
 * @behavior Execute a canonical layered RHF or open-shell UHF frozen-core F12 focal-point
 * transaction (energy-only or energy-plus-forces) with independent lower/upper slots for
 * HF+CABS/MP2-F12, ΔCCSD-F12b, perturbative triples, ΔCV, and ΔSR.
 * @inputs Validated context, current-ABI focal request and result structs, optional caller-owned
 * `components` buffer of length `component_capacity` (>= required component count when non-NULL),
 * `total_forces` of length `force_count == 3 * natoms` when `COMPUTE_FORCES` is set, and optional
 * disjoint `component_forces` buffer of length `component_capacity * force_count`.
 * @outputs Atomically writes assembled total and grouped energies, diagnostics, per-stage
 * executed backends, per-component weights/energies/basis-identities/backends, and requested
 * Cartesian forces (-dE/dR, Hartree/Bohr).
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, insufficient `component_capacity`,
 * overlapping force buffers, or invalid frozen-core/basis combinations; ABI_MISMATCH for
 * incompatible headers; NOT_IMPLEMENTED for CUDA context on CPU-only build.
 * @lifetime Borrows all inputs and caller-owned output buffers for the synchronous call.
 * @execution Synchronous and serialized by the context lock. Zero Python execution.
 * @units Energies are Hartree, forces are Hartree/Bohr, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_execute_v1(
    generativeqc_context* context, const generativeqc_f12_focal_request_v1* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces);

/** Versioned v2 focal request extending v1 with caller host/device memory budgets (#3602 §5/§6). */
typedef struct generativeqc_f12_focal_request_v2 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_f12_focal_request_v1 base;
  /** Optional host RAM budget in bytes (0 = auto-size to available physical host RAM). */
  uint64_t host_memory_budget_bytes;
  /** Optional device VRAM budget in bytes (0 = auto-size to available physical device VRAM). */
  uint64_t device_memory_budget_bytes;
} generativeqc_f12_focal_request_v2;

/** Opaque per-call focal diagnostic report handle with explicit caller-owned lifetime (#3602 §6).
 */
typedef struct generativeqc_f12_focal_report_v1 generativeqc_f12_focal_report_v1;

/** High-level summary of sanity-gate ledger, UHF HOMO, triples model, and slot counts (#3602 §6).
 */
typedef struct generativeqc_f12_focal_report_summary_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t sanity_passed;
  uint32_t sanity_quarantined;
  uint32_t hf_unbound_anion;
  uint32_t has_primary_external_stability;
  generativeqc_f12_stability_status primary_external_stability_status;
  uint32_t has_spin_resolved_homo;
  uint64_t n_valence_electrons;
  double primary_external_lowest_eigenvalue;
  double homo_alpha;
  double homo_beta;
  generativeqc_f12_effective_triples_model effective_triples_model;
  uint32_t reserved;
  /** Null-terminated canonical effective triples model name. */
  char effective_triples_model_name[64];
  /** Null-terminated Köhn (T)-F12 truncation descriptor (empty when Köhn (T)-F12 did not run). */
  char kohn_tf12_truncation[64];
  /** Null-terminated focal slot name described by the single-endpoint (T+) arrays (empty if none).
   */
  char tplus_decomposition_slot[32];
  /** Linear weight of `tplus_decomposition_slot` in the assembled triples energy. */
  double tplus_decomposition_weight;
  size_t quarantine_reason_count;
  size_t warning_count;
  size_t gate_a_hard_count;
  size_t gate_a_warning_count;
  size_t gate_b_hard_count;
  size_t gate_b_warning_count;
  size_t gate_c_hard_count;
  size_t gate_c_warning_count;
  size_t gate_d_hard_count;
  size_t gate_d_warning_count;
  size_t check_status_count;
  size_t slot_count;
  size_t tplus_alpha_count;
  size_t tplus_beta_count;
} generativeqc_f12_focal_report_summary_v1;

/** One entry of the per-check sanity-gate execution ledger (#3602 §6).
 * All string pointers are owned by the parent `generativeqc_f12_focal_report_v1`.
 */
typedef struct generativeqc_f12_sanity_check_status_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t executed;
  uint32_t passed;
  const char* check_name;
  const char* missing_inputs;
  const char* detail;
} generativeqc_f12_sanity_check_status_v1;

/** Per-slot SCF stability, cross-basis projection, split HF, and frozen-core record (#3602 §6).
 * `slot_name` is owned by the parent `generativeqc_f12_focal_report_v1`.
 */
typedef struct generativeqc_f12_focal_slot_report_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const char* slot_name;
  int32_t cardinal;
  uint32_t is_unrestricted;
  uint32_t warm_started;
  uint32_t stability_checked;
  generativeqc_f12_stability_status internal_stability_status;
  uint32_t has_df_hf_energy;
  uint32_t has_hf_cabs_energy;
  generativeqc_f12_frozen_core_selection_method frozen_selection_method;
  uint32_t has_boundary_shell_gap;
  uint32_t reserved;
  uint64_t stability_restarts;
  /** Minimum occupied-subspace singular value (0.0 when `warm_started == 0`). */
  double projection_min_singular_value;
  /** Beta minimum singular value for UHF (0.0 when `warm_started == 0` or RHF). */
  double projection_min_singular_value_beta;
  double internal_lowest_eigenvalue;
  double df_hf_energy;
  double hf_cabs_energy;
  double boundary_shell_gap_eh;
  size_t frozen_alpha_count;
  size_t frozen_beta_count;
} generativeqc_f12_focal_slot_report_v1;

/** @native-contract generativeqc_f12_focal_execute_v2
 * @behavior Execute a canonical layered F12 focal-point transaction with optional caller memory
 * budgets and optional per-call opaque diagnostic report handle (`out_report`).
 * @inputs Validated context, current-ABI v2 request (including embedded v1 base request), v1
 * summary result buffer, optional component/force buffers matching v1 rules, and optional
 * `out_report` pointer receiving a caller-owned opaque handle on success.
 * @outputs Writes v1 result/components/forces identically to v1 and, when `out_report != NULL`,
 * allocates an independent per-call `generativeqc_f12_focal_report_v1*` owning all structured
 * sanity-gate, stability, split-HF, frozen-core, and (T+) metadata.
 * @lifetime Caller owns `*out_report` and must release it with
 * `generativeqc_f12_focal_report_destroy_v1`. No context-wide or thread-local state is shared.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_execute_v2(
    generativeqc_context* context, const generativeqc_f12_focal_request_v2* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces, generativeqc_f12_focal_report_v1** out_report);

/** Borrowed geometry and primary DF-UHF identity used to follow one electronic root. */
typedef struct generativeqc_f12_focal_uhf_reference_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* positions_bohr;
  size_t position_count;
  double df_hf_energy;
  double homo_alpha;
  /** Use zero for an empty beta occupied space. */
  double homo_beta;
  double energy_tolerance;
  double minimum_occupied_overlap;
} generativeqc_f12_focal_uhf_reference_v1;

/** Reproduced reference identity and overlap with the converged displaced occupied spaces. */
typedef struct generativeqc_f12_focal_uhf_reference_result_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  double df_hf_energy;
  double homo_alpha;
  double homo_beta;
  double s_squared;
  double occupied_overlap_alpha;
  double occupied_overlap_beta;
} generativeqc_f12_focal_uhf_reference_result_v1;

/** @native-contract generativeqc_f12_focal_execute_with_uhf_reference_v1
 * @behavior Follow the reference-geometry primary UHF root in one canonical energy-only focal
 * transaction. Replay the primary DF-UHF at the supplied geometry with its OBS, JK basis, and
 * solver controls. Check its energy and spin HOMOs, project both occupied density blocks to
 * the target, then verify both converged primary occupied subspaces by cross-geometry overlap.
 * @inputs Current-ABI v2 focal request with warm starts and internal stability enabled, finite
 * reference positions in primary atom order (3 * natoms), finite DF-UHF energy and spin HOMOs,
 * positive energy tolerance, overlap in (0, 1], and current-ABI output descriptors. Caller
 * host and device memory budgets must be zero because the reference solve is not budgeted.
 * @outputs v2 energy and optional report, plus required reference diagnostics. An empty beta
 * occupied space has unit overlap. Failed identity or continuity checks reject the result.
 * @errors INVALID_ARGUMENT for invalid controls, nonzero budgets, or unsupported force or
 * closed-shell requests, ABI_MISMATCH for invalid headers, NUMERICAL_FAILURE for a different
 * root or failed projection, NOT_IMPLEMENTED for CUDA on CPU-only builds.
 * @lifetime Synchronously borrows all inputs. Destroy optional report with the v1 destroy API.
 * @execution Serialized by the context lock. The reference DF-UHF runs before focal energy work.
 * @units Coordinates are Bohr and energies are Hartree. Overlaps are dimensionless.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_execute_with_uhf_reference_v1(
    generativeqc_context* context, const generativeqc_f12_focal_request_v2* request,
    const generativeqc_f12_focal_uhf_reference_v1* reference,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components,
    generativeqc_f12_focal_uhf_reference_result_v1* reference_result,
    generativeqc_f12_focal_report_v1** out_report);

/** Release an opaque per-call focal diagnostic report handle (NULL-safe). */
GENERATIVEQC_API void generativeqc_f12_focal_report_destroy_v1(
    generativeqc_f12_focal_report_v1* report);

/** Read the top-level summary from an opaque focal diagnostic report. */
GENERATIVEQC_API generativeqc_status
generativeqc_f12_focal_report_get_summary_v1(const generativeqc_f12_focal_report_v1* report,
                                             generativeqc_f12_focal_report_summary_v1* summary);

/** Return a null-terminated sanity-gate message at `index` in `list_kind` (NULL if invalid). */
GENERATIVEQC_API const char* generativeqc_f12_focal_report_get_sanity_message_v1(
    const generativeqc_f12_focal_report_v1* report, generativeqc_f12_sanity_list_kind list_kind,
    size_t index);

/** Read the per-check sanity-gate ledger entry at `index`. */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_check_status_v1(
    const generativeqc_f12_focal_report_v1* report, size_t index,
    generativeqc_f12_sanity_check_status_v1* out_status);

/** Read the per-slot stability, split-HF, and frozen-core metadata record at `slot_index`. */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_slot_v1(
    const generativeqc_f12_focal_report_v1* report, size_t slot_index,
    generativeqc_f12_focal_slot_report_v1* out_slot);

/** Copy resolved frozen orbital indices for `slot_index` (`is_beta != 0` for UHF beta channel). */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_slot_frozen_indices_v1(
    const generativeqc_f12_focal_report_v1* report, size_t slot_index, uint32_t is_beta,
    size_t capacity, uint64_t* out_indices, size_t* out_count);

/** Copy spin- and orbital-ordered per-occupied (T+) decomposition vectors (`M_i`, `F_i`,
 * `E_i^(T)`, `q_i`) for alpha/RHF (`is_beta == 0`) or UHF beta (`is_beta != 0`).
 * Any output vector pointer may be NULL if that array is not needed.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_tplus_orbitals_v1(
    const generativeqc_f12_focal_report_v1* report, uint32_t is_beta, size_t capacity,
    double* out_mp2_occ, double* out_f12_occ, double* out_triples_occ, double* out_scale_factors,
    size_t* out_count);

/** Bitflags for `generativeqc_f12_focal_smooth_dlpno_options_v1::flags` (#3621 §3b). */
enum {
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLED = 1u << 0,
  GENERATIVEQC_F12_SMOOTH_DLPNO_FULL_CANONICAL = 1u << 1,
  GENERATIVEQC_F12_SMOOTH_DLPNO_DISABLE_LOCALIZE_OCCUPIED = 1u << 2,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_MP2_PNO = 1u << 3,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAO_DOMAIN = 1u << 4,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_FITTING = 1u << 5,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_PAIR_SCREENING = 1u << 6,
  GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_T1 = 1u << 7,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TNO_FILTER = 1u << 8,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_SCREENING = 1u << 9,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_TRIPLE_LOCAL_FITTING = 1u << 10,
  GENERATIVEQC_F12_SMOOTH_DLPNO_USE_PAIR_LOCAL_F12 = 1u << 11,
  GENERATIVEQC_F12_SMOOTH_DLPNO_ENABLE_LOCAL_CABS = 1u << 12,
  GENERATIVEQC_F12_SMOOTH_DLPNO_USE_LOCAL_DELTA_CV = 1u << 13
};

/** Versioned Smooth DLPNO focal provider options for `generativeqc_f12_focal_request_v3`
 * (#3621 §3b). Floating-point window fields equal to 0.0 select the documented C++ defaults.
 */
typedef struct generativeqc_f12_focal_smooth_dlpno_options_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t flags;
  uint32_t reserved;
  /** Optional Smooth-slot frozen-core count (0 inherits base request n_frozen_core / policy). */
  uint64_t n_frozen_core;
  /** Smooth C2 quintic CC-PNO window (0 defaults to [1e-7, 3.33e-7]). */
  double pno_n_lo;
  double pno_n_hi;
  /** Independent smooth MP2-PNO window (0 defaults to [5e-9, 1e-8]). */
  double mp2_n_lo;
  double mp2_n_hi;
  /** Smooth PAO virtual domain window (0 defaults to [1e-4, 1e-2]). */
  double pao_lo;
  double pao_hi;
  /** Smooth embedded local fitting window and ridge gamma (0 defaults to [1e-4, 1e-2], 1.0). */
  double fit_lo;
  double fit_hi;
  double fit_gamma;
  /** Smooth occupied-pair screening window (0 defaults to [1e-6, 1e-3]). */
  double pair_lo;
  double pair_hi;
  /** Smooth TNO filter window (0 defaults to [1e-7, 1e-5]). */
  double tno_lo;
  double tno_hi;
  /** Smooth occupied-triple screening window (0 defaults to [1e-7, 1e-4]). */
  double triple_lo;
  double triple_hi;
  /** Smooth triple local fitting window and ridge gamma (0 defaults to [1e-4, 1e-2], 1.0). */
  double triple_fit_lo;
  double triple_fit_hi;
  double triple_fit_gamma;
  /** Smooth basis-invariant local CABS+ window (0 defaults to [1e-4, 1e-2]). */
  double cabs_lo;
  double cabs_hi;
} generativeqc_f12_focal_smooth_dlpno_options_v1;

/** Versioned v3 focal request extending v2 with optional Smooth DLPNO configuration (#3621 §3b).
 */
typedef struct generativeqc_f12_focal_request_v3 {
  uint32_t struct_size;
  uint32_t abi_version;
  generativeqc_f12_focal_request_v2 base;
  /** Optional Smooth DLPNO provider options (NULL disables Smooth DLPNO -> canonical focal). */
  const generativeqc_f12_focal_smooth_dlpno_options_v1* smooth_dlpno;
} generativeqc_f12_focal_request_v3;

/** Smooth DLPNO execution provenance, effective ranks, and CUDA telemetry read from a focal
 * diagnostic report (`generativeqc_f12_focal_report_v1`, #3621 §3b).
 */
typedef struct generativeqc_f12_focal_smooth_dlpno_report_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t used_smooth_dlpno;
  uint32_t is_hybrid_f12_conventional_cc;
  uint32_t is_pair_local_f12;
  uint32_t used_local_delta_cv;
  uint32_t pao_domain_active;
  uint32_t mp2_pno_active;
  uint32_t cc_pno_active;
  uint32_t reserved;
  /** Null-terminated executed Smooth F12/CC method identity (empty on canonical runs). */
  char method_identity[64];
  /** Null-terminated active low-order MP2/MP2-F12 model identity (empty on canonical runs). */
  char low_order_model_identity[64];
  double mean_pao_rank;
  double mean_mp2_pno_rank;
  double mean_pno_rank;
  double mean_local_fit_rank;
  double mean_local_cabs_rank;
  uint64_t correlation_work;
  uint64_t cuda_forward_batches;
  uint64_t cuda_forward_kernels;
  uint64_t cuda_reverse_batches;
  uint64_t cuda_reverse_kernels;
  uint64_t cuda_h2d_bytes;
  uint64_t cuda_d2h_bytes;
  uint64_t cuda_sync_count;
  uint64_t cuda_peak_device_bytes;
} generativeqc_f12_focal_smooth_dlpno_report_v1;

/** @native-contract generativeqc_f12_focal_execute_v3
 * @behavior Execute a canonical or Dual-Domain Smooth DLPNO layered RHF/UHF F12 focal-point
 * transaction (energy-only or energy-plus-forces) on CPU or CUDA contexts with optional host/device
 * memory budgets and caller-owned opaque diagnostic report (`out_report`) (#3621 §3b).
 * @inputs Validated context, current-ABI v3 request (embedding v2/v1 base requests and optional
 * `smooth_dlpno` options), v1 summary result buffer, optional component/force buffers, and optional
 * `out_report` handle output.
 * @outputs Atomically writes energies, diagnostics, per-stage executed backends, components,
 * requested Cartesian forces (-dE/dR, Hartree/Bohr), and optional
 * `generativeqc_f12_focal_report_v1` containing sanity-gate, stability, split-HF, frozen-core,
 * (T+), and Smooth DLPNO provenance.
 * @errors INVALID_ARGUMENT for NULL/inconsistent inputs, unknown flags, non-finite or inverted
 * Smooth DLPNO windows, or unsupported combinations; ABI_MISMATCH for incompatible struct headers;
 * NOT_IMPLEMENTED for CUDA context on CPU-only build.
 * @lifetime Borrows all inputs and output buffers synchronously; caller owns `*out_report` and must
 * release it with `generativeqc_f12_focal_report_destroy_v1`. Existing v1/v2 callers are
 * unaffected.
 * @execution Synchronous and serialized by the context lock. Zero Python execution.
 * @units Energies are Hartree, forces are Hartree/Bohr, slater_beta is bohr^-1.
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_execute_v3(
    generativeqc_context* context, const generativeqc_f12_focal_request_v3* request,
    generativeqc_f12_focal_result_v1* output, size_t component_capacity,
    generativeqc_f12_focal_component_v1* components, size_t force_count, double* total_forces,
    double* component_forces, generativeqc_f12_focal_report_v1** out_report);

/** Read Smooth DLPNO provenance, ranks, and CUDA telemetry from an opaque focal report (#3621 §3b).
 */
GENERATIVEQC_API generativeqc_status generativeqc_f12_focal_report_get_smooth_dlpno_v1(
    const generativeqc_f12_focal_report_v1* report,
    generativeqc_f12_focal_smooth_dlpno_report_v1* out_smooth);

#ifdef __cplusplus
}
#endif

#endif  // GENERATIVEQC_F12_H
