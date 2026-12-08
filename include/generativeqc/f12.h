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
  GENERATIVEQC_F12_TRIPLES_KOHN_TF12_ENERGY_ONLY = 3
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

#ifdef __cplusplus
}
#endif

#endif  // GENERATIVEQC_F12_H
