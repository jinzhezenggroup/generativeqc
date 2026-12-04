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
  /** Eigenvalue threshold for CABS+ canonical orthogonalization (0 defaults to 1e-6). */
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

#ifdef __cplusplus
}
#endif

#endif  // GENERATIVEQC_F12_H
