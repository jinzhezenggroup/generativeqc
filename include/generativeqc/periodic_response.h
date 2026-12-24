#ifndef GENERATIVEQC_PERIODIC_RESPONSE_H
#define GENERATIVEQC_PERIODIC_RESPONSE_H

#include <stddef.h>
#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @native-contract generativeqc_calculation_periodic_cpks_hvp_v1
 * @behavior Compute a periodic Kohn-Sham atomic Hessian-vector product (H * v)
 * at fixed direct lattice by solving the analytic matrix-free Coupled-Perturbed
 * Kohn-Sham (CPKS / Sternheimer) linear-response equations for the orbital and
 * density response from the last converged periodic SCF state on calculation
 * (without running SCF along displaced geometries), contracted with fixed-density
 * central directional skeleton and Hellmann-Feynman force derivatives on the CPU
 * host. Admits converged closed-shell fixed-occupation periodic RKS CPU or CUDA
 * SCF states.
 * @inputs calculation is a nonnull periodic DFT calculation with a retained
 * converged SCF state; direction points to direction_len == 3 * natoms finite
 * FP64 Cartesian direction components; tolerance > 0 and max_iterations >= 1 bound
 * the Sternheimer PCG linear-response residual and iteration cap (not the
 * fixed-density directional step); hvp_out points to 3 * natoms FP64 slots;
 * iterations_out and residual_out are optional.
 * @outputs Writes the Hessian-vector product (d^2 E / dR^2) * v into hvp_out and
 * optionally records PCG iteration count and final linear-response residual norm.
 * @lifetime Borrows calculation without mutating its retained converged SCF state;
 * writes strictly into caller-owned output buffers.
 * @errors INVALID_ARGUMENT for null required pointers, mismatched direction_len,
 * non-finite direction, or invalid tolerance/max_iterations; NOT_IMPLEMENTED for
 * non-periodic, unrestricted (UKS), smeared metallic, or unadmitted calculations;
 * OUT_OF_MEMORY if configured dispersion or density-fitting budgets are exceeded;
 * NUMERICAL_FAILURE or INTERNAL_ERROR if response evaluation fails or overflows.
 * @execution Synchronous CPU host response evaluation (including when calculation
 * converged on CUDA); serialize calls involving the same calculation/context.
 * @units direction is a dimensionless Cartesian atomic direction vector; hvp_out
 * is in Hartree / Bohr^2 (scaling linearly to Hartree / Bohr if direction carries
 * Bohr displacement units); tolerance and residual_out are atomic-unit norms.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_periodic_cpks_hvp_v1(
    const generativeqc_calculation* calculation, const double* direction, size_t direction_len,
    double tolerance, uint32_t max_iterations, double* hvp_out, uint32_t* iterations_out,
    double* residual_out);

/** @native-contract generativeqc_calculation_periodic_dfpt_qpoint_v1
 * @behavior Compute the primitive-cell harmonic force-constant matrix Phi(q) at
 * an arbitrary fractional phonon wavevector q_fractional[3] via Density-Functional
 * Perturbation Theory (DFPT) directly on the primitive unit cell on the CPU host
 * without supercell expansion. At Gamma (q = 0), delegates to CPKS HVP across all
 * 3 * natoms Cartesian modes (admitting all closed-shell fixed-occupation periodic
 * RKS functionals including hybrids, ECPs, and D3/D4); at nonzero q, uses analytic
 * q-modulated Hermite integral and Becke XC contractions for all-electron
 * semilocal periodic RKS without dispersion.
 * @inputs calculation is a nonnull periodic DFT calculation with a retained
 * converged primitive-cell SCF state (CPU or CUDA); q_fractional points to 3
 * finite FP64 fractional reciprocal coordinates; tolerance > 0 and
 * max_iterations >= 1 bound the coupled Sternheimer PCG solve; fc_re_out and
 * fc_im_out each point to (3 * natoms)^2 FP64 slots; iterations_out,
 * residual_out, and raw_symmetry_error_out are optional.
 * @outputs Writes the row-major complex Hermitian cell-origin force-constant matrix
 * Phi_{k1 alpha, k2 beta}(q) = sum_R Phi(0 k1 alpha, R k2 beta) exp(+i q.R) into
 * fc_re_out and fc_im_out, plus optional iteration count, residual norm, and
 * pre-symmetrization Hermiticity residual max |Phi_raw - Phi_raw^H|.
 * @lifetime Borrows calculation without mutating its retained converged SCF state;
 * writes strictly into caller-owned output buffers.
 * @errors INVALID_ARGUMENT for null required pointers, non-finite q_fractional,
 * or invalid tolerance/max_iterations; NOT_IMPLEMENTED for non-periodic, UKS,
 * smeared metallic, or nonzero-q hybrid/ECP/dispersion configurations;
 * OUT_OF_MEMORY if configured dispersion or density-fitting budgets are exceeded;
 * NUMERICAL_FAILURE or INTERNAL_ERROR on missing converged state or solver failure.
 * @execution Synchronous CPU host response evaluation (including when calculation
 * converged on CUDA); serialize calls involving the same calculation/context.
 * @units q_fractional is in dimensionless fractional reciprocal-lattice units;
 * fc_re_out and fc_im_out are in Hartree / Bohr^2.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_periodic_dfpt_qpoint_v1(
    const generativeqc_calculation* calculation, const double* q_fractional, double tolerance,
    uint32_t max_iterations, double* fc_re_out, double* fc_im_out, uint32_t* iterations_out,
    double* residual_out, double* raw_symmetry_error_out);

#ifdef __cplusplus
}
#endif

#endif  // GENERATIVEQC_PERIODIC_RESPONSE_H
