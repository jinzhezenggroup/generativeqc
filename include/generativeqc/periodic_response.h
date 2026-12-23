#ifndef GENERATIVEQC_PERIODIC_RESPONSE_H
#define GENERATIVEQC_PERIODIC_RESPONSE_H

#include <stddef.h>
#include <stdint.h>

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @native-contract generativeqc_calculation_periodic_cpks_hvp_v1
 * @behavior Compute an analytic periodic Kohn-Sham atomic Hessian-vector product
 * (H * v) at fixed direct lattice via matrix-free Coupled-Perturbed Kohn-Sham
 * (CPKS / Sternheimer) linear response from the last converged periodic SCF state
 * on calculation without running SCF along displaced geometries.
 * @inputs calculation is a nonnull periodic DFT calculation with a retained
 * converged SCF state; direction points to direction_len == 3 * natoms finite
 * FP64 displacement components; tolerance > 0 and max_iterations >= 1 bound the
 * Sternheimer PCG solve; hvp_out points to 3 * natoms FP64 slots; iterations_out
 * and residual_out are optional.
 * @outputs Writes the Hessian-vector product (d^2 E / dR^2) * v into hvp_out and
 * optionally records PCG iteration count and final residual norm.
 * @lifetime Borrows calculation without mutating its retained converged SCF state;
 * writes strictly into caller-owned output buffers.
 * @errors INVALID_ARGUMENT for null required pointers, mismatched direction_len,
 * non-finite direction, or invalid tolerance/max_iterations; NOT_IMPLEMENTED for
 * non-periodic or unadmitted calculations; INTERNAL_ERROR or mapped native status
 * if no converged state is retained or linear response fails.
 * @execution Synchronous; serialize calls involving the same calculation/context.
 * @units direction is in Bohr; hvp_out is in Hartree / Bohr^2; tolerance and
 * residual_out are dimensionless/atomic-unit residual norms.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_periodic_cpks_hvp_v1(
    const generativeqc_calculation* calculation, const double* direction, size_t direction_len,
    double tolerance, uint32_t max_iterations, double* hvp_out, uint32_t* iterations_out,
    double* residual_out);

/** @native-contract generativeqc_calculation_periodic_dfpt_qpoint_v1
 * @behavior Compute the primitive-cell harmonic force-constant matrix Phi(q) at
 * an arbitrary fractional phonon wavevector q_fractional[3] via Density-Functional
 * Perturbation Theory (DFPT) directly on the primitive unit cell without supercell
 * expansion.
 * @inputs calculation is a nonnull periodic DFT calculation with a retained
 * converged primitive-cell SCF state; q_fractional points to 3 finite FP64
 * fractional reciprocal coordinates; tolerance > 0 and max_iterations >= 1 bound
 * the coupled Sternheimer PCG solve; fc_re_out and fc_im_out each point to
 * (3 * natoms)^2 FP64 slots; iterations_out and residual_out are optional.
 * @outputs Writes the row-major complex Hermitian cell-origin force-constant matrix
 * Phi_{k1 alpha, k2 beta}(q) = sum_R Phi(0 k1 alpha, R k2 beta) exp(+i q.R) into
 * fc_re_out and fc_im_out, plus optional iteration count and residual norm.
 * @lifetime Borrows calculation without mutating its retained converged SCF state;
 * writes strictly into caller-owned output buffers.
 * @errors INVALID_ARGUMENT for null required pointers, non-finite q_fractional,
 * or invalid tolerance/max_iterations; NOT_IMPLEMENTED for non-periodic or
 * unadmitted methods/configurations; INTERNAL_ERROR or mapped native status on
 * missing converged state or solver failure.
 * @execution Synchronous; serialize calls involving the same calculation/context.
 * @units q_fractional is in dimensionless fractional reciprocal-lattice units;
 * fc_re_out and fc_im_out are in Hartree / Bohr^2.
 */
GENERATIVEQC_API generativeqc_status generativeqc_calculation_periodic_dfpt_qpoint_v1(
    const generativeqc_calculation* calculation, const double* q_fractional, double tolerance,
    uint32_t max_iterations, double* fc_re_out, double* fc_im_out, uint32_t* iterations_out,
    double* residual_out);

#ifdef __cplusplus
}
#endif

#endif  // GENERATIVEQC_PERIODIC_RESPONSE_H
