#pragma once

#include <cstddef>
#include <vector>

#include "tensor/cpu_linalg.hpp"
#include "tensor/symmetric_matrix_function.hpp"

namespace generativeqc::integrals {
/** Conditioning diagnostics and whitening factor W of (P|Q).
 *
 * For full-rank whitening (`effective_rank == dimension`, as returned by
 * `factor_density_fitting_metric_ri_whitener`), `W J W^T = I`.
 * For truncated whitening (`effective_rank < dimension`, as allowed by
 * `factor_density_fitting_metric`), `W J W^T` is the identity only on the
 * retained eigenspace (an orthogonal projector in the original auxiliary space).
 */
struct DensityFittingMetricFactor {
  std::size_t dimension{};
  std::size_t effective_rank{};
  double absolute_threshold{};
  double condition_number{};
  /** False when the fixed cutoff cannot resolve the derivative's active branch.
   * Values remain usable; callers must not silently change a fitted Hamiltonian
   * after its initial preparation to recover a response. */
  bool response_valid{};
  /** Whitening factor W [dimension, dimension] stored row-major.
   * Symmetric J^{-1/2} by default; lower-triangular L^{-1} when
   * `used_inverse_cholesky` is true. */
  std::vector<double> inverse_square_root;
  /** True when full-rank inverse-Cholesky whitening (W = L^{-1}) was selected on
   * an ill-conditioned SPD metric retry (#3529). */
  bool used_inverse_cholesky{false};
  /** Max-abs residual ||W J W^T - I||_max when verified on full-rank RI metrics. */
  double whitening_residual{0.0};
  /** Optional symmetric eigenpairs retained only when `retain_eigenpairs` is
   * requested and symmetric whitening (`!used_inverse_cholesky`) succeeded, so
   * derivative pullbacks reuse the exact same eigensystem without a second solve. */
  std::vector<double> eigenvalues;
  std::vector<double> eigenvectors;
};

/** Factor a Coulomb metric using its fixed relative spectral cutoff.
 * Shared by SCF and correlated response; no SCF iteration policy is owned here. */
DensityFittingMetricFactor factor_density_fitting_metric(const std::vector<double>& metric,
                                                         std::size_t dimension,
                                                         double relative_threshold = 1.0e-10);

/** Factor a full-rank RI Coulomb metric with inverse-Cholesky retry (#3529).
 *
 * 1. Enforces the fail-closed full-rank floor `min_ev > max(1e-15, retry_relative_threshold *
 * max_ev)` before either whitening branch so truly rank-deficient metrics are always rejected even
 *    when a caller sets `relative_threshold < retry_relative_threshold`.
 * 2. Attempts standard symmetric J^{-1/2} whitening at `relative_threshold` and
 *    verifies ||W J W^T - I||_max <= `residual_tolerance`.
 * 3. On ill-conditioned full-rank SPD metrics (e.g., Al aug-cc-pwCVTZ-RIFIT with
 *    cond(J) ~ 3e10 where symmetric eigendecomposition loses accuracy or falls
 *    below `relative_threshold`), retries via inverse Cholesky W = L^{-1},
 *    verifying ||W J W^T - I||_max <= `residual_tolerance`.
 * 4. Fails closed (throws std::runtime_error) on truly rank-deficient metrics or
 *    when the whitening residual guard is violated.
 */
DensityFittingMetricFactor factor_density_fitting_metric_ri_whitener(
    const std::vector<double>& metric, std::size_t dimension, double relative_threshold = 1.0e-10,
    double retry_relative_threshold = 1.0e-12, double residual_tolerance = 2.0e-7,
    bool retain_eigenpairs = false, const tensor::CpuLinalgPlan& plan = {});

/** Exact full-rank metric derivative pullback for J^{-1} = W^T W:
 * given cotangent `bar_j_inv` w.r.t. J^{-1}, returns `bar_j = -J^{-1} sym(bar_j_inv) J^{-1}`.
 * Gauge-invariant for both symmetric J^{-1/2} and inverse-Cholesky W = L^{-1}.
 */
std::vector<double> density_fitting_full_rank_inverse_response(
    const DensityFittingMetricFactor& factor, const std::vector<double>& bar_j_inv,
    const tensor::CpuLinalgPlan& plan = {});

/** Exact full-rank metric derivative pullback through the RI whitener W (#3529):
 * given cotangent `bar_w` w.r.t. W (row-major [dimension, dimension]), returns
 * symmetric `bar_j` w.r.t. the Coulomb metric J = (W^T W)^{-1}.
 * - When `factor.used_inverse_cholesky` is true (W = L^{-1}, L L^T = J), evaluates
 *   the exact inverse-Cholesky pullback `bar_J = W^T K W` with
 *   `K_{ij} = K_{ji} = -0.5 * (bar_W W^T)_{ij}` for `i >= j`.
 * - When `factor.used_inverse_cholesky` is false (symmetric W = J^{-1/2}), requires
 *   retained eigenpairs (`retain_eigenpairs = true`) and evaluates the exact full-rank
 *   Daleckii-Krein pullback in that eigenbasis.
 */
std::vector<double> density_fitting_ri_whitener_response(const DensityFittingMetricFactor& factor,
                                                         const std::vector<double>& bar_w,
                                                         const tensor::CpuLinalgPlan& plan = {});

/** Validate a supplied spectral value and apply its fixed-branch response.
 * Retained/discarded cross terms and unresolved rank crossings follow the
 * shared symmetric-matrix VJP contract. The eigensolver stays deterministic. */
std::vector<double> density_fitting_metric_response(
    const std::vector<double>& metric, const std::vector<double>& function_value_matrix,
    const std::vector<double>& response, std::size_t dimension, double relative_threshold,
    tensor::SymmetricMatrixFunction function);
}  // namespace generativeqc::integrals
