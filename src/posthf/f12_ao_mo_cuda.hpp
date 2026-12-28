#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "solver/cuda_dd_orbital_ops.hpp"

namespace generativeqc::f12 {

#if GENERATIVEQC_HAS_CUDA

/** Project AO three-center tensor `[n_ao^2, n_aux]` to occupied-left RI-MO slices
 *  `out_by_occ[i][a * n_ri + p] = (C_occ^T AO[a] C_ri)[i, p]`.
 *  With `n_occ_ao > 0`, occupied coefficient rows `[n_occ_ao, n_ao)` are structural zeros
 *  and only the first `n_occ_ao` rows of each AO matrix are read. Zero uses `n_ao`. */
void transform_occ_ri_three_center_cuda(
    int device_id, const double* ao_three_center_mnq, std::size_t n_ao, std::size_t n_aux,
    std::span<const double> c_occ_ri, std::span<const double> c_ri, std::size_t n_occ,
    std::size_t n_ri, std::vector<std::vector<double>>& out_by_occ,
    std::size_t device_budget_bytes = 0, bool compensated_c_ri = false, std::size_t n_occ_ao = 0);

/** Project OBS subblock `[0..n_obs_ao, 0..n_obs_ao]` of AO three-center tensor `[n_ri_ao^2, n_aux]`
 *  to full OBS MO space `out_aux_mo_mo[a, p, q] = (C_obs^T AO_obs[a] C_obs)[p, q]` on CUDA. */
void transform_obs_mo_three_center_cuda(int device_id, const double* ao_three_center_mnq,
                                        std::size_t n_ri_ao, std::size_t n_obs_ao,
                                        std::size_t n_aux, std::span<const double> c_obs,
                                        std::size_t n_mo, double* out_aux_mo_mo,
                                        std::size_t device_budget_bytes = 0);

/** Pull back occupied-left RI-MO 3-center cotangent `bar_t_occ[n_aux_total, n_occ, n_ri]` over
 *  auxiliary slice `[row_begin, row_begin + row_count)`.
 *  Accumulates all RI coefficient rows into `bar_c_ri_io[n_ao, n_ri]`. The occupied
 *  coefficient contribution to its first `n_occ` columns and the increments to
 *  `bar_3c_ao_mnq_io[n_ao^2, row_count]` are restricted to the first `n_occ_ao` AO
 *  rows. Zero uses `n_ao`. */
void pullback_occ_ri_three_center_cuda(
    int device_id, const double* bar_t_occ_full, const double* ao_three_center_mnq,
    std::size_t n_ao, std::size_t row_begin, std::size_t row_count,
    std::span<const double> c_occ_ri, std::span<const double> c_ri, std::size_t n_occ,
    std::size_t n_ri, std::vector<double>& bar_c_ri_io, std::vector<double>& bar_3c_ao_mnq_io,
    std::size_t device_budget_bytes = 0, bool compensated_c_ri = false,
    std::vector<double>* bar_c_ri_lo_io = nullptr, std::size_t n_occ_ao = 0);

/** Pull back OBS-MO 3-center cotangent `bar_raw_obs[n_aux_total, n_mo, n_mo]` over auxiliary slice
 *  `[row_begin, row_begin + row_count)` on CUDA:
 *   - accumulates `bar_c_ri_io[0..n_obs_ao, 0..n_mo]`,
 *   - accumulates `bar_3c_ao_mnq_io[(mu * n_ri_ao + nu) * row_count + la]`. */
void pullback_obs_mo_three_center_cuda(int device_id, const double* bar_raw_obs_full,
                                       const double* ao_three_center_mnq, std::size_t n_ri_ao,
                                       std::size_t n_obs_ao, std::size_t row_begin,
                                       std::size_t row_count, std::span<const double> c_obs,
                                       std::size_t n_mo, std::size_t n_ri,
                                       std::vector<double>& bar_c_ri_io,
                                       std::vector<double>& bar_3c_ao_mnq_io,
                                       std::size_t device_budget_bytes = 0);

/** Dense metric application out = alpha * W^T * round64(W * rhs) + beta * out.
 *  Both products use DD accumulation with the same FP64 boundary as two dd_gemm_cuda calls.
 *  rhs and out are disjoint or identical row-major [naux, cols] arrays. The two device panels
 *  share a byte limit (default and maximum 512 MiB), excluding the dense [naux, naux] W. */
void apply_dense_metric_inverse_dd_cuda(int device_id, std::size_t naux, std::size_t cols,
                                        const double* w, const double* rhs, double* out,
                                        double alpha, double beta, std::size_t panel_bytes = 0);

/** Exact 106-bit IEEE-754 strided-batched double-double GEMM on CUDA:
 *  launches `batch` independent `[m, n] = alpha * op(A_p) * op(B_p) + beta * C_p` tiles in one
 *  3D kernel launch with a single stream synchronization. `stride_a == 0` or `stride_b == 0`
 *  broadcasts a single matrix across all batches. */
void dd_gemm_batched_cuda(int device_id, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                          std::size_t k, double alpha, const double* a, std::size_t lda,
                          std::size_t stride_a, const double* b, std::size_t ldb,
                          std::size_t stride_b, double beta, double* c, std::size_t ldc,
                          std::size_t stride_c, std::size_t batch);

/** Exact 106-bit IEEE-754 double-double factored metric inverse `out = beta * out + alpha * W^T (W
 * * rhs)` on CUDA, retaining full `(hi, lo)` double-double intermediates between `W * rhs` and `W^T
 * * tmp`. */
void apply_inv_cholesky_metric_inverse_dd_cuda(int device_id, std::size_t naux, std::size_t cols,
                                               const double* w_lower, const double* rhs,
                                               double* out, double alpha, double beta);

/** Exact 106-bit IEEE-754 double-double AO Coulomb matrix-vector accumulation across tiles:
 *  `(j_hi, j_lo)[row] += sum_{col=0}^{n_cols-1} ao_mnq[row * n_cols + col] * (q_hi[col] +
 * q_lo[col])`. */
void accum_j_ao_dd_cuda(int device_id, std::size_t n_rows, std::size_t n_cols, const double* ao_mnq,
                        const double* q_hi, const double* q_lo, double* j_hi_io, double* j_lo_io);

/** Compute the PSD Gram matrix `out[n_cols, n_cols] = B[k_rows, n_cols]^T * B[k_rows, n_cols]`
 *  on CUDA via row-slabbed cuBLAS DGEMM (single upload of `B`, <= 512 MiB slab). */
void gram_bt_b_cuda(int device_id, std::size_t k_rows, std::size_t n_cols, const double* b,
                    double* out_nn);

/** Exact 106-bit IEEE-754 double-double PSD Gram matrix on CUDA:
 *  `out[n_cols, n_cols] = B[k_rows, n_cols]^T * B[k_rows, n_cols]` (row-slabbed <= 256 MiB,
 *  accumulating 106-bit `(hi, lo)` across slabs with bitwise symmetry). */
void dd_gram_bt_b_cuda(int device_id, std::size_t k_rows, std::size_t n_cols, const double* b,
                       double* out_nn);

/** Exact 106-bit IEEE-754 double-double bilateral matrix transform on CUDA:
 *  - `trans_c == false`: `out[m_l, m_r] = beta * out + C_L^T * (M_hi + M_lo) * C_R`
 *      (`C_L: [n_ao, m_l]`, `C_R: [n_ao, m_r]`, `M: [n_ao, n_ao]`).
 *  - `trans_c == true`:  `out[n_ao, n_ao] = beta * out + C_L * (M_hi + M_lo) * C_R^T`
 *      (`C_L: [n_ao, m_l]`, `C_R: [n_ao, m_r]`, `M: [m_l, m_r]`).
 *  Retains full 106-bit `(T_hi, T_lo)` intermediate on device between the two products.
 *  `m_lo` may be `nullptr` for plain FP64 `M`. */
void dd_bilateral_transform_cuda(int device_id, bool trans_c, std::size_t n_ao, std::size_t m_l,
                                 std::size_t m_r, const double* c_l, const double* c_r,
                                 const double* m_hi, const double* m_lo, double beta, double* out);

/** Exact 106-bit IEEE-754 double-double triple product on CUDA:
 *  `out[n_ao, n_out] = beta * out + (M_hi + M_lo)[n_ao, n_ao] * C[n_ao, m_mid] * op(B)[m_mid,
 * n_out]` retaining full 106-bit `(T_hi, T_lo) = (M_hi + M_lo) * C` on device. `m_lo` and `out_lo`
 * may be `nullptr`. */
void dd_chain_right_cuda(int device_id, bool trans_b, std::size_t n_ao, std::size_t m_mid,
                         std::size_t n_out, const double* m_hi, const double* m_lo,
                         const double* c_mat, const double* b_mat, double beta, double* out_hi,
                         double* out_lo = nullptr);

/** Exact 106-bit IEEE-754 double-double GEMM with optional `(hi, lo)` inputs and `(hi, lo)` output:
 *  `(C_hi, C_lo)[m, n] = beta * (C_hi, C_lo) + alpha * op(A_hi + A_lo) * op(B_hi + B_lo)`.
 *  Any of `a_lo`, `b_lo`, `c_lo` may be `nullptr`. `alpha` must be `1.0`, `-1.0`, or `-2.0` (`beta`
 * in `{0.0, 1.0}`). */
void dd_gemm_hilo_cuda(int device_id, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                       std::size_t k, double alpha, const double* a_hi, const double* a_lo,
                       std::size_t lda, const double* b_hi, const double* b_lo, std::size_t ldb,
                       double beta, double* c_hi, double* c_lo, std::size_t ldc);

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::f12
