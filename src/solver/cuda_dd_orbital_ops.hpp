#pragma once

#include <cstddef>
#include <memory>
#include <span>

namespace generativeqc::f12 {

#if GENERATIVEQC_HAS_CUDA

/** Exact 106-bit IEEE-754 double-double GEMM on CUDA:
 *  `C[m, n] = alpha * op(A) * op(B) + beta * C[m, n]` (row-major).
 *  Set `allow_ozaki_s16 = false` for bit-exact scalar DD106 SCF/CABS polish paths. */
void dd_gemm_cuda(int device_id, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                  std::size_t k, double alpha, const double* a, std::size_t lda, const double* b,
                  std::size_t ldb, double beta, double* c, std::size_t ldc,
                  bool allow_ozaki_s16 = true);

/** Exact 106-bit IEEE-754 double-double lower-triangular whitening on CUDA:
 *  - when `trans_rhs == false`: `out[p, col] = sum_{q <= p} w_lower[p, q] * rhs[q, col]`
 *  - when `trans_rhs == true`:  `out[p, col] = sum_{q <= p} w_lower[p, q] * rhs[col, q]`
 *  When `upper_transpose == true`, applies `W^T` (`sum_{q >= p} w_lower[q, p] * rhs[q, col]`). */
void whiten_triangular_dd_cuda(int device_id, std::size_t naux, std::size_t ncols,
                               const double* w_lower, const double* rhs, bool trans_rhs,
                               bool upper_transpose, double* out);

/** Transform auxiliary-major AO three-center tensor `b_ao[n_aux, nbf, nbf]` into
 *  `b_mo[n_aux, n_mo, n_mo]` (`C^T * b_ao[p] * C`) on CUDA via strided batched cuBLAS GEMM. */
void transform_aux_ao_to_mo_cuda(int device_id, const double* b_ao_p_mn, std::size_t n_aux,
                                 std::size_t nbf, std::span<const double> c_mo, std::size_t n_mo,
                                 double* b_mo_p_pq);

/** Device-resident RHF orbital Hessian operator for both Seeger-Pople stability Davidson and
 *  RHF CPHF:
 *    y[i, a] = (eps[o+a] - eps[i]) x[i, a]
 *            + coulomb_factor * sum_p B_ov[p, i, a] <B_ov[p], x>
 *            - sum_p (B_oo[p] x B_vv[p]^T + (B_ov[p] x^T) B_ov[p])[i, a].
 */
class RhfOrbitalHessianCuda {
 public:
  RhfOrbitalHessianCuda(int device_id, std::span<const double> b_mo, std::span<const double> eps,
                        std::size_t n_aux, std::size_t n_mo, std::size_t n_occ);
  ~RhfOrbitalHessianCuda() noexcept;

  RhfOrbitalHessianCuda(const RhfOrbitalHessianCuda&) = delete;
  RhfOrbitalHessianCuda& operator=(const RhfOrbitalHessianCuda&) = delete;

  void apply(std::span<const double> x_ov, std::span<double> y_ov, double coulomb_factor);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Device-resident UHF orbital Hessian operator for Seeger-Pople DF-UHF internal stability
 *  Davidson and coupled DF-UHF CPHF (main molecular gradient & ΔCV/ΔSR):
 *    y_s[i, a] = (eps_s[o_s + a] - eps_s[i]) x_s[i, a]
 *              + 2 * sum_p B_ov_s[p, i, a] * (<B_ov_a[p], x_a> + <B_ov_b[p], x_b>)
 *              - sum_p (B_oo_s[p] x_s B_vv_s[p]^T + (B_ov_s[p] x_s^T) B_ov_s[p])[i, a].
 *  Input/output vectors are concatenated [alpha (o_a * v_a), beta (o_b * v_b)] in (i * v + a)
 * order.
 */
class UhfOrbitalHessianCuda {
 public:
  UhfOrbitalHessianCuda(int device_id, std::span<const double> b_mo_a,
                        std::span<const double> b_mo_b, std::span<const double> eps_a,
                        std::span<const double> eps_b, std::size_t n_aux, std::size_t n_mo,
                        std::size_t n_occ_a, std::size_t n_occ_b);
  ~UhfOrbitalHessianCuda() noexcept;

  UhfOrbitalHessianCuda(const UhfOrbitalHessianCuda&) = delete;
  UhfOrbitalHessianCuda& operator=(const UhfOrbitalHessianCuda&) = delete;

  void apply(std::span<const double> x_ov_ab, std::span<double> y_ov_ab);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::f12
