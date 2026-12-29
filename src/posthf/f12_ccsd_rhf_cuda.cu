// clang-format off
// Keep unbatched tall-skinny AOT (T) fallback and sensitive MP2-F12 pair contractions on native
// FP64; CCSD core/tiled kernels and batched (T) route large GEMMs to Ozaki-II CRT+ESC (s=16,
// 16 INT8 MACs) on NVIDIA CUDA while CuMetal retains direct tensor::borrowed_* dispatch.
#include <chrono>

#include "f12/generated_f12_mp2_molecular_pair_cuda.cuh"
#include "f12/generated_f12_rhf_triples_cuda.cuh"
#include "generativeqc/generativeqc.hpp"
#include "tensor/cuda_ozaki_ii.hpp"
#include "tensor/cuda_ozaki_int8.cuh"
#if !defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) || !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
#define GENERATIVEQC_AOT_CUDA_DGEMM_HOOK generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_if_profitable
#endif
#include "f12/generated_f12_df_rccsd_core_cuda.cuh"
#include "f12/generated_f12_df_rccsd_tiled_cuda.cuh"
#include "posthf/f12_ccsd_cuda_common.cuh"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_rhf_aux_plan.hpp"
#include "posthf/f12_rhf_pair_plan.hpp"
#include "posthf/f12_rhf_vjp_profile.hpp"
#include "runtime/f12_profile.hpp"
// clang-format on

namespace generativeqc::f12::detail {
using namespace cc_cuda;
namespace {

__global__ void k_cc_cast_f64_to_f32(const double* src, float* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = static_cast<float>(src[i]);
}

__global__ void k_cc_accum_f32_to_f64(double* dst, const float* src, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] += static_cast<double>(src[i]);
}

__global__ void k_cc_sub_f64(const double* a, const double* b, double* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = a[i] - b[i];
}

inline void launch_sub_f64(const double* a, const double* b, double* dst, std::size_t n,
                           cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_sub_f64<<<blocks, kThreads, 0, stream>>>(a, b, dst, n);
}

inline void cc_rm_gemm_f64(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                           std::size_t n, std::size_t k, double alpha, const double* a,
                           const double* b, double beta, double* c, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(tensor::borrowed_dgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m),
                                      static_cast<int>(k), alpha, b, ldb, a, lda, beta, c, ldc),
               context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, b, ldb, beta, c, ldc),
               context);
#endif
}

inline void cc_rm_gemm_f32(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                           std::size_t n, std::size_t k, float alpha, const float* a,
                           const float* b, float beta, float* c, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(tensor::borrowed_sgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m),
                                      static_cast<int>(k), alpha, b, ldb, a, lda, beta, c, ldc),
               context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_sgemm_row_major_if_enabled(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, b, ldb, beta, c, ldc),
               context);
#endif
}

inline void cc_rm_gemm_batched_f64(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                                   std::size_t n, std::size_t k, double alpha, const double* a,
                                   long long stride_a, const double* b, long long stride_b,
                                   double beta, double* c, long long stride_c, std::size_t batch,
                                   const char* context) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(
      tensor::borrowed_dgemm_strided_batched(
          handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha,
          b, ldb, stride_b, a, lda, stride_a, beta, c, ldc, stride_c, static_cast<int>(batch)),
      context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                   stride_c, static_cast<int>(batch)),
               context);
#endif
}

inline void cc_rm_gemm_batched_f32(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                                   std::size_t n, std::size_t k, float alpha, const float* a,
                                   long long stride_a, const float* b, long long stride_b,
                                   float beta, float* c, long long stride_c, std::size_t batch,
                                   const char* context) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
  check_cublas(
      tensor::borrowed_sgemm_strided_batched(
          handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha,
          b, ldb, stride_b, a, lda, stride_a, beta, c, ldc, stride_c, static_cast<int>(batch)),
      context);
}

inline void launch_cast_f64_to_f32(const double* src, float* dst, std::size_t n,
                                   cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_cast_f64_to_f32<<<blocks, kThreads, 0, stream>>>(src, dst, n);
}

inline void launch_accum_f32_to_f64(double* dst, const float* src, std::size_t n,
                                    cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_accum_f32_to_f64<<<blocks, kThreads, 0, stream>>>(dst, src, n);
}

__device__ inline void decode_upper_pair(std::size_t p, std::size_t o, std::size_t& i_out,
                                         std::size_t& j_out) {
  const std::size_t n_pair = o * (o + 1) / 2;
  const std::size_t k = n_pair - 1 - p;
  std::size_t r = static_cast<std::size_t>((sqrt(8.0 * static_cast<double>(k) + 1.0) - 1.0) * 0.5);
  while ((r + 1) * (r + 2) / 2 <= k) ++r;
  while (r * (r + 1) / 2 > k) --r;
  const std::size_t i = o - 1 - r;
  const std::size_t row_start = i * o - i * (i - 1) / 2;
  i_out = i;
  j_out = i + (p - row_start);
}

template <typename DstScalar>
__global__ void k_cc_pack_tau_upper(const double* tau, DstScalar* tau_p, std::size_t n_pair,
                                    std::size_t o, std::size_t vv, const double* anchor) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_pair * vv;
  if (idx >= total) return;
  const std::size_t p = idx / vv;
  const std::size_t cd = idx % vv;
  std::size_t i = 0, j = 0;
  decode_upper_pair(p, o, i, j);
  const double value = tau[(i * o + j) * vv + cd];
  // The delta must be formed in FP64 before the existing single conversion.
  tau_p[idx] = static_cast<DstScalar>(anchor ? value - anchor[idx] : value);
}

__global__ void k_cc_unpack_d05_upper_slice(const double* d05_slice, double* c_d05, std::size_t p0,
                                            std::size_t pb, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pb * vv;
  if (idx >= total) return;
  const std::size_t p_loc = idx / vv;
  const std::size_t ab = idx % vv;
  const std::size_t a = ab / v;
  const std::size_t b = ab % v;
  std::size_t i = 0, j = 0;
  decode_upper_pair(p0 + p_loc, o, i, j);
  const double val = d05_slice[idx];
  c_d05[(i * o + j) * vv + ab] = val;
  if (i != j) {
    c_d05[(j * o + i) * vv + b * v + a] = val;
  }
}

template <typename DstScalar>
inline void launch_pack_tau_upper(const double* tau, DstScalar* tau_p, std::size_t n_pair,
                                  std::size_t o, std::size_t vv, cudaStream_t stream,
                                  const double* anchor = nullptr) {
  const std::size_t total = n_pair * vv;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_pack_tau_upper<DstScalar>
      <<<blocks, kThreads, 0, stream>>>(tau, tau_p, n_pair, o, vv, anchor);
}

inline void launch_unpack_d05_upper_slice(const double* d05_slice, double* c_d05, std::size_t p0,
                                          std::size_t pb, std::size_t o, std::size_t v,
                                          cudaStream_t stream) {
  const std::size_t total = pb * v * v;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_unpack_d05_upper_slice<<<blocks, kThreads, 0, stream>>>(d05_slice, c_d05, p0, pb, o, v);
}

template <typename SrcScalar, typename DstScalar>
__global__ void k_cc_pack_upper_pair(const SrcScalar* src_4d, DstScalar* dst_p, std::size_t n_pair,
                                     std::size_t o, std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_pair * vv;
  if (idx >= total) return;
  const std::size_t p = idx / vv;
  const std::size_t ab = idx % vv;
  std::size_t i = 0, j = 0;
  decode_upper_pair(p, o, i, j);
  dst_p[idx] = static_cast<DstScalar>(src_4d[(i * o + j) * vv + ab]);
}

template <typename SrcScalar, typename DstScalar>
inline void launch_pack_upper_pair(const SrcScalar* src_4d, DstScalar* dst_p, std::size_t n_pair,
                                   std::size_t o, std::size_t vv, cudaStream_t stream) {
  const std::size_t total = n_pair * vv;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_pack_upper_pair<SrcScalar, DstScalar>
      <<<blocks, kThreads, 0, stream>>>(src_4d, dst_p, n_pair, o, vv);
}

template <typename SrcScalar, typename DstScalar>
__global__ void k_cc_unpack_upper_pair(const SrcScalar* src_p, DstScalar* dst_4d,
                                       std::size_t n_pair, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_pair * vv;
  if (idx >= total) return;
  const std::size_t p = idx / vv;
  const std::size_t ab = idx % vv;
  const std::size_t a = ab / v;
  const std::size_t b = ab % v;
  std::size_t i = 0, j = 0;
  decode_upper_pair(p, o, i, j);
  const DstScalar val = static_cast<DstScalar>(src_p[idx]);
  dst_4d[(i * o + j) * vv + ab] = val;
  if (i != j) {
    dst_4d[(j * o + i) * vv + b * v + a] = val;
  }
}

template <typename SrcScalar, typename DstScalar>
inline void launch_unpack_upper_pair(const SrcScalar* src_p, DstScalar* dst_4d, std::size_t n_pair,
                                     std::size_t o, std::size_t v, cudaStream_t stream) {
  const std::size_t total = n_pair * v * v;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_unpack_upper_pair<SrcScalar, DstScalar>
      <<<blocks, kThreads, 0, stream>>>(src_p, dst_4d, n_pair, o, v);
}

template <typename Scalar>
__global__ void k_cc_scale_upper_offdiag(const Scalar* src_p, Scalar* dst_w, std::size_t p0,
                                         std::size_t pb, std::size_t o, std::size_t stride) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pb * stride;
  if (idx >= total) return;
  const std::size_t p_loc = idx / stride;
  std::size_t i = 0, j = 0;
  decode_upper_pair(p0 + p_loc, o, i, j);
  const Scalar mult = (i == j) ? Scalar(1) : Scalar(2);
  dst_w[idx] = mult * src_p[idx];
}

template <typename Scalar>
inline void launch_scale_upper_offdiag(const Scalar* src_p, Scalar* dst_w, std::size_t p0,
                                       std::size_t pb, std::size_t o, std::size_t stride,
                                       cudaStream_t stream) {
  const std::size_t total = pb * stride;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_scale_upper_offdiag<Scalar>
      <<<blocks, kThreads, 0, stream>>>(src_p, dst_w, p0, pb, o, stride);
}

template <typename SrcScalar>
__global__ void k_cc_reduce_sum_p_to_f64(const SrcScalar* src_p, double* dst_accum,
                                         std::size_t pblk, std::size_t stride, double alpha) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= stride) return;
  double sum = 0.0;
  for (std::size_t p = 0; p < pblk; ++p) {
    sum += static_cast<double>(src_p[p * stride + idx]);
  }
  dst_accum[idx] += alpha * sum;
}

template <typename SrcScalar>
inline void launch_reduce_sum_p_to_f64(const SrcScalar* src_p, double* dst_accum, std::size_t pblk,
                                       std::size_t stride, double alpha, cudaStream_t stream) {
  if (pblk == 0 || stride == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((stride + kThreads - 1) / kThreads);
  k_cc_reduce_sum_p_to_f64<SrcScalar>
      <<<blocks, kThreads, 0, stream>>>(src_p, dst_accum, pblk, stride, alpha);
}

template <typename Scalar>
__global__ void k_cc_transpose_p_m_n(const Scalar* src, Scalar* dst, std::size_t pblk,
                                     std::size_t m, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pblk * m * n;
  if (idx >= total) return;
  const std::size_t p = idx / (m * n);
  const std::size_t rem = idx % (m * n);
  const std::size_t row = rem / n;
  const std::size_t col = rem % n;
  dst[(row * pblk + p) * n + col] = src[idx];
}

template <typename Scalar>
inline void launch_transpose_p_m_n(const Scalar* src, Scalar* dst, std::size_t pblk, std::size_t m,
                                   std::size_t n, cudaStream_t stream) {
  const std::size_t total = pblk * m * n;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_transpose_p_m_n<Scalar><<<blocks, kThreads, 0, stream>>>(src, dst, pblk, m, n);
}

__global__ void k_cc_accum_symmetrized_vv(double* dst, const double* src, std::size_t v) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = v * v;
  if (idx >= total) return;
  const std::size_t a = idx / v;
  const std::size_t b = idx % v;
  dst[idx] += 0.5 * (src[idx] + src[b * v + a]);
}

inline void launch_accum_symmetrized_vv(double* dst, const double* src, std::size_t v,
                                        cudaStream_t stream) {
  const std::size_t total = v * v;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_accum_symmetrized_vv<<<blocks, kThreads, 0, stream>>>(dst, src, v);
}

template <typename Scalar>
__global__ void k_cc_transpose_q_vv_to_vv_q(const Scalar* src, Scalar* dst, std::size_t n_aux,
                                            std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_aux * vv;
  if (idx >= total) return;
  const std::size_t q = idx / vv;
  const std::size_t ab = idx % vv;
  dst[ab * n_aux + q] = src[idx];
}

template <typename Scalar>
__global__ void k_cc_scatter_ka_to_vvvv(const Scalar* ka, Scalar* w_sym, Scalar* w_asym,
                                        std::size_t a, std::size_t v, std::size_t n_sym,
                                        std::size_t n_asym) {
  const std::size_t n_b = v - a;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_b * n_sym;
  if (idx >= total) return;
  const std::size_t b_off = idx / n_sym;
  const std::size_t col_sym = idx % n_sym;
  std::size_t c = 0, d = 0;
  decode_upper_pair(col_sym, v, c, d);
  const Scalar k_cd = ka[(b_off * v + d) * v + c];
  const Scalar k_dc = ka[(b_off * v + c) * v + d];
  const std::size_t row_sym = a * v - a * (a - 1) / 2 + b_off;
  w_sym[row_sym * n_sym + col_sym] = static_cast<Scalar>(0.5) * (k_cd + k_dc);
  if (b_off > 0 && c < d) {
    const std::size_t row_asym = a * (v - 1) - a * (a - 1) / 2 + (b_off - 1);
    const std::size_t col_asym = c * (v - 1) - c * (c - 1) / 2 + (d - c - 1);
    w_asym[row_asym * n_asym + col_asym] = static_cast<Scalar>(0.5) * (k_cd - k_dc);
  }
}

template <typename Scalar>
__global__ void k_cc_pack_vv_sym_asym(const Scalar* x_p, Scalar* x_sym, Scalar* x_asym,
                                      std::size_t pblk, std::size_t v, std::size_t n_sym,
                                      std::size_t n_asym) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pblk * n_sym;
  if (idx >= total) return;
  const std::size_t p = idx / n_sym;
  const std::size_t col_sym = idx % n_sym;
  std::size_t c = 0, d = 0;
  decode_upper_pair(col_sym, v, c, d);
  const std::size_t base = p * v * v;
  const Scalar x_cd = x_p[base + c * v + d];
  if (c == d) {
    x_sym[idx] = x_cd;
  } else {
    const Scalar x_dc = x_p[base + d * v + c];
    x_sym[idx] = x_cd + x_dc;
    const std::size_t col_asym = c * (v - 1) - c * (c - 1) / 2 + (d - c - 1);
    x_asym[p * n_asym + col_asym] = x_cd - x_dc;
  }
}

template <typename SrcScalar, typename DstScalar>
__global__ void k_cc_unpack_vv_sym_asym(const SrcScalar* y_sym, const SrcScalar* y_asym,
                                        DstScalar* y_p, std::size_t pblk, std::size_t v,
                                        std::size_t n_sym, std::size_t n_asym, bool accum) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pblk * n_sym;
  if (idx >= total) return;
  const std::size_t p = idx / n_sym;
  const std::size_t col_sym = idx % n_sym;
  std::size_t a = 0, b = 0;
  decode_upper_pair(col_sym, v, a, b);
  const std::size_t base = p * v * v;
  const DstScalar ys = static_cast<DstScalar>(y_sym[idx]);
  if (a == b) {
    if (accum) {
      y_p[base + a * v + a] += ys;
    } else {
      y_p[base + a * v + a] = ys;
    }
  } else {
    const std::size_t col_asym = a * (v - 1) - a * (a - 1) / 2 + (b - a - 1);
    const DstScalar ya = static_cast<DstScalar>(y_asym[p * n_asym + col_asym]);
    const DstScalar v_ab = ys + ya;
    const DstScalar v_ba = ys - ya;
    if (accum) {
      y_p[base + a * v + b] += v_ab;
      y_p[base + b * v + a] += v_ba;
    } else {
      y_p[base + a * v + b] = v_ab;
      y_p[base + b * v + a] = v_ba;
    }
  }
}

template <typename Scalar>
inline void launch_transpose_q_vv_to_vv_q(const Scalar* src, Scalar* dst, std::size_t n_aux,
                                          std::size_t vv, cudaStream_t stream) {
  const std::size_t total = n_aux * vv;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_transpose_q_vv_to_vv_q<Scalar><<<blocks, kThreads, 0, stream>>>(src, dst, n_aux, vv);
}

template <typename Scalar>
inline void launch_scatter_ka_to_vvvv(const Scalar* ka, Scalar* w_sym, Scalar* w_asym,
                                      std::size_t a, std::size_t v, std::size_t n_sym,
                                      std::size_t n_asym, cudaStream_t stream) {
  const std::size_t total = (v - a) * n_sym;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_scatter_ka_to_vvvv<Scalar>
      <<<blocks, kThreads, 0, stream>>>(ka, w_sym, w_asym, a, v, n_sym, n_asym);
}

// --- Non-inverted q-batched cross-term transposes for RHF Lambda vvvv_f32 ---

__global__ void k_cc_tr_q_p_ov_to_p_q_ov(const float* src, float* dst, std::size_t qblk,
                                         std::size_t pblk, std::size_t ov) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = qblk * pblk * ov;
  if (idx >= total) return;
  const std::size_t rem0 = idx % (pblk * ov);
  const std::size_t q = idx / (pblk * ov);
  const std::size_t p = rem0 / ov;
  const std::size_t x = rem0 % ov;
  dst[(p * qblk + q) * ov + x] = src[idx];
}

__global__ void k_cc_tr_p_v_o_to_v_p_o(const float* src, float* dst, std::size_t pblk,
                                       std::size_t v, std::size_t o) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = pblk * v * o;
  if (idx >= total) return;
  const std::size_t k = idx % o;
  const std::size_t rem = idx / o;
  const std::size_t a = rem % v;
  const std::size_t p = rem / v;
  dst[(a * pblk + p) * o + k] = src[idx];
}

__global__ void k_cc_tr_q_v_p_o_to_p_v_q_o(const float* src, float* dst, std::size_t qblk,
                                           std::size_t v, std::size_t pblk, std::size_t o) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = qblk * v * pblk * o;
  if (idx >= total) return;
  const std::size_t k = idx % o;
  const std::size_t r1 = idx / o;
  const std::size_t p = r1 % pblk;
  const std::size_t r2 = r1 / pblk;
  const std::size_t c = r2 % v;
  const std::size_t q = r2 / v;
  dst[((p * v + c) * qblk + q) * o + k] = src[idx];
}

// --- Batched abcijk RHF (T) kernels ---

// Pack B matrices X[k_b, row, col] (strided by k_stride between k_b) into [row, B * col].
__global__ void k_rhf_tri_pack_k_cols(const double* base, std::size_t k_stride, double* dst,
                                      std::size_t B, std::size_t rows, std::size_t cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = B * rows * cols;
  if (idx >= total) return;
  const std::size_t c = idx % cols;
  const std::size_t rem = idx / cols;
  const std::size_t r = rem % rows;
  const std::size_t b = rem / rows;
  dst[(r * B + b) * cols + c] = base[b * k_stride + r * cols + c];
}

// Unpack-accumulate [row, B * col] back into B strided destination matrices.
__global__ void k_rhf_tri_unpack_k_cols_add(const double* src, double* base, std::size_t k_stride,
                                            std::size_t B, std::size_t rows, std::size_t cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = B * rows * cols;
  if (idx >= total) return;
  const std::size_t c = idx % cols;
  const std::size_t rem = idx / cols;
  const std::size_t r = rem % rows;
  const std::size_t b = rem / rows;
  base[b * k_stride + r * cols + c] += src[(r * B + b) * cols + c];
}

// Scatter-add tmp[ap, bp, b_k, cp] (shape [v*v, B*v]) into W_batch[b_k, a, b, c] under inv_perm:
// perm_id: 0=(0,1,2)->(a,b,c), 1=(0,2,1)->(a,c,b), 2=(1,0,2)->(b,a,c),
//          3=(2,0,1)->(c,a,b), 4=(1,2,0)->(b,c,a), 5=(2,1,0)->(c,b,a).
// Here src_b_inner==true means src[(ap*v+bp)*B*v + b_k*v + cp];
// src_b_inner==false means src[((b_k*v+ap)*v+bp)*v + cp].
__global__ void k_rhf_tri_scatter_w(const double* src, double* w_batch, std::size_t B,
                                    std::size_t v, int perm_id, bool src_b_inner, bool overwrite) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vv = v * v;
  const std::size_t vvv = vv * v;
  const std::size_t total = B * vvv;
  if (idx >= total) return;
  const std::size_t bk = idx / vvv;
  const std::size_t r0 = idx - bk * vvv;
  const std::size_t a = r0 / vv;
  const std::size_t r1 = r0 - a * vv;
  const std::size_t b = r1 / v;
  const std::size_t c = r1 - b * v;
  // Determine (ap, bp, cp) such that inv_perm(ap, bp, cp) == (a, b, c).
  std::size_t ap = a, bp = b, cp = c;
  if (perm_id == 1) {
    ap = a;
    bp = c;
    cp = b;
  } else if (perm_id == 2) {
    ap = b;
    bp = a;
    cp = c;
  } else if (perm_id == 3) {
    ap = b;
    bp = c;
    cp = a;
  } else if (perm_id == 4) {
    ap = c;
    bp = a;
    cp = b;
  } else if (perm_id == 5) {
    ap = c;
    bp = b;
    cp = a;
  }
  const double val = src_b_inner ? src[(ap * v + bp) * (B * v) + bk * v + cp]
                                 : src[((bk * v + ap) * v + bp) * v + cp];
  if (overwrite) {
    w_batch[idx] = val;
  } else {
    w_batch[idx] += val;
  }
}

// Gather bar_W[b_k, a, b, c] into dst with the same perm_id and layout for reverse GEMMs.
__global__ void k_rhf_tri_gather_barw(const double* bar_w, double* dst, std::size_t B,
                                      std::size_t v, int perm_id, bool dst_b_inner) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vv = v * v;
  const std::size_t vvv = vv * v;
  const std::size_t total = B * vvv;
  if (idx >= total) return;
  const std::size_t bk = idx / vvv;
  const std::size_t r0 = idx - bk * vvv;
  const std::size_t ap = r0 / vv;
  const std::size_t r1 = r0 - ap * vv;
  const std::size_t bp = r1 / v;
  const std::size_t cp = r1 - bp * v;
  // Map (ap, bp, cp) via inv_perm -> (a, b, c).
  std::size_t a = ap, b = bp, c = cp;
  if (perm_id == 1) {
    a = ap;
    b = cp;
    c = bp;
  } else if (perm_id == 2) {
    a = bp;
    b = ap;
    c = cp;
  } else if (perm_id == 3) {
    a = cp;
    b = ap;
    c = bp;
  } else if (perm_id == 4) {
    a = bp;
    b = cp;
    c = ap;
  } else if (perm_id == 5) {
    a = cp;
    b = bp;
    c = ap;
  }
  const double val = bar_w[((bk * v + a) * v + b) * v + c];
  if (dst_b_inner) {
    dst[(ap * v + bp) * (B * v) + bk * v + cp] = val;
  } else {
    dst[((bk * v + ap) * v + bp) * v + cp] = val;
  }
}

// Deterministic reduction of per-block batched RHF (T) energies & denominator cotangents.
__global__ void k_det_reduce_rhf_tri_e_batch(const double* blk_e, const double* blk_bd,
                                             std::size_t n_blk, std::size_t B, std::size_t i_occ,
                                             std::size_t j_occ, std::size_t k0_occ, bool do_energy,
                                             bool do_rev, double* d_e_tot, double* d_e_occ,
                                             double* d_bar_eo) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (std::size_t bk = 0; bk < B; ++bk) {
    if (do_energy) {
      double se = 0.0;
      const double* row = blk_e + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) se += row[b];
      *d_e_tot += se;
      const double sh = se / 3.0;
      d_e_occ[i_occ] += sh;
      d_e_occ[j_occ] += sh;
      d_e_occ[k0_occ + bk] += sh;
    }
    if (do_rev) {
      double sbd = 0.0;
      const double* row = blk_bd + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) sbd += row[b];
      d_bar_eo[i_occ] += sbd;
      d_bar_eo[j_occ] += sbd;
      d_bar_eo[k0_occ + bk] += sbd;
    }
  }
}

// Fused batched RHF (T) energy (+ optional exact VJP) over B triples (i, j, k0..k0+B-1).
// Each thread handles one (bk, a, b, c) with 0 <= bk < B, 0 <= a,b,c < v.
__global__ void k_rhf_tri_energy_vjp_batch(
    const double* w_batch, const double* eps_v, const double* e_ijk_b, const double* bar_e_b,
    const double* mult_b, const double* ovov_ij, const double* ovov_ik_b, const double* ovov_jk_b,
    const double* t1_i, const double* t1_j, const double* t1_k_b, std::size_t B, std::size_t v,
    bool do_energy, bool do_rev, double* d_blk_e, double* d_blk_bd, double* bar_w_batch,
    double* d_bar_ev, double* d_bar_ovov_ij, double* d_bar_ovov_ik_b, double* d_bar_ovov_jk_b,
    double* d_bar_t1_i, double* d_bar_t1_j, double* d_bar_t1_k_b) {
  // Launched with grid=(blocks_per_triple, B), blockDim=256 so every block shares one bk.
  const std::size_t bk = static_cast<std::size_t>(blockIdx.y);
  const std::size_t r0 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vv = v * v;
  const std::size_t vvv = vv * v;
  __shared__ double sh_e[256];
  __shared__ double sh_bd[256];
  double my_e = 0.0;
  double my_bd = 0.0;

  if (bk < B && r0 < vvv) {
    const std::size_t idx = bk * vvv + r0;
    const std::size_t a = r0 / vv;
    const std::size_t r1 = r0 - a * vv;
    const std::size_t b = r1 / v;
    const std::size_t c = r1 - b * v;

    const double* wb = w_batch + bk * vvv;
    const double* o_ik = ovov_ik_b + bk * vv;
    const double* o_jk = ovov_jk_b + bk * vv;
    const double* t1k = t1_k_b + bk * v;

    const double ea = eps_v[a], eb = eps_v[b], ec = eps_v[c];
    const double denom = e_ijk_b[bk] - ea - eb - ec;
    const double inv_d = 1.0 / denom;

    const double w_abc = wb[(a * v + b) * v + c];
    const double w_acb = wb[(a * v + c) * v + b];
    const double w_bac = wb[(b * v + a) * v + c];
    const double w_bca = wb[(b * v + c) * v + a];
    const double w_cab = wb[(c * v + a) * v + b];
    const double w_cba = wb[(c * v + b) * v + a];

    auto v_eval = [&](std::size_t p, std::size_t q, std::size_t r, double wp) -> double {
      return wp + ovov_ij[p * v + q] * t1k[r] + o_ik[p * v + r] * t1_j[q] +
             o_jk[q * v + r] * t1_i[p];
    };
    const double v_abc = v_eval(a, b, c, w_abc);
    const double v_acb = v_eval(a, c, b, w_acb);
    const double v_bac = v_eval(b, a, c, w_bac);
    const double v_cba = v_eval(c, b, a, w_cba);

    const double z_abc = 4.0 * w_abc + w_bca + w_cab;
    const double dv_abc = v_abc - (1.0 / 3.0) * (v_cba + v_bac + v_acb);

    if (do_energy) {
      my_e = (mult_b[bk] / 3.0) * z_abc * dv_abc * inv_d;
    }

    if (do_rev) {
      const double be3 = bar_e_b[bk] / 3.0;
      const double v_bca = v_eval(b, c, a, w_bca);
      const double v_cab = v_eval(c, a, b, w_cab);

      const double z_acb = 4.0 * w_acb + w_cba + w_bac;
      const double z_bac = 4.0 * w_bac + w_acb + w_cba;
      const double z_cba = 4.0 * w_cba + w_bac + w_acb;

      const double dv_bca = v_bca - (1.0 / 3.0) * (v_acb + v_cba + v_bac);
      const double dv_cab = v_cab - (1.0 / 3.0) * (v_bac + v_acb + v_cba);

      const double gz_abc = be3 * dv_abc * inv_d;
      const double gz_bca = be3 * dv_bca * inv_d;
      const double gz_cab = be3 * dv_cab * inv_d;

      const double gdv_abc = be3 * z_abc * inv_d;
      const double gdv_cba = be3 * z_cba * inv_d;
      const double gdv_bac = be3 * z_bac * inv_d;
      const double gdv_acb = be3 * z_acb * inv_d;

      const double bar_v_abc = gdv_abc - (1.0 / 3.0) * (gdv_cba + gdv_bac + gdv_acb);
      const double bar_w_abc = bar_v_abc + 4.0 * gz_abc + gz_cab + gz_bca;
      bar_w_batch[idx] = bar_w_abc;

      my_bd = -be3 * z_abc * dv_abc * inv_d * inv_d;
      atomicAdd(d_bar_ev + a, -my_bd);
      atomicAdd(d_bar_ev + b, -my_bd);
      atomicAdd(d_bar_ev + c, -my_bd);

      atomicAdd(d_bar_ovov_ij + a * v + b, bar_v_abc * t1k[c]);
      atomicAdd(d_bar_t1_k_b + bk * v + c, bar_v_abc * ovov_ij[a * v + b]);
      atomicAdd(d_bar_ovov_ik_b + bk * vv + a * v + c, bar_v_abc * t1_j[b]);
      atomicAdd(d_bar_t1_j + b, bar_v_abc * o_ik[a * v + c]);
      atomicAdd(d_bar_ovov_jk_b + bk * vv + b * v + c, bar_v_abc * t1_i[a]);
      atomicAdd(d_bar_t1_i + a, bar_v_abc * o_jk[b * v + c]);
    }
  }
  sh_e[threadIdx.x] = my_e;
  sh_bd[threadIdx.x] = my_bd;
  __syncthreads();
  for (unsigned int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_e[threadIdx.x] += sh_e[threadIdx.x + s];
      sh_bd[threadIdx.x] += sh_bd[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && bk < B) {
    const std::size_t bidx =
        bk * static_cast<std::size_t>(gridDim.x) + static_cast<std::size_t>(blockIdx.x);
    if (do_energy) d_blk_e[bidx] = sh_e[0];
    if (do_rev) d_blk_bd[bidx] = sh_bd[0];
  }
}

template <typename Scalar>
inline void launch_pack_vv_sym_asym(const Scalar* x_p, Scalar* x_sym, Scalar* x_asym,
                                    std::size_t pblk, std::size_t v, std::size_t n_sym,
                                    std::size_t n_asym, cudaStream_t stream) {
  const std::size_t total = pblk * n_sym;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_pack_vv_sym_asym<Scalar>
      <<<blocks, kThreads, 0, stream>>>(x_p, x_sym, x_asym, pblk, v, n_sym, n_asym);
}

template <typename SrcScalar, typename DstScalar>
inline void launch_unpack_vv_sym_asym(const SrcScalar* y_sym, const SrcScalar* y_asym,
                                      DstScalar* y_p, std::size_t pblk, std::size_t v,
                                      std::size_t n_sym, std::size_t n_asym, bool accum,
                                      cudaStream_t stream) {
  const std::size_t total = pblk * n_sym;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_unpack_vv_sym_asym<SrcScalar, DstScalar>
      <<<blocks, kThreads, 0, stream>>>(y_sym, y_asym, y_p, pblk, v, n_sym, n_asym, accum);
}

__global__ void k_cc_symmetrize_diag_pairs_vv(double* y_p, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= o * vv) return;
  const std::size_t i = idx / vv;
  const std::size_t rem = idx % vv;
  const std::size_t a = rem / v;
  const std::size_t b = rem % v;
  if (a >= b) return;
  const std::size_t p = i * (2 * o - i + 1) / 2;
  double* const slice = y_p + p * vv;
  const double s = 0.5 * (slice[a * v + b] + slice[b * v + a]);
  slice[a * v + b] = s;
  slice[b * v + a] = s;
}

inline void launch_symmetrize_diag_pairs_vv(double* y_p, std::size_t o, std::size_t v,
                                            cudaStream_t stream) {
  const std::size_t total = o * v * v;
  if (total == 0 || v < 2) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_symmetrize_diag_pairs_vv<<<blocks, kThreads, 0, stream>>>(y_p, o, v);
}

__global__ void k_cc_symmetrize_r2_oovv(double* r2, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t oovv = o * o * vv;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= oovv) return;
  const std::size_t ij = idx / vv;
  const std::size_t ab = idx % vv;
  const std::size_t i = ij / o;
  const std::size_t j = ij % o;
  const std::size_t a = ab / v;
  const std::size_t b = ab % v;
  if (i > j || (i == j && a >= b)) return;
  const std::size_t sym_idx = (j * o + i) * vv + b * v + a;
  const double s = 0.5 * (r2[idx] + r2[sym_idx]);
  r2[idx] = s;
  r2[sym_idx] = s;
}

inline void launch_symmetrize_r2_oovv(double* r2, std::size_t o, std::size_t v,
                                      cudaStream_t stream) {
  const std::size_t total = o * o * v * v;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_symmetrize_r2_oovv<<<blocks, kThreads, 0, stream>>>(r2, o, v);
}

__global__ void k_cc_accum_occ_slice(double* dst_aux_occ_ri, const double* src_aux_ri,
                                     std::size_t n_aux, std::size_t n_occ_full, std::size_t n_ri,
                                     std::size_t occ_idx) {
  const std::size_t total = n_aux * n_ri;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < total) {
    const std::size_t p = idx / n_ri;
    const std::size_t r = idx % n_ri;
    dst_aux_occ_ri[(p * n_occ_full + occ_idx) * n_ri + r] += src_aux_ri[idx];
  }
}

inline void launch_accum_occ_slice(double* dst, const double* src, std::size_t n_aux,
                                   std::size_t n_occ_full, std::size_t n_ri, std::size_t occ_idx,
                                   cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_accum_occ_slice<<<blocks, kThreads, 0, stream>>>(dst, src, n_aux, n_occ_full, n_ri, occ_idx);
}

__global__ void k_cc_accum_triple_energy(const double* e_triple, double mult, std::size_t i,
                                         std::size_t j, std::size_t k, double* d_total,
                                         double* d_e_occ) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double contrib = mult * e_triple[0];
    *d_total += contrib;
    const double share = contrib / 3.0;
    d_e_occ[i] += share;
    d_e_occ[j] += share;
    d_e_occ[k] += share;
  }
}

inline std::size_t checked_add_elems(std::size_t a, std::size_t b, const char* phase) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase + " element count overflow");
  }
  return a + b;
}

inline std::size_t checked_mul_elems(std::size_t a, std::size_t b, const char* phase) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase + " element count overflow");
  }
  return a * b;
}

inline std::size_t checked_double_bytes(std::size_t elems, const char* phase) {
  return checked_mul_elems(elems, sizeof(double), phase);
}

inline void enforce_device_budget_elems(std::size_t total_elems, std::size_t budget_bytes,
                                        const char* phase) {
  if (budget_bytes == 0) return;
  const std::size_t req_bytes = checked_double_bytes(total_elems, phase);
  if (req_bytes > budget_bytes) {
    throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              std::string("CUDA ") + phase +
                                  " device memory budget exceeded: required " +
                                  std::to_string(req_bytes) + " bytes > budget " +
                                  std::to_string(budget_bytes) + " bytes");
  }
}

}  // namespace

// ===========================================================================
// 1. Closed-shell RHF DF-CCSD / Lambda / (T) / (T+) CUDA Engine
// ===========================================================================

struct RhfCcsdCudaEngine::Impl {
  CudaStreamContext ctx;
  std::size_t o{0}, v{0}, n_aux{0};
  std::size_t device_memory_budget_bytes{0};
  CcDeviceBuffer<double> d_foo, d_fov, d_fvv;
  CcDeviceBuffer<double> d_oooo, d_oovv, d_ovoo, d_ovov, d_ovvo;
  CcDeviceBuffer<double> d_b_oo, d_b_ov, d_b_vv;
  CcDeviceBuffer<double> d_t1, d_t2, d_bar_r1, d_bar_r2, d_bar_e;
  CcDeviceBuffer<double> d_df_s, d_df_d;
  CcDeviceBuffer<double> d_arena;
  std::size_t peak_forward_bytes{0};
  std::size_t peak_reverse_bytes{0};
  DenseCcsdCudaTelemetry fwd_tel{};
  DenseCcsdCudaTelemetry rev_tel{};

  using Clock = std::chrono::steady_clock;
  static double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double>(t1 - t0).count();
  }

  std::size_t base_allocated_bytes() const noexcept {
    const std::size_t elems = d_foo.size() + d_fov.size() + d_fvv.size() + d_oooo.size() +
                              d_oovv.size() + d_ovoo.size() + d_ovov.size() + d_ovvo.size() +
                              d_b_oo.size() + d_b_ov.size() + d_b_vv.size() + d_t1.size() +
                              d_t2.size() + d_bar_r1.size() + d_bar_r2.size() + d_bar_e.size() +
                              d_arena.size();
    return elems * sizeof(double) + ctx.blas_ctx.workspace_bytes() +
           ctx.d_nonfinite.size() * sizeof(int);
  }

  // Compiler-generated hoisted DF-RCCSD cut buffers (FP64) & optional FP32 warm-start / delta
  // cache.
  CcDeviceBuffer<double> d_h_cuts, d_h_tau_p, d_h_yp, d_h_hp;
  CcDeviceBuffer<double> d_anchor_t1, d_anchor_tau_p, d_anchor_yp, d_anchor_hp, d_dt1, d_u_l, d_u_r;
  CcDeviceBuffer<float> d_f32_bov, d_f32_bvv, d_f32_t1, d_f32_t2, d_f32_tau_p, d_f32_dtau_p,
      d_f32_arena;
  bool f32_cache_ready{false};
  bool anchor_ready{false};
  bool anchor_delta_prep_ready{false};

  // Optional FP32 Lambda inner defect-correction caches (released immediately after Lambda solve).
  CcDeviceBuffer<float> d_lam_f32_foo, d_lam_f32_fov, d_lam_f32_fvv;
  CcDeviceBuffer<float> d_lam_f32_oooo, d_lam_f32_oovv, d_lam_f32_ovoo, d_lam_f32_ovov,
      d_lam_f32_ovvo;
  CcDeviceBuffer<float> d_lam_f32_bov, d_lam_f32_bvv, d_lam_f32_t1, d_lam_f32_t2;
  CcDeviceBuffer<float> d_lam_f32_br1, d_lam_f32_br2, d_lam_f32_arena;
  CcDeviceBuffer<double> d_lam_bt1, d_lam_bt2;
  bool lam_f32_integrals_ready{false};
  bool lam_f32_t_ready{false};

  // Hoisted RHF VJP caches (T-dependent FP64 cuts/tau_p/H_p reused across Lambda + param_vjp,
  // plus FP32 Lambda hoisted caches released in release_lambda_fp32_cache()).
  CcDeviceBuffer<double> d_vjp_t_cuts, d_vjp_tau_p, d_vjp_hp;
  CcDeviceBuffer<double> d_vjp_bar_cuts, d_vjp_bar_yp, d_vjp_bar_hp, d_vjp_bar_tau_p,
      d_vjp_d05_scratch;
  std::vector<double> h_vjp_t1, h_vjp_t2;
  bool vjp_t_cache_ready{false};

  CcDeviceBuffer<float> d_lam_f32_t_cuts, d_lam_f32_tau_p, d_lam_f32_hp;
  CcDeviceBuffer<float> d_lam_f32_bar_cuts, d_lam_f32_bar_yp, d_lam_f32_bar_hp;
  CcDeviceBuffer<double> d_lam_btau_p;
  bool lam_f32_hoist_t_ready{false};

  // Budget-adaptive resident symmetric compressed 4-center vvvv blocks:
  //   W_sym[(a<=b),(c<=d)]  = 0.5 * sum_q (B_ac^q B_bd^q + B_ad^q B_bc^q)
  //   W_asym[(a<b),(c<d)]   = 0.5 * sum_q (B_ac^q B_bd^q - B_ad^q B_bc^q)
  // Eliminates the O(Q P V^3) Q-slicing wall whenever VRAM budget admits them.
  CcDeviceBuffer<double> d_vvvv_sym, d_vvvv_asym;
  CcDeviceBuffer<float> d_f32_vvvv_sym, d_f32_vvvv_asym;
  CcDeviceBuffer<double> d_vjp_ul_eff, d_vjp_ur_eff;
  CcDeviceBuffer<float> d_lam_f32_ul_eff, d_lam_f32_ur_eff;
  bool resident_vvvv_enabled{true};
  bool batched_triples_enabled{true};
  bool vvvv_f64_attempted{false};
  bool vvvv_f64_ready{false};
  bool vvvv_f32_attempted{false};
  bool vvvv_f32_ready{false};
  bool vjp_ul_eff_ready{false};
  bool lam_f32_ul_eff_ready{false};

  struct HoistTilePlan {
    std::size_t q_aux{0};
    std::size_t q_d05{0};
    std::size_t p_d05{0};
    std::size_t fp64_arena{0};
    std::size_t fp32_arena{0};
  };

  struct HoistVjpPlan {
    std::size_t q_aux{0};
    std::size_t q_d05{0};
    std::size_t p_d05{0};
    std::size_t fp64_arena{0};
    std::size_t fp64_d05_scratch{0};
    std::size_t fp32_arena{0};
  };

  static std::size_t initial_resident_elems(const RccsdDfIntegralsView& g) {
    const char* phase = "RHF CCSD resident integrals";
    std::size_t elems = 1;  // d_bar_e
    for (std::size_t sz :
         {g.foo.size(), g.fov.size(), g.fvv.size(), g.oooo.size(), g.oovv.size(), g.ovoo.size(),
          g.ovov.size(), g.ovvo.size(), g.b_oo.size(), g.b_ov.size(), g.b_vv.size()}) {
      elems = checked_add_elems(elems, sz, phase);
    }
    return elems;
  }

  std::size_t projected_resident_elems(std::size_t need_t1, std::size_t need_t2,
                                       std::size_t need_bar_r1, std::size_t need_bar_r2,
                                       std::size_t need_arena, const char* phase) const {
    std::size_t elems = 0;
    for (std::size_t sz :
         {d_foo.size(), d_fov.size(), d_fvv.size(), d_oooo.size(), d_oovv.size(), d_ovoo.size(),
          d_ovov.size(), d_ovvo.size(), d_b_oo.size(), d_b_ov.size(), d_b_vv.size(), d_bar_e.size(),
          d_df_s.size(), d_df_d.size(), std::max(d_t1.size(), need_t1),
          std::max(d_t2.size(), need_t2), std::max(d_bar_r1.size(), need_bar_r1),
          std::max(d_bar_r2.size(), need_bar_r2), std::max(d_arena.size(), need_arena)}) {
      elems = checked_add_elems(elems, sz, phase);
    }
    return elems;
  }

  void check_budget(std::size_t extra_elems, std::size_t need_t1, std::size_t need_t2,
                    std::size_t need_bar_r1, std::size_t need_bar_r2, std::size_t need_arena,
                    const char* phase) const {
    if (device_memory_budget_bytes == 0) return;
    const std::size_t res_elems =
        projected_resident_elems(need_t1, need_t2, need_bar_r1, need_bar_r2, need_arena, phase);
    const std::size_t total = checked_add_elems(res_elems, extra_elems, phase);
    enforce_device_budget_elems(total, device_memory_budget_bytes, phase);
  }

  void release_fp32_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_f32_bov = {};
    d_f32_bvv = {};
    d_f32_t1 = {};
    d_f32_t2 = {};
    d_f32_tau_p = {};
    d_f32_dtau_p = {};
    d_f32_arena = {};
    d_anchor_t1 = {};
    d_anchor_tau_p = {};
    d_anchor_yp = {};
    d_anchor_hp = {};
    d_dt1 = {};
    d_u_l = {};
    d_u_r = {};
    f32_cache_ready = false;
    anchor_ready = false;
    anchor_delta_prep_ready = false;
  }

  void release_lambda_fp32_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_lam_f32_foo = {};
    d_lam_f32_fov = {};
    d_lam_f32_fvv = {};
    d_lam_f32_oooo = {};
    d_lam_f32_oovv = {};
    d_lam_f32_ovoo = {};
    d_lam_f32_ovov = {};
    d_lam_f32_ovvo = {};
    d_lam_f32_bov = {};
    d_lam_f32_bvv = {};
    d_lam_f32_t1 = {};
    d_lam_f32_t2 = {};
    d_lam_f32_br1 = {};
    d_lam_f32_br2 = {};
    d_lam_f32_arena = {};
    d_lam_f32_t_cuts = {};
    d_lam_f32_tau_p = {};
    d_lam_f32_hp = {};
    d_lam_f32_bar_cuts = {};
    d_lam_f32_bar_yp = {};
    d_lam_f32_bar_hp = {};
    d_lam_f32_ul_eff = {};
    d_lam_f32_ur_eff = {};
    d_f32_vvvv_sym = {};
    d_f32_vvvv_asym = {};
    d_lam_bt1 = {};
    d_lam_bt2 = {};
    d_lam_btau_p = {};
    lam_f32_integrals_ready = false;
    lam_f32_t_ready = false;
    lam_f32_hoist_t_ready = false;
    lam_f32_ul_eff_ready = false;
    vvvv_f32_ready = false;
    vvvv_f32_attempted = false;
  }

  void release_vjp_f64_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_vjp_t_cuts = {};
    d_vjp_tau_p = {};
    d_vjp_hp = {};
    d_vjp_bar_cuts = {};
    d_vjp_bar_yp = {};
    d_vjp_bar_hp = {};
    d_vjp_bar_tau_p = {};
    d_vjp_d05_scratch = {};
    d_vjp_ul_eff = {};
    d_vjp_ur_eff = {};
    h_vjp_t1.clear();
    h_vjp_t2.clear();
    vjp_t_cache_ready = false;
    vjp_ul_eff_ready = false;
  }

  void release_resident_vvvv_f64_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_vvvv_sym = {};
    d_vvvv_asym = {};
    vvvv_f64_ready = false;
    vvvv_f64_attempted = false;
  }

  void release_resident_vvvv_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_vvvv_sym = {};
    d_vvvv_asym = {};
    d_f32_vvvv_sym = {};
    d_f32_vvvv_asym = {};
    vvvv_f64_ready = false;
    vvvv_f64_attempted = false;
    vvvv_f32_ready = false;
    vvvv_f32_attempted = false;
  }

  std::size_t resident_vvvv_bytes() const noexcept {
    return (d_vvvv_sym.size() + d_vvvv_asym.size()) * sizeof(double) +
           (d_f32_vvvv_sym.size() + d_f32_vvvv_asym.size()) * sizeof(float);
  }

  std::size_t current_owned_bytes() const noexcept {
    std::size_t d_elems =
        d_foo.size() + d_fov.size() + d_fvv.size() + d_oooo.size() + d_oovv.size() + d_ovoo.size() +
        d_ovov.size() + d_ovvo.size() + d_b_oo.size() + d_b_ov.size() + d_b_vv.size() +
        d_t1.size() + d_t2.size() + d_bar_r1.size() + d_bar_r2.size() + d_bar_e.size() +
        d_df_s.size() + d_df_d.size() + d_arena.size() + d_h_cuts.size() + d_h_tau_p.size() +
        d_h_yp.size() + d_h_hp.size() + d_anchor_t1.size() + d_anchor_tau_p.size() +
        d_anchor_yp.size() + d_anchor_hp.size() + d_dt1.size() + d_u_l.size() + d_u_r.size() +
        d_vjp_t_cuts.size() + d_vjp_tau_p.size() + d_vjp_hp.size() + d_vjp_bar_cuts.size() +
        d_vjp_bar_yp.size() + d_vjp_bar_hp.size() + d_vjp_bar_tau_p.size() +
        d_vjp_d05_scratch.size() + d_lam_bt1.size() + d_lam_bt2.size() + d_lam_btau_p.size() +
        d_vvvv_sym.size() + d_vvvv_asym.size() + d_vjp_ul_eff.size() + d_vjp_ur_eff.size();
    std::size_t f_elems = d_f32_bov.size() + d_f32_bvv.size() + d_f32_t1.size() + d_f32_t2.size() +
                          d_f32_tau_p.size() + d_f32_dtau_p.size() + d_f32_arena.size() +
                          d_lam_f32_foo.size() + d_lam_f32_fov.size() + d_lam_f32_fvv.size() +
                          d_lam_f32_oooo.size() + d_lam_f32_oovv.size() + d_lam_f32_ovoo.size() +
                          d_lam_f32_ovov.size() + d_lam_f32_ovvo.size() + d_lam_f32_bov.size() +
                          d_lam_f32_bvv.size() + d_lam_f32_t1.size() + d_lam_f32_t2.size() +
                          d_lam_f32_br1.size() + d_lam_f32_br2.size() + d_lam_f32_arena.size() +
                          d_lam_f32_t_cuts.size() + d_lam_f32_tau_p.size() + d_lam_f32_hp.size() +
                          d_lam_f32_bar_cuts.size() + d_lam_f32_bar_yp.size() +
                          d_lam_f32_bar_hp.size() + d_f32_vvvv_sym.size() + d_f32_vvvv_asym.size() +
                          d_lam_f32_ul_eff.size() + d_lam_f32_ur_eff.size();
    return d_elems * sizeof(double) + f_elems * sizeof(float);
  }

  bool check_vvvv_admission(std::size_t vvvv_bytes,
                            std::size_t build_scratch_bytes) const noexcept {
    constexpr std::size_t kHardTotalVramCapBytes = 40000ULL * (1ULL << 20);
    constexpr std::size_t kSafetyReserveBytes = 3ULL << 30;
    const std::size_t peak_need = vvvv_bytes + build_scratch_bytes;
    if (device_memory_budget_bytes > 0) {
      const std::size_t margin =
          std::min<std::size_t>(256ULL << 20, device_memory_budget_bytes / 10);
      const std::size_t owned = current_owned_bytes();
      if (owned >= device_memory_budget_bytes ||
          peak_need + margin > device_memory_budget_bytes - owned) {
        return false;
      }
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (peak_need > (free_b * 82) / 100) return false;
    const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
    if (used_b + peak_need + kSafetyReserveBytes > kHardTotalVramCapBytes) return false;
    return true;
  }

  bool ensure_resident_vvvv_f64() {
    if (!resident_vvvv_enabled) return false;
    if (vvvv_f64_ready) return true;
    if (vvvv_f64_attempted) return false;
    vvvv_f64_attempted = true;
    if (v < 12 || n_aux == 0 || 2 * n_aux <= v) return false;
    // Note: W+[(ab),(cd)] = 0.5*(G_{ab,cd}+G_{ab,dc}) and W-[(ab),(cd)] = 0.5*(G_{ab,cd}-G_{ab,dc})
    // with G_{ab,cd} = sum_q B_vv[q,a,c]*B_vv[q,b,d] satisfy G_{ba,dc} = G_{ab,cd} identically for
    // ANY B_vv (even non-symmetric or J^{-1/2}-amplified FP64 asymmetry), using W^T in forward and
    // W in VJP. No B_vv symmetry precondition is required.

    const std::size_t vv = v * v;
    const std::size_t n_sym = v * (v + 1) / 2;
    const std::size_t n_asym = v * (v - 1) / 2;
    if (n_sym > std::numeric_limits<std::size_t>::max() / n_sym) return false;
    const std::size_t vvvv_elems = n_sym * n_sym + n_asym * n_asym;
    if (vvvv_elems > std::numeric_limits<std::size_t>::max() / sizeof(double)) return false;
    const std::size_t vvvv_bytes = vvvv_elems * sizeof(double);
    const std::size_t scratch_bytes = (n_aux * vv + v * vv) * sizeof(double);
    if (!check_vvvv_admission(vvvv_bytes, scratch_bytes)) return false;

    F12ProfileScope prof_vb("vvvv_f64_build", /*gpu_sync=*/false);
    try {
      CcDeviceBuffer<double> w_sym(n_sym * n_sym);
      CcDeviceBuffer<double> w_asym(n_asym * n_asym);
      CcDeviceBuffer<double> d_bt(vv * n_aux);
      CcDeviceBuffer<double> d_ka(v * vv);
      StreamSyncOnUnwind build_guard(ctx.stream);

      launch_transpose_q_vv_to_vv_q<double>(d_b_vv.data(), d_bt.data(), n_aux, vv, ctx.stream);
      cublasHandle_t bh = ctx.blas_ctx.handle();
      for (std::size_t a = 0; a < v; ++a) {
        const std::size_t n_b = v - a;
        const double* bt_a = d_bt.data() + a * v * n_aux;
        // K_a[((b-a)*v + d), c] = sum_q B_t[b, d, q] * B_t[a, c, q] = (a c | b d)
        cc_rm_gemm_f64(bh, false, true, n_b * v, v, n_aux, 1.0, bt_a, bt_a, 0.0, d_ka.data(),
                       "build_vvvv_f64 K_a");
        launch_scatter_ka_to_vvvv<double>(d_ka.data(), w_sym.data(), w_asym.data(), a, v, n_sym,
                                          n_asym, ctx.stream);
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "sync build_vvvv_f64");
      build_guard.dismiss();
      d_vvvv_sym = std::move(w_sym);
      d_vvvv_asym = std::move(w_asym);
      vvvv_f64_ready = true;
      return true;
    } catch (...) {
      (void)cudaGetLastError();
      d_vvvv_sym = {};
      d_vvvv_asym = {};
      vvvv_f64_ready = false;
      return false;
    }
  }

  bool ensure_resident_vvvv_f32(const float* d_bvv_f32_src) {
    if (!resident_vvvv_enabled) return false;
    if (vvvv_f32_ready) return true;
    if (vvvv_f32_attempted) return false;
    vvvv_f32_attempted = true;
    if (v < 12 || n_aux == 0 || 2 * n_aux <= v) return false;

    const std::size_t vv = v * v;
    const std::size_t n_sym = v * (v + 1) / 2;
    const std::size_t n_asym = v * (v - 1) / 2;
    if (n_sym > std::numeric_limits<std::size_t>::max() / n_sym) return false;
    const std::size_t vvvv_elems = n_sym * n_sym + n_asym * n_asym;
    if (vvvv_elems > std::numeric_limits<std::size_t>::max() / sizeof(float)) return false;
    const std::size_t vvvv_bytes = vvvv_elems * sizeof(float);
    const std::size_t scratch_bytes = vvvv_f64_ready ? 0 : ((n_aux * vv + v * vv) * sizeof(float));
    if (!check_vvvv_admission(vvvv_bytes, scratch_bytes)) return false;

    F12ProfileScope prof_vb32("vvvv_f32_build", /*gpu_sync=*/false);
    try {
      CcDeviceBuffer<float> w_sym(n_sym * n_sym);
      CcDeviceBuffer<float> w_asym(n_asym * n_asym);
      StreamSyncOnUnwind build_guard(ctx.stream);
      if (vvvv_f64_ready) {
        launch_cast_f64_to_f32(d_vvvv_sym.data(), w_sym.data(), n_sym * n_sym, ctx.stream);
        launch_cast_f64_to_f32(d_vvvv_asym.data(), w_asym.data(), n_asym * n_asym, ctx.stream);
      } else {
        if (d_bvv_f32_src == nullptr) {
          build_guard.dismiss();
          return false;
        }
        CcDeviceBuffer<float> d_bt(vv * n_aux);
        CcDeviceBuffer<float> d_ka(v * vv);
        StreamSyncOnUnwind scratch_guard(ctx.stream);
        launch_transpose_q_vv_to_vv_q<float>(d_bvv_f32_src, d_bt.data(), n_aux, vv, ctx.stream);
        cublasHandle_t bh = ctx.blas_ctx.handle();
        for (std::size_t a = 0; a < v; ++a) {
          const std::size_t n_b = v - a;
          const float* bt_a = d_bt.data() + a * v * n_aux;
          cc_rm_gemm_f32(bh, false, true, n_b * v, v, n_aux, 1.0f, bt_a, bt_a, 0.0f, d_ka.data(),
                         "build_vvvv_f32 K_a");
          launch_scatter_ka_to_vvvv<float>(d_ka.data(), w_sym.data(), w_asym.data(), a, v, n_sym,
                                           n_asym, ctx.stream);
        }
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync build_vvvv_f32 scratch");
        scratch_guard.dismiss();
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "sync build_vvvv_f32");
      build_guard.dismiss();
      d_f32_vvvv_sym = std::move(w_sym);
      d_f32_vvvv_asym = std::move(w_asym);
      vvvv_f32_ready = true;
      return true;
    } catch (...) {
      (void)cudaGetLastError();
      d_f32_vvvv_sym = {};
      d_f32_vvvv_asym = {};
      vvvv_f32_ready = false;
      return false;
    }
  }

  // Exact symmetric/antisymmetric 4-center contraction for arbitrary (symmetric or non-symmetric)
  // B_vv:
  //   Forward (transpose_w=true) : y_p[p, a, b] (+)= sum_{q, c, d} B_vv[q, a, c] * x_p[p, c, d] *
  //   B_vv[q, b, d] Adjoint (transpose_w=false): bar_x[p, c, d] (+)= sum_{q, a, b} bar_y[p, a, b] *
  //   B_vv[q, a, c] * B_vv[q, b, d]
  void contract_vvvv_f64(const double* x_p, double* y_p, std::size_t n_p, bool accum,
                         bool transpose_w) {
    if (n_p == 0 || v == 0) return;
    F12ProfileScope prof_vc64("vvvv_f64_contract", /*gpu_sync=*/false);
    const std::size_t vv = v * v;
    const std::size_t n_sym = v * (v + 1) / 2;
    const std::size_t n_asym = v * (v - 1) / 2;
    const std::size_t elems_per_p = 2 * (n_sym + n_asym);
    constexpr std::size_t kScratchCapBytes = 256ULL << 20;
    const std::size_t p_chunk =
        std::max<std::size_t>(1, std::min(n_p, kScratchCapBytes / (elems_per_p * sizeof(double))));
    CcDeviceBuffer<double> d_xs(p_chunk * n_sym);
    CcDeviceBuffer<double> d_xa(p_chunk * n_asym);
    CcDeviceBuffer<double> d_ys(p_chunk * n_sym);
    CcDeviceBuffer<double> d_ya(p_chunk * n_asym);
    StreamSyncOnUnwind scratch_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < n_p; p0 += p_chunk) {
      const std::size_t pb = std::min(p_chunk, n_p - p0);
      launch_pack_vv_sym_asym<double>(x_p + p0 * vv, d_xs.data(), d_xa.data(), pb, v, n_sym, n_asym,
                                      ctx.stream);
      cc_rm_gemm_f64(bh, false, transpose_w, pb, n_sym, n_sym, 1.0, d_xs.data(), d_vvvv_sym.data(),
                     0.0, d_ys.data(), "vvvv_f64 sym");
      if (n_asym > 0) {
        cc_rm_gemm_f64(bh, false, transpose_w, pb, n_asym, n_asym, 1.0, d_xa.data(),
                       d_vvvv_asym.data(), 0.0, d_ya.data(), "vvvv_f64 asym");
      }
      launch_unpack_vv_sym_asym<double, double>(d_ys.data(), d_ya.data(), y_p + p0 * vv, pb, v,
                                                n_sym, n_asym, accum, ctx.stream);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync contract_vvvv_f64");
    scratch_guard.dismiss();
  }

  void contract_vvvv_f32_to_f64(const float* x_p, double* y_p_f64, std::size_t n_p, bool accum,
                                bool transpose_w) {
    if (n_p == 0 || v == 0) return;
    F12ProfileScope prof_vc32("vvvv_f32_contract", /*gpu_sync=*/false);
    const std::size_t vv = v * v;
    const std::size_t n_sym = v * (v + 1) / 2;
    const std::size_t n_asym = v * (v - 1) / 2;
    const std::size_t elems_per_p = 2 * (n_sym + n_asym);
    constexpr std::size_t kScratchCapBytes = 256ULL << 20;
    const std::size_t p_chunk =
        std::max<std::size_t>(1, std::min(n_p, kScratchCapBytes / (elems_per_p * sizeof(float))));
    CcDeviceBuffer<float> d_xs(p_chunk * n_sym);
    CcDeviceBuffer<float> d_xa(p_chunk * n_asym);
    CcDeviceBuffer<float> d_ys(p_chunk * n_sym);
    CcDeviceBuffer<float> d_ya(p_chunk * n_asym);
    StreamSyncOnUnwind scratch_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < n_p; p0 += p_chunk) {
      const std::size_t pb = std::min(p_chunk, n_p - p0);
      launch_pack_vv_sym_asym<float>(x_p + p0 * vv, d_xs.data(), d_xa.data(), pb, v, n_sym, n_asym,
                                     ctx.stream);
      cc_rm_gemm_f32(bh, false, transpose_w, pb, n_sym, n_sym, 1.0f, d_xs.data(),
                     d_f32_vvvv_sym.data(), 0.0f, d_ys.data(), "vvvv_f32 sym");
      if (n_asym > 0) {
        cc_rm_gemm_f32(bh, false, transpose_w, pb, n_asym, n_asym, 1.0f, d_xa.data(),
                       d_f32_vvvv_asym.data(), 0.0f, d_ya.data(), "vvvv_f32 asym");
      }
      launch_unpack_vv_sym_asym<float, double>(d_ys.data(), d_ya.data(), y_p_f64 + p0 * vv, pb, v,
                                               n_sym, n_asym, accum, ctx.stream);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync contract_vvvv_f32_to_f64");
    scratch_guard.dismiss();
  }

  // O(Q P O V^2) t1 cross-terms + H_p for resident-vvvv forward D05_vv_ladder:
  //   dh_p[p] = sum_q (B_ov[q] * tau_p[p] * B_ov[q]^T)
  //   h_p_out[p] += dh_p[p]
  //   y_p_out[p] += -t1^T * U_L[p] - U_R[p] * t1 + t1^T * dh_p[p] * t1
  void accum_d05_cross_and_hp_f64(const double* tau_p, const double* t1, double* y_p_out,
                                  double* h_p_out, std::size_t n_pair, std::size_t p_tile) {
    if (n_pair == 0 || o == 0 || v == 0) return;
    const std::size_t oo = o * o, ov = o * v, vv = v * v;
    const std::size_t pblk_max = std::min(n_pair, std::max<std::size_t>(1, p_tile));
    CcDeviceBuffer<double> d_gl(pblk_max * ov);
    CcDeviceBuffer<double> d_gr(pblk_max * ov);
    CcDeviceBuffer<double> d_ul(pblk_max * ov);
    CcDeviceBuffer<double> d_ur(pblk_max * ov);
    CcDeviceBuffer<double> d_dh(pblk_max * oo);
    StreamSyncOnUnwind scratch_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < n_pair; p0 += pblk_max) {
      const std::size_t pb = std::min(pblk_max, n_pair - p0);
      const double* tp = tau_p + p0 * vv;
      double* yp = y_p_out + p0 * vv;
      double* hp = h_p_out + p0 * oo;
      check_cuda(cudaMemsetAsync(d_ul.data(), 0, pb * ov * sizeof(double), ctx.stream),
                 "zero d_ul f64");
      check_cuda(cudaMemsetAsync(d_ur.data(), 0, pb * ov * sizeof(double), ctx.stream),
                 "zero d_ur f64");
      check_cuda(cudaMemsetAsync(d_dh.data(), 0, pb * oo * sizeof(double), ctx.stream),
                 "zero d_dh f64");
      for (std::size_t q = 0; q < n_aux; ++q) {
        const double* bov_q = d_b_ov.data() + q * ov;
        const double* bvv_q = d_b_vv.data() + q * vv;
        cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, bov_q, 0, tp,
                               static_cast<long long>(vv), 0.0, d_gl.data(),
                               static_cast<long long>(ov), pb, "vvvv_f64 GL");
        cc_rm_gemm_f64(bh, false, true, pb * o, o, v, 1.0, d_gl.data(), bov_q, 1.0, d_dh.data(),
                       "vvvv_f64 dH");
        cc_rm_gemm_f64(bh, false, true, pb * o, v, v, 1.0, d_gl.data(), bvv_q, 1.0, d_ul.data(),
                       "vvvv_f64 UL");
        cc_rm_gemm_f64(bh, false, true, pb * v, o, v, 1.0, tp, bov_q, 0.0, d_gr.data(),
                       "vvvv_f64 GR");
        cc_rm_gemm_batched_f64(bh, false, false, v, o, v, 1.0, bvv_q, 0, d_gr.data(),
                               static_cast<long long>(ov), 1.0, d_ur.data(),
                               static_cast<long long>(ov), pb, "vvvv_f64 UR");
      }
      launch_axpy(hp, d_dh.data(), pb * oo, ctx.stream);
      cc_rm_gemm_batched_f64(bh, true, false, v, v, o, -1.0, t1, 0, d_ul.data(),
                             static_cast<long long>(ov), 1.0, yp, static_cast<long long>(vv), pb,
                             "vvvv_f64 -t1T*UL");
      cc_rm_gemm_f64(bh, false, false, pb * v, v, o, -1.0, d_ur.data(), t1, 1.0, yp,
                     "vvvv_f64 -UR*t1");
      cc_rm_gemm_f64(bh, false, false, pb * o, v, o, 1.0, d_dh.data(), t1, 0.0, d_gl.data(),
                     "vvvv_f64 dH*t1");
      cc_rm_gemm_batched_f64(bh, true, false, v, v, o, 1.0, t1, 0, d_gl.data(),
                             static_cast<long long>(ov), 1.0, yp, static_cast<long long>(vv), pb,
                             "vvvv_f64 +t1T*dH*t1");
    }
    launch_symmetrize_diag_pairs_vv(y_p_out, o, v, ctx.stream);
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync accum_d05_cross_and_hp_f64");
    scratch_guard.dismiss();
  }

  void accum_d05_cross_and_hp_f32(const float* tau_p, const float* t1, const float* bov_f32,
                                  const float* bvv_f32, double* y_p_f64, double* h_p_f64,
                                  std::size_t n_pair, std::size_t p_tile) {
    if (n_pair == 0 || o == 0 || v == 0) return;
    const std::size_t oo = o * o, ov = o * v, vv = v * v;
    const std::size_t pblk_max = std::min(n_pair, std::max<std::size_t>(1, p_tile));
    CcDeviceBuffer<float> d_gl(pblk_max * ov);
    CcDeviceBuffer<float> d_gr(pblk_max * ov);
    CcDeviceBuffer<float> d_ul(pblk_max * ov);
    CcDeviceBuffer<float> d_ur(pblk_max * ov);
    CcDeviceBuffer<float> d_dh(pblk_max * oo);
    CcDeviceBuffer<float> d_dy(pblk_max * vv);
    StreamSyncOnUnwind scratch_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < n_pair; p0 += pblk_max) {
      const std::size_t pb = std::min(pblk_max, n_pair - p0);
      const float* tp = tau_p + p0 * vv;
      check_cuda(cudaMemsetAsync(d_ul.data(), 0, pb * ov * sizeof(float), ctx.stream),
                 "zero d_ul f32");
      check_cuda(cudaMemsetAsync(d_ur.data(), 0, pb * ov * sizeof(float), ctx.stream),
                 "zero d_ur f32");
      check_cuda(cudaMemsetAsync(d_dh.data(), 0, pb * oo * sizeof(float), ctx.stream),
                 "zero d_dh f32");
      for (std::size_t q = 0; q < n_aux; ++q) {
        const float* bov_q = bov_f32 + q * ov;
        const float* bvv_q = bvv_f32 + q * vv;
        cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, bov_q, 0, tp,
                               static_cast<long long>(vv), 0.0f, d_gl.data(),
                               static_cast<long long>(ov), pb, "vvvv_f32 GL");
        cc_rm_gemm_f32(bh, false, true, pb * o, o, v, 1.0f, d_gl.data(), bov_q, 1.0f, d_dh.data(),
                       "vvvv_f32 dH");
        cc_rm_gemm_f32(bh, false, true, pb * o, v, v, 1.0f, d_gl.data(), bvv_q, 1.0f, d_ul.data(),
                       "vvvv_f32 UL");
        cc_rm_gemm_f32(bh, false, true, pb * v, o, v, 1.0f, tp, bov_q, 0.0f, d_gr.data(),
                       "vvvv_f32 GR");
        cc_rm_gemm_batched_f32(bh, false, false, v, o, v, 1.0f, bvv_q, 0, d_gr.data(),
                               static_cast<long long>(ov), 1.0f, d_ur.data(),
                               static_cast<long long>(ov), pb, "vvvv_f32 UR");
      }
      launch_accum_f32_to_f64(h_p_f64 + p0 * oo, d_dh.data(), pb * oo, ctx.stream);
      cc_rm_gemm_batched_f32(bh, true, false, v, v, o, -1.0f, t1, 0, d_ul.data(),
                             static_cast<long long>(ov), 0.0f, d_dy.data(),
                             static_cast<long long>(vv), pb, "vvvv_f32 -t1T*UL");
      cc_rm_gemm_f32(bh, false, false, pb * v, v, o, -1.0f, d_ur.data(), t1, 1.0f, d_dy.data(),
                     "vvvv_f32 -UR*t1");
      cc_rm_gemm_f32(bh, false, false, pb * o, v, o, 1.0f, d_dh.data(), t1, 0.0f, d_gl.data(),
                     "vvvv_f32 dH*t1");
      cc_rm_gemm_batched_f32(bh, true, false, v, v, o, 1.0f, t1, 0, d_gl.data(),
                             static_cast<long long>(ov), 1.0f, d_dy.data(),
                             static_cast<long long>(vv), pb, "vvvv_f32 +t1T*dH*t1");
      launch_accum_f32_to_f64(y_p_f64 + p0 * vv, d_dy.data(), pb * vv, ctx.stream);
    }
    launch_symmetrize_diag_pairs_vv(y_p_f64, o, v, ctx.stream);
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync accum_d05_cross_and_hp_f32");
    scratch_guard.dismiss();
  }

  void release_hoist_scratch() noexcept {
    release_fp32_cache();
    d_h_cuts = {};
    d_h_tau_p = {};
    d_h_yp = {};
    d_h_hp = {};
  }

  // Pick bounded (q_aux, q_d05, p_d05) tile plan for compiler-generated hoisted DF-RCCSD +
  // upper-triangle (i <= j) symmetric D05_vv_ladder AOT kernels that stays inside kCapBytes
  // (768 MiB) and any explicit caller device_memory_budget_bytes.
  // Returns q_aux == 0 if even (1, 1, 1) exceeds budget (caller falls back to q=1).
  HoistTilePlan select_hoist_plan(bool fp32_aux, bool delta_anchored = false) const {
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    HoistTilePlan plan{};
    if (o == 0 || v == 0 || n_aux == 0) return plan;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;
    const std::size_t cut_elems = ov + vv + 4 * oovv;
    const std::size_t d05_accum_elems =
        n_pair * vv + n_pair * oo + (fp32_aux && !delta_anchored ? 0 : n_pair * vv);
    const std::size_t anchor_extra_d =
        delta_anchored ? (2 * ov + 2 * n_pair * vv + n_pair * oo + 2 * n_pair * ov) : 0;
    const std::size_t hoist_extra_d = cut_elems + d05_accum_elems + anchor_extra_d;

    const std::size_t prep_arena = tiled_aot::df_rccsd_hoist_prepare_arena_elements(o, v, 1);
    const std::size_t core_arena = tiled_aot::df_rccsd_hoist_core_arena_elements(o, v, 1);
    const std::size_t base_fp64_arena = std::max(prep_arena, core_arena);
    const std::size_t f32_cache_elems =
        delta_anchored ? (n_aux * ov + n_aux * vv + ov + 2 * n_pair * vv)
                       : (fp32_aux ? (n_aux * ov + n_aux * vv + ov + oovv + n_pair * vv) : 0);

    std::size_t tile_arena_cap_bytes = 768ULL << 20;
    {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        tile_arena_cap_bytes = std::clamp<std::size_t>(free_b / 4, 768ULL << 20, 3072ULL << 20);
      }
    }
    // Zero-transpose batched d05_sym prefers all n_pair pairs at once (small O(p*v^2) scratch).
    const std::size_t p_cands[] = {n_pair, 128, 64, 32, 16, 8, 4, 2, 1};
    constexpr std::size_t q_cands[] = {32, 16, 8, 4, 2, 1};

    auto fits_budget = [&](std::size_t fp64_arena, std::size_t fp32_arena) {
      if (device_memory_budget_bytes == 0) return true;
      const std::size_t res_elems =
          projected_resident_elems(ov, oovv, 0, 0, fp64_arena, "RHF CCSD hoisted");
      const std::size_t tot_bytes =
          checked_double_bytes(checked_add_elems(res_elems, hoist_extra_d, "RHF CCSD hoisted"),
                               "RHF CCSD hoisted") +
          (f32_cache_elems + fp32_arena) * sizeof(float);
      return tot_bytes <= device_memory_budget_bytes;
    };

    for (std::size_t cand_p_raw : p_cands) {
      const std::size_t pd = std::min(n_pair, cand_p_raw);
      if (pd == 0) continue;
      for (std::size_t cand_q_raw : q_cands) {
        const std::size_t qd = std::min(n_aux, cand_q_raw);
        if (qd == 0) continue;
        const std::size_t fin_arena =
            tiled_aot::d05_sym::df_rccsd_d05_sym_finalize_arena_elements(pd, o, v, 1);
        std::size_t fp64_a = std::max(base_fp64_arena, fin_arena);
        std::size_t fp32_a = 0;
        std::size_t tile_bytes = 0;
        if (delta_anchored) {
          const std::size_t d64 = pd * ov;
          fp64_a = std::max(fp64_a, d64);
          fp32_a = qd * vv + pd * std::max(2 * vv + ov + oo, 4 * ov);
          tile_bytes = d64 * sizeof(double) + fp32_a * sizeof(float);
        } else if (fp32_aux) {
          fp32_a = (qd + 2 * pd) * vv + pd * (ov + oo);
          tile_bytes = fp32_a * sizeof(float);
        } else {
          const std::size_t d64 = (qd + pd) * vv + pd * ov;
          fp64_a = std::max(fp64_a, d64);
          tile_bytes = d64 * sizeof(double);
        }
        const bool is_last = (pd == 1 && qd == 1);
        if ((!is_last && tile_bytes > tile_arena_cap_bytes) || !fits_budget(fp64_a, fp32_a)) {
          if (!is_last) continue;
          return plan;
        }
        // Pick largest q_aux in {64, 32, 16, 8, 4, 2, 1} fitting within the same tile cap & budget.
        const std::size_t max_qa = std::min<std::size_t>(n_aux, 64);
        for (std::size_t qa = max_qa; qa >= 1; qa = (qa > 1) ? (qa / 2) : 0) {
          std::size_t qa_fp64 = fp64_a;
          std::size_t qa_fp32 = fp32_a;
          std::size_t aux_tile_bytes = 0;
          if (fp32_aux && !delta_anchored) {
            const std::size_t a32 =
                tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_tiled_fp32_arena_elements(o, v, qa);
            qa_fp32 = std::max(qa_fp32, a32);
            aux_tile_bytes = a32 * sizeof(float);
          } else {
            const std::size_t a64 =
                tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_arena_elements(o, v, qa);
            qa_fp64 = std::max(qa_fp64, a64);
            aux_tile_bytes = a64 * sizeof(double);
          }
          if ((qa == 1 || aux_tile_bytes <= tile_arena_cap_bytes) &&
              fits_budget(qa_fp64, qa_fp32)) {
            plan.q_aux = qa;
            plan.q_d05 = qd;
            plan.p_d05 = pd;
            plan.fp64_arena = qa_fp64;
            plan.fp32_arena = qa_fp32;
            return plan;
          }
        }
      }
    }
    return plan;
  }

  void run_hoisted_aot(std::span<const double> t1, std::span<const double> t2, bool fp32_aux,
                       const HoistTilePlan& plan, double& e_conv_out, std::vector<double>& r1_out,
                       std::vector<double>& r2_out, std::size_t& work_acc,
                       bool delta_anchored = false) {
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv_sz = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;
    const std::size_t cut_elems = ov + vv + 4 * oovv_sz;
    cublasHandle_t bh = ctx.blas_ctx.handle();

    std::vector<double> e_host(1, 0.0);
    StreamSyncOnUnwind sync_guard(ctx.stream);
    upload_into(d_t1, t1, ctx.stream);
    upload_into(d_t2, t2, ctx.stream);
    d_h_cuts.ensure_capacity(cut_elems);
    d_h_yp.ensure_capacity(n_pair * vv);
    d_h_hp.ensure_capacity(n_pair * oo);
    d_arena.ensure_capacity(plan.fp64_arena);

    // 1. Prepare df_tau once in FP64, then pack upper-triangle (i <= j) pairs into tau_p.
    tiled_aot::df_rccsd_hoist_prepare_Inputs pin{};
    pin.t1 = d_t1.data();
    pin.t2 = d_t2.data();
    const auto pout = tiled_aot::run_df_rccsd_hoist_prepare_cuda(
        o, v, 1, pin, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
    work_acc += tiled_aot::df_rccsd_hoist_prepare_contraction_work(o, v, 1);

    if (fp32_aux && !delta_anchored) {
      if (!f32_cache_ready) {
        d_f32_bov.ensure_capacity(n_aux * ov);
        d_f32_bvv.ensure_capacity(n_aux * vv);
        launch_cast_f64_to_f32(d_b_ov.data(), d_f32_bov.data(), n_aux * ov, ctx.stream);
        launch_cast_f64_to_f32(d_b_vv.data(), d_f32_bvv.data(), n_aux * vv, ctx.stream);
        f32_cache_ready = true;
      }
      d_f32_t1.ensure_capacity(ov);
      d_f32_t2.ensure_capacity(oovv_sz);
      d_f32_tau_p.ensure_capacity(n_pair * vv);
      d_f32_arena.ensure_capacity(plan.fp32_arena);
      launch_cast_f64_to_f32(d_t1.data(), d_f32_t1.data(), ov, ctx.stream);
      launch_cast_f64_to_f32(d_t2.data(), d_f32_t2.data(), oovv_sz, ctx.stream);
      launch_pack_tau_upper<float>(pout.df_tau, d_f32_tau_p.data(), n_pair, o, vv, ctx.stream);
    } else if (delta_anchored) {
      d_f32_arena.ensure_capacity(plan.fp32_arena);
      d_f32_dtau_p.ensure_capacity(n_pair * vv);
      launch_pack_tau_upper<float>(pout.df_tau, d_f32_dtau_p.data(), n_pair, o, vv, ctx.stream,
                                   d_anchor_tau_p.data());
    } else {
      d_h_tau_p.ensure_capacity(n_pair * vv);
      launch_pack_tau_upper<double>(pout.df_tau, d_h_tau_p.data(), n_pair, o, vv, ctx.stream);
    }

    // 2. Accumulate non-D05 hoisted Q-cuts and symmetric upper-triangle D05_vv_ladder in FP64.
    check_cuda(cudaMemsetAsync(d_h_cuts.data(), 0, cut_elems * sizeof(double), ctx.stream),
               "cudaMemsetAsync d_h_cuts");
    // Delta evaluation initializes both full accumulators from the anchor below.
    if (!delta_anchored && n_pair * vv > 0) {
      check_cuda(cudaMemsetAsync(d_h_yp.data(), 0, n_pair * vv * sizeof(double), ctx.stream),
                 "cudaMemsetAsync d_h_yp");
    }
    if (!delta_anchored && n_pair * oo > 0) {
      check_cuda(cudaMemsetAsync(d_h_hp.data(), 0, n_pair * oo * sizeof(double), ctx.stream),
                 "cudaMemsetAsync d_h_hp");
    }
    double* const c_singles = d_h_cuts.data();
    double* const c_lvv = c_singles + ov;
    double* const c_d05 = c_lvv + vv;
    double* const c_wvoov = c_d05 + oovv_sz;
    double* const c_wvovo = c_wvoov + oovv_sz;
    double* const c_xv = c_wvovo + oovv_sz;

    bool can_save_anchor = false;
    if (delta_anchored) {
      if (!f32_cache_ready) {
        d_f32_bov.ensure_capacity(n_aux * ov);
        d_f32_bvv.ensure_capacity(n_aux * vv);
        launch_cast_f64_to_f32(d_b_ov.data(), d_f32_bov.data(), n_aux * ov, ctx.stream);
        launch_cast_f64_to_f32(d_b_vv.data(), d_f32_bvv.data(), n_aux * vv, ctx.stream);
        f32_cache_ready = true;
      }
      d_dt1.ensure_capacity(ov);
      d_u_l.ensure_capacity(n_pair * ov);
      d_u_r.ensure_capacity(n_pair * ov);
      d_f32_t1.ensure_capacity(ov);
      d_f32_tau_p.ensure_capacity(n_pair * vv);

      // Non-D05 hoisted auxiliary cuts stay exact FP64 (O(Q O^3 V^2)), avoiding any O(1e-7)
      // C_fp32(t0+dt) - C_fp32(t0) quantization noise floor when ||dt|| << ||t0||.
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
        tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_Inputs ain{};
        ain.bov = d_b_ov.data() + q0 * ov;
        ain.bvv = d_b_vv.data() + q0 * vv;
        ain.t1 = d_t1.data();
        ain.t2 = d_t2.data();
        const auto aout = tiled_aot::run_df_rccsd_hoist_aux_no_d05_tiled_cuda(
            o, v, blk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
        launch_axpy(c_singles, aout.df_singles_residual, ov, ctx.stream);
        launch_axpy(c_lvv, aout.df_Lvv, vv, ctx.stream);
        launch_axpy(c_wvoov, aout.df_Wvoov, oovv_sz, ctx.stream);
        launch_axpy(c_wvovo, aout.df_Wvovo, oovv_sz, ctx.stream);
        launch_axpy(c_xv, aout.df_Xv, oovv_sz, ctx.stream);
        work_acc += tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_contraction_work(o, v, blk);
      }

      {
        // One-time per-anchor prep: build U_{L,0} = sum_q B_ov*tau_0*M_0^T and
        // U_{R,0} = sum_q M_0*tau_0*B_ov^T in FP32 (multiplied by dt1, so error is
        // O(eps_f32*||dt1||)).
        if (!anchor_delta_prep_ready) {
          launch_cast_f64_to_f32(d_anchor_t1.data(), d_f32_t1.data(), ov, ctx.stream);
          launch_cast_f64_to_f32(d_anchor_tau_p.data(), d_f32_tau_p.data(), n_pair * vv,
                                 ctx.stream);
          if (n_pair * ov > 0) {
            check_cuda(cudaMemsetAsync(d_u_l.data(), 0, n_pair * ov * sizeof(double), ctx.stream),
                       "cudaMemsetAsync d_u_l");
            check_cuda(cudaMemsetAsync(d_u_r.data(), 0, n_pair * ov * sizeof(double), ctx.stream),
                       "cudaMemsetAsync d_u_r");
          }
          float* const m0_f32 = d_f32_arena.data();
          float* const g_f32 = m0_f32 + plan.q_d05 * vv;
          float* const gr_f32 = g_f32 + plan.p_d05 * ov;
          float* const ul_tile_f32 = gr_f32 + plan.p_d05 * ov;
          float* const ur_tile_f32 = ul_tile_f32 + plan.p_d05 * ov;
          for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
            const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
            check_cuda(
                cudaMemcpyAsync(m0_f32, d_f32_bvv.data() + q0 * vv, qblk * vv * sizeof(float),
                                cudaMemcpyDeviceToDevice, ctx.stream),
                "cudaMemcpyAsync m0_f32 prep");
            cc_rm_gemm_batched_f32(bh, true, false, v, v, o, -1.0f, d_f32_t1.data(), 0,
                                   d_f32_bov.data() + q0 * ov, static_cast<long long>(ov), 1.0f,
                                   m0_f32, static_cast<long long>(vv), qblk, "d05_delta m0_prep");
            for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
              const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
              check_cuda(cudaMemsetAsync(ul_tile_f32, 0, pblk * ov * sizeof(float), ctx.stream),
                         "cudaMemsetAsync ul_tile_f32");
              check_cuda(cudaMemsetAsync(ur_tile_f32, 0, pblk * ov * sizeof(float), ctx.stream),
                         "cudaMemsetAsync ur_tile_f32");
              const float* const tau0_slice = d_f32_tau_p.data() + p0 * vv;
              for (std::size_t qi = 0; qi < qblk; ++qi) {
                const float* const m32 = m0_f32 + qi * vv;
                const float* const bov_q = d_f32_bov.data() + (q0 + qi) * ov;
                cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, bov_q, 0, tau0_slice,
                                       static_cast<long long>(vv), 0.0f, g_f32,
                                       static_cast<long long>(ov), pblk, "d05_delta GL0_f32");
                cc_rm_gemm_f32(bh, false, true, pblk * o, v, v, 1.0f, g_f32, m32, 1.0f, ul_tile_f32,
                               "d05_delta UL0_f32");
                cc_rm_gemm_f32(bh, false, true, pblk * v, o, v, 1.0f, tau0_slice, bov_q, 0.0f,
                               gr_f32, "d05_delta GR0_f32");
                cc_rm_gemm_batched_f32(bh, false, false, v, o, v, 1.0f, m32, 0, gr_f32,
                                       static_cast<long long>(ov), 1.0f, ur_tile_f32,
                                       static_cast<long long>(ov), pblk, "d05_delta UR0_f32");
              }
              launch_accum_f32_to_f64(d_u_l.data() + p0 * ov, ul_tile_f32, pblk * ov, ctx.stream);
              launch_accum_f32_to_f64(d_u_r.data() + p0 * ov, ur_tile_f32, pblk * ov, ctx.stream);
            }
          }
          anchor_delta_prep_ready = true;
        }

        // Exact-anchored 4-GEMM D05_vv_ladder (error strictly O(eps_f32 * ||dt||)):
        //   Y_p = Y_0 + sum_q M_cur*(dtau)*M_cur^T - dt1^T*U_{L,0} - U_{R,0}*dt1 + dt1^T*H_0*dt1,
        //   H_p = H_0 + sum_q B_ov*(dtau)*B_ov^T.
        launch_cast_f64_to_f32(d_t1.data(), d_f32_t1.data(), ov, ctx.stream);
        check_cuda(cudaMemcpyAsync(d_h_yp.data(), d_anchor_yp.data(), n_pair * vv * sizeof(double),
                                   cudaMemcpyDeviceToDevice, ctx.stream),
                   "cudaMemcpyAsync anchor_yp");
        check_cuda(cudaMemcpyAsync(d_h_hp.data(), d_anchor_hp.data(), n_pair * oo * sizeof(double),
                                   cudaMemcpyDeviceToDevice, ctx.stream),
                   "cudaMemcpyAsync anchor_hp");
        if (ensure_resident_vvvv_f32(d_f32_bvv.data())) {
          contract_vvvv_f32_to_f64(d_f32_dtau_p.data(), d_h_yp.data(), n_pair, /*accum=*/true,
                                   /*transpose_w=*/true);
          accum_d05_cross_and_hp_f32(d_f32_dtau_p.data(), d_f32_t1.data(), d_f32_bov.data(),
                                     d_f32_bvv.data(), d_h_yp.data(), d_h_hp.data(), n_pair,
                                     plan.p_d05);
          work_acc += n_pair * (v * v * v * v + 4 * n_aux * o * v * v);
        } else {
          float* const m_cur_f32 = d_f32_arena.data();
          float* const z_f32 = m_cur_f32 + plan.q_d05 * vv;
          float* const yp_tile_f32 = z_f32 + plan.p_d05 * vv;
          float* const g_f32 = yp_tile_f32 + plan.p_d05 * vv;
          float* const hp_tile_f32 = g_f32 + plan.p_d05 * ov;
          for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
            const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
            check_cuda(
                cudaMemcpyAsync(m_cur_f32, d_f32_bvv.data() + q0 * vv, qblk * vv * sizeof(float),
                                cudaMemcpyDeviceToDevice, ctx.stream),
                "cudaMemcpyAsync m_cur_f32");
            cc_rm_gemm_batched_f32(bh, true, false, v, v, o, -1.0f, d_f32_t1.data(), 0,
                                   d_f32_bov.data() + q0 * ov, static_cast<long long>(ov), 1.0f,
                                   m_cur_f32, static_cast<long long>(vv), qblk, "d05_delta m_cur");
            for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
              const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
              check_cuda(cudaMemsetAsync(yp_tile_f32, 0, pblk * vv * sizeof(float), ctx.stream),
                         "cudaMemsetAsync yp_tile_f32");
              check_cuda(cudaMemsetAsync(hp_tile_f32, 0, pblk * oo * sizeof(float), ctx.stream),
                         "cudaMemsetAsync hp_tile_f32");
              const float* const dtau_slice = d_f32_dtau_p.data() + p0 * vv;
              for (std::size_t qi = 0; qi < qblk; ++qi) {
                const float* const m32 = m_cur_f32 + qi * vv;
                const float* const bov_q = d_f32_bov.data() + (q0 + qi) * ov;
                cc_rm_gemm_f32(bh, false, true, pblk * v, v, v, 1.0f, dtau_slice, m32, 0.0f, z_f32,
                               "d05_delta Z_f32");
                cc_rm_gemm_batched_f32(bh, false, false, v, v, v, 1.0f, m32, 0, z_f32,
                                       static_cast<long long>(vv), 1.0f, yp_tile_f32,
                                       static_cast<long long>(vv), pblk, "d05_delta Y_f32");
                cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, bov_q, 0, dtau_slice,
                                       static_cast<long long>(vv), 0.0f, g_f32,
                                       static_cast<long long>(ov), pblk, "d05_delta Gd_f32");
                cc_rm_gemm_f32(bh, false, true, pblk * o, o, v, 1.0f, g_f32, bov_q, 1.0f,
                               hp_tile_f32, "d05_delta dH_f32");
              }
              launch_accum_f32_to_f64(d_h_yp.data() + p0 * vv, yp_tile_f32, pblk * vv, ctx.stream);
              launch_accum_f32_to_f64(d_h_hp.data() + p0 * oo, hp_tile_f32, pblk * oo, ctx.stream);
              work_acc +=
                  tiled_aot::d05_sym::df_rccsd_d05_sym_tile_contraction_work(pblk, o, v, qblk);
            }
          }
        }
      }
      // Exact FP64 dt1 cross-terms against cached anchor (U_{L,0}, U_{R,0}, H_0).
      launch_sub_f64(d_t1.data(), d_anchor_t1.data(), d_dt1.data(), ov, ctx.stream);
      double* const g_tmp_f64 = d_arena.data();
      cc_rm_gemm_batched_f64(bh, true, false, v, v, o, -1.0, d_dt1.data(), 0, d_u_l.data(),
                             static_cast<long long>(ov), 1.0, d_h_yp.data(),
                             static_cast<long long>(vv), n_pair, "d05_delta -dt1T*UL0");
      cc_rm_gemm_f64(bh, false, false, n_pair * v, v, o, -1.0, d_u_r.data(), d_dt1.data(), 1.0,
                     d_h_yp.data(), "d05_delta -UR0*dt1");
      for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
        const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
        cc_rm_gemm_f64(bh, false, false, pblk * o, v, o, 1.0, d_anchor_hp.data() + p0 * oo,
                       d_dt1.data(), 0.0, g_tmp_f64, "d05_delta H0*dt1");
        cc_rm_gemm_batched_f64(bh, true, false, v, v, o, 1.0, d_dt1.data(), 0, g_tmp_f64,
                               static_cast<long long>(ov), 1.0, d_h_yp.data() + p0 * vv,
                               static_cast<long long>(vv), pblk, "d05_delta +dt1T*H0*dt1");
      }
    } else if (fp32_aux) {
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
        tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_tiled_fp32_Inputs ain{};
        ain.bov = d_f32_bov.data() + q0 * ov;
        ain.bvv = d_f32_bvv.data() + q0 * vv;
        ain.t1 = d_f32_t1.data();
        ain.t2 = d_f32_t2.data();
        const auto aout = tiled_aot::fp32::run_df_rccsd_hoist_aux_no_d05_tiled_fp32_cuda(
            o, v, blk, ain, d_f32_arena.data(), d_f32_arena.size(), bh, ctx.stream,
            ctx.d_nonfinite.data());
        launch_accum_f32_to_f64(c_singles, aout.df_singles_residual, ov, ctx.stream);
        launch_accum_f32_to_f64(c_lvv, aout.df_Lvv, vv, ctx.stream);
        launch_accum_f32_to_f64(c_wvoov, aout.df_Wvoov, oovv_sz, ctx.stream);
        launch_accum_f32_to_f64(c_wvovo, aout.df_Wvovo, oovv_sz, ctx.stream);
        launch_accum_f32_to_f64(c_xv, aout.df_Xv, oovv_sz, ctx.stream);
        work_acc +=
            tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_tiled_fp32_contraction_work(o, v, blk);
      }
      // Zero-transpose batched FP32 D05_vv_ladder (prefer budget-adaptive resident symmetric vvvv).
      if (ensure_resident_vvvv_f32(d_f32_bvv.data())) {
        contract_vvvv_f32_to_f64(d_f32_tau_p.data(), d_h_yp.data(), n_pair, /*accum=*/false,
                                 /*transpose_w=*/true);
        accum_d05_cross_and_hp_f32(d_f32_tau_p.data(), d_f32_t1.data(), d_f32_bov.data(),
                                   d_f32_bvv.data(), d_h_yp.data(), d_h_hp.data(), n_pair,
                                   plan.p_d05);
        work_acc += n_pair * (v * v * v * v + 4 * n_aux * o * v * v);
      } else {
        float* const m_eff = d_f32_arena.data();
        float* const x_buf = m_eff + plan.q_d05 * vv;
        float* const g_buf = x_buf + plan.p_d05 * vv;
        float* const yp_tile = g_buf + plan.p_d05 * ov;
        float* const hp_tile = yp_tile + plan.p_d05 * vv;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
          const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
          check_cuda(cudaMemcpyAsync(m_eff, d_f32_bvv.data() + q0 * vv, qblk * vv * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "cudaMemcpyAsync m_eff_f32");
          cc_rm_gemm_batched_f32(bh, true, false, v, v, o, -1.0f, d_f32_t1.data(), 0,
                                 d_f32_bov.data() + q0 * ov, static_cast<long long>(ov), 1.0f,
                                 m_eff, static_cast<long long>(vv), qblk, "d05_f32 m_eff");
          for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
            const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
            check_cuda(cudaMemsetAsync(yp_tile, 0, pblk * vv * sizeof(float), ctx.stream),
                       "cudaMemsetAsync yp_tile_f32");
            check_cuda(cudaMemsetAsync(hp_tile, 0, pblk * oo * sizeof(float), ctx.stream),
                       "cudaMemsetAsync hp_tile_f32");
            const float* const tp = d_f32_tau_p.data() + p0 * vv;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const float* const mq = m_eff + qi * vv;
              const float* const bov_q = d_f32_bov.data() + (q0 + qi) * ov;
              cc_rm_gemm_f32(bh, false, true, pblk * v, v, v, 1.0f, tp, mq, 0.0f, x_buf,
                             "d05_f32 Z");
              cc_rm_gemm_batched_f32(bh, false, false, v, v, v, 1.0f, mq, 0, x_buf,
                                     static_cast<long long>(vv), 1.0f, yp_tile,
                                     static_cast<long long>(vv), pblk, "d05_f32 Y");
              cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, bov_q, 0, tp,
                                     static_cast<long long>(vv), 0.0f, g_buf,
                                     static_cast<long long>(ov), pblk, "d05_f32 G");
              cc_rm_gemm_f32(bh, false, true, pblk * o, o, v, 1.0f, g_buf, bov_q, 1.0f, hp_tile,
                             "d05_f32 H");
            }
            launch_accum_f32_to_f64(d_h_yp.data() + p0 * vv, yp_tile, pblk * vv, ctx.stream);
            launch_accum_f32_to_f64(d_h_hp.data() + p0 * oo, hp_tile, pblk * oo, ctx.stream);
            work_acc += tiled_aot::d05_sym_fp32::df_rccsd_d05_sym_tile_fp32_contraction_work(
                pblk, o, v, qblk);
          }
        }
      }
    } else {
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
        tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_Inputs ain{};
        ain.bov = d_b_ov.data() + q0 * ov;
        ain.bvv = d_b_vv.data() + q0 * vv;
        ain.t1 = d_t1.data();
        ain.t2 = d_t2.data();
        const auto aout = tiled_aot::run_df_rccsd_hoist_aux_no_d05_tiled_cuda(
            o, v, blk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
        launch_axpy(c_singles, aout.df_singles_residual, ov, ctx.stream);
        launch_axpy(c_lvv, aout.df_Lvv, vv, ctx.stream);
        launch_axpy(c_wvoov, aout.df_Wvoov, oovv_sz, ctx.stream);
        launch_axpy(c_wvovo, aout.df_Wvovo, oovv_sz, ctx.stream);
        launch_axpy(c_xv, aout.df_Xv, oovv_sz, ctx.stream);
        work_acc += tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_contraction_work(o, v, blk);
      }
      // Zero-transpose batched FP64 D05_vv_ladder (prefer budget-adaptive resident symmetric vvvv).
      if (ensure_resident_vvvv_f64()) {
        contract_vvvv_f64(d_h_tau_p.data(), d_h_yp.data(), n_pair, /*accum=*/false,
                          /*transpose_w=*/true);
        accum_d05_cross_and_hp_f64(d_h_tau_p.data(), d_t1.data(), d_h_yp.data(), d_h_hp.data(),
                                   n_pair, plan.p_d05);
        work_acc += n_pair * (v * v * v * v + 4 * n_aux * o * v * v);
      } else {
        double* const m_eff = d_arena.data();
        double* const x_buf = m_eff + plan.q_d05 * vv;
        double* const g_buf = x_buf + plan.p_d05 * vv;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
          const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
          check_cuda(cudaMemcpyAsync(m_eff, d_b_vv.data() + q0 * vv, qblk * vv * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "cudaMemcpyAsync m_eff_f64");
          cc_rm_gemm_batched_f64(bh, true, false, v, v, o, -1.0, d_t1.data(), 0,
                                 d_b_ov.data() + q0 * ov, static_cast<long long>(ov), 1.0, m_eff,
                                 static_cast<long long>(vv), qblk, "d05_f64 m_eff");
          for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
            const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
            const double* const tp = d_h_tau_p.data() + p0 * vv;
            double* const yp_slice = d_h_yp.data() + p0 * vv;
            double* const hp_slice = d_h_hp.data() + p0 * oo;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const mq = m_eff + qi * vv;
              const double* const bov_q = d_b_ov.data() + (q0 + qi) * ov;
              cc_rm_gemm_f64(bh, false, true, pblk * v, v, v, 1.0, tp, mq, 0.0, x_buf, "d05_f64 Z");
              cc_rm_gemm_batched_f64(bh, false, false, v, v, v, 1.0, mq, 0, x_buf,
                                     static_cast<long long>(vv), 1.0, yp_slice,
                                     static_cast<long long>(vv), pblk, "d05_f64 Y");
              cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, bov_q, 0, tp,
                                     static_cast<long long>(vv), 0.0, g_buf,
                                     static_cast<long long>(ov), pblk, "d05_f64 G");
              cc_rm_gemm_f64(bh, false, true, pblk * o, o, v, 1.0, g_buf, bov_q, 1.0, hp_slice,
                             "d05_f64 H");
            }
            work_acc +=
                tiled_aot::d05_sym::df_rccsd_d05_sym_tile_contraction_work(pblk, o, v, qblk);
          }
        }
      }
      // Record exact FP64 anchor for subsequent FP32-delta refinement when budget permits.
      can_save_anchor = (v >= 32 && n_aux >= 48);
      if (can_save_anchor && device_memory_budget_bytes > 0) {
        const std::size_t anch_elems =
            checked_add_elems(ov, 2 * n_pair * vv + n_pair * oo, "RHF CCSD FP64 anchor");
        const std::size_t total_e = checked_add_elems(
            projected_resident_elems(ov, oovv_sz, 0, 0, plan.fp64_arena, "RHF CCSD anchor"),
            cut_elems + 2 * n_pair * vv + n_pair * oo + anch_elems, "RHF CCSD anchor");
        const std::size_t f32_b_bytes = (d_f32_bov.size() + d_f32_bvv.size()) * sizeof(float);
        can_save_anchor = (total_e * sizeof(double) + f32_b_bytes <= device_memory_budget_bytes);
      }
      if (can_save_anchor) {
        d_anchor_t1.ensure_capacity(ov);
        d_anchor_tau_p.ensure_capacity(n_pair * vv);
        d_anchor_yp.ensure_capacity(n_pair * vv);
        d_anchor_hp.ensure_capacity(n_pair * oo);
      }
    }

    // 2b. Subtract rank-O S*S*tau correction per P slice in FP64 and unpack i <= j -> full c_d05.
    for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
      const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
      tiled_aot::d05_sym::df_rccsd_d05_sym_finalize_Inputs fin{};
      fin.h_p = d_h_hp.data() + p0 * oo;
      fin.t1 = d_t1.data();
      fin.y_p = d_h_yp.data() + p0 * vv;
      const auto fout = tiled_aot::d05_sym::run_df_rccsd_d05_sym_finalize_cuda(
          pblk, o, v, 1, fin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(), ctx.stream,
          ctx.d_nonfinite.data());
      launch_unpack_d05_upper_slice(fout.d05_p, c_d05, p0, pblk, o, v, ctx.stream);
      work_acc += tiled_aot::d05_sym::df_rccsd_d05_sym_finalize_contraction_work(pblk, o, v, 1);
    }

    // 3. Evaluate retained core once in FP64.
    tiled_aot::df_rccsd_hoist_core_Inputs cin{};
    cin.df_D05_vv_ladder = c_d05;
    cin.df_Lvv = c_lvv;
    cin.df_Wvoov = c_wvoov;
    cin.df_Wvovo = c_wvovo;
    cin.df_Xv = c_xv;
    cin.df_singles_residual = c_singles;
    cin.foo = d_foo.data();
    cin.fov = d_fov.data();
    cin.fvv = d_fvv.data();
    cin.oooo = d_oooo.data();
    cin.oovv = d_oovv.data();
    cin.ovoo = d_ovoo.data();
    cin.ovov = d_ovov.data();
    cin.ovvo = d_ovvo.data();
    cin.t1 = d_t1.data();
    cin.t2 = d_t2.data();
    const auto cout = tiled_aot::run_df_rccsd_hoist_core_cuda(o, v, 1, cin, d_arena.data(),
                                                              d_arena.size(), ctx.blas_ctx.handle(),
                                                              ctx.stream, ctx.d_nonfinite.data());
    work_acc += tiled_aot::df_rccsd_hoist_core_contraction_work(o, v, 1);

    launch_symmetrize_r2_oovv(const_cast<double*>(cout.doubles_residual), o, v, ctx.stream);
    r1_out.resize(ov);
    r2_out.resize(oovv_sz);
    download_into(e_host, cout.correlation_energy, ctx.stream);
    download_into(r1_out, cout.singles_residual, ctx.stream);
    download_into(r2_out, cout.doubles_residual, ctx.stream);
    ctx.sync_and_check_finite(delta_anchored
                                  ? "RhfCcsdCudaEngine::eval_residuals_fp32_delta_anchored"
                                  : (fp32_aux ? "RhfCcsdCudaEngine::eval_residuals_fp32_virtual"
                                              : "RhfCcsdCudaEngine::eval_residuals"));
    sync_guard.dismiss();
    e_conv_out = e_host[0];
    if (can_save_anchor) {
      // Finalize and core have finished reading these buffers. Exchange ownership
      // with equally sized scratch only after a successful exact evaluation.
      std::swap(d_anchor_t1, d_t1);
      std::swap(d_anchor_tau_p, d_h_tau_p);
      std::swap(d_anchor_yp, d_h_yp);
      std::swap(d_anchor_hp, d_h_hp);
      anchor_ready = true;
    }
  }

  bool vjp_t_cache_matches(std::span<const double> t1, std::span<const double> t2) const {
    return vjp_t_cache_ready && h_vjp_t1.size() == t1.size() && h_vjp_t2.size() == t2.size() &&
           std::equal(t1.begin(), t1.end(), h_vjp_t1.begin()) &&
           std::equal(t2.begin(), t2.end(), h_vjp_t2.begin());
  }

  // Pick bounded (q_aux, q_d05, p_d05) tile plan for hoisted zero-transpose symmetric
  // D05_vv_ladder RHF VJP (FP64 or FP32) guarded by both device_memory_budget_bytes and free VRAM.
  // Returns q_aux == 0 if even (1, 1, 1) exceeds budget (caller falls back to legacy VJP).
  HoistVjpPlan select_hoist_vjp_plan(bool fp32, bool need_amp, bool need_fac,
                                     std::size_t extra_fp64_elems,
                                     std::size_t min_fp64_arena = 0) const {
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    HoistVjpPlan plan{};
    if (o == 0 || v == 0 || n_aux == 0) return plan;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;

    const std::size_t t_cache_f64 = vv + 2 * oovv + n_pair * vv + n_pair * oo;
    const std::size_t bar_f64 =
        fp32 ? n_pair * vv  // d_lam_btau_p only in FP32 mode
             : (ov + vv + 3 * oovv + n_pair * vv + n_pair * oo + (need_amp ? n_pair * vv : 0));

    const std::size_t prep_a64 = tiled_aot::df_rccsd_hoist_prepare_arena_elements(o, v, 1);
    const std::size_t prep_vjp_a64 = tiled_aot::df_rccsd_hoist_prepare_vjp_arena_elements(o, v, 1);
    const std::size_t core_vjp_a64 = tiled_aot::df_rccsd_hoist_core_vjp_arena_elements(o, v, 1);
    const std::size_t base_a64 = std::max(
        min_fp64_arena, fp32 ? prep_a64 : std::max({prep_a64, prep_vjp_a64, core_vjp_a64}));

    const std::size_t fixed_f32_ints =
        fp32 ? (d_foo.size() + d_fov.size() + d_fvv.size() + d_oooo.size() + d_oovv.size() +
                d_ovoo.size() + d_ovov.size() + d_ovvo.size() + d_b_ov.size() + d_b_vv.size() +
                2 * ov + 2 * oovv)
             : 0;
    const std::size_t hoist_f32_fixed = fp32 ? (vv + 2 * oovv + n_pair * vv + n_pair * oo + ov +
                                                vv + 3 * oovv + n_pair * vv + n_pair * oo)
                                             : 0;
    const std::size_t core_vjp_a32 =
        fp32 ? tiled_aot::fp32::df_rccsd_hoist_core_vjp_fp32_arena_elements(o, v, 1) : 0;
    const std::size_t prep_vjp_a32 =
        fp32 ? tiled_aot::fp32::df_rccsd_hoist_prepare_vjp_fp32_arena_elements(o, v, 1) : 0;
    const std::size_t base_a32 = fp32 ? std::max(core_vjp_a32, prep_vjp_a32) : 0;

    std::size_t free_bytes = 0, total_bytes = 0;
    const bool have_meminfo = (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    std::size_t tile_arena_cap_bytes = 768ULL << 20;
    if (have_meminfo) {
      tile_arena_cap_bytes = std::clamp<std::size_t>(free_bytes / 4, 768ULL << 20, 3072ULL << 20);
    }

    const std::size_t owned_vjp_f64_bytes =
        (d_vjp_t_cuts.size() + d_vjp_tau_p.size() + d_vjp_hp.size() + d_vjp_bar_cuts.size() +
         d_vjp_bar_yp.size() + d_vjp_bar_hp.size() + d_vjp_bar_tau_p.size() +
         d_vjp_d05_scratch.size() + d_lam_btau_p.size() + d_lam_bt1.size() + d_lam_bt2.size()) *
        sizeof(double);
    const std::size_t owned_f32_bytes =
        (d_lam_f32_foo.size() + d_lam_f32_fov.size() + d_lam_f32_fvv.size() +
         d_lam_f32_oooo.size() + d_lam_f32_oovv.size() + d_lam_f32_ovoo.size() +
         d_lam_f32_ovov.size() + d_lam_f32_ovvo.size() + d_lam_f32_bov.size() +
         d_lam_f32_bvv.size() + d_lam_f32_t1.size() + d_lam_f32_t2.size() + d_lam_f32_br1.size() +
         d_lam_f32_br2.size() + d_lam_f32_arena.size() + d_lam_f32_t_cuts.size() +
         d_lam_f32_tau_p.size() + d_lam_f32_hp.size() + d_lam_f32_bar_cuts.size() +
         d_lam_f32_bar_yp.size() + d_lam_f32_bar_hp.size()) *
        sizeof(float);
    const std::size_t cur_arena_bytes = d_arena.size() * sizeof(double);

    auto fits = [&](std::size_t a64, std::size_t d05_s64, std::size_t a32) -> bool {
      const std::size_t res_elems =
          projected_resident_elems(ov, oovv, ov, oovv, a64, "RHF CCSD hoisted VJP");
      const std::size_t f64_extra =
          checked_add_elems(checked_add_elems(t_cache_f64, bar_f64, "RHF CCSD hoisted VJP"),
                            checked_add_elems(d05_s64, extra_fp64_elems, "RHF CCSD hoisted VJP"),
                            "RHF CCSD hoisted VJP");
      const std::size_t f64_total_bytes = checked_double_bytes(
          checked_add_elems(res_elems, f64_extra, "RHF CCSD hoisted VJP"), "RHF CCSD hoisted VJP");
      const std::size_t f32_total_bytes =
          fp32 ? (fixed_f32_ints + hoist_f32_fixed + a32) * sizeof(float) : 0;
      const std::size_t total_req = f64_total_bytes + f32_total_bytes;
      if (device_memory_budget_bytes > 0 && total_req > device_memory_budget_bytes) return false;
      if (have_meminfo) {
        const std::size_t need_new_f64_arena =
            (a64 * sizeof(double) > cur_arena_bytes) ? (a64 * sizeof(double) - cur_arena_bytes) : 0;
        const std::size_t need_new_vjp_f64 =
            (f64_extra * sizeof(double) > owned_vjp_f64_bytes)
                ? (f64_extra * sizeof(double) - owned_vjp_f64_bytes)
                : 0;
        const std::size_t need_new_f32 =
            (f32_total_bytes > owned_f32_bytes) ? (f32_total_bytes - owned_f32_bytes) : 0;
        if (need_new_f64_arena + need_new_vjp_f64 + need_new_f32 > (free_bytes * 3) / 4) {
          return false;
        }
      }
      return true;
    };

    const std::size_t p_cands[] = {n_pair, 128, 64, 32, 16, 8, 4, 2, 1};
    constexpr std::size_t q_cands[] = {32, 16, 8, 4, 2, 1};
    const std::size_t max_qa = std::min<std::size_t>(n_aux, 32);

    for (std::size_t cand_p_raw : p_cands) {
      const std::size_t pd = std::min(n_pair, cand_p_raw);
      if (pd == 0) continue;
      for (std::size_t cand_q_raw : q_cands) {
        const std::size_t qd = std::min(n_aux, cand_q_raw);
        if (qd == 0) continue;
        // FP64 D05 tile scratch (note: also covers H_p build g_buf [pd*ov]).
        const std::size_t d05_s64 =
            fp32 ? (pd * ov)
                 : (need_fac ? ((qd + 6 * pd + 1) * vv + 4 * pd * ov + pd * oo)
                             : ((qd + 3 * pd) * vv + 3 * pd * ov));
        const std::size_t d05_s32 = fp32 ? ((qd + 4 * pd) * vv + 3 * pd * ov) : 0;
        const std::size_t tile_bytes =
            fp32 ? (d05_s32 * sizeof(float)) : (d05_s64 * sizeof(double));
        const bool is_last = (pd == 1 && qd == 1);
        if (!is_last && tile_bytes > tile_arena_cap_bytes) continue;

        for (std::size_t qa = max_qa; qa >= 1; qa = (qa > 1) ? (qa / 2) : 0) {
          const std::size_t tail = n_aux % qa;
          std::size_t qa_a64 = std::max(
              base_a64, tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_arena_elements(o, v, qa));
          if (tail > 0) {
            qa_a64 = std::max(
                qa_a64, tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_arena_elements(o, v, tail));
          }
          std::size_t qa_a32 = std::max(base_a32, d05_s32);
          std::size_t aux_bytes = 0;
          if (fp32) {
            std::size_t a32 =
                tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_amp_vjp_fp32_arena_elements(o, v, qa);
            if (tail > 0) {
              a32 = std::max(a32,
                             tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_amp_vjp_fp32_arena_elements(
                                 o, v, tail));
            }
            qa_a32 = std::max(qa_a32, a32);
            aux_bytes = a32 * sizeof(float);
          } else {
            if (need_amp) {
              std::size_t aa =
                  tiled_aot::df_rccsd_hoist_aux_no_d05_amp_vjp_arena_elements(o, v, qa);
              if (tail > 0) {
                aa = std::max(
                    aa, tiled_aot::df_rccsd_hoist_aux_no_d05_amp_vjp_arena_elements(o, v, tail));
              }
              qa_a64 = std::max(qa_a64, aa);
            }
            if (need_fac) {
              std::size_t fa =
                  tiled_aot::df_rccsd_hoist_aux_no_d05_fac_vjp_arena_elements(o, v, qa);
              if (tail > 0) {
                fa = std::max(
                    fa, tiled_aot::df_rccsd_hoist_aux_no_d05_fac_vjp_arena_elements(o, v, tail));
              }
              qa_a64 = std::max(qa_a64, fa);
            }
            aux_bytes = qa_a64 * sizeof(double);
          }
          if ((qa == 1 || aux_bytes <= tile_arena_cap_bytes) && fits(qa_a64, d05_s64, qa_a32)) {
            plan.q_aux = qa;
            plan.q_d05 = qd;
            plan.p_d05 = pd;
            plan.fp64_arena = qa_a64;
            plan.fp64_d05_scratch = d05_s64;
            plan.fp32_arena = qa_a32;
            return plan;
          }
        }
      }
    }
    return plan;
  }

  // Build T-dependent FP64 hoisted VJP cache (df_Lvv, df_Wvoov, df_Wvovo, tau_p, H_p) once per
  // (t1, t2) state and reuse across all outer FP64, inner FP32 Lambda, and final param_vjp calls.
  void ensure_vjp_t_cache_f64(std::span<const double> t1, std::span<const double> t2,
                              const HoistVjpPlan& plan, std::size_t& work_acc) {
    if (vjp_t_cache_matches(t1, t2)) return;
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;

    StreamSyncOnUnwind cache_guard(ctx.stream);
    upload_into(d_t1, t1, ctx.stream);
    upload_into(d_t2, t2, ctx.stream);
    d_arena.ensure_capacity(plan.fp64_arena);
    d_vjp_t_cuts.ensure_capacity(vv + 2 * oovv);
    d_vjp_tau_p.ensure_capacity(n_pair * vv);
    d_vjp_hp.ensure_capacity(n_pair * oo);
    d_vjp_d05_scratch.ensure_capacity(std::max(plan.fp64_d05_scratch, plan.p_d05 * ov));

    double* const c_lvv = d_vjp_t_cuts.data();
    double* const c_wvoov = c_lvv + vv;
    double* const c_wvovo = c_wvoov + oovv;
    check_cuda(
        cudaMemsetAsync(d_vjp_t_cuts.data(), 0, (vv + 2 * oovv) * sizeof(double), ctx.stream),
        "cudaMemsetAsync d_vjp_t_cuts");
    check_cuda(cudaMemsetAsync(d_vjp_hp.data(), 0, n_pair * oo * sizeof(double), ctx.stream),
               "cudaMemsetAsync d_vjp_hp");

    cublasHandle_t bh = ctx.blas_ctx.handle();
    // 1. tau_p = upper-triangle pack of df_tau(t1, t2).
    {
      tiled_aot::df_rccsd_hoist_prepare_Inputs pin{};
      pin.t1 = d_t1.data();
      pin.t2 = d_t2.data();
      const auto pout = tiled_aot::run_df_rccsd_hoist_prepare_cuda(
          o, v, 1, pin, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
      launch_pack_upper_pair<double, double>(pout.df_tau, d_vjp_tau_p.data(), n_pair, o, vv,
                                             ctx.stream);
      work_acc += tiled_aot::df_rccsd_hoist_prepare_contraction_work(o, v, 1);
    }

    // 2. Accumulate df_Lvv, df_Wvoov, df_Wvovo over Q tiles (O(Q O^2 V^2), no D05 ladder).
    for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
      const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
      tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_Inputs ain{};
      ain.bov = d_b_ov.data() + q0 * ov;
      ain.bvv = d_b_vv.data() + q0 * vv;
      ain.t1 = d_t1.data();
      ain.t2 = d_t2.data();
      const auto aout = tiled_aot::run_df_rccsd_hoist_aux_no_d05_tiled_cuda(
          o, v, blk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
      launch_axpy(c_lvv, aout.df_Lvv, vv, ctx.stream);
      launch_axpy(c_wvoov, aout.df_Wvoov, oovv, ctx.stream);
      launch_axpy(c_wvovo, aout.df_Wvovo, oovv, ctx.stream);
      work_acc += tiled_aot::df_rccsd_hoist_aux_no_d05_tiled_contraction_work(o, v, blk);
    }

    // 3. Accumulate H_p[p, k, l] = sum_{q, c, d} B_ov[q, k, c] tau_p[p, c, d] B_ov[q, l, d].
    double* const g_buf = d_vjp_d05_scratch.data();
    for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
      const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
      const double* const tp = d_vjp_tau_p.data() + p0 * vv;
      double* const hp_slice = d_vjp_hp.data() + p0 * oo;
      for (std::size_t q = 0; q < n_aux; ++q) {
        const double* const bov_q = d_b_ov.data() + q * ov;
        cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, bov_q, 0, tp,
                               static_cast<long long>(vv), 0.0, g_buf, static_cast<long long>(ov),
                               pblk, "vjp_cache H_p G");
        cc_rm_gemm_f64(bh, false, true, pblk * o, o, v, 1.0, g_buf, bov_q, 1.0, hp_slice,
                       "vjp_cache H_p");
      }
      work_acc += n_aux * pblk * (o * v * v + o * o * v);
    }

    check_cuda(cudaStreamSynchronize(ctx.stream), "ensure_vjp_t_cache_f64 sync");
    cache_guard.dismiss();
    h_vjp_t1.assign(t1.begin(), t1.end());
    h_vjp_t2.assign(t2.begin(), t2.end());
    vjp_t_cache_ready = true;
    vjp_ul_eff_ready = false;
    lam_f32_hoist_t_ready = false;
    lam_f32_ul_eff_ready = false;
  }

  // Build T-dependent U_{L,eff}[p,k,b] = sum_q (B_ov[q]*tau_p[p])*M_q^T and
  // U_{R,eff}[p,k,a] = sum_q (B_ov[q]*tau_p[p]^T)*M_q^T once per (t1, t2) state so
  // resident-vvvv Lambda iterations require ZERO Q-loop for bar_t1!
  void ensure_vjp_ul_eff_f64(const HoistVjpPlan& plan) {
    if (vjp_ul_eff_ready) return;
    const std::size_t ov = o * v, vv = v * v;
    const std::size_t n_pair = o * (o + 1) / 2;
    if (n_pair == 0 || o == 0 || v == 0) {
      vjp_ul_eff_ready = true;
      return;
    }
    d_vjp_ul_eff.ensure_capacity(n_pair * ov);
    d_vjp_ur_eff.ensure_capacity(n_pair * ov);
    check_cuda(cudaMemsetAsync(d_vjp_ul_eff.data(), 0, n_pair * ov * sizeof(double), ctx.stream),
               "zero d_vjp_ul_eff");
    check_cuda(cudaMemsetAsync(d_vjp_ur_eff.data(), 0, n_pair * ov * sizeof(double), ctx.stream),
               "zero d_vjp_ur_eff");
    const std::size_t pblk_max = std::min(n_pair, std::max<std::size_t>(1, plan.p_d05));
    CcDeviceBuffer<double> d_mq(vv);
    CcDeviceBuffer<double> d_gl(pblk_max * ov);
    CcDeviceBuffer<double> d_gr(pblk_max * ov);
    StreamSyncOnUnwind scratch_sync_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t q = 0; q < n_aux; ++q) {
      const double* bov_q = d_b_ov.data() + q * ov;
      const double* bvv_q = d_b_vv.data() + q * vv;
      check_cuda(cudaMemcpyAsync(d_mq.data(), bvv_q, vv * sizeof(double), cudaMemcpyDeviceToDevice,
                                 ctx.stream),
                 "copy bvv_q -> d_mq");
      cc_rm_gemm_f64(bh, true, false, v, v, o, -1.0, d_t1.data(), bov_q, 1.0, d_mq.data(),
                     "vjp_ul_eff M_q");
      for (std::size_t p0 = 0; p0 < n_pair; p0 += pblk_max) {
        const std::size_t pb = std::min(pblk_max, n_pair - p0);
        const double* tp = d_vjp_tau_p.data() + p0 * vv;
        cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, bov_q, 0, tp,
                               static_cast<long long>(vv), 0.0, d_gl.data(),
                               static_cast<long long>(ov), pb, "vjp_ul_eff GL");
        cc_rm_gemm_f64(bh, false, true, pb * o, v, v, 1.0, d_gl.data(), d_mq.data(), 1.0,
                       d_vjp_ul_eff.data() + p0 * ov, "vjp_ul_eff UL");
        cc_rm_gemm_batched_f64(bh, false, true, o, v, v, 1.0, bov_q, 0, tp,
                               static_cast<long long>(vv), 0.0, d_gr.data(),
                               static_cast<long long>(ov), pb, "vjp_ul_eff GR");
        cc_rm_gemm_f64(bh, false, true, pb * o, v, v, 1.0, d_gr.data(), d_mq.data(), 1.0,
                       d_vjp_ur_eff.data() + p0 * ov, "vjp_ul_eff UR");
      }
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "ensure_vjp_ul_eff_f64 sync");
    scratch_sync_guard.dismiss();
    vjp_ul_eff_ready = true;
    lam_f32_ul_eff_ready = false;
  }

  // Exact FP64 hoisted zero-transpose symmetric D05_vv_ladder VJP (amplitude and/or factor).
  void run_hoisted_vjp_f64(bool want_amp_grad, double* d_bt1, double* d_bt2, bool want_fac_grad,
                           double* d_bar_b_ov, double* d_bar_b_vv, const HoistVjpPlan& plan,
                           std::size_t& work_acc) {
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;
    cublasHandle_t bh = ctx.blas_ctx.handle();

    d_arena.ensure_capacity(plan.fp64_arena);
    d_vjp_bar_cuts.ensure_capacity(ov + vv + 3 * oovv);
    d_vjp_bar_yp.ensure_capacity(n_pair * vv);
    d_vjp_bar_hp.ensure_capacity(n_pair * oo);
    if (want_amp_grad) d_vjp_bar_tau_p.ensure_capacity(n_pair * vv);
    d_vjp_d05_scratch.ensure_capacity(plan.fp64_d05_scratch);

    const double* const c_lvv = d_vjp_t_cuts.data();
    const double* const c_wvoov = c_lvv + vv;
    const double* const c_wvovo = c_wvoov + oovv;

    double* const bar_s = d_vjp_bar_cuts.data();
    double* const bar_lvv = bar_s + ov;
    double* const bar_wvoov = bar_lvv + vv;
    double* const bar_wvovo = bar_wvoov + oovv;
    double* const bar_xv = bar_wvovo + oovv;

    // 1. Retained hoisted core VJP once -> bar_t1/bar_t2 + hoisted cut cotangents + pair-sym
    // bar_yp.
    {
      tiled_aot::df_rccsd_hoist_core_vjp_Inputs cin{};
      cin.bar_doubles_residual = d_bar_r2.data();
      cin.bar_singles_residual = d_bar_r1.data();
      cin.df_Lvv = c_lvv;
      cin.df_Wvoov = c_wvoov;
      cin.df_Wvovo = c_wvovo;
      cin.foo = d_foo.data();
      cin.fov = d_fov.data();
      cin.fvv = d_fvv.data();
      cin.oooo = d_oooo.data();
      cin.oovv = d_oovv.data();
      cin.ovoo = d_ovoo.data();
      cin.ovov = d_ovov.data();
      cin.ovvo = d_ovvo.data();
      cin.t1 = d_t1.data();
      cin.t2 = d_t2.data();
      const auto cout = tiled_aot::run_df_rccsd_hoist_core_vjp_cuda(
          o, v, 1, cin, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
      work_acc += tiled_aot::df_rccsd_hoist_core_vjp_contraction_work(o, v, 1);
      if (want_amp_grad) {
        launch_axpy(d_bt1, cout.bar_t1, ov, ctx.stream);
        launch_axpy(d_bt2, cout.bar_t2, oovv, ctx.stream);
      }
      check_cuda(cudaMemcpyAsync(bar_s, cout.bar_df_singles_residual, ov * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_singles");
      check_cuda(cudaMemcpyAsync(bar_lvv, cout.bar_df_Lvv, vv * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Lvv");
      check_cuda(cudaMemcpyAsync(bar_wvoov, cout.bar_df_Wvoov, oovv * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Wvoov");
      check_cuda(cudaMemcpyAsync(bar_wvovo, cout.bar_df_Wvovo, oovv * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Wvovo");
      check_cuda(cudaMemcpyAsync(bar_xv, cout.bar_df_Xv, oovv * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Xv");
      launch_pack_upper_pair<double, double>(cout.bar_df_D05_vv_ladder, d_vjp_bar_yp.data(), n_pair,
                                             o, vv, ctx.stream);
    }

    // 2. Non-D05 auxiliary VJP over Q tiles (O(Q O^2 V^2), zero O(V^3) ladder work).
    for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
      const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
      if (want_amp_grad) {
        tiled_aot::df_rccsd_hoist_aux_no_d05_amp_vjp_Inputs ain{};
        ain.bar_df_Lvv = bar_lvv;
        ain.bar_df_Wvoov = bar_wvoov;
        ain.bar_df_Wvovo = bar_wvovo;
        ain.bar_df_Xv = bar_xv;
        ain.bar_df_singles_residual = bar_s;
        ain.bov = d_b_ov.data() + q0 * ov;
        ain.bvv = d_b_vv.data() + q0 * vv;
        ain.t1 = d_t1.data();
        const auto aout = tiled_aot::run_df_rccsd_hoist_aux_no_d05_amp_vjp_cuda(
            o, v, blk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
        launch_axpy(d_bt1, aout.bar_t1, ov, ctx.stream);
        launch_axpy(d_bt2, aout.bar_t2, oovv, ctx.stream);
        work_acc += tiled_aot::df_rccsd_hoist_aux_no_d05_amp_vjp_contraction_work(o, v, blk);
      }
      if (want_fac_grad) {
        tiled_aot::df_rccsd_hoist_aux_no_d05_fac_vjp_Inputs fin{};
        fin.bar_df_Lvv = bar_lvv;
        fin.bar_df_Wvoov = bar_wvoov;
        fin.bar_df_Wvovo = bar_wvovo;
        fin.bar_df_Xv = bar_xv;
        fin.bar_df_singles_residual = bar_s;
        fin.bov = d_b_ov.data() + q0 * ov;
        fin.bvv = d_b_vv.data() + q0 * vv;
        fin.t1 = d_t1.data();
        fin.t2 = d_t2.data();
        const auto fout = tiled_aot::run_df_rccsd_hoist_aux_no_d05_fac_vjp_cuda(
            o, v, blk, fin, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
        launch_axpy(d_bar_b_ov + q0 * ov, fout.bar_bov, blk * ov, ctx.stream);
        launch_axpy(d_bar_b_vv + q0 * vv, fout.bar_bvv, blk * vv, ctx.stream);
        work_acc += tiled_aot::df_rccsd_hoist_aux_no_d05_fac_vjp_contraction_work(o, v, blk);
      }
    }

    // 3. Partition D05_vv_ladder scratch arena.
    double* ptr = d_vjp_d05_scratch.data();
    double* const m_eff = ptr;
    ptr += plan.q_d05 * vv;
    double* const u_buf = ptr;
    ptr += plan.p_d05 * vv;
    double* const uw_buf = ptr;
    ptr += plan.p_d05 * vv;
    double* const bar_yp_w = ptr;
    ptr += plan.p_d05 * vv;
    double* const g_buf = ptr;
    ptr += plan.p_d05 * ov;
    double* const tmp_ov = ptr;
    ptr += plan.p_d05 * ov;
    double* const w_buf = ptr;
    ptr += plan.p_d05 * ov;
    double* tau_p_T = nullptr;
    double* vw_buf = nullptr;
    double* tmp_v_pv = nullptr;
    double* bar_m_q = nullptr;
    double* tmp_o_pv = nullptr;
    double* bar_hp_w = nullptr;
    if (want_fac_grad) {
      tau_p_T = ptr;
      ptr += plan.p_d05 * vv;
      vw_buf = ptr;
      ptr += plan.p_d05 * vv;
      tmp_v_pv = ptr;
      ptr += plan.p_d05 * vv;
      bar_m_q = ptr;
      ptr += vv;
      tmp_o_pv = ptr;
      ptr += plan.p_d05 * ov;
      bar_hp_w = ptr;
      ptr += plan.p_d05 * oo;
    }

    // 3a. Symmetric D05 Finalize VJP: bar_hp = -(t1 * bar_yp) * t1^T and bar_t1_fin.
    for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
      const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
      const double* const byp = d_vjp_bar_yp.data() + p0 * vv;
      double* const bhp = d_vjp_bar_hp.data() + p0 * oo;
      cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, d_t1.data(), 0, byp,
                             static_cast<long long>(vv), 0.0, tmp_ov, static_cast<long long>(ov),
                             pblk, "d05_vjp_f64 bar_hp T");
      cc_rm_gemm_f64(bh, false, true, pblk * o, o, v, -1.0, tmp_ov, d_t1.data(), 0.0, bhp,
                     "d05_vjp_f64 bar_hp");
      work_acc += pblk * (o * v * v + o * o * v);
      if (want_amp_grad) {
        launch_scale_upper_offdiag<double>(byp, bar_yp_w, p0, pblk, o, vv, ctx.stream);
        const double* const hp_sl = d_vjp_hp.data() + p0 * oo;
        cc_rm_gemm_f64(bh, false, false, pblk * o, v, o, 1.0, hp_sl, d_t1.data(), 0.0, tmp_ov,
                       "d05_vjp_f64 Ht1");
        cc_rm_gemm_batched_f64(bh, false, true, o, v, v, 1.0, tmp_ov, static_cast<long long>(ov),
                               bar_yp_w, static_cast<long long>(vv), 0.0, g_buf,
                               static_cast<long long>(ov), pblk, "d05_vjp_f64 fin t1 A");
        launch_reduce_sum_p_to_f64<double>(g_buf, d_bt1, pblk, ov, -1.0, ctx.stream);
        cc_rm_gemm_batched_f64(bh, true, false, o, v, o, 1.0, hp_sl, static_cast<long long>(oo),
                               d_t1.data(), 0, 0.0, tmp_ov, static_cast<long long>(ov), pblk,
                               "d05_vjp_f64 Htt1");
        cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, tmp_ov, static_cast<long long>(ov),
                               bar_yp_w, static_cast<long long>(vv), 0.0, g_buf,
                               static_cast<long long>(ov), pblk, "d05_vjp_f64 fin t1 B");
        launch_reduce_sum_p_to_f64<double>(g_buf, d_bt1, pblk, ov, -1.0, ctx.stream);
        work_acc += pblk * (2 * o * o * v + 2 * o * v * v);
      }
    }

    if (want_amp_grad) {
      check_cuda(
          cudaMemsetAsync(d_vjp_bar_tau_p.data(), 0, n_pair * vv * sizeof(double), ctx.stream),
          "cudaMemsetAsync d_vjp_bar_tau_p");
    }

    // 3b. Zero-transpose batched FP64 D05_vv_ladder VJP (resident vvvv is forward-only; VJP uses
    // full VRAM budget for maximum plan.p_d05 on the hoisted Q-slicing ladder).
    for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
      const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
      const double* const tp = d_vjp_tau_p.data() + p0 * vv;
      const double* const byp = d_vjp_bar_yp.data() + p0 * vv;
      const double* const bhp = d_vjp_bar_hp.data() + p0 * oo;
      double* const btau_sl = want_amp_grad ? (d_vjp_bar_tau_p.data() + p0 * vv) : nullptr;
      launch_scale_upper_offdiag<double>(byp, bar_yp_w, p0, pblk, o, vv, ctx.stream);
      if (want_fac_grad) {
        launch_scale_upper_offdiag<double>(bhp, bar_hp_w, p0, pblk, o, oo, ctx.stream);
        launch_transpose_p_m_n<double>(tp, tau_p_T, pblk, v, v, ctx.stream);
      }
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
        const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
        check_cuda(cudaMemcpyAsync(m_eff, d_b_vv.data() + q0 * vv, qblk * vv * sizeof(double),
                                   cudaMemcpyDeviceToDevice, ctx.stream),
                   "cudaMemcpyAsync d05_vjp_f64 m_eff");
        cc_rm_gemm_batched_f64(bh, true, false, v, v, o, -1.0, d_t1.data(), 0,
                               d_b_ov.data() + q0 * ov, static_cast<long long>(ov), 1.0, m_eff,
                               static_cast<long long>(vv), qblk, "d05_vjp_f64 m_eff");
        for (std::size_t qi = 0; qi < qblk; ++qi) {
          const double* const mq = m_eff + qi * vv;
          const double* const bov_q = d_b_ov.data() + (q0 + qi) * ov;
          if (want_amp_grad) {
            // Core O(P V^3) pair: U = bar_yp * M, bar_tau_p += M^T * U.
            cc_rm_gemm_f64(bh, false, false, pblk * v, v, v, 1.0, byp, mq, 0.0, u_buf,
                           "d05_vjp_f64 U");
            cc_rm_gemm_batched_f64(bh, true, false, v, v, v, 1.0, mq, 0, u_buf,
                                   static_cast<long long>(vv), 1.0, btau_sl,
                                   static_cast<long long>(vv), pblk, "d05_vjp_f64 bar_tau_p Y");
            // Rank-O H term: W = bar_hp * B_ov, bar_tau_p += B_ov^T * W.
            cc_rm_gemm_f64(bh, false, false, pblk * o, v, o, 1.0, bhp, bov_q, 0.0, w_buf,
                           "d05_vjp_f64 W");
            cc_rm_gemm_batched_f64(bh, true, false, v, v, o, 1.0, bov_q, 0, w_buf,
                                   static_cast<long long>(ov), 1.0, btau_sl,
                                   static_cast<long long>(vv), pblk, "d05_vjp_f64 bar_tau_p H");
            // O(P O V^2) bar_t1 contractions (15x smaller than O(P V^3)!).
            launch_scale_upper_offdiag<double>(u_buf, uw_buf, p0, pblk, o, vv, ctx.stream);
            cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, bov_q, 0, tp,
                                   static_cast<long long>(vv), 0.0, g_buf,
                                   static_cast<long long>(ov), pblk, "d05_vjp_f64 G");
            cc_rm_gemm_batched_f64(bh, false, true, o, v, v, 1.0, g_buf, static_cast<long long>(ov),
                                   uw_buf, static_cast<long long>(vv), 0.0, tmp_ov,
                                   static_cast<long long>(ov), pblk, "d05_vjp_f64 t1 term1");
            launch_reduce_sum_p_to_f64<double>(tmp_ov, d_bt1, pblk, ov, -1.0, ctx.stream);
            cc_rm_gemm_batched_f64(bh, false, true, o, v, v, 1.0, bov_q, 0, tp,
                                   static_cast<long long>(vv), 0.0, g_buf,
                                   static_cast<long long>(ov), pblk, "d05_vjp_f64 Gt");
            cc_rm_gemm_f64(bh, false, true, pblk * o, v, v, 1.0, g_buf, mq, 0.0, tmp_ov,
                           "d05_vjp_f64 R");
            cc_rm_gemm_batched_f64(bh, false, false, o, v, v, 1.0, tmp_ov,
                                   static_cast<long long>(ov), bar_yp_w, static_cast<long long>(vv),
                                   0.0, g_buf, static_cast<long long>(ov), pblk,
                                   "d05_vjp_f64 t1 term2");
            launch_reduce_sum_p_to_f64<double>(g_buf, d_bt1, pblk, ov, -1.0, ctx.stream);
            work_acc += pblk * (2 * v * v * v + 6 * o * v * v + o * o * v);
          }
          if (want_fac_grad) {
            double* const bbvv_q = d_bar_b_vv + (q0 + qi) * vv;
            double* const bbov_q = d_bar_b_ov + (q0 + qi) * ov;
            if (!want_amp_grad) {
              cc_rm_gemm_f64(bh, false, false, pblk * v, v, v, 1.0, bar_yp_w, mq, 0.0, uw_buf,
                             "d05_fac_f64 Uw");
              cc_rm_gemm_f64(bh, false, false, pblk * o, v, o, 1.0, bar_hp_w, bov_q, 0.0, w_buf,
                             "d05_fac_f64 Ww");
            } else {
              launch_scale_upper_offdiag<double>(w_buf, w_buf, p0, pblk, o, ov, ctx.stream);
            }
            launch_transpose_p_m_n<double>(uw_buf, tmp_v_pv, pblk, v, v, ctx.stream);
            cc_rm_gemm_f64(bh, false, true, v, v, pblk * v, 1.0, tmp_v_pv, tau_p_T, 0.0, bar_m_q,
                           "d05_fac_f64 bar_M term1");
            cc_rm_gemm_batched_f64(bh, true, false, v, v, v, 1.0, bar_yp_w,
                                   static_cast<long long>(vv), mq, 0, 0.0, vw_buf,
                                   static_cast<long long>(vv), pblk, "d05_fac_f64 Vw");
            launch_transpose_p_m_n<double>(vw_buf, tmp_v_pv, pblk, v, v, ctx.stream);
            cc_rm_gemm_f64(bh, false, false, v, v, pblk * v, 1.0, tmp_v_pv, tp, 1.0, bar_m_q,
                           "d05_fac_f64 bar_M term2");
            launch_accum_symmetrized_vv(bbvv_q, bar_m_q, v, ctx.stream);
            cc_rm_gemm_f64(bh, false, false, o, v, v, -1.0, d_t1.data(), bar_m_q, 1.0, bbov_q,
                           "d05_fac_f64 bar_bov M");
            launch_transpose_p_m_n<double>(w_buf, tmp_o_pv, pblk, o, v, ctx.stream);
            cc_rm_gemm_f64(bh, false, true, o, v, pblk * v, 1.0, tmp_o_pv, tau_p_T, 1.0, bbov_q,
                           "d05_fac_f64 bar_bov H1");
            cc_rm_gemm_batched_f64(bh, true, false, o, v, o, 1.0, bar_hp_w,
                                   static_cast<long long>(oo), bov_q, 0, 0.0, tmp_ov,
                                   static_cast<long long>(ov), pblk, "d05_fac_f64 Wtw");
            launch_transpose_p_m_n<double>(tmp_ov, tmp_o_pv, pblk, o, v, ctx.stream);
            cc_rm_gemm_f64(bh, false, false, o, v, pblk * v, 1.0, tmp_o_pv, tp, 1.0, bbov_q,
                           "d05_fac_f64 bar_bov H2");
            work_acc += pblk * (3 * v * v * v + 2 * o * v * v + o * o * v) + o * v * v;
          }
        }
      }
    }

    // 4. Unpack bar_tau_p -> bar_tau (reusing bar_xv slot!) -> df_rccsd_hoist_prepare_vjp.
    if (want_amp_grad) {
      launch_unpack_upper_pair<double, double>(d_vjp_bar_tau_p.data(), bar_xv, n_pair, o, v,
                                               ctx.stream);
      tiled_aot::df_rccsd_hoist_prepare_vjp_Inputs pin{};
      pin.bar_df_tau = bar_xv;
      pin.t1 = d_t1.data();
      const auto pout = tiled_aot::run_df_rccsd_hoist_prepare_vjp_cuda(
          o, v, 1, pin, d_arena.data(), d_arena.size(), bh, ctx.stream, ctx.d_nonfinite.data());
      launch_axpy(d_bt1, pout.bar_t1, ov, ctx.stream);
      launch_axpy(d_bt2, pout.bar_t2, oovv, ctx.stream);
      work_acc += tiled_aot::df_rccsd_hoist_prepare_vjp_contraction_work(o, v, 1);
    }
  }

  // Strict IEEE FP32 (CUBLAS_PEDANTIC_MATH) hoisted zero-transpose symmetric D05_vv_ladder VJP
  // with FP64 accumulation across auxiliary tiles for inner Lambda defect-correction solves.
  bool run_hoisted_vjp_fp32(std::span<const double> t1, std::span<const double> t2,
                            std::span<const double> bar_r1, std::span<const double> bar_r2,
                            std::span<double> bar_t1_out, std::span<double> bar_t2_out,
                            std::size_t& work_acc, bool reuse_t_cache) {
    namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
    const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;
    const std::size_t n_pair = o * (o + 1) / 2;
    // Always evict FP64 vvvv before planning FP32 Lambda so FP64 vvvv never collapses plan.p_d05.
    release_resident_vvvv_f64_cache();
    auto plan = select_hoist_vjp_plan(/*fp32=*/true, /*need_amp=*/true, /*need_fac=*/false,
                                      /*extra_fp64_elems=*/ov + oovv);
    // Protect plan.p_d05: with resident d_f32_vvvv active, plan.p_d05 is only used as the
    // cross-term batch chunk (no D05 Q-slicing loop), so >= min(n_pair, 16) avoids collapse.
    // If d_f32_vvvv still causes collapse, evict it and keep vvvv_f32_attempted=true so it
    // never thrash-rebuilds on subsequent Lambda iterations.
    const std::size_t p_d05_target = std::min<std::size_t>(n_pair, 16);
    bool vvvv_evicted_for_budget = false;
    if (vvvv_f32_ready && (plan.q_aux == 0 || plan.p_d05 < p_d05_target)) {
      release_resident_vvvv_cache();
      vvvv_f32_attempted = true;
      vvvv_evicted_for_budget = true;
      plan = select_hoist_vjp_plan(/*fp32=*/true, /*need_amp=*/true, /*need_fac=*/false,
                                   /*extra_fp64_elems=*/ov + oovv);
    }
    if (plan.q_aux == 0) return false;

    StreamSyncOnUnwind sync_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    if (!lam_f32_integrals_ready) {
      auto cast_buf = [&](const CcDeviceBuffer<double>& src, CcDeviceBuffer<float>& dst) {
        dst.ensure_capacity(src.size());
        launch_cast_f64_to_f32(src.data(), dst.data(), src.size(), ctx.stream);
      };
      cast_buf(d_foo, d_lam_f32_foo);
      cast_buf(d_fov, d_lam_f32_fov);
      cast_buf(d_fvv, d_lam_f32_fvv);
      cast_buf(d_oooo, d_lam_f32_oooo);
      cast_buf(d_oovv, d_lam_f32_oovv);
      cast_buf(d_ovoo, d_lam_f32_ovoo);
      cast_buf(d_ovov, d_lam_f32_ovov);
      cast_buf(d_ovvo, d_lam_f32_ovvo);
      cast_buf(d_b_ov, d_lam_f32_bov);
      cast_buf(d_b_vv, d_lam_f32_bvv);
      lam_f32_integrals_ready = true;
    }

    if (!reuse_t_cache || !lam_f32_t_ready || !lam_f32_hoist_t_ready ||
        !vjp_t_cache_matches(t1, t2)) {
      ensure_vjp_t_cache_f64(t1, t2, plan, work_acc);
      d_lam_f32_t1.ensure_capacity(ov);
      d_lam_f32_t2.ensure_capacity(oovv);
      d_lam_f32_t_cuts.ensure_capacity(vv + 2 * oovv);
      d_lam_f32_tau_p.ensure_capacity(n_pair * vv);
      d_lam_f32_hp.ensure_capacity(n_pair * oo);
      launch_cast_f64_to_f32(d_t1.data(), d_lam_f32_t1.data(), ov, ctx.stream);
      launch_cast_f64_to_f32(d_t2.data(), d_lam_f32_t2.data(), oovv, ctx.stream);
      launch_cast_f64_to_f32(d_vjp_t_cuts.data(), d_lam_f32_t_cuts.data(), vv + 2 * oovv,
                             ctx.stream);
      launch_cast_f64_to_f32(d_vjp_tau_p.data(), d_lam_f32_tau_p.data(), n_pair * vv, ctx.stream);
      launch_cast_f64_to_f32(d_vjp_hp.data(), d_lam_f32_hp.data(), n_pair * oo, ctx.stream);
      lam_f32_t_ready = true;
      lam_f32_hoist_t_ready = true;
    }

    upload_into(d_bar_r1, bar_r1, ctx.stream);
    upload_into(d_bar_r2, bar_r2, ctx.stream);
    d_lam_f32_br1.ensure_capacity(ov);
    d_lam_f32_br2.ensure_capacity(oovv);
    launch_cast_f64_to_f32(d_bar_r1.data(), d_lam_f32_br1.data(), ov, ctx.stream);
    launch_cast_f64_to_f32(d_bar_r2.data(), d_lam_f32_br2.data(), oovv, ctx.stream);

    d_lam_f32_bar_cuts.ensure_capacity(ov + vv + 3 * oovv);
    d_lam_f32_bar_yp.ensure_capacity(n_pair * vv);
    d_lam_f32_bar_hp.ensure_capacity(n_pair * oo);
    d_lam_f32_arena.ensure_capacity(plan.fp32_arena);
    d_lam_bt1.ensure_capacity(ov);
    d_lam_bt2.ensure_capacity(oovv);
    d_lam_btau_p.ensure_capacity(n_pair * vv);
    check_cuda(cudaMemsetAsync(d_lam_bt1.data(), 0, ov * sizeof(double), ctx.stream),
               "cudaMemsetAsync d_lam_bt1");
    check_cuda(cudaMemsetAsync(d_lam_bt2.data(), 0, oovv * sizeof(double), ctx.stream),
               "cudaMemsetAsync d_lam_bt2");
    check_cuda(cudaMemsetAsync(d_lam_btau_p.data(), 0, n_pair * vv * sizeof(double), ctx.stream),
               "cudaMemsetAsync d_lam_btau_p");

    const float* const c_lvv = d_lam_f32_t_cuts.data();
    const float* const c_wvoov = c_lvv + vv;
    const float* const c_wvovo = c_wvoov + oovv;

    float* const bar_s = d_lam_f32_bar_cuts.data();
    float* const bar_lvv = bar_s + ov;
    float* const bar_wvoov = bar_lvv + vv;
    float* const bar_wvovo = bar_wvoov + oovv;
    float* const bar_xv = bar_wvovo + oovv;

    // 1. Retained hoisted core VJP once in FP32 -> accumulate bar_t1/bar_t2 in FP64.
    {
      tiled_aot::fp32::df_rccsd_hoist_core_vjp_fp32_Inputs cin{};
      cin.bar_doubles_residual = d_lam_f32_br2.data();
      cin.bar_singles_residual = d_lam_f32_br1.data();
      cin.df_Lvv = c_lvv;
      cin.df_Wvoov = c_wvoov;
      cin.df_Wvovo = c_wvovo;
      cin.foo = d_lam_f32_foo.data();
      cin.fov = d_lam_f32_fov.data();
      cin.fvv = d_lam_f32_fvv.data();
      cin.oooo = d_lam_f32_oooo.data();
      cin.oovv = d_lam_f32_oovv.data();
      cin.ovoo = d_lam_f32_ovoo.data();
      cin.ovov = d_lam_f32_ovov.data();
      cin.ovvo = d_lam_f32_ovvo.data();
      cin.t1 = d_lam_f32_t1.data();
      cin.t2 = d_lam_f32_t2.data();
      const auto cout = tiled_aot::fp32::run_df_rccsd_hoist_core_vjp_fp32_cuda(
          o, v, 1, cin, d_lam_f32_arena.data(), d_lam_f32_arena.size(), bh, ctx.stream,
          ctx.d_nonfinite.data());
      work_acc += tiled_aot::fp32::df_rccsd_hoist_core_vjp_fp32_contraction_work(o, v, 1);
      launch_accum_f32_to_f64(d_lam_bt1.data(), cout.bar_t1, ov, ctx.stream);
      launch_accum_f32_to_f64(d_lam_bt2.data(), cout.bar_t2, oovv, ctx.stream);
      check_cuda(cudaMemcpyAsync(bar_s, cout.bar_df_singles_residual, ov * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_singles_f32");
      check_cuda(cudaMemcpyAsync(bar_lvv, cout.bar_df_Lvv, vv * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Lvv_f32");
      check_cuda(cudaMemcpyAsync(bar_wvoov, cout.bar_df_Wvoov, oovv * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Wvoov_f32");
      check_cuda(cudaMemcpyAsync(bar_wvovo, cout.bar_df_Wvovo, oovv * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Wvovo_f32");
      check_cuda(cudaMemcpyAsync(bar_xv, cout.bar_df_Xv, oovv * sizeof(float),
                                 cudaMemcpyDeviceToDevice, ctx.stream),
                 "cudaMemcpyAsync bar_df_Xv_f32");
      launch_pack_upper_pair<float, float>(cout.bar_df_D05_vv_ladder, d_lam_f32_bar_yp.data(),
                                           n_pair, o, vv, ctx.stream);
    }

    // 2. Non-D05 auxiliary VJP over Q tiles in FP32, accumulated into FP64.
    for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
      const std::size_t blk = std::min(plan.q_aux, n_aux - q0);
      tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_amp_vjp_fp32_Inputs ain{};
      ain.bar_df_Lvv = bar_lvv;
      ain.bar_df_Wvoov = bar_wvoov;
      ain.bar_df_Wvovo = bar_wvovo;
      ain.bar_df_Xv = bar_xv;
      ain.bar_df_singles_residual = bar_s;
      ain.bov = d_lam_f32_bov.data() + q0 * ov;
      ain.bvv = d_lam_f32_bvv.data() + q0 * vv;
      ain.t1 = d_lam_f32_t1.data();
      const auto aout = tiled_aot::fp32::run_df_rccsd_hoist_aux_no_d05_amp_vjp_fp32_cuda(
          o, v, blk, ain, d_lam_f32_arena.data(), d_lam_f32_arena.size(), bh, ctx.stream,
          ctx.d_nonfinite.data());
      launch_accum_f32_to_f64(d_lam_bt1.data(), aout.bar_t1, ov, ctx.stream);
      launch_accum_f32_to_f64(d_lam_bt2.data(), aout.bar_t2, oovv, ctx.stream);
      work_acc +=
          tiled_aot::fp32::df_rccsd_hoist_aux_no_d05_amp_vjp_fp32_contraction_work(o, v, blk);
    }

    // 3. Zero-transpose batched FP32 D05_vv_ladder VJP with FP64 accumulation across Q tiles.
    float* ptr = d_lam_f32_arena.data();
    float* const m_eff = ptr;
    ptr += plan.q_d05 * vv;
    float* const u_buf = ptr;
    ptr += plan.p_d05 * vv;
    float* const uw_buf = ptr;
    ptr += plan.p_d05 * vv;
    float* const bar_yp_w = ptr;
    ptr += plan.p_d05 * vv;
    float* const btau_tile = ptr;
    ptr += plan.p_d05 * vv;
    float* const g_buf = ptr;
    ptr += plan.p_d05 * ov;
    float* const tmp_ov = ptr;
    ptr += plan.p_d05 * ov;
    float* const w_buf = ptr;
    ptr += plan.p_d05 * ov;

    for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
      const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
      const float* const byp = d_lam_f32_bar_yp.data() + p0 * vv;
      float* const bhp = d_lam_f32_bar_hp.data() + p0 * oo;
      const float* const hp_sl = d_lam_f32_hp.data() + p0 * oo;
      cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, d_lam_f32_t1.data(), 0, byp,
                             static_cast<long long>(vv), 0.0f, tmp_ov, static_cast<long long>(ov),
                             pblk, "d05_vjp_f32 bar_hp T");
      cc_rm_gemm_f32(bh, false, true, pblk * o, o, v, -1.0f, tmp_ov, d_lam_f32_t1.data(), 0.0f, bhp,
                     "d05_vjp_f32 bar_hp");
      launch_scale_upper_offdiag<float>(byp, bar_yp_w, p0, pblk, o, vv, ctx.stream);
      cc_rm_gemm_f32(bh, false, false, pblk * o, v, o, 1.0f, hp_sl, d_lam_f32_t1.data(), 0.0f,
                     tmp_ov, "d05_vjp_f32 Ht1");
      cc_rm_gemm_batched_f32(bh, false, true, o, v, v, 1.0f, tmp_ov, static_cast<long long>(ov),
                             bar_yp_w, static_cast<long long>(vv), 0.0f, g_buf,
                             static_cast<long long>(ov), pblk, "d05_vjp_f32 fin t1 A");
      launch_reduce_sum_p_to_f64<float>(g_buf, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);
      cc_rm_gemm_batched_f32(bh, true, false, o, v, o, 1.0f, hp_sl, static_cast<long long>(oo),
                             d_lam_f32_t1.data(), 0, 0.0f, tmp_ov, static_cast<long long>(ov), pblk,
                             "d05_vjp_f32 Htt1");
      cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, tmp_ov, static_cast<long long>(ov),
                             bar_yp_w, static_cast<long long>(vv), 0.0f, g_buf,
                             static_cast<long long>(ov), pblk, "d05_vjp_f32 fin t1 B");
      launch_reduce_sum_p_to_f64<float>(g_buf, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);
      work_acc += pblk * (3 * o * v * v + 3 * o * o * v);
    }

    // Resident FP32 vvvv in RHF Lambda with strict <40,000 MiB admission,
    // preserved plan.p_d05, zero-Q-loop bar_t1 via U_{L/R,eff}, and non-inverted q-batched cross
    // terms.
    bool use_lam_vvvv_f32 = false;
    if (resident_vvvv_enabled && !vvvv_evicted_for_budget && plan.p_d05 >= p_d05_target) {
      if (vvvv_f32_ready) {
        std::size_t free_b = 0, total_b = 0;
        const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
                            ((total_b - free_b) + (192ULL << 20) <= 40000ULL * (1ULL << 20));
        const bool bud_ok = (device_memory_budget_bytes == 0) ||
                            (current_owned_bytes() + (192ULL << 20) <= device_memory_budget_bytes);
        if (mem_ok && bud_ok) {
          use_lam_vvvv_f32 = true;
        } else {
          release_resident_vvvv_cache();
          vvvv_f32_attempted = true;
        }
      } else {
        use_lam_vvvv_f32 = ensure_resident_vvvv_f32(d_lam_f32_bvv.data());
      }
    }

    if (use_lam_vvvv_f32) {
      ensure_vjp_ul_eff_f64(plan);
      if (!lam_f32_ul_eff_ready) {
        d_lam_f32_ul_eff.ensure_capacity(n_pair * ov);
        d_lam_f32_ur_eff.ensure_capacity(n_pair * ov);
        launch_cast_f64_to_f32(d_vjp_ul_eff.data(), d_lam_f32_ul_eff.data(), n_pair * ov,
                               ctx.stream);
        launch_cast_f64_to_f32(d_vjp_ur_eff.data(), d_lam_f32_ur_eff.data(), n_pair * ov,
                               ctx.stream);
        lam_f32_ul_eff_ready = true;
      }
      // 3a. Exact O(P V^4) contraction via two large FP32 SGEMMs on resident S/A vvvv.
      contract_vvvv_f32_to_f64(d_lam_f32_bar_yp.data(), d_lam_btau_p.data(), n_pair,
                               /*accum=*/false, /*transpose_w=*/false);
      // 3b. Zero-Q-loop bar_t1 + non-inverted q-batched O(Q P O V^2) cross terms for bar_tau_p.
      const std::size_t q_cross_cap = std::min<std::size_t>(
          n_aux, std::max<std::size_t>(
                     1, (64ULL << 20) / std::max<std::size_t>(1, plan.p_d05 * ov * sizeof(float))));
      CcDeviceBuffer<float> d_z1(q_cross_cap * plan.p_d05 * ov);
      CcDeviceBuffer<float> d_z1_t(q_cross_cap * plan.p_d05 * ov);
      CcDeviceBuffer<float> d_ur_t(plan.p_d05 * ov);
      StreamSyncOnUnwind lam_vvvv_guard(ctx.stream);
      constexpr unsigned int kThreads = 256;
      for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
        const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
        const float* const byp = d_lam_f32_bar_yp.data() + p0 * vv;
        launch_scale_upper_offdiag<float>(byp, bar_yp_w, p0, pblk, o, vv, ctx.stream);
        cc_rm_gemm_batched_f32(bh, false, true, o, v, v, 1.0f, d_lam_f32_ul_eff.data() + p0 * ov,
                               static_cast<long long>(ov), bar_yp_w, static_cast<long long>(vv),
                               0.0f, tmp_ov, static_cast<long long>(ov), pblk,
                               "d05_vjp_vvvv_f32 bt1 term1");
        launch_reduce_sum_p_to_f64<float>(tmp_ov, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);
        cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, d_lam_f32_ur_eff.data() + p0 * ov,
                               static_cast<long long>(ov), bar_yp_w, static_cast<long long>(vv),
                               0.0f, tmp_ov, static_cast<long long>(ov), pblk,
                               "d05_vjp_vvvv_f32 bt1 term2");
        launch_reduce_sum_p_to_f64<float>(tmp_ov, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);

        // tilde_UL [pblk, o, v] = t1 * byp, tilde_UR [pblk, v, o] = byp * t1^T -> ur_t [v, pblk,
        // o].
        cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, d_lam_f32_t1.data(), 0, byp,
                               static_cast<long long>(vv), 0.0f, g_buf, static_cast<long long>(ov),
                               pblk, "d05_vjp_vvvv_f32 tilde_UL");
        cc_rm_gemm_f32(bh, false, true, pblk * v, o, v, 1.0f, byp, d_lam_f32_t1.data(), 0.0f, w_buf,
                       "d05_vjp_vvvv_f32 tilde_UR");
        k_cc_tr_p_v_o_to_v_p_o<<<static_cast<unsigned>((pblk * ov + kThreads - 1) / kThreads),
                                 kThreads, 0, ctx.stream>>>(w_buf, d_ur_t.data(), pblk, v, o);

        check_cuda(cudaMemsetAsync(btau_tile, 0, pblk * vv * sizeof(float), ctx.stream),
                   "zero btau_tile_vvvv_f32");
        for (std::size_t q0 = 0; q0 < n_aux; q0 += q_cross_cap) {
          const std::size_t qblk = std::min(q_cross_cap, n_aux - q0);
          const float* const bov_q0 = d_lam_f32_bov.data() + q0 * ov;
          const float* const bvv_q0 = d_lam_f32_bvv.data() + q0 * vv;
          const std::size_t n_qpo = qblk * pblk * ov;
          const unsigned int blk_qpo = static_cast<unsigned>((n_qpo + kThreads - 1) / kThreads);
          // Term 1: Z1[q, p, o, v] = tilde_UL[p*o, v] * B_vv[q, v, v] -> Z1_t[p, q*o, v] ->
          // -B_ov^T * Z1_t
          cc_rm_gemm_batched_f32(bh, false, false, pblk * o, v, v, 1.0f, g_buf, 0, bvv_q0,
                                 static_cast<long long>(vv), 0.0f, d_z1.data(),
                                 static_cast<long long>(pblk * ov), qblk,
                                 "d05_vjp_vvvv_f32 qbatched UL*Bvv");
          k_cc_tr_q_p_ov_to_p_q_ov<<<blk_qpo, kThreads, 0, ctx.stream>>>(d_z1.data(), d_z1_t.data(),
                                                                         qblk, pblk, ov);
          cc_rm_gemm_batched_f32(bh, true, false, v, v, qblk * o, -1.0f, bov_q0, 0, d_z1_t.data(),
                                 static_cast<long long>(qblk * ov), 1.0f, btau_tile,
                                 static_cast<long long>(vv), pblk,
                                 "d05_vjp_vvvv_f32 qbatched -BovT*Z1");
          // Term 2: Z2[q, v, p*o] = B_vv[q]^T * ur_t[v, p*o] -> Z2_t[p*v, q*o] -> -Z2_t * B_ov
          cc_rm_gemm_batched_f32(bh, true, false, v, pblk * o, v, 1.0f, bvv_q0,
                                 static_cast<long long>(vv), d_ur_t.data(), 0, 0.0f, d_z1.data(),
                                 static_cast<long long>(pblk * ov), qblk,
                                 "d05_vjp_vvvv_f32 qbatched BvvT*UR");
          k_cc_tr_q_v_p_o_to_p_v_q_o<<<blk_qpo, kThreads, 0, ctx.stream>>>(
              d_z1.data(), d_z1_t.data(), qblk, v, pblk, o);
          cc_rm_gemm_f32(bh, false, false, pblk * v, v, qblk * o, -1.0f, d_z1_t.data(), bov_q0,
                         1.0f, btau_tile, "d05_vjp_vvvv_f32 qbatched -Z2*Bov");
        }
        launch_accum_f32_to_f64(d_lam_btau_p.data() + p0 * vv, btau_tile, pblk * vv, ctx.stream);
        work_acc += pblk * (v * v * v * v + 4 * n_aux * o * v * v + 4 * o * v * v);
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "sync d05_vjp_vvvv_f32");
      lam_vvvv_guard.dismiss();
    } else {
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_d05) {
        const std::size_t qblk = std::min(plan.q_d05, n_aux - q0);
        check_cuda(cudaMemcpyAsync(m_eff, d_lam_f32_bvv.data() + q0 * vv, qblk * vv * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx.stream),
                   "cudaMemcpyAsync d05_vjp_f32 m_eff");
        cc_rm_gemm_batched_f32(bh, true, false, v, v, o, -1.0f, d_lam_f32_t1.data(), 0,
                               d_lam_f32_bov.data() + q0 * ov, static_cast<long long>(ov), 1.0f,
                               m_eff, static_cast<long long>(vv), qblk, "d05_vjp_f32 m_eff");
        for (std::size_t p0 = 0; p0 < n_pair; p0 += plan.p_d05) {
          const std::size_t pblk = std::min(plan.p_d05, n_pair - p0);
          const float* const tp = d_lam_f32_tau_p.data() + p0 * vv;
          const float* const byp = d_lam_f32_bar_yp.data() + p0 * vv;
          const float* const bhp = d_lam_f32_bar_hp.data() + p0 * oo;
          launch_scale_upper_offdiag<float>(byp, bar_yp_w, p0, pblk, o, vv, ctx.stream);
          check_cuda(cudaMemsetAsync(btau_tile, 0, pblk * vv * sizeof(float), ctx.stream),
                     "cudaMemsetAsync btau_tile_f32");
          for (std::size_t qi = 0; qi < qblk; ++qi) {
            const float* const mq = m_eff + qi * vv;
            const float* const bov_q = d_lam_f32_bov.data() + (q0 + qi) * ov;
            cc_rm_gemm_f32(bh, false, false, pblk * v, v, v, 1.0f, byp, mq, 0.0f, u_buf,
                           "d05_vjp_f32 U");
            cc_rm_gemm_batched_f32(bh, true, false, v, v, v, 1.0f, mq, 0, u_buf,
                                   static_cast<long long>(vv), 1.0f, btau_tile,
                                   static_cast<long long>(vv), pblk, "d05_vjp_f32 bar_tau_p Y");
            cc_rm_gemm_f32(bh, false, false, pblk * o, v, o, 1.0f, bhp, bov_q, 0.0f, w_buf,
                           "d05_vjp_f32 W");
            cc_rm_gemm_batched_f32(bh, true, false, v, v, o, 1.0f, bov_q, 0, w_buf,
                                   static_cast<long long>(ov), 1.0f, btau_tile,
                                   static_cast<long long>(vv), pblk, "d05_vjp_f32 bar_tau_p H");
            launch_scale_upper_offdiag<float>(u_buf, uw_buf, p0, pblk, o, vv, ctx.stream);
            cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, bov_q, 0, tp,
                                   static_cast<long long>(vv), 0.0f, g_buf,
                                   static_cast<long long>(ov), pblk, "d05_vjp_f32 G");
            cc_rm_gemm_batched_f32(bh, false, true, o, v, v, 1.0f, g_buf,
                                   static_cast<long long>(ov), uw_buf, static_cast<long long>(vv),
                                   0.0f, tmp_ov, static_cast<long long>(ov), pblk,
                                   "d05_vjp_f32 t1 term1");
            launch_reduce_sum_p_to_f64<float>(tmp_ov, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);
            cc_rm_gemm_batched_f32(bh, false, true, o, v, v, 1.0f, bov_q, 0, tp,
                                   static_cast<long long>(vv), 0.0f, g_buf,
                                   static_cast<long long>(ov), pblk, "d05_vjp_f32 Gt");
            cc_rm_gemm_f32(bh, false, true, pblk * o, v, v, 1.0f, g_buf, mq, 0.0f, tmp_ov,
                           "d05_vjp_f32 R");
            cc_rm_gemm_batched_f32(bh, false, false, o, v, v, 1.0f, tmp_ov,
                                   static_cast<long long>(ov), bar_yp_w, static_cast<long long>(vv),
                                   0.0f, g_buf, static_cast<long long>(ov), pblk,
                                   "d05_vjp_f32 t1 term2");
            launch_reduce_sum_p_to_f64<float>(g_buf, d_lam_bt1.data(), pblk, ov, -1.0, ctx.stream);
          }
          launch_accum_f32_to_f64(d_lam_btau_p.data() + p0 * vv, btau_tile, pblk * vv, ctx.stream);
          work_acc += qblk * pblk * (2 * v * v * v + 6 * o * v * v + o * o * v);
        }
      }
    }

    // 4. Unpack FP64 bar_tau_p -> bar_xv (float) -> df_rccsd_hoist_prepare_vjp_fp32 -> FP64
    // bt1/bt2.
    launch_unpack_upper_pair<double, float>(d_lam_btau_p.data(), bar_xv, n_pair, o, v, ctx.stream);
    {
      tiled_aot::fp32::df_rccsd_hoist_prepare_vjp_fp32_Inputs pin{};
      pin.bar_df_tau = bar_xv;
      pin.t1 = d_lam_f32_t1.data();
      const auto pout = tiled_aot::fp32::run_df_rccsd_hoist_prepare_vjp_fp32_cuda(
          o, v, 1, pin, d_lam_f32_arena.data(), d_lam_f32_arena.size(), bh, ctx.stream,
          ctx.d_nonfinite.data());
      launch_accum_f32_to_f64(d_lam_bt1.data(), pout.bar_t1, ov, ctx.stream);
      launch_accum_f32_to_f64(d_lam_bt2.data(), pout.bar_t2, oovv, ctx.stream);
      work_acc += tiled_aot::fp32::df_rccsd_hoist_prepare_vjp_fp32_contraction_work(o, v, 1);
    }

    download_into(bar_t1_out, d_lam_bt1.data(), ctx.stream);
    download_into(bar_t2_out, d_lam_bt2.data(), ctx.stream);
    ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp_fp32(hoisted)");
    sync_guard.dismiss();
    const bool all_finite = std::all_of(bar_t1_out.begin(), bar_t1_out.end(),
                                        [](double x) { return std::isfinite(x); }) &&
                            std::all_of(bar_t2_out.begin(), bar_t2_out.end(),
                                        [](double x) { return std::isfinite(x); });
    return all_finite;
  }

  Impl(int device_id, const RccsdDfIntegralsView& g, std::size_t budget_bytes)
      : ctx(device_id),
        o(g.n_occ),
        v(g.n_vir),
        n_aux(g.n_aux),
        device_memory_budget_bytes(budget_bytes) {
    generativeqc::tensor::release_thread_ozaki_workspace();
    enforce_device_budget_elems(initial_resident_elems(g), device_memory_budget_bytes,
                                "RHF CCSD resident integrals");
    // Drain stream before unwinding destroys any already-uploaded device buffers
    // or caller host spans if a later allocation or async H2D fails.
    StreamSyncOnUnwind ctor_guard(ctx.stream);
    d_foo = upload_span(g.foo, ctx.stream);
    d_fov = upload_span(g.fov, ctx.stream);
    d_fvv = upload_span(g.fvv, ctx.stream);
    d_oooo = upload_span(g.oooo, ctx.stream);
    d_oovv = upload_span(g.oovv, ctx.stream);
    d_ovoo = upload_span(g.ovoo, ctx.stream);
    d_ovov = upload_span(g.ovov, ctx.stream);
    d_ovvo = upload_span(g.ovvo, ctx.stream);
    d_b_oo = upload_span(g.b_oo, ctx.stream);
    d_b_ov = upload_span(g.b_ov, ctx.stream);
    d_b_vv = upload_span(g.b_vv, ctx.stream);
    d_bar_e = CcDeviceBuffer<double>(1);
    // Synchronize before returning so non-owning caller spans in `g` can be
    // mutated or destroyed immediately after construction.
    check_cuda(cudaStreamSynchronize(ctx.stream), "RhfCcsdCudaEngine::Impl H2D sync");
    ctor_guard.dismiss();
    const std::size_t init_elems = g.foo.size() + g.fov.size() + g.fvv.size() + g.oooo.size() +
                                   g.oovv.size() + g.ovoo.size() + g.ovov.size() + g.ovvo.size() +
                                   g.b_oo.size() + g.b_ov.size() + g.b_vv.size();
    fwd_tel.h2d_bytes += init_elems * sizeof(double);
  }

  ~Impl() noexcept {
    // Drain the stream before member CcDeviceBuffers call cudaFree in reverse
    // declaration order (ctx is destroyed last).
    if (ctx.stream != nullptr) {
      (void)cudaStreamSynchronize(ctx.stream);
    }
  }
};

RhfCcsdCudaEngine::RhfCcsdCudaEngine(int device_id, const RccsdDfIntegralsView& g,
                                     std::size_t device_memory_budget_bytes)
    : impl_(std::make_unique<Impl>(device_id, g, device_memory_budget_bytes)) {}

RhfCcsdCudaEngine::~RhfCcsdCudaEngine() noexcept {
  if (impl_) {
    (void)cudaStreamSynchronize(impl_->ctx.stream);
  }
  generativeqc::tensor::release_thread_ozaki_workspace();
  impl_.reset();
}

std::size_t RhfCcsdCudaEngine::peak_forward_device_bytes() const noexcept {
  return impl_ != nullptr ? impl_->peak_forward_bytes : 0;
}

std::size_t RhfCcsdCudaEngine::peak_reverse_device_bytes() const noexcept {
  return impl_ != nullptr ? impl_->peak_reverse_bytes : 0;
}

DenseCcsdCudaTelemetry RhfCcsdCudaEngine::forward_telemetry() const noexcept {
  return impl_ != nullptr ? impl_->fwd_tel : DenseCcsdCudaTelemetry{};
}

DenseCcsdCudaTelemetry RhfCcsdCudaEngine::reverse_telemetry() const noexcept {
  return impl_ != nullptr ? impl_->rev_tel : DenseCcsdCudaTelemetry{};
}

void RhfCcsdCudaEngine::eval_residuals(std::span<const double> t1, std::span<const double> t2,
                                       double& e_conv_out, std::vector<double>& r1_out,
                                       std::vector<double>& r2_out, std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  auto& st = *impl_;
  // A failed exact refresh or the scalar-Q fallback cannot seed another delta.
  st.anchor_ready = false;
  st.anchor_delta_prep_ready = false;
  st.release_vjp_f64_cache();
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t ov = o * v, vv = v * v, oovv_sz = o * o * vv;

  const std::size_t virt_sz = core_aot::df_rccsd_virtual_primal_arena_elements(o, v);
  const std::size_t core_sz = core_aot::df_rccsd_core_primal_arena_elements(o, v);
  const std::size_t base_arena = std::max(virt_sz, core_sz);
  const std::size_t df_s_extra = (st.d_df_s.size() < ov) ? (ov - st.d_df_s.size()) : 0;
  const std::size_t df_d_extra = (st.d_df_d.size() < oovv_sz) ? (oovv_sz - st.d_df_d.size()) : 0;
  const std::size_t df_extra = checked_add_elems(df_s_extra, df_d_extra, "RHF CCSD residuals");
  st.check_budget(df_extra, t1.size(), t2.size(), 0, 0, base_arena, "RHF CCSD residuals");

  const auto plan = st.select_hoist_plan(/*fp32_aux=*/false);
  if (plan.q_aux >= 1) {
    const std::size_t w0 = work_acc;
    const auto th0 = Impl::Clock::now();
    st.run_hoisted_aot(t1, t2, /*fp32_aux=*/false, plan, e_conv_out, r1_out, r2_out, work_acc);
    const auto th1 = Impl::Clock::now();
    st.peak_forward_bytes = std::max(st.peak_forward_bytes, st.base_allocated_bytes());
    ++st.fwd_tel.batches;
    st.fwd_tel.flops += (work_acc - w0);
    st.fwd_tel.h2d_bytes += (t1.size() + t2.size()) * sizeof(double);
    st.fwd_tel.d2h_bytes += (1 + ov + oovv_sz) * sizeof(double);
    ++st.fwd_tel.sync_count;
    st.fwd_tel.kernel_sec += Impl::elapsed_sec(th0, th1);
    return;
  }

  const auto t_h2d0 = Impl::Clock::now();
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto t_k0 = Impl::Clock::now();
  st.d_df_s.ensure_capacity(ov);
  st.d_df_d.ensure_capacity(oovv_sz);
  if (ov > 0) {
    check_cuda(cudaMemsetAsync(st.d_df_s.data(), 0, ov * sizeof(double), st.ctx.stream),
               "cudaMemsetAsync d_df_s");
  }
  if (oovv_sz > 0) {
    check_cuda(cudaMemsetAsync(st.d_df_d.data(), 0, oovv_sz * sizeof(double), st.ctx.stream),
               "cudaMemsetAsync d_df_d");
  }
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(base_arena);
  st.peak_forward_bytes =
      std::max(st.peak_forward_bytes,
               st.base_allocated_bytes() + (st.d_df_s.size() + st.d_df_d.size()) * sizeof(double));

  for (std::size_t q = 0; q < n_aux; ++q) {
    core_aot::df_rccsd_virtual_primal_Inputs vin{};
    vin.bov = st.d_b_ov.data() + q * ov;
    vin.bvv = st.d_b_vv.data() + q * vv;
    vin.t1 = st.d_t1.data();
    vin.t2 = st.d_t2.data();
    const auto vout = core_aot::run_df_rccsd_virtual_primal_cuda(
        o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    launch_axpy(st.d_df_s.data(), vout.df_virtual_singles, ov, st.ctx.stream);
    launch_axpy(st.d_df_d.data(), vout.df_virtual_doubles, oovv_sz, st.ctx.stream);
  }
  const std::size_t virt_work = n_aux * core_aot::df_rccsd_virtual_primal_contraction_work(o, v);
  work_acc += virt_work;

  core_aot::df_rccsd_core_primal_Inputs cin{};
  cin.df_virtual_doubles = st.d_df_d.data();
  cin.df_virtual_singles = st.d_df_s.data();
  cin.foo = st.d_foo.data();
  cin.fov = st.d_fov.data();
  cin.fvv = st.d_fvv.data();
  cin.oooo = st.d_oooo.data();
  cin.oovv = st.d_oovv.data();
  cin.ovoo = st.d_ovoo.data();
  cin.ovov = st.d_ovov.data();
  cin.ovvo = st.d_ovvo.data();
  cin.t1 = st.d_t1.data();
  cin.t2 = st.d_t2.data();
  const auto cout = core_aot::run_df_rccsd_core_primal_cuda(
      o, v, cin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
      st.ctx.d_nonfinite.data());
  const std::size_t core_work = core_aot::df_rccsd_core_primal_contraction_work(o, v);
  work_acc += core_work;
  const auto t_d2h0 = Impl::Clock::now();

  r1_out.resize(ov);
  r2_out.resize(oovv_sz);
  launch_symmetrize_r2_oovv(const_cast<double*>(cout.doubles_residual), o, v, st.ctx.stream);
  std::vector<double> e_host(1, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(e_host, cout.correlation_energy, st.ctx.stream);
  download_into(r1_out, cout.singles_residual, st.ctx.stream);
  download_into(r2_out, cout.doubles_residual, st.ctx.stream);
  const auto t_sync0 = Impl::Clock::now();
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residuals");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();
  const auto t_sync1 = Impl::Clock::now();
  e_conv_out = e_host[0];

  ++st.fwd_tel.batches;
  st.fwd_tel.kernels += 3 * n_aux + 1;
  st.fwd_tel.flops += virt_work + core_work;
  st.fwd_tel.h2d_bytes += (t1.size() + t2.size()) * sizeof(double);
  st.fwd_tel.d2h_bytes += (1 + ov + oovv_sz) * sizeof(double);
  ++st.fwd_tel.sync_count;
  st.fwd_tel.h2d_sec += Impl::elapsed_sec(t_h2d0, t_k0);
  st.fwd_tel.kernel_sec += Impl::elapsed_sec(t_k0, t_d2h0);
  st.fwd_tel.d2h_sec += Impl::elapsed_sec(t_d2h0, t_sync0);
  st.fwd_tel.sync_sec += Impl::elapsed_sec(t_sync0, t_sync1);
}

bool RhfCcsdCudaEngine::eval_residuals_fp32_virtual(std::span<const double> t1,
                                                    std::span<const double> t2, double& e_conv_out,
                                                    std::vector<double>& r1_out,
                                                    std::vector<double>& r2_out,
                                                    std::size_t& work_acc) {
  auto& st = *impl_;
  try {
    const auto plan = st.select_hoist_plan(/*fp32_aux=*/true);
    if (plan.q_aux == 0) {
      st.release_fp32_cache();
      return false;
    }
    st.run_hoisted_aot(t1, t2, /*fp32_aux=*/true, plan, e_conv_out, r1_out, r2_out, work_acc);
    return true;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    return false;
  }
}

bool RhfCcsdCudaEngine::eval_residuals_fp32_delta_anchored(
    std::span<const double> t1, std::span<const double> t2, double& e_conv_out,
    std::vector<double>& r1_out, std::vector<double>& r2_out, std::size_t& work_acc) {
  auto& st = *impl_;
  if (!st.anchor_ready) return false;
  try {
    const auto plan = st.select_hoist_plan(/*fp32_aux=*/false, /*delta_anchored=*/true);
    if (plan.q_aux == 0) return false;
    st.run_hoisted_aot(t1, t2, /*fp32_aux=*/false, plan, e_conv_out, r1_out, r2_out, work_acc,
                       /*delta_anchored=*/true);
    return true;
  } catch (const DeviceNonfinite&) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    throw;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    return false;
  }
}

void RhfCcsdCudaEngine::release_fp32_cache() noexcept { impl_->release_fp32_cache(); }

void RhfCcsdCudaEngine::eval_residual_vjp(
    std::span<const double> t1, std::span<const double> t2, double bar_energy,
    std::span<const double> bar_r1, std::span<const double> bar_r2, std::span<double> bar_t1_out,
    std::span<double> bar_t2_out, MolecularF12RiCotangents* cot_out,
    const std::vector<std::size_t>& active_occ, std::size_t n_occ_full, std::size_t n_mo_full,
    std::size_t n_ri, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc,
    bool allow_hoisted) {
  (void)plan;
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
  auto& st = *impl_;
  st.release_hoist_scratch();
  if (cot_out != nullptr) {
    st.release_resident_vvvv_cache();
    st.release_lambda_fp32_cache();
  } else {
    st.release_resident_vvvv_f64_cache();
  }
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv_sz = oo * vv;

  const std::size_t work_start = work_acc;
  std::size_t rev_kernels = 0;
  const bool want_amp_grad = !bar_t1_out.empty() || !bar_t2_out.empty();
  if (want_amp_grad && (bar_t1_out.size() != ov || bar_t2_out.size() != oovv_sz)) {
    throw std::invalid_argument(
        "RhfCcsdCudaEngine::eval_residual_vjp amplitude output size mismatch");
  }
  const bool has_bar_r =
      std::any_of(bar_r1.begin(), bar_r1.end(), [](double x) { return x != 0.0; }) ||
      std::any_of(bar_r2.begin(), bar_r2.end(), [](double x) { return x != 0.0; });

  const char* vjp_phase = "RHF CCSD residual VJP";
  std::size_t extra_vjp = want_amp_grad ? checked_add_elems(ov, oovv_sz, vjp_phase) : 0;
  if (cot_out != nullptr) {
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, oo, vjp_phase), vjp_phase);
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, ov, vjp_phase), vjp_phase);
    extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, vv, vjp_phase), vjp_phase);
    if (n_aux > 0) {
      extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(ov, ov, vjp_phase), vjp_phase);
      extra_vjp = checked_add_elems(extra_vjp, checked_mul_elems(n_aux, ov, vjp_phase), vjp_phase);
    }
  }
  std::size_t core_arena_floor =
      want_amp_grad ? core_aot::df_rccsd_core_rhs_arena_elements(o, v) : 0;
  if (cot_out != nullptr) {
    core_arena_floor = std::max({
        core_arena_floor,
        core_aot::df_rccsd_core_parameter_foo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_fov_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_fvv_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovov_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovvo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_oovv_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_ovoo_arena_elements(o, v),
        core_aot::df_rccsd_core_parameter_oooo_arena_elements(o, v),
    });
  }
  // Prefer hoisted zero-transpose symmetric D05_vv_ladder VJP (5.7x fewer FLOPs & 0 4D/5D
  // transposes vs legacy pair_q_amp_vjp) whenever t2 is pair-symmetric and budget/VRAM permit.
  Impl::HoistVjpPlan hoist_vjp_plan{};
  if (allow_hoisted && has_bar_r && o > 0 && v > 0 && n_aux > 0 &&
      rhf_aux::symmetric_doubles(t2, o, v)) {
    hoist_vjp_plan = st.select_hoist_vjp_plan(/*fp32=*/false, want_amp_grad, cot_out != nullptr,
                                              extra_vjp, core_arena_floor);
  }
  const bool use_hoisted_vjp = (hoist_vjp_plan.q_aux >= 1);
  if (!use_hoisted_vjp) {
    st.release_vjp_f64_cache();
  }

  std::size_t need_arena =
      std::max(core_arena_floor, use_hoisted_vjp ? hoist_vjp_plan.fp64_arena : std::size_t{0});
  if (want_amp_grad && !use_hoisted_vjp && has_bar_r) {
    need_arena = std::max(need_arena, core_aot::df_rccsd_core_transpose_arena_elements(o, v));
    need_arena =
        std::max(need_arena, core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(o, v));
  }
  if (cot_out != nullptr && !use_hoisted_vjp) {
    need_arena = std::max(need_arena, core_aot::df_rccsd_virtual_factor_vjp_arena_elements(o, v));
  }
  if (st.device_memory_budget_bytes > 0) {
    st.d_df_s = {};
    st.d_df_d = {};
    if (st.d_arena.size() > need_arena) st.d_arena = {};
  }
  if (!use_hoisted_vjp || need_arena > hoist_vjp_plan.fp64_arena) {
    st.check_budget(extra_vjp, t1.size(), t2.size(), bar_r1.size(), bar_r2.size(), need_arena,
                    vjp_phase);
  }

  // Dynamically bound tiled VJP arena to min(avail_vram / 3, 6 GiB) and device_memory_budget_bytes.
  // Any arena widened past 2 GiB is released via RAII upon leaving eval_residual_vjp.
  constexpr std::size_t kBaseTiledArenaBytes = 2048ULL << 20;
  constexpr std::size_t kMaxWideTiledArenaBytes = 6144ULL << 20;
  std::size_t max_tiled_arena_bytes = kBaseTiledArenaBytes;
  {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      const std::size_t extra_bytes = checked_double_bytes(extra_vjp, vjp_phase);
      const std::size_t cur_arena_bytes = st.d_arena.size() * sizeof(double);
      const std::size_t avail_bytes = (free_bytes + cur_arena_bytes > extra_bytes)
                                          ? (free_bytes + cur_arena_bytes - extra_bytes)
                                          : 0;
      max_tiled_arena_bytes = std::min<std::size_t>(avail_bytes / 3, kMaxWideTiledArenaBytes);
    }
    if (st.device_memory_budget_bytes > 0) {
      max_tiled_arena_bytes = std::min(max_tiled_arena_bytes, st.device_memory_budget_bytes);
    }
  }
  const std::size_t max_tiled_arena_elems = max_tiled_arena_bytes / sizeof(double);

  auto arena_fits_budget = [&](std::size_t cand_arena) -> bool {
    if (st.device_memory_budget_bytes == 0) return true;
    const std::size_t res_elems = st.projected_resident_elems(t1.size(), t2.size(), bar_r1.size(),
                                                              bar_r2.size(), cand_arena, vjp_phase);
    const std::size_t tot_bytes =
        checked_double_bytes(checked_add_elems(res_elems, extra_vjp, vjp_phase), vjp_phase);
    return tot_bytes <= st.device_memory_budget_bytes;
  };

  RhfVjpProfile trace;
  std::size_t q_tile_amp = 1;
  if (!use_hoisted_vjp && want_amp_grad && has_bar_r && n_aux > 1) {
    const std::size_t max_q = std::min<std::size_t>(n_aux, 32);
    for (std::size_t cand = max_q; cand >= 2; cand /= 2) {
      const std::size_t t_arena =
          tiled_aot::df_rccsd_virtual_tiled_amp_vjp_arena_elements(o, v, cand);
      if (t_arena > max_tiled_arena_elems) continue;
      const std::size_t cand_arena = std::max(need_arena, t_arena);
      if (!arena_fits_budget(cand_arena)) continue;
      q_tile_amp = cand;
      need_arena = cand_arena;
      break;
    }
  }

  const auto original_q = q_tile_amp;
  // Amplitude VJP depends only on (bar_r1, bar_r2, t1, t2); short_q / pair_q remain mathematically
  // exact even when cot_out != nullptr or bar_energy != 0 (symmetric_doubles checks bar_r2
  // bit-exact).
  bool short_q = false;
  if (!use_hoisted_vjp && want_amp_grad && has_bar_r && q_tile_amp > 1) {
    const auto width =
        rhf_aux::shorter_tile(o, v, n_aux, q_tile_amp, std::min(need_arena, max_tiled_arena_elems),
                              tiled_aot::df_rccsd_virtual_short_q_amp_vjp_arena_elements,
                              tiled_aot::df_rccsd_virtual_tiled_amp_vjp_contraction_work,
                              tiled_aot::df_rccsd_virtual_short_q_amp_vjp_contraction_work);
    if (width > 1) {
      q_tile_amp = width;
      short_q = true;
    }
  }

  const bool pair_q =
      !use_hoisted_vjp && short_q &&
      rhf_aux::use_pair_q(bar_r2, o, v, n_aux, q_tile_amp,
                          std::min(need_arena, max_tiled_arena_elems),
                          tiled_aot::df_rccsd_virtual_pair_q_amp_vjp_arena_elements,
                          tiled_aot::df_rccsd_virtual_short_q_amp_vjp_contraction_work,
                          tiled_aot::df_rccsd_virtual_pair_q_amp_vjp_contraction_work);

  std::size_t q_tile_fac = 1;
  if (!use_hoisted_vjp && cot_out != nullptr && has_bar_r && n_aux > 1) {
    const std::size_t max_q = std::min<std::size_t>(n_aux, 32);
    for (std::size_t cand = max_q; cand >= 2; cand /= 2) {
      const std::size_t f_arena =
          tiled_aot::df_rccsd_virtual_tiled_fac_vjp_arena_elements(o, v, cand);
      if (f_arena > max_tiled_arena_elems) continue;
      const std::size_t cand_arena = std::max(need_arena, f_arena);
      if (!arena_fits_budget(cand_arena)) continue;
      q_tile_fac = cand;
      need_arena = cand_arena;
      break;
    }
  }
  const auto t_rh2d0 = Impl::Clock::now();
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  upload_into(st.d_bar_r1, bar_r1, st.ctx.stream);
  upload_into(st.d_bar_r2, bar_r2, st.ctx.stream);
  check_cuda(cudaMemcpyAsync(st.d_bar_e.data(), &bar_energy, sizeof(double), cudaMemcpyHostToDevice,
                             st.ctx.stream),
             "cudaMemcpyAsync bar_energy");
  const auto t_rk0 = Impl::Clock::now();
  st.rev_tel.h2d_bytes +=
      (t1.size() + t2.size() + bar_r1.size() + bar_r2.size() + 1) * sizeof(double);
  st.rev_tel.h2d_sec += Impl::elapsed_sec(t_rh2d0, t_rk0);

  struct WideArenaGuard {
    CcDeviceBuffer<double>& arena;
    cudaStream_t stream;
    std::size_t cap_elems;
    ~WideArenaGuard() {
      if (arena.size() > cap_elems) {
        static_cast<void>(cudaStreamSynchronize(stream));
        arena = {};
      }
    }
  } wide_arena_guard{st.d_arena, st.ctx.stream, kBaseTiledArenaBytes / sizeof(double)};

  st.d_arena.ensure_capacity(need_arena);

  CcDeviceBuffer<double> d_bar_b_oo, d_bar_b_ov, d_bar_b_vv;
  if (cot_out != nullptr) {
    d_bar_b_oo = make_zero_buf(n_aux * oo, st.ctx.stream);
    d_bar_b_ov = make_zero_buf(n_aux * ov, st.ctx.stream);
    d_bar_b_vv = make_zero_buf(n_aux * vv, st.ctx.stream);
  }
  StreamSyncOnUnwind param_dev_guard(st.ctx.stream);
  st.peak_reverse_bytes = std::max(
      st.peak_reverse_bytes,
      st.base_allocated_bytes() + ((want_amp_grad ? (ov + oovv_sz) : 0) + d_bar_b_oo.size() +
                                   d_bar_b_ov.size() + d_bar_b_vv.size()) *
                                      sizeof(double));

  if (use_hoisted_vjp) {
    CcDeviceBuffer<double> d_bt1, d_bt2;
    StreamSyncOnUnwind amp_dev_guard(st.ctx.stream);
    if (want_amp_grad) {
      d_bt1 = make_zero_buf(ov, st.ctx.stream);
      d_bt2 = make_zero_buf(oovv_sz, st.ctx.stream);
      if (bar_energy != 0.0) {
        core_aot::df_rccsd_core_rhs_Inputs rin{};
        rin.bar_correlation_energy = st.d_bar_e.data();
        rin.fov = st.d_fov.data();
        rin.ovov = st.d_ovov.data();
        rin.t1 = st.d_t1.data();
        const auto rout = core_aot::run_df_rccsd_core_rhs_cuda(
            o, v, rin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_rhs_contraction_work(o, v);
        launch_axpy(d_bt1.data(), rout.bar_t1, ov, st.ctx.stream);
        launch_axpy(d_bt2.data(), rout.bar_t2, oovv_sz, st.ctx.stream);
        rev_kernels += 3;
      }
    }
    st.ensure_vjp_t_cache_f64(t1, t2, hoist_vjp_plan, work_acc);
    st.run_hoisted_vjp_f64(want_amp_grad, want_amp_grad ? d_bt1.data() : nullptr,
                           want_amp_grad ? d_bt2.data() : nullptr, cot_out != nullptr,
                           cot_out != nullptr ? d_bar_b_ov.data() : nullptr,
                           cot_out != nullptr ? d_bar_b_vv.data() : nullptr, hoist_vjp_plan,
                           work_acc);
    const auto t_rd2h0 = Impl::Clock::now();
    if (want_amp_grad) {
      download_into(bar_t1_out, d_bt1.data(), st.ctx.stream);
      download_into(bar_t2_out, d_bt2.data(), st.ctx.stream);
    }
    const auto t_rd2h1 = Impl::Clock::now();
    st.rev_tel.kernel_sec += Impl::elapsed_sec(t_rk0, t_rd2h0);
    if (want_amp_grad) {
      st.rev_tel.d2h_bytes += (bar_t1_out.size() + bar_t2_out.size()) * sizeof(double);
    }
    st.rev_tel.d2h_sec += Impl::elapsed_sec(t_rd2h0, t_rd2h1);
    if (cot_out == nullptr) {
      const auto t_rs0 = Impl::Clock::now();
      st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(hoisted_amp)");
      amp_dev_guard.dismiss();
      param_dev_guard.dismiss();
      entry_sync_guard.dismiss();
      const auto t_rs1 = Impl::Clock::now();
      ++st.rev_tel.batches;
      st.rev_tel.kernels += rev_kernels + 1;
      st.rev_tel.flops += (work_acc - work_start);
      ++st.rev_tel.sync_count;
      st.rev_tel.sync_sec += Impl::elapsed_sec(t_rs0, t_rs1);
      return;
    }
    // Synchronize before destroying local d_bt1/d_bt2 when continuing to parameter pullback.
    if (want_amp_grad) {
      check_cuda(cudaStreamSynchronize(st.ctx.stream),
                 "RhfCcsdCudaEngine::eval_residual_vjp(hoisted_amp_to_param)");
    }
    amp_dev_guard.dismiss();
  } else {
    if (want_amp_grad) {
      auto d_bt1 = make_zero_buf(ov, st.ctx.stream);
      auto d_bt2 = make_zero_buf(oovv_sz, st.ctx.stream);
      StreamSyncOnUnwind amp_dev_guard(st.ctx.stream);

      if (bar_energy != 0.0) {
        core_aot::df_rccsd_core_rhs_Inputs rin{};
        rin.bar_correlation_energy = st.d_bar_e.data();
        rin.fov = st.d_fov.data();
        rin.ovov = st.d_ovov.data();
        rin.t1 = st.d_t1.data();
        const auto rout = core_aot::run_df_rccsd_core_rhs_cuda(
            o, v, rin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_rhs_contraction_work(o, v);
        launch_axpy(d_bt1.data(), rout.bar_t1, ov, st.ctx.stream);
        launch_axpy(d_bt2.data(), rout.bar_t2, oovv_sz, st.ctx.stream);
        rev_kernels += 3;
      }

      if (has_bar_r) {
        core_aot::df_rccsd_core_transpose_Inputs tin{};
        tin.bar_doubles_residual = st.d_bar_r2.data();
        tin.bar_singles_residual = st.d_bar_r1.data();
        tin.foo = st.d_foo.data();
        tin.fov = st.d_fov.data();
        tin.fvv = st.d_fvv.data();
        tin.oooo = st.d_oooo.data();
        tin.oovv = st.d_oovv.data();
        tin.ovoo = st.d_ovoo.data();
        tin.ovov = st.d_ovov.data();
        tin.ovvo = st.d_ovvo.data();
        tin.t1 = st.d_t1.data();
        tin.t2 = st.d_t2.data();
        const auto tout = core_aot::run_df_rccsd_core_transpose_cuda(
            o, v, tin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_transpose_contraction_work(o, v);
        launch_axpy(d_bt1.data(), tout.bar_t1, ov, st.ctx.stream);
        launch_axpy(d_bt2.data(), tout.bar_t2, oovv_sz, st.ctx.stream);

        if (q_tile_amp > 1) {
          for (std::size_t q0 = 0; q0 < n_aux; q0 += q_tile_amp) {
            const std::size_t blk = std::min(q_tile_amp, n_aux - q0);
            auto accumulate = [&](auto din, auto run) {
              din.bar_df_virtual_doubles = st.d_bar_r2.data();
              din.bar_df_virtual_singles = st.d_bar_r1.data();
              din.bov = st.d_b_ov.data() + q0 * ov;
              din.bvv = st.d_b_vv.data() + q0 * vv;
              din.t1 = st.d_t1.data();
              din.t2 = st.d_t2.data();
              const auto dout =
                  run(o, v, blk, din, st.d_arena.data(), st.d_arena.size(),
                      st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
              launch_axpy(d_bt1.data(), dout.bar_t1, ov, st.ctx.stream);
              launch_axpy(d_bt2.data(), dout.bar_t2, oovv_sz, st.ctx.stream);
            };
            if (pair_q) {
              accumulate(tiled_aot::df_rccsd_virtual_pair_q_amp_vjp_Inputs{},
                         tiled_aot::run_df_rccsd_virtual_pair_q_amp_vjp_cuda);
            } else if (short_q) {
              accumulate(tiled_aot::df_rccsd_virtual_short_q_amp_vjp_Inputs{},
                         tiled_aot::run_df_rccsd_virtual_short_q_amp_vjp_cuda);
            } else {
              accumulate(tiled_aot::df_rccsd_virtual_tiled_amp_vjp_Inputs{},
                         tiled_aot::run_df_rccsd_virtual_tiled_amp_vjp_cuda);
            }
            trace.completed(blk);
            rev_kernels += 3;
          }
        } else {
          for (std::size_t q = 0; q < n_aux; ++q) {
            core_aot::df_rccsd_virtual_amplitude_vjp_Inputs din{};
            din.bar_df_virtual_doubles = st.d_bar_r2.data();
            din.bar_df_virtual_singles = st.d_bar_r1.data();
            din.bov = st.d_b_ov.data() + q * ov;
            din.bvv = st.d_b_vv.data() + q * vv;
            din.t1 = st.d_t1.data();
            din.t2 = st.d_t2.data();
            const auto dout = core_aot::run_df_rccsd_virtual_amplitude_vjp_cuda(
                o, v, din, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                st.ctx.stream, st.ctx.d_nonfinite.data());
            launch_axpy(d_bt1.data(), dout.bar_t1, ov, st.ctx.stream);
            launch_axpy(d_bt2.data(), dout.bar_t2, oovv_sz, st.ctx.stream);
            trace.completed(1);
            rev_kernels += 3;
          }
        }
        work_acc += n_aux * core_aot::df_rccsd_virtual_amplitude_vjp_contraction_work(o, v);
        rev_kernels += 3;
      }

      const auto t_rd2h0 = Impl::Clock::now();
      download_into(bar_t1_out, d_bt1.data(), st.ctx.stream);
      download_into(bar_t2_out, d_bt2.data(), st.ctx.stream);
      const auto t_rd2h1 = Impl::Clock::now();
      st.rev_tel.kernel_sec += Impl::elapsed_sec(t_rk0, t_rd2h0);
      st.rev_tel.d2h_bytes += (bar_t1_out.size() + bar_t2_out.size()) * sizeof(double);
      st.rev_tel.d2h_sec += Impl::elapsed_sec(t_rd2h0, t_rd2h1);
      if (cot_out == nullptr) {
        const auto t_rs0 = Impl::Clock::now();
        st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(amp)");
        amp_dev_guard.dismiss();
        param_dev_guard.dismiss();
        entry_sync_guard.dismiss();
        const auto t_rs1 = Impl::Clock::now();
        ++st.rev_tel.batches;
        st.rev_tel.kernels += rev_kernels;
        st.rev_tel.flops += (work_acc - work_start);
        ++st.rev_tel.sync_count;
        st.rev_tel.sync_sec += Impl::elapsed_sec(t_rs0, t_rs1);
        if (bar_energy == 0.0) {
          trace.publish(has_bar_r, short_q, o, v, n_aux, original_q, q_tile_amp, pair_q);
        }
        return;
      }
      // Drain stream before local d_bt1/d_bt2 go out of scope ahead of parameter pullback.
      check_cuda(cudaStreamSynchronize(st.ctx.stream),
                 "RhfCcsdCudaEngine::eval_residual_vjp(amp_to_param)");
      amp_dev_guard.dismiss();
    } else if (cot_out == nullptr) {
      st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(amp)");
      param_dev_guard.dismiss();
      entry_sync_guard.dismiss();
      return;
    }
  }

  const auto t_pk0 = Impl::Clock::now();
  // One-shot parameter cotangent pullback on GPU (Fock + all retained 2e + DF virtual factor VJP).
  std::vector<double> h_foo(oo, 0.0), h_fov(ov, 0.0), h_fvv(vv, 0.0);
  std::vector<double> h_ovov(ov * ov, 0.0), h_ovvo(ov * ov, 0.0);
  std::vector<double> h_oovv(oo * vv, 0.0), h_ovoo(ov * oo, 0.0), h_oooo(oo * oo, 0.0);
  std::vector<double> bar_b_oo, bar_b_ov, bar_b_vv;
  // Synchronize st.ctx.stream before unwinding destroys host D2H buffers.
  StreamSyncOnUnwind param_sync_guard(st.ctx.stream);

  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_foo_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_foo_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_foo_contraction_work(o, v);
    download_into(h_foo, out.bar_foo, st.ctx.stream);
  }
  {
    core_aot::df_rccsd_core_parameter_fov_Inputs in{};
    in.bar_correlation_energy = st.d_bar_e.data();
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_fov_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_fov_contraction_work(o, v);
    download_into(h_fov, out.bar_fov, st.ctx.stream);
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_fvv_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_fvv_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_fvv_contraction_work(o, v);
    download_into(h_fvv, out.bar_fvv, st.ctx.stream);
  }
  {
    core_aot::df_rccsd_core_parameter_ovov_Inputs in{};
    in.bar_correlation_energy = st.d_bar_e.data();
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_ovov_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_ovov_contraction_work(o, v);
    download_into(h_ovov, out.bar_ovov, st.ctx.stream);
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_ovvo_Inputs in{};
    in.bar_doubles_residual = st.d_bar_r2.data();
    in.bar_singles_residual = st.d_bar_r1.data();
    in.t1 = st.d_t1.data();
    in.t2 = st.d_t2.data();
    const auto out = core_aot::run_df_rccsd_core_parameter_ovvo_cuda(
        o, v, in, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(), st.ctx.stream,
        st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_rccsd_core_parameter_ovvo_contraction_work(o, v);
    download_into(h_ovvo, out.bar_ovvo, st.ctx.stream);

    if (n_aux > 0) {
      const double one = 1.0;
      {
        core_aot::df_rccsd_core_parameter_oovv_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.bar_singles_residual = st.d_bar_r1.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_oovv_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_oovv_contraction_work(o, v);
        // Row-major: bar_b_oo[n_aux, oo] += b_vv[n_aux, vv] * bar_oovv[oo, vv]^T
        // Col-major: C[oo, n_aux] += bar_oovv_cm^T[oo, vv] * b_vv_cm[vv, n_aux]
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(vv), one, oout.bar_oovv,
                    static_cast<int>(vv), st.d_b_vv.data(), static_cast<int>(vv), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oovv");
        // Row-major: bar_b_vv[n_aux, vv] += b_oo[n_aux, oo] * bar_oovv[oo, vv]
        // Col-major: C[vv, n_aux] += bar_oovv_cm[vv, oo] * b_oo_cm[oo, n_aux]
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vv),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oovv,
                    static_cast<int>(vv), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_vv.data(), static_cast<int>(vv), "cc_col_gemm bar_b_vv from oovv");
      }
      {
        core_aot::df_rccsd_core_parameter_ovoo_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.bar_singles_residual = st.d_bar_r1.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_ovoo_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_ovoo_contraction_work(o, v);
        // Row-major: bar_b_ov[n_aux, ov] += b_oo[n_aux, oo] * bar_ovoo[ov, oo]^T
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(ov),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_ovoo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_ov.data(), static_cast<int>(ov), "cc_col_gemm bar_b_ov from ovoo");
        // Row-major: bar_b_oo[n_aux, oo] += b_ov[n_aux, ov] * bar_ovoo[ov, oo]
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(ov), one, oout.bar_ovoo,
                    static_cast<int>(oo), st.d_b_ov.data(), static_cast<int>(ov), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from ovoo");
      }
      {
        core_aot::df_rccsd_core_parameter_oooo_Inputs oin{};
        oin.bar_doubles_residual = st.d_bar_r2.data();
        oin.t1 = st.d_t1.data();
        oin.t2 = st.d_t2.data();
        const auto oout = core_aot::run_df_rccsd_core_parameter_oooo_cuda(
            o, v, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_rccsd_core_parameter_oooo_contraction_work(o, v);
        // Row-major: bar_b_oo += b_oo * (bar_oooo + bar_oooo^T)
        cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oooo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oooo N");
        cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(oo),
                    static_cast<int>(n_aux), static_cast<int>(oo), one, oout.bar_oooo,
                    static_cast<int>(oo), st.d_b_oo.data(), static_cast<int>(oo), one,
                    d_bar_b_oo.data(), static_cast<int>(oo), "cc_col_gemm bar_b_oo from oooo T");
      }
      if (!use_hoisted_vjp) {
        if (q_tile_fac > 1) {
          for (std::size_t q0 = 0; q0 < n_aux; q0 += q_tile_fac) {
            const std::size_t blk = std::min(q_tile_fac, n_aux - q0);
            tiled_aot::df_rccsd_virtual_tiled_fac_vjp_Inputs din{};
            din.bar_df_virtual_doubles = st.d_bar_r2.data();
            din.bar_df_virtual_singles = st.d_bar_r1.data();
            din.bov = st.d_b_ov.data() + q0 * ov;
            din.bvv = st.d_b_vv.data() + q0 * vv;
            din.t1 = st.d_t1.data();
            din.t2 = st.d_t2.data();
            const auto dout = tiled_aot::run_df_rccsd_virtual_tiled_fac_vjp_cuda(
                o, v, blk, din, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                st.ctx.stream, st.ctx.d_nonfinite.data());
            launch_axpy(d_bar_b_ov.data() + q0 * ov, dout.bar_bov, blk * ov, st.ctx.stream);
            launch_axpy(d_bar_b_vv.data() + q0 * vv, dout.bar_bvv, blk * vv, st.ctx.stream);
          }
        } else {
          for (std::size_t q = 0; q < n_aux; ++q) {
            core_aot::df_rccsd_virtual_factor_vjp_Inputs din{};
            din.bar_df_virtual_doubles = st.d_bar_r2.data();
            din.bar_df_virtual_singles = st.d_bar_r1.data();
            din.bov = st.d_b_ov.data() + q * ov;
            din.bvv = st.d_b_vv.data() + q * vv;
            din.t1 = st.d_t1.data();
            din.t2 = st.d_t2.data();
            const auto dout = core_aot::run_df_rccsd_virtual_factor_vjp_cuda(
                o, v, din, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                st.ctx.stream, st.ctx.d_nonfinite.data());
            launch_axpy(d_bar_b_ov.data() + q * ov, dout.bar_bov, ov, st.ctx.stream);
            launch_axpy(d_bar_b_vv.data() + q * vv, dout.bar_bvv, vv, st.ctx.stream);
          }
        }
        work_acc += n_aux * core_aot::df_rccsd_virtual_factor_vjp_contraction_work(o, v);
      }
    }
  }

  const auto t_pd2h0 = Impl::Clock::now();
  bar_b_oo.assign(n_aux * oo, 0.0);
  bar_b_ov.assign(n_aux * ov, 0.0);
  bar_b_vv.assign(n_aux * vv, 0.0);
  download_into(bar_b_oo, d_bar_b_oo.data(), st.ctx.stream);
  download_into(bar_b_ov, d_bar_b_ov.data(), st.ctx.stream);
  download_into(bar_b_vv, d_bar_b_vv.data(), st.ctx.stream);
  const auto t_ps0 = Impl::Clock::now();
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(param)");
  param_sync_guard.dismiss();
  param_dev_guard.dismiss();
  entry_sync_guard.dismiss();
  st.release_vjp_f64_cache();
  const auto t_ps1 = Impl::Clock::now();
  st.rev_tel.kernel_sec += Impl::elapsed_sec(t_pk0, t_pd2h0);
  st.rev_tel.d2h_sec += Impl::elapsed_sec(t_pd2h0, t_ps0);
  st.rev_tel.sync_sec += Impl::elapsed_sec(t_ps0, t_ps1);
  ++st.rev_tel.sync_count;
  const std::size_t param_d2h_elems =
      (has_bar_r ? (oo + vv + ov * ov) : 0) + ov + ov * ov + n_aux * (oo + ov + vv);
  st.rev_tel.d2h_bytes += param_d2h_elems * sizeof(double);
  rev_kernels += (has_bar_r ? (5 + (n_aux > 0 ? (8 + 3 * n_aux) : 0)) : 2);

  // Scatter Fock & ovov/ovvo cotangents into RI cotangent buffers.
  if (has_bar_r) {
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        cot_out->bar_fock[active_occ[i] * n_ri + active_occ[j]] += h_foo[i * o + j];
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b)
        cot_out->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + b)] += h_fvv[a * v + b];
  }
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t a = 0; a < v; ++a) {
      const double val = h_fov[i * v + a];
      cot_out->bar_fock[active_occ[i] * n_ri + (n_occ_full + a)] += 0.5 * val;
      cot_out->bar_fock[(n_occ_full + a) * n_ri + active_occ[i]] += 0.5 * val;
    }

  if (n_aux > 0) {
    if (has_bar_r) {
      for (std::size_t i = 0; i < o; ++i)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b)
            for (std::size_t j = 0; j < o; ++j)
              h_ovov[(i * v + a) * ov + (j * v + b)] += h_ovvo[((i * v + a) * v + b) * o + j];
    }
    std::vector<double> sym_ovov(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p)
      for (std::size_t q = 0; q < ov; ++q)
        sym_ovov[p * ov + q] = h_ovov[p * ov + q] + h_ovov[q * ov + p];
    std::vector<double> bar_ov_add(n_aux * ov, 0.0);
    StreamSyncOnUnwind ovov_sync_guard(st.ctx.stream);
    const auto t_oh2d0 = Impl::Clock::now();
    auto d_sym_ovov = upload_span(sym_ovov, st.ctx.stream);
    auto d_bar_ov_add = make_zero_buf(n_aux * ov, st.ctx.stream);
    StreamSyncOnUnwind ovov_dev_guard(st.ctx.stream);
    const auto t_ok0 = Impl::Clock::now();
    st.peak_reverse_bytes =
        std::max(st.peak_reverse_bytes,
                 st.base_allocated_bytes() +
                     ((want_amp_grad ? (ov + oovv_sz) : 0) + d_bar_b_oo.size() + d_bar_b_ov.size() +
                      d_bar_b_vv.size() + d_sym_ovov.size() + d_bar_ov_add.size()) *
                         sizeof(double));
    const double one = 1.0, zero = 0.0;
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(ov),
                static_cast<int>(n_aux), static_cast<int>(ov), one, d_sym_ovov.data(),
                static_cast<int>(ov), st.d_b_ov.data(), static_cast<int>(ov), zero,
                d_bar_ov_add.data(), static_cast<int>(ov), "cc_col_gemm bar_b_ov from sym_ovov");
    const auto t_od2h0 = Impl::Clock::now();
    download_into(bar_ov_add, d_bar_ov_add.data(), st.ctx.stream);
    const auto t_os0 = Impl::Clock::now();
    st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp(ovov)");
    ovov_dev_guard.dismiss();
    ovov_sync_guard.dismiss();
    const auto t_os1 = Impl::Clock::now();
    st.rev_tel.h2d_bytes += sym_ovov.size() * sizeof(double);
    st.rev_tel.d2h_bytes += bar_ov_add.size() * sizeof(double);
    st.rev_tel.h2d_sec += Impl::elapsed_sec(t_oh2d0, t_ok0);
    st.rev_tel.kernel_sec += Impl::elapsed_sec(t_ok0, t_od2h0);
    st.rev_tel.d2h_sec += Impl::elapsed_sec(t_od2h0, t_os0);
    st.rev_tel.sync_sec += Impl::elapsed_sec(t_os0, t_os1);
    ++st.rev_tel.sync_count;
    ++rev_kernels;
    st.rev_tel.flops += 2 * ov * ov * n_aux;
    for (std::size_t k = 0; k < bar_b_ov.size(); ++k) bar_b_ov[k] += bar_ov_add[k];
  }
  ++st.rev_tel.batches;
  st.rev_tel.kernels += rev_kernels;
  st.rev_tel.flops += (work_acc - work_start);

  for (std::size_t p = 0; p < n_aux; ++p) {
    double* dst = cot_out->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t i_f = active_occ[i];
      for (std::size_t j = 0; j < o; ++j)
        dst[i_f * n_mo_full + active_occ[j]] += bar_b_oo[(p * o + i) * o + j];
      for (std::size_t a = 0; a < v; ++a)
        dst[i_f * n_mo_full + (n_occ_full + a)] += bar_b_ov[(p * o + i) * v + a];
    }
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t b = 0; b < v; ++b)
        dst[(n_occ_full + a) * n_mo_full + (n_occ_full + b)] += bar_b_vv[(p * v + a) * v + b];
  }
}

void RhfCcsdCudaEngine::release_lambda_fp32_cache() noexcept { impl_->release_lambda_fp32_cache(); }

void RhfCcsdCudaEngine::set_resident_vvvv_enabled(bool enabled) noexcept {
  impl_->resident_vvvv_enabled = enabled;
  if (!enabled) impl_->release_resident_vvvv_cache();
}

bool RhfCcsdCudaEngine::has_resident_vvvv_f64() const noexcept { return impl_->vvvv_f64_ready; }

bool RhfCcsdCudaEngine::has_resident_vvvv_f32() const noexcept { return impl_->vvvv_f32_ready; }

std::size_t RhfCcsdCudaEngine::resident_vvvv_bytes() const noexcept {
  return impl_->resident_vvvv_bytes();
}

void RhfCcsdCudaEngine::release_resident_vvvv_cache() noexcept {
  impl_->release_resident_vvvv_cache();
}

void RhfCcsdCudaEngine::set_batched_triples_enabled(bool enabled) noexcept {
  impl_->batched_triples_enabled = enabled;
}

bool RhfCcsdCudaEngine::batched_triples_enabled() const noexcept {
  return impl_->batched_triples_enabled;
}

bool RhfCcsdCudaEngine::eval_residual_vjp_fp32(
    std::span<const double> t1, std::span<const double> t2, std::span<const double> bar_r1,
    std::span<const double> bar_r2, std::span<double> bar_t1_out, std::span<double> bar_t2_out,
    std::size_t& work_acc, bool reuse_t_cache, bool allow_hoisted) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  namespace tiled_aot = generativeqc::cc::df_rccsd_tiled_aot;
  auto& st = *impl_;
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv_sz = oo * vv;
  if (o == 0 || v == 0) {
    std::fill(bar_t1_out.begin(), bar_t1_out.end(), 0.0);
    std::fill(bar_t2_out.begin(), bar_t2_out.end(), 0.0);
    return true;
  }

  const bool has_bar_r =
      std::any_of(bar_r1.begin(), bar_r1.end(), [](double x) { return x != 0.0; }) ||
      std::any_of(bar_r2.begin(), bar_r2.end(), [](double x) { return x != 0.0; });
  if (!has_bar_r) {
    std::fill(bar_t1_out.begin(), bar_t1_out.end(), 0.0);
    std::fill(bar_t2_out.begin(), bar_t2_out.end(), 0.0);
    return true;
  }

  try {
    st.release_hoist_scratch();
    st.release_resident_vvvv_f64_cache();
    // Strict IEEE FP32 (CUBLAS_PEDANTIC_MATH); TF32 A/B on large closed-shell triples showed net
    // slowdown.
    check_cublas(tensor::borrowed_set_pedantic_math(st.ctx.blas_ctx.handle()),
                 "borrowed_set_pedantic_math (RHF Lambda FP32)");

    if (allow_hoisted && n_aux > 0 && rhf_aux::symmetric_doubles(t2, o, v)) {
      if (st.run_hoisted_vjp_fp32(t1, t2, bar_r1, bar_r2, bar_t1_out, bar_t2_out, work_acc,
                                  reuse_t_cache)) {
        return true;
      }
      st.release_lambda_fp32_cache();
      st.release_vjp_f64_cache();
    }

    const std::size_t core_f32_arena =
        core_aot::fp32::df_rccsd_core_transpose_fp32_arena_elements(o, v);
    const std::size_t virt_q1_f32_arena =
        core_aot::fp32::df_rccsd_virtual_amplitude_vjp_fp32_arena_elements(o, v);
    const bool pair_sym = (n_aux > 1) && rhf_aux::symmetric_doubles(bar_r2, o, v);

    const std::size_t fixed_f32_elems = st.d_foo.size() + st.d_fov.size() + st.d_fvv.size() +
                                        st.d_oooo.size() + st.d_oovv.size() + st.d_ovoo.size() +
                                        st.d_ovov.size() + st.d_ovvo.size() + st.d_b_ov.size() +
                                        st.d_b_vv.size() + ov + oovv_sz;
    const std::size_t work_f32_elems = ov + oovv_sz;
    const std::size_t fp64_base_elems =
        st.projected_resident_elems(ov, oovv_sz, ov, oovv_sz, st.d_arena.size(), "RHF Lambda FP32");
    const std::size_t fp64_total_bytes = checked_double_bytes(
        checked_add_elems(fp64_base_elems, ov + oovv_sz, "RHF Lambda FP32"), "RHF Lambda FP32");

    std::size_t free_bytes = 0, total_bytes = 0;
    const bool have_meminfo = (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    const std::size_t already_f32_bytes =
        (st.d_lam_f32_foo.size() + st.d_lam_f32_fov.size() + st.d_lam_f32_fvv.size() +
         st.d_lam_f32_oooo.size() + st.d_lam_f32_oovv.size() + st.d_lam_f32_ovoo.size() +
         st.d_lam_f32_ovov.size() + st.d_lam_f32_ovvo.size() + st.d_lam_f32_bov.size() +
         st.d_lam_f32_bvv.size() + st.d_lam_f32_t1.size() + st.d_lam_f32_t2.size() +
         st.d_lam_f32_br1.size() + st.d_lam_f32_br2.size() + st.d_lam_f32_arena.size()) *
        sizeof(float);
    const std::size_t already_bt_bytes =
        (st.d_lam_bt1.size() + st.d_lam_bt2.size()) * sizeof(double);

    constexpr std::size_t kMaxFp32ArenaBytes = 2048ULL << 20;
    auto fits_f32_arena = [&](std::size_t arena_elems) {
      const std::size_t arena_bytes = arena_elems * sizeof(float);
      if (arena_bytes > kMaxFp32ArenaBytes) return false;
      const std::size_t total_f32_bytes =
          (fixed_f32_elems + work_f32_elems + arena_elems) * sizeof(float);
      const std::size_t total_bytes_req = fp64_total_bytes + total_f32_bytes;
      if (st.device_memory_budget_bytes > 0 && total_bytes_req > st.device_memory_budget_bytes) {
        return false;
      }
      if (have_meminfo) {
        const std::size_t need_extra_f32 =
            total_f32_bytes > already_f32_bytes ? (total_f32_bytes - already_f32_bytes) : 0;
        const std::size_t need_extra_bt = (ov + oovv_sz) * sizeof(double) > already_bt_bytes
                                              ? ((ov + oovv_sz) * sizeof(double) - already_bt_bytes)
                                              : 0;
        if (need_extra_f32 + need_extra_bt > (free_bytes * 3) / 4) return false;
      }
      return true;
    };

    std::size_t q_tile_f32 = 0;
    bool use_pair_q_f32 = false;
    std::size_t need_f32_arena = core_f32_arena;
    if (n_aux > 1) {
      const std::size_t max_q = std::min<std::size_t>(n_aux, 32);
      for (std::size_t cand = max_q; cand >= 2; cand /= 2) {
        const std::size_t tail = n_aux % cand;
        if (pair_sym) {
          std::size_t pa =
              tiled_aot::fp32::df_rccsd_virtual_pair_q_amp_vjp_fp32_arena_elements(o, v, cand);
          if (tail > 0) {
            pa = std::max(pa, tiled_aot::fp32::df_rccsd_virtual_pair_q_amp_vjp_fp32_arena_elements(
                                  o, v, tail));
          }
          const std::size_t cand_arena = std::max(core_f32_arena, pa);
          if (fits_f32_arena(cand_arena)) {
            q_tile_f32 = cand;
            use_pair_q_f32 = true;
            need_f32_arena = cand_arena;
            break;
          }
        }
        std::size_t ta =
            tiled_aot::fp32::df_rccsd_virtual_tiled_amp_vjp_fp32_arena_elements(o, v, cand);
        if (tail > 0) {
          ta = std::max(
              ta, tiled_aot::fp32::df_rccsd_virtual_tiled_amp_vjp_fp32_arena_elements(o, v, tail));
        }
        const std::size_t cand_arena = std::max(core_f32_arena, ta);
        if (fits_f32_arena(cand_arena)) {
          q_tile_f32 = cand;
          use_pair_q_f32 = false;
          need_f32_arena = cand_arena;
          break;
        }
      }
    }
    if (q_tile_f32 == 0) {
      const std::size_t q1_arena = std::max(core_f32_arena, virt_q1_f32_arena);
      if (!fits_f32_arena(q1_arena)) {
        st.release_lambda_fp32_cache();
        return false;
      }
      q_tile_f32 = 1;
      need_f32_arena = q1_arena;
    }

    if (!st.lam_f32_integrals_ready) {
      auto cast_buf = [&](const CcDeviceBuffer<double>& src, CcDeviceBuffer<float>& dst) {
        dst.ensure_capacity(src.size());
        launch_cast_f64_to_f32(src.data(), dst.data(), src.size(), st.ctx.stream);
      };
      cast_buf(st.d_foo, st.d_lam_f32_foo);
      cast_buf(st.d_fov, st.d_lam_f32_fov);
      cast_buf(st.d_fvv, st.d_lam_f32_fvv);
      cast_buf(st.d_oooo, st.d_lam_f32_oooo);
      cast_buf(st.d_oovv, st.d_lam_f32_oovv);
      cast_buf(st.d_ovoo, st.d_lam_f32_ovoo);
      cast_buf(st.d_ovov, st.d_lam_f32_ovov);
      cast_buf(st.d_ovvo, st.d_lam_f32_ovvo);
      cast_buf(st.d_b_ov, st.d_lam_f32_bov);
      cast_buf(st.d_b_vv, st.d_lam_f32_bvv);
      st.lam_f32_integrals_ready = true;
    }

    if (!reuse_t_cache || !st.lam_f32_t_ready) {
      upload_into(st.d_t1, t1, st.ctx.stream);
      upload_into(st.d_t2, t2, st.ctx.stream);
      st.d_lam_f32_t1.ensure_capacity(ov);
      st.d_lam_f32_t2.ensure_capacity(oovv_sz);
      launch_cast_f64_to_f32(st.d_t1.data(), st.d_lam_f32_t1.data(), ov, st.ctx.stream);
      launch_cast_f64_to_f32(st.d_t2.data(), st.d_lam_f32_t2.data(), oovv_sz, st.ctx.stream);
      st.lam_f32_t_ready = true;
    }

    upload_into(st.d_bar_r1, bar_r1, st.ctx.stream);
    upload_into(st.d_bar_r2, bar_r2, st.ctx.stream);
    st.d_lam_f32_br1.ensure_capacity(ov);
    st.d_lam_f32_br2.ensure_capacity(oovv_sz);
    launch_cast_f64_to_f32(st.d_bar_r1.data(), st.d_lam_f32_br1.data(), ov, st.ctx.stream);
    launch_cast_f64_to_f32(st.d_bar_r2.data(), st.d_lam_f32_br2.data(), oovv_sz, st.ctx.stream);

    st.d_lam_f32_arena.ensure_capacity(need_f32_arena);
    st.d_lam_bt1.ensure_capacity(ov);
    st.d_lam_bt2.ensure_capacity(oovv_sz);
    check_cuda(cudaMemsetAsync(st.d_lam_bt1.data(), 0, ov * sizeof(double), st.ctx.stream),
               "cudaMemsetAsync d_lam_bt1");
    check_cuda(cudaMemsetAsync(st.d_lam_bt2.data(), 0, oovv_sz * sizeof(double), st.ctx.stream),
               "cudaMemsetAsync d_lam_bt2");

    {
      core_aot::fp32::df_rccsd_core_transpose_fp32_Inputs tin{};
      tin.bar_doubles_residual = st.d_lam_f32_br2.data();
      tin.bar_singles_residual = st.d_lam_f32_br1.data();
      tin.foo = st.d_lam_f32_foo.data();
      tin.fov = st.d_lam_f32_fov.data();
      tin.fvv = st.d_lam_f32_fvv.data();
      tin.oooo = st.d_lam_f32_oooo.data();
      tin.oovv = st.d_lam_f32_oovv.data();
      tin.ovoo = st.d_lam_f32_ovoo.data();
      tin.ovov = st.d_lam_f32_ovov.data();
      tin.ovvo = st.d_lam_f32_ovvo.data();
      tin.t1 = st.d_lam_f32_t1.data();
      tin.t2 = st.d_lam_f32_t2.data();
      const auto tout = core_aot::fp32::run_df_rccsd_core_transpose_fp32_cuda(
          o, v, tin, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), st.ctx.blas_ctx.handle(),
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += core_aot::fp32::df_rccsd_core_transpose_fp32_contraction_work(o, v);
      launch_accum_f32_to_f64(st.d_lam_bt1.data(), tout.bar_t1, ov, st.ctx.stream);
      launch_accum_f32_to_f64(st.d_lam_bt2.data(), tout.bar_t2, oovv_sz, st.ctx.stream);
    }

    if (q_tile_f32 > 1) {
      for (std::size_t q0 = 0; q0 < n_aux; q0 += q_tile_f32) {
        const std::size_t blk = std::min(q_tile_f32, n_aux - q0);
        auto run_tile = [&](auto din, auto fn) {
          din.bar_df_virtual_doubles = st.d_lam_f32_br2.data();
          din.bar_df_virtual_singles = st.d_lam_f32_br1.data();
          din.bov = st.d_lam_f32_bov.data() + q0 * ov;
          din.bvv = st.d_lam_f32_bvv.data() + q0 * vv;
          din.t1 = st.d_lam_f32_t1.data();
          din.t2 = st.d_lam_f32_t2.data();
          const auto dout = fn(o, v, blk, din, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(),
                               st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
          launch_accum_f32_to_f64(st.d_lam_bt1.data(), dout.bar_t1, ov, st.ctx.stream);
          launch_accum_f32_to_f64(st.d_lam_bt2.data(), dout.bar_t2, oovv_sz, st.ctx.stream);
        };
        if (use_pair_q_f32) {
          run_tile(tiled_aot::fp32::df_rccsd_virtual_pair_q_amp_vjp_fp32_Inputs{},
                   tiled_aot::fp32::run_df_rccsd_virtual_pair_q_amp_vjp_fp32_cuda);
          work_acc +=
              tiled_aot::fp32::df_rccsd_virtual_pair_q_amp_vjp_fp32_contraction_work(o, v, blk);
        } else {
          run_tile(tiled_aot::fp32::df_rccsd_virtual_tiled_amp_vjp_fp32_Inputs{},
                   tiled_aot::fp32::run_df_rccsd_virtual_tiled_amp_vjp_fp32_cuda);
          work_acc +=
              tiled_aot::fp32::df_rccsd_virtual_tiled_amp_vjp_fp32_contraction_work(o, v, blk);
        }
      }
    } else {
      for (std::size_t q = 0; q < n_aux; ++q) {
        core_aot::fp32::df_rccsd_virtual_amplitude_vjp_fp32_Inputs din{};
        din.bar_df_virtual_doubles = st.d_lam_f32_br2.data();
        din.bar_df_virtual_singles = st.d_lam_f32_br1.data();
        din.bov = st.d_lam_f32_bov.data() + q * ov;
        din.bvv = st.d_lam_f32_bvv.data() + q * vv;
        din.t1 = st.d_lam_f32_t1.data();
        din.t2 = st.d_lam_f32_t2.data();
        const auto dout = core_aot::fp32::run_df_rccsd_virtual_amplitude_vjp_fp32_cuda(
            o, v, din, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(),
            st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
        launch_accum_f32_to_f64(st.d_lam_bt1.data(), dout.bar_t1, ov, st.ctx.stream);
        launch_accum_f32_to_f64(st.d_lam_bt2.data(), dout.bar_t2, oovv_sz, st.ctx.stream);
      }
      work_acc +=
          n_aux * core_aot::fp32::df_rccsd_virtual_amplitude_vjp_fp32_contraction_work(o, v);
    }

    download_into(bar_t1_out, st.d_lam_bt1.data(), st.ctx.stream);
    download_into(bar_t2_out, st.d_lam_bt2.data(), st.ctx.stream);
    st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_residual_vjp_fp32");
    const bool all_finite = std::all_of(bar_t1_out.begin(), bar_t1_out.end(),
                                        [](double x) { return std::isfinite(x); }) &&
                            std::all_of(bar_t2_out.begin(), bar_t2_out.end(),
                                        [](double x) { return std::isfinite(x); });
    if (!all_finite) {
      st.release_lambda_fp32_cache();
      return false;
    }
    return true;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_lambda_fp32_cache();
    st.release_vjp_f64_cache();
    return false;
  }
}

void RhfCcsdCudaEngine::eval_triples_primal(
    std::span<const double> eps_occ, std::span<const double> eps_vir, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> ovov_oo, std::span<const double> vo_oov,
    std::vector<double>& e_t_occ_out, double& e_total_out, std::size_t& work_acc) {
  namespace t_aot = generativeqc::cc::rhf_triples_cuda_aot;
  auto& st = *impl_;
  st.release_hoist_scratch();
  st.release_lambda_fp32_cache();
  st.release_vjp_f64_cache();
  st.release_resident_vvvv_cache();
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t ov = o * v, vv = v * v, vvv = vv * v;
  e_t_occ_out.assign(o, 0.0);
  e_total_out = 0.0;
  if (o == 0 || v == 0) return;

  const double min_ev =
      min_finite_val(eps_vir, "singular or non-finite virtual triples energy denominator");
  std::vector<double> e_ijk_host;
  e_ijk_host.reserve((o * (o + 1) * (o + 2)) / 6);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t k = j; k < o; ++k) {
        const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
        check_denom_3d_fast(e_ijk, eps_vir, eps_vir, eps_vir, min_ev, min_ev, min_ev,
                            "singular or non-finite virtual triples energy denominator");
        e_ijk_host.push_back(e_ijk);
      }

  const char* primal_phase = "RHF (T) primal";
  const std::size_t primal_arena = t_aot::rhf_triple_primal_arena_elements(o, v);
  std::size_t extra_primal = 0;
  for (std::size_t sz : {eps_vir.size(), ovov_oo.size(), vo_oov.size(), e_ijk_host.size(),
                         std::size_t{1}, o, checked_mul_elems(3, vvv, primal_phase)}) {
    extra_primal = checked_add_elems(extra_primal, sz, primal_phase);
  }
  if (st.device_memory_budget_bytes > 0) {
    st.d_df_s = {};
    st.d_df_d = {};
    if (st.d_arena.size() > primal_arena) st.d_arena = {};
  }
  st.check_budget(extra_primal, t1.size(), t2.size(), 0, 0, primal_arena, primal_phase);

  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto d_eps_v = upload_span(eps_vir, st.ctx.stream);
  const auto d_ovov_oo = upload_span(ovov_oo, st.ctx.stream);
  const auto d_vo_oov = upload_span(vo_oov, st.ctx.stream);
  const auto d_e_ijk = upload_span(e_ijk_host, st.ctx.stream);
  auto d_e_tot = make_zero_buf(1, st.ctx.stream);
  auto d_e_occ = make_zero_buf(o, st.ctx.stream);
  st.d_arena.ensure_capacity(primal_arena);

  // Preserve the 3*V^3 preflight floor above; opportunistically cache up to o occupied
  // V^3 slabs strictly within remaining device budget and free VRAM headroom.
  std::size_t cache_slots = 0;
  if (o >= 4 && vvv > 0) {
    const std::size_t slab_bytes = checked_double_bytes(vvv, primal_phase);
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      std::size_t max_cache_bytes = std::min<std::size_t>(free_bytes / 2, 12288ULL << 20);
      if (st.device_memory_budget_bytes > 0) {
        const std::size_t base_elems = checked_add_elems(
            st.projected_resident_elems(t1.size(), t2.size(), 0, 0, primal_arena, primal_phase),
            extra_primal, primal_phase);
        const std::size_t base_bytes = checked_double_bytes(base_elems, primal_phase);
        // Include the 3*V^3 baseline slabs in the replacement allowance when fully caching o slabs.
        const std::size_t rem_bytes = (st.device_memory_budget_bytes > base_bytes)
                                          ? (st.device_memory_budget_bytes - base_bytes)
                                          : 0;
        max_cache_bytes = std::min(max_cache_bytes, rem_bytes);
      }
      const std::size_t cand = std::min<std::size_t>(o, max_cache_bytes / slab_bytes);
      if (cand >= 4) cache_slots = cand;
    }
  }

  const bool need_fallback_slabs = (cache_slots < o);
  CcDeviceBuffer<double> d_v_cache(
      cache_slots > 0 ? checked_mul_elems(cache_slots, vvv, primal_phase) : 0);
  CcDeviceBuffer<double> d_v_i(need_fallback_slabs ? vvv : 0);
  CcDeviceBuffer<double> d_v_j(need_fallback_slabs ? vvv : 0);
  CcDeviceBuffer<double> d_v_k(need_fallback_slabs ? vvv : 0);
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.peak_forward_bytes = std::max(
      st.peak_forward_bytes,
      st.base_allocated_bytes() +
          (d_eps_v.size() + d_ovov_oo.size() + d_vo_oov.size() + d_e_ijk.size() + d_e_tot.size() +
           d_e_occ.size() + d_v_cache.size() + d_v_i.size() + d_v_j.size() + d_v_k.size()) *
              sizeof(double));
  const std::size_t work_per_triple = t_aot::rhf_triple_primal_contraction_work(o, v);

  const double one = 1.0, zero = 0.0;
  auto build_slab_gpu = [&](std::size_t occ_idx, double* d_v_dst) {
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vv), static_cast<int>(v),
                static_cast<int>(n_aux), one, st.d_b_vv.data(), static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), zero, d_v_dst,
                static_cast<int>(vv), "cc_col_gemm rhf triples v_slab");
  };
  for (std::size_t idx = 0; idx < cache_slots; ++idx) {
    build_slab_gpu(idx, d_v_cache.data() + idx * vvv);
  }

  // Batched abcijk tiling for RHF (T) primal (B_k up to 8, strictly < 40,000 MiB).
  std::size_t B_k = 0;
  if (st.batched_triples_enabled && cache_slots == o && o >= 2 && v >= 2) {
    constexpr std::size_t kHardVramCap = 40000ULL * (1ULL << 20);
    constexpr std::size_t kSafety = 2560ULL << 20;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
      std::size_t avail = (used_b + kSafety < kHardVramCap) ? (kHardVramCap - used_b - kSafety) : 0;
      avail = std::min(avail, (free_b * 3) / 4);
      if (st.device_memory_budget_bytes > 0) {
        const std::size_t owned =
            st.current_owned_bytes() +
            (cache_slots * vvv + primal_arena + extra_primal) * sizeof(double);
        avail = std::min(avail, (st.device_memory_budget_bytes > owned)
                                    ? (st.device_memory_budget_bytes - owned)
                                    : 0);
      }
      const std::size_t per_b = (2 * vvv + 4 * vv + 4 * ov) * sizeof(double);
      const std::size_t cand_b = std::min<std::size_t>(std::min<std::size_t>(o, 8), avail / per_b);
      if (cand_b >= 2) B_k = cand_b;
    }
  }

  if (B_k >= 2) {
    std::vector<double> mult_host;
    mult_host.reserve(e_ijk_host.size());
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = i; j < o; ++j)
        for (std::size_t k = j; k < o; ++k)
          mult_host.push_back((i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0));
    CcDeviceBuffer<double> d_w_batch(B_k * vvv);
    CcDeviceBuffer<double> d_tmp_batch(B_k * vvv);
    CcDeviceBuffer<double> d_t2_pack(B_k * vv);
    CcDeviceBuffer<double> d_vo_pack(B_k * ov);
    constexpr unsigned int kThreads = 256;
    const std::size_t n_blk_tri = (vvv + kThreads - 1) / kThreads;
    CcDeviceBuffer<double> d_blk_e(B_k * n_blk_tri);
    CcDeviceBuffer<double> d_mult_all;
    StreamSyncOnUnwind batch_guard(st.ctx.stream);
    d_mult_all = upload_span(mult_host, st.ctx.stream);
    cublasHandle_t bh = st.ctx.blas_ctx.handle();
    std::size_t tri_idx = 0;

    for (std::size_t i = 0; i < o; ++i) {
      const double* const d_vi = d_v_cache.data() + i * vvv;
      const double* const d_t2i = st.d_t2.data() + i * o * vv;
      for (std::size_t j = i; j < o; ++j) {
        const double* const d_vj = d_v_cache.data() + j * vvv;
        const double* const d_t2j = st.d_t2.data() + j * o * vv;
        for (std::size_t k0 = j; k0 < o; k0 += B_k) {
          const std::size_t B = std::min(B_k, o - k0);
          const unsigned int blk_bvvv =
              static_cast<unsigned int>((B * vvv + kThreads - 1) / kThreads);
          const unsigned int blk_bvv =
              static_cast<unsigned int>((B * vv + kThreads - 1) / kThreads);
          const unsigned int blk_bov =
              static_cast<unsigned int>((B * ov + kThreads - 1) / kThreads);
          auto run_perm_pi_fixed = [&](const double* d_vp, const double* d_t2p,
                                       const double* t2_src, std::size_t t2_kstride,
                                       const double* vo_src, std::size_t vo_kstride, int perm_id,
                                       bool overwrite) {
            k_rhf_tri_pack_k_cols<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                t2_src, t2_kstride, d_t2_pack.data(), B, v, v);
            k_rhf_tri_pack_k_cols<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                vo_src, vo_kstride, d_vo_pack.data(), B, o, v);
            triples_dgemm_dispatch(bh, false, false, vv, B * v, v, 1.0, d_vp, v, d_t2_pack.data(),
                                   B * v, 0.0, d_tmp_batch.data(), B * v,
                                   "rhf_tri_batched W_v (pi fixed)");
            triples_dgemm_dispatch(bh, true, false, vv, B * v, o, -1.0, d_t2p, vv, d_vo_pack.data(),
                                   B * v, 1.0, d_tmp_batch.data(), B * v,
                                   "rhf_tri_batched W_o (pi fixed)");
            k_rhf_tri_scatter_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_batch.data(), d_w_batch.data(), B, v, perm_id, /*src_b_inner=*/true,
                overwrite);
          };
          auto run_perm_pk = [&](const double* d_t2_pair, const double* d_vo_pair, int perm_id) {
            const double* const d_vk_b = d_v_cache.data() + k0 * vvv;
            triples_dgemm_dispatch(bh, false, false, B * vv, v, v, 1.0, d_vk_b, v, d_t2_pair, v,
                                   0.0, d_tmp_batch.data(), v, "rhf_tri_batched W_v (pi=k)");
            triples_dgemm_batched_dispatch(
                bh, true, false, vv, v, o, -1.0, st.d_t2.data() + k0 * o * vv, vv,
                static_cast<long long>(o * vv), d_vo_pair, v, 0, 1.0, d_tmp_batch.data(), v,
                static_cast<long long>(vvv), B, "rhf_tri_batched W_o (pi=k)");
            k_rhf_tri_scatter_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_batch.data(), d_w_batch.data(), B, v, perm_id, /*src_b_inner=*/false, false);
          };
          run_perm_pi_fixed(d_vi, d_t2i, st.d_t2.data() + (j * o + k0) * vv, vv,
                            d_vo_oov.data() + (j * o + k0) * ov, ov, 0, /*overwrite=*/true);
          run_perm_pi_fixed(d_vi, d_t2i, st.d_t2.data() + (k0 * o + j) * vv, o * vv,
                            d_vo_oov.data() + (k0 * o + j) * ov, o * ov, 1, false);
          run_perm_pi_fixed(d_vj, d_t2j, st.d_t2.data() + (i * o + k0) * vv, vv,
                            d_vo_oov.data() + (i * o + k0) * ov, ov, 2, false);
          run_perm_pi_fixed(d_vj, d_t2j, st.d_t2.data() + (k0 * o + i) * vv, o * vv,
                            d_vo_oov.data() + (k0 * o + i) * ov, o * ov, 3, false);
          run_perm_pk(st.d_t2.data() + (i * o + j) * vv, d_vo_oov.data() + (i * o + j) * ov, 4);
          run_perm_pk(st.d_t2.data() + (j * o + i) * vv, d_vo_oov.data() + (j * o + i) * ov, 5);

          const dim3 grid_e(static_cast<unsigned int>(n_blk_tri), static_cast<unsigned int>(B));
          k_rhf_tri_energy_vjp_batch<<<grid_e, kThreads, 0, st.ctx.stream>>>(
              d_w_batch.data(), d_eps_v.data(), d_e_ijk.data() + tri_idx, nullptr,
              d_mult_all.data() + tri_idx, d_ovov_oo.data() + (i * o + j) * vv,
              d_ovov_oo.data() + (i * o + k0) * vv, d_ovov_oo.data() + (j * o + k0) * vv,
              st.d_t1.data() + i * v, st.d_t1.data() + j * v, st.d_t1.data() + k0 * v, B, v,
              /*do_energy=*/true, /*do_rev=*/false, d_blk_e.data(), nullptr, nullptr, nullptr,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
          k_det_reduce_rhf_tri_e_batch<<<1, 1, 0, st.ctx.stream>>>(
              d_blk_e.data(), nullptr, n_blk_tri, B, i, j, k0, /*do_energy=*/true,
              /*do_rev=*/false, d_e_tot.data(), d_e_occ.data(), nullptr);
          tri_idx += B;
          work_acc += B * work_per_triple;
        }
      }
    }
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync rhf_tri_primal_batched");
    batch_guard.dismiss();
  } else {
    std::size_t tri_idx = 0;
    for (std::size_t i = 0; i < o; ++i) {
      const double* d_vi = nullptr;
      if (i < cache_slots) {
        d_vi = d_v_cache.data() + i * vvv;
      } else {
        build_slab_gpu(i, d_v_i.data());
        d_vi = d_v_i.data();
      }
      for (std::size_t j = i; j < o; ++j) {
        const double* d_vj = nullptr;
        if (j == i) {
          d_vj = d_vi;
        } else if (j < cache_slots) {
          d_vj = d_v_cache.data() + j * vvv;
        } else {
          build_slab_gpu(j, d_v_j.data());
          d_vj = d_v_j.data();
        }
        for (std::size_t k = j; k < o; ++k) {
          const double* d_vk = nullptr;
          if (k == j) {
            d_vk = d_vj;
          } else if (k < cache_slots) {
            d_vk = d_v_cache.data() + k * vvv;
          } else {
            build_slab_gpu(k, d_v_k.data());
            d_vk = d_v_k.data();
          }
          const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
          t_aot::rhf_triple_primal_Inputs tin{};
          tin.e_ijk = d_e_ijk.data() + tri_idx++;
          tin.eps_v = d_eps_v.data();
          tin.ovov_ij = d_ovov_oo.data() + (i * o + j) * vv;
          tin.ovov_ik = d_ovov_oo.data() + (i * o + k) * vv;
          tin.ovov_jk = d_ovov_oo.data() + (j * o + k) * vv;
          tin.t1_i = st.d_t1.data() + i * v;
          tin.t1_j = st.d_t1.data() + j * v;
          tin.t1_k = st.d_t1.data() + k * v;
          tin.t2_i = st.d_t2.data() + i * o * vv;
          tin.t2_j = st.d_t2.data() + j * o * vv;
          tin.t2_k = st.d_t2.data() + k * o * vv;
          tin.t2_ij = st.d_t2.data() + (i * o + j) * vv;
          tin.t2_ik = st.d_t2.data() + (i * o + k) * vv;
          tin.t2_ji = st.d_t2.data() + (j * o + i) * vv;
          tin.t2_jk = st.d_t2.data() + (j * o + k) * vv;
          tin.t2_ki = st.d_t2.data() + (k * o + i) * vv;
          tin.t2_kj = st.d_t2.data() + (k * o + j) * vv;
          tin.v_i = d_vi;
          tin.v_j = d_vj;
          tin.v_k = d_vk;
          tin.vo_ij = d_vo_oov.data() + (i * o + j) * ov;
          tin.vo_ik = d_vo_oov.data() + (i * o + k) * ov;
          tin.vo_ji = d_vo_oov.data() + (j * o + i) * ov;
          tin.vo_jk = d_vo_oov.data() + (j * o + k) * ov;
          tin.vo_ki = d_vo_oov.data() + (k * o + i) * ov;
          tin.vo_kj = d_vo_oov.data() + (k * o + j) * ov;
          const auto tout = t_aot::run_rhf_triple_primal_cuda(
              o, v, tin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
              st.ctx.stream, st.ctx.d_nonfinite.data());
          k_cc_accum_triple_energy<<<1, 1, 0, st.ctx.stream>>>(tout.e_triple, mult, i, j, k,
                                                               d_e_tot.data(), d_e_occ.data());
          work_acc += work_per_triple;
        }
      }
    }
  }

  std::vector<double> e_tot_h(1, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(e_tot_h, d_e_tot.data(), st.ctx.stream);
  download_into(e_t_occ_out, d_e_occ.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_triples_primal");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();
  // Enforce DeviceNonfinite parity between batched and unbatched (T) primal paths.
  if (!std::isfinite(e_tot_h[0]) || !std::all_of(e_t_occ_out.begin(), e_t_occ_out.end(),
                                                 [](double x) { return std::isfinite(x); })) {
    throw DeviceNonfinite(
        "RhfCcsdCudaEngine::eval_triples_primal: non-finite device value detected");
  }
  e_total_out = e_tot_h[0];
}

void RhfCcsdCudaEngine::eval_triples_vjp(
    std::span<const double> eps_occ, std::span<const double> eps_vir, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> ovov_oo, std::span<const double> vo_oov,
    std::span<const double> w_occ, const std::vector<std::size_t>& active_occ,
    std::size_t n_occ_full, std::size_t n_ri, std::vector<double>& grad_t1_t,
    std::vector<double>& grad_t2_t, std::vector<double>& bar_ovov_oo,
    std::vector<double>& bar_vo_oov, std::vector<double>& bar_b_ov_t,
    std::vector<double>& bar_b_vv_t, std::vector<double>& bar_fock_ri, std::size_t& work_acc) {
  namespace t_aot = generativeqc::cc::rhf_triples_cuda_aot;
  auto& st = *impl_;
  st.release_hoist_scratch();
  st.release_lambda_fp32_cache();
  st.release_vjp_f64_cache();
  st.release_resident_vvvv_cache();
  const std::size_t o = st.o, v = st.v, n_aux = st.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, vvv = vv * v;
  if (o == 0 || v == 0) return;

  std::vector<double> e_ijk_host, bar_e_host;
  const std::size_t n_tri = (o * (o + 1) * (o + 2)) / 6;
  e_ijk_host.reserve(n_tri);
  bar_e_host.reserve(n_tri);
  for (std::size_t i = 0; i < o; ++i)
    for (std::size_t j = i; j < o; ++j)
      for (std::size_t k = j; k < o; ++k) {
        const double mult = (i == j && j == k) ? 1.0 : ((i == j || j == k) ? 3.0 : 6.0);
        const double w_ijk = w_occ.empty() ? 1.0 : ((w_occ[i] + w_occ[j] + w_occ[k]) / 3.0);
        e_ijk_host.push_back(eps_occ[i] + eps_occ[j] + eps_occ[k]);
        bar_e_host.push_back(mult * w_ijk);
      }

  const char* vjp_tri_phase = "RHF (T) VJP";
  const std::size_t vjp_arena = t_aot::rhf_triple_vjp_arena_elements(o, v);
  std::size_t extra_tri_vjp = 0;
  for (std::size_t sz :
       {eps_vir.size(), ovov_oo.size(), vo_oov.size(), e_ijk_host.size(), bar_e_host.size(), ov,
        checked_mul_elems(oo, vv, vjp_tri_phase), checked_mul_elems(oo, vv, vjp_tri_phase),
        checked_mul_elems(oo, ov, vjp_tri_phase), checked_mul_elems(n_aux, ov, vjp_tri_phase),
        checked_mul_elems(n_aux, vv, vjp_tri_phase), o, v,
        checked_mul_elems(6, vvv, vjp_tri_phase)}) {
    extra_tri_vjp = checked_add_elems(extra_tri_vjp, sz, vjp_tri_phase);
  }
  if (st.device_memory_budget_bytes > 0) {
    st.d_df_s = {};
    st.d_df_d = {};
    if (st.d_arena.size() > vjp_arena) st.d_arena = {};
  }
  st.check_budget(extra_tri_vjp, t1.size(), t2.size(), 0, 0, vjp_arena, vjp_tri_phase);

  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1, t1, st.ctx.stream);
  upload_into(st.d_t2, t2, st.ctx.stream);
  const auto d_eps_v = upload_span(eps_vir, st.ctx.stream);
  const auto d_ovov_oo = upload_span(ovov_oo, st.ctx.stream);
  const auto d_vo_oov = upload_span(vo_oov, st.ctx.stream);
  const auto d_e_ijk = upload_span(e_ijk_host, st.ctx.stream);
  const auto d_bar_e = upload_span(bar_e_host, st.ctx.stream);

  auto d_gt1 = make_zero_buf(ov, st.ctx.stream);
  auto d_gt2 = make_zero_buf(oo * vv, st.ctx.stream);
  auto d_bar_ovov = make_zero_buf(oo * vv, st.ctx.stream);
  auto d_bar_vo = make_zero_buf(oo * ov, st.ctx.stream);
  auto d_bar_b_ov = make_zero_buf(n_aux * ov, st.ctx.stream);
  auto d_bar_b_vv = make_zero_buf(n_aux * vv, st.ctx.stream);
  auto d_bar_eo = make_zero_buf(o, st.ctx.stream);
  auto d_bar_ev = make_zero_buf(v, st.ctx.stream);

  // Preserve the 6*V^3 preflight floor above; opportunistically cache occupied (V, bar_V)
  // slab pairs strictly within remaining device budget and free VRAM headroom so each cached
  // orbital builds and pulls back its V^3 slab once instead of O(o^2) times.
  std::size_t cache_slots = 0;
  if (o >= 4 && vvv > 0) {
    const std::size_t pair_slab_bytes =
        checked_double_bytes(checked_mul_elems(2, vvv, vjp_tri_phase), vjp_tri_phase);
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      std::size_t max_cache_bytes = std::min<std::size_t>(free_bytes / 2, 12288ULL << 20);
      if (st.device_memory_budget_bytes > 0) {
        const std::size_t base_elems = checked_add_elems(
            st.projected_resident_elems(t1.size(), t2.size(), 0, 0, vjp_arena, vjp_tri_phase),
            extra_tri_vjp, vjp_tri_phase);
        const std::size_t base_bytes = checked_double_bytes(base_elems, vjp_tri_phase);
        const std::size_t rem_bytes = (st.device_memory_budget_bytes > base_bytes)
                                          ? (st.device_memory_budget_bytes - base_bytes)
                                          : 0;
        max_cache_bytes = std::min(max_cache_bytes, rem_bytes);
      }
      const std::size_t cand = std::min<std::size_t>(o, max_cache_bytes / pair_slab_bytes);
      if (cand >= 4) cache_slots = cand;
    }
  }

  const bool need_fallback_slabs = (cache_slots < o);
  CcDeviceBuffer<double> d_v_cache(
      cache_slots > 0 ? checked_mul_elems(cache_slots, vvv, vjp_tri_phase) : 0);
  auto d_bv_cache = make_zero_buf(
      cache_slots > 0 ? checked_mul_elems(cache_slots, vvv, vjp_tri_phase) : 0, st.ctx.stream);
  CcDeviceBuffer<double> d_v_i(need_fallback_slabs ? vvv : 0), d_v_j(need_fallback_slabs ? vvv : 0),
      d_v_k(need_fallback_slabs ? vvv : 0);
  CcDeviceBuffer<double> d_bv_i(need_fallback_slabs ? vvv : 0),
      d_bv_j(need_fallback_slabs ? vvv : 0), d_bv_k(need_fallback_slabs ? vvv : 0);
  StreamSyncOnUnwind dev_sync_guard(st.ctx.stream);
  st.d_arena.ensure_capacity(vjp_arena);
  st.peak_reverse_bytes =
      std::max(st.peak_reverse_bytes,
               st.base_allocated_bytes() +
                   (d_eps_v.size() + d_ovov_oo.size() + d_vo_oov.size() + d_e_ijk.size() +
                    d_bar_e.size() + d_gt1.size() + d_gt2.size() + d_bar_ovov.size() +
                    d_bar_vo.size() + d_bar_b_ov.size() + d_bar_b_vv.size() + d_bar_eo.size() +
                    d_bar_ev.size() + d_v_cache.size() + d_bv_cache.size() + d_v_i.size() +
                    d_v_j.size() + d_v_k.size() + d_bv_i.size() + d_bv_j.size() + d_bv_k.size()) *
                       sizeof(double));
  const std::size_t vjp_work = t_aot::rhf_triple_vjp_contraction_work(o, v);

  const double one = 1.0, zero = 0.0;
  auto build_slab_gpu = [&](std::size_t occ_idx, double* d_v_dst) {
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vv), static_cast<int>(v),
                static_cast<int>(n_aux), one, st.d_b_vv.data(), static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), zero, d_v_dst,
                static_cast<int>(vv), "cc_col_gemm rhf triples vjp v_slab");
  };
  auto pullback_slab_gpu = [&](std::size_t occ_idx, const double* d_bv) {
    if (n_aux == 0) return;
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(v), static_cast<int>(n_aux),
                static_cast<int>(vv), one, d_bv, static_cast<int>(vv), st.d_b_vv.data(),
                static_cast<int>(vv), one, d_bar_b_ov.data() + occ_idx * v, static_cast<int>(ov),
                "cc_col_gemm rhf triples pullback bar_b_ov");
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vv),
                static_cast<int>(n_aux), static_cast<int>(v), one, d_bv, static_cast<int>(vv),
                st.d_b_ov.data() + occ_idx * v, static_cast<int>(ov), one, d_bar_b_vv.data(),
                static_cast<int>(vv), "cc_col_gemm rhf triples pullback bar_b_vv");
  };

  for (std::size_t idx = 0; idx < cache_slots; ++idx) {
    build_slab_gpu(idx, d_v_cache.data() + idx * vvv);
  }

  // Batched abcijk tiling for RHF (T) VJP (B_k up to 8, strictly < 40,000 MiB).
  std::size_t B_k = 0;
  if (st.batched_triples_enabled && cache_slots == o && o >= 2 && v >= 2) {
    constexpr std::size_t kHardVramCap = 40000ULL * (1ULL << 20);
    constexpr std::size_t kSafety = 2560ULL << 20;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
      std::size_t avail = (used_b + kSafety < kHardVramCap) ? (kHardVramCap - used_b - kSafety) : 0;
      avail = std::min(avail, (free_b * 3) / 4);
      if (st.device_memory_budget_bytes > 0) {
        const std::size_t owned =
            st.current_owned_bytes() +
            (2 * cache_slots * vvv + vjp_arena + extra_tri_vjp) * sizeof(double);
        avail = std::min(avail, (st.device_memory_budget_bytes > owned)
                                    ? (st.device_memory_budget_bytes - owned)
                                    : 0);
      }
      const std::size_t per_b = (3 * vvv + 4 * vv + 4 * ov) * sizeof(double);
      const std::size_t cand_b = std::min<std::size_t>(std::min<std::size_t>(o, 8), avail / per_b);
      if (cand_b >= 2) B_k = cand_b;
    }
  }

  if (B_k >= 2) {
    CcDeviceBuffer<double> d_w_batch(B_k * vvv);
    CcDeviceBuffer<double> d_barw_batch(B_k * vvv);
    CcDeviceBuffer<double> d_tmp_batch(B_k * vvv);
    CcDeviceBuffer<double> d_t2_pack(B_k * vv);
    CcDeviceBuffer<double> d_vo_pack(B_k * ov);
    CcDeviceBuffer<double> d_bt2_pack(B_k * vv);
    CcDeviceBuffer<double> d_bvo_pack(B_k * ov);
    constexpr unsigned int kThreads = 256;
    const std::size_t n_blk_tri = (vvv + kThreads - 1) / kThreads;
    CcDeviceBuffer<double> d_blk_bd(B_k * n_blk_tri);
    StreamSyncOnUnwind batch_guard(st.ctx.stream);
    cublasHandle_t bh = st.ctx.blas_ctx.handle();
    std::size_t tri_idx = 0;

    for (std::size_t i = 0; i < o; ++i) {
      const double* const d_vi = d_v_cache.data() + i * vvv;
      double* const d_bvi = d_bv_cache.data() + i * vvv;
      const double* const d_t2i = st.d_t2.data() + i * o * vv;
      double* const d_gt2i = d_gt2.data() + i * o * vv;
      for (std::size_t j = i; j < o; ++j) {
        const double* const d_vj = d_v_cache.data() + j * vvv;
        double* const d_bvj = d_bv_cache.data() + j * vvv;
        const double* const d_t2j = st.d_t2.data() + j * o * vv;
        double* const d_gt2j = d_gt2.data() + j * o * vv;
        for (std::size_t k0 = j; k0 < o; k0 += B_k) {
          const std::size_t B = std::min(B_k, o - k0);
          const unsigned int blk_bvvv =
              static_cast<unsigned int>((B * vvv + kThreads - 1) / kThreads);
          const unsigned int blk_bvv =
              static_cast<unsigned int>((B * vv + kThreads - 1) / kThreads);
          const unsigned int blk_bov =
              static_cast<unsigned int>((B * ov + kThreads - 1) / kThreads);

          // Forward 6 permutations -> d_w_batch[B, v, v, v]
          auto fwd_pi_fixed = [&](const double* d_vp, const double* d_t2p, const double* t2_src,
                                  std::size_t t2_kstride, const double* vo_src,
                                  std::size_t vo_kstride, int perm_id, bool overwrite) {
            k_rhf_tri_pack_k_cols<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                t2_src, t2_kstride, d_t2_pack.data(), B, v, v);
            k_rhf_tri_pack_k_cols<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                vo_src, vo_kstride, d_vo_pack.data(), B, o, v);
            triples_dgemm_dispatch(bh, false, false, vv, B * v, v, 1.0, d_vp, v, d_t2_pack.data(),
                                   B * v, 0.0, d_tmp_batch.data(), B * v,
                                   "rhf_tri_vjp_batched fwd W_v (pi fixed)");
            triples_dgemm_dispatch(bh, true, false, vv, B * v, o, -1.0, d_t2p, vv, d_vo_pack.data(),
                                   B * v, 1.0, d_tmp_batch.data(), B * v,
                                   "rhf_tri_vjp_batched fwd W_o (pi fixed)");
            k_rhf_tri_scatter_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_batch.data(), d_w_batch.data(), B, v, perm_id, /*src_b_inner=*/true,
                overwrite);
          };
          auto fwd_pk = [&](const double* d_t2_pair, const double* d_vo_pair, int perm_id) {
            const double* const d_vk_b = d_v_cache.data() + k0 * vvv;
            triples_dgemm_dispatch(bh, false, false, B * vv, v, v, 1.0, d_vk_b, v, d_t2_pair, v,
                                   0.0, d_tmp_batch.data(), v,
                                   "rhf_tri_vjp_batched fwd W_v (pi=k)");
            triples_dgemm_batched_dispatch(
                bh, true, false, vv, v, o, -1.0, st.d_t2.data() + k0 * o * vv, vv,
                static_cast<long long>(o * vv), d_vo_pair, v, 0, 1.0, d_tmp_batch.data(), v,
                static_cast<long long>(vvv), B, "rhf_tri_vjp_batched fwd W_o (pi=k)");
            k_rhf_tri_scatter_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_batch.data(), d_w_batch.data(), B, v, perm_id, /*src_b_inner=*/false, false);
          };
          fwd_pi_fixed(d_vi, d_t2i, st.d_t2.data() + (j * o + k0) * vv, vv,
                       d_vo_oov.data() + (j * o + k0) * ov, ov, 0, /*overwrite=*/true);
          fwd_pi_fixed(d_vi, d_t2i, st.d_t2.data() + (k0 * o + j) * vv, o * vv,
                       d_vo_oov.data() + (k0 * o + j) * ov, o * ov, 1, false);
          fwd_pi_fixed(d_vj, d_t2j, st.d_t2.data() + (i * o + k0) * vv, vv,
                       d_vo_oov.data() + (i * o + k0) * ov, ov, 2, false);
          fwd_pi_fixed(d_vj, d_t2j, st.d_t2.data() + (k0 * o + i) * vv, o * vv,
                       d_vo_oov.data() + (k0 * o + i) * ov, o * ov, 3, false);
          fwd_pk(st.d_t2.data() + (i * o + j) * vv, d_vo_oov.data() + (i * o + j) * ov, 4);
          fwd_pk(st.d_t2.data() + (j * o + i) * vv, d_vo_oov.data() + (j * o + i) * ov, 5);

          // Single fused VJP kernel -> d_barw_batch + d_bar_eo/ev/ovov/t1
          const dim3 grid_e(static_cast<unsigned int>(n_blk_tri), static_cast<unsigned int>(B));
          k_rhf_tri_energy_vjp_batch<<<grid_e, kThreads, 0, st.ctx.stream>>>(
              d_w_batch.data(), d_eps_v.data(), d_e_ijk.data() + tri_idx, d_bar_e.data() + tri_idx,
              nullptr, d_ovov_oo.data() + (i * o + j) * vv, d_ovov_oo.data() + (i * o + k0) * vv,
              d_ovov_oo.data() + (j * o + k0) * vv, st.d_t1.data() + i * v, st.d_t1.data() + j * v,
              st.d_t1.data() + k0 * v, B, v, /*do_energy=*/false, /*do_rev=*/true, nullptr,
              d_blk_bd.data(), d_barw_batch.data(), d_bar_ev.data(),
              d_bar_ovov.data() + (i * o + j) * vv, d_bar_ovov.data() + (i * o + k0) * vv,
              d_bar_ovov.data() + (j * o + k0) * vv, d_gt1.data() + i * v, d_gt1.data() + j * v,
              d_gt1.data() + k0 * v);
          k_det_reduce_rhf_tri_e_batch<<<1, 1, 0, st.ctx.stream>>>(
              nullptr, d_blk_bd.data(), n_blk_tri, B, i, j, k0, /*do_energy=*/false,
              /*do_rev=*/true, nullptr, nullptr, d_bar_eo.data());

          // Reverse 6 permutations -> d_bvi, d_bvj, d_bv_cache[k0..k0+B-1], d_gt2, d_bar_vo
          auto rev_pi_fixed = [&](const double* d_vp, double* d_bvp, const double* d_t2p,
                                  double* d_gt2p, const double* t2_src, double* gt2_dst,
                                  std::size_t t2_kstride, const double* vo_src, double* bvo_dst,
                                  std::size_t vo_kstride, int perm_id) {
            k_rhf_tri_pack_k_cols<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                t2_src, t2_kstride, d_t2_pack.data(), B, v, v);
            k_rhf_tri_pack_k_cols<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                vo_src, vo_kstride, d_vo_pack.data(), B, o, v);
            k_rhf_tri_gather_barw<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_barw_batch.data(), d_tmp_batch.data(), B, v, perm_id, /*dst_b_inner=*/true);
            triples_dgemm_dispatch(bh, false, true, vv, v, B * v, 1.0, d_tmp_batch.data(), B * v,
                                   d_t2_pack.data(), B * v, 1.0, d_bvp, v,
                                   "rhf_tri_vjp_batched rev bar_vp");
            triples_dgemm_dispatch(bh, true, false, v, B * v, vv, 1.0, d_vp, v, d_tmp_batch.data(),
                                   B * v, 0.0, d_bt2_pack.data(), B * v,
                                   "rhf_tri_vjp_batched rev bar_t2_pair");
            k_rhf_tri_unpack_k_cols_add<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                d_bt2_pack.data(), gt2_dst, t2_kstride, B, v, v);
            triples_dgemm_dispatch(bh, false, true, o, vv, B * v, -1.0, d_vo_pack.data(), B * v,
                                   d_tmp_batch.data(), B * v, 1.0, d_gt2p, vv,
                                   "rhf_tri_vjp_batched rev bar_t2p");
            triples_dgemm_dispatch(bh, false, false, o, B * v, vv, -1.0, d_t2p, vv,
                                   d_tmp_batch.data(), B * v, 0.0, d_bvo_pack.data(), B * v,
                                   "rhf_tri_vjp_batched rev bar_vo_pair");
            k_rhf_tri_unpack_k_cols_add<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                d_bvo_pack.data(), bvo_dst, vo_kstride, B, o, v);
          };
          auto rev_pk = [&](const double* d_t2_pair, double* d_gt2_pair, const double* d_vo_pair,
                            double* d_bvo_pair, int perm_id) {
            const double* const d_vk_b = d_v_cache.data() + k0 * vvv;
            double* const d_bvk_b = d_bv_cache.data() + k0 * vvv;
            k_rhf_tri_gather_barw<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_barw_batch.data(), d_tmp_batch.data(), B, v, perm_id, /*dst_b_inner=*/false);
            triples_dgemm_dispatch(bh, false, true, B * vv, v, v, 1.0, d_tmp_batch.data(), v,
                                   d_t2_pair, v, 1.0, d_bvk_b, v,
                                   "rhf_tri_vjp_batched rev bar_vk_b");
            triples_dgemm_dispatch(bh, true, false, v, v, B * vv, 1.0, d_vk_b, v,
                                   d_tmp_batch.data(), v, 1.0, d_gt2_pair, v,
                                   "rhf_tri_vjp_batched rev bar_t2_ij");
            triples_dgemm_batched_dispatch(
                bh, false, true, o, vv, v, -1.0, d_vo_pair, v, 0, d_tmp_batch.data(), v,
                static_cast<long long>(vvv), 1.0, d_gt2.data() + k0 * o * vv, vv,
                static_cast<long long>(o * vv), B, "rhf_tri_vjp_batched rev bar_t2_k");
            for (std::size_t bk = 0; bk < B; ++bk) {
              triples_dgemm_dispatch(bh, false, false, o, v, vv, -1.0,
                                     st.d_t2.data() + (k0 + bk) * o * vv, vv,
                                     d_tmp_batch.data() + bk * vvv, v, 1.0, d_bvo_pair, v,
                                     "rhf_tri_vjp_batched rev bar_vo_ij");
            }
          };
          rev_pi_fixed(d_vi, d_bvi, d_t2i, d_gt2i, st.d_t2.data() + (j * o + k0) * vv,
                       d_gt2.data() + (j * o + k0) * vv, vv, d_vo_oov.data() + (j * o + k0) * ov,
                       d_bar_vo.data() + (j * o + k0) * ov, ov, 0);
          rev_pi_fixed(d_vi, d_bvi, d_t2i, d_gt2i, st.d_t2.data() + (k0 * o + j) * vv,
                       d_gt2.data() + (k0 * o + j) * vv, o * vv,
                       d_vo_oov.data() + (k0 * o + j) * ov, d_bar_vo.data() + (k0 * o + j) * ov,
                       o * ov, 1);
          rev_pi_fixed(d_vj, d_bvj, d_t2j, d_gt2j, st.d_t2.data() + (i * o + k0) * vv,
                       d_gt2.data() + (i * o + k0) * vv, vv, d_vo_oov.data() + (i * o + k0) * ov,
                       d_bar_vo.data() + (i * o + k0) * ov, ov, 2);
          rev_pi_fixed(d_vj, d_bvj, d_t2j, d_gt2j, st.d_t2.data() + (k0 * o + i) * vv,
                       d_gt2.data() + (k0 * o + i) * vv, o * vv,
                       d_vo_oov.data() + (k0 * o + i) * ov, d_bar_vo.data() + (k0 * o + i) * ov,
                       o * ov, 3);
          rev_pk(st.d_t2.data() + (i * o + j) * vv, d_gt2.data() + (i * o + j) * vv,
                 d_vo_oov.data() + (i * o + j) * ov, d_bar_vo.data() + (i * o + j) * ov, 4);
          rev_pk(st.d_t2.data() + (j * o + i) * vv, d_gt2.data() + (j * o + i) * vv,
                 d_vo_oov.data() + (j * o + i) * ov, d_bar_vo.data() + (j * o + i) * ov, 5);

          tri_idx += B;
          work_acc += B * vjp_work;
        }
      }
    }
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync rhf_tri_vjp_batched");
    batch_guard.dismiss();
  } else {
    std::size_t tri_idx = 0;
    for (std::size_t i = 0; i < o; ++i) {
      const bool i_cached = (i < cache_slots);
      const double* d_vi = nullptr;
      double* d_bvi = nullptr;
      if (i_cached) {
        d_vi = d_v_cache.data() + i * vvv;
        d_bvi = d_bv_cache.data() + i * vvv;
      } else {
        build_slab_gpu(i, d_v_i.data());
        check_cuda(cudaMemsetAsync(d_bv_i.data(), 0, vvv * sizeof(double), st.ctx.stream),
                   "zero d_bv_i");
        d_vi = d_v_i.data();
        d_bvi = d_bv_i.data();
      }
      for (std::size_t j = i; j < o; ++j) {
        const bool j_cached = (j < cache_slots);
        const double* d_vj = nullptr;
        double* d_bvj = nullptr;
        if (j == i) {
          d_vj = d_vi;
          d_bvj = d_bvi;
        } else if (j_cached) {
          d_vj = d_v_cache.data() + j * vvv;
          d_bvj = d_bv_cache.data() + j * vvv;
        } else {
          build_slab_gpu(j, d_v_j.data());
          check_cuda(cudaMemsetAsync(d_bv_j.data(), 0, vvv * sizeof(double), st.ctx.stream),
                     "zero d_bv_j");
          d_vj = d_v_j.data();
          d_bvj = d_bv_j.data();
        }
        for (std::size_t k = j; k < o; ++k) {
          const bool k_cached = (k < cache_slots);
          const double* d_vk = nullptr;
          double* d_bvk = nullptr;
          if (k == j) {
            d_vk = d_vj;
            d_bvk = d_bvj;
          } else if (k_cached) {
            d_vk = d_v_cache.data() + k * vvv;
            d_bvk = d_bv_cache.data() + k * vvv;
          } else {
            build_slab_gpu(k, d_v_k.data());
            check_cuda(cudaMemsetAsync(d_bv_k.data(), 0, vvv * sizeof(double), st.ctx.stream),
                       "zero d_bv_k");
            d_vk = d_v_k.data();
            d_bvk = d_bv_k.data();
          }

          t_aot::rhf_triple_vjp_Inputs vin{};
          vin.bar_e_triple = d_bar_e.data() + tri_idx;
          vin.e_ijk = d_e_ijk.data() + tri_idx;
          ++tri_idx;
          vin.eps_v = d_eps_v.data();
          vin.ovov_ij = d_ovov_oo.data() + (i * o + j) * vv;
          vin.ovov_ik = d_ovov_oo.data() + (i * o + k) * vv;
          vin.ovov_jk = d_ovov_oo.data() + (j * o + k) * vv;
          vin.t1_i = st.d_t1.data() + i * v;
          vin.t1_j = st.d_t1.data() + j * v;
          vin.t1_k = st.d_t1.data() + k * v;
          vin.t2_i = st.d_t2.data() + i * o * vv;
          vin.t2_j = st.d_t2.data() + j * o * vv;
          vin.t2_k = st.d_t2.data() + k * o * vv;
          vin.t2_ij = st.d_t2.data() + (i * o + j) * vv;
          vin.t2_ik = st.d_t2.data() + (i * o + k) * vv;
          vin.t2_ji = st.d_t2.data() + (j * o + i) * vv;
          vin.t2_jk = st.d_t2.data() + (j * o + k) * vv;
          vin.t2_ki = st.d_t2.data() + (k * o + i) * vv;
          vin.t2_kj = st.d_t2.data() + (k * o + j) * vv;
          vin.v_i = d_vi;
          vin.v_j = d_vj;
          vin.v_k = d_vk;
          vin.vo_ij = d_vo_oov.data() + (i * o + j) * ov;
          vin.vo_ik = d_vo_oov.data() + (i * o + k) * ov;
          vin.vo_ji = d_vo_oov.data() + (j * o + i) * ov;
          vin.vo_jk = d_vo_oov.data() + (j * o + k) * ov;
          vin.vo_ki = d_vo_oov.data() + (k * o + i) * ov;
          vin.vo_kj = d_vo_oov.data() + (k * o + j) * ov;

          const auto vout = t_aot::run_rhf_triple_vjp_cuda(
              o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
              st.ctx.stream, st.ctx.d_nonfinite.data());
          work_acc += vjp_work;

          k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_ijk, i, j, k,
                                                               d_bar_eo.data(), d_bar_eo.data());
          launch_axpy(d_bar_ev.data(), vout.bar_eps_v, v, st.ctx.stream);
          launch_axpy(d_bar_ovov.data() + (i * o + j) * vv, vout.bar_ovov_ij, vv, st.ctx.stream);
          launch_axpy(d_bar_ovov.data() + (i * o + k) * vv, vout.bar_ovov_ik, vv, st.ctx.stream);
          launch_axpy(d_bar_ovov.data() + (j * o + k) * vv, vout.bar_ovov_jk, vv, st.ctx.stream);
          launch_axpy(d_gt1.data() + i * v, vout.bar_t1_i, v, st.ctx.stream);
          launch_axpy(d_gt1.data() + j * v, vout.bar_t1_j, v, st.ctx.stream);
          launch_axpy(d_gt1.data() + k * v, vout.bar_t1_k, v, st.ctx.stream);
          launch_axpy(d_gt2.data() + i * o * vv, vout.bar_t2_i, o * vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + j * o * vv, vout.bar_t2_j, o * vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + k * o * vv, vout.bar_t2_k, o * vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (i * o + j) * vv, vout.bar_t2_ij, vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (i * o + k) * vv, vout.bar_t2_ik, vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (j * o + i) * vv, vout.bar_t2_ji, vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (j * o + k) * vv, vout.bar_t2_jk, vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (k * o + i) * vv, vout.bar_t2_ki, vv, st.ctx.stream);
          launch_axpy(d_gt2.data() + (k * o + j) * vv, vout.bar_t2_kj, vv, st.ctx.stream);
          launch_axpy(d_bvi, vout.bar_v_i, vvv, st.ctx.stream);
          launch_axpy(d_bvj, vout.bar_v_j, vvv, st.ctx.stream);
          launch_axpy(d_bvk, vout.bar_v_k, vvv, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (i * o + j) * ov, vout.bar_vo_ij, ov, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (i * o + k) * ov, vout.bar_vo_ik, ov, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (j * o + i) * ov, vout.bar_vo_ji, ov, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (j * o + k) * ov, vout.bar_vo_jk, ov, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (k * o + i) * ov, vout.bar_vo_ki, ov, st.ctx.stream);
          launch_axpy(d_bar_vo.data() + (k * o + j) * ov, vout.bar_vo_kj, ov, st.ctx.stream);
          if (k != j && !k_cached) pullback_slab_gpu(k, d_bv_k.data());
        }
        if (j != i && !j_cached) pullback_slab_gpu(j, d_bv_j.data());
      }
      if (!i_cached) pullback_slab_gpu(i, d_bv_i.data());
    }
  }
  for (std::size_t idx = 0; idx < cache_slots; ++idx) {
    pullback_slab_gpu(idx, d_bv_cache.data() + idx * vvv);
  }

  std::vector<double> h_gt1(ov, 0.0), h_gt2(oo * vv, 0.0);
  std::vector<double> h_bovov(oo * vv, 0.0), h_bvo(oo * ov, 0.0);
  std::vector<double> h_bbov(n_aux * ov, 0.0), h_bbvv(n_aux * vv, 0.0);
  std::vector<double> h_beo(o, 0.0), h_bev(v, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  download_into(h_gt1, d_gt1.data(), st.ctx.stream);
  download_into(h_gt2, d_gt2.data(), st.ctx.stream);
  download_into(h_bovov, d_bar_ovov.data(), st.ctx.stream);
  download_into(h_bvo, d_bar_vo.data(), st.ctx.stream);
  download_into(h_bbov, d_bar_b_ov.data(), st.ctx.stream);
  download_into(h_bbvv, d_bar_b_vv.data(), st.ctx.stream);
  download_into(h_beo, d_bar_eo.data(), st.ctx.stream);
  download_into(h_bev, d_bar_ev.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("RhfCcsdCudaEngine::eval_triples_vjp");
  sync_guard.dismiss();
  dev_sync_guard.dismiss();
  entry_sync_guard.dismiss();

  // Enforce DeviceNonfinite parity between batched and unbatched (T) VJP paths before
  // mutating caller accumulators.
  auto all_finite_vec = [](const std::vector<double>& vec) {
    return std::all_of(vec.begin(), vec.end(), [](double x) { return std::isfinite(x); });
  };
  if (!all_finite_vec(h_gt1) || !all_finite_vec(h_gt2) || !all_finite_vec(h_bovov) ||
      !all_finite_vec(h_bvo) || !all_finite_vec(h_bbov) || !all_finite_vec(h_bbvv) ||
      !all_finite_vec(h_beo) || !all_finite_vec(h_bev)) {
    throw DeviceNonfinite("RhfCcsdCudaEngine::eval_triples_vjp: non-finite device value detected");
  }

  for (std::size_t k = 0; k < ov; ++k) grad_t1_t[k] += h_gt1[k];
  for (std::size_t k = 0; k < oo * vv; ++k) grad_t2_t[k] += h_gt2[k];
  for (std::size_t k = 0; k < oo * vv; ++k) bar_ovov_oo[k] += h_bovov[k];
  for (std::size_t k = 0; k < oo * ov; ++k) bar_vo_oov[k] += h_bvo[k];
  for (std::size_t k = 0; k < n_aux * ov; ++k) bar_b_ov_t[k] += h_bbov[k];
  for (std::size_t k = 0; k < n_aux * vv; ++k) bar_b_vv_t[k] += h_bbvv[k];
  for (std::size_t i = 0; i < o; ++i) bar_fock_ri[active_occ[i] * n_ri + active_occ[i]] += h_beo[i];
  for (std::size_t a = 0; a < v; ++a)
    bar_fock_ri[(n_occ_full + a) * n_ri + (n_occ_full + a)] += h_bev[a];
}

RhfMp2F12PairsCudaOutput eval_rhf_mp2_f12_pairs_cuda(
    int device_id, const PreparedMolecularF12State& state, std::span<const double> fock_ri,
    std::span<const double> exchange_ri, const std::vector<std::size_t>& active_occ,
    std::span<const double> w_f12_occ, bool need_primal_blocks, bool run_vjp,
    MolecularF12RiCotangents* vjp_cot_out, std::size_t device_memory_budget_bytes,
    std::size_t& work_acc) {
  namespace pair_aot = generativeqc::f12::mp2_pair_cuda_generated;
  const std::size_t n_occ = active_occ.size();
  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t aux_sq = n_aux * n_aux;
  const std::size_t aux_occ_ri = n_aux * n_occ_full * n_ri;
  const bool run_primal = need_primal_blocks || !run_vjp;

  RhfMp2F12PairsCudaOutput out{};
  out.pair_energy.assign(n_occ * n_occ, 0.0);
  if (need_primal_blocks) {
    out.g.resize(n_occ * n_occ);
    out.inv_gap.resize(n_occ * n_occ);
    out.c_direct.resize(n_occ * n_occ);
    out.c_exchange.resize(n_occ * n_occ);
  }
  if (n_occ == 0) return out;

  std::size_t arena_elems = 0;
  if (run_primal) {
    arena_elems =
        std::max(pair_aot::mp2_f12_diag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux),
                 pair_aot::mp2_f12_offdiag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux));
  }
  if (run_vjp) {
    arena_elems = std::max(
        arena_elems,
        std::max(pair_aot::mp2_f12_diag_vjp_arena_elements(n_occ_full, n_vir, n_cabs, n_aux),
                 pair_aot::mp2_f12_offdiag_vjp_arena_elements(n_occ_full, n_vir, n_cabs, n_aux)));
  }

  // Enforce explicit caller device memory cap before allocating any device buffers.
  if (device_memory_budget_bytes > 0) {
    std::size_t req_elems =
        2 * ri_sq + 4 * aux_sq + 6 * n_occ * n_aux * n_ri + n_occ * n_occ_full + arena_elems;
    if (run_vjp) {
      req_elems += 2 * ri_sq + 6 * aux_occ_ri + 4 * aux_sq + n_occ * n_occ;
    }
    const std::size_t req_bytes = req_elems * sizeof(double);
    if (req_bytes > device_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "CUDA RHF MP2-F12 pair device memory budget exceeded: required " +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(device_memory_budget_bytes) + " bytes");
    }
  }

  // Keep all host H2D staging buffers alive until ctx.sync_and_check_finite
  // completes; each occupied orbital gets a disjoint selector slice so async
  // H2D transfers never race against subsequent iterations overwriting `sel_h`.
  std::vector<double> sel_h(n_occ * n_occ_full, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    sel_h[i * n_occ_full + active_occ[i]] = 1.0;
  }
  std::vector<double> w_pairs;
  if (run_vjp) {
    w_pairs.assign(n_occ * n_occ, 1.0);
    if (!w_f12_occ.empty()) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        w_pairs[i * n_occ + i] = w_f12_occ[i];
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          w_pairs[i * n_occ + j] = 0.5 * (w_f12_occ[i] + w_f12_occ[j]);
        }
      }
    }
  }

  CudaStreamContext ctx(device_id);
  // Drain ctx.stream before any device buffer calls cudaFree or any host
  // output/staging buffer (`out`, `sel_h`, `w_pairs`, caller spans) unwinds.
  struct PairDeviceBuffers {
    cudaStream_t stream{nullptr};
    CcDeviceBuffer<double> d_fock, d_exchange, d_metric_f12, d_metric_f12_sq, d_metric_f12_over_r,
        d_metric_comm;
    std::vector<CcDeviceBuffer<double>> d_fit, d_raw_coul, d_raw_f12, d_raw_f12_sq,
        d_raw_f12_over_r, d_raw_comm, d_sel;
    CcDeviceBuffer<double> d_arena;
    CcDeviceBuffer<double> d_bar_fock, d_bar_exchange, d_bar_fit_corr, d_bar_raw_coul_corr,
        d_bar_raw_f12, d_bar_raw_f12_sq, d_bar_raw_f12_over_r, d_bar_raw_comm, d_bar_metric_f12,
        d_bar_metric_f12_sq, d_bar_metric_f12_over_r, d_bar_metric_comm, d_bar_w;
    explicit PairDeviceBuffers(cudaStream_t s, std::size_t n)
        : stream(s),
          d_fit(n),
          d_raw_coul(n),
          d_raw_f12(n),
          d_raw_f12_sq(n),
          d_raw_f12_over_r(n),
          d_raw_comm(n),
          d_sel(n) {}
    ~PairDeviceBuffers() noexcept {
      if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
      }
    }
  };
  PairDeviceBuffers dev(ctx.stream, n_occ);
  auto& d_fock = dev.d_fock;
  auto& d_exchange = dev.d_exchange;
  auto& d_metric_f12 = dev.d_metric_f12;
  auto& d_metric_f12_sq = dev.d_metric_f12_sq;
  auto& d_metric_f12_over_r = dev.d_metric_f12_over_r;
  auto& d_metric_comm = dev.d_metric_comm;
  auto& d_fit = dev.d_fit;
  auto& d_raw_coul = dev.d_raw_coul;
  auto& d_raw_f12 = dev.d_raw_f12;
  auto& d_raw_f12_sq = dev.d_raw_f12_sq;
  auto& d_raw_f12_over_r = dev.d_raw_f12_over_r;
  auto& d_raw_comm = dev.d_raw_comm;
  auto& d_sel = dev.d_sel;
  auto& d_arena = dev.d_arena;
  auto& d_bar_fock = dev.d_bar_fock;
  auto& d_bar_exchange = dev.d_bar_exchange;
  auto& d_bar_fit_corr = dev.d_bar_fit_corr;
  auto& d_bar_raw_coul_corr = dev.d_bar_raw_coul_corr;
  auto& d_bar_raw_f12 = dev.d_bar_raw_f12;
  auto& d_bar_raw_f12_sq = dev.d_bar_raw_f12_sq;
  auto& d_bar_raw_f12_over_r = dev.d_bar_raw_f12_over_r;
  auto& d_bar_raw_comm = dev.d_bar_raw_comm;
  auto& d_bar_metric_f12 = dev.d_bar_metric_f12;
  auto& d_bar_metric_f12_sq = dev.d_bar_metric_f12_sq;
  auto& d_bar_metric_f12_over_r = dev.d_bar_metric_f12_over_r;
  auto& d_bar_metric_comm = dev.d_bar_metric_comm;
  auto& d_bar_w = dev.d_bar_w;

  d_fock = upload_span(fock_ri, ctx.stream);
  d_exchange = upload_span(exchange_ri, ctx.stream);
  d_metric_f12 = upload_span(state.metric_f12, ctx.stream);
  d_metric_f12_sq = upload_span(state.metric_f12_squared, ctx.stream);
  d_metric_f12_over_r = upload_span(state.metric_f12_over_coulomb, ctx.stream);
  d_metric_comm = upload_span(state.metric_double_commutator, ctx.stream);

  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_full = active_occ[i];
    d_fit[i] = upload_span(state.fit_by_occ[i_full], ctx.stream);
    d_raw_coul[i] = upload_span(state.raw_coulomb_by_occ[i_full], ctx.stream);
    d_raw_f12[i] = upload_span(state.raw_f12_by_occ[i_full], ctx.stream);
    d_raw_f12_sq[i] = upload_span(state.raw_f12_squared_by_occ[i_full], ctx.stream);
    d_raw_f12_over_r[i] = upload_span(state.raw_f12_over_coulomb_by_occ[i_full], ctx.stream);
    d_raw_comm[i] = upload_span(state.raw_double_commutator_by_occ[i_full], ctx.stream);
    d_sel[i] =
        upload_span(std::span<const double>(sel_h.data() + i * n_occ_full, n_occ_full), ctx.stream);
  }

  d_arena = CcDeviceBuffer<double>(arena_elems);

  // Device-resident cotangent accumulators (zero per-pair VJP D2H).
  if (run_vjp) {
    d_bar_fock = make_zero_buf(ri_sq, ctx.stream);
    d_bar_exchange = make_zero_buf(ri_sq, ctx.stream);
    d_bar_fit_corr = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_coul_corr = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12 = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12_sq = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_f12_over_r = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_raw_comm = make_zero_buf(aux_occ_ri, ctx.stream);
    d_bar_metric_f12 = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_f12_sq = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_f12_over_r = make_zero_buf(aux_sq, ctx.stream);
    d_bar_metric_comm = make_zero_buf(aux_sq, ctx.stream);
    d_bar_w = upload_span(w_pairs, ctx.stream);
  }

  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_full = active_occ[i];
    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = d_exchange.data();
    din.fit_i = d_fit[i].data();
    din.fock = d_fock.data();
    din.metric_double_commutator = d_metric_comm.data();
    din.metric_f12 = d_metric_f12.data();
    din.metric_f12_over_coulomb = d_metric_f12_over_r.data();
    din.metric_f12_squared = d_metric_f12_sq.data();
    din.raw_coulomb_i = d_raw_coul[i].data();
    din.raw_double_commutator_i = d_raw_comm[i].data();
    din.raw_f12_i = d_raw_f12[i].data();
    din.raw_f12_over_coulomb_i = d_raw_f12_over_r[i].data();
    din.raw_f12_squared_i = d_raw_f12_sq[i].data();
    din.select_i = d_sel[i].data();

    if (run_primal) {
      const auto dout = pair_aot::run_mp2_f12_diag_cuda(
          n_occ_full, n_vir, n_cabs, n_aux, din, d_arena.data(), d_arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
      work_acc += pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
      download_into(std::span<double>(&out.pair_energy[i * n_occ + i], 1), dout.pair_energy,
                    ctx.stream);
      if (need_primal_blocks) {
        out.g[i * n_occ + i].resize(vv);
        out.inv_gap[i * n_occ + i].resize(vv);
        out.c_direct[i * n_occ + i].resize(vv);
        download_into(out.g[i * n_occ + i], dout.g, ctx.stream);
        download_into(out.inv_gap[i * n_occ + i], dout.inverse_gap, ctx.stream);
        download_into(out.c_direct[i * n_occ + i], dout.c_direct, ctx.stream);
      }
    }

    if (run_vjp) {
      pair_aot::mp2_f12_diag_vjp_Inputs dv{};
      dv.bar_pair_energy = d_bar_w.data() + i * n_occ + i;
      dv.exchange = din.exchange;
      dv.fit_i = din.fit_i;
      dv.fock = din.fock;
      dv.metric_double_commutator = din.metric_double_commutator;
      dv.metric_f12 = din.metric_f12;
      dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
      dv.metric_f12_squared = din.metric_f12_squared;
      dv.raw_coulomb_i = din.raw_coulomb_i;
      dv.raw_double_commutator_i = din.raw_double_commutator_i;
      dv.raw_f12_i = din.raw_f12_i;
      dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
      dv.raw_f12_squared_i = din.raw_f12_squared_i;
      dv.select_i = din.select_i;
      const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cuda(
          n_occ_full, n_vir, n_cabs, n_aux, dv, d_arena.data(), d_arena.size(),
          ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
      work_acc += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
      launch_axpy(d_bar_fock.data(), dvo.bar_fock, ri_sq, ctx.stream);
      launch_axpy(d_bar_exchange.data(), dvo.bar_exchange, ri_sq, ctx.stream);
      launch_accum_occ_slice(d_bar_fit_corr.data(), dvo.bar_fit_i, n_aux, n_occ_full, n_ri, i_full,
                             ctx.stream);
      launch_accum_occ_slice(d_bar_raw_coul_corr.data(), dvo.bar_raw_coulomb_i, n_aux, n_occ_full,
                             n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12.data(), dvo.bar_raw_f12_i, n_aux, n_occ_full, n_ri,
                             i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12_sq.data(), dvo.bar_raw_f12_squared_i, n_aux, n_occ_full,
                             n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), dvo.bar_raw_f12_over_coulomb_i, n_aux,
                             n_occ_full, n_ri, i_full, ctx.stream);
      launch_accum_occ_slice(d_bar_raw_comm.data(), dvo.bar_raw_double_commutator_i, n_aux,
                             n_occ_full, n_ri, i_full, ctx.stream);
      launch_axpy(d_bar_metric_f12.data(), dvo.bar_metric_f12, aux_sq, ctx.stream);
      launch_axpy(d_bar_metric_f12_sq.data(), dvo.bar_metric_f12_squared, aux_sq, ctx.stream);
      launch_axpy(d_bar_metric_f12_over_r.data(), dvo.bar_metric_f12_over_coulomb, aux_sq,
                  ctx.stream);
      launch_axpy(d_bar_metric_comm.data(), dvo.bar_metric_double_commutator, aux_sq, ctx.stream);
    }

    for (std::size_t j = i + 1; j < n_occ; ++j) {
      const std::size_t j_full = active_occ[j];
      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = d_exchange.data();
      oin.fit_i = d_fit[i].data();
      oin.fit_j = d_fit[j].data();
      oin.fock = d_fock.data();
      oin.metric_double_commutator = d_metric_comm.data();
      oin.metric_f12 = d_metric_f12.data();
      oin.metric_f12_over_coulomb = d_metric_f12_over_r.data();
      oin.metric_f12_squared = d_metric_f12_sq.data();
      oin.raw_coulomb_j = d_raw_coul[j].data();
      oin.raw_double_commutator_i = d_raw_comm[i].data();
      oin.raw_double_commutator_j = d_raw_comm[j].data();
      oin.raw_f12_i = d_raw_f12[i].data();
      oin.raw_f12_j = d_raw_f12[j].data();
      oin.raw_f12_over_coulomb_i = d_raw_f12_over_r[i].data();
      oin.raw_f12_over_coulomb_j = d_raw_f12_over_r[j].data();
      oin.raw_f12_squared_i = d_raw_f12_sq[i].data();
      oin.raw_f12_squared_j = d_raw_f12_sq[j].data();
      oin.select_i = d_sel[i].data();
      oin.select_j = d_sel[j].data();

      if (run_primal) {
        const auto oout = pair_aot::run_mp2_f12_offdiag_cuda(
            n_occ_full, n_vir, n_cabs, n_aux, oin, d_arena.data(), d_arena.size(),
            ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
        work_acc += pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
        download_into(std::span<double>(&out.pair_energy[i * n_occ + j], 1), oout.pair_energy,
                      ctx.stream);
        if (need_primal_blocks) {
          out.g[i * n_occ + j].resize(vv);
          out.inv_gap[i * n_occ + j].resize(vv);
          out.c_direct[i * n_occ + j].resize(vv);
          out.c_exchange[i * n_occ + j].resize(vv);
          download_into(out.g[i * n_occ + j], oout.g, ctx.stream);
          download_into(out.inv_gap[i * n_occ + j], oout.inverse_gap, ctx.stream);
          download_into(out.c_direct[i * n_occ + j], oout.c_direct, ctx.stream);
          download_into(out.c_exchange[i * n_occ + j], oout.c_exchange, ctx.stream);
        }
      }

      if (run_vjp) {
        pair_aot::mp2_f12_offdiag_vjp_Inputs ov{};
        ov.bar_pair_energy = d_bar_w.data() + i * n_occ + j;
        ov.exchange = oin.exchange;
        ov.fit_i = oin.fit_i;
        ov.fit_j = oin.fit_j;
        ov.fock = oin.fock;
        ov.metric_double_commutator = oin.metric_double_commutator;
        ov.metric_f12 = oin.metric_f12;
        ov.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
        ov.metric_f12_squared = oin.metric_f12_squared;
        ov.raw_coulomb_j = oin.raw_coulomb_j;
        ov.raw_double_commutator_i = oin.raw_double_commutator_i;
        ov.raw_double_commutator_j = oin.raw_double_commutator_j;
        ov.raw_f12_i = oin.raw_f12_i;
        ov.raw_f12_j = oin.raw_f12_j;
        ov.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
        ov.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
        ov.raw_f12_squared_i = oin.raw_f12_squared_i;
        ov.raw_f12_squared_j = oin.raw_f12_squared_j;
        ov.select_i = oin.select_i;
        ov.select_j = oin.select_j;
        const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cuda(
            n_occ_full, n_vir, n_cabs, n_aux, ov, d_arena.data(), d_arena.size(),
            ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
        work_acc +=
            pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
        launch_axpy(d_bar_fock.data(), ovo.bar_fock, ri_sq, ctx.stream);
        launch_axpy(d_bar_exchange.data(), ovo.bar_exchange, ri_sq, ctx.stream);
        launch_accum_occ_slice(d_bar_fit_corr.data(), ovo.bar_fit_i, n_aux, n_occ_full, n_ri,
                               i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_fit_corr.data(), ovo.bar_fit_j, n_aux, n_occ_full, n_ri,
                               j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_coul_corr.data(), ovo.bar_raw_coulomb_j, n_aux, n_occ_full,
                               n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12.data(), ovo.bar_raw_f12_i, n_aux, n_occ_full, n_ri,
                               i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12.data(), ovo.bar_raw_f12_j, n_aux, n_occ_full, n_ri,
                               j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_sq.data(), ovo.bar_raw_f12_squared_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_sq.data(), ovo.bar_raw_f12_squared_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), ovo.bar_raw_f12_over_coulomb_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_f12_over_r.data(), ovo.bar_raw_f12_over_coulomb_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_comm.data(), ovo.bar_raw_double_commutator_i, n_aux,
                               n_occ_full, n_ri, i_full, ctx.stream);
        launch_accum_occ_slice(d_bar_raw_comm.data(), ovo.bar_raw_double_commutator_j, n_aux,
                               n_occ_full, n_ri, j_full, ctx.stream);
        launch_axpy(d_bar_metric_f12.data(), ovo.bar_metric_f12, aux_sq, ctx.stream);
        launch_axpy(d_bar_metric_f12_sq.data(), ovo.bar_metric_f12_squared, aux_sq, ctx.stream);
        launch_axpy(d_bar_metric_f12_over_r.data(), ovo.bar_metric_f12_over_coulomb, aux_sq,
                    ctx.stream);
        launch_axpy(d_bar_metric_comm.data(), ovo.bar_metric_double_commutator, aux_sq, ctx.stream);
      }
    }
  }

  if (run_vjp && vjp_cot_out != nullptr) {
    std::vector<double> h_bfock(ri_sq), h_bexch(ri_sq), h_bfit(aux_occ_ri), h_brc(aux_occ_ri),
        h_brf(aux_occ_ri), h_brfsq(aux_occ_ri), h_brfr(aux_occ_ri), h_brcm(aux_occ_ri),
        h_bmf(aux_sq), h_bmfsq(aux_sq), h_bmfr(aux_sq), h_bmcm(aux_sq);
    StreamSyncOnUnwind sync_guard(ctx.stream);
    download_into(h_bfock, d_bar_fock.data(), ctx.stream);
    download_into(h_bexch, d_bar_exchange.data(), ctx.stream);
    download_into(h_bfit, d_bar_fit_corr.data(), ctx.stream);
    download_into(h_brc, d_bar_raw_coul_corr.data(), ctx.stream);
    download_into(h_brf, d_bar_raw_f12.data(), ctx.stream);
    download_into(h_brfsq, d_bar_raw_f12_sq.data(), ctx.stream);
    download_into(h_brfr, d_bar_raw_f12_over_r.data(), ctx.stream);
    download_into(h_brcm, d_bar_raw_comm.data(), ctx.stream);
    download_into(h_bmf, d_bar_metric_f12.data(), ctx.stream);
    download_into(h_bmfsq, d_bar_metric_f12_sq.data(), ctx.stream);
    download_into(h_bmfr, d_bar_metric_f12_over_r.data(), ctx.stream);
    download_into(h_bmcm, d_bar_metric_comm.data(), ctx.stream);
    ctx.sync_and_check_finite("eval_rhf_mp2_f12_pairs_cuda(vjp)");
    sync_guard.dismiss();
    auto accum = [](std::vector<double>& dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    accum(vjp_cot_out->bar_fock, h_bfock);
    accum(vjp_cot_out->bar_exchange, h_bexch);
    accum(vjp_cot_out->bar_fit_corr, h_bfit);
    accum(vjp_cot_out->bar_raw_coul_corr, h_brc);
    accum(vjp_cot_out->bar_raw_f12, h_brf);
    accum(vjp_cot_out->bar_raw_f12_sq, h_brfsq);
    accum(vjp_cot_out->bar_raw_f12_over_r, h_brfr);
    accum(vjp_cot_out->bar_raw_comm, h_brcm);
    accum(vjp_cot_out->bar_metric_f12, h_bmf);
    accum(vjp_cot_out->bar_metric_f12_sq, h_bmfsq);
    accum(vjp_cot_out->bar_metric_f12_over_r, h_bmfr);
    accum(vjp_cot_out->bar_metric_comm, h_bmcm);
  } else {
    ctx.sync_and_check_finite("eval_rhf_mp2_f12_pairs_cuda");
  }
  return out;
}

namespace {

// Permute [blk, dim1, dim2] -> [dim1, blk, dim2]
__global__ void k_perm_p_u_r_to_u_p_r(const double* __restrict__ src, double* __restrict__ dst,
                                      std::size_t blk, std::size_t dim1, std::size_t dim2) {
  const std::size_t total = blk * dim1 * dim2;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= total) return;
  const std::size_t r = idx % dim2;
  const std::size_t rem = idx / dim2;
  const std::size_t u = rem % dim1;
  const std::size_t p = rem / dim1;
  dst[(u * blk + p) * dim2 + r] = src[idx];
}

// Inverse permute [dim1, blk, dim2] -> [blk, dim1, dim2]
__global__ void k_unperm_u_p_r_to_p_u_r(const double* __restrict__ src, double* __restrict__ dst,
                                        std::size_t blk, std::size_t dim1, std::size_t dim2) {
  const std::size_t total = blk * dim1 * dim2;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= total) return;
  const std::size_t r = idx % dim2;
  const std::size_t rem = idx / dim2;
  const std::size_t u = rem % dim1;
  const std::size_t p = rem / dim1;
  dst[idx] = src[(u * blk + p) * dim2 + r];
}

inline void launch_perm_p_u_r(const double* src, double* dst, std::size_t blk, std::size_t dim1,
                              std::size_t dim2, cudaStream_t stream) {
  const std::size_t total = blk * dim1 * dim2;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_perm_p_u_r_to_u_p_r<<<blocks, kThreads, 0, stream>>>(src, dst, blk, dim1, dim2);
  check_cuda(cudaGetLastError(), "k_perm_p_u_r_to_u_p_r");
}

inline void launch_unperm_u_p_r(const double* src, double* dst, std::size_t blk, std::size_t dim1,
                                std::size_t dim2, cudaStream_t stream) {
  const std::size_t total = blk * dim1 * dim2;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_unperm_u_p_r_to_p_u_r<<<blocks, kThreads, 0, stream>>>(src, dst, blk, dim1, dim2);
  check_cuda(cudaGetLastError(), "k_unperm_u_p_r_to_p_u_r");
}

// IEEE-754 double-double compensated row-major GEMM:
//   C = beta * C + alpha * op(A) * op(B)
// Uses explicit rounding intrinsics (__dadd_rn, __dmul_rn, __fma_rn) so NVCC cannot
// contract away Knuth TwoSum / Dekker TwoProd error terms.
__device__ __forceinline__ void dd_fma_fast_dev(double& hi, double& lo, double a, double b) {
  const double p = __dmul_rn(a, b);
  const double e = __fma_rn(a, b, -p);
  const double s = __dadd_rn(hi, p);
  const double v = __dsub_rn(s, hi);
  const double q = __dadd_rn(__dsub_rn(hi, __dsub_rn(s, v)), __dsub_rn(p, v));
  hi = s;
  lo = __dadd_rn(lo, __dadd_rn(e, q));
}

__device__ __forceinline__ void dd_renorm_dev(double& hi, double& lo) {
  const double nh = __dadd_rn(hi, lo);
  lo = __dadd_rn(__dsub_rn(hi, nh), lo);
  hi = nh;
}

template <int TILE = 16>
__global__ void k_cuda_row_gemm_dd(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                                   std::size_t k, double alpha, const double* __restrict__ a,
                                   std::size_t lda, const double* __restrict__ b, std::size_t ldb,
                                   double beta, double* __restrict__ c, std::size_t ldc) {
  __shared__ double as[32][17];
  __shared__ double bs[16][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * 32 + ty;
  const std::size_t row1 = row0 + 16;
  const std::size_t col0 = static_cast<std::size_t>(blockIdx.x) * 32 + tx;
  const std::size_t col1 = col0 + 16;

  double hi00 = 0.0, lo00 = 0.0, hi01 = 0.0, lo01 = 0.0;
  double hi10 = 0.0, lo10 = 0.0, hi11 = 0.0, lo11 = 0.0;
  for (std::size_t k0 = 0; k0 < k; k0 += 16) {
    const std::size_t ak = k0 + tx;
    const std::size_t bk = k0 + ty;
    as[ty][tx] = (row0 < m && ak < k) ? (trans_a ? a[ak * lda + row0] : a[row0 * lda + ak]) : 0.0;
    as[ty + 16][tx] =
        (row1 < m && ak < k) ? (trans_a ? a[ak * lda + row1] : a[row1 * lda + ak]) : 0.0;
    bs[ty][tx] = (bk < k && col0 < n) ? (trans_b ? b[col0 * ldb + bk] : b[bk * ldb + col0]) : 0.0;
    bs[ty][tx + 16] =
        (bk < k && col1 < n) ? (trans_b ? b[col1 * ldb + bk] : b[bk * ldb + col1]) : 0.0;
    __syncthreads();
    const int klen = static_cast<int>((k0 + 16 <= k) ? 16 : (k - k0));
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      if (kk >= klen) break;
      const double a0 = as[ty][kk];
      const double a1 = as[ty + 16][kk];
      const double b0 = bs[kk][tx];
      const double b1 = bs[kk][tx + 16];
      dd_fma_fast_dev(hi00, lo00, a0, b0);
      dd_fma_fast_dev(hi01, lo01, a0, b1);
      dd_fma_fast_dev(hi10, lo10, a1, b0);
      dd_fma_fast_dev(hi11, lo11, a1, b1);
    }
    dd_renorm_dev(hi00, lo00);
    dd_renorm_dev(hi01, lo01);
    dd_renorm_dev(hi10, lo10);
    dd_renorm_dev(hi11, lo11);
    __syncthreads();
  }
  auto store = [&](std::size_t r, std::size_t col, double hi, double lo) {
    if (r < m && col < n) {
      const double val = alpha * __dadd_rn(hi, lo);
      c[r * ldc + col] = (beta == 0.0) ? val : __fma_rn(beta, c[r * ldc + col], val);
    }
  };
  store(row0, col0, hi00, lo00);
  store(row0, col1, hi01, lo01);
  store(row1, col0, hi10, lo10);
  store(row1, col1, hi11, lo11);
}

inline void launch_row_gemm_maybe_dd(cublasHandle_t handle, cudaStream_t stream, bool use_dd,
                                     bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                                     std::size_t k, double alpha, const double* a, std::size_t lda,
                                     const double* b, std::size_t ldb, double beta, double* c,
                                     std::size_t ldc, const char* what) {
  if (m == 0 || n == 0) return;
  if (!use_dd) {
    cc_col_gemm(handle, trans_b, trans_a, static_cast<int>(n), static_cast<int>(m),
                static_cast<int>(k), alpha, b, static_cast<int>(ldb), a, static_cast<int>(lda),
                beta, c, static_cast<int>(ldc), what);
    return;
  }
  dim3 block(16, 16);
  dim3 grid(static_cast<unsigned int>((n + 31) / 32), static_cast<unsigned int>((m + 31) / 32));
  k_cuda_row_gemm_dd<16>
      <<<grid, block, 0, stream>>>(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  check_cuda(cudaGetLastError(), what);
}

}  // namespace

struct ProjectedVBlockCudaEvaluator::Impl {
  CudaStreamContext ctx;
  std::size_t n_aux{0};
  std::size_t n_mo_l{0};
  std::size_t n_mo_r{0};
  std::size_t p_tile{0};
  bool resident{false};
  bool ok{false};
  std::span<const double> h_b_left;
  std::span<const double> h_b_right;

  CcDeviceBuffer<double> d_b_left_raw;
  CcDeviceBuffer<double> d_b_left_perm;
  CcDeviceBuffer<double> d_b_right;
  CcDeviceBuffer<double> d_t;
  CcDeviceBuffer<double> d_t_perm;
  CcDeviceBuffer<double> d_gem;
  CcDeviceBuffer<double> d_v;
  // Lazily allocated on first pullback call
  CcDeviceBuffer<double> d_w;
  CcDeviceBuffer<double> d_bar_t;
  CcDeviceBuffer<double> d_bar_t_perm;
  CcDeviceBuffer<double> d_bar_gem;
  CcDeviceBuffer<double> d_bar_b_left_perm;
  CcDeviceBuffer<double> d_bar_b_right;
  bool bar_b_initialized{false};

  Impl(int device_id, std::size_t n_aux_in, std::size_t n_mo_l_in, std::size_t n_mo_r_in,
       std::span<const double> b_left_in, std::span<const double> b_right_in,
       std::size_t device_memory_budget_bytes)
      : ctx(device_id),
        n_aux(n_aux_in),
        n_mo_l(n_mo_l_in),
        n_mo_r(n_mo_r_in),
        h_b_left(b_left_in),
        h_b_right(b_right_in) {
    if (n_aux == 0 || n_mo_l == 0 || n_mo_r == 0) return;
    // Per auxiliary function: b_left_perm (ll) + b_right (rr) + t (rl) + t_perm (rl)
    // plus reverse buffers (bar_t, bar_t_perm, bar_b_left_perm, bar_b_right) <= 6 * max_sq.
    const std::size_t ll = n_mo_l * n_mo_l;
    const std::size_t rr = n_mo_r * n_mo_r;
    const std::size_t lr = n_mo_l * n_mo_r;
    const std::size_t elems_per_p = 2 * ll + 2 * rr + 4 * lr;
    std::size_t cap_bytes = 256ULL << 20;
    {
      std::size_t free_bytes = 0, total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        cap_bytes = std::clamp<std::size_t>(free_bytes / 4, 256ULL << 20, 4096ULL << 20);
      }
    }
    if (device_memory_budget_bytes > 0) {
      cap_bytes = std::min(cap_bytes, device_memory_budget_bytes / 4);
    }
    const std::size_t cap_elems = cap_bytes / sizeof(double);
    if (cap_elems < elems_per_p + 4 * lr) {
      ok = false;
      return;
    }
    p_tile = std::min(n_aux, std::max<std::size_t>(1, (cap_elems - 4 * lr) / elems_per_p));
    resident = (p_tile == n_aux);

    d_b_left_raw.ensure_capacity(p_tile * ll);
    d_b_left_perm.ensure_capacity(p_tile * ll);
    d_b_right.ensure_capacity(p_tile * rr);
    d_t.ensure_capacity(p_tile * lr);
    d_t_perm.ensure_capacity(p_tile * lr);
    d_gem.ensure_capacity(lr);
    d_v.ensure_capacity(lr);

    if (resident) {
      StreamSyncOnUnwind ctor_guard(ctx.stream);
      load_tile(0, n_aux);
      check_cuda(cudaStreamSynchronize(ctx.stream), "ProjectedVBlock resident upload sync");
      ctor_guard.dismiss();
    }
    ok = true;
  }

  void load_tile(std::size_t p0, std::size_t blk) {
    const std::size_t ll = n_mo_l * n_mo_l;
    const std::size_t rr = n_mo_r * n_mo_r;
    check_cuda(cudaMemcpyAsync(d_b_left_raw.data(), h_b_left.data() + p0 * ll,
                               blk * ll * sizeof(double), cudaMemcpyHostToDevice, ctx.stream),
               "ProjectedVBlock load b_left");
    launch_perm_p_u_r(d_b_left_raw.data(), d_b_left_perm.data(), blk, n_mo_l, n_mo_l, ctx.stream);
    check_cuda(cudaMemcpyAsync(d_b_right.data(), h_b_right.data() + p0 * rr,
                               blk * rr * sizeof(double), cudaMemcpyHostToDevice, ctx.stream),
               "ProjectedVBlock load b_right");
  }

  void ensure_pullback_buffers() {
    if (bar_b_initialized) return;
    const std::size_t ll = n_mo_l * n_mo_l;
    const std::size_t rr = n_mo_r * n_mo_r;
    const std::size_t lr = n_mo_l * n_mo_r;
    d_w.ensure_capacity(lr);
    d_bar_t.ensure_capacity(p_tile * lr);
    d_bar_t_perm.ensure_capacity(p_tile * lr);
    d_bar_gem.ensure_capacity(lr);
    d_bar_b_left_perm.ensure_capacity(p_tile * ll);
    d_bar_b_right.ensure_capacity(p_tile * rr);
    if (resident) {
      check_cuda(
          cudaMemsetAsync(d_bar_b_left_perm.data(), 0, n_aux * ll * sizeof(double), ctx.stream),
          "ProjectedVBlock zero bar_b_left_perm");
      check_cuda(cudaMemsetAsync(d_bar_b_right.data(), 0, n_aux * rr * sizeof(double), ctx.stream),
                 "ProjectedVBlock zero bar_b_right");
    }
    bar_b_initialized = true;
  }

  ~Impl() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
  }
};

ProjectedVBlockCudaEvaluator::ProjectedVBlockCudaEvaluator(int device_id, std::size_t n_aux,
                                                           std::size_t n_mo_l, std::size_t n_mo_r,
                                                           std::span<const double> b_left,
                                                           std::span<const double> b_right,
                                                           std::size_t device_memory_budget_bytes)
    : impl_(std::make_unique<Impl>(device_id, n_aux, n_mo_l, n_mo_r, b_left, b_right,
                                   device_memory_budget_bytes)) {}

ProjectedVBlockCudaEvaluator::~ProjectedVBlockCudaEvaluator() noexcept = default;

bool ProjectedVBlockCudaEvaluator::usable() const noexcept { return impl_ && impl_->ok; }

void ProjectedVBlockCudaEvaluator::eval_full(std::span<const double> gem_obs,
                                             std::span<const double> fg_obs,
                                             std::vector<double>& v_full_out,
                                             std::size_t& work_acc) {
  auto& st = *impl_;
  const std::size_t nl = st.n_mo_l;
  const std::size_t nr = st.n_mo_r;
  const std::size_t lr = nl * nr;
  v_full_out.resize(lr);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  check_cuda(cudaMemcpyAsync(st.d_gem.data(), gem_obs.data(), lr * sizeof(double),
                             cudaMemcpyHostToDevice, st.ctx.stream),
             "ProjectedVBlock H2D gem_obs");
  check_cuda(cudaMemcpyAsync(st.d_v.data(), fg_obs.data(), lr * sizeof(double),
                             cudaMemcpyHostToDevice, st.ctx.stream),
             "ProjectedVBlock H2D fg_obs");

  for (std::size_t p0 = 0; p0 < st.n_aux; p0 += st.p_tile) {
    const std::size_t blk = std::min(st.p_tile, st.n_aux - p0);
    if (!st.resident) st.load_tile(p0, blk);

    // T[p, v, r] = sum_s b_right[p, v, s] * gem_obs[r, s]
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(nl),
                static_cast<int>(blk * nr), static_cast<int>(nr), 1.0, st.d_gem.data(),
                static_cast<int>(nr), st.d_b_right.data(), static_cast<int>(nr), 0.0, st.d_t.data(),
                static_cast<int>(nl), "ProjectedVBlock fwd T");
    launch_perm_p_u_r(st.d_t.data(), st.d_t_perm.data(), blk, nr, nl, st.ctx.stream);

    // V[u, v] -= sum_{p, r} b_left_perm[u, p, r] * t_perm[v, p, r]
    const int k_pr = static_cast<int>(blk * nl);
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(nr), static_cast<int>(nl),
                k_pr, -1.0, st.d_t_perm.data(), k_pr, st.d_b_left_perm.data(), k_pr, 1.0,
                st.d_v.data(), static_cast<int>(nr), "ProjectedVBlock fwd V");
  }

  check_cuda(cudaMemcpyAsync(v_full_out.data(), st.d_v.data(), lr * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "ProjectedVBlock D2H V");
  st.ctx.sync_and_check_finite("ProjectedVBlockCudaEvaluator::eval_full");
  sync_guard.dismiss();
  work_acc += st.n_aux * (nl * nr * nr + nl * nr * nl);
}

void ProjectedVBlockCudaEvaluator::pullback_full(std::span<const double> gem_obs,
                                                 std::span<const double> bar_v_full,
                                                 std::span<double> bar_gem_obs_acc,
                                                 std::span<double> bar_fg_obs_acc,
                                                 std::span<double> bar_b_left_host_acc,
                                                 std::span<double> bar_b_right_host_acc,
                                                 std::size_t& work_acc) {
  auto& st = *impl_;
  st.ensure_pullback_buffers();
  const std::size_t nl = st.n_mo_l;
  const std::size_t nr = st.n_mo_r;
  const std::size_t ll = nl * nl;
  const std::size_t rr = nr * nr;
  const std::size_t lr = nl * nr;

  for (std::size_t k = 0; k < lr; ++k) {
    bar_fg_obs_acc[k] += bar_v_full[k];
  }

  std::vector<double> h_tile_bl;
  std::vector<double> h_tile_br;
  std::vector<double> h_bar_gem(lr, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  check_cuda(cudaMemcpyAsync(st.d_gem.data(), gem_obs.data(), lr * sizeof(double),
                             cudaMemcpyHostToDevice, st.ctx.stream),
             "ProjectedVBlock rev H2D gem");
  check_cuda(cudaMemcpyAsync(st.d_w.data(), bar_v_full.data(), lr * sizeof(double),
                             cudaMemcpyHostToDevice, st.ctx.stream),
             "ProjectedVBlock rev H2D bar_v");

  for (std::size_t p0 = 0; p0 < st.n_aux; p0 += st.p_tile) {
    const std::size_t blk = std::min(st.p_tile, st.n_aux - p0);
    if (!st.resident) st.load_tile(p0, blk);

    // 1. Recompute T[p, v, r] and T_perm[v, p, r]
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(nl),
                static_cast<int>(blk * nr), static_cast<int>(nr), 1.0, st.d_gem.data(),
                static_cast<int>(nr), st.d_b_right.data(), static_cast<int>(nr), 0.0, st.d_t.data(),
                static_cast<int>(nl), "ProjectedVBlock rev T");
    launch_perm_p_u_r(st.d_t.data(), st.d_t_perm.data(), blk, nr, nl, st.ctx.stream);

    const int k_pr = static_cast<int>(blk * nl);
    const double beta_b = st.resident ? 1.0 : 0.0;

    // 2. bar_b_left_perm[u, pr] += -sum_v bar_V[u, v] * T_perm[v, pr]
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, k_pr, static_cast<int>(nl),
                static_cast<int>(nr), -1.0, st.d_t_perm.data(), k_pr, st.d_w.data(),
                static_cast<int>(nr), beta_b, st.d_bar_b_left_perm.data(), k_pr,
                "ProjectedVBlock rev bar_b_left");

    // 3. bar_T_perm[v, pr] = -sum_u bar_V[u, v] * b_left_perm[u, pr]
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, k_pr, static_cast<int>(nr),
                static_cast<int>(nl), -1.0, st.d_b_left_perm.data(), k_pr, st.d_w.data(),
                static_cast<int>(nr), 0.0, st.d_bar_t_perm.data(), k_pr,
                "ProjectedVBlock rev bar_T_perm");

    // 4. Unpermute bar_T_perm[v, p, r] -> bar_T[p, v, r]
    launch_unperm_u_p_r(st.d_bar_t_perm.data(), st.d_bar_t.data(), blk, nr, nl, st.ctx.stream);

    // 5. bar_gem[r, s] += sum_{p, v} bar_T[p, v, r] * b_right[p, v, s]
    const double beta_gem = (p0 == 0) ? 0.0 : 1.0;
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(nr), static_cast<int>(nl),
                static_cast<int>(blk * nr), 1.0, st.d_b_right.data(), static_cast<int>(nr),
                st.d_bar_t.data(), static_cast<int>(nl), beta_gem, st.d_bar_gem.data(),
                static_cast<int>(nr), "ProjectedVBlock rev bar_gem");

    // 6. bar_b_right[p, v, s] += sum_r bar_T[p, v, r] * gem[r, s]
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(nr),
                static_cast<int>(blk * nr), static_cast<int>(nl), 1.0, st.d_gem.data(),
                static_cast<int>(nr), st.d_bar_t.data(), static_cast<int>(nl), beta_b,
                st.d_bar_b_right.data(), static_cast<int>(nr), "ProjectedVBlock rev bar_b_right");

    if (!st.resident) {
      launch_unperm_u_p_r(st.d_bar_b_left_perm.data(), st.d_b_left_raw.data(), blk, nl, nl,
                          st.ctx.stream);
      h_tile_bl.resize(blk * ll);
      h_tile_br.resize(blk * rr);
      check_cuda(cudaMemcpyAsync(h_tile_bl.data(), st.d_b_left_raw.data(),
                                 blk * ll * sizeof(double), cudaMemcpyDeviceToHost, st.ctx.stream),
                 "ProjectedVBlock rev tile D2H bl");
      check_cuda(cudaMemcpyAsync(h_tile_br.data(), st.d_bar_b_right.data(),
                                 blk * rr * sizeof(double), cudaMemcpyDeviceToHost, st.ctx.stream),
                 "ProjectedVBlock rev tile D2H br");
      st.ctx.sync_and_check_finite("ProjectedVBlockCudaEvaluator::pullback_full(tile)");
      for (std::size_t k = 0; k < blk * ll; ++k) {
        bar_b_left_host_acc[p0 * ll + k] += h_tile_bl[k];
      }
      for (std::size_t k = 0; k < blk * rr; ++k) {
        bar_b_right_host_acc[p0 * rr + k] += h_tile_br[k];
      }
    }
  }

  check_cuda(cudaMemcpyAsync(h_bar_gem.data(), st.d_bar_gem.data(), lr * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "ProjectedVBlock rev D2H bar_gem");
  st.ctx.sync_and_check_finite("ProjectedVBlockCudaEvaluator::pullback_full");
  sync_guard.dismiss();
  for (std::size_t k = 0; k < lr; ++k) {
    bar_gem_obs_acc[k] += h_bar_gem[k];
  }
  work_acc += st.n_aux * (3 * nl * nr * nr + 2 * nl * nr * nl);
}

void ProjectedVBlockCudaEvaluator::flush_bar_b(std::span<double> bar_b_left_host_acc,
                                               std::span<double> bar_b_right_host_acc) {
  auto& st = *impl_;
  if (!st.resident || !st.bar_b_initialized) return;
  const std::size_t nl = st.n_mo_l;
  const std::size_t nr = st.n_mo_r;
  const std::size_t tot_l = st.n_aux * nl * nl;
  const std::size_t tot_r = st.n_aux * nr * nr;

  launch_unperm_u_p_r(st.d_bar_b_left_perm.data(), st.d_b_left_raw.data(), st.n_aux, nl, nl,
                      st.ctx.stream);
  std::vector<double> h_bl(tot_l, 0.0);
  std::vector<double> h_br(tot_r, 0.0);
  StreamSyncOnUnwind sync_guard(st.ctx.stream);
  check_cuda(cudaMemcpyAsync(h_bl.data(), st.d_b_left_raw.data(), tot_l * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "ProjectedVBlock flush D2H bl");
  check_cuda(cudaMemcpyAsync(h_br.data(), st.d_bar_b_right.data(), tot_r * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "ProjectedVBlock flush D2H br");
  st.ctx.sync_and_check_finite("ProjectedVBlockCudaEvaluator::flush_bar_b");
  sync_guard.dismiss();
  for (std::size_t k = 0; k < tot_l; ++k) {
    bar_b_left_host_acc[k] += h_bl[k];
  }
  for (std::size_t k = 0; k < tot_r; ++k) {
    bar_b_right_host_acc[k] += h_br[k];
  }
  // Reset device accumulators in case flush_bar_b is reused across multiple reverse calls.
  check_cuda(cudaMemsetAsync(st.d_bar_b_left_perm.data(), 0, tot_l * sizeof(double), st.ctx.stream),
             "ProjectedVBlock rezero bar_b_left_perm");
  check_cuda(cudaMemsetAsync(st.d_bar_b_right.data(), 0, tot_r * sizeof(double), st.ctx.stream),
             "ProjectedVBlock rezero bar_b_right");
}

struct RobustDfPairCudaEvaluator::Impl {
  CudaStreamContext ctx;
  bool use_dd{false};
  CcDeviceBuffer<double> d_fit_i, d_fit_j, d_raw_i, d_raw_j, d_metric;
  CcDeviceBuffer<double> d_tmp_j, d_tmp_i, d_m;
  CcDeviceBuffer<double> d_bar_m, d_bar_fit_i, d_bar_raw_i, d_bar_fit_j, d_bar_raw_j, d_bar_metric;

  Impl(int device_id, bool use_compensated) : ctx(device_id), use_dd(use_compensated) {}
  ~Impl() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
  }
};

RobustDfPairCudaEvaluator::RobustDfPairCudaEvaluator(int device_id, bool use_compensated)
    : impl_(std::make_unique<Impl>(device_id, use_compensated)) {}

RobustDfPairCudaEvaluator::~RobustDfPairCudaEvaluator() noexcept = default;

std::vector<double> RobustDfPairCudaEvaluator::eval(
    std::size_t n_aux, std::size_t n_rows, std::size_t n_cols, std::span<const double> fit_i,
    std::span<const double> fit_j, std::span<const double> raw_i, std::span<const double> raw_j,
    std::span<const double> metric) {
  auto& st = *impl_;
  const std::size_t ar = n_aux * n_rows;
  const std::size_t ac = n_aux * n_cols;
  const std::size_t aa = n_aux * n_aux;
  const std::size_t rc = n_rows * n_cols;
  std::vector<double> out(rc, 0.0);
  if (rc == 0 || n_aux == 0) return out;
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  st.d_fit_i.ensure_capacity(ar);
  st.d_raw_i.ensure_capacity(ar);
  st.d_fit_j.ensure_capacity(ac);
  st.d_raw_j.ensure_capacity(ac);
  st.d_metric.ensure_capacity(aa);
  st.d_tmp_j.ensure_capacity(ac);
  st.d_m.ensure_capacity(rc);

  upload_into(st.d_fit_i, fit_i, st.ctx.stream);
  upload_into(st.d_raw_i, raw_i, st.ctx.stream);
  upload_into(st.d_fit_j, fit_j, st.ctx.stream);
  upload_into(st.d_raw_j, raw_j, st.ctx.stream);
  upload_into(st.d_metric, metric, st.ctx.stream);

  // tmp_j = raw_j - metric * fit_j (cancels O(cond(J)) terms inside DD when use_dd=true)
  check_cuda(cudaMemcpyAsync(st.d_tmp_j.data(), st.d_raw_j.data(), ac * sizeof(double),
                             cudaMemcpyDeviceToDevice, st.ctx.stream),
             "RobustDfPair copy raw_j");
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, false, n_aux,
                           n_cols, n_aux, -1.0, st.d_metric.data(), n_aux, st.d_fit_j.data(),
                           n_cols, 1.0, st.d_tmp_j.data(), n_cols, "RobustDfPair tmp_j");

  // M = raw_i^T * fit_j + fit_i^T * tmp_j
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, true, false, n_rows,
                           n_cols, n_aux, 1.0, st.d_raw_i.data(), n_rows, st.d_fit_j.data(), n_cols,
                           0.0, st.d_m.data(), n_cols, "RobustDfPair M1");
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, true, false, n_rows,
                           n_cols, n_aux, 1.0, st.d_fit_i.data(), n_rows, st.d_tmp_j.data(), n_cols,
                           1.0, st.d_m.data(), n_cols, "RobustDfPair M2");

  check_cuda(cudaMemcpyAsync(out.data(), st.d_m.data(), rc * sizeof(double), cudaMemcpyDeviceToHost,
                             st.ctx.stream),
             "RobustDfPair D2H M");
  st.ctx.sync_and_check_finite("RobustDfPairCudaEvaluator::eval");
  sync_guard.dismiss();
  return out;
}

void RobustDfPairCudaEvaluator::pullback(
    std::size_t n_aux, std::size_t n_rows, std::size_t n_cols, std::span<const double> bar_m,
    std::span<const double> fit_i, std::span<const double> fit_j, std::span<const double> raw_i,
    std::span<const double> raw_j, std::span<const double> metric, std::vector<double>& bar_fit_i,
    std::vector<double>& bar_raw_i, std::vector<double>& bar_fit_j, std::vector<double>& bar_raw_j,
    std::vector<double>& bar_metric) {
  auto& st = *impl_;
  const std::size_t ar = n_aux * n_rows;
  const std::size_t ac = n_aux * n_cols;
  const std::size_t aa = n_aux * n_aux;
  const std::size_t rc = n_rows * n_cols;
  bar_fit_i.assign(ar, 0.0);
  bar_raw_i.assign(ar, 0.0);
  bar_fit_j.assign(ac, 0.0);
  bar_raw_j.assign(ac, 0.0);
  bar_metric.assign(aa, 0.0);
  if (rc == 0 || n_aux == 0) return;
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  st.d_fit_i.ensure_capacity(ar);
  st.d_raw_i.ensure_capacity(ar);
  st.d_fit_j.ensure_capacity(ac);
  st.d_raw_j.ensure_capacity(ac);
  st.d_metric.ensure_capacity(aa);
  st.d_bar_m.ensure_capacity(rc);
  st.d_tmp_j.ensure_capacity(ac);
  st.d_tmp_i.ensure_capacity(ar);
  st.d_bar_fit_i.ensure_capacity(ar);
  st.d_bar_raw_i.ensure_capacity(ar);
  st.d_bar_fit_j.ensure_capacity(ac);
  st.d_bar_raw_j.ensure_capacity(ac);
  st.d_bar_metric.ensure_capacity(aa);

  upload_into(st.d_fit_i, fit_i, st.ctx.stream);
  upload_into(st.d_raw_i, raw_i, st.ctx.stream);
  upload_into(st.d_fit_j, fit_j, st.ctx.stream);
  upload_into(st.d_raw_j, raw_j, st.ctx.stream);
  upload_into(st.d_metric, metric, st.ctx.stream);
  upload_into(st.d_bar_m, bar_m, st.ctx.stream);

  // tmp_j = raw_j - metric * fit_j
  check_cuda(cudaMemcpyAsync(st.d_tmp_j.data(), st.d_raw_j.data(), ac * sizeof(double),
                             cudaMemcpyDeviceToDevice, st.ctx.stream),
             "RobustDfPair rev copy raw_j");
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, false, n_aux,
                           n_cols, n_aux, -1.0, st.d_metric.data(), n_aux, st.d_fit_j.data(),
                           n_cols, 1.0, st.d_tmp_j.data(), n_cols, "RobustDfPair rev tmp_j");

  // tmp_i = raw_i - metric^T * fit_i
  check_cuda(cudaMemcpyAsync(st.d_tmp_i.data(), st.d_raw_i.data(), ar * sizeof(double),
                             cudaMemcpyDeviceToDevice, st.ctx.stream),
             "RobustDfPair rev copy raw_i");
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, true, false, n_aux,
                           n_rows, n_aux, -1.0, st.d_metric.data(), n_aux, st.d_fit_i.data(),
                           n_rows, 1.0, st.d_tmp_i.data(), n_rows, "RobustDfPair rev tmp_i");

  // bar_fit_i = tmp_j * bar_m^T
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, true, n_aux,
                           n_rows, n_cols, 1.0, st.d_tmp_j.data(), n_cols, st.d_bar_m.data(),
                           n_cols, 0.0, st.d_bar_fit_i.data(), n_rows, "RobustDfPair rev bfi");
  // bar_raw_i = fit_j * bar_m^T
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, true, n_aux,
                           n_rows, n_cols, 1.0, st.d_fit_j.data(), n_cols, st.d_bar_m.data(),
                           n_cols, 0.0, st.d_bar_raw_i.data(), n_rows, "RobustDfPair rev bri");
  // bar_fit_j = tmp_i * bar_m
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, false, n_aux,
                           n_cols, n_rows, 1.0, st.d_tmp_i.data(), n_rows, st.d_bar_m.data(),
                           n_cols, 0.0, st.d_bar_fit_j.data(), n_cols, "RobustDfPair rev bfj");
  // bar_raw_j = fit_i * bar_m
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, false, n_aux,
                           n_cols, n_rows, 1.0, st.d_fit_i.data(), n_rows, st.d_bar_m.data(),
                           n_cols, 0.0, st.d_bar_raw_j.data(), n_cols, "RobustDfPair rev brj");
  // bar_metric = -(fit_i * bar_m) * fit_j^T = -bar_raw_j * fit_j^T
  launch_row_gemm_maybe_dd(st.ctx.blas_ctx.handle(), st.ctx.stream, st.use_dd, false, true, n_aux,
                           n_aux, n_cols, -1.0, st.d_bar_raw_j.data(), n_cols, st.d_fit_j.data(),
                           n_cols, 0.0, st.d_bar_metric.data(), n_aux, "RobustDfPair rev bm");

  check_cuda(cudaMemcpyAsync(bar_fit_i.data(), st.d_bar_fit_i.data(), ar * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "RobustDfPair rev D2H bfi");
  check_cuda(cudaMemcpyAsync(bar_raw_i.data(), st.d_bar_raw_i.data(), ar * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "RobustDfPair rev D2H bri");
  check_cuda(cudaMemcpyAsync(bar_fit_j.data(), st.d_bar_fit_j.data(), ac * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "RobustDfPair rev D2H bfj");
  check_cuda(cudaMemcpyAsync(bar_raw_j.data(), st.d_bar_raw_j.data(), ac * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "RobustDfPair rev D2H brj");
  check_cuda(cudaMemcpyAsync(bar_metric.data(), st.d_bar_metric.data(), aa * sizeof(double),
                             cudaMemcpyDeviceToHost, st.ctx.stream),
             "RobustDfPair rev D2H bm");
  st.ctx.sync_and_check_finite("RobustDfPairCudaEvaluator::pullback");
  sync_guard.dismiss();
}

}  // namespace generativeqc::f12::detail
