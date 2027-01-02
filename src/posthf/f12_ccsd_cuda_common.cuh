#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "posthf/f12_device_nonfinite.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "tensor/cuda_contraction.cuh"
#include "tensor/cuda_dense_operations.hpp"
#include "tensor/cuda_ozaki_ii.hpp"

namespace generativeqc::f12::detail::cc_cuda {

inline void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    // Clear thread-local last error so a caught failure (e.g. cudaMalloc OOM on a speculative
    // FP32 cache) cannot leak into a subsequent kernel launch's cudaGetLastError() check.
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

inline void check_cublas(cublasStatus_t status, const char* context) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(context) + ": cuBLAS error " +
                             std::to_string(static_cast<int>(status)));
  }
}

/// Column-major FP64 GEMM through the shared CudaDenseOperations provider.
inline void cc_col_gemm(cublasHandle_t handle, bool trans_a, bool trans_b, int m, int n, int k,
                        double alpha, const double* a, int lda, const double* b, int ldb,
                        double beta, double* c, int ldc, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
  tensor::CudaDenseOperations ops;
  ops.attach_borrowed(handle);
  const cublasStatus_t status =
      ops.product(trans_a, trans_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
  ops.detach_borrowed();
  check_cublas(status, context);
}

/// Row-major FP64 GEMM for RHF/UHF CCSD and Lambda contractions.
/// Routes profitable shapes through Ozaki-II CRT+ESC on NVIDIA CUDA while CuMetal
/// builds dispatch directly through `tensor::borrowed_dgemm`.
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

/// Row-major FP32 GEMM for RHF/UHF CCSD and Lambda contractions.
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

/// Row-major strided-batched FP64 GEMM for RHF/UHF CCSD and Lambda contractions.
/// Optional `row_pitch_a` / `row_pitch_b` override the contiguous row leading dimension
/// when contracting strided sub-blocks (0 uses the contiguous row-major leading dimension).
inline void cc_rm_gemm_batched_f64(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                                   std::size_t n, std::size_t k, double alpha, const double* a,
                                   long long stride_a, const double* b, long long stride_b,
                                   double beta, double* c, long long stride_c, std::size_t batch,
                                   const char* context, int row_pitch_a = 0, int row_pitch_b = 0) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const int lda = row_pitch_a ? row_pitch_a : static_cast<int>(trans_a ? m : k);
  const int ldb = row_pitch_b ? row_pitch_b : static_cast<int>(trans_b ? k : n);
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

/// Row-major strided-batched FP32 GEMM for RHF/UHF CCSD and Lambda contractions.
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

/// Unified row-major FP64 GEMM dispatch for RHF/UHF (T) triples contractions.
/// Routes large batched (T) GEMMs through Ozaki-II CRT+ESC (s=16, 16 INT8 MACs, >=55-bit ESC
/// guard + transparent native FP64 fallback on small shapes/anomalies), while CuMetal builds
/// dispatch directly through `tensor::borrowed_dgemm`.
inline void triples_dgemm_dispatch(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                                   std::size_t n, std::size_t k, double alpha, const double* a,
                                   std::size_t lda, const double* b, std::size_t ldb, double beta,
                                   double* c, std::size_t ldc, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasStatus_t st = tensor::borrowed_dgemm(
      handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha, b,
      static_cast<int>(ldb), a, static_cast<int>(lda), beta, c, static_cast<int>(ldc));
#else
  const cublasStatus_t st = tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
      handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
      static_cast<int>(k), alpha, a, static_cast<int>(lda), b, static_cast<int>(ldb), beta, c,
      static_cast<int>(ldc));
#endif
  check_cublas(st, context);
}

/// Unified row-major strided-batched FP64 GEMM dispatch for RHF/UHF (T) triples contractions.
inline void triples_dgemm_batched_dispatch(cublasHandle_t handle, bool trans_a, bool trans_b,
                                           std::size_t m, std::size_t n, std::size_t k,
                                           double alpha, const double* a, std::size_t lda,
                                           long long stride_a, const double* b, std::size_t ldb,
                                           long long stride_b, double beta, double* c,
                                           std::size_t ldc, long long stride_c,
                                           std::size_t batch_count, const char* context) {
  if (m == 0 || n == 0 || k == 0 || batch_count == 0) return;
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasStatus_t st = tensor::borrowed_dgemm_strided_batched(
      handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha, b,
      static_cast<int>(ldb), stride_b, a, static_cast<int>(lda), stride_a, beta, c,
      static_cast<int>(ldc), stride_c, static_cast<int>(batch_count));
#else
  const cublasStatus_t st = tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
      handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
      static_cast<int>(k), alpha, a, static_cast<int>(lda), stride_a, b, static_cast<int>(ldb),
      stride_b, beta, c, static_cast<int>(ldc), stride_c, static_cast<int>(batch_count));
#endif
  check_cublas(st, context);
}

/// Move-only RAII wrapper owning a `cudaMalloc` device allocation.
///
/// Ownership: `ptr_` is freed in the destructor or via `release()`. Growth helpers release the
/// prior allocation before re-allocating so peak GPU memory does not double during expansion:
/// - `ensure_capacity(n)` grows only when `n > capacity_` and keeps `size() == capacity()` so
///   arena callers can pass `buf.size()` as the usable capacity.
/// - `ensure(n)` reuses the existing allocation when `n <= capacity_` while updating the logical
///   element count `size()` to `n` for reusable staging buffers.
template <typename T>
class CcDeviceBuffer {
 public:
  CcDeviceBuffer() = default;
  explicit CcDeviceBuffer(std::size_t count) {
    if (count == 0) return;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("CcDeviceBuffer byte size overflow");
    }
    check_cuda(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc");
    count_ = count;
    capacity_ = count;
  }
  ~CcDeviceBuffer() noexcept { release(); }
  CcDeviceBuffer(const CcDeviceBuffer&) = delete;
  CcDeviceBuffer& operator=(const CcDeviceBuffer&) = delete;
  CcDeviceBuffer(CcDeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        count_(std::exchange(other.count_, 0)),
        capacity_(std::exchange(other.capacity_, 0)) {}
  CcDeviceBuffer& operator=(CcDeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  void ensure_capacity(std::size_t count) {
    if (count <= capacity_) {
      count_ = capacity_;
      return;
    }
    release();
    CcDeviceBuffer<T> next(count);
    *this = std::move(next);
  }

  void ensure(std::size_t count) {
    if (count <= capacity_) {
      count_ = count;
      return;
    }
    release();
    if (count > 0) {
      CcDeviceBuffer<T> next(count);
      *this = std::move(next);
    }
  }

  void release() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
      ptr_ = nullptr;
      count_ = 0;
      capacity_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
  std::size_t capacity_{0};
};

inline CcDeviceBuffer<double> make_zero_buf(std::size_t count, cudaStream_t stream) {
  CcDeviceBuffer<double> buf(count);
  if (count > 0) {
    check_cuda(cudaMemsetAsync(buf.data(), 0, count * sizeof(double), stream),
               "cudaMemsetAsync zero");
  }
  return buf;
}

inline CcDeviceBuffer<double> upload_span(std::span<const double> src, cudaStream_t stream) {
  CcDeviceBuffer<double> buf(src.size());
  if (!src.empty()) {
    check_cuda(cudaMemcpyAsync(buf.data(), src.data(), src.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
  return buf;
}

/// Synchronize a CUDA stream on scope exit unless explicitly dismissed after normal
/// synchronization, preventing async D2H/H2D DMA from touching freed host vectors when a
/// subsequent allocation or launch throws. Tracks `armed_` separately from `stream_` so even the
/// default stream (`nullptr`) is drained on unwind.
class StreamSyncOnUnwind {
 public:
  explicit StreamSyncOnUnwind(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncOnUnwind() noexcept {
    if (armed_) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamSyncOnUnwind(const StreamSyncOnUnwind&) = delete;
  StreamSyncOnUnwind& operator=(const StreamSyncOnUnwind&) = delete;
  void dismiss() noexcept { armed_ = false; }

 private:
  cudaStream_t stream_{nullptr};
  bool armed_{true};
};

inline void upload_into(CcDeviceBuffer<double>& dst, std::span<const double> src,
                        cudaStream_t stream) {
  dst.ensure_capacity(src.size());
  if (!src.empty()) {
    check_cuda(cudaMemcpyAsync(dst.data(), src.data(), src.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
  }
}

inline void download_into(std::span<double> dst, const double* src, cudaStream_t stream) {
  if (!dst.empty()) {
    check_cuda(cudaMemcpyAsync(dst.data(), src, dst.size() * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "cudaMemcpyAsync D2H");
  }
}

/// Allocate a host vector, enqueue a D2H copy of `count` elements from `src` on `stream`, and
/// synchronize `stream` before returning the downloaded values.
inline std::vector<double> download_sync(const double* src, std::size_t count,
                                         cudaStream_t stream) {
  std::vector<double> host(count, 0.0);
  if (count > 0) {
    check_cuda(
        cudaMemcpyAsync(host.data(), src, count * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync D2H");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  }
  return host;
}

#if defined(__CUDACC__)
// ---------------------------------------------------------------------------
// Shared Post-HF utility kernels (NVCC-compiled translation units only; host
// C++ cuBLAS callers include this header for CcDeviceBuffer / GEMM helpers).
// Header-defined `__global__` kernels use `static` (internal) linkage so every
// including `.cu` translation unit gets its own device symbol without ODR or
// duplicate-symbol link errors.
// ---------------------------------------------------------------------------

static __global__ void k_cc_cast_f64_to_f32(const double* src, float* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = static_cast<float>(src[i]);
}

static __global__ void k_cc_accum_f32_to_f64(double* dst, const float* src, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] += static_cast<double>(src[i]);
}

static __global__ void k_cc_sub_f64(const double* a, const double* b, double* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = a[i] - b[i];
}

template <typename SrcScalar>
static __global__ void k_cc_reduce_sum_p_to_f64(const SrcScalar* src_p, double* dst_accum,
                                                std::size_t pblk, std::size_t stride,
                                                double alpha) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= stride) return;
  double sum = 0.0;
  for (std::size_t p = 0; p < pblk; ++p) {
    sum += static_cast<double>(src_p[p * stride + idx]);
  }
  dst_accum[idx] += alpha * sum;
}

template <typename Scalar>
static __global__ void k_cc_transpose_q_vv_to_vv_q(const Scalar* src, Scalar* dst,
                                                   std::size_t n_aux, std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = n_aux * vv;
  if (idx >= total) return;
  const std::size_t q = idx / vv;
  const std::size_t ab = idx % vv;
  dst[ab * n_aux + q] = src[idx];
}

static __global__ void k_cc_tr_q_p_ov_to_p_q_ov(const float* src, float* dst, std::size_t qblk,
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

static __global__ void k_cc_tr_p_v_o_to_v_p_o(const float* src, float* dst, std::size_t pblk,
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

static __global__ void k_cc_tr_q_v_p_o_to_p_v_q_o(const float* src, float* dst, std::size_t qblk,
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

static __global__ void k_cc_accum_occ_slice(double* dst_aux_occ_ri, const double* src_aux_ri,
                                            std::size_t n_aux, std::size_t n_occ_full,
                                            std::size_t n_ri, std::size_t occ_idx) {
  const std::size_t total = n_aux * n_ri;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < total) {
    const std::size_t p = idx / n_ri;
    const std::size_t r = idx % n_ri;
    dst_aux_occ_ri[(p * n_occ_full + occ_idx) * n_ri + r] += src_aux_ri[idx];
  }
}

static __global__ void k_cc_axpy(double* dst, const double* src, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    dst[idx] += src[idx];
  }
}

static __global__ void k_cc_accum_diag_o_triple(const double* bar_e_o_sum, std::size_t i,
                                                std::size_t j, std::size_t k, double* d_bar_eo_maj,
                                                double* d_bar_eo_min) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double be = bar_e_o_sum[0];
    d_bar_eo_maj[i] += be;
    d_bar_eo_maj[j] += be;
    d_bar_eo_min[k] += be;
  }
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

inline void launch_sub_f64(const double* a, const double* b, double* dst, std::size_t n,
                           cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_sub_f64<<<blocks, kThreads, 0, stream>>>(a, b, dst, n);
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

template <typename SrcScalar>
inline void launch_reduce_sum_p_to_f64(const SrcScalar* src_p, double* dst_accum, std::size_t pblk,
                                       std::size_t stride, cudaStream_t stream) {
  launch_reduce_sum_p_to_f64<SrcScalar>(src_p, dst_accum, pblk, stride, 1.0, stream);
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

inline void launch_tr_q_p_ov_to_p_q_ov(const float* src, float* dst, std::size_t qblk,
                                       std::size_t pblk, std::size_t ov, cudaStream_t stream) {
  const std::size_t total = qblk * pblk * ov;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_tr_q_p_ov_to_p_q_ov<<<blocks, kThreads, 0, stream>>>(src, dst, qblk, pblk, ov);
}

inline void launch_tr_p_v_o_to_v_p_o(const float* src, float* dst, std::size_t pblk, std::size_t v,
                                     std::size_t o, cudaStream_t stream) {
  const std::size_t total = pblk * v * o;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_tr_p_v_o_to_v_p_o<<<blocks, kThreads, 0, stream>>>(src, dst, pblk, v, o);
}

inline void launch_tr_q_v_p_o_to_p_v_q_o(const float* src, float* dst, std::size_t qblk,
                                         std::size_t v, std::size_t pblk, std::size_t o,
                                         cudaStream_t stream) {
  const std::size_t total = qblk * v * pblk * o;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_tr_q_v_p_o_to_p_v_q_o<<<blocks, kThreads, 0, stream>>>(src, dst, qblk, v, pblk, o);
}

inline void launch_accum_occ_slice(double* dst, const double* src, std::size_t n_aux,
                                   std::size_t n_occ_full, std::size_t n_ri, std::size_t occ_idx,
                                   cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_cc_accum_occ_slice<<<blocks, kThreads, 0, stream>>>(dst, src, n_aux, n_occ_full, n_ri, occ_idx);
  check_cuda(cudaGetLastError(), "k_cc_accum_occ_slice");
}

inline void launch_axpy(double* dst, const double* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_axpy<<<blocks, kThreads, 0, stream>>>(dst, src, n);
}
#endif  // defined(__CUDACC__)

inline void check_denom_3d_fast(double eo_sum, std::span<const double> ev0,
                                std::span<const double> ev1, std::span<const double> ev2,
                                double min_ev0, double min_ev1, double min_ev2, const char* msg) {
  if (!std::isfinite(eo_sum)) throw std::invalid_argument(msg);
  if (eo_sum < min_ev0 + min_ev1 + min_ev2 - 1.0e-12) return;
  for (double a : ev0) {
    for (double b : ev1) {
      for (double c : ev2) {
        const double d = eo_sum - a - b - c;
        if (!std::isfinite(d) || std::abs(d) <= 1.0e-12) throw std::invalid_argument(msg);
      }
    }
  }
}

inline double min_finite_val(std::span<const double> v, const char* msg) {
  double m = std::numeric_limits<double>::infinity();
  for (double x : v) {
    if (!std::isfinite(x)) throw std::invalid_argument(msg);
    m = std::min(m, x);
  }
  return m;
}

struct CudaStreamOwner {
  cudaStream_t handle{nullptr};
  CudaStreamOwner() = default;
  ~CudaStreamOwner() noexcept {
    if (handle != nullptr) {
      (void)cudaStreamSynchronize(handle);
      cudaStreamDestroy(handle);
    }
  }
  CudaStreamOwner(const CudaStreamOwner&) = delete;
  CudaStreamOwner& operator=(const CudaStreamOwner&) = delete;
};

struct CudaStreamContext {
  runtime::CudaDeviceScope device_scope;
  runtime::CudaStackGrowthScope stack_growth;
  // Declared before blas_ctx and d_nonfinite so reverse-order teardown always
  // frees device buffers and destroys the cuBLAS handle before destroying stream,
  // including when construction throws partway through.
  CudaStreamOwner stream_owner;
  cudaStream_t stream{nullptr};
  tensor::CudaContractionContext blas_ctx;
  CcDeviceBuffer<int> d_nonfinite;

  explicit CudaStreamContext(int device_id)
      : device_scope(device_id,
                     [](cudaError_t err) { check_cuda(err, "CUDA device scope (CCSD)"); }) {
    static_cast<void>(stack_growth.begin());
    check_cuda(cudaStreamCreateWithFlags(&stream_owner.handle, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
    stream = stream_owner.handle;
    if (!blas_ctx.prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
        blas_ctx.handle() == nullptr) {
      throw std::runtime_error("failed to prepare CUDA contraction context for CCSD");
    }
    d_nonfinite = CcDeviceBuffer<int>(1);
    check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream),
               "cudaMemsetAsync nonfinite");
  }

  ~CudaStreamContext() noexcept {
    if (stream != nullptr) {
      (void)cudaStreamSynchronize(stream);
      blas_ctx.reset();
    }
  }

  void sync_and_check_finite(const char* label) {
    int nf = 0;
    check_cuda(
        cudaMemcpyAsync(&nf, d_nonfinite.data(), sizeof(int), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync nonfinite");
    check_cuda(cudaStreamSynchronize(stream), label);
    if (nf != 0) {
      // Kernels only ever set this sticky flag; consume and drain the reset before throwing so
      // a rejected precision trial cannot poison a subsequent evaluation on the same stream.
      check_cuda(cudaMemsetAsync(d_nonfinite.data(), 0, sizeof(int), stream),
                 "reset CCSD nonfinite flag");
      check_cuda(cudaStreamSynchronize(stream), "drain CCSD nonfinite reset");
      throw DeviceNonfinite(std::string(label) + ": non-finite device value detected");
    }
  }
};

}  // namespace generativeqc::f12::detail::cc_cuda
