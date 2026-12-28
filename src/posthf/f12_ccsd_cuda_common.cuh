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

template <typename T>
class CcDeviceBuffer {
 public:
  CcDeviceBuffer() = default;
  explicit CcDeviceBuffer(std::size_t count) : count_(count) {
    if (count_ == 0) return;
    if (count_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("CcDeviceBuffer byte size overflow");
    }
    check_cuda(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
  }
  ~CcDeviceBuffer() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  CcDeviceBuffer(const CcDeviceBuffer&) = delete;
  CcDeviceBuffer& operator=(const CcDeviceBuffer&) = delete;
  CcDeviceBuffer(CcDeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), count_(std::exchange(other.count_, 0)) {}
  CcDeviceBuffer& operator=(CcDeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr_ != nullptr) cudaFree(ptr_);
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  void ensure_capacity(std::size_t count) {
    if (count <= count_) return;
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
      count_ = 0;
    }
    CcDeviceBuffer<T> next(count);
    *this = std::move(next);
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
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

/// Synchronize a CUDA stream during stack unwinding unless explicitly dismissed
/// after normal synchronization, preventing async D2H/H2D DMA from touching
/// freed host vectors when a subsequent allocation or launch throws.
class StreamSyncOnUnwind {
 public:
  explicit StreamSyncOnUnwind(cudaStream_t stream) noexcept : stream_(stream) {}
  ~StreamSyncOnUnwind() noexcept {
    if (stream_ != nullptr) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamSyncOnUnwind(const StreamSyncOnUnwind&) = delete;
  StreamSyncOnUnwind& operator=(const StreamSyncOnUnwind&) = delete;
  void dismiss() noexcept { stream_ = nullptr; }

 private:
  cudaStream_t stream_{nullptr};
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

inline void launch_axpy(double* dst, const double* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_cc_axpy<<<blocks, kThreads, 0, stream>>>(dst, src, n);
}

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
