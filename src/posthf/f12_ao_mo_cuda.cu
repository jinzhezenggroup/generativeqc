#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "posthf/f12_ao_mo_cuda.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/f12_profile.hpp"
#include "tensor/cuda_contraction.cuh"
#include "tensor/cuda_dense_operations.hpp"
#include "tensor/cuda_ozaki_ii.hpp"
#include "tensor/cuda_ozaki_int8.cuh"

namespace generativeqc::f12 {
namespace {

using Size = std::size_t;

constexpr Size kDefaultAoMoSlabBytes = Size(2048) << 20;  // 2 GiB default slab cap on L20
constexpr int kThreads = 256;

void check_cuda(cudaError_t err, const char* ctx) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("f12_ao_mo_cuda ") + ctx + ": " + cudaGetErrorString(err));
  }
}

void check_cublas(cublasStatus_t st, const char* ctx) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("f12_ao_mo_cuda ") + ctx +
                             " cublas status=" + std::to_string(static_cast<int>(st)));
  }
}

template <typename T>
struct DevBuf {
  T* ptr{nullptr};
  Size cap{0};

  ~DevBuf() { reset(); }
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void ensure(Size n) {
    if (n <= cap) return;
    reset();
    if (n == 0) return;
    check_cuda(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
    cap = n;
  }

  void reset() {
    if (ptr != nullptr) {
      static_cast<void>(cudaFree(ptr));
      ptr = nullptr;
      cap = 0;
    }
  }
};

template <typename T>
struct PinnedHostBuf {
  T* ptr{nullptr};
  Size cap{0};
  bool pinned{false};
  std::vector<T> fallback;

  ~PinnedHostBuf() noexcept { reset(); }
  PinnedHostBuf() = default;
  PinnedHostBuf(const PinnedHostBuf&) = delete;
  PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

  void reset() noexcept {
    if (ptr != nullptr && pinned) {
      static_cast<void>(cudaFreeHost(ptr));
    }
    ptr = nullptr;
    cap = 0;
    pinned = false;
    fallback.clear();
  }

  T* ensure(Size n) {
    if (n == 0) return nullptr;
    if (n <= cap) return pinned ? ptr : fallback.data();
    reset();
    void* p = nullptr;
    if (cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault) == cudaSuccess) {
      ptr = static_cast<T*>(p);
      cap = n;
      pinned = true;
      return ptr;
    }
    static_cast<void>(cudaGetLastError());
    fallback.assign(n, T{0});
    cap = n;
    pinned = false;
    return fallback.data();
  }
};

struct AoMoSession {
  int device_id{0};
  cudaStream_t stream{nullptr};
  std::optional<tensor::CudaContractionContext> blas;
  tensor::CudaDenseOperations ops;

  explicit AoMoSession(int dev, bool use_blas = true) : device_id(dev) {
    check_cuda(cudaSetDevice(dev), "cudaSetDevice");
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    if (!use_blas) return;
    try {
      blas.emplace();
      if (!blas->prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
          blas->handle() == nullptr) {
        throw std::runtime_error("f12_ao_mo_cuda: failed to prepare cuBLAS context");
      }
      ops.attach_borrowed(blas->handle());
    } catch (...) {
      ops.detach_borrowed();
      blas.reset();
      static_cast<void>(cudaStreamDestroy(stream));
      throw;
    }
  }

  const tensor::CudaDenseOperations& handle() const noexcept { return ops; }

  ~AoMoSession() {
    if (stream != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream));
    }
    generativeqc::tensor::release_thread_ozaki_workspace();
    ops.detach_borrowed();
    blas.reset();
    if (stream != nullptr) {
      static_cast<void>(cudaStreamDestroy(stream));
      stream = nullptr;
    }
  }
  AoMoSession(const AoMoSession&) = delete;
  AoMoSession& operator=(const AoMoSession&) = delete;
};

// Row-major GEMM: C[M, N] = alpha * opA(A) * opB(B) + beta * C[M, N].
// Keep AO->MO and CABS projections on native FP64 CudaDenseOperations to avoid rounding drift on
// ill-conditioned overlaps (cond(S) ~ 1e8); dd_gemm_cuda retains 112-bit Ozaki DD dispatch.
void rm_gemm(const tensor::CudaDenseOperations& ops, bool trans_a, bool trans_b, int M, int N,
             int K, double alpha, const double* A, int lda, const double* B, int ldb, double beta,
             double* C, int ldc) {
  if (M == 0 || N == 0) return;
  check_cublas(ops.product(trans_b, trans_a, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc),
               "CudaDenseOperations::product");
}

// Row-major strided batched GEMM: C[b][M, N] = alpha * opA(A[b]) * opB(B[b]) + beta * C[b].
void rm_gemm_batched(const tensor::CudaDenseOperations& ops, bool trans_a, bool trans_b, int M,
                     int N, int K, double alpha, const double* A, int lda, long long stride_a,
                     const double* B, int ldb, long long stride_b, double beta, double* C, int ldc,
                     long long stride_c, int batch) {
  if (M == 0 || N == 0 || batch == 0) return;
  check_cublas(ops.product_strided(trans_b, trans_a, N, M, K, &alpha, B, ldb, stride_b, A, lda,
                                   stride_a, &beta, C, ldc, stride_c, batch),
               "CudaDenseOperations::product_strided");
}

// Pack [mu, nu, q] as [q, mu, nu] or [q, nu, mu].
template <bool TransposeAo = false>
__global__ void k_transpose_mnq_to_qmn(const double* __restrict__ src_mnb,
                                       double* __restrict__ dst_bmn, Size rows, Size cols, Size B) {
  const Size n_mn = rows * cols;
  const Size total = n_mn * B;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size b = idx / n_mn;
    const Size mn = idx - b * n_mn;
    const Size source_mn = TransposeAo ? (mn % rows) * cols + mn / rows : mn;
    dst_bmn[idx] = src_mnb[source_mn * B + b];
  }
}

// Transpose [B, n_mn] -> [n_mn, B].
__global__ void k_transpose_qmn_to_mnq(const double* __restrict__ src_bmn,
                                       double* __restrict__ dst_mnb, Size n_mn, Size B) {
  const Size total = n_mn * B;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size mn = idx / B;
    const Size b = idx - mn * B;
    dst_mnb[idx] = src_bmn[b * n_mn + mn];
  }
}

// Transpose [B, n_ao, n_occ] -> [n_ao, B * n_occ] so sum_b H[b] * bt[b] becomes 1 GEMM.
__global__ void k_repack_b_ao_occ_to_ao_bocc(const double* __restrict__ src_b_ao_occ,
                                             double* __restrict__ dst_ao_bocc, Size B, Size n_ao,
                                             Size n_occ) {
  const Size total = B * n_ao * n_occ;
  const Size b_occ = B * n_occ;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size b = idx / (n_ao * n_occ);
    const Size rem = idx - b * (n_ao * n_occ);
    const Size mu = rem / n_occ;
    const Size i = rem - mu * n_occ;
    dst_ao_bocc[mu * b_occ + b * n_occ + i] = src_b_ao_occ[idx];
  }
}

// Reduce [B, M] along batch dimension into acc[M] (acc += sum_b src[b, :]).
__global__ void k_reduce_batch_add(const double* __restrict__ src_bm, double* __restrict__ acc_m,
                                   Size B, Size M) {
  for (Size m = Size(blockIdx.x) * blockDim.x + threadIdx.x; m < M;
       m += Size(gridDim.x) * blockDim.x) {
    double s = 0.0;
    for (Size b = 0; b < B; ++b) {
      s += src_bm[b * M + m];
    }
    acc_m[m] += s;
  }
}

// Symmetrize batch of square matrices: dst[b, p, q] = src[b, p, q] + src[b, q, p].
__global__ void k_symmetrize_batch(const double* __restrict__ src, double* __restrict__ dst, Size B,
                                   Size n) {
  const Size nn = n * n;
  const Size total = B * nn;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size b = idx / nn;
    const Size rem = idx - b * nn;
    const Size p = rem / n;
    const Size q = rem - p * n;
    dst[idx] = src[b * nn + p * n + q] + src[b * nn + q * n + p];
  }
}

unsigned grid_for(Size n) {
  const Size blocks = (n + kThreads - 1) / kThreads;
  return static_cast<unsigned>(std::min<Size>(blocks, 65535));
}

Size effective_slab_budget(Size device_budget_bytes) {
  if (device_budget_bytes == 0) return kDefaultAoMoSlabBytes;
  return std::max<Size>(Size(64) << 20, (device_budget_bytes * 3) / 4);
}

// Pack host slice [n_mn, n_aux_total] cols [q0, q0+B) into contiguous host buffer [n_mn, B].
void pack_host_mnq_slab(const double* src_mnq, Size n_mn, Size n_aux_total, Size q0, Size B,
                        double* dst_mnb) {
  if (q0 == 0 && B == n_aux_total) {
    std::memcpy(dst_mnb, src_mnq, n_mn * B * sizeof(double));
    return;
  }
  for (Size mn = 0; mn < n_mn; ++mn) {
    std::memcpy(dst_mnb + mn * B, src_mnq + mn * n_aux_total + q0, B * sizeof(double));
  }
}

// Pack OBS subblock [0..n_obs_ao, 0..n_obs_ao] of [n_ri_ao^2, n_aux_total] cols [q0, q0+B) ->
// [n_obs_ao^2, B].
void pack_host_obs_mnq_slab(const double* src_mnq, Size n_ri_ao, Size n_obs_ao, Size n_aux_total,
                            Size q0, Size B, double* dst_obs_mnb) {
  if (n_ri_ao == n_obs_ao && q0 == 0 && B == n_aux_total) {
    std::memcpy(dst_obs_mnb, src_mnq, n_obs_ao * n_obs_ao * B * sizeof(double));
    return;
  }
  for (Size mu = 0; mu < n_obs_ao; ++mu) {
    for (Size nu = 0; nu < n_obs_ao; ++nu) {
      const Size src_mn = mu * n_ri_ao + nu;
      const Size dst_mn = mu * n_obs_ao + nu;
      std::memcpy(dst_obs_mnb + dst_mn * B, src_mnq + src_mn * n_aux_total + q0,
                  B * sizeof(double));
    }
  }
}

__global__ void k_transpose_b_ao_occ_to_b_occ_ao(const double* __restrict__ src,
                                                 double* __restrict__ dst, Size B, Size n_ao,
                                                 Size n_occ) {
  const Size total = B * n_ao * n_occ;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size i = idx % n_occ;
    const Size tmp = idx / n_occ;
    const Size nu = tmp % n_ao;
    const Size b = tmp / n_ao;
    dst[(b * n_occ + i) * n_ao + nu] = src[idx];
  }
}

void launch_dd_gemm_f64_stream(bool trans_a, bool trans_b, Size m, Size n, Size k, const double* a,
                               Size lda, const double* b, Size ldb, double beta, double* c,
                               Size ldc, cudaStream_t stream, double* c_lo = nullptr,
                               const double* a_lo = nullptr, const double* b_lo = nullptr);

void launch_accum_ao_wt_dd_stream(Size B, Size n_ao, Size n_occ_ao, Size n_occ, const double* d_qmn,
                                  const double* d_w_hi, const double* d_w_lo,
                                  double* d_bar_c_occ_hi, double* d_bar_c_occ_lo,
                                  cudaStream_t stream);

void launch_bar_ao_c_occ_w_dd_stream(Size B, Size n_ao, Size n_occ_ao, Size n_occ,
                                     const double* d_c_occ, const double* d_w_hi,
                                     const double* d_w_lo, double* d_mnb, cudaStream_t stream);

}  // namespace

void transform_occ_ri_three_center_cuda(int device_id, const double* ao_three_center_mnq, Size n_ao,
                                        Size n_aux, std::span<const double> c_occ_ri,
                                        std::span<const double> c_ri, Size n_occ, Size n_ri,
                                        std::vector<std::vector<double>>& out_by_occ,
                                        Size device_budget_bytes, bool compensated_c_ri,
                                        Size n_occ_ao) {
  if (n_occ_ao > n_ao) throw std::invalid_argument("occupied AO rows exceed the AO dimension");
  if (n_occ_ao == 0) n_occ_ao = n_ao;
  F12ProfileScope prof("ao_to_mo_proj_cuda", /*gpu_sync=*/true);
  out_by_occ.assign(n_occ, std::vector<double>(n_aux * n_ri, 0.0));
  if (n_ao == 0 || n_aux == 0 || n_occ == 0 || n_ri == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id, /*use_blas=*/!compensated_c_ri);

  const Size ao_panel = n_occ_ao * n_ao;
  const Size occ_coefficients = n_occ_ao * n_occ;
  const Size budget = effective_slab_budget(device_budget_bytes);
  const Size fixed_bytes = (occ_coefficients + n_ao * n_ri) * sizeof(double);
  const Size bytes_per_q =
      (2 * ao_panel + (compensated_c_ri ? 4 : 1) * n_ao * n_occ + n_occ * n_ri) * sizeof(double);
  const Size slab_q = std::min<Size>(
      n_aux, std::max<Size>(1, (budget > fixed_bytes ? (budget - fixed_bytes) : bytes_per_q) /
                                   std::max<Size>(1, bytes_per_q)));

  DevBuf<double> d_c_occ, d_c_ri, d_mnb, d_qmn, d_half, d_half_lo, d_half_t, d_half_t_lo, d_out;
  d_c_occ.ensure(occ_coefficients);
  d_c_ri.ensure(n_ao * n_ri);
  d_mnb.ensure(ao_panel * slab_q);
  d_qmn.ensure(slab_q * ao_panel);
  d_half.ensure(slab_q * n_ao * n_occ);
  if (compensated_c_ri) {
    d_half_lo.ensure(slab_q * n_ao * n_occ);
    d_half_t.ensure(slab_q * n_ao * n_occ);
    d_half_t_lo.ensure(slab_q * n_ao * n_occ);
  }
  d_out.ensure(slab_q * n_occ * n_ri);

  std::vector<double> h_mnb;
  if (slab_q < n_aux) h_mnb.resize(ao_panel * slab_q);
  std::vector<double> h_out(slab_q * n_occ * n_ri);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  check_cuda(cudaMemcpyAsync(d_c_occ.ptr, c_occ_ri.data(), occ_coefficients * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_occ");
  check_cuda(cudaMemcpyAsync(d_c_ri.ptr, c_ri.data(), n_ao * n_ri * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_ri");

  for (Size q0 = 0; q0 < n_aux; q0 += slab_q) {
    const Size B = std::min(slab_q, n_aux - q0);
    const double* src_ptr = ao_three_center_mnq;
    if (slab_q < n_aux) {
      pack_host_mnq_slab(ao_three_center_mnq, ao_panel, n_aux, q0, B, h_mnb.data());
      src_ptr = h_mnb.data();
    }
    check_cuda(cudaMemcpyAsync(d_mnb.ptr, src_ptr, ao_panel * B * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D ao slab");
    k_transpose_mnq_to_qmn<true><<<grid_for(ao_panel * B), kThreads, 0, sess.stream>>>(
        d_mnb.ptr, d_qmn.ptr, n_occ_ao, n_ao, B);
    check_cuda(cudaGetLastError(), "k_transpose_mnq_to_qmn(occ_ri)");

    // H = A^T C_occ, so H^T C_ri = C_occ^T A C_ri.
    if (compensated_c_ri) {
      launch_dd_gemm_f64_stream(false, false, B * n_ao, n_occ, n_occ_ao, d_qmn.ptr, n_occ_ao,
                                d_c_occ.ptr, n_occ, 0.0, d_half.ptr, n_occ, sess.stream,
                                d_half_lo.ptr);
      k_transpose_b_ao_occ_to_b_occ_ao<<<grid_for(B * n_ao * n_occ), kThreads, 0, sess.stream>>>(
          d_half.ptr, d_half_t.ptr, B, n_ao, n_occ);
      k_transpose_b_ao_occ_to_b_occ_ao<<<grid_for(B * n_ao * n_occ), kThreads, 0, sess.stream>>>(
          d_half_lo.ptr, d_half_t_lo.ptr, B, n_ao, n_occ);
      check_cuda(cudaGetLastError(), "k_transpose_b_ao_occ_to_b_occ_ao");
      launch_dd_gemm_f64_stream(false, false, B * n_occ, n_ri, n_ao, d_half_t.ptr, n_ao, d_c_ri.ptr,
                                n_ri, 0.0, d_out.ptr, n_ri, sess.stream, nullptr, d_half_t_lo.ptr);
    } else {
      rm_gemm(sess.handle(), false, false, static_cast<int>(B * n_ao), static_cast<int>(n_occ),
              static_cast<int>(n_occ_ao), 1.0, d_qmn.ptr, static_cast<int>(n_occ_ao), d_c_occ.ptr,
              static_cast<int>(n_occ), 0.0, d_half.ptr, static_cast<int>(n_occ));
      rm_gemm_batched(sess.handle(), true, false, static_cast<int>(n_occ), static_cast<int>(n_ri),
                      static_cast<int>(n_ao), 1.0, d_half.ptr, static_cast<int>(n_occ),
                      static_cast<long long>(n_ao * n_occ), d_c_ri.ptr, static_cast<int>(n_ri), 0LL,
                      0.0, d_out.ptr, static_cast<int>(n_ri), static_cast<long long>(n_occ * n_ri),
                      static_cast<int>(B));
    }

    check_cuda(cudaMemcpyAsync(h_out.data(), d_out.ptr, B * n_occ * n_ri * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H occ_ri slab");
    check_cuda(cudaStreamSynchronize(sess.stream), "sync occ_ri slab");

    for (Size b = 0; b < B; ++b) {
      const Size a = q0 + b;
      for (Size i = 0; i < n_occ; ++i) {
        std::memcpy(out_by_occ[i].data() + a * n_ri, h_out.data() + (b * n_occ + i) * n_ri,
                    n_ri * sizeof(double));
      }
    }
  }
  drain.disarm();
}

void transform_obs_mo_three_center_cuda(int device_id, const double* ao_three_center_mnq,
                                        Size n_ri_ao, Size n_obs_ao, Size n_aux,
                                        std::span<const double> c_obs, Size n_mo,
                                        double* out_aux_mo_mo, Size device_budget_bytes) {
  F12ProfileScope prof("ao_to_mo_obs_cuda", /*gpu_sync=*/true);
  if (n_obs_ao == 0 || n_aux == 0 || n_mo == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id);

  const Size obs_sq = n_obs_ao * n_obs_ao;
  const Size mo_sq = n_mo * n_mo;
  const Size budget = effective_slab_budget(device_budget_bytes);
  const Size fixed_bytes = n_obs_ao * n_mo * sizeof(double);
  const Size bytes_per_q = (2 * obs_sq + n_obs_ao * n_mo + mo_sq) * sizeof(double);
  const Size slab_q = std::min<Size>(
      n_aux, std::max<Size>(1, (budget > fixed_bytes ? (budget - fixed_bytes) : bytes_per_q) /
                                   std::max<Size>(1, bytes_per_q)));

  DevBuf<double> d_c_obs, d_mnb, d_qmn, d_half, d_out;
  d_c_obs.ensure(n_obs_ao * n_mo);
  d_mnb.ensure(obs_sq * slab_q);
  d_qmn.ensure(slab_q * obs_sq);
  d_half.ensure(slab_q * n_obs_ao * n_mo);
  d_out.ensure(slab_q * mo_sq);

  const bool direct_host = (n_ri_ao == n_obs_ao && slab_q == n_aux);
  std::vector<double> h_mnb;
  if (!direct_host) h_mnb.resize(obs_sq * slab_q);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  check_cuda(cudaMemcpyAsync(d_c_obs.ptr, c_obs.data(), n_obs_ao * n_mo * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_obs");

  for (Size q0 = 0; q0 < n_aux; q0 += slab_q) {
    const Size B = std::min(slab_q, n_aux - q0);
    const double* src_ptr = ao_three_center_mnq;
    if (!direct_host) {
      pack_host_obs_mnq_slab(ao_three_center_mnq, n_ri_ao, n_obs_ao, n_aux, q0, B, h_mnb.data());
      src_ptr = h_mnb.data();
    }
    check_cuda(cudaMemcpyAsync(d_mnb.ptr, src_ptr, obs_sq * B * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D obs slab");
    k_transpose_mnq_to_qmn<><<<grid_for(obs_sq * B), kThreads, 0, sess.stream>>>(
        d_mnb.ptr, d_qmn.ptr, n_obs_ao, n_obs_ao, B);
    check_cuda(cudaGetLastError(), "k_transpose_mnq_to_qmn(obs)");

    // Step 1: d_half[B*n_obs_ao, n_mo] = d_qmn[B*n_obs_ao, n_obs_ao] * d_c_obs[n_obs_ao, n_mo]
    rm_gemm(sess.handle(), false, false, static_cast<int>(B * n_obs_ao), static_cast<int>(n_mo),
            static_cast<int>(n_obs_ao), 1.0, d_qmn.ptr, static_cast<int>(n_obs_ao), d_c_obs.ptr,
            static_cast<int>(n_mo), 0.0, d_half.ptr, static_cast<int>(n_mo));

    // Step 2: d_out[b, n_mo, n_mo] = d_c_obs^T [n_mo, n_obs_ao] * d_half[b, n_obs_ao, n_mo]
    rm_gemm_batched(sess.handle(), true, false, static_cast<int>(n_mo), static_cast<int>(n_mo),
                    static_cast<int>(n_obs_ao), 1.0, d_c_obs.ptr, static_cast<int>(n_mo), 0LL,
                    d_half.ptr, static_cast<int>(n_mo), static_cast<long long>(n_obs_ao * n_mo),
                    0.0, d_out.ptr, static_cast<int>(n_mo), static_cast<long long>(mo_sq),
                    static_cast<int>(B));

    check_cuda(cudaMemcpyAsync(out_aux_mo_mo + q0 * mo_sq, d_out.ptr, B * mo_sq * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H obs_mo slab");
    check_cuda(cudaStreamSynchronize(sess.stream), "sync obs_mo slab");
  }
  drain.disarm();
}

void pullback_occ_ri_three_center_cuda(int device_id, const double* bar_t_occ_full,
                                       const double* ao_three_center_mnq, Size n_ao, Size row_begin,
                                       Size row_count, std::span<const double> c_occ_ri,
                                       std::span<const double> c_ri, Size n_occ, Size n_ri,
                                       std::vector<double>& bar_c_ri_io,
                                       std::vector<double>& bar_3c_ao_mnq_io,
                                       Size device_budget_bytes, bool compensated_c_ri,
                                       std::vector<double>* bar_c_ri_lo_io, Size n_occ_ao) {
  if (n_occ_ao > n_ao) throw std::invalid_argument("occupied AO rows exceed the AO dimension");
  if (n_occ_ao == 0) n_occ_ao = n_ao;
  F12ProfileScope prof("pullback_occ_3c_cuda", /*gpu_sync=*/true);
  if (n_ao == 0 || row_count == 0 || n_occ == 0 || n_ri == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id, /*use_blas=*/!compensated_c_ri);

  const Size ao_panel = n_occ_ao * n_ao;
  const Size occ_coefficients = n_occ_ao * n_occ;
  const bool keep_lo = (compensated_c_ri && bar_c_ri_lo_io != nullptr);
  const Size budget = effective_slab_budget(device_budget_bytes);
  const Size fixed_bytes =
      ((compensated_c_ri ? 3 : 2) * occ_coefficients + (keep_lo ? 3 : 2) * n_ao * n_ri) *
      sizeof(double);
  // Each slab has two AO panels, the incoming seed, and W, H and H_t. FP64 also stages bar_C_occ.
  const Size intermediates =
      compensated_c_ri ? 6 * n_ao * n_occ : 3 * n_ao * n_occ + occ_coefficients;
  const Size bytes_per_q = (2 * ao_panel + n_occ * n_ri + intermediates) * sizeof(double);
  const Size slab_q = std::min<Size>(
      row_count, std::max<Size>(1, (budget > fixed_bytes ? (budget - fixed_bytes) : bytes_per_q) /
                                       std::max<Size>(1, bytes_per_q)));

  DevBuf<double> d_c_occ, d_c_ri, d_bar_c_occ, d_bar_c_occ_lo, d_bar_c_ri, d_bar_c_ri_lo;
  DevBuf<double> d_mnb, d_qmn, d_bt, d_W, d_W_lo, d_H, d_H_lo, d_H_t, d_H_t_lo, d_tmp_occ;
  d_c_occ.ensure(occ_coefficients);
  d_c_ri.ensure(n_ao * n_ri);
  d_bar_c_occ.ensure(occ_coefficients);
  if (compensated_c_ri) d_bar_c_occ_lo.ensure(occ_coefficients);
  d_bar_c_ri.ensure(n_ao * n_ri);
  if (keep_lo) d_bar_c_ri_lo.ensure(n_ao * n_ri);
  d_mnb.ensure(ao_panel * slab_q);
  d_qmn.ensure(slab_q * ao_panel);
  d_bt.ensure(slab_q * n_occ * n_ri);
  d_W.ensure(slab_q * n_occ * n_ao);
  d_H.ensure(slab_q * n_ao * n_occ);
  d_H_t.ensure(slab_q * n_ao * n_occ);
  if (compensated_c_ri) {
    d_W_lo.ensure(slab_q * n_occ * n_ao);
    d_H_lo.ensure(slab_q * n_ao * n_occ);
    d_H_t_lo.ensure(slab_q * n_ao * n_occ);
  } else {
    d_tmp_occ.ensure(slab_q * occ_coefficients);
  }

  std::vector<double> h_mnb;
  if (slab_q < row_count) h_mnb.resize(ao_panel * slab_q);
  std::vector<double> h_bar_mnb(ao_panel * slab_q);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  check_cuda(cudaMemcpyAsync(d_c_occ.ptr, c_occ_ri.data(), occ_coefficients * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_occ");
  check_cuda(cudaMemcpyAsync(d_c_ri.ptr, c_ri.data(), n_ao * n_ri * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_ri");
  check_cuda(cudaMemsetAsync(d_bar_c_occ.ptr, 0, occ_coefficients * sizeof(double), sess.stream),
             "zero bar_c_occ");
  if (compensated_c_ri) {
    check_cuda(
        cudaMemsetAsync(d_bar_c_occ_lo.ptr, 0, occ_coefficients * sizeof(double), sess.stream),
        "zero bar_c_occ_lo");
  }
  check_cuda(cudaMemsetAsync(d_bar_c_ri.ptr, 0, n_ao * n_ri * sizeof(double), sess.stream),
             "zero bar_c_ri");
  if (keep_lo) {
    check_cuda(cudaMemsetAsync(d_bar_c_ri_lo.ptr, 0, n_ao * n_ri * sizeof(double), sess.stream),
               "zero bar_c_ri_lo");
  }

  for (Size lq0 = 0; lq0 < row_count; lq0 += slab_q) {
    const Size B = std::min(slab_q, row_count - lq0);
    const double* src_ao = ao_three_center_mnq;
    if (slab_q < row_count) {
      pack_host_mnq_slab(ao_three_center_mnq, ao_panel, row_count, lq0, B, h_mnb.data());
      src_ao = h_mnb.data();
    }
    check_cuda(cudaMemcpyAsync(d_mnb.ptr, src_ao, ao_panel * B * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D ao slab");
    check_cuda(
        cudaMemcpyAsync(d_bt.ptr, bar_t_occ_full + (row_begin + lq0) * n_occ * n_ri,
                        B * n_occ * n_ri * sizeof(double), cudaMemcpyHostToDevice, sess.stream),
        "H2D bt slab");

    k_transpose_mnq_to_qmn<><<<grid_for(ao_panel * B), kThreads, 0, sess.stream>>>(
        d_mnb.ptr, d_qmn.ptr, n_occ_ao, n_ao, B);
    check_cuda(cudaGetLastError(), "k_transpose_mnq_to_qmn(pb)");

    // With A shaped [n_occ_ao, n_ao], form W = bar_T C_ri^T and accumulate
    // bar_C_occ = A W^T, bar_C_ri = (A^T C_occ) bar_T, and bar_A = C_occ W.
    if (compensated_c_ri) {
      launch_dd_gemm_f64_stream(false, true, B * n_occ, n_ao, n_ri, d_bt.ptr, n_ri, d_c_ri.ptr,
                                n_ri, 0.0, d_W.ptr, n_ao, sess.stream, d_W_lo.ptr);
      launch_accum_ao_wt_dd_stream(B, n_ao, n_occ_ao, n_occ, d_qmn.ptr, d_W.ptr, d_W_lo.ptr,
                                   d_bar_c_occ.ptr, d_bar_c_occ_lo.ptr, sess.stream);
      k_transpose_mnq_to_qmn<true><<<grid_for(ao_panel * B), kThreads, 0, sess.stream>>>(
          d_mnb.ptr, d_qmn.ptr, n_occ_ao, n_ao, B);
      check_cuda(cudaGetLastError(), "k_transpose_mnq_to_qmn(pb, transposed AO)");
      launch_dd_gemm_f64_stream(false, false, B * n_ao, n_occ, n_occ_ao, d_qmn.ptr, n_occ_ao,
                                d_c_occ.ptr, n_occ, 0.0, d_H.ptr, n_occ, sess.stream, d_H_lo.ptr);
      k_repack_b_ao_occ_to_ao_bocc<<<grid_for(B * n_ao * n_occ), kThreads, 0, sess.stream>>>(
          d_H.ptr, d_H_t.ptr, B, n_ao, n_occ);
      k_repack_b_ao_occ_to_ao_bocc<<<grid_for(B * n_ao * n_occ), kThreads, 0, sess.stream>>>(
          d_H_lo.ptr, d_H_t_lo.ptr, B, n_ao, n_occ);
      check_cuda(cudaGetLastError(), "k_repack_b_ao_occ_to_ao_bocc(dd)");
      launch_dd_gemm_f64_stream(false, false, n_ao, n_ri, B * n_occ, d_H_t.ptr, B * n_occ, d_bt.ptr,
                                n_ri, 1.0, d_bar_c_ri.ptr, n_ri, sess.stream,
                                keep_lo ? d_bar_c_ri_lo.ptr : nullptr, d_H_t_lo.ptr);
      launch_bar_ao_c_occ_w_dd_stream(B, n_ao, n_occ_ao, n_occ, d_c_occ.ptr, d_W.ptr, d_W_lo.ptr,
                                      d_mnb.ptr, sess.stream);
    } else {
      rm_gemm(sess.handle(), false, true, static_cast<int>(B * n_occ), static_cast<int>(n_ao),
              static_cast<int>(n_ri), 1.0, d_bt.ptr, static_cast<int>(n_ri), d_c_ri.ptr,
              static_cast<int>(n_ri), 0.0, d_W.ptr, static_cast<int>(n_ao));
      rm_gemm_batched(sess.handle(), false, true, static_cast<int>(n_occ_ao),
                      static_cast<int>(n_occ), static_cast<int>(n_ao), 1.0, d_qmn.ptr,
                      static_cast<int>(n_ao), static_cast<long long>(ao_panel), d_W.ptr,
                      static_cast<int>(n_ao), static_cast<long long>(n_occ * n_ao), 0.0,
                      d_tmp_occ.ptr, static_cast<int>(n_occ),
                      static_cast<long long>(occ_coefficients), static_cast<int>(B));
      k_reduce_batch_add<<<grid_for(occ_coefficients), kThreads, 0, sess.stream>>>(
          d_tmp_occ.ptr, d_bar_c_occ.ptr, B, occ_coefficients);
      check_cuda(cudaGetLastError(), "k_reduce_batch_add(bar_c_occ)");
      rm_gemm_batched(sess.handle(), true, false, static_cast<int>(n_ao), static_cast<int>(n_occ),
                      static_cast<int>(n_occ_ao), 1.0, d_qmn.ptr, static_cast<int>(n_ao),
                      static_cast<long long>(ao_panel), d_c_occ.ptr, static_cast<int>(n_occ), 0LL,
                      0.0, d_H.ptr, static_cast<int>(n_occ), static_cast<long long>(n_ao * n_occ),
                      static_cast<int>(B));
      k_repack_b_ao_occ_to_ao_bocc<<<grid_for(B * n_ao * n_occ), kThreads, 0, sess.stream>>>(
          d_H.ptr, d_H_t.ptr, B, n_ao, n_occ);
      check_cuda(cudaGetLastError(), "k_repack_b_ao_occ_to_ao_bocc");
      rm_gemm(sess.handle(), false, false, static_cast<int>(n_ao), static_cast<int>(n_ri),
              static_cast<int>(B * n_occ), 1.0, d_H_t.ptr, static_cast<int>(B * n_occ), d_bt.ptr,
              static_cast<int>(n_ri), 1.0, d_bar_c_ri.ptr, static_cast<int>(n_ri));
      rm_gemm_batched(sess.handle(), false, false, static_cast<int>(n_occ_ao),
                      static_cast<int>(n_ao), static_cast<int>(n_occ), 1.0, d_c_occ.ptr,
                      static_cast<int>(n_occ), 0LL, d_W.ptr, static_cast<int>(n_ao),
                      static_cast<long long>(n_occ * n_ao), 0.0, d_qmn.ptr, static_cast<int>(n_ao),
                      static_cast<long long>(ao_panel), static_cast<int>(B));
      k_transpose_qmn_to_mnq<<<grid_for(ao_panel * B), kThreads, 0, sess.stream>>>(
          d_qmn.ptr, d_mnb.ptr, ao_panel, B);
      check_cuda(cudaGetLastError(), "k_transpose_qmn_to_mnq(pb)");
    }

    check_cuda(cudaMemcpyAsync(h_bar_mnb.data(), d_mnb.ptr, ao_panel * B * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H bar_ao slab");
    check_cuda(cudaStreamSynchronize(sess.stream), "sync bar_ao slab");

    if (lq0 == 0 && B == row_count) {
      for (Size k = 0; k < ao_panel * row_count; ++k) {
        bar_3c_ao_mnq_io[k] += h_bar_mnb[k];
      }
    } else {
      for (Size mn = 0; mn < ao_panel; ++mn) {
        double* dst = bar_3c_ao_mnq_io.data() + mn * row_count + lq0;
        const double* src = h_bar_mnb.data() + mn * B;
        for (Size b = 0; b < B; ++b) dst[b] += src[b];
      }
    }
  }

  drain.disarm();

  std::vector<double> h_bar_c_occ(occ_coefficients, 0.0);
  std::vector<double> h_bar_c_occ_lo(compensated_c_ri ? occ_coefficients : 0, 0.0);
  std::vector<double> h_bar_c_ri(n_ao * n_ri, 0.0);
  std::vector<double> h_bar_c_ri_lo(keep_lo ? n_ao * n_ri : 0, 0.0);
  runtime::CudaStreamDrainGuard post_drain(sess.stream, /*active=*/true);
  check_cuda(cudaMemcpyAsync(h_bar_c_occ.data(), d_bar_c_occ.ptr, occ_coefficients * sizeof(double),
                             cudaMemcpyDeviceToHost, sess.stream),
             "D2H bar_c_occ");
  if (compensated_c_ri) {
    check_cuda(
        cudaMemcpyAsync(h_bar_c_occ_lo.data(), d_bar_c_occ_lo.ptr,
                        occ_coefficients * sizeof(double), cudaMemcpyDeviceToHost, sess.stream),
        "D2H bar_c_occ_lo");
  }
  check_cuda(cudaMemcpyAsync(h_bar_c_ri.data(), d_bar_c_ri.ptr, n_ao * n_ri * sizeof(double),
                             cudaMemcpyDeviceToHost, sess.stream),
             "D2H bar_c_ri");
  if (keep_lo) {
    check_cuda(cudaMemcpyAsync(h_bar_c_ri_lo.data(), d_bar_c_ri_lo.ptr,
                               n_ao * n_ri * sizeof(double), cudaMemcpyDeviceToHost, sess.stream),
               "D2H bar_c_ri_lo");
  }
  check_cuda(cudaStreamSynchronize(sess.stream), "sync bar_c_ri");
  post_drain.disarm();

  if (keep_lo) {
    auto add_dd_host = [](double& hi, double& lo, double x_hi, double x_lo) noexcept {
      const double s = hi + x_hi;
      const double v = s - hi;
      const double e = (hi - (s - v)) + (x_hi - v);
      const double t = lo + x_lo + e;
      hi = s + t;
      lo = (s - hi) + t;
    };
    auto& lo_vec = *bar_c_ri_lo_io;
    for (Size mu = 0; mu < n_occ_ao; ++mu) {
      for (Size i = 0; i < n_occ; ++i) {
        const Size oi = mu * n_occ + i;
        add_dd_host(bar_c_ri_io[mu * n_ri + i], lo_vec[mu * n_ri + i], h_bar_c_occ[oi],
                    h_bar_c_occ_lo[oi]);
      }
    }
    for (Size idx = 0; idx < h_bar_c_ri.size(); ++idx) {
      add_dd_host(bar_c_ri_io[idx], lo_vec[idx], h_bar_c_ri[idx], h_bar_c_ri_lo[idx]);
    }
  } else {
    for (Size mu = 0; mu < n_occ_ao; ++mu) {
      for (Size i = 0; i < n_occ; ++i) {
        bar_c_ri_io[mu * n_ri + i] +=
            h_bar_c_occ[mu * n_occ + i] + (compensated_c_ri ? h_bar_c_occ_lo[mu * n_occ + i] : 0.0);
      }
    }
    for (Size idx = 0; idx < h_bar_c_ri.size(); ++idx) {
      bar_c_ri_io[idx] += h_bar_c_ri[idx];
    }
  }
}

void pullback_obs_mo_three_center_cuda(int device_id, const double* bar_raw_obs_full,
                                       const double* ao_three_center_mnq, Size n_ri_ao,
                                       Size n_obs_ao, Size row_begin, Size row_count,
                                       std::span<const double> c_obs, Size n_mo, Size n_ri,
                                       std::vector<double>& bar_c_ri_io,
                                       std::vector<double>& bar_3c_ao_mnq_io,
                                       Size device_budget_bytes) {
  F12ProfileScope prof("pullback_obs_3c_cuda", /*gpu_sync=*/true);
  if (n_obs_ao == 0 || row_count == 0 || n_mo == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id);

  const Size obs_sq = n_obs_ao * n_obs_ao;
  const Size mo_sq = n_mo * n_mo;
  const Size budget = effective_slab_budget(device_budget_bytes);
  const Size fixed_bytes = 2 * n_obs_ao * n_mo * sizeof(double);
  const Size bytes_per_q = (2 * obs_sq + 2 * mo_sq + 2 * n_obs_ao * n_mo) * sizeof(double);
  const Size slab_q = std::min<Size>(
      row_count, std::max<Size>(1, (budget > fixed_bytes ? (budget - fixed_bytes) : bytes_per_q) /
                                       std::max<Size>(1, bytes_per_q)));

  DevBuf<double> d_c_obs, d_bar_c_obs, d_mnb, d_qmn, d_bm, d_bsym, d_tmp, d_tmp2;
  d_c_obs.ensure(n_obs_ao * n_mo);
  d_bar_c_obs.ensure(n_obs_ao * n_mo);
  d_mnb.ensure(obs_sq * slab_q);
  d_qmn.ensure(slab_q * obs_sq);
  d_bm.ensure(slab_q * mo_sq);
  d_bsym.ensure(slab_q * mo_sq);
  d_tmp.ensure(slab_q * n_obs_ao * n_mo);
  d_tmp2.ensure(slab_q * n_obs_ao * n_mo);

  const bool direct_host = (n_ri_ao == n_obs_ao && slab_q == row_count);
  std::vector<double> h_mnb;
  if (!direct_host) h_mnb.resize(obs_sq * slab_q);
  std::vector<double> h_bar_mnb(obs_sq * slab_q);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  check_cuda(cudaMemcpyAsync(d_c_obs.ptr, c_obs.data(), n_obs_ao * n_mo * sizeof(double),
                             cudaMemcpyHostToDevice, sess.stream),
             "H2D c_obs");
  check_cuda(cudaMemsetAsync(d_bar_c_obs.ptr, 0, n_obs_ao * n_mo * sizeof(double), sess.stream),
             "zero bar_c_obs");

  for (Size lq0 = 0; lq0 < row_count; lq0 += slab_q) {
    const Size B = std::min(slab_q, row_count - lq0);
    const double* src_ao = ao_three_center_mnq;
    if (!direct_host) {
      pack_host_obs_mnq_slab(ao_three_center_mnq, n_ri_ao, n_obs_ao, row_count, lq0, B,
                             h_mnb.data());
      src_ao = h_mnb.data();
    }
    check_cuda(cudaMemcpyAsync(d_mnb.ptr, src_ao, obs_sq * B * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D ao_obs slab");
    check_cuda(cudaMemcpyAsync(d_bm.ptr, bar_raw_obs_full + (row_begin + lq0) * mo_sq,
                               B * mo_sq * sizeof(double), cudaMemcpyHostToDevice, sess.stream),
               "H2D bm slab");
    k_transpose_mnq_to_qmn<><<<grid_for(obs_sq * B), kThreads, 0, sess.stream>>>(
        d_mnb.ptr, d_qmn.ptr, n_obs_ao, n_obs_ao, B);
    k_symmetrize_batch<<<grid_for(B * mo_sq), kThreads, 0, sess.stream>>>(d_bm.ptr, d_bsym.ptr, B,
                                                                          n_mo);
    check_cuda(cudaGetLastError(), "obs_pb prep");

    // 1. d_tmp[B*n_obs_ao, n_mo] = AO_obs * C_obs; d_tmp2[b] = d_tmp[b] * bsym[b]; bar_c_obs +=
    // sum_b d_tmp2[b]
    rm_gemm(sess.handle(), false, false, static_cast<int>(B * n_obs_ao), static_cast<int>(n_mo),
            static_cast<int>(n_obs_ao), 1.0, d_qmn.ptr, static_cast<int>(n_obs_ao), d_c_obs.ptr,
            static_cast<int>(n_mo), 0.0, d_tmp.ptr, static_cast<int>(n_mo));
    rm_gemm_batched(sess.handle(), false, false, static_cast<int>(n_obs_ao), static_cast<int>(n_mo),
                    static_cast<int>(n_mo), 1.0, d_tmp.ptr, static_cast<int>(n_mo),
                    static_cast<long long>(n_obs_ao * n_mo), d_bsym.ptr, static_cast<int>(n_mo),
                    static_cast<long long>(mo_sq), 0.0, d_tmp2.ptr, static_cast<int>(n_mo),
                    static_cast<long long>(n_obs_ao * n_mo), static_cast<int>(B));
    k_reduce_batch_add<<<grid_for(n_obs_ao * n_mo), kThreads, 0, sess.stream>>>(
        d_tmp2.ptr, d_bar_c_obs.ptr, B, n_obs_ao * n_mo);
    check_cuda(cudaGetLastError(), "k_reduce_batch_add(bar_c_obs)");

    // 2. d_tmp[b] = C_obs * bm[b]; d_qmn[b] = d_tmp[b] * C_obs^T
    rm_gemm_batched(sess.handle(), false, false, static_cast<int>(n_obs_ao), static_cast<int>(n_mo),
                    static_cast<int>(n_mo), 1.0, d_c_obs.ptr, static_cast<int>(n_mo), 0LL, d_bm.ptr,
                    static_cast<int>(n_mo), static_cast<long long>(mo_sq), 0.0, d_tmp.ptr,
                    static_cast<int>(n_mo), static_cast<long long>(n_obs_ao * n_mo),
                    static_cast<int>(B));
    rm_gemm_batched(sess.handle(), false, true, static_cast<int>(n_obs_ao),
                    static_cast<int>(n_obs_ao), static_cast<int>(n_mo), 1.0, d_tmp.ptr,
                    static_cast<int>(n_mo), static_cast<long long>(n_obs_ao * n_mo), d_c_obs.ptr,
                    static_cast<int>(n_mo), 0LL, 0.0, d_qmn.ptr, static_cast<int>(n_obs_ao),
                    static_cast<long long>(obs_sq), static_cast<int>(B));
    k_transpose_qmn_to_mnq<<<grid_for(obs_sq * B), kThreads, 0, sess.stream>>>(d_qmn.ptr, d_mnb.ptr,
                                                                               obs_sq, B);
    check_cuda(cudaGetLastError(), "obs_pb transpose");

    check_cuda(cudaMemcpyAsync(h_bar_mnb.data(), d_mnb.ptr, obs_sq * B * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H bar_obs slab");
    check_cuda(cudaStreamSynchronize(sess.stream), "sync bar_obs slab");

    for (Size mu = 0; mu < n_obs_ao; ++mu) {
      for (Size nu = 0; nu < n_obs_ao; ++nu) {
        double* dst = bar_3c_ao_mnq_io.data() + (mu * n_ri_ao + nu) * row_count + lq0;
        const double* src = h_bar_mnb.data() + (mu * n_obs_ao + nu) * B;
        for (Size b = 0; b < B; ++b) dst[b] += src[b];
      }
    }
  }

  drain.disarm();

  std::vector<double> h_bar_c_obs(n_obs_ao * n_mo, 0.0);
  runtime::CudaStreamDrainGuard post_drain(sess.stream, /*active=*/true);
  check_cuda(cudaMemcpyAsync(h_bar_c_obs.data(), d_bar_c_obs.ptr, n_obs_ao * n_mo * sizeof(double),
                             cudaMemcpyDeviceToHost, sess.stream),
             "D2H bar_c_obs");
  check_cuda(cudaStreamSynchronize(sess.stream), "sync bar_c_obs");
  post_drain.disarm();

  for (Size mu = 0; mu < n_obs_ao; ++mu) {
    for (Size p = 0; p < n_mo; ++p) {
      bar_c_ri_io[mu * n_ri + p] += h_bar_c_obs[mu * n_mo + p];
    }
  }
}

namespace {

struct DdVal {
  double hi{0.0};
  double lo{0.0};
};

__device__ __forceinline__ void dd_renorm(DdVal& acc) {
  const double hi = __dadd_rn(acc.hi, acc.lo);
  acc.lo = __dadd_rn(__dsub_rn(acc.hi, hi), acc.lo);
  acc.hi = hi;
}

__device__ __forceinline__ void dd_add_dd(DdVal& a, const DdVal& b) {
  const double s = __dadd_rn(a.hi, b.hi);
  const double v = __dsub_rn(s, a.hi);
  const double e = __dadd_rn(__dsub_rn(a.hi, __dsub_rn(s, v)), __dsub_rn(b.hi, v));
  const double t = __dadd_rn(__dadd_rn(a.lo, b.lo), e);
  const double hi = __dadd_rn(s, t);
  a.lo = __dadd_rn(__dsub_rn(s, hi), t);
  a.hi = hi;
}

__device__ __forceinline__ void dd_scale(DdVal& value, double scale) {
  const double product = __dmul_rn(value.hi, scale);
  const double error = __fma_rn(value.hi, scale, -product);
  value.lo = __fma_rn(value.lo, scale, error);
  value.hi = product;
  dd_renorm(value);
}

__device__ __forceinline__ void store_dd_gemm(DdVal acc, double alpha, double beta, double* out_hi,
                                              double* out_lo) {
  if (alpha != 1.0) dd_scale(acc, alpha);
  if (beta != 0.0) {
    DdVal previous{*out_hi, out_lo != nullptr ? *out_lo : 0.0};
    if (beta != 1.0) dd_scale(previous, beta);
    dd_add_dd(acc, previous);
  }
  if (out_lo != nullptr) {
    *out_hi = acc.hi;
    *out_lo = acc.lo;
  } else {
    *out_hi = __dadd_rn(acc.hi, acc.lo);
  }
}

// Fast 9-op inner-loop Dekker/Shewchuk FMA; pair with dd_renorm() once per 16-element tile.
__device__ __forceinline__ void dd_fma_fast(DdVal& acc, double a, double b) {
  const double p = __dmul_rn(a, b);
  const double e = __fma_rn(a, b, -p);
  const double s = __dadd_rn(acc.hi, p);
  const double v = __dsub_rn(s, acc.hi);
  const double q = __dadd_rn(__dsub_rn(acc.hi, __dsub_rn(s, v)), __dsub_rn(p, v));
  acc.hi = s;
  acc.lo = __dadd_rn(acc.lo, __dadd_rn(e, q));
}

// Fast 10-op w * (x_hi + x_lo): w * x_lo is O(2^-53) relative to w * x_hi, so folding directly
// into acc.lo preserves full 106-bit accuracy with 3.6x fewer FP64 instructions.
__device__ __forceinline__ void dd_fma_dd_fast(DdVal& acc, double w, double x_hi, double x_lo) {
  dd_fma_fast(acc, w, x_hi);
  acc.lo = __fma_rn(w, x_lo, acc.lo);
}

// 2x2 register-blocked 106-bit DD-GEMM: each 16x16 block computes a 32x32 output tile.
// Supports both single (grid.z == 1, strides == 0) and strided-batched (grid.z == batch) launches.
__global__ void k_dd_gemm_tiled(bool trans_a, bool trans_b, Size m, Size n, Size k, double alpha,
                                const double* __restrict__ a, Size lda,
                                const double* __restrict__ b, Size ldb, double beta,
                                double* __restrict__ c, Size ldc, Size stride_a = 0,
                                Size stride_b = 0, Size stride_c = 0) {
  __shared__ double sh_a[32][17];
  __shared__ double sh_b[16][33];

  const Size b_idx = Size(blockIdx.z);
  a += b_idx * stride_a;
  b += b_idx * stride_b;
  c += b_idx * stride_c;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const Size row0 = Size(blockIdx.y) * 32 + ty;
  const Size row1 = row0 + 16;
  const Size col0 = Size(blockIdx.x) * 32 + tx;
  const Size col1 = col0 + 16;

  DdVal c00{0.0, 0.0}, c01{0.0, 0.0}, c10{0.0, 0.0}, c11{0.0, 0.0};

  for (Size k0 = 0; k0 < k; k0 += 16) {
    const Size ka = k0 + tx;
    const Size kb = k0 + ty;
    sh_a[ty][tx] = (row0 < m && ka < k) ? (trans_a ? a[ka * lda + row0] : a[row0 * lda + ka]) : 0.0;
    sh_a[ty + 16][tx] =
        (row1 < m && ka < k) ? (trans_a ? a[ka * lda + row1] : a[row1 * lda + ka]) : 0.0;
    sh_b[ty][tx] = (col0 < n && kb < k) ? (trans_b ? b[col0 * ldb + kb] : b[kb * ldb + col0]) : 0.0;
    sh_b[ty][tx + 16] =
        (col1 < n && kb < k) ? (trans_b ? b[col1 * ldb + kb] : b[kb * ldb + col1]) : 0.0;
    __syncthreads();

    const int k_lim = static_cast<int>((k - k0) < 16 ? (k - k0) : 16);
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t >= k_lim) break;
      const double a0 = sh_a[ty][t];
      const double a1 = sh_a[ty + 16][t];
      const double b0 = sh_b[t][tx];
      const double b1 = sh_b[t][tx + 16];
      dd_fma_fast(c00, a0, b0);
      dd_fma_fast(c01, a0, b1);
      dd_fma_fast(c10, a1, b0);
      dd_fma_fast(c11, a1, b1);
    }
    dd_renorm(c00);
    dd_renorm(c01);
    dd_renorm(c10);
    dd_renorm(c11);
    __syncthreads();
  }

  auto store = [&](Size r, Size col, const DdVal& acc) {
    if (r < m && col < n) {
      store_dd_gemm(acc, alpha, beta, c + r * ldc + col, nullptr);
    }
  };
  store(row0, col0, c00);
  store(row0, col1, c01);
  store(row1, col0, c10);
  store(row1, col1, c11);
}

// Shared-memory tiled, coalesced, triangle-skipping 106-bit lower whitening: out = W * rhs.
__global__ void k_whiten_lower_dd(Size naux, Size ncols, const double* __restrict__ w_lower,
                                  const double* __restrict__ rhs, bool trans_rhs,
                                  double* __restrict__ out_hi, double* __restrict__ out_lo) {
  __shared__ double sh_w[16][17];
  __shared__ double sh_r[16][17];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const Size p_base = Size(blockIdx.y) * 16;
  const Size c_base = Size(blockIdx.x) * 16;
  const Size p = p_base + ty;
  const Size col = c_base + tx;

  DdVal acc{0.0, 0.0};
  const Size p_blk_max = (p_base + 15 < naux) ? (p_base + 15) : (naux - 1);

  for (Size q0 = 0; q0 <= p_blk_max; q0 += 16) {
    const Size qw = q0 + tx;
    sh_w[ty][tx] = (p < naux && qw <= p) ? w_lower[p * naux + qw] : 0.0;
    if (trans_rhs) {
      // Coalesced load of rhs[(c_base + ty) * naux + (q0 + tx)], stored transposed into
      // sh_r[tx][ty].
      const Size c_load = c_base + ty;
      const Size q_load = q0 + tx;
      sh_r[tx][ty] = (c_load < ncols && q_load < naux) ? rhs[c_load * naux + q_load] : 0.0;
    } else {
      const Size qr = q0 + ty;
      sh_r[ty][tx] = (qr < naux && col < ncols) ? rhs[qr * ncols + col] : 0.0;
    }
    __syncthreads();

    if (p < naux && col < ncols) {
      if (q0 + 16 <= p_base) {
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          dd_fma_fast(acc, sh_w[ty][t], sh_r[t][tx]);
        }
      } else {
        const int lim =
            static_cast<int>((p + 1 > q0) ? ((p + 1 - q0 < 16) ? (p + 1 - q0) : 16) : 0);
        for (int t = 0; t < lim; ++t) {
          dd_fma_fast(acc, sh_w[ty][t], sh_r[t][tx]);
        }
      }
      dd_renorm(acc);
    }
    __syncthreads();
  }

  if (p < naux && col < ncols) {
    const Size idx = p * ncols + col;
    if (out_lo != nullptr) {
      out_hi[idx] = acc.hi;
      out_lo[idx] = acc.lo;
    } else {
      out_hi[idx] = __dadd_rn(acc.hi, acc.lo);
    }
  }
}

// Shared-memory tiled, coalesced, triangle-skipping 106-bit upper-transpose whitening: out = W^T *
// in.
__global__ void k_whiten_upper_t_dd(Size naux, Size ncols, const double* __restrict__ w_lower,
                                    const double* __restrict__ in_hi,
                                    const double* __restrict__ in_lo, double alpha, double beta,
                                    double* __restrict__ out) {
  __shared__ double sh_w[16][17];
  __shared__ double sh_hi[16][17];
  __shared__ double sh_lo[16][17];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const Size p_base = Size(blockIdx.y) * 16;
  const Size c_base = Size(blockIdx.x) * 16;
  const Size p = p_base + ty;
  const Size col = c_base + tx;
  const Size p_blk_max = (p_base + 15 < naux) ? (p_base + 15) : (naux - 1);
  const bool has_lo = (in_lo != nullptr);

  DdVal acc{0.0, 0.0};

  for (Size q0 = (p_base / 16) * 16; q0 < naux; q0 += 16) {
    // Coalesced load of w_lower[(q0 + ty) * naux + (p_base + tx)], stored transposed into
    // sh_w[tx][ty].
    const Size qw = q0 + ty;
    const Size pw = p_base + tx;
    sh_w[tx][ty] = (qw < naux && pw < naux && qw >= pw) ? w_lower[qw * naux + pw] : 0.0;

    const Size qr = q0 + ty;
    if (qr < naux && col < ncols) {
      const Size idx = qr * ncols + col;
      sh_hi[ty][tx] = in_hi[idx];
      if (has_lo) sh_lo[ty][tx] = in_lo[idx];
    } else {
      sh_hi[ty][tx] = 0.0;
      if (has_lo) sh_lo[ty][tx] = 0.0;
    }
    __syncthreads();

    if (p < naux && col < ncols) {
      const int k_lim = static_cast<int>((naux - q0 < 16) ? (naux - q0) : 16);
      if (q0 >= p_blk_max && k_lim == 16) {
        if (has_lo) {
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            dd_fma_dd_fast(acc, sh_w[ty][t], sh_hi[t][tx], sh_lo[t][tx]);
          }
        } else {
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            dd_fma_fast(acc, sh_w[ty][t], sh_hi[t][tx]);
          }
        }
      } else {
        const int t_start = (p > q0) ? static_cast<int>(p - q0) : 0;
        if (has_lo) {
          for (int t = t_start; t < k_lim; ++t) {
            dd_fma_dd_fast(acc, sh_w[ty][t], sh_hi[t][tx], sh_lo[t][tx]);
          }
        } else {
          for (int t = t_start; t < k_lim; ++t) {
            dd_fma_fast(acc, sh_w[ty][t], sh_hi[t][tx]);
          }
        }
      }
      dd_renorm(acc);
    }
    __syncthreads();
  }

  if (p < naux && col < ncols) {
    const Size dst_idx = p * ncols + col;
    const double val = alpha * __dadd_rn(acc.hi, acc.lo);
    out[dst_idx] = (beta == 0.0) ? val : (beta * out[dst_idx] + val);
  }
}

struct DdGemmThreadCache {
  // Per-thread bounded resident device (32 MiB) & pinned host staging (12 MiB) caps so up to 6
  // concurrent pair-worker streams stay <= 192 MiB VRAM / 72 MiB host pinned and release on join.
  static constexpr Size kMaxTotalCachedBytes = Size(32) << 20;
  static constexpr Size kMaxTotalCachedElems = kMaxTotalCachedBytes / sizeof(double);
  static constexpr Size kMaxPinnedSlotBytes = Size(4) << 20;
  static constexpr Size kMaxPinnedSlotElems = kMaxPinnedSlotBytes / sizeof(double);

  int device_id{-1};
  cudaStream_t stream{nullptr};
  std::optional<tensor::CudaContractionContext> blas;
  DevBuf<double> d_a{};
  DevBuf<double> d_b{};
  DevBuf<double> d_c{};
  PinnedHostBuf<double> h_a{};
  PinnedHostBuf<double> h_b{};
  PinnedHostBuf<double> h_c{};

  ~DdGemmThreadCache() { release(); }

  void release() noexcept {
    if (device_id < 0 && stream == nullptr && !blas.has_value() && d_a.ptr == nullptr &&
        d_b.ptr == nullptr && d_c.ptr == nullptr && h_a.cap == 0 && h_b.cap == 0 && h_c.cap == 0) {
      return;
    }
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (device_id >= 0) {
      static_cast<void>(cudaSetDevice(device_id));
    }
    if (stream != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream));
    }
    generativeqc::tensor::release_thread_ozaki_workspace();
    blas.reset();
    d_a.reset();
    d_b.reset();
    d_c.reset();
    h_a.reset();
    h_b.reset();
    h_c.reset();
    if (stream != nullptr) {
      static_cast<void>(cudaStreamDestroy(stream));
      stream = nullptr;
    }
    if (have_prev && prev_dev >= 0 && prev_dev != device_id) {
      static_cast<void>(cudaSetDevice(prev_dev));
    }
    device_id = -1;
  }

  void ensure_device(int dev) {
    if (device_id == dev && stream != nullptr) return;
    release();
    check_cuda(cudaSetDevice(dev), "dd_gemm_cuda cudaSetDevice");
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    device_id = dev;
  }

  cublasHandle_t try_get_blas() noexcept {
    if (blas && blas->handle() != nullptr) return blas->handle();
    if (stream == nullptr) return nullptr;
    try {
      blas.emplace();
      if (!blas->prepare(stream, tensor::CudaContractionContext::kOptionalWorkspaceBytes) ||
          blas->handle() == nullptr) {
        blas.reset();
        return nullptr;
      }
      return blas->handle();
    } catch (...) {
      blas.reset();
      return nullptr;
    }
  }

  double* acquire(DevBuf<double>& cached, DevBuf<double>& tmp, Size elems) {
    if (elems == 0) return nullptr;
    if (elems <= cached.cap) return cached.ptr;
    const Size other_elems = (d_a.cap + d_b.cap + d_c.cap) - cached.cap;
    if (elems <= kMaxTotalCachedElems && other_elems <= kMaxTotalCachedElems - elems) {
      cached.ensure(elems);
      return cached.ptr;
    }
    tmp.ensure(elems);
    return tmp.ptr;
  }

  double* try_acquire_pinned(PinnedHostBuf<double>& slot, Size elems) {
    if (elems == 0 || elems > kMaxPinnedSlotElems) return nullptr;
    double* p = slot.ensure(elems);
    return slot.pinned ? p : nullptr;
  }
};

DdGemmThreadCache& single_dd_gemm_cache() {
  thread_local DdGemmThreadCache cache;
  return cache;
}

constexpr Size kOzakiDdReleaseThresholdBytes = Size(64) << 20;

// Calibrated admission gate for 112-bit Ozaki DD GEMM (Ozaki-I S=16 or Ozaki-II CRT30)
// over scalar k_dd_gemm_tiled.
inline bool can_use_ozaki_s16_dd(Size m, Size n, Size k, Size lda, Size ldb, Size ldc,
                                 const double* ptr_a, const double* ptr_b,
                                 const double* ptr_c) noexcept {
  constexpr Size kMinDim = 128;
  constexpr Size kMinFlops = Size(2) * 256 * 256 * 256;
  constexpr Size kIntMax = static_cast<Size>(std::numeric_limits<int>::max());
  if (m < kMinDim || n < kMinDim || k < kMinDim) return false;
  if (m > kIntMax || n > kIntMax || k > kIntMax || lda > kIntMax || ldb > kIntMax ||
      ldc > kIntMax) {
    return false;
  }
  if (ptr_c == ptr_a || ptr_c == ptr_b) return false;
  if (static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) <
      static_cast<double>(kMinFlops / 2)) {
    return false;
  }
  return true;
}

inline bool use_ozaki_ii_dd_scheme(Size m, Size n, Size k) noexcept {
  // Calibrated hybrid gate: Ozaki-II CRT30 (30 INT8 MACs) outperforms Ozaki-I S=16 (136 MACs)
  // on large-K high-MAC contractions (k >= 4096 and M*N*K >= 4e9), while S=16 avoids synchronous
  // status overhead on smaller dd_gemm_cuda shapes. Explicit env overrides remain supported.
  static const int mode = []() {
    const char* v = std::getenv("GQC_OZAKI_DD_SCHEME");
    if (v != nullptr && (v[0] == '1' || v[0] == 's' || v[0] == 'S')) return 1;  // force S=16
    if (v != nullptr && (v[0] == '2' || v[0] == 'c' || v[0] == 'C')) return 2;  // force CRT30
    return 0;  // auto hybrid: CRT30 for large-K high-MAC, S=16 for small/medium
  }();
  if (mode == 1) return false;
  if (mode == 2) return true;
  if (k < 4096) return false;
  const double mnk = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  return mnk >= 4.0e9;
}

inline bool try_ozaki_dd_gemm_device(DdGemmThreadCache& cache, bool trans_a, bool trans_b, Size m,
                                     Size n, Size k, double alpha, const double* ptr_a, Size lda,
                                     const double* ptr_b, Size ldb, double beta, double* ptr_c,
                                     Size ldc) {
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  (void)cache;
  (void)trans_a;
  (void)trans_b;
  (void)m;
  (void)n;
  (void)k;
  (void)alpha;
  (void)ptr_a;
  (void)lda;
  (void)ptr_b;
  (void)ldb;
  (void)beta;
  (void)ptr_c;
  (void)ldc;
  return false;
#else
  if (!can_use_ozaki_s16_dd(m, n, k, lda, ldb, ldc, ptr_a, ptr_b, ptr_c)) return false;
  cublasHandle_t h = cache.try_get_blas();
  if (h == nullptr) return false;
  if (use_ozaki_ii_dd_scheme(m, n, k)) {
    const cublasStatus_t st2 = generativeqc::tensor::ozaki_ii::ozaki_ii_dd_gemm_row_major_pooled(
        h, cache.stream, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
        static_cast<int>(k), alpha, ptr_a, static_cast<int>(lda), ptr_b, static_cast<int>(ldb),
        beta, ptr_c, static_cast<int>(ldc));
    return st2 == CUBLAS_STATUS_SUCCESS;
  }
  const cublasStatus_t st = generativeqc::tensor::ozaki_dd_gemm_s16_row_major_pooled(
      h, cache.stream, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
      static_cast<int>(k), alpha, ptr_a, static_cast<int>(lda), ptr_b, static_cast<int>(ldb), beta,
      ptr_c, static_cast<int>(ldc), nullptr);
  return st == CUBLAS_STATUS_SUCCESS;
#endif
}

inline void launch_scalar_dd_gemm_device(DdGemmThreadCache& cache, bool trans_a, bool trans_b,
                                         Size m, Size n, Size k, double alpha, const double* ptr_a,
                                         Size lda, const double* ptr_b, Size ldb, double beta,
                                         double* ptr_c, Size ldc, const char* context) {
  dim3 block(16, 16);
  // Slice rows so gridDim.y never exceeds CUDA's 65535 hardware limit.
  constexpr Size kMaxGridM = Size(65535) * 32;
  for (Size m0 = 0; m0 < m; m0 += kMaxGridM) {
    const Size mc = std::min(kMaxGridM, m - m0);
    const double* const a_slice = (k > 0) ? (ptr_a + (trans_a ? m0 : m0 * lda)) : ptr_a;
    dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>((mc + 31) / 32));
    k_dd_gemm_tiled<<<grid, block, 0, cache.stream>>>(trans_a, trans_b, mc, n, k, alpha, a_slice,
                                                      lda, ptr_b, ldb, beta, ptr_c + m0 * ldc, ldc);
    check_cuda(cudaGetLastError(), context);
  }
}

}  // namespace

void dd_gemm_cuda(int device_id, bool trans_a, bool trans_b, Size m, Size n, Size k, double alpha,
                  const double* a, Size lda, const double* b, Size ldb, double beta, double* c,
                  Size ldc, bool allow_ozaki_s16) {
  if (m == 0 || n == 0) return;
  // Stream already synchronizes before returning; keep gpu_sync=false so concurrent worker streams
  // are never serialized by global cudaDeviceSynchronize() barriers when profiling is enabled.
  F12ProfileScope prof("dd_gemm_cuda", /*gpu_sync=*/false);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  auto& cache = single_dd_gemm_cache();
  cache.ensure_device(device_id);
  cudaStream_t stream = cache.stream;

  try {
    const Size a_rows = trans_a ? k : m;
    const Size b_rows = trans_b ? n : k;
    const Size a_sz = a_rows * lda;
    const Size b_sz = b_rows * ldb;
    const Size c_sz = m * ldc;
    const bool alias_ab = (a == b && a_sz == b_sz);

    DevBuf<double> tmp_a, tmp_b, tmp_c;
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    double* const ptr_a = cache.acquire(cache.d_a, tmp_a, a_sz);
    double* const ptr_b = alias_ab ? ptr_a : cache.acquire(cache.d_b, tmp_b, b_sz);
    double* const ptr_c = cache.acquire(cache.d_c, tmp_c, c_sz);

    if (k > 0 && a_sz > 0) {
      double* const pa = cache.try_acquire_pinned(cache.h_a, a_sz);
      if (pa != nullptr) std::memcpy(pa, a, a_sz * sizeof(double));
      check_cuda(cudaMemcpyAsync(ptr_a, pa != nullptr ? pa : a, a_sz * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D a");
    }
    if (k > 0 && !alias_ab && b_sz > 0) {
      double* const pb = cache.try_acquire_pinned(cache.h_b, b_sz);
      if (pb != nullptr) std::memcpy(pb, b, b_sz * sizeof(double));
      check_cuda(cudaMemcpyAsync(ptr_b, pb != nullptr ? pb : b, b_sz * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D b");
    }
    double* const pc = cache.try_acquire_pinned(cache.h_c, c_sz);
    if (beta != 0.0) {
      if (pc != nullptr) std::memcpy(pc, c, c_sz * sizeof(double));
      check_cuda(cudaMemcpyAsync(ptr_c, pc != nullptr ? pc : c, c_sz * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D c");
    }

    if (!allow_ozaki_s16 || !try_ozaki_dd_gemm_device(cache, trans_a, trans_b, m, n, k, alpha,
                                                      ptr_a, lda, ptr_b, ldb, beta, ptr_c, ldc)) {
      if (allow_ozaki_s16 && beta != 0.0) {
        check_cuda(cudaMemcpyAsync(ptr_c, pc != nullptr ? pc : c, c_sz * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D c fallback");
      }
      launch_scalar_dd_gemm_device(cache, trans_a, trans_b, m, n, k, alpha, ptr_a, lda, ptr_b, ldb,
                                   beta, ptr_c, ldc, "k_dd_gemm_tiled");
    }
    check_cuda(cudaMemcpyAsync(pc != nullptr ? pc : c, ptr_c, c_sz * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "D2H c");
    check_cuda(cudaStreamSynchronize(stream), "sync dd_gemm_cuda");
    drain.disarm();
    if (generativeqc::tensor::thread_ozaki_workspace_bytes() > kOzakiDdReleaseThresholdBytes) {
      generativeqc::tensor::release_thread_ozaki_workspace();
    }
    if (pc != nullptr) std::memcpy(c, pc, c_sz * sizeof(double));
  } catch (...) {
    cache.release();
    throw;
  }
}

void apply_dense_metric_inverse_dd_cuda(int device_id, Size naux, Size cols, const double* w,
                                        const double* rhs, double* out, double alpha, double beta,
                                        Size panel_bytes) {
  if (naux == 0 || cols == 0) return;
  constexpr Size kMaxElems = std::numeric_limits<Size>::max() / sizeof(double);
  if (naux > kMaxElems / naux || cols > kMaxElems / naux || naux > 65535 * 32) {
    throw std::overflow_error("dense DD metric dimensions exceed CUDA limits");
  }
  constexpr Size kMaxPanelBytes = Size(512) << 20;
  const Size budget = panel_bytes == 0 ? kMaxPanelBytes : std::min(panel_bytes, kMaxPanelBytes);
  const Size slab = std::min(cols, budget / (2 * naux * sizeof(double)));
  if (slab == 0 || !w || !rhs || !out) {
    throw std::invalid_argument("dense DD metric needs non-null buffers and one column of scratch");
  }

  F12ProfileScope prof("dense_metric_inv_dd_cuda", /*gpu_sync=*/false);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  auto& cache = single_dd_gemm_cache();
  cache.ensure_device(device_id);
  const auto stream = cache.stream;
  try {
    DevBuf<double> tmp_a, tmp_b, tmp_c;
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    double* const dw = cache.acquire(cache.d_a, tmp_a, naux * naux);
    double* const panel = cache.acquire(cache.d_b, tmp_b, naux * slab);
    double* const mid = cache.acquire(cache.d_c, tmp_c, naux * slab);
    check_cuda(cudaMemcpyAsync(dw, w, naux * naux * sizeof(double), cudaMemcpyHostToDevice, stream),
               "H2D dense metric W");

    const Size pitch = cols * sizeof(double);
    for (Size start = 0; start < cols; start += slab) {
      const Size width = std::min(slab, cols - start);
      const Size bytes = width * sizeof(double);
      check_cuda(cudaMemcpy2DAsync(panel, bytes, rhs + start, pitch, bytes, naux,
                                   cudaMemcpyHostToDevice, stream),
                 "H2D dense metric rhs");
      // Use the original FP64 store between DD products, including at slab boundaries.
      if (!try_ozaki_dd_gemm_device(cache, false, false, naux, width, naux, 1.0, dw, naux, panel,
                                    width, 0.0, mid, width)) {
        launch_scalar_dd_gemm_device(cache, false, false, naux, width, naux, 1.0, dw, naux, panel,
                                     width, 0.0, mid, width, "dense metric W * rhs");
      }
      // The first product has consumed this panel. Reuse it for the second destination.
      if (beta != 0.0 && rhs != out) {
        check_cuda(cudaMemcpy2DAsync(panel, bytes, out + start, pitch, bytes, naux,
                                     cudaMemcpyHostToDevice, stream),
                   "H2D dense metric out");
      }
      if (!try_ozaki_dd_gemm_device(cache, true, false, naux, width, naux, alpha, dw, naux, mid,
                                    width, beta, panel, width)) {
        if (beta != 0.0) {
          check_cuda(cudaMemcpy2DAsync(panel, bytes, out + start, pitch, bytes, naux,
                                       cudaMemcpyHostToDevice, stream),
                     "H2D dense metric out fallback");
        }
        launch_scalar_dd_gemm_device(cache, true, false, naux, width, naux, alpha, dw, naux, mid,
                                     width, beta, panel, width, "dense metric W^T * tmp");
      }
      check_cuda(cudaMemcpy2DAsync(out + start, pitch, panel, bytes, bytes, naux,
                                   cudaMemcpyDeviceToHost, stream),
                 "D2H dense metric out");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync dense metric");
    drain.disarm();
    if (generativeqc::tensor::thread_ozaki_workspace_bytes() > kOzakiDdReleaseThresholdBytes) {
      generativeqc::tensor::release_thread_ozaki_workspace();
    }
  } catch (...) {
    cache.release();
    throw;
  }
}

void dd_gemm_batched_cuda(int device_id, bool trans_a, bool trans_b, Size m, Size n, Size k,
                          double alpha, const double* a, Size lda, Size stride_a, const double* b,
                          Size ldb, Size stride_b, double beta, double* c, Size ldc, Size stride_c,
                          Size batch) {
  if (m == 0 || n == 0 || batch == 0) return;
  if (batch == 1) {
    dd_gemm_cuda(device_id, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  F12ProfileScope prof("dd_gemm_cuda", /*gpu_sync=*/false);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  thread_local DdGemmThreadCache cache;
  cache.ensure_device(device_id);
  cudaStream_t stream = cache.stream;

  try {
    const Size a_rows = trans_a ? k : m;
    const Size b_rows = trans_b ? n : k;
    const Size a_one = a_rows * lda;
    const Size b_one = b_rows * ldb;
    const Size c_one = m * ldc;
    const Size a_tot = (stride_a == 0) ? a_one : ((batch - 1) * stride_a + a_one);
    const Size b_tot = (stride_b == 0) ? b_one : ((batch - 1) * stride_b + b_one);
    const Size c_tot = (batch - 1) * stride_c + c_one;
    const bool alias_ab = (a == b && a_tot == b_tot && stride_a == stride_b);

    DevBuf<double> tmp_a, tmp_b, tmp_c;
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    double* const ptr_a = cache.acquire(cache.d_a, tmp_a, a_tot);
    double* const ptr_b = alias_ab ? ptr_a : cache.acquire(cache.d_b, tmp_b, b_tot);
    double* const ptr_c = cache.acquire(cache.d_c, tmp_c, c_tot);

    if (a_tot > 0) {
      check_cuda(cudaMemcpyAsync(ptr_a, a, a_tot * sizeof(double), cudaMemcpyHostToDevice, stream),
                 "H2D batched a");
    }
    if (!alias_ab && b_tot > 0) {
      check_cuda(cudaMemcpyAsync(ptr_b, b, b_tot * sizeof(double), cudaMemcpyHostToDevice, stream),
                 "H2D batched b");
    }
    if (beta != 0.0 && c_tot > 0) {
      check_cuda(cudaMemcpyAsync(ptr_c, c, c_tot * sizeof(double), cudaMemcpyHostToDevice, stream),
                 "H2D batched c");
    }

    dim3 block(16, 16);
    constexpr Size kMaxGridZ = 32768;
    constexpr Size kMaxGridM = Size(65535) * 32;
    for (Size b0 = 0; b0 < batch; b0 += kMaxGridZ) {
      const Size bcnt = std::min(kMaxGridZ, batch - b0);
      for (Size m0 = 0; m0 < m; m0 += kMaxGridM) {
        const Size mc = std::min(kMaxGridM, m - m0);
        const double* const a_slice =
            ptr_a + b0 * stride_a + ((k > 0) ? (trans_a ? m0 : m0 * lda) : Size(0));
        dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>((mc + 31) / 32),
                  static_cast<unsigned>(bcnt));
        k_dd_gemm_tiled<<<grid, block, 0, stream>>>(
            trans_a, trans_b, mc, n, k, alpha, a_slice, lda, ptr_b + b0 * stride_b, ldb, beta,
            ptr_c + b0 * stride_c + m0 * ldc, ldc, stride_a, stride_b, stride_c);
        check_cuda(cudaGetLastError(), "k_dd_gemm_tiled(batched)");
      }
    }
    if (c_tot > 0) {
      check_cuda(cudaMemcpyAsync(c, ptr_c, c_tot * sizeof(double), cudaMemcpyDeviceToHost, stream),
                 "D2H batched c");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync dd_gemm_batched_cuda");
    drain.disarm();
  } catch (...) {
    cache.release();
    throw;
  }
}

void whiten_triangular_dd_cuda(int device_id, Size naux, Size ncols, const double* w_lower,
                               const double* rhs, bool trans_rhs, bool upper_transpose,
                               double* out) {
  if (upper_transpose && trans_rhs) {
    throw std::invalid_argument(
        "whiten_triangular_dd_cuda: upper_transpose && trans_rhs is unsupported");
  }
  if (naux == 0 || ncols == 0) return;
  F12ProfileScope prof("whiten_dd_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    // Slab columns so peak VRAM stays <= 512 MiB even on huge AO panels (nbf_sq ~ 500k).
    constexpr Size kMaxSlabBytes = Size(512) << 20;
    const Size bytes_per_col = std::max<Size>(1, 2 * naux * sizeof(double));
    const Size col_slab = std::min<Size>(ncols, std::max<Size>(1, kMaxSlabBytes / bytes_per_col));

    DevBuf<double> d_w, d_rhs, d_out;
    d_w.ensure(naux * naux);
    d_rhs.ensure(naux * col_slab);
    d_out.ensure(naux * col_slab);

    std::vector<double> h_rhs_blk;
    std::vector<double> h_out_blk;
    const bool single_slab = (col_slab == ncols);
    if (!single_slab) {
      if (!trans_rhs) h_rhs_blk.resize(naux * col_slab);
      h_out_blk.resize(naux * col_slab);
    }
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    check_cuda(cudaMemcpyAsync(d_w.ptr, w_lower, naux * naux * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D w_lower");

    dim3 block(16, 16);
    for (Size c0 = 0; c0 < ncols; c0 += col_slab) {
      const Size blk = std::min(col_slab, ncols - c0);
      if (trans_rhs) {
        check_cuda(cudaMemcpyAsync(d_rhs.ptr, rhs + c0 * naux, blk * naux * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D rhs(trans)");
      } else if (single_slab) {
        check_cuda(cudaMemcpyAsync(d_rhs.ptr, rhs, naux * ncols * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D rhs");
      } else {
        for (Size q = 0; q < naux; ++q) {
          std::memcpy(h_rhs_blk.data() + q * blk, rhs + q * ncols + c0, blk * sizeof(double));
        }
        check_cuda(cudaMemcpyAsync(d_rhs.ptr, h_rhs_blk.data(), naux * blk * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D rhs(blk)");
      }

      dim3 grid(static_cast<unsigned>((blk + 15) / 16), static_cast<unsigned>((naux + 15) / 16));
      if (!upper_transpose) {
        k_whiten_lower_dd<<<grid, block, 0, stream>>>(naux, blk, d_w.ptr, d_rhs.ptr, trans_rhs,
                                                      d_out.ptr, nullptr);
      } else {
        k_whiten_upper_t_dd<<<grid, block, 0, stream>>>(naux, blk, d_w.ptr, d_rhs.ptr, nullptr, 1.0,
                                                        0.0, d_out.ptr);
      }
      check_cuda(cudaGetLastError(), "k_whiten_triangular_dd");

      if (single_slab) {
        check_cuda(cudaMemcpyAsync(out, d_out.ptr, naux * ncols * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H out");
        check_cuda(cudaStreamSynchronize(stream), "sync whiten_dd");
      } else {
        check_cuda(cudaMemcpyAsync(h_out_blk.data(), d_out.ptr, naux * blk * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H out(blk)");
        check_cuda(cudaStreamSynchronize(stream), "sync whiten_dd(blk)");
        for (Size p = 0; p < naux; ++p) {
          std::memcpy(out + p * ncols + c0, h_out_blk.data() + p * blk, blk * sizeof(double));
        }
      }
    }
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

void apply_inv_cholesky_metric_inverse_dd_cuda(int device_id, Size naux, Size cols,
                                               const double* w_lower, const double* rhs,
                                               double* out, double alpha, double beta) {
  if (naux == 0 || cols == 0) return;
  F12ProfileScope prof("metric_inv_dd_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    constexpr Size kMaxSlabBytes = Size(512) << 20;
    const Size bytes_per_col = std::max<Size>(1, 4 * naux * sizeof(double));
    const Size col_slab = std::min<Size>(cols, std::max<Size>(1, kMaxSlabBytes / bytes_per_col));

    DevBuf<double> d_w, d_rhs, d_mid_hi, d_mid_lo, d_out;
    d_w.ensure(naux * naux);
    d_rhs.ensure(naux * col_slab);
    d_mid_hi.ensure(naux * col_slab);
    d_mid_lo.ensure(naux * col_slab);
    d_out.ensure(naux * col_slab);

    const bool single_slab = (col_slab == cols);
    std::vector<double> h_rhs_blk, h_out_blk;
    if (!single_slab) {
      h_rhs_blk.resize(naux * col_slab);
      h_out_blk.resize(naux * col_slab);
    }
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    check_cuda(cudaMemcpyAsync(d_w.ptr, w_lower, naux * naux * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D w_lower");

    dim3 block(16, 16);
    for (Size c0 = 0; c0 < cols; c0 += col_slab) {
      const Size blk = std::min(col_slab, cols - c0);
      if (single_slab) {
        check_cuda(cudaMemcpyAsync(d_rhs.ptr, rhs, naux * cols * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D rhs");
        if (beta != 0.0) {
          check_cuda(cudaMemcpyAsync(d_out.ptr, out, naux * cols * sizeof(double),
                                     cudaMemcpyHostToDevice, stream),
                     "H2D out");
        }
      } else {
        for (Size q = 0; q < naux; ++q) {
          std::memcpy(h_rhs_blk.data() + q * blk, rhs + q * cols + c0, blk * sizeof(double));
        }
        check_cuda(cudaMemcpyAsync(d_rhs.ptr, h_rhs_blk.data(), naux * blk * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D rhs(blk)");
        if (beta != 0.0) {
          for (Size q = 0; q < naux; ++q) {
            std::memcpy(h_out_blk.data() + q * blk, out + q * cols + c0, blk * sizeof(double));
          }
          check_cuda(cudaMemcpyAsync(d_out.ptr, h_out_blk.data(), naux * blk * sizeof(double),
                                     cudaMemcpyHostToDevice, stream),
                     "H2D out(blk)");
        }
      }

      dim3 grid(static_cast<unsigned>((blk + 15) / 16), static_cast<unsigned>((naux + 15) / 16));
      k_whiten_lower_dd<<<grid, block, 0, stream>>>(naux, blk, d_w.ptr, d_rhs.ptr, false,
                                                    d_mid_hi.ptr, d_mid_lo.ptr);
      k_whiten_upper_t_dd<<<grid, block, 0, stream>>>(naux, blk, d_w.ptr, d_mid_hi.ptr,
                                                      d_mid_lo.ptr, alpha, beta, d_out.ptr);
      check_cuda(cudaGetLastError(), "k_inv_chol_metric_inv_dd");

      if (single_slab) {
        check_cuda(cudaMemcpyAsync(out, d_out.ptr, naux * cols * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H out");
        check_cuda(cudaStreamSynchronize(stream), "sync metric_inv_dd");
      } else {
        check_cuda(cudaMemcpyAsync(h_out_blk.data(), d_out.ptr, naux * blk * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H out(blk)");
        check_cuda(cudaStreamSynchronize(stream), "sync metric_inv_dd(blk)");
        for (Size p = 0; p < naux; ++p) {
          std::memcpy(out + p * cols + c0, h_out_blk.data() + p * blk, blk * sizeof(double));
        }
      }
    }
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

namespace {

// Warp-per-row coalesced 106-bit AO Coulomb accumulation: 32 threads load ao_mnq coalesced along c.
__global__ void k_accum_j_ao_dd(Size n_rows, Size n_cols, const double* __restrict__ ao_mnq,
                                const double* __restrict__ q_hi, const double* __restrict__ q_lo,
                                double* __restrict__ j_hi, double* __restrict__ j_lo) {
  const Size warp_id = (Size(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (warp_id >= n_rows) return;
  const double* a_row = ao_mnq + warp_id * n_cols;
  DdVal acc{0.0, 0.0};
  int iter = 0;
  for (Size c = static_cast<Size>(lane); c < n_cols; c += 32) {
    dd_fma_dd_fast(acc, a_row[c], q_hi[c], q_lo[c]);
    if ((++iter & 15) == 0) dd_renorm(acc);
  }
  dd_renorm(acc);
  for (int offset = 16; offset > 0; offset >>= 1) {
    DdVal other;
    other.hi = __shfl_down_sync(0xffffffffU, acc.hi, offset);
    other.lo = __shfl_down_sync(0xffffffffU, acc.lo, offset);
    dd_add_dd(acc, other);
  }
  if (lane == 0) {
    DdVal prev{j_hi[warp_id], j_lo[warp_id]};
    dd_add_dd(prev, acc);
    j_hi[warp_id] = prev.hi;
    j_lo[warp_id] = prev.lo;
  }
}

}  // namespace

void accum_j_ao_dd_cuda(int device_id, Size n_rows, Size n_cols, const double* ao_mnq,
                        const double* q_hi, const double* q_lo, double* j_hi_io, double* j_lo_io) {
  if (n_rows == 0 || n_cols == 0) return;
  F12ProfileScope prof("j_ao_dd_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  try {
    constexpr Size kMaxSlabBytes = Size(512) << 20;
    const Size bytes_per_row = std::max<Size>(1, n_cols * sizeof(double));
    const Size row_slab = std::min<Size>(n_rows, std::max<Size>(1, kMaxSlabBytes / bytes_per_row));

    DevBuf<double> d_qhi, d_qlo, d_ao, d_jhi, d_jlo;
    d_qhi.ensure(n_cols);
    d_qlo.ensure(n_cols);
    d_ao.ensure(row_slab * n_cols);
    d_jhi.ensure(row_slab);
    d_jlo.ensure(row_slab);
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);
    check_cuda(
        cudaMemcpyAsync(d_qhi.ptr, q_hi, n_cols * sizeof(double), cudaMemcpyHostToDevice, stream),
        "H2D q_hi");
    check_cuda(
        cudaMemcpyAsync(d_qlo.ptr, q_lo, n_cols * sizeof(double), cudaMemcpyHostToDevice, stream),
        "H2D q_lo");
    constexpr unsigned kWarpsPerBlock = 8;
    constexpr unsigned kBlockThreads = kWarpsPerBlock * 32;
    for (Size r0 = 0; r0 < n_rows; r0 += row_slab) {
      const Size blk = std::min(row_slab, n_rows - r0);
      check_cuda(cudaMemcpyAsync(d_ao.ptr, ao_mnq + r0 * n_cols, blk * n_cols * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D ao_mnq");
      check_cuda(cudaMemcpyAsync(d_jhi.ptr, j_hi_io + r0, blk * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D j_hi");
      check_cuda(cudaMemcpyAsync(d_jlo.ptr, j_lo_io + r0, blk * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D j_lo");
      const unsigned blocks = static_cast<unsigned>((blk + kWarpsPerBlock - 1) / kWarpsPerBlock);
      k_accum_j_ao_dd<<<blocks, kBlockThreads, 0, stream>>>(blk, n_cols, d_ao.ptr, d_qhi.ptr,
                                                            d_qlo.ptr, d_jhi.ptr, d_jlo.ptr);
      check_cuda(cudaGetLastError(), "k_accum_j_ao_dd");
      check_cuda(cudaMemcpyAsync(j_hi_io + r0, d_jhi.ptr, blk * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream),
                 "D2H j_hi");
      check_cuda(cudaMemcpyAsync(j_lo_io + r0, d_jlo.ptr, blk * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream),
                 "D2H j_lo");
      check_cuda(cudaStreamSynchronize(stream), "sync j_ao_dd");
    }
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

void gram_bt_b_cuda(int device_id, Size k_rows, Size n_cols, const double* b, double* out_nn) {
  if (n_cols == 0) return;
  if (k_rows == 0) {
    std::fill_n(out_nn, n_cols * n_cols, 0.0);
    return;
  }
  F12ProfileScope prof("gram_bt_b_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id);

  constexpr Size kMaxSlabBytes = Size(512) << 20;
  const Size bytes_per_row = std::max<Size>(1, n_cols * sizeof(double));
  const Size row_slab = std::min<Size>(k_rows, std::max<Size>(1, kMaxSlabBytes / bytes_per_row));

  DevBuf<double> d_b, d_out;
  d_b.ensure(row_slab * n_cols);
  d_out.ensure(n_cols * n_cols);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  for (Size r0 = 0; r0 < k_rows; r0 += row_slab) {
    const Size blk = std::min(row_slab, k_rows - r0);
    check_cuda(cudaMemcpyAsync(d_b.ptr, b + r0 * n_cols, blk * n_cols * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D gram B slab");
    const double beta = (r0 == 0) ? 0.0 : 1.0;
    // Row-major out[n, n] = B[blk, n]^T * B[blk, n]
    rm_gemm(sess.handle(), true, false, static_cast<int>(n_cols), static_cast<int>(n_cols),
            static_cast<int>(blk), 1.0, d_b.ptr, static_cast<int>(n_cols), d_b.ptr,
            static_cast<int>(n_cols), beta, d_out.ptr, static_cast<int>(n_cols));
  }
  check_cuda(cudaMemcpyAsync(out_nn, d_out.ptr, n_cols * n_cols * sizeof(double),
                             cudaMemcpyDeviceToHost, sess.stream),
             "D2H gram out");
  check_cuda(cudaStreamSynchronize(sess.stream), "sync gram_bt_b_cuda");
  drain.disarm();
}

namespace {

// 2x2 register-blocked 106-bit DD-GEMM supporting optional (hi, lo) inputs and (hi, lo) output.
__global__ void k_dd_gemm_dd_tiled(bool trans_a, bool trans_b, Size m, Size n, Size k, double alpha,
                                   const double* __restrict__ a_hi, const double* __restrict__ a_lo,
                                   Size lda, const double* __restrict__ b_hi,
                                   const double* __restrict__ b_lo, Size ldb, double beta,
                                   double* __restrict__ c_hi, double* __restrict__ c_lo, Size ldc) {
  __shared__ double sh_ah[32][17];
  __shared__ double sh_al[32][17];
  __shared__ double sh_bh[16][33];
  __shared__ double sh_bl[16][33];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const Size row0 = Size(blockIdx.y) * 32 + ty;
  const Size row1 = row0 + 16;
  const Size col0 = Size(blockIdx.x) * 32 + tx;
  const Size col1 = col0 + 16;
  const bool has_alo = (a_lo != nullptr);
  const bool has_blo = (b_lo != nullptr);

  DdVal c00{0.0, 0.0}, c01{0.0, 0.0}, c10{0.0, 0.0}, c11{0.0, 0.0};

  for (Size k0 = 0; k0 < k; k0 += 16) {
    const Size ka = k0 + tx;
    const Size kb = k0 + ty;
    if (row0 < m && ka < k) {
      const Size idx = trans_a ? (ka * lda + row0) : (row0 * lda + ka);
      sh_ah[ty][tx] = a_hi[idx];
      if (has_alo) sh_al[ty][tx] = a_lo[idx];
    } else {
      sh_ah[ty][tx] = 0.0;
      if (has_alo) sh_al[ty][tx] = 0.0;
    }
    if (row1 < m && ka < k) {
      const Size idx = trans_a ? (ka * lda + row1) : (row1 * lda + ka);
      sh_ah[ty + 16][tx] = a_hi[idx];
      if (has_alo) sh_al[ty + 16][tx] = a_lo[idx];
    } else {
      sh_ah[ty + 16][tx] = 0.0;
      if (has_alo) sh_al[ty + 16][tx] = 0.0;
    }
    if (col0 < n && kb < k) {
      const Size idx = trans_b ? (col0 * ldb + kb) : (kb * ldb + col0);
      sh_bh[ty][tx] = b_hi[idx];
      if (has_blo) sh_bl[ty][tx] = b_lo[idx];
    } else {
      sh_bh[ty][tx] = 0.0;
      if (has_blo) sh_bl[ty][tx] = 0.0;
    }
    if (col1 < n && kb < k) {
      const Size idx = trans_b ? (col1 * ldb + kb) : (kb * ldb + col1);
      sh_bh[ty][tx + 16] = b_hi[idx];
      if (has_blo) sh_bl[ty][tx + 16] = b_lo[idx];
    } else {
      sh_bh[ty][tx + 16] = 0.0;
      if (has_blo) sh_bl[ty][tx + 16] = 0.0;
    }
    __syncthreads();

    const int k_lim = static_cast<int>((k - k0) < 16 ? (k - k0) : 16);
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t >= k_lim) break;
      const double a0 = sh_ah[ty][t];
      const double a1 = sh_ah[ty + 16][t];
      const double b0 = sh_bh[t][tx];
      const double b1 = sh_bh[t][tx + 16];
      dd_fma_fast(c00, a0, b0);
      dd_fma_fast(c01, a0, b1);
      dd_fma_fast(c10, a1, b0);
      dd_fma_fast(c11, a1, b1);
      if (has_alo) {
        const double al0 = sh_al[ty][t];
        const double al1 = sh_al[ty + 16][t];
        c00.lo = __fma_rn(al0, b0, c00.lo);
        c01.lo = __fma_rn(al0, b1, c01.lo);
        c10.lo = __fma_rn(al1, b0, c10.lo);
        c11.lo = __fma_rn(al1, b1, c11.lo);
      }
      if (has_blo) {
        const double bl0 = sh_bl[t][tx];
        const double bl1 = sh_bl[t][tx + 16];
        c00.lo = __fma_rn(a0, bl0, c00.lo);
        c01.lo = __fma_rn(a0, bl1, c01.lo);
        c10.lo = __fma_rn(a1, bl0, c10.lo);
        c11.lo = __fma_rn(a1, bl1, c11.lo);
      }
    }
    dd_renorm(c00);
    dd_renorm(c01);
    dd_renorm(c10);
    dd_renorm(c11);
    __syncthreads();
  }

  auto store = [&](Size r, Size col, const DdVal& acc) {
    if (r < m && col < n) {
      const Size idx = r * ldc + col;
      store_dd_gemm(acc, alpha, beta, c_hi + idx, c_lo != nullptr ? c_lo + idx : nullptr);
    }
  };
  store(row0, col0, c00);
  store(row0, col1, c01);
  store(row1, col0, c10);
  store(row1, col1, c11);
}

__global__ void k_dd_combine_hilo(const double* __restrict__ hi, const double* __restrict__ lo,
                                  double* __restrict__ out, Size n) {
  for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += Size(gridDim.x) * blockDim.x) {
    out[i] = __dadd_rn(hi[i], lo[i]);
  }
}

__global__ void k_accum_ao_wt_dd(Size B, Size n_ao, Size n_occ_ao, Size n_occ,
                                 const double* __restrict__ qmn, const double* __restrict__ w_hi,
                                 const double* __restrict__ w_lo, double* __restrict__ out_hi,
                                 double* __restrict__ out_lo) {
  constexpr int kWarpsPerBlock = 8;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const Size idx = Size(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  const Size total_out = n_occ_ao * n_occ;
  if (idx >= total_out) return;
  const Size mu = idx / n_occ;
  const Size i = idx % n_occ;
  const Size ao_panel = n_occ_ao * n_ao;

  DdVal acc{0.0, 0.0};
  for (Size b = 0; b < B; ++b) {
    const double* ao_row = qmn + b * ao_panel + mu * n_ao;
    const double* wh_row = w_hi + (b * n_occ + i) * n_ao;
    const double* wl_row = w_lo + (b * n_occ + i) * n_ao;
    for (Size nu = static_cast<Size>(lane); nu < n_ao; nu += 32) {
      const double a = ao_row[nu];
      dd_fma_fast(acc, a, wh_row[nu]);
      acc.lo = __fma_rn(a, wl_row[nu], acc.lo);
    }
    dd_renorm(acc);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    DdVal other;
    other.hi = __shfl_down_sync(0xffffffffu, acc.hi, offset);
    other.lo = __shfl_down_sync(0xffffffffu, acc.lo, offset);
    dd_add_dd(acc, other);
  }
  if (lane == 0) {
    DdVal prev{out_hi[idx], out_lo[idx]};
    dd_add_dd(prev, acc);
    out_hi[idx] = prev.hi;
    out_lo[idx] = prev.lo;
  }
}

__global__ void k_bar_ao_c_occ_w_dd(Size B, Size n_ao, Size n_occ_ao, Size n_occ,
                                    const double* __restrict__ c_occ,
                                    const double* __restrict__ w_hi,
                                    const double* __restrict__ w_lo, double* __restrict__ mnb) {
  const Size total = n_occ_ao * n_ao * B;
  for (Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += Size(gridDim.x) * blockDim.x) {
    const Size b = idx % B;
    const Size mn = idx / B;
    const Size mu = mn / n_ao;
    const Size nu = mn % n_ao;
    const double* c_row = c_occ + mu * n_occ;
    const double* wh_b = w_hi + b * n_occ * n_ao + nu;
    const double* wl_b = w_lo + b * n_occ * n_ao + nu;
    DdVal acc{0.0, 0.0};
    for (Size i = 0; i < n_occ; ++i) {
      const double c = c_row[i];
      dd_fma_fast(acc, c, wh_b[i * n_ao]);
      acc.lo = __fma_rn(c, wl_b[i * n_ao], acc.lo);
    }
    dd_renorm(acc);
    mnb[idx] = __dadd_rn(acc.hi, acc.lo);
  }
}

void launch_dd_gemm_f64_stream(bool trans_a, bool trans_b, Size m, Size n, Size k, const double* a,
                               Size lda, const double* b, Size ldb, double beta, double* c,
                               Size ldc, cudaStream_t stream, double* c_lo, const double* a_lo,
                               const double* b_lo) {
  if (m == 0 || n == 0) return;
  dim3 block(16, 16);
  // Slice rows so gridDim.y never exceeds CUDA's 65535 hardware limit.
  constexpr Size kMaxGridM = Size(65535) * 32;
  for (Size m0 = 0; m0 < m; m0 += kMaxGridM) {
    const Size mc = std::min(kMaxGridM, m - m0);
    const Size a_off = (k > 0) ? (trans_a ? m0 : m0 * lda) : Size(0);
    const Size c_off = m0 * ldc;
    dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>((mc + 31) / 32));
    k_dd_gemm_dd_tiled<<<grid, block, 0, stream>>>(
        trans_a, trans_b, mc, n, k, 1.0, a + a_off, (a_lo != nullptr) ? (a_lo + a_off) : nullptr,
        lda, b, b_lo, ldb, beta, c + c_off, (c_lo != nullptr) ? (c_lo + c_off) : nullptr, ldc);
    check_cuda(cudaGetLastError(), "launch_dd_gemm_f64_stream");
  }
}

void launch_accum_ao_wt_dd_stream(Size B, Size n_ao, Size n_occ_ao, Size n_occ, const double* d_qmn,
                                  const double* d_w_hi, const double* d_w_lo,
                                  double* d_bar_c_occ_hi, double* d_bar_c_occ_lo,
                                  cudaStream_t stream) {
  const Size total = n_occ_ao * n_occ;
  if (B == 0 || total == 0) return;
  constexpr int kWarpsPerBlock = 8;
  const unsigned blocks = static_cast<unsigned>((total + kWarpsPerBlock - 1) / kWarpsPerBlock);
  k_accum_ao_wt_dd<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      B, n_ao, n_occ_ao, n_occ, d_qmn, d_w_hi, d_w_lo, d_bar_c_occ_hi, d_bar_c_occ_lo);
  check_cuda(cudaGetLastError(), "k_accum_ao_wt_dd");
}

void launch_bar_ao_c_occ_w_dd_stream(Size B, Size n_ao, Size n_occ_ao, Size n_occ,
                                     const double* d_c_occ, const double* d_w_hi,
                                     const double* d_w_lo, double* d_mnb, cudaStream_t stream) {
  const Size total = n_occ_ao * n_ao * B;
  if (total == 0 || n_occ == 0) return;
  k_bar_ao_c_occ_w_dd<<<grid_for(total), kThreads, 0, stream>>>(B, n_ao, n_occ_ao, n_occ, d_c_occ,
                                                                d_w_hi, d_w_lo, d_mnb);
  check_cuda(cudaGetLastError(), "k_bar_ao_c_occ_w_dd");
}

}  // namespace

void dd_gram_bt_b_cuda(int device_id, Size k_rows, Size n_cols, const double* b, double* out_nn) {
  if (n_cols == 0) return;
  if (k_rows == 0) {
    std::fill_n(out_nn, n_cols * n_cols, 0.0);
    return;
  }
  F12ProfileScope prof("dd_gram_bt_b_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    constexpr Size kMaxSlabBytes = Size(256) << 20;
    const Size bytes_per_row = std::max<Size>(1, n_cols * sizeof(double));
    const Size row_slab = std::min<Size>(k_rows, std::max<Size>(1, kMaxSlabBytes / bytes_per_row));

    DevBuf<double> d_b, d_out_hi, d_out_lo;
    d_b.ensure(row_slab * n_cols);
    d_out_hi.ensure(n_cols * n_cols);
    d_out_lo.ensure(n_cols * n_cols);
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);

    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((n_cols + 31) / 32), static_cast<unsigned>((n_cols + 31) / 32));
    for (Size r0 = 0; r0 < k_rows; r0 += row_slab) {
      const Size blk = std::min(row_slab, k_rows - r0);
      check_cuda(cudaMemcpyAsync(d_b.ptr, b + r0 * n_cols, blk * n_cols * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D dd_gram B slab");
      const double beta = (r0 == 0) ? 0.0 : 1.0;
      k_dd_gemm_dd_tiled<<<grid, block, 0, stream>>>(true, false, n_cols, n_cols, blk, 1.0, d_b.ptr,
                                                     nullptr, n_cols, d_b.ptr, nullptr, n_cols,
                                                     beta, d_out_hi.ptr, d_out_lo.ptr, n_cols);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled gram");
    }
    const Size nn = n_cols * n_cols;
    k_dd_combine_hilo<<<grid_for(nn), kThreads, 0, stream>>>(d_out_hi.ptr, d_out_lo.ptr,
                                                             d_out_hi.ptr, nn);
    check_cuda(cudaGetLastError(), "k_dd_combine_hilo gram");
    check_cuda(
        cudaMemcpyAsync(out_nn, d_out_hi.ptr, nn * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "D2H dd_gram out");
    check_cuda(cudaStreamSynchronize(stream), "sync dd_gram_bt_b_cuda");
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

void dd_bilateral_transform_cuda(int device_id, bool trans_c, Size n_ao, Size m_l, Size m_r,
                                 const double* c_l, const double* c_r, const double* m_hi,
                                 const double* m_lo, double beta, double* out) {
  if (n_ao == 0 || m_l == 0 || m_r == 0) return;
  F12ProfileScope prof("dd_bilateral_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    const bool same_c = (c_l == c_r && m_l == m_r);
    const Size m_rows = trans_c ? m_l : n_ao;
    const Size m_cols = trans_c ? m_r : n_ao;
    const Size m_sz = m_rows * m_cols;
    const Size out_rows = trans_c ? n_ao : m_l;
    const Size out_cols = trans_c ? n_ao : m_r;
    const Size out_sz = out_rows * out_cols;

    DevBuf<double> d_cl, d_cr, d_mhi, d_mlo, d_thi, d_tlo, d_out;
    d_cl.ensure(n_ao * m_l);
    if (!same_c) d_cr.ensure(n_ao * m_r);
    d_mhi.ensure(m_sz);
    if (m_lo != nullptr) d_mlo.ensure(m_sz);
    d_thi.ensure(n_ao * m_r);
    d_tlo.ensure(n_ao * m_r);
    d_out.ensure(out_sz);
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);

    check_cuda(
        cudaMemcpyAsync(d_cl.ptr, c_l, n_ao * m_l * sizeof(double), cudaMemcpyHostToDevice, stream),
        "H2D bilateral c_l");
    if (!same_c) {
      check_cuda(cudaMemcpyAsync(d_cr.ptr, c_r, n_ao * m_r * sizeof(double), cudaMemcpyHostToDevice,
                                 stream),
                 "H2D bilateral c_r");
    }
    check_cuda(
        cudaMemcpyAsync(d_mhi.ptr, m_hi, m_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "H2D bilateral m_hi");
    if (m_lo != nullptr) {
      check_cuda(
          cudaMemcpyAsync(d_mlo.ptr, m_lo, m_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "H2D bilateral m_lo");
    }
    if (beta != 0.0) {
      check_cuda(
          cudaMemcpyAsync(d_out.ptr, out, out_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "H2D bilateral out");
    }

    const double* d_cr_ptr = same_c ? d_cl.ptr : d_cr.ptr;
    const double* d_mlo_ptr = (m_lo != nullptr) ? d_mlo.ptr : nullptr;
    dim3 block(16, 16);
    if (!trans_c) {
      // Step 1: (T_hi, T_lo)[n_ao, m_r] = (M_hi + M_lo)[n_ao, n_ao] * C_R[n_ao, m_r]
      dim3 g1(static_cast<unsigned>((m_r + 31) / 32), static_cast<unsigned>((n_ao + 31) / 32));
      k_dd_gemm_dd_tiled<<<g1, block, 0, stream>>>(false, false, n_ao, m_r, n_ao, 1.0, d_mhi.ptr,
                                                   d_mlo_ptr, n_ao, d_cr_ptr, nullptr, m_r, 0.0,
                                                   d_thi.ptr, d_tlo.ptr, m_r);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled bilat_1");
      // Step 2: Out[m_l, m_r] = beta * Out + C_L^T[m_l, n_ao] * (T_hi + T_lo)[n_ao, m_r]
      dim3 g2(static_cast<unsigned>((m_r + 31) / 32), static_cast<unsigned>((m_l + 31) / 32));
      k_dd_gemm_dd_tiled<<<g2, block, 0, stream>>>(true, false, m_l, m_r, n_ao, 1.0, d_cl.ptr,
                                                   nullptr, m_l, d_thi.ptr, d_tlo.ptr, m_r, beta,
                                                   d_out.ptr, nullptr, m_r);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled bilat_2");
    } else {
      // Step 1: (T_hi, T_lo)[n_ao, m_r] = C_L[n_ao, m_l] * (M_hi + M_lo)[m_l, m_r]
      dim3 g1(static_cast<unsigned>((m_r + 31) / 32), static_cast<unsigned>((n_ao + 31) / 32));
      k_dd_gemm_dd_tiled<<<g1, block, 0, stream>>>(false, false, n_ao, m_r, m_l, 1.0, d_cl.ptr,
                                                   nullptr, m_l, d_mhi.ptr, d_mlo_ptr, m_r, 0.0,
                                                   d_thi.ptr, d_tlo.ptr, m_r);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled bilat_t1");
      // Step 2: Out[n_ao, n_ao] = beta * Out + (T_hi + T_lo)[n_ao, m_r] * C_R^T[m_r, n_ao]
      dim3 g2(static_cast<unsigned>((n_ao + 31) / 32), static_cast<unsigned>((n_ao + 31) / 32));
      k_dd_gemm_dd_tiled<<<g2, block, 0, stream>>>(false, true, n_ao, n_ao, m_r, 1.0, d_thi.ptr,
                                                   d_tlo.ptr, m_r, d_cr_ptr, nullptr, m_r, beta,
                                                   d_out.ptr, nullptr, n_ao);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled bilat_t2");
    }
    check_cuda(
        cudaMemcpyAsync(out, d_out.ptr, out_sz * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "D2H bilateral out");
    check_cuda(cudaStreamSynchronize(stream), "sync dd_bilateral_transform_cuda");
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

void dd_chain_right_cuda(int device_id, bool trans_b, Size n_ao, Size m_mid, Size n_out,
                         const double* m_hi, const double* m_lo, const double* c_mat,
                         const double* b_mat, double beta, double* out_hi, double* out_lo) {
  if (n_ao == 0 || m_mid == 0 || n_out == 0) return;
  F12ProfileScope prof("dd_chain_right_cuda", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    const Size b_sz = m_mid * n_out;
    const Size out_sz = n_ao * n_out;
    DevBuf<double> d_mhi, d_mlo, d_c, d_b, d_thi, d_tlo, d_out_hi, d_out_lo;
    d_mhi.ensure(n_ao * n_ao);
    if (m_lo != nullptr) d_mlo.ensure(n_ao * n_ao);
    d_c.ensure(n_ao * m_mid);
    d_b.ensure(b_sz);
    d_thi.ensure(n_ao * m_mid);
    d_tlo.ensure(n_ao * m_mid);
    d_out_hi.ensure(out_sz);
    if (out_lo != nullptr) d_out_lo.ensure(out_sz);
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);

    check_cuda(cudaMemcpyAsync(d_mhi.ptr, m_hi, n_ao * n_ao * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D chain m_hi");
    if (m_lo != nullptr) {
      check_cuda(cudaMemcpyAsync(d_mlo.ptr, m_lo, n_ao * n_ao * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D chain m_lo");
    }
    check_cuda(cudaMemcpyAsync(d_c.ptr, c_mat, n_ao * m_mid * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D chain c");
    check_cuda(
        cudaMemcpyAsync(d_b.ptr, b_mat, b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "H2D chain b");
    if (beta != 0.0) {
      check_cuda(cudaMemcpyAsync(d_out_hi.ptr, out_hi, out_sz * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "H2D chain out_hi");
      if (out_lo != nullptr) {
        check_cuda(cudaMemcpyAsync(d_out_lo.ptr, out_lo, out_sz * sizeof(double),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D chain out_lo");
      }
    }

    dim3 block(16, 16);
    dim3 g1(static_cast<unsigned>((m_mid + 31) / 32), static_cast<unsigned>((n_ao + 31) / 32));
    k_dd_gemm_dd_tiled<<<g1, block, 0, stream>>>(
        false, false, n_ao, m_mid, n_ao, 1.0, d_mhi.ptr, (m_lo != nullptr) ? d_mlo.ptr : nullptr,
        n_ao, d_c.ptr, nullptr, m_mid, 0.0, d_thi.ptr, d_tlo.ptr, m_mid);
    check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled chain_1");

    dim3 g2(static_cast<unsigned>((n_out + 31) / 32), static_cast<unsigned>((n_ao + 31) / 32));
    k_dd_gemm_dd_tiled<<<g2, block, 0, stream>>>(
        false, trans_b, n_ao, n_out, m_mid, 1.0, d_thi.ptr, d_tlo.ptr, m_mid, d_b.ptr, nullptr,
        trans_b ? m_mid : n_out, beta, d_out_hi.ptr, (out_lo != nullptr) ? d_out_lo.ptr : nullptr,
        n_out);
    check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled chain_2");

    check_cuda(cudaMemcpyAsync(out_hi, d_out_hi.ptr, out_sz * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "D2H chain out_hi");
    if (out_lo != nullptr) {
      check_cuda(cudaMemcpyAsync(out_lo, d_out_lo.ptr, out_sz * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream),
                 "D2H chain out_lo");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync dd_chain_right_cuda");
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

void dd_gemm_hilo_cuda(int device_id, bool trans_a, bool trans_b, Size m, Size n, Size k,
                       double alpha, const double* a_hi, const double* a_lo, Size lda,
                       const double* b_hi, const double* b_lo, Size ldb, double beta, double* c_hi,
                       double* c_lo, Size ldc) {
  if (m == 0 || n == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");

  try {
    const Size a_rows = trans_a ? k : m;
    const Size b_rows = trans_b ? n : k;
    const Size a_sz = a_rows * lda;
    const Size b_sz = b_rows * ldb;
    const Size c_sz = m * ldc;
    DevBuf<double> d_ah, d_al, d_bh, d_bl, d_ch, d_cl;
    d_ah.ensure(a_sz);
    if (a_lo != nullptr) d_al.ensure(a_sz);
    d_bh.ensure(b_sz);
    if (b_lo != nullptr) d_bl.ensure(b_sz);
    d_ch.ensure(c_sz);
    if (c_lo != nullptr) d_cl.ensure(c_sz);
    runtime::CudaStreamDrainGuard drain(stream, /*active=*/true);

    if (k > 0 && a_sz > 0) {
      check_cuda(
          cudaMemcpyAsync(d_ah.ptr, a_hi, a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "H2D hilo a_hi");
      if (a_lo != nullptr) {
        check_cuda(
            cudaMemcpyAsync(d_al.ptr, a_lo, a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
            "H2D hilo a_lo");
      }
    }
    if (k > 0 && b_sz > 0) {
      check_cuda(
          cudaMemcpyAsync(d_bh.ptr, b_hi, b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "H2D hilo b_hi");
      if (b_lo != nullptr) {
        check_cuda(
            cudaMemcpyAsync(d_bl.ptr, b_lo, b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
            "H2D hilo b_lo");
      }
    }
    if (beta != 0.0) {
      check_cuda(
          cudaMemcpyAsync(d_ch.ptr, c_hi, c_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "H2D hilo c_hi");
      if (c_lo != nullptr) {
        check_cuda(
            cudaMemcpyAsync(d_cl.ptr, c_lo, c_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
            "H2D hilo c_lo");
      }
    }

    dim3 block(16, 16);
    constexpr Size kMaxGridM = Size(65535) * 32;
    for (Size m0 = 0; m0 < m; m0 += kMaxGridM) {
      const Size mc = std::min(kMaxGridM, m - m0);
      const Size a_off = (k > 0) ? (trans_a ? m0 : m0 * lda) : Size(0);
      const Size c_off = m0 * ldc;
      dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>((mc + 31) / 32));
      k_dd_gemm_dd_tiled<<<grid, block, 0, stream>>>(
          trans_a, trans_b, mc, n, k, alpha, d_ah.ptr + a_off,
          (a_lo != nullptr) ? (d_al.ptr + a_off) : nullptr, lda, d_bh.ptr,
          (b_lo != nullptr) ? d_bl.ptr : nullptr, ldb, beta, d_ch.ptr + c_off,
          (c_lo != nullptr) ? (d_cl.ptr + c_off) : nullptr, ldc);
      check_cuda(cudaGetLastError(), "k_dd_gemm_dd_tiled hilo");
    }

    check_cuda(
        cudaMemcpyAsync(c_hi, d_ch.ptr, c_sz * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "D2H hilo c_hi");
    if (c_lo != nullptr) {
      check_cuda(
          cudaMemcpyAsync(c_lo, d_cl.ptr, c_sz * sizeof(double), cudaMemcpyDeviceToHost, stream),
          "D2H hilo c_lo");
    }
    check_cuda(cudaStreamSynchronize(stream), "sync dd_gemm_hilo_cuda");
    drain.disarm();
    cudaStreamDestroy(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
}

namespace {

__global__ void k_diag_mul(const double* __restrict__ diag, const double* __restrict__ x,
                           double* __restrict__ y, Size n) {
  for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += Size(gridDim.x) * blockDim.x) {
    y[i] = diag[i] * x[i];
  }
}

__global__ void k_fill_ones(double* __restrict__ dst, Size n) {
  for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += Size(gridDim.x) * blockDim.x) {
    dst[i] = 1.0;
  }
}

}  // namespace

void transform_aux_ao_to_mo_cuda(int device_id, const double* b_ao_p_mn, Size n_aux, Size nbf,
                                 std::span<const double> c_mo, Size n_mo, double* b_mo_p_pq) {
  if (n_aux == 0 || nbf == 0 || n_mo == 0) return;
  F12ProfileScope prof("ao_to_mo_proj", /*gpu_sync=*/true);
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(device_id, cuda_throw);
  AoMoSession sess(device_id);

  const Size nbf_sq = nbf * nbf;
  const Size nbf_mo = nbf * n_mo;
  const Size n_mo_sq = n_mo * n_mo;
  const Size bytes_per_p = (nbf_sq + nbf_mo + n_mo_sq) * sizeof(double);
  const Size cap = Size(512) << 20;
  const Size p_slab =
      std::max<Size>(1, std::min<Size>(n_aux, cap / std::max<Size>(1, bytes_per_p)));

  DevBuf<double> d_c, d_ao, d_half, d_mo;
  d_c.ensure(nbf_mo);
  d_ao.ensure(p_slab * nbf_sq);
  d_half.ensure(p_slab * nbf_mo);
  d_mo.ensure(p_slab * n_mo_sq);
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);

  check_cuda(cudaMemcpyAsync(d_c.ptr, c_mo.data(), nbf_mo * sizeof(double), cudaMemcpyHostToDevice,
                             sess.stream),
             "H2D c_mo");

  for (Size p0 = 0; p0 < n_aux; p0 += p_slab) {
    const Size blk = std::min(p_slab, n_aux - p0);
    check_cuda(cudaMemcpyAsync(d_ao.ptr, b_ao_p_mn + p0 * nbf_sq, blk * nbf_sq * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D b_ao");
    rm_gemm_batched(sess.handle(), false, false, static_cast<int>(nbf), static_cast<int>(n_mo),
                    static_cast<int>(nbf), 1.0, d_ao.ptr, static_cast<int>(nbf),
                    static_cast<long long>(nbf_sq), d_c.ptr, static_cast<int>(n_mo), 0LL, 0.0,
                    d_half.ptr, static_cast<int>(n_mo), static_cast<long long>(nbf_mo),
                    static_cast<int>(blk));
    rm_gemm_batched(sess.handle(), true, false, static_cast<int>(n_mo), static_cast<int>(n_mo),
                    static_cast<int>(nbf), 1.0, d_c.ptr, static_cast<int>(n_mo), 0LL, d_half.ptr,
                    static_cast<int>(n_mo), static_cast<long long>(nbf_mo), 0.0, d_mo.ptr,
                    static_cast<int>(n_mo), static_cast<long long>(n_mo_sq), static_cast<int>(blk));
    check_cuda(cudaMemcpyAsync(b_mo_p_pq + p0 * n_mo_sq, d_mo.ptr, blk * n_mo_sq * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H b_mo");
    check_cuda(cudaStreamSynchronize(sess.stream), "sync aux_ao_to_mo");
  }
  drain.disarm();
}

struct RhfOrbitalHessianCuda::Impl {
  int device_id{0};
  std::optional<AoMoSession> sess;
  Size n_aux{0}, o{0}, v{0}, ov{0};
  DevBuf<double> d_b_oo, d_b_ov, d_b_vv, d_diag, d_ones;
  DevBuf<double> d_x, d_y, d_q, d_tmp, d_ex, d_u;

  ~Impl() noexcept {
    runtime::CudaDeviceScope scope(device_id);
    if (sess.has_value() && sess->stream != nullptr) {
      static_cast<void>(cudaStreamSynchronize(sess->stream));
    }
    d_b_oo.reset();
    d_b_ov.reset();
    d_b_vv.reset();
    d_diag.reset();
    d_ones.reset();
    d_x.reset();
    d_y.reset();
    d_q.reset();
    d_tmp.reset();
    d_ex.reset();
    d_u.reset();
    sess.reset();
  }

  Impl(int device_id_in, std::span<const double> b_mo, std::span<const double> eps, Size n_aux_in,
       Size n_mo, Size n_occ)
      : device_id(device_id_in),
        n_aux(n_aux_in),
        o(n_occ),
        v(n_mo > n_occ ? (n_mo - n_occ) : 0),
        ov(o * v) {
    auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
    runtime::CudaDeviceScope scope(device_id, cuda_throw);
    sess.emplace(device_id);
    if (ov == 0) return;
    const Size oo = o * o, vv = v * v, n_mo_sq = n_mo * n_mo;
    std::vector<double> h_oo(n_aux * oo, 0.0), h_ov(n_aux * ov, 0.0), h_vv(n_aux * vv, 0.0);
    for (Size p = 0; p < n_aux; ++p) {
      const double* bp = b_mo.data() + p * n_mo_sq;
      double* doo = h_oo.data() + p * oo;
      double* dov = h_ov.data() + p * ov;
      double* dvv = h_vv.data() + p * vv;
      for (Size i = 0; i < o; ++i) {
        std::memcpy(doo + i * o, bp + i * n_mo, o * sizeof(double));
        std::memcpy(dov + i * v, bp + i * n_mo + o, v * sizeof(double));
      }
      for (Size a = 0; a < v; ++a) {
        std::memcpy(dvv + a * v, bp + (o + a) * n_mo + o, v * sizeof(double));
      }
    }
    std::vector<double> h_diag(ov, 0.0);
    for (Size i = 0; i < o; ++i) {
      for (Size a = 0; a < v; ++a) {
        h_diag[i * v + a] = eps[o + a] - eps[i];
      }
    }
    d_b_oo.ensure(n_aux * oo);
    d_b_ov.ensure(n_aux * ov);
    d_b_vv.ensure(n_aux * vv);
    d_diag.ensure(ov);
    d_ones.ensure(std::max<Size>(1, n_aux));
    d_x.ensure(ov);
    d_y.ensure(ov);
    d_q.ensure(std::max<Size>(1, n_aux));
    d_tmp.ensure(std::max<Size>(1, n_aux * ov));
    d_ex.ensure(std::max<Size>(1, n_aux * ov));
    d_u.ensure(std::max<Size>(1, n_aux * oo));

    runtime::CudaStreamDrainGuard drain(sess->stream, /*active=*/true);
    if (n_aux > 0) {
      check_cuda(cudaMemcpyAsync(d_b_oo.ptr, h_oo.data(), h_oo.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D b_oo");
      check_cuda(cudaMemcpyAsync(d_b_ov.ptr, h_ov.data(), h_ov.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D b_ov");
      check_cuda(cudaMemcpyAsync(d_b_vv.ptr, h_vv.data(), h_vv.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D b_vv");
      const unsigned b1 = static_cast<unsigned>((n_aux + kThreads - 1) / kThreads);
      k_fill_ones<<<b1, kThreads, 0, sess->stream>>>(d_ones.ptr, n_aux);
      check_cuda(cudaGetLastError(), "k_fill_ones(rhf_hess)");
    }
    check_cuda(cudaMemcpyAsync(d_diag.ptr, h_diag.data(), ov * sizeof(double),
                               cudaMemcpyHostToDevice, sess->stream),
               "H2D diag");
    check_cuda(cudaStreamSynchronize(sess->stream), "sync RhfOrbitalHessianCuda init");
    drain.disarm();
  }
};

RhfOrbitalHessianCuda::RhfOrbitalHessianCuda(int device_id, std::span<const double> b_mo,
                                             std::span<const double> eps, Size n_aux, Size n_mo,
                                             Size n_occ)
    : impl_(std::make_unique<Impl>(device_id, b_mo, eps, n_aux, n_mo, n_occ)) {}

RhfOrbitalHessianCuda::~RhfOrbitalHessianCuda() noexcept = default;

void RhfOrbitalHessianCuda::apply(std::span<const double> x_ov, std::span<double> y_ov,
                                  double coulomb_factor) {
  auto& st = *impl_;
  if (st.ov == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(st.device_id, cuda_throw);
  auto& sess = *st.sess;
  const Size oo = st.o * st.o, vv = st.v * st.v, ov = st.ov, n_aux = st.n_aux;
  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);
  check_cuda(cudaMemcpyAsync(st.d_x.ptr, x_ov.data(), ov * sizeof(double), cudaMemcpyHostToDevice,
                             sess.stream),
             "H2D x_ov");
  const unsigned blocks = static_cast<unsigned>((ov + kThreads - 1) / kThreads);
  k_diag_mul<<<blocks, kThreads, 0, sess.stream>>>(st.d_diag.ptr, st.d_x.ptr, st.d_y.ptr, ov);
  check_cuda(cudaGetLastError(), "k_diag_mul(rhf_hess)");
  if (n_aux > 0) {
    const auto& h = sess.handle();
    if (coulomb_factor != 0.0) {
      rm_gemm(h, false, false, static_cast<int>(n_aux), 1, static_cast<int>(ov), 1.0, st.d_b_ov.ptr,
              static_cast<int>(ov), st.d_x.ptr, 1, 0.0, st.d_q.ptr, 1);
      rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), coulomb_factor,
              st.d_q.ptr, static_cast<int>(n_aux), st.d_b_ov.ptr, static_cast<int>(ov), 1.0,
              st.d_y.ptr, static_cast<int>(ov));
    }
    // Exchange 1: -sum_p (B_oo[p] * x) * B_vv[p]^T
    rm_gemm_batched(h, false, false, static_cast<int>(st.o), static_cast<int>(st.v),
                    static_cast<int>(st.o), 1.0, st.d_b_oo.ptr, static_cast<int>(st.o),
                    static_cast<long long>(oo), st.d_x.ptr, static_cast<int>(st.v), 0LL, 0.0,
                    st.d_tmp.ptr, static_cast<int>(st.v), static_cast<long long>(ov),
                    static_cast<int>(n_aux));
    rm_gemm_batched(h, false, true, static_cast<int>(st.o), static_cast<int>(st.v),
                    static_cast<int>(st.v), -1.0, st.d_tmp.ptr, static_cast<int>(st.v),
                    static_cast<long long>(ov), st.d_b_vv.ptr, static_cast<int>(st.v),
                    static_cast<long long>(vv), 0.0, st.d_ex.ptr, static_cast<int>(st.v),
                    static_cast<long long>(ov), static_cast<int>(n_aux));
    rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), 1.0, st.d_ones.ptr,
            static_cast<int>(n_aux), st.d_ex.ptr, static_cast<int>(ov), 1.0, st.d_y.ptr,
            static_cast<int>(ov));
    // Exchange 2 (reassociated O(Q * O^2 * V)): -sum_p (B_ov[p] * x^T) * B_ov[p]
    rm_gemm_batched(h, false, true, static_cast<int>(st.o), static_cast<int>(st.o),
                    static_cast<int>(st.v), 1.0, st.d_b_ov.ptr, static_cast<int>(st.v),
                    static_cast<long long>(ov), st.d_x.ptr, static_cast<int>(st.v), 0LL, 0.0,
                    st.d_u.ptr, static_cast<int>(st.o), static_cast<long long>(oo),
                    static_cast<int>(n_aux));
    rm_gemm_batched(h, false, false, static_cast<int>(st.o), static_cast<int>(st.v),
                    static_cast<int>(st.o), -1.0, st.d_u.ptr, static_cast<int>(st.o),
                    static_cast<long long>(oo), st.d_b_ov.ptr, static_cast<int>(st.v),
                    static_cast<long long>(ov), 0.0, st.d_ex.ptr, static_cast<int>(st.v),
                    static_cast<long long>(ov), static_cast<int>(n_aux));
    rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), 1.0, st.d_ones.ptr,
            static_cast<int>(n_aux), st.d_ex.ptr, static_cast<int>(ov), 1.0, st.d_y.ptr,
            static_cast<int>(ov));
  }
  check_cuda(cudaMemcpyAsync(y_ov.data(), st.d_y.ptr, ov * sizeof(double), cudaMemcpyDeviceToHost,
                             sess.stream),
             "D2H y_ov");
  check_cuda(cudaStreamSynchronize(sess.stream), "sync RhfOrbitalHessianCuda apply");
  drain.disarm();
}

struct UhfOrbitalHessianCuda::Impl {
  int device_id{0};
  std::optional<AoMoSession> sess;
  Size n_aux{0}, oa{0}, va{0}, ova{0}, ob{0}, vb{0}, ovb{0};
  DevBuf<double> d_ba_oo, d_ba_ov, d_ba_vv, d_da;
  DevBuf<double> d_bb_oo, d_bb_ov, d_bb_vv, d_db;
  DevBuf<double> d_ones, d_q;
  DevBuf<double> d_xa, d_ya, d_xb, d_yb;
  DevBuf<double> d_tmp, d_ex, d_u;

  ~Impl() noexcept {
    runtime::CudaDeviceScope scope(device_id);
    if (sess.has_value() && sess->stream != nullptr) {
      static_cast<void>(cudaStreamSynchronize(sess->stream));
    }
    d_ba_oo.reset();
    d_ba_ov.reset();
    d_ba_vv.reset();
    d_da.reset();
    d_bb_oo.reset();
    d_bb_ov.reset();
    d_bb_vv.reset();
    d_db.reset();
    d_ones.reset();
    d_q.reset();
    d_xa.reset();
    d_ya.reset();
    d_xb.reset();
    d_yb.reset();
    d_tmp.reset();
    d_ex.reset();
    d_u.reset();
    sess.reset();
  }

  void init_spin(std::span<const double> b_mo, std::span<const double> eps, Size n_mo, Size o,
                 Size v, DevBuf<double>& d_oo, DevBuf<double>& d_ov, DevBuf<double>& d_vv,
                 DevBuf<double>& d_diag, DevBuf<double>& d_x, DevBuf<double>& d_y) {
    const Size ov = o * v;
    if (ov == 0) return;
    const Size oo = o * o, vv = v * v, n_mo_sq = n_mo * n_mo;
    std::vector<double> h_oo(n_aux * oo, 0.0), h_ov(n_aux * ov, 0.0), h_vv(n_aux * vv, 0.0);
    for (Size p = 0; p < n_aux; ++p) {
      const double* bp = b_mo.data() + p * n_mo_sq;
      double* doo = h_oo.data() + p * oo;
      double* dov = h_ov.data() + p * ov;
      double* dvv = h_vv.data() + p * vv;
      for (Size i = 0; i < o; ++i) {
        std::memcpy(doo + i * o, bp + i * n_mo, o * sizeof(double));
        std::memcpy(dov + i * v, bp + i * n_mo + o, v * sizeof(double));
      }
      for (Size a = 0; a < v; ++a) {
        std::memcpy(dvv + a * v, bp + (o + a) * n_mo + o, v * sizeof(double));
      }
    }
    std::vector<double> h_diag(ov, 0.0);
    for (Size i = 0; i < o; ++i)
      for (Size a = 0; a < v; ++a) h_diag[i * v + a] = eps[o + a] - eps[i];
    d_oo.ensure(n_aux * oo);
    d_ov.ensure(n_aux * ov);
    d_vv.ensure(n_aux * vv);
    d_diag.ensure(ov);
    d_x.ensure(ov);
    d_y.ensure(ov);
    runtime::CudaStreamDrainGuard drain(sess->stream, /*active=*/true);
    if (n_aux > 0) {
      check_cuda(cudaMemcpyAsync(d_oo.ptr, h_oo.data(), h_oo.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D uhf b_oo");
      check_cuda(cudaMemcpyAsync(d_ov.ptr, h_ov.data(), h_ov.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D uhf b_ov");
      check_cuda(cudaMemcpyAsync(d_vv.ptr, h_vv.data(), h_vv.size() * sizeof(double),
                                 cudaMemcpyHostToDevice, sess->stream),
                 "H2D uhf b_vv");
    }
    check_cuda(cudaMemcpyAsync(d_diag.ptr, h_diag.data(), ov * sizeof(double),
                               cudaMemcpyHostToDevice, sess->stream),
               "H2D uhf diag");
    // Drain before stack-local h_oo/h_ov/h_vv/h_diag leave scope.
    check_cuda(cudaStreamSynchronize(sess->stream), "sync UhfOrbitalHessianCuda init_spin");
    drain.disarm();
  }

  Impl(int device_id_in, std::span<const double> b_mo_a, std::span<const double> b_mo_b,
       std::span<const double> eps_a, std::span<const double> eps_b, Size n_aux_in, Size n_mo,
       Size n_occ_a, Size n_occ_b)
      : device_id(device_id_in),
        n_aux(n_aux_in),
        oa(n_occ_a),
        va(n_mo > n_occ_a ? (n_mo - n_occ_a) : 0),
        ova(oa * va),
        ob(n_occ_b),
        vb(n_mo > n_occ_b ? (n_mo - n_occ_b) : 0),
        ovb(ob * vb) {
    auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
    runtime::CudaDeviceScope scope(device_id, cuda_throw);
    sess.emplace(device_id);
    if (ova + ovb == 0) return;
    init_spin(b_mo_a, eps_a, n_mo, oa, va, d_ba_oo, d_ba_ov, d_ba_vv, d_da, d_xa, d_ya);
    init_spin(b_mo_b, eps_b, n_mo, ob, vb, d_bb_oo, d_bb_ov, d_bb_vv, d_db, d_xb, d_yb);
    const Size max_ov = std::max(ova, ovb);
    const Size max_oo = std::max(oa * oa, ob * ob);
    d_ones.ensure(std::max<Size>(1, n_aux));
    d_q.ensure(std::max<Size>(1, n_aux));
    d_tmp.ensure(std::max<Size>(1, n_aux * max_ov));
    d_ex.ensure(std::max<Size>(1, n_aux * max_ov));
    d_u.ensure(std::max<Size>(1, n_aux * max_oo));
    runtime::CudaStreamDrainGuard drain(sess->stream, /*active=*/true);
    if (n_aux > 0) {
      const unsigned b1 = static_cast<unsigned>((n_aux + kThreads - 1) / kThreads);
      k_fill_ones<<<b1, kThreads, 0, sess->stream>>>(d_ones.ptr, n_aux);
      check_cuda(cudaGetLastError(), "k_fill_ones(uhf_hess)");
    }
    check_cuda(cudaStreamSynchronize(sess->stream), "sync UhfOrbitalHessianCuda init");
    drain.disarm();
  }
};

UhfOrbitalHessianCuda::UhfOrbitalHessianCuda(int device_id, std::span<const double> b_mo_a,
                                             std::span<const double> b_mo_b,
                                             std::span<const double> eps_a,
                                             std::span<const double> eps_b, Size n_aux, Size n_mo,
                                             Size n_occ_a, Size n_occ_b)
    : impl_(std::make_unique<Impl>(device_id, b_mo_a, b_mo_b, eps_a, eps_b, n_aux, n_mo, n_occ_a,
                                   n_occ_b)) {}

UhfOrbitalHessianCuda::~UhfOrbitalHessianCuda() noexcept = default;

void UhfOrbitalHessianCuda::apply(std::span<const double> x_ov_ab, std::span<double> y_ov_ab) {
  auto& st = *impl_;
  const Size ova = st.ova, ovb = st.ovb, n_aux = st.n_aux;
  if (ova + ovb == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(st.device_id, cuda_throw);
  auto& sess = *st.sess;

  runtime::CudaStreamDrainGuard drain(sess.stream, /*active=*/true);
  if (ova > 0) {
    check_cuda(cudaMemcpyAsync(st.d_xa.ptr, x_ov_ab.data(), ova * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D uhf x_a");
    const unsigned ba = static_cast<unsigned>((ova + kThreads - 1) / kThreads);
    k_diag_mul<<<ba, kThreads, 0, sess.stream>>>(st.d_da.ptr, st.d_xa.ptr, st.d_ya.ptr, ova);
    check_cuda(cudaGetLastError(), "k_diag_mul(uhf_hess_a)");
  }
  if (ovb > 0) {
    check_cuda(cudaMemcpyAsync(st.d_xb.ptr, x_ov_ab.data() + ova, ovb * sizeof(double),
                               cudaMemcpyHostToDevice, sess.stream),
               "H2D uhf x_b");
    const unsigned bb = static_cast<unsigned>((ovb + kThreads - 1) / kThreads);
    k_diag_mul<<<bb, kThreads, 0, sess.stream>>>(st.d_db.ptr, st.d_xb.ptr, st.d_yb.ptr, ovb);
    check_cuda(cudaGetLastError(), "k_diag_mul(uhf_hess_b)");
  }

  if (n_aux > 0) {
    const auto& h = sess.handle();
    // 1. Spin-summed Coulomb: q_P = <B_ov_a[P], x_a> + <B_ov_b[P], x_b>, y_s += 2 * B_ov_s^T * q
    double q_beta = 0.0;
    if (ova > 0) {
      rm_gemm(h, false, false, static_cast<int>(n_aux), 1, static_cast<int>(ova), 1.0,
              st.d_ba_ov.ptr, static_cast<int>(ova), st.d_xa.ptr, 1, 0.0, st.d_q.ptr, 1);
      q_beta = 1.0;
    }
    if (ovb > 0) {
      rm_gemm(h, false, false, static_cast<int>(n_aux), 1, static_cast<int>(ovb), 1.0,
              st.d_bb_ov.ptr, static_cast<int>(ovb), st.d_xb.ptr, 1, q_beta, st.d_q.ptr, 1);
    }

    auto apply_spin_cx = [&](Size o, Size v, Size ov, const DevBuf<double>& d_oo,
                             const DevBuf<double>& d_ov, const DevBuf<double>& d_vv,
                             const DevBuf<double>& d_x, DevBuf<double>& d_y) {
      if (ov == 0) return;
      const Size oo = o * o, vv = v * v;
      rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), 2.0, st.d_q.ptr,
              static_cast<int>(n_aux), d_ov.ptr, static_cast<int>(ov), 1.0, d_y.ptr,
              static_cast<int>(ov));
      // Exchange 1: -sum_p (B_oo[p] * x) * B_vv[p]^T
      rm_gemm_batched(h, false, false, static_cast<int>(o), static_cast<int>(v),
                      static_cast<int>(o), 1.0, d_oo.ptr, static_cast<int>(o),
                      static_cast<long long>(oo), d_x.ptr, static_cast<int>(v), 0LL, 0.0,
                      st.d_tmp.ptr, static_cast<int>(v), static_cast<long long>(ov),
                      static_cast<int>(n_aux));
      rm_gemm_batched(h, false, true, static_cast<int>(o), static_cast<int>(v), static_cast<int>(v),
                      -1.0, st.d_tmp.ptr, static_cast<int>(v), static_cast<long long>(ov), d_vv.ptr,
                      static_cast<int>(v), static_cast<long long>(vv), 0.0, st.d_ex.ptr,
                      static_cast<int>(v), static_cast<long long>(ov), static_cast<int>(n_aux));
      rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), 1.0, st.d_ones.ptr,
              static_cast<int>(n_aux), st.d_ex.ptr, static_cast<int>(ov), 1.0, d_y.ptr,
              static_cast<int>(ov));
      // Exchange 2 (reassociated O(Q * O^2 * V)): -sum_p (B_ov[p] * x^T) * B_ov[p]
      rm_gemm_batched(h, false, true, static_cast<int>(o), static_cast<int>(o), static_cast<int>(v),
                      1.0, d_ov.ptr, static_cast<int>(v), static_cast<long long>(ov), d_x.ptr,
                      static_cast<int>(v), 0LL, 0.0, st.d_u.ptr, static_cast<int>(o),
                      static_cast<long long>(oo), static_cast<int>(n_aux));
      rm_gemm_batched(h, false, false, static_cast<int>(o), static_cast<int>(v),
                      static_cast<int>(o), -1.0, st.d_u.ptr, static_cast<int>(o),
                      static_cast<long long>(oo), d_ov.ptr, static_cast<int>(v),
                      static_cast<long long>(ov), 0.0, st.d_ex.ptr, static_cast<int>(v),
                      static_cast<long long>(ov), static_cast<int>(n_aux));
      rm_gemm(h, false, false, 1, static_cast<int>(ov), static_cast<int>(n_aux), 1.0, st.d_ones.ptr,
              static_cast<int>(n_aux), st.d_ex.ptr, static_cast<int>(ov), 1.0, d_y.ptr,
              static_cast<int>(ov));
    };
    apply_spin_cx(st.oa, st.va, ova, st.d_ba_oo, st.d_ba_ov, st.d_ba_vv, st.d_xa, st.d_ya);
    apply_spin_cx(st.ob, st.vb, ovb, st.d_bb_oo, st.d_bb_ov, st.d_bb_vv, st.d_xb, st.d_yb);
  }

  if (ova > 0) {
    check_cuda(cudaMemcpyAsync(y_ov_ab.data(), st.d_ya.ptr, ova * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H uhf y_a");
  }
  if (ovb > 0) {
    check_cuda(cudaMemcpyAsync(y_ov_ab.data() + ova, st.d_yb.ptr, ovb * sizeof(double),
                               cudaMemcpyDeviceToHost, sess.stream),
               "D2H uhf y_b");
  }
  check_cuda(cudaStreamSynchronize(sess.stream), "sync UhfOrbitalHessianCuda apply");
  drain.disarm();
}

}  // namespace generativeqc::f12
