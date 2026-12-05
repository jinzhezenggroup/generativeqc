#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "posthf/smooth_dlpno_sparse.hpp"

namespace generativeqc::local_cc {
namespace {

void check_cuda_call(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("SparseDlpno CUDA error in ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

void check_cublas_call(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("SparseDlpno cuBLAS error in ") + what +
                             " (status=" + std::to_string(static_cast<int>(st)) + ")");
  }
}

/** RAII device buffer wrapper ensuring deterministic cudaFree cleanup on normal or error exit. */
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count_ > 0) {
      check_cuda_call(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
    }
  }
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
};

/** RAII cuBLAS handle wrapper. */
class CublasHandleGuard {
 public:
  CublasHandleGuard() { check_cublas_call(cublasCreate(&handle_), "cublasCreate"); }
  ~CublasHandleGuard() {
    if (handle_ != nullptr) {
      cublasDestroy(handle_);
    }
  }
  CublasHandleGuard(const CublasHandleGuard&) = delete;
  CublasHandleGuard& operator=(const CublasHandleGuard&) = delete;

  cublasHandle_t get() const noexcept { return handle_; }

 private:
  cublasHandle_t handle_{nullptr};
};

/** Fused transpose of two batched [B, m, r, r] row-major tensors into [B, r, m, r] row-major
 *  layout so the second PP-ladder contraction sum_q X[p,q] * B[p,q]^T executes as a single
 *  strided-batched cuBLAS GEMM across all B pairs and all m auxiliary indices.
 */
__global__ void transpose_bmrr_to_brmr_pair_kernel(const double* __restrict__ b_in,
                                                   const double* __restrict__ x_in,
                                                   double* __restrict__ b_out,
                                                   double* __restrict__ x_out, std::size_t n_pairs,
                                                   std::size_t m, std::size_t r) {
  const std::size_t total = n_pairs * m * r * r;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  const std::size_t rr = r * r;
  const std::size_t mrr = m * rr;
  const std::size_t p = tid / mrr;
  const std::size_t rem1 = tid % mrr;
  const std::size_t q = rem1 / rr;
  const std::size_t rem2 = rem1 % rr;
  const std::size_t a = rem2 / r;
  const std::size_t d = rem2 % r;

  const std::size_t dst_idx = p * mrr + (a * m + q) * r + d;
  b_out[dst_idx] = b_in[tid];
  x_out[dst_idx] = x_in[tid];
}

}  // namespace

std::size_t run_sparse_dlpno_ladder_buckets_cuda(std::vector<SparseCudaLadderBucket>& buckets,
                                                 std::size_t device_memory_budget_bytes,
                                                 cublasHandle_t existing_handle) {
  if (buckets.empty()) return 0;

  std::unique_ptr<CublasHandleGuard> owned_handle;
  cublasHandle_t handle = existing_handle;
  if (handle == nullptr) {
    owned_handle = std::make_unique<CublasHandleGuard>();
    handle = owned_handle->get();
  }
  std::size_t total_flops = 0;
  const double one = 1.0;
  const double zero = 0.0;

  for (auto& bucket : buckets) {
    if (bucket.n_pairs == 0 || bucket.r_pad == 0 || bucket.m_pad == 0) continue;

    const std::size_t r = bucket.r_pad;
    const std::size_t m = bucket.m_pad;
    const std::size_t rr = r * r;
    const std::size_t mrr = m * rr;

    if (bucket.b_vv.size() != bucket.n_pairs * mrr || bucket.t2.size() != bucket.n_pairs * rr) {
      throw std::invalid_argument("SparseCudaLadderBucket payload dimensions mismatch");
    }
    bucket.r_pp.assign(bucket.n_pairs * rr, 0.0);

    // Device memory per pair: d_b, d_x, d_b_perm, d_x_perm (4 * mrr) + d_t, d_r (2 * rr).
    const std::size_t bytes_per_pair = (4 * mrr + 2 * rr) * sizeof(double);
    std::size_t chunk_pairs = bucket.n_pairs;
    if (device_memory_budget_bytes > 0) {
      const std::size_t max_pairs = device_memory_budget_bytes / bytes_per_pair;
      if (max_pairs == 0) {
        throw std::runtime_error(
            "SparseDlpno CUDA device_memory_budget_bytes too small for a single ladder pair: "
            "needed=" +
            std::to_string(bytes_per_pair) +
            " bytes > budget=" + std::to_string(device_memory_budget_bytes) + " bytes");
      }
      chunk_pairs = std::min(chunk_pairs, max_pairs);
    }

    DeviceBuffer<double> d_b(chunk_pairs * mrr);
    DeviceBuffer<double> d_x(chunk_pairs * mrr);
    DeviceBuffer<double> d_b_perm(chunk_pairs * mrr);
    DeviceBuffer<double> d_x_perm(chunk_pairs * mrr);
    DeviceBuffer<double> d_t(chunk_pairs * rr);
    DeviceBuffer<double> d_r(chunk_pairs * rr);

    const int r_i = static_cast<int>(r);
    const int mr_i = static_cast<int>(m * r);
    const long long stride_t = static_cast<long long>(rr);
    const long long stride_mrr = static_cast<long long>(mrr);

    for (std::size_t offset = 0; offset < bucket.n_pairs; offset += chunk_pairs) {
      const std::size_t batch = std::min(chunk_pairs, bucket.n_pairs - offset);
      const int batch_i = static_cast<int>(batch);

      check_cuda_call(cudaMemcpy(d_b.data(), bucket.b_vv.data() + offset * mrr,
                                 batch * mrr * sizeof(double), cudaMemcpyHostToDevice),
                      "cudaMemcpy(b_vv H2D)");
      check_cuda_call(cudaMemcpy(d_t.data(), bucket.t2.data() + offset * rr,
                                 batch * rr * sizeof(double), cudaMemcpyHostToDevice),
                      "cudaMemcpy(t2 H2D)");

      // Step 1: Row-major X[p] [(m*r) x r] = B_vv[p] [(m*r) x r] * T[p] [r x r]
      // Col-major: X^T [r x (m*r)] = T^T [r x r] * B_vv^T [r x (m*r)].
      check_cublas_call(
          cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, r_i, mr_i, r_i, &one,
                                    d_t.data(), r_i, stride_t, d_b.data(), r_i, stride_mrr, &zero,
                                    d_x.data(), r_i, stride_mrr, batch_i),
          "cublasDgemmStridedBatched(PP ladder step 1)");

      // Transpose [batch, m, r, r] -> [batch, r, m, r] for single-call reduction over (q, d).
      const std::size_t total_elems = batch * mrr;
      constexpr int kBlock = 256;
      const int grid = static_cast<int>((total_elems + kBlock - 1) / kBlock);
      transpose_bmrr_to_brmr_pair_kernel<<<grid, kBlock>>>(d_b.data(), d_x.data(), d_b_perm.data(),
                                                           d_x_perm.data(), batch, m, r);
      check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_pair_kernel");

      // Step 2: Row-major R_pp[p] [r x r] = X_perm[p] [r x (m*r)] * B_perm[p]^T [(m*r) x r]
      // Col-major: R_pp^T [r x r] = (B_perm^T)^T [r x (m*r)] * X_perm^T [(m*r) x r].
      check_cublas_call(
          cublasDgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, r_i, r_i, mr_i, &one,
                                    d_b_perm.data(), mr_i, stride_mrr, d_x_perm.data(), mr_i,
                                    stride_mrr, &zero, d_r.data(), r_i, stride_t, batch_i),
          "cublasDgemmStridedBatched(PP ladder step 2)");

      check_cuda_call(cudaMemcpy(bucket.r_pp.data() + offset * rr, d_r.data(),
                                 batch * rr * sizeof(double), cudaMemcpyDeviceToHost),
                      "cudaMemcpy(r_pp D2H)");
      total_flops += 4 * batch * m * r * r * r;
    }
  }

  return total_flops;
}

std::size_t run_sparse_dlpno_triples_gemm_batch_cuda(SparseCudaTriplesContractionBatch& batch,
                                                     std::size_t device_memory_budget_bytes) {
  if (batch.n_triples == 0 || batch.r_pad == 0 || batch.r_pair_pad == 0) return 0;

  const std::size_t m_dim = batch.r_pad * batch.r_pad;
  const std::size_t k_dim = batch.r_pair_pad;
  const std::size_t n_dim = batch.r_pad;
  const std::size_t lhs_stride = m_dim * k_dim;
  const std::size_t rhs_stride = k_dim * n_dim;
  const std::size_t out_stride = m_dim * n_dim;

  if (batch.lhs.size() != batch.n_triples * lhs_stride ||
      batch.rhs.size() != batch.n_triples * rhs_stride) {
    throw std::invalid_argument("SparseCudaTriplesContractionBatch payload dimensions mismatch");
  }
  batch.out.assign(batch.n_triples * out_stride, 0.0);

  const std::size_t bytes_per_triple = (lhs_stride + rhs_stride + out_stride) * sizeof(double);
  std::size_t chunk_triples = batch.n_triples;
  if (device_memory_budget_bytes > 0) {
    const std::size_t max_triples = device_memory_budget_bytes / bytes_per_triple;
    if (max_triples == 0) {
      throw std::runtime_error(
          "SparseDlpno CUDA device_memory_budget_bytes too small for a single triple contraction: "
          "needed=" +
          std::to_string(bytes_per_triple) +
          " bytes > budget=" + std::to_string(device_memory_budget_bytes) + " bytes");
    }
    chunk_triples = std::min(chunk_triples, max_triples);
  }

  CublasHandleGuard handle;
  DeviceBuffer<double> d_lhs(chunk_triples * lhs_stride);
  DeviceBuffer<double> d_rhs(chunk_triples * rhs_stride);
  DeviceBuffer<double> d_out(chunk_triples * out_stride);

  const int m_i = static_cast<int>(m_dim);
  const int k_i = static_cast<int>(k_dim);
  const int n_i = static_cast<int>(n_dim);
  const double one = 1.0;
  const double zero = 0.0;

  std::size_t total_flops = 0;
  for (std::size_t offset = 0; offset < batch.n_triples; offset += chunk_triples) {
    const std::size_t cur = std::min(chunk_triples, batch.n_triples - offset);
    check_cuda_call(cudaMemcpy(d_lhs.data(), batch.lhs.data() + offset * lhs_stride,
                               cur * lhs_stride * sizeof(double), cudaMemcpyHostToDevice),
                    "cudaMemcpy(triples lhs H2D)");
    check_cuda_call(cudaMemcpy(d_rhs.data(), batch.rhs.data() + offset * rhs_stride,
                               cur * rhs_stride * sizeof(double), cudaMemcpyHostToDevice),
                    "cudaMemcpy(triples rhs H2D)");

    // Row-major out[m_dim x n_dim] = lhs[m_dim x k_dim] * rhs[k_dim x n_dim]
    // Col-major: out^T[n_dim x m_dim] = rhs^T[n_dim x k_dim] * lhs^T[k_dim x m_dim].
    check_cublas_call(cublasDgemmStridedBatched(
                          handle.get(), CUBLAS_OP_N, CUBLAS_OP_N, n_i, m_i, k_i, &one, d_rhs.data(),
                          n_i, static_cast<long long>(rhs_stride), d_lhs.data(), k_i,
                          static_cast<long long>(lhs_stride), &zero, d_out.data(), n_i,
                          static_cast<long long>(out_stride), static_cast<int>(cur)),
                      "cublasDgemmStridedBatched(triples)");

    check_cuda_call(cudaMemcpy(batch.out.data() + offset * out_stride, d_out.data(),
                               cur * out_stride * sizeof(double), cudaMemcpyDeviceToHost),
                    "cudaMemcpy(triples out D2H)");
    total_flops += 2 * cur * m_dim * k_dim * n_dim;
  }
  return total_flops;
}

}  // namespace generativeqc::local_cc
