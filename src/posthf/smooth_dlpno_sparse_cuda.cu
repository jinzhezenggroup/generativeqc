#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "posthf/smooth_dlpno_sparse.hpp"
#include "tensor/cuda_contraction.cuh"

namespace generativeqc::local_cc {

/** RAII reusable device buffer ensuring deterministic cudaFree cleanup on normal or error exit. */
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { ensure(count); }
  ~DeviceBuffer() { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void ensure(std::size_t count) {
    if (count <= capacity_) {
      count_ = count;
      return;
    }
    release();
    if (count > 0) {
      const std::size_t bytes = count * sizeof(T);
      const cudaError_t err = cudaMalloc(&ptr_, bytes);
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("SparseDlpno CUDA error in cudaMalloc: ") +
                                 cudaGetErrorString(err));
      }
      capacity_ = count;
      count_ = count;
    }
  }

  void release() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
      ptr_ = nullptr;
      capacity_ = 0;
      count_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
  std::size_t capacity_{0};
};

/** Concrete stream-bound contraction context delegating cuBLAS ownership to
 *  generativeqc::tensor::CudaContractionContext and retaining resident GPU workspace buffers
 *  across CCSD iterations and triples batches to eliminate per-iteration cudaMalloc/cudaFree. */
struct SparseCudaContext {
  cudaStream_t stream{nullptr};
  tensor::CudaContractionContext contraction{};
  DeviceBuffer<double> d_b;
  DeviceBuffer<double> d_x;
  DeviceBuffer<double> d_b_perm;
  DeviceBuffer<double> d_x_perm;
  DeviceBuffer<double> d_t;
  DeviceBuffer<double> d_r;
  DeviceBuffer<double> d_lhs;
  DeviceBuffer<double> d_rhs;
  DeviceBuffer<double> d_out;

  SparseCudaContext() {
    const cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("SparseDlpno failed to create CUDA stream: ") +
                               cudaGetErrorString(err));
    }
    try {
      if (!contraction.prepare(stream)) {
        throw std::runtime_error(
            "SparseDlpno failed to prepare CudaContractionContext within provider allowance");
      }
    } catch (...) {
      contraction.reset();
      if (stream != nullptr) {
        (void)cudaStreamDestroy(stream);
        stream = nullptr;
      }
      throw;
    }
  }

  ~SparseCudaContext() {
    d_b.release();
    d_x.release();
    d_b_perm.release();
    d_x_perm.release();
    d_t.release();
    d_r.release();
    d_lhs.release();
    d_rhs.release();
    d_out.release();
    contraction.reset();
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  SparseCudaContext(const SparseCudaContext&) = delete;
  SparseCudaContext& operator=(const SparseCudaContext&) = delete;
};

void SparseCudaContextDeleter::operator()(SparseCudaContext* ptr) const noexcept { delete ptr; }

SparseCudaContextPtr create_sparse_cuda_context() {
  return SparseCudaContextPtr(new SparseCudaContext());
}

bool has_visible_cuda_device_sparse() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

namespace {

void check_cuda_call(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("SparseDlpno CUDA error in ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

std::size_t checked_mul_cu(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("SparseDlpno CUDA size overflow in ") + what);
  }
  return a * b;
}

std::size_t checked_add_cu(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("SparseDlpno CUDA size overflow in ") + what);
  }
  return a + b;
}

int checked_int_dim(std::size_t v, const char* what) {
  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(std::string("SparseDlpno CUDA int dimension overflow in ") + what);
  }
  return static_cast<int>(v);
}

/** Fused transpose of two batched [B, m, r, r] row-major tensors into [B, r, m, r] row-major
 *  layout so the second PP-ladder contraction sum_q X[p,q] * B[p,q]^T executes as a single
 *  strided-batched GEMM across all B pairs and all m auxiliary indices.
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
                                                 SparseCudaContext* existing_context) {
  if (buckets.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();
  std::size_t total_flops = 0;

  for (auto& bucket : buckets) {
    if (bucket.n_pairs == 0 || bucket.r_pad == 0 || bucket.m_pad == 0) continue;

    const std::size_t r = bucket.r_pad;
    const std::size_t m = bucket.m_pad;
    const std::size_t rr = checked_mul_cu(r, r, "ladder r_pad^2");
    const std::size_t mr = checked_mul_cu(m, r, "ladder m_pad * r_pad");
    const std::size_t mrr = checked_mul_cu(m, rr, "ladder m_pad * r_pad^2");
    const std::size_t expected_bvv = checked_mul_cu(bucket.n_pairs, mrr, "ladder b_vv payload");
    const std::size_t expected_t2 = checked_mul_cu(bucket.n_pairs, rr, "ladder t2 payload");

    if (bucket.b_vv.size() != expected_bvv || bucket.t2.size() != expected_t2) {
      throw std::invalid_argument("SparseCudaLadderBucket payload dimensions mismatch");
    }
    bucket.r_pp.assign(expected_t2, 0.0);

    // Device memory per pair: d_b, d_x, d_b_perm, d_x_perm (4 * mrr) + d_t, d_r (2 * rr).
    const std::size_t elems_per_pair =
        checked_add_cu(checked_mul_cu(4, mrr, "ladder 4*mrr"), checked_mul_cu(2, rr, "ladder 2*rr"),
                       "ladder elems_per_pair");
    const std::size_t bytes_per_pair =
        checked_mul_cu(elems_per_pair, sizeof(double), "ladder bytes_per_pair");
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

    const int r_i = checked_int_dim(r, "ladder r_pad");
    const int mr_i = checked_int_dim(mr, "ladder m_pad * r_pad");
    const auto stride_t = static_cast<generativeqc_tensor::I>(rr);
    const auto stride_mrr = static_cast<generativeqc_tensor::I>(mrr);

    ctx->d_b.ensure(checked_mul_cu(chunk_pairs, mrr, "d_b"));
    ctx->d_x.ensure(checked_mul_cu(chunk_pairs, mrr, "d_x"));
    ctx->d_b_perm.ensure(checked_mul_cu(chunk_pairs, mrr, "d_b_perm"));
    ctx->d_x_perm.ensure(checked_mul_cu(chunk_pairs, mrr, "d_x_perm"));
    ctx->d_t.ensure(checked_mul_cu(chunk_pairs, rr, "d_t"));
    ctx->d_r.ensure(checked_mul_cu(chunk_pairs, rr, "d_r"));
    auto& d_b = ctx->d_b;
    auto& d_x = ctx->d_x;
    auto& d_b_perm = ctx->d_b_perm;
    auto& d_x_perm = ctx->d_x_perm;
    auto& d_t = ctx->d_t;
    auto& d_r = ctx->d_r;

    for (std::size_t offset = 0; offset < bucket.n_pairs; offset += chunk_pairs) {
      const std::size_t batch = std::min(chunk_pairs, bucket.n_pairs - offset);
      const int batch_i = checked_int_dim(batch, "ladder batch");

      check_cuda_call(cudaMemcpyAsync(d_b.data(), bucket.b_vv.data() + offset * mrr,
                                      batch * mrr * sizeof(double), cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(b_vv H2D)");
      check_cuda_call(cudaMemcpyAsync(d_t.data(), bucket.t2.data() + offset * rr,
                                      batch * rr * sizeof(double), cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(t2 H2D)");

      // Step 1: Row-major X[p] [(m*r) x r] = B_vv[p] [(m*r) x r] * T[p] [r x r] on context stream.
      generativeqc_tensor::gemm(handle, 'N', 'N', mr_i, r_i, r_i, d_b.data(), d_t.data(),
                                d_x.data(), stride_mrr, stride_t, stride_mrr, batch_i, 1.0, 0.0);

      // Transpose [batch, m, r, r] -> [batch, r, m, r] on the exact same stream.
      const std::size_t total_elems = batch * mrr;
      constexpr int kBlock = 256;
      const int grid = checked_int_dim((total_elems + kBlock - 1) / kBlock, "transpose grid");
      transpose_bmrr_to_brmr_pair_kernel<<<grid, kBlock, 0, stream>>>(
          d_b.data(), d_x.data(), d_b_perm.data(), d_x_perm.data(), batch, m, r);
      check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_pair_kernel");

      // Step 2: Row-major R_pp[p] [r x r] = X_perm[p] [r x (m*r)] * B_perm[p]^T [(m*r) x r].
      generativeqc_tensor::gemm(handle, 'N', 'T', r_i, r_i, mr_i, d_x_perm.data(), d_b_perm.data(),
                                d_r.data(), stride_mrr, stride_mrr, stride_t, batch_i, 1.0, 0.0);

      check_cuda_call(cudaMemcpyAsync(bucket.r_pp.data() + offset * rr, d_r.data(),
                                      batch * rr * sizeof(double), cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(r_pp D2H)");
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(ladder chunk)");
      total_flops += 4 * batch * m * r * r * r;
    }
  }

  return total_flops;
}

std::size_t run_sparse_dlpno_triples_gemm_batch_cuda(SparseCudaTriplesContractionBatch& batch,
                                                     std::size_t device_memory_budget_bytes,
                                                     SparseCudaContext* existing_context) {
  if (batch.n_triples == 0 || batch.r_pad == 0 || batch.r_pair_pad == 0) return 0;

  const std::size_t m_dim = checked_mul_cu(batch.r_pad, batch.r_pad, "triples r_pad^2");
  const std::size_t k_dim = batch.r_pair_pad;
  const std::size_t n_dim = batch.r_pad;
  const std::size_t lhs_stride = checked_mul_cu(m_dim, k_dim, "triples lhs_stride");
  const std::size_t rhs_stride = checked_mul_cu(k_dim, n_dim, "triples rhs_stride");
  const std::size_t out_stride = checked_mul_cu(m_dim, n_dim, "triples out_stride");
  const std::size_t expected_lhs = checked_mul_cu(batch.n_triples, lhs_stride, "triples lhs");
  const std::size_t expected_rhs = checked_mul_cu(batch.n_triples, rhs_stride, "triples rhs");
  const std::size_t expected_out = checked_mul_cu(batch.n_triples, out_stride, "triples out");

  if (batch.lhs.size() != expected_lhs || batch.rhs.size() != expected_rhs) {
    throw std::invalid_argument("SparseCudaTriplesContractionBatch payload dimensions mismatch");
  }
  batch.out.assign(expected_out, 0.0);

  const std::size_t elems_per_triple =
      checked_add_cu(checked_add_cu(lhs_stride, rhs_stride, "triples lhs+rhs"), out_stride,
                     "triples elems_per_triple");
  const std::size_t bytes_per_triple =
      checked_mul_cu(elems_per_triple, sizeof(double), "triples bytes_per_triple");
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

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  const int m_i = checked_int_dim(m_dim, "triples m_dim");
  const int k_i = checked_int_dim(k_dim, "triples k_dim");
  const int n_i = checked_int_dim(n_dim, "triples n_dim");
  const auto lhs_s = static_cast<generativeqc_tensor::I>(lhs_stride);
  const auto rhs_s = static_cast<generativeqc_tensor::I>(rhs_stride);
  const auto out_s = static_cast<generativeqc_tensor::I>(out_stride);

  ctx->d_lhs.ensure(checked_mul_cu(chunk_triples, lhs_stride, "d_lhs"));
  ctx->d_rhs.ensure(checked_mul_cu(chunk_triples, rhs_stride, "d_rhs"));
  ctx->d_out.ensure(checked_mul_cu(chunk_triples, out_stride, "d_out"));
  auto& d_lhs = ctx->d_lhs;
  auto& d_rhs = ctx->d_rhs;
  auto& d_out = ctx->d_out;

  std::size_t total_flops = 0;
  for (std::size_t offset = 0; offset < batch.n_triples; offset += chunk_triples) {
    const std::size_t cur = std::min(chunk_triples, batch.n_triples - offset);
    const int cur_i = checked_int_dim(cur, "triples chunk");
    check_cuda_call(
        cudaMemcpyAsync(d_lhs.data(), batch.lhs.data() + offset * lhs_stride,
                        cur * lhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(triples lhs H2D)");
    check_cuda_call(
        cudaMemcpyAsync(d_rhs.data(), batch.rhs.data() + offset * rhs_stride,
                        cur * rhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(triples rhs H2D)");

    // Row-major out[m_dim x n_dim] = lhs[m_dim x k_dim] * rhs[k_dim x n_dim] on context stream.
    generativeqc_tensor::gemm(handle, 'N', 'N', m_i, n_i, k_i, d_lhs.data(), d_rhs.data(),
                              d_out.data(), lhs_s, rhs_s, out_s, cur_i, 1.0, 0.0);

    check_cuda_call(
        cudaMemcpyAsync(batch.out.data() + offset * out_stride, d_out.data(),
                        cur * out_stride * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync(triples out D2H)");
    check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(triples chunk)");
    total_flops += 2 * cur * m_dim * k_dim * n_dim;
  }
  return total_flops;
}

}  // namespace generativeqc::local_cc
