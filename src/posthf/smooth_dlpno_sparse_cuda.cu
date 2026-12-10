#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "f12/generated_smooth_local_triples_cuda.cuh"
#include "f12/generated_smooth_sparse_cc_cuda.cuh"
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
  std::size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }

 private:
  T* ptr_{nullptr};
  std::size_t count_{0};
  std::size_t capacity_{0};
};

/** Concrete stream-bound contraction context delegating cuBLAS ownership to
 *  generativeqc::tensor::CudaContractionContext and retaining resident GPU workspace buffers
 *  across CCSD/Lambda iterations and triples batches to eliminate per-iteration
 * cudaMalloc/cudaFree. */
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
  DeviceBuffer<double> d_aot_in;
  DeviceBuffer<double> d_aot_out;
  DeviceBuffer<double> d_aot_arena;
  DeviceBuffer<int> d_nonfinite;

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
      d_nonfinite.ensure(1);
    } catch (...) {
      d_nonfinite.release();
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
    d_aot_in.release();
    d_aot_out.release();
    d_aot_arena.release();
    d_nonfinite.release();
    contraction.reset();
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  std::size_t ladder_bytes() const noexcept {
    return d_b.capacity_bytes() + d_x.capacity_bytes() + d_b_perm.capacity_bytes() +
           d_x_perm.capacity_bytes() + d_t.capacity_bytes() + d_r.capacity_bytes();
  }

  std::size_t gemm_bytes() const noexcept {
    return d_lhs.capacity_bytes() + d_rhs.capacity_bytes() + d_out.capacity_bytes();
  }

  std::size_t aot_bytes() const noexcept {
    return d_aot_in.capacity_bytes() + d_aot_out.capacity_bytes() + d_aot_arena.capacity_bytes();
  }

  void release_ladder_buffers() noexcept {
    d_b.release();
    d_x.release();
    d_b_perm.release();
    d_x_perm.release();
    d_t.release();
    d_r.release();
  }

  void release_gemm_buffers() noexcept {
    d_lhs.release();
    d_rhs.release();
    d_out.release();
  }

  void release_aot_buffers() noexcept {
    d_aot_in.release();
    d_aot_out.release();
    d_aot_arena.release();
  }

  std::size_t allocated_bytes() const noexcept {
    return ladder_bytes() + gemm_bytes() + aot_bytes() + d_nonfinite.capacity_bytes();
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

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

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

void check_device_budget_item(std::size_t needed_bytes, std::size_t budget_bytes,
                              const char* label) {
  if (budget_bytes > 0 && needed_bytes > budget_bytes) {
    throw std::runtime_error(std::string("SparseDlpno CUDA device_memory_budget_bytes too small "
                                         "for ") +
                             label + ": needed=" + std::to_string(needed_bytes) +
                             " bytes > budget=" + std::to_string(budget_bytes) + " bytes");
  }
}

void record_peak(SparseCudaTelemetry* telemetry, std::size_t bytes) noexcept {
  if (telemetry != nullptr) {
    telemetry->peak_device_bytes = std::max(telemetry->peak_device_bytes, bytes);
  }
}

enum class WorkspaceGroup { Ladder, Gemm, Aot };

/** Return the device budget available for `active_group` after accounting for `d_nonfinite` and
 *  other retained workspace groups; if `needed_for_one_or_batch` would exceed `budget_bytes`,
 *  synchronizes the stream and releases inactive workspace groups before checking admission. */
std::size_t prepare_group_budget(SparseCudaContext* ctx, std::size_t budget_bytes,
                                 WorkspaceGroup active_group, std::size_t min_needed_bytes,
                                 const char* label) {
  if (budget_bytes == 0) return 0;
  auto group_bytes = [&](WorkspaceGroup g) noexcept -> std::size_t {
    if (g == WorkspaceGroup::Ladder) return ctx->ladder_bytes();
    if (g == WorkspaceGroup::Gemm) return ctx->gemm_bytes();
    return ctx->aot_bytes();
  };
  std::size_t other_live = ctx->allocated_bytes() - group_bytes(active_group);
  if (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live) {
    check_cuda_call(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(budget reclaim)");
    if (active_group != WorkspaceGroup::Ladder) ctx->release_ladder_buffers();
    if (active_group != WorkspaceGroup::Gemm) ctx->release_gemm_buffers();
    if (active_group != WorkspaceGroup::Aot) ctx->release_aot_buffers();
    other_live = ctx->allocated_bytes() - group_bytes(active_group);
  }
  if (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live) {
    check_device_budget_item(checked_add_cu(other_live, min_needed_bytes, "device budget total"),
                             budget_bytes, label);
  }
  return budget_bytes - other_live;
}

/** Ensure three DeviceBuffers fit within `budget_bytes` including all retained context buffers,
 *  releasing oversized inactive or same-group buffers before growing if needed. */
void ensure_three_within_budget(SparseCudaContext* ctx, WorkspaceGroup group,
                                DeviceBuffer<double>& b0, std::size_t n0, DeviceBuffer<double>& b1,
                                std::size_t n1, DeviceBuffer<double>& b2, std::size_t n2,
                                std::size_t budget_bytes, const char* label) {
  const std::size_t req_bytes =
      checked_mul_cu(checked_add_cu(checked_add_cu(n0, n1, "buf n0+n1"), n2, "buf n0+n1+n2"),
                     sizeof(double), "three-buffer req_bytes");
  if (budget_bytes > 0) {
    const std::size_t avail = prepare_group_budget(ctx, budget_bytes, group, req_bytes, label);
    const std::size_t proj_group = std::max(b0.capacity_bytes(), n0 * sizeof(double)) +
                                   std::max(b1.capacity_bytes(), n1 * sizeof(double)) +
                                   std::max(b2.capacity_bytes(), n2 * sizeof(double));
    if (proj_group > avail) {
      check_cuda_call(cudaStreamSynchronize(ctx->stream),
                      "cudaStreamSynchronize(same-group reclaim)");
      b0.release();
      b1.release();
      b2.release();
    }
  }
  b0.ensure(n0);
  b1.ensure(n1);
  b2.ensure(n2);
}

/** Fused transpose of two batched [B, m, r, r] row-major tensors into [B, r, m, r] row-major
 *  layout so the second PP-ladder contraction sum_q X[p,q] * B[p,q]^T executes as a single
 *  strided-batched GEMM across all B pairs and all m auxiliary indices. */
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

void verify_nonfinite_flag(SparseCudaContext* ctx, SparseCudaTelemetry* telemetry,
                           const char* label) {
  int host_flag = 0;
  const auto t_d2h0 = Clock::now();
  check_cuda_call(cudaMemcpyAsync(&host_flag, ctx->d_nonfinite.data(), sizeof(int),
                                  cudaMemcpyDeviceToHost, ctx->stream),
                  "cudaMemcpyAsync(nonfinite flag D2H)");
  const auto t_d2h1 = Clock::now();
  check_cuda_call(cudaStreamSynchronize(ctx->stream), label);
  const auto t_sync1 = Clock::now();
  if (telemetry != nullptr) {
    telemetry->d2h_bytes += sizeof(int);
    telemetry->d2h_sec += elapsed_sec(t_d2h0, t_d2h1);
    telemetry->sync_sec += elapsed_sec(t_d2h1, t_sync1);
    ++telemetry->sync_count;
  }
  if (host_flag != 0) {
    throw std::runtime_error(std::string("SparseDlpno CUDA AOT kernel produced non-finite output "
                                         "in ") +
                             label);
  }
}

}  // namespace

std::size_t run_sparse_dlpno_ladder_buckets_cuda(std::vector<SparseCudaLadderBucket>& buckets,
                                                 std::size_t device_memory_budget_bytes,
                                                 SparseCudaContext* existing_context,
                                                 SparseCudaTelemetry* telemetry) {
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
      const std::size_t avail =
          prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Ladder,
                               bytes_per_pair, "a single ladder pair");
      const std::size_t max_pairs = avail / bytes_per_pair;
      if (max_pairs == 0) {
        check_device_budget_item(bytes_per_pair + ctx->d_nonfinite.capacity_bytes(),
                                 device_memory_budget_bytes, "a single ladder pair");
      }
      chunk_pairs = std::min(chunk_pairs, max_pairs);
      const std::size_t need_mrr_b = checked_mul_cu(chunk_pairs, mrr, "d_b") * sizeof(double);
      const std::size_t need_rr_b = checked_mul_cu(chunk_pairs, rr, "d_t") * sizeof(double);
      const std::size_t proj_group = std::max(ctx->d_b.capacity_bytes(), need_mrr_b) +
                                     std::max(ctx->d_x.capacity_bytes(), need_mrr_b) +
                                     std::max(ctx->d_b_perm.capacity_bytes(), need_mrr_b) +
                                     std::max(ctx->d_x_perm.capacity_bytes(), need_mrr_b) +
                                     std::max(ctx->d_t.capacity_bytes(), need_rr_b) +
                                     std::max(ctx->d_r.capacity_bytes(), need_rr_b);
      if (proj_group > avail) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(ladder reclaim)");
        ctx->release_ladder_buffers();
      }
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
    record_peak(telemetry, std::max(ctx->allocated_bytes(), chunk_pairs * bytes_per_pair));

    for (std::size_t offset = 0; offset < bucket.n_pairs; offset += chunk_pairs) {
      const std::size_t batch = std::min(chunk_pairs, bucket.n_pairs - offset);
      const int batch_i = checked_int_dim(batch, "ladder batch");
      const std::size_t h2d_bytes = (batch * mrr + batch * rr) * sizeof(double);
      const std::size_t d2h_bytes = (batch * rr) * sizeof(double);

      const auto t_h2d0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(ctx->d_b.data(), bucket.b_vv.data() + offset * mrr,
                                      batch * mrr * sizeof(double), cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(b_vv H2D)");
      check_cuda_call(cudaMemcpyAsync(ctx->d_t.data(), bucket.t2.data() + offset * rr,
                                      batch * rr * sizeof(double), cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(t2 H2D)");
      const auto t_k0 = Clock::now();

      generativeqc_tensor::gemm(handle, 'N', 'N', mr_i, r_i, r_i, ctx->d_b.data(), ctx->d_t.data(),
                                ctx->d_x.data(), stride_mrr, stride_t, stride_mrr, batch_i, 1.0,
                                0.0);

      const std::size_t total_elems = batch * mrr;
      constexpr int kBlock = 256;
      const int grid = checked_int_dim((total_elems + kBlock - 1) / kBlock, "transpose grid");
      transpose_bmrr_to_brmr_pair_kernel<<<grid, kBlock, 0, stream>>>(
          ctx->d_b.data(), ctx->d_x.data(), ctx->d_b_perm.data(), ctx->d_x_perm.data(), batch, m,
          r);
      check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_pair_kernel");

      generativeqc_tensor::gemm(handle, 'N', 'T', r_i, r_i, mr_i, ctx->d_x_perm.data(),
                                ctx->d_b_perm.data(), ctx->d_r.data(), stride_mrr, stride_mrr,
                                stride_t, batch_i, 1.0, 0.0);
      const auto t_d2h0 = Clock::now();

      check_cuda_call(cudaMemcpyAsync(bucket.r_pp.data() + offset * rr, ctx->d_r.data(), d2h_bytes,
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(r_pp D2H)");
      const auto t_sync0 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(ladder chunk)");
      const auto t_sync1 = Clock::now();

      const std::size_t flops = 4 * batch * m * r * r * r;
      total_flops += flops;
      if (telemetry != nullptr) {
        ++telemetry->batches;
        telemetry->kernels += 3;
        telemetry->flops += flops;
        telemetry->h2d_bytes += h2d_bytes;
        telemetry->d2h_bytes += d2h_bytes;
        ++telemetry->sync_count;
        telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
        telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
        telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
        telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
      }
    }
  }

  return total_flops;
}

std::size_t run_sparse_dlpno_strided_gemm_batch_cuda(SparseCudaStridedGemmBatch& batch,
                                                     std::size_t device_memory_budget_bytes,
                                                     SparseCudaContext* existing_context,
                                                     SparseCudaTelemetry* telemetry) {
  if (batch.n_items == 0 || batch.m == 0 || batch.n == 0 || batch.k == 0) return 0;

  const std::size_t lhs_stride = checked_mul_cu(batch.m, batch.k, "strided lhs_stride");
  const std::size_t rhs_stride = checked_mul_cu(batch.k, batch.n, "strided rhs_stride");
  const std::size_t out_stride = checked_mul_cu(batch.m, batch.n, "strided out_stride");
  if (batch.lhs.size() != checked_mul_cu(batch.n_items, lhs_stride, "strided lhs") ||
      batch.rhs.size() != checked_mul_cu(batch.n_items, rhs_stride, "strided rhs")) {
    throw std::invalid_argument("SparseCudaStridedGemmBatch payload dimensions mismatch");
  }
  batch.out.assign(checked_mul_cu(batch.n_items, out_stride, "strided out"), 0.0);

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const std::size_t elems_per = checked_add_cu(
      checked_add_cu(lhs_stride, rhs_stride, "strided lhs+rhs"), out_stride, "strided elems");
  const std::size_t bytes_per = checked_mul_cu(elems_per, sizeof(double), "strided bytes_per");
  std::size_t chunk = batch.n_items;
  if (device_memory_budget_bytes > 0) {
    const std::size_t avail = prepare_group_budget(
        ctx, device_memory_budget_bytes, WorkspaceGroup::Gemm, bytes_per, "strided GEMM item");
    chunk = std::min(chunk, avail / bytes_per);
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();
  const int m_i = checked_int_dim(batch.m, "strided m");
  const int n_i = checked_int_dim(batch.n, "strided n");
  const int k_i = checked_int_dim(batch.k, "strided k");
  const auto lhs_s = static_cast<generativeqc_tensor::I>(lhs_stride);
  const auto rhs_s = static_cast<generativeqc_tensor::I>(rhs_stride);
  const auto out_s = static_cast<generativeqc_tensor::I>(out_stride);

  ensure_three_within_budget(
      ctx, WorkspaceGroup::Gemm, ctx->d_lhs, checked_mul_cu(chunk, lhs_stride, "d_lhs"), ctx->d_rhs,
      checked_mul_cu(chunk, rhs_stride, "d_rhs"), ctx->d_out,
      checked_mul_cu(chunk, out_stride, "d_out"), device_memory_budget_bytes, "strided GEMM chunk");
  record_peak(telemetry, std::max(ctx->allocated_bytes(), chunk * bytes_per));

  std::size_t total_flops = 0;
  for (std::size_t offset = 0; offset < batch.n_items; offset += chunk) {
    const std::size_t cur = std::min(chunk, batch.n_items - offset);
    const int cur_i = checked_int_dim(cur, "strided chunk");
    const std::size_t h2d_bytes = cur * (lhs_stride + rhs_stride) * sizeof(double);
    const std::size_t d2h_bytes = cur * out_stride * sizeof(double);

    const auto t_h2d0 = Clock::now();
    check_cuda_call(
        cudaMemcpyAsync(ctx->d_lhs.data(), batch.lhs.data() + offset * lhs_stride,
                        cur * lhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(strided lhs H2D)");
    check_cuda_call(
        cudaMemcpyAsync(ctx->d_rhs.data(), batch.rhs.data() + offset * rhs_stride,
                        cur * rhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(strided rhs H2D)");
    const auto t_k0 = Clock::now();

    generativeqc_tensor::gemm(handle, batch.trans_a, batch.trans_b, m_i, n_i, k_i,
                              ctx->d_lhs.data(), ctx->d_rhs.data(), ctx->d_out.data(), lhs_s, rhs_s,
                              out_s, cur_i, batch.alpha, 0.0);
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(batch.out.data() + offset * out_stride, ctx->d_out.data(),
                                    d2h_bytes, cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(strided out D2H)");
    const auto t_sync0 = Clock::now();
    check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(strided chunk)");
    const auto t_sync1 = Clock::now();

    const std::size_t flops = 2 * cur * batch.m * batch.n * batch.k;
    total_flops += flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      ++telemetry->kernels;
      telemetry->flops += flops;
      telemetry->h2d_bytes += h2d_bytes;
      telemetry->d2h_bytes += d2h_bytes;
      ++telemetry->sync_count;
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
      telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
    }
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_coulomb_ring_batch_cuda(
    const std::vector<SparseCudaCoulombRingItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  namespace cc_cuda = generativeqc::cc::smooth_sparse_cc_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0;
    std::size_t chunk_out = 0;
    std::size_t max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t ar =
          cc_cuda::sparse_cc_pair_coulomb_ring_arena_elements(it.n_aux, 1, it.r, 1);
      const std::size_t in_e = 3 * it.n_aux * it.r;
      const std::size_t out_e = it.r * it.r;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "coulomb_ring item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0);
    std::vector<double> host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      const std::size_t nr = it.n_aux * it.r;
      std::copy_n(it.bvo_q, nr, host_in.data() + ci);
      std::copy_n(it.xa_q, nr, host_in.data() + ci + nr);
      std::copy_n(it.xb_q, nr, host_in.data() + ci + 2 * nr);
      ci += 3 * nr;
      co += it.r * it.r;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(coulomb_ring H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      const auto out = cc_cuda::run_sparse_cc_pair_coulomb_ring_cuda(
          it.n_aux, 1, it.r, 1,
          cc_cuda::sparse_cc_pair_coulomb_ring_Inputs{
              .bvo_q = d_base, .xa_q = d_base + nr, .xb_q = d_base + 2 * nr},
          ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
      check_cuda_call(
          cudaMemcpyAsync(ctx->d_aot_out.data() + out_off[k - pos], out.h_coul,
                          it.r * it.r * sizeof(double), cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpyAsync(coulomb_ring D2D)");
      chunk_flops += cc_cuda::sparse_cc_pair_coulomb_ring_contraction_work(it.n_aux, 1, it.r, 1);
      ++kernels_launched;
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(coulomb_ring D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "coulomb_ring_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const double* src = host_out.data() + out_off[k - pos];
      for (std::size_t u = 0; u < it.r * it.r; ++u) it.h_coul_out[u] += src[u];
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_pp_ladder_vjp_batch_cuda(
    const std::vector<SparseCudaPpLadderVjpItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  namespace cc_cuda = generativeqc::cc::smooth_sparse_cc_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.m_aux == 0 || it.r == 0) continue;
      const std::size_t rr = it.r * it.r;
      const std::size_t mrr = it.m_aux * rr;
      const std::size_t ar =
          cc_cuda::sparse_cc_pair_pp_ladder_vjp_arena_elements(it.m_aux, 1, it.r, 1);
      const std::size_t in_e = mrr + 2 * rr;
      const std::size_t out_e = mrr + rr;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "pp_ladder_vjp item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m_aux == 0 || it.r == 0) continue;
      const std::size_t rr = it.r * it.r;
      const std::size_t mrr = it.m_aux * rr;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      std::copy_n(it.bar_r_pp, rr, host_in.data() + ci);
      std::copy_n(it.bt_vv, mrr, host_in.data() + ci + rr);
      std::copy_n(it.t2, rr, host_in.data() + ci + rr + mrr);
      ci += mrr + 2 * rr;
      co += mrr + rr;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(pp_ladder_vjp H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m_aux == 0 || it.r == 0) continue;
      const std::size_t rr = it.r * it.r;
      const std::size_t mrr = it.m_aux * rr;
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      const auto out = cc_cuda::run_sparse_cc_pair_pp_ladder_vjp_cuda(
          it.m_aux, 1, it.r, 1,
          cc_cuda::sparse_cc_pair_pp_ladder_vjp_Inputs{
              .bar_r_pp = d_base, .bt_vv = d_base + rr, .t2 = d_base + rr + mrr},
          ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      check_cuda_call(cudaMemcpyAsync(d_dst, out.bar_bt_vv, mrr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(pp_ladder_vjp bar_bt_vv D2D)");
      check_cuda_call(cudaMemcpyAsync(d_dst + mrr, out.bar_t2, rr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(pp_ladder_vjp bar_t2 D2D)");
      chunk_flops += cc_cuda::sparse_cc_pair_pp_ladder_vjp_contraction_work(it.m_aux, 1, it.r, 1);
      ++kernels_launched;
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(pp_ladder_vjp D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "pp_ladder_vjp_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m_aux == 0 || it.r == 0) continue;
      const std::size_t rr = it.r * it.r;
      const std::size_t mrr = it.m_aux * rr;
      const double* src = host_out.data() + out_off[k - pos];
      std::copy_n(src, mrr, it.bar_bt_vv_out);
      std::copy_n(src + mrr, rr, it.bar_t2_out);
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_coulomb_ring_vjp_batch_cuda(
    const std::vector<SparseCudaCoulombRingVjpItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  namespace cc_cuda = generativeqc::cc::smooth_sparse_cc_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      const std::size_t ar =
          cc_cuda::sparse_cc_pair_coulomb_ring_vjp_arena_elements(it.n_aux, 1, it.r, 1);
      const std::size_t in_e = rr + 3 * nr;
      const std::size_t out_e = 3 * nr;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "coulomb_ring_vjp item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      std::copy_n(it.bar_h_coul, rr, host_in.data() + ci);
      std::copy_n(it.bvo_q, nr, host_in.data() + ci + rr);
      std::copy_n(it.xa_q, nr, host_in.data() + ci + rr + nr);
      std::copy_n(it.xb_q, nr, host_in.data() + ci + rr + 2 * nr);
      ci += rr + 3 * nr;
      co += 3 * nr;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(coulomb_ring_vjp H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      const auto out = cc_cuda::run_sparse_cc_pair_coulomb_ring_vjp_cuda(
          it.n_aux, 1, it.r, 1,
          cc_cuda::sparse_cc_pair_coulomb_ring_vjp_Inputs{.bar_h_coul = d_base,
                                                          .bvo_q = d_base + rr,
                                                          .xa_q = d_base + rr + nr,
                                                          .xb_q = d_base + rr + 2 * nr},
          ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      check_cuda_call(cudaMemcpyAsync(d_dst, out.bar_bvo_q, nr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(coulomb_ring_vjp bar_bvo D2D)");
      check_cuda_call(cudaMemcpyAsync(d_dst + nr, out.bar_xa_q, nr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(coulomb_ring_vjp bar_xa D2D)");
      check_cuda_call(cudaMemcpyAsync(d_dst + 2 * nr, out.bar_xb_q, nr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(coulomb_ring_vjp bar_xb D2D)");
      chunk_flops +=
          cc_cuda::sparse_cc_pair_coulomb_ring_vjp_contraction_work(it.n_aux, 1, it.r, 1);
      ++kernels_launched;
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(coulomb_ring_vjp D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "coulomb_ring_vjp_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const double* src = host_out.data() + out_off[k - pos];
      for (std::size_t u = 0; u < nr; ++u) {
        it.bar_bvo_q_out[u] += src[u];
        it.bar_xa_q_out[u] += src[nr + u];
        it.bar_xb_q_out[u] += src[2 * nr + u];
      }
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_x_block_vjp_batch_cuda(
    const std::vector<SparseCudaXBlockVjpItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  namespace cc_cuda = generativeqc::cc::smooth_sparse_cc_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      const std::size_t ar =
          cc_cuda::sparse_cc_pair_x_block_vjp_arena_elements(it.n_aux, 1, it.r, 1);
      const std::size_t in_e = 3 * nr + rr;
      const std::size_t out_e = nr + rr;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "x_block_vjp item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      std::copy_n(it.b_ov_q, nr, host_in.data() + ci);
      std::copy_n(it.bar_x_dir, nr, host_in.data() + ci + nr);
      std::copy_n(it.bar_x_rev, nr, host_in.data() + ci + 2 * nr);
      std::copy_n(it.t_c, rr, host_in.data() + ci + 3 * nr);
      ci += 3 * nr + rr;
      co += nr + rr;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(x_block_vjp H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      const auto out = cc_cuda::run_sparse_cc_pair_x_block_vjp_cuda(
          it.n_aux, 1, it.r, 1,
          cc_cuda::sparse_cc_pair_x_block_vjp_Inputs{.b_ov_q = d_base,
                                                     .bar_x_dir = d_base + nr,
                                                     .bar_x_rev = d_base + 2 * nr,
                                                     .t_c = d_base + 3 * nr},
          ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      check_cuda_call(cudaMemcpyAsync(d_dst, out.bar_b_ov_q, nr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(x_block_vjp bar_b_ov D2D)");
      check_cuda_call(cudaMemcpyAsync(d_dst + nr, out.bar_t_c, rr * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "cudaMemcpyAsync(x_block_vjp bar_t_c D2D)");
      chunk_flops += cc_cuda::sparse_cc_pair_x_block_vjp_contraction_work(it.n_aux, 1, it.r, 1);
      ++kernels_launched;
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(x_block_vjp D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "x_block_vjp_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.n_aux == 0 || it.r == 0) continue;
      const std::size_t nr = it.n_aux * it.r;
      const std::size_t rr = it.r * it.r;
      const double* src = host_out.data() + out_off[k - pos];
      std::copy_n(src, nr, it.bar_b_ov_q_out);
      std::copy_n(src + nr, rr, it.bar_t_c_out);
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_triples_spin_energy_batch_cuda(
    const std::vector<SparseCudaTriplesSpinEnergyVjpItem>& items,
    std::size_t device_memory_budget_bytes, SparseCudaContext* existing_context,
    SparseCudaTelemetry* telemetry) {
  namespace tr_cuda = generativeqc::cc::smooth_local_triples_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.rt == 0) continue;
      const std::size_t rt3 = it.rt * it.rt * it.rt;
      const bool do_vjp = (it.bar_t3_out != nullptr && it.bar_v3_out != nullptr);
      const std::size_t ar = std::max(
          tr_cuda::smooth_triples_spin_energy_arena_elements(it.rt),
          do_vjp ? tr_cuda::smooth_triples_spin_energy_vjp_arena_elements(it.rt) : std::size_t{0});
      const std::size_t in_e = 2 * rt3 + (do_vjp ? 1 : 0);
      const std::size_t out_e = 1 + (do_vjp ? 2 * rt3 : 0);
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "triples_spin_energy item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt3 = it.rt * it.rt * it.rt;
      const bool do_vjp = (it.bar_t3_out != nullptr && it.bar_v3_out != nullptr);
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      std::copy_n(it.t3, rt3, host_in.data() + ci);
      std::copy_n(it.v3, rt3, host_in.data() + ci + rt3);
      if (do_vjp) host_in[ci + 2 * rt3] = it.bar_energy;
      ci += 2 * rt3 + (do_vjp ? 1 : 0);
      co += 1 + (do_vjp ? 2 * rt3 : 0);
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(triples_spin_energy H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt3 = it.rt * it.rt * it.rt;
      const bool do_vjp = (it.bar_t3_out != nullptr && it.bar_v3_out != nullptr);
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];

      const auto eo = tr_cuda::run_smooth_triples_spin_energy_cuda(
          it.rt, tr_cuda::smooth_triples_spin_energy_Inputs{.t = d_base, .v = d_base + rt3},
          ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
      check_cuda_call(
          cudaMemcpyAsync(d_dst, eo.energy, sizeof(double), cudaMemcpyDeviceToDevice, stream),
          "cudaMemcpyAsync(triples_spin_energy D2D)");
      chunk_flops += tr_cuda::smooth_triples_spin_energy_contraction_work(it.rt);
      ++kernels_launched;

      if (do_vjp) {
        const auto evo = tr_cuda::run_smooth_triples_spin_energy_vjp_cuda(
            it.rt,
            tr_cuda::smooth_triples_spin_energy_vjp_Inputs{
                .bar_energy = d_base + 2 * rt3, .t = d_base, .v = d_base + rt3},
            ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
        check_cuda_call(cudaMemcpyAsync(d_dst + 1, evo.bar_t, rt3 * sizeof(double),
                                        cudaMemcpyDeviceToDevice, stream),
                        "cudaMemcpyAsync(triples_spin_energy_vjp bar_t D2D)");
        check_cuda_call(cudaMemcpyAsync(d_dst + 1 + rt3, evo.bar_v, rt3 * sizeof(double),
                                        cudaMemcpyDeviceToDevice, stream),
                        "cudaMemcpyAsync(triples_spin_energy_vjp bar_v D2D)");
        chunk_flops += tr_cuda::smooth_triples_spin_energy_vjp_contraction_work(it.rt);
        ++kernels_launched;
      }
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(triples_spin_energy D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "triples_spin_energy_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt3 = it.rt * it.rt * it.rt;
      const bool do_vjp = (it.bar_t3_out != nullptr && it.bar_v3_out != nullptr);
      const double* src = host_out.data() + out_off[k - pos];
      if (it.energy_out != nullptr) *it.energy_out = src[0];
      if (do_vjp) {
        std::copy_n(src + 1, rt3, it.bar_t3_out);
        std::copy_n(src + 1 + rt3, rt3, it.bar_v3_out);
      }
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_triples_apply_q_batch_cuda(
    const std::vector<SparseCudaTriplesApplyQItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  namespace tr_cuda = generativeqc::cc::smooth_local_triples_cuda_aot;
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.rt == 0) continue;
      const std::size_t rt2 = it.rt * it.rt;
      const std::size_t rt3 = rt2 * it.rt;
      const bool is_vjp = (it.bar_y != nullptr);
      const std::size_t ar = is_vjp ? tr_cuda::smooth_triples_apply_q_vjp_arena_elements(it.rt)
                                    : tr_cuda::smooth_triples_apply_q_arena_elements(it.rt);
      const std::size_t in_e = rt2 + (is_vjp ? 2 * rt3 : rt3);
      const std::size_t out_e = is_vjp ? (rt2 + rt3) : rt3;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_in == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Aot,
                                       cand_bytes, "triples_apply_q item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->aot_bytes()));
        if (cand_bytes > avail) break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      pos = std::max(pos + 1, end);
      continue;
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt2 = it.rt * it.rt;
      const std::size_t rt3 = rt2 * it.rt;
      const bool is_vjp = (it.bar_y != nullptr);
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      std::copy_n(it.q, rt2, host_in.data() + ci);
      std::copy_n(it.x, rt3, host_in.data() + ci + rt2);
      if (is_vjp) std::copy_n(it.bar_y, rt3, host_in.data() + ci + rt2 + rt3);
      ci += rt2 + (is_vjp ? 2 * rt3 : rt3);
      co += is_vjp ? (rt2 + rt3) : rt3;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Aot, ctx->d_aot_in, chunk_in, ctx->d_aot_out,
                               chunk_out, ctx->d_aot_arena, max_arena, device_memory_budget_bytes,
                               "coulomb_ring chunk");
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    check_cuda_call(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync(nonfinite)");
    check_cuda_call(cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(triples_apply_q H2D)");
    const auto t_k0 = Clock::now();

    std::size_t chunk_flops = 0;
    std::size_t kernels_launched = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt2 = it.rt * it.rt;
      const std::size_t rt3 = rt2 * it.rt;
      const bool is_vjp = (it.bar_y != nullptr);
      const double* d_base = ctx->d_aot_in.data() + in_off[k - pos];
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      if (!is_vjp) {
        const auto qo = tr_cuda::run_smooth_triples_apply_q_cuda(
            it.rt, tr_cuda::smooth_triples_apply_q_Inputs{.q = d_base, .x = d_base + rt2},
            ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
        check_cuda_call(
            cudaMemcpyAsync(d_dst, qo.y, rt3 * sizeof(double), cudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync(triples_apply_q y D2D)");
        chunk_flops += tr_cuda::smooth_triples_apply_q_contraction_work(it.rt);
      } else {
        const auto qvo = tr_cuda::run_smooth_triples_apply_q_vjp_cuda(
            it.rt,
            tr_cuda::smooth_triples_apply_q_vjp_Inputs{
                .bar_y = d_base + rt2 + rt3, .q = d_base, .x = d_base + rt2},
            ctx->d_aot_arena.data(), max_arena, handle, stream, ctx->d_nonfinite.data());
        check_cuda_call(cudaMemcpyAsync(d_dst, qvo.bar_q, rt2 * sizeof(double),
                                        cudaMemcpyDeviceToDevice, stream),
                        "cudaMemcpyAsync(triples_apply_q_vjp bar_q D2D)");
        check_cuda_call(cudaMemcpyAsync(d_dst + rt2, qvo.bar_x, rt3 * sizeof(double),
                                        cudaMemcpyDeviceToDevice, stream),
                        "cudaMemcpyAsync(triples_apply_q_vjp bar_x D2D)");
        chunk_flops += tr_cuda::smooth_triples_apply_q_vjp_contraction_work(it.rt);
      }
      ++kernels_launched;
    }
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(),
                                    chunk_out * sizeof(double), cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(triples_apply_q D2H)");
    const auto t_sync0 = Clock::now();
    verify_nonfinite_flag(ctx, telemetry, "triples_apply_q_batch");
    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += kernels_launched;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += chunk_in * sizeof(double);
      telemetry->d2h_bytes += chunk_out * sizeof(double);
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
    }

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.rt == 0) continue;
      const std::size_t rt2 = it.rt * it.rt;
      const std::size_t rt3 = rt2 * it.rt;
      const bool is_vjp = (it.bar_y != nullptr);
      const double* src = host_out.data() + out_off[k - pos];
      if (!is_vjp) {
        std::copy_n(src, rt3, it.y_out);
      } else {
        for (std::size_t u = 0; u < rt2; ++u) it.bar_q_out[u] += src[u];
        std::copy_n(src + rt2, rt3, it.bar_x_out);
      }
    }
    pos = end;
  }
  return total_flops;
}

std::size_t run_sparse_dlpno_triples_gemm_batch_cuda(SparseCudaTriplesContractionBatch& batch,
                                                     std::size_t device_memory_budget_bytes,
                                                     SparseCudaContext* existing_context,
                                                     SparseCudaTelemetry* telemetry) {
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

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context();
    ctx = owned_ctx.get();
  }
  const std::size_t elems_per_triple =
      checked_add_cu(checked_add_cu(lhs_stride, rhs_stride, "triples lhs+rhs"), out_stride,
                     "triples elems_per_triple");
  const std::size_t bytes_per_triple =
      checked_mul_cu(elems_per_triple, sizeof(double), "triples bytes_per_triple");
  std::size_t chunk_triples = batch.n_triples;
  if (device_memory_budget_bytes > 0) {
    const std::size_t avail =
        prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Gemm,
                             bytes_per_triple, "a single triple contraction");
    chunk_triples = std::min(chunk_triples, avail / bytes_per_triple);
  }
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  const int m_i = checked_int_dim(m_dim, "triples m_dim");
  const int k_i = checked_int_dim(k_dim, "triples k_dim");
  const int n_i = checked_int_dim(n_dim, "triples n_dim");
  const auto lhs_s = static_cast<generativeqc_tensor::I>(lhs_stride);
  const auto rhs_s = static_cast<generativeqc_tensor::I>(rhs_stride);
  const auto out_s = static_cast<generativeqc_tensor::I>(out_stride);

  ensure_three_within_budget(ctx, WorkspaceGroup::Gemm, ctx->d_lhs,
                             checked_mul_cu(chunk_triples, lhs_stride, "d_lhs"), ctx->d_rhs,
                             checked_mul_cu(chunk_triples, rhs_stride, "d_rhs"), ctx->d_out,
                             checked_mul_cu(chunk_triples, out_stride, "d_out"),
                             device_memory_budget_bytes, "triples GEMM chunk");
  record_peak(telemetry, std::max(ctx->allocated_bytes(), chunk_triples * bytes_per_triple));

  std::size_t total_flops = 0;
  for (std::size_t offset = 0; offset < batch.n_triples; offset += chunk_triples) {
    const std::size_t cur = std::min(chunk_triples, batch.n_triples - offset);
    const int cur_i = checked_int_dim(cur, "triples chunk");
    const std::size_t h2d_bytes = cur * (lhs_stride + rhs_stride) * sizeof(double);
    const std::size_t d2h_bytes = cur * out_stride * sizeof(double);

    const auto t_h2d0 = Clock::now();
    check_cuda_call(
        cudaMemcpyAsync(ctx->d_lhs.data(), batch.lhs.data() + offset * lhs_stride,
                        cur * lhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(triples lhs H2D)");
    check_cuda_call(
        cudaMemcpyAsync(ctx->d_rhs.data(), batch.rhs.data() + offset * rhs_stride,
                        cur * rhs_stride * sizeof(double), cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(triples rhs H2D)");
    const auto t_k0 = Clock::now();

    generativeqc_tensor::gemm(handle, 'N', 'N', m_i, n_i, k_i, ctx->d_lhs.data(), ctx->d_rhs.data(),
                              ctx->d_out.data(), lhs_s, rhs_s, out_s, cur_i, 1.0, 0.0);
    const auto t_d2h0 = Clock::now();

    check_cuda_call(cudaMemcpyAsync(batch.out.data() + offset * out_stride, ctx->d_out.data(),
                                    d2h_bytes, cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(triples out D2H)");
    const auto t_sync0 = Clock::now();
    check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(triples chunk)");
    const auto t_sync1 = Clock::now();

    const std::size_t flops = 2 * cur * m_dim * k_dim * n_dim;
    total_flops += flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      ++telemetry->kernels;
      telemetry->flops += flops;
      telemetry->h2d_bytes += h2d_bytes;
      telemetry->d2h_bytes += d2h_bytes;
      ++telemetry->sync_count;
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
      telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
    }
  }
  return total_flops;
}

}  // namespace generativeqc::local_cc
