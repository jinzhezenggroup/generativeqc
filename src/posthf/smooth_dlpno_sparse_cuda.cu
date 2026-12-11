#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "f12/generated_smooth_local_triples_cuda.cuh"
#include "f12/generated_smooth_sparse_cc_cuda.cuh"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "runtime/cuda_device_scope.hpp"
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
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), count_(other.count_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.count_ = 0;
    other.capacity_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = other.ptr_;
      count_ = other.count_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.count_ = 0;
      other.capacity_ = 0;
    }
    return *this;
  }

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

/** Reusable page-locked host staging buffer for high-bandwidth async H2D/D2H transfers across
 *  CCSD and Lambda iterations, falling back transparently to pageable storage if pinned
 *  allocation is unavailable. */
template <typename T>
class PinnedHostBuffer {
 public:
  PinnedHostBuffer() = default;
  ~PinnedHostBuffer() { release(); }
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  void ensure(std::size_t count) {
    if (count <= capacity_) {
      count_ = count;
      return;
    }
    release();
    if (count > 0) {
      const std::size_t bytes = count * sizeof(T);
      const cudaError_t herr =
          cudaHostAlloc(reinterpret_cast<void**>(&ptr_), bytes, cudaHostAllocDefault);
      if (herr == cudaSuccess) {
        pinned_ = true;
        capacity_ = count;
        count_ = count;
        return;
      }
      if (herr != cudaErrorMemoryAllocation) {
        throw std::runtime_error(std::string("SparseDlpno CUDA error in cudaHostAlloc: ") +
                                 cudaGetErrorString(herr));
      }
      // Clear the handled out-of-pinned-memory status before falling back to pageable staging.
      (void)cudaGetLastError();
      fallback_.resize(count);
      ptr_ = fallback_.data();
      pinned_ = false;
      capacity_ = count;
      count_ = count;
    }
  }

  void release() noexcept {
    if (pinned_ && ptr_ != nullptr) {
      (void)cudaFreeHost(ptr_);
    }
    fallback_.clear();
    fallback_.shrink_to_fit();
    ptr_ = nullptr;
    pinned_ = false;
    capacity_ = 0;
    count_ = 0;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }

 private:
  T* ptr_{nullptr};
  std::vector<T> fallback_;
  bool pinned_{false};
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

  /** Persistent device-resident PP-ladder factors (`d_b` and `d_b_perm`) retained across
   *  CCSD/Lambda iterations to avoid redundant H2D transfers and transposes (#3621 §5). */
  struct ResidentLadderBucket {
    std::size_t n_pairs{0};
    std::size_t r_pad{0};
    std::size_t m_pad{0};
    DeviceBuffer<double> d_b;       // [n_pairs, m_pad, r_pad, r_pad]
    DeviceBuffer<double> d_b_perm;  // [n_pairs, r_pad, m_pad, r_pad]
    std::size_t bytes() const noexcept { return d_b.capacity_bytes() + d_b_perm.capacity_bytes(); }
  };
  std::vector<ResidentLadderBucket> resident_ladder;
  std::uint64_t resident_ladder_generation{0};

  /** Persistent device-resident static exchange-ring E_kl[k][ls] table reused across all CC and
   *  Lambda iterations (#3621 §5). Stored as one contiguous flat buffer with per-key offsets. */
  DeviceBuffer<double> d_exch_e;
  std::vector<std::size_t> resident_exch_offsets;
  std::uint64_t resident_exch_generation{0};
  // Cached total element count for static exchange-ring tables (avoids rescanning resident_keys
  // on every per-orbital streamed call when the full table exceeds budget).
  std::uint64_t cached_exch_size_generation{0};
  std::size_t cached_exch_table_keys{0};
  std::size_t cached_exch_table_elems{0};
  bool cached_exch_table_valid{false};

  int device_id{0};
  /** Reusable pinned host staging buffers avoiding pageable H2D/D2H copy bottlenecks. */
  PinnedHostBuffer<double> h_stage_in0;
  PinnedHostBuffer<double> h_stage_in1;
  PinnedHostBuffer<double> h_stage_out0;
  PinnedHostBuffer<double> h_stage_out1;

  explicit SparseCudaContext(std::size_t budget_bytes = 0) {
    if (budget_bytes > 0 && sizeof(int) > budget_bytes) {
      throw std::runtime_error(
          "SparseDlpno CUDA device_memory_budget_bytes too small for nonfinite audit flag: "
          "budget=" +
          std::to_string(budget_bytes) + " bytes");
    }
    const cudaError_t derr = cudaGetDevice(&device_id);
    if (derr != cudaSuccess) {
      throw std::runtime_error(std::string("SparseDlpno failed to query CUDA device: ") +
                               cudaGetErrorString(derr));
    }
    const cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("SparseDlpno failed to create CUDA stream: ") +
                               cudaGetErrorString(err));
    }
    try {
      const std::size_t opt_ws = tensor::CudaContractionContext::kOptionalWorkspaceBytes;
      // Use zero optional workspace on bounded contexts so any input whose streaming scratch plus
      // nonfinite audit flag fits `budget_bytes` is never rejected by optional cuBLAS overhead.
      const std::size_t req_ws = (budget_bytes == 0) ? opt_ws : 0;
      if (!contraction.prepare(stream, req_ws)) {
        throw std::runtime_error(
            "SparseDlpno failed to prepare CudaContractionContext within provider allowance");
      }
      if (budget_bytes > 0 && contraction.workspace_bytes() + sizeof(int) > budget_bytes) {
        throw std::runtime_error(
            "SparseDlpno CUDA device_memory_budget_bytes exceeded by cuBLAS workspace: workspace=" +
            std::to_string(contraction.workspace_bytes()) +
            " bytes, budget=" + std::to_string(budget_bytes) + " bytes");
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
    int prev = 0;
    const bool ok = (cudaGetDevice(&prev) == cudaSuccess);
    if (ok && prev != device_id) (void)cudaSetDevice(device_id);
    release_resident_ladder();
    release_resident_exch();
    h_stage_in0.release();
    h_stage_in1.release();
    h_stage_out0.release();
    h_stage_out1.release();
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
    if (ok && prev != device_id) (void)cudaSetDevice(prev);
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

  std::size_t resident_ladder_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& rb : resident_ladder) total += rb.bytes();
    return total;
  }

  std::size_t resident_exch_bytes() const noexcept { return d_exch_e.capacity_bytes(); }

  void release_resident_ladder() noexcept {
    resident_ladder.clear();
    resident_ladder_generation = 0;
  }

  void release_resident_exch() noexcept {
    d_exch_e.release();
    resident_exch_offsets.clear();
    resident_exch_generation = 0;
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

  std::size_t fixed_overhead_bytes() const noexcept {
    return contraction.workspace_bytes() + d_nonfinite.capacity_bytes();
  }

  std::size_t allocated_bytes() const noexcept {
    return ladder_bytes() + gemm_bytes() + aot_bytes() + resident_ladder_bytes() +
           resident_exch_bytes() + fixed_overhead_bytes();
  }

  SparseCudaContext(const SparseCudaContext&) = delete;
  SparseCudaContext& operator=(const SparseCudaContext&) = delete;
};

void SparseCudaContextDeleter::operator()(SparseCudaContext* ptr) const noexcept { delete ptr; }

SparseCudaContextPtr create_sparse_cuda_context(std::size_t device_memory_budget_bytes) {
  return SparseCudaContextPtr(new SparseCudaContext(device_memory_budget_bytes));
}

std::size_t allocated_bytes_sparse_cuda(const SparseCudaContext* ctx) noexcept {
  return ctx != nullptr ? ctx->allocated_bytes() : 0;
}

bool has_visible_cuda_device_sparse() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

bool has_resident_ladder_cuda(const SparseCudaContext* ctx, std::uint64_t generation) noexcept {
  return ctx != nullptr && generation != 0 && ctx->resident_ladder_generation == generation &&
         !ctx->resident_ladder.empty();
}

bool has_resident_ladder_vjp_cuda(const SparseCudaContext* ctx, std::uint64_t generation,
                                  bool need_bar_bt_vv,
                                  std::size_t device_memory_budget_bytes) noexcept {
  if (!has_resident_ladder_cuda(ctx, generation)) return false;
  if (device_memory_budget_bytes == 0) return true;
  const std::size_t fixed = ctx->resident_ladder_bytes() + ctx->fixed_overhead_bytes();
  if (fixed > device_memory_budget_bytes) return false;
  const std::size_t avail = device_memory_budget_bytes - fixed;
  const std::size_t mrr_bufs = need_bar_bt_vv ? 3 : 1;
  const std::size_t rr_bufs = need_bar_bt_vv ? 3 : 2;
  for (const auto& rb : ctx->resident_ladder) {
    if (rb.n_pairs == 0 || rb.r_pad == 0 || rb.m_pad == 0) continue;
    const std::size_t rr = rb.r_pad * rb.r_pad;
    const std::size_t mrr = rb.m_pad * rr;
    if (mrr > std::numeric_limits<std::size_t>::max() / (mrr_bufs * sizeof(double))) return false;
    const std::size_t bytes_per_pair = (mrr_bufs * mrr + rr_bufs * rr) * sizeof(double);
    if (bytes_per_pair > avail) return false;
  }
  return true;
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

void check_finite_host_span(const double* data, std::size_t count, const char* what) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) {
      throw std::runtime_error(std::string("SparseDlpno CUDA non-finite output detected in ") +
                               what);
    }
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
 *  other retained workspace groups; if `min_needed_bytes` would exceed `budget_bytes`, synchronizes
 *  the stream and releases inactive workspace groups (and optionally resident caches when allowed)
 *  before checking admission. */
std::size_t prepare_group_budget(SparseCudaContext* ctx, std::size_t budget_bytes,
                                 WorkspaceGroup active_group, std::size_t min_needed_bytes,
                                 const char* label, bool allow_evict_resident_ladder = true,
                                 bool allow_evict_resident_exch = true) {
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
    if (allow_evict_resident_exch &&
        (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live)) {
      ctx->release_resident_exch();
      other_live = ctx->allocated_bytes() - group_bytes(active_group);
    }
    if (allow_evict_resident_ladder &&
        (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live)) {
      ctx->release_resident_ladder();
      other_live = ctx->allocated_bytes() - group_bytes(active_group);
    }
    if (ctx->contraction.workspace_bytes() > 0 &&
        (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live)) {
      // Discard optional cuBLAS workspace on a reused context before rejecting the minimum batch.
      (void)ctx->contraction.release_workspace();
      other_live = ctx->allocated_bytes() - group_bytes(active_group);
    }
  }
  if (other_live > budget_bytes || min_needed_bytes > budget_bytes - other_live) {
    check_device_budget_item(checked_add_cu(other_live, min_needed_bytes, "device budget total"),
                             budget_bytes, label);
  }
  return budget_bytes - other_live;
}

/** Ensure three DeviceBuffers fit within `budget_bytes` including all retained context buffers,
 *  releasing oversized inactive or same-group buffers before growing if needed. Zero-sized
 *  requests (`n == 0`) do not allocate. */
void ensure_three_within_budget(SparseCudaContext* ctx, WorkspaceGroup group,
                                DeviceBuffer<double>& b0, std::size_t n0, DeviceBuffer<double>& b1,
                                std::size_t n1, DeviceBuffer<double>& b2, std::size_t n2,
                                std::size_t budget_bytes, const char* label,
                                bool allow_evict_resident_ladder = true,
                                bool allow_evict_resident_exch = true) {
  const std::size_t req_bytes =
      checked_mul_cu(checked_add_cu(checked_add_cu(n0, n1, "buf n0+n1"), n2, "buf n0+n1+n2"),
                     sizeof(double), "three-buffer req_bytes");
  if (budget_bytes > 0) {
    const std::size_t avail =
        prepare_group_budget(ctx, budget_bytes, group, req_bytes, label,
                             allow_evict_resident_ladder, allow_evict_resident_exch);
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
  if (n0 > 0) b0.ensure(n0);
  if (n1 > 0) b1.ensure(n1);
  if (n2 > 0) b2.ensure(n2);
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

/** Single-tensor transpose [B, m, r, r] -> [B, r, m, r] (used when caching resident B_perm once
 *  or transposing only X during forward resident PP-ladder). */
__global__ void transpose_bmrr_to_brmr_single_kernel(const double* __restrict__ in,
                                                     double* __restrict__ out, std::size_t n_pairs,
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
  out[dst_idx] = in[tid];
}

/** Inverse single-tensor transpose [B, r, m, r] -> [B, m, r, r] (used for final bar_B VJP). */
__global__ void transpose_brmr_to_bmrr_single_kernel(const double* __restrict__ in,
                                                     double* __restrict__ out, std::size_t n_pairs,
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

  const std::size_t src_idx = p * mrr + (a * m + q) * r + d;
  out[tid] = in[src_idx];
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();
  std::size_t total_flops = 0;

  // Attempt persistent device-resident caching of (d_b, d_b_perm) across all buckets when a
  // uniform nonzero generation token is supplied and fits inside device_memory_budget_bytes.
  const std::uint64_t gen = buckets.front().b_vv_generation;
  bool uniform_gen = (gen != 0 && existing_context != nullptr);
  for (const auto& b : buckets) {
    if (b.b_vv_generation != gen) {
      uniform_gen = false;
      break;
    }
  }

  bool use_resident = false;
  if (uniform_gen && ctx->resident_ladder_generation == gen &&
      ctx->resident_ladder.size() == buckets.size()) {
    use_resident = true;
    for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
      const auto& b = buckets[bi];
      const auto& rb = ctx->resident_ladder[bi];
      if (rb.n_pairs != b.n_pairs || rb.r_pad != b.r_pad || rb.m_pad != b.m_pad) {
        use_resident = false;
        break;
      }
    }
  } else if (uniform_gen) {
    std::size_t total_res_bytes = 0;
    std::size_t max_work_mrr = 0;
    std::size_t max_pair_vjp_elems = 0;
    std::size_t total_rr = 0;
    bool all_have_b = true;
    for (const auto& b : buckets) {
      if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
      const std::size_t rr = checked_mul_cu(b.r_pad, b.r_pad, "res ladder rr");
      const std::size_t mrr = checked_mul_cu(b.m_pad, rr, "res ladder mrr");
      const std::size_t b_elems = checked_mul_cu(b.n_pairs, mrr, "res ladder b");
      if (b.b_vv.size() != b_elems) {
        all_have_b = false;
        break;
      }
      total_res_bytes =
          checked_add_cu(total_res_bytes, checked_mul_cu(2 * b_elems, sizeof(double), "res bytes"),
                         "total_res_bytes");
      max_work_mrr = std::max(max_work_mrr, b_elems);
      max_pair_vjp_elems = std::max(
          max_pair_vjp_elems, checked_add_cu(checked_mul_cu(3, mrr, "res vjp 3*mrr"),
                                             checked_mul_cu(3, rr, "res vjp 3*rr"), "res vjp 1p"));
      total_rr = checked_add_cu(total_rr, checked_mul_cu(b.n_pairs, rr, "res rr"), "total_rr");
    }
    const std::size_t fwd_work_elems =
        checked_add_cu(2 * max_work_mrr, 2 * total_rr, "res work elems");
    const std::size_t work_bytes = checked_mul_cu(std::max(fwd_work_elems, max_pair_vjp_elems),
                                                  sizeof(double), "res work bytes");
    const std::size_t need_all =
        checked_add_cu(total_res_bytes, work_bytes, "resident + work bytes");
    const std::size_t fixed_with_exch = ctx->resident_exch_bytes() + ctx->fixed_overhead_bytes();
    const bool fits_with_exch = (device_memory_budget_bytes == 0) ||
                                (fixed_with_exch <= device_memory_budget_bytes &&
                                 need_all <= device_memory_budget_bytes - fixed_with_exch);
    const bool fits_alone = (device_memory_budget_bytes == 0) ||
                            (ctx->fixed_overhead_bytes() <= device_memory_budget_bytes &&
                             need_all <= device_memory_budget_bytes - ctx->fixed_overhead_bytes());
    if (all_have_b && fits_alone) {
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(resident init)");
      ctx->release_resident_ladder();
      if (device_memory_budget_bytes > 0) {
        ctx->release_ladder_buffers();
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
        if (!fits_with_exch) {
          ctx->release_resident_exch();
        }
      }
      ctx->resident_ladder.resize(buckets.size());
      std::size_t upload_bytes = 0;
      std::size_t k_cnt = 0;
      const auto t_u0 = Clock::now();
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        auto& rb = ctx->resident_ladder[bi];
        rb.n_pairs = b.n_pairs;
        rb.r_pad = b.r_pad;
        rb.m_pad = b.m_pad;
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const std::size_t b_elems = b.b_vv.size();
        rb.d_b.ensure(b_elems);
        rb.d_b_perm.ensure(b_elems);
        check_cuda_call(cudaMemcpyAsync(rb.d_b.data(), b.b_vv.data(), b_elems * sizeof(double),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(resident b_vv H2D)");
        upload_bytes += b_elems * sizeof(double);
        constexpr int kBlock = 256;
        const int grid = checked_int_dim((b_elems + kBlock - 1) / kBlock, "res transpose grid");
        transpose_bmrr_to_brmr_single_kernel<<<grid, kBlock, 0, stream>>>(
            rb.d_b.data(), rb.d_b_perm.data(), b.n_pairs, b.m_pad, b.r_pad);
        check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_single_kernel");
        ++k_cnt;
      }
      const auto t_u1 = Clock::now();
      ctx->resident_ladder_generation = gen;
      if (telemetry != nullptr) {
        telemetry->h2d_bytes += upload_bytes;
        telemetry->h2d_sec += elapsed_sec(t_u0, t_u1);
        telemetry->kernels += k_cnt;
      }
      use_resident = true;
    }
  }

  if (use_resident) {
    // Fast persistent-resident path: pack ALL buckets' t2 into 1 contiguous H2D, enqueue ALL
    // buckets' batched GEMMs + X-transpose on the stream, and perform 1 D2H + 1 sync!
    std::size_t total_rr = 0;
    std::size_t max_mrr = 0;
    std::vector<std::size_t> t_offsets(buckets.size(), 0);
    for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
      auto& b = buckets[bi];
      if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
      const std::size_t rr = checked_mul_cu(b.r_pad, b.r_pad, "res rr");
      const std::size_t mrr = checked_mul_cu(b.m_pad, rr, "res mrr");
      const std::size_t expected_t2 = checked_mul_cu(b.n_pairs, rr, "res t2");
      if (b.t2.size() != expected_t2) {
        throw std::invalid_argument("SparseCudaLadderBucket resident t2 dimensions mismatch");
      }
      b.r_pp.assign(expected_t2, 0.0);
      t_offsets[bi] = total_rr;
      total_rr = checked_add_cu(total_rr, expected_t2, "res total_rr");
      max_mrr = std::max(max_mrr, checked_mul_cu(b.n_pairs, mrr, "res bucket mrr"));
    }
    if (total_rr == 0) return 0;

    // Live-capacity admission before growing resident ladder scratch (handles hits where exchange
    // or other workspace buffers grew between iterations).
    if (device_memory_budget_bytes > 0) {
      const std::size_t req_scratch_bytes =
          checked_mul_cu(checked_add_cu(2 * max_mrr, 2 * total_rr, "res hit scratch elems"),
                         sizeof(double), "res hit scratch bytes");
      const std::size_t proj_ladder =
          ctx->d_b.capacity_bytes() + ctx->d_b_perm.capacity_bytes() +
          std::max(ctx->d_x.capacity_bytes(), max_mrr * sizeof(double)) +
          std::max(ctx->d_x_perm.capacity_bytes(), max_mrr * sizeof(double)) +
          std::max(ctx->d_t.capacity_bytes(), total_rr * sizeof(double)) +
          std::max(ctx->d_r.capacity_bytes(), total_rr * sizeof(double));
      std::size_t other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
      if (other_live > device_memory_budget_bytes ||
          proj_ladder > device_memory_budget_bytes - other_live) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(res hit reclaim)");
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
        other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
        if (other_live > device_memory_budget_bytes ||
            req_scratch_bytes > device_memory_budget_bytes - other_live) {
          ctx->release_resident_exch();
          other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
        }
        if (other_live <= device_memory_budget_bytes &&
            proj_ladder > device_memory_budget_bytes - other_live) {
          ctx->release_ladder_buffers();
        }
      }
      if (other_live > device_memory_budget_bytes ||
          req_scratch_bytes > device_memory_budget_bytes - other_live) {
        bool can_stream = true;
        for (const auto& b : buckets) {
          const std::size_t need_b = b.n_pairs * b.m_pad * b.r_pad * b.r_pad;
          if (need_b > 0 && b.b_vv.size() != need_b) {
            can_stream = false;
            break;
          }
        }
        if (can_stream) {
          ctx->release_resident_ladder();
          use_resident = false;
        } else {
          check_device_budget_item(checked_add_cu(other_live, req_scratch_bytes, "res hit total"),
                                   device_memory_budget_bytes, "resident ladder forward scratch");
        }
      }
    }
    if (use_resident) {
      std::vector<double> host_t(total_rr, 0.0), host_r(total_rr, 0.0);
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        if (!buckets[bi].t2.empty()) {
          std::copy(buckets[bi].t2.begin(), buckets[bi].t2.end(), host_t.begin() + t_offsets[bi]);
        }
      }
      ctx->d_x.ensure(max_mrr);
      ctx->d_x_perm.ensure(max_mrr);
      ctx->d_t.ensure(total_rr);
      ctx->d_r.ensure(total_rr);
      record_peak(telemetry, ctx->allocated_bytes());

      const auto t_h2d0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(ctx->d_t.data(), host_t.data(), total_rr * sizeof(double),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(resident t2 H2D)");
      const auto t_k0 = Clock::now();

      std::size_t k_cnt = 0;
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const auto& rb = ctx->resident_ladder[bi];
        const std::size_t r = b.r_pad, m = b.m_pad;
        const std::size_t rr = r * r, mr = m * r, mrr = m * rr;
        const int r_i = checked_int_dim(r, "res r");
        const int mr_i = checked_int_dim(mr, "res mr");
        const int batch_i = checked_int_dim(b.n_pairs, "res batch");
        const auto stride_t = static_cast<generativeqc_tensor::I>(rr);
        const auto stride_mrr = static_cast<generativeqc_tensor::I>(mrr);

        const double* d_t_b = ctx->d_t.data() + t_offsets[bi];
        double* d_r_b = ctx->d_r.data() + t_offsets[bi];

        generativeqc_tensor::gemm(handle, 'N', 'N', mr_i, r_i, r_i, rb.d_b.data(), d_t_b,
                                  ctx->d_x.data(), stride_mrr, stride_t, stride_mrr, batch_i, 1.0,
                                  0.0);
        const std::size_t total_elems = b.n_pairs * mrr;
        constexpr int kBlock = 256;
        const int grid = checked_int_dim((total_elems + kBlock - 1) / kBlock, "res x transpose");
        transpose_bmrr_to_brmr_single_kernel<<<grid, kBlock, 0, stream>>>(
            ctx->d_x.data(), ctx->d_x_perm.data(), b.n_pairs, m, r);
        check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_single_kernel(x)");
        generativeqc_tensor::gemm(handle, 'N', 'T', r_i, r_i, mr_i, ctx->d_x_perm.data(),
                                  rb.d_b_perm.data(), d_r_b, stride_mrr, stride_mrr, stride_t,
                                  batch_i, 1.0, 0.0);
        k_cnt += 3;
        total_flops += 4 * b.n_pairs * m * r * r * r;
      }
      const auto t_d2h0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(host_r.data(), ctx->d_r.data(), total_rr * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(resident r_pp D2H)");
      const auto t_sync0 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(resident ladder)");
      const auto t_sync1 = Clock::now();

      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        if (!buckets[bi].r_pp.empty()) {
          std::copy_n(host_r.data() + t_offsets[bi], buckets[bi].r_pp.size(),
                      buckets[bi].r_pp.data());
        }
      }
      if (telemetry != nullptr) {
        ++telemetry->batches;
        telemetry->kernels += k_cnt;
        telemetry->flops += total_flops;
        telemetry->h2d_bytes += total_rr * sizeof(double);
        telemetry->d2h_bytes += total_rr * sizeof(double);
        ++telemetry->sync_count;
        telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
        telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
        telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
        telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
      }
      return total_flops;
    }
  }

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
        check_device_budget_item(bytes_per_pair + ctx->fixed_overhead_bytes(),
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

std::size_t run_sparse_dlpno_ladder_vjp_buckets_cuda(
    std::vector<SparseCudaLadderVjpBucket>& buckets, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  if (buckets.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();
  std::size_t total_flops = 0;

  // Check / populate persistent device-resident (d_b, d_b_perm) cache across Lambda iterations.
  const std::uint64_t gen = buckets.front().b_vv_generation;
  bool uniform_gen = (gen != 0 && existing_context != nullptr);
  bool any_need_b_vjp = false;
  for (const auto& b : buckets) {
    if (b.b_vv_generation != gen) uniform_gen = false;
    if (b.need_bar_bt_vv) any_need_b_vjp = true;
  }

  bool use_resident = false;
  if (uniform_gen && ctx->resident_ladder_generation == gen &&
      ctx->resident_ladder.size() == buckets.size()) {
    use_resident = true;
    for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
      const auto& b = buckets[bi];
      const auto& rb = ctx->resident_ladder[bi];
      if (rb.n_pairs != b.n_pairs || rb.r_pad != b.r_pad || rb.m_pad != b.m_pad) {
        use_resident = false;
        break;
      }
    }
  } else if (uniform_gen) {
    std::size_t total_res_bytes = 0;
    std::size_t max_work_mrr = 0;
    std::size_t total_rr = 0;
    std::size_t total_b_out = 0;
    bool all_have_b = true;
    for (const auto& b : buckets) {
      if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
      const std::size_t rr = checked_mul_cu(b.r_pad, b.r_pad, "vjp res rr");
      const std::size_t mrr = checked_mul_cu(b.m_pad, rr, "vjp res mrr");
      const std::size_t b_elems = checked_mul_cu(b.n_pairs, mrr, "vjp res b");
      if (b.b_vv.size() != b_elems) {
        all_have_b = false;
        break;
      }
      total_res_bytes = checked_add_cu(total_res_bytes,
                                       checked_mul_cu(2 * b_elems, sizeof(double), "vjp res bytes"),
                                       "vjp total_res_bytes");
      max_work_mrr = std::max(max_work_mrr, b_elems);
      total_rr = checked_add_cu(total_rr, checked_mul_cu(b.n_pairs, rr, "vjp res rr"), "vjp rr");
      if (b.need_bar_bt_vv) total_b_out = checked_add_cu(total_b_out, b_elems, "vjp b_out");
    }
    const std::size_t work_mrr_mult = any_need_b_vjp ? 3 : 1;
    const std::size_t work_rr_mult = any_need_b_vjp ? 3 : 2;
    const std::size_t work_bytes = checked_mul_cu(
        checked_add_cu(work_mrr_mult * max_work_mrr, work_rr_mult * total_rr, "vjp work elems"),
        sizeof(double), "vjp work bytes");
    const std::size_t need_all = checked_add_cu(total_res_bytes, work_bytes, "vjp res+work");
    const std::size_t fixed_with_exch = ctx->resident_exch_bytes() + ctx->fixed_overhead_bytes();
    const bool fits_with_exch = (device_memory_budget_bytes == 0) ||
                                (fixed_with_exch <= device_memory_budget_bytes &&
                                 need_all <= device_memory_budget_bytes - fixed_with_exch);
    const bool fits_alone = (device_memory_budget_bytes == 0) ||
                            (ctx->fixed_overhead_bytes() <= device_memory_budget_bytes &&
                             need_all <= device_memory_budget_bytes - ctx->fixed_overhead_bytes());
    if (all_have_b && fits_alone) {
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp res init)");
      ctx->release_resident_ladder();
      if (device_memory_budget_bytes > 0) {
        ctx->release_ladder_buffers();
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
        if (!fits_with_exch) {
          ctx->release_resident_exch();
        }
      }
      ctx->resident_ladder.resize(buckets.size());
      std::size_t upload_bytes = 0;
      std::size_t k_cnt = 0;
      const auto t_u0 = Clock::now();
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        auto& rb = ctx->resident_ladder[bi];
        rb.n_pairs = b.n_pairs;
        rb.r_pad = b.r_pad;
        rb.m_pad = b.m_pad;
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const std::size_t b_elems = b.b_vv.size();
        rb.d_b.ensure(b_elems);
        rb.d_b_perm.ensure(b_elems);
        check_cuda_call(cudaMemcpyAsync(rb.d_b.data(), b.b_vv.data(), b_elems * sizeof(double),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(vjp resident b_vv H2D)");
        upload_bytes += b_elems * sizeof(double);
        constexpr int kBlock = 256;
        const int grid = checked_int_dim((b_elems + kBlock - 1) / kBlock, "vjp res transpose");
        transpose_bmrr_to_brmr_single_kernel<<<grid, kBlock, 0, stream>>>(
            rb.d_b.data(), rb.d_b_perm.data(), b.n_pairs, b.m_pad, b.r_pad);
        check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_single_kernel(vjp init)");
        ++k_cnt;
      }
      const auto t_u1 = Clock::now();
      ctx->resident_ladder_generation = gen;
      if (telemetry != nullptr) {
        telemetry->h2d_bytes += upload_bytes;
        telemetry->h2d_sec += elapsed_sec(t_u0, t_u1);
        telemetry->kernels += k_cnt;
      }
      use_resident = true;
    }
  }

  if (use_resident && !any_need_b_vjp) {
    // Ultra-fast Lambda iteration path: 1 packed H2D of bar_r_pp, 2 strided-batched GEMMs per
    // bucket using resident d_b_perm, 0 transposes, 0 bar_bt_vv D2H, 1 single sync!
    std::size_t total_rr = 0;
    std::size_t max_mrr = 0;
    std::vector<std::size_t> t_offsets(buckets.size(), 0);
    for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
      auto& b = buckets[bi];
      if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
      const std::size_t rr = checked_mul_cu(b.r_pad, b.r_pad, "vjp rr");
      const std::size_t mrr = checked_mul_cu(b.m_pad, rr, "vjp mrr");
      const std::size_t expected_rr = checked_mul_cu(b.n_pairs, rr, "vjp bar_r");
      if (b.bar_r_pp.size() != expected_rr) {
        throw std::invalid_argument("SparseCudaLadderVjpBucket bar_r_pp dimensions mismatch");
      }
      b.bar_t2.assign(expected_rr, 0.0);
      t_offsets[bi] = total_rr;
      total_rr = checked_add_cu(total_rr, expected_rr, "vjp total_rr");
      max_mrr = std::max(max_mrr, checked_mul_cu(b.n_pairs, mrr, "vjp max_mrr"));
    }
    if (total_rr == 0) return 0;

    // Live-capacity admission before growing amplitude-only resident VJP scratch (#3621 §5).
    bool fast_path_fits = true;
    if (device_memory_budget_bytes > 0) {
      const std::size_t req_scratch_bytes =
          checked_mul_cu(checked_add_cu(max_mrr, 2 * total_rr, "vjp fast scratch elems"),
                         sizeof(double), "vjp fast scratch bytes");
      const std::size_t proj_ladder =
          ctx->d_b.capacity_bytes() + ctx->d_b_perm.capacity_bytes() +
          ctx->d_x_perm.capacity_bytes() +
          std::max(ctx->d_x.capacity_bytes(), max_mrr * sizeof(double)) +
          std::max(ctx->d_t.capacity_bytes(), total_rr * sizeof(double)) +
          std::max(ctx->d_r.capacity_bytes(), total_rr * sizeof(double));
      std::size_t other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
      if (other_live > device_memory_budget_bytes ||
          proj_ladder > device_memory_budget_bytes - other_live) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp fast reclaim)");
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
        other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
        if (other_live > device_memory_budget_bytes ||
            req_scratch_bytes > device_memory_budget_bytes - other_live) {
          ctx->release_resident_exch();
          other_live = ctx->allocated_bytes() - ctx->ladder_bytes();
        }
        if (other_live <= device_memory_budget_bytes &&
            proj_ladder > device_memory_budget_bytes - other_live) {
          ctx->release_ladder_buffers();
        }
      }
      if (other_live > device_memory_budget_bytes ||
          req_scratch_bytes > device_memory_budget_bytes - other_live) {
        fast_path_fits = false;
      }
    }
    if (fast_path_fits) {
      std::vector<double> host_br(total_rr, 0.0), host_bt(total_rr, 0.0);
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        if (!buckets[bi].bar_r_pp.empty()) {
          std::copy(buckets[bi].bar_r_pp.begin(), buckets[bi].bar_r_pp.end(),
                    host_br.begin() + t_offsets[bi]);
        }
      }
      ctx->d_x.ensure(max_mrr);
      ctx->d_t.ensure(total_rr);
      ctx->d_r.ensure(total_rr);
      record_peak(telemetry, ctx->allocated_bytes());

      const auto t_h2d0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(ctx->d_t.data(), host_br.data(), total_rr * sizeof(double),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(vjp bar_r_pp H2D)");
      const auto t_k0 = Clock::now();

      std::size_t k_cnt = 0;
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const auto& rb = ctx->resident_ladder[bi];
        const std::size_t r = b.r_pad, m = b.m_pad;
        const std::size_t rr = r * r, mr = m * r, mrr = m * rr;
        const int r_i = checked_int_dim(r, "vjp r");
        const int mr_i = checked_int_dim(mr, "vjp mr");
        const int batch_i = checked_int_dim(b.n_pairs, "vjp batch");
        const auto stride_t = static_cast<generativeqc_tensor::I>(rr);
        const auto stride_mrr = static_cast<generativeqc_tensor::I>(mrr);

        const double* d_br = ctx->d_t.data() + t_offsets[bi];
        double* d_bt = ctx->d_r.data() + t_offsets[bi];

        // Z[b, q, c] = sum_a bar_R[a, b] * B_perm[a, q, c]
        generativeqc_tensor::gemm(handle, 'T', 'N', r_i, mr_i, r_i, d_br, rb.d_b_perm.data(),
                                  ctx->d_x.data(), stride_t, stride_mrr, stride_mrr, batch_i, 1.0,
                                  0.0);
        // bar_T[c, d] = sum_{b, q} Z[b, q, c] * B_perm[b, q, d]
        generativeqc_tensor::gemm(handle, 'T', 'N', r_i, r_i, mr_i, ctx->d_x.data(),
                                  rb.d_b_perm.data(), d_bt, stride_mrr, stride_mrr, stride_t,
                                  batch_i, 1.0, 0.0);
        k_cnt += 2;
        total_flops += 4 * b.n_pairs * m * r * r * r;
      }
      const auto t_d2h0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(host_bt.data(), ctx->d_r.data(), total_rr * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(vjp bar_t2 D2H)");
      const auto t_sync0 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp res lambda)");
      const auto t_sync1 = Clock::now();
      check_finite_host_span(host_bt.data(), total_rr, "ladder VJP bar_t2 (resident)");

      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        if (!buckets[bi].bar_t2.empty()) {
          std::copy_n(host_bt.data() + t_offsets[bi], buckets[bi].bar_t2.size(),
                      buckets[bi].bar_t2.data());
        }
      }
      if (telemetry != nullptr) {
        ++telemetry->batches;
        telemetry->kernels += k_cnt;
        telemetry->flops += total_flops;
        telemetry->h2d_bytes += total_rr * sizeof(double);
        telemetry->d2h_bytes += total_rr * sizeof(double);
        ++telemetry->sync_count;
        telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
        telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
        telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
        telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
      }
      return total_flops;
    }
  }

  if (use_resident && any_need_b_vjp) {
    // Single-sync multi-bucket resident VJP path when bar_bt_vv + scratch fit within budget.
    // Eliminates O(n_buckets) per-bucket stream synchronizations during Lambda iterations.
    std::size_t total_rr = 0;
    std::size_t total_mrr = 0;
    std::size_t max_mrr = 0;
    std::vector<std::size_t> t_offsets(buckets.size(), 0);
    std::vector<std::size_t> mrr_offsets(buckets.size(), 0);
    bool dims_ok = true;
    for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
      const auto& b = buckets[bi];
      if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
      const std::size_t rr = checked_mul_cu(b.r_pad, b.r_pad, "vjp res rr");
      const std::size_t mrr = checked_mul_cu(b.m_pad, rr, "vjp res mrr");
      const std::size_t exp_rr = checked_mul_cu(b.n_pairs, rr, "vjp res exp_rr");
      const std::size_t exp_mrr = checked_mul_cu(b.n_pairs, mrr, "vjp res exp_mrr");
      if (b.bar_r_pp.size() != exp_rr || (b.need_bar_bt_vv && b.t2.size() != exp_rr)) {
        dims_ok = false;
        break;
      }
      t_offsets[bi] = total_rr;
      mrr_offsets[bi] = total_mrr;
      total_rr = checked_add_cu(total_rr, exp_rr, "vjp res total_rr");
      if (b.need_bar_bt_vv) {
        total_mrr = checked_add_cu(total_mrr, exp_mrr, "vjp res total_mrr");
      }
      max_mrr = std::max(max_mrr, exp_mrr);
    }
    const std::size_t scratch_elems = checked_add_cu(
        checked_add_cu(total_mrr, checked_mul_cu(3, max_mrr, "vjp 3*max_mrr"), "vjp mrr+3max"),
        checked_mul_cu(3, total_rr, "vjp 3*total_rr"), "vjp scratch elems");
    const std::size_t scratch_bytes =
        checked_mul_cu(scratch_elems, sizeof(double), "vjp scratch bytes");
    const std::size_t live_resident =
        ctx->resident_ladder_bytes() + ctx->resident_exch_bytes() + ctx->fixed_overhead_bytes();
    const bool packed_fits = dims_ok && total_rr > 0 &&
                             (device_memory_budget_bytes == 0 ||
                              (live_resident <= device_memory_budget_bytes &&
                               scratch_bytes <= device_memory_budget_bytes - live_resident));
    if (packed_fits) {
      if (device_memory_budget_bytes > 0) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp packed reclaim)");
        ctx->release_ladder_buffers();
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
      }
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        auto& b = buckets[bi];
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const std::size_t rr = b.r_pad * b.r_pad;
        b.bar_t2.assign(b.n_pairs * rr, 0.0);
        if (b.need_bar_bt_vv) b.bar_bt_vv.assign(b.n_pairs * b.m_pad * rr, 0.0);
      }
      ctx->h_stage_in0.ensure(total_rr);
      ctx->h_stage_in1.ensure(total_rr);
      ctx->h_stage_out0.ensure(total_rr);
      ctx->h_stage_out1.ensure(total_mrr);
      double* host_br = ctx->h_stage_in0.data();
      double* host_t2 = ctx->h_stage_in1.data();
      double* host_bt = ctx->h_stage_out0.data();
      double* host_bb = ctx->h_stage_out1.data();
      std::fill_n(host_br, total_rr, 0.0);
      std::fill_n(host_t2, total_rr, 0.0);
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        if (!b.bar_r_pp.empty()) {
          std::copy(b.bar_r_pp.begin(), b.bar_r_pp.end(), host_br + t_offsets[bi]);
        }
        if (b.need_bar_bt_vv && !b.t2.empty()) {
          std::copy(b.t2.begin(), b.t2.end(), host_t2 + t_offsets[bi]);
        }
      }
      ctx->d_t.ensure(total_rr);
      ctx->d_r.ensure(total_rr);
      ctx->d_lhs.ensure(total_rr);
      ctx->d_x.ensure(max_mrr);
      ctx->d_x_perm.ensure(max_mrr);
      ctx->d_b.ensure(max_mrr);
      ctx->d_out.ensure(total_mrr);
      record_peak(telemetry, ctx->allocated_bytes());

      const auto t_h2d0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(ctx->d_t.data(), host_br, total_rr * sizeof(double),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(vjp packed bar_r H2D)");
      check_cuda_call(cudaMemcpyAsync(ctx->d_lhs.data(), host_t2, total_rr * sizeof(double),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(vjp packed t2 H2D)");
      const auto t_k0 = Clock::now();

      std::size_t k_cnt = 0;
      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        const auto& b = buckets[bi];
        if (b.n_pairs == 0 || b.r_pad == 0 || b.m_pad == 0) continue;
        const auto& rb = ctx->resident_ladder[bi];
        const std::size_t r = b.r_pad, m = b.m_pad;
        const std::size_t rr = r * r, mr = m * r, mrr = m * rr;
        const int r_i = checked_int_dim(r, "vjp p r");
        const int mr_i = checked_int_dim(mr, "vjp p mr");
        const int batch_i = checked_int_dim(b.n_pairs, "vjp p batch");
        const auto stride_t = static_cast<generativeqc_tensor::I>(rr);
        const auto stride_mrr = static_cast<generativeqc_tensor::I>(mrr);

        const double* d_br = ctx->d_t.data() + t_offsets[bi];
        const double* d_t2 = ctx->d_lhs.data() + t_offsets[bi];
        double* d_bt = ctx->d_r.data() + t_offsets[bi];

        generativeqc_tensor::gemm(handle, 'T', 'N', r_i, mr_i, r_i, d_br, rb.d_b_perm.data(),
                                  ctx->d_x.data(), stride_t, stride_mrr, stride_mrr, batch_i, 1.0,
                                  0.0);
        generativeqc_tensor::gemm(handle, 'T', 'N', r_i, r_i, mr_i, ctx->d_x.data(),
                                  rb.d_b_perm.data(), d_bt, stride_mrr, stride_mrr, stride_t,
                                  batch_i, 1.0, 0.0);
        k_cnt += 2;
        total_flops += 4 * b.n_pairs * m * r * r * r;

        if (b.need_bar_bt_vv) {
          generativeqc_tensor::gemm(handle, 'N', 'N', r_i, mr_i, r_i, d_br, rb.d_b_perm.data(),
                                    ctx->d_x_perm.data(), stride_t, stride_mrr, stride_mrr, batch_i,
                                    1.0, 0.0);
          generativeqc_tensor::gemm(handle, 'N', 'T', mr_i, r_i, r_i, ctx->d_x_perm.data(), d_t2,
                                    ctx->d_b.data(), stride_mrr, stride_t, stride_mrr, batch_i, 1.0,
                                    0.0);
          generativeqc_tensor::gemm(handle, 'N', 'N', mr_i, r_i, r_i, ctx->d_x.data(), d_t2,
                                    ctx->d_b.data(), stride_mrr, stride_t, stride_mrr, batch_i, 1.0,
                                    1.0);
          constexpr int kBlock = 256;
          const int grid =
              checked_int_dim((b.n_pairs * mrr + kBlock - 1) / kBlock, "vjp p inv trans");
          transpose_brmr_to_bmrr_single_kernel<<<grid, kBlock, 0, stream>>>(
              ctx->d_b.data(), ctx->d_out.data() + mrr_offsets[bi], b.n_pairs, m, r);
          check_cuda_call(cudaGetLastError(), "transpose_brmr_to_bmrr_single_kernel(vjp packed)");
          k_cnt += 4;
          total_flops += 6 * b.n_pairs * m * r * r * r;
        }
      }
      const auto t_d2h0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(host_bt, ctx->d_r.data(), total_rr * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(vjp packed bar_t2 D2H)");
      if (total_mrr > 0) {
        check_cuda_call(cudaMemcpyAsync(host_bb, ctx->d_out.data(), total_mrr * sizeof(double),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync(vjp packed bar_bt_vv D2H)");
      }
      const auto t_sync0 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp packed)");
      const auto t_sync1 = Clock::now();
      check_finite_host_span(host_bt, total_rr, "ladder VJP bar_t2 (resident packed)");
      if (total_mrr > 0) {
        check_finite_host_span(host_bb, total_mrr, "ladder VJP bar_bt_vv (resident packed)");
      }

      for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
        auto& b = buckets[bi];
        if (!b.bar_t2.empty()) {
          std::copy_n(host_bt + t_offsets[bi], b.bar_t2.size(), b.bar_t2.data());
        }
        if (b.need_bar_bt_vv && !b.bar_bt_vv.empty()) {
          std::copy_n(host_bb + mrr_offsets[bi], b.bar_bt_vv.size(), b.bar_bt_vv.data());
        }
      }
      if (telemetry != nullptr) {
        ++telemetry->batches;
        telemetry->kernels += k_cnt;
        telemetry->flops += total_flops;
        telemetry->h2d_bytes += 2 * total_rr * sizeof(double);
        telemetry->d2h_bytes += (total_rr + total_mrr) * sizeof(double);
        ++telemetry->sync_count;
        telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
        telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
        telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
        telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
      }
      return total_flops;
    }
  }

  // General batched VJP path (handles both resident d_b_perm + full bar_bt_vv AND budget-chunked
  // streaming when resident cache does not fit).
  for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
    auto& bucket = buckets[bi];
    if (bucket.n_pairs == 0 || bucket.r_pad == 0 || bucket.m_pad == 0) continue;
    const std::size_t r = bucket.r_pad, m = bucket.m_pad;
    const std::size_t rr = checked_mul_cu(r, r, "vjp rr");
    const std::size_t mr = checked_mul_cu(m, r, "vjp mr");
    const std::size_t mrr = checked_mul_cu(m, rr, "vjp mrr");
    const std::size_t expected_bvv = checked_mul_cu(bucket.n_pairs, mrr, "vjp b_vv");
    const std::size_t expected_rr = checked_mul_cu(bucket.n_pairs, rr, "vjp rr_all");
    if (bucket.bar_r_pp.size() != expected_rr ||
        (!use_resident && bucket.b_vv.size() != expected_bvv) ||
        (bucket.need_bar_bt_vv && bucket.t2.size() != expected_rr)) {
      throw std::invalid_argument("SparseCudaLadderVjpBucket payload dimensions mismatch");
    }
    bucket.bar_t2.assign(expected_rr, 0.0);
    if (bucket.need_bar_bt_vv) bucket.bar_bt_vv.assign(expected_bvv, 0.0);

    bool bucket_use_resident = use_resident;
    const std::size_t mrr_bufs =
        bucket_use_resident ? (bucket.need_bar_bt_vv ? 3 : 1) : (bucket.need_bar_bt_vv ? 4 : 3);
    const std::size_t rr_bufs = bucket.need_bar_bt_vv ? 3 : 2;
    std::size_t bytes_per_pair = checked_mul_cu(
        checked_add_cu(checked_mul_cu(mrr_bufs, mrr, "vjp mrr_bufs"),
                       checked_mul_cu(rr_bufs, rr, "vjp rr_bufs"), "vjp elems_per_pair"),
        sizeof(double), "vjp bytes_per_pair");

    std::size_t chunk_pairs = bucket.n_pairs;
    if (device_memory_budget_bytes > 0) {
      // Never evict resident_ladder while bucket_use_resident is true unless we can switch to
      // streaming mode (host b_vv present); otherwise fail closed cleanly before indexing it.
      const bool can_fallback_stream = (bucket.b_vv.size() == expected_bvv);
      std::size_t avail = 0;
      if (bucket_use_resident && can_fallback_stream) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp budget)");
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
        std::size_t non_ladder = ctx->allocated_bytes() - ctx->ladder_bytes();
        if (non_ladder > device_memory_budget_bytes ||
            bytes_per_pair > device_memory_budget_bytes - non_ladder) {
          ctx->release_resident_exch();
          non_ladder = ctx->allocated_bytes() - ctx->ladder_bytes();
        }
        if (non_ladder > device_memory_budget_bytes ||
            bytes_per_pair > device_memory_budget_bytes - non_ladder) {
          ctx->release_resident_ladder();
          bucket_use_resident = false;
          use_resident = false;
          const std::size_t stream_mrr_bufs = bucket.need_bar_bt_vv ? 4 : 3;
          bytes_per_pair = checked_mul_cu(
              checked_add_cu(checked_mul_cu(stream_mrr_bufs, mrr, "vjp stream mrr_bufs"),
                             checked_mul_cu(rr_bufs, rr, "vjp rr_bufs"), "vjp stream elems"),
              sizeof(double), "vjp stream bytes_per_pair");
          avail = prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Ladder,
                                       bytes_per_pair, "a single ladder VJP pair", true, true);
        } else {
          avail = device_memory_budget_bytes - non_ladder;
        }
      } else {
        avail = prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Ladder,
                                     bytes_per_pair, "a single ladder VJP pair",
                                     /*allow_evict_resident_ladder=*/!bucket_use_resident, true);
      }
      chunk_pairs = std::min(chunk_pairs, avail / bytes_per_pair);
      if (chunk_pairs == 0) {
        check_device_budget_item(bytes_per_pair + ctx->fixed_overhead_bytes(),
                                 device_memory_budget_bytes, "a single ladder VJP pair");
      }
    }

    const int r_i = checked_int_dim(r, "vjp r");
    const int mr_i = checked_int_dim(mr, "vjp mr");
    const auto stride_t = static_cast<generativeqc_tensor::I>(rr);
    const auto stride_mrr = static_cast<generativeqc_tensor::I>(mrr);

    const std::size_t ch_mrr = checked_mul_cu(chunk_pairs, mrr, "vjp ch_mrr");
    const std::size_t ch_rr = checked_mul_cu(chunk_pairs, rr, "vjp ch_rr");
    if (device_memory_budget_bytes > 0) {
      // Account for exact projected capacities across ALL ladder buffers AND d_lhs (which holds
      // t2 when need_bar_bt_vv) so retained oversized buffers from an earlier bucket shape never
      // push total allocated bytes over device_memory_budget_bytes.
      const std::size_t req_db = (!bucket_use_resident || bucket.need_bar_bt_vv) ? ch_mrr : 0;
      const std::size_t req_dbp = (!bucket_use_resident) ? ch_mrr : 0;
      const std::size_t req_dxp = bucket.need_bar_bt_vv ? ch_mrr : 0;
      const std::size_t req_dlhs = bucket.need_bar_bt_vv ? ch_rr : 0;
      const std::size_t fixed_non_scratch =
          ctx->allocated_bytes() - ctx->ladder_bytes() - ctx->gemm_bytes();
      const std::size_t proj_scratch =
          std::max(ctx->d_b.capacity_bytes(), req_db * sizeof(double)) +
          std::max(ctx->d_b_perm.capacity_bytes(), req_dbp * sizeof(double)) +
          std::max(ctx->d_x.capacity_bytes(), ch_mrr * sizeof(double)) +
          std::max(ctx->d_x_perm.capacity_bytes(), req_dxp * sizeof(double)) +
          std::max(ctx->d_t.capacity_bytes(), ch_rr * sizeof(double)) +
          std::max(ctx->d_r.capacity_bytes(), ch_rr * sizeof(double)) +
          std::max(ctx->d_lhs.capacity_bytes(), req_dlhs * sizeof(double)) +
          ctx->d_rhs.capacity_bytes() + ctx->d_out.capacity_bytes();
      if (fixed_non_scratch + proj_scratch > device_memory_budget_bytes) {
        check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp scratch shrink)");
        ctx->release_ladder_buffers();
        ctx->release_gemm_buffers();
      }
    }
    if (!bucket_use_resident) {
      ctx->d_b.ensure(ch_mrr);
      ctx->d_b_perm.ensure(ch_mrr);
    }
    ctx->d_x.ensure(ch_mrr);
    if (bucket.need_bar_bt_vv) {
      ctx->d_x_perm.ensure(ch_mrr);
      if (bucket_use_resident) ctx->d_b.ensure(ch_mrr);
      ctx->d_lhs.ensure(ch_rr);  // stores t2
    }
    ctx->d_t.ensure(ch_rr);  // stores bar_r_pp
    ctx->d_r.ensure(ch_rr);  // stores bar_t2
    record_peak(telemetry, ctx->allocated_bytes());

    for (std::size_t offset = 0; offset < bucket.n_pairs; offset += chunk_pairs) {
      const std::size_t batch = std::min(chunk_pairs, bucket.n_pairs - offset);
      const int batch_i = checked_int_dim(batch, "vjp batch");
      std::size_t h2d_bytes = batch * rr * sizeof(double);
      std::size_t d2h_bytes = batch * rr * sizeof(double);
      std::size_t k_cnt = 0;

      const auto t_h2d0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(ctx->d_t.data(), bucket.bar_r_pp.data() + offset * rr,
                                      batch * rr * sizeof(double), cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(vjp bar_r H2D)");
      if (bucket.need_bar_bt_vv) {
        check_cuda_call(
            cudaMemcpyAsync(ctx->d_lhs.data(), bucket.t2.data() + offset * rr,
                            batch * rr * sizeof(double), cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(vjp t2 H2D)");
        h2d_bytes += batch * rr * sizeof(double);
      }
      const double* d_bp = nullptr;
      if (bucket_use_resident) {
        d_bp = ctx->resident_ladder[bi].d_b_perm.data() + offset * mrr;
      } else {
        check_cuda_call(
            cudaMemcpyAsync(ctx->d_b.data(), bucket.b_vv.data() + offset * mrr,
                            batch * mrr * sizeof(double), cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(vjp b_vv H2D)");
        h2d_bytes += batch * mrr * sizeof(double);
        d_bp = ctx->d_b_perm.data();
      }
      const auto t_k0 = Clock::now();

      if (!bucket_use_resident) {
        constexpr int kBlock = 256;
        const int grid = checked_int_dim((batch * mrr + kBlock - 1) / kBlock, "vjp b trans");
        transpose_bmrr_to_brmr_single_kernel<<<grid, kBlock, 0, stream>>>(
            ctx->d_b.data(), ctx->d_b_perm.data(), batch, m, r);
        check_cuda_call(cudaGetLastError(), "transpose_bmrr_to_brmr_single_kernel(vjp)");
        ++k_cnt;
      }

      // 1. Z[b, q, c] = sum_a bar_R[a, b] * B_perm[a, q, c]
      generativeqc_tensor::gemm(handle, 'T', 'N', r_i, mr_i, r_i, ctx->d_t.data(), d_bp,
                                ctx->d_x.data(), stride_t, stride_mrr, stride_mrr, batch_i, 1.0,
                                0.0);
      // 2. bar_T[c, d] = sum_{b, q} Z[b, q, c] * B_perm[b, q, d]
      generativeqc_tensor::gemm(handle, 'T', 'N', r_i, r_i, mr_i, ctx->d_x.data(), d_bp,
                                ctx->d_r.data(), stride_mrr, stride_mrr, stride_t, batch_i, 1.0,
                                0.0);
      k_cnt += 2;
      std::size_t flops = 4 * batch * m * r * r * r;

      if (bucket.need_bar_bt_vv) {
        // 3. U[a, q, d] = sum_b bar_R[a, b] * B_perm[b, q, d]  (stored in d_x_perm)
        generativeqc_tensor::gemm(handle, 'N', 'N', r_i, mr_i, r_i, ctx->d_t.data(), d_bp,
                                  ctx->d_x_perm.data(), stride_t, stride_mrr, stride_mrr, batch_i,
                                  1.0, 0.0);
        // 4. bar_B_perm[a, q, c] = U * T^T + Z * T  (stored in d_b; safe because d_b_perm is used)
        double* d_bar_b_perm = ctx->d_b.data();
        generativeqc_tensor::gemm(handle, 'N', 'T', mr_i, r_i, r_i, ctx->d_x_perm.data(),
                                  ctx->d_lhs.data(), d_bar_b_perm, stride_mrr, stride_t, stride_mrr,
                                  batch_i, 1.0, 0.0);
        generativeqc_tensor::gemm(handle, 'N', 'N', mr_i, r_i, r_i, ctx->d_x.data(),
                                  ctx->d_lhs.data(), d_bar_b_perm, stride_mrr, stride_t, stride_mrr,
                                  batch_i, 1.0, 1.0);
        // 5. Transpose bar_B_perm [B, r, m, r] -> bar_B [B, m, r, r] (stored in d_x_perm)
        constexpr int kBlock = 256;
        const int grid = checked_int_dim((batch * mrr + kBlock - 1) / kBlock, "vjp inv trans");
        transpose_brmr_to_bmrr_single_kernel<<<grid, kBlock, 0, stream>>>(
            d_bar_b_perm, ctx->d_x_perm.data(), batch, m, r);
        check_cuda_call(cudaGetLastError(), "transpose_brmr_to_bmrr_single_kernel(vjp)");
        k_cnt += 4;
        flops += 6 * batch * m * r * r * r;
      }

      const auto t_d2h0 = Clock::now();
      check_cuda_call(cudaMemcpyAsync(bucket.bar_t2.data() + offset * rr, ctx->d_r.data(),
                                      batch * rr * sizeof(double), cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(vjp bar_t2 D2H)");
      if (bucket.need_bar_bt_vv) {
        check_cuda_call(
            cudaMemcpyAsync(bucket.bar_bt_vv.data() + offset * mrr, ctx->d_x_perm.data(),
                            batch * mrr * sizeof(double), cudaMemcpyDeviceToHost, stream),
            "cudaMemcpyAsync(vjp bar_bt_vv D2H)");
        d2h_bytes += batch * mrr * sizeof(double);
      }
      const auto t_sync0 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(vjp chunk)");
      const auto t_sync1 = Clock::now();
      check_finite_host_span(bucket.bar_t2.data() + offset * rr, batch * rr,
                             "ladder VJP bar_t2 (chunked)");
      if (bucket.need_bar_bt_vv) {
        check_finite_host_span(bucket.bar_bt_vv.data() + offset * mrr, batch * mrr,
                               "ladder VJP bar_bt_vv (chunked)");
      }

      total_flops += flops;
      if (telemetry != nullptr) {
        ++telemetry->batches;
        telemetry->kernels += k_cnt;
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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

std::size_t run_sparse_dlpno_exch_ring_batch_cuda(
    bool transpose_e, std::uint64_t exch_e_generation,
    const std::vector<SparseCudaExchKey>& resident_keys,
    const std::vector<SparseCudaExchGemmItem>& items, std::size_t device_memory_budget_bytes,
    SparseCudaContext* existing_context, SparseCudaTelemetry* telemetry) {
  if (items.empty()) return 0;

  SparseCudaContextPtr owned_ctx;
  SparseCudaContext* ctx = existing_context;
  if (ctx == nullptr) {
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
  const cudaStream_t stream = ctx->stream;
  const cublasHandle_t handle = ctx->contraction.handle();

  // Attempt persistent device-resident caching of static E_kl[k][ls] across all CC & Lambda iters.
  bool use_resident =
      (exch_e_generation != 0 && ctx->resident_exch_generation == exch_e_generation &&
       ctx->resident_exch_offsets.size() == resident_keys.size() && !resident_keys.empty());
  if (!use_resident && exch_e_generation != 0 && !resident_keys.empty()) {
    if (ctx->cached_exch_size_generation != exch_e_generation ||
        ctx->cached_exch_table_keys != resident_keys.size()) {
      std::size_t total_e_elems = 0;
      bool all_valid = true;
      for (const auto& rk : resident_keys) {
        const std::size_t mr = checked_mul_cu(rk.m, rk.r, "exch key mr");
        if (mr > 0 && rk.e_kl == nullptr) {
          all_valid = false;
          break;
        }
        total_e_elems = checked_add_cu(total_e_elems, mr, "exch total_e");
      }
      ctx->cached_exch_size_generation = exch_e_generation;
      ctx->cached_exch_table_keys = resident_keys.size();
      ctx->cached_exch_table_elems = total_e_elems;
      ctx->cached_exch_table_valid = all_valid;
    }
    const std::size_t total_e_elems = ctx->cached_exch_table_elems;
    const bool all_valid = ctx->cached_exch_table_valid;
    std::size_t max_item_work_elems = 0;
    for (const auto& it : items) {
      if (it.m == 0 || it.r == 0 || it.n_cols == 0) continue;
      const std::size_t io =
          checked_mul_cu(checked_add_cu(it.m, it.r, "exch m+r"), it.n_cols, "exch io");
      max_item_work_elems = std::max(max_item_work_elems, io);
    }
    const std::size_t total_e_bytes =
        checked_mul_cu(total_e_elems, sizeof(double), "exch total_e bytes");
    const std::size_t min_work_bytes =
        checked_mul_cu(max_item_work_elems, sizeof(double), "exch min_work bytes");
    const std::size_t fixed_other = ctx->resident_ladder_bytes() + ctx->fixed_overhead_bytes();
    const bool fits_resident = all_valid && total_e_elems > 0 &&
                               (device_memory_budget_bytes == 0 ||
                                (fixed_other <= device_memory_budget_bytes &&
                                 checked_add_cu(total_e_bytes, min_work_bytes, "exch res+work") <=
                                     device_memory_budget_bytes - fixed_other));
    if (fits_resident) {
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(exch res init)");
      ctx->release_resident_exch();
      if (device_memory_budget_bytes > 0) {
        ctx->release_ladder_buffers();
        ctx->release_gemm_buffers();
        ctx->release_aot_buffers();
      }
      // Stream each caller-owned E_kl table directly into `d_exch_e` with zero duplicate host copy,
      // synchronizing before publishing `resident_exch_generation` (#3621 §5).
      ctx->resident_exch_offsets.assign(resident_keys.size(), 0);
      std::size_t off = 0;
      for (std::size_t ki = 0; ki < resident_keys.size(); ++ki) {
        ctx->resident_exch_offsets[ki] = off;
        off += resident_keys[ki].m * resident_keys[ki].r;
      }
      ctx->d_exch_e.ensure(total_e_elems);
      record_peak(telemetry, ctx->allocated_bytes());
      const auto t_u0 = Clock::now();
      for (std::size_t ki = 0; ki < resident_keys.size(); ++ki) {
        const auto& rk = resident_keys[ki];
        const std::size_t mr = rk.m * rk.r;
        if (mr == 0) continue;
        check_cuda_call(
            cudaMemcpyAsync(ctx->d_exch_e.data() + ctx->resident_exch_offsets[ki], rk.e_kl,
                            mr * sizeof(double), cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(exch resident E_kl H2D)");
      }
      const auto t_u1 = Clock::now();
      check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(exch resident E_kl)");
      const auto t_u2 = Clock::now();
      ctx->resident_exch_generation = exch_e_generation;
      if (telemetry != nullptr) {
        telemetry->h2d_bytes += total_e_bytes;
        telemetry->h2d_sec += elapsed_sec(t_u0, t_u1);
        ++telemetry->sync_count;
        telemetry->sync_sec += elapsed_sec(t_u1, t_u2);
      }
      use_resident = true;
    }
  }

  std::size_t total_flops = 0;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_e = 0, chunk_rhs = 0, chunk_out = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      if (it.m == 0 || it.r == 0 || it.n_cols == 0) continue;
      const std::size_t e_sz = use_resident ? 0 : checked_mul_cu(it.m, it.r, "exch e_sz");
      const std::size_t rhs_sz =
          checked_mul_cu(transpose_e ? it.m : it.r, it.n_cols, "exch rhs_sz");
      const std::size_t out_sz =
          checked_mul_cu(transpose_e ? it.r : it.m, it.n_cols, "exch out_sz");
      const std::size_t cand_elems =
          checked_add_cu(checked_add_cu(chunk_e + e_sz, chunk_rhs + rhs_sz, "exch cand er"),
                         chunk_out + out_sz, "exch cand all");
      const std::size_t cand_bytes = checked_mul_cu(cand_elems, sizeof(double), "exch cand bytes");
      if (device_memory_budget_bytes > 0) {
        const std::size_t avail =
            (chunk_rhs == 0)
                ? prepare_group_budget(ctx, device_memory_budget_bytes, WorkspaceGroup::Gemm,
                                       cand_bytes, "exch ring item")
                : (device_memory_budget_bytes - (ctx->allocated_bytes() - ctx->gemm_bytes()));
        // If prepare_group_budget had to evict resident_exch, restart chunk in streaming mode.
        if (use_resident && ctx->resident_exch_generation != exch_e_generation) {
          use_resident = false;
          end = pos;
          chunk_e = 0;
          chunk_rhs = 0;
          chunk_out = 0;
          break;
        }
        if (cand_bytes > avail) break;
      }
      chunk_e += e_sz;
      chunk_rhs += rhs_sz;
      chunk_out += out_sz;
    }
    if (chunk_rhs == 0) {
      if (end == pos) {
        if (items[pos].m == 0 || items[pos].r == 0 || items[pos].n_cols == 0) {
          ++pos;
        }
        continue;
      }
      pos = end;
      continue;
    }

    std::vector<double> host_e(chunk_e, 0.0);
    ctx->h_stage_in0.ensure(chunk_rhs);
    ctx->h_stage_out0.ensure(chunk_out);
    double* host_rhs = ctx->h_stage_in0.data();
    double* host_out = ctx->h_stage_out0.data();
    std::vector<std::size_t> e_off(end - pos, 0), rhs_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ce = 0, cr = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m == 0 || it.r == 0 || it.n_cols == 0) continue;
      e_off[k - pos] = ce;
      rhs_off[k - pos] = cr;
      out_off[k - pos] = co;
      if (!use_resident) {
        const std::size_t mr = it.m * it.r;
        std::copy_n(it.e_kl, mr, host_e.data() + ce);
        ce += mr;
      }
      const std::size_t rhs_sz = (transpose_e ? it.m : it.r) * it.n_cols;
      const std::size_t out_sz = (transpose_e ? it.r : it.m) * it.n_cols;
      std::copy_n(it.rhs, rhs_sz, host_rhs + cr);
      cr += rhs_sz;
      co += out_sz;
    }

    ensure_three_within_budget(ctx, WorkspaceGroup::Gemm, ctx->d_lhs,
                               use_resident ? std::size_t{0} : chunk_e, ctx->d_rhs, chunk_rhs,
                               ctx->d_out, chunk_out, device_memory_budget_bytes, "exch ring chunk",
                               /*allow_evict_resident_ladder=*/true,
                               /*allow_evict_resident_exch=*/!use_resident);
    record_peak(telemetry, ctx->allocated_bytes());

    const auto t_h2d0 = Clock::now();
    std::size_t h2d_bytes = chunk_rhs * sizeof(double);
    if (!use_resident && chunk_e > 0) {
      check_cuda_call(cudaMemcpyAsync(ctx->d_lhs.data(), host_e.data(), chunk_e * sizeof(double),
                                      cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(exch stream E_kl H2D)");
      h2d_bytes += chunk_e * sizeof(double);
    }
    check_cuda_call(cudaMemcpyAsync(ctx->d_rhs.data(), host_rhs, chunk_rhs * sizeof(double),
                                    cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(exch rhs H2D)");
    const auto t_k0 = Clock::now();

    std::size_t k_cnt = 0;
    std::size_t chunk_flops = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m == 0 || it.r == 0 || it.n_cols == 0) continue;
      const double* d_e = use_resident
                              ? (ctx->d_exch_e.data() + ctx->resident_exch_offsets[it.key_idx])
                              : (ctx->d_lhs.data() + e_off[k - pos]);
      const double* d_b = ctx->d_rhs.data() + rhs_off[k - pos];
      double* d_c = ctx->d_out.data() + out_off[k - pos];
      const int m_i = checked_int_dim(it.m, "exch m");
      const int r_i = checked_int_dim(it.r, "exch r");
      const int n_i = checked_int_dim(it.n_cols, "exch n");
      if (transpose_e) {
        // out[r, n_cols] = E[m, r]^T * rhs[m, n_cols]
        generativeqc_tensor::gemm(handle, 'T', 'N', r_i, n_i, m_i, d_e, d_b, d_c, 0, 0, 0, 1, 1.0,
                                  0.0);
      } else {
        // out[m, n_cols] = E[m, r] * rhs[r, n_cols]
        generativeqc_tensor::gemm(handle, 'N', 'N', m_i, n_i, r_i, d_e, d_b, d_c, 0, 0, 0, 1, 1.0,
                                  0.0);
      }
      ++k_cnt;
      chunk_flops += 2 * it.m * it.r * it.n_cols;
    }
    const auto t_d2h0 = Clock::now();
    const std::size_t d2h_bytes = chunk_out * sizeof(double);
    check_cuda_call(
        cudaMemcpyAsync(host_out, ctx->d_out.data(), d2h_bytes, cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync(exch out D2H)");
    const auto t_sync0 = Clock::now();
    check_cuda_call(cudaStreamSynchronize(stream), "cudaStreamSynchronize(exch chunk)");
    const auto t_sync1 = Clock::now();

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      if (it.m == 0 || it.r == 0 || it.n_cols == 0) continue;
      const std::size_t out_sz = (transpose_e ? it.r : it.m) * it.n_cols;
      std::copy_n(host_out + out_off[k - pos], out_sz, it.out);
    }

    total_flops += chunk_flops;
    if (telemetry != nullptr) {
      ++telemetry->batches;
      telemetry->kernels += k_cnt;
      telemetry->flops += chunk_flops;
      telemetry->h2d_bytes += h2d_bytes;
      telemetry->d2h_bytes += d2h_bytes;
      ++telemetry->sync_count;
      telemetry->h2d_sec += elapsed_sec(t_h2d0, t_k0);
      telemetry->kernel_sec += elapsed_sec(t_k0, t_d2h0);
      telemetry->d2h_sec += elapsed_sec(t_d2h0, t_sync0);
      telemetry->sync_sec += elapsed_sec(t_sync0, t_sync1);
    }
    pos = end;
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
    owned_ctx = create_sparse_cuda_context(device_memory_budget_bytes);
    ctx = owned_ctx.get();
  }
  auto cuda_scope_throw = [](cudaError_t err) { check_cuda_call(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope dev_scope(ctx->device_id, cuda_scope_throw);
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
