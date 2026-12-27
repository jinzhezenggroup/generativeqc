#include "posthf/smooth_dlpno_local_f12_cuda_ops.hpp"

#if GENERATIVEQC_HAS_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_cabs_singles_cuda.cuh"
#include "f12/generated_f12_coulomb_fit_cuda.cuh"
#include "f12/generated_f12_mp2_molecular_pair_cuda.cuh"
#include "f12/generated_smooth_local_f12_cuda.cuh"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "tensor/cuda_contraction.cuh"

namespace generativeqc::f12::cuda_ops {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("MolF12Cuda error in ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("MolF12Cuda size overflow in ") + what);
  }
  return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("MolF12Cuda size overflow in ") + what);
  }
  return a + b;
}

int checked_int(std::size_t v, const char* what) {
  if (v > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(std::string("MolF12Cuda int overflow in ") + what);
  }
  return static_cast<int>(v);
}

template <typename T>
class ReusableDevBuf {
 public:
  ReusableDevBuf() = default;
  ~ReusableDevBuf() noexcept { release(); }
  ReusableDevBuf(const ReusableDevBuf&) = delete;
  ReusableDevBuf& operator=(const ReusableDevBuf&) = delete;

  void ensure(std::size_t count) {
    if (count <= capacity_) {
      size_ = count;
      return;
    }
    release();
    if (count > 0) {
      check_cuda(cudaMalloc(&ptr_, checked_mul(count, sizeof(T), "ReusableDevBuf")), "cudaMalloc");
      capacity_ = count;
      size_ = count;
    }
  }

  void release() noexcept {
    if (ptr_ != nullptr) {
      (void)cudaFree(ptr_);
      ptr_ = nullptr;
      capacity_ = 0;
      size_ = 0;
    }
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }

 private:
  T* ptr_{nullptr};
  std::size_t size_{0};
  std::size_t capacity_{0};
};

// ---------------------------------------------------------------------------
// Data-layout & reduction kernels for batched AO<->MO 3-center transforms.
// ---------------------------------------------------------------------------

// Transpose aux-fastest [n_ao * n_ao, n_aux_tile] slice [row_begin..row_begin+batch) into
// batch-major [batch, n_ao, n_ao].
__global__ void k_unpack_ao3c_to_batch(const double* __restrict__ ao_3c,
                                       double* __restrict__ batch_ao, std::size_t n_ao_sq,
                                       std::size_t n_aux_stride, std::size_t col_offset,
                                       std::size_t batch) {
  const std::size_t total = batch * n_ao_sq;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const std::size_t p = tid / n_ao_sq;
  const std::size_t mn = tid - p * n_ao_sq;
  batch_ao[tid] = ao_3c[mn * n_aux_stride + (col_offset + p)];
}

// Pack batch-major [batch, n_ao * n_ao] into aux-fastest [n_ao * n_ao, n_aux_stride] at col_offset.
__global__ void k_pack_batch_to_ao3c(const double* __restrict__ batch_ao,
                                     double* __restrict__ ao_3c, std::size_t n_ao_sq,
                                     std::size_t n_aux_stride, std::size_t col_offset,
                                     std::size_t batch, bool accumulate) {
  const std::size_t total = batch * n_ao_sq;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const std::size_t p = tid / n_ao_sq;
  const std::size_t mn = tid - p * n_ao_sq;
  const std::size_t dst = mn * n_aux_stride + (col_offset + p);
  if (accumulate) {
    ao_3c[dst] += batch_ao[tid];
  } else {
    ao_3c[dst] = batch_ao[tid];
  }
}

// Symmetrize-add batch of square matrices: dst[b, p, q] = src[b, p, q] + src[b, q, p].
__global__ void k_sym_add_batch(const double* __restrict__ src, double* __restrict__ dst,
                                std::size_t batch, std::size_t dim) {
  const std::size_t dim_sq = dim * dim;
  const std::size_t total = batch * dim_sq;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const std::size_t b = tid / dim_sq;
  const std::size_t rem = tid - b * dim_sq;
  const std::size_t p = rem / dim;
  const std::size_t q = rem - p * dim;
  dst[tid] = src[tid] + src[b * dim_sq + q * dim + p];
}

// Sum across batch dimension: dst[k] += sum_{b=0..batch-1} src[b * len + k].
__global__ void k_reduce_batch_sum(const double* __restrict__ src, double* __restrict__ dst,
                                   std::size_t batch, std::size_t len) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= len) return;
  double acc = 0.0;
  for (std::size_t b = 0; b < batch; ++b) {
    acc += src[b * len + k];
  }
  dst[k] += acc;
}

// Transpose [naux, n_mo, n_mo] -> [n_mo, naux, n_mo] so exchange response sum_a X[a] * B[a]
// executes as a single cuBLAS DGEMM.
__global__ void k_transpose_amm_to_mam(const double* __restrict__ in, double* __restrict__ out,
                                       std::size_t naux, std::size_t n_mo) {
  const std::size_t mm = n_mo * n_mo;
  const std::size_t total = naux * mm;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const std::size_t a = tid / mm;
  const std::size_t rem = tid - a * mm;
  const std::size_t p = rem / n_mo;
  const std::size_t q = rem - p * n_mo;
  out[(p * naux + a) * n_mo + q] = in[tid];
}

}  // namespace

/** Exception-unwind guard draining a CUDA stream before stack-local host DMA
 *  buffers or reusable context staging leave scope on error. */
struct UnwindStreamDrainGuard {
  cudaStream_t stream{nullptr};
  int uncaught{std::uncaught_exceptions()};
  explicit UnwindStreamDrainGuard(cudaStream_t s) noexcept : stream(s) {}
  ~UnwindStreamDrainGuard() noexcept {
    if (stream != nullptr && std::uncaught_exceptions() > uncaught) {
      (void)cudaStreamSynchronize(stream);
    }
  }
};

struct MolF12CudaContext {
  int device_id{0};
  std::size_t budget_bytes{0};
  cudaStream_t stream{nullptr};
  tensor::CudaContractionContext blas{};
  local_cc::SparseCudaContextPtr sparse_ctx;
  ReusableDevBuf<double> d_raw_ao;
  ReusableDevBuf<double> d_batch_ao;
  ReusableDevBuf<double> d_c1;
  ReusableDevBuf<double> d_c2;
  ReusableDevBuf<double> d_tmp1;
  ReusableDevBuf<double> d_tmp2;
  ReusableDevBuf<double> d_out;
  ReusableDevBuf<double> d_accum;
  ReusableDevBuf<double> d_aot_in;
  ReusableDevBuf<double> d_aot_out;
  ReusableDevBuf<double> d_aot_arena;
  ReusableDevBuf<int> d_nonfinite;

  // Persistent CPHF RHF Fock response cache (b_mo + transposed b_mo_t).
  ReusableDevBuf<double> d_cphf_bmo;
  ReusableDevBuf<double> d_cphf_bmo_t;
  ReusableDevBuf<double> d_cphf_p;
  ReusableDevBuf<double> d_cphf_aux;
  ReusableDevBuf<double> d_cphf_bp;
  ReusableDevBuf<double> d_cphf_bp_t;
  ReusableDevBuf<double> d_cphf_g;
  std::size_t cphf_naux{0};
  std::size_t cphf_nmo{0};

  local_cc::SparseCudaTelemetry fwd_tel{};
  local_cc::SparseCudaTelemetry rev_tel{};

  MolF12CudaContext(int dev_id, std::size_t budget) : device_id(dev_id), budget_bytes(budget) {
    if (budget_bytes > 0 && sizeof(int) > budget_bytes) {
      throw std::runtime_error(
          "MolF12Cuda device_memory_budget_bytes too small for nonfinite audit flag: budget=" +
          std::to_string(budget_bytes) + " bytes");
    }
    auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
    runtime::CudaDeviceScope scope(device_id, cuda_throw);
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
    try {
      // Request optional 4 MiB cuBLAS workspace only when unbounded or when ample headroom
      // remains above the workspace; otherwise use the supported zero-workspace configuration so
      // tight budgets are never exceeded before the first kernel runs.
      const std::size_t opt_ws = tensor::CudaContractionContext::kOptionalWorkspaceBytes;
      const std::size_t req_ws = (budget_bytes == 0 || (budget_bytes > opt_ws + sizeof(int) &&
                                                        budget_bytes - opt_ws >= (4ULL << 20)))
                                     ? opt_ws
                                     : 0;
      if (!blas.prepare(stream, req_ws) || blas.handle() == nullptr) {
        throw std::runtime_error("MolF12Cuda failed to prepare CudaContractionContext");
      }
      if (budget_bytes > 0 && blas.workspace_bytes() + sizeof(int) > budget_bytes) {
        throw std::runtime_error(
            "MolF12Cuda device_memory_budget_bytes exceeded by cuBLAS workspace: workspace=" +
            std::to_string(blas.workspace_bytes()) +
            " bytes, budget=" + std::to_string(budget_bytes) + " bytes");
      }
      d_nonfinite.ensure(1);
      record_peak(false);
    } catch (...) {
      release_all();
      throw;
    }
  }

  ~MolF12CudaContext() noexcept {
    int prev = 0;
    const bool ok = (cudaGetDevice(&prev) == cudaSuccess);
    if (ok && prev != device_id) (void)cudaSetDevice(device_id);
    release_all();
    if (ok && prev != device_id) (void)cudaSetDevice(prev);
  }

  void release_scratch() noexcept {
    d_raw_ao.release();
    d_batch_ao.release();
    d_c1.release();
    d_c2.release();
    d_tmp1.release();
    d_tmp2.release();
    d_out.release();
    d_accum.release();
    d_aot_in.release();
    d_aot_out.release();
    d_aot_arena.release();
  }

  void release_cphf() noexcept {
    d_cphf_bmo.release();
    d_cphf_bmo_t.release();
    d_cphf_p.release();
    d_cphf_aux.release();
    d_cphf_bp.release();
    d_cphf_bp_t.release();
    d_cphf_g.release();
    cphf_naux = 0;
    cphf_nmo = 0;
  }

  void release_all() noexcept {
    // Drain pending async transfers and kernels before freeing scratch, CPHF,
    // cuBLAS handles, or destroying the stream.
    if (stream != nullptr) (void)cudaStreamSynchronize(stream);
    release_scratch();
    release_cphf();
    d_nonfinite.release();
    sparse_ctx.reset();
    blas.reset();
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  std::size_t allocated_bytes() const noexcept {
    return blas.workspace_bytes() + d_raw_ao.capacity_bytes() + d_batch_ao.capacity_bytes() +
           d_c1.capacity_bytes() + d_c2.capacity_bytes() + d_tmp1.capacity_bytes() +
           d_tmp2.capacity_bytes() + d_out.capacity_bytes() + d_accum.capacity_bytes() +
           d_aot_in.capacity_bytes() + d_aot_out.capacity_bytes() + d_aot_arena.capacity_bytes() +
           d_nonfinite.capacity_bytes() + d_cphf_bmo.capacity_bytes() +
           d_cphf_bmo_t.capacity_bytes() + d_cphf_p.capacity_bytes() + d_cphf_aux.capacity_bytes() +
           d_cphf_bp.capacity_bytes() + d_cphf_bp_t.capacity_bytes() + d_cphf_g.capacity_bytes() +
           local_cc::allocated_bytes_sparse_cuda(sparse_ctx.get());
  }

  void check_budget(std::size_t needed_bytes, const char* label) {
    if (budget_bytes == 0) return;
    if (needed_bytes > budget_bytes) {
      throw std::runtime_error(std::string("MolF12Cuda device_memory_budget_bytes too small for ") +
                               label + ": needed=" + std::to_string(needed_bytes) +
                               " bytes > budget=" + std::to_string(budget_bytes) + " bytes");
    }
    if (allocated_bytes() + needed_bytes > budget_bytes) {
      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(budget reclaim)");
      release_scratch();
      if (allocated_bytes() + needed_bytes > budget_bytes) {
        release_cphf();
      }
      if (allocated_bytes() + needed_bytes > budget_bytes) {
        throw std::runtime_error(
            std::string("MolF12Cuda device_memory_budget_bytes exceeded for ") + label);
      }
    }
  }

  void record_peak(bool is_reverse) noexcept {
    const std::size_t b = allocated_bytes();
    fwd_tel.peak_device_bytes = std::max(fwd_tel.peak_device_bytes, b);
    if (is_reverse) rev_tel.peak_device_bytes = std::max(rev_tel.peak_device_bytes, b);
  }
};

void MolF12CudaContextDeleter::operator()(MolF12CudaContext* ptr) const noexcept { delete ptr; }

MolF12CudaContextPtr create_mol_f12_cuda_context(int device_id,
                                                 std::size_t device_memory_budget_bytes) {
  return MolF12CudaContextPtr(new MolF12CudaContext(device_id, device_memory_budget_bytes));
}

local_cc::SparseCudaContext* get_sparse_cuda_context(MolF12CudaContext* ctx) {
  if (ctx == nullptr) return nullptr;
  if (ctx->sparse_ctx == nullptr) {
    auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
    runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
    UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
    std::size_t rem_budget = 0;
    if (ctx->budget_bytes > 0) {
      ctx->check_budget(sizeof(int), "lazy SparseCudaContext");
      rem_budget = ctx->budget_bytes - ctx->allocated_bytes();
    }
    ctx->sparse_ctx = local_cc::create_sparse_cuda_context(rem_budget);
    ctx->record_peak(false);
  }
  return ctx->sparse_ctx.get();
}

void release_sparse_cuda_context(MolF12CudaContext* ctx) noexcept {
  if (ctx == nullptr || ctx->sparse_ctx == nullptr) return;
  int prev = 0;
  const bool ok = (cudaGetDevice(&prev) == cudaSuccess);
  if (ok && prev != ctx->device_id) (void)cudaSetDevice(ctx->device_id);
  ctx->sparse_ctx.reset();
  if (ok && prev != ctx->device_id) (void)cudaSetDevice(prev);
}

void release_scratch_cuda(MolF12CudaContext* ctx) {
  if (ctx == nullptr) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  check_cuda(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(release_scratch)");
  ctx->release_scratch();
  ctx->release_cphf();
}

std::size_t allocated_bytes_cuda(const MolF12CudaContext* ctx) noexcept {
  return ctx != nullptr ? ctx->allocated_bytes() : 0;
}

void record_external_peak_cuda(MolF12CudaContext* ctx, std::size_t combined_peak_bytes,
                               bool is_reverse) noexcept {
  if (ctx == nullptr) return;
  ctx->fwd_tel.peak_device_bytes = std::max(ctx->fwd_tel.peak_device_bytes, combined_peak_bytes);
  if (is_reverse) {
    ctx->rev_tel.peak_device_bytes = std::max(ctx->rev_tel.peak_device_bytes, combined_peak_bytes);
  }
}

const local_cc::SparseCudaTelemetry& forward_telemetry(const MolF12CudaContext* ctx) noexcept {
  return ctx->fwd_tel;
}

const local_cc::SparseCudaTelemetry& reverse_telemetry(const MolF12CudaContext* ctx) noexcept {
  return ctx->rev_tel;
}

local_cc::SparseCudaTelemetry* forward_telemetry_mut(MolF12CudaContext* ctx) noexcept {
  return ctx != nullptr ? &ctx->fwd_tel : nullptr;
}

local_cc::SparseCudaTelemetry* reverse_telemetry_mut(MolF12CudaContext* ctx) noexcept {
  return ctx != nullptr ? &ctx->rev_tel : nullptr;
}

namespace {

std::size_t compute_chunk_size(MolF12CudaContext* ctx, std::size_t total_items,
                               std::size_t fixed_bytes, std::size_t bytes_per_item,
                               const char* label) {
  if (total_items == 0) return 0;
  // Cap default working chunk to 256 MiB to keep peak VRAM modest even when budget == 0.
  const std::size_t default_cap = 256ULL << 20;
  std::size_t avail = (ctx->budget_bytes > 0) ? ctx->budget_bytes : default_cap;
  if (ctx->budget_bytes > 0) {
    const std::size_t min_req = fixed_bytes + bytes_per_item + ctx->d_nonfinite.capacity_bytes();
    ctx->check_budget(min_req, label);
    avail = ctx->budget_bytes - ctx->allocated_bytes();
    if (avail < fixed_bytes + bytes_per_item) {
      check_cuda(cudaStreamSynchronize(ctx->stream), "cudaStreamSynchronize(chunk reclaim)");
      ctx->release_scratch();
      avail = ctx->budget_bytes - ctx->allocated_bytes();
    }
    if (avail < fixed_bytes + bytes_per_item) {
      ctx->release_cphf();
      avail = ctx->budget_bytes - ctx->allocated_bytes();
    }
    if (avail < fixed_bytes + bytes_per_item) {
      throw std::runtime_error(std::string("MolF12Cuda budget too small for ") + label);
    }
  }
  const std::size_t usable = (avail > fixed_bytes) ? (avail - fixed_bytes) : bytes_per_item;
  const std::size_t max_items =
      std::max<std::size_t>(1, usable / std::max<std::size_t>(1, bytes_per_item));
  return std::min(total_items, max_items);
}

void verify_nonfinite(MolF12CudaContext* ctx, bool is_reverse, const char* label) {
  int flag = 0;
  auto& tel = is_reverse ? ctx->rev_tel : ctx->fwd_tel;
  const auto t0 = Clock::now();
  check_cuda(cudaMemcpyAsync(&flag, ctx->d_nonfinite.data(), sizeof(int), cudaMemcpyDeviceToHost,
                             ctx->stream),
             "cudaMemcpyAsync(nonfinite)");
  const auto t1 = Clock::now();
  check_cuda(cudaStreamSynchronize(ctx->stream), label);
  const auto t2 = Clock::now();
  tel.d2h_bytes += sizeof(int);
  tel.d2h_sec += elapsed_sec(t0, t1);
  tel.sync_sec += elapsed_sec(t1, t2);
  ++tel.sync_count;
  if (flag != 0) {
    throw std::runtime_error(std::string("MolF12Cuda produced non-finite output in ") + label);
  }
}

}  // namespace

void transform_ri_all_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              std::size_t n_ao, std::size_t n_aux_tile,
                              const std::vector<double>& c_ri, std::size_t n_ri,
                              std::vector<double>& out_mo, std::size_t row_begin) {
  if (n_ao == 0 || n_aux_tile == 0 || n_ri == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t ao_sq = n_ao * n_ao;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t ao_ri = n_ao * n_ri;
  const std::size_t fixed_bytes = ao_ri * sizeof(double);
  // Per aux slice: packed chunk [ao_sq], batch_ao [ao_sq], half [ao_ri], out [ri_sq].
  const std::size_t bytes_per_aux = (2 * ao_sq + ao_ri + ri_sq) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, n_aux_tile, fixed_bytes, bytes_per_aux, "transform_ri_all_3c");

  ctx->d_c1.ensure(ao_ri);
  ctx->d_raw_ao.ensure(chunk * ao_sq);
  ctx->d_batch_ao.ensure(chunk * ao_sq);
  ctx->d_tmp1.ensure(chunk * ao_ri);
  ctx->d_out.ensure(chunk * ri_sq);
  ctx->record_peak(false);

  const auto t_c0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_ri.data(), ao_ri * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_ri");
  ctx->fwd_tel.h2d_bytes += ao_ri * sizeof(double);
  ctx->fwd_tel.h2d_sec += elapsed_sec(t_c0, Clock::now());

  const int nao_i = checked_int(n_ao, "nao");
  const int nri_i = checked_int(n_ri, "nri");
  const auto s_ao = static_cast<generativeqc_tensor::I>(ao_sq);
  const auto s_half = static_cast<generativeqc_tensor::I>(ao_ri);
  const auto s_ri = static_cast<generativeqc_tensor::I>(ri_sq);

  std::vector<double> host_chunk;
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < n_aux_tile; off += chunk) {
    const std::size_t cur = std::min(chunk, n_aux_tile - off);
    const int cur_i = checked_int(cur, "chunk");
    const bool full_tile = (off == 0 && cur == n_aux_tile);
    const double* src_ptr = ao_3c.data();
    std::size_t src_stride = n_aux_tile;
    if (!full_tile) {
      host_chunk.resize(ao_sq * cur);
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(ao_3c.data() + mn * n_aux_tile + off, cur, host_chunk.data() + mn * cur);
      }
      src_ptr = host_chunk.data();
      src_stride = cur;
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), src_ptr, ao_sq * cur * sizeof(double),
                               cudaMemcpyHostToDevice, ctx->stream),
               "H2D ao_3c");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int grid = checked_int((cur * ao_sq + kBlock - 1) / kBlock, "unpack grid");
    k_unpack_ao3c_to_batch<<<grid, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), ao_sq, src_stride, 0, cur);
    check_cuda(cudaGetLastError(), "k_unpack_ao3c_to_batch");

    // half[p] = A[p] * C_ri
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nao_i,
                              ctx->d_batch_ao.data(), ctx->d_c1.data(), ctx->d_tmp1.data(), s_ao, 0,
                              s_half, cur_i, 1.0, 0.0);
    // out[p] = C_ri^T * half[p]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'T', 'N', nri_i, nri_i, nao_i, ctx->d_c1.data(),
                              ctx->d_tmp1.data(), ctx->d_out.data(), 0, s_half, s_ri, cur_i, 1.0,
                              0.0);
    const auto t2 = Clock::now();

    check_cuda(cudaMemcpyAsync(out_mo.data() + (row_begin + off) * ri_sq, ctx->d_out.data(),
                               cur * ri_sq * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream),
               "D2H out_mo");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync transform_ri_all_3c");
    const auto t4 = Clock::now();

    ++ctx->fwd_tel.batches;
    ctx->fwd_tel.kernels += 3;
    ctx->fwd_tel.flops += 2 * cur * (n_ao * n_ri * n_ao + n_ri * n_ri * n_ao);
    ctx->fwd_tel.h2d_bytes += ao_sq * cur * sizeof(double);
    ctx->fwd_tel.d2h_bytes += cur * ri_sq * sizeof(double);
    ++ctx->fwd_tel.sync_count;
    ctx->fwd_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->fwd_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->fwd_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->fwd_tel.sync_sec += elapsed_sec(t3, t4);
  }
}

void transform_occ_ri_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              std::size_t n_ao, std::size_t n_aux_tile,
                              const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri,
                              std::size_t n_occ, std::size_t n_ri,
                              std::vector<std::vector<double>>& out_by_occ, std::size_t row_begin) {
  if (n_ao == 0 || n_aux_tile == 0 || n_occ == 0 || n_ri == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t ao_sq = n_ao * n_ao;
  const std::size_t ao_occ = n_ao * n_occ;
  const std::size_t ao_ri = n_ao * n_ri;
  const std::size_t occ_ri = n_occ * n_ri;
  const std::size_t fixed_bytes = (ao_occ + ao_ri) * sizeof(double);
  const std::size_t bytes_per_aux = (2 * ao_sq + ao_occ + occ_ri) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, n_aux_tile, fixed_bytes, bytes_per_aux, "transform_occ_ri_3c");

  ctx->d_c1.ensure(ao_occ);
  ctx->d_c2.ensure(ao_ri);
  ctx->d_raw_ao.ensure(chunk * ao_sq);
  ctx->d_batch_ao.ensure(chunk * ao_sq);
  ctx->d_tmp1.ensure(chunk * ao_occ);
  ctx->d_out.ensure(chunk * occ_ri);
  ctx->record_peak(false);

  const auto t_c0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_occ_ri.data(), ao_occ * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_occ_ri");
  check_cuda(cudaMemcpyAsync(ctx->d_c2.data(), c_ri.data(), ao_ri * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_ri");
  ctx->fwd_tel.h2d_bytes += (ao_occ + ao_ri) * sizeof(double);
  ctx->fwd_tel.h2d_sec += elapsed_sec(t_c0, Clock::now());

  const int nao_i = checked_int(n_ao, "nao");
  const int nocc_i = checked_int(n_occ, "nocc");
  const int nri_i = checked_int(n_ri, "nri");
  const auto s_ao = static_cast<generativeqc_tensor::I>(ao_sq);
  const auto s_half = static_cast<generativeqc_tensor::I>(ao_occ);
  const auto s_out = static_cast<generativeqc_tensor::I>(occ_ri);

  std::vector<double> host_chunk;
  std::vector<double> host_out(chunk * occ_ri, 0.0);
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < n_aux_tile; off += chunk) {
    const std::size_t cur = std::min(chunk, n_aux_tile - off);
    const int cur_i = checked_int(cur, "chunk");
    const bool full_tile = (off == 0 && cur == n_aux_tile);
    const double* src_ptr = ao_3c.data();
    std::size_t src_stride = n_aux_tile;
    if (!full_tile) {
      host_chunk.resize(ao_sq * cur);
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(ao_3c.data() + mn * n_aux_tile + off, cur, host_chunk.data() + mn * cur);
      }
      src_ptr = host_chunk.data();
      src_stride = cur;
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), src_ptr, ao_sq * cur * sizeof(double),
                               cudaMemcpyHostToDevice, ctx->stream),
               "H2D ao_3c occ");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int grid = checked_int((cur * ao_sq + kBlock - 1) / kBlock, "unpack occ grid");
    k_unpack_ao3c_to_batch<<<grid, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), ao_sq, src_stride, 0, cur);
    check_cuda(cudaGetLastError(), "k_unpack_ao3c_to_batch(occ)");

    // half[p] = C_occ_ri^T * A[p]  [n_occ, n_ao]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'T', 'N', nocc_i, nao_i, nao_i, ctx->d_c1.data(),
                              ctx->d_batch_ao.data(), ctx->d_tmp1.data(), 0, s_ao, s_half, cur_i,
                              1.0, 0.0);
    // out[p] = half[p] * C_ri  [n_occ, n_ri]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nocc_i, nri_i, nao_i,
                              ctx->d_tmp1.data(), ctx->d_c2.data(), ctx->d_out.data(), s_half, 0,
                              s_out, cur_i, 1.0, 0.0);
    const auto t2 = Clock::now();

    check_cuda(cudaMemcpyAsync(host_out.data(), ctx->d_out.data(), cur * occ_ri * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx->stream),
               "D2H out_occ");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync transform_occ_ri_3c");
    const auto t4 = Clock::now();

    for (std::size_t lp = 0; lp < cur; ++lp) {
      const double* slice = host_out.data() + lp * occ_ri;
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::copy_n(slice + i * n_ri, n_ri, out_by_occ[i].data() + (row_begin + off + lp) * n_ri);
      }
    }

    ++ctx->fwd_tel.batches;
    ctx->fwd_tel.kernels += 3;
    ctx->fwd_tel.flops += 2 * cur * (n_occ * n_ao * n_ao + n_occ * n_ri * n_ao);
    ctx->fwd_tel.h2d_bytes += ao_sq * cur * sizeof(double);
    ctx->fwd_tel.d2h_bytes += cur * occ_ri * sizeof(double);
    ++ctx->fwd_tel.sync_count;
    ctx->fwd_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->fwd_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->fwd_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->fwd_tel.sync_sec += elapsed_sec(t3, t4);
  }
}

void transform_obs_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                           std::size_t n_ao_stride, std::size_t n_obs_ao, std::size_t n_aux_tile,
                           const std::vector<double>& c_obs, std::size_t n_mo,
                           std::vector<double>& out_mo, std::size_t row_begin) {
  if (n_obs_ao == 0 || n_aux_tile == 0 || n_mo == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t obs_sq = n_obs_ao * n_obs_ao;
  const std::size_t obs_mo = n_obs_ao * n_mo;
  const std::size_t mo_sq = n_mo * n_mo;
  const std::size_t fixed_bytes = obs_mo * sizeof(double);
  const std::size_t bytes_per_aux = (2 * obs_sq + obs_mo + mo_sq) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, n_aux_tile, fixed_bytes, bytes_per_aux, "transform_obs_3c");

  ctx->d_c1.ensure(obs_mo);
  ctx->d_raw_ao.ensure(chunk * obs_sq);
  ctx->d_batch_ao.ensure(chunk * obs_sq);
  ctx->d_tmp1.ensure(chunk * obs_mo);
  ctx->d_out.ensure(chunk * mo_sq);
  ctx->record_peak(false);

  const auto t_c0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_obs.data(), obs_mo * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_obs");
  ctx->fwd_tel.h2d_bytes += obs_mo * sizeof(double);
  ctx->fwd_tel.h2d_sec += elapsed_sec(t_c0, Clock::now());

  const int nobs_i = checked_int(n_obs_ao, "nobs");
  const int nmo_i = checked_int(n_mo, "nmo");
  const auto s_obs = static_cast<generativeqc_tensor::I>(obs_sq);
  const auto s_half = static_cast<generativeqc_tensor::I>(obs_mo);
  const auto s_mo = static_cast<generativeqc_tensor::I>(mo_sq);

  std::vector<double> host_obs_chunk(chunk * obs_sq, 0.0);
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < n_aux_tile; off += chunk) {
    const std::size_t cur = std::min(chunk, n_aux_tile - off);
    const int cur_i = checked_int(cur, "chunk");
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        std::copy_n(ao_3c.data() + (mu * n_ao_stride + nu) * n_aux_tile + off, cur,
                    host_obs_chunk.data() + (mu * n_obs_ao + nu) * cur);
      }
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), host_obs_chunk.data(),
                               obs_sq * cur * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
               "H2D obs_3c");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int grid = checked_int((cur * obs_sq + kBlock - 1) / kBlock, "unpack obs grid");
    k_unpack_ao3c_to_batch<<<grid, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), obs_sq, cur, 0, cur);
    check_cuda(cudaGetLastError(), "k_unpack_ao3c_to_batch(obs)");

    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nobs_i, nmo_i, nobs_i,
                              ctx->d_batch_ao.data(), ctx->d_c1.data(), ctx->d_tmp1.data(), s_obs,
                              0, s_half, cur_i, 1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'T', 'N', nmo_i, nmo_i, nobs_i, ctx->d_c1.data(),
                              ctx->d_tmp1.data(), ctx->d_out.data(), 0, s_half, s_mo, cur_i, 1.0,
                              0.0);
    const auto t2 = Clock::now();

    check_cuda(cudaMemcpyAsync(out_mo.data() + (row_begin + off) * mo_sq, ctx->d_out.data(),
                               cur * mo_sq * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream),
               "D2H obs_mo");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync transform_obs_3c");
    const auto t4 = Clock::now();

    ++ctx->fwd_tel.batches;
    ctx->fwd_tel.kernels += 3;
    ctx->fwd_tel.flops += 2 * cur * (n_obs_ao * n_mo * n_obs_ao + n_mo * n_mo * n_obs_ao);
    ctx->fwd_tel.h2d_bytes += obs_sq * cur * sizeof(double);
    ctx->fwd_tel.d2h_bytes += cur * mo_sq * sizeof(double);
    ++ctx->fwd_tel.sync_count;
    ctx->fwd_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->fwd_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->fwd_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->fwd_tel.sync_sec += elapsed_sec(t3, t4);
  }
}

void gemm_rm_cuda(MolF12CudaContext* ctx, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                  std::size_t k, const double* a, const double* b, double* out, double alpha,
                  double beta, bool is_reverse) {
  if (m == 0 || n == 0 || k == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t na = m * k;
  const std::size_t nb = k * n;
  const std::size_t nc = m * n;
  ctx->check_budget((na + nb + nc) * sizeof(double), "gemm_rm_cuda");
  ctx->d_tmp1.ensure(na);
  ctx->d_tmp2.ensure(nb);
  ctx->d_out.ensure(nc);
  ctx->record_peak(is_reverse);

  auto& tel = is_reverse ? ctx->rev_tel : ctx->fwd_tel;
  const auto t0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_tmp1.data(), a, na * sizeof(double), cudaMemcpyHostToDevice,
                             ctx->stream),
             "H2D gemm a");
  check_cuda(cudaMemcpyAsync(ctx->d_tmp2.data(), b, nb * sizeof(double), cudaMemcpyHostToDevice,
                             ctx->stream),
             "H2D gemm b");
  if (beta != 0.0) {
    check_cuda(cudaMemcpyAsync(ctx->d_out.data(), out, nc * sizeof(double), cudaMemcpyHostToDevice,
                               ctx->stream),
               "H2D gemm c");
  }
  const auto t1 = Clock::now();
  generativeqc_tensor::gemm(ctx->blas.handle(), trans_a ? 'T' : 'N', trans_b ? 'T' : 'N',
                            checked_int(m, "m"), checked_int(n, "n"), checked_int(k, "k"),
                            ctx->d_tmp1.data(), ctx->d_tmp2.data(), ctx->d_out.data(), 0, 0, 0, 1,
                            alpha, beta);
  const auto t2 = Clock::now();
  check_cuda(cudaMemcpyAsync(out, ctx->d_out.data(), nc * sizeof(double), cudaMemcpyDeviceToHost,
                             ctx->stream),
             "D2H gemm c");
  const auto t3 = Clock::now();
  check_cuda(cudaStreamSynchronize(ctx->stream), "sync gemm_rm_cuda");
  const auto t4 = Clock::now();

  ++tel.batches;
  ++tel.kernels;
  tel.flops += 2 * m * n * k;
  tel.h2d_bytes += (na + nb + (beta != 0.0 ? nc : 0)) * sizeof(double);
  tel.d2h_bytes += nc * sizeof(double);
  ++tel.sync_count;
  tel.h2d_sec += elapsed_sec(t0, t1);
  tel.kernel_sec += elapsed_sec(t1, t2);
  tel.d2h_sec += elapsed_sec(t2, t3);
  tel.sync_sec += elapsed_sec(t3, t4);
}

void extended_df_fock_cuda(MolF12CudaContext* ctx, std::size_t n_occ, std::size_t n_ext,
                           std::size_t n_aux_jk, const std::vector<double>& fit_occ,
                           const std::vector<double>& hcore_ri,
                           const std::vector<double>& raw_coulomb_all,
                           std::vector<double>& fock_out, std::vector<double>& exch_out,
                           std::size_t& work_acc) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  namespace cabs_cuda = generativeqc::f12::cabs_cuda_generated;

  const std::size_t n_ri = n_occ + n_ext;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t arena_sz = cabs_cuda::extended_df_fock_arena_elements(n_occ, n_ext, n_aux_jk);
  const std::size_t in_sz = fit_occ.size() + hcore_ri.size() + raw_coulomb_all.size();
  ctx->check_budget((in_sz + arena_sz) * sizeof(double), "extended_df_fock_cuda");

  ctx->d_aot_in.ensure(in_sz);
  ctx->d_aot_arena.ensure(arena_sz);
  ctx->record_peak(false);

  const std::size_t off_h = fit_occ.size();
  const std::size_t off_r = off_h + hcore_ri.size();
  const auto t0 = Clock::now();
  check_cuda(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), ctx->stream), "memset nf");
  check_cuda(cudaMemcpyAsync(ctx->d_aot_in.data(), fit_occ.data(), fit_occ.size() * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D fit_occ");
  check_cuda(cudaMemcpyAsync(ctx->d_aot_in.data() + off_h, hcore_ri.data(),
                             hcore_ri.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
             "H2D hcore");
  check_cuda(
      cudaMemcpyAsync(ctx->d_aot_in.data() + off_r, raw_coulomb_all.data(),
                      raw_coulomb_all.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
      "H2D raw_coulomb_all");
  const auto t1 = Clock::now();

  cabs_cuda::extended_df_fock_Inputs in{};
  in.fit = ctx->d_aot_in.data();
  in.hcore = ctx->d_aot_in.data() + off_h;
  in.raw_coulomb_all = ctx->d_aot_in.data() + off_r;
  const auto out = cabs_cuda::run_extended_df_fock_cuda(
      n_occ, n_ext, n_aux_jk, in, ctx->d_aot_arena.data(), arena_sz, ctx->blas.handle(),
      ctx->stream, ctx->d_nonfinite.data());
  const auto t2 = Clock::now();

  fock_out.assign(ri_sq, 0.0);
  exch_out.assign(ri_sq, 0.0);
  check_cuda(cudaMemcpyAsync(fock_out.data(), out.fock, ri_sq * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H fock");
  check_cuda(cudaMemcpyAsync(exch_out.data(), out.exchange, ri_sq * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H exchange");
  const auto t3 = Clock::now();
  verify_nonfinite(ctx, false, "extended_df_fock_cuda");

  const std::size_t w = cabs_cuda::extended_df_fock_contraction_work(n_occ, n_ext, n_aux_jk);
  work_acc += w;
  ++ctx->fwd_tel.batches;
  ++ctx->fwd_tel.kernels;
  ctx->fwd_tel.flops += w;
  ctx->fwd_tel.h2d_bytes += in_sz * sizeof(double);
  ctx->fwd_tel.d2h_bytes += 2 * ri_sq * sizeof(double);
  ctx->fwd_tel.h2d_sec += elapsed_sec(t0, t1);
  ctx->fwd_tel.kernel_sec += elapsed_sec(t1, t2);
  ctx->fwd_tel.d2h_sec += elapsed_sec(t2, t3);
}

void extended_df_fock_vjp_cuda(MolF12CudaContext* ctx, std::size_t n_occ, std::size_t n_ext,
                               std::size_t n_aux_jk, const std::vector<double>& bar_fock,
                               const std::vector<double>& fit_occ,
                               const std::vector<double>& raw_coulomb_all,
                               std::vector<double>& bar_hcore_out, std::vector<double>& bar_fit_out,
                               std::vector<double>& bar_raw_out, std::size_t& work_acc) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  namespace cabs_cuda = generativeqc::f12::cabs_cuda_generated;

  const std::size_t n_ri = n_occ + n_ext;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t arena_sz =
      cabs_cuda::extended_df_fock_vjp_arena_elements(n_occ, n_ext, n_aux_jk);
  const std::size_t in_sz = bar_fock.size() + fit_occ.size() + raw_coulomb_all.size();
  ctx->check_budget((in_sz + arena_sz) * sizeof(double), "extended_df_fock_vjp_cuda");

  ctx->d_aot_in.ensure(in_sz);
  ctx->d_aot_arena.ensure(arena_sz);
  ctx->record_peak(true);

  const std::size_t off_fit = bar_fock.size();
  const std::size_t off_raw = off_fit + fit_occ.size();
  const auto t0 = Clock::now();
  check_cuda(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), ctx->stream), "memset nf");
  check_cuda(cudaMemcpyAsync(ctx->d_aot_in.data(), bar_fock.data(),
                             bar_fock.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
             "H2D bar_fock");
  check_cuda(cudaMemcpyAsync(ctx->d_aot_in.data() + off_fit, fit_occ.data(),
                             fit_occ.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
             "H2D fit_occ");
  check_cuda(
      cudaMemcpyAsync(ctx->d_aot_in.data() + off_raw, raw_coulomb_all.data(),
                      raw_coulomb_all.size() * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
      "H2D raw_coulomb_all");
  const auto t1 = Clock::now();

  cabs_cuda::extended_df_fock_vjp_Inputs in{};
  in.bar_fock = ctx->d_aot_in.data();
  in.fit = ctx->d_aot_in.data() + off_fit;
  in.raw_coulomb_all = ctx->d_aot_in.data() + off_raw;
  const auto out = cabs_cuda::run_extended_df_fock_vjp_cuda(
      n_occ, n_ext, n_aux_jk, in, ctx->d_aot_arena.data(), arena_sz, ctx->blas.handle(),
      ctx->stream, ctx->d_nonfinite.data());
  const auto t2 = Clock::now();

  bar_hcore_out.assign(ri_sq, 0.0);
  bar_fit_out.assign(n_aux_jk * n_occ * n_ri, 0.0);
  bar_raw_out.assign(n_aux_jk * ri_sq, 0.0);
  check_cuda(cudaMemcpyAsync(bar_hcore_out.data(), out.bar_hcore, ri_sq * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H bar_hcore");
  check_cuda(cudaMemcpyAsync(bar_fit_out.data(), out.bar_fit, bar_fit_out.size() * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H bar_fit");
  check_cuda(
      cudaMemcpyAsync(bar_raw_out.data(), out.bar_raw_coulomb_all,
                      bar_raw_out.size() * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream),
      "D2H bar_raw");
  const auto t3 = Clock::now();
  verify_nonfinite(ctx, true, "extended_df_fock_vjp_cuda");

  const std::size_t w = cabs_cuda::extended_df_fock_vjp_contraction_work(n_occ, n_ext, n_aux_jk);
  work_acc += w;
  ++ctx->rev_tel.batches;
  ++ctx->rev_tel.kernels;
  ctx->rev_tel.flops += w;
  ctx->rev_tel.h2d_bytes += in_sz * sizeof(double);
  ctx->rev_tel.d2h_bytes +=
      (bar_hcore_out.size() + bar_fit_out.size() + bar_raw_out.size()) * sizeof(double);
  ctx->rev_tel.h2d_sec += elapsed_sec(t0, t1);
  ctx->rev_tel.kernel_sec += elapsed_sec(t1, t2);
  ctx->rev_tel.d2h_sec += elapsed_sec(t2, t3);
}

void coulomb_fit_response_cuda(MolF12CudaContext* ctx, std::size_t n_aux, std::size_t n_pairs,
                               const std::vector<double>& fit_bar,
                               const std::vector<double>& metric_whitener,
                               const std::vector<double>& three_center,
                               std::vector<double>& metric_bar_out,
                               std::vector<double>& three_center_bar_out, std::size_t& work_acc) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  namespace fit_aot = generativeqc::f12::coulomb_fit_cuda_aot;
  const std::size_t aux_pairs = checked_mul(n_aux, n_pairs, "coulomb_fit_response aux*pairs");
  const std::size_t aux_sq = checked_mul(n_aux, n_aux, "coulomb_fit_response aux^2");
  const std::size_t arena_e = fit_aot::coulomb_fit_response_arena_elements(n_aux, n_pairs);
  const std::size_t delegate_elems =
      checked_add(checked_add(checked_mul(2, aux_pairs, "fit_response 2*aux_pairs"), aux_sq,
                              "fit_response inputs"),
                  arena_e, "fit_response arena");
  const std::size_t delegate_bytes =
      checked_add(checked_mul(delegate_elems, sizeof(double), "fit_response bytes"), sizeof(int),
                  "fit_response flag");
  ctx->check_budget(delegate_bytes, "coulomb_fit_response_cuda");
  const std::size_t combined_peak = ctx->allocated_bytes() + delegate_bytes;
  ctx->fwd_tel.peak_device_bytes = std::max(ctx->fwd_tel.peak_device_bytes, combined_peak);
  ctx->rev_tel.peak_device_bytes = std::max(ctx->rev_tel.peak_device_bytes, combined_peak);
  const auto t0 = Clock::now();
  const auto r = evaluate_coulomb_fit_response_cuda(n_aux, n_pairs, fit_bar, metric_whitener,
                                                    three_center, ctx->blas.handle(), ctx->stream);
  const auto t1 = Clock::now();
  metric_bar_out = r.metric_bar;
  three_center_bar_out = r.three_center_bar;
  work_acc += r.contraction_work;
  ++ctx->rev_tel.batches;
  ++ctx->rev_tel.kernels;
  ctx->rev_tel.flops += r.contraction_work;
  ctx->rev_tel.h2d_bytes +=
      (fit_bar.size() + metric_whitener.size() + three_center.size()) * sizeof(double);
  ctx->rev_tel.d2h_bytes += (metric_bar_out.size() + three_center_bar_out.size()) * sizeof(double);
  ++ctx->rev_tel.sync_count;
  ctx->rev_tel.kernel_sec += elapsed_sec(t0, t1);
}

CabsSinglesResult solve_cabs_singles_ctx_cuda(MolF12CudaContext* ctx, std::size_t n_occ,
                                              std::size_t n_ri, std::span<const double> fock_ri,
                                              bool compute_fock_vjp,
                                              const tensor::CpuLinalgPlan& plan) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  if (n_ri > n_occ) {
    namespace cabs_aot = generativeqc::f12::cabs_cuda_generated;
    const std::size_t n_ext = n_ri - n_occ;
    constexpr std::size_t kUnusedAux = 1;
    const std::size_t solve_ar =
        cabs_aot::cabs_singles_solve_arena_elements(n_occ, n_ext, kUnusedAux);
    const std::size_t eval_ar =
        cabs_aot::cabs_singles_eval_arena_elements(n_occ, n_ext, kUnusedAux);
    const std::size_t vjp_ar =
        compute_fock_vjp ? cabs_aot::cabs_singles_fock_vjp_arena_elements(n_occ, n_ext, kUnusedAux)
                         : 0;
    const std::size_t delegate_elems = std::max({solve_ar, eval_ar, vjp_ar}) + n_ri * n_ri + n_occ +
                                       n_ext + n_occ * n_occ + n_ext * n_ext + n_occ * n_ext +
                                       (compute_fock_vjp ? 1 : 0);
    const std::size_t delegate_bytes =
        checked_add(checked_mul(delegate_elems, sizeof(double), "cabs_singles bytes"), sizeof(int),
                    "cabs_singles flag");
    ctx->check_budget(delegate_bytes, "solve_cabs_singles_ctx_cuda");
    const std::size_t combined_peak = ctx->allocated_bytes() + delegate_bytes;
    ctx->fwd_tel.peak_device_bytes = std::max(ctx->fwd_tel.peak_device_bytes, combined_peak);
  }
  const auto t0 = Clock::now();
  auto r = solve_cabs_singles_cuda(n_occ, n_ri, fock_ri, ctx->blas.handle(), ctx->stream,
                                   compute_fock_vjp, plan);
  const auto t1 = Clock::now();
  ++ctx->fwd_tel.batches;
  ctx->fwd_tel.kernels += compute_fock_vjp ? 3 : 2;
  ctx->fwd_tel.flops += r.contraction_work;
  ctx->fwd_tel.h2d_bytes += fock_ri.size() * sizeof(double);
  ctx->fwd_tel.d2h_bytes +=
      (r.amplitudes.size() + r.residual.size() + r.bar_fock.size()) * sizeof(double);
  ++ctx->fwd_tel.sync_count;
  ctx->fwd_tel.kernel_sec += elapsed_sec(t0, t1);
  return r;
}

void pullback_jk_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              const std::vector<double>& bar_raw_jk_all, std::size_t row_begin,
                              std::size_t row_count, std::size_t n_ri_ao, std::size_t n_ri,
                              const std::vector<double>& c_ri, std::vector<double>& bar_c_ri_inout,
                              std::vector<double>& bar_3c_ao_out) {
  const std::size_t ao_sq = n_ri_ao * n_ri_ao;
  const std::size_t ri_sq = n_ri * n_ri;
  const std::size_t ao_ri = n_ri_ao * n_ri;
  bar_3c_ao_out.assign(ao_sq * row_count, 0.0);
  if (row_count == 0 || n_ri_ao == 0 || n_ri == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t fixed_bytes = 2 * ao_ri * sizeof(double);
  const std::size_t bytes_per_aux = (2 * ao_sq + 2 * ri_sq + 2 * ao_ri) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, row_count, fixed_bytes, bytes_per_aux, "pullback_jk_3c_tile");

  ctx->d_c1.ensure(ao_ri);
  ctx->d_accum.ensure(ao_ri);
  ctx->d_raw_ao.ensure(chunk * ao_sq);
  ctx->d_batch_ao.ensure(chunk * ao_sq);
  ctx->d_tmp1.ensure(chunk * ao_ri);
  ctx->d_tmp2.ensure(chunk * ao_ri);
  ctx->d_out.ensure(chunk * ri_sq);
  ctx->d_aot_in.ensure(chunk * ri_sq);
  ctx->record_peak(true);

  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_ri.data(), ao_ri * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_ri jk rev");
  check_cuda(cudaMemsetAsync(ctx->d_accum.data(), 0, ao_ri * sizeof(double), ctx->stream),
             "memset bar_c_ri");

  const int nao_i = checked_int(n_ri_ao, "nao");
  const int nri_i = checked_int(n_ri, "nri");
  const auto s_ao = static_cast<generativeqc_tensor::I>(ao_sq);
  const auto s_aori = static_cast<generativeqc_tensor::I>(ao_ri);
  const auto s_ri = static_cast<generativeqc_tensor::I>(ri_sq);

  std::vector<double> host_in_chunk, host_out_chunk;
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < row_count; off += chunk) {
    const std::size_t cur = std::min(chunk, row_count - off);
    const int cur_i = checked_int(cur, "chunk");
    const bool full_tile = (off == 0 && cur == row_count);
    const double* src_ptr = ao_3c.data();
    std::size_t src_stride = row_count;
    if (!full_tile) {
      host_in_chunk.resize(ao_sq * cur);
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(ao_3c.data() + mn * row_count + off, cur, host_in_chunk.data() + mn * cur);
      }
      src_ptr = host_in_chunk.data();
      src_stride = cur;
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), src_ptr, ao_sq * cur * sizeof(double),
                               cudaMemcpyHostToDevice, ctx->stream),
               "H2D ao_3c jk rev");
    check_cuda(
        cudaMemcpyAsync(ctx->d_aot_in.data(), bar_raw_jk_all.data() + (row_begin + off) * ri_sq,
                        cur * ri_sq * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
        "H2D bar_raw_jk");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int g_ao = checked_int((cur * ao_sq + kBlock - 1) / kBlock, "g_ao");
    const int g_ri = checked_int((cur * ri_sq + kBlock - 1) / kBlock, "g_ri");
    const int g_acc = checked_int((ao_ri + kBlock - 1) / kBlock, "g_acc");

    k_unpack_ao3c_to_batch<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), ao_sq, src_stride, 0, cur);
    k_sym_add_batch<<<g_ri, kBlock, 0, ctx->stream>>>(ctx->d_aot_in.data(), ctx->d_out.data(), cur,
                                                      n_ri);
    // ao_c[p] = A[p] * C_ri
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nao_i,
                              ctx->d_batch_ao.data(), ctx->d_c1.data(), ctx->d_tmp1.data(), s_ao, 0,
                              s_aori, cur_i, 1.0, 0.0);
    // tmp2[p] = ao_c[p] * bar_sym[p]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nri_i, ctx->d_tmp1.data(),
                              ctx->d_out.data(), ctx->d_tmp2.data(), s_aori, s_ri, s_aori, cur_i,
                              1.0, 0.0);
    k_reduce_batch_sum<<<g_acc, kBlock, 0, ctx->stream>>>(ctx->d_tmp2.data(), ctx->d_accum.data(),
                                                          cur, ao_ri);
    // tmp1[p] = C_ri * bm[p]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nri_i, ctx->d_c1.data(),
                              ctx->d_aot_in.data(), ctx->d_tmp1.data(), 0, s_ri, s_aori, cur_i, 1.0,
                              0.0);
    // batch_ao[p] = tmp1[p] * C_ri^T
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'T', nao_i, nao_i, nri_i, ctx->d_tmp1.data(),
                              ctx->d_c1.data(), ctx->d_batch_ao.data(), s_aori, 0, s_ao, cur_i, 1.0,
                              0.0);
    k_pack_batch_to_ao3c<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_batch_ao.data(), ctx->d_raw_ao.data(), ao_sq, cur, 0, cur, false);
    check_cuda(cudaGetLastError(), "pullback_jk_3c_tile_cuda kernels");
    const auto t2 = Clock::now();

    double* dst_ptr = full_tile ? bar_3c_ao_out.data()
                                : (host_out_chunk.resize(ao_sq * cur), host_out_chunk.data());
    check_cuda(cudaMemcpyAsync(dst_ptr, ctx->d_raw_ao.data(), ao_sq * cur * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx->stream),
               "D2H bar_3c_ao jk");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync pullback_jk_3c_tile");
    const auto t4 = Clock::now();

    if (!full_tile) {
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(host_out_chunk.data() + mn * cur, cur,
                    bar_3c_ao_out.data() + mn * row_count + off);
      }
    }
    ++ctx->rev_tel.batches;
    ctx->rev_tel.kernels += 8;
    ctx->rev_tel.flops +=
        2 * cur * (n_ri_ao * n_ri * n_ri_ao + 2 * n_ri_ao * n_ri * n_ri + n_ri_ao * n_ri_ao * n_ri);
    ctx->rev_tel.h2d_bytes += (ao_sq + ri_sq) * cur * sizeof(double);
    ctx->rev_tel.d2h_bytes += ao_sq * cur * sizeof(double);
    ++ctx->rev_tel.sync_count;
    ctx->rev_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->rev_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->rev_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->rev_tel.sync_sec += elapsed_sec(t3, t4);
  }

  std::vector<double> host_accum(ao_ri, 0.0);
  UnwindStreamDrainGuard accum_dma_drain(ctx->stream);
  check_cuda(cudaMemcpyAsync(host_accum.data(), ctx->d_accum.data(), ao_ri * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H bar_c_ri jk");
  check_cuda(cudaStreamSynchronize(ctx->stream), "sync bar_c_ri jk");
  for (std::size_t k = 0; k < ao_ri; ++k) bar_c_ri_inout[k] += host_accum[k];
  ctx->rev_tel.d2h_bytes += ao_ri * sizeof(double);
  ++ctx->rev_tel.sync_count;
}

void pullback_occ_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                               const std::vector<double>& bar_t_occ, std::size_t row_begin,
                               std::size_t row_count, std::size_t n_ri_ao, std::size_t n_occ,
                               std::size_t n_ri, const std::vector<double>& c_occ_ri,
                               const std::vector<double>& c_ri, std::vector<double>& bar_c_ri_inout,
                               std::vector<double>& bar_3c_ao_out) {
  const std::size_t ao_sq = n_ri_ao * n_ri_ao;
  const std::size_t ao_occ = n_ri_ao * n_occ;
  const std::size_t ao_ri = n_ri_ao * n_ri;
  const std::size_t occ_ri = n_occ * n_ri;
  bar_3c_ao_out.assign(ao_sq * row_count, 0.0);
  if (row_count == 0 || n_ri_ao == 0 || n_occ == 0 || n_ri == 0) return;

  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t fixed_bytes = (2 * ao_ri + 2 * ao_occ) * sizeof(double);
  const std::size_t bytes_per_aux = (2 * ao_sq + 2 * ao_ri + occ_ri) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, row_count, fixed_bytes, bytes_per_aux, "pullback_occ_3c_tile");

  ctx->d_c1.ensure(ao_occ);
  ctx->d_c2.ensure(ao_ri);
  ctx->d_accum.ensure(ao_ri + ao_occ);
  ctx->d_raw_ao.ensure(chunk * ao_sq);
  ctx->d_batch_ao.ensure(chunk * ao_sq);
  ctx->d_tmp1.ensure(chunk * ao_ri);
  ctx->d_tmp2.ensure(chunk * ao_ri);
  ctx->d_aot_in.ensure(chunk * occ_ri);
  ctx->record_peak(true);

  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_occ_ri.data(), ao_occ * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_occ_ri rev");
  check_cuda(cudaMemcpyAsync(ctx->d_c2.data(), c_ri.data(), ao_ri * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_ri occ rev");
  check_cuda(
      cudaMemsetAsync(ctx->d_accum.data(), 0, (ao_ri + ao_occ) * sizeof(double), ctx->stream),
      "memset bar_c_ri+occ");

  const int nao_i = checked_int(n_ri_ao, "nao");
  const int nocc_i = checked_int(n_occ, "nocc");
  const int nri_i = checked_int(n_ri, "nri");
  const auto s_ao = static_cast<generativeqc_tensor::I>(ao_sq);
  const auto s_aoocc = static_cast<generativeqc_tensor::I>(ao_occ);
  const auto s_aori = static_cast<generativeqc_tensor::I>(ao_ri);
  const auto s_occri = static_cast<generativeqc_tensor::I>(occ_ri);

  double* d_acc_ri = ctx->d_accum.data();
  double* d_acc_occ = ctx->d_accum.data() + ao_ri;

  std::vector<double> host_in_chunk, host_out_chunk;
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < row_count; off += chunk) {
    const std::size_t cur = std::min(chunk, row_count - off);
    const int cur_i = checked_int(cur, "chunk");
    const bool full_tile = (off == 0 && cur == row_count);
    const double* src_ptr = ao_3c.data();
    std::size_t src_stride = row_count;
    if (!full_tile) {
      host_in_chunk.resize(ao_sq * cur);
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(ao_3c.data() + mn * row_count + off, cur, host_in_chunk.data() + mn * cur);
      }
      src_ptr = host_in_chunk.data();
      src_stride = cur;
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), src_ptr, ao_sq * cur * sizeof(double),
                               cudaMemcpyHostToDevice, ctx->stream),
               "H2D ao_3c occ rev");
    check_cuda(cudaMemcpyAsync(ctx->d_aot_in.data(), bar_t_occ.data() + (row_begin + off) * occ_ri,
                               cur * occ_ri * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
               "H2D bar_t_occ");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int g_ao = checked_int((cur * ao_sq + kBlock - 1) / kBlock, "g_ao");
    const int g_ri = checked_int((ao_ri + kBlock - 1) / kBlock, "g_ri");
    const int g_occ = checked_int((ao_occ + kBlock - 1) / kBlock, "g_occ");

    k_unpack_ao3c_to_batch<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), ao_sq, src_stride, 0, cur);

    // 1. bar_c_occ += sum_p A[p] * C_ri * bt[p]^T
    //    tmp1[p] = A[p] * C_ri [n_ao, n_ri], tmp2[p] = tmp1[p] * bt[p]^T [n_ao, n_occ]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nao_i,
                              ctx->d_batch_ao.data(), ctx->d_c2.data(), ctx->d_tmp1.data(), s_ao, 0,
                              s_aori, cur_i, 1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'T', nao_i, nocc_i, nri_i,
                              ctx->d_tmp1.data(), ctx->d_aot_in.data(), ctx->d_tmp2.data(), s_aori,
                              s_occri, s_aoocc, cur_i, 1.0, 0.0);
    k_reduce_batch_sum<<<g_occ, kBlock, 0, ctx->stream>>>(ctx->d_tmp2.data(), d_acc_occ, cur,
                                                          ao_occ);

    // 2. bar_c_ri += sum_p A[p] * C_occ_ri * bt[p]
    //    tmp2[p] = A[p] * C_occ_ri [n_ao, n_occ], tmp1[p] = tmp2[p] * bt[p] [n_ao, n_ri]
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nocc_i, nao_i,
                              ctx->d_batch_ao.data(), ctx->d_c1.data(), ctx->d_tmp2.data(), s_ao, 0,
                              s_aoocc, cur_i, 1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nocc_i,
                              ctx->d_tmp2.data(), ctx->d_aot_in.data(), ctx->d_tmp1.data(), s_aoocc,
                              s_occri, s_aori, cur_i, 1.0, 0.0);
    k_reduce_batch_sum<<<g_ri, kBlock, 0, ctx->stream>>>(ctx->d_tmp1.data(), d_acc_ri, cur, ao_ri);

    // 3. bar_ao[p] = C_occ_ri * bt[p] * C_ri^T
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nao_i, nri_i, nocc_i, ctx->d_c1.data(),
                              ctx->d_aot_in.data(), ctx->d_tmp1.data(), 0, s_occri, s_aori, cur_i,
                              1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'T', nao_i, nao_i, nri_i, ctx->d_tmp1.data(),
                              ctx->d_c2.data(), ctx->d_batch_ao.data(), s_aori, 0, s_ao, cur_i, 1.0,
                              0.0);
    k_pack_batch_to_ao3c<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_batch_ao.data(), ctx->d_raw_ao.data(), ao_sq, cur, 0, cur, false);
    check_cuda(cudaGetLastError(), "pullback_occ_3c_tile_cuda kernels");
    const auto t2 = Clock::now();

    double* dst_ptr = full_tile ? bar_3c_ao_out.data()
                                : (host_out_chunk.resize(ao_sq * cur), host_out_chunk.data());
    check_cuda(cudaMemcpyAsync(dst_ptr, ctx->d_raw_ao.data(), ao_sq * cur * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx->stream),
               "D2H bar_3c_ao occ");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync pullback_occ_3c_tile");
    const auto t4 = Clock::now();

    if (!full_tile) {
      for (std::size_t mn = 0; mn < ao_sq; ++mn) {
        std::copy_n(host_out_chunk.data() + mn * cur, cur,
                    bar_3c_ao_out.data() + mn * row_count + off);
      }
    }
    ++ctx->rev_tel.batches;
    ctx->rev_tel.kernels += 10;
    ctx->rev_tel.flops +=
        2 * cur *
        (n_ri_ao * n_ri * n_ri_ao + n_ri_ao * n_occ * n_ri + n_ri_ao * n_occ * n_ri_ao +
         n_ri_ao * n_ri * n_occ + n_ri_ao * n_ri * n_occ + n_ri_ao * n_ri_ao * n_ri);
    ctx->rev_tel.h2d_bytes += (ao_sq + occ_ri) * cur * sizeof(double);
    ctx->rev_tel.d2h_bytes += ao_sq * cur * sizeof(double);
    ++ctx->rev_tel.sync_count;
    ctx->rev_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->rev_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->rev_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->rev_tel.sync_sec += elapsed_sec(t3, t4);
  }

  std::vector<double> host_accum(ao_ri + ao_occ, 0.0);
  UnwindStreamDrainGuard accum_dma_drain(ctx->stream);
  check_cuda(
      cudaMemcpyAsync(host_accum.data(), ctx->d_accum.data(), (ao_ri + ao_occ) * sizeof(double),
                      cudaMemcpyDeviceToHost, ctx->stream),
      "D2H bar_c_ri+occ");
  check_cuda(cudaStreamSynchronize(ctx->stream), "sync bar_c_ri+occ");
  for (std::size_t k = 0; k < ao_ri; ++k) bar_c_ri_inout[k] += host_accum[k];
  const double* occ_acc = host_accum.data() + ao_ri;
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      bar_c_ri_inout[mu * n_ri + i] += occ_acc[mu * n_occ + i];
    }
  }
  ctx->rev_tel.d2h_bytes += (ao_ri + ao_occ) * sizeof(double);
  ++ctx->rev_tel.sync_count;
}

void pullback_obs_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                               const std::vector<double>& bar_raw_obs_total, std::size_t row_begin,
                               std::size_t row_count, std::size_t n_ri_ao, std::size_t n_obs_ao,
                               std::size_t n_mo_obs, const std::vector<double>& c_obs,
                               std::size_t n_ri, std::vector<double>& bar_c_ri_inout,
                               std::vector<double>& bar_3c_ao_inout) {
  if (row_count == 0 || n_obs_ao == 0 || n_mo_obs == 0) return;
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t obs_sq = n_obs_ao * n_obs_ao;
  const std::size_t obs_mo = n_obs_ao * n_mo_obs;
  const std::size_t mo_sq = n_mo_obs * n_mo_obs;
  const std::size_t fixed_bytes = 2 * obs_mo * sizeof(double);
  const std::size_t bytes_per_aux = (2 * obs_sq + 2 * mo_sq + 2 * obs_mo) * sizeof(double);
  const std::size_t chunk =
      compute_chunk_size(ctx, row_count, fixed_bytes, bytes_per_aux, "pullback_obs_3c_tile");

  ctx->d_c1.ensure(obs_mo);
  ctx->d_accum.ensure(obs_mo);
  ctx->d_raw_ao.ensure(chunk * obs_sq);
  ctx->d_batch_ao.ensure(chunk * obs_sq);
  ctx->d_tmp1.ensure(chunk * obs_mo);
  ctx->d_tmp2.ensure(chunk * obs_mo);
  ctx->d_out.ensure(chunk * mo_sq);
  ctx->d_aot_in.ensure(chunk * mo_sq);
  ctx->record_peak(true);

  check_cuda(cudaMemcpyAsync(ctx->d_c1.data(), c_obs.data(), obs_mo * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D c_obs rev");
  check_cuda(cudaMemsetAsync(ctx->d_accum.data(), 0, obs_mo * sizeof(double), ctx->stream),
             "memset bar_c_obs");

  const int nobs_i = checked_int(n_obs_ao, "nobs");
  const int nmo_i = checked_int(n_mo_obs, "nmo");
  const auto s_obs = static_cast<generativeqc_tensor::I>(obs_sq);
  const auto s_obsmo = static_cast<generativeqc_tensor::I>(obs_mo);
  const auto s_mo = static_cast<generativeqc_tensor::I>(mo_sq);

  std::vector<double> host_in(chunk * obs_sq, 0.0);
  std::vector<double> host_out(chunk * obs_sq, 0.0);
  UnwindStreamDrainGuard host_dma_drain(ctx->stream);
  for (std::size_t off = 0; off < row_count; off += chunk) {
    const std::size_t cur = std::min(chunk, row_count - off);
    const int cur_i = checked_int(cur, "chunk");
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        std::copy_n(ao_3c.data() + (mu * n_ri_ao + nu) * row_count + off, cur,
                    host_in.data() + (mu * n_obs_ao + nu) * cur);
      }
    }

    const auto t0 = Clock::now();
    check_cuda(cudaMemcpyAsync(ctx->d_raw_ao.data(), host_in.data(), obs_sq * cur * sizeof(double),
                               cudaMemcpyHostToDevice, ctx->stream),
               "H2D obs ao rev");
    check_cuda(
        cudaMemcpyAsync(ctx->d_aot_in.data(), bar_raw_obs_total.data() + (row_begin + off) * mo_sq,
                        cur * mo_sq * sizeof(double), cudaMemcpyHostToDevice, ctx->stream),
        "H2D bar_raw_obs");
    const auto t1 = Clock::now();

    constexpr int kBlock = 256;
    const int g_ao = checked_int((cur * obs_sq + kBlock - 1) / kBlock, "g_ao");
    const int g_mo = checked_int((cur * mo_sq + kBlock - 1) / kBlock, "g_mo");
    const int g_acc = checked_int((obs_mo + kBlock - 1) / kBlock, "g_acc");

    k_unpack_ao3c_to_batch<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_raw_ao.data(), ctx->d_batch_ao.data(), obs_sq, cur, 0, cur);
    k_sym_add_batch<<<g_mo, kBlock, 0, ctx->stream>>>(ctx->d_aot_in.data(), ctx->d_out.data(), cur,
                                                      n_mo_obs);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nobs_i, nmo_i, nobs_i,
                              ctx->d_batch_ao.data(), ctx->d_c1.data(), ctx->d_tmp1.data(), s_obs,
                              0, s_obsmo, cur_i, 1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nobs_i, nmo_i, nmo_i,
                              ctx->d_tmp1.data(), ctx->d_out.data(), ctx->d_tmp2.data(), s_obsmo,
                              s_mo, s_obsmo, cur_i, 1.0, 0.0);
    k_reduce_batch_sum<<<g_acc, kBlock, 0, ctx->stream>>>(ctx->d_tmp2.data(), ctx->d_accum.data(),
                                                          cur, obs_mo);

    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', nobs_i, nmo_i, nmo_i, ctx->d_c1.data(),
                              ctx->d_aot_in.data(), ctx->d_tmp1.data(), 0, s_mo, s_obsmo, cur_i,
                              1.0, 0.0);
    generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'T', nobs_i, nobs_i, nmo_i,
                              ctx->d_tmp1.data(), ctx->d_c1.data(), ctx->d_batch_ao.data(), s_obsmo,
                              0, s_obs, cur_i, 1.0, 0.0);
    k_pack_batch_to_ao3c<<<g_ao, kBlock, 0, ctx->stream>>>(
        ctx->d_batch_ao.data(), ctx->d_raw_ao.data(), obs_sq, cur, 0, cur, false);
    check_cuda(cudaGetLastError(), "pullback_obs_3c_tile_cuda kernels");
    const auto t2 = Clock::now();

    check_cuda(cudaMemcpyAsync(host_out.data(), ctx->d_raw_ao.data(), obs_sq * cur * sizeof(double),
                               cudaMemcpyDeviceToHost, ctx->stream),
               "D2H bar_ao_obs");
    const auto t3 = Clock::now();
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync pullback_obs_3c_tile");
    const auto t4 = Clock::now();

    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        double* dst = bar_3c_ao_inout.data() + (mu * n_ri_ao + nu) * row_count + off;
        const double* src = host_out.data() + (mu * n_obs_ao + nu) * cur;
        for (std::size_t la = 0; la < cur; ++la) dst[la] += src[la];
      }
    }
    ++ctx->rev_tel.batches;
    ctx->rev_tel.kernels += 8;
    ctx->rev_tel.flops += 2 * cur *
                          (n_obs_ao * n_mo_obs * n_obs_ao + 2 * n_obs_ao * n_mo_obs * n_mo_obs +
                           n_obs_ao * n_obs_ao * n_mo_obs);
    ctx->rev_tel.h2d_bytes += (obs_sq + mo_sq) * cur * sizeof(double);
    ctx->rev_tel.d2h_bytes += obs_sq * cur * sizeof(double);
    ++ctx->rev_tel.sync_count;
    ctx->rev_tel.h2d_sec += elapsed_sec(t0, t1);
    ctx->rev_tel.kernel_sec += elapsed_sec(t1, t2);
    ctx->rev_tel.d2h_sec += elapsed_sec(t2, t3);
    ctx->rev_tel.sync_sec += elapsed_sec(t3, t4);
  }

  std::vector<double> host_acc(obs_mo, 0.0);
  UnwindStreamDrainGuard acc_dma_drain(ctx->stream);
  check_cuda(cudaMemcpyAsync(host_acc.data(), ctx->d_accum.data(), obs_mo * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H bar_c_obs");
  check_cuda(cudaStreamSynchronize(ctx->stream), "sync bar_c_obs");
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t p = 0; p < n_mo_obs; ++p) {
      bar_c_ri_inout[mu * n_ri + p] += host_acc[mu * n_mo_obs + p];
    }
  }
  ctx->rev_tel.d2h_bytes += obs_mo * sizeof(double);
  ++ctx->rev_tel.sync_count;
}

bool prepare_rhf_fock_response_cuda(MolF12CudaContext* ctx, const std::vector<double>& b_mo,
                                    std::size_t naux, std::size_t n_mo) {
  if (ctx == nullptr || naux == 0 || n_mo == 0) return false;
  if (ctx->cphf_naux == naux && ctx->cphf_nmo == n_mo &&
      ctx->d_cphf_bmo.size() == naux * n_mo * n_mo) {
    return true;
  }
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t mm = n_mo * n_mo;
  const std::size_t amm = naux * mm;
  const std::size_t need_bytes = (4 * amm + 2 * mm + naux) * sizeof(double);
  if (ctx->budget_bytes > 0) {
    if (need_bytes + ctx->d_nonfinite.capacity_bytes() > ctx->budget_bytes) return false;
    check_cuda(cudaStreamSynchronize(ctx->stream), "sync cphf prep");
    ctx->release_scratch();
    ctx->release_cphf();
    if (ctx->allocated_bytes() + need_bytes > ctx->budget_bytes) return false;
  }

  ctx->d_cphf_bmo.ensure(amm);
  ctx->d_cphf_bmo_t.ensure(amm);
  ctx->d_cphf_p.ensure(mm);
  ctx->d_cphf_aux.ensure(naux);
  ctx->d_cphf_bp.ensure(amm);
  ctx->d_cphf_bp_t.ensure(amm);
  ctx->d_cphf_g.ensure(mm);
  ctx->record_peak(true);

  const auto t0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_cphf_bmo.data(), b_mo.data(), amm * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D cphf b_mo");
  constexpr int kBlock = 256;
  const int grid = checked_int((amm + kBlock - 1) / kBlock, "cphf trans grid");
  k_transpose_amm_to_mam<<<grid, kBlock, 0, ctx->stream>>>(ctx->d_cphf_bmo.data(),
                                                           ctx->d_cphf_bmo_t.data(), naux, n_mo);
  check_cuda(cudaGetLastError(), "k_transpose_amm_to_mam(b_mo)");
  ctx->cphf_naux = naux;
  ctx->cphf_nmo = n_mo;
  ctx->rev_tel.h2d_bytes += amm * sizeof(double);
  ctx->rev_tel.h2d_sec += elapsed_sec(t0, Clock::now());
  ++ctx->rev_tel.kernels;
  return true;
}

std::vector<double> apply_rhf_fock_response_mo_cuda(MolF12CudaContext* ctx,
                                                    const std::vector<double>& p_mo,
                                                    std::size_t naux, std::size_t n_mo) {
  auto cuda_throw = [](cudaError_t err) { check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);

  const std::size_t mm = n_mo * n_mo;
  const std::size_t amm = naux * mm;
  const int naux_i = checked_int(naux, "naux");
  const int nmo_i = checked_int(n_mo, "n_mo");
  const int mm_i = checked_int(mm, "mm");
  const int am_i = checked_int(naux * n_mo, "naux*n_mo");

  const auto t0 = Clock::now();
  check_cuda(cudaMemcpyAsync(ctx->d_cphf_p.data(), p_mo.data(), mm * sizeof(double),
                             cudaMemcpyHostToDevice, ctx->stream),
             "H2D cphf p_mo");
  const auto t1 = Clock::now();

  // 1. Coulomb: aux_v = 2 * B_mo * p_mo  ([naux, mm] * [mm, 1]), g = B_mo^T * aux_v.
  generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', naux_i, 1, mm_i, ctx->d_cphf_bmo.data(),
                            ctx->d_cphf_p.data(), ctx->d_cphf_aux.data(), 0, 0, 0, 1, 2.0, 0.0);
  generativeqc_tensor::gemm(ctx->blas.handle(), 'T', 'N', mm_i, 1, naux_i, ctx->d_cphf_bmo.data(),
                            ctx->d_cphf_aux.data(), ctx->d_cphf_g.data(), 0, 0, 0, 1, 1.0, 0.0);

  // 2. Exchange: X[a, p, k] = sum_r B[a, p, r] * P[r, k]  (single DGEMM [naux*n_mo, n_mo] * [n_mo,
  // n_mo])
  //    Transpose X -> X_t[p, a, k], then g -= X_t * B_t^T  (single DGEMM [n_mo, n_mo, naux*n_mo]).
  generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'N', am_i, nmo_i, nmo_i,
                            ctx->d_cphf_bmo.data(), ctx->d_cphf_p.data(), ctx->d_cphf_bp.data(), 0,
                            0, 0, 1, 1.0, 0.0);
  // End RHF Coulomb and exchange half-contraction.
  constexpr int kBlock = 256;
  const int grid = checked_int((amm + kBlock - 1) / kBlock, "cphf x trans");
  k_transpose_amm_to_mam<<<grid, kBlock, 0, ctx->stream>>>(ctx->d_cphf_bp.data(),
                                                           ctx->d_cphf_bp_t.data(), naux, n_mo);
  check_cuda(cudaGetLastError(), "k_transpose_amm_to_mam(bp)");
  // 2b. Exchange final contraction: g -= X_t * B_t^T.
  generativeqc_tensor::gemm(ctx->blas.handle(), 'N', 'T', nmo_i, nmo_i, am_i,
                            ctx->d_cphf_bp_t.data(), ctx->d_cphf_bmo_t.data(), ctx->d_cphf_g.data(),
                            0, 0, 0, 1, -1.0, 1.0);
  // End RHF Coulomb/exchange response composition.
  const auto t2 = Clock::now();

  std::vector<double> g_mo(mm, 0.0);
  check_cuda(cudaMemcpyAsync(g_mo.data(), ctx->d_cphf_g.data(), mm * sizeof(double),
                             cudaMemcpyDeviceToHost, ctx->stream),
             "D2H cphf g_mo");
  const auto t3 = Clock::now();
  check_cuda(cudaStreamSynchronize(ctx->stream), "sync cphf fock resp");
  const auto t4 = Clock::now();

  ++ctx->rev_tel.batches;
  ctx->rev_tel.kernels += 5;
  ctx->rev_tel.flops += 4 * naux * mm + 4 * naux * n_mo * n_mo * n_mo;
  ctx->rev_tel.h2d_bytes += mm * sizeof(double);
  ctx->rev_tel.d2h_bytes += mm * sizeof(double);
  ++ctx->rev_tel.sync_count;
  ctx->rev_tel.h2d_sec += elapsed_sec(t0, t1);
  ctx->rev_tel.kernel_sec += elapsed_sec(t1, t2);
  ctx->rev_tel.d2h_sec += elapsed_sec(t2, t3);
  ctx->rev_tel.sync_sec += elapsed_sec(t3, t4);
  return g_mo;
}

}  // namespace generativeqc::f12::cuda_ops

namespace generativeqc::local_cc::cuda_ops {

void run_pair_local_mp2_f12_forward_batch_cuda(f12::cuda_ops::MolF12CudaContext* ctx,
                                               const std::vector<PairLocalMp2F12ForwardItem>& items,
                                               std::size_t& work_acc) {
  if (items.empty()) return;
  auto cuda_throw = [](cudaError_t err) { f12::cuda_ops::check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  f12::cuda_ops::UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  namespace pair_cuda = generativeqc::f12::mp2_pair_cuda_generated;

  const std::size_t budget = ctx->budget_bytes;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const std::size_t rv_sq = it.rv * it.rv;
      const std::size_t ar =
          it.diagonal ? pair_cuda::mp2_f12_diag_arena_elements(it.ro, it.rv, it.rc, it.m_fit)
                      : pair_cuda::mp2_f12_offdiag_arena_elements(it.ro, it.rv, it.rc, it.m_fit);
      // Diag: fock, exch, 6*m_ri, 4*m_sq, select_i; Offdiag: fock, exch, 11*m_ri, 4*m_sq, 2*ro.
      const std::size_t in_e =
          2 * ri_sq + (it.diagonal ? 6 : 11) * m_ri + 4 * m_sq + (it.diagonal ? 1 : 2) * it.ro;
      const std::size_t out_e = 1 + 3 * rv_sq;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      const std::size_t limit = (budget > 0) ? budget : (256ULL << 20);
      const std::size_t fixed_bytes =
          ctx->blas.workspace_bytes() + ctx->d_nonfinite.capacity_bytes();
      if (cand_bytes + fixed_bytes > limit) {
        if (chunk_in == 0) {
          if (budget > 0) {
            ctx->check_budget(cand_bytes, "pair_local_mp2_f12_forward item");
          }
          // Unbounded mode: allow a single large pair to exceed the automatic 256 MiB chunk target
          // rather than returning with unwritten outputs.
          chunk_in += in_e;
          chunk_out += out_e;
          max_arena = cand_arena;
          ++end;
        }
        break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      throw std::runtime_error(
          "run_pair_local_mp2_f12_forward_batch_cuda: empty chunk (device budget exceeded)");
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    f12::cuda_ops::UnwindStreamDrainGuard host_dma_drain(ctx->stream);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const std::size_t rv_sq = it.rv * it.rv;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      auto push = [&](const double* src, std::size_t n) {
        std::copy_n(src, n, host_in.data() + ci);
        ci += n;
      };
      push(it.fock, ri_sq);
      push(it.exchange, ri_sq);
      push(it.fit_i, m_ri);
      if (!it.diagonal) push(it.fit_j, m_ri);
      if (it.diagonal) {
        push(it.raw_coul_i, m_ri);
      } else {
        push(it.raw_coul_j, m_ri);
      }
      push(it.raw_f12_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_j, m_ri);
      push(it.raw_f12_sq_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_sq_j, m_ri);
      push(it.raw_f12_over_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_over_j, m_ri);
      push(it.raw_comm_i, m_ri);
      if (!it.diagonal) push(it.raw_comm_j, m_ri);
      push(it.metric_f12, m_sq);
      push(it.metric_f12_sq, m_sq);
      push(it.metric_f12_over, m_sq);
      push(it.metric_comm, m_sq);
      push(it.select_i, it.ro);
      if (!it.diagonal) push(it.select_j, it.ro);
      co += 1 + 3 * rv_sq;
    }

    ctx->check_budget((chunk_in + chunk_out + max_arena) * sizeof(double),
                      "pair_local_mp2_f12_forward chunk");
    ctx->d_aot_in.ensure(chunk_in);
    ctx->d_aot_out.ensure(chunk_out);
    ctx->d_aot_arena.ensure(max_arena);
    ctx->record_peak(false);

    const auto t0 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::check_cuda(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), ctx->stream),
                              "memset nf");
    f12::cuda_ops::check_cuda(
        cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                        cudaMemcpyHostToDevice, ctx->stream),
        "H2D pair_local_mp2_f12");
    const auto t1 = f12::cuda_ops::Clock::now();

    std::size_t chunk_work = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const std::size_t rv_sq = it.rv * it.rv;
      const double* p = ctx->d_aot_in.data() + in_off[k - pos];
      auto next = [&](std::size_t n) -> const double* {
        const double* r = p;
        p += n;
        return r;
      };
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      if (it.diagonal) {
        pair_cuda::mp2_f12_diag_Inputs din{};
        din.fock = next(ri_sq);
        din.exchange = next(ri_sq);
        din.fit_i = next(m_ri);
        din.raw_coulomb_i = next(m_ri);
        din.raw_f12_i = next(m_ri);
        din.raw_f12_squared_i = next(m_ri);
        din.raw_f12_over_coulomb_i = next(m_ri);
        din.raw_double_commutator_i = next(m_ri);
        din.metric_f12 = next(m_sq);
        din.metric_f12_squared = next(m_sq);
        din.metric_f12_over_coulomb = next(m_sq);
        din.metric_double_commutator = next(m_sq);
        din.select_i = next(it.ro);
        const auto dout = pair_cuda::run_mp2_f12_diag_cuda(
            it.ro, it.rv, it.rc, it.m_fit, din, ctx->d_aot_arena.data(), max_arena,
            ctx->blas.handle(), ctx->stream, ctx->d_nonfinite.data());
        f12::cuda_ops::check_cuda(cudaMemcpyAsync(d_dst, dout.pair_energy, sizeof(double),
                                                  cudaMemcpyDeviceToDevice, ctx->stream),
                                  "D2D diag e");
        f12::cuda_ops::check_cuda(cudaMemcpyAsync(d_dst + 1, dout.g, rv_sq * sizeof(double),
                                                  cudaMemcpyDeviceToDevice, ctx->stream),
                                  "D2D diag g");
        f12::cuda_ops::check_cuda(
            cudaMemcpyAsync(d_dst + 1 + rv_sq, dout.c_direct, rv_sq * sizeof(double),
                            cudaMemcpyDeviceToDevice, ctx->stream),
            "D2D diag c");
        f12::cuda_ops::check_cuda(
            cudaMemcpyAsync(d_dst + 1 + 2 * rv_sq, dout.inverse_gap, rv_sq * sizeof(double),
                            cudaMemcpyDeviceToDevice, ctx->stream),
            "D2D diag invg");
        chunk_work += pair_cuda::mp2_f12_diag_contraction_work(it.ro, it.rv, it.rc, it.m_fit);
      } else {
        pair_cuda::mp2_f12_offdiag_Inputs oin{};
        oin.fock = next(ri_sq);
        oin.exchange = next(ri_sq);
        oin.fit_i = next(m_ri);
        oin.fit_j = next(m_ri);
        oin.raw_coulomb_j = next(m_ri);
        oin.raw_f12_i = next(m_ri);
        oin.raw_f12_j = next(m_ri);
        oin.raw_f12_squared_i = next(m_ri);
        oin.raw_f12_squared_j = next(m_ri);
        oin.raw_f12_over_coulomb_i = next(m_ri);
        oin.raw_f12_over_coulomb_j = next(m_ri);
        oin.raw_double_commutator_i = next(m_ri);
        oin.raw_double_commutator_j = next(m_ri);
        oin.metric_f12 = next(m_sq);
        oin.metric_f12_squared = next(m_sq);
        oin.metric_f12_over_coulomb = next(m_sq);
        oin.metric_double_commutator = next(m_sq);
        oin.select_i = next(it.ro);
        oin.select_j = next(it.ro);
        const auto oout = pair_cuda::run_mp2_f12_offdiag_cuda(
            it.ro, it.rv, it.rc, it.m_fit, oin, ctx->d_aot_arena.data(), max_arena,
            ctx->blas.handle(), ctx->stream, ctx->d_nonfinite.data());
        f12::cuda_ops::check_cuda(cudaMemcpyAsync(d_dst, oout.pair_energy, sizeof(double),
                                                  cudaMemcpyDeviceToDevice, ctx->stream),
                                  "D2D offdiag e");
        f12::cuda_ops::check_cuda(cudaMemcpyAsync(d_dst + 1, oout.g, rv_sq * sizeof(double),
                                                  cudaMemcpyDeviceToDevice, ctx->stream),
                                  "D2D offdiag g");
        f12::cuda_ops::check_cuda(
            cudaMemcpyAsync(d_dst + 1 + rv_sq, oout.c_direct, rv_sq * sizeof(double),
                            cudaMemcpyDeviceToDevice, ctx->stream),
            "D2D offdiag c");
        f12::cuda_ops::check_cuda(
            cudaMemcpyAsync(d_dst + 1 + 2 * rv_sq, oout.inverse_gap, rv_sq * sizeof(double),
                            cudaMemcpyDeviceToDevice, ctx->stream),
            "D2D offdiag invg");
        chunk_work += pair_cuda::mp2_f12_offdiag_contraction_work(it.ro, it.rv, it.rc, it.m_fit);
      }
    }
    const auto t2 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::check_cuda(
        cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(), chunk_out * sizeof(double),
                        cudaMemcpyDeviceToHost, ctx->stream),
        "D2H pair_local_mp2_f12");
    const auto t3 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::verify_nonfinite(ctx, false, "pair_local_mp2_f12_forward_batch_cuda");

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t rv_sq = it.rv * it.rv;
      const double* src = host_out.data() + out_off[k - pos];
      *it.pair_energy_out = src[0];
      std::copy_n(src + 1, rv_sq, it.g_out);
      std::copy_n(src + 1 + rv_sq, rv_sq, it.c_direct_out);
      std::copy_n(src + 1 + 2 * rv_sq, rv_sq, it.inverse_gap_out);
    }

    work_acc += chunk_work;
    ++ctx->fwd_tel.batches;
    ctx->fwd_tel.kernels += (end - pos);
    ctx->fwd_tel.flops += chunk_work;
    ctx->fwd_tel.h2d_bytes += chunk_in * sizeof(double);
    ctx->fwd_tel.d2h_bytes += chunk_out * sizeof(double);
    ctx->fwd_tel.h2d_sec += f12::cuda_ops::elapsed_sec(t0, t1);
    ctx->fwd_tel.kernel_sec += f12::cuda_ops::elapsed_sec(t1, t2);
    ctx->fwd_tel.d2h_sec += f12::cuda_ops::elapsed_sec(t2, t3);
    pos = end;
  }
}

void run_pair_local_mp2_f12_vjp_batch_cuda(f12::cuda_ops::MolF12CudaContext* ctx,
                                           const std::vector<PairLocalMp2F12VjpItem>& items,
                                           std::size_t& work_acc) {
  if (items.empty()) return;
  auto cuda_throw = [](cudaError_t err) { f12::cuda_ops::check_cuda(err, "CudaDeviceScope"); };
  runtime::CudaDeviceScope scope(ctx->device_id, cuda_throw);
  f12::cuda_ops::UnwindStreamDrainGuard ctx_unwind_drain(ctx->stream);
  namespace pair_cuda = generativeqc::f12::mp2_pair_cuda_generated;

  const std::size_t budget = ctx->budget_bytes;
  std::size_t pos = 0;
  while (pos < items.size()) {
    std::size_t chunk_in = 0, chunk_out = 0, max_arena = 0;
    std::size_t end = pos;
    for (; end < items.size(); ++end) {
      const auto& it = items[end];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const std::size_t ar =
          it.diagonal
              ? pair_cuda::mp2_f12_diag_vjp_arena_elements(it.ro, it.rv, it.rc, it.m_fit)
              : pair_cuda::mp2_f12_offdiag_vjp_arena_elements(it.ro, it.rv, it.rc, it.m_fit);
      const std::size_t in_e =
          1 + 2 * ri_sq + (it.diagonal ? 6 : 11) * m_ri + 4 * m_sq + (it.diagonal ? 1 : 2) * it.ro;
      const std::size_t out_e = 2 * ri_sq + (it.diagonal ? 6 : 11) * m_ri + 4 * m_sq;
      const std::size_t cand_arena = std::max(max_arena, ar);
      const std::size_t cand_bytes =
          (chunk_in + in_e + chunk_out + out_e + cand_arena) * sizeof(double);
      const std::size_t limit = (budget > 0) ? budget : (256ULL << 20);
      const std::size_t fixed_bytes =
          ctx->blas.workspace_bytes() + ctx->d_nonfinite.capacity_bytes();
      if (cand_bytes + fixed_bytes > limit) {
        if (chunk_in == 0) {
          if (budget > 0) {
            ctx->check_budget(cand_bytes, "pair_local_mp2_f12_vjp item");
          }
          // Unbounded mode: allow a single large VJP pair to exceed the automatic 256 MiB chunk
          // target rather than returning with unpopulated output slots.
          chunk_in += in_e;
          chunk_out += out_e;
          max_arena = cand_arena;
          ++end;
        }
        break;
      }
      chunk_in += in_e;
      chunk_out += out_e;
      max_arena = cand_arena;
    }
    if (chunk_in == 0) {
      throw std::runtime_error(
          "run_pair_local_mp2_f12_vjp_batch_cuda: empty chunk (device budget exceeded)");
    }

    std::vector<double> host_in(chunk_in, 0.0), host_out(chunk_out, 0.0);
    f12::cuda_ops::UnwindStreamDrainGuard host_dma_drain(ctx->stream);
    std::vector<std::size_t> in_off(end - pos, 0), out_off(end - pos, 0);
    std::size_t ci = 0, co = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      in_off[k - pos] = ci;
      out_off[k - pos] = co;
      auto push = [&](const double* src, std::size_t n) {
        std::copy_n(src, n, host_in.data() + ci);
        ci += n;
      };
      host_in[ci++] = it.bar_pair_energy;
      push(it.fock, ri_sq);
      push(it.exchange, ri_sq);
      push(it.fit_i, m_ri);
      if (!it.diagonal) push(it.fit_j, m_ri);
      if (it.diagonal) {
        push(it.raw_coul_i, m_ri);
      } else {
        push(it.raw_coul_j, m_ri);
      }
      push(it.raw_f12_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_j, m_ri);
      push(it.raw_f12_sq_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_sq_j, m_ri);
      push(it.raw_f12_over_i, m_ri);
      if (!it.diagonal) push(it.raw_f12_over_j, m_ri);
      push(it.raw_comm_i, m_ri);
      if (!it.diagonal) push(it.raw_comm_j, m_ri);
      push(it.metric_f12, m_sq);
      push(it.metric_f12_sq, m_sq);
      push(it.metric_f12_over, m_sq);
      push(it.metric_comm, m_sq);
      push(it.select_i, it.ro);
      if (!it.diagonal) push(it.select_j, it.ro);
      co += 2 * ri_sq + (it.diagonal ? 6 : 11) * m_ri + 4 * m_sq;
    }

    ctx->check_budget((chunk_in + chunk_out + max_arena) * sizeof(double),
                      "pair_local_mp2_f12_vjp chunk");
    ctx->d_aot_in.ensure(chunk_in);
    ctx->d_aot_out.ensure(chunk_out);
    ctx->d_aot_arena.ensure(max_arena);
    ctx->record_peak(true);

    const auto t0 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::check_cuda(cudaMemsetAsync(ctx->d_nonfinite.data(), 0, sizeof(int), ctx->stream),
                              "memset nf");
    f12::cuda_ops::check_cuda(
        cudaMemcpyAsync(ctx->d_aot_in.data(), host_in.data(), chunk_in * sizeof(double),
                        cudaMemcpyHostToDevice, ctx->stream),
        "H2D pair_local_mp2_f12_vjp");
    const auto t1 = f12::cuda_ops::Clock::now();

    std::size_t chunk_work = 0;
    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const double* p = ctx->d_aot_in.data() + in_off[k - pos];
      auto next = [&](std::size_t n) -> const double* {
        const double* r = p;
        p += n;
        return r;
      };
      double* d_dst = ctx->d_aot_out.data() + out_off[k - pos];
      auto store_d2d = [&](const double* src, std::size_t n) {
        f12::cuda_ops::check_cuda(
            cudaMemcpyAsync(d_dst, src, n * sizeof(double), cudaMemcpyDeviceToDevice, ctx->stream),
            "D2D vjp");
        d_dst += n;
      };
      if (it.diagonal) {
        pair_cuda::mp2_f12_diag_vjp_Inputs dv{};
        dv.bar_pair_energy = next(1);
        dv.fock = next(ri_sq);
        dv.exchange = next(ri_sq);
        dv.fit_i = next(m_ri);
        dv.raw_coulomb_i = next(m_ri);
        dv.raw_f12_i = next(m_ri);
        dv.raw_f12_squared_i = next(m_ri);
        dv.raw_f12_over_coulomb_i = next(m_ri);
        dv.raw_double_commutator_i = next(m_ri);
        dv.metric_f12 = next(m_sq);
        dv.metric_f12_squared = next(m_sq);
        dv.metric_f12_over_coulomb = next(m_sq);
        dv.metric_double_commutator = next(m_sq);
        dv.select_i = next(it.ro);
        const auto dvo = pair_cuda::run_mp2_f12_diag_vjp_cuda(
            it.ro, it.rv, it.rc, it.m_fit, dv, ctx->d_aot_arena.data(), max_arena,
            ctx->blas.handle(), ctx->stream, ctx->d_nonfinite.data());
        store_d2d(dvo.bar_fock, ri_sq);
        store_d2d(dvo.bar_exchange, ri_sq);
        store_d2d(dvo.bar_fit_i, m_ri);
        store_d2d(dvo.bar_raw_coulomb_i, m_ri);
        store_d2d(dvo.bar_raw_f12_i, m_ri);
        store_d2d(dvo.bar_raw_f12_squared_i, m_ri);
        store_d2d(dvo.bar_raw_f12_over_coulomb_i, m_ri);
        store_d2d(dvo.bar_raw_double_commutator_i, m_ri);
        store_d2d(dvo.bar_metric_f12, m_sq);
        store_d2d(dvo.bar_metric_f12_squared, m_sq);
        store_d2d(dvo.bar_metric_f12_over_coulomb, m_sq);
        store_d2d(dvo.bar_metric_double_commutator, m_sq);
        chunk_work += pair_cuda::mp2_f12_diag_vjp_contraction_work(it.ro, it.rv, it.rc, it.m_fit);
      } else {
        pair_cuda::mp2_f12_offdiag_vjp_Inputs ov{};
        ov.bar_pair_energy = next(1);
        ov.fock = next(ri_sq);
        ov.exchange = next(ri_sq);
        ov.fit_i = next(m_ri);
        ov.fit_j = next(m_ri);
        ov.raw_coulomb_j = next(m_ri);
        ov.raw_f12_i = next(m_ri);
        ov.raw_f12_j = next(m_ri);
        ov.raw_f12_squared_i = next(m_ri);
        ov.raw_f12_squared_j = next(m_ri);
        ov.raw_f12_over_coulomb_i = next(m_ri);
        ov.raw_f12_over_coulomb_j = next(m_ri);
        ov.raw_double_commutator_i = next(m_ri);
        ov.raw_double_commutator_j = next(m_ri);
        ov.metric_f12 = next(m_sq);
        ov.metric_f12_squared = next(m_sq);
        ov.metric_f12_over_coulomb = next(m_sq);
        ov.metric_double_commutator = next(m_sq);
        ov.select_i = next(it.ro);
        ov.select_j = next(it.ro);
        const auto ovo = pair_cuda::run_mp2_f12_offdiag_vjp_cuda(
            it.ro, it.rv, it.rc, it.m_fit, ov, ctx->d_aot_arena.data(), max_arena,
            ctx->blas.handle(), ctx->stream, ctx->d_nonfinite.data());
        store_d2d(ovo.bar_fock, ri_sq);
        store_d2d(ovo.bar_exchange, ri_sq);
        store_d2d(ovo.bar_fit_i, m_ri);
        store_d2d(ovo.bar_fit_j, m_ri);
        store_d2d(ovo.bar_raw_coulomb_j, m_ri);
        store_d2d(ovo.bar_raw_f12_i, m_ri);
        store_d2d(ovo.bar_raw_f12_j, m_ri);
        store_d2d(ovo.bar_raw_f12_squared_i, m_ri);
        store_d2d(ovo.bar_raw_f12_squared_j, m_ri);
        store_d2d(ovo.bar_raw_f12_over_coulomb_i, m_ri);
        store_d2d(ovo.bar_raw_f12_over_coulomb_j, m_ri);
        store_d2d(ovo.bar_raw_double_commutator_i, m_ri);
        store_d2d(ovo.bar_raw_double_commutator_j, m_ri);
        store_d2d(ovo.bar_metric_f12, m_sq);
        store_d2d(ovo.bar_metric_f12_squared, m_sq);
        store_d2d(ovo.bar_metric_f12_over_coulomb, m_sq);
        store_d2d(ovo.bar_metric_double_commutator, m_sq);
        chunk_work +=
            pair_cuda::mp2_f12_offdiag_vjp_contraction_work(it.ro, it.rv, it.rc, it.m_fit);
      }
    }
    const auto t2 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::check_cuda(
        cudaMemcpyAsync(host_out.data(), ctx->d_aot_out.data(), chunk_out * sizeof(double),
                        cudaMemcpyDeviceToHost, ctx->stream),
        "D2H pair_local_mp2_f12_vjp");
    const auto t3 = f12::cuda_ops::Clock::now();
    f12::cuda_ops::verify_nonfinite(ctx, true, "pair_local_mp2_f12_vjp_batch_cuda");

    for (std::size_t k = pos; k < end; ++k) {
      const auto& it = items[k];
      const std::size_t r_ri = it.ro + it.rv + it.rc;
      const std::size_t ri_sq = r_ri * r_ri;
      const std::size_t m_ri = it.m_fit * r_ri;
      const std::size_t m_sq = it.m_fit * it.m_fit;
      const double* src = host_out.data() + out_off[k - pos];
      auto pull = [&](std::vector<double>* dst, std::size_t n) {
        if (dst != nullptr) dst->assign(src, src + n);
        src += n;
      };
      pull(it.bar_fock_out, ri_sq);
      pull(it.bar_exchange_out, ri_sq);
      pull(it.bar_fit_i_out, m_ri);
      if (!it.diagonal) pull(it.bar_fit_j_out, m_ri);
      if (it.diagonal) {
        pull(it.bar_raw_coul_i_out, m_ri);
      } else {
        pull(it.bar_raw_coul_j_out, m_ri);
      }
      pull(it.bar_raw_f12_i_out, m_ri);
      if (!it.diagonal) pull(it.bar_raw_f12_j_out, m_ri);
      pull(it.bar_raw_f12_sq_i_out, m_ri);
      if (!it.diagonal) pull(it.bar_raw_f12_sq_j_out, m_ri);
      pull(it.bar_raw_f12_over_i_out, m_ri);
      if (!it.diagonal) pull(it.bar_raw_f12_over_j_out, m_ri);
      pull(it.bar_raw_comm_i_out, m_ri);
      if (!it.diagonal) pull(it.bar_raw_comm_j_out, m_ri);
      pull(it.bar_metric_f12_out, m_sq);
      pull(it.bar_metric_f12_sq_out, m_sq);
      pull(it.bar_metric_f12_over_out, m_sq);
      pull(it.bar_metric_comm_out, m_sq);
    }

    work_acc += chunk_work;
    ++ctx->rev_tel.batches;
    ctx->rev_tel.kernels += (end - pos);
    ctx->rev_tel.flops += chunk_work;
    ctx->rev_tel.h2d_bytes += chunk_in * sizeof(double);
    ctx->rev_tel.d2h_bytes += chunk_out * sizeof(double);
    ctx->rev_tel.h2d_sec += f12::cuda_ops::elapsed_sec(t0, t1);
    ctx->rev_tel.kernel_sec += f12::cuda_ops::elapsed_sec(t1, t2);
    ctx->rev_tel.d2h_sec += f12::cuda_ops::elapsed_sec(t2, t3);
    pos = end;
  }
}

}  // namespace generativeqc::local_cc::cuda_ops

#endif  // GENERATIVEQC_HAS_CUDA
