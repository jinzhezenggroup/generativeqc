#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "runtime/cuda_resources.cuh"
#include "tensor/cuda_ozaki_ii.hpp"
#include "tensor/cuda_ozaki_int8.cuh"

namespace generativeqc::tensor {

namespace {

constexpr int kAlign16 = 16;
constexpr int kMaxSlices = 16;
constexpr int kBlockThreads = 256;
constexpr std::size_t kMinBudgetBytes = 16ULL << 20;  // 16 MiB minimum working pool

inline int round_up_16(int x) noexcept { return ((x + kAlign16 - 1) / kAlign16) * kAlign16; }

inline int round_down_16(int x) noexcept { return (x / kAlign16) * kAlign16; }

inline bool ozaki_env_disabled() noexcept {
  static const bool disabled = []() {
    const char* env = std::getenv("GENERATIVEQC_DISABLE_OZAKI_INT8");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
  }();
  return disabled;
}

template <typename T>
bool ensure_dev_buf(T*& ptr, std::size_t& cap, std::size_t need,
                    std::size_t& total_bytes) noexcept {
  if (need <= cap) return true;
  if (ptr != nullptr) {
    (void)cudaFree(ptr);
    total_bytes -= cap * sizeof(T);
    ptr = nullptr;
    cap = 0;
  }
  if (need == 0) return true;
  if (need > std::numeric_limits<std::size_t>::max() / sizeof(T)) return false;
  T* next = nullptr;
  if (cudaMalloc(&next, need * sizeof(T)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ptr = next;
  cap = need;
  total_bytes += need * sizeof(T);
  return true;
}

// Compute effective workspace budget (bytes) honoring `cfg.max_workspace_bytes`,
// free VRAM headroom (`cfg.vram_headroom_bytes`), and total used ceiling
// (`cfg.max_device_used_bytes`). Already-allocated bytes in `ws` are reusable without growing
// device usage.
std::size_t compute_safe_workspace_budget(const OzakiInt8Config& cfg,
                                          const OzakiInt8Workspace& ws) noexcept {
  const std::size_t cap = cfg.max_workspace_bytes > 0 ? cfg.max_workspace_bytes : (512ULL << 20);
  std::size_t free_b = 0;
  std::size_t total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const std::size_t existing = ws.allocated_bytes();
  std::size_t allow_extra_free = 0;
  if (free_b > cfg.vram_headroom_bytes) {
    allow_extra_free = free_b - cfg.vram_headroom_bytes;
  }
  std::size_t allow_extra_ceil = allow_extra_free;
  if (cfg.max_device_used_bytes > 0 && total_b >= free_b) {
    const std::size_t used_b = total_b - free_b;
    if (used_b >= cfg.max_device_used_bytes) {
      allow_extra_ceil = 0;
    } else {
      allow_extra_ceil = std::min(allow_extra_free, cfg.max_device_used_bytes - used_b);
    }
  }
  const std::size_t total_allow =
      (existing > std::numeric_limits<std::size_t>::max() - allow_extra_ceil)
          ? cap
          : (existing + allow_extra_ceil);
  return std::min(cap, total_allow);
}

struct TilePlan {
  int m_tile{0};
  int n_tile{0};
  int k_tile{0};
  bool valid{false};
};

// Choose (m_tile, n_tile, k_tile) so total workspace bytes stay strictly <= `budget_bytes`.
// `output_bytes_per_elem` is 4 for S=8 (d_p_i32 only) and 20 for S=16 DD (d_p_i32 + d_c_hi +
// d_c_lo).
TilePlan plan_tiles(int m, int n, int k, int num_slices, int max_k_tile,
                    std::size_t output_bytes_per_elem, std::size_t budget_bytes) noexcept {
  TilePlan plan{};
  if (budget_bytes < kMinBudgetBytes) return plan;

  const int k_cap = std::max(16, round_down_16(std::clamp(max_k_tile, 16, 65536)));
  int mt = m;
  int nt = n;

  // Cap output scratch to at most half the budget so slice planes always have room for a healthy K
  // tile.
  const std::size_t out_budget = std::max<std::size_t>(4ULL << 20, budget_bytes / 2);
  auto out_bytes = [&](int a, int b) -> std::size_t {
    return static_cast<std::size_t>(round_up_16(a)) * static_cast<std::size_t>(round_up_16(b)) *
           output_bytes_per_elem;
  };
  while (out_bytes(mt, nt) > out_budget) {
    if (mt >= nt && mt > 256) {
      mt = std::max(256, round_down_16((mt + 1) / 2));
    } else if (nt > 256) {
      nt = std::max(256, round_down_16((nt + 1) / 2));
    } else {
      break;
    }
  }
  const std::size_t need_out = out_bytes(mt, nt);
  if (need_out + (2ULL << 20) >= budget_bytes) return plan;

  const std::size_t exp_bytes =
      static_cast<std::size_t>(round_up_16(mt) + round_up_16(nt)) * sizeof(int) + 64ULL;
  if (need_out + exp_bytes >= budget_bytes) return plan;
  const std::size_t slice_budget = budget_bytes - need_out - exp_bytes;

  const std::size_t per_k_bytes = static_cast<std::size_t>(num_slices) *
                                  static_cast<std::size_t>(round_up_16(mt) + round_up_16(nt));
  if (per_k_bytes == 0) return plan;

  const std::size_t max_k_fit = slice_budget / per_k_bytes;
  int kt = 0;
  if (static_cast<std::size_t>(round_up_16(k)) <= std::min<std::size_t>(k_cap, max_k_fit)) {
    kt = k;
  } else {
    kt = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(std::min(k, k_cap)), max_k_fit));
    if (kt >= 16) kt = round_down_16(kt);
  }
  // If K tile would be tiny (< 64) because mt or nt is huge (e.g. V=277 giant vvvv), shrink the
  // larger of mt/nt so K tile stays wide enough for high Tensor Core occupancy.
  while (kt < std::min(k, 256) && (mt > 512 || nt > 512)) {
    if (mt >= nt && mt > 512) {
      mt = std::max(512, round_down_16((mt + 1) / 2));
    } else if (nt > 512) {
      nt = std::max(512, round_down_16((nt + 1) / 2));
    } else {
      break;
    }
    const std::size_t ob = out_bytes(mt, nt);
    const std::size_t eb =
        static_cast<std::size_t>(round_up_16(mt) + round_up_16(nt)) * sizeof(int) + 64ULL;
    if (ob + eb >= budget_bytes) return plan;
    const std::size_t sb = budget_bytes - ob - eb;
    const std::size_t pkb = static_cast<std::size_t>(num_slices) *
                            static_cast<std::size_t>(round_up_16(mt) + round_up_16(nt));
    const std::size_t fit = sb / pkb;
    if (static_cast<std::size_t>(round_up_16(k)) <= std::min<std::size_t>(k_cap, fit)) {
      kt = k;
    } else {
      kt = static_cast<int>(
          std::min<std::size_t>(static_cast<std::size_t>(std::min(k, k_cap)), fit));
      if (kt >= 16) kt = round_down_16(kt);
    }
  }

  if (kt < std::min(k, 16)) return plan;
  plan.m_tile = mt;
  plan.n_tile = nt;
  plan.k_tile = (kt == k) ? k : std::max(16, std::min(k_cap, kt));
  // Final safety check on exact padded allocation bytes.
  const std::size_t mp = static_cast<std::size_t>(round_up_16(plan.m_tile));
  const std::size_t np = static_cast<std::size_t>(round_up_16(plan.n_tile));
  const std::size_t kp = static_cast<std::size_t>(round_up_16(plan.k_tile));
  const std::size_t total_need = mp * np * output_bytes_per_elem +
                                 static_cast<std::size_t>(num_slices) * (mp + np) * kp +
                                 (mp + np) * sizeof(int) + sizeof(int);
  if (total_need > budget_bytes) return plan;
  plan.valid = true;
  return plan;
}

OzakiInt8Workspace& thread_ozaki_workspace() noexcept {
  thread_local OzakiInt8Workspace ws;
  return ws;
}

// Ensure thread-local workspace matches the current CUDA device and serialize if stream changed.
bool prepare_thread_workspace(OzakiInt8Workspace& ws, cudaStream_t stream) noexcept {
  int cur_dev = 0;
  if (cudaGetDevice(&cur_dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (ws.device_id != -1 && ws.device_id != cur_dev) {
    ws.release();
  }
  ws.device_id = cur_dev;
  if (ws.last_stream != nullptr && ws.last_stream != static_cast<void*>(stream) &&
      ws.allocated_bytes() > 0) {
    // Wait for prior work on the old stream (or device if old stream was destroyed) before
    // overwriting shared scratch buffers.
    if (cudaDeviceSynchronize() != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  ws.last_stream = static_cast<void*>(stream);
  return true;
}

// Extract S balanced radix-128 signed INT8 slices (digits in [-64, 64]) for an [outer, k_len]
// logical matrix (row-wise for op(A), column-wise for op(B)), zero-padded to [outer_p, k_p].
// `contiguous_along_k == true` means element(idx, kk) = src[idx * ld + (k0 + kk)].
__global__ void k_ozaki_extract_slices(const double* __restrict__ src, int ld, int outer, int k0,
                                       int k_len, int outer_p, int k_p, int num_slices,
                                       bool contiguous_along_k, bool check_dd_residual,
                                       std::int8_t* __restrict__ slices, int* __restrict__ exps,
                                       int* __restrict__ status) {
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= outer_p) return;

  const std::size_t plane_stride =
      static_cast<std::size_t>(outer_p) * static_cast<std::size_t>(k_p);
  const std::size_t row_off = static_cast<std::size_t>(idx) * static_cast<std::size_t>(k_p);

  if (idx >= outer) {
    if (threadIdx.x == 0) exps[idx] = 0;
    for (int s = 0; s < num_slices; ++s) {
      std::int8_t* dst = slices + static_cast<std::size_t>(s) * plane_stride + row_off;
      for (int kk = static_cast<int>(threadIdx.x); kk < k_p; kk += blockDim.x) dst[kk] = 0;
    }
    return;
  }

  __shared__ double sh_max[kBlockThreads / 32];
  __shared__ int sh_exp;
  __shared__ int sh_is_zero;

  double local_max = 0.0;
  int local_bad = 0;
  for (int kk = static_cast<int>(threadIdx.x); kk < k_len; kk += blockDim.x) {
    const double val = contiguous_along_k ? src[static_cast<std::size_t>(idx) * ld + (k0 + kk)]
                                          : src[static_cast<std::size_t>(k0 + kk) * ld + idx];
    if (!isfinite(val)) {
      local_bad = 1;
    } else {
      local_max = fmax(local_max, fabs(val));
    }
  }
  if (local_bad) atomicOr(status, 1);

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmax(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if ((threadIdx.x & 31) == 0) sh_max[threadIdx.x >> 5] = local_max;
  __syncthreads();

  if (threadIdx.x == 0) {
    double row_max = 0.0;
    for (int w = 0; w < kBlockThreads / 32; ++w) row_max = fmax(row_max, sh_max[w]);
    if (row_max == 0.0) {
      sh_exp = 0;
      sh_is_zero = 1;
      exps[idx] = 0;
    } else {
      int e_raw = 0;
      (void)frexp(row_max, &e_raw);
      // e = e_raw + 1 guarantees |val| * 2^{-e} < 0.5 strictly, so every radix-128 digit lies in
      // [-64, 64].
      const int e = e_raw + 1;
      sh_exp = e;
      sh_is_zero = 0;
      exps[idx] = e;
    }
  }
  __syncthreads();

  if (sh_is_zero) {
    for (int s = 0; s < num_slices; ++s) {
      std::int8_t* dst = slices + static_cast<std::size_t>(s) * plane_stride + row_off;
      for (int kk = static_cast<int>(threadIdx.x); kk < k_p; kk += blockDim.x) dst[kk] = 0;
    }
    return;
  }

  const int e = sh_exp;
  const double min_sig = check_dd_residual ? ldexp(1.0, e - 108) : 0.0;
  int local_trunc = 0;
  for (int kk = static_cast<int>(threadIdx.x); kk < k_len; kk += blockDim.x) {
    const double val = contiguous_along_k ? src[static_cast<std::size_t>(idx) * ld + (k0 + kk)]
                                          : src[static_cast<std::size_t>(k0 + kk) * ld + idx];
    double r = isfinite(val) ? ldexp(val, -e) : 0.0;
    for (int s = 0; s < num_slices; ++s) {
      r *= 128.0;
      const int d = __double2int_rn(r);
      slices[static_cast<std::size_t>(s) * plane_stride + row_off + kk] =
          static_cast<std::int8_t>(d);
      r -= static_cast<double>(d);
    }
    if (check_dd_residual && val != 0.0 && isfinite(val) && fabs(r) > 1.0e-4 &&
        fabs(val) >= min_sig) {
      local_trunc = 1;
    }
  }
  if (local_trunc) atomicOr(status, 2);
  // Keep `s` as the outer loop (matching the zero-row / padded-row branches above) so padding
  // stores are contiguous per slice plane and avoid 8x-unrolled multi-plane 64-bit address
  // hoisting that triggers an sm_120 ptxas uniform-register-pair miscompilation in CUDA 12.9.
  if (k_len < k_p) {
    for (int s = 0; s < num_slices; ++s) {
      std::int8_t* dst = slices + static_cast<std::size_t>(s) * plane_stride + row_off;
      for (int kk = k_len + static_cast<int>(threadIdx.x); kk < k_p; kk += blockDim.x) {
        dst[kk] = 0;
      }
    }
  }
}

__global__ void k_ozaki_accum_diag_fp64(const std::int32_t* __restrict__ p_i32, int m_p, int m,
                                        int n, const int* __restrict__ a_exp,
                                        const int* __restrict__ b_exp, int diag, double alpha,
                                        double beta, bool first_write, double* __restrict__ c,
                                        int ldc) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  if (idx >= total) return;
  const int i = static_cast<int>(idx % static_cast<std::size_t>(m));
  const int j = static_cast<int>(idx / static_cast<std::size_t>(m));
  const std::int32_t p_val = p_i32[static_cast<std::size_t>(j) * m_p + i];
  const int shift = a_exp[i] + b_exp[j] - 7 * (diag + 2);
  const double contrib = (p_val == 0) ? 0.0 : alpha * ldexp(static_cast<double>(p_val), shift);
  double& dst = c[static_cast<std::size_t>(j) * ldc + i];
  if (first_write) {
    dst = (beta == 0.0) ? contrib : (beta * dst + contrib);
  } else {
    dst += contrib;
  }
}

__global__ void k_ozaki_scale_c(int m, int n, double beta, double* __restrict__ c, int ldc) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  if (idx >= total) return;
  const int i = static_cast<int>(idx % static_cast<std::size_t>(m));
  const int j = static_cast<int>(idx / static_cast<std::size_t>(m));
  double& dst = c[static_cast<std::size_t>(j) * ldc + i];
  dst = (beta == 0.0) ? 0.0 : (beta * dst);
}

// --- Exact 106-bit IEEE-754 Double-Double helpers (immune to FMA contraction via intrinsics) ---

__device__ __forceinline__ void ozaki_two_sum(double a, double b, double& s, double& e) {
  s = __dadd_rn(a, b);
  const double v = __dsub_rn(s, a);
  e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
}

__device__ __forceinline__ void ozaki_dd_renorm(double& hi, double& lo) {
  const double nh = __dadd_rn(hi, lo);
  lo = __dadd_rn(__dsub_rn(hi, nh), lo);
  hi = nh;
}

__device__ __forceinline__ void ozaki_dd_add_d(double& hi, double& lo, double val) {
  double s, e;
  ozaki_two_sum(hi, val, s, e);
  const double t = __dadd_rn(lo, e);
  const double nh = __dadd_rn(s, t);
  lo = __dadd_rn(__dsub_rn(s, nh), t);
  hi = nh;
}

__device__ __forceinline__ void ozaki_dd_add_dd(double& a_hi, double& a_lo, double b_hi,
                                                double b_lo) {
  double s, e;
  ozaki_two_sum(a_hi, b_hi, s, e);
  const double t = __dadd_rn(__dadd_rn(a_lo, b_lo), e);
  const double nh = __dadd_rn(s, t);
  a_lo = __dadd_rn(__dsub_rn(s, nh), t);
  a_hi = nh;
}

__device__ __forceinline__ void ozaki_dd_scale(double& hi, double& lo, double scale) {
  const double p = __dmul_rn(hi, scale);
  const double e = __fma_rn(hi, scale, -p);
  lo = __fma_rn(lo, scale, e);
  hi = p;
  ozaki_dd_renorm(hi, lo);
}

__global__ void k_ozaki_accum_diag_dd(const std::int32_t* __restrict__ p_i32, int m_p, int m, int n,
                                      const int* __restrict__ a_exp, const int* __restrict__ b_exp,
                                      int diag, double* __restrict__ c_hi,
                                      double* __restrict__ c_lo) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  if (idx >= total) return;
  const int i = static_cast<int>(idx % static_cast<std::size_t>(m));
  const int j = static_cast<int>(idx / static_cast<std::size_t>(m));
  const std::int32_t p_val = p_i32[static_cast<std::size_t>(j) * m_p + i];
  if (p_val == 0) return;
  const int shift = a_exp[i] + b_exp[j] - 7 * (diag + 2);
  const double val = ldexp(static_cast<double>(p_val), shift);
  double hi = c_hi[idx];
  double lo = c_lo[idx];
  ozaki_dd_add_d(hi, lo, val);
  c_hi[idx] = hi;
  c_lo[idx] = lo;
}

__global__ void k_ozaki_check_dd_cancel(int m, int n, const int* __restrict__ a_exp,
                                        const int* __restrict__ b_exp,
                                        const double* __restrict__ acc_hi,
                                        int* __restrict__ status) {
  const int st = *status;
  if ((st & 1) != 0) return;  // Already flagged non-finite.
  const bool has_trunc = ((st & 2) != 0);
  // Trigger fallback only when an entire output row or column is suppressed below 2^-55
  // (when slice truncation r != 0 was observed, i.e. >1e17 intra-row dynamic range) or below
  // 2^-64 (exact slices, >1.8e19 cancellation), ignoring exact zero rows/cols <= 2^-104.
  // Benign 1e-20 Gaussian tails or symmetry zeros inside O(1) rows keep line_max >> 2^-55.
  const double hi_thresh = has_trunc ? ldexp(1.0, -55) : ldexp(1.0, -64);
  const double lo_floor = ldexp(1.0, -104);

  const int bid = static_cast<int>(blockIdx.x);
  double local_max = 0.0;
  int local_bad = 0;
  if (bid < m) {
    const int i = bid;
    const int ea = a_exp[i];
    for (int j = static_cast<int>(threadIdx.x); j < n; j += blockDim.x) {
      const double raw = acc_hi[static_cast<std::size_t>(j) * m + i];
      if (!isfinite(raw)) {
        local_bad = 1;
      } else if (raw != 0.0) {
        local_max = fmax(local_max, ldexp(fabs(raw), -(ea + b_exp[j])));
      }
    }
  } else {
    const int j = bid - m;
    const int eb = b_exp[j];
    const double* col = acc_hi + static_cast<std::size_t>(j) * m;
    for (int i = static_cast<int>(threadIdx.x); i < m; i += blockDim.x) {
      const double raw = col[i];
      if (!isfinite(raw)) {
        local_bad = 1;
      } else if (raw != 0.0) {
        local_max = fmax(local_max, ldexp(fabs(raw), -(a_exp[i] + eb)));
      }
    }
  }
  if (local_bad) {
    atomicOr(status, 1);
    return;
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmax(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  __shared__ double sh_max[kBlockThreads / 32];
  if ((threadIdx.x & 31) == 0) sh_max[threadIdx.x >> 5] = local_max;
  __syncthreads();

  if (threadIdx.x == 0) {
    double line_max = 0.0;
    for (int w = 0; w < kBlockThreads / 32; ++w) line_max = fmax(line_max, sh_max[w]);
    if (line_max > lo_floor && line_max < hi_thresh) {
      atomicOr(status, 4);
    }
  }
}

__global__ void k_ozaki_finalize_dd(int m, int n, double alpha, double beta,
                                    const double* __restrict__ acc_hi,
                                    const double* __restrict__ acc_lo, double* __restrict__ c,
                                    int ldc, double* __restrict__ out_hi,
                                    double* __restrict__ out_lo) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  if (idx >= total) return;
  const int i = static_cast<int>(idx % static_cast<std::size_t>(m));
  const int j = static_cast<int>(idx / static_cast<std::size_t>(m));
  double hi = acc_hi[idx];
  double lo = acc_lo[idx];
  if (alpha != 1.0) ozaki_dd_scale(hi, lo, alpha);
  const std::size_t c_idx = static_cast<std::size_t>(j) * ldc + i;
  if (beta != 0.0) {
    double prev_hi = (out_hi != nullptr && out_lo != nullptr) ? out_hi[c_idx] : c[c_idx];
    double prev_lo = (out_hi != nullptr && out_lo != nullptr) ? out_lo[c_idx] : 0.0;
    if (beta != 1.0) ozaki_dd_scale(prev_hi, prev_lo, beta);
    ozaki_dd_add_dd(hi, lo, prev_hi, prev_lo);
  }
  c[c_idx] = __dadd_rn(hi, lo);
  if (out_hi != nullptr && out_lo != nullptr) {
    out_hi[c_idx] = hi;
    out_lo[c_idx] = lo;
  }
}

}  // namespace

OzakiInt8Workspace::~OzakiInt8Workspace() noexcept { release(); }

OzakiInt8Workspace::OzakiInt8Workspace(OzakiInt8Workspace&& other) noexcept
    : d_a_slices(std::exchange(other.d_a_slices, nullptr)),
      d_b_slices(std::exchange(other.d_b_slices, nullptr)),
      d_a_exp(std::exchange(other.d_a_exp, nullptr)),
      d_b_exp(std::exchange(other.d_b_exp, nullptr)),
      d_p_i32(std::exchange(other.d_p_i32, nullptr)),
      d_c_hi(std::exchange(other.d_c_hi, nullptr)),
      d_c_lo(std::exchange(other.d_c_lo, nullptr)),
      d_status(std::exchange(other.d_status, nullptr)),
      cap_a_slices(std::exchange(other.cap_a_slices, 0)),
      cap_b_slices(std::exchange(other.cap_b_slices, 0)),
      cap_a_exp(std::exchange(other.cap_a_exp, 0)),
      cap_b_exp(std::exchange(other.cap_b_exp, 0)),
      cap_p_i32(std::exchange(other.cap_p_i32, 0)),
      cap_c_hi(std::exchange(other.cap_c_hi, 0)),
      cap_c_lo(std::exchange(other.cap_c_lo, 0)),
      total_bytes_(std::exchange(other.total_bytes_, 0)),
      device_id(std::exchange(other.device_id, -1)),
      last_stream(std::exchange(other.last_stream, nullptr)) {}

OzakiInt8Workspace& OzakiInt8Workspace::operator=(OzakiInt8Workspace&& other) noexcept {
  if (this != &other) {
    release();
    d_a_slices = std::exchange(other.d_a_slices, nullptr);
    d_b_slices = std::exchange(other.d_b_slices, nullptr);
    d_a_exp = std::exchange(other.d_a_exp, nullptr);
    d_b_exp = std::exchange(other.d_b_exp, nullptr);
    d_p_i32 = std::exchange(other.d_p_i32, nullptr);
    d_c_hi = std::exchange(other.d_c_hi, nullptr);
    d_c_lo = std::exchange(other.d_c_lo, nullptr);
    d_status = std::exchange(other.d_status, nullptr);
    cap_a_slices = std::exchange(other.cap_a_slices, 0);
    cap_b_slices = std::exchange(other.cap_b_slices, 0);
    cap_a_exp = std::exchange(other.cap_a_exp, 0);
    cap_b_exp = std::exchange(other.cap_b_exp, 0);
    cap_p_i32 = std::exchange(other.cap_p_i32, 0);
    cap_c_hi = std::exchange(other.cap_c_hi, 0);
    cap_c_lo = std::exchange(other.cap_c_lo, 0);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
    device_id = std::exchange(other.device_id, -1);
    last_stream = std::exchange(other.last_stream, nullptr);
  }
  return *this;
}

void OzakiInt8Workspace::release() noexcept {
  const bool have_any =
      (d_a_slices || d_b_slices || d_a_exp || d_b_exp || d_p_i32 || d_c_hi || d_c_lo || d_status);
  int prev_dev = -1;
  bool restore_dev = false;
  if (have_any && device_id >= 0) {
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id) {
      if (cudaSetDevice(device_id) == cudaSuccess) restore_dev = true;
    }
  }
  if (d_a_slices) (void)cudaFree(d_a_slices);
  if (d_b_slices) (void)cudaFree(d_b_slices);
  if (d_a_exp) (void)cudaFree(d_a_exp);
  if (d_b_exp) (void)cudaFree(d_b_exp);
  if (d_p_i32) (void)cudaFree(d_p_i32);
  if (d_c_hi) (void)cudaFree(d_c_hi);
  if (d_c_lo) (void)cudaFree(d_c_lo);
  if (d_status) (void)cudaFree(d_status);
  if (restore_dev) (void)cudaSetDevice(prev_dev);
  d_a_slices = nullptr;
  d_b_slices = nullptr;
  d_a_exp = nullptr;
  d_b_exp = nullptr;
  d_p_i32 = nullptr;
  d_c_hi = nullptr;
  d_c_lo = nullptr;
  d_status = nullptr;
  cap_a_slices = 0;
  cap_b_slices = 0;
  cap_a_exp = 0;
  cap_b_exp = 0;
  cap_p_i32 = 0;
  cap_c_hi = 0;
  cap_c_lo = 0;
  total_bytes_ = 0;
  device_id = -1;
  last_stream = nullptr;
}

void release_thread_ozaki_workspace() noexcept {
  thread_ozaki_workspace().release();
  ozaki_ii::release_thread_ozaki_ii_workspace();
}

std::size_t thread_ozaki_workspace_bytes() noexcept {
  return thread_ozaki_workspace().allocated_bytes() + ozaki_ii::thread_ozaki_ii_workspace_bytes();
}

cublasStatus_t ozaki_int8_dgemm_col_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                          bool trans_b, int m, int n, int k, double alpha,
                                          const double* d_a, int lda, const double* d_b, int ldb,
                                          double beta, double* d_c, int ldc,
                                          const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                          OzakiInt8Result* stats) {
  if (stats != nullptr) *stats = {};
  if (m < 0 || n < 0 || k < 0 || d_c == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;

  auto run_native = [&]() -> cublasStatus_t {
    if (stats != nullptr) stats->used_ozaki = false;
    const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    return cublasDgemm(handle, op_a, op_b, m, n, k, &alpha, d_a, lda, d_b, ldb, &beta, d_c, ldc);
  };

  if (k == 0 || alpha == 0.0) {
    const std::size_t elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const unsigned blocks = static_cast<unsigned>((elems + kBlockThreads - 1) / kBlockThreads);
    k_ozaki_scale_c<<<blocks, kBlockThreads, 0, stream>>>(m, n, beta, d_c, ldc);
    return (cudaGetLastError() == cudaSuccess) ? CUBLAS_STATUS_SUCCESS
                                               : CUBLAS_STATUS_EXECUTION_FAILED;
  }

  if (d_a == nullptr || d_b == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
  if (d_c == d_a || d_c == d_b) return run_native();
  if (cfg.num_slices < 1 || cfg.num_slices > kMaxSlices) return run_native();

  if (!cfg.force_ozaki) {
    const int min_dim = std::min({m, n, k});
    const std::size_t flops = 2ULL * static_cast<std::size_t>(m) * static_cast<std::size_t>(n) *
                              static_cast<std::size_t>(k);
    if (min_dim < cfg.min_dim_for_ozaki || flops < cfg.min_flops_for_ozaki) {
      return run_native();
    }
  }

  const int num_slices = cfg.num_slices;
  const int k_cap = std::max(16, round_down_16(std::clamp(cfg.max_k_tile, 16, 65536)));
  const int fast_kt = std::min(k, k_cap);
  const int mp_full = round_up_16(m);
  const int np_full = round_up_16(n);
  const int kp_full = round_up_16(fast_kt);
  const std::size_t fast_a =
      static_cast<std::size_t>(num_slices) * static_cast<std::size_t>(mp_full) * kp_full;
  const std::size_t fast_b =
      static_cast<std::size_t>(num_slices) * static_cast<std::size_t>(np_full) * kp_full;
  const std::size_t fast_p = static_cast<std::size_t>(mp_full) * static_cast<std::size_t>(np_full);
  const std::size_t cap_bytes =
      cfg.max_workspace_bytes > 0 ? cfg.max_workspace_bytes : (512ULL << 20);

  TilePlan plan{};
  // Hot-path zero-sync reuse: skip cudaMemGetInfo completely when existing workspace already fits.
  if (ws.d_status != nullptr && ws.allocated_bytes() <= cap_bytes && fast_a <= ws.cap_a_slices &&
      fast_b <= ws.cap_b_slices && static_cast<std::size_t>(mp_full) <= ws.cap_a_exp &&
      static_cast<std::size_t>(np_full) <= ws.cap_b_exp && fast_p <= ws.cap_p_i32) {
    plan.m_tile = m;
    plan.n_tile = n;
    plan.k_tile = fast_kt;
    plan.valid = true;
  } else {
    const std::size_t budget = compute_safe_workspace_budget(cfg, ws);
    plan = plan_tiles(m, n, k, num_slices, cfg.max_k_tile, sizeof(std::int32_t), budget);
    if (!plan.valid) return run_native();

    const int mt_p = round_up_16(plan.m_tile);
    const int nt_p = round_up_16(plan.n_tile);
    const int kt_p = round_up_16(plan.k_tile);

    const std::size_t need_a =
        static_cast<std::size_t>(num_slices) * static_cast<std::size_t>(mt_p) * kt_p;
    const std::size_t need_b =
        static_cast<std::size_t>(num_slices) * static_cast<std::size_t>(nt_p) * kt_p;
    const std::size_t need_p = static_cast<std::size_t>(mt_p) * static_cast<std::size_t>(nt_p);
    const std::size_t projected_bytes =
        std::max(ws.cap_a_slices, need_a) * sizeof(std::int8_t) +
        std::max(ws.cap_b_slices, need_b) * sizeof(std::int8_t) +
        std::max(ws.cap_a_exp, static_cast<std::size_t>(mt_p)) * sizeof(int) +
        std::max(ws.cap_b_exp, static_cast<std::size_t>(nt_p)) * sizeof(int) +
        std::max(ws.cap_p_i32, need_p) * sizeof(std::int32_t) + ws.cap_c_hi * sizeof(double) +
        ws.cap_c_lo * sizeof(double) + sizeof(int);
    if (projected_bytes > budget && ws.allocated_bytes() > 0) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return run_native();
      }
      const int saved_dev = ws.device_id;
      ws.release();
      ws.device_id = saved_dev;
      ws.last_stream = static_cast<void*>(stream);
    }

    std::size_t cap_status = (ws.d_status != nullptr) ? 1 : 0;
    if (!ensure_dev_buf(ws.d_a_slices, ws.cap_a_slices, need_a, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_b_slices, ws.cap_b_slices, need_b, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_a_exp, ws.cap_a_exp, static_cast<std::size_t>(mt_p),
                        ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_b_exp, ws.cap_b_exp, static_cast<std::size_t>(nt_p),
                        ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_p_i32, ws.cap_p_i32, need_p, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_status, cap_status, 1, ws.total_bytes_)) {
      return run_native();
    }
  }

  if (cudaMemsetAsync(ws.d_status, 0, sizeof(int), stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return run_native();
  }

  const std::int32_t one_i = 1;
  const std::int32_t zero_i = 0;

  int total_mn_tiles = 0;
  int total_k_tiles = 0;
  int total_gemms = 0;
  int total_flushes = 0;

  for (int m0 = 0; m0 < m; m0 += plan.m_tile) {
    const int mc = std::min(plan.m_tile, m - m0);
    const int mc_p = round_up_16(mc);
    const double* d_a_tile = trans_a ? (d_a + static_cast<std::size_t>(m0) * lda) : (d_a + m0);

    for (int n0 = 0; n0 < n; n0 += plan.n_tile) {
      const int nc = std::min(plan.n_tile, n - n0);
      const int nc_p = round_up_16(nc);
      const double* d_b_tile = trans_b ? (d_b + n0) : (d_b + static_cast<std::size_t>(n0) * ldb);
      double* d_c_tile = d_c + static_cast<std::size_t>(n0) * ldc + m0;

      const std::size_t mn_tile_elems = static_cast<std::size_t>(mc) * static_cast<std::size_t>(nc);
      const unsigned accum_blocks =
          static_cast<unsigned>((mn_tile_elems + kBlockThreads - 1) / kBlockThreads);
      bool first_write = true;
      ++total_mn_tiles;

      for (int k0 = 0; k0 < k; k0 += plan.k_tile) {
        const int kc = std::min(plan.k_tile, k - k0);
        const int kc_p = round_up_16(kc);
        ++total_k_tiles;

        k_ozaki_extract_slices<<<static_cast<unsigned>(mc_p), kBlockThreads, 0, stream>>>(
            d_a_tile, lda, mc, k0, kc, mc_p, kc_p, num_slices, trans_a, /*check_dd_residual=*/false,
            ws.d_a_slices, ws.d_a_exp, ws.d_status);
        k_ozaki_extract_slices<<<static_cast<unsigned>(nc_p), kBlockThreads, 0, stream>>>(
            d_b_tile, ldb, nc, k0, kc, nc_p, kc_p, num_slices, !trans_b,
            /*check_dd_residual=*/false, ws.d_b_slices, ws.d_b_exp, ws.d_status);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

        const std::uint64_t max_per_pair = static_cast<std::uint64_t>(kc) * 4096ULL;
        const int max_pairs_per_flush = std::max(
            1, static_cast<int>((1ULL << 30) / std::max<std::uint64_t>(1ULL, max_per_pair)));

        const std::size_t a_plane = static_cast<std::size_t>(mc_p) * static_cast<std::size_t>(kc_p);
        const std::size_t b_plane = static_cast<std::size_t>(nc_p) * static_cast<std::size_t>(kc_p);

        for (int diag = num_slices - 1; diag >= 0; --diag) {
          int s = 0;
          while (s <= diag) {
            const int chunk = std::min(max_pairs_per_flush, diag - s + 1);
            for (int c = 0; c < chunk; ++c) {
              const int sc = s + c;
              const int tc = diag - sc;
              const std::int32_t beta_i = (c == 0) ? zero_i : one_i;
              const cublasStatus_t st = cublasGemmEx(
                  handle, CUBLAS_OP_T, CUBLAS_OP_N, mc_p, nc_p, kc_p, &one_i,
                  ws.d_a_slices + static_cast<std::size_t>(sc) * a_plane, CUDA_R_8I, kc_p,
                  ws.d_b_slices + static_cast<std::size_t>(tc) * b_plane, CUDA_R_8I, kc_p, &beta_i,
                  ws.d_p_i32, CUDA_R_32I, mc_p, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
              if (st != CUBLAS_STATUS_SUCCESS) return st;
              ++total_gemms;
            }
            k_ozaki_accum_diag_fp64<<<accum_blocks, kBlockThreads, 0, stream>>>(
                ws.d_p_i32, mc_p, mc, nc, ws.d_a_exp, ws.d_b_exp, diag, alpha, beta, first_write,
                d_c_tile, ldc);
            if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
            first_write = false;
            ++total_flushes;
            s += chunk;
          }
        }
      }
    }
  }

  if (stats != nullptr) {
    stats->used_ozaki = true;
    stats->num_slices = num_slices;
    stats->k_tiles = total_k_tiles;
    stats->mn_tiles = total_mn_tiles;
    stats->int8_gemm_calls = total_gemms;
    stats->accum_flushes = total_flushes;
  }
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t ozaki_int8_dgemm_row_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                          bool trans_b, int m, int n, int k, double alpha,
                                          const double* d_a, int lda, const double* d_b, int ldb,
                                          double beta, double* d_c, int ldc,
                                          const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                          OzakiInt8Result* stats) {
  return ozaki_int8_dgemm_col_major(handle, stream, trans_b, trans_a, n, m, k, alpha, d_b, ldb, d_a,
                                    lda, beta, d_c, ldc, cfg, ws, stats);
}

cublasStatus_t ozaki_dgemm_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                         cublasOperation_t op_a, cublasOperation_t op_b, int m,
                                         int n, int k, const double* alpha, const double* d_a,
                                         int lda, const double* d_b, int ldb, const double* beta,
                                         double* d_c, int ldc) {
  // Fast inline zero-overhead rejection before touching any CUDA state.
  // Calibrated for S=11 (77-bit, 24 guard bits over FP64 -> <1e-21 even at k=65536 and
  // ill-conditioned open-shell UHF CCSD/Lambda iterations).
  constexpr int kMinDim = 96;
  constexpr std::size_t kMinFlops = 2ULL * 1024ULL * 1024ULL * 1024ULL;
  if (ozaki_env_disabled() || handle == nullptr || alpha == nullptr || beta == nullptr ||
      d_a == nullptr || d_b == nullptr || d_c == nullptr || d_c == d_a || d_c == d_b ||
      (op_a != CUBLAS_OP_N && op_a != CUBLAS_OP_T) ||
      (op_b != CUBLAS_OP_N && op_b != CUBLAS_OP_T) || m < kMinDim || n < kMinDim || k < kMinDim) {
    return cublasDgemm(handle, op_a, op_b, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc);
  }
  const std::size_t flops = 2ULL * static_cast<std::size_t>(m) * static_cast<std::size_t>(n) *
                            static_cast<std::size_t>(k);
  if (flops < kMinFlops) {
    return cublasDgemm(handle, op_a, op_b, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc);
  }

  cublasPointerMode_t pmode = CUBLAS_POINTER_MODE_HOST;
  if (cublasGetPointerMode(handle, &pmode) != CUBLAS_STATUS_SUCCESS ||
      pmode != CUBLAS_POINTER_MODE_HOST) {
    return cublasDgemm(handle, op_a, op_b, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc);
  }

  if (stream == nullptr) {
    if (cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
      return cublasDgemm(handle, op_a, op_b, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc);
    }
  }

  auto& ws = thread_ozaki_workspace();
  if (!prepare_thread_workspace(ws, stream)) {
    return cublasDgemm(handle, op_a, op_b, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc);
  }

  OzakiInt8Config cfg{};
  cfg.num_slices = 11;
  cfg.min_dim_for_ozaki = kMinDim;
  cfg.min_flops_for_ozaki = kMinFlops;
  cfg.force_ozaki = false;

  return ozaki_int8_dgemm_col_major(handle, stream, op_a == CUBLAS_OP_T, op_b == CUBLAS_OP_T, m, n,
                                    k, *alpha, d_a, lda, d_b, ldb, *beta, d_c, ldc, cfg, ws,
                                    nullptr);
}

cublasStatus_t ozaki_dgemm_row_major_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                                   bool trans_a, bool trans_b, int m, int n, int k,
                                                   double alpha, const double* d_a, int lda,
                                                   const double* d_b, int ldb, double beta,
                                                   double* d_c, int ldc) {
  return ozaki_dgemm_if_profitable(handle, stream, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, d_b, ldb,
                                   d_a, lda, &beta, d_c, ldc);
}

cublasStatus_t ozaki_dd_gemm_s16_col_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                           bool trans_b, int m, int n, int k, double alpha,
                                           const double* d_a, int lda, const double* d_b, int ldb,
                                           double beta, double* d_c, int ldc,
                                           const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                           OzakiInt8Result* stats, double* d_c_hi_out,
                                           double* d_c_lo_out) {
  if (stats != nullptr) *stats = {};
  if (m < 0 || n < 0 || k < 0 || d_c == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;

  if (k == 0 || alpha == 0.0) {
    const std::size_t elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
    const unsigned blocks = static_cast<unsigned>((elems + kBlockThreads - 1) / kBlockThreads);
    k_ozaki_scale_c<<<blocks, kBlockThreads, 0, stream>>>(m, n, beta, d_c, ldc);
    return (cudaGetLastError() == cudaSuccess) ? CUBLAS_STATUS_SUCCESS
                                               : CUBLAS_STATUS_EXECUTION_FAILED;
  }

  if (d_a == nullptr || d_b == nullptr || d_c == d_a || d_c == d_b) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }

  constexpr int kSlices16 = 16;
  const int k_cap = std::max(16, round_down_16(std::clamp(cfg.max_k_tile, 16, 65536)));
  const int fast_kt = std::min(k, k_cap);
  const int mp_full = round_up_16(m);
  const int np_full = round_up_16(n);
  const int kp_full = round_up_16(fast_kt);
  const std::size_t fast_a =
      static_cast<std::size_t>(kSlices16) * static_cast<std::size_t>(mp_full) * kp_full;
  const std::size_t fast_b =
      static_cast<std::size_t>(kSlices16) * static_cast<std::size_t>(np_full) * kp_full;
  const std::size_t fast_p = static_cast<std::size_t>(mp_full) * static_cast<std::size_t>(np_full);
  const std::size_t fast_acc = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  const std::size_t cap_bytes =
      cfg.max_workspace_bytes > 0 ? cfg.max_workspace_bytes : (512ULL << 20);

  TilePlan plan{};
  // Hot-path zero-sync reuse: skip cudaMemGetInfo when existing DD workspace already fits.
  if (ws.d_status != nullptr && ws.allocated_bytes() <= cap_bytes && fast_a <= ws.cap_a_slices &&
      fast_b <= ws.cap_b_slices && static_cast<std::size_t>(mp_full) <= ws.cap_a_exp &&
      static_cast<std::size_t>(np_full) <= ws.cap_b_exp && fast_p <= ws.cap_p_i32 &&
      fast_acc <= ws.cap_c_hi && fast_acc <= ws.cap_c_lo) {
    plan.m_tile = m;
    plan.n_tile = n;
    plan.k_tile = fast_kt;
    plan.valid = true;
  } else {
    const std::size_t budget = compute_safe_workspace_budget(cfg, ws);
    // Output buffers per element: int32 d_p_i32 (4 B) + double d_c_hi (8 B) + double d_c_lo (8 B) =
    // 20 B.
    const std::size_t out_bpe = sizeof(std::int32_t) + 2ULL * sizeof(double);
    plan = plan_tiles(m, n, k, kSlices16, cfg.max_k_tile, out_bpe, budget);
    if (!plan.valid) return CUBLAS_STATUS_ALLOC_FAILED;

    const int mt_p = round_up_16(plan.m_tile);
    const int nt_p = round_up_16(plan.n_tile);
    const int kt_p = round_up_16(plan.k_tile);

    const std::size_t need_a =
        static_cast<std::size_t>(kSlices16) * static_cast<std::size_t>(mt_p) * kt_p;
    const std::size_t need_b =
        static_cast<std::size_t>(kSlices16) * static_cast<std::size_t>(nt_p) * kt_p;
    const std::size_t need_p = static_cast<std::size_t>(mt_p) * static_cast<std::size_t>(nt_p);
    const std::size_t need_acc =
        static_cast<std::size_t>(plan.m_tile) * static_cast<std::size_t>(plan.n_tile);
    const std::size_t projected_bytes =
        std::max(ws.cap_a_slices, need_a) * sizeof(std::int8_t) +
        std::max(ws.cap_b_slices, need_b) * sizeof(std::int8_t) +
        std::max(ws.cap_a_exp, static_cast<std::size_t>(mt_p)) * sizeof(int) +
        std::max(ws.cap_b_exp, static_cast<std::size_t>(nt_p)) * sizeof(int) +
        std::max(ws.cap_p_i32, need_p) * sizeof(std::int32_t) +
        std::max(ws.cap_c_hi, need_acc) * sizeof(double) +
        std::max(ws.cap_c_lo, need_acc) * sizeof(double) + sizeof(int);
    if (projected_bytes > budget && ws.allocated_bytes() > 0) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      const int saved_dev = ws.device_id;
      ws.release();
      ws.device_id = saved_dev;
      ws.last_stream = static_cast<void*>(stream);
    }

    std::size_t cap_status = (ws.d_status != nullptr) ? 1 : 0;
    if (!ensure_dev_buf(ws.d_a_slices, ws.cap_a_slices, need_a, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_b_slices, ws.cap_b_slices, need_b, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_a_exp, ws.cap_a_exp, static_cast<std::size_t>(mt_p),
                        ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_b_exp, ws.cap_b_exp, static_cast<std::size_t>(nt_p),
                        ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_p_i32, ws.cap_p_i32, need_p, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_c_hi, ws.cap_c_hi, need_acc, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_c_lo, ws.cap_c_lo, need_acc, ws.total_bytes_) ||
        !ensure_dev_buf(ws.d_status, cap_status, 1, ws.total_bytes_)) {
      return CUBLAS_STATUS_ALLOC_FAILED;
    }
  }

  if (cudaMemsetAsync(ws.d_status, 0, sizeof(int), stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }

  const std::int32_t one_i = 1;
  const std::int32_t zero_i = 0;

  int total_mn_tiles = 0;
  int total_k_tiles = 0;
  int total_gemms = 0;
  int total_flushes = 0;

  for (int m0 = 0; m0 < m; m0 += plan.m_tile) {
    const int mc = std::min(plan.m_tile, m - m0);
    const int mc_p = round_up_16(mc);
    const double* d_a_tile = trans_a ? (d_a + static_cast<std::size_t>(m0) * lda) : (d_a + m0);

    for (int n0 = 0; n0 < n; n0 += plan.n_tile) {
      const int nc = std::min(plan.n_tile, n - n0);
      const int nc_p = round_up_16(nc);
      const double* d_b_tile = trans_b ? (d_b + n0) : (d_b + static_cast<std::size_t>(n0) * ldb);
      double* d_c_tile = d_c + static_cast<std::size_t>(n0) * ldc + m0;
      double* d_hi_tile = (d_c_hi_out != nullptr)
                              ? (d_c_hi_out + static_cast<std::size_t>(n0) * ldc + m0)
                              : nullptr;
      double* d_lo_tile = (d_c_lo_out != nullptr)
                              ? (d_c_lo_out + static_cast<std::size_t>(n0) * ldc + m0)
                              : nullptr;

      const std::size_t tile_elems = static_cast<std::size_t>(mc) * static_cast<std::size_t>(nc);
      const unsigned accum_blocks =
          static_cast<unsigned>((tile_elems + kBlockThreads - 1) / kBlockThreads);
      if (cudaMemsetAsync(ws.d_status, 0, sizeof(int), stream) != cudaSuccess ||
          cudaMemsetAsync(ws.d_c_hi, 0, tile_elems * sizeof(double), stream) != cudaSuccess ||
          cudaMemsetAsync(ws.d_c_lo, 0, tile_elems * sizeof(double), stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      ++total_mn_tiles;

      const bool single_k_tile = (k <= plan.k_tile);
      for (int k0 = 0; k0 < k; k0 += plan.k_tile) {
        const int kc = std::min(plan.k_tile, k - k0);
        const int kc_p = round_up_16(kc);
        ++total_k_tiles;

        k_ozaki_extract_slices<<<static_cast<unsigned>(mc_p), kBlockThreads, 0, stream>>>(
            d_a_tile, lda, mc, k0, kc, mc_p, kc_p, kSlices16, trans_a, /*check_dd_residual=*/true,
            ws.d_a_slices, ws.d_a_exp, ws.d_status);
        k_ozaki_extract_slices<<<static_cast<unsigned>(nc_p), kBlockThreads, 0, stream>>>(
            d_b_tile, ldb, nc, k0, kc, nc_p, kc_p, kSlices16, !trans_b, /*check_dd_residual=*/true,
            ws.d_b_slices, ws.d_b_exp, ws.d_status);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;

        const std::uint64_t max_per_pair = static_cast<std::uint64_t>(kc) * 4096ULL;
        const int max_pairs_per_flush = std::max(
            1, static_cast<int>((1ULL << 30) / std::max<std::uint64_t>(1ULL, max_per_pair)));

        const std::size_t a_plane = static_cast<std::size_t>(mc_p) * static_cast<std::size_t>(kc_p);
        const std::size_t b_plane = static_cast<std::size_t>(nc_p) * static_cast<std::size_t>(kc_p);

        // Accumulate all 16 diagonals (136 INT8 GEMMs, s + t <= 15) from smallest weight to
        // largest.
        for (int diag = kSlices16 - 1; diag >= 0; --diag) {
          int s = 0;
          while (s <= diag) {
            const int chunk = std::min(max_pairs_per_flush, diag - s + 1);
            for (int c = 0; c < chunk; ++c) {
              const int sc = s + c;
              const int tc = diag - sc;
              const std::int32_t beta_i = (c == 0) ? zero_i : one_i;
              const cublasStatus_t st = cublasGemmEx(
                  handle, CUBLAS_OP_T, CUBLAS_OP_N, mc_p, nc_p, kc_p, &one_i,
                  ws.d_a_slices + static_cast<std::size_t>(sc) * a_plane, CUDA_R_8I, kc_p,
                  ws.d_b_slices + static_cast<std::size_t>(tc) * b_plane, CUDA_R_8I, kc_p, &beta_i,
                  ws.d_p_i32, CUDA_R_32I, mc_p, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
              if (st != CUBLAS_STATUS_SUCCESS) return st;
              ++total_gemms;
            }
            k_ozaki_accum_diag_dd<<<accum_blocks, kBlockThreads, 0, stream>>>(
                ws.d_p_i32, mc_p, mc, nc, ws.d_a_exp, ws.d_b_exp, diag, ws.d_c_hi, ws.d_c_lo);
            if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
            ++total_flushes;
            s += chunk;
          }
        }
      }

      if (single_k_tile) {
        k_ozaki_check_dd_cancel<<<static_cast<unsigned>(mc + nc), kBlockThreads, 0, stream>>>(
            mc, nc, ws.d_a_exp, ws.d_b_exp, ws.d_c_hi, ws.d_status);
        if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      int h_status = 0;
      // Drain the stream on early return so the async D2H write never outlives stack local
      // `h_status`.
      runtime::CudaStreamDrainGuard drain(stream);
      drain.arm();
      if (cudaMemcpyAsync(&h_status, ws.d_status, sizeof(int), cudaMemcpyDeviceToHost, stream) !=
              cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return CUBLAS_STATUS_EXECUTION_FAILED;
      }
      drain.disarm();
      if ((h_status & (1 | 4)) != 0) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
      }

      k_ozaki_finalize_dd<<<accum_blocks, kBlockThreads, 0, stream>>>(
          mc, nc, alpha, beta, ws.d_c_hi, ws.d_c_lo, d_c_tile, ldc, d_hi_tile, d_lo_tile);
      if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    }
  }

  if (stats != nullptr) {
    stats->used_ozaki = true;
    stats->num_slices = kSlices16;
    stats->k_tiles = total_k_tiles;
    stats->mn_tiles = total_mn_tiles;
    stats->int8_gemm_calls = total_gemms;
    stats->accum_flushes = total_flushes;
  }
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t ozaki_dd_gemm_s16_row_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                           bool trans_b, int m, int n, int k, double alpha,
                                           const double* d_a, int lda, const double* d_b, int ldb,
                                           double beta, double* d_c, int ldc,
                                           const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                           OzakiInt8Result* stats, double* d_c_hi_out,
                                           double* d_c_lo_out) {
  return ozaki_dd_gemm_s16_col_major(handle, stream, trans_b, trans_a, n, m, k, alpha, d_b, ldb,
                                     d_a, lda, beta, d_c, ldc, cfg, ws, stats, d_c_hi_out,
                                     d_c_lo_out);
}

cublasStatus_t ozaki_dd_gemm_s16_row_major_pooled(cublasHandle_t handle, cudaStream_t stream,
                                                  bool trans_a, bool trans_b, int m, int n, int k,
                                                  double alpha, const double* d_a, int lda,
                                                  const double* d_b, int ldb, double beta,
                                                  double* d_c, int ldc, OzakiInt8Result* stats) {
  if (ozaki_env_disabled() || handle == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
  if (stream == nullptr && cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  auto& ws = thread_ozaki_workspace();
  if (!prepare_thread_workspace(ws, stream)) return CUBLAS_STATUS_EXECUTION_FAILED;
  OzakiInt8Config cfg{};
  cfg.num_slices = 16;
  cfg.force_ozaki = true;
  return ozaki_dd_gemm_s16_row_major(handle, stream, trans_a, trans_b, m, n, k, alpha, d_a, lda,
                                     d_b, ldb, beta, d_c, ldc, cfg, ws, stats);
}

}  // namespace generativeqc::tensor
