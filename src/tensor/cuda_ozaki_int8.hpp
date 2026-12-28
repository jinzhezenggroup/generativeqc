#ifndef GENERATIVEQC_TENSOR_CUDA_OZAKI_INT8_HPP
#define GENERATIVEQC_TENSOR_CUDA_OZAKI_INT8_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

#if defined(__CUDACC__) || (defined(GENERATIVEQC_HAS_CUDA) && GENERATIVEQC_HAS_CUDA)
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#if !defined(GQC_OZAKI_STANDALONE)
#include "runtime/resource_cuda.cuh"
#endif
#endif

namespace generativeqc::tensor::ozaki {

/** Bounded-workspace Ozaki-INT8 FP64 GEMM configuration.
 *
 * Uses base-128 signed INT8 slice stripping (7 bits/slice, digits in [-64, 64])
 * with symmetric diagonal truncation `s + t <= num_slices - 1` (`S*(S+1)/2`
 * `CUDA_R_8I -> CUDA_R_32I` Tensor Core GEMMs) and exact binary64 exponent
 * re-accumulation `2^(e_i + e_j - 7*(s + t + 2))`.
 *
 * Strict overflow invariant:
 *   `num_slices <= 8`, `|digit| <= 64`, `max_k_tile <= 32768 <= 2^16`
 *   => `num_slices * max_k_tile * 64^2 <= 8 * 32768 * 4096 = 2^30 < INT32_MAX`.
 * INT32 accumulation across an entire diagonal `d = s + t` NEVER overflows.
 */
struct Config {
  /** Number of 7-bit signed slices: 6 (~2.2e-13, 6 K-packed GEMMs), 7 (~2e-15, 7 GEMMs),
   *  or 8 (full 56-bit FP64 precision, 8 GEMMs). Default 8 is safe for 4-pt FD <= 1e-8. */
  int num_slices{8};
  /** Minimum per-axis dimension for single-GEMM admission (allows tall/skinny V^2 x r x V). */
  std::size_t min_dim{32};
  /** Minimum per-axis dimension for batched-GEMM admission (avoids sub-crossover skinny batches).
   */
  std::size_t min_batched_dim{32};
  /** Minimum largest-axis dimension for batched GEMMs (avoids tiny padding waste). */
  std::size_t min_batched_max_dim{128};
  /** Minimum reduction dimension K for batched GEMMs (amortizes S-slice INT32 output recombine
   *  bandwidth: keeps high-K w_df_forward `(r,r,366)` on Ozaki while routing low-K memory-bound
   *  adjoints.gather `(366,r,r)` back to native cublasDgemmStridedBatched). */
  std::size_t min_batched_k{128};
  /** Minimum multiply-add work (`M * N * K`) for single GEMMs (L20 crossover > 256^3). */
  std::uint64_t min_macs{64ULL << 20};
  /** Minimum total multiply-add work (`batch * M * N * K`) for batched GEMMs. */
  std::uint64_t min_batched_macs{64ULL << 20};
  /** Upper bound on reusable device scratch workspace (bytes; dynamically bounded by free VRAM). */
  std::size_t max_workspace_bytes{256ULL << 20};
  /** Maximum K tile length (strictly <= 32768 <= 2^16 for provable zero INT32 overflow). */
  std::size_t max_k_tile{32768};
  /** Pointer-array batched (`dgemm_ptr_batched_cm`) admission: off by default on L20 sm_89 where
   *  measured S3-layer (0.38x) and Sparse-Spq-batch (0.50x) are faster on cublasDgemmBatched.
   *  Override via `GQC_OZAKI_PTR_BATCHED=1`. Single and strided-batched GEMMs remain enabled. */
  bool enable_ptr_batched{false};
  /** Heterogeneous grouped (`dgemm_grouped_rm`) admission (guarded by high-K & <=2x padding cap).
   */
  bool enable_grouped{true};
  /** Minimum max-K reduction dimension for heterogeneous grouped admission. */
  std::size_t min_grouped_k{128};
  /** Minimum total multiply-add work (`sum_i m_i * n_i * k_i`) for grouped admission. */
  std::uint64_t min_grouped_macs{64ULL << 20};
  /** Master enable flag (false forces direct native cublasDgemm). */
  bool enabled{true};
  /** Ozaki scheme selector: 1 = Ozaki-I base-128 slicing, 2 = Ozaki-II CRT (arXiv:2504.08009v4).
   *  Controlled via `GQC_OZAKI_SCHEME=1|2`. */
  int scheme{1};
  /** Number of pairwise-coprime CRT moduli for Ozaki-II (`14`, `15`, or `16`).
   *  Controlled via `GQC_OZAKI_CRT_MODULI=14|15|16`. */
  int crt_moduli{16};
  /** Number of pairwise-coprime CRT moduli for 32-bit fixed-mantissa Ozaki-II SGEMM (`6`, `7`,
   * `8`). `s = 8` provides 31.27 bits/operand (+7.3 guard bits over IEEE FP32) and exact 63.58-bit
   * int64 CRT. */
  int f32_crt_moduli{8};
  /** Number of pairwise-coprime CRT moduli for 112-bit DD Ozaki-II GEMM (`30`: 227.02-bit M,
   * 113-bit/op). */
  int dd_crt_moduli{30};
  /** Explicit ESC precision floor: if > 0 and any row/col quantization shift `phi <
   * min_effective_bits`, sets device anomaly flag bit 4 and transparently falls back to exact
   * native `cublasDgemm`. */
  int min_effective_bits{0};
  /** Strict device-used VRAM ceiling (bytes, 0 disables; 40,000 MiB protects 46 GiB L20 headroom).
   */
  std::size_t max_device_used_bytes{sizeof(std::size_t) >= 8
                                        ? static_cast<std::size_t>(40000ULL << 20)
                                        : ~static_cast<std::size_t>(0)};
  /** Check device NaN/Inf/extreme-exponent/ESC flag before modifying C (transparent cuBLAS
   * fallback; automatically bypassed while stream-capturing a CUDA graph). */
  bool enable_anomaly_fallback{true};
};

/** POD per-matrix descriptor for heterogeneous grouped FP64 GEMM via Ozaki-INT8.
 *  Each item computes row-major `C_i[m_i, n_i] = alpha * op(A_i) * op(B_i) + beta * C_i`. */
struct GroupedGemmDesc {
  const double* a{nullptr};
  const double* b{nullptr};
  double* c{nullptr};
  std::uint32_t m{0};
  std::uint32_t n{0};
  std::uint32_t k{0};
  std::uint32_t lda{0};
  std::uint32_t ldb{0};
  std::uint32_t ldc{0};
};

struct Stats {
  std::uint64_t calls{0};
  std::uint64_t batched_calls{0};
  std::uint64_t grouped_calls{0};
  std::uint64_t multi_plane_calls{0};
  std::uint64_t fallback_calls{0};
  std::uint64_t local_fallback_calls{0};
  std::uint64_t int8_gemms{0};
  std::uint64_t emulated_flops{0};
  std::size_t workspace_peak_bytes{0};
  std::uint64_t crt_calls{0};
  std::uint64_t crt_wave_calls{0};
};

/** Resolve default Ozaki-INT8 configuration from process environment variables:
 *  - `GQC_OZAKI_MODE`: `off`/`0` disables; `s6`/`s7`/`s8` pins slice count; `crt`/`crt14`/`crt15`/
 *    `crt16` selects Ozaki-II CRT; `auto`/`on`/`1` enables.
 *  - `GQC_OZAKI_SCHEME`: `1` (Ozaki-I base-128) or `2` (Ozaki-II CRT).
 *  - `GQC_OZAKI_CRT_MODULI`: `14`, `15`, or `16` (CRT moduli count when `scheme == 2`).
 *  - `GQC_OZAKI_SLICES`: `6`, `7`, or `8` (overrides slice count when enabled).
 *  - `GQC_OZAKI_MIN_DIM`: positive integer override for `min_dim`.
 *  - `GQC_OZAKI_MIN_MACS`: positive integer override for `min_macs` (`M*N*K*batch`).
 *  - `GQC_OZAKI_WORKSPACE_MIB`: positive integer override for workspace cap in MiB. */
[[nodiscard]] inline Config resolve_config_from_env(int default_slices = 8) noexcept {
  Config cfg{};
  cfg.num_slices = (default_slices >= 6 && default_slices <= 8) ? default_slices : 8;

  if (const char* mode = std::getenv("GQC_OZAKI_MODE"); mode != nullptr && mode[0] != '\0') {
    const std::string_view sv(mode);
    if (sv == "0" || sv == "off" || sv == "OFF" || sv == "false" || sv == "FALSE") {
      cfg.enabled = false;
    } else if (sv == "s6" || sv == "S6" || sv == "6") {
      cfg.enabled = true;
      cfg.num_slices = 6;
    } else if (sv == "s7" || sv == "S7" || sv == "7") {
      cfg.enabled = true;
      cfg.num_slices = 7;
    } else if (sv == "s8" || sv == "S8" || sv == "8" || sv == "1" || sv == "on" || sv == "ON" ||
               sv == "auto" || sv == "AUTO") {
      cfg.enabled = true;
      if (sv == "s8" || sv == "S8" || sv == "8") cfg.num_slices = 8;
    } else if (sv == "crt" || sv == "CRT" || sv == "crt15" || sv == "CRT15") {
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.crt_moduli = 15;
    } else if (sv == "crt14" || sv == "CRT14") {
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.crt_moduli = 14;
    } else if (sv == "crt16" || sv == "CRT16") {
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.crt_moduli = 16;
    }
  }
  if (const char* scheme = std::getenv("GQC_OZAKI_SCHEME");
      scheme != nullptr && scheme[0] != '\0') {
    const int parsed = std::atoi(scheme);
    if (parsed == 1 || parsed == 2) cfg.scheme = parsed;
  }
  if (const char* mods = std::getenv("GQC_OZAKI_CRT_MODULI"); mods != nullptr && mods[0] != '\0') {
    const int parsed = std::atoi(mods);
    if (parsed >= 14 && parsed <= 16) cfg.crt_moduli = parsed;
  }
  if (const char* slices = std::getenv("GQC_OZAKI_SLICES");
      slices != nullptr && slices[0] != '\0') {
    const int parsed = std::atoi(slices);
    if (parsed >= 6 && parsed <= 8) cfg.num_slices = parsed;
  }
  if (const char* md = std::getenv("GQC_OZAKI_MIN_DIM"); md != nullptr && md[0] != '\0') {
    const long long parsed = std::atoll(md);
    if (parsed > 0) cfg.min_dim = static_cast<std::size_t>(parsed);
  }
  if (const char* mm = std::getenv("GQC_OZAKI_MIN_MACS"); mm != nullptr && mm[0] != '\0') {
    const long long parsed = std::atoll(mm);
    if (parsed > 0) {
      cfg.min_macs = static_cast<std::uint64_t>(parsed);
      cfg.min_batched_macs = static_cast<std::uint64_t>(parsed);
    }
  }
  if (const char* bmd = std::getenv("GQC_OZAKI_MIN_BATCHED_DIM");
      bmd != nullptr && bmd[0] != '\0') {
    const long long parsed = std::atoll(bmd);
    if (parsed > 0) cfg.min_batched_dim = static_cast<std::size_t>(parsed);
  }
  if (const char* bmk = std::getenv("GQC_OZAKI_MIN_BATCHED_K"); bmk != nullptr && bmk[0] != '\0') {
    const long long parsed = std::atoll(bmk);
    if (parsed > 0) cfg.min_batched_k = static_cast<std::size_t>(parsed);
  }
  if (const char* bmm = std::getenv("GQC_OZAKI_MIN_BATCHED_MACS");
      bmm != nullptr && bmm[0] != '\0') {
    const long long parsed = std::atoll(bmm);
    if (parsed > 0) cfg.min_batched_macs = static_cast<std::uint64_t>(parsed);
  }
  if (const char* wm = std::getenv("GQC_OZAKI_WORKSPACE_MIB"); wm != nullptr && wm[0] != '\0') {
    const long long parsed = std::atoll(wm);
    if (parsed > 0) cfg.max_workspace_bytes = static_cast<std::size_t>(parsed) << 20;
  }
  if (const char* pb = std::getenv("GQC_OZAKI_PTR_BATCHED"); pb != nullptr && pb[0] != '\0') {
    const std::string_view sv(pb);
    cfg.enable_ptr_batched =
        (sv == "1" || sv == "on" || sv == "ON" || sv == "true" || sv == "TRUE");
  }
  if (const char* gr = std::getenv("GQC_OZAKI_GROUPED"); gr != nullptr && gr[0] != '\0') {
    const std::string_view sv(gr);
    cfg.enable_grouped =
        !(sv == "0" || sv == "off" || sv == "OFF" || sv == "false" || sv == "FALSE");
  }
  return cfg;
}

[[nodiscard]] inline bool is_valid_ozaki_config(const Config& cfg) noexcept {
  if (!cfg.enabled) return false;
  if (cfg.scheme == 2) return (cfg.crt_moduli >= 14 && cfg.crt_moduli <= 16);
  return (cfg.scheme == 1 && cfg.num_slices >= 6 && cfg.num_slices <= 8);
}

/** Decide whether a single `(M, N, K)` GEMM qualifies for Ozaki-INT8 execution. */
[[nodiscard]] inline bool should_use_ozaki(const Config& cfg, std::size_t m, std::size_t n,
                                           std::size_t k) noexcept {
  if (!is_valid_ozaki_config(cfg)) return false;
  if (m < cfg.min_dim || n < cfg.min_dim || k < cfg.min_dim) return false;
  const std::uint64_t mn = static_cast<std::uint64_t>(m) * static_cast<std::uint64_t>(n);
  if (k > 0 && mn > (UINT64_MAX / static_cast<std::uint64_t>(k))) return true;
  return mn * static_cast<std::uint64_t>(k) >= cfg.min_macs;
}

/** Decide whether a batched `(M, N, K) x batch` GEMM qualifies for Ozaki-INT8 execution. */
[[nodiscard]] inline bool should_use_ozaki_batched(const Config& cfg, std::size_t m, std::size_t n,
                                                   std::size_t k, std::size_t batch) noexcept {
  if (!is_valid_ozaki_config(cfg) || batch == 0) return false;
  if (m < cfg.min_batched_dim || n < cfg.min_batched_dim || k < cfg.min_batched_dim) return false;
  if (k < cfg.min_batched_k) return false;
  if (std::max({m, n, k}) < cfg.min_batched_max_dim) return false;
  const std::uint64_t mn = static_cast<std::uint64_t>(m) * static_cast<std::uint64_t>(n);
  if (k > 0 && mn > (UINT64_MAX / static_cast<std::uint64_t>(k))) return true;
  const std::uint64_t mnk = mn * static_cast<std::uint64_t>(k);
  if (batch > 0 && mnk > (UINT64_MAX / static_cast<std::uint64_t>(batch))) return true;
  return mnk * static_cast<std::uint64_t>(batch) >= cfg.min_batched_macs;
}

/** Decide whether a heterogeneous grouped batch qualifies for Ozaki-INT8 execution.
 *  Enforces <= 2x zero-padding overhead relative to exact `total_macs`. */
[[nodiscard]] inline bool should_use_ozaki_grouped(const Config& cfg, std::size_t max_m,
                                                   std::size_t max_n, std::size_t max_k,
                                                   std::size_t count,
                                                   std::uint64_t total_macs) noexcept {
  if (!is_valid_ozaki_config(cfg) || !cfg.enable_grouped || count == 0) return false;
  if (max_m < cfg.min_batched_dim || max_n < cfg.min_batched_dim || max_k < cfg.min_grouped_k)
    return false;
  if (std::max({max_m, max_n, max_k}) < cfg.min_batched_max_dim) return false;
  if (total_macs < cfg.min_grouped_macs) return false;
  const auto pad16 = [](std::size_t x) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>(((x + 15) / 16) * 16);
  };
  const std::uint64_t pm = pad16(max_m);
  const std::uint64_t pn = pad16(max_n);
  const std::uint64_t pk = pad16(max_k);
  if (pm > 0 && pn > UINT64_MAX / pm) return false;
  const std::uint64_t pmn = pm * pn;
  if (pk > 0 && pmn > UINT64_MAX / pk) return false;
  const std::uint64_t pmnk = pmn * pk;
  if (count > 0 && pmnk > UINT64_MAX / static_cast<std::uint64_t>(count)) return false;
  const std::uint64_t padded_macs = pmnk * static_cast<std::uint64_t>(count);
  return total_macs >= (padded_macs + 1) / 2;
}

#if defined(__CUDACC__) || (defined(GENERATIVEQC_HAS_CUDA) && GENERATIVEQC_HAS_CUDA)

/** Reusable bounded device workspace for Ozaki-INT8 FP64 GEMM.
 *
 * Allocates lazily inside a single 256-byte-aligned contiguous slab and frees
 * deterministically on `release()` or destruction. When compiled inside the
 * GenerativeQC library (without `GQC_OZAKI_STANDALONE`), allocations route
 * through `runtime::resource_cuda_malloc` / `resource_cuda_free` inside
 * `DeviceUnpromisedCapacityScope` so `DeviceResourceLedger` accounting remains
 * exact (`live_after == 0`). */
class Workspace {
 public:
  Workspace() = default;
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        capacity_(std::exchange(other.capacity_, 0)),
        device_id_(std::exchange(other.device_id_, -1)),
        ledger_tracked_(std::exchange(other.ledger_tracked_, false)),
        stats_(other.stats_) {}
  Workspace& operator=(Workspace&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = std::exchange(other.ptr_, nullptr);
      capacity_ = std::exchange(other.capacity_, 0);
      device_id_ = std::exchange(other.device_id_, -1);
      ledger_tracked_ = std::exchange(other.ledger_tracked_, false);
      stats_ = other.stats_;
    }
    return *this;
  }
  ~Workspace() noexcept { release(); }

  /** Ensure at least `bytes` of scratch capacity (up to `max_cap_bytes`).
   *  Returns `nullptr` without throwing when VRAM/budget cannot satisfy `min_bytes`. */
  [[nodiscard]] std::byte* acquire(std::size_t requested_bytes, std::size_t max_cap_bytes,
                                   std::size_t* granted_bytes_out = nullptr) noexcept {
    const std::size_t target = std::min(requested_bytes, max_cap_bytes);
    if (target == 0) {
      if (granted_bytes_out) *granted_bytes_out = 0;
      return nullptr;
    }
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
      if (granted_bytes_out) *granted_bytes_out = 0;
      return nullptr;
    }
    if (ptr_ != nullptr && device_id_ == cur_dev && capacity_ >= target) {
      if (granted_bytes_out) *granted_bytes_out = capacity_;
      return ptr_;
    }

    release();

    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      if (granted_bytes_out) *granted_bytes_out = 0;
      return nullptr;
    }
    // Keep >= 32 MiB VRAM margin and respect strict max_device_used_bytes (< 40,000 MiB on L20)
    // so optional Ozaki-II scratch never destabilizes surrounding post-HF phases.
    constexpr std::size_t kMargin = 32ULL << 20;
    constexpr std::size_t kHardUsedCap = sizeof(std::size_t) >= 8
                                             ? static_cast<std::size_t>(40000ULL << 20)
                                             : ~static_cast<std::size_t>(0);
    std::size_t avail = (free_bytes > kMargin) ? (free_bytes - kMargin) : 0;
    const std::size_t used_bytes = (total_bytes > free_bytes) ? (total_bytes - free_bytes) : 0;
    if (used_bytes + kMargin >= kHardUsedCap) {
      if (granted_bytes_out) *granted_bytes_out = 0;
      return nullptr;
    }
    avail = std::min(avail, kHardUsedCap - used_bytes - kMargin);
#if !defined(GQC_OZAKI_STANDALONE)
    const bool tracked = runtime::active_device_resource_ledger != nullptr;
    if (tracked) {
      if (runtime::active_device_resource_ledger->device != cur_dev) {
        if (granted_bytes_out) *granted_bytes_out = 0;
        return nullptr;
      }
      avail = std::min(avail, runtime::device_resource_available(cur_dev));
    }
#endif
    const std::size_t alloc_floor = std::min<std::size_t>(4ULL << 20, max_cap_bytes);
    std::size_t try_bytes = std::min(std::max(target, alloc_floor), avail);
    const std::size_t min_useful = std::min<std::size_t>(target, 1ULL << 20);
    while (try_bytes >= min_useful && try_bytes > 0) {
      void* raw = nullptr;
      cudaError_t err = cudaErrorMemoryAllocation;
#if !defined(GQC_OZAKI_STANDALONE)
      if (tracked) {
        runtime::DeviceUnpromisedCapacityScope optional_cap;
        bool host_oom = false;
        err = runtime::resource_cuda_malloc(&raw, try_bytes, &host_oom);
        if (host_oom) {
          if (granted_bytes_out) *granted_bytes_out = 0;
          return nullptr;
        }
      } else {
        err = cudaMalloc(&raw, try_bytes);
      }
#else
      err = cudaMalloc(&raw, try_bytes);
#endif
      if (err == cudaSuccess && raw != nullptr) {
        ptr_ = static_cast<std::byte*>(raw);
        capacity_ = try_bytes;
        device_id_ = cur_dev;
#if !defined(GQC_OZAKI_STANDALONE)
        ledger_tracked_ = tracked;
#else
        ledger_tracked_ = false;
#endif
        stats_.workspace_peak_bytes = std::max(stats_.workspace_peak_bytes, capacity_);
        if (granted_bytes_out) *granted_bytes_out = capacity_;
        return ptr_;
      }
      (void)cudaGetLastError();
      try_bytes /= 2;
    }
    if (granted_bytes_out) *granted_bytes_out = 0;
    return nullptr;
  }

  /** Release device slab immediately (safe to call from any device context). */
  void release() noexcept {
    if (ptr_ == nullptr) return;
    int prev = -1;
    const bool has_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (has_prev && device_id_ >= 0 && prev != device_id_) (void)cudaSetDevice(device_id_);
#if !defined(GQC_OZAKI_STANDALONE)
    if (ledger_tracked_) {
      (void)runtime::resource_cuda_free(ptr_);
    } else {
      (void)cudaFree(ptr_);
    }
#else
    (void)cudaFree(ptr_);
#endif
    if (has_prev && device_id_ >= 0 && prev != device_id_) (void)cudaSetDevice(prev);
    ptr_ = nullptr;
    capacity_ = 0;
    device_id_ = -1;
    ledger_tracked_ = false;
  }

  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_; }
  [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
  [[nodiscard]] Stats& stats() noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = Stats{}; }

 private:
  std::byte* ptr_{nullptr};
  std::size_t capacity_{0};
  int device_id_{-1};
  bool ledger_tracked_{false};
  Stats stats_{};
};

#endif  // CUDA

}  // namespace generativeqc::tensor::ozaki

#endif  // GENERATIVEQC_TENSOR_CUDA_OZAKI_INT8_HPP
