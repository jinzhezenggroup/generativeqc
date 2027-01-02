#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#include "tensor/cuda_ozaki_ii.cuh"

namespace generativeqc::tensor::ozaki_ii {

namespace {

std::atomic<std::uint64_t> g_local_fallback_calls{0};
std::atomic<std::uint64_t> g_pooled_crt_calls{0};
std::atomic<std::uint64_t> g_pooled_fallback_calls{0};

void ensure_stats_file_hook() noexcept {
  static const bool hooked = []() {
    const char* path = std::getenv("GQC_OZAKI2_STATS_FILE");
    if (path == nullptr || path[0] == '\0') return false;
    std::atexit([]() {
      const char* p = std::getenv("GQC_OZAKI2_STATS_FILE");
      if (p == nullptr || p[0] == '\0') return;
      if (FILE* f = std::fopen(p, "w")) {
        std::fprintf(
            f, "{\"crt_calls\":%llu,\"fallback_calls\":%llu,\"local_fallback_calls\":%llu}\n",
            static_cast<unsigned long long>(g_pooled_crt_calls.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(
                g_pooled_fallback_calls.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(
                g_local_fallback_calls.load(std::memory_order_relaxed)));
        std::fclose(f);
      }
    });
    return true;
  }();
  (void)hooked;
}

ozaki::Workspace& thread_ws() noexcept {
  ensure_stats_file_hook();
  thread_local ozaki::Workspace ws;
  return ws;
}

bool& thread_exact_fp64_flag() noexcept {
  thread_local bool exact = false;
  return exact;
}

bool ozaki2_env_disabled() noexcept {
  static const bool disabled = []() {
    for (const char* name : {"GQC_OZAKI_DISABLE", "GENERATIVEQC_OZAKI2_DISABLE"}) {
      const char* v = std::getenv(name);
      if (v != nullptr && v[0] != '\0') {
        const std::string_view sv(v);
        if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON") return true;
      }
    }
    const char* m = std::getenv("GQC_OZAKI_MODE");
    if (m != nullptr && m[0] != '\0') {
      const std::string_view sv(m);
      if (sv == "0" || sv == "off" || sv == "OFF" || sv == "false" || sv == "FALSE") return true;
    }
    return false;
  }();
  return disabled;
}

int resolve_fp64_crt_moduli() noexcept {
  static const int s = []() {
    if (const char* v = std::getenv("GQC_OZAKI_CRT_MODULI"); v != nullptr && v[0] != '\0') {
      const int parsed = std::atoi(v);
      if (parsed >= kMinModuli && parsed <= kMaxModuli) return parsed;
    }
    return 16;  // Default s = 16 (125.48 bits, ~60 bits/op, +7 guard bits over FP64)
  }();
  return s;
}

// Mode 2 (32-bit fixed-mantissa SGEMM) gate: off by default on SM89 where native SIMT FP32
// runs ~45-59 TFLOPS vs ~20 TFLOPS for s=8 INT8 IMMA; opt-in via GQC_OZAKI2_SGEMM=1|s6|s7|s8
// for higher-precision (+7.3 bit) fixed-mantissa inner solves or L20 crossover benchmarking.
int resolve_f32_crt_mode() noexcept {
  static const int s = []() {
    const char* v = std::getenv("GQC_OZAKI2_SGEMM");
    if (v == nullptr || v[0] == '\0') return 0;
    const std::string_view sv(v);
    if (sv == "0" || sv == "off" || sv == "OFF" || sv == "false" || sv == "FALSE") return 0;
    if (sv == "s6" || sv == "S6" || sv == "6") return 6;
    if (sv == "s7" || sv == "S7" || sv == "7") return 7;
    if (sv == "s8" || sv == "S8" || sv == "8" || sv == "1" || sv == "on" || sv == "ON" ||
        sv == "true" || sv == "TRUE") {
      return 8;
    }
    return 0;
  }();
  return s;
}

// On GPUs with full-rate native FP64 Tensor Cores (e.g., SM80 A100, SM90 H100, SM100 B200,
// where single-to-double perf ratio <= 4), native cublasDgemm outperforms 16-modulus INT8 CRT
// emulation and avoids its ~256 MiB workspace, whereas 1:64 FP64 GPUs (e.g., SM89/SM120
// workstation and inference architectures, perf ratio == 64) keep ordinary FP64 Ozaki-II CRT16.
// Stateless per-call attribute query avoids static multi-GPU races and never consumes unrelated
// sticky CUDA errors; query failure returns kQueryError so callers fail closed without writing
// caller outputs.
enum class DeviceFp64Policy : int { kUseOzakiCrt16 = 0, kPreferNativeFp64 = 1, kQueryError = 2 };

DeviceFp64Policy query_device_fp64_policy() noexcept {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return DeviceFp64Policy::kQueryError;
  int major = 0;
  int fp_ratio = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, dev) !=
          cudaSuccess) {
    return DeviceFp64Policy::kQueryError;
  }
  return (major >= 8 && fp_ratio > 0 && fp_ratio <= 4) ? DeviceFp64Policy::kPreferNativeFp64
                                                       : DeviceFp64Policy::kUseOzakiCrt16;
}

// Non-copyable RAII guard that aligns `handle` to an explicit non-null `target` stream for the
// duration of dispatch (both native cuBLAS bypass and Ozaki-II CRT16) and deterministically
// restores the prior bound stream on scope exit. A null `target` inherits the handle's stream.
class ScopedCublasStreamGuard {
 public:
  ScopedCublasStreamGuard(cublasHandle_t handle, cudaStream_t target) noexcept : handle_(handle) {
    if (handle_ == nullptr || target == nullptr) return;
    if (cublasGetStream(handle_, &prev_) != CUBLAS_STATUS_SUCCESS) {
      ok_ = false;
      return;
    }
    if (prev_ != target) {
      if (cublasSetStream(handle_, target) != CUBLAS_STATUS_SUCCESS) {
        ok_ = false;
        return;
      }
      switched_ = true;
    }
  }
  ~ScopedCublasStreamGuard() noexcept {
    if (switched_) {
      (void)cublasSetStream(handle_, prev_);
    }
  }
  ScopedCublasStreamGuard(const ScopedCublasStreamGuard&) = delete;
  ScopedCublasStreamGuard& operator=(const ScopedCublasStreamGuard&) = delete;
  [[nodiscard]] bool ok() const noexcept { return ok_; }

 private:
  cublasHandle_t handle_{nullptr};
  cudaStream_t prev_{nullptr};
  bool switched_{false};
  bool ok_{true};
};

// Populates the production FP64 Ozaki-II config for the current device.
// Returns false on CUDA device/attribute query failure so entry points fail closed.
bool make_production_fp64_cfg(ozaki::Config& cfg) noexcept {
  ensure_stats_file_hook();
  cfg = ozaki::Config{};
  cfg.scheme = 2;
  cfg.crt_moduli = resolve_fp64_crt_moduli();
  cfg.min_dim = 64;
  cfg.min_macs = 64ULL << 20;  // 64M MACs (~128M FLOPs; well past L20 SM89 crossover)
  cfg.min_batched_dim = 32;
  cfg.min_batched_max_dim = 96;
  cfg.min_batched_k = 64;
  cfg.min_batched_macs = 64ULL << 20;
  cfg.max_workspace_bytes = 256ULL << 20;
  cfg.max_k_tile = kHardMaxKTile;
  cfg.min_effective_bits = 55;  // Explicit ESC guard: guarantee >= 55 bits/op (> IEEE FP64 53 bits)
  cfg.enable_anomaly_fallback = true;
  if (ozaki2_env_disabled() || thread_exact_fp64_flag()) {
    cfg.enabled = false;
    return true;
  }
  const DeviceFp64Policy policy = query_device_fp64_policy();
  if (policy == DeviceFp64Policy::kQueryError) {
    cfg.enabled = false;
    return false;
  }
  cfg.enabled = (policy == DeviceFp64Policy::kUseOzakiCrt16);
  return true;
}

}  // namespace

void release_thread_ozaki_ii_workspace() noexcept { thread_ws().release(); }

std::size_t thread_ozaki_ii_workspace_bytes() noexcept { return thread_ws().capacity_bytes(); }

void record_process_ozaki_ii_local_fallback(std::uint64_t delta) noexcept {
  ensure_stats_file_hook();
  g_local_fallback_calls.fetch_add(delta, std::memory_order_relaxed);
}

std::uint64_t process_ozaki_ii_local_fallback_count() noexcept {
  return g_local_fallback_calls.load(std::memory_order_relaxed);
}

void reset_process_ozaki_ii_local_fallback_count() noexcept {
  g_local_fallback_calls.store(0, std::memory_order_relaxed);
}

bool set_thread_ozaki_ii_exact_fp64(bool exact) noexcept {
  bool& flag = thread_exact_fp64_flag();
  const bool prev = flag;
  flag = exact;
  return prev;
}

cublasStatus_t dgemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                              ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                              bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                              double alpha, const double* a, std::size_t lda, const double* b,
                              std::size_t ldb, double beta, double* c, std::size_t ldc) noexcept {
  return dgemm_rm(handle, stream, workspace, cfg, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb,
                  beta, c, ldc);
}

cublasStatus_t dgemm_strided_batched_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                              ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                              bool trans_a, bool trans_b, std::size_t m,
                                              std::size_t n, std::size_t k, double alpha,
                                              const double* a, std::size_t lda, long long stride_a,
                                              const double* b, std::size_t ldb, long long stride_b,
                                              double beta, double* c, std::size_t ldc,
                                              long long stride_c, std::size_t batch) noexcept {
  return dgemm_strided_batched_rm(handle, stream, workspace, cfg, trans_a, trans_b, m, n, k, alpha,
                                  a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c,
                                  batch);
}

cublasStatus_t dgemm_ptr_batched_cm_entry(cublasHandle_t handle, cudaStream_t stream,
                                          ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                          cublasOperation_t op_a, cublasOperation_t op_b,
                                          std::size_t m_cm, std::size_t n_cm, std::size_t k_cm,
                                          double alpha, const double* const* a_array,
                                          std::size_t lda, const double* const* b_array,
                                          std::size_t ldb, double beta, double* const* c_array,
                                          std::size_t ldc, std::size_t batch) noexcept {
  return dgemm_ptr_batched_cm(handle, stream, workspace, cfg, op_a, op_b, m_cm, n_cm, k_cm, alpha,
                              a_array, lda, b_array, ldb, beta, c_array, ldc, batch);
}

cublasStatus_t dgemm_grouped_rm_entry(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, bool trans_a, bool trans_b, const ozaki::GroupedGemmDesc* d_descs,
    const ozaki::GroupedGemmDesc* h_descs, std::size_t count, std::size_t max_m, std::size_t max_n,
    std::size_t max_k, std::uint64_t total_macs, double alpha, double beta) noexcept {
  return dgemm_grouped_rm(handle, stream, workspace, cfg, trans_a, trans_b, d_descs, h_descs, count,
                          max_m, max_n, max_k, total_macs, alpha, beta);
}

cublasStatus_t sgemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                              ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                              bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                              float alpha, const float* a, std::size_t lda, const float* b,
                              std::size_t ldb, float beta, float* c, std::size_t ldc) noexcept {
  return sgemm_rm(handle, stream, workspace, cfg, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb,
                  beta, c, ldc);
}

cublasStatus_t dd_gemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                                bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                                double alpha, const double* a, std::size_t lda, const double* b,
                                std::size_t ldb, double beta, double* c, std::size_t ldc,
                                double* c_hi_out, double* c_lo_out) noexcept {
  return dd_gemm_rm(handle, stream, workspace, cfg, trans_a, trans_b, m, n, k, alpha, a, lda, b,
                    ldb, beta, c, ldc, c_hi_out, c_lo_out);
}

cublasStatus_t mode2_product_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                      ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                      std::size_t m1, std::size_t m2, std::size_t k1,
                                      std::size_t k2, double alpha, const double* a,
                                      std::size_t lda, const double* x, std::size_t ldx,
                                      const double* b, std::size_t ldb, double beta, double* y,
                                      std::size_t ldy) noexcept {
  return mode2_product_rm(handle, stream, workspace, cfg, m1, m2, k1, k2, alpha, a, lda, x, ldx, b,
                          ldb, beta, y, ldy);
}

cublasStatus_t mode2_product_strided_batched_rm_entry(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t k1, std::size_t k2,
    double alpha, const double* a, std::size_t lda, long long stride_a, const double* x,
    std::size_t ldx, long long stride_x, const double* b, std::size_t ldb, long long stride_b,
    double beta, double* y, std::size_t ldy, long long stride_y, std::size_t batch) noexcept {
  return mode2_product_strided_batched_rm(handle, stream, workspace, cfg, m1, m2, k1, k2, alpha, a,
                                          lda, stride_a, x, ldx, stride_x, b, ldb, stride_b, beta,
                                          y, ldy, stride_y, batch);
}

cublasStatus_t mode3_tucker_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                     ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                     std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
                                     std::size_t k2, std::size_t k3, double alpha, const double* x,
                                     const double* a, std::size_t lda, const double* b,
                                     std::size_t ldb, const double* c, std::size_t ldc, double beta,
                                     double* y) noexcept {
  return mode3_tucker_rm(handle, stream, workspace, cfg, m1, m2, m3, k1, k2, k3, alpha, x, a, lda,
                         b, ldb, c, ldc, beta, y);
}

cublasStatus_t mode3_tucker_strided_batched_rm_entry(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
    std::size_t k2, std::size_t k3, double alpha, const double* x, long long stride_x,
    const double* a, std::size_t lda, long long stride_a, const double* b, std::size_t ldb,
    long long stride_b, const double* c, std::size_t ldc, long long stride_c, double beta,
    double* y, long long stride_y, std::size_t batch) noexcept {
  return mode3_tucker_strided_batched_rm(handle, stream, workspace, cfg, m1, m2, m3, k1, k2, k3,
                                         alpha, x, stride_x, a, lda, stride_a, b, ldb, stride_b, c,
                                         ldc, stride_c, beta, y, stride_y, batch);
}

cublasStatus_t ozaki_ii_dgemm_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                            cublasOperation_t op_a, cublasOperation_t op_b, int m,
                                            int n, int k, const double* alpha, const double* d_a,
                                            int lda, const double* d_b, int ldb, const double* beta,
                                            double* d_c, int ldc) noexcept {
  if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
  ozaki::Config cfg{};
  if (!make_production_fp64_cfg(cfg)) return CUBLAS_STATUS_EXECUTION_FAILED;
  ScopedCublasStreamGuard stream_guard(handle, stream);
  if (!stream_guard.ok()) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (!cfg.enabled || handle == nullptr || alpha == nullptr || beta == nullptr || d_a == nullptr ||
      d_b == nullptr || d_c == nullptr || d_c == d_a || d_c == d_b ||
      (op_a != CUBLAS_OP_N && op_a != CUBLAS_OP_T) ||
      (op_b != CUBLAS_OP_N && op_b != CUBLAS_OP_T) ||
      !ozaki::should_use_ozaki(cfg, static_cast<std::size_t>(n), static_cast<std::size_t>(m),
                               static_cast<std::size_t>(k))) {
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
  // Col-major C[m,n] = opA(A) * opB(B) <=> Row-major C^T[n,m] = opB(B)^T * opA(A)^T.
  auto& ws = thread_ws();
  const auto crt0 = ws.stats().crt_calls;
  const auto fb0 = ws.stats().fallback_calls;
  const cublasStatus_t st =
      dgemm_rm(handle, stream, ws, cfg, op_b == CUBLAS_OP_T, op_a == CUBLAS_OP_T,
               static_cast<std::size_t>(n), static_cast<std::size_t>(m),
               static_cast<std::size_t>(k), *alpha, d_b, static_cast<std::size_t>(ldb), d_a,
               static_cast<std::size_t>(lda), *beta, d_c, static_cast<std::size_t>(ldc));
  g_pooled_crt_calls.fetch_add(ws.stats().crt_calls - crt0, std::memory_order_relaxed);
  g_pooled_fallback_calls.fetch_add(ws.stats().fallback_calls - fb0, std::memory_order_relaxed);
  return st;
}

cublasStatus_t ozaki_ii_dgemm_row_major_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                                      bool trans_a, bool trans_b, int m, int n,
                                                      int k, double alpha, const double* d_a,
                                                      int lda, const double* d_b, int ldb,
                                                      double beta, double* d_c, int ldc) noexcept {
  if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
  ozaki::Config cfg{};
  if (!make_production_fp64_cfg(cfg)) return CUBLAS_STATUS_EXECUTION_FAILED;
  ScopedCublasStreamGuard stream_guard(handle, stream);
  if (!stream_guard.ok()) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (!cfg.enabled || handle == nullptr || d_a == nullptr || d_b == nullptr || d_c == nullptr ||
      d_c == d_a || d_c == d_b ||
      !ozaki::should_use_ozaki(cfg, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
                               static_cast<std::size_t>(k))) {
    return detail::fallback_dgemm_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), d_b,
        static_cast<std::size_t>(ldb), beta, d_c, static_cast<std::size_t>(ldc));
  }
  if (stream == nullptr && cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
    return detail::fallback_dgemm_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), d_b,
        static_cast<std::size_t>(ldb), beta, d_c, static_cast<std::size_t>(ldc));
  }
  auto& ws = thread_ws();
  const auto crt0 = ws.stats().crt_calls;
  const auto fb0 = ws.stats().fallback_calls;
  const cublasStatus_t st =
      dgemm_rm(handle, stream, ws, cfg, trans_a, trans_b, static_cast<std::size_t>(m),
               static_cast<std::size_t>(n), static_cast<std::size_t>(k), alpha, d_a,
               static_cast<std::size_t>(lda), d_b, static_cast<std::size_t>(ldb), beta, d_c,
               static_cast<std::size_t>(ldc));
  g_pooled_crt_calls.fetch_add(ws.stats().crt_calls - crt0, std::memory_order_relaxed);
  g_pooled_fallback_calls.fetch_add(ws.stats().fallback_calls - fb0, std::memory_order_relaxed);
  return st;
}

cublasStatus_t ozaki_ii_dgemm_strided_batched_rm_if_profitable(
    cublasHandle_t handle, cudaStream_t stream, bool trans_a, bool trans_b, int m, int n, int k,
    double alpha, const double* d_a, int lda, long long stride_a, const double* d_b, int ldb,
    long long stride_b, double beta, double* d_c, int ldc, long long stride_c, int batch) noexcept {
  if (m <= 0 || n <= 0 || k <= 0 || batch <= 0) return CUBLAS_STATUS_SUCCESS;
  ozaki::Config cfg{};
  if (!make_production_fp64_cfg(cfg)) return CUBLAS_STATUS_EXECUTION_FAILED;
  ScopedCublasStreamGuard stream_guard(handle, stream);
  if (!stream_guard.ok()) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (!cfg.enabled || handle == nullptr || d_a == nullptr || d_b == nullptr || d_c == nullptr ||
      d_c == d_a || d_c == d_b ||
      !ozaki::should_use_ozaki_batched(cfg, static_cast<std::size_t>(m),
                                       static_cast<std::size_t>(n), static_cast<std::size_t>(k),
                                       static_cast<std::size_t>(batch))) {
    return detail::fallback_dgemm_strided_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), stride_a, d_b,
        static_cast<std::size_t>(ldb), stride_b, beta, d_c, static_cast<std::size_t>(ldc), stride_c,
        static_cast<std::size_t>(batch));
  }
  if (stream == nullptr && cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
    return detail::fallback_dgemm_strided_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), stride_a, d_b,
        static_cast<std::size_t>(ldb), stride_b, beta, d_c, static_cast<std::size_t>(ldc), stride_c,
        static_cast<std::size_t>(batch));
  }
  auto& ws = thread_ws();
  const auto crt0 = ws.stats().crt_calls;
  const auto fb0 = ws.stats().fallback_calls;
  const cublasStatus_t st = dgemm_strided_batched_rm(
      handle, stream, ws, cfg, trans_a, trans_b, static_cast<std::size_t>(m),
      static_cast<std::size_t>(n), static_cast<std::size_t>(k), alpha, d_a,
      static_cast<std::size_t>(lda), stride_a, d_b, static_cast<std::size_t>(ldb), stride_b, beta,
      d_c, static_cast<std::size_t>(ldc), stride_c, static_cast<std::size_t>(batch));
  g_pooled_crt_calls.fetch_add(ws.stats().crt_calls - crt0, std::memory_order_relaxed);
  g_pooled_fallback_calls.fetch_add(ws.stats().fallback_calls - fb0, std::memory_order_relaxed);
  return st;
}

cublasStatus_t ozaki_ii_sgemm_row_major_if_enabled(cublasHandle_t handle, cudaStream_t stream,
                                                   bool trans_a, bool trans_b, int m, int n, int k,
                                                   float alpha, const float* d_a, int lda,
                                                   const float* d_b, int ldb, float beta,
                                                   float* d_c, int ldc) noexcept {
  if (m <= 0 || n <= 0 || k <= 0) return CUBLAS_STATUS_SUCCESS;
  const int f32_s = resolve_f32_crt_mode();
  constexpr int kMinSgemmDim = 256;
  constexpr std::uint64_t kMinSgemmMacs = 256ULL << 20;
  const std::uint64_t macs =
      static_cast<std::uint64_t>(m) * static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
  if (f32_s == 0 || ozaki2_env_disabled() || handle == nullptr || d_a == nullptr ||
      d_b == nullptr || d_c == nullptr || d_c == d_a || d_c == d_b || m < kMinSgemmDim ||
      n < kMinSgemmDim || k < kMinSgemmDim || macs < kMinSgemmMacs) {
    return detail::fallback_sgemm_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), d_b,
        static_cast<std::size_t>(ldb), beta, d_c, static_cast<std::size_t>(ldc));
  }
  if (stream == nullptr && cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
    return detail::fallback_sgemm_rm(
        handle, trans_a, trans_b, static_cast<std::size_t>(m), static_cast<std::size_t>(n),
        static_cast<std::size_t>(k), alpha, d_a, static_cast<std::size_t>(lda), d_b,
        static_cast<std::size_t>(ldb), beta, d_c, static_cast<std::size_t>(ldc));
  }
  ozaki::Config cfg{};
  cfg.enabled = true;
  cfg.scheme = 2;
  cfg.f32_crt_moduli = f32_s;
  cfg.max_workspace_bytes = 256ULL << 20;
  cfg.enable_anomaly_fallback = true;
  return sgemm_rm(handle, stream, thread_ws(), cfg, trans_a, trans_b, static_cast<std::size_t>(m),
                  static_cast<std::size_t>(n), static_cast<std::size_t>(k), alpha, d_a,
                  static_cast<std::size_t>(lda), d_b, static_cast<std::size_t>(ldb), beta, d_c,
                  static_cast<std::size_t>(ldc));
}

cublasStatus_t ozaki_ii_dd_gemm_row_major_pooled(cublasHandle_t handle, cudaStream_t stream,
                                                 bool trans_a, bool trans_b, int m, int n, int k,
                                                 double alpha, const double* d_a, int lda,
                                                 const double* d_b, int ldb, double beta,
                                                 double* d_c, int ldc) noexcept {
  if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;
  if (ozaki2_env_disabled() || handle == nullptr || d_a == nullptr || d_b == nullptr ||
      d_c == nullptr || d_c == d_a || d_c == d_b) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  if (stream == nullptr && cublasGetStream(handle, &stream) != CUBLAS_STATUS_SUCCESS) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  ozaki::Config cfg{};
  cfg.enabled = true;
  cfg.scheme = 2;
  cfg.dd_crt_moduli = kDDModuli;
  cfg.max_workspace_bytes = 512ULL << 20;
  cfg.enable_anomaly_fallback = true;
  return dd_gemm_rm(handle, stream, thread_ws(), cfg, trans_a, trans_b, static_cast<std::size_t>(m),
                    static_cast<std::size_t>(n), static_cast<std::size_t>(k), alpha, d_a,
                    static_cast<std::size_t>(lda), d_b, static_cast<std::size_t>(ldb), beta, d_c,
                    static_cast<std::size_t>(ldc));
}

}  // namespace generativeqc::tensor::ozaki_ii
