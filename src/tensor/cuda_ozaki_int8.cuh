#pragma once

#include <cstddef>
#include <cstdint>

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::tensor {

struct OzakiInt8Config {
  int num_slices{
      9};  // S=9 (~63-bit, <1e-16 FP64 exact), S=8 (~56-bit), S=6 (~42-bit), S=16 (112-bit DD)
  int max_k_tile{65536};
  std::size_t min_flops_for_ozaki{2ULL * 1024ULL * 1024ULL * 1024ULL};
  int min_dim_for_ozaki{96};
  std::size_t max_workspace_bytes{512ULL << 20};   // Hard scratch pool cap (512 MiB)
  std::size_t vram_headroom_bytes{2048ULL << 20};  // Keep >= 2 GiB free headroom
  std::size_t max_device_used_bytes{
      sizeof(std::size_t) >= 8
          ? static_cast<std::size_t>(40000ULL << 20)
          : ~static_cast<std::size_t>(0)};  // Stay well below < 42,000 MiB ceiling
  bool force_ozaki{false};
};

struct OzakiInt8Result {
  bool used_ozaki{false};
  int num_slices{0};
  int k_tiles{0};
  int mn_tiles{0};
  int int8_gemm_calls{0};
  int accum_flushes{0};
};

class OzakiInt8Workspace {
 public:
  OzakiInt8Workspace() = default;
  ~OzakiInt8Workspace() noexcept;

  OzakiInt8Workspace(const OzakiInt8Workspace&) = delete;
  OzakiInt8Workspace& operator=(const OzakiInt8Workspace&) = delete;
  OzakiInt8Workspace(OzakiInt8Workspace&& other) noexcept;
  OzakiInt8Workspace& operator=(OzakiInt8Workspace&& other) noexcept;

  void release() noexcept;
  [[nodiscard]] std::size_t allocated_bytes() const noexcept { return total_bytes_; }

  std::int8_t* d_a_slices{nullptr};
  std::int8_t* d_b_slices{nullptr};
  int* d_a_exp{nullptr};
  int* d_b_exp{nullptr};
  std::int32_t* d_p_i32{nullptr};
  double* d_c_hi{nullptr};
  double* d_c_lo{nullptr};
  int* d_status{nullptr};

  std::size_t cap_a_slices{0};
  std::size_t cap_b_slices{0};
  std::size_t cap_a_exp{0};
  std::size_t cap_b_exp{0};
  std::size_t cap_p_i32{0};
  std::size_t cap_c_hi{0};
  std::size_t cap_c_lo{0};
  std::size_t total_bytes_{0};
  int device_id{-1};
  void* last_stream{nullptr};
};

/** Release the calling thread's reusable Ozaki-INT8 scratch workspace immediately (0 MiB drift). */
void release_thread_ozaki_workspace() noexcept;

/** Current allocated device bytes held by the calling thread's Ozaki-INT8 scratch workspace. */
[[nodiscard]] std::size_t thread_ozaki_workspace_bytes() noexcept;

#if GENERATIVEQC_HAS_CUDA

/**
 * Deterministic block-tiled Ozaki-INT8 GEMM on CUDA IMMA Tensor Cores (`CUDA_R_8I -> CUDA_R_32I`).
 *
 * Computes column-major C = alpha * op(A) * op(B) + beta * C with zero-padded 16-aligned IMMA
 * leading dimensions, balanced radix-128 signed INT8 slices in [-64, 64], symmetric diagonal
 * truncation (s + t <= S - 1), automatic VRAM-bounded 2D/K tiling, and provably overflow-free
 * INT32 inner-product tiling.
 *
 * Falls back cleanly to native `cublasDgemm` for small matrices (unless `cfg.force_ozaki`),
 * invalid slice counts, tight VRAM headroom, or workspace allocation failure.
 */
cublasStatus_t ozaki_int8_dgemm_col_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                          bool trans_b, int m, int n, int k, double alpha,
                                          const double* d_a, int lda, const double* d_b, int ldb,
                                          double beta, double* d_c, int ldc,
                                          const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                          OzakiInt8Result* stats = nullptr);

/** Row-major wrapper delegating via C^T = alpha * op(B)^T * op(A)^T + beta * C^T. */
cublasStatus_t ozaki_int8_dgemm_row_major(cublasHandle_t handle, cudaStream_t stream, bool trans_a,
                                          bool trans_b, int m, int n, int k, double alpha,
                                          const double* d_a, int lda, const double* d_b, int ldb,
                                          double beta, double* d_c, int ldc,
                                          const OzakiInt8Config& cfg, OzakiInt8Workspace& ws,
                                          OzakiInt8Result* stats = nullptr);

/**
 * Unified zero-risk FP64 GEMM dispatcher (column-major, cuBLAS argument convention).
 *
 * Dispatches to deterministic Ozaki-INT8 S=8 (56-bit) on a bounded thread-local scratch pool
 * (`<= 512 MiB`, strict VRAM ceiling `< 40,000 MiB`) if and only if calibrated profitability
 * gates hold (`flops >= 2 * 512^3`, `min(m, n, k) >= 64`, host pointer mode, safe VRAM headroom);
 * otherwise invokes native `cublasDgemm` directly with zero extra allocation.
 * If `stream == nullptr`, queries `cublasGetStream(handle, &stream)`.
 */
cublasStatus_t ozaki_dgemm_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                         cublasOperation_t op_a, cublasOperation_t op_b, int m,
                                         int n, int k, const double* alpha, const double* d_a,
                                         int lda, const double* d_b, int ldb, const double* beta,
                                         double* d_c, int ldc);

/** Row-major convenience wrapper around `ozaki_dgemm_if_profitable`. */
cublasStatus_t ozaki_dgemm_row_major_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                                   bool trans_a, bool trans_b, int m, int n, int k,
                                                   double alpha, const double* d_a, int lda,
                                                   const double* d_b, int ldb, double beta,
                                                   double* d_c, int ldc);

/**
 * 112-bit Ozaki-INT8 S=16 Double-Double GEMM on CUDA IMMA Tensor Cores (column-major).
 *
 * Extracts 16 balanced radix-128 signed INT8 slices (`[-64, 64]`, 112-bit precision), runs all
 * 136 pairs `(s + t <= 15)` via `cublasGemmEx(INT8 -> INT32)` with provably overflow-free INT32
 * tiling (`<= 2^30`), accumulates diagonals `d = 15..0` via exact Knuth two-sum 106-bit `(hi, lo)`
 * arithmetic (immune to FMA contraction), and finalizes `alpha * (hi, lo) + beta * C` to `d_c`
 * (and optionally full 106-bit `(d_c_hi_out, d_c_lo_out)` when non-null).
 *
 * Returns `CUBLAS_STATUS_SUCCESS` with `stats->used_ozaki = true` on execution; if VRAM headroom
 * is insufficient or inputs cannot be tiled within budget, leaves `d_c` untouched and returns
 * `CUBLAS_STATUS_ALLOC_FAILED` (with `stats->used_ozaki = false`) so the caller can fall back to
 * scalar `dd_gemm_cuda` with zero precision loss.
 */
cublasStatus_t ozaki_dd_gemm_s16_col_major(
    cublasHandle_t handle, cudaStream_t stream, bool trans_a, bool trans_b, int m, int n, int k,
    double alpha, const double* d_a, int lda, const double* d_b, int ldb, double beta, double* d_c,
    int ldc, const OzakiInt8Config& cfg, OzakiInt8Workspace& ws, OzakiInt8Result* stats = nullptr,
    double* d_c_hi_out = nullptr, double* d_c_lo_out = nullptr);

/** Row-major wrapper for `ozaki_dd_gemm_s16_col_major`. */
cublasStatus_t ozaki_dd_gemm_s16_row_major(
    cublasHandle_t handle, cudaStream_t stream, bool trans_a, bool trans_b, int m, int n, int k,
    double alpha, const double* d_a, int lda, const double* d_b, int ldb, double beta, double* d_c,
    int ldc, const OzakiInt8Config& cfg, OzakiInt8Workspace& ws, OzakiInt8Result* stats = nullptr,
    double* d_c_hi_out = nullptr, double* d_c_lo_out = nullptr);

/** Thread-local bounded scratch wrapper for `ozaki_dd_gemm_s16_row_major` (for `dd_gemm_cuda`). */
cublasStatus_t ozaki_dd_gemm_s16_row_major_pooled(cublasHandle_t handle, cudaStream_t stream,
                                                  bool trans_a, bool trans_b, int m, int n, int k,
                                                  double alpha, const double* d_a, int lda,
                                                  const double* d_b, int ldb, double beta,
                                                  double* d_c, int ldc,
                                                  OzakiInt8Result* stats = nullptr);

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::tensor
