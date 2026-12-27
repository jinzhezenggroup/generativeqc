#include "tensor/cpu_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "core/finite_reductions.hpp"
#include "tensor/cpu_gemm_compensated.hpp"
#ifdef __EMSCRIPTEN__
#include <new>
#include <string>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#ifdef __EMSCRIPTEN_PTHREADS__
#include "runtime/web_threads.hpp"
#endif

#include "runtime/web_phase_profile.hpp"
#include "tensor/cpu/lp64_provider.hpp"
#else
#include <system_error>
#include <thread>
#endif

#include "solver/cpu/symmetric_eigen.hpp"

#ifndef GENERATIVEQC_HAS_OPENBLAS
#define GENERATIVEQC_HAS_OPENBLAS 0
#endif
#ifndef GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
#define GENERATIVEQC_OPENBLAS_SCIPY_PREFIX 0
#endif
#ifndef GENERATIVEQC_OPENBLAS_HAS_LAPACKE
#define GENERATIVEQC_OPENBLAS_HAS_LAPACKE 0
#endif
#ifndef GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS
#define GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS 0
#endif
#ifndef GENERATIVEQC_OPENBLAS_LOCAL_THREADS_UNPREFIXED
#define GENERATIVEQC_OPENBLAS_LOCAL_THREADS_UNPREFIXED 0
#endif
#ifndef GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS
#define GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS 0
#endif

#if GENERATIVEQC_HAS_OPENBLAS
#include <cblas.h>
#if GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS && GENERATIVEQC_OPENBLAS_LOCAL_THREADS_UNPREFIXED
// Some prefixed distributions declare only the prefixed spelling while their
// shared library exports the ordinary extension. CMake verifies this exact ABI.
extern "C" int openblas_set_num_threads_local(int);
#endif
#if GENERATIVEQC_OPENBLAS_HAS_LAPACKE
#include "tensor/openblas_lapacke.hpp"
#endif
#endif

namespace generativeqc::tensor {
namespace {

bool transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU GEMM transpose must be N or T");
}

bool gemv_transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU GEMV transpose must be N or T");
}

bool syrk_transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU SYRK transpose must be N or T");
}

bool syr2k_transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU SYR2K transpose must be N or T");
}

bool symm_left_side(char value) {
  if (value == 'L' || value == 'l') return true;
  if (value == 'R' || value == 'r') return false;
  throw std::invalid_argument("CPU SYMM side must be L or R");
}

bool symm_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU SYMM triangle must be U or L");
}

bool syr_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU SYR triangle must be U or L");
}

bool syr2_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU SYR2 triangle must be U or L");
}

bool upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU SYRK triangle must be U or L");
}

bool syr2k_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU SYR2K triangle must be U or L");
}

bool trsm_left_side(char value) {
  if (value == 'L' || value == 'l') return true;
  if (value == 'R' || value == 'r') return false;
  throw std::invalid_argument("CPU TRSM side must be L or R");
}

bool trsm_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU TRSM triangle must be U or L");
}

bool trsm_transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU TRSM transpose must be N or T");
}

bool trsm_unit_diagonal(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'N' || value == 'n') return false;
  throw std::invalid_argument("CPU TRSM diagonal must be U or N");
}

bool trmm_left_side(char value) {
  if (value == 'L' || value == 'l') return true;
  if (value == 'R' || value == 'r') return false;
  throw std::invalid_argument("CPU TRMM side must be L or R");
}

bool trmm_upper_triangle(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'L' || value == 'l') return false;
  throw std::invalid_argument("CPU TRMM triangle must be U or L");
}

bool trmm_transpose(char value) {
  if (value == 'N' || value == 'n') return false;
  if (value == 'T' || value == 't') return true;
  throw std::invalid_argument("CPU TRMM transpose must be N or T");
}

bool trmm_unit_diagonal(char value) {
  if (value == 'U' || value == 'u') return true;
  if (value == 'N' || value == 'n') return false;
  throw std::invalid_argument("CPU TRMM diagonal must be U or N");
}

void validate_plan(const CpuLinalgPlan& plan) {
  if (plan.provider_threads < 1)
    throw std::invalid_argument("CPU linear algebra thread count must be positive");
  if (plan.thread_ownership == CpuLinalgThreadOwnership::task_parallel &&
      plan.provider_threads != 1)
    throw std::invalid_argument("task-parallel CPU linear algebra requires single-thread provider");
}

std::size_t checked_matrix_elements(std::size_t rows, std::size_t columns) {
  if (columns && rows > std::numeric_limits<std::size_t>::max() / sizeof(double) / columns)
    throw std::length_error("CPU matrix storage extent overflows");
  return rows * columns;
}

std::size_t checked_float_matrix_elements(std::size_t rows, std::size_t columns) {
  if (columns && rows > std::numeric_limits<std::size_t>::max() / sizeof(float) / columns)
    throw std::length_error("CPU single-precision matrix storage extent overflows");
  return rows * columns;
}

void sgemm_microkernel_4x8(std::size_t kc, const float* __restrict__ ap,
                           const float* __restrict__ bp, float* __restrict__ c_tile,
                           std::size_t ldc, float alpha, std::size_t mr, std::size_t nr) noexcept {
#if defined(__EMSCRIPTEN__) && defined(__wasm_simd128__)
  v128_t c00 = wasm_f32x4_splat(0.0f);
  v128_t c01 = wasm_f32x4_splat(0.0f);
  v128_t c10 = wasm_f32x4_splat(0.0f);
  v128_t c11 = wasm_f32x4_splat(0.0f);
  v128_t c20 = wasm_f32x4_splat(0.0f);
  v128_t c21 = wasm_f32x4_splat(0.0f);
  v128_t c30 = wasm_f32x4_splat(0.0f);
  v128_t c31 = wasm_f32x4_splat(0.0f);

  std::size_t p = 0;
  for (; p + 2 <= kc; p += 2) {
    const v128_t b0_0 = wasm_v128_load(bp);
    const v128_t b1_0 = wasm_v128_load(bp + 4);
    const v128_t a0_0 = wasm_v128_load32_splat(ap + 0);
    const v128_t a1_0 = wasm_v128_load32_splat(ap + 1);
    const v128_t a2_0 = wasm_v128_load32_splat(ap + 2);
    const v128_t a3_0 = wasm_v128_load32_splat(ap + 3);
    c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(a0_0, b0_0));
    c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(a0_0, b1_0));
    c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(a1_0, b0_0));
    c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(a1_0, b1_0));
    c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(a2_0, b0_0));
    c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(a2_0, b1_0));
    c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(a3_0, b0_0));
    c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(a3_0, b1_0));

    const v128_t b0_1 = wasm_v128_load(bp + 8);
    const v128_t b1_1 = wasm_v128_load(bp + 12);
    const v128_t a0_1 = wasm_v128_load32_splat(ap + 4);
    const v128_t a1_1 = wasm_v128_load32_splat(ap + 5);
    const v128_t a2_1 = wasm_v128_load32_splat(ap + 6);
    const v128_t a3_1 = wasm_v128_load32_splat(ap + 7);
    c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(a0_1, b0_1));
    c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(a0_1, b1_1));
    c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(a1_1, b0_1));
    c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(a1_1, b1_1));
    c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(a2_1, b0_1));
    c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(a2_1, b1_1));
    c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(a3_1, b0_1));
    c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(a3_1, b1_1));
    ap += 8;
    bp += 16;
  }
  for (; p < kc; ++p) {
    const v128_t b0 = wasm_v128_load(bp);
    const v128_t b1 = wasm_v128_load(bp + 4);
    const v128_t a0 = wasm_v128_load32_splat(ap + 0);
    const v128_t a1 = wasm_v128_load32_splat(ap + 1);
    const v128_t a2 = wasm_v128_load32_splat(ap + 2);
    const v128_t a3 = wasm_v128_load32_splat(ap + 3);
    c00 = wasm_f32x4_add(c00, wasm_f32x4_mul(a0, b0));
    c01 = wasm_f32x4_add(c01, wasm_f32x4_mul(a0, b1));
    c10 = wasm_f32x4_add(c10, wasm_f32x4_mul(a1, b0));
    c11 = wasm_f32x4_add(c11, wasm_f32x4_mul(a1, b1));
    c20 = wasm_f32x4_add(c20, wasm_f32x4_mul(a2, b0));
    c21 = wasm_f32x4_add(c21, wasm_f32x4_mul(a2, b1));
    c30 = wasm_f32x4_add(c30, wasm_f32x4_mul(a3, b0));
    c31 = wasm_f32x4_add(c31, wasm_f32x4_mul(a3, b1));
    ap += 4;
    bp += 8;
  }

  const v128_t va = wasm_f32x4_splat(alpha);
  c00 = wasm_f32x4_mul(c00, va);
  c01 = wasm_f32x4_mul(c01, va);
  c10 = wasm_f32x4_mul(c10, va);
  c11 = wasm_f32x4_mul(c11, va);
  c20 = wasm_f32x4_mul(c20, va);
  c21 = wasm_f32x4_mul(c21, va);
  c30 = wasm_f32x4_mul(c30, va);
  c31 = wasm_f32x4_mul(c31, va);

  if (mr == 4 && nr == 8) {
    float* r0 = c_tile;
    float* r1 = c_tile + ldc;
    float* r2 = c_tile + 2 * ldc;
    float* r3 = c_tile + 3 * ldc;
    wasm_v128_store(r0, wasm_f32x4_add(wasm_v128_load(r0), c00));
    wasm_v128_store(r0 + 4, wasm_f32x4_add(wasm_v128_load(r0 + 4), c01));
    wasm_v128_store(r1, wasm_f32x4_add(wasm_v128_load(r1), c10));
    wasm_v128_store(r1 + 4, wasm_f32x4_add(wasm_v128_load(r1 + 4), c11));
    wasm_v128_store(r2, wasm_f32x4_add(wasm_v128_load(r2), c20));
    wasm_v128_store(r2 + 4, wasm_f32x4_add(wasm_v128_load(r2 + 4), c21));
    wasm_v128_store(r3, wasm_f32x4_add(wasm_v128_load(r3), c30));
    wasm_v128_store(r3 + 4, wasm_f32x4_add(wasm_v128_load(r3 + 4), c31));
    return;
  }
  alignas(16) float tmp[32];
  wasm_v128_store(tmp + 0, c00);
  wasm_v128_store(tmp + 4, c01);
  wasm_v128_store(tmp + 8, c10);
  wasm_v128_store(tmp + 12, c11);
  wasm_v128_store(tmp + 16, c20);
  wasm_v128_store(tmp + 20, c21);
  wasm_v128_store(tmp + 24, c30);
  wasm_v128_store(tmp + 28, c31);
  for (std::size_t r = 0; r < mr; ++r)
    for (std::size_t j = 0; j < nr; ++j) c_tile[r * ldc + j] += tmp[r * 8 + j];
#else
  float acc[4][8] = {};
  for (std::size_t p = 0; p < kc; ++p) {
    for (std::size_t r = 0; r < 4; ++r) {
      const float a_r = ap[r];
      for (std::size_t j = 0; j < 8; ++j) acc[r][j] += a_r * bp[j];
    }
    ap += 4;
    bp += 8;
  }
  for (std::size_t r = 0; r < mr; ++r)
    for (std::size_t j = 0; j < nr; ++j) c_tile[r * ldc + j] += alpha * acc[r][j];
#endif
}

void blocked_sgemm_strided(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k,
                           const float* a, std::size_t lda, const float* b, std::size_t ldb,
                           float* c, std::size_t ldc, float alpha, float beta) {
  if (beta == 0.0f) {
    for (std::size_t i = 0; i < m; ++i) std::fill_n(c + i * ldc, n, 0.0f);
  } else if (beta != 1.0f) {
    for (std::size_t i = 0; i < m; ++i) {
      float* row = c + i * ldc;
      for (std::size_t j = 0; j < n; ++j) row[j] *= beta;
    }
  }
  if (alpha == 0.0f || k == 0 || m == 0 || n == 0) return;

  if (static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) < 1024.0) {
    for (std::size_t i = 0; i < m; ++i) {
      float* ci = c + i * ldc;
      for (std::size_t j = 0; j < n; ++j) {
        float sum = 0.0f;
        for (std::size_t p = 0; p < k; ++p) {
          const float av = ta ? a[p * lda + i] : a[i * lda + p];
          const float bv = tb ? b[j * ldb + p] : b[p * ldb + j];
          sum += av * bv;
        }
        ci[j] += alpha * sum;
      }
    }
    return;
  }

  constexpr std::size_t kMc = 64;
  constexpr std::size_t kNc = 128;
  constexpr std::size_t kKc = 128;
  constexpr std::size_t kMr = 4;
  constexpr std::size_t kNr = 8;

  std::vector<float> a_pack(kMc * kKc);
  std::vector<float> b_pack(kKc * kNc);

  for (std::size_t j0 = 0; j0 < n; j0 += kNc) {
    const std::size_t nc = std::min(kNc, n - j0);
    for (std::size_t p0 = 0; p0 < k; p0 += kKc) {
      const std::size_t kc = std::min(kKc, k - p0);
      // Pack B[p0..p0+kc, j0..j0+nc] into contiguous kc x 8 micro-panels.
      for (std::size_t jb = 0; jb < nc; jb += kNr) {
        const std::size_t nr = std::min(kNr, nc - jb);
        float* dst = b_pack.data() + jb * kc;
        if (!tb) {
          for (std::size_t p = 0; p < kc; ++p) {
            const float* src = b + (p0 + p) * ldb + (j0 + jb);
            for (std::size_t j = 0; j < nr; ++j) dst[p * kNr + j] = src[j];
            for (std::size_t j = nr; j < kNr; ++j) dst[p * kNr + j] = 0.0f;
          }
        } else {
          for (std::size_t p = 0; p < kc; ++p) {
            for (std::size_t j = 0; j < nr; ++j)
              dst[p * kNr + j] = b[(j0 + jb + j) * ldb + (p0 + p)];
            for (std::size_t j = nr; j < kNr; ++j) dst[p * kNr + j] = 0.0f;
          }
        }
      }
      for (std::size_t i0 = 0; i0 < m; i0 += kMc) {
        const std::size_t mc = std::min(kMc, m - i0);
        // Pack A[i0..i0+mc, p0..p0+kc] into contiguous 4 x kc micro-panels.
        for (std::size_t ib = 0; ib < mc; ib += kMr) {
          const std::size_t mr = std::min(kMr, mc - ib);
          float* dst = a_pack.data() + ib * kc;
          if (!ta) {
            for (std::size_t p = 0; p < kc; ++p) {
              for (std::size_t r = 0; r < mr; ++r)
                dst[p * kMr + r] = a[(i0 + ib + r) * lda + (p0 + p)];
              for (std::size_t r = mr; r < kMr; ++r) dst[p * kMr + r] = 0.0f;
            }
          } else {
            for (std::size_t p = 0; p < kc; ++p) {
              const float* src = a + (p0 + p) * lda + (i0 + ib);
              for (std::size_t r = 0; r < mr; ++r) dst[p * kMr + r] = src[r];
              for (std::size_t r = mr; r < kMr; ++r) dst[p * kMr + r] = 0.0f;
            }
          }
        }
        for (std::size_t jb = 0; jb < nc; jb += kNr) {
          const std::size_t nr = std::min(kNr, nc - jb);
          const float* bp = b_pack.data() + jb * kc;
          for (std::size_t ib = 0; ib < mc; ib += kMr) {
            const std::size_t mr = std::min(kMr, mc - ib);
            const float* ap = a_pack.data() + ib * kc;
            sgemm_microkernel_4x8(kc, ap, bp, c + (i0 + ib) * ldc + (j0 + jb), ldc, alpha, mr, nr);
          }
        }
      }
    }
  }
}

void scalar_gemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, const double* a,
                 const double* b, double* c, double alpha, double beta) {
  // Initialize/scale C up front (avoiding 0.0 * NaN when beta == 0.0) so the
  // specialized (ta, tb) kernels below use L1-blocked, contiguous,
  // auto-vectorizable inner loops without per-element transpose branches.
  const std::size_t mn = m * n;
  if (beta == 0.0) {
    std::fill_n(c, mn, 0.0);
  } else if (beta != 1.0) {
    for (std::size_t idx = 0; idx < mn; ++idx) c[idx] *= beta;
  }
  if (alpha == 0.0 || k == 0 || mn == 0) return;

  constexpr std::size_t kBlockN = 128;
  constexpr std::size_t kBlockK = 64;

  if (!ta && !tb) {
    for (std::size_t j0 = 0; j0 < n; j0 += kBlockN) {
      const std::size_t jn = std::min(kBlockN, n - j0);
      for (std::size_t p0 = 0; p0 < k; p0 += kBlockK) {
        const std::size_t pk = std::min(kBlockK, k - p0);
        std::size_t i = 0;
        for (; i + 4 <= m; i += 4) {
          double* __restrict__ c0 = c + (i + 0) * n + j0;
          double* __restrict__ c1 = c + (i + 1) * n + j0;
          double* __restrict__ c2 = c + (i + 2) * n + j0;
          double* __restrict__ c3 = c + (i + 3) * n + j0;
          const double* __restrict__ a0 = a + (i + 0) * k + p0;
          const double* __restrict__ a1 = a + (i + 1) * k + p0;
          const double* __restrict__ a2 = a + (i + 2) * k + p0;
          const double* __restrict__ a3 = a + (i + 3) * k + p0;
          for (std::size_t p = 0; p < pk; ++p) {
            const double v0 = alpha * a0[p];
            const double v1 = alpha * a1[p];
            const double v2 = alpha * a2[p];
            const double v3 = alpha * a3[p];
            const double* __restrict__ bp = b + (p0 + p) * n + j0;
            for (std::size_t j = 0; j < jn; ++j) {
              const double bv = bp[j];
              c0[j] += v0 * bv;
              c1[j] += v1 * bv;
              c2[j] += v2 * bv;
              c3[j] += v3 * bv;
            }
          }
        }
        for (; i < m; ++i) {
          double* __restrict__ ci = c + i * n + j0;
          const double* __restrict__ ai = a + i * k + p0;
          for (std::size_t p = 0; p < pk; ++p) {
            const double aip = alpha * ai[p];
            if (aip == 0.0) continue;
            const double* __restrict__ bp = b + (p0 + p) * n + j0;
            for (std::size_t j = 0; j < jn; ++j) ci[j] += aip * bp[j];
          }
        }
      }
    }
  } else if (ta && !tb) {
    for (std::size_t j0 = 0; j0 < n; j0 += kBlockN) {
      const std::size_t jn = std::min(kBlockN, n - j0);
      for (std::size_t p0 = 0; p0 < k; p0 += kBlockK) {
        const std::size_t pk = std::min(kBlockK, k - p0);
        std::size_t i = 0;
        for (; i + 4 <= m; i += 4) {
          double* __restrict__ c0 = c + (i + 0) * n + j0;
          double* __restrict__ c1 = c + (i + 1) * n + j0;
          double* __restrict__ c2 = c + (i + 2) * n + j0;
          double* __restrict__ c3 = c + (i + 3) * n + j0;
          for (std::size_t p = 0; p < pk; ++p) {
            const double* __restrict__ ap = a + (p0 + p) * m + i;
            const double v0 = alpha * ap[0];
            const double v1 = alpha * ap[1];
            const double v2 = alpha * ap[2];
            const double v3 = alpha * ap[3];
            const double* __restrict__ bp = b + (p0 + p) * n + j0;
            for (std::size_t j = 0; j < jn; ++j) {
              const double bv = bp[j];
              c0[j] += v0 * bv;
              c1[j] += v1 * bv;
              c2[j] += v2 * bv;
              c3[j] += v3 * bv;
            }
          }
        }
        for (; i < m; ++i) {
          double* __restrict__ ci = c + i * n + j0;
          for (std::size_t p = 0; p < pk; ++p) {
            const double api = alpha * a[(p0 + p) * m + i];
            if (api == 0.0) continue;
            const double* __restrict__ bp = b + (p0 + p) * n + j0;
            for (std::size_t j = 0; j < jn; ++j) ci[j] += api * bp[j];
          }
        }
      }
    }
  } else if (!ta && tb) {
    // 4x4 register-tiled (N, T) GEMM: loads each A/B row once per 4x4 output tile,
    // cutting memory traffic 4x vs 4x1.
    std::size_t i = 0;
    for (; i + 4 <= m; i += 4) {
      double* __restrict__ c0 = c + (i + 0) * n;
      double* __restrict__ c1 = c + (i + 1) * n;
      double* __restrict__ c2 = c + (i + 2) * n;
      double* __restrict__ c3 = c + (i + 3) * n;
      const double* __restrict__ a0 = a + (i + 0) * k;
      const double* __restrict__ a1 = a + (i + 1) * k;
      const double* __restrict__ a2 = a + (i + 2) * k;
      const double* __restrict__ a3 = a + (i + 3) * k;
      std::size_t j = 0;
      for (; j + 4 <= n; j += 4) {
        const double* __restrict__ b0 = b + (j + 0) * k;
        const double* __restrict__ b1 = b + (j + 1) * k;
        const double* __restrict__ b2 = b + (j + 2) * k;
        const double* __restrict__ b3 = b + (j + 3) * k;
        double s00 = 0.0, s01 = 0.0, s02 = 0.0, s03 = 0.0;
        double s10 = 0.0, s11 = 0.0, s12 = 0.0, s13 = 0.0;
        double s20 = 0.0, s21 = 0.0, s22 = 0.0, s23 = 0.0;
        double s30 = 0.0, s31 = 0.0, s32 = 0.0, s33 = 0.0;
        for (std::size_t p = 0; p < k; ++p) {
          const double va0 = a0[p], va1 = a1[p], va2 = a2[p], va3 = a3[p];
          const double vb0 = b0[p], vb1 = b1[p], vb2 = b2[p], vb3 = b3[p];
          s00 += va0 * vb0;
          s01 += va0 * vb1;
          s02 += va0 * vb2;
          s03 += va0 * vb3;
          s10 += va1 * vb0;
          s11 += va1 * vb1;
          s12 += va1 * vb2;
          s13 += va1 * vb3;
          s20 += va2 * vb0;
          s21 += va2 * vb1;
          s22 += va2 * vb2;
          s23 += va2 * vb3;
          s30 += va3 * vb0;
          s31 += va3 * vb1;
          s32 += va3 * vb2;
          s33 += va3 * vb3;
        }
        c0[j + 0] += alpha * s00;
        c0[j + 1] += alpha * s01;
        c0[j + 2] += alpha * s02;
        c0[j + 3] += alpha * s03;
        c1[j + 0] += alpha * s10;
        c1[j + 1] += alpha * s11;
        c1[j + 2] += alpha * s12;
        c1[j + 3] += alpha * s13;
        c2[j + 0] += alpha * s20;
        c2[j + 1] += alpha * s21;
        c2[j + 2] += alpha * s22;
        c2[j + 3] += alpha * s23;
        c3[j + 0] += alpha * s30;
        c3[j + 1] += alpha * s31;
        c3[j + 2] += alpha * s32;
        c3[j + 3] += alpha * s33;
      }
      for (; j < n; ++j) {
        const double* __restrict__ bj = b + j * k;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (std::size_t p = 0; p < k; ++p) {
          const double bv = bj[p];
          s0 += a0[p] * bv;
          s1 += a1[p] * bv;
          s2 += a2[p] * bv;
          s3 += a3[p] * bv;
        }
        c0[j] += alpha * s0;
        c1[j] += alpha * s1;
        c2[j] += alpha * s2;
        c3[j] += alpha * s3;
      }
    }
    for (; i < m; ++i) {
      double* __restrict__ ci = c + i * n;
      const double* __restrict__ ai = a + i * k;
      for (std::size_t j = 0; j < n; ++j) {
        const double* __restrict__ bj = b + j * k;
        double sum = 0.0;
        for (std::size_t p = 0; p < k; ++p) sum += ai[p] * bj[p];
        ci[j] += alpha * sum;
      }
    }
  } else {
    for (std::size_t i = 0; i < m; ++i) {
      double* __restrict__ ci = c + i * n;
      for (std::size_t j = 0; j < n; ++j) {
        const double* __restrict__ bj = b + j * k;
        double sum = 0.0;
        for (std::size_t p = 0; p < k; ++p) sum += a[p * m + i] * bj[p];
        ci[j] += alpha * sum;
      }
    }
  }
}

void scalar_gemv(bool trans, std::size_t m, std::size_t n, const double* a, const double* x,
                 double* y, double alpha, double beta) {
  const std::size_t output_size = trans ? n : m;
  const std::size_t input_size = trans ? m : n;
  for (std::size_t i = 0; i < output_size; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < input_size; ++j) {
      const double av = trans ? a[j * n + i] : a[i * n + j];
      sum += av * x[j];
    }
    y[i] = beta == 0.0 ? alpha * sum : alpha * sum + beta * y[i];
  }
}

void scalar_ger(std::size_t m, std::size_t n, const double* x, const double* y, double* a,
                double alpha) {
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) a[i * n + j] += alpha * x[i] * y[j];
}

void scalar_symm(bool left, bool upper, std::size_t m, std::size_t n, const double* a,
                 const double* b, double* c, double alpha, double beta) {
  const std::size_t order = left ? m : n;
  const auto symmetric_value = [&](std::size_t row, std::size_t column) {
    if (upper) {
      if (row > column) std::swap(row, column);
    } else if (row < column) {
      std::swap(row, column);
    }
    return a[row * order + column];
  };
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      if (left) {
        for (std::size_t p = 0; p < m; ++p) sum += symmetric_value(i, p) * b[p * n + j];
      } else {
        for (std::size_t p = 0; p < n; ++p) sum += b[i * n + p] * symmetric_value(p, j);
      }
      const std::size_t index = i * n + j;
      c[index] = beta == 0.0 ? alpha * sum : alpha * sum + beta * c[index];
    }
  }
}

void scalar_syr(bool upper, std::size_t n, const double* x, double* a, double alpha) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t first_column = upper ? i : 0;
    const std::size_t last_column = upper ? n : i + 1;
    for (std::size_t j = first_column; j < last_column; ++j) a[i * n + j] += alpha * x[i] * x[j];
  }
}

void scalar_syr2(bool upper, std::size_t n, const double* x, const double* y, double* a,
                 double alpha) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t first_column = upper ? i : 0;
    const std::size_t last_column = upper ? n : i + 1;
    // Scale first, as in DSYR2: unscaled products can overflow or underflow
    // even when the requested rank update is representable in binary64.
    const double scaled_x = alpha * x[i];
    const double scaled_y = alpha * y[i];
    for (std::size_t j = first_column; j < last_column; ++j)
      a[i * n + j] = a[i * n + j] + scaled_x * y[j] + scaled_y * x[j];
  }
}

void scalar_syrk(bool upper, bool trans, std::size_t n, std::size_t k, const double* a, double* c,
                 double alpha, double beta) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t first_column = upper ? i : 0;
    const std::size_t last_column = upper ? n : i + 1;
    for (std::size_t j = first_column; j < last_column; ++j) {
      double sum = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double ai = trans ? a[p * n + i] : a[i * k + p];
        const double aj = trans ? a[p * n + j] : a[j * k + p];
        sum += ai * aj;
      }
      const std::size_t index = i * n + j;
      c[index] = beta == 0.0 ? alpha * sum : alpha * sum + beta * c[index];
    }
  }
}

void scalar_syr2k(bool upper, bool trans, std::size_t n, std::size_t k, const double* a,
                  const double* b, double* c, double alpha, double beta) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t first_column = upper ? i : 0;
    const std::size_t last_column = upper ? n : i + 1;
    for (std::size_t j = first_column; j < last_column; ++j) {
      double sum = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double ai = trans ? a[p * n + i] : a[i * k + p];
        const double aj = trans ? a[p * n + j] : a[j * k + p];
        const double bi = trans ? b[p * n + i] : b[i * k + p];
        const double bj = trans ? b[p * n + j] : b[j * k + p];
        sum += ai * bj + bi * aj;
      }
      const std::size_t index = i * n + j;
      c[index] = beta == 0.0 ? alpha * sum : alpha * sum + beta * c[index];
    }
  }
}

void scalar_trsm(bool left, bool upper, bool trans, bool unit_diagonal, std::size_t m,
                 std::size_t n, const double* a, double* b, double alpha) {
  const std::size_t order = left ? m : n;
  const bool effective_upper = trans ? !upper : upper;
  const auto a_value = [&](std::size_t row, std::size_t column) {
    return trans ? a[column * order + row] : a[row * order + column];
  };

  if (alpha != 1.0)
    for (std::size_t index = 0; index < m * n; ++index) b[index] *= alpha;

  if (left) {
    for (std::size_t column = 0; column < n; ++column) {
      for (std::size_t step = 0; step < m; ++step) {
        const std::size_t row = effective_upper ? m - 1 - step : step;
        double value = b[row * n + column];
        if (effective_upper) {
          for (std::size_t p = row + 1; p < m; ++p) value -= a_value(row, p) * b[p * n + column];
        } else {
          for (std::size_t p = 0; p < row; ++p) value -= a_value(row, p) * b[p * n + column];
        }
        if (!unit_diagonal) value /= a_value(row, row);
        b[row * n + column] = value;
      }
    }
    return;
  }

  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t step = 0; step < n; ++step) {
      const std::size_t column = effective_upper ? step : n - 1 - step;
      double value = b[row * n + column];
      if (effective_upper) {
        for (std::size_t p = 0; p < column; ++p) value -= b[row * n + p] * a_value(p, column);
      } else {
        for (std::size_t p = column + 1; p < n; ++p) value -= b[row * n + p] * a_value(p, column);
      }
      if (!unit_diagonal) value /= a_value(column, column);
      b[row * n + column] = value;
    }
  }
}

void scalar_trmm(bool left, bool upper, bool trans, bool unit_diagonal, std::size_t m,
                 std::size_t n, const double* a, double* b, double alpha) {
  const std::size_t order = left ? m : n;
  const auto a_value = [&](std::size_t row, std::size_t column) {
    if (row == column && unit_diagonal) return 1.0;
    const std::size_t stored_row = trans ? column : row;
    const std::size_t stored_column = trans ? row : column;
    const bool stored = upper ? stored_column >= stored_row : stored_column <= stored_row;
    return stored ? a[stored_row * order + stored_column] : 0.0;
  };
  const std::vector<double> input(b, b + m * n);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double sum = 0.0;
      if (left) {
        for (std::size_t p = 0; p < m; ++p) sum += a_value(i, p) * input[p * n + j];
      } else {
        for (std::size_t p = 0; p < n; ++p) sum += input[i * n + p] * a_value(p, j);
      }
      b[i * n + j] = alpha * sum;
    }
  }
}

int scalar_cholesky_lower(double* matrix, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    double diagonal = matrix[j * n + j];
    for (std::size_t p = 0; p < j; ++p) {
      const double value = matrix[j * n + p];
      diagonal -= value * value;
    }
    if (!(diagonal > 0.0) || !std::isfinite(diagonal)) return static_cast<int>(j + 1);
    const double root = std::sqrt(diagonal);
    matrix[j * n + j] = root;
    for (std::size_t i = j + 1; i < n; ++i) {
      double value = matrix[i * n + j];
      for (std::size_t p = 0; p < j; ++p) value -= matrix[i * n + p] * matrix[j * n + p];
      matrix[i * n + j] = value / root;
    }
  }
  return 0;
}

#if GENERATIVEQC_HAS_OPENBLAS
[[maybe_unused]] void openblas_set_local_threads(int threads) {
#if GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX && !GENERATIVEQC_OPENBLAS_LOCAL_THREADS_UNPREFIXED
  (void)scipy_openblas_set_num_threads_local(threads);
#else
  (void)openblas_set_num_threads_local(threads);
#endif
#else
  (void)threads;
#endif
}

[[maybe_unused]] int openblas_set_local_threads_return_previous(int threads) {
#if GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX && !GENERATIVEQC_OPENBLAS_LOCAL_THREADS_UNPREFIXED
  return scipy_openblas_set_num_threads_local(threads);
#else
  return openblas_set_num_threads_local(threads);
#endif
#else
  (void)threads;
  return 0;
#endif
}

[[maybe_unused]] int openblas_get_global_threads() {
#if GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  return scipy_openblas_get_num_threads();
#else
  return openblas_get_num_threads();
#endif
#else
  return 0;
#endif
}

[[maybe_unused]] void openblas_set_global_threads(int threads) {
#if GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_openblas_set_num_threads(threads);
#else
  openblas_set_num_threads(threads);
#endif
#else
  (void)threads;
#endif
}

[[maybe_unused]] std::mutex& openblas_global_thread_mutex() {
  static std::mutex mutex;
  return mutex;
}

class OpenBlasThreadGuard {
 public:
  explicit OpenBlasThreadGuard(const CpuLinalgPlan& plan) {
#if GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS
    previous_ = openblas_set_local_threads_return_previous(plan.provider_threads);
    local_ = true;
#elif GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS
    if (plan.thread_ownership != CpuLinalgThreadOwnership::provider_parallel)
      throw std::runtime_error(
          "OpenBLAS build lacks thread-local control; use provider-parallel ownership");
    global_lock_ = std::unique_lock<std::mutex>(openblas_global_thread_mutex());
    previous_ = openblas_get_global_threads();
    if (previous_ != plan.provider_threads) {
      openblas_set_global_threads(plan.provider_threads);
      global_changed_ = true;
    }
#else
    (void)plan;
    throw std::runtime_error("OpenBLAS provider lacks runtime thread control");
#endif
  }
  OpenBlasThreadGuard(const OpenBlasThreadGuard&) = delete;
  OpenBlasThreadGuard& operator=(const OpenBlasThreadGuard&) = delete;
  ~OpenBlasThreadGuard() {
    if (local_) openblas_set_local_threads(previous_);
    if (global_changed_) openblas_set_global_threads(previous_);
  }

 private:
  int previous_{1};
  bool local_{};
  bool global_changed_{};
  std::unique_lock<std::mutex> global_lock_;
};

void openblas_gemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, const double* a,
                   const double* b, double* c, double alpha, double beta,
                   const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit || k > limit)
    throw std::length_error("OpenBLAS GEMM dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto trans_a = ta ? CblasTrans : CblasNoTrans;
  const auto trans_b = tb ? CblasTrans : CblasNoTrans;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dgemm(CblasRowMajor, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                    static_cast<int>(k), alpha, a, static_cast<int>(ta ? m : k), b,
                    static_cast<int>(tb ? k : n), beta, c, static_cast<int>(n));
#else
  cblas_dgemm(CblasRowMajor, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
              static_cast<int>(k), alpha, a, static_cast<int>(ta ? m : k), b,
              static_cast<int>(tb ? k : n), beta, c, static_cast<int>(n));
#endif
}

#if defined(CBLAS_H) || defined(CBLAS_ENUM_DEFINED_H)
void openblas_sgemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k, const float* a,
                    const float* b, float* c, float alpha, float beta, const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit || k > limit)
    throw std::length_error("OpenBLAS SGEMM dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto trans_a = ta ? CblasTrans : CblasNoTrans;
  const auto trans_b = tb ? CblasTrans : CblasNoTrans;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_sgemm(CblasRowMajor, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                    static_cast<int>(k), alpha, a, static_cast<int>(ta ? m : k), b,
                    static_cast<int>(tb ? k : n), beta, c, static_cast<int>(n));
#else
  cblas_sgemm(CblasRowMajor, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
              static_cast<int>(k), alpha, a, static_cast<int>(ta ? m : k), b,
              static_cast<int>(tb ? k : n), beta, c, static_cast<int>(n));
#endif
}
#endif

void openblas_gemv(bool trans, std::size_t m, std::size_t n, const double* a, const double* x,
                   double* y, double alpha, double beta, const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit) throw std::length_error("OpenBLAS GEMV dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto transpose_a = trans ? CblasTrans : CblasNoTrans;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dgemv(CblasRowMajor, transpose_a, static_cast<int>(m), static_cast<int>(n), alpha, a,
                    static_cast<int>(n), x, 1, beta, y, 1);
#else
  cblas_dgemv(CblasRowMajor, transpose_a, static_cast<int>(m), static_cast<int>(n), alpha, a,
              static_cast<int>(n), x, 1, beta, y, 1);
#endif
}

void openblas_ger(std::size_t m, std::size_t n, const double* x, const double* y, double* a,
                  double alpha, const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit) throw std::length_error("OpenBLAS GER dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dger(CblasRowMajor, static_cast<int>(m), static_cast<int>(n), alpha, x, 1, y, 1, a,
                   static_cast<int>(n));
#else
  cblas_dger(CblasRowMajor, static_cast<int>(m), static_cast<int>(n), alpha, x, 1, y, 1, a,
             static_cast<int>(n));
#endif
}

void openblas_symm(bool left, bool upper, std::size_t m, std::size_t n, const double* a,
                   const double* b, double* c, double alpha, double beta,
                   const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit) throw std::length_error("OpenBLAS SYMM dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto side = left ? CblasLeft : CblasRight;
  const auto triangle = upper ? CblasUpper : CblasLower;
  const int order = static_cast<int>(left ? m : n);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dsymm(CblasRowMajor, side, triangle, static_cast<int>(m), static_cast<int>(n), alpha,
                    a, order, b, static_cast<int>(n), beta, c, static_cast<int>(n));
#else
  cblas_dsymm(CblasRowMajor, side, triangle, static_cast<int>(m), static_cast<int>(n), alpha, a,
              order, b, static_cast<int>(n), beta, c, static_cast<int>(n));
#endif
}

void openblas_syr(bool upper, std::size_t n, const double* x, double* a, double alpha,
                  const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n > limit) throw std::length_error("OpenBLAS SYR dimension exceeds int range");
  OpenBlasThreadGuard guard(plan);
  const auto triangle = upper ? CblasUpper : CblasLower;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dsyr(CblasRowMajor, triangle, static_cast<int>(n), alpha, x, 1, a,
                   static_cast<int>(n));
#else
  cblas_dsyr(CblasRowMajor, triangle, static_cast<int>(n), alpha, x, 1, a, static_cast<int>(n));
#endif
}

void openblas_syr2(bool upper, std::size_t n, const double* x, const double* y, double* a,
                   double alpha, const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n > limit) throw std::length_error("OpenBLAS SYR2 dimension exceeds int range");
  OpenBlasThreadGuard guard(plan);
  const auto triangle = upper ? CblasUpper : CblasLower;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dsyr2(CblasRowMajor, triangle, static_cast<int>(n), alpha, x, 1, y, 1, a,
                    static_cast<int>(n));
#else
  cblas_dsyr2(CblasRowMajor, triangle, static_cast<int>(n), alpha, x, 1, y, 1, a,
              static_cast<int>(n));
#endif
}

void openblas_syrk(bool upper, bool trans, std::size_t n, std::size_t k, const double* a, double* c,
                   double alpha, double beta, const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n > limit || k > limit) throw std::length_error("OpenBLAS SYRK dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto triangle = upper ? CblasUpper : CblasLower;
  const auto transpose_a = trans ? CblasTrans : CblasNoTrans;
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dsyrk(CblasRowMajor, triangle, transpose_a, static_cast<int>(n), static_cast<int>(k),
                    alpha, a, static_cast<int>(trans ? n : k), beta, c, static_cast<int>(n));
#else
  cblas_dsyrk(CblasRowMajor, triangle, transpose_a, static_cast<int>(n), static_cast<int>(k), alpha,
              a, static_cast<int>(trans ? n : k), beta, c, static_cast<int>(n));
#endif
}

void openblas_syr2k(bool upper, bool trans, std::size_t n, std::size_t k, const double* a,
                    const double* b, double* c, double alpha, double beta,
                    const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n > limit || k > limit) throw std::length_error("OpenBLAS SYR2K dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto triangle = upper ? CblasUpper : CblasLower;
  const auto transpose_ab = trans ? CblasTrans : CblasNoTrans;
  const int leading_dimension = static_cast<int>(trans ? n : k);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dsyr2k(CblasRowMajor, triangle, transpose_ab, static_cast<int>(n),
                     static_cast<int>(k), alpha, a, leading_dimension, b, leading_dimension, beta,
                     c, static_cast<int>(n));
#else
  cblas_dsyr2k(CblasRowMajor, triangle, transpose_ab, static_cast<int>(n), static_cast<int>(k),
               alpha, a, leading_dimension, b, leading_dimension, beta, c, static_cast<int>(n));
#endif
}

void openblas_trsm(bool left, bool upper, bool trans, bool unit_diagonal, std::size_t m,
                   std::size_t n, const double* a, double* b, double alpha,
                   const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit) throw std::length_error("OpenBLAS TRSM dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto side = left ? CblasLeft : CblasRight;
  const auto triangle = upper ? CblasUpper : CblasLower;
  const auto transpose_a = trans ? CblasTrans : CblasNoTrans;
  const auto diagonal = unit_diagonal ? CblasUnit : CblasNonUnit;
  const int order = static_cast<int>(left ? m : n);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dtrsm(CblasRowMajor, side, triangle, transpose_a, diagonal, static_cast<int>(m),
                    static_cast<int>(n), alpha, a, order, b, static_cast<int>(n));
#else
  cblas_dtrsm(CblasRowMajor, side, triangle, transpose_a, diagonal, static_cast<int>(m),
              static_cast<int>(n), alpha, a, order, b, static_cast<int>(n));
#endif
}

void openblas_trmm(bool left, bool upper, bool trans, bool unit_diagonal, std::size_t m,
                   std::size_t n, const double* a, double* b, double alpha,
                   const CpuLinalgPlan& plan) {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (m > limit || n > limit) throw std::length_error("OpenBLAS TRMM dimensions exceed int range");
  OpenBlasThreadGuard guard(plan);
  const auto side = left ? CblasLeft : CblasRight;
  const auto triangle = upper ? CblasUpper : CblasLower;
  const auto transpose_a = trans ? CblasTrans : CblasNoTrans;
  const auto diagonal = unit_diagonal ? CblasUnit : CblasNonUnit;
  const int order = static_cast<int>(left ? m : n);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  scipy_cblas_dtrmm(CblasRowMajor, side, triangle, transpose_a, diagonal, static_cast<int>(m),
                    static_cast<int>(n), alpha, a, order, b, static_cast<int>(n));
#else
  cblas_dtrmm(CblasRowMajor, side, triangle, transpose_a, diagonal, static_cast<int>(m),
              static_cast<int>(n), alpha, a, order, b, static_cast<int>(n));
#endif
}

int openblas_cholesky_lower(double* matrix, std::size_t n, const CpuLinalgPlan& plan) {
#if GENERATIVEQC_OPENBLAS_HAS_LAPACKE
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("OpenBLAS Cholesky dimension exceeds int range");
  OpenBlasThreadGuard guard(plan);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  return static_cast<int>(scipy_LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', static_cast<int>(n), matrix,
                                               static_cast<int>(n)));
#else
  return static_cast<int>(
      LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', static_cast<int>(n), matrix, static_cast<int>(n)));
#endif
#else
  (void)matrix;
  (void)n;
  (void)plan;
  throw std::runtime_error("OpenBLAS provider was built without LAPACKE");
#endif
}

CpuSymmetricEigenResult openblas_symmetric_eigen(std::vector<double> matrix, std::size_t n,
                                                 const CpuLinalgPlan& plan) {
#if GENERATIVEQC_OPENBLAS_HAS_LAPACKE
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("OpenBLAS eigensolver dimension exceeds int range");
  std::vector<double> values(n);
  OpenBlasThreadGuard guard(plan);
#if GENERATIVEQC_OPENBLAS_SCIPY_PREFIX
  const int info =
      static_cast<int>(scipy_LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', static_cast<int>(n),
                                            matrix.data(), static_cast<int>(n), values.data()));
#else
  const int info =
      static_cast<int>(LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', static_cast<int>(n),
                                      matrix.data(), static_cast<int>(n), values.data()));
#endif
  if (info < 0) throw std::invalid_argument("OpenBLAS symmetric eigensolver rejected an argument");
  if (info > 0) throw std::runtime_error("OpenBLAS symmetric eigensolver did not converge");
  return {std::move(values), std::move(matrix)};
#else
  (void)matrix;
  (void)n;
  (void)plan;
  throw std::runtime_error("OpenBLAS provider was built without LAPACKE");
#endif
}
#endif

bool fits_openblas(std::size_t m, std::size_t n, std::size_t k) noexcept {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  return m <= limit && n <= limit && k <= limit;
}

#ifdef __EMSCRIPTEN__
// Lazily acquire the statically linked Eigen 5.0.1 SIMD128 LP64 provider
// registered on lp64_provider.cpp. Returns null when not linked (e.g., standalone
// tests), preserving a bounded scalar fallback without hard link dependencies.
const cpu::CpuLinearAlgebraBackend* emscripten_lp64_backend() noexcept {
  struct RuntimeProvider {
    cpu::CpuLinearAlgebraBackend backend;
    bool ready{false};
  };
  static const RuntimeProvider runtime = [] {
    RuntimeProvider state;
    try {
      std::string error;
      if (cpu::prepare_lp64_runtime_backend(state.backend, error) ==
              cpu::Lp64BackendStatus::success &&
          state.backend.ready()) {
        state.ready = true;
      }
    } catch (...) {
      // Keep provider initialization failure inside the noexcept boundary so
      // callers fall back cleanly to the scalar linear-algebra path.
      state.ready = false;
    }
    return state;
  }();
  return runtime.ready ? &runtime.backend : nullptr;
}

bool fits_emscripten_lp64(std::size_t m, std::size_t n, std::size_t k) noexcept {
  const auto limit = static_cast<std::size_t>(std::numeric_limits<cpu::LapackInt>::max());
  return m <= limit && n <= limit && k <= limit;
}

constexpr int kEmscriptenRowMajor = 101;
constexpr int kEmscriptenNoTrans = 111;
constexpr int kEmscriptenTrans = 112;
constexpr std::size_t kEmscriptenSmallEigenLimit = 16;
constexpr std::size_t kEmscriptenSmallBlockLimit = 16;

void emscripten_gemm_strided(const cpu::CpuLinearAlgebraBackend& backend, bool ta, bool tb,
                             std::size_t m, std::size_t n, std::size_t k, const double* a,
                             std::size_t lda, const double* b, std::size_t ldb, double* c,
                             std::size_t ldc, double alpha, double beta) {
  if (m == 0 || n == 0) return;
  const auto gemm = cpu::bind_gemm(backend);
  gemm(kEmscriptenRowMajor, ta ? kEmscriptenTrans : kEmscriptenNoTrans,
       tb ? kEmscriptenTrans : kEmscriptenNoTrans, static_cast<cpu::LapackInt>(m),
       static_cast<cpu::LapackInt>(n), static_cast<cpu::LapackInt>(k), alpha, a,
       static_cast<cpu::LapackInt>(lda), b, static_cast<cpu::LapackInt>(ldb), beta, c,
       static_cast<cpu::LapackInt>(ldc));
}

#ifdef __EMSCRIPTEN_PTHREADS__
std::pair<std::size_t, std::size_t> split_work_range(std::size_t extent, unsigned tid,
                                                     unsigned total) noexcept {
  const std::size_t base = extent / total;
  const std::size_t rem = extent % total;
  const std::size_t begin = tid * base + std::min<std::size_t>(tid, rem);
  const std::size_t end = begin + base + (tid < rem ? 1U : 0U);
  return {begin, end};
}

void emscripten_gemm_parallel(const cpu::CpuLinearAlgebraBackend& backend, bool ta, bool tb,
                              std::size_t m, std::size_t n, std::size_t k, const double* a,
                              std::size_t lda, const double* b, std::size_t ldb, double* c,
                              std::size_t ldc, double alpha, double beta, bool allow_parallel) {
  const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const std::size_t max_dim = std::max(m, n);
  // Fan out disjoint output stripes across persistent WASM workers only when
  // outside an outer parallel region and permitted by thread ownership.
  // Because PersistentPool::run wakes all spawned workers via condvar (~3-4 ms
  // in Node/browser WASM pthreads), use full worker concurrency once FLOPs
  // exceed the wakeup breakeven rather than partially waking the pool.
  if (allow_parallel && work >= 20.0e6 && max_dim >= 32 &&
      !runtime::web_threads::in_parallel_region &&
      !runtime::web_threads::PersistentPool::is_busy()) {
    const unsigned nt = runtime::web_threads::worker_count(max_dim / 8);
    if (nt > 1U) {
      if (m >= n) {
        runtime::web_threads::run_parallel(nt, [&](unsigned tid, unsigned total) {
          const auto [r0, r1] = split_work_range(m, tid, total);
          if (r0 >= r1) return;
          const double* a_tile = ta ? (a + r0) : (a + r0 * lda);
          double* c_tile = c + r0 * ldc;
          emscripten_gemm_strided(backend, ta, tb, r1 - r0, n, k, a_tile, lda, b, ldb, c_tile, ldc,
                                  alpha, beta);
        });
      } else {
        runtime::web_threads::run_parallel(nt, [&](unsigned tid, unsigned total) {
          const auto [c0, c1] = split_work_range(n, tid, total);
          if (c0 >= c1) return;
          const double* b_tile = tb ? (b + c0 * ldb) : (b + c0);
          double* c_tile = c + c0;
          emscripten_gemm_strided(backend, ta, tb, m, c1 - c0, k, a, lda, b_tile, ldb, c_tile, ldc,
                                  alpha, beta);
        });
      }
      return;
    }
  }
  emscripten_gemm_strided(backend, ta, tb, m, n, k, a, lda, b, ldb, c, ldc, alpha, beta);
}

void emscripten_sgemm_parallel(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k,
                               const float* a, const float* b, float* c, float alpha, float beta,
                               bool allow_parallel) {
  const std::size_t lda = ta ? m : k;
  const std::size_t ldb = tb ? k : n;
  const std::size_t ldc = n;
  const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const std::size_t max_dim = std::max(m, n);
  if (allow_parallel && work >= 32.0e6 && max_dim >= 32 &&
      !runtime::web_threads::in_parallel_region &&
      !runtime::web_threads::PersistentPool::is_busy()) {
    const unsigned nt = runtime::web_threads::worker_count(max_dim / 16);
    if (nt > 1U) {
      if (m >= n) {
        runtime::web_threads::run_parallel(nt, [&](unsigned tid, unsigned total) {
          const auto [r0, r1] = split_work_range(m, tid, total);
          if (r0 >= r1) return;
          const float* a_tile = ta ? (a + r0) : (a + r0 * lda);
          float* c_tile = c + r0 * ldc;
          blocked_sgemm_strided(ta, tb, r1 - r0, n, k, a_tile, lda, b, ldb, c_tile, ldc, alpha,
                                beta);
        });
      } else {
        runtime::web_threads::run_parallel(nt, [&](unsigned tid, unsigned total) {
          const auto [c0, c1] = split_work_range(n, tid, total);
          if (c0 >= c1) return;
          const float* b_tile = tb ? (b + c0 * ldb) : (b + c0);
          float* c_tile = c + c0;
          blocked_sgemm_strided(ta, tb, m, c1 - c0, k, a, lda, b_tile, ldb, c_tile, ldc, alpha,
                                beta);
        });
      }
      return;
    }
  }
  blocked_sgemm_strided(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, alpha, beta);
}
#endif

void emscripten_gemm(const cpu::CpuLinearAlgebraBackend& backend, bool ta, bool tb, std::size_t m,
                     std::size_t n, std::size_t k, const double* a, const double* b, double* c,
                     double alpha, double beta, const CpuLinalgPlan& plan) {
  const std::size_t lda = ta ? m : k;
  const std::size_t ldb = tb ? k : n;
#ifdef __EMSCRIPTEN_PTHREADS__
  const bool allow_parallel = plan.thread_ownership != CpuLinalgThreadOwnership::task_parallel;
  emscripten_gemm_parallel(backend, ta, tb, m, n, k, a, lda, b, ldb, c, n, alpha, beta,
                           allow_parallel);
#else
  (void)plan;
  emscripten_gemm_strided(backend, ta, tb, m, n, k, a, lda, b, ldb, c, n, alpha, beta);
#endif
}

bool try_emscripten_syrk(const cpu::CpuLinearAlgebraBackend& backend, bool upper, bool transposed,
                         std::size_t n, std::size_t k, const double* a, double* c, double alpha,
                         double beta, const CpuLinalgPlan& plan) {
  if (n < kEmscriptenSmallBlockLimit || !fits_emscripten_lp64(n, n, k)) return false;
  std::vector<double> full;
  try {
    full.resize(n * n);
  } catch (const std::bad_alloc&) {
    return false;
  }
  try {
    emscripten_gemm(backend, transposed, !transposed, n, n, k, a, a, full.data(), alpha, 0.0, plan);
  } catch (const std::bad_alloc&) {
    return false;
  }
  // Write only the requested triangle so the one-triangle SYRK contract holds.
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t first = upper ? i : 0;
    const std::size_t last = upper ? n : i + 1;
    for (std::size_t j = first; j < last; ++j) {
      const std::size_t idx = i * n + j;
      c[idx] = beta == 0.0 ? full[idx] : full[idx] + beta * c[idx];
    }
  }
  return true;
}

bool try_emscripten_trsm(const cpu::CpuLinearAlgebraBackend& backend, bool left, bool upper,
                         bool transposed, bool unit_diagonal, std::size_t m, std::size_t n,
                         const double* a, double* b, double alpha) {
  // solve_lower_triangular exposes square, non-unit, column-major lower TRSM.
  if (m != n || unit_diagonal || n < kEmscriptenSmallBlockLimit || !fits_emscripten_lp64(n, n, n))
    return false;
  if (upper) {
    // A row-major upper triangular matrix U in memory IS column-major lower L = U^T,
    // and row-major B IS column-major B^T. Left/right sides swap under transposition.
    // Stage B locally so a provider std::bad_alloc leaves caller storage unchanged
    // for the scalar TRSM fallback.
    std::vector<double> b_staged;
    try {
      b_staged.resize(n * n);
    } catch (const std::bad_alloc&) {
      return false;
    }
    for (std::size_t i = 0; i < n * n; ++i) b_staged[i] = alpha * b[i];
    try {
      cpu::solve_lower_triangular(backend,
                                  left ? cpu::TriangularSide::right : cpu::TriangularSide::left,
                                  transposed ? cpu::Transpose::transpose : cpu::Transpose::none,
                                  static_cast<cpu::LapackInt>(n), a, b_staged.data());
    } catch (const std::bad_alloc&) {
      return false;
    }
    std::copy_n(b_staged.data(), n * n, b);
    return true;
  }
  std::vector<double> l_col;
  std::vector<double> b_col;
  try {
    l_col.assign(n * n, 0.0);
    b_col.resize(n * n);
  } catch (const std::bad_alloc&) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) l_col[j * n + i] = a[i * n + j];
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) b_col[j * n + i] = alpha * b[i * n + j];
  try {
    cpu::solve_lower_triangular(backend,
                                left ? cpu::TriangularSide::left : cpu::TriangularSide::right,
                                transposed ? cpu::Transpose::transpose : cpu::Transpose::none,
                                static_cast<cpu::LapackInt>(n), l_col.data(), b_col.data());
  } catch (const std::bad_alloc&) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) b[i * n + j] = b_col[j * n + i];
  return true;
}

bool try_emscripten_cholesky_lower(const cpu::CpuLinearAlgebraBackend& backend, double* matrix,
                                   std::size_t n, int& info_out) {
  if (n < kEmscriptenSmallBlockLimit || !fits_emscripten_lp64(n, n, n)) return false;
  std::vector<double> col;
  try {
    col.assign(n * n, 0.0);
  } catch (const std::bad_alloc&) {
    return false;
  }
  // Copy only the lower triangle into column-major storage so the strict upper
  // triangle of `matrix` is never read or modified.
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) col[j * n + i] = matrix[i * n + j];
  try {
    info_out =
        static_cast<int>(cpu::cholesky_lower(backend, static_cast<cpu::LapackInt>(n), col.data()));
  } catch (const std::bad_alloc&) {
    return false;
  }
  if (info_out == 0) {
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) matrix[i * n + j] = col[j * n + i];
  }
  return true;
}

bool try_emscripten_symmetric_eigen(const cpu::CpuLinearAlgebraBackend& backend,
                                    std::vector<double>& matrix, std::size_t n,
                                    CpuSymmetricEigenResult& out) {
  if (n < kEmscriptenSmallEigenLimit) return false;
  const std::uint64_t dim = n;
  const std::uint64_t lwork = 1u + 6u * dim + 2u * dim * dim;
  const std::uint64_t liwork = 3u + 5u * dim;
  constexpr auto max_int = static_cast<std::uint64_t>(std::numeric_limits<cpu::LapackInt>::max());
  if (dim > max_int || lwork > max_int || liwork > max_int) return false;
  const auto syevd = cpu::bind_symmetric_eigen(backend);
  if (!syevd) return false;
  std::vector<double> work_matrix;
  std::vector<double> values;
  std::vector<double> work;
  std::vector<cpu::LapackInt> iwork;
  try {
    work_matrix = matrix;
    values.resize(n);
    work.resize(static_cast<std::size_t>(lwork));
    iwork.resize(static_cast<std::size_t>(liwork));
  } catch (const std::bad_alloc&) {
    return false;
  }
  int info = 0;
  try {
    info = static_cast<int>(syevd(kEmscriptenRowMajor, 'V', 'L', static_cast<cpu::LapackInt>(n),
                                  work_matrix.data(), static_cast<cpu::LapackInt>(n), values.data(),
                                  work.data(), static_cast<cpu::LapackInt>(lwork), iwork.data(),
                                  static_cast<cpu::LapackInt>(liwork)));
  } catch (const std::bad_alloc&) {
    return false;
  }
  if (info < 0)
    throw std::invalid_argument("WASM Eigen symmetric eigensolver rejected an argument");
  if (info > 0) throw std::runtime_error("WASM Eigen symmetric eigensolver did not converge");
  out = {std::move(values), std::move(work_matrix)};
  return true;
}

#ifdef __EMSCRIPTEN_PTHREADS__
constexpr std::size_t kEmscriptenParallelEigenMin = 192;

// Lock-free atomic spin-barrier used inside a single persistent run_parallel
// session so per-column/per-panel synchronization avoids millisecond-scale
// condvar/futex wakeups in Node/browser WASM pthreads.
struct SpinBarrier {
  void wait(unsigned total) noexcept {
    if (total <= 1U) return;
    const unsigned gen = phase.load(std::memory_order_acquire);
    if (arrived.fetch_add(1U, std::memory_order_acq_rel) + 1U == total) {
      arrived.store(0U, std::memory_order_relaxed);
      phase.store(gen + 1U, std::memory_order_release);
    } else {
      unsigned spins = 0;
      while (phase.load(std::memory_order_acquire) == gen) {
        if (++spins > 2048U) {
          std::this_thread::yield();
          spins = 0;
        }
      }
    }
  }
  std::atomic<unsigned> arrived{0U};
  std::atomic<unsigned> phase{0U};
};

// Implicit QL with Wilkinson shift for small symmetric tridiagonal leaves (m <= 32).
// z is m-by-m row-major, initialized to identity on entry.
bool tridiag_leaf_tql2(std::size_t m, double* d, const double* e_in, double* z) noexcept {
  if (m <= 1) return true;
  std::vector<double> e(m, 0.0);
  for (std::size_t i = 0; i + 1 < m; ++i) e[i] = e_in[i];

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  for (std::size_t l = 0; l < m; ++l) {
    int iter = 0;
    for (;;) {
      std::size_t mm = l;
      for (; mm + 1 < m; ++mm) {
        const double dd = std::abs(d[mm]) + std::abs(d[mm + 1]);
        if (std::abs(e[mm]) <= kEps * dd) {
          e[mm] = 0.0;
          break;
        }
      }
      if (mm == l) break;
      if (++iter > 64) return false;

      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[mm] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
      double s = 1.0;
      double c = 1.0;
      double p = 0.0;
      bool broke = false;
      for (std::size_t ii = mm; ii-- > l;) {
        const double f = s * e[ii];
        const double b = c * e[ii];
        r = std::hypot(f, g);
        e[ii + 1] = r;
        if (r == 0.0) {
          d[ii + 1] -= p;
          e[mm] = 0.0;
          broke = true;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[ii + 1] - p;
        r = (d[ii] - g) * s + 2.0 * c * b;
        p = s * r;
        d[ii + 1] = g + p;
        g = c * r - b;
        for (std::size_t row = 0; row < m; ++row) {
          const double z0 = z[row * m + ii];
          const double z1 = z[row * m + (ii + 1)];
          z[row * m + (ii + 1)] = s * z0 + c * z1;
          z[row * m + ii] = c * z0 - s * z1;
        }
      }
      if (broke) continue;
      d[l] -= p;
      e[l] = g;
      e[mm] = 0.0;
    }
  }

  // Insertion sort eigenpairs into ascending eigenvalue order.
  for (std::size_t i = 0; i + 1 < m; ++i) {
    std::size_t min_idx = i;
    double min_val = d[i];
    for (std::size_t j = i + 1; j < m; ++j) {
      if (d[j] < min_val) {
        min_val = d[j];
        min_idx = j;
      }
    }
    if (min_idx != i) {
      std::swap(d[i], d[min_idx]);
      for (std::size_t row = 0; row < m; ++row) std::swap(z[row * m + i], z[row * m + min_idx]);
    }
  }
  return true;
}

// Solve the k-th root of 1 + rho * sum_j z2[j] / (d[j] - lambda) = 0 in shifted
// coordinates lambda = origin + tau anchored at the nearer pole (Gu-Eisenstat / dlaed4)
// so (d[j] - origin) - tau retains full 53-bit relative precision even near poles.
bool solve_secular_root(std::size_t k, std::size_t n_act, double rho, const double* d,
                        const double* z2, double& origin_out, double& tau_out) noexcept {
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  double origin = 0.0;
  double lo = 0.0;
  double hi = 0.0;
  double tau = 0.0;

  if (k + 1 < n_act) {
    const double mid = 0.5 * (d[k] + d[k + 1]);
    const double half_gap = 0.5 * (d[k + 1] - d[k]);
    double f_mid = 1.0;
    for (std::size_t j = 0; j < n_act; ++j) f_mid += rho * z2[j] / (d[j] - mid);
    if (!std::isfinite(f_mid)) return false;
    if (f_mid >= 0.0) {
      origin = d[k];
      lo = 0.0;
      hi = half_gap;
      tau = (f_mid == 0.0) ? half_gap : 0.5 * half_gap;
    } else {
      origin = d[k + 1];
      lo = -half_gap;
      hi = 0.0;
      tau = -0.5 * half_gap;
    }
  } else {
    origin = d[n_act - 1];
    double z_sum = 0.0;
    for (std::size_t j = 0; j < n_act; ++j) z_sum += z2[j];
    lo = 0.0;
    hi = rho * z_sum;
    tau = 0.5 * hi;
  }

  double prev_width = hi - lo;
  double w = 0.0;
  double psi = 0.0;
  double phi = 0.0;
  for (int iter = 0; iter < 80; ++iter) {
    psi = 0.0;
    phi = 0.0;
    double psi_p = 0.0;
    double phi_p = 0.0;
    for (std::size_t j = 0; j <= k; ++j) {
      const double dj = (d[j] - origin) - tau;
      const double term = rho * z2[j] / dj;
      psi += term;
      psi_p += term / dj;
    }
    for (std::size_t j = k + 1; j < n_act; ++j) {
      const double dj = (d[j] - origin) - tau;
      const double term = rho * z2[j] / dj;
      phi += term;
      phi_p += term / dj;
    }
    w = 1.0 + psi + phi;
    if (!std::isfinite(w)) return false;
    const double err_bound = 8.0 * kEps * (1.0 + std::abs(psi) + std::abs(phi));
    if (std::abs(w) <= err_bound) {
      origin_out = origin;
      tau_out = tau;
      return true;
    }
    if (w < 0.0)
      lo = tau;
    else
      hi = tau;
    const double width = hi - lo;
    // Check bracket width relative to |tau| alone (NOT |origin|!) so roots
    // within 1e-10 of a pole retain all 53 bits of shifted precision.
    if (width <= 4.0 * kEps * std::abs(tau)) {
      origin_out = origin;
      tau_out = tau;
      return true;
    }

    double tau_next = std::numeric_limits<double>::quiet_NaN();
    const double fp = psi_p + phi_p;
    if (k + 1 < n_act) {
      // Two-pole rational interpolation matching w, psi', phi' at poles d[k], d[k+1].
      const double d0 = (d[k] - origin) - tau;
      const double d1 = (d[k + 1] - origin) - tau;
      const double a_coef = w - d0 * psi_p - d1 * phi_p;
      const double b_coef = w * (d0 + d1) - d0 * d1 * fp;
      const double c_coef = w * d0 * d1;
      if (std::abs(a_coef) <= 1.0e-30 * std::abs(b_coef)) {
        if (b_coef != 0.0) tau_next = tau + c_coef / b_coef;
      } else {
        const double disc = b_coef * b_coef - 4.0 * a_coef * c_coef;
        if (disc >= 0.0) {
          const double root_disc = std::sqrt(disc);
          const double q =
              (b_coef >= 0.0) ? 0.5 * (b_coef + root_disc) : 0.5 * (b_coef - root_disc);
          const double cand1 = tau + q / a_coef;
          const double cand2 =
              (q != 0.0) ? (tau + c_coef / q) : std::numeric_limits<double>::quiet_NaN();
          if (cand1 > lo && cand1 < hi)
            tau_next = cand1;
          else if (cand2 > lo && cand2 < hi)
            tau_next = cand2;
        }
      }
    } else {
      const double d0 = -tau;
      const double denom = w - d0 * psi_p;
      if (denom != 0.0) tau_next = tau + (w * d0) / denom;
    }

    if (!(tau_next > lo && tau_next < hi)) {
      const double newton = (fp > 0.0) ? (tau - w / fp) : std::numeric_limits<double>::quiet_NaN();
      tau_next = (newton > lo && newton < hi) ? newton : 0.5 * (lo + hi);
    }
    if ((iter & 7) == 7 && width > 0.5 * prev_width) {
      tau_next = 0.5 * (lo + hi);
    }
    if ((iter & 7) == 7) prev_width = width;
    if (tau_next == tau) {
      origin_out = origin;
      tau_out = tau;
      return true;
    }
    tau = tau_next;
  }

  if (std::abs(w) <= 1.0e-10 * (1.0 + std::abs(psi) + std::abs(phi)) ||
      (hi - lo) <= 1.0e-12 * std::abs(tau)) {
    origin_out = origin;
    tau_out = tau;
    return true;
  }
  return false;
}

// Shared scratch for merging two solved tridiagonal sub-blocks (m1, m2) with
// coupling beta in the bottom-up iterative Gu-Eisenstat D&C eigensolver.
struct DstedcMergeScratch {
  std::vector<double> lam_s;
  std::vector<double> d_act;
  std::vector<double> z_act;
  std::vector<double> z2_act;
  std::vector<double> q_cols;
  std::vector<std::size_t> def_idx;
  std::vector<std::size_t> bucket_order;
  std::vector<double> q_top_lm;
  std::vector<double> q_bot_mr;
  std::vector<double> origin;
  std::vector<double> tau;
  std::vector<double> act_evals;
  std::vector<double> z_hat;
  std::vector<double> u_mat;
  std::vector<double> q_act_top;
  std::vector<double> q_act_bot;
  std::vector<double> q_out;
  std::vector<std::size_t> merge_src;
  std::vector<std::uint8_t> merge_is_act;
  std::size_t n_act{0};
  std::size_t k_left{0};
  std::size_t k_lm{0};
  std::size_t k_mr{0};
  double scale_s{1.0};
  double rho_s{0.0};
  bool trivial_done{false};
  std::atomic<bool> ok{true};
};

// Merge two already-solved adjacent tridiagonal blocks [0..m1) (in q1) and
// [m1..m1+m2) (in q2) coupled by off-diagonal `beta`, writing the combined
// eigenvalues to d[0..m1+m2) and row-major eigenvectors into q1 (clearing q2).
// When total == 1 this runs purely serially (used for independent sub-merges);
// when total > 1 all `total` threads cooperate via `barrier` inside a single
// persistent run_parallel session.
void dstedc_merge_pair(const cpu::CpuLinearAlgebraBackend& backend, double* d, double beta,
                       std::size_t m1, std::size_t m2, std::vector<double>& q1,
                       std::vector<double>& q2, DstedcMergeScratch& ws, unsigned tid,
                       unsigned total, SpinBarrier& barrier) {
  const std::size_t m = m1 + m2;
  if (tid == 0U) {
    ws.ok.store(true, std::memory_order_relaxed);
    ws.trivial_done = false;
    const double rho = std::abs(beta);

    if (rho == 0.0) {
      std::vector<double> d_merged(m);
      ws.q_out.assign(m * m, 0.0);
      std::size_t i1 = 0;
      std::size_t i2 = 0;
      for (std::size_t col = 0; col < m; ++col) {
        if (i2 == m2 || (i1 < m1 && d[i1] <= d[m1 + i2])) {
          d_merged[col] = d[i1];
          for (std::size_t r = 0; r < m1; ++r) ws.q_out[r * m + col] = q1[r * m1 + i1];
          ++i1;
        } else {
          d_merged[col] = d[m1 + i2];
          for (std::size_t r = 0; r < m2; ++r) ws.q_out[(m1 + r) * m + col] = q2[r * m2 + i2];
          ++i2;
        }
      }
      std::copy(d_merged.begin(), d_merged.end(), d);
      q1.swap(ws.q_out);
      q2.clear();
      q2.shrink_to_fit();
      ws.trivial_done = true;
    } else {
      const double sign_b = beta >= 0.0 ? 1.0 : -1.0;
      std::vector<double> z_raw(m);
      double z_norm_sq = 0.0;
      for (std::size_t i = 0; i < m1; ++i) {
        const double v = q1[(m1 - 1) * m1 + i];
        z_raw[i] = v;
        z_norm_sq += v * v;
      }
      for (std::size_t j = 0; j < m2; ++j) {
        const double v = sign_b * q2[j];
        z_raw[m1 + j] = v;
        z_norm_sq += v * v;
      }

      std::vector<std::size_t> perm(m);
      std::iota(perm.begin(), perm.end(), 0);
      std::sort(perm.begin(), perm.end(),
                [&](std::size_t a, std::size_t b) { return d[a] < d[b]; });

      ws.lam_s.resize(m);
      std::vector<double> z_s(m);
      std::vector<std::uint8_t> coltype(m);  // 0 = left, 1 = mixed, 2 = right
      const double inv_z_norm = (z_norm_sq > 0.0) ? (1.0 / std::sqrt(z_norm_sq)) : 0.0;
      const double rho_eff = rho * z_norm_sq;
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t src = perm[i];
        ws.lam_s[i] = d[src];
        z_s[i] = z_raw[src] * inv_z_norm;
        coltype[i] = src < m1 ? 0U : 2U;
      }

      // Store sorted block eigenvectors column-major for unit-stride Givens updates.
      ws.q_cols.assign(m * m, 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t src = perm[i];
        double* dst = ws.q_cols.data() + i * m;
        if (src < m1) {
          for (std::size_t r = 0; r < m1; ++r) dst[r] = q1[r * m1 + src];
        } else {
          const std::size_t c2 = src - m1;
          for (std::size_t r = 0; r < m2; ++r) dst[m1 + r] = q2[r * m2 + c2];
        }
      }
      q1.clear();
      q1.shrink_to_fit();
      q2.clear();
      q2.shrink_to_fit();

      double max_lam = 0.0;
      (void)core::finite_max_abs(ws.lam_s, max_lam);
      ws.scale_s = std::isfinite(max_lam) ? std::max(max_lam, rho_eff) : max_lam;
      if (ws.scale_s == 0.0 || rho_eff == 0.0) {
        q1.resize(m * m);
        for (std::size_t c = 0; c < m; ++c) {
          d[c] = ws.lam_s[c];
          const double* src = ws.q_cols.data() + c * m;
          for (std::size_t r = 0; r < m; ++r) q1[r * m + c] = src[r];
        }
        ws.trivial_done = true;
      } else {
        // Deflation pass (dlaed2).
        constexpr double kEps = std::numeric_limits<double>::epsilon();
        const double inv_scale = 1.0 / ws.scale_s;
        ws.rho_s = rho_eff * inv_scale;
        const double tol = 8.0 * kEps;
        std::vector<double> d_s(m);
        for (std::size_t i = 0; i < m; ++i) d_s[i] = ws.lam_s[i] * inv_scale;

        std::vector<std::uint8_t> deflated(m, 0U);
        std::size_t pj = m;
        for (std::size_t i = 0; i < m; ++i) {
          if (std::abs(ws.rho_s * z_s[i]) <= tol) {
            deflated[i] = 1U;
            continue;
          }
          if (pj < m) {
            const double r = std::hypot(z_s[pj], z_s[i]);
            const double c = z_s[i] / r;
            const double s = -z_s[pj] / r;
            if (std::abs(c * s * (d_s[i] - d_s[pj])) <= tol) {
              const double d_pj = d_s[pj];
              const double d_i = d_s[i];
              d_s[pj] = c * c * d_pj + s * s * d_i;
              d_s[i] = s * s * d_pj + c * c * d_i;
              const double l_pj = ws.lam_s[pj];
              const double l_i = ws.lam_s[i];
              ws.lam_s[pj] = c * c * l_pj + s * s * l_i;
              ws.lam_s[i] = s * s * l_pj + c * c * l_i;
              z_s[pj] = 0.0;
              z_s[i] = r;
              deflated[pj] = 1U;

              std::size_t r_begin = 0;
              std::size_t r_end = m;
              if (coltype[pj] == 0U && coltype[i] == 0U) {
                r_end = m1;
              } else if (coltype[pj] == 2U && coltype[i] == 2U) {
                r_begin = m1;
              } else {
                coltype[pj] = 1U;
                coltype[i] = 1U;
              }
              double* qp = ws.q_cols.data() + pj * m;
              double* qi = ws.q_cols.data() + i * m;
              for (std::size_t row = r_begin; row < r_end; ++row) {
                const double vp = qp[row];
                const double vi = qi[row];
                qp[row] = c * vp + s * vi;
                qi[row] = -s * vp + c * vi;
              }
              pj = i;
              continue;
            }
          }
          pj = i;
        }

        std::vector<std::size_t> act_idx;
        ws.def_idx.clear();
        act_idx.reserve(m);
        ws.def_idx.reserve(m);
        for (std::size_t i = 0; i < m; ++i) {
          if (deflated[i])
            ws.def_idx.push_back(i);
          else
            act_idx.push_back(i);
        }
        std::sort(ws.def_idx.begin(), ws.def_idx.end(),
                  [&](std::size_t a, std::size_t b) { return ws.lam_s[a] < ws.lam_s[b]; });

        const std::size_t n_act = act_idx.size();
        ws.n_act = n_act;
        if (n_act == 0) {
          q1.resize(m * m);
          for (std::size_t c = 0; c < m; ++c) {
            const std::size_t src_col = ws.def_idx[c];
            d[c] = ws.lam_s[src_col];
            const double* src = ws.q_cols.data() + src_col * m;
            for (std::size_t r = 0; r < m; ++r) q1[r * m + c] = src[r];
          }
          ws.trivial_done = true;
        } else {
          ws.d_act.resize(n_act);
          ws.z_act.resize(n_act);
          ws.z2_act.resize(n_act);
          for (std::size_t a = 0; a < n_act; ++a) {
            const std::size_t idx = act_idx[a];
            ws.d_act[a] = d_s[idx];
            ws.z_act[a] = z_s[idx];
            ws.z2_act[a] = ws.z_act[a] * ws.z_act[a];
            if (a > 0 && !(ws.d_act[a] > ws.d_act[a - 1])) {
              ws.ok.store(false, std::memory_order_relaxed);
              break;
            }
          }
          if (ws.ok.load(std::memory_order_relaxed)) {
            ws.bucket_order.clear();
            ws.bucket_order.reserve(n_act);
            std::size_t k_left = 0;
            std::size_t k_mixed = 0;
            std::size_t k_right = 0;
            for (std::size_t a = 0; a < n_act; ++a) {
              if (coltype[act_idx[a]] == 0U) {
                ws.bucket_order.push_back(a);
                ++k_left;
              }
            }
            for (std::size_t a = 0; a < n_act; ++a) {
              if (coltype[act_idx[a]] == 1U) {
                ws.bucket_order.push_back(a);
                ++k_mixed;
              }
            }
            for (std::size_t a = 0; a < n_act; ++a) {
              if (coltype[act_idx[a]] == 2U) {
                ws.bucket_order.push_back(a);
                ++k_right;
              }
            }
            ws.k_left = k_left;
            ws.k_lm = k_left + k_mixed;
            ws.k_mr = k_mixed + k_right;

            ws.q_top_lm.resize(m1 * ws.k_lm);
            ws.q_bot_mr.resize(m2 * ws.k_mr);
            for (std::size_t j = 0; j < ws.k_lm; ++j) {
              const double* src = ws.q_cols.data() + act_idx[ws.bucket_order[j]] * m;
              for (std::size_t r = 0; r < m1; ++r) ws.q_top_lm[r * ws.k_lm + j] = src[r];
            }
            for (std::size_t j = 0; j < ws.k_mr; ++j) {
              const double* src = ws.q_cols.data() + act_idx[ws.bucket_order[k_left + j]] * m + m1;
              for (std::size_t r = 0; r < m2; ++r) ws.q_bot_mr[r * ws.k_mr + j] = src[r];
            }

            ws.origin.resize(n_act);
            ws.tau.resize(n_act);
            ws.act_evals.resize(n_act);
            ws.z_hat.resize(n_act);
            ws.u_mat.resize(n_act * n_act);
            ws.q_act_top.assign(m1 * n_act, 0.0);
            ws.q_act_bot.assign(m2 * n_act, 0.0);
            ws.q_out.resize(m * m);
            ws.merge_src.resize(m);
            ws.merge_is_act.resize(m);

            if (n_act == 1) {
              ws.origin[0] = ws.d_act[0];
              ws.tau[0] = ws.rho_s * ws.z2_act[0];
              ws.act_evals[0] = ws.scale_s * (ws.origin[0] + ws.tau[0]);
              ws.z_hat[0] = ws.z_act[0];
              ws.u_mat[0] = 1.0;
              if (ws.k_lm > 0)
                emscripten_gemm_strided(backend, false, false, m1, 1, ws.k_lm, ws.q_top_lm.data(),
                                        ws.k_lm, ws.u_mat.data(), 1, ws.q_act_top.data(), 1, 1.0,
                                        0.0);
              if (ws.k_mr > 0)
                emscripten_gemm_strided(backend, false, false, m2, 1, ws.k_mr, ws.q_bot_mr.data(),
                                        ws.k_mr, ws.u_mat.data() + ws.k_left, 1,
                                        ws.q_act_bot.data(), 1, 1.0, 0.0);
              const std::size_t n_def = ws.def_idx.size();
              std::size_t ia = 0;
              std::size_t id = 0;
              for (std::size_t col = 0; col < m; ++col) {
                if (id == n_def || (ia < 1 && ws.act_evals[ia] <= ws.lam_s[ws.def_idx[id]])) {
                  d[col] = ws.act_evals[ia];
                  for (std::size_t r = 0; r < m1; ++r) ws.q_out[r * m + col] = ws.q_act_top[r];
                  for (std::size_t r = 0; r < m2; ++r)
                    ws.q_out[(m1 + r) * m + col] = ws.q_act_bot[r];
                  ++ia;
                } else {
                  const std::size_t def_col = ws.def_idx[id];
                  d[col] = ws.lam_s[def_col];
                  const double* src = ws.q_cols.data() + def_col * m;
                  for (std::size_t r = 0; r < m; ++r) ws.q_out[r * m + col] = src[r];
                  ++id;
                }
              }
              q1.swap(ws.q_out);
              ws.trivial_done = true;
            }
          }
        }
      }
    }
  }

  barrier.wait(total);
  const bool done_or_err = !ws.ok.load(std::memory_order_acquire) || ws.trivial_done;
  // Wait before returning so tid 0 cannot overwrite ws.trivial_done / ws.ok in the
  // next pair before other workers finish reading them.
  barrier.wait(total);
  if (done_or_err) return;

  const std::size_t n_act = ws.n_act;
  const auto [k0, k1] = split_work_range(n_act, tid, total);

  // 1. Solve shifted secular equations.
  for (std::size_t k = k0; k < k1; ++k) {
    if (!ws.ok.load(std::memory_order_relaxed)) break;
    if (!solve_secular_root(k, n_act, ws.rho_s, ws.d_act.data(), ws.z2_act.data(), ws.origin[k],
                            ws.tau[k])) {
      ws.ok.store(false, std::memory_order_relaxed);
      break;
    }
    ws.act_evals[k] = ws.scale_s * (ws.origin[k] + ws.tau[k]);
  }
  barrier.wait(total);
  const bool ok_secular = ws.ok.load(std::memory_order_acquire);
  barrier.wait(total);
  if (!ok_secular) return;

  // 2. Gu-Eisenstat modified coupling vector z_hat.
  for (std::size_t i = k0; i < k1; ++i) {
    if (!ws.ok.load(std::memory_order_relaxed)) break;
    double prod = ((ws.origin[n_act - 1] - ws.d_act[i]) + ws.tau[n_act - 1]) / ws.rho_s;
    if (!(prod > 0.0) || !std::isfinite(prod)) {
      ws.ok.store(false, std::memory_order_relaxed);
      break;
    }
    int exp_sum = 0;
    for (std::size_t j = 0; j < i; ++j) {
      const double ratio = ((ws.origin[j] - ws.d_act[i]) + ws.tau[j]) / (ws.d_act[j] - ws.d_act[i]);
      if (!(ratio > 0.0) || !std::isfinite(ratio)) {
        ws.ok.store(false, std::memory_order_relaxed);
        break;
      }
      prod *= ratio;
      if (prod < 1.0e-150 || prod > 1.0e150) {
        int e_part = 0;
        prod = std::frexp(prod, &e_part);
        exp_sum += e_part;
      }
    }
    if (!ws.ok.load(std::memory_order_relaxed)) break;
    for (std::size_t j = i + 1; j < n_act; ++j) {
      const double ratio =
          ((ws.origin[j - 1] - ws.d_act[i]) + ws.tau[j - 1]) / (ws.d_act[j] - ws.d_act[i]);
      if (!(ratio > 0.0) || !std::isfinite(ratio)) {
        ws.ok.store(false, std::memory_order_relaxed);
        break;
      }
      prod *= ratio;
      if (prod < 1.0e-150 || prod > 1.0e150) {
        int e_part = 0;
        prod = std::frexp(prod, &e_part);
        exp_sum += e_part;
      }
    }
    if (!ws.ok.load(std::memory_order_relaxed)) break;
    const double scaled_prod = std::ldexp(prod, exp_sum);
    if (!(scaled_prod >= 0.0) || !std::isfinite(scaled_prod)) {
      ws.ok.store(false, std::memory_order_relaxed);
      break;
    }
    ws.z_hat[i] = std::copysign(std::sqrt(scaled_prod), ws.z_act[i]);
  }
  barrier.wait(total);
  const bool ok_zhat = ws.ok.load(std::memory_order_acquire);
  barrier.wait(total);
  if (!ok_zhat) return;

  // 3. Form normalized eigenvector columns U[:, k0:k1] and immediately multiply
  // into Q_act_top[:, k0:k1] and Q_act_bot[:, k0:k1] (no extra barrier needed!).
  if (k0 < k1) {
    std::vector<double> col_buf(n_act);
    for (std::size_t k = k0; k < k1; ++k) {
      double norm_sq = 0.0;
      const double orig_k = ws.origin[k];
      const double tau_k = ws.tau[k];
      for (std::size_t a = 0; a < n_act; ++a) {
        const double val = ws.z_hat[a] / ((ws.d_act[a] - orig_k) - tau_k);
        col_buf[a] = val;
        norm_sq += val * val;
      }
      const double inv_norm = 1.0 / std::sqrt(norm_sq);
      for (std::size_t row = 0; row < n_act; ++row) {
        ws.u_mat[row * n_act + k] = col_buf[ws.bucket_order[row]] * inv_norm;
      }
    }
    const std::size_t ncols = k1 - k0;
    if (ws.k_lm > 0) {
      emscripten_gemm_strided(backend, false, false, m1, ncols, ws.k_lm, ws.q_top_lm.data(),
                              ws.k_lm, ws.u_mat.data() + k0, n_act, ws.q_act_top.data() + k0, n_act,
                              1.0, 0.0);
    }
    if (ws.k_mr > 0) {
      emscripten_gemm_strided(backend, false, false, m2, ncols, ws.k_mr, ws.q_bot_mr.data(),
                              ws.k_mr, ws.u_mat.data() + ws.k_left * n_act + k0, n_act,
                              ws.q_act_bot.data() + k0, n_act, 1.0, 0.0);
    }
  }

  if (tid == 0U) {
    const std::size_t n_def = ws.def_idx.size();
    std::size_t ia = 0;
    std::size_t id = 0;
    for (std::size_t col = 0; col < m; ++col) {
      if (id == n_def || (ia < n_act && ws.act_evals[ia] <= ws.lam_s[ws.def_idx[id]])) {
        d[col] = ws.act_evals[ia];
        ws.merge_is_act[col] = 1U;
        ws.merge_src[col] = ia++;
      } else {
        const std::size_t def_col = ws.def_idx[id++];
        d[col] = ws.lam_s[def_col];
        ws.merge_is_act[col] = 0U;
        ws.merge_src[col] = def_col;
      }
    }
  }
  barrier.wait(total);

  // 4. Parallel row-contiguous merge of active & deflated columns into ws.q_out.
  const auto [r0, r1] = split_work_range(m, tid, total);
  for (std::size_t r = r0; r < r1; ++r) {
    double* dst_row = ws.q_out.data() + r * m;
    if (r < m1) {
      const double* act_row = ws.q_act_top.data() + r * n_act;
      for (std::size_t col = 0; col < m; ++col) {
        dst_row[col] = ws.merge_is_act[col] ? act_row[ws.merge_src[col]]
                                            : ws.q_cols[ws.merge_src[col] * m + r];
      }
    } else {
      const double* act_row = ws.q_act_bot.data() + (r - m1) * n_act;
      for (std::size_t col = 0; col < m; ++col) {
        dst_row[col] = ws.merge_is_act[col] ? act_row[ws.merge_src[col]]
                                            : ws.q_cols[ws.merge_src[col] * m + r];
      }
    }
  }
  barrier.wait(total);

  if (tid == 0U) q1.swap(ws.q_out);
  barrier.wait(total);
}

// Single-session parallel blocked WY symmetric eigensolver for WASM-MT (n >= 192):
// Executes ALL three phases inside ONE persistent run_parallel session using a
// lock-free atomic spin-barrier, eliminating repeated condvar wakeup latency:
//   Phase 1: Blocked WY Householder tridiagonalization (dsytrd, nb = 32) with
//            SIMD128 f64x2 4-row matvec + parallel Eigen GEMM trailing update.
//   Phase 2: Bottom-up iterative Gu-Eisenstat divide-and-conquer (dstedc).
//   Phase 3: Blocked WY Householder back-transformation (dormtr, nb = 32) on
//            independent column stripes of Q across all workers.
// Any allocation or convergence failure returns false so the caller falls back
// cleanly to Eigen's single-threaded dsyevd without modifying `matrix`.
bool try_emscripten_parallel_symmetric_eigen(const cpu::CpuLinearAlgebraBackend& backend,
                                             const std::vector<double>& matrix, std::size_t n,
                                             CpuSymmetricEigenResult& out) {
  if (n < kEmscriptenParallelEigenMin || !fits_emscripten_lp64(n, n, n)) return false;
  if (runtime::web_threads::in_parallel_region || runtime::web_threads::PersistentPool::is_busy())
    return false;
  const unsigned nt_all = runtime::web_threads::worker_count(n / 16);
  if (nt_all <= 1U) return false;

  try {
    // Phase 0: Symmetrize lower triangle into full row-major workspace and handle scaling.
    std::vector<double> a(n * n);
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double diag_val = matrix[i * n + i];
      a[i * n + i] = diag_val;
      if (!core::update_finite_max_abs(max_abs, diag_val)) return false;
      for (std::size_t j = 0; j < i; ++j) {
        const double val = matrix[i * n + j];
        a[i * n + j] = val;
        a[j * n + i] = val;
        if (!core::update_finite_max_abs(max_abs, val)) return false;
      }
    }
    if (max_abs == 0.0) {
      std::vector<double> values(n, 0.0);
      std::vector<double> vectors(n * n, 0.0);
      for (std::size_t i = 0; i < n; ++i) vectors[i * n + i] = 1.0;
      out = {std::move(values), std::move(vectors)};
      return true;
    }
    double scale = 1.0;
    if (max_abs > 1.0e100 || max_abs < 1.0e-100) {
      scale = max_abs;
      const double inv_scale = 1.0 / scale;
      for (double& x : a) x *= inv_scale;
    }

    constexpr std::size_t kBlock = 32;
    std::vector<double> diag(n, 0.0);
    std::vector<double> sub(n - 1, 0.0);
    std::vector<double> tau(n - 2, 0.0);
    std::vector<double> v_panel(n * kBlock);
    std::vector<double> w_panel(n * kBlock);
    std::vector<double> v_cur(n);
    std::vector<double> y_cur(n);
    std::vector<double> b_trail(n * n);
    std::vector<double> t_wy(kBlock * kBlock);
    std::uint8_t step_active[kBlock] = {};

    // Bottom-up D&C tree geometry: power-of-2 leaves of size <= 48.
    std::size_t num_leaves = 1;
    while (n / num_leaves > 48) num_leaves <<= 1U;
    std::vector<std::size_t> leaf_starts(num_leaves + 1);
    for (std::size_t p = 0; p <= num_leaves; ++p) leaf_starts[p] = (p * n) / num_leaves;
    std::vector<std::vector<double>> block_q(num_leaves);
    DstedcMergeScratch shared_merge_ws;
    std::atomic<bool> solve_ok{true};
    SpinBarrier barrier;

    runtime::web_threads::run_parallel(nt_all, [&](unsigned tid, unsigned total) {
      // ===== Phase 1: Blocked WY Householder tridiagonalization (dsytrd, nb = 32) =====
      std::size_t k0 = 0;
      while (k0 + 2 < n) {
        const std::size_t b = std::min(kBlock, n - 2 - k0);
        const std::size_t p_len = n - k0;
        if (tid == 0U) {
          std::fill_n(v_panel.data(), p_len * b, 0.0);
          std::fill_n(w_panel.data(), p_len * b, 0.0);
        }

        for (std::size_t j = 0; j < b; ++j) {
          const std::size_t k = k0 + j;
          const std::size_t r0 = k + 1;
          const std::size_t rem = n - r0;

          if (tid == 0U) {
            for (std::size_t r = j; r < p_len; ++r) {
              double acc = a[(k0 + r) * n + k];
              const double* vr = v_panel.data() + r * b;
              const double* wr = w_panel.data() + r * b;
              const double* vj = v_panel.data() + j * b;
              const double* wj = w_panel.data() + j * b;
              for (std::size_t c = 0; c < j; ++c) acc -= vr[c] * wj[c] + wr[c] * vj[c];
              a[(k0 + r) * n + k] = acc;
            }
            diag[k] = a[k * n + k];

            double sigma = 0.0;
            for (std::size_t i = r0 + 1; i < n; ++i) {
              const double val = a[i * n + k];
              sigma += val * val;
            }
            if (sigma == 0.0) {
              tau[k] = 0.0;
              sub[k] = a[r0 * n + k];
              v_panel[(j + 1) * b + j] = 1.0;
              for (std::size_t i = r0 + 1; i < n; ++i) a[i * n + k] = 0.0;
              step_active[j] = 0U;
            } else {
              const double x0 = a[r0 * n + k];
              const double norm = std::hypot(x0, std::sqrt(sigma));
              const double beta_h = (x0 >= 0.0) ? -norm : norm;
              sub[k] = beta_h;
              const double v0 = x0 - beta_h;
              const double inv_v0 = 1.0 / v0;
              tau[k] = -v0 / beta_h;

              v_cur[0] = 1.0;
              v_panel[(j + 1) * b + j] = 1.0;
              for (std::size_t idx = 1; idx < rem; ++idx) {
                const double vi = a[(r0 + idx) * n + k] * inv_v0;
                v_cur[idx] = vi;
                v_panel[(j + 1 + idx) * b + j] = vi;
                a[(r0 + idx) * n + k] = vi;
              }
              step_active[j] = 1U;
            }
          }

          barrier.wait(total);
          if (!step_active[j]) continue;

          // Parallel SIMD128 f64x2 4-row symmetric matvec y_cur = A[r0:n, r0:n] * v_cur.
          const auto [i0, i1] = split_work_range(rem, tid, total);
          const double* __restrict__ vp = v_cur.data();
          std::size_t row = i0;
          for (; row + 4 <= i1; row += 4) {
            const double* __restrict__ a0 = a.data() + (r0 + row + 0) * n + r0;
            const double* __restrict__ a1 = a.data() + (r0 + row + 1) * n + r0;
            const double* __restrict__ a2 = a.data() + (r0 + row + 2) * n + r0;
            const double* __restrict__ a3 = a.data() + (r0 + row + 3) * n + r0;
#ifdef __wasm_simd128__
            v128_t acc0 = wasm_f64x2_splat(0.0);
            v128_t acc1 = wasm_f64x2_splat(0.0);
            v128_t acc2 = wasm_f64x2_splat(0.0);
            v128_t acc3 = wasm_f64x2_splat(0.0);
            std::size_t col = 0;
            for (; col + 2 <= rem; col += 2) {
              const v128_t vc = wasm_v128_load(vp + col);
              acc0 = wasm_f64x2_add(acc0, wasm_f64x2_mul(wasm_v128_load(a0 + col), vc));
              acc1 = wasm_f64x2_add(acc1, wasm_f64x2_mul(wasm_v128_load(a1 + col), vc));
              acc2 = wasm_f64x2_add(acc2, wasm_f64x2_mul(wasm_v128_load(a2 + col), vc));
              acc3 = wasm_f64x2_add(acc3, wasm_f64x2_mul(wasm_v128_load(a3 + col), vc));
            }
            double s0 = wasm_f64x2_extract_lane(acc0, 0) + wasm_f64x2_extract_lane(acc0, 1);
            double s1 = wasm_f64x2_extract_lane(acc1, 0) + wasm_f64x2_extract_lane(acc1, 1);
            double s2 = wasm_f64x2_extract_lane(acc2, 0) + wasm_f64x2_extract_lane(acc2, 1);
            double s3 = wasm_f64x2_extract_lane(acc3, 0) + wasm_f64x2_extract_lane(acc3, 1);
            if (col < rem) {
              const double vc = vp[col];
              s0 += a0[col] * vc;
              s1 += a1[col] * vc;
              s2 += a2[col] * vc;
              s3 += a3[col] * vc;
            }
#else
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (std::size_t col = 0; col < rem; ++col) {
              const double vc = vp[col];
              s0 += a0[col] * vc;
              s1 += a1[col] * vc;
              s2 += a2[col] * vc;
              s3 += a3[col] * vc;
            }
#endif
            y_cur[row + 0] = s0;
            y_cur[row + 1] = s1;
            y_cur[row + 2] = s2;
            y_cur[row + 3] = s3;
          }
          for (; row < i1; ++row) {
            const double* __restrict__ ar = a.data() + (r0 + row) * n + r0;
            double s = 0.0;
            for (std::size_t col = 0; col < rem; ++col) s += ar[col] * vp[col];
            y_cur[row] = s;
          }

          barrier.wait(total);

          if (tid == 0U) {
            if (j > 0) {
              double t1[kBlock] = {};
              double t2[kBlock] = {};
              for (std::size_t idx = 0; idx < rem; ++idx) {
                const double vc = vp[idx];
                const double* vr = v_panel.data() + (j + 1 + idx) * b;
                const double* wr = w_panel.data() + (j + 1 + idx) * b;
                for (std::size_t c = 0; c < j; ++c) {
                  t1[c] += wr[c] * vc;
                  t2[c] += vr[c] * vc;
                }
              }
              for (std::size_t idx = 0; idx < rem; ++idx) {
                double corr = 0.0;
                const double* vr = v_panel.data() + (j + 1 + idx) * b;
                const double* wr = w_panel.data() + (j + 1 + idx) * b;
                for (std::size_t c = 0; c < j; ++c) corr += vr[c] * t1[c] + wr[c] * t2[c];
                y_cur[idx] -= corr;
              }
            }

            const double tau_k = tau[k];
            double v_dot_w = 0.0;
            for (std::size_t idx = 0; idx < rem; ++idx) {
              const double w_val = tau_k * y_cur[idx];
              y_cur[idx] = w_val;
              v_dot_w += w_val * vp[idx];
            }
            const double alpha_w = -0.5 * tau_k * v_dot_w;
            for (std::size_t idx = 0; idx < rem; ++idx) {
              w_panel[(j + 1 + idx) * b + j] = y_cur[idx] + alpha_w * vp[idx];
            }
          }
        }

        barrier.wait(total);

        const std::size_t t0 = k0 + b;
        const std::size_t m_trail = n - t0;
        const double* v_tr = v_panel.data() + b * b;
        const double* w_tr = w_panel.data() + b * b;
        const auto [i0, i1] = split_work_range(m_trail, tid, total);
        if (i0 < i1) {
          emscripten_gemm_strided(backend, false, true, i1 - i0, m_trail, b, v_tr + i0 * b, b, w_tr,
                                  b, b_trail.data() + i0 * m_trail, m_trail, 1.0, 0.0);
        }

        barrier.wait(total);

        for (std::size_t i = i0; i < i1; ++i) {
          double* a_row = a.data() + (t0 + i) * n + t0;
          const double* b_row = b_trail.data() + i * m_trail;
          for (std::size_t j = 0; j < m_trail; ++j) {
            a_row[j] -= b_row[j] + b_trail[j * m_trail + i];
          }
        }

        barrier.wait(total);
        k0 += b;
      }

      if (tid == 0U) {
        diag[n - 2] = a[(n - 2) * n + (n - 2)];
        sub[n - 2] = a[(n - 1) * n + (n - 2)];
        diag[n - 1] = a[(n - 1) * n + (n - 1)];
        b_trail.clear();
        b_trail.shrink_to_fit();
        w_panel.clear();
        w_panel.shrink_to_fit();
        // Pre-subtract all rank-1 split boundaries so all leaves decouple in parallel.
        for (std::size_t p = 1; p < num_leaves; ++p) {
          const std::size_t split = leaf_starts[p];
          const double rho = std::abs(sub[split - 1]);
          diag[split - 1] -= rho;
          diag[split] -= rho;
        }
      }
      barrier.wait(total);

      // ===== Phase 2: Bottom-up iterative Gu-Eisenstat D&C (dstedc) =====
      for (std::size_t p = tid; p < num_leaves; p += total) {
        if (!solve_ok.load(std::memory_order_relaxed)) break;
        const std::size_t s0 = leaf_starts[p];
        const std::size_t len = leaf_starts[p + 1] - s0;
        block_q[p].assign(len * len, 0.0);
        for (std::size_t i = 0; i < len; ++i) block_q[p][i * len + i] = 1.0;
        if (!tridiag_leaf_tql2(len, diag.data() + s0, sub.data() + s0, block_q[p].data())) {
          solve_ok.store(false, std::memory_order_relaxed);
          break;
        }
      }
      barrier.wait(total);
      if (!solve_ok.load(std::memory_order_acquire)) return;

      DstedcMergeScratch local_ws;
      SpinBarrier dummy_barrier;
      for (std::size_t stride = 1; stride < num_leaves; stride <<= 1U) {
        const std::size_t num_pairs = num_leaves / (2 * stride);
        if (num_pairs >= 4) {
          for (std::size_t g = tid; g < num_pairs; g += total) {
            if (!solve_ok.load(std::memory_order_relaxed)) break;
            const std::size_t left = 2 * g * stride;
            const std::size_t right = left + stride;
            const std::size_t s0 = leaf_starts[left];
            const std::size_t s1 = leaf_starts[right];
            const std::size_t s2 = leaf_starts[left + 2 * stride];
            dstedc_merge_pair(backend, diag.data() + s0, sub[s1 - 1], s1 - s0, s2 - s1,
                              block_q[left], block_q[right], local_ws, 0U, 1U, dummy_barrier);
            if (!local_ws.ok.load(std::memory_order_relaxed)) {
              solve_ok.store(false, std::memory_order_relaxed);
              break;
            }
          }
          barrier.wait(total);
          if (!solve_ok.load(std::memory_order_acquire)) return;
        } else {
          for (std::size_t g = 0; g < num_pairs; ++g) {
            const std::size_t left = 2 * g * stride;
            const std::size_t right = left + stride;
            const std::size_t s0 = leaf_starts[left];
            const std::size_t s1 = leaf_starts[right];
            const std::size_t s2 = leaf_starts[left + 2 * stride];
            dstedc_merge_pair(backend, diag.data() + s0, sub[s1 - 1], s1 - s0, s2 - s1,
                              block_q[left], block_q[right], shared_merge_ws, tid, total, barrier);
            const bool pair_ok = shared_merge_ws.ok.load(std::memory_order_acquire);
            barrier.wait(total);
            if (!pair_ok) {
              if (tid == 0U) solve_ok.store(false, std::memory_order_release);
              barrier.wait(total);
              return;
            }
          }
        }
      }

      // ===== Phase 3: Blocked WY Householder back-transformation (dormtr, nb = 32) =====
      std::vector<double>& q = block_q[0];
      const auto [c0, c1] = split_work_range(n, tid, total);
      const std::size_t ncols = c1 - c0;
      std::vector<double> w1_loc(kBlock * ncols);
      std::vector<double> w2_loc(kBlock * ncols);

      std::size_t panel_end = n - 2;
      while (panel_end > 0) {
        const std::size_t b = std::min(kBlock, panel_end);
        const std::size_t p_start = panel_end - b;
        const std::size_t r0 = p_start + 1;
        const std::size_t m_sub = n - r0;

        if (tid == 0U) {
          std::fill_n(v_panel.data(), m_sub * b, 0.0);
          for (std::size_t j = 0; j < b; ++j) {
            const std::size_t k = p_start + j;
            v_panel[j * b + j] = 1.0;
            for (std::size_t r = j + 1; r < m_sub; ++r) v_panel[r * b + j] = a[(r0 + r) * n + k];
          }
          std::fill_n(t_wy.data(), b * b, 0.0);
          for (std::size_t j = 0; j < b; ++j) {
            const double tau_j = tau[p_start + j];
            t_wy[j * b + j] = tau_j;
            if (tau_j == 0.0 || j == 0) continue;
            double z_col[kBlock] = {};
            for (std::size_t r = j; r < m_sub; ++r) {
              const double vrj = v_panel[r * b + j];
              const double* vr = v_panel.data() + r * b;
              for (std::size_t c = 0; c < j; ++c) z_col[c] += vr[c] * vrj;
            }
            for (std::size_t c = 0; c < j; ++c) z_col[c] *= -tau_j;
            for (std::size_t row = 0; row < j; ++row) {
              double acc = 0.0;
              for (std::size_t c = row; c < j; ++c) acc += t_wy[row * b + c] * z_col[c];
              t_wy[row * b + j] = acc;
            }
          }
        }

        barrier.wait(total);

        if (ncols > 0) {
          double* q_sub = q.data() + r0 * n + c0;
          emscripten_gemm_strided(backend, true, false, b, ncols, m_sub, v_panel.data(), b, q_sub,
                                  n, w1_loc.data(), ncols, 1.0, 0.0);
          emscripten_gemm_strided(backend, false, false, b, ncols, b, t_wy.data(), b, w1_loc.data(),
                                  ncols, w2_loc.data(), ncols, 1.0, 0.0);
          emscripten_gemm_strided(backend, false, false, m_sub, ncols, b, v_panel.data(), b,
                                  w2_loc.data(), ncols, q_sub, n, -1.0, 1.0);
        }

        barrier.wait(total);
        panel_end = p_start;
      }
    });

    if (!solve_ok.load(std::memory_order_acquire)) return false;
    if (scale != 1.0) {
      for (double& val : diag) val *= scale;
    }
    out = {std::move(diag), std::move(block_q[0])};
    return true;
  } catch (const std::bad_alloc&) {
    return false;
  }
}
#endif
#endif

}  // namespace

bool cpu_openblas_built() noexcept { return GENERATIVEQC_HAS_OPENBLAS != 0; }
bool cpu_openblas_lapack_built() noexcept {
  return GENERATIVEQC_HAS_OPENBLAS != 0 && GENERATIVEQC_OPENBLAS_HAS_LAPACKE != 0;
}
bool cpu_openblas_local_thread_control_built() noexcept {
  return GENERATIVEQC_HAS_OPENBLAS != 0 && GENERATIVEQC_OPENBLAS_HAS_LOCAL_THREADS != 0;
}
bool cpu_openblas_global_thread_control_built() noexcept {
  return GENERATIVEQC_HAS_OPENBLAS != 0 && GENERATIVEQC_OPENBLAS_HAS_GLOBAL_THREADS != 0;
}
bool cpu_dense_provider_available() noexcept {
#ifdef __EMSCRIPTEN__
  return emscripten_lp64_backend() != nullptr;
#else
  return cpu_openblas_built();
#endif
}

CpuLinalgProvider resolve_cpu_linalg_provider(const CpuLinalgPlan& plan, bool require_lapack) {
  validate_plan(plan);
  if (plan.provider == CpuLinalgProvider::scalar) return CpuLinalgProvider::scalar;
  const bool thread_control = plan.thread_ownership == CpuLinalgThreadOwnership::task_parallel
                                  ? cpu_openblas_local_thread_control_built()
                                  : (cpu_openblas_local_thread_control_built() ||
                                     cpu_openblas_global_thread_control_built());
  const bool usable =
      cpu_openblas_built() && thread_control && (!require_lapack || cpu_openblas_lapack_built());
  if (plan.provider == CpuLinalgProvider::openblas) {
    if (!usable)
      throw std::runtime_error(
          require_lapack
              ? "requested OpenBLAS LAPACK provider is unavailable"
              : "requested OpenBLAS provider is unavailable for this thread-ownership mode");
    return CpuLinalgProvider::openblas;
  }
  return usable ? CpuLinalgProvider::openblas : CpuLinalgProvider::scalar;
}

std::string_view cpu_linalg_target_name() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX512F__) && defined(__FMA__)
  return "x86_64-avx512f-fma";
#elif defined(__AVX2__) && defined(__FMA__)
  return "x86_64-avx2-fma";
#elif defined(__AVX2__)
  return "x86_64-avx2";
#else
  return "x86_64-generic";
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "aarch64-generic";
#else
  return "generic";
#endif
}

std::string_view cpu_linalg_provider_name(CpuLinalgProvider provider) noexcept {
  switch (provider) {
    case CpuLinalgProvider::automatic:
      return "automatic";
    case CpuLinalgProvider::scalar:
      return "scalar";
    case CpuLinalgProvider::openblas:
      return "openblas";
  }
  return "unknown";
}

CpuLinalgDiagnostic cpu_linalg_diagnostic(const CpuLinalgPlan& plan) {
  const auto provider = resolve_cpu_linalg_provider(plan);
  return {.provider = provider,
          .thread_ownership = plan.thread_ownership,
          .provider_threads = plan.provider_threads,
          .external_provider = provider == CpuLinalgProvider::openblas,
          .lapack_available = cpu_openblas_lapack_built(),
          .local_thread_control = cpu_openblas_local_thread_control_built(),
          .global_thread_control = cpu_openblas_global_thread_control_built(),
          .cpu_target = cpu_linalg_target_name()};
}

void cpu_gemm(char a_trans, char b_trans, std::size_t m, std::size_t n, std::size_t k,
              const double* a, const double* b, double* c, double alpha, double beta,
              const CpuLinalgPlan& plan) {
  const bool ta = transpose(a_trans);
  const bool tb = transpose(b_trans);
  validate_plan(plan);
  if (!m || !n) return;
  const auto elements = checked_matrix_elements(m, n);
  if (!c) throw std::invalid_argument("CPU GEMM received null storage");
  if (!k || alpha == 0.0) {
    if (beta == 0.0)
      std::fill(c, c + elements, 0.0);
    else if (beta != 1.0)
      for (std::size_t i = 0; i < elements; ++i) c[i] *= beta;
    return;
  }
  checked_matrix_elements(m, k);
  checked_matrix_elements(k, n);
  if (!a || !b) throw std::invalid_argument("CPU GEMM received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, k) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_gemm(ta, tb, m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
#elif defined(__EMSCRIPTEN__)
  if (plan.provider != CpuLinalgProvider::scalar && fits_emscripten_lp64(m, n, k) &&
      static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) >= 256.0) {
    if (const auto* backend = emscripten_lp64_backend()) {
      const bool track_top_gemm =
          plan.thread_ownership != CpuLinalgThreadOwnership::task_parallel &&
          (m >= 64 && n >= 64 && k >= 64);
      const auto t0 = track_top_gemm ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
      try {
        emscripten_gemm(*backend, ta, tb, m, n, k, a, b, c, alpha, beta, plan);
        if (track_top_gemm) {
          auto& prof = runtime::web_phase_profile::active();
          ++prof.gemm_calls;
          prof.gemm_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        return;
      } catch (const std::bad_alloc&) {
        // Fall back to scalar GEMM if the Eigen provider runs out of scratch memory.
      }
    }
  }
#endif
  scalar_gemm(ta, tb, m, n, k, a, b, c, alpha, beta);
}

void cpu_sgemm(char a_trans, char b_trans, std::size_t m, std::size_t n, std::size_t k,
               const float* a, const float* b, float* c, float alpha, float beta,
               const CpuLinalgPlan& plan) {
  const bool ta = transpose(a_trans);
  const bool tb = transpose(b_trans);
  validate_plan(plan);
  if (!m || !n) return;
  const auto elements = checked_float_matrix_elements(m, n);
  if (!c) throw std::invalid_argument("CPU SGEMM received null storage");
  if (!k || alpha == 0.0f) {
    if (beta == 0.0f)
      std::fill(c, c + elements, 0.0f);
    else if (beta != 1.0f)
      for (std::size_t i = 0; i < elements; ++i) c[i] *= beta;
    return;
  }
  checked_float_matrix_elements(m, k);
  checked_float_matrix_elements(k, n);
  if (!a || !b) throw std::invalid_argument("CPU SGEMM received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, k) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS && (defined(CBLAS_H) || defined(CBLAS_ENUM_DEFINED_H))
  if (provider == CpuLinalgProvider::openblas) {
    openblas_sgemm(ta, tb, m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
#elif defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  (void)provider;
  const bool allow_parallel = plan.provider != CpuLinalgProvider::scalar &&
                              plan.thread_ownership != CpuLinalgThreadOwnership::task_parallel;
  emscripten_sgemm_parallel(ta, tb, m, n, k, a, b, c, alpha, beta, allow_parallel);
  return;
#else
  (void)provider;
#endif
  blocked_sgemm_strided(ta, tb, m, n, k, a, ta ? m : k, b, tb ? k : n, c, n, alpha, beta);
}

void cpu_congruence(char coefficient_transpose, std::size_t n, const double* coefficients,
                    const double* matrix, double* result, double* workspace,
                    const CpuLinalgPlan& plan) {
  bool transposed = false;
  if (coefficient_transpose == 'T' || coefficient_transpose == 't')
    transposed = true;
  else if (coefficient_transpose != 'N' && coefficient_transpose != 'n')
    throw std::invalid_argument("CPU congruence transpose must be N or T");
  validate_plan(plan);
  if (!n) return;
  checked_matrix_elements(n, n);
  if (!coefficients || !matrix || !result || !workspace)
    throw std::invalid_argument("CPU congruence received null storage");
  if (workspace == coefficients || workspace == matrix || workspace == result ||
      result == coefficients || result == matrix)
    throw std::invalid_argument("CPU congruence requires non-aliasing input/output/workspace");

  if (transposed) {
    cpu_gemm('N', 'N', n, n, n, matrix, coefficients, workspace, 1.0, 0.0, plan);
    cpu_gemm('T', 'N', n, n, n, coefficients, workspace, result, 1.0, 0.0, plan);
  } else {
    cpu_gemm('N', 'N', n, n, n, coefficients, matrix, workspace, 1.0, 0.0, plan);
    cpu_gemm('N', 'T', n, n, n, workspace, coefficients, result, 1.0, 0.0, plan);
  }
}

void cpu_gemv(char trans, std::size_t m, std::size_t n, const double* a, const double* x, double* y,
              double alpha, double beta, const CpuLinalgPlan& plan) {
  const bool transposed = gemv_transpose(trans);
  validate_plan(plan);
  const std::size_t output_size = transposed ? n : m;
  const std::size_t input_size = transposed ? m : n;
  if (!output_size) return;
  checked_matrix_elements(output_size, 1);
  if (!y) throw std::invalid_argument("CPU GEMV received null output storage");
  if (!input_size || alpha == 0.0) {
    if (beta == 0.0)
      std::fill(y, y + output_size, 0.0);
    else if (beta != 1.0)
      for (std::size_t i = 0; i < output_size; ++i) y[i] *= beta;
    return;
  }
  checked_matrix_elements(m, n);
  if (!a || !x) throw std::invalid_argument("CPU GEMV received null input storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, 1) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_gemv(transposed, m, n, a, x, y, alpha, beta, plan);
    return;
  }
#elif defined(__EMSCRIPTEN__)
  if (plan.provider != CpuLinalgProvider::scalar && fits_emscripten_lp64(m, n, 1) &&
      static_cast<double>(m) * static_cast<double>(n) >= 256.0) {
    if (const auto* backend = emscripten_lp64_backend()) {
      try {
        emscripten_gemm(*backend, transposed, false, output_size, 1, input_size, a, x, y, alpha,
                        beta, plan);
        return;
      } catch (const std::bad_alloc&) {
        // Fall back to scalar GEMV if the Eigen provider runs out of scratch memory.
      }
    }
  }
#endif
  scalar_gemv(transposed, m, n, a, x, y, alpha, beta);
}

void cpu_ger(std::size_t m, std::size_t n, const double* x, const double* y, double* a,
             double alpha, const CpuLinalgPlan& plan) {
  validate_plan(plan);
  if (!m || !n) return;
  checked_matrix_elements(m, n);
  if (alpha == 0.0) return;
  if (!x || !y || !a) throw std::invalid_argument("CPU GER received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, 1) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_ger(m, n, x, y, a, alpha, plan);
    return;
  }
#endif
  scalar_ger(m, n, x, y, a, alpha);
}

void cpu_symm(char side, char uplo, std::size_t m, std::size_t n, const double* a, const double* b,
              double* c, double alpha, double beta, const CpuLinalgPlan& plan) {
  const bool left = symm_left_side(side);
  const bool upper = symm_upper_triangle(uplo);
  validate_plan(plan);
  if (!m || !n) return;
  const auto elements = checked_matrix_elements(m, n);
  if (!c) throw std::invalid_argument("CPU SYMM received null output storage");
  if (alpha == 0.0) {
    if (beta == 0.0)
      std::fill(c, c + elements, 0.0);
    else if (beta != 1.0)
      for (std::size_t i = 0; i < elements; ++i) c[i] *= beta;
    return;
  }
  const std::size_t order = left ? m : n;
  checked_matrix_elements(order, order);
  if (!a || !b) throw std::invalid_argument("CPU SYMM received null input storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, order) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_symm(left, upper, m, n, a, b, c, alpha, beta, plan);
    return;
  }
#endif
  scalar_symm(left, upper, m, n, a, b, c, alpha, beta);
}

void cpu_syr(char uplo, std::size_t n, const double* x, double* a, double alpha,
             const CpuLinalgPlan& plan) {
  const bool upper = syr_upper_triangle(uplo);
  validate_plan(plan);
  if (!n) return;
  checked_matrix_elements(n, n);
  if (alpha == 0.0) return;
  if (!x || !a) throw std::invalid_argument("CPU SYR received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(n, n, 1) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_syr(upper, n, x, a, alpha, plan);
    return;
  }
#endif
  scalar_syr(upper, n, x, a, alpha);
}

void cpu_syr2(char uplo, std::size_t n, const double* x, const double* y, double* a, double alpha,
              const CpuLinalgPlan& plan) {
  const bool upper = syr2_upper_triangle(uplo);
  validate_plan(plan);
  if (!n) return;
  checked_matrix_elements(n, n);
  if (alpha == 0.0) return;
  if (!x || !y || !a) throw std::invalid_argument("CPU SYR2 received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(n, n, 1) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_syr2(upper, n, x, y, a, alpha, plan);
    return;
  }
#endif
  scalar_syr2(upper, n, x, y, a, alpha);
}

void cpu_syrk(char uplo, char trans, std::size_t n, std::size_t k, const double* a, double* c,
              double alpha, double beta, const CpuLinalgPlan& plan) {
  const bool upper = upper_triangle(uplo);
  const bool transposed = syrk_transpose(trans);
  validate_plan(plan);
  if (!n) return;
  checked_matrix_elements(n, n);
  if (!c) throw std::invalid_argument("CPU SYRK received null storage");
  if (!k || alpha == 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t first_column = upper ? i : 0;
      const std::size_t last_column = upper ? n : i + 1;
      for (std::size_t j = first_column; j < last_column; ++j) {
        const std::size_t index = i * n + j;
        if (beta == 0.0)
          c[index] = 0.0;
        else if (beta != 1.0)
          c[index] *= beta;
      }
    }
    return;
  }
  checked_matrix_elements(transposed ? k : n, transposed ? n : k);
  if (!a) throw std::invalid_argument("CPU SYRK received null storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(n, n, k) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_syrk(upper, transposed, n, k, a, c, alpha, beta, plan);
    return;
  }
#elif defined(__EMSCRIPTEN__)
  if (plan.provider != CpuLinalgProvider::scalar) {
    if (const auto* backend = emscripten_lp64_backend();
        backend && try_emscripten_syrk(*backend, upper, transposed, n, k, a, c, alpha, beta, plan))
      return;
  }
#endif
  scalar_syrk(upper, transposed, n, k, a, c, alpha, beta);
}

void cpu_syr2k(char uplo, char trans, std::size_t n, std::size_t k, const double* a,
               const double* b, double* c, double alpha, double beta, const CpuLinalgPlan& plan) {
  const bool upper = syr2k_upper_triangle(uplo);
  const bool transposed = syr2k_transpose(trans);
  validate_plan(plan);
  if (!n) return;
  checked_matrix_elements(n, n);
  if (!c) throw std::invalid_argument("CPU SYR2K received null output storage");
  if (!k || alpha == 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t first_column = upper ? i : 0;
      const std::size_t last_column = upper ? n : i + 1;
      for (std::size_t j = first_column; j < last_column; ++j) {
        const std::size_t index = i * n + j;
        if (beta == 0.0)
          c[index] = 0.0;
        else if (beta != 1.0)
          c[index] *= beta;
      }
    }
    return;
  }
  checked_matrix_elements(transposed ? k : n, transposed ? n : k);
  if (!a || !b) throw std::invalid_argument("CPU SYR2K received null input storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(n, n, k) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_syr2k(upper, transposed, n, k, a, b, c, alpha, beta, plan);
    return;
  }
#endif
  scalar_syr2k(upper, transposed, n, k, a, b, c, alpha, beta);
}

void cpu_trsm(char side, char uplo, char trans, char diag, std::size_t m, std::size_t n,
              const double* a, double* b, double alpha, const CpuLinalgPlan& plan) {
  const bool left = trsm_left_side(side);
  const bool upper = trsm_upper_triangle(uplo);
  const bool transposed = trsm_transpose(trans);
  const bool unit_diagonal = trsm_unit_diagonal(diag);
  validate_plan(plan);
  if (!m || !n) return;
  const auto elements = checked_matrix_elements(m, n);
  if (!b) throw std::invalid_argument("CPU TRSM received null output storage");
  if (alpha == 0.0) {
    std::fill(b, b + elements, 0.0);
    return;
  }
  const std::size_t order = left ? m : n;
  checked_matrix_elements(order, order);
  if (!a) throw std::invalid_argument("CPU TRSM received null triangular storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, order) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_trsm(left, upper, transposed, unit_diagonal, m, n, a, b, alpha, plan);
    return;
  }
#elif defined(__EMSCRIPTEN__)
  if (plan.provider != CpuLinalgProvider::scalar) {
    if (const auto* backend = emscripten_lp64_backend();
        backend &&
        try_emscripten_trsm(*backend, left, upper, transposed, unit_diagonal, m, n, a, b, alpha))
      return;
  }
#endif
  scalar_trsm(left, upper, transposed, unit_diagonal, m, n, a, b, alpha);
}

void cpu_trmm(char side, char uplo, char trans, char diag, std::size_t m, std::size_t n,
              const double* a, double* b, double alpha, const CpuLinalgPlan& plan) {
  const bool left = trmm_left_side(side);
  const bool upper = trmm_upper_triangle(uplo);
  const bool transposed = trmm_transpose(trans);
  const bool unit_diagonal = trmm_unit_diagonal(diag);
  validate_plan(plan);
  if (!m || !n) return;
  const auto elements = checked_matrix_elements(m, n);
  if (!b) throw std::invalid_argument("CPU TRMM received null output storage");
  if (alpha == 0.0) {
    std::fill(b, b + elements, 0.0);
    return;
  }
  const std::size_t order = left ? m : n;
  checked_matrix_elements(order, order);
  if (!a) throw std::invalid_argument("CPU TRMM received null triangular storage");

  CpuLinalgProvider provider = plan.provider;
  if (provider == CpuLinalgProvider::automatic) {
    provider =
        fits_openblas(m, n, order) ? resolve_cpu_linalg_provider(plan) : CpuLinalgProvider::scalar;
  } else {
    provider = resolve_cpu_linalg_provider(plan);
  }
#if GENERATIVEQC_HAS_OPENBLAS
  if (provider == CpuLinalgProvider::openblas) {
    openblas_trmm(left, upper, transposed, unit_diagonal, m, n, a, b, alpha, plan);
    return;
  }
#endif
  scalar_trmm(left, upper, transposed, unit_diagonal, m, n, a, b, alpha);
}

int cpu_cholesky_lower(double* matrix, std::size_t n, const CpuLinalgPlan& plan) {
  validate_plan(plan);
  if (!n) return 0;
  checked_matrix_elements(n, n);
  if (!matrix) throw std::invalid_argument("CPU Cholesky received null storage");
#if GENERATIVEQC_HAS_OPENBLAS
  if (resolve_cpu_linalg_provider(plan, true) == CpuLinalgProvider::openblas)
    return openblas_cholesky_lower(matrix, n, plan);
#else
  (void)resolve_cpu_linalg_provider(plan, true);
#ifdef __EMSCRIPTEN__
  if (plan.provider != CpuLinalgProvider::scalar) {
    int info = 0;
    if (const auto* backend = emscripten_lp64_backend();
        backend && try_emscripten_cholesky_lower(*backend, matrix, n, info))
      return info;
  }
#endif
#endif
  return scalar_cholesky_lower(matrix, n);
}

CpuSymmetricEigenResult cpu_symmetric_eigen(std::vector<double> matrix, std::size_t n,
                                            const CpuLinalgPlan& plan) {
  return cpu_symmetric_eigen(std::move(matrix), n, plan, 0.0);
}

CpuSymmetricEigenResult cpu_symmetric_eigen(std::vector<double> matrix, std::size_t n,
                                            const CpuLinalgPlan& plan,
                                            double absolute_off_diagonal_tolerance) {
  validate_plan(plan);
  if (!std::isfinite(absolute_off_diagonal_tolerance) || absolute_off_diagonal_tolerance < 0.0)
    throw std::invalid_argument(
        "CPU symmetric eigensolver absolute tolerance must be finite and nonnegative");
  if (absolute_off_diagonal_tolerance > 0.0 && plan.provider != CpuLinalgProvider::scalar)
    throw std::invalid_argument(
        "CPU symmetric eigensolver absolute tolerance requires explicit scalar provider");
  if (!n || n > std::numeric_limits<std::size_t>::max() / n || matrix.size() != n * n)
    throw std::invalid_argument("CPU symmetric eigensolver dimensions are inconsistent");
  if (!std::all_of(matrix.begin(), matrix.end(), [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("CPU symmetric eigensolver requires finite input");
#if GENERATIVEQC_HAS_OPENBLAS
  if (resolve_cpu_linalg_provider(plan, true) == CpuLinalgProvider::openblas) {
    const auto prepared = solver::cpu::prepare_owned_symmetric_eigen(
        n, solver::cpu::SymmetricEigenFamily::lapack_owned_row_major);
    return solver::cpu::execute_symmetric_eigen(
        prepared, std::move(matrix),
        [](std::vector<double> input, std::size_t order, const void* context) {
          return openblas_symmetric_eigen(std::move(input), order,
                                          *static_cast<const CpuLinalgPlan*>(context));
        },
        &plan);
  }
#else
  (void)resolve_cpu_linalg_provider(plan, true);
#ifdef __EMSCRIPTEN__
  // On Emscripten, GENERATIVEQC_CPU_LINALG_PROVIDER=scalar and OpenBLAS is absent.
  // Dispatch matrices of order >= 16 without an explicit scalar Jacobi cap to the
  // linked Eigen 5.0.1 SIMD128 dsyevd provider (this also accelerates DF metric
  // eigensolves that pass an uncapped scalar plan). For large matrices (n >= 192)
  // on WASM-MT outside any parallel region, use the parallel blocked WY + D&C
  // solver with bounded fallback to single-threaded Eigen dsyevd.
  if (absolute_off_diagonal_tolerance == 0.0) {
    if (const auto* backend = emscripten_lp64_backend()) {
      auto& prof = runtime::web_phase_profile::active();
      ++prof.eig_calls;
      runtime::web_phase_profile::ScopedTimer eig_timer(prof.eig_seconds);
      CpuSymmetricEigenResult eigen_result;
#ifdef __EMSCRIPTEN_PTHREADS__
      if (try_emscripten_parallel_symmetric_eigen(*backend, matrix, n, eigen_result))
        return eigen_result;
#endif
      if (try_emscripten_symmetric_eigen(*backend, matrix, n, eigen_result)) return eigen_result;
    }
  }
#endif
#endif
  const auto prepared = solver::cpu::prepare_owned_symmetric_eigen(
      n, solver::cpu::SymmetricEigenFamily::scalar_owned_row_major,
      absolute_off_diagonal_tolerance);
  return solver::cpu::execute_symmetric_eigen(prepared, std::move(matrix));
}

void cpu_gemm_compensated(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda, const double* b,
                          std::size_t ldb, double beta, double* c, std::size_t ldc) {
  if (m == 0 || n == 0) return;
  if (!c) throw std::invalid_argument("CPU compensated GEMM received null output storage");
  auto check_strided_footprint = [](std::size_t stored_rows, std::size_t stored_cols,
                                    std::size_t ld) {
    if (ld < stored_cols) {
      throw std::invalid_argument("CPU compensated GEMM received invalid leading dimension");
    }
    if (stored_rows == 0 || stored_cols == 0) return;
    const std::size_t max_elems = std::numeric_limits<std::size_t>::max() / sizeof(double);
    const std::size_t last_row = stored_rows - 1;
    if (last_row > 0 && ld > max_elems / last_row) {
      throw std::length_error("CPU compensated GEMM strided matrix footprint overflows size_t");
    }
    const std::size_t row_span = last_row * ld;
    if (stored_cols > max_elems - row_span) {
      throw std::length_error("CPU compensated GEMM strided matrix footprint overflows size_t");
    }
  };
  check_strided_footprint(m, n, ldc);
  if (k == 0 || alpha == 0.0) {
    for (std::size_t i = 0; i < m; ++i) {
      double* row = c + i * ldc;
      if (beta == 0.0) {
        std::fill_n(row, n, 0.0);
      } else if (beta != 1.0) {
        for (std::size_t j = 0; j < n; ++j) row[j] *= beta;
      }
    }
    return;
  }
  if (!a || !b) throw std::invalid_argument("CPU compensated GEMM received null input storage");
  check_strided_footprint(trans_a ? k : m, trans_a ? m : k, lda);
  check_strided_footprint(trans_b ? n : k, trans_b ? k : n, ldb);
  const std::size_t mk = checked_matrix_elements(m, k);
  const std::size_t nk = checked_matrix_elements(n, k);
  const std::size_t mn = checked_matrix_elements(m, n);
#ifdef __EMSCRIPTEN__
  (void)mn;
#endif

  struct CompensatedDouble {
    double hi{0.0};
    double lo{0.0};
  };
  auto dd_add = [](CompensatedDouble& acc, double val) noexcept {
    const double s = acc.hi + val;
    const double v = s - acc.hi;
    const double e = (acc.hi - (s - v)) + (val - v);
    const double t = acc.lo + e;
    const double hi = s + t;
    acc.lo = (s - hi) + t;
    acc.hi = hi;
  };
  auto dd_fma = [&](CompensatedDouble& acc, double x, double y) noexcept {
    const double p = x * y;
    const double err = std::fma(x, y, -p);
    dd_add(acc, p);
    dd_add(acc, err);
  };

  std::vector<double> a_buf;
  const double* a_rows = a;
  std::size_t a_stride = lda;
  if (trans_a) {
    a_buf.resize(mk);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t p = 0; p < k; ++p) {
        a_buf[i * k + p] = a[p * lda + i];
      }
    }
    a_rows = a_buf.data();
    a_stride = k;
  }
  std::vector<double> b_buf;
  const double* b_rows = b;
  std::size_t b_stride = ldb;
  if (!trans_b) {
    b_buf.resize(nk);
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t p = 0; p < k; ++p) {
        b_buf[j * k + p] = b[p * ldb + j];
      }
    }
    b_rows = b_buf.data();
    b_stride = k;
  }

  auto compute_rows = [&](std::size_t row_begin, std::size_t row_end) {
    for (std::size_t i = row_begin; i < row_end; ++i) {
      const double* ar = a_rows + i * a_stride;
      std::size_t j = 0;
      for (; j + 3 < n; j += 4) {
        const double* br0 = b_rows + (j + 0) * b_stride;
        const double* br1 = b_rows + (j + 1) * b_stride;
        const double* br2 = b_rows + (j + 2) * b_stride;
        const double* br3 = b_rows + (j + 3) * b_stride;
        CompensatedDouble acc0{}, acc1{}, acc2{}, acc3{};
        for (std::size_t p = 0; p < k; ++p) {
          const double ap = ar[p];
          dd_fma(acc0, ap, br0[p]);
          dd_fma(acc1, ap, br1[p]);
          dd_fma(acc2, ap, br2[p]);
          dd_fma(acc3, ap, br3[p]);
        }
        const double s0 = acc0.hi + acc0.lo;
        const double s1 = acc1.hi + acc1.lo;
        const double s2 = acc2.hi + acc2.lo;
        const double s3 = acc3.hi + acc3.lo;
        if (beta == 0.0) {
          c[i * ldc + j + 0] = alpha * s0;
          c[i * ldc + j + 1] = alpha * s1;
          c[i * ldc + j + 2] = alpha * s2;
          c[i * ldc + j + 3] = alpha * s3;
        } else {
          c[i * ldc + j + 0] = beta * c[i * ldc + j + 0] + alpha * s0;
          c[i * ldc + j + 1] = beta * c[i * ldc + j + 1] + alpha * s1;
          c[i * ldc + j + 2] = beta * c[i * ldc + j + 2] + alpha * s2;
          c[i * ldc + j + 3] = beta * c[i * ldc + j + 3] + alpha * s3;
        }
      }
      for (; j < n; ++j) {
        const double* br = b_rows + j * b_stride;
        CompensatedDouble acc{};
        for (std::size_t p = 0; p < k; ++p) {
          dd_fma(acc, ar[p], br[p]);
        }
        const double sum = acc.hi + acc.lo;
        c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * sum;
      }
    }
  };

#ifndef __EMSCRIPTEN__
  const unsigned hw = std::thread::hardware_concurrency();
  const bool large_work = m >= 8 && mn >= 1024 && k >= 16 && (mn >= 262144 / k);
  const std::size_t n_threads =
      (hw > 1 && large_work) ? std::min<std::size_t>({m, static_cast<std::size_t>(hw), 16}) : 1;
  if (n_threads > 1) {
    std::exception_ptr first_exc;
    std::mutex exc_mutex;
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    struct WorkerJoinGuard {
      std::vector<std::thread>& threads;
      ~WorkerJoinGuard() {
        for (auto& w : threads) {
          if (w.joinable()) w.join();
        }
      }
    } join_guard{workers};
    const std::size_t chunk = (m + n_threads - 1) / n_threads;
    std::size_t unstarted_row = m;
    for (std::size_t t = 1; t < n_threads; ++t) {
      const std::size_t r0 = t * chunk;
      const std::size_t r1 = std::min(m, r0 + chunk);
      if (r0 >= r1) continue;
      try {
        workers.emplace_back([&, r0, r1] {
          try {
            compute_rows(r0, r1);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
          }
        });
      } catch (const std::system_error&) {
        unstarted_row = r0;
        break;
      }
    }
    try {
      compute_rows(0, std::min(m, chunk));
      if (unstarted_row < m) compute_rows(unstarted_row, m);
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
    return;
  }
#endif
  compute_rows(0, m);
}

}  // namespace generativeqc::tensor
