#include "tensor/cpu_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "tensor/cpu_gemm_compensated.hpp"
#ifdef __EMSCRIPTEN__
#include <new>
#include <string>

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
    std::string error;
    if (cpu::prepare_lp64_runtime_backend(state.backend, error) ==
            cpu::Lp64BackendStatus::success &&
        state.backend.ready()) {
      state.ready = true;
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

void emscripten_gemm(const cpu::CpuLinearAlgebraBackend& backend, bool ta, bool tb, std::size_t m,
                     std::size_t n, std::size_t k, const double* a, const double* b, double* c,
                     double alpha, double beta) {
  const auto gemm = cpu::bind_gemm(backend);
  gemm(kEmscriptenRowMajor, ta ? kEmscriptenTrans : kEmscriptenNoTrans,
       tb ? kEmscriptenTrans : kEmscriptenNoTrans, static_cast<cpu::LapackInt>(m),
       static_cast<cpu::LapackInt>(n), static_cast<cpu::LapackInt>(k), alpha, a,
       static_cast<cpu::LapackInt>(ta ? m : k), b, static_cast<cpu::LapackInt>(tb ? k : n), beta, c,
       static_cast<cpu::LapackInt>(n));
}

bool try_emscripten_syrk(const cpu::CpuLinearAlgebraBackend& backend, bool upper, bool transposed,
                         std::size_t n, std::size_t k, const double* a, double* c, double alpha,
                         double beta) {
  if (n < kEmscriptenSmallBlockLimit || !fits_emscripten_lp64(n, n, k)) return false;
  std::vector<double> full;
  try {
    full.resize(n * n);
  } catch (const std::bad_alloc&) {
    return false;
  }
  emscripten_gemm(backend, transposed, !transposed, n, n, k, a, a, full.data(), alpha, 0.0);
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
    if (alpha != 1.0)
      for (std::size_t i = 0; i < n * n; ++i) b[i] *= alpha;
    cpu::solve_lower_triangular(backend,
                                left ? cpu::TriangularSide::right : cpu::TriangularSide::left,
                                transposed ? cpu::Transpose::transpose : cpu::Transpose::none,
                                static_cast<cpu::LapackInt>(n), a, b);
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
  cpu::solve_lower_triangular(backend,
                              left ? cpu::TriangularSide::left : cpu::TriangularSide::right,
                              transposed ? cpu::Transpose::transpose : cpu::Transpose::none,
                              static_cast<cpu::LapackInt>(n), l_col.data(), b_col.data());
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
  info_out =
      static_cast<int>(cpu::cholesky_lower(backend, static_cast<cpu::LapackInt>(n), col.data()));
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
  std::vector<double> values;
  std::vector<double> work;
  std::vector<cpu::LapackInt> iwork;
  try {
    values.resize(n);
    work.resize(static_cast<std::size_t>(lwork));
    iwork.resize(static_cast<std::size_t>(liwork));
  } catch (const std::bad_alloc&) {
    return false;
  }
  const int info = static_cast<int>(
      syevd(kEmscriptenRowMajor, 'V', 'L', static_cast<cpu::LapackInt>(n), matrix.data(),
            static_cast<cpu::LapackInt>(n), values.data(), work.data(),
            static_cast<cpu::LapackInt>(lwork), iwork.data(), static_cast<cpu::LapackInt>(liwork)));
  if (info < 0)
    throw std::invalid_argument("WASM Eigen symmetric eigensolver rejected an argument");
  if (info > 0) throw std::runtime_error("WASM Eigen symmetric eigensolver did not converge");
  out = {std::move(values), std::move(matrix)};
  return true;
}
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
      emscripten_gemm(*backend, ta, tb, m, n, k, a, b, c, alpha, beta);
      return;
    }
  }
#endif
  scalar_gemm(ta, tb, m, n, k, a, b, c, alpha, beta);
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
      emscripten_gemm(*backend, transposed, false, output_size, 1, input_size, a, x, y, alpha,
                      beta);
      return;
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
        backend && try_emscripten_syrk(*backend, upper, transposed, n, k, a, c, alpha, beta))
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
  // eigensolves that pass an uncapped scalar plan).
  if (absolute_off_diagonal_tolerance == 0.0) {
    if (const auto* backend = emscripten_lp64_backend()) {
      CpuSymmetricEigenResult eigen_result;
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
