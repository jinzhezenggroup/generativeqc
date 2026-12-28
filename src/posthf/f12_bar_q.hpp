#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define GQC_F12_BAR_Q_AVX2 1
#else
#define GQC_F12_BAR_Q_AVX2 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define GQC_F12_BAR_Q_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define GQC_F12_BAR_Q_NO_CONTRACT
#endif

namespace generativeqc::f12::detail {
namespace bar_q {

GQC_F12_BAR_Q_NO_CONTRACT inline void add_product(double a, double b, double& hi,
                                                  double& lo) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const double product = a * b;
  const double product_error = std::fma(a, b, -product);
  const double sum = hi + product;
  const double part = sum - hi;
  const double sum_error = (hi - (sum - part)) + (product - part);
  const double correction = lo + product_error + sum_error;
  hi = sum + correction;
  lo = correction - (hi - sum);
}

inline void accumulate_scalar(std::size_t rows, std::size_t cols, const double* ao_mnq,
                              const double* bar_fock_ao, double* hi, double* lo) noexcept {
  for (std::size_t mn = 0; mn < rows; ++mn) {
    const double weight = bar_fock_ao[mn];
    const double* row = ao_mnq + mn * cols;
    for (std::size_t a = 0; a < cols; ++a) add_product(row[a], weight, hi[a], lo[a]);
  }
}

#if GQC_F12_BAR_Q_AVX2
__attribute__((target("avx2,fma"))) GQC_F12_BAR_Q_NO_CONTRACT inline void accumulate_avx2(
    std::size_t rows, std::size_t cols, const double* ao_mnq, const double* bar_fock_ao, double* hi,
    double* lo) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  // SIMD lanes are independent auxiliary columns. Each has the same product,
  // error terms and AO-pair reduction order as the scalar path.
  const std::size_t vector_cols = cols - cols % 4;
  for (std::size_t mn = 0; mn < rows; ++mn) {
    const double weight = bar_fock_ao[mn];
    const auto lane_weight = _mm256_set1_pd(weight);
    const double* row = ao_mnq + mn * cols;
    std::size_t a = 0;
    for (; a < vector_cols; a += 4) {
      const auto value = _mm256_loadu_pd(row + a);
      const auto old_hi = _mm256_loadu_pd(hi + a);
      const auto old_lo = _mm256_loadu_pd(lo + a);
      const auto product = _mm256_mul_pd(value, lane_weight);
      const auto product_error = _mm256_fmsub_pd(value, lane_weight, product);
      const auto sum = _mm256_add_pd(old_hi, product);
      const auto part = _mm256_sub_pd(sum, old_hi);
      const auto sum_error = _mm256_add_pd(_mm256_sub_pd(old_hi, _mm256_sub_pd(sum, part)),
                                           _mm256_sub_pd(product, part));
      const auto correction = _mm256_add_pd(_mm256_add_pd(old_lo, product_error), sum_error);
      const auto new_hi = _mm256_add_pd(sum, correction);
      _mm256_storeu_pd(hi + a, new_hi);
      _mm256_storeu_pd(lo + a, _mm256_sub_pd(correction, _mm256_sub_pd(new_hi, sum)));
    }
    for (; a < cols; ++a) add_product(row[a], weight, hi[a], lo[a]);
  }
}
#endif

}  // namespace bar_q

// bar_q[A] = sum_mn bar_fock_ao[mn] * ao_mnq[mn, A]. This visits the input panel
// once and rounds each compensated sum on output. The output may not alias either input.
inline void compute_compensated_bar_q_cpu(std::size_t rows, std::size_t cols, const double* ao_mnq,
                                          const double* bar_fock_ao, double* out) {
  if (cols == 0) return;
  std::vector<double> lo(cols, 0.0);
  std::fill_n(out, cols, 0.0);
#if GQC_F12_BAR_Q_AVX2
  if (cols >= 4 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    bar_q::accumulate_avx2(rows, cols, ao_mnq, bar_fock_ao, out, lo.data());
  } else
#endif
  {
    bar_q::accumulate_scalar(rows, cols, ao_mnq, bar_fock_ao, out, lo.data());
  }
  for (std::size_t a = 0; a < cols; ++a) out[a] += lo[a];
}

}  // namespace generativeqc::f12::detail

#undef GQC_F12_BAR_Q_AVX2
#undef GQC_F12_BAR_Q_NO_CONTRACT
