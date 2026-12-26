#pragma once

#include <cstddef>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(GQC_ORDERED_BINARY_FORCE_SCALAR)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define GQC_ORDERED_BINARY_AVX2 1
#else
#define GQC_ORDERED_BINARY_AVX2 0
#endif

namespace generativeqc::tensor::ordered_binary_contraction {

/** Runtime capability only; generated layout/alias/finite guards own admission. */
inline bool available() noexcept {
#if GQC_ORDERED_BINARY_AVX2
#if defined(_MSC_VER)
  // clang-cl defines __clang__ but links against the MSVC runtime without
  // libclang_rt.builtins' __cpu_model; query CPUID + XCR0 directly instead.
  int info[4]{};
  __cpuid(info, 0);
  if (info[0] < 7) return false;
  __cpuid(info, 1);
  if ((info[2] & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28))) return false;
  if ((_xgetbv(0) & 0x6) != 0x6) return false;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2");
#endif
#else
  return false;
#endif
}

inline bool should_parallelize(std::size_t rows, std::size_t columns,
                               std::size_t reductions) noexcept {
  if (rows < 4 || !columns || !reductions) return false;
  constexpr std::size_t kThreshold = 32768;
  if (rows >= kThreshold || columns >= kThreshold || reductions >= kThreshold) return true;
  const std::size_t rc = rows * columns;
  return rc >= kThreshold || rc * reductions >= kThreshold;
}

#if GQC_ORDERED_BINARY_AVX2
enum class LoadMode { broadcast, contiguous, strided };

template <LoadMode Mode>
__attribute__((target("avx2"))) inline __m256d load(const double* values, std::size_t offset,
                                                    std::size_t stride) noexcept {
  if constexpr (Mode == LoadMode::broadcast) return _mm256_set1_pd(values[offset]);
  if constexpr (Mode == LoadMode::contiguous) return _mm256_loadu_pd(values + offset);
  return _mm256_set_pd(values[offset + 3 * stride], values[offset + 2 * stride],
                       values[offset + stride], values[offset]);
}

/** Lanes are independent columns, not terms of a horizontal reduction. Each
 * entry retains the TensorIR operand order and serial reduction sequence.
 * When Scaled is true, each term evaluates (scale * left) * right in exact
 * left-to-right IEEE-754 order so intermediate rounding/overflow matches serial
 * evaluation bit-for-bit. No panels, FMA or BLAS are used.
 */
template <LoadMode LeftMode, LoadMode RightMode, bool Scaled>
__attribute__((target("avx2"))) inline void unit(
    std::size_t rows, std::size_t columns, std::size_t reductions, double scale, const double* left,
    std::size_t left_row, std::size_t left_column, std::size_t left_reduction, const double* right,
    std::size_t right_row, std::size_t right_column, std::size_t right_reduction,
    double* output) noexcept {
  [[maybe_unused]] const auto scale_vec = Scaled ? _mm256_set1_pd(scale) : _mm256_setzero_pd();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (should_parallelize(rows, columns, reductions))
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    std::size_t column{};
    for (; columns - column >= 4; column += 4) {
      auto sum = _mm256_setzero_pd();
      const auto left_base = row * left_row + column * left_column;
      const auto right_base = row * right_row + column * right_column;
      for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
        auto lhs_val = load<LeftMode>(left, left_base + reduction * left_reduction, left_column);
        if constexpr (Scaled) lhs_val = _mm256_mul_pd(scale_vec, lhs_val);
        const auto rhs_val =
            load<RightMode>(right, right_base + reduction * right_reduction, right_column);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(lhs_val, rhs_val));
      }
      _mm256_storeu_pd(output + row * columns + column, sum);
    }
    for (; column < columns; ++column) {
      double sum{};
      for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
        const double lhs_val =
            left[row * left_row + column * left_column + reduction * left_reduction];
        const double rhs_val =
            right[row * right_row + column * right_column + reduction * right_reduction];
        sum += Scaled ? (scale * lhs_val) * rhs_val : lhs_val * rhs_val;
      }
      output[row * columns + column] = sum;
    }
  }
}

/** Reuse one operand across four independent output rows and two 4-wide column
 * panels (4x8 FP64 register tile). Every vector accumulator retains the exact
 * ascending reduction order and left-to-right (scale * left) * right product
 * order; register blocking shares loads, never reduction terms.
 * ShareLeft requires left_row == 0, otherwise right_row must be zero.
 */
template <LoadMode LeftMode, LoadMode RightMode, bool ShareLeft, bool Scaled>
__attribute__((target("avx2"))) inline void shared_rows(
    std::size_t rows, std::size_t columns, std::size_t reductions, double scale, const double* left,
    std::size_t left_row, std::size_t left_column, std::size_t left_reduction, const double* right,
    std::size_t right_row, std::size_t right_column, std::size_t right_reduction,
    double* output) noexcept {
  constexpr LoadMode SharedMode = ShareLeft ? LeftMode : RightMode;
  constexpr LoadMode SeparateMode = ShareLeft ? RightMode : LeftMode;
  const auto* shared = ShareLeft ? left : right;
  const auto* separate = ShareLeft ? right : left;
  const auto shared_column = ShareLeft ? left_column : right_column;
  const auto shared_reduction = ShareLeft ? left_reduction : right_reduction;
  const auto separate_row = ShareLeft ? right_row : left_row;
  const auto separate_column = ShareLeft ? right_column : left_column;
  const auto separate_reduction = ShareLeft ? right_reduction : left_reduction;
  [[maybe_unused]] const auto scale_vec = Scaled ? _mm256_set1_pd(scale) : _mm256_setzero_pd();
  const std::size_t row_blocks = rows / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_blocks >= 2 && \
                                                  should_parallelize(rows, columns, reductions))
#endif
  for (std::size_t block = 0; block < row_blocks; ++block) {
    const std::size_t row = block * 4;
    std::size_t column{};
    for (; columns - column >= 8; column += 8) {
      auto s00 = _mm256_setzero_pd(), s01 = _mm256_setzero_pd();
      auto s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd();
      auto s20 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd();
      auto s30 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd();
      const auto shared_base0 = column * shared_column;
      const auto shared_base1 = (column + 4) * shared_column;
      const auto sep_base0 = row * separate_row + column * separate_column;
      [[maybe_unused]] const auto sep_base1 = row * separate_row + (column + 4) * separate_column;
      for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
        const auto sh_off = reduction * shared_reduction;
        const auto sp_off = reduction * separate_reduction;
        auto common0 = load<SharedMode>(shared, shared_base0 + sh_off, shared_column);
        auto common1 = load<SharedMode>(shared, shared_base1 + sh_off, shared_column);
        if constexpr (Scaled && ShareLeft) {
          common0 = _mm256_mul_pd(scale_vec, common0);
          common1 = _mm256_mul_pd(scale_vec, common1);
        }
        auto r0_0 = load<SeparateMode>(separate, sep_base0 + sp_off, separate_column);
        auto r1_0 =
            load<SeparateMode>(separate, sep_base0 + separate_row + sp_off, separate_column);
        auto r2_0 =
            load<SeparateMode>(separate, sep_base0 + 2 * separate_row + sp_off, separate_column);
        auto r3_0 =
            load<SeparateMode>(separate, sep_base0 + 3 * separate_row + sp_off, separate_column);
        if constexpr (Scaled && !ShareLeft) {
          r0_0 = _mm256_mul_pd(scale_vec, r0_0);
          r1_0 = _mm256_mul_pd(scale_vec, r1_0);
          r2_0 = _mm256_mul_pd(scale_vec, r2_0);
          r3_0 = _mm256_mul_pd(scale_vec, r3_0);
        }
        if constexpr (SeparateMode == LoadMode::broadcast) {
          if constexpr (ShareLeft) {
            s00 = _mm256_add_pd(s00, _mm256_mul_pd(common0, r0_0));
            s01 = _mm256_add_pd(s01, _mm256_mul_pd(common1, r0_0));
            s10 = _mm256_add_pd(s10, _mm256_mul_pd(common0, r1_0));
            s11 = _mm256_add_pd(s11, _mm256_mul_pd(common1, r1_0));
            s20 = _mm256_add_pd(s20, _mm256_mul_pd(common0, r2_0));
            s21 = _mm256_add_pd(s21, _mm256_mul_pd(common1, r2_0));
            s30 = _mm256_add_pd(s30, _mm256_mul_pd(common0, r3_0));
            s31 = _mm256_add_pd(s31, _mm256_mul_pd(common1, r3_0));
          } else {
            s00 = _mm256_add_pd(s00, _mm256_mul_pd(r0_0, common0));
            s01 = _mm256_add_pd(s01, _mm256_mul_pd(r0_0, common1));
            s10 = _mm256_add_pd(s10, _mm256_mul_pd(r1_0, common0));
            s11 = _mm256_add_pd(s11, _mm256_mul_pd(r1_0, common1));
            s20 = _mm256_add_pd(s20, _mm256_mul_pd(r2_0, common0));
            s21 = _mm256_add_pd(s21, _mm256_mul_pd(r2_0, common1));
            s30 = _mm256_add_pd(s30, _mm256_mul_pd(r3_0, common0));
            s31 = _mm256_add_pd(s31, _mm256_mul_pd(r3_0, common1));
          }
        } else {
          auto r0_1 = load<SeparateMode>(separate, sep_base1 + sp_off, separate_column);
          auto r1_1 =
              load<SeparateMode>(separate, sep_base1 + separate_row + sp_off, separate_column);
          auto r2_1 =
              load<SeparateMode>(separate, sep_base1 + 2 * separate_row + sp_off, separate_column);
          auto r3_1 =
              load<SeparateMode>(separate, sep_base1 + 3 * separate_row + sp_off, separate_column);
          if constexpr (Scaled && !ShareLeft) {
            r0_1 = _mm256_mul_pd(scale_vec, r0_1);
            r1_1 = _mm256_mul_pd(scale_vec, r1_1);
            r2_1 = _mm256_mul_pd(scale_vec, r2_1);
            r3_1 = _mm256_mul_pd(scale_vec, r3_1);
          }
          if constexpr (ShareLeft) {
            s00 = _mm256_add_pd(s00, _mm256_mul_pd(common0, r0_0));
            s01 = _mm256_add_pd(s01, _mm256_mul_pd(common1, r0_1));
            s10 = _mm256_add_pd(s10, _mm256_mul_pd(common0, r1_0));
            s11 = _mm256_add_pd(s11, _mm256_mul_pd(common1, r1_1));
            s20 = _mm256_add_pd(s20, _mm256_mul_pd(common0, r2_0));
            s21 = _mm256_add_pd(s21, _mm256_mul_pd(common1, r2_1));
            s30 = _mm256_add_pd(s30, _mm256_mul_pd(common0, r3_0));
            s31 = _mm256_add_pd(s31, _mm256_mul_pd(common1, r3_1));
          } else {
            s00 = _mm256_add_pd(s00, _mm256_mul_pd(r0_0, common0));
            s01 = _mm256_add_pd(s01, _mm256_mul_pd(r0_1, common1));
            s10 = _mm256_add_pd(s10, _mm256_mul_pd(r1_0, common0));
            s11 = _mm256_add_pd(s11, _mm256_mul_pd(r1_1, common1));
            s20 = _mm256_add_pd(s20, _mm256_mul_pd(r2_0, common0));
            s21 = _mm256_add_pd(s21, _mm256_mul_pd(r2_1, common1));
            s30 = _mm256_add_pd(s30, _mm256_mul_pd(r3_0, common0));
            s31 = _mm256_add_pd(s31, _mm256_mul_pd(r3_1, common1));
          }
        }
      }
      _mm256_storeu_pd(output + row * columns + column, s00);
      _mm256_storeu_pd(output + row * columns + column + 4, s01);
      _mm256_storeu_pd(output + (row + 1) * columns + column, s10);
      _mm256_storeu_pd(output + (row + 1) * columns + column + 4, s11);
      _mm256_storeu_pd(output + (row + 2) * columns + column, s20);
      _mm256_storeu_pd(output + (row + 2) * columns + column + 4, s21);
      _mm256_storeu_pd(output + (row + 3) * columns + column, s30);
      _mm256_storeu_pd(output + (row + 3) * columns + column + 4, s31);
    }
    for (; columns - column >= 4; column += 4) {
      auto first_sum = _mm256_setzero_pd();
      auto second_sum = _mm256_setzero_pd();
      auto third_sum = _mm256_setzero_pd();
      auto fourth_sum = _mm256_setzero_pd();
      const auto shared_base = column * shared_column;
      const auto separate_base = row * separate_row + column * separate_column;
      for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
        auto common =
            load<SharedMode>(shared, shared_base + reduction * shared_reduction, shared_column);
        if constexpr (Scaled && ShareLeft) common = _mm256_mul_pd(scale_vec, common);
        auto first = load<SeparateMode>(separate, separate_base + reduction * separate_reduction,
                                        separate_column);
        auto second = load<SeparateMode>(
            separate, separate_base + separate_row + reduction * separate_reduction,
            separate_column);
        auto third = load<SeparateMode>(
            separate, separate_base + 2 * separate_row + reduction * separate_reduction,
            separate_column);
        auto fourth = load<SeparateMode>(
            separate, separate_base + 3 * separate_row + reduction * separate_reduction,
            separate_column);
        if constexpr (Scaled && !ShareLeft) {
          first = _mm256_mul_pd(scale_vec, first);
          second = _mm256_mul_pd(scale_vec, second);
          third = _mm256_mul_pd(scale_vec, third);
          fourth = _mm256_mul_pd(scale_vec, fourth);
        }
        if constexpr (ShareLeft) {
          first_sum = _mm256_add_pd(first_sum, _mm256_mul_pd(common, first));
          second_sum = _mm256_add_pd(second_sum, _mm256_mul_pd(common, second));
          third_sum = _mm256_add_pd(third_sum, _mm256_mul_pd(common, third));
          fourth_sum = _mm256_add_pd(fourth_sum, _mm256_mul_pd(common, fourth));
        } else {
          first_sum = _mm256_add_pd(first_sum, _mm256_mul_pd(first, common));
          second_sum = _mm256_add_pd(second_sum, _mm256_mul_pd(second, common));
          third_sum = _mm256_add_pd(third_sum, _mm256_mul_pd(third, common));
          fourth_sum = _mm256_add_pd(fourth_sum, _mm256_mul_pd(fourth, common));
        }
      }
      _mm256_storeu_pd(output + row * columns + column, first_sum);
      _mm256_storeu_pd(output + (row + 1) * columns + column, second_sum);
      _mm256_storeu_pd(output + (row + 2) * columns + column, third_sum);
      _mm256_storeu_pd(output + (row + 3) * columns + column, fourth_sum);
    }
    for (std::size_t offset = 0; offset < 4; ++offset)
      for (std::size_t tail = column; tail < columns; ++tail) {
        double sum{};
        for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
          const double lhs_val =
              left[(row + offset) * left_row + tail * left_column + reduction * left_reduction];
          const double rhs_val =
              right[(row + offset) * right_row + tail * right_column + reduction * right_reduction];
          sum += Scaled ? (scale * lhs_val) * rhs_val : lhs_val * rhs_val;
        }
        output[(row + offset) * columns + tail] = sum;
      }
  }
  const std::size_t rem_row = row_blocks * 4;
  if (rem_row < rows)
    unit<LeftMode, RightMode, Scaled>(
        rows - rem_row, columns, reductions, scale, reductions ? left + rem_row * left_row : left,
        left_row, left_column, left_reduction, reductions ? right + rem_row * right_row : right,
        right_row, right_column, right_reduction, output + rem_row * columns);
}

/** Only a real row-invariant operand selects register reuse. Small extents
 * and contractions without that property retain the incumbent row schedule.
 */
template <LoadMode LeftMode, LoadMode RightMode, bool Scaled>
inline void selected_unit(std::size_t rows, std::size_t columns, std::size_t reductions,
                          double scale, const double* left, std::size_t left_row,
                          std::size_t left_column, std::size_t left_reduction, const double* right,
                          std::size_t right_row, std::size_t right_column,
                          std::size_t right_reduction, double* output) noexcept {
  if (rows >= 4 && columns >= 4) {
    if (!left_row) {
      shared_rows<LeftMode, RightMode, true, Scaled>(
          rows, columns, reductions, scale, left, left_row, left_column, left_reduction, right,
          right_row, right_column, right_reduction, output);
      return;
    }
    if (!right_row) {
      shared_rows<LeftMode, RightMode, false, Scaled>(
          rows, columns, reductions, scale, left, left_row, left_column, left_reduction, right,
          right_row, right_column, right_reduction, output);
      return;
    }
  }
  unit<LeftMode, RightMode, Scaled>(rows, columns, reductions, scale, left, left_row, left_column,
                                    left_reduction, right, right_row, right_column, right_reduction,
                                    output);
}

/** Select invariant load modes outside the ordered reduction. */
template <LoadMode LeftMode, bool Scaled>
inline void right_dispatch(std::size_t rows, std::size_t columns, std::size_t reductions,
                           double scale, const double* left, std::size_t left_row,
                           std::size_t left_column, std::size_t left_reduction, const double* right,
                           std::size_t right_row, std::size_t right_column,
                           std::size_t right_reduction, double* output) noexcept {
  if (!right_column)
    selected_unit<LeftMode, LoadMode::broadcast, Scaled>(
        rows, columns, reductions, scale, left, left_row, left_column, left_reduction, right,
        right_row, right_column, right_reduction, output);
  else if (right_column == 1)
    selected_unit<LeftMode, LoadMode::contiguous, Scaled>(
        rows, columns, reductions, scale, left, left_row, left_column, left_reduction, right,
        right_row, right_column, right_reduction, output);
  else
    selected_unit<LeftMode, LoadMode::strided, Scaled>(
        rows, columns, reductions, scale, left, left_row, left_column, left_reduction, right,
        right_row, right_column, right_reduction, output);
}
#endif

template <bool Scaled>
inline void apply_impl(std::size_t rows, std::size_t columns, std::size_t reductions, double scale,
                       const double* left, std::size_t left_row, std::size_t left_column,
                       std::size_t left_reduction, const double* right, std::size_t right_row,
                       std::size_t right_column, std::size_t right_reduction,
                       double* output) noexcept {
  if (!rows || !columns) return;
#if GQC_ORDERED_BINARY_AVX2
  if (available()) {
    if (!left_column)
      right_dispatch<LoadMode::broadcast, Scaled>(rows, columns, reductions, scale, left, left_row,
                                                  left_column, left_reduction, right, right_row,
                                                  right_column, right_reduction, output);
    else if (left_column == 1)
      right_dispatch<LoadMode::contiguous, Scaled>(rows, columns, reductions, scale, left, left_row,
                                                   left_column, left_reduction, right, right_row,
                                                   right_column, right_reduction, output);
    else
      right_dispatch<LoadMode::strided, Scaled>(rows, columns, reductions, scale, left, left_row,
                                                left_column, left_reduction, right, right_row,
                                                right_column, right_reduction, output);
    return;
  }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (should_parallelize(rows, columns, reductions))
#endif
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < columns; ++column) {
      double sum{};
      for (std::size_t reduction = 0; reduction < reductions; ++reduction) {
        const double lhs_val =
            left[row * left_row + column * left_column + reduction * left_reduction];
        const double rhs_val =
            right[row * right_row + column * right_column + reduction * right_reduction];
        sum += Scaled ? (scale * lhs_val) * rhs_val : lhs_val * rhs_val;
      }
      output[row * columns + column] = sum;
    }
}

/** Execute an admitted row-major output in caller-owned scratch. Empty output
 * dimensions return before traversing another, potentially huge extent; empty
 * reductions publish zeros without reading either operand. The scalar fallback
 * also makes direct use safe on CPUs without AVX2. Compile with FP contraction
 * disabled, as for the serial host emitter.
 */
inline void apply(std::size_t rows, std::size_t columns, std::size_t reductions, const double* left,
                  std::size_t left_row, std::size_t left_column, std::size_t left_reduction,
                  const double* right, std::size_t right_row, std::size_t right_column,
                  std::size_t right_reduction, double* output) noexcept {
  apply_impl<false>(rows, columns, reductions, 1.0, left, left_row, left_column, left_reduction,
                    right, right_row, right_column, right_reduction, output);
}

/** Scaled variant evaluating (scale * left) * right in exact left-to-right
 * IEEE-754 order for arbitrary finite FP64 coefficients.
 */
inline void apply_scaled(std::size_t rows, std::size_t columns, std::size_t reductions,
                         double scale, const double* left, std::size_t left_row,
                         std::size_t left_column, std::size_t left_reduction, const double* right,
                         std::size_t right_row, std::size_t right_column,
                         std::size_t right_reduction, double* output) noexcept {
  apply_impl<true>(rows, columns, reductions, scale, left, left_row, left_column, left_reduction,
                   right, right_row, right_column, right_reduction, output);
}
}  // namespace generativeqc::tensor::ordered_binary_contraction

#undef GQC_ORDERED_BINARY_AVX2
