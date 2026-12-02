#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace generativeqc::dft::user_expression {

// Runtime transport and failure boundaries only. The compiler supplies the
// canonical scalar mathematics; no functional, derivative or SCF algebra lives
// here. Output is caller-owned scratch and must be discarded on nonzero status.
template <std::size_t Features, std::size_t OutputCount, std::size_t MaxPoints, class Scalar>
int points(const double* input, std::size_t input_count, double* output, std::size_t output_count,
           std::size_t npoint, Scalar scalar) noexcept {
  static_assert(Features == 2 || Features == 5 || Features == 7);
  static_assert(OutputCount == 1 || OutputCount == 1 + Features ||
                OutputCount == 1 + Features + Features * (Features + 1) / 2);
  static_assert(MaxPoints <= 65536);
  if (npoint > MaxPoints || input_count != Features * npoint ||
      output_count != OutputCount * npoint)
    return -1;
  if (!npoint) return 0;
  if (!input || !output) return -1;
  // The gradient cross product is signed; all other features are nonnegative.
  for (std::size_t i = 0; i < input_count; ++i)
    if (!std::isfinite(input[i]) || (input[i] < 0.0 && i / npoint != 3)) return -2;
  if constexpr (Features >= 5) {
    // Test the Gram bound without squaring extremely large or tiny features.
    for (std::size_t point = 0; point < npoint; ++point) {
      const double bound =
          std::sqrt(input[2 * npoint + point]) * std::sqrt(input[4 * npoint + point]);
      if (std::abs(input[3 * npoint + point]) >
          bound * (1 + 8 * std::numeric_limits<double>::epsilon()))
        return -2;
    }
  }
  for (std::size_t point = 0; point < npoint; ++point) {
    double features[Features];
    for (std::size_t row = 0; row < Features; ++row) features[row] = input[row * npoint + point];
    double values[OutputCount];
    scalar(features, values);
    for (std::size_t row = 0; row < OutputCount; ++row)
      if (!std::isfinite(values[row])) return static_cast<int>(row + 1);
    for (std::size_t row = 0; row < OutputCount; ++row) output[row * npoint + point] = values[row];
  }
  return 0;
}

}  // namespace generativeqc::dft::user_expression
