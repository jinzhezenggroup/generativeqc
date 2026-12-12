#ifndef GENERATIVEQC_SOLVER_DENSE_LINEAR_HPP
#define GENERATIVEQC_SOLVER_DENSE_LINEAR_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace generativeqc::solver {

/** Small pivoted dense FP64 solve used by host iterative-solver policies.
 *
 * The input matrix is row-major and square with dimension rhs.size(). A pivot
 * below 1e-14 or any nonfinite pivot fails closed and leaves x unchanged.
 */
inline bool solve_dense_linear(std::vector<double> matrix, std::vector<double> rhs,
                               std::vector<double>& x) {
  const std::size_t n = rhs.size();
  if (n && n > std::numeric_limits<std::size_t>::max() / n) return false;
  if (matrix.size() != n * n) return false;

  for (std::size_t column = 0; column < n; ++column) {
    std::size_t pivot = column;
    for (std::size_t row = column + 1; row < n; ++row) {
      if (std::abs(matrix[row * n + column]) > std::abs(matrix[pivot * n + column])) pivot = row;
    }
    const double diagonal = matrix[pivot * n + column];
    if (!std::isfinite(diagonal) || std::abs(diagonal) < 1.0e-14) return false;
    if (pivot != column) {
      for (std::size_t j = 0; j < n; ++j) std::swap(matrix[column * n + j], matrix[pivot * n + j]);
      std::swap(rhs[column], rhs[pivot]);
    }
    for (std::size_t j = column; j < n; ++j) matrix[column * n + j] /= diagonal;
    rhs[column] /= diagonal;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == column) continue;
      const double factor = matrix[row * n + column];
      for (std::size_t j = column; j < n; ++j)
        matrix[row * n + j] -= factor * matrix[column * n + j];
      rhs[row] -= factor * rhs[column];
    }
  }

  if (!std::all_of(rhs.begin(), rhs.end(), [](double value) { return std::isfinite(value); }))
    return false;
  x = std::move(rhs);
  return true;
}

/** Small pivoted dense FP64 solve via Gaussian elimination with back-substitution.
 *
 * Solves `a * x = b` for row-major `n x n` matrix `a` and length-`n` vector `b`,
 * writing the solution into `b` on success. Any pivot below `pivot_tolerance` or
 * any nonfinite pivot/solution fails closed and leaves `b` unchanged.
 */
inline bool solve_dense_linear_in_place(std::vector<double> a, std::vector<double>& b,
                                        std::size_t n, double pivot_tolerance = 1.0e-14) {
  if (n && n > std::numeric_limits<std::size_t>::max() / n) return false;
  if (a.size() != n * n || b.size() != n) return false;

  std::vector<double> rhs = b;
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(a[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < pivot_tolerance) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
      }
      std::swap(rhs[col], rhs[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
      }
      rhs[row] -= factor * rhs[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = rhs[row];
    for (std::size_t j = row + 1; j < n; ++j) {
      sum -= a[row * n + j] * rhs[j];
    }
    rhs[row] = sum / a[row * n + row];
    if (!std::isfinite(rhs[row])) {
      return false;
    }
  }
  b = std::move(rhs);
  return true;
}

}  // namespace generativeqc::solver

#endif
