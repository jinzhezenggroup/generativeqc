#include "integrals/density_fitting_metric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "tensor/cpu_linalg.hpp"

namespace generativeqc::integrals {
namespace {
std::size_t index(std::size_t row, std::size_t column, std::size_t n) { return row * n + column; }

using EigenResult = tensor::CpuSymmetricEigenResult;

EigenResult symmetric_eigen(std::vector<double> matrix, std::size_t n) {
  // Current endpoint evidence keeps the metric eigensolve on the deterministic
  // scalar schedule; dense response products below may still use the external provider.
  const tensor::CpuLinalgPlan plan{tensor::CpuLinalgProvider::scalar,
                                   tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  return tensor::cpu_symmetric_eigen(std::move(matrix), n, plan);
}

bool checked_multiply(std::size_t first, std::size_t second, std::size_t& product) {
  if (first != 0 && second > std::numeric_limits<std::size_t>::max() / first) {
    return false;
  }
  product = first * second;
  return true;
}

std::size_t checked_matrix_elements(std::size_t dimension, const char* description) {
  std::size_t elements = 0;
  if (dimension == 0 || !checked_multiply(dimension, dimension, elements)) {
    throw std::invalid_argument(description);
  }
  return elements;
}

void require_finite(const std::vector<double>& values, const char* description) {
  if (!std::all_of(values.begin(), values.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument(description);
  }
}

}  // namespace

std::vector<double> density_fitting_metric_response(
    const std::vector<double>& metric, const std::vector<double>& function_value_matrix,
    const std::vector<double>& response, std::size_t n, double relative_threshold,
    tensor::SymmetricMatrixFunction function) {
  const auto elements = checked_matrix_elements(n, "DF metric response dimension is invalid");
  if (metric.size() != elements || function_value_matrix.size() != elements ||
      response.size() != elements || !std::isfinite(relative_threshold) ||
      relative_threshold < 0.0 || relative_threshold >= 1.0)
    throw std::invalid_argument("DF metric response dimensions or threshold are inconsistent");
  require_finite(metric, "DF metric response requires a finite metric");
  require_finite(function_value_matrix, "DF metric response requires a finite matrix function");
  require_finite(response, "DF metric response requires finite weights");

  std::vector<double> symmetric(elements);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      symmetric[i * n + j] = 0.5 * (metric[i * n + j] + metric[j * n + i]);

  const auto eigen = symmetric_eigen(std::move(symmetric), n);
  const auto& q = eigen.vectors;
  const double largest = eigen.values.back();
  if (!(largest > 0.0)) throw std::runtime_error("DF metric has no positive response subspace");
  const double cutoff = relative_threshold * largest;
  const double resolution = 128 * std::numeric_limits<double>::epsilon() * largest;
  std::vector<std::uint8_t> retained(n);
  for (std::size_t i = 0; i < n; ++i) {
    double projected_value = 0.0;
    for (std::size_t row = 0; row < n; ++row)
      for (std::size_t column = 0; column < n; ++column)
        projected_value +=
            q[row * n + i] * function_value_matrix[row * n + column] * q[column * n + i];
    if (function == tensor::SymmetricMatrixFunction::pseudoinverse) {
      retained[i] = eigen.values[i] * projected_value > 0.5;
    } else {
      retained[i] = eigen.values[i] > 0.0 && std::sqrt(eigen.values[i]) * projected_value > 0.5;
    }
    if (relative_threshold > 0.0) {
      if (std::abs(eigen.values[i] - cutoff) <= resolution)
        throw std::runtime_error("DF metric rank crossing: eigenvalue is unresolved at the cutoff");
      if (static_cast<bool>(retained[i]) != (eigen.values[i] > cutoff))
        throw std::invalid_argument(
            "DF metric function active subspace differs from its threshold");
    }
  }
  if (std::none_of(retained.begin(), retained.end(), [](std::uint8_t keep) { return keep != 0; }))
    throw std::invalid_argument("DF metric function retains no positive subspace");

  return tensor::symmetric_matrix_function_vjp(eigen.values, q, retained, response, function,
                                               resolution);
}

DensityFittingMetricFactor factor_density_fitting_metric(const std::vector<double>& metric,
                                                         std::size_t dimension,
                                                         double relative_threshold) {
  std::size_t metric_elements = 0;
  if (dimension == 0 || !checked_multiply(dimension, dimension, metric_elements) ||
      metric.size() != metric_elements) {
    throw std::invalid_argument("metric dimensions are inconsistent");
  }
  if (!(relative_threshold > 0.0) || !(relative_threshold < 1.0)) {
    throw std::invalid_argument("metric relative threshold must lie strictly between zero and one");
  }
  std::vector<double> symmetric(metric.size());
  for (std::size_t row = 0; row < dimension; ++row) {
    for (std::size_t column = 0; column < dimension; ++column) {
      const double value =
          0.5 * (metric[index(row, column, dimension)] + metric[index(column, row, dimension)]);
      if (!std::isfinite(value)) {
        throw std::invalid_argument("metric entries must be finite");
      }
      symmetric[index(row, column, dimension)] = value;
    }
  }
  const EigenResult eigen = symmetric_eigen(std::move(symmetric), dimension);
  const double largest = eigen.values.back();
  if (!(largest > 0.0) || !std::isfinite(largest)) {
    throw std::runtime_error("Coulomb metric has no positive eigenspace");
  }
  DensityFittingMetricFactor result;
  result.dimension = dimension;
  result.absolute_threshold = relative_threshold * largest;
  result.response_valid = true;
  const double resolution = 128 * std::numeric_limits<double>::epsilon() * largest;
  result.inverse_square_root.assign(metric_elements, 0.0);
  double smallest_retained = largest;
  for (std::size_t item = 0; item < dimension; ++item) {
    const double value = eigen.values[item];
    if (std::abs(value - result.absolute_threshold) <= resolution) result.response_valid = false;
    if (value <= result.absolute_threshold) continue;
    ++result.effective_rank;
    smallest_retained = std::min(smallest_retained, value);
    const double scale = 1.0 / std::sqrt(value);
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t column = 0; column < dimension; ++column) {
        result.inverse_square_root[index(row, column, dimension)] +=
            eigen.vectors[index(row, item, dimension)] * scale *
            eigen.vectors[index(column, item, dimension)];
      }
    }
  }
  if (result.effective_rank == 0) {
    throw std::runtime_error("Coulomb metric threshold removed every auxiliary direction");
  }
  result.condition_number = largest / smallest_retained;
  return result;
}

namespace {

struct DoubleDouble {
  double hi{0.0};
  double lo{0.0};
};

inline void dd_add(DoubleDouble& acc, double b) noexcept {
  const double s = acc.hi + b;
  const double v = s - acc.hi;
  const double e = (acc.hi - (s - v)) + (b - v);
  const double t = acc.lo + e;
  const double hi = s + t;
  acc.lo = (s - hi) + t;
  acc.hi = hi;
}

inline void dd_fma(DoubleDouble& acc, double a, double b) noexcept {
  const double p = a * b;
  const double err = std::fma(a, b, -p);
  dd_add(acc, p);
  dd_add(acc, err);
}

// Evaluate ||W J W^T - I||_max using fast GEMM first, falling back to
// compensated double-double evaluation only when FP64 intermediate cancellation
// in (W J) exceeds `residual_tolerance` on high-condition metrics (cond ~ 1e10).
double compute_whitening_residual(const std::vector<double>& w, const std::vector<double>& sym,
                                  std::size_t n, double residual_tolerance) {
  std::vector<double> tmp(n * n, 0.0);
  std::vector<double> gram(n * n, 0.0);
  const tensor::CpuLinalgPlan plan{};
  tensor::cpu_gemm('N', 'N', n, n, n, w.data(), sym.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n, n, n, tmp.data(), w.data(), gram.data(), 1.0, 0.0, plan);
  double max_err = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double target = (i == j) ? 1.0 : 0.0;
      const double v = gram[i * n + j];
      if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
      max_err = std::max(max_err, std::abs(v - target));
    }
  }
  if (max_err <= residual_tolerance) {
    return max_err;
  }

  // Re-evaluate (W J) W^T with compensated double-double accumulation so GEMM
  // cancellation noise (~eps * cond(J)) does not reject an accurate FP64 W while
  // genuinely inaccurate whiteners still fail closed.
  std::vector<double> tmp_hi(n * n, 0.0);
  std::vector<double> tmp_lo(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double* wi = w.data() + i * n;
    for (std::size_t k = 0; k < n; ++k) {
      DoubleDouble acc{};
      for (std::size_t m = 0; m < n; ++m) {
        if (wi[m] != 0.0) {
          dd_fma(acc, wi[m], sym[m * n + k]);
        }
      }
      tmp_hi[i * n + k] = acc.hi;
      tmp_lo[i * n + k] = acc.lo;
    }
  }
  double exact_max_err = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double* ti_hi = tmp_hi.data() + i * n;
    const double* ti_lo = tmp_lo.data() + i * n;
    for (std::size_t j = 0; j <= i; ++j) {
      const double* wj = w.data() + j * n;
      DoubleDouble acc{};
      for (std::size_t k = 0; k < n; ++k) {
        if (wj[k] != 0.0) {
          dd_fma(acc, ti_hi[k], wj[k]);
          dd_fma(acc, ti_lo[k], wj[k]);
        }
      }
      const double v = acc.hi + acc.lo;
      if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
      const double target = (i == j) ? 1.0 : 0.0;
      exact_max_err = std::max(exact_max_err, std::abs(v - target));
    }
  }
  return exact_max_err;
}

bool compute_inverse_cholesky_whitener(const std::vector<double>& sym, std::size_t n,
                                       std::vector<double>& w_out) {
  std::vector<double> lower(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      DoubleDouble acc{sym[i * n + j], 0.0};
      for (std::size_t k = 0; k < j; ++k) {
        dd_fma(acc, -lower[i * n + k], lower[j * n + k]);
      }
      const double sum = acc.hi + acc.lo;
      if (i == j) {
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        lower[i * n + i] = std::sqrt(sum);
      } else {
        const double v = sum / lower[j * n + j];
        if (!std::isfinite(v)) return false;
        lower[i * n + j] = v;
      }
    }
  }
  // Invert lower-triangular L to obtain W = L^{-1} satisfying W J W^T = I.
  w_out.assign(n * n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    const double diag = lower[j * n + j];
    if (!std::isfinite(diag) || diag <= 0.0) return false;
    w_out[j * n + j] = 1.0 / diag;
    for (std::size_t i = j + 1; i < n; ++i) {
      DoubleDouble acc{};
      for (std::size_t k = j; k < i; ++k) {
        dd_fma(acc, -lower[i * n + k], w_out[k * n + j]);
      }
      const double v = (acc.hi + acc.lo) / lower[i * n + i];
      if (!std::isfinite(v)) return false;
      w_out[i * n + j] = v;
    }
  }
  return true;
}

}  // namespace

DensityFittingMetricFactor factor_density_fitting_metric_ri_whitener(
    const std::vector<double>& metric, std::size_t dimension, double relative_threshold,
    double retry_relative_threshold, double residual_tolerance, bool retain_eigenpairs) {
  std::size_t metric_elements = 0;
  if (dimension == 0 || !checked_multiply(dimension, dimension, metric_elements) ||
      metric.size() != metric_elements) {
    throw std::invalid_argument("metric dimensions are inconsistent");
  }
  if (!std::isfinite(relative_threshold) || relative_threshold < 0.0 || relative_threshold >= 1.0) {
    throw std::invalid_argument("metric relative threshold must lie in [0, 1)");
  }
  if (!std::isfinite(retry_relative_threshold) || retry_relative_threshold <= 0.0 ||
      retry_relative_threshold >= 1.0) {
    throw std::invalid_argument("metric retry relative threshold must lie in (0, 1)");
  }
  if (!std::isfinite(residual_tolerance) || residual_tolerance <= 0.0) {
    throw std::invalid_argument("metric residual tolerance must be finite and positive");
  }

  std::vector<double> symmetric(metric_elements, 0.0);
  for (std::size_t row = 0; row < dimension; ++row) {
    for (std::size_t column = 0; column < dimension; ++column) {
      const double value =
          0.5 * (metric[index(row, column, dimension)] + metric[index(column, row, dimension)]);
      if (!std::isfinite(value)) {
        throw std::invalid_argument("metric entries must be finite");
      }
      symmetric[index(row, column, dimension)] = value;
    }
  }

  const EigenResult eigen = symmetric_eigen(symmetric, dimension);
  const double largest = eigen.values.back();
  const double smallest = eigen.values.front();
  if (!(largest > 0.0) || !std::isfinite(largest)) {
    throw std::runtime_error("Coulomb metric has no positive eigenspace");
  }
  const double cutoff = std::max(1.0e-15, relative_threshold * largest);
  const double resolution = 128.0 * std::numeric_limits<double>::epsilon() * largest;

  // Attempt 1: full-rank symmetric eigendecomposition J^{-1/2} at primary threshold.
  if (smallest > cutoff + resolution) {
    std::vector<double> scaled_vectors(metric_elements, 0.0);
    for (std::size_t item = 0; item < dimension; ++item) {
      const double scale = 1.0 / std::sqrt(eigen.values[item]);
      for (std::size_t row = 0; row < dimension; ++row) {
        scaled_vectors[row * dimension + item] = eigen.vectors[row * dimension + item] * scale;
      }
    }
    std::vector<double> w_sym(metric_elements, 0.0);
    const tensor::CpuLinalgPlan plan{};
    tensor::cpu_gemm('N', 'T', dimension, dimension, dimension, scaled_vectors.data(),
                     eigen.vectors.data(), w_sym.data(), 1.0, 0.0, plan);
    const double sym_residual =
        compute_whitening_residual(w_sym, symmetric, dimension, residual_tolerance);
    if (sym_residual <= residual_tolerance) {
      DensityFittingMetricFactor result;
      result.dimension = dimension;
      result.effective_rank = dimension;
      result.absolute_threshold = cutoff;
      result.condition_number = largest / smallest;
      result.response_valid = true;
      result.inverse_square_root = std::move(w_sym);
      result.used_inverse_cholesky = false;
      result.whitening_residual = sym_residual;
      if (retain_eigenpairs) {
        result.eigenvalues = eigen.values;
        result.eigenvectors = eigen.vectors;
      }
      return result;
    }
  }

  // Attempt 2 (#3529): ill-conditioned full-rank SPD retry via inverse Cholesky W = L^{-1}.
  // Diffuse core-valence / F12 RI bases (e.g., Al aug-cc-pwCVTZ-RIFIT, cond(J) ~ 3e10)
  // remain strictly SPD with lambda_min/lambda_max ~ 1e-11..1e-10 where symmetric J^{-1/2}
  // fails the 1e-10 cutoff or loses FP64 accuracy (~1e-6). Inverse Cholesky preserves
  // W J W^T = I to ~1e-9 while keeping all downstream DF-MP2/F12 energies and gradients exact.
  const double effective_retry_rel = std::min(relative_threshold, retry_relative_threshold);
  const double retry_cutoff = std::max(1.0e-15, effective_retry_rel * largest);
  if (!(smallest > retry_cutoff)) {
    throw std::runtime_error(
        "RI Coulomb metric is rank-deficient below inverse-Cholesky retry threshold");
  }
  std::vector<double> w_chol;
  if (!compute_inverse_cholesky_whitener(symmetric, dimension, w_chol)) {
    throw std::runtime_error(
        "RI Coulomb metric Cholesky factorization failed on ill-conditioned retry");
  }
  const double chol_residual =
      compute_whitening_residual(w_chol, symmetric, dimension, residual_tolerance);
  if (!(chol_residual <= residual_tolerance)) {
    throw std::runtime_error(
        "RI Coulomb metric inverse-Cholesky retry exceeded whitening residual tolerance");
  }
  DensityFittingMetricFactor result;
  result.dimension = dimension;
  result.effective_rank = dimension;
  result.absolute_threshold = retry_cutoff;
  result.condition_number = largest / smallest;
  result.response_valid = true;
  result.inverse_square_root = std::move(w_chol);
  result.used_inverse_cholesky = true;
  result.whitening_residual = chol_residual;
  return result;
}

std::vector<double> density_fitting_full_rank_inverse_response(
    const DensityFittingMetricFactor& factor, const std::vector<double>& bar_j_inv) {
  const std::size_t n = factor.dimension;
  const auto elements = checked_matrix_elements(n, "DF inverse response dimension is invalid");
  if (factor.effective_rank != n || factor.inverse_square_root.size() != elements ||
      bar_j_inv.size() != elements) {
    throw std::invalid_argument("full-rank DF inverse response requires matching full-rank factor");
  }
  require_finite(factor.inverse_square_root, "DF inverse response requires finite whitener");
  require_finite(bar_j_inv, "DF inverse response requires finite cotangent");
  std::vector<double> sym_bar(elements, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      sym_bar[i * n + j] = std::midpoint(bar_j_inv[i * n + j], bar_j_inv[j * n + i]);
    }
  }
  const tensor::CpuLinalgPlan plan{};
  std::vector<double> j_inv(elements, 0.0);
  tensor::cpu_gemm('T', 'N', n, n, n, factor.inverse_square_root.data(),
                   factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
  std::vector<double> tmp(elements, 0.0);
  std::vector<double> bar_j(elements, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, j_inv.data(), sym_bar.data(), tmp.data(), -1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), j_inv.data(), bar_j.data(), 1.0, 0.0, plan);
  return bar_j;
}

}  // namespace generativeqc::integrals
