#include "integrals/density_fitting_metric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <utility>

#include "core/finite_reductions.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::integrals {
namespace {
std::size_t index(std::size_t row, std::size_t column, std::size_t n) { return row * n + column; }

using EigenResult = tensor::CpuSymmetricEigenResult;

EigenResult symmetric_eigen(std::vector<double> matrix, std::size_t n) {
  // Native builds keep small metrics (n <= 128) on the deterministic scalar Jacobi
  // schedule and exact planned workspace contract, while routing large auxiliary
  // metrics (n > 128, e.g. Benzene/30+ atom DF solves) to OpenBLAS dsyevd.
  // WASM builds with a linked Eigen backend dispatch uncapped scalar plans to
  // Eigen SIMD128 dsyevd from n >= 16, so this native threshold does not apply there.
  const auto provider =
      n > 128 ? tensor::CpuLinalgProvider::automatic : tensor::CpuLinalgProvider::scalar;
  const tensor::CpuLinalgPlan plan{provider, tensor::CpuLinalgThreadOwnership::task_parallel, 1};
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
  // For large auxiliary metrics (n > 128), compute diag(Q^T * F * Q) via one
  // GEMM (F * Q) + O(n^2) column dot products instead of an O(n^3) scalar triple
  // loop; small metrics (n <= 128) keep zero extra workspace and exact GEMM counts.
  std::vector<double> fq;
  if (n > 128) {
    fq.assign(elements, 0.0);
    const tensor::CpuLinalgPlan gemm_plan{tensor::CpuLinalgProvider::automatic,
                                          tensor::CpuLinalgThreadOwnership::task_parallel, 1};
    tensor::cpu_gemm('N', 'N', n, n, n, function_value_matrix.data(), q.data(), fq.data(), 1.0, 0.0,
                     gemm_plan);
  }
  for (std::size_t i = 0; i < n; ++i) {
    double projected_value = 0.0;
    if (n > 128) {
      for (std::size_t row = 0; row < n; ++row) projected_value += q[row * n + i] * fq[row * n + i];
    } else {
      for (std::size_t row = 0; row < n; ++row)
        for (std::size_t column = 0; column < n; ++column)
          projected_value +=
              q[row * n + i] * function_value_matrix[row * n + column] * q[column * n + i];
    }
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
  std::vector<std::size_t> retained_indices;
  retained_indices.reserve(dimension);
  for (std::size_t item = 0; item < dimension; ++item) {
    const double value = eigen.values[item];
    if (std::abs(value - result.absolute_threshold) <= resolution) result.response_valid = false;
    if (value <= result.absolute_threshold) continue;
    ++result.effective_rank;
    smallest_retained = std::min(smallest_retained, value);
    retained_indices.push_back(item);
  }
  if (result.effective_rank == 0) {
    throw std::runtime_error("Coulomb metric threshold removed every auxiliary direction");
  }
  if (dimension > 128) {
    // Form R = V_scaled * V_scaled^T where V_scaled[:, k] = lambda_k^(-1/4) * V[:, k]
    // via a single dense GEMM (OpenBLAS on native, Eigen SIMD128 on WASM).
    const std::size_t rank = result.effective_rank;
    std::vector<double> scaled(dimension * rank, 0.0);
    for (std::size_t k = 0; k < rank; ++k) {
      const std::size_t item = retained_indices[k];
      const double scale = 1.0 / std::sqrt(std::sqrt(eigen.values[item]));
      for (std::size_t row = 0; row < dimension; ++row) {
        scaled[row * rank + k] = eigen.vectors[index(row, item, dimension)] * scale;
      }
    }
    const tensor::CpuLinalgPlan gemm_plan{tensor::CpuLinalgProvider::automatic,
                                          tensor::CpuLinalgThreadOwnership::task_parallel, 1};
    tensor::cpu_gemm('N', 'T', dimension, dimension, rank, scaled.data(), scaled.data(),
                     result.inverse_square_root.data(), 1.0, 0.0, gemm_plan);
    // Enforce exact symmetry after BLAS rounding.
    for (std::size_t row = 0; row < dimension; ++row) {
      for (std::size_t col = row + 1; col < dimension; ++col) {
        const double avg = 0.5 * (result.inverse_square_root[index(row, col, dimension)] +
                                  result.inverse_square_root[index(col, row, dimension)]);
        result.inverse_square_root[index(row, col, dimension)] = avg;
        result.inverse_square_root[index(col, row, dimension)] = avg;
      }
    }
  } else {
    for (const std::size_t item : retained_indices) {
      const double scale = 1.0 / std::sqrt(eigen.values[item]);
      for (std::size_t row = 0; row < dimension; ++row) {
        for (std::size_t column = 0; column < dimension; ++column) {
          result.inverse_square_root[index(row, column, dimension)] +=
              eigen.vectors[index(row, item, dimension)] * scale *
              eigen.vectors[index(column, item, dimension)];
        }
      }
    }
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
// compensated double-double evaluation whenever FP64 rounding error could
// mask a violation of `residual_tolerance` (e.g., strict tolerances or
// high-condition metrics with cond ~ 1e10).
double compute_whitening_residual(const std::vector<double>& w, const std::vector<double>& sym,
                                  std::size_t n, double residual_tolerance,
                                  const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n * n, 0.0);
  std::vector<double> gram(n * n, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, w.data(), sym.data(), tmp.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', n, n, n, tmp.data(), w.data(), gram.data(), 1.0, 0.0, plan);
  double max_err = 0.0;
  double norm_w_inf = 0.0;
  double norm_j_inf = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double row_w = 0.0;
    double row_j = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      row_w += std::abs(w[i * n + j]);
      row_j += std::abs(sym[i * n + j]);
      const double target = (i == j) ? 1.0 : 0.0;
      const double v = gram[i * n + j];
      if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
      max_err = std::max(max_err, std::abs(v - target));
    }
    norm_w_inf = std::max(norm_w_inf, row_w);
    norm_j_inf = std::max(norm_j_inf, row_j);
  }
  // Entrywise FP64 rounding bound for fl(fl(W J) W^T) - I: accept the fast GEMM
  // residual only when max_err plus a conservative rounding margin strictly
  // satisfies `residual_tolerance`.
  const double unit_roundoff = 0.5 * std::numeric_limits<double>::epsilon();
  const double fast_error_bound =
      (2.0 * static_cast<double>(n) + 2.0) * unit_roundoff * norm_w_inf * norm_w_inf * norm_j_inf;
  if (std::isfinite(fast_error_bound) && max_err + fast_error_bound <= residual_tolerance) {
    return max_err;
  }

  // Re-evaluate (W J) W^T - I with compensated double-double accumulation and
  // subtract the diagonal identity before rounding back to FP64 so both
  // cancellation noise (~eps * cond(J)) and sub-ulp tolerances are resolved.
  std::vector<double> tmp_hi(n * n, 0.0);
  std::vector<double> tmp_lo(n * n, 0.0);
  auto run_metric_parallel = [&](std::size_t items, auto&& fn) {
#ifndef __EMSCRIPTEN__
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t nt = (hw > 1 && items >= 32) ? std::min<std::size_t>({items, hw, 16}) : 1;
    if (nt > 1) {
      std::vector<std::thread> pool;
      struct JoinOnExit {
        std::vector<std::thread>& threads;
        ~JoinOnExit() noexcept {
          for (auto& th : threads) {
            if (th.joinable()) th.join();
          }
        }
      } join_guard{pool};
      pool.reserve(nt - 1);
      for (std::size_t t = 1; t < nt; ++t) pool.emplace_back([&, t] { fn(t, nt); });
      fn(0, nt);
      return;
    }
#endif
    fn(0, 1);
  };

  run_metric_parallel(n, [&](std::size_t tid, std::size_t active) {
    for (std::size_t i = tid; i < n; i += active) {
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
  });
  std::vector<double> row_max(n, 0.0);
  run_metric_parallel(n, [&](std::size_t tid, std::size_t active) {
    for (std::size_t i = tid; i < n; i += active) {
      const double* ti_hi = tmp_hi.data() + i * n;
      const double* ti_lo = tmp_lo.data() + i * n;
      double local_max = 0.0;
      for (std::size_t j = 0; j <= i; ++j) {
        const double* wj = w.data() + j * n;
        DoubleDouble acc{};
        for (std::size_t k = 0; k < n; ++k) {
          if (wj[k] != 0.0) {
            dd_fma(acc, ti_hi[k], wj[k]);
            dd_fma(acc, ti_lo[k], wj[k]);
          }
        }
        if (i == j) {
          dd_add(acc, -1.0);
        }
        const double diff = acc.hi + acc.lo;
        if (!std::isfinite(diff)) {
          local_max = std::numeric_limits<double>::infinity();
          break;
        }
        local_max = std::max(local_max, std::abs(diff));
      }
      row_max[i] = local_max;
    }
  });
  double exact_max_err = 0.0;
  for (double v : row_max) exact_max_err = std::max(exact_max_err, v);
  return exact_max_err;
}

inline void dd_sub_product(DoubleDouble& acc, DoubleDouble a, DoubleDouble b) noexcept {
  dd_fma(acc, -a.hi, b.hi);
  dd_add(acc, -(a.hi * b.lo + a.lo * b.hi));
}

inline DoubleDouble dd_quotient(DoubleDouble a, DoubleDouble b) noexcept {
  const double q = a.hi / b.hi;
  dd_fma(a, -q, b.hi);
  return {q, (a.hi + (a.lo - q * b.lo)) / b.hi};
}

bool compute_inverse_cholesky_whitener(const std::vector<double>& sym, std::size_t n,
                                       std::vector<double>& w_out) {
  // Rounding a pivot or an off-diagonal quotient to FP64 before its next
  // use contaminates small Schur complements even with compensated dots.
  // Keep the low words until the final public FP64 whitener is written.
  std::vector<DoubleDouble> lower(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      DoubleDouble acc{sym[i * n + j], 0.0};
      for (std::size_t k = 0; k < j; ++k) {
        dd_sub_product(acc, lower[i * n + k], lower[j * n + k]);
      }
      const double sum = acc.hi + acc.lo;
      if (i == j) {
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        const double root = std::sqrt(sum);
        dd_fma(acc, -root, root);
        lower[i * n + i] = {root, (acc.hi + acc.lo) / (2 * root)};
      } else {
        const auto v = dd_quotient(acc, lower[j * n + j]);
        if (!std::isfinite(v.hi) || !std::isfinite(v.lo)) return false;
        lower[i * n + j] = v;
      }
    }
  }
  // Invert lower-triangular L column-by-column in parallel to obtain W = L^{-1}.
  w_out.assign(n * n, 0.0);
  std::vector<int> col_ok(n, 1);
#ifndef __EMSCRIPTEN__
  const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
  const std::size_t nt = (hw > 1 && n >= 32) ? std::min<std::size_t>({n, hw, 16}) : 1;
#else
  const std::size_t nt = 1;
#endif
  std::vector<DoubleDouble> columns(nt * n);
  auto invert_cols = [&](std::size_t tid, std::size_t active) {
    DoubleDouble* column = columns.data() + tid * n;
    for (std::size_t j = tid; j < n; j += active) {
      const auto diag = lower[j * n + j];
      if (!std::isfinite(diag.hi) || diag.hi <= 0.0) {
        col_ok[j] = 0;
        continue;
      }
      column[j] = dd_quotient({1.0, 0.0}, diag);
      w_out[j * n + j] = column[j].hi + column[j].lo;
      for (std::size_t i = j + 1; i < n; ++i) {
        DoubleDouble acc{};
        for (std::size_t k = j; k < i; ++k) {
          dd_sub_product(acc, lower[i * n + k], column[k]);
        }
        column[i] = dd_quotient(acc, lower[i * n + i]);
        const double v = column[i].hi + column[i].lo;
        if (!std::isfinite(v)) {
          col_ok[j] = 0;
          break;
        }
        w_out[i * n + j] = v;
      }
    }
  };
#ifndef __EMSCRIPTEN__
  if (nt > 1) {
    std::vector<std::thread> pool;
    struct JoinOnExit {
      std::vector<std::thread>& threads;
      ~JoinOnExit() noexcept {
        for (auto& th : threads) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{pool};
    pool.reserve(nt - 1);
    for (std::size_t t = 1; t < nt; ++t) pool.emplace_back([&, t] { invert_cols(t, nt); });
    invert_cols(0, nt);
  } else
#endif
  {
    invert_cols(0, 1);
  }
  for (int ok : col_ok) {
    if (!ok) return false;
  }
  return true;
}

}  // namespace

DensityFittingMetricFactor factor_density_fitting_metric_ri_whitener(
    const std::vector<double>& metric, std::size_t dimension, double relative_threshold,
    double retry_relative_threshold, double residual_tolerance, bool retain_eigenpairs,
    const tensor::CpuLinalgPlan& plan) {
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

  const EigenResult eigen =
      tensor::cpu_symmetric_eigen(std::vector<double>(symmetric), dimension, plan);
  const double largest = eigen.values.back();
  const double smallest = eigen.values.front();
  if (!(largest > 0.0) || !std::isfinite(largest)) {
    throw std::runtime_error("Coulomb metric has no positive eigenspace");
  }
  // Enforce the fail-closed full-rank floor before either whitening branch so
  // truly rank-deficient metrics (min_ev <= retry_relative_threshold * max_ev)
  // are rejected even if a caller passes a smaller `relative_threshold`.
  const double retry_cutoff = std::max(1.0e-15, retry_relative_threshold * largest);
  if (!(smallest > retry_cutoff)) {
    throw std::runtime_error(
        "RI Coulomb metric is rank-deficient below inverse-Cholesky retry threshold");
  }
  const double cutoff = std::max(retry_cutoff, relative_threshold * largest);
  const double resolution = 128.0 * std::numeric_limits<double>::epsilon() * largest;

  // Attempt 1: full-rank symmetric eigendecomposition J^{-1/2} at primary threshold.
  // Restrict dense FP64 symmetric whitening to well-conditioned metrics (cond(J) <= 1e7
  // and sym_residual <= min(residual_tolerance, 1e-11)). For moderately-to-heavily
  // ill-conditioned auxiliary bases such as Br/I def2-universal-JKFIT (cond(J) ~ 8e8..1.7e9),
  // LAPACK dsyevd introduces O(cond(J) * eps) eigenvector/eigenvalue rounding jitter in
  // dense W = J^{-1/2}, causing ~1e-9 Eh point-to-point energy noise and >1e-7 Eh/bohr
  // finite-difference force discrepancies (#3602). Upgrading to the DoubleDouble
  // inverse-Cholesky whitener W = L^{-1} below keeps W^T W = J^{-1} mathematically
  // identical while preserving full FP64 energy/force smoothness (< 1e-10 Eh/bohr FD).
  constexpr double kSymWhitenerMaxCondition = 1.0e7;
  const double sym_residual_limit = std::min(residual_tolerance, 1.0e-11);
  if (smallest > cutoff + resolution && largest <= kSymWhitenerMaxCondition * smallest) {
    std::vector<double> scaled_vectors(metric_elements, 0.0);
    for (std::size_t item = 0; item < dimension; ++item) {
      const double scale = 1.0 / std::sqrt(eigen.values[item]);
      for (std::size_t row = 0; row < dimension; ++row) {
        scaled_vectors[row * dimension + item] = eigen.vectors[row * dimension + item] * scale;
      }
    }
    std::vector<double> w_sym(metric_elements, 0.0);
    tensor::cpu_gemm('N', 'T', dimension, dimension, dimension, scaled_vectors.data(),
                     eigen.vectors.data(), w_sym.data(), 1.0, 0.0, plan);
    const double sym_residual =
        compute_whitening_residual(w_sym, symmetric, dimension, sym_residual_limit, plan);
    if (sym_residual <= sym_residual_limit) {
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
  std::vector<double> w_chol;
  if (!compute_inverse_cholesky_whitener(symmetric, dimension, w_chol)) {
    throw std::runtime_error(
        "RI Coulomb metric Cholesky factorization failed on ill-conditioned retry");
  }
  const double chol_residual =
      compute_whitening_residual(w_chol, symmetric, dimension, residual_tolerance, plan);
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
    const DensityFittingMetricFactor& factor, const std::vector<double>& bar_j_inv,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = factor.dimension;
  const auto elements = checked_matrix_elements(n, "DF inverse response dimension is invalid");
  if (factor.effective_rank != n || factor.inverse_square_root.size() != elements ||
      bar_j_inv.size() != elements) {
    throw std::invalid_argument("full-rank DF inverse response requires matching full-rank factor");
  }
  require_finite(factor.inverse_square_root, "DF inverse response requires finite whitener");
  require_finite(bar_j_inv, "DF inverse response requires finite cotangent");
  std::vector<double> sym_bar(elements, 0.0);
  double max_bar = 0.0;
  double max_w = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double sb = std::midpoint(bar_j_inv[i * n + j], bar_j_inv[j * n + i]);
      sym_bar[i * n + j] = sb;
      (void)core::update_finite_max_abs(max_bar, sb);
      (void)core::update_finite_max_abs(max_w, factor.inverse_square_root[i * n + j]);
    }
  }
  if (max_bar == 0.0 || max_w == 0.0) {
    return std::vector<double>(elements, 0.0);
  }

  // Ordinary GEMM fast path when conservative intermediate bounds guarantee no
  // overflow or severe underflow in J^{-1} = W^T W, tmp = -J^{-1} sym_bar, or
  // bar_j = tmp J^{-1}.
  const double dn = static_cast<double>(n);
  const double safe_limit = 0.125 * std::numeric_limits<double>::max();
  const double safe_min = 8.0 * std::numeric_limits<double>::min();
  const double max_w_safe = std::sqrt(safe_limit / (dn * dn));
  if (max_w <= max_w_safe && max_w >= std::sqrt(safe_min)) {
    std::vector<double> j_inv(elements, 0.0);
    tensor::cpu_gemm('T', 'N', n, n, n, factor.inverse_square_root.data(),
                     factor.inverse_square_root.data(), j_inv.data(), 1.0, 0.0, plan);
    double max_jinv = 0.0;
    const bool jinv_finite = core::finite_max_abs(j_inv, max_jinv);
    if (jinv_finite && max_jinv == 0.0) {
      return std::vector<double>(elements, 0.0);
    }
    const double denom_tmp = dn * max_jinv;
    const bool tmp_safe = jinv_finite && std::isfinite(denom_tmp) && denom_tmp > 0.0 &&
                          max_bar <= safe_limit / denom_tmp &&
                          (denom_tmp * max_bar) <= safe_limit / denom_tmp;
    if (tmp_safe) {
      std::vector<double> tmp(elements, 0.0);
      std::vector<double> bar_j(elements, 0.0);
      tensor::cpu_gemm('N', 'N', n, n, n, j_inv.data(), sym_bar.data(), tmp.data(), -1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), j_inv.data(), bar_j.data(), 1.0, 0.0, plan);
      return bar_j;
    }
  }

  // Range-safe fallback via exact power-of-two column equilibration of W = W_s * D
  // (D = diag(2^{c_j})): bar_j = -D * M * (D * sym_bar * D) * M * D with M = W_s^T W_s.
  // Scaling by exact powers of two prevents spurious intermediate overflow (e.g.,
  // J = diag(2^-10, 2^10) with off-diagonal cotangents DBL_MAX / 2) without rounding error.
  std::vector<int> col_exp(n, 0);
  std::vector<double> w_scaled(elements, 0.0);
  for (std::size_t col = 0; col < n; ++col) {
    double col_max = 0.0;
    for (std::size_t row = 0; row < n; ++row) {
      (void)core::update_finite_max_abs(col_max, factor.inverse_square_root[row * n + col]);
    }
    if (col_max > 0.0) {
      col_exp[col] = std::ilogb(col_max);
      for (std::size_t row = 0; row < n; ++row) {
        w_scaled[row * n + col] =
            std::ldexp(factor.inverse_square_root[row * n + col], -col_exp[col]);
      }
    }
  }
  int e_max = std::numeric_limits<int>::min();
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t l = 0; l < n; ++l) {
      const double sb = sym_bar[k * n + l];
      if (sb != 0.0) {
        e_max = std::max(e_max, col_exp[k] + col_exp[l] + std::ilogb(sb));
      }
    }
  }
  if (e_max == std::numeric_limits<int>::min()) {
    return std::vector<double>(elements, 0.0);
  }
  std::vector<double> a_scaled(elements, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    for (std::size_t l = 0; l < n; ++l) {
      const double sb = sym_bar[k * n + l];
      if (sb != 0.0) {
        a_scaled[k * n + l] = std::ldexp(sb, col_exp[k] + col_exp[l] - e_max);
      }
    }
  }
  std::vector<double> m_gram(elements, 0.0);
  tensor::cpu_gemm('T', 'N', n, n, n, w_scaled.data(), w_scaled.data(), m_gram.data(), 1.0, 0.0,
                   plan);
  std::vector<double> tmp(elements, 0.0);
  std::vector<double> bar_j(elements, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, m_gram.data(), a_scaled.data(), tmp.data(), -1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), m_gram.data(), bar_j.data(), 1.0, 0.0, plan);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      bar_j[i * n + j] = std::ldexp(bar_j[i * n + j], col_exp[i] + col_exp[j] + e_max);
    }
  }
  return bar_j;
}

std::vector<double> density_fitting_ri_whitener_response(const DensityFittingMetricFactor& factor,
                                                         const std::vector<double>& bar_w,
                                                         const tensor::CpuLinalgPlan& plan) {
  const std::size_t n = factor.dimension;
  const auto elements = checked_matrix_elements(n, "DF whitener response dimension is invalid");
  if (factor.effective_rank != n || factor.inverse_square_root.size() != elements ||
      bar_w.size() != elements) {
    throw std::invalid_argument(
        "full-rank DF whitener response requires matching full-rank factor");
  }
  require_finite(factor.inverse_square_root, "DF whitener response requires finite whitener");
  require_finite(bar_w, "DF whitener response requires finite cotangent");

  std::vector<double> bar_j(elements, 0.0);
  if (factor.used_inverse_cholesky) {
    // Exact inverse-Cholesky derivative pullback (#3529):
    // W = L^{-1}, L L^T = J => dW = -S W where S = L^{-1} dL = tril_{1/2}(W dJ W^T).
    // tr(bar_W^T dW) = -tr((bar_W W^T)^T S) = tr(bar_J^T dJ),
    // with M = bar_W W^T, K_{ij} = K_{ji} = -0.5 * M_{ij} (i >= j), bar_J = W^T K W.
    std::vector<double> m_mat(elements, 0.0);
    tensor::cpu_gemm('N', 'T', n, n, n, bar_w.data(), factor.inverse_square_root.data(),
                     m_mat.data(), 1.0, 0.0, plan);
    std::vector<double> k_mat(elements, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      k_mat[i * n + i] = -0.5 * m_mat[i * n + i];
      for (std::size_t j = 0; j < i; ++j) {
        const double v = -0.5 * m_mat[i * n + j];
        k_mat[i * n + j] = v;
        k_mat[j * n + i] = v;
      }
    }
    std::vector<double> tmp(elements, 0.0);
    tensor::cpu_gemm('T', 'N', n, n, n, factor.inverse_square_root.data(), k_mat.data(), tmp.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), factor.inverse_square_root.data(), bar_j.data(),
                     1.0, 0.0, plan);
  } else {
    if (factor.eigenvalues.size() != n || factor.eigenvectors.size() != elements) {
      throw std::invalid_argument(
          "symmetric DF whitener response requires retained eigenpairs on factor");
    }
    require_finite(factor.eigenvalues, "DF whitener response requires finite eigenvalues");
    require_finite(factor.eigenvectors, "DF whitener response requires finite eigenvectors");
    std::vector<double> sym_bar(elements, 0.0);
    for (std::size_t p = 0; p < n; ++p) {
      sym_bar[p * n + p] = bar_w[p * n + p];
      for (std::size_t q = p + 1; q < n; ++q) {
        const double s = std::midpoint(bar_w[p * n + q], bar_w[q * n + p]);
        sym_bar[p * n + q] = s;
        sym_bar[q * n + p] = s;
      }
    }
    // Pull symmetric bar_W through J^{-1/2} via Daleckii-Krein in the retained eigenbasis of J:
    // d(J^{-1/2}) = U [ ((l_p^{-1/2} - l_q^{-1/2}) / (l_p - l_q)) * (U^T dJ U)_pq ] U^T.
    std::vector<double> tmp(elements, 0.0);
    std::vector<double> w_eig(elements, 0.0);
    tensor::cpu_gemm('T', 'N', n, n, n, factor.eigenvectors.data(), sym_bar.data(), tmp.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', n, n, n, tmp.data(), factor.eigenvectors.data(), w_eig.data(), 1.0,
                     0.0, plan);
    for (std::size_t p = 0; p < n; ++p) {
      const double lp = factor.eigenvalues[p];
      if (!(lp > 0.0)) {
        throw std::invalid_argument("symmetric DF whitener response requires positive eigenvalues");
      }
      const double sp = std::sqrt(lp);
      for (std::size_t q = 0; q < n; ++q) {
        const double lq = factor.eigenvalues[q];
        if (!(lq > 0.0)) {
          throw std::invalid_argument(
              "symmetric DF whitener response requires positive eigenvalues");
        }
        const double sq = std::sqrt(lq);
        // Cancellation-free & range-safe divided difference:
        // ((lp^{-1/2} - lq^{-1/2}) / (lp - lq)) * w = -w / (sp * sq * (sp + sq)).
        // Divide the cotangent sequentially so representable products never underflow
        // when lp, lq are very large (e.g., J = 1e250, bar_w = 1e100).
        const double sum_s = sp + sq;
        double weighted = -w_eig[p * n + q];
        if (std::isfinite(sum_s)) {
          weighted = ((weighted / sp) / sq) / sum_s;
        } else {
          const double hi = std::max(sp, sq);
          const double lo = std::min(sp, sq);
          weighted = (((weighted / hi) / hi) / (1.0 + lo / hi)) / lo;
        }
        w_eig[p * n + q] = weighted;
      }
    }
    tensor::cpu_gemm('N', 'N', n, n, n, factor.eigenvectors.data(), w_eig.data(), tmp.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n, n, n, tmp.data(), factor.eigenvectors.data(), bar_j.data(), 1.0,
                     0.0, plan);
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const double s = std::midpoint(bar_j[i * n + j], bar_j[j * n + i]);
      bar_j[i * n + j] = s;
      bar_j[j * n + i] = s;
    }
  }
  return bar_j;
}

}  // namespace generativeqc::integrals
