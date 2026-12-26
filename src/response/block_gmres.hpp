#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "response/recycle.hpp"
#include "response/sequence.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::response {

struct BlockGmresPlan {
  std::size_t dimension{};
  std::size_t request_count{};
  std::size_t max_columns{};
  std::size_t workspace_bytes{};
  std::size_t max_numeric_bytes{};
  GmresOptions options;
};

struct BlockGmresSummary {
  std::size_t published_count{};
  std::size_t converged_count{};
  std::size_t operator_actions{};
  std::size_t rhs_rank{};
  std::size_t peak_workspace_bytes{};
  bool workspace_limited{};
  bool rank_deficient_rhs{};
};

using BlockGmresPublisher =
    std::function<void(std::size_t, const GmresResult&, std::span<const double>, std::size_t)>;

namespace block_detail {

inline double relative_residual(double residual_norm, double rhs_norm) noexcept {
  if (rhs_norm > 0.0) return residual_norm / rhs_norm;
  return residual_norm == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
}

/** Normalize without overflowing 1 / norm for subnormal or tiny finite norms. */
inline void normalize_vector(std::span<double> values, double norm) noexcept {
  if (norm < 1e-200) {
    const double scaled_inv = 1.0 / (norm * 1e150);
    for (double& value : values) value = (value * 1e150) * scaled_inv;
  } else {
    const double inv = 1.0 / norm;
    for (double& value : values) value *= inv;
  }
}

/** Modified Gram-Schmidt against contiguous row-major basis (rows x n).
 * When reorthogonalize >= 2 and basis_rows > 1, uses BLAS2 CGS2
 * (two passes of cpu_gemv) which is backward-stable to machine precision
 * while avoiding scalar inner loops.
 */
inline double orthogonalize_against(const double* basis, std::size_t basis_rows,
                                    std::span<double> work, std::span<double> coefficients,
                                    std::span<double> pass_coeffs, unsigned reorthogonalize,
                                    double tolerance) {
  std::fill(coefficients.begin(), coefficients.end(), 0.0);
  const auto n = work.size();
  if (basis_rows > 0 && n > 0) {
    if (reorthogonalize >= 2 && basis_rows > 1) {
      for (unsigned pass = 0; pass < reorthogonalize; ++pass) {
        tensor::cpu_gemv('N', basis_rows, n, basis, work.data(), pass_coeffs.data());
        for (std::size_t col = 0; col < basis_rows; ++col) coefficients[col] += pass_coeffs[col];
        tensor::cpu_gemv('T', basis_rows, n, basis, pass_coeffs.data(), work.data(), -1.0, 1.0);
        if (stable_norm(work) <= tolerance) break;
      }
    } else {
      for (unsigned pass = 0; pass < reorthogonalize; ++pass) {
        for (std::size_t col = 0; col < basis_rows; ++col) {
          const double* basis_row = basis + col * n;
          double proj = 0.0;
          tensor::cpu_gemv('N', 1, n, basis_row, work.data(), &proj);
          coefficients[col] += proj;
          for (std::size_t row = 0; row < n; ++row) work[row] -= proj * basis_row[row];
        }
        if (stable_norm(work) <= tolerance) break;
      }
    }
  }
  return stable_norm(work);
}

/** Scale-safe thin one-sided Jacobi SVD for a column-major (rows x cols) matrix
 * with rows >= cols. Produces A = U * diag(singular) * V^T where U is column-major
 * (rows x cols), singular has length cols (descending), and V is column-major (cols x cols).
 */
struct ThinSvd {
  std::size_t rows{};
  std::size_t cols{};
  std::vector<double> u;  // column-major rows x cols
  std::vector<double> singular;
  std::vector<double> v;  // column-major cols x cols
};

inline ThinSvd compute_thin_svd(std::span<const double> col_major_a, std::size_t rows,
                                std::size_t cols) {
  ThinSvd out;
  out.rows = rows;
  out.cols = cols;
  out.u.assign(rows * cols, 0.0);
  out.singular.assign(cols, 0.0);
  out.v.assign(cols * cols, 0.0);
  if (rows == 0 || cols == 0) return out;

  double max_abs = 0.0;
  for (double value : col_major_a) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite value in block GMRES SVD");
    max_abs = std::max(max_abs, std::abs(value));
  }
  for (std::size_t col = 0; col < cols; ++col) out.v[col * cols + col] = 1.0;
  if (max_abs == 0.0) return out;

  // Power-of-two scaling prevents norm overflow/underflow without rounding error.
  const int shift = std::ilogb(max_abs);
  std::vector<double> work(col_major_a.begin(), col_major_a.end());
  if (shift != 0) {
    for (double& value : work) value = std::scalbn(value, -shift);
  }

  const std::size_t max_sweeps = cols > 32 ? std::size_t{256} : std::max<std::size_t>(48, 8 * cols);
  constexpr double eps = std::numeric_limits<double>::epsilon();
  for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
    bool rotated = false;
    for (std::size_t first = 0; first < cols; ++first) {
      for (std::size_t second = first + 1; second < cols; ++second) {
        auto left = std::span<double>(work.data() + first * rows, rows);
        auto right = std::span<double>(work.data() + second * rows, rows);
        const double left_norm = stable_norm(left);
        const double right_norm = stable_norm(right);
        if (left_norm == 0.0 || right_norm == 0.0) continue;
        double cross = 0.0;
        for (std::size_t row = 0; row < rows; ++row)
          cross = std::fma(left[row] / left_norm, right[row] / right_norm, cross);
        if (std::abs(cross) <= eps) continue;

        const double ratio = std::min(left_norm, right_norm) / std::max(left_norm, right_norm);
        const double diagonal_gap = (1.0 - ratio) * (1.0 + ratio);
        const double coupling = 2.0 * cross * ratio;
        if (coupling == 0.0) continue;
        const double tangent = (right_norm >= left_norm ? coupling : -coupling) /
                               (diagonal_gap + std::hypot(diagonal_gap, coupling));
        if (tangent == 0.0) continue;
        const double cosine = 1.0 / std::hypot(1.0, tangent);
        for (std::size_t row = 0; row < rows; ++row) {
          const double lv = left[row];
          const double rv = right[row];
          left[row] = cosine * std::fma(-tangent, rv, lv);
          right[row] = cosine * std::fma(tangent, lv, rv);
        }
        auto v_left = std::span<double>(out.v.data() + first * cols, cols);
        auto v_right = std::span<double>(out.v.data() + second * cols, cols);
        for (std::size_t row = 0; row < cols; ++row) {
          const double lv = v_left[row];
          const double rv = v_right[row];
          v_left[row] = cosine * std::fma(-tangent, rv, lv);
          v_right[row] = cosine * std::fma(tangent, lv, rv);
        }
        rotated = true;
      }
    }
    if (!rotated) break;
    if (sweep + 1 == max_sweeps)
      throw std::runtime_error("block GMRES Jacobi SVD did not converge");
  }

  std::vector<double> unscaled_norms(cols, 0.0);
  for (std::size_t col = 0; col < cols; ++col) {
    const auto slice = std::span<const double>(work.data() + col * rows, rows);
    unscaled_norms[col] = stable_norm(slice);
  }
  std::vector<std::size_t> order(cols);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return unscaled_norms[a] > unscaled_norms[b];
  });

  std::vector<double> sorted_v(cols * cols, 0.0);
  for (std::size_t dst = 0; dst < cols; ++dst) {
    const std::size_t src = order[dst];
    const double scaled_norm = unscaled_norms[src];
    out.singular[dst] = std::scalbn(scaled_norm, shift);
    std::copy_n(out.v.data() + src * cols, cols, sorted_v.data() + dst * cols);
    if (scaled_norm > 0.0) {
      const double* src_col = work.data() + src * rows;
      double* dst_col = out.u.data() + dst * rows;
      std::copy_n(src_col, rows, dst_col);
      normalize_vector(std::span<double>(dst_col, rows), scaled_norm);
    }
  }
  out.v.swap(sorted_v);
  return out;
}

/** Thin QR followed by small SVD on R, matching Python _block_range_factor.
 * Consumes contiguous row-major work (count x dimension) and returns
 * {new_basis (keep x dimension, row-major), keep, h_bottom (keep x count, row-major)}.
 */
struct RangeFactorResult {
  runtime::TrackedVector<double> new_basis;
  std::size_t keep{};
  std::vector<double> h_bottom;
};

inline RangeFactorResult block_range_factor(
    std::size_t dimension, const double* work, std::size_t count, double tolerance,
    std::size_t capacity, const std::shared_ptr<runtime::AllocationCounter>& counter) {
  auto alloc = runtime::TrackedAllocator<double>(counter);
  if (count == 0 || capacity == 0) return {runtime::TrackedVector<double>(alloc), 0, {}};

  const std::size_t max_qr = std::min(dimension, count);
  runtime::TrackedVector<double> qr(max_qr * dimension, 0.0, alloc);
  std::size_t r = 0;
  // Row-major R (max_qr x count); only first r rows are populated.
  std::vector<double> factor(max_qr * count, 0.0);
  std::vector<double> coeffs(max_qr, 0.0);
  std::vector<double> pass_coeffs(max_qr, 0.0);
  runtime::TrackedVector<double> vec(dimension, 0.0, alloc);

  for (std::size_t col = 0; col < count; ++col) {
    std::copy_n(work + col * dimension, dimension, vec.data());
    const double norm =
        orthogonalize_against(qr.data(), r, vec, std::span<double>(coeffs.data(), r),
                              std::span<double>(pass_coeffs.data(), r), 2, 0.0);
    for (std::size_t row = 0; row < r; ++row) factor[row * count + col] = coeffs[row];
    if (norm > 0.0 && r < dimension) {
      factor[r * count + col] = norm;
      normalize_vector(vec, norm);
      std::copy_n(vec.data(), dimension, qr.data() + r * dimension);
      ++r;
    }
  }

  if (r == 0) return {runtime::TrackedVector<double>(alloc), 0, {}};

  // Factor R^T (count x r, where count >= r) so compute_thin_svd operates on rows >= cols.
  // R^T = U_t * diag(S) * V_t^T  =>  R = V_t * diag(S) * U_t^T.
  std::vector<double> r_transposed(count * r, 0.0);
  for (std::size_t row = 0; row < r; ++row) {
    for (std::size_t col = 0; col < count; ++col) {
      r_transposed[row * count + col] = factor[row * count + col];
    }
  }
  const ThinSvd svd = compute_thin_svd(r_transposed, count, r);
  const double sigma0 = svd.singular.empty() ? 0.0 : svd.singular[0];
  const double cutoff =
      std::max(tolerance, std::numeric_limits<double>::epsilon() *
                              static_cast<double>(std::max(dimension, count)) * sigma0);
  std::size_t keep = 0;
  for (double s : svd.singular) {
    if (s > cutoff) ++keep;
  }
  keep = std::min(keep, capacity);
  if (keep == 0) return {runtime::TrackedVector<double>(alloc), 0, {}};

  // svd.v is column-major (r x r), so its first `keep` columns form a
  // row-major (keep x r) matrix V_keep^T; multiplying by row-major qr (r x dimension)
  // yields row-major new_basis (keep x dimension) via one BLAS3 GEMM.
  runtime::TrackedVector<double> new_basis(keep * dimension, 0.0, alloc);
  tensor::cpu_gemm('N', 'N', keep, dimension, r, svd.v.data(), qr.data(), new_basis.data());

  std::vector<double> h_bottom(keep * count, 0.0);
  for (std::size_t k = 0; k < keep; ++k) {
    const double s = svd.singular[k];
    const double* right_row = svd.u.data() + k * count;
    for (std::size_t col = 0; col < count; ++col) h_bottom[k * count + col] = s * right_row[col];
  }
  return {std::move(new_basis), keep, std::move(h_bottom)};
}

/** Scale-safe SVD least squares for projected (q_new x q) * x = rhs using precomputed SVD. */
inline void solve_svd_least_squares(const ThinSvd& svd, std::span<const double> rhs,
                                    std::span<double> output) {
  const std::size_t m = svd.rows;
  const std::size_t n = svd.cols;
  std::fill(output.begin(), output.end(), 0.0);
  if (m == 0 || n == 0 || svd.singular.empty() || svd.singular[0] == 0.0) return;

  double rhs_max = 0.0;
  for (double value : rhs) rhs_max = std::max(rhs_max, std::abs(value));
  if (rhs_max == 0.0) return;
  const int rhs_shift = std::ilogb(rhs_max);

  const double rcond = std::numeric_limits<double>::epsilon() *
                       static_cast<double>(std::max(m, n)) * svd.singular[0];
  for (std::size_t k = 0; k < n; ++k) {
    const double s = svd.singular[k];
    if (s <= rcond) continue;
    const double* u_col = svd.u.data() + k * m;
    double dot = 0.0;
    for (std::size_t row = 0; row < m; ++row) dot += u_col[row] * std::scalbn(rhs[row], -rhs_shift);
    const double coeff = std::scalbn(dot / s, rhs_shift);
    const double* v_col = svd.v.data() + k * n;
    for (std::size_t row = 0; row < n; ++row) output[row] += coeff * v_col[row];
  }
}

}  // namespace block_detail

inline std::size_t block_gmres_workspace_bytes(std::size_t dimension, std::size_t request_count,
                                               std::size_t max_iterations,
                                               std::size_t max_columns) {
  using detail::response_checked_add;
  using detail::response_checked_multiply;
  const auto term1 =
      response_checked_multiply(12, response_checked_multiply(dimension, max_columns));
  const auto term2 =
      response_checked_multiply(12, response_checked_multiply(max_columns, max_columns));
  const auto term3 =
      response_checked_multiply(8, response_checked_multiply(max_columns, request_count));
  const auto term4 =
      response_checked_multiply(12, response_checked_multiply(dimension, request_count));
  const auto term5 =
      response_checked_multiply(request_count, response_checked_multiply(dimension, max_columns));
  const auto term6 = response_checked_multiply(
      4, response_checked_add(response_checked_add(max_iterations, request_count), 1));
  const auto elements = response_checked_add(
      response_checked_add(response_checked_add(term1, term2), response_checked_add(term3, term4)),
      response_checked_add(term5, term6));
  return response_checked_multiply(sizeof(double), elements);
}

inline BlockGmresPlan prepare_block_gmres(std::size_t dimension, const GmresOptions& options,
                                          std::size_t request_count,
                                          std::size_t max_numeric_bytes) {
  // Reuse prepare_gmres to validate common tolerances, restart, and iteration bounds.
  (void)prepare_gmres(dimension, options);
  const auto total_columns = detail::response_checked_add(request_count, options.max_iterations);
  const auto max_columns = std::min(dimension, total_columns);
  const auto workspace =
      block_gmres_workspace_bytes(dimension, request_count, options.max_iterations, max_columns);
  return {dimension, request_count, max_columns, workspace, max_numeric_bytes, options};
}

/** Native CPU block-Arnoldi multi-RHS controller with fresh true-residual checks.
 * Preserves the exact workspace preflight, indefinite/nonsymmetric operator handling,
 * thin-QR/SVD range factorization, and no-duplicate-final-residual behavior of the
 * Python host implementation while owning all Krylov arithmetic in C++.
 */
inline BlockGmresSummary solve_block_gmres(const BlockGmresPlan& plan,
                                           const LinearResponseProblem& problem,
                                           const ResponseColumns& rhs,
                                           const BlockGmresPublisher& publish,
                                           const ResponseValidator& validate = {}) {
  const auto expected = prepare_block_gmres(problem.dimension(), plan.options, plan.request_count,
                                            plan.max_numeric_bytes);
  rhs.validate(problem.dimension());
  if (plan.dimension != expected.dimension || plan.request_count != expected.request_count ||
      plan.max_columns != expected.max_columns ||
      plan.workspace_bytes != expected.workspace_bytes || rhs.columns != plan.request_count)
    throw std::invalid_argument("block GMRES plan does not match its inputs");
  if (plan.request_count && !publish)
    throw std::invalid_argument("block GMRES requires a publication callback");

  BlockGmresSummary summary;
  const auto check = [&] {
    if (validate) validate();
  };
  if (plan.request_count == 0) {
    check();
    return summary;
  }

  check();
  const std::size_t n = plan.dimension;
  const std::size_t nrhs = plan.request_count;
  const std::size_t max_columns = plan.max_columns;
  const std::size_t available = std::min(plan.max_numeric_bytes, plan.options.max_workspace_bytes);
  summary.peak_workspace_bytes = plan.workspace_bytes;

  if (plan.workspace_bytes > available) {
    summary.workspace_limited = true;
    GmresResult refused;
    refused.status = GmresStatus::workspace_limit;
    refused.residual_norm = refused.relative_residual = std::numeric_limits<double>::infinity();
    refused.workspace_bytes = plan.workspace_bytes;
    for (std::size_t col = 0; col < nrhs; ++col) {
      check();
      publish(col, refused, {}, 0);
      ++summary.published_count;
      check();
    }
    return summary;
  }

  auto counter = std::make_shared<runtime::AllocationCounter>();
  auto alloc = runtime::TrackedAllocator<double>(counter);

  // Contiguous row-major (nrhs x n) storage for RHS vectors.
  runtime::TrackedVector<double> b(nrhs * n, 0.0, alloc);
  std::vector<double> rhs_norms(nrhs, 0.0);
  for (std::size_t col = 0; col < nrhs; ++col) {
    double* vec = b.data() + col * n;
    for (std::size_t row = 0; row < n; ++row) {
      const double value = rhs.at(row, col);
      if (!std::isfinite(value)) throw std::invalid_argument("block GMRES RHS must be finite");
      vec[row] = value;
    }
    // stable_norm throws std::overflow_error when the L2 norm overflows FP64;
    // translate overflow into GmresStatus::nonfinite_input matching native_gmres.
    double norm = 0.0;
    try {
      norm = stable_norm(std::span<const double>(vec, n));
    } catch (const std::exception&) {
      norm = std::numeric_limits<double>::infinity();
    }
    if (!std::isfinite(norm)) {
      GmresResult bad;
      bad.status = GmresStatus::nonfinite_input;
      bad.residual_norm = bad.relative_residual = std::numeric_limits<double>::infinity();
      bad.workspace_bytes = plan.workspace_bytes;
      for (std::size_t idx = 0; idx < nrhs; ++idx) {
        publish(idx, bad, {}, 0);
        ++summary.published_count;
      }
      return summary;
    }
    rhs_norms[col] = norm;
  }

  // Contiguous row-major (max_columns x n) storage for orthonormal Krylov basis.
  // Because each basis vector occupies one contiguous n-element row, the first
  // `basis_count` rows are simultaneously a column-major (n x basis_count) panel.
  runtime::TrackedVector<double> basis(max_columns * n, 0.0, alloc);
  std::size_t basis_count = 0;
  double ortho_seconds = 0.0;
  {
    const auto ortho_started = std::chrono::steady_clock::now();
    std::vector<double> scratch_coeffs(max_columns, 0.0);
    std::vector<double> pass_coeffs(max_columns, 0.0);
    runtime::TrackedVector<double> work(n, 0.0, alloc);
    for (std::size_t col = 0; col < nrhs; ++col) {
      std::copy_n(b.data() + col * n, n, work.data());
      const double norm = block_detail::orthogonalize_against(
          basis.data(), basis_count, work, std::span<double>(scratch_coeffs.data(), basis_count),
          std::span<double>(pass_coeffs.data(), basis_count), 2, plan.options.breakdown_tolerance);
      if (norm > plan.options.breakdown_tolerance && basis_count < n) {
        block_detail::normalize_vector(work, norm);
        std::copy_n(work.data(), n, basis.data() + basis_count * n);
        ++basis_count;
      }
    }
    if (plan.options.collect_timing)
      ortho_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ortho_started).count();
  }

  const std::size_t rank = basis_count;
  summary.rhs_rank = rank;
  summary.rank_deficient_rhs = rank < nrhs;

  if (rank == 0) {
    for (std::size_t col = 0; col < nrhs; ++col) {
      const double norm = rhs_norms[col];
      const double target =
          std::max(plan.options.absolute_tolerance, plan.options.relative_tolerance * norm);
      const bool converged = norm <= target;
      GmresResult item;
      item.solution.assign(n, 0.0);
      item.status = converged ? GmresStatus::zero_rhs : GmresStatus::rank_deficient_rhs;
      item.residual_norm = norm;
      item.relative_residual = block_detail::relative_residual(norm, norm);
      item.iterations = 0;
      item.operator_actions = 0;
      item.workspace_bytes = plan.workspace_bytes;
      item.measured_workspace_peak_bytes = counter->snapshot().peak_bytes;
      item.workspace_allocation_count = counter->snapshot().allocation_count;
      item.orthogonalization_seconds = ortho_seconds;
      item.operator_seconds = 0.0;
      if (plan.options.collect_history) item.history.assign(1, norm);
      summary.converged_count += converged;
      publish(col, item, {}, 0);
      ++summary.published_count;
    }
    check();
    return summary;
  }

  const std::size_t q_initial = rank;
  // Row-major (q_initial x nrhs): V_0^T * B via one BLAS3 GEMM.
  std::vector<double> initial_coefficients(q_initial * nrhs, 0.0);
  {
    const auto ortho_started = std::chrono::steady_clock::now();
    tensor::cpu_gemm('N', 'T', q_initial, nrhs, n, basis.data(), b.data(),
                     initial_coefficients.data());
    if (plan.options.collect_timing)
      ortho_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ortho_started).count();
  }

  // Row-major (max_columns x max_columns).
  std::vector<double> hbar(max_columns * max_columns, 0.0);
  // Verified solutions and candidate staging buffer (both row-major nrhs x n)
  // so an operator failure on column k never leaves solutions[0..nrhs-1] out
  // of sync with verified residual norms.
  runtime::TrackedVector<double> solutions(nrhs * n, 0.0, alloc);
  runtime::TrackedVector<double> candidate_solutions(nrhs * n, 0.0, alloc);

  double action_seconds = 0.0;
  std::size_t actions = 0;
  std::size_t iterations = 0;
  std::vector<std::vector<double>> history(nrhs);
  if (plan.options.collect_history) {
    for (std::size_t col = 0; col < nrhs; ++col) history[col].push_back(rhs_norms[col]);
  }
  std::vector<double> norms(rhs_norms.begin(), rhs_norms.end());
  std::vector<double> candidate_norms(nrhs, 0.0);
  std::size_t last_start = 0;
  bool breakdown = false;
  bool nonfinite_operator = false;

  runtime::TrackedVector<double> scratch_apply(n, 0.0, alloc);
  std::vector<double> projected_rhs(max_columns, 0.0);
  std::vector<double> ls_coeffs(nrhs * max_columns, 0.0);

  auto apply_operator = [&](std::span<const double> input, std::span<double> output) -> bool {
    const auto begin = std::chrono::steady_clock::now();
    problem.apply()(input, output);
    if (plan.options.collect_timing)
      action_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    ++actions;
    return std::all_of(output.begin(), output.end(), [](double v) { return std::isfinite(v); });
  };

  while (iterations < plan.options.max_iterations) {
    const std::size_t q = basis_count;
    const std::size_t pending = q - last_start;
    if (pending == 0) break;
    const std::size_t capacity = max_columns - q;
    // Contiguous row-major (pending x n) operator image panel.
    runtime::TrackedVector<double> work(pending * n, 0.0, alloc);
    for (std::size_t col = 0; col < pending; ++col) {
      const std::size_t idx = last_start + col;
      if (!apply_operator(std::span<const double>(basis.data() + idx * n, n),
                          std::span<double>(work.data() + col * n, n))) {
        nonfinite_operator = true;
        break;
      }
    }
    if (nonfinite_operator) break;

    // Row-major (q x pending).
    std::vector<double> h_top(q * pending, 0.0);
    const auto ortho_started = std::chrono::steady_clock::now();
    std::size_t block_size = pending;
    block_detail::RangeFactorResult factored{runtime::TrackedVector<double>(alloc), 0, {}};
    try {
      if (plan.options.reorthogonalize >= 2 && pending > 1) {
        // Block CGS2 via BLAS3 GEMM: H_pass = V^T W, W -= V H_pass.
        std::vector<double> h_pass(q * pending, 0.0);
        for (unsigned pass = 0; pass < plan.options.reorthogonalize; ++pass) {
          tensor::cpu_gemm('N', 'T', q, pending, n, basis.data(), work.data(), h_pass.data());
          for (std::size_t i = 0; i < h_top.size(); ++i) h_top[i] += h_pass[i];
          tensor::cpu_gemm('T', 'N', pending, n, q, h_pass.data(), basis.data(), work.data(), -1.0,
                           1.0);
        }
      } else {
        std::vector<double> coeffs(q, 0.0);
        std::vector<double> pass_coeffs(q, 0.0);
        for (std::size_t col = 0; col < pending; ++col) {
          (void)block_detail::orthogonalize_against(
              basis.data(), q, std::span<double>(work.data() + col * n, n), coeffs, pass_coeffs,
              plan.options.reorthogonalize, plan.options.breakdown_tolerance);
          for (std::size_t row = 0; row < q; ++row) h_top[row * pending + col] = coeffs[row];
        }
      }

      // Factor all pending residuals without truncating orthogonal directions.
      // Only when the untruncated factor exceeds remaining basis capacity do we
      // restrict the active block to the first `capacity` pending directions so
      // exact-in-span blocks (e.g. A = I with max_iterations = 1) still converge
      // in full while partial-capacity steps preserve exact A V_{:q_active} = V_{:q_new} H.
      factored = block_detail::block_range_factor(
          n, work.data(), pending, plan.options.breakdown_tolerance, pending, counter);
      if (factored.keep > capacity) {
        if (capacity == 0) {
          if (plan.options.collect_timing)
            ortho_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - ortho_started)
                    .count();
          break;
        }
        block_size = capacity;
        factored = block_detail::block_range_factor(
            n, work.data(), block_size, plan.options.breakdown_tolerance, capacity, counter);
      }
    } catch (const std::exception&) {
      nonfinite_operator = true;
      break;
    }
    if (plan.options.collect_timing)
      ortho_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ortho_started).count();

    const std::size_t q_active = last_start + block_size;
    const std::size_t keep = factored.keep;
    for (std::size_t row = 0; row < q; ++row) {
      for (std::size_t col = 0; col < block_size; ++col) {
        hbar[row * max_columns + (last_start + col)] = h_top[row * pending + col];
      }
    }
    if (keep > 0) {
      for (std::size_t row = 0; row < keep; ++row) {
        for (std::size_t col = 0; col < block_size; ++col) {
          hbar[(q + row) * max_columns + (last_start + col)] =
              factored.h_bottom[row * block_size + col];
        }
      }
      std::copy_n(factored.new_basis.data(), keep * n, basis.data() + basis_count * n);
      basis_count += keep;
    }

    const std::size_t q_new = basis_count;
    // Column-major (q_new x q_active) slice of hbar; q_new >= q >= q_active always holds.
    std::vector<double> projected_cm(q_new * q_active, 0.0);
    for (std::size_t col = 0; col < q_active; ++col) {
      for (std::size_t row = 0; row < q_new; ++row) {
        projected_cm[col * q_new + row] = hbar[row * max_columns + col];
      }
    }
    block_detail::ThinSvd svd;
    try {
      svd = block_detail::compute_thin_svd(projected_cm, q_new, q_active);
    } catch (const std::exception&) {
      nonfinite_operator = true;
      break;
    }

    // Solve projected least squares for every RHS and assemble all candidate
    // solutions via one BLAS3 GEMM: X_cand = Y * V_{:q_active}.
    for (std::size_t col = 0; col < nrhs; ++col) {
      std::fill(projected_rhs.begin(), projected_rhs.begin() + q_new, 0.0);
      for (std::size_t row = 0; row < q_initial; ++row)
        projected_rhs[row] = initial_coefficients[row * nrhs + col];
      block_detail::solve_svd_least_squares(
          svd, std::span<const double>(projected_rhs.data(), q_new),
          std::span<double>(ls_coeffs.data() + col * q_active, q_active));
    }
    tensor::cpu_gemm('N', 'N', nrhs, n, q_active, ls_coeffs.data(), basis.data(),
                     candidate_solutions.data());
    if (!std::all_of(candidate_solutions.begin(), candidate_solutions.end(),
                     [](double v) { return std::isfinite(v); })) {
      breakdown = true;
      break;
    }

    bool all_converged = true;
    for (std::size_t col = 0; col < nrhs; ++col) {
      const double* cand_ptr = candidate_solutions.data() + col * n;
      if (!apply_operator(std::span<const double>(cand_ptr, n), scratch_apply)) {
        nonfinite_operator = true;
        break;
      }
      const double* b_ptr = b.data() + col * n;
      for (std::size_t row = 0; row < n; ++row)
        scratch_apply[row] = b_ptr[row] - scratch_apply[row];
      double cand_norm = 0.0;
      try {
        cand_norm = stable_norm(scratch_apply);
      } catch (const std::exception&) {
        nonfinite_operator = true;
        break;
      }
      candidate_norms[col] = cand_norm;
      const double target = std::max(plan.options.absolute_tolerance,
                                     plan.options.relative_tolerance * rhs_norms[col]);
      if (!(cand_norm <= target)) all_converged = false;
    }
    if (nonfinite_operator) break;
    solutions.swap(candidate_solutions);
    norms.swap(candidate_norms);
    if (plan.options.collect_history) {
      for (std::size_t col = 0; col < nrhs; ++col) history[col].push_back(norms[col]);
    }
    iterations += (keep > 0 ? keep : block_size);
    if (all_converged) break;
    if (keep == 0 && q_active == q) {
      breakdown = true;
      break;
    }
    last_start = q_active;
  }

  summary.operator_actions = actions;

  // Row-major (basis_cols x n) storage is already column-major (n x basis_cols),
  // so publication borrows `basis` directly without copying or allocating.
  const std::size_t basis_cols = plan.options.collect_basis ? basis_count : 0;
  const std::span<const double> published_basis(basis.data(), basis_cols * n);
  const auto snapshot = counter->snapshot();

  for (std::size_t col = 0; col < nrhs; ++col) {
    const double norm = norms[col];
    const double target =
        std::max(plan.options.absolute_tolerance, plan.options.relative_tolerance * rhs_norms[col]);
    const bool converged = !nonfinite_operator && norm <= target;
    GmresStatus status = GmresStatus::max_iterations;
    if (nonfinite_operator) {
      status = GmresStatus::nonfinite_operator;
    } else if (converged) {
      status = GmresStatus::converged;
    } else if (breakdown) {
      status = GmresStatus::breakdown;
    }
    GmresResult item;
    item.solution.assign(solutions.data() + col * n, solutions.data() + (col + 1) * n);
    item.status = status;
    item.residual_norm = norm;
    item.relative_residual = block_detail::relative_residual(norm, rhs_norms[col]);
    item.iterations = iterations;
    item.operator_actions = actions;
    item.workspace_bytes = plan.workspace_bytes;
    item.measured_workspace_peak_bytes = snapshot.peak_bytes;
    item.workspace_allocation_count = snapshot.allocation_count;
    item.orthogonalization_seconds = ortho_seconds;
    item.operator_seconds = action_seconds;
    if (plan.options.collect_history) item.history.assign(history[col].begin(), history[col].end());
    summary.converged_count += converged;
    publish(col, item, published_basis, basis_cols);
    ++summary.published_count;
  }
  check();
  return summary;
}

}  // namespace generativeqc::response
