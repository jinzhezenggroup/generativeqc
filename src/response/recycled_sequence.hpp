#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "response/recycle.hpp"
#include "response/sequence.hpp"

namespace generativeqc::response {

struct RecycledResponseSequencePlan {
  GmresPlan solve_plan;
  ResponseRecycleCapacity recycle_capacity;
  std::size_t request_count{}, rank_workspace_bytes{}, staging_bytes{};
  std::size_t max_numeric_bytes{};
  std::size_t max_vectors{8}, max_retained_bytes{8U << 20};
};

struct RecycledResponseSequenceResult {
  std::size_t published_count{}, converged_count{}, operator_actions{};
  std::size_t preconditioner_actions{}, rhs_rank{}, peak_workspace_bytes{};
  std::size_t retained_solution_basis_bytes{}, rank_workspace_bytes{}, staging_peak_bytes{};
  std::uint64_t final_recycle_generation{};
  bool workspace_limited{}, rank_deficient_rhs{};
};

using RecycledResponsePublisher =
    std::function<void(std::size_t, const GmresResult&, std::size_t, std::size_t, double)>;

inline std::size_t response_rhs_rank_workspace_bytes(std::size_t dimension,
                                                     std::size_t request_count) {
  using detail::response_checked_add;
  using detail::response_checked_multiply;
  const auto rank = std::min(dimension, request_count);
  const auto panel =
      response_checked_multiply(4, response_checked_multiply(dimension, request_count));
  const auto projected = response_checked_multiply(8, response_checked_multiply(rank, rank));
  return response_checked_multiply(response_checked_add(panel, projected), sizeof(double));
}

inline RecycledResponseSequencePlan prepare_recycled_response_sequence(
    std::size_t dimension, const GmresOptions& options, std::size_t request_count,
    std::size_t max_numeric_bytes, std::size_t max_vectors = 8,
    std::size_t max_retained_bytes = 8U << 20, std::size_t existing_recycle_bytes = 0) {
  auto solve_options = options;
  solve_options.collect_basis = true;
  const auto solve_plan = prepare_gmres(dimension, solve_options);
  const auto recycle_capacity =
      response_recycle_capacity(dimension, max_vectors, max_retained_bytes);
  const auto rank_workspace =
      request_count
          ? detail::response_checked_add(
                response_rhs_rank_workspace_bytes(dimension, request_count), existing_recycle_bytes)
          : 0;
  const auto staging =
      request_count ? detail::response_checked_multiply(dimension, sizeof(double)) : 0;
  return {solve_plan, recycle_capacity,  request_count, rank_workspace,
          staging,    max_numeric_bytes, max_vectors,   max_retained_bytes};
}

inline std::size_t response_rhs_rank(const ResponseColumns& rhs) {
  using detail::response_checked_multiply;
  rhs.validate(rhs.rows);
  if (!rhs.columns) return 0;
  const bool transpose = rhs.rows < rhs.columns;
  const auto vectors = std::min(rhs.rows, rhs.columns);
  const auto length = std::max(rhs.rows, rhs.columns);
  const auto element_count = response_checked_multiply(rhs.rows, rhs.columns);
  auto counter = std::make_shared<runtime::AllocationCounter>();
  runtime::TrackedVector<double> work(element_count, 0.0,
                                      runtime::TrackedAllocator<double>(counter));
  double scale = 0.0;
  for (std::size_t vector = 0; vector < vectors; ++vector) {
    for (std::size_t index = 0; index < length; ++index) {
      const auto value = transpose ? rhs.at(vector, index) : rhs.at(index, vector);
      if (!std::isfinite(value)) throw std::invalid_argument("response RHS must be finite");
      scale = std::max(scale, std::abs(value));
      work[vector * length + index] = value;
    }
  }
  if (scale == 0.0) return 0;
  // Leave norm headroom without unnecessarily scaling near-threshold values
  // toward the subnormal range. The same power of two scales the tolerance.
  constexpr auto safe_exponent = std::numeric_limits<double>::max_exponent / 2;
  const auto shift = std::max(0, std::ilogb(scale) - safe_exponent);
  if (shift)
    for (auto& value : work) value = std::scalbn(value, -shift);

  // When the panel is tall (length > vectors), reduce it via column-scaled,
  // norm-ordered thin QR (A = Q * R) first so Jacobi SVD operates on the tiny
  // r x vectors triangular factor R instead of full length-dimension vectors.
  // Scaling each column by its own power of two before orthogonalizing against
  // unit-norm Q prevents overflow/underflow even across >300 orders of magnitude.
  runtime::TrackedVector<double> svd_storage{runtime::TrackedAllocator<double>(counter)};
  double* svd_data = work.data();
  std::size_t svd_len = length;
  if (length > vectors && vectors > 1) {
    std::vector<double> col_max(vectors, 0.0);
    for (std::size_t col = 0; col < vectors; ++col) {
      const double* src = work.data() + col * length;
      double m = 0.0;
      for (std::size_t i = 0; i < length; ++i) m = std::max(m, std::abs(src[i]));
      col_max[col] = m;
    }
    std::vector<std::size_t> order(vectors);
    for (std::size_t i = 0; i < vectors; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return col_max[a] > col_max[b]; });

    runtime::TrackedVector<double> q_basis(vectors * length, 0.0,
                                           runtime::TrackedAllocator<double>(counter));
    svd_storage.assign(vectors * vectors, 0.0);
    runtime::TrackedVector<double> scaled_col(length, 0.0,
                                              runtime::TrackedAllocator<double>(counter));
    std::vector<double> total_proj(vectors, 0.0);
    std::size_t q_rank = 0;
    for (std::size_t pos = 0; pos < vectors; ++pos) {
      const std::size_t col = order[pos];
      const double m = col_max[col];
      if (m == 0.0) continue;
      const int col_shift = std::ilogb(m);
      const double* src = work.data() + col * length;
      for (std::size_t i = 0; i < length; ++i) scaled_col[i] = std::scalbn(src[i], -col_shift);

      std::fill_n(total_proj.data(), q_rank, 0.0);
      for (unsigned pass = 0; pass < 2; ++pass) {
        for (std::size_t row = 0; row < q_rank; ++row) {
          const double* q_row = q_basis.data() + row * length;
          double dot = 0.0;
          for (std::size_t i = 0; i < length; ++i) dot += q_row[i] * scaled_col[i];
          total_proj[row] += dot;
          for (std::size_t i = 0; i < length; ++i) scaled_col[i] -= dot * q_row[i];
        }
      }
      double* r_col = svd_storage.data() + pos * vectors;
      for (std::size_t row = 0; row < q_rank; ++row)
        r_col[row] = std::scalbn(total_proj[row], col_shift);
      const double rem_norm = stable_norm(scaled_col);
      if (rem_norm > 0.0 && q_rank < vectors) {
        r_col[q_rank] = std::scalbn(rem_norm, col_shift);
        double* q_dst = q_basis.data() + q_rank * length;
        if (rem_norm < 1e-200) {
          const double scaled_inv = 1.0 / (rem_norm * 1e150);
          for (std::size_t i = 0; i < length; ++i) q_dst[i] = (scaled_col[i] * 1e150) * scaled_inv;
        } else {
          const double inv = 1.0 / rem_norm;
          for (std::size_t i = 0; i < length; ++i) q_dst[i] = scaled_col[i] * inv;
        }
        ++q_rank;
      }
    }
    if (q_rank == 0) return 0;
    svd_data = svd_storage.data();
    svd_len = vectors;
  }

  constexpr double tolerance = 1e-12;
  const auto maximum_sweeps =
      vectors > 32 ? std::size_t{256} : std::max<std::size_t>(32, 8 * vectors);
  for (std::size_t sweep = 0; sweep < maximum_sweeps; ++sweep) {
    bool rotated = false;
    for (std::size_t first = 0; first < vectors; ++first) {
      for (std::size_t second = first + 1; second < vectors; ++second) {
        const auto left = std::span<double>(svd_data + first * svd_len, svd_len);
        const auto right = std::span<double>(svd_data + second * svd_len, svd_len);
        const auto left_norm = stable_norm(left);
        const auto right_norm = stable_norm(right);
        if (left_norm == 0.0 || right_norm == 0.0) continue;
        double cross = 0.0;
        for (std::size_t index = 0; index < svd_len; ++index)
          cross = std::fma(left[index] / left_norm, right[index] / right_norm, cross);
        if (std::abs(cross) <= std::numeric_limits<double>::epsilon()) continue;

        // Form the Jacobi rotation in units of the larger norm squared,
        // without forming either squared norm or an unbounded zeta ratio.
        const auto ratio = std::min(left_norm, right_norm) / std::max(left_norm, right_norm);
        const auto diagonal_gap = (1.0 - ratio) * (1.0 + ratio);
        const auto coupling = 2.0 * cross * ratio;
        if (coupling == 0.0) continue;
        const auto tangent = (right_norm >= left_norm ? coupling : -coupling) /
                             (diagonal_gap + std::hypot(diagonal_gap, coupling));
        // A subnormal coupling can survive above but round to a zero angle
        // here. The identity rotation cannot make this sweep progress.
        if (tangent == 0.0) continue;
        const auto cosine = 1.0 / std::hypot(1.0, tangent);
        for (std::size_t index = 0; index < svd_len; ++index) {
          const auto left_value = left[index];
          const auto right_value = right[index];
          left[index] = cosine * std::fma(-tangent, right_value, left_value);
          right[index] = cosine * std::fma(tangent, left_value, right_value);
        }
        rotated = true;
      }
    }
    if (!rotated) break;
    if (sweep + 1 == maximum_sweeps)
      throw std::runtime_error("native response RHS rank did not converge");
  }
  const auto scaled_tolerance = std::scalbn(tolerance, -shift);
  std::size_t rank = 0;
  for (std::size_t vector = 0; vector < vectors; ++vector) {
    const auto values = std::span<const double>(svd_data + vector * svd_len, svd_len);
    if (stable_norm(values) > scaled_tolerance) ++rank;
  }
  return rank;
}

inline RecycledResponseSequenceResult solve_recycled_response_sequence(
    const RecycledResponseSequencePlan& plan, const LinearResponseProblem& problem,
    const ResponseColumns& rhs, const RecycledResponsePublisher& publish,
    const LinearOperator& precondition = {}, const ResponseValidator& validate = {},
    std::span<std::uint64_t> recycled_vector_counts = {},
    std::span<std::uint64_t> workspace_bytes = {}, std::span<double> recycling_seconds = {},
    bool publish_basis = false, ResponseRecycleSpace* external_recycle = nullptr,
    std::uint64_t expected_generation = 0) {
  if (external_recycle) {
    if (external_recycle->capacity().dimension != problem.dimension())
      throw std::invalid_argument("external recycle space dimension mismatch");
    external_recycle->check_generation(expected_generation);
  }
  const auto existing_bytes = external_recycle ? external_recycle->storage_bytes() : 0;
  const auto expected = prepare_recycled_response_sequence(
      problem.dimension(), plan.solve_plan.options, plan.request_count, plan.max_numeric_bytes,
      plan.max_vectors, plan.max_retained_bytes, existing_bytes);
  rhs.validate(problem.dimension());
  if (plan.solve_plan.dimension != expected.solve_plan.dimension ||
      plan.solve_plan.restart != expected.solve_plan.restart ||
      plan.solve_plan.workspace_bytes != expected.solve_plan.workspace_bytes ||
      plan.rank_workspace_bytes != expected.rank_workspace_bytes ||
      plan.staging_bytes != expected.staging_bytes || rhs.columns != plan.request_count)
    throw std::invalid_argument("recycled response sequence plan does not match its inputs");
  if (plan.request_count && (!publish || recycled_vector_counts.size() != plan.request_count ||
                             workspace_bytes.size() != plan.request_count ||
                             recycling_seconds.size() != plan.request_count))
    throw std::invalid_argument("recycled response publication metadata has the wrong size");

  RecycledResponseSequenceResult result;
  result.final_recycle_generation = external_recycle ? external_recycle->generation() : 0;
  const auto check = [&] {
    if (validate) validate();
  };
  if (!plan.request_count) {
    check();
    return result;
  }
  check();
  result.rank_workspace_bytes = plan.rank_workspace_bytes;
  result.peak_workspace_bytes = plan.rank_workspace_bytes;
  if (plan.rank_workspace_bytes > plan.max_numeric_bytes) {
    result.workspace_limited = true;
    GmresResult refused;
    refused.status = GmresStatus::workspace_limit;
    refused.residual_norm = refused.relative_residual = std::numeric_limits<double>::infinity();
    refused.workspace_bytes = plan.rank_workspace_bytes;
    for (std::size_t index = 0; index < plan.request_count; ++index) {
      check();
      recycled_vector_counts[index] = 0;
      workspace_bytes[index] = plan.rank_workspace_bytes;
      recycling_seconds[index] = 0.0;
      publish(index, refused, 0, plan.rank_workspace_bytes, 0.0);
      ++result.published_count;
      check();
    }
    return result;
  }
  result.rhs_rank = response_rhs_rank(rhs);
  result.rank_deficient_rhs = result.rhs_rank < plan.request_count;

  std::optional<ResponseRecycleSpace> owned_recycle;
  if (!external_recycle)
    owned_recycle.emplace(problem.dimension(), plan.max_vectors, plan.max_retained_bytes);
  ResponseRecycleSpace& recycle = external_recycle ? *external_recycle : *owned_recycle;
  auto staging_counter = std::make_shared<runtime::AllocationCounter>();
  runtime::TrackedVector<double> staging(runtime::TrackedAllocator<double>{staging_counter});
  result.staging_peak_bytes = plan.staging_bytes;
  for (std::size_t column = 0; column < plan.request_count; ++column) {
    check();
    const auto recycled_count = recycle.vector_count();
    const auto reservation = detail::response_checked_add(
        recycle.storage_bytes(),
        detail::response_checked_add(plan.recycle_capacity.projection_workspace_bytes,
                                     plan.recycle_capacity.update_workspace_bytes));
    const auto retained = result.retained_solution_basis_bytes;
    const auto required = detail::response_checked_add(
        detail::response_checked_add(retained, plan.staging_bytes),
        detail::response_checked_add(reservation, plan.solve_plan.workspace_bytes));
    result.peak_workspace_bytes = std::max(result.peak_workspace_bytes, required);
    const auto available =
        std::min(plan.max_numeric_bytes, plan.solve_plan.options.max_workspace_bytes);
    if (required > available) {
      result.workspace_limited = true;
      GmresResult refused;
      refused.status = GmresStatus::workspace_limit;
      refused.residual_norm = refused.relative_residual = std::numeric_limits<double>::infinity();
      refused.workspace_bytes = detail::response_checked_add(
          plan.staging_bytes,
          detail::response_checked_add(reservation, plan.solve_plan.workspace_bytes));
      for (; column < plan.request_count; ++column) {
        check();
        recycled_vector_counts[column] = recycled_count;
        workspace_bytes[column] = refused.workspace_bytes;
        recycling_seconds[column] = 0.0;
        publish(column, refused, recycled_count, refused.workspace_bytes, 0.0);
        ++result.published_count;
        check();
      }
      break;
    }

    if (staging.empty()) staging.assign(problem.dimension(), 0.0);
    for (std::size_t row = 0; row < problem.dimension(); ++row) staging[row] = rhs.at(row, column);
    const auto recycle_started = std::chrono::steady_clock::now();
    auto guess = recycle.project(recycle.generation(), {staging, problem.dimension(), 1, 0, 1, 0},
                                 plan.recycle_capacity.projection_workspace_bytes);
    double recycling_time =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - recycle_started).count();
    check();

    auto solve_options = plan.solve_plan.options;
    solve_options.max_workspace_bytes = available - retained - plan.staging_bytes - reservation;
    const auto solve_plan = prepare_response(problem, solve_options);
    const ResponseSolveRequest request{staging, guess, {}, precondition};
    auto solved = solve_response(solve_plan, problem, request);
    result.operator_actions += solved.operator_actions;
    result.preconditioner_actions += solved.preconditioner_actions;
    result.converged_count += solved.converged();
    check();
    if (solved.converged()) {
      const auto update_started = std::chrono::steady_clock::now();
      recycle.update(recycle.generation(), {solved.solution, problem.dimension(), 1, 0, 1, 0},
                     {solved.basis, problem.dimension(), solved.basis_columns, 0, 1,
                      static_cast<std::int64_t>(problem.dimension())},
                     plan.max_vectors, plan.max_retained_bytes,
                     plan.recycle_capacity.update_workspace_bytes);
      recycling_time +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - update_started).count();
    }
    if (!publish_basis) {
      runtime::TrackedVector<double>{}.swap(solved.basis);
      solved.basis_columns = 0;
    }
    const auto published_bytes = detail::response_checked_multiply(
        detail::response_checked_add(solved.solution.size(), solved.basis.size()), sizeof(double));
    result.retained_solution_basis_bytes =
        detail::response_checked_add(result.retained_solution_basis_bytes, published_bytes);
    const auto per_request_workspace = detail::response_checked_add(
        plan.staging_bytes, detail::response_checked_add(reservation, solve_plan.workspace_bytes));
    recycled_vector_counts[column] = recycled_count;
    workspace_bytes[column] = per_request_workspace;
    recycling_seconds[column] = recycling_time;
    publish(column, solved, recycled_count, per_request_workspace, recycling_time);
    ++result.published_count;
    check();
  }
  result.final_recycle_generation = recycle.generation();
  return result;
}

}  // namespace generativeqc::response
