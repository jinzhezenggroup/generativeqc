#include <algorithm>
#include <limits>
#include <new>

#include "runtime/cuda_component_trace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "scf/cuda/df_generated_tiles.hpp"
#include "scf/cuda/df_jk_internal.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/df_packed_values.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "scf/df_exchange_policy.hpp"
#include "scf/df_projected_exchange_schedule.hpp"

namespace generativeqc::scf::cuda_df {
namespace {

/** Project raw source slices before whitening when all auxiliary directions of
 * a bounded AO-row block fit. The four existing, disjoint plan buffers hold
 * left/right occupied projections, raw AO input and one eigenprojection.
 * This changes source work from auxiliary-output-panel regeneration to AO-row
 * regeneration; it allocates nothing and remains safe inside SCF capture.
 */
generativeqc_status build_streamed_projected_exchange(
    CudaDensityFittingJkPlan& plan, std::size_t system, const double* coefficients,
    std::size_t rank, bool column_major, double weight, std::size_t rows, double* exchange,
    std::string& detail, const double* charge_density = nullptr) {
  using namespace runtime::cuda_trace;
  const auto n = plan.nbf, a = plan.naux, capacity = plan.panel_capacity;
  // For rank-deficient metrics (e.g. long-range erf(omega*r)/r), project only
  // onto the exact retained tail eigenmodes [a - a_eff, a) where every
  // eigenvalue strictly exceeds the metric cutoff. This preserves A^T M^+ A
  // identically while avoiding division by zero and halving projection/Gram FLOPs.
  const auto a_eff =
      (!plan.metric_full_rank[system] && system < plan.metric_effective_rank.size() &&
       plan.metric_effective_rank[system] > 0 && plan.metric_effective_rank[system] < a)
          ? plan.metric_effective_rank[system]
          : a;
  const auto a_drop = a - a_eff;
  const auto ar = a * rank;
  const auto ar_eff = a_eff * rank;
  const double one = 1, zero = 0;
  double* projections[] = {plan.auxiliary_tile_values, plan.exchange_contributions};
  auto* raw = plan.exchange_intermediate;
  auto* transformed = plan.exchange_tile_output;
  auto* output = exchange + system * plan.matrix_elements;
  const auto project = [&](std::size_t begin, std::size_t count, double* target,
                           bool charge) -> generativeqc_status {
    const auto raw_tile = std::min(a, capacity / (count * n));
    if (plan.host_raw_three_center.empty())
      trace_counter("streamed_occupied_raw_generation_rows", count);
    for (std::size_t p = 0; p < a; p += raw_tile) {
      const auto q = std::min(raw_tile, a - p);
      const auto status = raw_panel(plan, system, begin * n, count * n, p, q, raw, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      if (charge) {
        launch_accumulate_streamed_auxiliary_density_kernel(
            blocks_for(q), kThreads, 0, plan.stream, count * n, q, raw, charge_density + begin * n,
            plan.auxiliary_density + p);
        const auto error = cudaPeekAtLastError();
        if (error != cudaSuccess)
          return cuda_failure(error, "shared raw DF charge contraction", detail);
      }
      // Raw [mu,nu,P] has contiguous P. Each mu projects its contracted nu
      // directly into U[mu,i,P]; lda=a preserves prior raw-auxiliary blocks.
      const auto blas = trace_call("streamed_occupied_raw_projection", plan.stream, [&] {
        return scf_matrix_product_batched_view(plan,
                                               {{raw, q, q * n},
                                                {coefficients, column_major ? n : rank, 0},
                                                {target + p, a, ar},
                                                q,
                                                rank,
                                                n,
                                                count,
                                                false,
                                                !column_major,
                                                one,
                                                zero},
                                               "project streamed raw DF factors", detail);
      });
      if (blas != GENERATIVEQC_STATUS_SUCCESS) return blas;
      trace_counter("occupied_projection_products", count);
      trace_counter("occupied_projection_flops", 2 * q * count * n * rank);
    }
    if (charge) trace_counter("shared_coulomb_charge_rows", count);
    // Keep eigendirections separate until after division. Orthogonal rotation
    // back to symmetric whitening cancels in the complete K Gram. These
    // private factors are never published as a final symmetric-C projection.
    const auto blas = trace_call("streamed_occupied_metric_projection", plan.stream, [&] {
      return scf_matrix_product_view(plan, true, false, a_eff, count * rank, a,
                                     plan.metric_eigenvectors + system * a * a + a_drop * a, a,
                                     target, a, transformed, a_eff, one, zero,
                                     "whiten streamed occupied DF factors", detail);
    });
    if (blas != GENERATIVEQC_STATUS_SUCCESS) return blas;
    // The scale pass already touches every transformed element once. Store the
    // divided value straight into the retained slot instead of launching a
    // second device-to-device copy over the same projection payload.
    launch_scale_metric_projection_to(plan.stream, a_eff, count * rank,
                                      plan.metric_eigenvalues + system * a + a_drop, true,
                                      transformed, target);
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess)
      return cuda_failure(error, "scale and retain streamed occupied DF factors", detail);
    trace_counter("streamed_whitening_factor_gemms", 1);
    trace_counter("streamed_whitening_factor_flops", 2 * a * a_eff * count * rank);
    trace_counter("streamed_occupied_projection_copy_bytes_avoided",
                  count * ar_eff * sizeof(double));
    return GENERATIVEQC_STATUS_SUCCESS;
  };
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  // The compiler owns visit order and the two-slot lifetime. Raw input and
  // metric scratch remain disjoint from both retained projections; native
  // callbacks bind the existing buffers and enqueue all work on plan.stream.
  const auto project_visit = [&](std::size_t begin, std::size_t count, std::size_t slot,
                                 bool charge) {
    status = project(begin, count, projections[slot], charge);
    return status == GENERATIVEQC_STATUS_SUCCESS;
  };
  const auto contract_visit = [&](std::size_t r, std::size_t nr, std::size_t c, std::size_t nc,
                                  std::size_t left, std::size_t right, bool retained) {
    if (retained) trace_counter("occupied_panel_cache_hits", 1);
    // Columns of each (a_eff*rank,rows) panel are output AO rows. Every matrix
    // block is produced exactly once, including partial row/column tails.
    const auto blas = trace_call("streamed_occupied_exchange_gemm", plan.stream, [&] {
      return scf_matrix_product_view(plan, true, false, nr, nc, ar_eff, projections[left], ar_eff,
                                     projections[right], ar_eff, output + r + c * n, n, weight,
                                     zero, "contract streamed occupied DF factors", detail);
    });
    if (blas != GENERATIVEQC_STATUS_SUCCESS) {
      status = blas;
      return false;
    }
    trace_counter("occupied_exchange_products", 1);
    trace_counter("occupied_exchange_flops", 2 * nr * nc * ar_eff);
    return true;
  };
  const auto completed = charge_density
                             ? generated::visit_shared_projected_exchange(
                                   n, rows, plan.triangular_exchange, project_visit, contract_visit)
                             : generated::visit_projected_exchange(
                                   n, rows, plan.triangular_exchange,
                                   [&](std::size_t begin, std::size_t count, std::size_t slot) {
                                     return project_visit(begin, count, slot, false);
                                   },
                                   contract_visit);
  if (!completed) {
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    detail = "invalid compiler projected exchange traversal";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (plan.triangular_exchange) {
    launch_mirror_exchange_triangle(blocks_for(plan.matrix_elements), kThreads, plan.stream, n,
                                    output);
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return cuda_failure(error, "mirror streamed occupied DF K", detail);
  }
  trace_counter("streamed_occupied_source_first", 1);
  trace_counter("streamed_occupied_row_blocks", (n + rows - 1) / rows);
  trace_counter("streamed_occupied_retained_projection_capacity_bytes",
                2 * rows * ar * sizeof(double));
  trace_counter("streamed_occupied_metric_projection_capacity_bytes", rows * ar * sizeof(double));
  trace_counter("streamed_occupied_scratch_capacity_bytes", 4 * capacity * sizeof(double));
  trace_counter("occupied_exchange_triangular", plan.triangular_exchange);
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace

generativeqc_status build_shared_coulomb_occupied_exchange(
    CudaDensityFittingJkPlan& plan, const double* density, const double* coefficients,
    std::size_t rank, double weight, bool allow_multiblock, std::string& detail) {
  plan.revoke_projection_leases();
  if (plan.batch_size != 1 || !plan.streamed || !plan.integral_source ||
      !plan.triangular_exchange || plan.metric_full_rank.size() != 1 || !plan.metric_full_rank[0] ||
      !density || !coefficients || !rank ||
      rank > static_cast<std::size_t>(std::numeric_limits<int>::max()) / plan.naux ||
      plan.row_tile * plan.nbf * plan.auxiliary_tile < plan.naux) {
    detail = "shared DF J/K source requires admitted streamed RHF factor-first traversal";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto schedule =
      df_projected_exchange_schedule(plan.nbf, plan.naux, rank, plan.panel_capacity, true);
  if (!df_shared_projected_exchange_schedule_admitted(schedule, allow_multiblock)) {
    detail = "shared DF J/K source lacks an admitted projected schedule";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  auto error = cudaMemsetAsync(plan.auxiliary_density, 0, plan.naux * sizeof(double), plan.stream);
  if (error == cudaSuccess)
    error =
        cudaMemsetAsync(plan.alpha_exchange, 0, plan.matrix_elements * sizeof(double), plan.stream);
  if (error != cudaSuccess) return cuda_failure(error, "zero shared DF J/K outputs", detail);
  runtime::cuda_trace::TraceOperation trace("ri_jk_shared", plan.stream,
                                            {1, plan.nbf, plan.naux, true, true});
  const auto status =
      build_streamed_projected_exchange(plan, 0, coefficients, rank, true, weight, schedule.rows,
                                        plan.alpha_exchange, detail, density);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  runtime::cuda_trace::trace_counter("shared_projected_row_blocks", schedule.blocks);
  runtime::cuda_trace::trace_counter("shared_projected_regenerated_rows",
                                     schedule.generated_rows - plan.nbf);
  runtime::cuda_trace::trace_counter("shared_raw_source_values",
                                     schedule.generated_rows * plan.nbf * plan.naux);
  return build_coulomb(plan, density, detail, true);
}

generativeqc_status build_occupied_exchange(CudaDensityFittingJkPlan& plan, std::size_t system,
                                            const double* coefficients, std::size_t rank,
                                            bool column_major, double weight, double* exchange,
                                            std::string& detail, bool mixed_fp32,
                                            bool* executed_mixed_fp32) {
  if (executed_mixed_fp32) *executed_mixed_fp32 = false;
  if (plan.resident_raw_coulomb) {
    detail = "pure-J raw storage cannot supply occupied exchange";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  plan.revoke_projection_leases();
  using namespace runtime::cuda_trace;
  TraceOperation trace(
      "ri_k_occupied", plan.stream,
      {1, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed, system});
  if (system >= plan.batch_size || rank > plan.nbf || (rank && !coefficients)) {
    detail = "invalid occupied DF exchange dimensions";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  trace_counter("occupied_rank", rank);
  trace_counter("occupied_factor_bytes", plan.nbf * rank * sizeof(double));
  if (!rank) {
    const auto error = cudaMemsetAsync(exchange + system * plan.matrix_elements, 0,
                                       plan.matrix_elements * sizeof(double), plan.stream);
    return error == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS
                                : cuda_failure(error, "zero occupied DF exchange", detail);
  }
  cudaError_t error = cudaSuccess;

  const bool has_effective_metric =
      system < plan.metric_full_rank.size() &&
      (plan.metric_full_rank[system] ||
       (plan.metric_eigenvectors != nullptr && plan.metric_eigenvalues != nullptr &&
        system < plan.metric_effective_rank.size() && plan.metric_effective_rank[system] > 0));
  if (plan.integral_source && plan.streamed && has_effective_metric &&
      rank <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / plan.naux) {
    // Allocation, automatic SCF qualification and execution share this compiler
    // schedule. Balanced row blocks avoid repeatedly generating an oversized
    // prefix when the last triangular block is short.
    const auto schedule = df_projected_exchange_schedule(
        plan.nbf, plan.naux, rank, plan.panel_capacity, plan.triangular_exchange);
    if (schedule.rows)
      return build_streamed_projected_exchange(plan, system, coefficients, rank, column_major,
                                               weight, schedule.rows, exchange, detail);
  }

  const bool packed = df_packed_pairs(plan.value_storage.pairs);
  const auto effective_a = packed && plan.stored_naux ? plan.stored_naux : plan.naux;
  // When effective-rank compression shrinks stored_naux below naux, the
  // existing auxiliary_tile_values allocation may hold the full compressed U
  // even if the pre-eigensolve tile planner dropped rank_capacity.
  const bool complete_projection =
      packed
          ? (rank <= plan.value_storage.rank_capacity ||
             (effective_a <= plan.projection_capacity / std::max<std::size_t>(1, plan.nbf) &&
              rank <= plan.projection_capacity / std::max<std::size_t>(1, plan.nbf * effective_a)))
          : plan.auxiliary_tile == plan.naux;
  if (plan.resident_exchange_enabled && !plan.streamed && plan.row_tile == plan.nbf &&
      complete_projection &&
      rank <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / effective_a) {
    // B[mu,nu,Q] is a batch of column-major (Q,nu) matrices. Project the
    // contracted AO index directly, retaining U[mu,i,Q] in one existing
    // buffer. Flattening (i,Q) then sums every auxiliary contribution inside
    // GEMM: K = w U U^T. This also works for nonsymmetric diagnostic B and
    // effective-rank compressed rank-deficient packed tensors.
    const auto n = plan.nbf, a = effective_a;
    const auto r = rank, ar = a * r;
    const double one = 1, zero = 0;
    const auto* b = plan.three_center + system * plan.stored_tensor_elements_per_system;
    auto* u = plan.auxiliary_tile_values;
    auto* output = exchange + system * plan.matrix_elements;
    generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
    // Mixed-stage warmup fast path: reuse the existing FP64 scratch allocations
    // as FP32 panels (zero new device allocations, zero graph-capture hazard)
    // and never publish completed_occupied_projection_rank so force-response
    // leases only ever bind to a strict FP64 final U projection.
    const std::size_t float_panel_capacity =
        plan.panel_capacity <= std::numeric_limits<std::size_t>::max() / 2
            ? 2 * plan.panel_capacity
            : std::numeric_limits<std::size_t>::max();
    const auto rows_fp32 = mixed_fp32 && packed && plan.exchange_contributions &&
                                   plan.exchange_intermediate && n * r <= float_panel_capacity &&
                                   plan.matrix_elements <= float_panel_capacity
                               ? std::min({n, std::size_t{256}, float_panel_capacity / n / a})
                               : std::size_t{0};
    if (rows_fp32) {
      auto* c_f = reinterpret_cast<float*>(plan.exchange_contributions);
      auto* b_f = reinterpret_cast<float*>(plan.exchange_intermediate);
      auto* u_f = reinterpret_cast<float*>(u);
      {
        runtime::cuda_trace::TraceRegion projection("ri_k_occupied_packed_projection_fp32",
                                                    plan.stream);
        launch_cast_fp64_to_fp32(plan.stream, n * r, coefficients, c_f);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess)
          return cuda_failure(error, "cast occupied DF coefficients to FP32", detail);
        for (std::size_t begin = 0; begin < n; begin += rows_fp32) {
          const auto count = std::min(rows_fp32, n - begin);
          launch_unpack_df_values_fp32(plan.stream, n, a, begin, count, b, b_f);
          error = cudaPeekAtLastError();
          if (error != cudaSuccess)
            return cuda_failure(error, "unpack bounded occupied DF rows to FP32", detail);
          status = scf_matrix_product_batched_view_fp32(
              plan,
              {{b_f, a, a * n},
               {c_f, column_major ? n : r, 0},
               {u_f + begin * ar, a, ar},
               a,
               r,
               n,
               count,
               false,
               !column_major,
               1.0f,
               0.0f},
              "bounded packed FP32 occupied DF projection", detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        }
      }
      auto* k_f = reinterpret_cast<float*>(plan.exchange_intermediate);
      status = trace_call("ri_k_occupied_exchange_gemm_fp32", plan.stream, [&] {
        return scf_matrix_product_view_fp32(plan, true, false, n, n, ar, u_f, ar, u_f, ar, k_f, n,
                                            static_cast<float>(weight), 0.0f,
                                            "resident FP32 occupied DF K product", detail);
      });
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      launch_cast_fp32_to_fp64(plan.stream, plan.matrix_elements, k_f, output);
      error = cudaPeekAtLastError();
      if (error != cudaSuccess) return cuda_failure(error, "cast FP32 occupied DF K", detail);
      trace_counter("occupied_exchange_fp32", 1);
      trace_counter("occupied_projection_products", plan.nbf);
      trace_counter("occupied_projection_flops", 2 * a * plan.nbf * plan.nbf * rank);
      trace_counter("occupied_exchange_products", 1);
      trace_counter("occupied_exchange_flops", 2 * a * rank * plan.nbf * plan.nbf);
      if (executed_mixed_fp32) *executed_mixed_fp32 = true;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (packed) {
      runtime::cuda_trace::TraceRegion projection("ri_k_occupied_packed_projection", plan.stream);
      // exchange_intermediate is dead until the K Gram below. Borrow only its
      // charged capacity; U stays disjoint and retains its final-response lease.
      // Division avoids a new n*a product before checking the scratch envelope.
      const bool use_blas =
          plan.packed_projection_blas ||
          (plan.packed_projection_auto &&
           df_packed_projection_preferred(n, a, r, plan.panel_capacity, plan.lowering_target));
      const auto rows = use_blas ? std::min({n, std::size_t{128}, plan.panel_capacity / n / a}) : 0;
      if (rows) {
        for (std::size_t begin = 0; begin < n; begin += rows) {
          const auto count = std::min(rows, n - begin);
          launch_unpack_df_values(plan.stream, n, a, begin, count, 0, a, false, b,
                                  plan.exchange_intermediate);
          error = cudaPeekAtLastError();
          if (error != cudaSuccess)
            return cuda_failure(error, "unpack bounded occupied DF rows", detail);
          status = scf_matrix_product_batched_view(plan,
                                                   {{plan.exchange_intermediate, a, a * n},
                                                    {coefficients, column_major ? n : r, 0},
                                                    {u + begin * ar, a, ar},
                                                    a,
                                                    r,
                                                    n,
                                                    count,
                                                    false,
                                                    !column_major,
                                                    one,
                                                    zero},
                                                   "bounded packed occupied DF projection", detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
          trace_counter("packed_projection_unpack_panels", 1);
          trace_counter("packed_projection_unpack_values", count * n * a);
          trace_counter("packed_projection_unpack_write_bytes", count * n * a * sizeof(double));
        }
        trace_counter("packed_projection_scratch_bytes", rows * n * a * sizeof(double));
      } else {
        // A legal packed plan may have less than one full-Q AO row of scratch.
        // Preserve the direct kernel in that case without adding an allocation.
        launch_project_packed_df(plan.stream, plan.nbf, a, rank, column_major, b, coefficients, u);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess)
          return cuda_failure(error, "packed occupied DF projection", detail);
        trace_counter("packed_projection_launches", 1);
      }
      trace_counter("value_packed_pairs", plan.stored_pair_count);
    } else {
      status = trace_call("ri_k_occupied_projection_gemm", plan.stream, [&] {
        return scf_matrix_product_batched_view(plan,
                                               {{b, a, plan.naux * plan.nbf},
                                                {coefficients, column_major ? n : r, 0},
                                                {u, a, plan.naux * rank},
                                                a,
                                                r,
                                                n,
                                                n,
                                                false,
                                                !column_major,
                                                one,
                                                zero},
                                               "resident occupied DF projection", detail);
      });
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    }
    bool triangular = false;
    // U remains live for the exact final-response lease. The intermediate
    // buffer is dead between projection and K consumption; only its charged
    // capacity may hold deterministic triangular reduction slices. Restrict
    // promotion to packed sources; all other providers retain their BLAS path.
    std::size_t gram_chunk = 0;
    const auto planned_gram_splits = packed && plan.triangular_exchange
                                         ? generated::df_occupied_gram_compact_schedule(
                                               plan.nbf, a * rank, plan.panel_capacity, gram_chunk)
                                         : 0;
    // FP64 matrix-capable devices execute the full Gram faster through the
    // typed library product, despite its extra triangle. Keep the generated
    // split schedule on low/unknown FP64 capability and outside its original
    // shape/capacity domain. Both routes preserve the final U response lease.
    const bool library_gram = planned_gram_splits && plan.occupied_gram_library_capable;
    const auto gram_splits = library_gram ? 0 : planned_gram_splits;
    if (gram_splits) {
      runtime::cuda_trace::TraceRegion gram("ri_k_occupied_split_gram", plan.stream);
      error = launch_split_occupied_gram(plan.stream, plan.nbf, a * rank, gram_splits, weight, u,
                                         plan.exchange_intermediate, output, gram_chunk);
      if (error != cudaSuccess) return cuda_failure(error, "split occupied DF Gram", detail);
      triangular = true;
      trace_counter("occupied_exchange_split_count", gram_splits);
      trace_counter("occupied_exchange_partial_bytes",
                    gram_splits * plan.matrix_elements * sizeof(double));
      trace_counter("occupied_exchange_reduction_elements", gram_splits * plan.matrix_elements);
    } else
      status = trace_call("ri_k_occupied_exchange_gemm", plan.stream, [&] {
        // Triangle ownership is a semantic property. The prepared provider
        // uses SYRK where supported or retains the original full GEMM.
        return scf_occupied_gram(plan, n, ar, weight, u, output,
                                 plan.triangular_exchange && !library_gram, triangular,
                                 "resident occupied DF K product", detail);
      });
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (triangular && !gram_splits) {
      runtime::cuda_trace::TraceRegion mirror("ri_k_occupied_mirror", plan.stream);
      launch_mirror_exchange_triangle(blocks_for(plan.matrix_elements), kThreads, plan.stream,
                                      plan.nbf, output);
      error = cudaPeekAtLastError();
      if (error != cudaSuccess) return cuda_failure(error, "mirror occupied DF K", detail);
    }
    trace_counter("occupied_projection_products", plan.nbf);
    trace_counter("occupied_projection_flops", 2 * a * plan.nbf * plan.nbf * rank);
    trace_counter("occupied_exchange_products", 1);
    const auto gram_tiles = (plan.nbf + 31) / 32;
    // Count padded diagonal/edge arithmetic, including discarded entries,
    // instead of labeling the generated tile kernel as an ideal triangle.
    trace_counter("occupied_exchange_flops",
                  gram_splits
                      ? ((a * rank + 31) / 32 * 32) * 32 * 32 * gram_tiles * (gram_tiles + 1)
                      : a * rank * plan.nbf * (triangular ? plan.nbf + 1 : 2 * plan.nbf));
    trace_counter("occupied_exchange_triangular", triangular);
    trace_counter("occupied_projection_m", a);
    trace_counter("occupied_projection_n", rank);
    trace_counter("occupied_projection_k", plan.nbf);
    trace_counter("occupied_projection_batch", plan.nbf);
    trace_counter("occupied_exchange_m", plan.nbf);
    trace_counter("occupied_exchange_n", plan.nbf);
    trace_counter("occupied_exchange_k", a * rank);
    trace_counter("occupied_intermediate_bytes", plan.nbf * a * rank * sizeof(double));
    // All-Q U survives in auxiliary_tile_values until another provider scratch
    // writer revokes it. Publication as a scientific final-state lease remains
    // the responsibility of the method owner after its iteration has drained.
    plan.completed_occupied_projection_rank = rank;
    return status;
  }

  // Only the tiled fallback accumulates partial auxiliary products into K.
  // Fast projected and resident Gram routes use beta=0 for every output block,
  // so pre-zeroing the whole matrix is pure device traffic on each Fock build.
  error = cudaMemsetAsync(exchange + system * plan.matrix_elements, 0,
                          plan.matrix_elements * sizeof(double), plan.stream);
  if (error != cudaSuccess) return cuda_failure(error, "zero occupied DF exchange", detail);

  // Rank never exceeds nbf, so both T panels fit the dense plan's buffers.
  // Source-backed execution uses exactly the dense raw-work policy; host
  // compatibility panels retain their existing layout and upload lifetime.
  const auto capacity = plan.row_tile * plan.nbf * plan.auxiliary_tile;
  const bool full_pairs = !plan.streamed || capacity >= plan.matrix_elements;
  auto rows = full_pairs ? plan.nbf : plan.row_tile;
  auto auxiliary_tile = full_pairs && plan.streamed
                            ? std::min(plan.auxiliary_tile, capacity / plan.matrix_elements)
                            : plan.auxiliary_tile;
  if (plan.streamed && plan.integral_source) {
    const auto panels = df_streamed_k_panel(plan.nbf, plan.naux, capacity);
    rows = panels.rows;
    auxiliary_tile = panels.output_auxiliaries;
    runtime::df_progress::number("executed_raw_auxiliary_tile", panels.raw_auxiliaries);
    runtime::df_progress::number("raw_tensor_passes_per_k", panels.row_tiles * panels.output_tiles);
  }
  runtime::df_progress::number("planner_ao_pair_tile", plan.ao_pair_tile);
  runtime::df_progress::number("planner_auxiliary_tile", plan.auxiliary_tile);
  runtime::df_progress::number("executed_ao_rows", rows);
  runtime::df_progress::number("executed_auxiliary_tile", auxiliary_tile);
  const auto row_tiles = (plan.nbf + rows - 1) / rows;
  std::vector<double> host_tile;
  if (plan.streamed && !plan.integral_source) {
    try {
      host_tile.resize(rows * plan.nbf * auxiliary_tile);
    } catch (const std::bad_alloc&) {
      detail = "host allocation for occupied DF streamed panel failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
  }
  // Produce [auxiliary][row][AO] into exchange_intermediate. As a cuBLAS
  // column-major matrix each slice is L_row^T (nbf x row_count).
  const auto panel = [&](std::size_t begin, std::size_t count, std::size_t qbegin,
                         std::size_t qcount) -> generativeqc_status {
    const auto pairs = count * plan.nbf;
    if (packed) {
      runtime::cuda_trace::TraceRegion unpack("ri_k_packed_unpack", plan.stream);
      launch_unpack_df_values(plan.stream, plan.nbf, effective_a, begin, count, qbegin, qcount,
                              true,
                              plan.three_center + system * plan.stored_tensor_elements_per_system,
                              plan.exchange_intermediate);
      trace_counter("packed_unpack_elements", pairs * qcount);
    } else if (!plan.streamed) {
      launch_gather_auxiliary_tile_kernel(blocks_for(pairs * qcount), kThreads, 0, plan.stream,
                                          plan.matrix_elements, plan.naux, system, qbegin, qcount,
                                          plan.three_center, plan.exchange_intermediate);
    } else if (plan.integral_source) {
      auto status =
          generate_metric_panel(plan, system, begin * plan.nbf, pairs, qbegin, qcount,
                                plan.auxiliary_tile_values, plan.exchange_tile_output, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      launch_transpose_streamed_df_tile_kernel(blocks_for(pairs * qcount), kThreads, 0, plan.stream,
                                               pairs, qcount, plan.auxiliary_tile_values,
                                               plan.exchange_intermediate);
    } else {
      const auto* raw =
          plan.streamed_raw_three_center.data() + system * plan.tensor_elements_per_system;
      const auto* inverse =
          plan.streamed_inverse_square_roots.data() + system * plan.naux * plan.naux;
      for (std::size_t q = 0; q < qcount; ++q)
        for (std::size_t pair = 0; pair < pairs; ++pair) {
          double value = 0;
          for (std::size_t a = 0; a < plan.naux; ++a)
            value += raw[((begin * plan.nbf) + pair) * plan.naux + a] *
                     inverse[(qbegin + q) * plan.naux + a];
          host_tile[q * pairs + pair] = value;
        }
      error = cudaMemcpyAsync(plan.exchange_intermediate, host_tile.data(),
                              pairs * qcount * sizeof(double), cudaMemcpyHostToDevice, plan.stream);
      // This compatibility provider owns pageable staging. Drain its upload
      // before the next panel overwrites the same host buffer; source plans
      // never take this branch and remain graph-capture safe.
      if (error == cudaSuccess) error = cudaStreamSynchronize(plan.stream);
      if (error != cudaSuccess) return cuda_failure(error, "upload occupied DF panel", detail);
      trace_counter("host_to_device_bytes", pairs * qcount * sizeof(double));
    }
    error = cudaPeekAtLastError();
    return error == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS
                                : cuda_failure(error, "prepare occupied DF panel", detail);
  };
  const double one = 1, zero = 0;
  const auto transform = [&](std::size_t count, std::size_t qcount,
                             double* output) -> generativeqc_status {
    // U = C^T L_row^T has [rank,row_count] column-major layout. Host B is
    // already C^T in that convention and includes sqrt(occupation).
    auto status = trace_call("ri_k_occupied_gemm", plan.stream, [&] {
      return scf_matrix_product_batched_view(
          plan,
          {{coefficients, column_major ? plan.nbf : rank, 0},
           {plan.exchange_intermediate, plan.nbf, count * plan.nbf},
           {output, rank, rank * count},
           rank,
           count,
           plan.nbf,
           qcount,
           column_major,
           false,
           one,
           zero},
          "occupied DF projection", detail);
    });
    trace_counter("occupied_projection_products", qcount);
    return status;
  };
  const auto loop_naux = packed ? effective_a : plan.naux;
  for (std::size_t qbegin = 0; qbegin < loop_naux; qbegin += auxiliary_tile) {
    const auto qcount = std::min(auxiliary_tile, loop_naux - qbegin);
    for (std::size_t rbegin = 0; rbegin < plan.nbf; rbegin += rows) {
      const auto rcount = std::min(rows, plan.nbf - rbegin);
      auto status = panel(rbegin, rcount, qbegin, qcount);
      if (status == GENERATIVEQC_STATUS_SUCCESS)
        status = transform(rcount, qcount, plan.exchange_contributions);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      for (std::size_t tile = 0; tile < row_tiles; ++tile) {
        const auto cbegin = ((rbegin / rows + tile) % row_tiles) * rows;
        const auto ccount = std::min(rows, plan.nbf - cbegin);
        const double* column = plan.exchange_contributions;
        if (tile) {
          status = panel(cbegin, ccount, qbegin, qcount);
          if (status == GENERATIVEQC_STATUS_SUCCESS)
            status = transform(ccount, qcount, plan.auxiliary_tile_values);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
          column = plan.auxiliary_tile_values;
        } else {
          trace_counter("occupied_panel_cache_hits", 1);
        }
        // Consume the diagonal's T twice before replacing any column panel.
        // Output reuses L's buffer after its projection has completed on this
        // stream. No full three-center temporary or rank-dependent allocation.
        const auto stride = rcount * ccount;
        auto blas = trace_call("ri_k_occupied_gemm", plan.stream, [&] {
          return scf_matrix_product_batched_view(
              plan,
              {{plan.exchange_contributions, rank, rank * rcount},
               {column, rank, rank * ccount},
               {plan.exchange_intermediate, rcount, stride},
               rcount,
               ccount,
               rank,
               qcount,
               true,
               false,
               weight,
               zero},
              "occupied DF K product", detail);
        });
        if (blas != GENERATIVEQC_STATUS_SUCCESS) return blas;
        trace_counter("occupied_exchange_products", qcount);
        launch_reduce_exchange_row_tile_kernel(blocks_for(stride), kThreads, 0, plan.stream,
                                               plan.nbf, rbegin, rcount, cbegin, ccount, qcount,
                                               system, plan.exchange_intermediate, exchange);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return cuda_failure(error, "reduce occupied DF K", detail);
      }
    }
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace generativeqc::scf::cuda_df
