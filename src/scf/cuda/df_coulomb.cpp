#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "runtime/cuda_component_trace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "scf/cuda/df_host_panels.hpp"
#include "scf/cuda/df_jk_internal.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/df_metric_kernels.hpp"
#include "scf/cuda/df_packed_values.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::cuda_df {
using runtime::cuda_trace::trace_call;
using runtime::cuda_trace::TraceOperation;

namespace {
/** Apply the retained full-rank metric to one raw charge using the incumbent
 * factor-first vector solve. Hermite and raw-panel producers share this exact
 * operation; the new source must not change spectral cutoffs or response data. */
generativeqc_status apply_raw_coulomb_metric(CudaDensityFittingJkPlan& plan, std::size_t system,
                                             double* charge, double* panel_vector,
                                             std::string& detail) {
  const auto* q = plan.metric_eigenvectors + system * plan.naux * plan.naux;
  auto status = trace_call("ri_j_metric_eigen_projection", plan.stream,
                           [&] { return plan.metric_project->launch(q, charge, panel_vector); });
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    detail = "project raw DF charge eigendirections failed";
    return status;
  }
  launch_scale_metric_projection(plan.stream, plan.naux, 1,
                                 plan.metric_eigenvalues + system * plan.naux, false, panel_vector);
  const auto cuda_error = cudaPeekAtLastError();
  if (cuda_error != cudaSuccess)
    return cuda_failure(cuda_error, "scale raw DF charge eigendirections", detail);
  status = trace_call("ri_j_metric_scaled_rotation", plan.stream,
                      [&] { return plan.metric_rotate->launch(q, panel_vector, charge); });
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    detail = "rotate inverse-applied raw DF charge failed";
    return status;
  }
  runtime::cuda_trace::trace_counter("streamed_coulomb_factor_first", 1);
  runtime::cuda_trace::trace_counter("streamed_coulomb_factor_gemvs", 2);
  runtime::cuda_trace::trace_counter("streamed_coulomb_factor_flops", 4 * plan.naux * plan.naux);
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace

// Coulomb consumes either native Hermite vectors or the bounded raw-panel fallback.
generativeqc_status build_coulomb(CudaDensityFittingJkPlan& plan, const double* density,
                                  std::string& detail, bool raw_charge_ready) {
  plan.revoke_projection_leases();
  if (raw_charge_ready && (!plan.streamed || !plan.integral_source || plan.batch_size != 1 ||
                           plan.metric_full_rank.empty() || !plan.metric_full_rank[0] ||
                           plan.row_tile * plan.nbf * plan.auxiliary_tile < plan.naux)) {
    detail = "shared DF charge requires a full-rank, factor-first streamed source";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  TraceOperation trace(
      "ri_j", plan.stream,
      {plan.batch_size, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  if (plan.md_coulomb) {
    // Admission freezes a single full-rank streamed plan. Neither raw tensor
    // tiles nor response/projection leases participate in these vector products.
    if (!raw_charge_ready) {
      const auto error = trace_call("ri_j_md_charge", plan.stream, [&] {
        return cuda_execution::cuda_df_md_charge(plan.md_coulomb, density, plan.auxiliary_density);
      });
      if (error != cudaSuccess) return cuda_failure(error, "DF Hermite charge", detail);
    }
    const auto status = apply_raw_coulomb_metric(plan, 0, plan.auxiliary_density,
                                                 plan.exchange_intermediate, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto error = trace_call("ri_j_md_projection", plan.stream, [&] {
      return cuda_execution::cuda_df_md_project(plan.md_coulomb, plan.auxiliary_density,
                                                plan.coulomb);
    });
    if (error != cudaSuccess) return cuda_failure(error, "DF Hermite projection", detail);
    runtime::cuda_trace::trace_counter("coulomb_md_owner_bytes",
                                       plan.md_coulomb_resources.device_bytes);
    // These are submitted unscreened upper bounds, not executed radial work.
    // The owner emits separate executed counts in non-captured trace runs.
    // Graph replay must not be inferred from host submission counts.
    runtime::cuda_trace::trace_counter("coulomb_md_submitted_charge_passes", !raw_charge_ready);
    runtime::cuda_trace::trace_counter("coulomb_md_submitted_projection_passes", 1);
    runtime::cuda_trace::trace_counter("coulomb_md_submitted_primitive_interactions",
                                       (raw_charge_ready ? 1 : 2) *
                                           plan.md_coulomb_resources.orbital_primitives *
                                           plan.md_coulomb_resources.auxiliary_primitives);
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  if (df_packed_pairs(plan.value_storage.pairs)) {
    // The packed density dies after rho=B*d. Its same scratch is then the
    // packed J output, so no per-batch pair vectors or allocation are needed.
    auto* packed = plan.auxiliary_tile_values;
    for (std::size_t system = 0; system < plan.batch_size; ++system) {
      launch_pack_df_density(plan.stream, plan.nbf, density + system * plan.matrix_elements,
                             packed);
      auto error = cudaPeekAtLastError();
      if (error != cudaSuccess) return cuda_failure(error, "pack DF Coulomb density", detail);
      const auto* b = plan.three_center + system * plan.stored_tensor_elements_per_system;
      auto* charge = plan.auxiliary_density + system * plan.naux;
      auto status = trace_call("ri_j_gemm", plan.stream,
                               [&] { return plan.charge_contraction->launch(b, packed, charge); });
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        detail = "packed DF charge contraction failed";
        return status;
      }
      if (plan.resident_raw_coulomb) {
        // q=A^T D, v=Q lambda^-1 Q^T q, J=A v. The raw tensor is
        // immutable across solves and forces; only O(naux) work is transformed.
        status = apply_raw_coulomb_metric(plan, system, charge, plan.exchange_intermediate, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        runtime::cuda_trace::trace_counter("resident_raw_coulomb", 1);
      }
      status = trace_call("ri_j_gemm", plan.stream,
                          [&] { return plan.coulomb_contraction->launch(b, charge, packed); });
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        detail = "packed DF Coulomb contraction failed";
        return status;
      }
      launch_scatter_df_pairs(plan.stream, plan.nbf, packed,
                              plan.coulomb + system * plan.matrix_elements);
      error = cudaPeekAtLastError();
      if (error != cudaSuccess) return cuda_failure(error, "scatter packed DF Coulomb", detail);
    }
    runtime::cuda_trace::trace_counter("value_packed_pairs", plan.stored_pair_count);
    runtime::cuda_trace::trace_counter("coulomb_contraction_flops",
                                       4 * plan.batch_size * plan.stored_pair_count *
                                           (plan.stored_naux ? plan.stored_naux : plan.naux));
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  if (plan.streamed) {
    cudaError_t cuda_error = cudaSuccess;
    if (!raw_charge_ready)
      cuda_error = cudaMemsetAsync(plan.auxiliary_density, 0,
                                   plan.batch_size * plan.naux * sizeof(double), plan.stream);
    if (cuda_error == cudaSuccess)
      cuda_error = cudaMemsetAsync(
          plan.coulomb, 0, plan.batch_size * plan.matrix_elements * sizeof(double), plan.stream);
    if (cuda_error != cudaSuccess) {
      return cuda_failure(cuda_error, "zero streamed DF Coulomb buffers", detail);
    }
    if (plan.integral_source != nullptr) {
      // J = A X X^T A^T D. Contract raw charge panels first, then apply
      // metric factors to vectors. J alone needs two raw-tensor passes;
      // admitted occupied K can provide the first pass without materializing
      // transformed three-center tiles just to reduce them into one vector.
      const auto pair_tile = std::min(plan.ao_pair_tile, plan.row_tile * plan.nbf);
      const auto* packed_choice = std::getenv("GENERATIVEQC_DF_STREAMED_COULOMB_PACKED");
      const bool packed_pairs = !packed_choice || std::string_view(packed_choice) != "0";
      const auto pair_count = packed_pairs ? plan.matrix_elements / 2 + plan.nbf / 2 + plan.nbf % 2
                                           : plan.matrix_elements;
      // J has revoked projection leases and all preceding K consumers are
      // ordered on this stream. Its transpose staging is therefore available
      // for folded D, then packed J after charge contraction. A later K builds
      // its own transpose/factor again; neither K output nor its live charge
      // vector aliases this scratch. No extra per-system storage is admitted.
      const auto generate_raw = [&](std::size_t system, std::size_t first, std::size_t pairs,
                                    std::size_t begin, std::size_t count) {
        if (packed_pairs)
          return generate_cuda_density_fitting_packed_raw_tile(
              plan.integral_source, system, first, pairs, begin, count,
              reinterpret_cast<void*>(plan.stream), plan.auxiliary_tile_values, detail);
        return raw_panel(plan, system, first, pairs, begin, count, plan.auxiliary_tile_values,
                         detail);
      };
      runtime::cuda_trace::trace_counter("streamed_coulomb_pairs", pair_count);
      runtime::cuda_trace::trace_counter("streamed_coulomb_packed", packed_pairs);
      runtime::df_progress::number("planner_ao_pair_tile", plan.ao_pair_tile);
      runtime::df_progress::number("executed_ao_pairs", pair_tile);
      runtime::df_progress::number("executed_auxiliary_tile", plan.auxiliary_tile);
      runtime::df_progress::number("raw_tensor_passes", raw_charge_ready ? 1 : 2);
      for (std::size_t system = 0; system < plan.batch_size; ++system) {
        const auto* inverse = plan.inverse_square_roots + system * plan.naux * plan.naux;
        auto* charge = plan.auxiliary_density + system * plan.naux;
        const bool factor_first = plan.metric_full_rank[system] &&
                                  plan.row_tile * plan.nbf * plan.auxiliary_tile >= plan.naux;
        // The small panel charge/potential borrows K scratch; only the first
        // auxiliary_count entries are live, within every resolved tile size.
        auto* panel_vector = plan.exchange_intermediate;
        auto* packed = plan.exchange_density_column_major + system * plan.matrix_elements;
        const auto* system_density = density + system * plan.matrix_elements;
        if (packed_pairs && !raw_charge_ready) {
          launch_pack_df_density(plan.stream, plan.nbf, system_density, packed);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess)
            return cuda_failure(cuda_error, "pack streamed DF density", detail);
          system_density = packed;
        }
        if (!raw_charge_ready) {
          for (std::size_t begin = 0; begin < plan.naux; begin += plan.auxiliary_tile) {
            const auto count = std::min(plan.auxiliary_tile, plan.naux - begin);
            auto* raw_charge = factor_first ? charge + begin : panel_vector;
            cuda_error = cudaMemsetAsync(raw_charge, 0, count * sizeof(double), plan.stream);
            if (cuda_error != cudaSuccess)
              return cuda_failure(cuda_error, "zero raw DF panel charge", detail);
            for (std::size_t pair_begin = 0; pair_begin < pair_count; pair_begin += pair_tile) {
              const auto pairs = std::min(pair_tile, pair_count - pair_begin);
              auto status = generate_raw(system, pair_begin, pairs, begin, count);
              if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
              launch_accumulate_streamed_auxiliary_density_kernel(
                  blocks_for(count), kThreads, 0, plan.stream, pairs, count,
                  plan.auxiliary_tile_values, system_density + pair_begin, raw_charge);
              cuda_error = cudaPeekAtLastError();
              if (cuda_error != cudaSuccess)
                return cuda_failure(cuda_error, "raw DF panel charge contraction", detail);
            }
            if (factor_first) continue;
            const auto status = trace_call("ri_j_metric_gemm", plan.stream, [&] {
              return plan.metric_charge[count == plan.auxiliary_tile ? 0 : 1]->launch(
                  inverse + begin * plan.naux, panel_vector, charge);
            });
            if (status != GENERATIVEQC_STATUS_SUCCESS) {
              detail = "transform raw DF panel charge failed";
              return status;
            }
          }
        }
        if (factor_first) {
          // Keep eigendirections until after division. Only two length-Naux
          // vectors are live, in the charge owner and existing K scratch;
          // source work stays at the same two complete raw-tensor passes.
          const auto status = apply_raw_coulomb_metric(plan, system, charge, panel_vector, detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        }
        auto* output = plan.coulomb + system * plan.matrix_elements;
        if (packed_pairs) {
          // The charge and metric phases have consumed folded D completely.
          cuda_error = cudaMemsetAsync(packed, 0, pair_count * sizeof(double), plan.stream);
          if (cuda_error != cudaSuccess)
            return cuda_failure(cuda_error, "zero packed streamed DF Coulomb", detail);
          output = packed;
        }
        for (std::size_t begin = 0; begin < plan.naux; begin += plan.auxiliary_tile) {
          const auto count = std::min(plan.auxiliary_tile, plan.naux - begin);
          if (!factor_first) {
            const auto status = trace_call("ri_j_metric_gemm", plan.stream, [&] {
              return plan.metric_potential[count == plan.auxiliary_tile ? 0 : 1]->launch(
                  inverse + begin, charge, panel_vector);
            });
            if (status != GENERATIVEQC_STATUS_SUCCESS) {
              detail = "form raw DF panel potential failed";
              return status;
            }
          }
          const auto* potential = factor_first ? charge + begin : panel_vector;
          for (std::size_t pair_begin = 0; pair_begin < pair_count; pair_begin += pair_tile) {
            const auto pairs = std::min(pair_tile, pair_count - pair_begin);
            auto source_status = generate_raw(system, pair_begin, pairs, begin, count);
            if (source_status != GENERATIVEQC_STATUS_SUCCESS) return source_status;
            launch_build_streamed_coulomb_tile_kernel(blocks_for(pairs), kThreads, 0, plan.stream,
                                                      pairs, count, plan.auxiliary_tile_values,
                                                      potential, output + pair_begin);
            cuda_error = cudaPeekAtLastError();
            if (cuda_error != cudaSuccess)
              return cuda_failure(cuda_error, "raw DF Coulomb output contraction", detail);
          }
        }
        if (packed_pairs) {
          launch_scatter_df_pairs(plan.stream, plan.nbf, packed,
                                  plan.coulomb + system * plan.matrix_elements);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess)
            return cuda_failure(cuda_error, "scatter streamed DF Coulomb", detail);
        }
      }
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    // The staged device tile is sized from row_tile * nbf.  The planner's
    // AO-pair tile is a logical budget and may not be divisible by nbf, so
    // process at most the physically allocated row-major capacity per pass.
    const std::size_t pair_tile_capacity = plan.row_tile * plan.nbf;
    const std::size_t pair_tile = std::min(plan.ao_pair_tile, pair_tile_capacity);
    std::vector<double> host_tile;
    try {
      host_tile.resize(plan.auxiliary_tile * pair_tile_capacity);
    } catch (const std::bad_alloc&) {
      detail = "host allocation for streamed CUDA DF Coulomb tile failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    StreamDrainGuard host_tile_drain(plan.stream);
    for (std::size_t system = 0; system < plan.batch_size; ++system) {
      const double* raw =
          plan.streamed_raw_three_center.data() + system * plan.tensor_elements_per_system;
      const double* inverse =
          plan.streamed_inverse_square_roots.data() + system * plan.naux * plan.naux;
      const double* system_density = density + system * plan.matrix_elements;
      const bool single_pair_tile = plan.matrix_elements <= pair_tile;
      for (std::size_t begin = 0; begin < plan.naux; begin += plan.auxiliary_tile) {
        const std::size_t count = std::min(plan.auxiliary_tile, plan.naux - begin);
        // First accumulate the auxiliary density over bounded AO-pair tiles.
        for (std::size_t pair_begin = 0; pair_begin < plan.matrix_elements;
             pair_begin += pair_tile) {
          const std::size_t pair_count = std::min(pair_tile, plan.matrix_elements - pair_begin);
          // Keep auxiliary contiguous within each pair:
          // host_tile[pair, aux] = sum_s raw[pair_begin + pair, s] * inverse[begin + aux, s].
          tensor::cpu_gemm('N', 'T', pair_count, count, plan.naux, raw + pair_begin * plan.naux,
                           inverse + begin * plan.naux, host_tile.data());
          const std::size_t tile_bytes = pair_count * count * sizeof(double);
          cuda_error = cudaMemcpyAsync(plan.auxiliary_tile_values, host_tile.data(), tile_bytes,
                                       cudaMemcpyHostToDevice, plan.stream);
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "upload streamed DF Coulomb pair tile", detail);
          }
          host_tile_drain.arm();
          launch_accumulate_streamed_auxiliary_density_kernel(
              blocks_for(count), kThreads, 0, plan.stream, pair_count, count,
              plan.auxiliary_tile_values, system_density + pair_begin,
              plan.auxiliary_density + system * plan.naux + begin);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "streamed DF auxiliary-density pair tile", detail);
          }
          cuda_error = cudaStreamSynchronize(plan.stream);
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "finish streamed DF Coulomb pair tile", detail);
          }
          host_tile_drain.disarm();
        }

        // Revisit the same bounded tiles to form the AO Coulomb output.  AO
        // segments are disjoint, while auxiliary tiles accumulate into the
        // same output through the single stream (so no atomics are needed).
        if (single_pair_tile) {
          // The single AO-pair tile for this auxiliary block is already
          // resident in plan.auxiliary_tile_values from the pass above.
          launch_build_streamed_coulomb_tile_kernel(
              blocks_for(plan.matrix_elements), kThreads, 0, plan.stream, plan.matrix_elements,
              count, plan.auxiliary_tile_values,
              plan.auxiliary_density + system * plan.naux + begin,
              plan.coulomb + system * plan.matrix_elements);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "streamed DF Coulomb output tile", detail);
          }
          continue;
        }
        for (std::size_t pair_begin = 0; pair_begin < plan.matrix_elements;
             pair_begin += pair_tile) {
          const std::size_t pair_count = std::min(pair_tile, plan.matrix_elements - pair_begin);
          tensor::cpu_gemm('N', 'T', pair_count, count, plan.naux, raw + pair_begin * plan.naux,
                           inverse + begin * plan.naux, host_tile.data());
          const std::size_t tile_bytes = pair_count * count * sizeof(double);
          cuda_error = cudaMemcpyAsync(plan.auxiliary_tile_values, host_tile.data(), tile_bytes,
                                       cudaMemcpyHostToDevice, plan.stream);
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "upload streamed DF Coulomb output tile", detail);
          }
          host_tile_drain.arm();
          launch_build_streamed_coulomb_tile_kernel(
              blocks_for(pair_count), kThreads, 0, plan.stream, pair_count, count,
              plan.auxiliary_tile_values, plan.auxiliary_density + system * plan.naux + begin,
              plan.coulomb + system * plan.matrix_elements + pair_begin);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "streamed DF Coulomb output tile", detail);
          }
          cuda_error = cudaStreamSynchronize(plan.stream);
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "finish streamed DF Coulomb output tile", detail);
          }
          host_tile_drain.disarm();
        }
      }
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  auto status = trace_call("ri_j_gemm", plan.stream, [&] {
    return plan.charge_contraction->launch(plan.three_center, density, plan.auxiliary_density);
  });
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    detail = "DF auxiliary-density contraction failed";
    return status;
  }
  status = trace_call("ri_j_gemm", plan.stream, [&] {
    return plan.coulomb_contraction->launch(plan.three_center, plan.auxiliary_density,
                                            plan.coulomb);
  });
  if (status != GENERATIVEQC_STATUS_SUCCESS) detail = "DF Coulomb contraction failed";
  return status;
}

}  // namespace generativeqc::scf::cuda_df
