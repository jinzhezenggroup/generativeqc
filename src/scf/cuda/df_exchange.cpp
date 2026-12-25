#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "runtime/cuda_component_trace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "scf/cuda/df_generated_tiles.hpp"
#include "scf/cuda/df_jk_internal.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/df_packed_values.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf::cuda_df {
using runtime::cuda_trace::trace_call;
using runtime::cuda_trace::TraceOperation;

// Exchange contraction preserves row/auxiliary tiling and cuBLAS layout.
generativeqc_status build_exchange(CudaDensityFittingJkPlan& plan, const double* density,
                                   double* exchange, std::string& detail,
                                   bool density_is_column_major, std::size_t system_begin,
                                   std::size_t system_end) {
  if (plan.resident_raw_coulomb) {
    detail = "pure-J raw storage cannot supply a fitted exchange tensor";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  system_end = std::min(system_end, plan.batch_size);
  if (system_begin >= system_end) return GENERATIVEQC_STATUS_SUCCESS;
  plan.revoke_projection_leases();
  TraceOperation trace("ri_k", plan.stream,
                       {system_end - system_begin, plan.nbf, plan.naux,
                        plan.integral_source != nullptr, plan.streamed, system_begin});
  runtime::df_progress::number("planner_ao_pair_tile", plan.ao_pair_tile);
  runtime::df_progress::number("planner_auxiliary_tile", plan.auxiliary_tile);
  if (!plan.streamed) {
    runtime::df_progress::number("executed_ao_rows", plan.nbf);
    runtime::df_progress::number("executed_auxiliary_tile", plan.auxiliary_tile);
  }
  const std::size_t output_elements = (system_end - system_begin) * plan.matrix_elements;
  cudaError_t cuda_error = cudaMemsetAsync(exchange + system_begin * plan.matrix_elements, 0,
                                           output_elements * sizeof(double), plan.stream);
  if (cuda_error != cudaSuccess) {
    return cuda_failure(cuda_error, "zero DF exchange output", detail);
  }

  const double one = 1.0;
  const double zero = 0.0;

  // The resident path keeps the original full-matrix batched GEMMs.  The
  // streamed path below uses bounded AO row blocks, so every device tile is
  // at most row_tile * nbf rather than auxiliary_tile * nbf^2.
  if (plan.streamed) {
    if (plan.integral_source != nullptr) {
      // Share the source-work policy with occupied K. Rebalancing must account
      // for raw P regeneration across both row visits and output Q blocks.
      const auto capacity = plan.row_tile * plan.nbf * plan.auxiliary_tile;
      const auto panels = df_streamed_k_panel(plan.nbf, plan.naux, capacity);
      const auto row_tile = panels.rows;
      const auto auxiliary_tile = panels.output_auxiliaries;
      runtime::df_progress::number("planner_ao_pair_tile", plan.ao_pair_tile);
      runtime::df_progress::number("planner_auxiliary_tile", plan.auxiliary_tile);
      runtime::df_progress::number("executed_ao_rows", row_tile);
      runtime::df_progress::number("executed_auxiliary_tile", auxiliary_tile);
      runtime::df_progress::number("executed_raw_auxiliary_tile", panels.raw_auxiliaries);
      runtime::df_progress::number("raw_tensor_passes_per_k",
                                   panels.row_tiles * panels.output_tiles);
      const auto pair_capacity = row_tile * plan.nbf;
      const auto row_tiles = (plan.nbf + row_tile - 1) / row_tile;
      for (std::size_t system = system_begin; system < system_end; ++system) {
        const double* system_density = density + system * plan.matrix_elements;
        const double* density_column_major = system_density;
        if (!density_is_column_major) {
          double* transposed_density =
              plan.exchange_density_column_major + system * plan.matrix_elements;
          density_column_major = transposed_density;
          launch_transpose_density_kernel(blocks_for(plan.matrix_elements), kThreads, 0,
                                          plan.stream, plan.nbf, system_density,
                                          transposed_density);
          cuda_error = cudaPeekAtLastError();
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "transpose source-backed DF exchange density", detail);
          }
        }
        for (std::size_t auxiliary_begin = 0; auxiliary_begin < plan.naux;
             auxiliary_begin += auxiliary_tile) {
          const std::size_t auxiliary_count = std::min(auxiliary_tile, plan.naux - auxiliary_begin);
          for (std::size_t row_begin = 0; row_begin < plan.nbf; row_begin += row_tile) {
            const std::size_t row_count = std::min(row_tile, plan.nbf - row_begin);
            const std::size_t pair_count = row_count * plan.nbf;
            if (pair_count > pair_capacity) {
              return GENERATIVEQC_STATUS_INTERNAL_ERROR;
            }
            generativeqc_status source_status = generate_metric_panel(
                plan, system, row_begin * plan.nbf, pair_count, auxiliary_begin, auxiliary_count,
                plan.auxiliary_tile_values, plan.exchange_tile_output, detail);
            if (source_status != GENERATIVEQC_STATUS_SUCCESS) return source_status;
            launch_transpose_streamed_df_tile_kernel(
                blocks_for(pair_count * auxiliary_count), kThreads, 0, plan.stream, pair_count,
                auxiliary_count, plan.auxiliary_tile_values, plan.exchange_intermediate);
            cuda_error = cudaPeekAtLastError();
            if (cuda_error != cudaSuccess) {
              return cuda_failure(cuda_error, "transpose source-backed DF exchange row tile",
                                  detail);
            }
            generativeqc_status blas_status = trace_call("ri_k_gemm", plan.stream, [&] {
              return scf_matrix_product_batched_view(
                  plan,
                  {{density_column_major, plan.nbf, 0},
                   {plan.exchange_intermediate, plan.nbf, pair_count},
                   {plan.exchange_contributions, plan.nbf, pair_count},
                   plan.nbf,
                   row_count,
                   plan.nbf,
                   auxiliary_count,
                   true,
                   false,
                   one,
                   zero},
                  "source-backed DF exchange row GEMM", detail);
            });
            if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
              return blas_status;
            }
            // Consume the row's own transposed values before another column
            // overwrites them. Output blocks are disjoint, so this visitation
            // order preserves each element's auxiliary accumulation order.
            for (std::size_t column_tile = 0; column_tile < row_tiles; ++column_tile) {
              const auto column_begin =
                  ((row_begin / row_tile + column_tile) % row_tiles) * row_tile;
              const auto column_count = std::min(row_tile, plan.nbf - column_begin);
              const auto column_pair_count = column_count * plan.nbf;
              if (column_tile != 0) {
                source_status = generate_metric_panel(
                    plan, system, column_begin * plan.nbf, column_pair_count, auxiliary_begin,
                    auxiliary_count, plan.auxiliary_tile_values, plan.exchange_tile_output, detail);
                if (source_status != GENERATIVEQC_STATUS_SUCCESS) return source_status;
                launch_transpose_streamed_df_tile_kernel(
                    blocks_for(column_pair_count * auxiliary_count), kThreads, 0, plan.stream,
                    column_pair_count, auxiliary_count, plan.auxiliary_tile_values,
                    plan.exchange_intermediate);
                cuda_error = cudaPeekAtLastError();
                if (cuda_error != cudaSuccess)
                  return cuda_failure(cuda_error, "transpose source-backed DF exchange column tile",
                                      detail);
              } else {
                runtime::cuda_trace::trace_counter("transformed_tile_cache_hits", 1);
              }
              const std::size_t output_stride = row_count * column_count;
              blas_status = trace_call("ri_k_gemm", plan.stream, [&] {
                return scf_matrix_product_batched_view(
                    plan,
                    {{plan.exchange_contributions, plan.nbf, pair_count},
                     {plan.exchange_intermediate, plan.nbf, column_pair_count},
                     {plan.exchange_tile_output, row_count, output_stride},
                     row_count,
                     column_count,
                     plan.nbf,
                     auxiliary_count,
                     true,
                     false,
                     one,
                     zero},
                    "source-backed DF exchange column GEMM", detail);
              });
              if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
                return blas_status;
              }
              launch_reduce_exchange_row_tile_kernel(blocks_for(output_stride), kThreads, 0,
                                                     plan.stream, plan.nbf, row_begin, row_count,
                                                     column_begin, column_count, auxiliary_count,
                                                     system, plan.exchange_tile_output, exchange);
              cuda_error = cudaPeekAtLastError();
              if (cuda_error != cudaSuccess) {
                return cuda_failure(cuda_error, "reduce source-backed DF exchange tile", detail);
              }
            }
          }
        }
      }
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    const std::size_t pair_capacity = plan.row_tile * plan.nbf;
    std::vector<double> host_tile;
    try {
      host_tile.resize(plan.auxiliary_tile * pair_capacity);
    } catch (const std::bad_alloc&) {
      detail = "host allocation for streamed CUDA DF exchange tile failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    StreamDrainGuard host_tile_drain(plan.stream);
    auto sync_host_tile_if_busy = [&](const char* op) -> generativeqc_status {
      if (!host_tile_drain.active()) return GENERATIVEQC_STATUS_SUCCESS;
      const cudaError_t sync_error = cudaStreamSynchronize(plan.stream);
      if (sync_error != cudaSuccess) {
        return cuda_failure(sync_error, op, detail);
      }
      host_tile_drain.disarm();
      return GENERATIVEQC_STATUS_SUCCESS;
    };

    // cuBLAS consumes column-major matrices while public host densities and
    // streamed raw tensors are row-major.  Transpose host inputs explicitly;
    // device-resident SCF callers can opt out when their density is already
    // in cuBLAS layout.  This keeps rectangular row-block GEMMs independent
    // of density-symmetry assumptions.
    for (std::size_t system = system_begin; system < system_end; ++system) {
      const double* system_density = density + system * plan.matrix_elements;
      const double* density_column_major = system_density;
      if (!density_is_column_major) {
        density_column_major = plan.exchange_density_column_major + system * plan.matrix_elements;
        launch_transpose_density_kernel(
            blocks_for(plan.matrix_elements), kThreads, 0, plan.stream, plan.nbf, system_density,
            plan.exchange_density_column_major + system * plan.matrix_elements);
        cudaError_t transpose_error = cudaPeekAtLastError();
        if (transpose_error != cudaSuccess) {
          return cuda_failure(transpose_error, "transpose streamed DF exchange density", detail);
        }
      }

      const double* raw =
          plan.streamed_raw_three_center.data() + system * plan.tensor_elements_per_system;
      const double* inverse =
          plan.streamed_inverse_square_roots.data() + system * plan.naux * plan.naux;
      for (std::size_t auxiliary_begin = 0; auxiliary_begin < plan.naux;
           auxiliary_begin += plan.auxiliary_tile) {
        const std::size_t auxiliary_count =
            std::min(plan.auxiliary_tile, plan.naux - auxiliary_begin);

        for (std::size_t row_begin = 0; row_begin < plan.nbf; row_begin += plan.row_tile) {
          const std::size_t row_count = std::min(plan.row_tile, plan.nbf - row_begin);
          const std::size_t pair_count = row_count * plan.nbf;
          // Use the compact stride for this (possibly partial) row block.
          // The staging buffer is allocated for pair_capacity, but copying a
          // partial final block with that larger stride would include gaps
          // between auxiliary tiles and truncate the later tiles on device.
          const std::size_t row_stride = pair_count;

          // Ensure any prior async H2D from host_tile has completed before
          // overwriting host_tile for this row block.
          generativeqc_status sync_status =
              sync_host_tile_if_busy("drain streamed DF exchange host tile before row transform");
          if (sync_status != GENERATIVEQC_STATUS_SUCCESS) return sync_status;

          // Transform this AO-row block for the active auxiliary tile via BLAS:
          // host_tile[a, p] = sum_s inverse[aux_begin + a, s] * raw[row_pair + p, s].
          // The host staging layout is [auxiliary][row][column] row-major;
          // cuBLAS interprets each block as the column-major transpose B_A^T.
          tensor::cpu_gemm('N', 'T', auxiliary_count, pair_count, plan.naux,
                           inverse + auxiliary_begin * plan.naux,
                           raw + row_begin * plan.nbf * plan.naux, host_tile.data());
          cuda_error = cudaMemcpyAsync(plan.auxiliary_tile_values, host_tile.data(),
                                       auxiliary_count * row_stride * sizeof(double),
                                       cudaMemcpyHostToDevice, plan.stream);
          if (cuda_error != cudaSuccess) {
            return cuda_failure(cuda_error, "upload streamed DF exchange row tile", detail);
          }
          host_tile_drain.arm();

          // T_A = D^T * B_A^T, stored as nbf x row_count column-major.  The
          // transpose is B_A * D, which is the left factor of K_AB.
          generativeqc_status blas_status = trace_call("ri_k_gemm", plan.stream, [&] {
            return scf_matrix_product_batched_view(
                plan,
                {{density_column_major, plan.nbf, 0},
                 {plan.auxiliary_tile_values, plan.nbf, row_stride},
                 {plan.exchange_contributions, plan.nbf, row_stride},
                 plan.nbf,
                 row_count,
                 plan.nbf,
                 auxiliary_count,
                 true,
                 false,
                 one,
                 zero},
                "streamed DF exchange row GEMM", detail);
          });
          if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
            return blas_status;
          }

          for (std::size_t column_begin = 0; column_begin < plan.nbf;
               column_begin += plan.row_tile) {
            const std::size_t column_count = std::min(plan.row_tile, plan.nbf - column_begin);
            const std::size_t column_pair_count = column_count * plan.nbf;
            const std::size_t column_stride = column_pair_count;

            // When column_begin == row_begin, plan.auxiliary_tile_values already
            // holds the exact transformed tile B_A; reuse it directly on device
            // without recomputing host_tile or issuing a redundant H2D upload.
            const double* column_device_tile = plan.auxiliary_tile_values;
            if (column_begin != row_begin) {
              // Synchronize before overwriting host_tile so the prior async H2D
              // (either the row tile or the previous column tile) cannot race
              // with host writes into host_tile.
              sync_status = sync_host_tile_if_busy(
                  "drain streamed DF exchange host tile before column transform");
              if (sync_status != GENERATIVEQC_STATUS_SUCCESS) return sync_status;
              tensor::cpu_gemm('N', 'T', auxiliary_count, column_pair_count, plan.naux,
                               inverse + auxiliary_begin * plan.naux,
                               raw + column_begin * plan.nbf * plan.naux, host_tile.data());
              cuda_error = cudaMemcpyAsync(plan.exchange_intermediate, host_tile.data(),
                                           auxiliary_count * column_stride * sizeof(double),
                                           cudaMemcpyHostToDevice, plan.stream);
              if (cuda_error != cudaSuccess) {
                return cuda_failure(cuda_error, "upload streamed DF exchange column tile", detail);
              }
              host_tile_drain.arm();
              column_device_tile = plan.exchange_intermediate;
            }

            // K_AB = (B_A D) B_B^T.  T_A is stored as D^T B_A^T, so OP_T on
            // it gives B_A D; B_B is stored as B_B^T.  The result is emitted
            // as a column-major [row_count x column_count] tile and the
            // reduction kernel transposes that view while scattering.
            const std::size_t output_stride = row_count * column_count;
            blas_status = trace_call("ri_k_gemm", plan.stream, [&] {
              return scf_matrix_product_batched_view(
                  plan,
                  {{plan.exchange_contributions, plan.nbf, row_stride},
                   {column_device_tile, plan.nbf, column_stride},
                   {plan.exchange_tile_output, row_count, output_stride},
                   row_count,
                   column_count,
                   plan.nbf,
                   auxiliary_count,
                   true,
                   false,
                   one,
                   zero},
                  "streamed DF exchange column GEMM", detail);
            });
            if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
              return blas_status;
            }
            launch_reduce_exchange_row_tile_kernel(blocks_for(output_stride), kThreads, 0,
                                                   plan.stream, plan.nbf, row_begin, row_count,
                                                   column_begin, column_count, auxiliary_count,
                                                   system, plan.exchange_tile_output, exchange);
            cuda_error = cudaPeekAtLastError();
            if (cuda_error != cudaSuccess) {
              return cuda_failure(cuda_error, "reduce streamed DF exchange tile", detail);
            }
          }
        }
      }
    }
    // Drain any final async H2D from host_tile before host_tile is destroyed.
    return sync_host_tile_if_busy("finish streamed DF exchange tiles");
  }

  const auto nbf = plan.nbf;
  const auto matrix_stride = plan.matrix_elements;
  for (std::size_t system = system_begin; system < system_end; ++system) {
    const double* system_density = density + system * plan.matrix_elements;
    double* transposed_density = plan.exchange_density_column_major + system * plan.matrix_elements;
    const double* density_column_major = system_density;
    if (!density_is_column_major) {
      density_column_major = transposed_density;
      launch_transpose_density_kernel(blocks_for(plan.matrix_elements), kThreads, 0, plan.stream,
                                      plan.nbf, system_density, transposed_density);
      cuda_error = cudaPeekAtLastError();
      if (cuda_error != cudaSuccess) {
        return cuda_failure(cuda_error, "transpose CUDA DF exchange density", detail);
      }
    }
    const bool packed = df_packed_pairs(plan.value_storage.pairs);
    const bool retain_raw =
        !packed && plan.resident_exchange_enabled && plan.row_tile == plan.nbf &&
        plan.auxiliary_tile == plan.naux &&
        plan.nbf * plan.naux <= static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (retain_raw && (plan.flat_dense_exchange || plan.naux == 1)) {
      // B[mu,nu,Q] is column-major (Q,nu) for each mu. X_mu = B_mu D
      // keeps that layout; a single contraction over (nu,Q) produces K^T,
      // which is precisely the public row-major K. No symmetry of D or B
      // is assumed. Only one full scratch tensor is written, leaving the
      // response owner's immutable raw tensor untouched across dense seeds.
      const auto a = plan.naux, an = a * nbf;
      const auto* b = plan.three_center + system * plan.tensor_elements_per_system;
      auto* x = plan.auxiliary_tile_values;
      auto status = trace_call("ri_k_density_projection_gemm", plan.stream, [&] {
        return scf_matrix_product_batched_view(plan,
                                               {{b, a, plan.naux * plan.nbf},
                                                {density_column_major, nbf, 0},
                                                {x, a, plan.naux * plan.nbf},
                                                a,
                                                nbf,
                                                nbf,
                                                nbf,
                                                false,
                                                false,
                                                one,
                                                zero},
                                               "resident DF density projection", detail);
      });
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      status = trace_call("ri_k_exchange_gemm", plan.stream, [&] {
        return scf_matrix_product_view(plan, true, false, nbf, nbf, an, b, an, x, an,
                                       exchange + system * plan.matrix_elements, nbf, one, zero,
                                       "resident DF exchange contraction", detail);
      });
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      continue;
    }
    // Three simultaneous legacy operands fit two full scratch tensors when
    // Q is split in half: gathered B and contributions occupy disjoint halves
    // of the first buffer, while BD uses the second. The raw owner remains
    // untouched. Square per-Q GEMMs avoid the long-K flattened GEMM's poor
    // throughput on the qualified device. An odd naux has a bounded tail.
    const auto auxiliary_tile = retain_raw ? plan.naux / 2 : plan.auxiliary_tile;
    auto* contributions = retain_raw
                              ? plan.auxiliary_tile_values + auxiliary_tile * plan.matrix_elements
                              : plan.exchange_contributions;
    runtime::df_progress::number("executed_auxiliary_tile", auxiliary_tile);
    runtime::cuda_trace::trace_counter("dense_exchange_auxiliary_tile", auxiliary_tile);
    const auto stored_a = packed && plan.stored_naux ? plan.stored_naux : plan.naux;
    for (std::size_t auxiliary_begin = 0; auxiliary_begin < stored_a;
         auxiliary_begin += auxiliary_tile) {
      const std::size_t auxiliary_count = std::min(auxiliary_tile, stored_a - auxiliary_begin);
      const std::size_t tile_elements = auxiliary_count * plan.matrix_elements;
      if (packed) {
        runtime::cuda_trace::TraceRegion unpack("ri_k_packed_unpack", plan.stream);
        launch_unpack_df_values(plan.stream, plan.nbf, stored_a, 0, plan.nbf, auxiliary_begin,
                                auxiliary_count, true,
                                plan.three_center + system * plan.stored_tensor_elements_per_system,
                                plan.auxiliary_tile_values);
        runtime::cuda_trace::trace_counter("packed_unpack_elements", tile_elements);
      } else {
        launch_gather_auxiliary_tile_kernel(blocks_for(tile_elements), kThreads, 0, plan.stream,
                                            plan.matrix_elements, plan.naux, system,
                                            auxiliary_begin, auxiliary_count, plan.three_center,
                                            plan.auxiliary_tile_values);
      }
      cuda_error = cudaPeekAtLastError();
      if (cuda_error != cudaSuccess) {
        return cuda_failure(cuda_error, "gather DF exchange tile", detail);
      }

      const auto tile_count = auxiliary_count;
      // The gathered AO-pair tile is B^T in column-major layout. D^T
      // contributes the left factor; reduction below maps the result
      // back to the row-major public exchange matrix, yielding B D B^T.
      generativeqc_status blas_status =
          trace_call(retain_raw ? "ri_k_density_projection_gemm" : "ri_k_gemm", plan.stream, [&] {
            return scf_matrix_product_batched_view(
                plan,
                {{density_column_major, nbf, 0},
                 {plan.auxiliary_tile_values, nbf, matrix_stride},
                 {plan.exchange_intermediate, nbf, matrix_stride},
                 nbf,
                 nbf,
                 nbf,
                 tile_count,
                 true,
                 false,
                 one,
                 zero},
                "DF exchange first GEMM", detail);
          });
      if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
        return blas_status;
      }
      blas_status = trace_call(retain_raw ? "ri_k_exchange_gemm" : "ri_k_gemm", plan.stream, [&] {
        return scf_matrix_product_batched_view(plan,
                                               {{plan.auxiliary_tile_values, nbf, matrix_stride},
                                                {plan.exchange_intermediate, nbf, matrix_stride},
                                                {contributions, nbf, matrix_stride},
                                                nbf,
                                                nbf,
                                                nbf,
                                                tile_count,
                                                true,
                                                false,
                                                one,
                                                zero},
                                               "DF exchange second GEMM", detail);
      });
      if (blas_status != GENERATIVEQC_STATUS_SUCCESS) {
        return blas_status;
      }
      runtime::cuda_trace::TraceRegion reduction("ri_k_exchange_reduce", plan.stream);
      launch_reduce_exchange_tile_kernel(blocks_for(plan.matrix_elements), kThreads, 0, plan.stream,
                                         plan.matrix_elements, auxiliary_count, system,
                                         contributions, exchange, retain_raw || packed);
      cuda_error = cudaPeekAtLastError();
      if (cuda_error != cudaSuccess) {
        return cuda_failure(cuda_error, "reduce DF exchange tile", detail);
      }
    }
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace generativeqc::scf::cuda_df
