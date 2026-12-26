#include "scf/cuda/df_scf_diis.hpp"

#include <limits>
#include <new>

#include "runtime/cuda_component_trace.hpp"
#include "runtime/df_progress_trace.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_kernels.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "scf/cuda/df_scf_state.hpp"
#include "scf/cuda/scf_diis_kernels.hpp"
#include "scf/density_fitting.hpp"

namespace generativeqc::scf::cuda_df {

generativeqc_status allocate_scf_diis(CudaDensityFittingJkPlan& plan, PersistentScfState& state,
                                      unsigned history, std::string& detail) {
  if (history < 2) return GENERATIVEQC_STATUS_SUCCESS;
  if (history > plan.scf_diis_history) {
    detail = "CUDA DF DIIS history exceeds its planned reservation";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  const auto bound = density_fitting_scf_diis_device_bytes(plan.batch_size, plan.nbf, history);
  if (bound == std::numeric_limits<std::size_t>::max()) {
    detail = "CUDA DF DIIS storage overflows size_t";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  const auto spins = state.unrestricted ? 2U : 1U;
  const auto elements = spins * state.expected;
  const auto dimension = static_cast<std::size_t>(history) + 1;
  const auto allocate = [&](void** pointer, std::size_t bytes) -> generativeqc_status {
    const auto status = allocate_device(pointer, bytes, "allocate CUDA DF DIIS state", detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    try {
      state.allocations.push_back(*pointer);
    } catch (const std::bad_alloc&) {
      (void)runtime::resource_cuda_free(*pointer);
      *pointer = nullptr;
      detail = "host allocation for CUDA DF DIIS handles failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  };
  // The conservative UHF bound above checks every product before these sizes
  // are formed. No matrix storage is borrowed from a final-state candidate.
  struct Buffer {
    void** pointer;
    std::size_t bytes;
  };
  const Buffer buffers[]{
      {reinterpret_cast<void**>(&state.d_diis_overlap), state.expected * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_residual), elements * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_temporary), state.expected * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_fock_history), elements * history * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_residual_history),
       elements * history * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_gram),
       plan.batch_size * dimension * dimension * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_coefficients),
       plan.batch_size * dimension * sizeof(double)},
      {reinterpret_cast<void**>(&state.d_diis_count), plan.batch_size * sizeof(std::uint32_t)},
      {reinterpret_cast<void**>(&state.d_diis_head), plan.batch_size * sizeof(std::uint32_t)},
  };
  for (const auto& buffer : buffers) {
    const auto status = allocate(buffer.pointer, buffer.bytes);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  if (state.unrestricted) {
    const auto status =
        allocate(reinterpret_cast<void**>(&state.d_diis_fock), elements * sizeof(double));
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  state.diis_history = history;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status reset_scf_diis(CudaDensityFittingJkPlan& plan, PersistentScfState& state,
                                   const std::vector<double>& overlap, std::string& detail) {
  if (!state.diis_history) return GENERATIVEQC_STATUS_SUCCESS;
  runtime::cuda_trace::TraceOperation trace(
      "compact_diis_reset", plan.stream,
      {plan.batch_size, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  if (overlap.size() != state.expected || !finite_values(overlap)) {
    detail = "CUDA DF DIIS overlap has invalid dimensions or values";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  auto status =
      cudaMemcpyAsync(state.d_diis_overlap, overlap.data(), state.expected * sizeof(double),
                      cudaMemcpyHostToDevice, plan.stream);
  const bool overlap_queued = (status == cudaSuccess);
  if (status == cudaSuccess)
    status = cudaMemsetAsync(state.d_diis_count, 0, plan.batch_size * sizeof(std::uint32_t),
                             plan.stream);
  if (status == cudaSuccess)
    status =
        cudaMemsetAsync(state.d_diis_head, 0, plan.batch_size * sizeof(std::uint32_t), plan.stream);
  if (status != cudaSuccess && overlap_queued && plan.stream != nullptr) {
    (void)cudaStreamSynchronize(plan.stream);
  }
  return status == cudaSuccess ? GENERATIVEQC_STATUS_SUCCESS
                               : cuda_failure(status, "reset CUDA DF DIIS history", detail);
}

generativeqc_status apply_scf_diis(CudaDensityFittingJkPlan& plan, PersistentScfState& state,
                                   std::string& detail) {
  if (!state.diis_history) return GENERATIVEQC_STATUS_SUCCESS;
  runtime::cuda_trace::TraceOperation trace(
      "compact_diis", plan.stream,
      {plan.batch_size, plan.nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  runtime::df_progress::Scope progress("compact_diis_update");
  runtime::df_progress::number("history_capacity", state.diis_history);
  runtime::cuda_trace::trace_counter("diis_cooperative_dots", plan.cooperative_diis);
  const auto spins = state.unrestricted ? 2U : 1U;
  const auto matrix = plan.matrix_elements;
  const auto bytes = matrix * sizeof(double);
  const double* densities[]{state.unrestricted ? state.d_alpha_density : state.d_density,
                            state.d_beta_density};
  double* focks[]{state.unrestricted ? state.d_alpha_fock : state.d_fock, state.d_beta_fock};
  // Device frames are column-major views of symmetric public AO matrices.
  // Because F, D, and S are symmetric on every DF-SCF iteration,
  // (F D S - S D F)_col = (S D F) - (S D F)^T in column-major layout (and
  // equivalently (F D S) - (F D S)^T in row-major layout). Compute A = S(DF)
  // in 2 GEMMs per spin instead of 4, then antisymmetrize A - A^T in O(N^2).
  runtime::cuda_trace::TraceRegion residual_products("diis_residual_products", plan.stream);
  for (unsigned spin = 0; spin < spins; ++spin) {
    auto* residual = state.d_diis_residual + spin * matrix;
    auto status = scf_gemm_strided(plan, false, plan.batch_size, plan.nbf, densities[spin], matrix,
                                   focks[spin], matrix, residual, spins * matrix, 1.0, 0.0,
                                   "CUDA DF DIIS physical residual", detail);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      status = scf_gemm_strided(plan, false, plan.batch_size, plan.nbf, state.d_diis_overlap,
                                matrix, residual, spins * matrix, state.d_diis_temporary, matrix,
                                1.0, 0.0, "CUDA DF DIIS physical residual", detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    cuda_execution::launch_antisymmetrize_matrix_batches_kernel(
        plan.stream, static_cast<std::int32_t>(plan.batch_size), 1,
        static_cast<std::int32_t>(plan.nbf), state.d_diis_temporary, matrix, nullptr, residual,
        spins * matrix);
    const auto err = cudaPeekAtLastError();
    if (err != cudaSuccess)
      return cuda_failure(err, "antisymmetrize CUDA DF DIIS physical residual", detail);
  }
  residual_products.finish();
  double* effective = state.unrestricted ? state.d_diis_fock : state.d_fock;
  if (state.unrestricted)
    for (unsigned spin = 0; spin < spins; ++spin) {
      const auto status =
          cudaMemcpy2DAsync(effective + spin * matrix, spins * bytes, focks[spin], bytes, bytes,
                            plan.batch_size, cudaMemcpyDeviceToDevice, plan.stream);
      if (status != cudaSuccess)
        return cuda_failure(status, "pack CUDA DF spin DIIS Focks", detail);
    }
  // Common normalization and oldest-dependent-history retirement match the
  // existing CPU DIIS policy and the qualified KS device implementation.
  runtime::cuda_trace::TraceRegion update("diis_history_update", plan.stream);
  const auto parts = (spins * matrix + 4095) / 4096;
  const auto history = std::size_t{state.diis_history};
  const bool parallel_dots = plan.cooperative_diis && plan.batch_size <= 65535 &&
                             history * history <= 65535 && parts <= matrix / (history * history);
  const double* partials = nullptr;
  if (parallel_dots) {
    // All residual GEMMs have consumed this AO temporary. Lend it to a
    // deterministic two-level reduction; no extra allocation or host wait
    // is needed, and dependent-history retries reuse the same dot products.
    partials = state.d_diis_temporary;
    cuda_execution::launch_diis_dot_partials(
        plan.stream, static_cast<std::int32_t>(plan.batch_size),
        static_cast<std::int32_t>(plan.nbf), spins, state.diis_history, state.d_diis_residual,
        state.d_diis_residual_history, state.d_active, state.d_diis_count, state.d_diis_head, parts,
        state.d_diis_temporary);
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return cuda_failure(error, "CUDA DF DIIS dot partials", detail);
    runtime::cuda_trace::trace_counter(
        "diis_dot_partial_bytes", plan.batch_size * history * history * parts * sizeof(double));
  }
  // The cooperative owner streams whole AO vectors; give it the full DF
  // reduction CTA. The non-cooperative owner keeps its per-lane dot schedule.
  cuda_execution::launch_update_diis_kernel(
      static_cast<unsigned>(plan.batch_size),
      plan.cooperative_diis ? kDfMatrixReductionThreads : 32U, 0, plan.stream,
      static_cast<std::int32_t>(plan.batch_size), static_cast<std::int32_t>(plan.nbf), spins,
      state.diis_history, effective, state.d_diis_residual, state.d_active,
      state.d_diis_fock_history, state.d_diis_residual_history, state.d_diis_gram,
      state.d_diis_coefficients, state.d_diis_count, state.d_diis_head, effective, true,
      plan.cooperative_diis, partials, parallel_dots ? parts : 0);
  auto status = cudaPeekAtLastError();
  update.finish();
  if (status != cudaSuccess) return cuda_failure(status, "update CUDA DF DIIS proposal", detail);
  if (state.unrestricted)
    for (unsigned spin = 0; spin < spins; ++spin) {
      status = cudaMemcpy2DAsync(focks[spin], bytes, effective + spin * matrix, spins * bytes,
                                 bytes, plan.batch_size, cudaMemcpyDeviceToDevice, plan.stream);
      if (status != cudaSuccess)
        return cuda_failure(status, "unpack CUDA DF spin DIIS proposals", detail);
    }
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace generativeqc::scf::cuda_df
