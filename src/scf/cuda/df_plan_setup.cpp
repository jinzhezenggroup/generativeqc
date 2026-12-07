#include "scf/cuda/df_plan_setup.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "generated_df_coulomb_lowering.hpp"
#include "generativeqc/generativeqc.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_device_facts.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_lowering_profile.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/residency_df_cuda.cuh"
#include "runtime/resource_cuda.cuh"
#include "runtime/resource_ledger.hpp"
#include "scf/cuda/df_generated_tiles.hpp"
#include "scf/cuda/df_jk_kernels.hpp"
#include "scf/cuda/df_metric_kernels.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "scf/cuda/df_setup_internal.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#include "scf/cuda_df_index_limits.hpp"
#include "scf/df_exchange_policy.hpp"
#include "scf/df_fock_capacity.hpp"
#include "scf/df_projected_exchange_schedule.hpp"
#include "solver/cuda/symmetric_eigen_provider.hpp"
#include "solver/cuda/symmetric_eigen_workspace.hpp"

namespace generativeqc::scf {

std::optional<std::size_t> quote_cuda_df_metric_workspace(int device_id,
                                                          std::size_t naux) noexcept {
  if (!naux || naux > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    return std::nullopt;
  runtime::CudaDeviceScope device(device_id, std::nothrow);
  if (device.status() != cudaSuccess) return std::nullopt;
  namespace provider = ::generativeqc::solver::cuda;
  provider::PreparedSymmetricEigenHandles handles;
  if (handles.create() != 0 || handles.create_parameters() != 0) return std::nullopt;
  const provider::SymmetricEigenQueryRange range{1, 1, provider::Eigenvectors::values_and_vectors};
  provider::PreparedSymmetricEigenWorkspace quote;
  if (!provider::prepare_symmetric_eigen_workspace(
           handles.view(),
           {provider::SymmetricEigenFamily::xsyevd, static_cast<std::int64_t>(naux), &range, 1},
           nullptr, nullptr, quote)
           .success())
    return std::nullopt;
  return quote.required().device_bytes;
}

std::size_t prepared_df_fock_host_capacity(const df_source_capacity::Shape& orbital,
                                           const df_source_capacity::Shape& auxiliary,
                                           std::size_t fitted_device_cap) {
  using df_source_capacity::add;
  using df_source_capacity::mul;
  const auto source_host = df_source_capacity::prepared_host_bytes(orbital, auxiliary);
  // Include the setup arena and the independently retained Fock/derivative
  // basis snapshots. Keep the complete source packing envelope live instead
  // of guessing which parts survive source construction or late rebuilds.
  const auto basis = mul(4, add(orbital.system_bytes, auxiliary.system_bytes));
  const auto naux = auxiliary.public_aos;
  const auto metric = mul(sizeof(double), mul(naux, naux));
  const auto eigensolvers =
      add(df_eigen_workspace_allowance(orbital.public_aos), df_eigen_workspace_allowance(naux));
  const auto values = add(mul(2, metric), mul(naux, 4 * sizeof(double)));
  const auto owner = sizeof(CudaDensityFittingJkPlan) + 8 * sizeof(tensor::CudaVectorContraction) +
                     2 * sizeof(CudaDensityFittingMetricDiagnostic) + 4096;
  // The raw Hermite source, MD Coulomb install and streamed host panels each
  // get at most the value cap, which the complete fitted device cap bounds.
  const auto optional = mul(3, fitted_device_cap);
  return add(add(add(source_host, basis), add(eigensolvers, values)), add(owner, optional));
}

}  // namespace generativeqc::scf

namespace generativeqc::scf::cuda_df {
namespace eigen_provider = ::generativeqc::solver::cuda;
namespace {
/** Apply Q diag(lambda^-1/2) Q^T to one public raw panel in factor order.
 * Forming the explicit inverse root first loses weak-direction cancellation
 * when it subsequently contracts raw A. The two products below preserve the
 * same cutoff and eigensystem. Single packed full-rank owners keep the scaled
 * eigenprojection directly: their J/K auxiliary contraction is gauge-invariant
 * and their response view records the spectral basis. Other owners keep the
 * symmetric factor, borrowing already charged exchange scratch during setup.
 */
generativeqc_status whiten_factor_panel(CudaDensityFittingJkPlan& plan, std::size_t system,
                                        std::size_t pairs, const double* raw, double* output,
                                        const double* eigenvectors,
                                        const double* scaled_eigenvectors,
                                        const double* eigenvalues, std::string& detail) {
  const auto offset = system * plan.naux * plan.naux;
  if (plan.resident_cholesky_factors) {
    // In-place TRSM halves the dense whitening arithmetic. The immutable raw
    // panel and the retained factor have distinct lifetimes, so copy first.
    const auto error = cudaMemcpyAsync(output, raw, pairs * plan.naux * sizeof(double),
                                       cudaMemcpyDeviceToDevice, plan.stream);
    if (error != cudaSuccess) return cuda_failure(error, "stage DF Cholesky panel", detail);
    const auto status =
        runtime::cuda_trace::trace_call("resident_metric_triangular_solve", plan.stream, [&] {
          return scf_metric_lower_solve(plan, pairs, scaled_eigenvectors + offset, output, detail);
        });
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    runtime::cuda_trace::trace_counter("resident_whitening_cholesky_basis", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_panels", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_solves", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_flops",
                                       pairs * plan.naux * plan.naux);
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  auto* projected = plan.resident_spectral_factors ? output : plan.exchange_intermediate;
  auto status =
      runtime::cuda_trace::trace_call("resident_metric_eigen_projection", plan.stream, [&] {
        return scf_matrix_product_view(plan, true, false, plan.naux, pairs, plan.naux,
                                       eigenvectors + offset, plan.naux, raw, plan.naux, projected,
                                       plan.naux, 1.0, 0.0, "project raw CUDA DF metric factors",
                                       detail);
      });
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  if (plan.resident_spectral_factors) {
    launch_scale_metric_projection(plan.stream, plan.naux, pairs, eigenvalues + system * plan.naux,
                                   true, output);
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) return cuda_failure(error, "scale resident DF eigenfactors", detail);
    runtime::cuda_trace::trace_counter("resident_whitening_spectral_basis", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_panels", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_gemms", 1);
    runtime::cuda_trace::trace_counter("resident_whitening_factor_flops",
                                       2 * pairs * plan.naux * plan.naux);
    runtime::cuda_trace::trace_counter("resident_whitening_projection_elements", pairs * plan.naux);
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  status = runtime::cuda_trace::trace_call("resident_metric_scaled_rotation", plan.stream, [&] {
    return scf_matrix_product_view(plan, false, false, plan.naux, pairs, plan.naux,
                                   scaled_eigenvectors + offset, plan.naux,
                                   plan.exchange_intermediate, plan.naux, output, plan.naux, 1.0,
                                   0.0, "rotate scaled CUDA DF metric factors", detail);
  });
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  runtime::cuda_trace::trace_counter("resident_whitening_factor_panels", 1);
  runtime::cuda_trace::trace_counter("resident_whitening_factor_gemms", 2);
  runtime::cuda_trace::trace_counter("resident_whitening_factor_flops",
                                     4 * pairs * plan.naux * plan.naux);
  runtime::cuda_trace::trace_counter("resident_whitening_projection_elements", pairs * plan.naux);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Materialize a fixed-geometry source once, reusing bounded resident K staging.
 * Every raw (pair,P) is generated once and feeds ALL Q directly into retained
 * B. The explicit single-factor variant transforms each lower-pair panel
 * in bounded packed panels spanning lower rows, freeing raw scratch before
 * the next panel. Force response must
 * regenerate raw values from the immutable physical source in that variant.
 * The caller handles failure after the plan's stream is drained.
 */
generativeqc_status materialize_generated_tensor(CudaDensityFittingJkPlan& plan,
                                                 const double* inverse, const double* eigenvectors,
                                                 const double* scaled_eigenvectors,
                                                 const double* eigenvalues, std::string& detail) {
  runtime::cuda_trace::TraceOperation trace("resident_three_center_materialization", plan.stream,
                                            {plan.batch_size, plan.nbf, plan.naux, true, false});
  if (df_packed_pairs(plan.value_storage.pairs)) {
    // The packed source addresses the same contiguous lower-pair order as B.
    // Submit whole bounded panels across row boundaries, rather than launching
    // a separate source kernel for every AO row in each panel. Scratch capacity
    // and the factor-ordered metric transform remain unchanged.
    std::size_t generated_panels = 0;
    const auto pair_capacity = std::min(plan.projection_capacity, plan.panel_capacity) / plan.naux;
    if (!plan.packed_raw && !pair_capacity) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    if (!plan.packed_raw)
      runtime::cuda_trace::trace_counter("resident_single_staging_pair_capacity", pair_capacity);
    // Optional setup-only index scratch for exact zero-column compaction during
    // whitening on extended molecules (where distant orbital pairs produce exact
    // zero columns in raw A). Both exchange_contributions and exchange_intermediate
    // are idle during packed single-factor setup when Cholesky/spectral/truncated
    // whitening is used. Freed unconditionally before returning.
    struct ActiveColumnScratch {
      std::uint32_t* device{};
      std::size_t capacity{};
      ~ActiveColumnScratch() {
        if (device) (void)runtime::resource_cuda_free(device);
      }
    } active_scratch;
    const bool can_compact_whitening = !plan.packed_raw && !plan.resident_raw_coulomb &&
                                       !runtime::active_device_resource_ledger &&
                                       pair_capacity >= 256 && pair_capacity <= (1U << 24) &&
                                       plan.panel_capacity >= pair_capacity * plan.naux &&
                                       plan.exchange_contributions && plan.exchange_intermediate;
    if (can_compact_whitening) {
      bool host_oom = false;
      const auto alloc_err =
          runtime::resource_cuda_malloc(reinterpret_cast<void**>(&active_scratch.device),
                                        (pair_capacity + 1) * sizeof(std::uint32_t), &host_oom);
      if (alloc_err == cudaSuccess && active_scratch.device != nullptr) {
        active_scratch.capacity = pair_capacity;
      } else {
        active_scratch.device = nullptr;
        (void)cudaGetLastError();
      }
    }
    for (std::size_t system = 0; system < plan.batch_size; ++system) {
      auto* raw_owner = plan.resident_raw_coulomb ? plan.three_center : plan.packed_raw;
      auto* raw = raw_owner ? raw_owner + system * plan.stored_tensor_elements_per_system : nullptr;
      const auto source_tile = raw ? std::max(plan.nbf, pair_capacity) : pair_capacity;
      const bool compact_system =
          active_scratch.device != nullptr && !raw &&
          (plan.resident_cholesky_factors || plan.resident_spectral_factors ||
           !plan.metric_full_rank[system]);
      for (std::size_t pair = 0; pair < plan.stored_pair_count; pair += source_tile) {
        const auto count = std::min(source_tile, plan.stored_pair_count - pair);
        auto* panel = raw ? raw + pair * plan.naux : plan.auxiliary_tile_values;
        const auto status = generate_cuda_density_fitting_packed_raw_tile(
            plan.integral_source, system, pair, count, 0, plan.naux,
            reinterpret_cast<void*>(plan.stream), panel, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        ++generated_panels;
        if (raw) continue;
        const bool compressed = !plan.metric_full_rank[system] && plan.stored_naux < plan.naux;
        const auto output_naux = compressed ? plan.stored_naux : plan.naux;
        auto* output = plan.three_center + (system * plan.stored_pair_count + pair) * output_naux;
        const double* whiten_in = panel;
        double* whiten_out = output;
        std::size_t whiten_count = count;
        bool compacted = false;
        if (compact_system && count >= 256 && count <= active_scratch.capacity) {
          std::uint32_t* active_count_dev = active_scratch.device + active_scratch.capacity;
          auto err = cudaMemsetAsync(active_count_dev, 0, sizeof(std::uint32_t), plan.stream);
          if (err != cudaSuccess)
            return cuda_failure(err, "clear active whitening column count", detail);
          launch_find_nonzero_columns(plan.stream, plan.naux, count, panel, active_scratch.device,
                                      active_count_dev);
          err = cudaPeekAtLastError();
          if (err != cudaSuccess)
            return cuda_failure(err, "find nonzero whitening columns", detail);
          std::uint32_t active_count = 0;
          err = cudaMemcpyAsync(&active_count, active_count_dev, sizeof(std::uint32_t),
                                cudaMemcpyDeviceToHost, plan.stream);
          if (err == cudaSuccess) err = cudaStreamSynchronize(plan.stream);
          if (err != cudaSuccess)
            return cuda_failure(err, "read active whitening column count", detail);
          if (active_count == 0) {
            err = cudaMemsetAsync(output, 0, count * output_naux * sizeof(double), plan.stream);
            if (err != cudaSuccess)
              return cuda_failure(err, "zero empty whitened DF panel", detail);
            continue;
          }
          if (active_count < (count * 85) / 100) {
            launch_gather_columns(plan.stream, plan.naux, active_count, active_scratch.device,
                                  panel, plan.exchange_contributions);
            err = cudaPeekAtLastError();
            if (err != cudaSuccess) return cuda_failure(err, "gather active DF columns", detail);
            whiten_in = plan.exchange_contributions;
            whiten_out = plan.exchange_intermediate;
            whiten_count = active_count;
            compacted = true;
          }
        }
        const auto transform =
            plan.metric_full_rank[system]
                ? whiten_factor_panel(plan, system, whiten_count, whiten_in, whiten_out,
                                      eigenvectors, scaled_eigenvectors, eigenvalues, detail)
                : GENERATIVEQC_STATUS_SUCCESS;
        if (transform != GENERATIVEQC_STATUS_SUCCESS) return transform;
        if (!plan.metric_full_rank[system]) {
          const auto product =
              runtime::cuda_trace::trace_call("resident_metric_transform", plan.stream, [&] {
                if (compressed) {
                  // scaled_eigenvectors holds Q * scales with ascending eigenvalues;
                  // columns [naux - stored_naux, naux) are the exact retained
                  // Lambda_+^(-1/2) Q_+ modes. E_eff = (Q_+ Lambda_+^(-1/2))^T A
                  // satisfies E_eff^T E_eff == A^T M^+ A identically.
                  const auto drop = plan.naux - output_naux;
                  return scf_matrix_product_view(
                      plan, true, false, output_naux, whiten_count, plan.naux,
                      scaled_eigenvectors + (system * plan.naux + drop) * plan.naux, plan.naux,
                      whiten_in, plan.naux, whiten_out, output_naux, 1.0, 0.0,
                      "whiten compressed single packed DF values", detail);
                }
                return scf_matrix_product_view(
                    plan, false, false, plan.naux, whiten_count, plan.naux,
                    inverse + system * plan.naux * plan.naux, plan.naux, whiten_in, plan.naux,
                    whiten_out, plan.naux, 1.0, 0.0, "whiten single packed DF values", detail);
              });
          if (product != GENERATIVEQC_STATUS_SUCCESS) return product;
        }
        if (compacted) {
          auto err = cudaMemsetAsync(output, 0, count * output_naux * sizeof(double), plan.stream);
          if (err == cudaSuccess) {
            launch_scatter_columns(plan.stream, output_naux, whiten_count, active_scratch.device,
                                   whiten_out, output);
            err = cudaPeekAtLastError();
          }
          if (err != cudaSuccess) return cuda_failure(err, "scatter whitened DF columns", detail);
        }
      }
      if (!raw || plan.resident_raw_coulomb) continue;
      if (plan.metric_full_rank[system] && plan.panel_capacity >= plan.naux) {
        const auto tile = plan.panel_capacity / plan.naux;
        for (std::size_t pair = 0; pair < plan.stored_pair_count; pair += tile) {
          const auto count = std::min(tile, plan.stored_pair_count - pair);
          const auto status = whiten_factor_panel(
              plan, system, count, raw + pair * plan.naux,
              plan.three_center + system * plan.stored_tensor_elements_per_system +
                  pair * plan.naux,
              eigenvectors, scaled_eigenvectors, eigenvalues, detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        }
        continue;
      }
      const auto product =
          runtime::cuda_trace::trace_call("resident_metric_transform", plan.stream, [&] {
            return scf_matrix_product_view(
                plan, false, false, plan.naux, plan.stored_pair_count, plan.naux,
                inverse + system * plan.naux * plan.naux, plan.naux, raw, plan.naux,
                plan.three_center + system * plan.stored_tensor_elements_per_system, plan.naux, 1.0,
                0.0, "whiten packed CUDA DF values", detail);
          });
      if (product != GENERATIVEQC_STATUS_SUCCESS) return product;
    }
    plan.resident_raw_valid = plan.packed_raw != nullptr || plan.resident_raw_coulomb;
    runtime::cuda_trace::trace_counter("value_packed_pairs", plan.stored_pair_count);
    runtime::cuda_trace::trace_counter("packed_raw_generation_calls", generated_panels);
    runtime::cuda_trace::trace_counter(
        "resident_raw_bytes",
        plan.resident_raw_valid
            ? plan.batch_size * plan.stored_tensor_elements_per_system * sizeof(double)
            : 0);
    runtime::cuda_trace::trace_counter(
        "resident_transformed_bytes",
        plan.resident_raw_coulomb
            ? 0
            : plan.batch_size * plan.stored_tensor_elements_per_system * sizeof(double));
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  const auto capacity = plan.row_tile * plan.nbf * plan.auxiliary_tile;
  const auto pair_tile =
      std::min(plan.matrix_elements, std::max<std::size_t>(1, capacity / plan.naux));
  const bool retain_raw =
      plan.resident_exchange_enabled && plan.batch_size == 1 && plan.row_tile == plan.nbf &&
      plan.auxiliary_tile == plan.naux &&
      plan.nbf * plan.naux <= static_cast<std::size_t>(std::numeric_limits<int>::max());
  // Under retain_raw, capacity is exactly matrix_elements*naux, so both
  // whitening branches generate one complete pair-major tensor (system=0,
  // pair=0, begin=0). The gather converts that layout to A[Q,mu,nu]; bounded
  // panels must never use this full-tensor stride. Preserve discarded metric
  // directions as well: whitening B cannot recover them for the derivative.
  for (std::size_t system = 0; system < plan.batch_size; ++system) {
    for (std::size_t pair = 0; pair < plan.matrix_elements; pair += pair_tile) {
      const auto pairs = std::min(pair_tile, plan.matrix_elements - pair);
      if (plan.metric_full_rank[system] && capacity >= plan.naux) {
        // The existing pair cap fits all auxiliary directions in each of two
        // disjoint panels. Generate every raw pair once, then use both GEMMs;
        // the extra projection never amplifies integral-source work.
        auto status = generate_cuda_density_fitting_raw_tile(
            plan.integral_source, system, pair, pairs, 0, plan.naux, -1,
            reinterpret_cast<void*>(plan.stream), plan.auxiliary_tile_values, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        if (retain_raw) {
          launch_gather_auxiliary_tile_kernel(blocks_for(pairs * plan.naux), kThreads, 0,
                                              plan.stream, plan.matrix_elements, plan.naux, system,
                                              0, plan.naux, plan.auxiliary_tile_values,
                                              plan.exchange_contributions);
          const auto cuda_error = cudaGetLastError();
          if (cuda_error != cudaSuccess)
            return cuda_failure(cuda_error, "retain generated raw DF tensor", detail);
        }
        status = whiten_factor_panel(
            plan, system, pairs, plan.auxiliary_tile_values,
            plan.three_center + system * plan.tensor_elements_per_system + pair * plan.naux,
            eigenvectors, scaled_eigenvectors, eigenvalues, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        runtime::cuda_trace::trace_tile(system, pair, pairs, 0, plan.naux, -1, true);
        continue;
      }
      const auto raw_tile = std::min(plan.naux, capacity / pairs);
      for (std::size_t begin = 0; begin < plan.naux; begin += raw_tile) {
        const auto count = std::min(raw_tile, plan.naux - begin);
        const auto status = generate_cuda_density_fitting_raw_tile(
            plan.integral_source, system, pair, pairs, begin, count, -1,
            reinterpret_cast<void*>(plan.stream), plan.auxiliary_tile_values, detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        if (retain_raw) {
          launch_gather_auxiliary_tile_kernel(blocks_for(pairs * plan.naux), kThreads, 0,
                                              plan.stream, plan.matrix_elements, plan.naux, system,
                                              0, plan.naux, plan.auxiliary_tile_values,
                                              plan.exchange_contributions);
          const auto cuda_error = cudaGetLastError();
          if (cuda_error != cudaSuccess)
            return cuda_failure(cuda_error, "retain generated raw DF tensor", detail);
        }
        const auto product =
            runtime::cuda_trace::trace_call("resident_metric_transform", plan.stream, [&] {
              return scf_matrix_product_view(
                  plan, false, false, plan.naux, pairs, count,
                  inverse + system * plan.naux * plan.naux + begin * plan.naux, plan.naux,
                  plan.auxiliary_tile_values, count,
                  plan.three_center + system * plan.tensor_elements_per_system + pair * plan.naux,
                  plan.naux, 1.0, begin ? 1.0 : 0.0, "materialize generated CUDA DF tensor",
                  detail);
            });
        if (product != GENERATIVEQC_STATUS_SUCCESS) return product;
      }
      runtime::cuda_trace::trace_tile(system, pair, pairs, 0, plan.naux, -1, true);
    }
  }
  if (retain_raw) {
    plan.resident_raw_valid = true;
    runtime::cuda_trace::trace_counter("resident_raw_bytes",
                                       plan.tensor_elements_per_system * sizeof(double));
  }
  runtime::cuda_trace::trace_counter(
      "resident_transformed_bytes",
      plan.batch_size * plan.tensor_elements_per_system * sizeof(double));
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace

// Keep setup as one transaction: validate, allocate, factor, account, then
// publish. Error exits and final stream drain preserve the original lifetime.

generativeqc_status create_cuda_density_fitting_jk_plan_tiled_impl(
    int device_id, std::size_t batch_size, std::size_t nbf, std::size_t naux,
    const std::vector<double>& metrics, const std::vector<double>& three_center,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail, CudaDensityFittingIntegralSource* integral_source,
    bool retain_three_center, DfValueStorageOptions storage, std::size_t automatic_rhf_rank,
    std::optional<std::size_t> metric_workspace_cap) {
  runtime::df_progress::Scope preparation("df_plan_setup");
  runtime::df_progress::number("planner_ao_pair_tile", ao_pair_tile);
  runtime::df_progress::number("planner_auxiliary_tile", auxiliary_tile);
  // `integral_source` is transferred into this routine by the source-backed
  // wrapper.  Dispose of it on every pre-plan failure as well as failures
  // after `candidate` has taken ownership; this makes the transfer atomic
  // from the caller's perspective and prevents a double free in callers that
  // unconditionally clean up their local handle.
  const auto fail_before_plan = [&](generativeqc_status status) {
    destroy_cuda_density_fitting_integral_source(integral_source);
    return status;
  };
  detail.clear();
  diagnostics.clear();
  if (plan == nullptr) return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  if (integral_source != nullptr && !cuda_density_fitting_integral_source_matches(
                                        integral_source, device_id, batch_size, nbf, naux)) {
    detail = "CUDA DF source dimensions or device do not match the plan";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  *plan = nullptr;
  const bool packed = df_packed_pairs(storage.pairs);
  if ((storage.pairs != DfPairStorage::Dense && !packed) || storage.rank_capacity > nbf ||
      (!packed && storage.rank_capacity) ||
      (packed && (!integral_source || !retain_three_center)) ||
      (storage.metric_whitening != DfMetricWhitening::Automatic &&
       storage.metric_whitening != DfMetricWhitening::Spectral &&
       storage.metric_whitening != DfMetricWhitening::Cholesky)) {
    detail =
        "packed DF values require an explicit retained physical source and valid rank capacity";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  if (device_id < 0 || batch_size == 0 || nbf == 0 || naux == 0 || !(relative_threshold > 0.0) ||
      !(relative_threshold < 1.0) || batch_size > cuda_df_max_batch ||
      !cuda_df_ao_matrix_indexable(nbf) ||
      naux > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    detail = "CUDA DF plan dimensions or metric threshold are invalid";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }

  std::size_t matrix_elements = 0;
  std::size_t metric_elements = 0;
  std::size_t tensor_elements_per_system = 0;
  std::size_t all_matrix_elements = 0;
  std::size_t all_metric_elements = 0;
  std::size_t all_tensor_elements = 0;
  if (!checked_multiply(nbf, nbf, matrix_elements) ||
      !checked_multiply(naux, naux, metric_elements) ||
      !checked_multiply(matrix_elements, naux, tensor_elements_per_system) ||
      !checked_multiply(batch_size, matrix_elements, all_matrix_elements) ||
      !checked_multiply(batch_size, metric_elements, all_metric_elements) ||
      !checked_multiply(batch_size, tensor_elements_per_system, all_tensor_elements) ||
      metrics.size() != all_metric_elements || !finite_values(metrics) ||
      ((integral_source == nullptr) &&
       (three_center.size() != all_tensor_elements || !finite_values(three_center)))) {
    detail = "CUDA DF plan buffers have invalid dimensions or values";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  auxiliary_tile = auxiliary_tile == 0 ? std::min<std::size_t>(naux, 32) : auxiliary_tile;
  if (auxiliary_tile > naux ||
      auxiliary_tile > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    detail = "CUDA DF auxiliary tile is invalid";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  ao_pair_tile = ao_pair_tile == 0 ? matrix_elements : ao_pair_tile;
  if (ao_pair_tile > matrix_elements || ao_pair_tile == 0) {
    detail = "CUDA DF AO-pair tile is invalid";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  if (retain_three_center && (!integral_source || ao_pair_tile != matrix_elements)) {
    detail = "retained generated DF storage requires a source and complete AO rows";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }

  if (storage.coulomb_only_raw &&
      (!integral_source || !retain_three_center || automatic_rhf_rank || storage.rank_capacity ||
       storage.pairs != DfPairStorage::SymmetricLowerSingle)) {
    detail = "raw Coulomb storage requires a method-owned single packed source without K";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }

  std::size_t matrix_bytes = 0;
  std::size_t metric_bytes = 0;
  std::size_t tensor_bytes = 0;
  std::size_t auxiliary_bytes = 0;
  std::size_t tile_elements = 0;
  std::size_t tile_bytes = 0;
  // Explicit generated retention decouples B from contraction auxiliary width.
  // Compatibility partial dimensions still request regeneration/host staging.
  const bool streamed =
      !retain_three_center && (auxiliary_tile < naux || ao_pair_tile < matrix_elements);
  const std::size_t staged_row_tile =
      streamed ? std::min<std::size_t>(nbf, std::max<std::size_t>(1, ao_pair_tile / nbf)) : nbf;
  const bool complete_resident_layout =
      !streamed && ao_pair_tile == matrix_elements && auxiliary_tile == naux;
  std::size_t staged_pair_capacity = 0;
  std::size_t auxiliary_vector_elements = 0;
  std::size_t auxiliary_vector_bytes = 0;
  std::size_t solver_info_bytes = 0;
  if (!checked_bytes(all_matrix_elements, matrix_bytes) ||
      !checked_bytes(all_metric_elements, metric_bytes) ||
      !checked_bytes(all_tensor_elements, tensor_bytes) ||
      !checked_multiply(batch_size, naux, tile_elements) ||
      !checked_bytes(tile_elements, auxiliary_bytes) ||
      !checked_multiply(batch_size, naux, auxiliary_vector_elements) ||
      !checked_bytes(auxiliary_vector_elements, auxiliary_vector_bytes) ||
      !checked_multiply(batch_size, sizeof(int), solver_info_bytes) ||
      !checked_multiply(staged_row_tile, nbf, staged_pair_capacity) ||
      !checked_multiply(auxiliary_tile, staged_pair_capacity, tile_elements) ||
      !checked_bytes(tile_elements, tile_bytes)) {
    detail = "CUDA DF plan storage overflows size_t";
    return fail_before_plan(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  }

  DfPackedValueCapacity packed_capacity;
  std::size_t projection_bytes = tile_bytes;
  if (packed) {
    try {
      packed_capacity =
          df_packed_value_capacity(batch_size, nbf, naux, storage.rank_capacity, auxiliary_tile,
                                   df_retains_packed_raw(storage.pairs));
    } catch (const std::exception& error) {
      detail = error.what();
      return fail_before_plan(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    }
    tensor_bytes = packed_capacity.factor_bytes;
    if (!checked_bytes(packed_capacity.projection_elements, projection_bytes)) {
      detail = "packed DF projection byte capacity overflows size_t";
      return fail_before_plan(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    }
  }

  // Generic tensor/source callers cannot infer a reference from dimensions.
  // Even an authorized RHF hint cannot reserve for an ineligible layout. A
  // Resident generated plans need the complete raw/scratch lease. Streamed
  // plans may instead reserve a private source-first value projection; metric
  // rank and exact density provenance are checked later, before execution.
  const bool streamed_projection =
      streamed && integral_source &&
      df_projected_exchange_schedule(nbf, naux, automatic_rhf_rank, tile_elements,
                                     df_triangular_exchange_requested())
          .rows;
  if ((streamed && !streamed_projection) ||
      (integral_source && !packed && !complete_resident_layout && !streamed_projection) ||
      (packed && automatic_rhf_rank > storage.rank_capacity))
    automatic_rhf_rank = 0;
  const bool occupied_scf_reserved =
      df_occupied_exchange_requested(nbf, naux, batch_size, automatic_rhf_rank);
  const char* diis_policy = std::getenv("GENERATIVEQC_DF_DIIS_DOTS");
  if (diis_policy && std::strcmp(diis_policy, "auto") != 0 &&
      std::strcmp(diis_policy, "serial") != 0) {
    detail = "GENERATIVEQC_DF_DIIS_DOTS must be auto or serial";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  const char* resident_policy = std::getenv("GENERATIVEQC_DF_RESIDENT_EXCHANGE");
  if (resident_policy && std::strcmp(resident_policy, "auto") != 0 &&
      std::strcmp(resident_policy, "full") != 0 && std::strcmp(resident_policy, "flat") != 0 &&
      std::strcmp(resident_policy, "legacy") != 0) {
    detail = "GENERATIVEQC_DF_RESIDENT_EXCHANGE must be auto, full, flat or legacy";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  if (!df_packed_projection_policy_valid()) {
    detail = "GENERATIVEQC_DF_PACKED_PROJECTION must be auto, generated or blas";
    return fail_before_plan(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  cudaError_t cuda_error = cudaSetDevice(device_id);
  if (cuda_error != cudaSuccess) {
    return fail_before_plan(cuda_failure(cuda_error, "select CUDA DF device", detail));
  }
  runtime::CudaTargetInfo lowering_target;
  bool gram_library_capable = false;
  bool target_facts_queried = false;
  std::size_t unused_gram_chunk = 0;
  const bool gram_capability_needed =
      packed && generated::df_occupied_gram_compact_schedule(nbf, naux * storage.rank_capacity,
                                                             tile_elements, unused_gram_chunk);
  if (packed &&
      (gram_capability_needed ||
       (df_packed_projection_auto_requested() &&
        df_packed_projection_work_admitted(nbf, naux, storage.rank_capacity, tile_elements)))) {
    target_facts_queried = true;
    // Freeze a physical capability with this owner before any captured work.
    // Gram selection needs the same capability independently of an explicit
    // projection override, which must continue to control projection alone.
    // The shared facts owner retains the compatibility-provider property route.
    // Unknown throughput keeps generated work, without a second device cache.
    char device_name[256]{};
    cuda_error = runtime::cuda_device_facts(device_id, lowering_target, device_name);
    if (cuda_error == cudaSuccess) {
      constexpr runtime::CudaLoweringProfile gram_profile{true, {}};
      gram_library_capable =
          runtime::cuda_lowering_profile_rejection(gram_profile, lowering_target, {}).empty();
    }
    if (cuda_error == cudaErrorNotSupported || cuda_error == cudaErrorInvalidValue) {
      // Compatibility providers may omit this optional performance attribute.
      // Unknown capability keeps generated execution; other CUDA failures must
      // still propagate instead of being mistaken for a resource fallback.
      const auto pending = cudaGetLastError();
      if (pending != cudaSuccess && pending != cuda_error)
        return fail_before_plan(cuda_failure(pending, "query CUDA DF FP64 throughput", detail));
      lowering_target = {};
    } else if (cuda_error != cudaSuccess)
      return fail_before_plan(cuda_failure(cuda_error, "query CUDA DF FP64 throughput", detail));
  }
  auto* candidate = new (std::nothrow) CudaDensityFittingJkPlan{};
  if (candidate == nullptr) return fail_before_plan(GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  candidate->device_id = device_id;
  candidate->occupied_scf_reserved = occupied_scf_reserved;
  candidate->automatic_rhf_rank = automatic_rhf_rank;
  candidate->resident_exchange_enabled = df_resident_exchange_requested();
  candidate->packed_projection_blas = df_packed_projection_blas_requested();
  candidate->packed_projection_auto = df_packed_projection_auto_requested();
  candidate->lowering_target = lowering_target;
  candidate->occupied_gram_library_capable = gram_library_capable;
  candidate->triangular_exchange = df_triangular_exchange_requested();
  candidate->flat_dense_exchange = df_flat_dense_exchange_requested();
  candidate->cooperative_diis = df_cooperative_diis_requested();
  candidate->metric_relative_threshold = relative_threshold;
  candidate->batch_size = batch_size;
  candidate->nbf = nbf;
  candidate->naux = naux;
  candidate->stored_naux = naux;
  candidate->matrix_elements = matrix_elements;
  candidate->tensor_elements_per_system = tensor_elements_per_system;
  candidate->value_storage = storage;
  candidate->value_storage.compact_ks_rank_refused = nullptr;
  candidate->stored_pair_count = packed ? packed_capacity.pairs : matrix_elements;
  candidate->stored_tensor_elements_per_system =
      packed ? packed_capacity.tensor_per_system : tensor_elements_per_system;
  candidate->projection_capacity = packed ? packed_capacity.projection_elements : tile_elements;
  candidate->panel_capacity = tile_elements;
  candidate->auxiliary_tile = auxiliary_tile;
  candidate->ao_pair_tile = ao_pair_tile;
  candidate->row_tile = staged_row_tile;
  candidate->streamed = streamed;
  candidate->integral_source = integral_source;
  if (candidate->streamed && integral_source == nullptr) {
    try {
      candidate->streamed_raw_three_center = three_center;
    } catch (const std::bad_alloc&) {
      return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    }
  }

  cuda_error = cudaStreamCreateWithFlags(&candidate->stream, cudaStreamNonBlocking);
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate, cuda_failure(cuda_error, "create CUDA DF stream", detail));
  }
  auto provider_status = prepare_df_blas(*candidate, detail);
  if (provider_status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, provider_status);
  if (!candidate->streamed || integral_source != nullptr) {
    try {
      if (!candidate->streamed) {
        // Packed panels serialize systems through one existing pair scratch
        // vector. Dense tensors retain their original true batched contraction.
        candidate->charge_contraction =
            packed
                ? coulomb_lowering::packed_charge(1, nbf, naux, candidate->blas, candidate->stream)
                : coulomb_lowering::dense_charge(batch_size, nbf, naux, candidate->blas,
                                                 candidate->stream);
        candidate->coulomb_contraction =
            packed
                ? coulomb_lowering::packed_coulomb(1, nbf, naux, candidate->blas, candidate->stream)
                : coulomb_lowering::dense_coulomb(batch_size, nbf, naux, candidate->blas,
                                                  candidate->stream);
      }
      if (candidate->streamed || storage.coulomb_only_raw) {
        candidate->metric_project =
            coulomb_lowering::metric_project(naux, naux, candidate->blas, candidate->stream);
        candidate->metric_rotate =
            coulomb_lowering::metric_rotate(naux, naux, candidate->blas, candidate->stream);
        const std::array<std::size_t, 2> panels{auxiliary_tile, naux % auxiliary_tile};
        for (std::size_t i = 0; i != panels.size(); ++i) {
          if (!panels[i]) continue;
          candidate->metric_charge[i] =
              coulomb_lowering::metric_charge(naux, panels[i], candidate->blas, candidate->stream);
          candidate->metric_potential[i] = coulomb_lowering::metric_potential(
              naux, panels[i], candidate->blas, candidate->stream);
        }
      }
    } catch (const Error& error) {
      detail = error.what();
      return fail_plan(candidate, error.status());
    } catch (const std::bad_alloc&) {
      detail = "allocate Coulomb lowering metadata";
      return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    } catch (const std::exception& error) {
      detail = error.what();
      return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    }
  }
  cusolverStatus_t solver_status = static_cast<cusolverStatus_t>(candidate->eigen_handles.create());
  if (solver_status == CUSOLVER_STATUS_SUCCESS) {
    solver_status =
        static_cast<cusolverStatus_t>(candidate->eigen_handles.bind_stream(candidate->stream));
  }
  if (solver_status == CUSOLVER_STATUS_SUCCESS) {
    solver_status = static_cast<cusolverStatus_t>(candidate->eigen_handles.create_parameters());
  }
  if (solver_status != CUSOLVER_STATUS_SUCCESS) {
    return fail_plan(candidate,
                     solver_failure(solver_status, "initialize CUDA DF cuSOLVER", detail));
  }

  auto allocate_permanent = [&](double** pointer, std::size_t bytes, const char* description) {
    return allocate_device(reinterpret_cast<void**>(pointer), bytes, description, detail);
  };
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  // Defer candidate->three_center allocation until after the metric eigensolve
  // so rank-deficient packed tensors allocate only stored_naux = effective_rank
  // and eligible streamed rank-deficient source plans can promote to compressed
  // resident packed storage without first reserving full-rank space.
  if (status == GENERATIVEQC_STATUS_SUCCESS && df_retains_packed_raw(storage.pairs)) {
    status = allocate_permanent(&candidate->packed_raw, tensor_bytes,
                                "allocate immutable packed raw CUDA DF tensor");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->primary_density, matrix_bytes,
                                "allocate primary CUDA DF density");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->secondary_density, matrix_bytes,
                                "allocate secondary CUDA DF density");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->total_density, matrix_bytes,
                                "allocate total CUDA DF density");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->auxiliary_density, auxiliary_bytes,
                                "allocate CUDA DF auxiliary density");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status =
        allocate_permanent(&candidate->coulomb, matrix_bytes, "allocate CUDA DF Coulomb matrices");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->alpha_exchange, matrix_bytes,
                                "allocate CUDA DF alpha exchange matrices");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->beta_exchange, matrix_bytes,
                                "allocate CUDA DF beta exchange matrices");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->auxiliary_tile_values, projection_bytes,
                                "allocate CUDA DF auxiliary tile");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->exchange_intermediate, tile_bytes,
                                "allocate CUDA DF exchange intermediate");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->exchange_contributions, tile_bytes,
                                "allocate CUDA DF exchange contributions");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS && candidate->streamed) {
    status = allocate_permanent(&candidate->exchange_tile_output, tile_bytes,
                                "allocate CUDA DF exchange tile output");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_permanent(&candidate->exchange_density_column_major, matrix_bytes,
                                "allocate CUDA DF exchange density transpose");
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);

  SetupBuffers setup;
  auto allocate_setup = [&](void** pointer, std::size_t bytes, const char* description) {
    return allocate_device(pointer, bytes, description, detail);
  };
  status = allocate_setup(reinterpret_cast<void**>(&setup.metrics), metric_bytes,
                          "allocate CUDA DF metric eigensystem");
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.eigenvalues), auxiliary_vector_bytes,
                            "allocate CUDA DF metric eigenvalues");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.scales), auxiliary_vector_bytes,
                            "allocate CUDA DF metric eigenvalue scales");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.scaled_eigenvectors), metric_bytes,
                            "allocate scaled CUDA DF metric eigenvectors");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.inverse_square_roots), metric_bytes,
                            "allocate CUDA DF metric inverse square roots");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS && !candidate->streamed &&
      !candidate->integral_source) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.raw_three_center), tensor_bytes,
                            "allocate raw CUDA DF three-center tensor");
  }
  if (status == GENERATIVEQC_STATUS_SUCCESS) {
    status = allocate_setup(reinterpret_cast<void**>(&setup.solver_info), solver_info_bytes,
                            "allocate CUDA DF solver status");
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);

  runtime::ResidencyExecution metric_observation(runtime::df_metric_owner);
  cuda_error = runtime::df_metric_memcpy_async(
      metric_observation, runtime::df_metric_input_site, runtime::df_metric_input_payload,
      setup.metrics, metrics.data(), metric_bytes, cudaMemcpyHostToDevice, candidate->stream);
  if (cuda_error == cudaSuccess && !candidate->streamed && !candidate->integral_source) {
    cuda_error = cudaMemcpyAsync(setup.raw_three_center, three_center.data(), tensor_bytes,
                                 cudaMemcpyHostToDevice, candidate->stream);
  }
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate, cuda_failure(cuda_error, "upload CUDA DF setup tensors", detail));
  }
  const dim3 symmetric_threads(16, 16, 1);
  const dim3 symmetric_blocks(
      static_cast<unsigned>((naux + symmetric_threads.x - 1) / symmetric_threads.x),
      static_cast<unsigned>((naux + symmetric_threads.y - 1) / symmetric_threads.y),
      static_cast<unsigned>(batch_size));
  launch_symmetrize_metrics_kernel(symmetric_blocks, symmetric_threads, 0, candidate->stream, naux,
                                   setup.metrics);
  cuda_error = cudaPeekAtLastError();
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate, cuda_failure(cuda_error, "symmetrize CUDA DF metrics", detail));
  }

  runtime::df_progress::Scope metric_progress("metric_factorization");
  runtime::df_progress::label("provider", "cusolverDnXsyevd");
  const eigen_provider::SymmetricEigenQueryRange metric_range{
      1, 1, eigen_provider::Eigenvectors::values_and_vectors};
  eigen_provider::PreparedSymmetricEigenWorkspace prepared;
  const auto queried = eigen_provider::prepare_symmetric_eigen_workspace(
      candidate->eigen_handles.view(),
      {eigen_provider::SymmetricEigenFamily::xsyevd, static_cast<std::int64_t>(naux), &metric_range,
       1},
      setup.metrics, setup.eigenvalues, prepared);
  if (!queried.success()) {
    return fail_plan(
        candidate,
        solver_failure(queried.error == eigen_provider::EigenWorkspaceError::provider_failure
                           ? static_cast<cusolverStatus_t>(queried.provider_status)
                           : CUSOLVER_STATUS_INTERNAL_ERROR,
                       "size CUDA DF metric eigensolver", detail));
  }
  const auto solver_device_workspace_bytes = prepared.required().device_bytes;
  const auto solver_host_workspace_bytes = prepared.required().host_bytes;
  // The metric workspace is shared across the serial solves. Size both of
  // its caller-owned buffers before committing either allocation.
  const auto solver_allowance = df_eigen_workspace_allowance(naux);
  if (prepared.admit({std::min(metric_workspace_cap.value_or(solver_allowance), solver_allowance),
                      solver_allowance}) != eigen_provider::EigenWorkspaceAdmission::accepted) {
    detail = "CUDA DF metric eigensolver exceeds its host/device workspace allowance";
    return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  }
  if (solver_device_workspace_bytes != 0) {
    status = allocate_setup(&setup.solver_workspace, solver_device_workspace_bytes,
                            "allocate CUDA DF metric solver workspace");
    if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);
  }
  try {
    setup.solver_host_workspace.resize(solver_host_workspace_bytes);
  } catch (const std::bad_alloc&) {
    detail = "host allocation for CUDA DF metric solver workspace failed";
    return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  }
  eigen_provider::SymmetricEigenWorkspaceBinding binding;
  if (!eigen_provider::bind_symmetric_eigen_workspace(
          {candidate->eigen_handles.view().solver, candidate->eigen_handles.view().parameters,
           nullptr, setup.solver_workspace, solver_device_workspace_bytes,
           setup.solver_host_workspace.empty() ? nullptr : setup.solver_host_workspace.data(),
           solver_host_workspace_bytes},
          prepared.required(), eigen_provider::SymmetricEigenFamily::xsyevd,
          eigen_provider::JacobiWorkspaceExtent::queried_elements, binding)) {
    detail = "invalid CUDA DF metric eigensolver workspace binding";
    return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  }
  for (std::size_t system = 0; system < batch_size; ++system) {
    solver_status = static_cast<cusolverStatus_t>(eigen_provider::launch_symmetric_eigen(
        binding.resources, eigen_provider::SymmetricEigenFamily::xsyevd,
        {static_cast<std::int64_t>(naux), 1, eigen_provider::Eigenvectors::values_and_vectors},
        setup.metrics + system * metric_elements, setup.eigenvalues + system * naux,
        setup.solver_info + system, 0));
    if (solver_status != CUSOLVER_STATUS_SUCCESS) {
      return fail_plan(candidate,
                       solver_failure(solver_status, "diagonalize CUDA DF metric", detail));
    }
  }

  std::vector<double> eigenvalues;
  std::vector<double> scales;
  std::vector<int> solver_info;
  try {
    eigenvalues.resize(batch_size * naux);
    scales.assign(batch_size * naux, 0.0);
    solver_info.resize(batch_size);
    diagnostics.resize(batch_size);
    candidate->metric_response_valid.assign(batch_size, 1);
    candidate->metric_full_rank.assign(batch_size, 0);
    candidate->metric_effective_rank.assign(batch_size, 0);
  } catch (const std::bad_alloc&) {
    detail = "host allocation for CUDA DF metric diagnostics failed";
    return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
  }
  const auto eigenvalue_instance =
      metric_observation.generation() ? runtime::next_residency_boundary_generation() : 0;
  const auto scales_instance =
      metric_observation.generation() ? runtime::next_residency_boundary_generation() : 0;
  cuda_error = runtime::df_metric_memcpy_async(
      metric_observation, runtime::df_metric_eigenvalues_site,
      runtime::df_metric_eigenvalues_payload, eigenvalues.data(), setup.eigenvalues,
      eigenvalues.size() * sizeof(double), cudaMemcpyDeviceToHost, candidate->stream,
      eigenvalue_instance);
  if (cuda_error == cudaSuccess) {
    cuda_error = runtime::df_metric_memcpy_async(
        metric_observation, runtime::df_metric_status_site, runtime::df_metric_status_payload,
        solver_info.data(), setup.solver_info, solver_info.size() * sizeof(int),
        cudaMemcpyDeviceToHost, candidate->stream);
  }
  if (cuda_error == cudaSuccess) {
    cuda_error =
        runtime::residency_stream_synchronize(metric_observation, runtime::ResidencyRole::prepare,
                                              runtime::df_metric_fence_site, candidate->stream);
  }
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate,
                     cuda_failure(cuda_error, "read CUDA DF metric eigensystem", detail));
  }
  runtime::ResidencyBoundary scale_transform(
      metric_observation, runtime::residency_host_transform, runtime::ResidencyRole::prepare,
      runtime::df_metric_transform_site, runtime::df_metric_scales_payload,
      runtime::ResidencyDirection::none, scales.size() * sizeof(double), scales_instance,
      eigenvalue_instance);
  for (std::size_t system = 0; system < batch_size; ++system) {
    if (solver_info[system] != 0) {
      detail = "CUDA DF metric eigensolver did not converge for system " + std::to_string(system);
      scale_transform.finish(cudaErrorUnknown);
      return fail_plan(candidate, GENERATIVEQC_STATUS_CUDA_ERROR);
    }
    const std::size_t offset = system * naux;
    const double largest = eigenvalues[offset + naux - 1];
    if (!(largest > 0.0) || !std::isfinite(largest)) {
      detail =
          "CUDA DF metric has no finite positive eigenspace for system " + std::to_string(system);
      scale_transform.finish(cudaErrorUnknown);
      return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    }
    auto& diagnostic = diagnostics[system];
    diagnostic.system_index = system;
    diagnostic.solver_device_workspace_bytes = solver_device_workspace_bytes;
    diagnostic.solver_host_workspace_bytes = solver_host_workspace_bytes;
    diagnostic.absolute_threshold = relative_threshold * largest;
    double smallest_retained = largest;
    for (std::size_t item = 0; item < naux; ++item) {
      const double value = eigenvalues[offset + item];
      if (!std::isfinite(value)) {
        detail = "CUDA DF metric eigensolver returned a non-finite eigenvalue";
        scale_transform.finish(cudaErrorUnknown);
        return fail_plan(candidate, GENERATIVEQC_STATUS_CUDA_ERROR);
      }
      if (std::abs(value - diagnostic.absolute_threshold) <=
          128 * std::numeric_limits<double>::epsilon() * largest)
        candidate->metric_response_valid[system] = 0;
      if (value <= diagnostic.absolute_threshold) continue;
      scales[offset + item] = 1.0 / std::sqrt(value);
      ++diagnostic.effective_rank;
      smallest_retained = std::min(smallest_retained, value);
    }
    if (diagnostic.effective_rank == 0) {
      detail = "CUDA DF metric threshold removed every auxiliary direction";
      scale_transform.finish(cudaErrorUnknown);
      return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    }
    candidate->metric_full_rank[system] = diagnostic.effective_rank == naux;
    candidate->metric_effective_rank[system] = diagnostic.effective_rank;
    diagnostic.response_valid = candidate->metric_response_valid[system] != 0;
    diagnostic.condition_number = largest / smallest_retained;
    if (metric_progress.enabled()) {
      runtime::df_progress::number("diagnostic_metric_naux", naux);
      runtime::df_progress::number("diagnostic_metric_rank", diagnostic.effective_rank);
      runtime::df_progress::number("diagnostic_metric_full_rank",
                                   candidate->metric_full_rank[system]);
      runtime::df_progress::number("diagnostic_metric_response_valid", diagnostic.response_valid);
      runtime::df_progress::number("diagnostic_metric_storage",
                                   static_cast<unsigned>(storage.pairs));
      runtime::df_progress::number(
          "diagnostic_metric_erf_owner",
          cuda_density_fitting_integral_source_range_omega(candidate->integral_source) > 0.0);
    }
  }

  scale_transform.finish(cudaSuccess);
  if (storage.stationary_response_refused &&
      std::any_of(candidate->metric_response_valid.begin(), candidate->metric_response_valid.end(),
                  [](auto valid) { return valid == 0; })) {
    *storage.stationary_response_refused = true;
    detail = "fitted metric refused stationary response before value preparation";
    return fail_plan(candidate, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  }
  if (storage.compact_ks_rank_refused &&
      (batch_size != 1 || !compact_ks_packing_rank_admitted(storage.compact_ks_packed_rank,
                                                            diagnostics[0].response_valid,
                                                            candidate->metric_full_rank[0] != 0))) {
    *storage.compact_ks_rank_refused = true;
    detail = "compact KS packed metric rank or response did not qualify";
    return fail_plan(candidate, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  }

  // Keep raw A only after the unchanged metric cutoff has proved full rank.
  // The factor-first vector solve borrows existing K panel scratch. A rank or
  // capacity refusal keeps the ordinary fitted representation in the same slot.
  candidate->resident_raw_coulomb =
      storage.coulomb_only_raw && tile_elements >= naux &&
      std::all_of(candidate->metric_full_rank.begin(), candidate->metric_full_rank.end(),
                  [](auto full_rank) { return full_rank != 0; });

  // A plan-wide gauge avoids ambiguous mixed-rank batched leases. The other
  // storage modes retain their existing public/borrowed raw representations.
  candidate->resident_spectral_factors =
      !candidate->streamed && !candidate->resident_raw_coulomb &&
      candidate->value_storage.pairs == DfPairStorage::SymmetricLowerSingle &&
      std::all_of(candidate->metric_full_rank.begin(), candidate->metric_full_rank.end(),
                  [](auto full_rank) { return full_rank != 0; });

  // Single packed rank-deficient source owners (e.g. long-range erf(omega*r)/r
  // metrics where ~45-55% of high-frequency auxiliary modes fall below cutoff)
  // store only the exact retained eigenmodes E_eff = Lambda_+^(-1/2) Q_+^T A
  // of height stored_naux = effective_rank. E_eff^T E_eff == A^T M^+ A
  // identically, cutting SCF setup and J/K work/bandwidth ~2x with zero
  // approximation. Force response never borrows three_center when
  // !metric_full_rank and retains its full-space spectral pseudoinverse VJP.
  const auto refresh_packed_target_facts = [&]() {
    if (target_facts_queried) return;
    char device_name[256]{};
    runtime::CudaTargetInfo target_info;
    if (runtime::cuda_device_facts(device_id, target_info, device_name) == cudaSuccess) {
      candidate->lowering_target = target_info;
      constexpr runtime::CudaLoweringProfile gram_profile{true, {}};
      candidate->occupied_gram_library_capable =
          runtime::cuda_lowering_profile_rejection(gram_profile, target_info, {}).empty();
      target_facts_queried = true;
    } else {
      (void)cudaGetLastError();
    }
  };
  const bool compressed_rank_deficient_packed =
      !candidate->streamed && !candidate->resident_raw_coulomb &&
      candidate->integral_source != nullptr && batch_size == 1 &&
      candidate->value_storage.pairs == DfPairStorage::SymmetricLowerSingle &&
      !candidate->metric_full_rank[0] && candidate->metric_effective_rank[0] > 0 &&
      candidate->metric_effective_rank[0] < naux;
  if (compressed_rank_deficient_packed) {
    candidate->stored_naux = candidate->metric_effective_rank[0];
    candidate->stored_tensor_elements_per_system =
        candidate->stored_pair_count * candidate->stored_naux;
    candidate->auxiliary_tile = std::min(candidate->auxiliary_tile, candidate->stored_naux);
    auxiliary_tile = candidate->auxiliary_tile;
    tensor_bytes = batch_size * candidate->stored_tensor_elements_per_system * sizeof(double);
    refresh_packed_target_facts();
    try {
      candidate->charge_contraction = coulomb_lowering::packed_charge(
          1, nbf, candidate->stored_naux, candidate->blas, candidate->stream);
      candidate->coulomb_contraction = coulomb_lowering::packed_coulomb(
          1, nbf, candidate->stored_naux, candidate->blas, candidate->stream);
    } catch (const Error& error) {
      detail = error.what();
      return fail_plan(candidate, error.status());
    } catch (const std::bad_alloc&) {
      detail = "allocate compressed Coulomb lowering metadata";
      return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
    } catch (const std::exception& error) {
      detail = error.what();
      return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    }
  } else if (storage.allow_compressed_promotion && candidate->streamed &&
             candidate->integral_source != nullptr && batch_size == 1 &&
             !candidate->metric_full_rank[0] && candidate->metric_effective_rank[0] > 0 &&
             candidate->metric_effective_rank[0] < naux &&
             !runtime::active_device_resource_ledger) {
    // A rank-deficient generated source (e.g. long-range erf(omega*r)/r on
    // ~100-atom diffuse systems) may miss full-rank residency yet fit cleanly
    // in VRAM once compressed to stored_naux = metric_effective_rank. Promote
    // only when explicitly authorized for an automatic unconstrained plan,
    // free VRAM leaves comfortable headroom for KS/XC and response workspaces,
    // and existing panel/projection scratch satisfies resident tile invariants.
    const auto tile_capacity = std::min(candidate->projection_capacity, candidate->panel_capacity);
    const std::size_t compressed_pairs = (nbf * (nbf + 1)) / 2;
    const std::size_t compressed_naux = candidate->metric_effective_rank[0];
    std::size_t compressed_elements = 0;
    std::size_t compressed_bytes = 0;
    if (tile_capacity >= naux && tile_capacity >= matrix_elements &&
        checked_multiply(compressed_pairs, compressed_naux, compressed_elements) &&
        checked_bytes(compressed_elements, compressed_bytes)) {
      std::size_t free_bytes = 0;
      std::size_t total_bytes = 0;
      constexpr std::size_t kPromotionHeadroomBytes = std::size_t{2048} << 20;
      const std::size_t headroom_bytes =
          std::max(kPromotionHeadroomBytes, storage.compressed_promotion_headroom_bytes);
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
          free_bytes >= headroom_bytes && compressed_bytes <= free_bytes - headroom_bytes) {
        double* promoted_three_center = nullptr;
        bool host_oom = false;
        const auto alloc_err = runtime::resource_cuda_malloc(
            reinterpret_cast<void**>(&promoted_three_center), compressed_bytes, &host_oom);
        if (alloc_err == cudaSuccess && promoted_three_center != nullptr) {
          if (candidate->exchange_tile_output != nullptr) {
            runtime::resource_cuda_free(candidate->exchange_tile_output);
            candidate->exchange_tile_output = nullptr;
          }
          candidate->metric_project.reset();
          candidate->metric_rotate.reset();
          for (auto& binding : candidate->metric_charge) binding.reset();
          for (auto& binding : candidate->metric_potential) binding.reset();
          candidate->three_center = promoted_three_center;
          candidate->streamed = false;
          candidate->value_storage.pairs = DfPairStorage::SymmetricLowerSingle;
          storage.pairs = DfPairStorage::SymmetricLowerSingle;
          candidate->stored_pair_count = compressed_pairs;
          candidate->stored_naux = compressed_naux;
          candidate->stored_tensor_elements_per_system = compressed_elements;
          candidate->row_tile = nbf;
          candidate->ao_pair_tile = matrix_elements;
          candidate->auxiliary_tile = std::min(compressed_naux, tile_capacity / matrix_elements);
          auxiliary_tile = candidate->auxiliary_tile;
          tensor_bytes = compressed_bytes;
          refresh_packed_target_facts();
          try {
            candidate->charge_contraction = coulomb_lowering::packed_charge(
                1, nbf, candidate->stored_naux, candidate->blas, candidate->stream);
            candidate->coulomb_contraction = coulomb_lowering::packed_coulomb(
                1, nbf, candidate->stored_naux, candidate->blas, candidate->stream);
          } catch (const Error& error) {
            detail = error.what();
            return fail_plan(candidate, error.status());
          } catch (const std::bad_alloc&) {
            detail = "allocate promoted Coulomb lowering metadata";
            return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
          } catch (const std::exception& error) {
            detail = error.what();
            return fail_plan(candidate, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
          }
        } else if (alloc_err == cudaErrorMemoryAllocation && !host_oom) {
          // Fragmentation or concurrent allocation race: keep streamed mode.
          (void)cudaGetLastError();
        } else {
          return fail_plan(candidate,
                           cuda_failure(alloc_err, "promote compressed CUDA DF tensor", detail));
        }
      }
    }
  }
  if (!candidate->streamed && candidate->three_center == nullptr) {
    status = allocate_permanent(&candidate->three_center, tensor_bytes,
                                "allocate transformed CUDA DF tensor");
    if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);
  }

  cuda_error = runtime::df_metric_memcpy_async(
      metric_observation, runtime::df_metric_scales_site, runtime::df_metric_scales_payload,
      setup.scales, scales.data(), scales.size() * sizeof(double), cudaMemcpyHostToDevice,
      candidate->stream, 0, scales_instance);
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate, cuda_failure(cuda_error, "upload CUDA DF metric scales", detail));
  }
  launch_scale_eigenvectors_kernel(blocks_for(all_metric_elements), kThreads, 0, candidate->stream,
                                   all_metric_elements, naux, setup.metrics, setup.scales,
                                   setup.scaled_eigenvectors);
  cuda_error = cudaPeekAtLastError();
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate,
                     cuda_failure(cuda_error, "scale CUDA DF metric eigenvectors", detail));
  }

  const auto metric_product =
      scf_matrix_product_batched_view(*candidate,
                                      {{setup.scaled_eigenvectors, naux, metric_elements},
                                       {setup.metrics, naux, metric_elements},
                                       {setup.inverse_square_roots, naux, metric_elements},
                                       naux,
                                       naux,
                                       naux,
                                       batch_size,
                                       false,
                                       true},
                                      "construct CUDA DF metric inverse square root", detail);
  if (metric_product != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, metric_product);
  // Single packed, full rank, and sufficient existing setup/response staging.
  // Large auxiliary dimensions amortize the extra factorization and inverse
  // across many raw panels. This typed selection is immutable for the owner;
  // native controls can retain spectral whitening without ambient cache state.
  // Preserve the spectral policy if Cholesky reports
  // nonpositive definiteness; no partially factored matrix may be published.
  const bool cholesky_requested =
      storage.metric_whitening == DfMetricWhitening::Cholesky ||
      (storage.metric_whitening == DfMetricWhitening::Automatic && naux >= 1024);
  if (cholesky_requested && candidate->resident_spectral_factors && batch_size == 1 &&
      candidate->panel_capacity >= metric_elements) {
    cuda_error = cudaMemcpyAsync(setup.scaled_eigenvectors, metrics.data(), metric_bytes,
                                 cudaMemcpyHostToDevice, candidate->stream);
    if (cuda_error != cudaSuccess)
      return fail_plan(candidate, cuda_failure(cuda_error, "upload Cholesky metric", detail));
    launch_symmetrize_metrics_kernel(symmetric_blocks, symmetric_threads, 0, candidate->stream,
                                     naux, setup.scaled_eigenvectors);
    bool admitted = false;
    status =
        scf_metric_cholesky(*candidate, setup.scaled_eigenvectors, setup.solver_workspace,
                            solver_device_workspace_bytes, setup.solver_info, admitted, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);
    int factor_info = -1;
    if (admitted) {
      cuda_error = cudaMemcpyAsync(&factor_info, setup.solver_info, sizeof(int),
                                   cudaMemcpyDeviceToHost, candidate->stream);
      if (cuda_error == cudaSuccess) cuda_error = cudaStreamSynchronize(candidate->stream);
      if (cuda_error != cudaSuccess)
        return fail_plan(candidate, cuda_failure(cuda_error, "read Cholesky status", detail));
      if (factor_info < 0) {
        detail = "invalid CUDA DF metric Cholesky argument";
        return fail_plan(candidate, GENERATIVEQC_STATUS_CUDA_ERROR);
      }
    }
    candidate->resident_cholesky_factors = admitted && factor_info == 0;
    if (candidate->resident_cholesky_factors) candidate->resident_spectral_factors = false;
    runtime::df_progress::number("metric_cholesky_admitted", candidate->resident_cholesky_factors);
    if (metric_progress.enabled())
      runtime::df_progress::label("metric_condition_number",
                                  std::to_string(diagnostics[0].condition_number).c_str());
    // Spectral single-packed whitening uses Q and lambda directly, so a
    // declined factorization does not require restoring the now-dead scaled Q slot.
  }
  if (metric_progress.enabled()) {
    // The journal needs a completed boundary before raw generation starts.
    // The ordinary, unprofiled path retains its existing stream ordering.
    cuda_error = cudaStreamSynchronize(candidate->stream);
    if (cuda_error != cudaSuccess)
      return fail_plan(candidate, cuda_failure(cuda_error, "trace metric completion", detail));
  }
  metric_progress.finish("stream_complete");
  if (!candidate->streamed && candidate->integral_source) {
    status = materialize_generated_tensor(*candidate, setup.inverse_square_roots, setup.metrics,
                                          setup.scaled_eigenvectors, setup.eigenvalues, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);
  } else if (candidate->streamed) {
    if (!candidate->integral_source) {
      try {
        candidate->streamed_inverse_square_roots.resize(batch_size * metric_elements);
      } catch (const std::bad_alloc&) {
        detail = "host allocation for streamed CUDA DF metric inverse failed";
        return fail_plan(candidate, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      }
      cuda_error = cudaMemcpyAsync(candidate->streamed_inverse_square_roots.data(),
                                   setup.inverse_square_roots,
                                   candidate->streamed_inverse_square_roots.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, candidate->stream);
      if (cuda_error != cudaSuccess) {
        return fail_plan(candidate,
                         cuda_failure(cuda_error, "read streamed CUDA DF metric inverse", detail));
      }
    }
  } else {
    // End the trace (and its pending stream reads) before failure destroys
    // the plan's stream and allocations.
    const auto materialization_status = [&]() -> generativeqc_status {
      runtime::cuda_trace::TraceOperation trace("resident_three_center_materialization",
                                                candidate->stream,
                                                {batch_size, nbf, naux, false, false});
      for (std::size_t system = 0; system < batch_size; ++system) {
        if (candidate->metric_full_rank[system]) {
          status = whiten_factor_panel(
              *candidate, system, matrix_elements,
              setup.raw_three_center + system * tensor_elements_per_system,
              candidate->three_center + system * tensor_elements_per_system, setup.metrics,
              setup.scaled_eigenvectors, setup.eigenvalues, detail);
          if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        } else {
          // Preserve the original truncated-space preparation and its response.
          const auto product = scf_matrix_product_view(
              *candidate, false, false, naux, matrix_elements, naux,
              setup.inverse_square_roots + system * metric_elements, naux,
              setup.raw_three_center + system * tensor_elements_per_system, naux,
              candidate->three_center + system * tensor_elements_per_system, naux, 1.0, 0.0,
              "transform CUDA DF three-center tensor", detail);
          if (product != GENERATIVEQC_STATUS_SUCCESS) return product;
        }
      }
      if (candidate->resident_exchange_enabled && batch_size == 1 && candidate->row_tile == nbf &&
          auxiliary_tile == naux &&
          nbf * naux <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        // The resident exchange contractions no longer write this third full
        // scratch tensor. Preserve the original, untruncated raw values here
        // while setup still owns them; B alone cannot reconstruct discarded
        // metric directions needed by the exact Frechet derivative.
        launch_gather_auxiliary_tile_kernel(
            blocks_for(tensor_elements_per_system), kThreads, 0, candidate->stream, matrix_elements,
            naux, 0, 0, naux, setup.raw_three_center, candidate->exchange_contributions);
        cuda_error = cudaGetLastError();
        if (cuda_error != cudaSuccess)
          return cuda_failure(cuda_error, "retain raw DF tensor", detail);
        candidate->resident_raw_valid = true;
      }
      return GENERATIVEQC_STATUS_SUCCESS;
    }();
    if (materialization_status != GENERATIVEQC_STATUS_SUCCESS)
      return fail_plan(candidate, materialization_status);
  }
  if (candidate->resident_cholesky_factors) {
    // L is no longer needed once every B panel exists. Build W=L^-1 in bounded
    // K staging, then retain it in the same setup slot for F^T*W force response.
    launch_metric_identity(candidate->stream, naux, candidate->exchange_intermediate);
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess)
      return fail_plan(candidate, cuda_failure(cuda_error, "initialize DF inverse factor", detail));
    status = scf_metric_lower_solve(*candidate, naux, setup.scaled_eigenvectors,
                                    candidate->exchange_intermediate, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return fail_plan(candidate, status);
    cuda_error = cudaMemcpyAsync(setup.scaled_eigenvectors, candidate->exchange_intermediate,
                                 metric_bytes, cudaMemcpyDeviceToDevice, candidate->stream);
    if (cuda_error != cudaSuccess)
      return fail_plan(candidate, cuda_failure(cuda_error, "retain DF inverse factor", detail));
  }
  // Source force replay borrows these original device factors. Transfer them
  // only after the final stream drain below, so setup still owns error cleanup.
  // Publish a conservative allocation accounting record. Setup scratch and
  // lazy SCF state have disjoint lifetimes: no SCF call can enter until this
  // routine has drained and destroyed SetupBuffers. Retained metric factors
  // belong to the common live set. Host solver scratch is counted separately.
  // Device SCF state is allocated lazily on the first solve. Reserve a
  // conservative upper bound here so diagnostics remain valid before and
  // after that allocation (RHF/UHF share this plan type).
  const long double persistent_scf_estimate =
      (candidate->occupied_scf_reserved ? 22.0L : 20.0L) * static_cast<long double>(matrix_bytes) +
      static_cast<long double>(batch_size) *
          (16.0L * sizeof(double) + 2.0L * sizeof(std::int32_t) + 2.0L * sizeof(std::uint8_t) +
           sizeof(std::uint32_t) +
           (candidate->occupied_scf_reserved ? 2 * sizeof(std::uint32_t) + sizeof(int) : 0)) +
      sizeof(std::uint64_t) + df_scf_workspace_allowance(nbf, batch_size) +
      matrix_bytes +  // graph bookkeeping and execution-owned Fock counter
      df_eigen_device_reservation(nbf) + df_final_snapshot_device_reservation(nbf, batch_size) +
      df_final_validation_device_reservation(nbf);
  const std::size_t persistent_scf_bytes =
      persistent_scf_estimate >= static_cast<long double>(std::numeric_limits<std::size_t>::max())
          ? std::numeric_limits<std::size_t>::max()
          : static_cast<std::size_t>(persistent_scf_estimate);
  const std::size_t persistent_device_bytes =
      6 * matrix_bytes + auxiliary_bytes + (candidate->streamed ? 0 : tensor_bytes) +
      projection_bytes + 2 * tile_bytes + (candidate->packed_raw ? tensor_bytes : 0) +
      matrix_bytes + (candidate->streamed ? tile_bytes : 0) + persistent_scf_bytes +
      (candidate->resident_cholesky_factors ? 3 : 2) * metric_bytes + auxiliary_vector_bytes +
      (candidate->integral_source != nullptr
           ? cuda_density_fitting_integral_source_device_bytes(candidate->integral_source)
           : 0);
  const std::size_t setup_device_bytes =
      (candidate->resident_cholesky_factors ? 0 : metric_bytes) + auxiliary_vector_bytes +
      (candidate->streamed || candidate->integral_source ? 0 : tensor_bytes) +
      solver_device_workspace_bytes + solver_info_bytes;
  // This record covers the value/SCF plan and its setup. Generated force
  // staging is owned by the separately budgeted bridge and reported through
  // DfGradientResources and the whole-HF allocation ledger.
  const long double peak_estimate = static_cast<long double>(persistent_device_bytes) -
                                    persistent_scf_bytes +
                                    std::max(setup_device_bytes, persistent_scf_bytes);
  const std::size_t peak_device_bytes =
      peak_estimate >= static_cast<long double>(std::numeric_limits<std::size_t>::max())
          ? std::numeric_limits<std::size_t>::max()
          : static_cast<std::size_t>(peak_estimate);
  const long double host_resident_estimate =
      static_cast<long double>(sizeof(*candidate)) + df_eigen_workspace_allowance(nbf) +
      static_cast<long double>(candidate->coulomb_binding_host_bytes()) +
      64.0L * batch_size +  // lazy final-frame occupation/eligibility metadata
      vector_capacity_bytes(candidate->metric_response_valid) +
      vector_capacity_bytes(candidate->metric_full_rank) +
      vector_capacity_bytes(candidate->metric_effective_rank) +

      (candidate->integral_source
           ? static_cast<long double>(
                 cuda_density_fitting_integral_source_host_bytes(candidate->integral_source))
       : candidate->streamed
           ? static_cast<long double>(vector_capacity_bytes(candidate->streamed_raw_three_center)) +
                 vector_capacity_bytes(candidate->streamed_inverse_square_roots)
           : 0.0L);
  const std::size_t host_resident_bytes = saturating_bytes(host_resident_estimate);

  // Setup vectors coexist with source metadata. Force staging is
  // accounted by the owning bridge, independently of this value-plan record.
  const long double setup_host_estimate =
      static_cast<long double>(vector_capacity_bytes(metrics)) +
      static_cast<long double>(vector_capacity_bytes(three_center)) +
      static_cast<long double>(vector_capacity_bytes(eigenvalues)) +
      static_cast<long double>(vector_capacity_bytes(scales)) +
      static_cast<long double>(vector_capacity_bytes(solver_info)) +
      static_cast<long double>(solver_host_workspace_bytes);
  const std::size_t host_peak_bytes = saturating_bytes(
      host_resident_estimate + setup_host_estimate +
      (candidate->integral_source != nullptr
           ? static_cast<long double>(
                 cuda_density_fitting_integral_source_host_peak_bytes(candidate->integral_source))
           : 0.0L));
  for (auto& diagnostic : diagnostics) {
    diagnostic.device_resident_bytes = persistent_device_bytes;
    diagnostic.peak_device_bytes = peak_device_bytes;
    diagnostic.host_resident_bytes = host_resident_bytes;
    diagnostic.peak_host_bytes = host_peak_bytes;
    diagnostic.auxiliary_tile = auxiliary_tile;
    diagnostic.streamed = candidate->streamed;
    diagnostic.pair_storage = storage.pairs;
    diagnostic.stored_factor_bytes =
        candidate->streamed || candidate->resident_raw_coulomb ? 0 : tensor_bytes;
    diagnostic.raw_factor_bytes = candidate->packed_raw || candidate->resident_raw_coulomb
                                      ? tensor_bytes
                                  : candidate->resident_raw_valid ? tile_bytes
                                                                  : 0;
    diagnostic.contraction_scratch_bytes =
        projection_bytes + 2 * tile_bytes + (candidate->streamed ? tile_bytes : 0);
    diagnostic.occupied_rank_capacity = storage.rank_capacity;
  }
  cuda_error = cudaStreamSynchronize(candidate->stream);
  if (cuda_error != cudaSuccess) {
    return fail_plan(candidate,
                     cuda_failure(cuda_error, "finish CUDA DF plan preparation", detail));
  }

  // Keep the metric provider's handles for ordinary AO setup/final solves.
  // SetupBuffers still drops the numeric metric scratch; release() owns the
  // handle/parameter teardown after the retained ordinary workspace is freed.
  // Every value provider reuses this same spectral map for forces. Transfer
  // the completed setup buffers instead of copying or refactoring the metric;
  // setup still owns all failure exits before this transaction commits.
  candidate->inverse_square_roots = std::exchange(setup.inverse_square_roots, nullptr);
  candidate->metric_eigenvectors = std::exchange(setup.metrics, nullptr);
  candidate->metric_eigenvalues = std::exchange(setup.eigenvalues, nullptr);
  if (candidate->resident_cholesky_factors)
    candidate->cholesky_response_root = std::exchange(setup.scaled_eigenvectors, nullptr);
  *plan = candidate;
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // namespace generativeqc::scf::cuda_df
