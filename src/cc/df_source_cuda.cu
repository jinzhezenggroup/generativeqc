#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "cc/df_source.hpp"
#include "cc/df_source_response.hpp"
#include "cc/phase_observation.hpp"
#include "df_mo_source_generated.hpp"
#include "generated_df_cc_source_cuda.cuh"
#include "generated_symmetric_matrix_function.cuh"
#include "hf/df_reference.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/df_progress_trace.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_source_internal.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/df_source_capacity.hpp"
#include "tensor/cuda_runtime.cuh"

namespace generativeqc::cc {
namespace {
using posthf::checked_add;
using posthf::checked_mul;
using Clock = std::chrono::steady_clock;
std::size_t bytes(std::size_t count) { return checked_mul(count, sizeof(double)); }
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
void check_status(generativeqc_status status, const std::string& detail) {
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != GENERATIVEQC_STATUS_SUCCESS) throw std::runtime_error(detail);
}
void admit(std::size_t count, std::size_t budget) {
  if (count > budget) throw std::length_error("native CUDA DF-CC source exceeds numeric budget");
}
struct SourceDelete {
  void operator()(scf::CudaDensityFittingIntegralSource* p) const noexcept {
    scf::destroy_cuda_density_fitting_integral_source(p);
  }
};
struct PlanDelete {
  void operator()(scf::CudaDensityFittingJkPlan* p) const noexcept {
    if (!p) return;
    // Retained response state can die after the forward/response device scope.
    // The shared SCF release selects its device but does not restore the caller.
    int previous = 0;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    scf::destroy_cuda_density_fitting_jk_plan(p);
    if (restore) (void)cudaSetDevice(previous);
  }
};

// This bounds the shared streamed J/K owner before its metric setup. It includes
// its conservative lazy SCF reservations even though this consumer never runs
// SCF on that owner. Validate against its reported peak before proceeding.
std::size_t metric_setup_bound(std::size_t n, std::size_t q, std::size_t source_device,
                               std::size_t source_host_peak) {
  auto count = checked_add(checked_mul(64, checked_mul(n, n)), checked_mul(8, checked_mul(n, q)));
  count = checked_add(count, checked_mul(8, checked_mul(q, q)));
  count = checked_add(count, checked_mul(8, checked_add(n, q)));
  auto peak = checked_add(bytes(count), 1ULL << 20);
  peak = checked_add(peak, checked_mul(4, scf::df_eigen_workspace_allowance(n)));
  peak = checked_add(peak, checked_mul(2, scf::df_eigen_workspace_allowance(q)));
  return checked_add(peak, checked_add(source_device, checked_mul(2, source_host_peak)));
}
// Audit the shared spectral rule separately: the MO transform only certifies
// bar_W, while the metric VJP can independently overflow at a small eigenvalue.
__global__ void audit_source_response(const double* values, std::size_t count, int* error) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
    if (!isfinite(values[i])) atomicExch(error, 1);
}

// Slice active-orbital (n_act, n_act, q) block out of full (n, n, q) MO DF source.
__global__ void slice_active_bmo_kernel(const double* full_bmo, double* active_bmo, std::size_t n,
                                        std::size_t frozen, std::size_t n_act, std::size_t q) {
  const std::size_t total = n_act * n_act * q;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const std::size_t aux = idx % q;
    const std::size_t pair = idx / q;
    const std::size_t p = pair / n_act;
    const std::size_t r = pair % n_act;
    active_bmo[idx] = full_bmo[((frozen + p) * n + (frozen + r)) * q + aux];
  }
}

// Scatter active-orbital cotangent (n_act, n_act, q) into zero-initialized full (n, n, q) MO
// tensor.
__global__ void scatter_active_bar_bmo_kernel(const double* active_bar, double* full_bar,
                                              std::size_t n, std::size_t frozen, std::size_t n_act,
                                              std::size_t q) {
  const std::size_t total = n_act * n_act * q;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += std::size_t(gridDim.x) * blockDim.x) {
    const std::size_t aux = idx % q;
    const std::size_t pair = idx / q;
    const std::size_t p = pair / n_act;
    const std::size_t r = pair % n_act;
    full_bar[((frozen + p) * n + (frozen + r)) * q + aux] = active_bar[idx];
  }
}
}  // namespace

// Private immutable numerical frame. Declaration order ensures coefficients
// drain and die before the stream/source owner, including failed publication.
class DFSourceState {
 public:
  std::shared_ptr<hf::DFReference> shared_reference;
  std::unique_ptr<scf::CudaDensityFittingJkPlan, PlanDelete> owned_plan;
  scf::CudaDensityFittingJkPlan* plan{};  // Borrowed from one of the preceding owners.
  runtime::OwnedCudaBuffer<double> coefficients;
  std::size_t nocc{}, frozen_core{}, numeric_bytes{};
  std::mutex response_mutex;
};

DFSourceResult build_df_source_cuda(
    const core::System& orbital, const core::System& auxiliary, const hf::PhysicalReference& ref,
    std::size_t budget, double relative_threshold, int device, std::size_t caller_bytes,
    bool retain_response_state, const scf::cuda_execution::CudaDfSourcePolicy* policy,
    bool factors_only, std::shared_ptr<hf::DFReference> shared_reference, std::size_t frozen_core) {
  runtime::df_progress::Scope trace("df_correlation_source");
  runtime::df_progress::Scope::number("factors_only", factors_only ? 1 : 0);
  const auto started = Clock::now();
  const auto n = ref.nbf, o_full = ref.nocc, q = molecule::ao_count(auxiliary);
  phase_observation::Scope observed_source(phase_observation::Site::source_inclusive, n, q);
  if (!n || !o_full || frozen_core >= o_full || o_full >= n || !q ||
      molecule::ao_count(orbital) != n || device < 0 || !budget ||
      !std::isfinite(relative_threshold) || relative_threshold <= 0 || relative_threshold >= 1 ||
      ref.coefficients.size() != checked_mul(n, n) ||
      !std::all_of(
          ref.coefficients.begin(), ref.coefficients.end(),
          [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("invalid native CUDA DF-CC source request");
  const auto o = o_full - frozen_core;
  const auto v = n - o_full;
  const auto full_layout = generated::df_source::source_layout(o_full, v, q, factors_only);
  const auto layout = generated::df_source::source_layout(o, v, q, factors_only);
  // Every packed BLAS dimension is checked before any source is generated.
  const auto int_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (std::max({n, q, full_layout.row_values, full_layout.matrix_values}) > int_limit)
    throw std::length_error("native CUDA DF-CC source exceeds BLAS indexing");
  const auto work = posthf::generated::df_mo_source_work(n, q);
  auto external = checked_add(caller_bytes, posthf::source_capacity(orbital));
  external = checked_add(external, posthf::source_capacity(auxiliary));
  for (const auto* values : {&ref.overlap, &ref.hcore, &ref.fock, &ref.coefficients,
                             &ref.orbital_energies, &ref.density, &ref.weighted_density})
    external = checked_add(external, bytes(values->capacity()));
  const auto retained_c_bytes = retain_response_state ? bytes(full_layout.matrix_values) : 0;
  const auto packing_bytes = checked_add(layout.packing_bytes, retained_c_bytes);
  const auto blocks_bytes = checked_add(layout.blocks_bytes, retained_c_bytes);
  const auto execution_payload =
      std::max({full_layout.transform_bytes, packing_bytes, blocks_bytes});
  admit(checked_add(external, execution_payload), budget);
  runtime::CudaDeviceScope device_scope(device);
  DFSourceResult result;
  result.nocc = o;
  result.nvir = v;
  result.naux = q;
  result.host_output_bytes = bytes(layout.output_values);
  auto stage = Clock::now();
  std::string detail;
  std::unique_ptr<scf::CudaDensityFittingJkPlan, PlanDelete> owner;
  scf::CudaDensityFittingJkPlan* selected = nullptr;
  scf::CudaDensityFittingMetricDiagnostic retained_diagnostic;
  scf::cuda_execution::CudaDfSourcePolicy resolved_policy;
  if (policy)
    resolved_policy = *policy;
  else if (!scf::cuda_execution::resolve_cuda_df_source_policy(resolved_policy, detail))
    throw std::invalid_argument(detail);
  const char* reuse = std::getenv("GENERATIVEQC_DF_SHARED_SOURCE");
  if (reuse && std::strcmp(reuse, "0") != 0 && std::strcmp(reuse, "1") != 0)
    throw std::invalid_argument("GENERATIVEQC_DF_SHARED_SOURCE must be 0 or 1");
  // Sharing cannot widen the correlation builder's generated-math contract.
  // Diagnostic specialized backends retain the incumbent fresh-source refusal.
  if (resolved_policy.value_math == 0 && (!reuse || std::strcmp(reuse, "0") != 0) &&
      shared_reference && shared_reference->matches(orbital, ref, device)) {
    auto* candidate = shared_reference->plan();
    if (candidate && candidate->inverse_square_roots && candidate->integral_source &&
        scf::cuda_density_fitting_jk_plan_matches(candidate, 0, n, q, relative_threshold) &&
        scf::cuda_density_fitting_integral_source_geometry_matches(candidate->integral_source, 0,
                                                                   orbital, auxiliary) &&
        scf::cuda_density_fitting_integral_source_policy_matches(candidate->integral_source,
                                                                 resolved_policy))
      selected = candidate;
  }
  if (selected) {
    // The method reserved this owner's entire lease before entering the builder.
    // Only fresh compensated projections and outputs consume the remaining cap.
    // Host/GPU SCF B, E and density-dependent U are not correlation factors.
    retained_diagnostic = shared_reference->metric_diagnostic();
    result.shared_reference_bytes = shared_reference->storage_bytes();
    result.metric_rank = retained_diagnostic.effective_rank;
    result.metric_absolute_threshold = retained_diagnostic.absolute_threshold;
    result.metric_condition_number = retained_diagnostic.condition_number;
    result.numeric_capacity_bytes = checked_add(external, execution_payload);
    result.device_capacity_bytes = std::max(
        {full_layout.transform_bytes, packing_bytes, blocks_bytes - result.host_output_bytes});
    admit(result.numeric_capacity_bytes, budget);
    result.source_seconds = elapsed(stage);
  } else {
    const auto construction = scf::df_source_capacity::plan(
        orbital, auxiliary,
        {sizeof(scf::cuda_execution::CudaDensityFittingIntegralSourceImpl),
         sizeof(scf::cuda_execution::HostBatch), sizeof(scf::cuda_execution::DfPublicAoExpansion)});
    const auto construction_peak = checked_add(external, construction.numeric_bytes);
    admit(construction_peak, budget);
    stage = Clock::now();
    scf::CudaDensityFittingIntegralSource* raw_source = nullptr;
    std::vector<double> metric;
    std::size_t source_n = 0, source_q = 0;
    const auto source_status = scf::create_cuda_density_fitting_integral_source(
        device, {orbital}, {auxiliary}, &raw_source, metric, source_n, source_q, detail, policy);
    std::unique_ptr<scf::CudaDensityFittingIntegralSource, SourceDelete> source(raw_source);
    check_status(source_status, detail);
    if (source_n != n || source_q != q || metric.size() != checked_mul(q, q))
      throw std::runtime_error("native CUDA DF-CC source dimensions changed");
    const auto placement = scf::cuda_density_fitting_integral_source_diagnostic(source.get());
    if ((std::strcmp(placement.value_backend, "generated_rys") != 0 &&
         std::strcmp(placement.value_backend, "generated_rys_auxiliary_g_polynomial") != 0) ||
        !placement.public_transform_on_device)
      throw std::runtime_error("native CUDA DF-CC requires generated device DF integrals");
    const auto source_device = scf::cuda_density_fitting_integral_source_device_bytes(source.get());
    const auto source_host =
        scf::cuda_density_fitting_integral_source_host_peak_bytes(source.get());
    // Keep the observed ledger check as well as the pre-allocation bound. The
    // factory's device diagnostic excludes its already-freed metric staging.
    const auto source_peak = checked_add(
        external, checked_add(source_device, checked_add(source_host, bytes(metric.capacity()))));
    const auto observed_construction = checked_add(
        external, checked_add(source_device, checked_add(source_host, bytes(checked_mul(q, q)))));
    if (observed_construction > construction_peak)
      throw std::logic_error("DF source construction exceeded its preflight bound");
    admit(source_peak, budget);
    const auto setup_bound =
        checked_add(external, metric_setup_bound(n, q, source_device, source_host));
    admit(setup_bound, budget);
    result.source_seconds = elapsed(stage);

    stage = Clock::now();
    scf::CudaDensityFittingJkPlan* raw_plan = nullptr;
    auto* transferred = source.release();
    std::vector<scf::CudaDensityFittingMetricDiagnostic> diagnostics;
    const auto plan_status = scf::create_cuda_density_fitting_jk_plan_from_source(
        device, &transferred, 1, n, q, metric, relative_threshold, q, n, &raw_plan, diagnostics,
        detail, false);
    // The shared factory consumes the source on every outcome. Establish RAII
    // before inspecting status so any published plan is also failure-safe.
    owner.reset(raw_plan);
    check_status(plan_status, detail);
    if (!owner || !owner->streamed || !owner->integral_source || !owner->inverse_square_roots ||
        diagnostics.size() != 1)
      throw std::runtime_error("native CUDA DF-CC requires the streamed metric owner");
    const auto& diag = diagnostics.front();
    const auto setup_peak =
        checked_add(external, checked_add(diag.peak_device_bytes, diag.peak_host_bytes));
    if (setup_peak > setup_bound)
      throw std::logic_error("shared DF metric owner exceeded source setup bound");
    admit(setup_peak, budget);
    result.metric_rank = diag.effective_rank;
    result.metric_absolute_threshold = diag.absolute_threshold;
    result.metric_condition_number = diag.condition_number;
    result.metric_staging_bytes = checked_mul(2, bytes(metric.size()));
    std::vector<double>().swap(metric);
    const auto fixed =
        checked_add(external, checked_add(diag.device_resident_bytes, diag.host_resident_bytes));
    const auto execution_peak = checked_add(fixed, execution_payload);
    admit(execution_peak, budget);
    result.numeric_capacity_bytes =
        std::max({construction_peak, source_peak, setup_bound, execution_peak});
    const auto device_payload = std::max(
        {full_layout.transform_bytes, packing_bytes, blocks_bytes - result.host_output_bytes});
    result.device_capacity_bytes =
        std::max({construction.device_bytes, source_device, diag.peak_device_bytes,
                  checked_add(diag.device_resident_bytes, device_payload)});
    result.metric_seconds = elapsed(stage);

    selected = owner.get();
    retained_diagnostic = diag;
  }
  auto& plan = *selected;
  result.source_identity = plan.factor_basis_identity;
  runtime::df_progress::Scope::number("shared_reference_bytes", result.shared_reference_bytes);
  runtime::df_progress::Scope::number("source_constructions",
                                      result.shared_reference_bytes ? 0 : 1);
  runtime::df_progress::Scope::number("metric_factorizations",
                                      result.shared_reference_bytes ? 0 : 1);

  const auto stream = plan.stream;
  // Buffers are declared after the metric owner: all stream-dependent storage
  // drains and dies before its source/BLAS/stream owner, including exceptions.
  runtime::OwnedCudaBuffer<double> retained_coefficients;
  runtime::OwnedCudaBuffer<double> bmo(device, full_layout.source_values, stream);
  auto gemm = [&](char ta, char tb, std::size_t m, std::size_t columns, std::size_t k,
                  const double* a, const double* b, double* output) {
    // The compiler callback uses column-major operands. View the same bytes as
    // row-major and reverse the operands; the shared Tensor provider submits
    // the identical FP64 GEMM on the already-owned DF stream/BLAS handle.
    try {
      generativeqc_tensor::gemm(plan.blas, tb, ta, static_cast<int>(columns), static_cast<int>(m),
                                static_cast<int>(k), b, a, output, 0, 0, 0, 1, 1.0, 0.0);
    } catch (const std::exception&) {
      throw std::runtime_error("native CUDA DF-CC source GEMM failed");
    }
  };
  stage = Clock::now();
  {
    runtime::OwnedCudaBuffer<double> transformed(device, full_layout.source_values, stream);
    runtime::OwnedCudaBuffer<double> coefficients(device, full_layout.matrix_values, stream);
    runtime::OwnedCudaBuffer<double> row(device, full_layout.row_values, stream);
    runtime::OwnedCudaBuffer<double> row_low(device, full_layout.row_values, stream);
    runtime::cuda_resource_check(cudaMemcpyAsync(coefficients.get(), ref.coefficients.data(),
                                                 bytes(full_layout.matrix_values),
                                                 cudaMemcpyHostToDevice, stream));
    result.coefficient_h2d_bytes = bytes(full_layout.matrix_values);
    posthf::generated::transform_df_mo_source(
        n, q, coefficients.get(), plan.inverse_square_roots, bmo.get(), transformed.get(),
        [&](std::size_t mu) {
          phase_observation::Scope production(phase_observation::Site::source_gpu_submission, mu, q,
                                              reinterpret_cast<std::uintptr_t>(stream));
          check_status(scf::generate_cuda_density_fitting_raw_expansion(
                           plan.integral_source, 0, mu * n, n, 0, q, stream, row.get(),
                           row_low.get(), detail),
                       detail);
          ++result.source_rows;
          return row.get();
        },
        [&](char ta, char tb, std::size_t m, std::size_t columns, std::size_t k, const double* a,
            const double* b, double* output) {
          phase_observation::Scope projection(phase_observation::Site::source_transform_submission,
                                              result.transform_gemms, k,
                                              reinterpret_cast<std::uintptr_t>(stream));
          // The two orbital projections can cancel large diffuse AO values.
          // Consume raw residuals in the first and compensate both dots. The
          // final metric projection retains ordinary FP64 cuBLAS execution.
          if (result.transform_gemms <= n) {
            posthf::generated::compensated::gemm(
                ta, tb, m, columns, k, a, b, a == row.get() ? row_low.get() : nullptr,
                b == row.get() ? row_low.get() : nullptr, output, stream);
            runtime::cuda_resource_check(cudaGetLastError());
          } else {
            gemm(ta, tb, m, columns, k, a, b, output);
          }
          ++result.transform_gemms;
          result.transform_summands =
              checked_add(result.transform_summands, checked_mul(checked_mul(m, columns), k));
        });
    {
      phase_observation::Scope wait(phase_observation::Site::explicit_wait, 0, 0,
                                    reinterpret_cast<std::uintptr_t>(stream));
      runtime::cuda_resource_check(cudaStreamSynchronize(stream));
    }
    if (retain_response_state) retained_coefficients = std::move(coefficients);
  }
  result.source_values = checked_mul(result.source_rows, full_layout.row_values);
  if (result.source_values != work.raw_values || result.transform_gemms != work.gemms ||
      result.transform_summands != work.contraction_summands)
    throw std::logic_error("native DF source execution differs from compiler work");
  result.transform_seconds = elapsed(stage);

  stage = Clock::now();
  if (frozen_core > 0) {
    // Compact active orbitals [frozen_core, n) into (n_act, n_act, q) before
    // factor packing so Boo/Bov/Bvv and all retained CC blocks live strictly on (o_act, v).
    const auto n_act = o + v;
    runtime::OwnedCudaBuffer<double> active_bmo(device, layout.source_values, stream);
    const auto grid =
        static_cast<unsigned>(std::min<std::size_t>((layout.source_values + 255) / 256, 65535));
    slice_active_bmo_kernel<<<grid, 256, 0, stream>>>(bmo.get(), active_bmo.get(), n, frozen_core,
                                                      n_act, q);
    runtime::cuda_resource_check(cudaGetLastError());
    bmo = std::move(active_bmo);
  }
  runtime::OwnedCudaBuffer<double> arena(device, layout.packing_values, stream);
  runtime::OwnedCudaBuffer<int> error(device, 1, stream);
  generated::df_source::CudaState state{o, v, q, bmo.get(), arena.get(), error.get(), stream};
  phase_observation::Scope packing(phase_observation::Site::source_pack_submission, o, v,
                                   reinterpret_cast<std::uintptr_t>(stream));
  const auto factors = generated::df_source::pack_cuda(state);
  packing.close();
  int failed = 0;
  {
    runtime::CudaStreamDrainGuard drain(stream, true);
    runtime::cuda_resource_check(
        cudaMemcpyAsync(&failed, error.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    runtime::cuda_resource_check(cudaStreamSynchronize(stream));
    drain.disarm();
  }
  if (failed) throw std::runtime_error("nonfinite native CUDA DF-CC source factors");
  bmo.reset();
  runtime::OwnedCudaBuffer<double> block(device, layout.largest_block, stream);
  auto download = [&](std::vector<double>& values, const double* device_values, std::size_t count) {
    phase_observation::Scope host(phase_observation::Site::source_host_preparation, 0, count);
    values.resize(count);
    host.close();
    phase_observation::Scope copy(phase_observation::Site::source_copy_submission, 0, bytes(count),
                                  reinterpret_cast<std::uintptr_t>(stream));
    runtime::cuda_resource_check(cudaMemcpyAsync(values.data(), device_values, bytes(count),
                                                 cudaMemcpyDeviceToHost, stream));
    copy.close();
    {
      phase_observation::Scope wait(phase_observation::Site::explicit_wait, 0, 0,
                                    reinterpret_cast<std::uintptr_t>(stream));
      runtime::cuda_resource_check(cudaStreamSynchronize(stream));
    }
    phase_observation::Scope validation(phase_observation::Site::source_validation, 0, count);
    if (!std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("nonfinite native CUDA DF-CC integral block");
    result.factor_block_d2h_bytes = checked_add(result.factor_block_d2h_bytes, bytes(count));
  };
  download(result.boo, factors.boo, checked_mul(q, checked_mul(o, o)));
  download(result.bov, factors.bov, checked_mul(q, checked_mul(o, v)));
  download(result.bvv, factors.bvv, checked_mul(q, checked_mul(v, v)));
  auto block_gemm = [&](char ta, char tb, std::size_t m, std::size_t columns, std::size_t k,
                        const double* a, const double* b, double* output) {
    phase_observation::Scope block_submission(phase_observation::Site::source_block_submission,
                                              result.block_gemms, k,
                                              reinterpret_cast<std::uintptr_t>(stream));
    gemm(ta, tb, m, columns, k, a, b, output);
    ++result.block_gemms;
    result.block_summands =
        checked_add(result.block_summands, checked_mul(checked_mul(m, columns), k));
  };
  if (!factors_only) {
    generated::df_source::build_ovov(o, v, q, factors, block.get(), block_gemm);
    download(result.ovov, block.get(), generated::df_source::ovov_elements(o, v));
    generated::df_source::build_ovvo(o, v, q, factors, block.get(), block_gemm);
    download(result.ovvo, block.get(), generated::df_source::ovvo_elements(o, v));
    generated::df_source::build_oovv(o, v, q, factors, block.get(), block_gemm);
    download(result.oovv, block.get(), generated::df_source::oovv_elements(o, v));
    generated::df_source::build_ovoo(o, v, q, factors, block.get(), block_gemm);
    download(result.ovoo, block.get(), generated::df_source::ovoo_elements(o, v));
    generated::df_source::build_oooo(o, v, q, factors, block.get(), block_gemm);
    download(result.oooo, block.get(), generated::df_source::oooo_elements(o, v));
  }
  if (result.factor_block_d2h_bytes != result.host_output_bytes)
    throw std::logic_error("native DF-CC publication size differs from compiler layout");
  result.block_seconds = elapsed(stage);
  if (retain_response_state) {
    result.retained_source_bytes = checked_add(
        result.shared_reference_bytes ? result.shared_reference_bytes
                                      : checked_add(retained_diagnostic.device_resident_bytes,
                                                    retained_diagnostic.host_resident_bytes),
        retained_c_bytes);
    auto state = std::make_shared<DFSourceState>();
    state->nocc = o;
    state->frozen_core = frozen_core;
    state->numeric_bytes = result.retained_source_bytes;
    state->plan = selected;
    state->owned_plan = std::move(owner);
    if (result.shared_reference_bytes) state->shared_reference = std::move(shared_reference);
    state->coefficients = std::move(retained_coefficients);
    result.response_state = std::move(state);
  }
  result.total_seconds = elapsed(started);
  runtime::df_progress::Scope::number("source_identity", result.source_identity);
  runtime::df_progress::Scope::number("source_rows", result.source_rows);
  runtime::df_progress::Scope::number("source_values", result.source_values);
  runtime::df_progress::Scope::number("transform_gemms", result.transform_gemms);
  runtime::df_progress::Scope::number("transform_summands", result.transform_summands);
  runtime::df_progress::Scope::number("core_block_gemms", result.block_gemms);
  runtime::df_progress::Scope::number("host_output_bytes", result.host_output_bytes);
  return result;
}

DFMP2Result evaluate_df_mp2_cuda(std::size_t o, std::size_t v, std::size_t q,
                                 std::span<const double> bov, std::span<const double> eps_o,
                                 std::span<const double> eps_v, std::uint64_t identity,
                                 bool response, std::size_t budget, int device,
                                 std::size_t caller_bytes, double denominator_threshold) {
  namespace gen = generated::df_source;
  const auto qov = checked_mul(q, checked_mul(o, v));
  if (!o || !v || !q || !identity || device < 0 || !budget || bov.size() != qov ||
      eps_o.size() != o || eps_v.size() != v || !std::isfinite(denominator_threshold) ||
      denominator_threshold <= 0)
    throw std::invalid_argument("invalid correlation-only DF-MP2 source/spectrum");
  for (const auto values : {bov, eps_o, eps_v})
    if (!std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("nonfinite correlation-only DF-MP2 input");
  const auto minimum_denominator = 2 * (*std::min_element(eps_v.begin(), eps_v.end()) -
                                        *std::max_element(eps_o.begin(), eps_o.end()));
  if (minimum_denominator < denominator_threshold)
    throw std::runtime_error("DF-MP2 occupied/virtual denominator gap is too small");
  const auto spectrum = checked_add(o, v);
  const auto input_values = checked_add(qov, checked_add(spectrum, 1));
  const auto arena_values = response ? gen::mp2_response_arena_elements(o, v, q)
                                     : gen::mp2_energy_arena_elements(o, v, q);
  const auto factor_outputs = checked_mul(
      q, checked_add(checked_mul(o, o), checked_add(checked_mul(o, v), checked_mul(v, v))));
  const auto fock_outputs = checked_add(checked_mul(o, o), checked_mul(v, v));
  const auto output_values =
      response ? checked_add(factor_outputs, checked_add(fock_outputs, checked_mul(2, spectrum)))
               : 0;
  const auto peak = checked_add(
      caller_bytes,
      checked_add(sizeof(int),
                  bytes(checked_add(checked_add(input_values, arena_values), output_values))));
  admit(peak, budget);
  // Host transfer sources/destinations must outlive every stream-dependent
  // owner, including on allocation, copy, and synchronization failure.
  DFMP2Result result;
  result.minimum_absolute_denominator = minimum_denominator;
  result.equation_hash = gen::mp2_energy_equation_hash;
  result.numeric_capacity_bytes = peak;
  std::vector<double> repeated(response ? spectrum : 0);
  int failed = 0;
  const double unit = 1.0;
  if (response) {
    result.factors.source_identity = identity;
    result.factors.boo.assign(checked_mul(q, checked_mul(o, o)), 0.0);
    result.factors.bov.resize(qov);
    result.factors.bvv.assign(checked_mul(q, checked_mul(v, v)), 0.0);
    result.eps_o.resize(o);
    result.eps_v.resize(v);
    result.foo.resize(checked_mul(o, o));
    result.fvv.resize(checked_mul(v, v));
  }
  runtime::CudaDeviceScope scope(device);
  runtime::OwnedCudaStream stream(device);
  runtime::OwnedCudaBuffer<double> storage(device, input_values, stream.get());
  runtime::OwnedCudaBuffer<double> arena(device, arena_values, stream.get());
  runtime::OwnedCudaBuffer<int> error(device, 1, stream.get());
  runtime::CudaStreamDrainGuard drain(stream.get(), true);
  runtime::cuda_resource_check(cudaMemsetAsync(error.get(), 0, sizeof(int), stream.get()));
  for (const auto item : {std::pair{bov, std::size_t{0}}, std::pair{eps_o, qov},
                          std::pair{eps_v, checked_add(qov, o)}})
    runtime::cuda_resource_check(cudaMemcpyAsync(storage.get() + item.second, item.first.data(),
                                                 bytes(item.first.size()), cudaMemcpyHostToDevice,
                                                 stream.get()));
  runtime::cuda_resource_check(cudaMemcpyAsync(storage.get() + input_values - 1, &unit,
                                               sizeof(double), cudaMemcpyHostToDevice,
                                               stream.get()));
  gen::Mp2CudaState state{o,
                          v,
                          q,
                          storage.get(),
                          storage.get() + qov,
                          storage.get() + qov,
                          storage.get() + qov + o,
                          storage.get() + qov + o,
                          storage.get() + input_values - 1,
                          arena.get(),
                          error.get(),
                          stream.get()};
  const auto outputs = response ? gen::mp2_response_cuda(state) : gen::mp2_energy_cuda(state);
  runtime::cuda_resource_check(cudaMemcpyAsync(&result.opposite_spin, outputs.opposite_spin,
                                               sizeof(double), cudaMemcpyDeviceToHost,
                                               stream.get()));
  runtime::cuda_resource_check(cudaMemcpyAsync(&result.same_spin, outputs.same_spin, sizeof(double),
                                               cudaMemcpyDeviceToHost, stream.get()));
  if (response) {
    runtime::cuda_resource_check(cudaMemcpyAsync(result.foo.data(), outputs.bar_foo,
                                                 bytes(result.foo.size()), cudaMemcpyDeviceToHost,
                                                 stream.get()));
    runtime::cuda_resource_check(cudaMemcpyAsync(result.fvv.data(), outputs.bar_fvv,
                                                 bytes(result.fvv.size()), cudaMemcpyDeviceToHost,
                                                 stream.get()));
    runtime::cuda_resource_check(cudaMemcpyAsync(result.factors.bov.data(), outputs.bar_bov,
                                                 bytes(qov), cudaMemcpyDeviceToHost, stream.get()));
    for (const auto item : {std::pair{result.eps_o.data(), outputs.bar_ei},
                            std::pair{result.eps_v.data(), outputs.bar_ea},
                            std::pair{repeated.data(), outputs.bar_ej},
                            std::pair{repeated.data() + o, outputs.bar_eb}}) {
      const auto count = item.second == outputs.bar_ei || item.second == outputs.bar_ej ? o : v;
      runtime::cuda_resource_check(cudaMemcpyAsync(item.first, item.second, bytes(count),
                                                   cudaMemcpyDeviceToHost, stream.get()));
    }
    runtime::cuda_resource_check(cudaStreamSynchronize(stream.get()));
    for (std::size_t occupied = 0; occupied < o; ++occupied)
      result.eps_o[occupied] += repeated[occupied];
    for (std::size_t virtual_orbital = 0; virtual_orbital < v; ++virtual_orbital)
      result.eps_v[virtual_orbital] += repeated[o + virtual_orbital];
    for (const auto* values :
         {&result.factors.bov, &result.eps_o, &result.eps_v, &result.foo, &result.fvv})
      if (!std::all_of(values->begin(), values->end(),
                       [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("nonfinite combined DF-MP2 cotangent");
  }
  runtime::cuda_resource_check(
      cudaMemcpyAsync(&failed, error.get(), sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
  runtime::cuda_resource_check(cudaStreamSynchronize(stream.get()));
  drain.disarm();
  if (failed || !std::isfinite(result.opposite_spin) || !std::isfinite(result.same_spin))
    throw std::runtime_error("nonfinite native DF-MP2 energy/response");
  return result;
}

DFFactorResponseResult pullback_df_factors_cuda(std::size_t o, std::size_t v, std::size_t q,
                                                DFFactorResponseView input, std::size_t budget,
                                                int device, std::size_t caller_bytes) {
  if (!o || !v || !q || !budget || device < 0)
    throw std::invalid_argument("invalid native DF factor response dimensions/device/budget");
  namespace gen = generated::df_source;
  const auto oo = checked_mul(o, o), ov = checked_mul(o, v), vv = checked_mul(v, v);
  const auto qoo = checked_mul(q, oo), qov = checked_mul(q, ov), qvv = checked_mul(q, vv);
  const auto block = checked_mul(ov, ov);
  const std::array<std::size_t, 10> sizes{
      qoo, qov, qvv, block, block, block, checked_mul(ov, oo), checked_mul(oo, oo), qov, qvv};
  const std::array<std::span<const double>, 10> views{
      input.boo,      input.bov,      input.bvv,      input.bar_ovov, input.bar_ovvo,
      input.bar_oovv, input.bar_ovoo, input.bar_oooo, input.bar_bov,  input.bar_bvv};
  std::size_t inputs = 0;
  for (std::size_t i = 0; i < views.size(); ++i) {
    if (views[i].size() != sizes[i] ||
        !std::all_of(views[i].begin(), views[i].end(), [](double x) { return std::isfinite(x); }))
      throw std::invalid_argument("invalid native DF factor response input shape/value");
    inputs = checked_add(inputs, sizes[i]);
  }
  for (const auto& item : {std::pair{input.boo, o}, std::pair{input.bvv, v}})
    for (std::size_t Q = 0; Q < q; ++Q)
      for (std::size_t i = 0; i < item.second; ++i)
        for (std::size_t j = 0; j < i; ++j)
          if (std::abs(item.first[(Q * item.second + i) * item.second + j] -
                       item.first[(Q * item.second + j) * item.second + i]) > 1e-10)
            throw std::invalid_argument("native DF factor response requires symmetric pairs");
  const auto outputs = checked_add(qoo, checked_add(qov, qvv));
  const auto arena = gen::response_arena_elements(o, v, q);
  DFFactorResponseResult result;
  result.source_identity = input.source_identity;
  result.owned_device_bytes = checked_add(bytes(checked_add(inputs, arena)), sizeof(int));
  result.numeric_capacity_bytes = checked_add(
      caller_bytes, checked_add(result.owned_device_bytes, bytes(checked_add(inputs, outputs))));
  result.h2d_bytes = bytes(inputs);
  result.d2h_bytes = bytes(outputs);
  result.contraction_terms = gen::response_contraction_terms(o, v, q);
  result.generated_kernels = gen::response_operations;
  if (result.numeric_capacity_bytes > budget)
    throw std::length_error("native DF factor response exceeds complete numeric budget");
  // Declare every host download destination before stream-dependent storage:
  // its destructor drains queued work before a destination can be destroyed.
  result.boo.resize(qoo);
  result.bov.resize(qov);
  result.bvv.resize(qvv);
  int failed = 0;
  runtime::CudaDeviceScope scope(device);
  runtime::OwnedCudaStream stream(device);
  runtime::OwnedCudaBuffer<double> storage(device, checked_add(inputs, arena), stream.get());
  runtime::OwnedCudaBuffer<int> error(device, 1, stream.get());
  runtime::CudaStreamDrainGuard drain(stream.get(), true);
  gen::ResponseCudaState state;
  state.o = o;
  state.v = v;
  state.q = q;
  state.stream = stream.get();
  state.error = error.get();
  state.response_arena = storage.get() + inputs;
  const std::array<const double**, 10> fields{
      &state.boo,      &state.bov,      &state.bvv,      &state.bar_ovov, &state.bar_ovvo,
      &state.bar_oovv, &state.bar_ovoo, &state.bar_oooo, &state.bar_bov,  &state.bar_bvv};
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < views.size(); ++i) {
    *fields[i] = storage.get() + cursor;
    runtime::cuda_resource_check(cudaMemcpyAsync(storage.get() + cursor, views[i].data(),
                                                 bytes(sizes[i]), cudaMemcpyHostToDevice,
                                                 stream.get()));
    cursor = checked_add(cursor, sizes[i]);
  }
  const auto response = gen::response_cuda(state);
  const std::array<const double*, 3> sources{response.bar_boo, response.bar_bov, response.bar_bvv};
  const std::array<std::vector<double>*, 3> destinations{&result.boo, &result.bov, &result.bvv};
  for (std::size_t i = 0; i < sources.size(); ++i)
    runtime::cuda_resource_check(cudaMemcpyAsync(destinations[i]->data(), sources[i],
                                                 bytes(destinations[i]->size()),
                                                 cudaMemcpyDeviceToHost, stream.get()));
  runtime::cuda_resource_check(
      cudaMemcpyAsync(&failed, error.get(), sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
  runtime::cuda_resource_check(cudaStreamSynchronize(stream.get()));
  drain.disarm();
  if (failed) throw std::runtime_error("nonfinite native DF factor response arithmetic");
  return result;
}
DFSourceResponseDiagnostic pullback_df_source_cuda(std::shared_ptr<DFSourceState> source,
                                                   const DFFactorResponseResult& seeds,
                                                   const posthf::CudaDFSourceConsume& consume,
                                                   const posthf::CudaDFSourceFinish& finish,
                                                   std::size_t budget, std::size_t caller_bytes) {
  if (!source || !source->plan || !seeds.source_identity || !consume || !finish || !budget)
    throw std::invalid_argument(
        "DF source response requires retained physical state and callbacks");
  std::lock_guard lock(source->response_mutex);
  auto& plan = *source->plan;
  if (seeds.source_identity != plan.factor_basis_identity)
    throw std::invalid_argument("DF source response source/MO-frame identity mismatch");
  if (plan.metric_response_valid.size() != 1 || !plan.metric_response_valid[0])
    throw std::runtime_error(
        "DF metric rank crossing: retained/discarded subspaces are unresolved");
  const auto n = plan.nbf, q = plan.naux, o = source->nocc, n_frz = source->frozen_core;
  if (n_frz >= n || o >= n - n_frz)
    throw std::invalid_argument("DF source response frozen_core exceeds orbital space");
  const auto n_act = n - n_frz, v = n_act - o;
  const auto nn = checked_mul(n, n), qq = checked_mul(q, q), full = checked_mul(nn, q);
  const std::array<std::size_t, 3> sizes{checked_mul(q, checked_mul(o, o)),
                                         checked_mul(q, checked_mul(o, v)),
                                         checked_mul(q, checked_mul(v, v))};
  const std::array<const std::vector<double>*, 3> views{&seeds.boo, &seeds.bov, &seeds.bvv};
  std::size_t seed_values = 0, host_values = 0;
  for (std::size_t i = 0; i < views.size(); ++i) {
    if (views[i]->size() != sizes[i] ||
        !std::all_of(views[i]->begin(), views[i]->end(), [](double x) { return std::isfinite(x); }))
      throw std::invalid_argument("invalid DF source response seed shape/value");
    seed_values = checked_add(seed_values, sizes[i]);
    host_values = checked_add(host_values, views[i]->capacity());
  }
  namespace gen = generated::df_source;
  const auto arena = gen::embedding_arena_elements(o, v, q);
  const auto spectral = checked_mul(3, qq);
  const auto full_pad_values = n_frz > 0 ? full : 0;
  const auto work = posthf::generated::df_mo_source_response_work(n, q);
  const auto transform_owned =
      checked_add(bytes(checked_add(work.scratch_values, checked_add(nn, qq))), sizeof(int));
  const auto wrapper_owned = checked_add(
      bytes(checked_add(seed_values, checked_add(arena, checked_add(spectral, full_pad_values)))),
      sizeof(int));
  DFSourceResponseDiagnostic result;
  result.retained_source_bytes = source->numeric_bytes;
  result.h2d_bytes = bytes(seed_values);
  result.embedding_arena_bytes = bytes(arena);
  result.metric_workspace_bytes = bytes(spectral);
  result.numeric_capacity_bytes = checked_add(
      caller_bytes,
      checked_add(source->numeric_bytes,
                  checked_add(bytes(host_values), checked_add(wrapper_owned, transform_owned))));
  admit(result.numeric_capacity_bytes, budget);
  // The inner primitive accounts its borrowed C/W/BMO. They are already inside
  // this retained owner and embedding/padding buffer, so remove only that exact overlap.
  const auto borrowed = bytes(checked_add(full, checked_add(nn, qq)));
  const auto inner_external = result.numeric_capacity_bytes - transform_owned - borrowed;
  const auto numeric_without_binding = result.numeric_capacity_bytes;
  // The response owns its neutral execution context independently of the
  // retained physical source. Charge its complete reservation before allocating
  // wrapper scratch; a tight budget can select the generated implementation.
  result.numeric_capacity_bytes =
      checked_add(numeric_without_binding,
                  posthf::df_mo_source_response_binding_capacity(budget - numeric_without_binding));
  runtime::CudaDeviceScope scope(plan.device_id);
  const auto stream = plan.stream;
  int failed = 0;
  runtime::OwnedCudaBuffer<double> storage(
      plan.device_id,
      checked_add(seed_values, checked_add(arena, checked_add(spectral, full_pad_values))), stream);
  runtime::OwnedCudaBuffer<int> error(plan.device_id, 1, stream);
  gen::EmbeddingCudaState state;
  state.o = o;
  state.v = v;
  state.q = q;
  state.response_arena = storage.get() + seed_values;
  state.error = error.get();
  state.stream = stream;
  const std::array<const double**, 3> fields{&state.bar_boo, &state.bar_bov, &state.bar_bvv};
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < views.size(); ++i) {
    *fields[i] = storage.get() + cursor;
    runtime::cuda_resource_check(cudaMemcpyAsync(storage.get() + cursor, views[i]->data(),
                                                 bytes(sizes[i]), cudaMemcpyHostToDevice, stream));
    cursor = checked_add(cursor, sizes[i]);
  }
  const auto embedded = gen::embed_cuda(state);
  auto* scratch0 = state.response_arena + arena;
  auto* scratch1 = scratch0 + qq;
  auto* bar_metric = scratch1 + qq;
  const double* bar_bmo_full = embedded.bar_bmo;
  if (n_frz > 0) {
    // Zero-pad active MO cotangent (n_act, n_act, q) into full (n, n, q) MO space
    // before the AO/metric pullback, so frozen MO columns receive exact zero direct seeds.
    auto* full_bar_bmo = bar_metric + qq;
    runtime::cuda_resource_check(cudaMemsetAsync(full_bar_bmo, 0, bytes(full), stream));
    const auto active_total = checked_mul(checked_mul(n_act, n_act), q);
    const auto grid =
        static_cast<unsigned>(std::min<std::size_t>((active_total + 255) / 256, 65535));
    scatter_active_bar_bmo_kernel<<<grid, 256, 0, stream>>>(embedded.bar_bmo, full_bar_bmo, n,
                                                            n_frz, n_act, q);
    runtime::cuda_resource_check(cudaGetLastError());
    bar_bmo_full = full_bar_bmo;
  }
  result.transform = posthf::pullback_df_mo_source_cuda(
      {n, q, source->coefficients.get(), plan.inverse_square_roots, bar_bmo_full}, plan.device_id,
      stream,
      [&](std::size_t mu, double* row, cudaStream_t source_stream) {
        std::string detail;
        const auto status = scf::generate_cuda_density_fitting_raw_tile(
            plan.integral_source, 0, mu * n, n, 0, q, -1, source_stream, row, detail);
        check_status(status, detail);
      },
      consume,
      [&](const double* bar_c, const double* bar_root, cudaStream_t source_stream) {
        tensor::launch_symmetric_inverse_sqrt_vjp(
            q, plan.metric_eigenvectors, plan.metric_eigenvalues, plan.metric_relative_threshold,
            bar_root, scratch0, scratch1, bar_metric, source_stream);
        runtime::cuda_resource_check(cudaGetLastError());
        const auto blocks = static_cast<unsigned>(std::min<std::size_t>((qq + 255) / 256, 65535));
        audit_source_response<<<blocks, 256, 0, source_stream>>>(bar_metric, qq, error.get());
        runtime::cuda_resource_check(cudaGetLastError());
        finish(bar_c, bar_metric, source_stream);
      },
      budget, inner_external);
  {
    runtime::CudaStreamDrainGuard drain(stream, true);
    runtime::cuda_resource_check(
        cudaMemcpyAsync(&failed, error.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    runtime::cuda_resource_check(cudaStreamSynchronize(stream));
    drain.disarm();
  }
  if (failed) throw std::runtime_error("nonfinite physical DF source/metric response arithmetic");
  if (result.transform.numeric_capacity_bytes > result.numeric_capacity_bytes ||
      result.transform.numeric_capacity_bytes !=
          checked_add(numeric_without_binding, result.transform.binding_bytes))
    throw std::logic_error("DF source response ownership accounting mismatch");
  result.numeric_capacity_bytes = result.transform.numeric_capacity_bytes;
  return result;
}
}  // namespace generativeqc::cc
