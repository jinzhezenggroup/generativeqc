#include "scf/cuda/df_eigensystem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <utility>

#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_cuda.cuh"
#include "runtime/resource_usage.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/df_scf_library.hpp"
#include "scf/cuda/eigensolver.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#include "solver/cuda/symmetric_eigen_provider.hpp"
#include "solver/cuda/symmetric_eigen_workspace.hpp"

namespace generativeqc::scf::cuda_df {
namespace eigen_provider = ::generativeqc::solver::cuda;
namespace {
/** One ordinary frame is serialized across the bucket's items/spins. It never
 * aliases a captured SCF buffer, occupied factor or another item's result. */
struct OrdinaryEigensystem {
  int device{-1};
  std::size_t n{}, workspace_bytes{}, host_workspace_bytes{}, device_bytes{};
  double* matrix{};
  double* x{};
  double* temporary{};
  double* values{};
  int* info{};
  std::uint8_t* active{};
  void* workspace{};
  std::vector<unsigned char> host_workspace;
  ~OrdinaryEigensystem() {
    std::optional<runtime::CudaDeviceScope> device_scope;
    if (device >= 0) device_scope.emplace(device, std::nothrow);
    for (void* pointer : {static_cast<void*>(matrix), static_cast<void*>(x),
                          static_cast<void*>(temporary), static_cast<void*>(values),
                          static_cast<void*>(info), static_cast<void*>(active), workspace})
      (void)runtime::resource_cuda_free(pointer);
  }
};

struct StreamDrain {
  cudaStream_t stream{};
  bool active{true};
  ~StreamDrain() {
    if (active) (void)cudaStreamSynchronize(stream);
  }
};

bool symmetric_finite(const std::vector<double>& matrix, std::size_t n, const char* label = nullptr,
                      std::string* reason = nullptr) {
  if (matrix.size() != n * n) {
    if (reason && label) {
      *reason = std::string(label) + " size=" + std::to_string(matrix.size()) +
                " expected=" + std::to_string(n * n);
    }
    return false;
  }
  if (!finite_values(matrix)) {
    if (reason && label) *reason = std::string(label) + " contains nonfinite entries";
    return false;
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      const double a = matrix[i * n + j];
      const double b = matrix[j * n + i];
      const double diff = std::abs(a - b);
      const double limit = 1e-12 * std::max({1.0, std::abs(a), std::abs(b)});
      if (diff > limit) {
        if (reason && label) {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
                        "%s is asymmetric at (%zu,%zu): diff=%.3e > tol=%.3e (a=%.6e, b=%.6e)",
                        label, i, j, diff, limit, a, b);
          *reason = buf;
        }
        return false;
      }
    }
  return true;
}

std::vector<double> column_major(const std::vector<double>& matrix, std::size_t n) {
  std::vector<double> packed(matrix.size());
  for (std::size_t row = 0; row < n; ++row)
    for (std::size_t column = 0; column < n; ++column)
      packed[column * n + row] = matrix[row * n + column];
  return packed;
}

generativeqc_status prepare(CudaDensityFittingJkPlan& plan, OrdinaryEigensystem*& state,
                            std::string& detail) {
  state = static_cast<OrdinaryEigensystem*>(plan.ordinary_eigensystem);
  if (state) return GENERATIVEQC_STATUS_SUCCESS;
  auto candidate = std::make_unique<OrdinaryEigensystem>();
  candidate->device = plan.device_id;
  candidate->n = plan.nbf;
  const auto n = plan.nbf;
  const auto matrix_bytes = n * n * sizeof(double);
  auto allocate = [&](void** target, std::size_t bytes, const char* name) {
    const auto status = allocate_device(target, bytes, name, detail);
    if (status == GENERATIVEQC_STATUS_SUCCESS) candidate->device_bytes += bytes;
    return status;
  };
  for (double** target : {&candidate->matrix, &candidate->x, &candidate->temporary}) {
    const auto status = allocate(reinterpret_cast<void**>(target), matrix_bytes,
                                 "allocate ordinary CUDA DF AO frame");
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  auto status = allocate(reinterpret_cast<void**>(&candidate->values), n * sizeof(double),
                         "allocate ordinary CUDA DF eigenvalues");
  if (status == GENERATIVEQC_STATUS_SUCCESS)
    status = allocate(reinterpret_cast<void**>(&candidate->info), sizeof(int),
                      "allocate ordinary CUDA DF solver info");
  if (status == GENERATIVEQC_STATUS_SUCCESS)
    status = allocate(reinterpret_cast<void**>(&candidate->active), sizeof(std::uint8_t),
                      "allocate ordinary CUDA DF active mask");
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const eigen_provider::SymmetricEigenQueryRange range{
      1, 1, eigen_provider::Eigenvectors::values_and_vectors};
  eigen_provider::PreparedSymmetricEigenWorkspace prepared;
  const auto sized = eigen_provider::prepare_symmetric_eigen_workspace(
      plan.eigen_handles.view(),
      {eigen_provider::SymmetricEigenFamily::xsyevd, static_cast<std::int64_t>(n), &range, 1},
      candidate->matrix, candidate->values, prepared);
  if (!sized.success())
    return solver_failure(sized.error == eigen_provider::EigenWorkspaceError::provider_failure
                              ? static_cast<cusolverStatus_t>(sized.provider_status)
                              : CUSOLVER_STATUS_INTERNAL_ERROR,
                          "size ordinary CUDA DF AO eigensolver", detail);
  candidate->workspace_bytes = prepared.required().device_bytes;
  candidate->host_workspace_bytes = prepared.required().host_bytes;
  // Both provider requests are bounded before either workspace allocation.
  const auto allowance = df_eigen_workspace_allowance(n);
  if (prepared.admit({allowance, allowance}) != eigen_provider::EigenWorkspaceAdmission::accepted) {
    detail = "ordinary CUDA DF eigensolver exceeds its admitted workspace allowance: device=" +
             std::to_string(candidate->workspace_bytes) +
             ", host=" + std::to_string(candidate->host_workspace_bytes) +
             ", allowance=" + std::to_string(allowance);
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  if (candidate->workspace_bytes) {
    status = allocate(&candidate->workspace, candidate->workspace_bytes,
                      "allocate ordinary CUDA DF solver workspace");
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  candidate->host_workspace.resize(candidate->host_workspace_bytes);
  state = candidate.release();
  plan.ordinary_eigensystem = state;
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Solve the column-major matrix already staged in state.matrix (and X in
 * state.x when generalized). The output frame stays on the device: it is
 * state.temporary after the back-transform, otherwise state.matrix. */
generativeqc_status submit_ordinary_solve(CudaDensityFittingJkPlan& plan,
                                          OrdinaryEigensystem& state, bool generalized,
                                          CudaDfEigenDiagnostic& diagnostic, double*& output,
                                          std::string& detail) {
  namespace trace = runtime::cuda_trace;
  namespace host = runtime::host_trace;
  const auto n = plan.nbf;
  auto error = cudaMemsetAsync(state.active, 1, 1, plan.stream);
  if (error != cudaSuccess) return cuda_failure(error, "activate ordinary DF eigen solve", detail);
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  if (generalized) {
    trace::TraceRegion transform("generalized_transform", plan.stream);
    status = scf_generalized_transform(plan, false, 1, n, state.matrix, state.x, state.temporary,
                                       detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }
  const cuda_execution::EigensolverResources resources{
      plan.stream,
      static_cast<cusolverDnHandle_t>(plan.eigen_handles.view().solver),
      static_cast<cusolverDnParams_t>(plan.eigen_handles.view().parameters),
      nullptr,
      state.workspace,
      state.workspace_bytes,
      state.host_workspace.empty() ? nullptr : state.host_workspace.data(),
      state.host_workspace_bytes};
  {
    host::Region actual_solve("device_eigensolve", n);
    trace::TraceRegion solve("device_eigensolve", plan.stream);
    runtime::df_progress::label("eigen_provider", "cusolverDnXsyevd");
    diagnostic.solver_calls = 1;
    trace::trace_counter("device_eigensolves", 1);
    status = cuda_execution::launch_solver(resources, CudaEigensolverFamily::xsyevd,
                                           static_cast<int>(n), 1, state.matrix, nullptr,
                                           state.values, 0, state.info, state.active);
  }
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    detail = "ordinary CUDA DF Xsyevd submission failed";
    return status;
  }
  output = state.matrix;
  if (generalized) {
    trace::TraceRegion transform("coefficient_backtransform", plan.stream);
    status =
        scf_generalized_transform(plan, true, 1, n, state.matrix, state.x, state.temporary, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    output = state.temporary;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}
}  // namespace

void destroy_ordinary_eigensystem(void*& opaque) noexcept {
  delete static_cast<OrdinaryEigensystem*>(opaque);
  opaque = nullptr;
}
}  // namespace generativeqc::scf::cuda_df

namespace generativeqc::scf {
std::size_t cuda_density_fitting_seed_host_numeric_bytes(const CudaDensityFittingJkPlan* plan) {
  if (!plan) return 0;
  auto bytes =
      runtime::vector_capacities(plan->host_raw_three_center, plan->streamed_raw_three_center,
                                 plan->streamed_inverse_square_roots, plan->metric_full_rank,
                                 plan->metric_effective_rank, plan->metric_response_valid);
  const auto* eigen = static_cast<const cuda_df::OrdinaryEigensystem*>(plan->ordinary_eigensystem);
  if (eigen) bytes = runtime::add_capacity(bytes, runtime::vector_bytes(eigen->host_workspace));
  return runtime::add_capacity(
      bytes, cuda_density_fitting_integral_source_host_bytes(plan->integral_source));
}

generativeqc_status solve_cuda_density_fitting_eigen(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& matrix,
    const std::vector<double>* overlap, const std::vector<double>* orthogonalizer,
    std::vector<double>& eigenvalues, std::vector<double>& coefficients,
    CudaDfEigenDiagnostic& diagnostic, std::string& detail, std::size_t system_index) {
  using namespace cuda_df;
  namespace trace = runtime::cuda_trace;
  namespace host = runtime::host_trace;
  diagnostic = {};
  detail.clear();
  if (df_eigen_outputs_alias(matrix, overlap, orthogonalizer, eigenvalues, coefficients)) {
    detail = "ordinary CUDA DF eigen inputs and outputs must not alias";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  eigenvalues.clear();
  coefficients.clear();
  if (!plan || system_index >= plan->batch_size || plan->nbf == 0 ||
      plan->nbf > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      (overlap == nullptr) != (orthogonalizer == nullptr)) {
    detail = "invalid ordinary CUDA DF eigensolver plan or generalized inputs";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto n = plan->nbf;
  std::string input_reason;
  if (!symmetric_finite(matrix, n, "matrix", &input_reason) ||
      (overlap && (!symmetric_finite(*overlap, n, "overlap", &input_reason) ||
                   !symmetric_finite(*orthogonalizer, n, "orthogonalizer", &input_reason)))) {
    detail =
        "ordinary CUDA DF eigensolve requires finite symmetric AO inputs (" + input_reason + ")";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  auto error = device_scope.status();
  if (error != cudaSuccess) return cuda_failure(error, "select ordinary DF eigen device", detail);
  // Host validation and synchronous publication are deliberately outside a
  // captured SCF graph. Reject capture before allocating or submitting work.
  cudaStreamCaptureStatus capture{};
  error = cudaStreamIsCapturing(plan->stream, &capture);
  if (error != cudaSuccess) return cuda_failure(error, "query ordinary DF eigen stream", detail);
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "ordinary CUDA DF eigen operations require a noncapturing stream";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  trace::TraceOperation operation(
      "production_eigensolve", plan->stream,
      {1, n, plan->naux, plan->integral_source != nullptr, plan->streamed, system_index});
  host::Region endpoint("production_eigensystem", n);
  try {
    (void)df_eigen_device_reservation(n);  // Check all shape arithmetic before allocation.
    diagnostic.workspace_reused = plan->ordinary_eigensystem != nullptr;
    OrdinaryEigensystem* state{};
    auto status = trace::trace_call("workspace_setup", plan->stream,
                                    [&] { return prepare(*plan, state, detail); });
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    diagnostic.device_bytes = state->device_bytes;
    diagnostic.host_workspace_bytes = state->host_workspace_bytes;
    auto packed = column_major(matrix, n);
    auto packed_x = orthogonalizer ? column_major(*orthogonalizer, n) : std::vector<double>{};
    std::vector<double> values(n);
    // Declare the drain after every asynchronous host buffer so failure paths
    // synchronize before those buffers are destroyed, even without profiling.
    StreamDrain drain{plan->stream};
    const auto bytes = n * n * sizeof(double);
    {
      trace::TraceRegion upload("host_to_device", plan->stream);
      error = cudaMemcpyAsync(state->matrix, packed.data(), bytes, cudaMemcpyHostToDevice,
                              plan->stream);
      if (error == cudaSuccess && orthogonalizer)
        error =
            cudaMemcpyAsync(state->x, packed_x.data(), bytes, cudaMemcpyHostToDevice, plan->stream);
      trace::trace_counter("host_to_device_bytes", bytes * (orthogonalizer ? 2 : 1));
    }
    if (error != cudaSuccess) return cuda_failure(error, "upload ordinary DF eigen inputs", detail);
    double* output{};
    status =
        submit_ordinary_solve(*plan, *state, orthogonalizer != nullptr, diagnostic, output, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    {
      trace::TraceRegion download("device_to_host", plan->stream);
      error = cudaMemcpyAsync(packed.data(), output, bytes, cudaMemcpyDeviceToHost, plan->stream);
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(values.data(), state->values, n * sizeof(double),
                                cudaMemcpyDeviceToHost, plan->stream);
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(&diagnostic.solver_info, state->info, sizeof(int),
                                cudaMemcpyDeviceToHost, plan->stream);
      if (error == cudaSuccess) error = cudaStreamSynchronize(plan->stream);
      trace::trace_counter("device_to_host_bytes", bytes + n * sizeof(double) + sizeof(int));
    }
    if (error != cudaSuccess) return cuda_failure(error, "download ordinary DF eigenframe", detail);
    drain.active = false;
    auto vectors = column_major(packed, n);  // Transpose the layout, not the mathematical frame.
    // Canonicalize detached successful pairs only; nonzero info still rejects
    // the original provider failure, and device residual/metric gates remain.
    if (diagnostic.solver_info == 0) (void)solver::order_eigenpairs(values, vectors, n);
    {
      host::Region validation("eigenframe_validation", n);
      if (!validate_cuda_density_fitting_eigen_frame(plan, matrix, overlap, values, vectors,
                                                     diagnostic, detail))
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    }
    eigenvalues = std::move(values);
    coefficients = std::move(vectors);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    detail = "ordinary CUDA DF eigensystem allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::overflow_error& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (const std::runtime_error& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_CUDA_ERROR;
  }
}

generativeqc_status solve_cuda_density_fitting_eigen_resident(
    CudaDensityFittingJkPlan* plan, const double* matrix, const std::vector<double>& orthogonalizer,
    CudaDfResidentEigenframe& frame, std::string& detail) {
  using namespace cuda_df;
  namespace trace = runtime::cuda_trace;
  frame = {};
  detail.clear();
  std::string input_reason;
  if (!plan || !matrix || plan->nbf == 0 ||
      plan->nbf > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      !symmetric_finite(orthogonalizer, plan->nbf, "orthogonalizer", &input_reason)) {
    detail =
        input_reason.empty()
            ? "invalid resident CUDA DF eigensolver plan or orthogonalizer"
            : "invalid resident CUDA DF eigensolver plan or orthogonalizer (" + input_reason + ")";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto n = plan->nbf;
  runtime::CudaDeviceScope device_scope(plan->device_id, std::nothrow);
  auto error = device_scope.status();
  if (error != cudaSuccess) return cuda_failure(error, "select resident DF eigen device", detail);
  cudaStreamCaptureStatus capture{};
  error = cudaStreamIsCapturing(plan->stream, &capture);
  if (error != cudaSuccess) return cuda_failure(error, "query resident DF eigen stream", detail);
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "resident CUDA DF eigen operations require a noncapturing stream";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  trace::TraceOperation operation(
      "resident_eigensolve", plan->stream,
      {1, n, plan->naux, plan->integral_source != nullptr, plan->streamed});
  try {
    (void)df_eigen_device_reservation(n);
    OrdinaryEigensystem* state{};
    auto status = prepare(*plan, state, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    const auto packed_x = column_major(orthogonalizer, n);
    StreamDrain drain{plan->stream};
    const auto bytes = n * n * sizeof(double);
    // The staged copy keeps the caller's matrix intact for its own validation.
    error = cudaMemcpyAsync(state->matrix, matrix, bytes, cudaMemcpyDeviceToDevice, plan->stream);
    if (error == cudaSuccess)
      error =
          cudaMemcpyAsync(state->x, packed_x.data(), bytes, cudaMemcpyHostToDevice, plan->stream);
    trace::trace_counter("host_to_device_bytes", bytes);
    if (error != cudaSuccess) return cuda_failure(error, "stage resident DF eigen inputs", detail);
    CudaDfEigenDiagnostic diagnostic;
    double* output{};
    status = submit_ordinary_solve(*plan, *state, true, diagnostic, output, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    // Pageable X must survive its upload; the frame itself stays resident.
    error = cudaStreamSynchronize(plan->stream);
    if (error != cudaSuccess) return cuda_failure(error, "finish resident DF eigensolve", detail);
    drain.active = false;
    frame = {output, state->values, state->info};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    detail = "resident CUDA DF eigensystem allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::overflow_error& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (const std::runtime_error& error) {
    detail = error.what();
    return GENERATIVEQC_STATUS_CUDA_ERROR;
  }
}
}  // namespace generativeqc::scf
