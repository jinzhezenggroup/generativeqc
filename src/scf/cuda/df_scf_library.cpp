#include "scf/cuda/df_scf_library.hpp"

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
#include "runtime/host_component_trace.hpp"
#include "scf/cuda/df_plan_internal.hpp"
#include "scf/cuda/df_runtime.hpp"
#include "scf/cuda/eigensolver.hpp"
#include "scf/cuda_density_fitting_eigen.hpp"
#include "solver/cuda/cholesky_provider.hpp"
#include "solver/cuda/generalized_eigen.hpp"
#include "solver/cuda/symmetric_eigen_provider.hpp"
#include "solver/cuda/symmetric_eigen_workspace.hpp"

namespace generativeqc::scf::cuda_df {
namespace eigen_provider = ::generativeqc::solver::cuda;

generativeqc_status recover_scf_capture(cudaStream_t stream, cudaError_t capture_error,
                                        generativeqc_status iteration_status,
                                        bool& capture_rejected, std::string& detail) {
  const auto expected = [](cudaError_t error) {
    // CUDA assigns stable ABI values 900/901 to unsupported/invalidated stream
    // capture. Compare the values so compatible runtimes need not spell the
    // optional enum names in their public headers.
    const int value = static_cast<int>(error);
    return error == cudaSuccess || value == 900 || value == 901 || error == cudaErrorNotSupported;
  };
  // Assigning a local cudaSuccess does not clear the runtime's last-error
  // slot. Otherwise the next successful generated tile launch can still fail
  // its cudaPeekAtLastError check with the abandoned capture's error 901.
  const auto pending = cudaGetLastError();
  if (!expected(pending)) return cuda_failure(pending, "CUDA DF capture pending error", detail);
  if (!expected(capture_error))
    return cuda_failure(capture_error, "CUDA DF capture failure", detail);
  // A library can report failure without setting CUDA's last-error slot.
  // Preserve that failure unless an explicit capture/mode error explains it;
  // in particular a solver allocation failure must never become a retry.
  if (iteration_status != GENERATIVEQC_STATUS_SUCCESS &&
      (iteration_status != GENERATIVEQC_STATUS_CUDA_ERROR ||
       (capture_error == cudaSuccess && pending == cudaSuccess)))
    return iteration_status;
  cudaStreamCaptureStatus capture{};
  const auto status = cudaStreamIsCapturing(stream, &capture);
  if (status != cudaSuccess) return cuda_failure(status, "query recovered DF stream", detail);
  if (capture != cudaStreamCaptureStatusNone) {
    detail = "CUDA DF capture must be ended before ordinary execution";
    return GENERATIVEQC_STATUS_CUDA_ERROR;
  }
  capture_rejected = true;
  detail.clear();
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status prepare_df_blas(CudaDensityFittingJkPlan& plan, std::string& detail) {
  if (plan.blas || !plan.stream) {
    detail = "invalid prepared CUDA DF provider lifetime";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  auto status = cublasCreate(&plan.blas);
  if (status == CUBLAS_STATUS_SUCCESS) status = cublasSetStream(plan.blas, plan.stream);
  if (status == CUBLAS_STATUS_SUCCESS)
    status = cublasSetPointerMode(plan.blas, CUBLAS_POINTER_MODE_HOST);
  return status == CUBLAS_STATUS_SUCCESS
             ? GENERATIVEQC_STATUS_SUCCESS
             : blas_failure(status, "initialize CUDA DF cuBLAS", detail);
}

void release_df_blas(CudaDensityFittingJkPlan& plan) noexcept {
  if (plan.blas) (void)cublasDestroy(plan.blas);
  plan.blas = nullptr;
}

generativeqc_status scf_metric_cholesky(CudaDensityFittingJkPlan& plan, double* matrix,
                                        void* scratch, std::size_t scratch_bytes, int* info,
                                        bool& admitted, std::string& detail) {
  admitted = false;
  auto* const handle = plan.eigen_handles.view().solver;
  const auto n = static_cast<int>(plan.naux);
  int elements = 0;
  auto status = static_cast<cusolverStatus_t>(
      eigen_provider::query_lower_cholesky(handle, n, matrix, elements));
  if (status != CUSOLVER_STATUS_SUCCESS)
    return solver_failure(status, "query DF metric Cholesky workspace", detail);
  if (elements < 0 || static_cast<std::size_t>(elements) > scratch_bytes / sizeof(double))
    return GENERATIVEQC_STATUS_SUCCESS;
  status = static_cast<cusolverStatus_t>(eigen_provider::launch_lower_cholesky(
      handle, n, matrix, static_cast<double*>(scratch), elements, info));
  if (status != CUSOLVER_STATUS_SUCCESS)
    return solver_failure(status, "factor DF metric Cholesky", detail);
  admitted = true;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status scf_metric_lower_solve(CudaDensityFittingJkPlan& plan, std::size_t columns,
                                           const double* lower, double* values,
                                           std::string& detail) {
  if (!columns || columns > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    detail = "invalid DF metric triangular solve extent";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto n = static_cast<int>(plan.naux);
  const double one = 1.0;
  const auto status =
      cublasDtrsm(plan.blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                  CUBLAS_DIAG_NON_UNIT, n, static_cast<int>(columns), &one, lower, n, values, n);
  return status == CUBLAS_STATUS_SUCCESS
             ? GENERATIVEQC_STATUS_SUCCESS
             : blas_failure(status, "solve DF metric lower factor", detail);
}

generativeqc_status scf_occupied_gram(CudaDensityFittingJkPlan& plan, std::size_t columns,
                                      std::size_t reduction, double weight, const double* factor,
                                      double* output, bool lower_triangle, bool& wrote_lower,
                                      const char* failure_context, std::string& detail) {
  wrote_lower = false;
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!plan.blas || !factor || !output || !columns || !reduction || columns > limit ||
      reduction > limit) {
    detail = "invalid prepared CUDA DF occupied Gram view";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto n = static_cast<int>(columns), k = static_cast<int>(reduction);
  const double zero = 0;
  // Keep the incumbent lower-triangle SYRK contract on toolchains that
  // provide it. A full GEMM remains the exact original unsupported fallback.
  const auto submit = [&]<class Handle>(Handle handle) {
    if constexpr (requires {
                    cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, k, &weight, factor,
                                k, &zero, output, n);
                  }) {
      if (lower_triangle) {
        wrote_lower = true;
        return cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, k, &weight, factor, k,
                           &zero, output, n);
      }
    }
    return cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, k, &weight, factor, k, factor, k,
                       &zero, output, n);
  };
  const auto status = submit(plan.blas);
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(status, failure_context, detail);
}

generativeqc_status scf_matrix_product_view(
    CudaDensityFittingJkPlan& plan, bool transpose_left, bool transpose_right, std::size_t rows,
    std::size_t columns, std::size_t reduction, const double* left, std::size_t left_ld,
    const double* right, std::size_t right_ld, double* output, std::size_t output_ld, double alpha,
    double beta, const char* failure_context, std::string& detail) {
  // Validate native dimensions before narrowing. Exact storage strides and
  // alpha/beta are preserved; no hidden transpose, packing or fallback occurs.
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!plan.blas || !left || !right || !output || !rows || !columns || !reduction ||
      std::max({rows, columns, reduction, left_ld, right_ld, output_ld}) > limit ||
      left_ld < (transpose_left ? reduction : rows) ||
      right_ld < (transpose_right ? columns : reduction) || output_ld < rows) {
    detail = "invalid prepared CUDA DF matrix product view";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const cublasStatus_t status =
      cublasDgemm(plan.blas, transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
                  transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, static_cast<int>(rows),
                  static_cast<int>(columns), static_cast<int>(reduction), &alpha, left,
                  static_cast<int>(left_ld), right, static_cast<int>(right_ld), &beta, output,
                  static_cast<int>(output_ld));
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(status, failure_context, detail);
}

generativeqc_status scf_matrix_product_batched_view(CudaDensityFittingJkPlan& plan,
                                                    const ScfMatrixBatchView& view,
                                                    const char* failure_context,
                                                    std::string& detail) {
  constexpr auto dimension_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  constexpr auto stride_limit = static_cast<std::size_t>(std::numeric_limits<long long>::max());
  if (!plan.blas || !view.left.data || !view.right.data || !view.output.data || !view.rows ||
      !view.columns || !view.reduction || !view.batches ||
      std::max({view.rows, view.columns, view.reduction, view.batches, view.left.leading_dimension,
                view.right.leading_dimension, view.output.leading_dimension}) > dimension_limit ||
      std::max({view.left.batch_stride, view.right.batch_stride, view.output.batch_stride}) >
          stride_limit ||
      view.left.leading_dimension < (view.transpose_left ? view.reduction : view.rows) ||
      view.right.leading_dimension < (view.transpose_right ? view.columns : view.reduction) ||
      view.output.leading_dimension < view.rows) {
    detail = "invalid prepared CUDA DF batched matrix product view";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // Bound the full physical byte span before vendor pointer arithmetic. Inputs
  // may broadcast or share read-only storage; writable batch spans are disjoint.
  const auto valid_span = [&](const double* data, std::size_t physical_rows,
                              std::size_t physical_columns, std::size_t ld, std::size_t stride,
                              bool writable) {
    constexpr auto limit =
        static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(double);
    if (physical_rows > limit || (physical_columns - 1) > (limit - physical_rows) / ld)
      return false;
    const auto matrix_span = (physical_columns - 1) * ld + physical_rows;
    if (view.batches > 1 && writable && stride < matrix_span) return false;
    if (stride && view.batches - 1 > (limit - matrix_span) / stride) return false;
    const auto bytes = ((view.batches - 1) * stride + matrix_span) * sizeof(double);
    return reinterpret_cast<std::uintptr_t>(data) <=
           std::numeric_limits<std::uintptr_t>::max() - bytes;
  };
  if (!valid_span(view.left.data, view.transpose_left ? view.reduction : view.rows,
                  view.transpose_left ? view.rows : view.reduction, view.left.leading_dimension,
                  view.left.batch_stride, false) ||
      !valid_span(view.right.data, view.transpose_right ? view.columns : view.reduction,
                  view.transpose_right ? view.reduction : view.columns,
                  view.right.leading_dimension, view.right.batch_stride, false) ||
      !valid_span(view.output.data, view.rows, view.columns, view.output.leading_dimension,
                  view.output.batch_stride, true)) {
    detail = "invalid prepared CUDA DF batched matrix product span";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const cublasStatus_t status = cublasDgemmStridedBatched(
      plan.blas, view.transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
      view.transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, static_cast<int>(view.rows),
      static_cast<int>(view.columns), static_cast<int>(view.reduction), &view.alpha, view.left.data,
      static_cast<int>(view.left.leading_dimension), static_cast<long long>(view.left.batch_stride),
      view.right.data, static_cast<int>(view.right.leading_dimension),
      static_cast<long long>(view.right.batch_stride), &view.beta, view.output.data,
      static_cast<int>(view.output.leading_dimension),
      static_cast<long long>(view.output.batch_stride), static_cast<int>(view.batches));
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(status, failure_context, detail);
}

generativeqc_status scf_matrix_product_view_fp32(
    CudaDensityFittingJkPlan& plan, bool transpose_left, bool transpose_right, std::size_t rows,
    std::size_t columns, std::size_t reduction, const float* left, std::size_t left_ld,
    const float* right, std::size_t right_ld, float* output, std::size_t output_ld, float alpha,
    float beta, const char* failure_context, std::string& detail) {
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (!plan.blas || !left || !right || !output || !rows || !columns || !reduction ||
      std::max({rows, columns, reduction, left_ld, right_ld, output_ld}) > limit ||
      left_ld < (transpose_left ? reduction : rows) ||
      right_ld < (transpose_right ? columns : reduction) || output_ld < rows) {
    detail = "invalid prepared CUDA DF FP32 matrix product view";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const cublasStatus_t status =
      cublasSgemm(plan.blas, transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
                  transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, static_cast<int>(rows),
                  static_cast<int>(columns), static_cast<int>(reduction), &alpha, left,
                  static_cast<int>(left_ld), right, static_cast<int>(right_ld), &beta, output,
                  static_cast<int>(output_ld));
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(status, failure_context, detail);
}

generativeqc_status scf_matrix_product_batched_view_fp32(CudaDensityFittingJkPlan& plan,
                                                         const ScfMatrixBatchViewFp32& view,
                                                         const char* failure_context,
                                                         std::string& detail) {
  constexpr auto dimension_limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  constexpr auto stride_limit = static_cast<std::size_t>(std::numeric_limits<long long>::max());
  if (!plan.blas || !view.left.data || !view.right.data || !view.output.data || !view.rows ||
      !view.columns || !view.reduction || !view.batches ||
      std::max({view.rows, view.columns, view.reduction, view.batches, view.left.leading_dimension,
                view.right.leading_dimension, view.output.leading_dimension}) > dimension_limit ||
      std::max({view.left.batch_stride, view.right.batch_stride, view.output.batch_stride}) >
          stride_limit ||
      view.left.leading_dimension < (view.transpose_left ? view.reduction : view.rows) ||
      view.right.leading_dimension < (view.transpose_right ? view.columns : view.reduction) ||
      view.output.leading_dimension < view.rows) {
    detail = "invalid prepared CUDA DF FP32 batched matrix product view";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto valid_span = [&](const float* data, std::size_t physical_rows,
                              std::size_t physical_columns, std::size_t ld, std::size_t stride,
                              bool writable) {
    constexpr auto limit =
        static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
    if (physical_rows > limit || (physical_columns - 1) > (limit - physical_rows) / ld)
      return false;
    const auto matrix_span = (physical_columns - 1) * ld + physical_rows;
    if (view.batches > 1 && writable && stride < matrix_span) return false;
    if (stride && view.batches - 1 > (limit - matrix_span) / stride) return false;
    const auto bytes = ((view.batches - 1) * stride + matrix_span) * sizeof(float);
    return reinterpret_cast<std::uintptr_t>(data) <=
           std::numeric_limits<std::uintptr_t>::max() - bytes;
  };
  if (!valid_span(view.left.data, view.transpose_left ? view.reduction : view.rows,
                  view.transpose_left ? view.rows : view.reduction, view.left.leading_dimension,
                  view.left.batch_stride, false) ||
      !valid_span(view.right.data, view.transpose_right ? view.columns : view.reduction,
                  view.transpose_right ? view.reduction : view.columns,
                  view.right.leading_dimension, view.right.batch_stride, false) ||
      !valid_span(view.output.data, view.rows, view.columns, view.output.leading_dimension,
                  view.output.batch_stride, true)) {
    detail = "invalid prepared CUDA DF FP32 batched matrix product span";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const cublasStatus_t status = cublasSgemmStridedBatched(
      plan.blas, view.transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
      view.transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, static_cast<int>(view.rows),
      static_cast<int>(view.columns), static_cast<int>(view.reduction), &view.alpha, view.left.data,
      static_cast<int>(view.left.leading_dimension), static_cast<long long>(view.left.batch_stride),
      view.right.data, static_cast<int>(view.right.leading_dimension),
      static_cast<long long>(view.right.batch_stride), &view.beta, view.output.data,
      static_cast<int>(view.output.leading_dimension),
      static_cast<long long>(view.output.batch_stride), static_cast<int>(view.batches));
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(status, failure_context, detail);
}

generativeqc_status scf_gemm_strided(CudaDensityFittingJkPlan& plan, bool transpose_left,
                                     std::size_t batch_size, std::size_t nbf, const double* left,
                                     std::size_t left_stride, const double* right,
                                     std::size_t right_stride, double* output,
                                     std::size_t output_stride, double alpha, double beta,
                                     const char* failure_context, std::string& detail) {
  return scf_matrix_product_batched_view(plan,
                                         {{left, nbf, left_stride},
                                          {right, nbf, right_stride},
                                          {output, nbf, output_stride},
                                          nbf,
                                          nbf,
                                          nbf,
                                          batch_size,
                                          transpose_left,
                                          false,
                                          alpha,
                                          beta},
                                         failure_context, detail);
}

generativeqc_status scf_gemm(CudaDensityFittingJkPlan& plan, bool transpose_left,
                             std::size_t batch_size, std::size_t nbf, const double* left,
                             const double* right, double* output, std::string& detail) {
  const std::size_t matrix_elements = nbf * nbf;
  return scf_gemm_strided(plan, transpose_left, batch_size, nbf, left, matrix_elements, right,
                          matrix_elements, output, matrix_elements, 1.0, 0.0,
                          "CUDA DF device matrix product", detail);
}

generativeqc_status scf_generalized_transform(CudaDensityFittingJkPlan& plan, bool recovery,
                                              std::size_t batch_size, std::size_t nbf,
                                              double* matrix, const double* orthogonalizer,
                                              double* temporary, std::string& detail) {
  namespace shared = ::generativeqc::solver;
  const shared::GeneralizedEigenDomain domain{
      nbf, batch_size, batch_size, shared::GeneralizedEigenLayout::column_major, batch_size};
  if (!domain.valid()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto extent = domain.matrix_extent();
  const shared::GeneralizedEigenMatrices matrices{
      matrix, orthogonalizer, temporary, matrix, temporary, extent, extent, extent, extent, extent};
  const eigen_provider::GeneralizedEigenLowering lowering{domain, plan.blas, matrices};
  constexpr auto basis = shared::GeneralizedEigenBasis::canonical_x;
  const auto status = recovery ? shared::recover_generalized_eigen(basis, lowering)
                               : shared::reduce_generalized_eigen(basis, lowering);
  return status == CUBLAS_STATUS_SUCCESS ? GENERATIVEQC_STATUS_SUCCESS
                                         : blas_failure(static_cast<cublasStatus_t>(status),
                                                        "CUDA DF device matrix product", detail);
}

generativeqc_status setup_device_solver(CudaDensityFittingJkPlan& plan, std::size_t nbf,
                                        std::size_t batch_size, double* eigensystem,
                                        double* eigenvalues, DeviceSolver& solver,
                                        std::string& detail) {
  cusolverStatus_t status = static_cast<cusolverStatus_t>(solver.handles.create());
  if (status == CUSOLVER_STATUS_SUCCESS) {
    status = static_cast<cusolverStatus_t>(solver.handles.bind_stream(plan.stream));
  }
  solver.xsyev = nbf > 32;
  if (status == CUSOLVER_STATUS_SUCCESS && !solver.xsyev) {
    status = static_cast<cusolverStatus_t>(solver.handles.configure_jacobi(1.0e-13, 100, 1));
  } else if (status == CUSOLVER_STATUS_SUCCESS) {
    status = static_cast<cusolverStatus_t>(solver.handles.create_parameters());
  }
  if (status != CUSOLVER_STATUS_SUCCESS) {
    return solver_failure(status, "initialize CUDA DF SCF eigensolver", detail);
  }
  const auto family = solver.xsyev ? eigen_provider::SymmetricEigenFamily::xsyev_batched
                                   : eigen_provider::SymmetricEigenFamily::jacobi_batched;
  const eigen_provider::SymmetricEigenQueryRange range{
      static_cast<std::int64_t>(batch_size), static_cast<std::int64_t>(batch_size),
      eigen_provider::Eigenvectors::values_and_vectors};
  eigen_provider::PreparedSymmetricEigenWorkspace prepared;
  const auto queried = eigen_provider::prepare_symmetric_eigen_workspace(
      solver.handles.view(), {family, static_cast<std::int64_t>(nbf), &range, 1}, eigensystem,
      eigenvalues, prepared);
  eigen_provider::EigenWorkspaceLimits limits;
  limits.require_device = true;
  if (!queried.success() ||
      prepared.admit(limits) != eigen_provider::EigenWorkspaceAdmission::accepted) {
    return solver_failure(
        queried.error == eigen_provider::EigenWorkspaceError::provider_failure
            ? static_cast<cusolverStatus_t>(queried.provider_status)
            : CUSOLVER_STATUS_INTERNAL_ERROR,
        solver.xsyev ? "size CUDA DF SCF generic eigensolver" : "size CUDA DF SCF eigensolver",
        detail);
  }
  const auto device_bytes = prepared.required().device_bytes;
  const auto host_bytes = prepared.required().host_bytes;
  solver.lwork = prepared.required().jacobi_elements;
  solver.workspace_bytes = device_bytes;
  solver.host_workspace_bytes = host_bytes;
  runtime::df_progress::number("compact_solver_workspace_bytes", device_bytes);
  runtime::df_progress::number("compact_solver_workspace_allowance",
                               df_scf_workspace_allowance(nbf, batch_size));
  // Compact DF historically bounds device workspace only; host allocation and
  // its diagnostics remain explicit rather than silently adding a new cap.
  limits.device_bytes = df_scf_workspace_allowance(nbf, batch_size);
  if (prepared.admit(limits) != eigen_provider::EigenWorkspaceAdmission::accepted) {
    detail = solver.xsyev ? "CUDA DF SCF generic eigensolver query exceeds its planned workspace"
                          : "CUDA DF SCF eigensolver query exceeds its planned workspace";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
  if (!solver.xsyev)
    return allocate_device(reinterpret_cast<void**>(&solver.workspace), device_bytes,
                           "allocate CUDA DF SCF eigensolver workspace", detail);
  generativeqc_status allocation =
      allocate_device(reinterpret_cast<void**>(&solver.workspace), device_bytes,
                      "allocate CUDA DF SCF generic eigensolver workspace", detail);
  if (allocation != GENERATIVEQC_STATUS_SUCCESS) return allocation;
  if (host_bytes != 0) {
    solver.host_workspace = std::malloc(host_bytes);
    if (solver.host_workspace == nullptr) {
      detail = "host allocation for CUDA DF SCF generic eigensolver failed";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status solve_device_batch(CudaDensityFittingJkPlan& plan, DeviceSolver& solver,
                                       std::size_t nbf, std::size_t batch_size, double* eigensystem,
                                       double* eigenvalues, int* info, std::string& detail) {
  // Capture counts describe submitted graph nodes. Actual graph iterations
  // remain the device readback count; only ordinary calls receive event timing.
  runtime::cuda_trace::TraceOperation trace(
      "compact_eigensolve", plan.stream,
      {batch_size, nbf, plan.naux, plan.integral_source != nullptr, plan.streamed});
  runtime::cuda_trace::trace_counter("eigensystems", batch_size);
  runtime::cuda_trace::trace_counter("retained_solver_device_workspace_bytes",
                                     solver.workspace_bytes);
  runtime::cuda_trace::trace_counter("retained_solver_host_workspace_bytes",
                                     solver.host_workspace_bytes);
  runtime::df_progress::label("eigen_provider",
                              solver.xsyev ? "cusolverDnXsyevBatched" : "cusolverDnDsyevjBatched");
  cusolverStatus_t status = CUSOLVER_STATUS_SUCCESS;
  // All descriptors, occupation buffers and workspaces were prepared once.
  // The provider call can itself block on queued GPU work or perform host
  // orchestration. Keep its host interval separate from the eigensolve's GPU
  // events: their difference is not an unmeasured CPU eigenframe validation.
  runtime::host_trace::Region provider("compact_eigensolve_provider", nbf);
  const auto family = solver.xsyev ? eigen_provider::SymmetricEigenFamily::xsyev_batched
                                   : eigen_provider::SymmetricEigenFamily::jacobi_batched;
  eigen_provider::SymmetricEigenWorkspaceBinding binding;
  if (!eigen_provider::bind_symmetric_eigen_workspace(
          {solver.handles.view().solver, solver.handles.view().parameters,
           solver.handles.view().jacobi, solver.workspace, solver.workspace_bytes,
           solver.host_workspace, solver.host_workspace_bytes},
          {0, 0, solver.lwork}, family, eigen_provider::JacobiWorkspaceExtent::queried_elements,
          binding)) {
    detail = "invalid CUDA DF SCF eigensolver workspace binding";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  status = static_cast<cusolverStatus_t>(eigen_provider::launch_symmetric_eigen(
      binding.resources, family,
      {static_cast<std::int64_t>(nbf), static_cast<std::int64_t>(batch_size),
       eigen_provider::Eigenvectors::values_and_vectors},
      eigensystem, eigenvalues, info, binding.jacobi_elements));
  return status == CUSOLVER_STATUS_SUCCESS
             ? GENERATIVEQC_STATUS_SUCCESS
             : solver_failure(status, "CUDA DF SCF eigensolve", detail);
}

}  // namespace generativeqc::scf::cuda_df
