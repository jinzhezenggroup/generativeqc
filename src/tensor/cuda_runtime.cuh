// Prepared TensorIR executor support. Scientific equations are emitted from
// TensorIR; this header owns CUDA resources, error boundaries and measurements.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../runtime/allocation_measurement.hpp"
#include "../runtime/cuda_resources.cuh"
#include "cuda_error.hpp"
#include "metrics.hpp"

namespace generativeqc_tensor {
using I = int64_t;

inline void blas_check(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_ALLOC_FAILED) throw DeviceAllocationError("cuBLAS allocation failed");
  if (status != CUBLAS_STATUS_SUCCESS)
    throw DeviceRuntimeError("cuBLAS status " + std::to_string(status));
}
inline void error_text(char* out, size_t size, const char* text) noexcept {
  if (out && size) std::snprintf(out, size, "%s", text);
}

struct Context {
  int device = 0;
  unsigned char* arena = nullptr;
  int* error = nullptr;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr, section_begin = nullptr, section_end = nullptr;
  Metrics metrics;
  size_t free_before_prepare = 0;
  std::mutex mutex;
  bool static_ready = true;

  // All allocations and event/handle creation happen here. No run() path
  // allocates buffers or creates cuBLAS handles, even for partial tiles.
  void prepare(int ordinal, int major, int minor, size_t bytes, size_t error_offset,
               size_t library_offset, size_t library_bytes, size_t provider_bytes,
               bool needs_blas) {
    std::lock_guard<std::mutex> allocation_lock(
        generativeqc::runtime::allocation_measurement_mutex);
    device = ordinal;
    generativeqc::runtime::CudaDeviceScope guard(device, cuda_check);
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, device));
    if (property.major != major || property.minor != minor)
      throw std::runtime_error("tensor plan/device architecture mismatch");
    size_t before = 0, after = 0, total = 0;
    cuda_check(cudaMemGetInfo(&before, &total));
    free_before_prepare = before;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (needs_blas) {
      // A supplied workspace does not release cuBLAS's internal retained
      // allocations (64 MiB plus small buffers on the audited provider).
      // Charge a configurable allowance and check it before allocating tensor
      // storage. Preparation/destruction are serialized by the Python owner
      // so another owned handle cannot distort this conservative device delta.
      size_t provider_before = 0, provider_after = 0;
      cuda_check(cudaMemGetInfo(&provider_before, &total));
      blas_check(cublasCreate(&handle));
      cuda_check(cudaMemGetInfo(&provider_after, &total));
      metrics.provider_retained_bytes =
          provider_before > provider_after ? provider_before - provider_after : 0;
      if (metrics.provider_retained_bytes > provider_bytes)
        throw std::runtime_error(
            "cuBLAS retained allocations exceed the provider allowance: observed " +
            std::to_string(metrics.provider_retained_bytes) + " bytes, allowed " +
            std::to_string(provider_bytes));
    }
    bool host_oom = false;
    const auto allocation_status = generativeqc::runtime::resource_cuda_malloc(
        reinterpret_cast<void**>(&arena), bytes, &host_oom);
    // Host bookkeeping failure must not trigger a smaller-device-arena retry.
    if (host_oom) throw std::bad_alloc();
    cuda_check(allocation_status);
    error = reinterpret_cast<int*>(arena + error_offset);
    metrics.owned_device_bytes = bytes;
    if (needs_blas) {
      blas_check(cublasSetStream(handle, stream));
      blas_check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
      blas_check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
      // A newly created cuBLAS handle defaults to disallowing atomics. Rely on
      // that contract instead of requiring the optional atomics-mode controls.
      // SetStream resets the workspace; install our counted workspace
      // only after the final stream binding. A zero-byte workspace is a
      // valid conservative path; retained provider storage is budgeted above.
      blas_check(cublasSetWorkspace(handle, arena + library_offset, library_bytes));
    }
    cuda_check(cudaEventCreate(&begin));
    cuda_check(cudaEventCreate(&end));
    cuda_check(cudaEventCreate(&section_begin));
    cuda_check(cudaEventCreate(&section_end));
    cuda_check(cudaMemGetInfo(&after, &total));
    metrics.prepare_device_delta = before > after ? before - after : 0;
  }

  uint64_t device_delta() const {
    size_t available = 0, total = 0;
    cuda_check(cudaMemGetInfo(&available, &total));
    return free_before_prepare > available ? free_before_prepare - available : 0;
  }

  void check_device() const {
    int current = -1;
    cuda_check(cudaGetDevice(&current));
    if (current != device) throw std::runtime_error("tensor plan/current device mismatch");
  }
  // Method owners inspect provider capability without borrowing its vendor handle.
  bool has_matrix_provider() const noexcept { return handle != nullptr; }

  // The prepared provider owns its version query, not the post-HF method.
  int provider_version() const {
    int version = 0;
    blas_check(cublasGetVersion(handle, &version));
    return version;
  }
  template <class F>
  void section(bool profile, double& ms, F operation) {
    if (profile) cuda_check(cudaEventRecord(section_begin, stream));
    // Synchronized sections frequently stage async D2H/H2D transfers into
    // caller stack locals; drain the stream on exception unwind so no async
    // transfer outlives those host buffers. Keep the guard local to Context so
    // host-stub probes extracting struct Context remain self-contained.
    struct SectionStreamDrain {
      cudaStream_t stream;
      bool active;
      ~SectionStreamDrain() noexcept {
        if (active && stream != nullptr) {
          (void)cudaStreamSynchronize(stream);
        }
      }
    } drain{stream, profile};
    operation();
    if (profile) {
      cuda_check(cudaEventRecord(section_end, stream));
      cuda_check(cudaEventSynchronize(section_end));
      drain.active = false;
      float elapsed = 0;
      cuda_check(cudaEventElapsedTime(&elapsed, section_begin, section_end));
      ms += elapsed;
    }
  }
  ~Context() {
    std::lock_guard<std::mutex> allocation_lock(
        generativeqc::runtime::allocation_measurement_mutex);
    // Cleanup remains nonthrowing, including partial preparation failures.
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    if (stream) cudaStreamSynchronize(stream);
    if (handle) cublasDestroy(handle);
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (section_begin) cudaEventDestroy(section_begin);
    if (section_end) cudaEventDestroy(section_end);
    if (arena) generativeqc::runtime::resource_cuda_free(arena);
    if (stream) cudaStreamDestroy(stream);
    cudaSetDevice(previous);
  }
};

#if defined(__CUDACC__)
template <class T>
__device__ inline T finite(T value, int* error, int node) {
  if (!isfinite(value)) atomicCAS(error, 0, node + 1);
  return value;
}
__device__ inline double quotient(double a, double b, int* error, int node) {
  if (b == 0.0) {
    atomicCAS(error, 0, -(node + 1));
    return 0.0;
  }
  return finite(__ddiv_rn(a, b), error, node);
}
__device__ inline float quotient(float a, float b, int* error, int node) {
  if (b == 0.0f) {
    atomicCAS(error, 0, -(node + 1));
    return 0.0f;
  }
  return finite(__fdiv_rn(a, b), error, node);
}
template <class T>
static __global__ void check_finite(const T* values, I count, int* error, int node) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += I(blockDim.x) * gridDim.x) {
    (void)finite(values[i], error, node);
  }
}
__device__ inline void atomic_add_real(float* address, float value) {
  auto* addr_as_i = reinterpret_cast<int*>(address);
  int old = *addr_as_i, assumed;
  do {
    assumed = old;
    float updated = __fadd_rn(__int_as_float(assumed), value);
    old = atomicCAS(addr_as_i, assumed, __float_as_int(updated));
  } while (assumed != old);
}
__device__ inline void atomic_add_real(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
  auto* addr_as_ull = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *addr_as_ull, assumed;
  do {
    assumed = old;
    double updated = __dadd_rn(__longlong_as_double(static_cast<long long>(assumed)), value);
    old = atomicCAS(addr_as_ull, assumed,
                    static_cast<unsigned long long>(__double_as_longlong(updated)));
  } while (assumed != old);
#else
  atomicAdd(address, value);
#endif
}
__device__ inline void atomic_max_real(float* address, float value) {
  auto* addr_as_i = reinterpret_cast<int*>(address);
  int old = *addr_as_i, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= value) break;
    old = atomicCAS(addr_as_i, assumed, __float_as_int(value));
  } while (assumed != old);
}
__device__ inline void atomic_max_real(double* address, double value) {
  auto* addr_as_ull = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *addr_as_ull, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(static_cast<long long>(assumed)) >= value) break;
    old = atomicCAS(addr_as_ull, assumed,
                    static_cast<unsigned long long>(__double_as_longlong(value)));
  } while (assumed != old);
}
inline unsigned blocks(I count, int threads) {
  // A grid-stride loop bounds the grid, including on older CUDA devices.
  return static_cast<unsigned>(std::min<I>((count + threads - 1) / threads, 65535));
}
static __global__ void check_scale(double* values, I count, double scale, int* error, int node) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += I(blockDim.x) * gridDim.x) {
    double value = finite(values[i], error, node);
    values[i] = finite(__dmul_rn(value, scale), error, node);
  }
}

static __global__ void check_scale(float* values, I count, float scale, int* error, int node) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += I(blockDim.x) * gridDim.x) {
    float value = finite(values[i], error, node);
    values[i] = finite(__fmul_rn(value, scale), error, node);
  }
}

static __global__ void convert_fp64_to_fp32_kernel(const double* source, float* target, I count,
                                                   int* error, int node) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += I(blockDim.x) * gridDim.x) {
    const double input = finite(source[i], error, node);
    target[i] = finite(__double2float_rn(input), error, node);
  }
}

/** Explicit TensorIR FP64->FP32 cast boundary for native compiler-owned consumers. */
inline void convert_fp64_to_fp32(Context& context, const double* source, float* target, I count,
                                 int node) {
  if (count <= 0) return;
  convert_fp64_to_fp32_kernel<<<blocks(count, 256), 256, 0, context.stream>>>(source, target, count,
                                                                              context.error, node);
  cuda_check(cudaGetLastError());
}

static __global__ void accumulate_fp32_into_fp64_kernel(const float* source, double* target,
                                                        I count, double alpha, double beta,
                                                        int* error, int node) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += I(blockDim.x) * gridDim.x) {
    const double converted = static_cast<double>(finite(source[i], error, node));
    double value = __dmul_rn(alpha, converted);
    if (beta != 0.0) value = __dadd_rn(value, __dmul_rn(beta, target[i]));
    target[i] = finite(value, error, node);
  }
}

/** Explicit TensorIR FP32->FP64 cast followed by one FP64 affine combine. */
inline void accumulate_fp32_into_fp64(Context& context, const float* source, double* target,
                                      I count, double alpha, double beta, int node) {
  if (count <= 0) return;
  accumulate_fp32_into_fp64_kernel<<<blocks(count, 256), 256, 0, context.stream>>>(
      source, target, count, alpha, beta, context.error, node);
  cuda_check(cudaGetLastError());
}
#endif  // defined(__CUDACC__)

// Produce a scalar directly into a device buffer while keeping the prepared
// handle's HOST scalar mode for all following GEMMs. Restore before checking
// the dot status so even a failed submission does not poison the next call.
inline void dot_to_device(Context& context, int count, const double* left, const double* right,
                          double* result) {
  blas_check(cublasSetPointerMode(context.handle, CUBLAS_POINTER_MODE_DEVICE));
  const auto dot_status = cublasDdot(context.handle, count, left, 1, right, 1, result);
  const auto restore_status = cublasSetPointerMode(context.handle, CUBLAS_POINTER_MODE_HOST);
  blas_check(dot_status);
  blas_check(restore_status);
}

// Reusable prepared-provider vector accumulation: target += source.
// Borrow the same handle/stream as GEMM; no new allocation or selector.
inline void add_vector_in_place(Context& context, int count, const double* source, double* target) {
  constexpr double one = 1.0;
  blas_check(cublasDaxpy(context.handle, count, &one, source, 1, target, 1));
}

/** Strict-FP64 borrowed column-major tensor primitive views.
 *
 * Scientific CUDA callers supply physical dimensions, transposes, pointer
 * strides and alpha/beta; the provider executes the retained FP64 algorithm
 * without allocation, a secondary handle or stream mutation.
 * The raw submission status intentionally survives the response owner's
 * draining/exception boundary, which maps cuBLAS failures only after cleanup.
 * This is an execution adapter for already-qualified prepared resources,
 * not another provider-selection or precision API.
 */
struct ColumnGemmView {
  cublasHandle_t handle{};
  bool transpose_left{}, transpose_right{};
  int rows{}, columns{}, reduction{};
  const double* alpha{};
  const double* left{};
  int left_ld{};
  const double* right{};
  int right_ld{};
  const double* beta{};
  double* output{};
  int output_ld{};
};
inline cublasStatus_t submit_column_gemm(const ColumnGemmView& view) {
  return cublasDgemm(view.handle, view.transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
                     view.transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, view.rows, view.columns,
                     view.reduction, view.alpha, view.left, view.left_ld, view.right, view.right_ld,
                     view.beta, view.output, view.output_ld);
}

struct ColumnBatchedGemmView {
  cublasHandle_t handle{};
  bool transpose_left{}, transpose_right{};
  int rows{}, columns{}, reduction{};
  const double* alpha{};
  const double* left{};
  int left_ld{};
  long long left_batch_stride{};
  const double* right{};
  int right_ld{};
  long long right_batch_stride{};
  const double* beta{};
  double* output{};
  int output_ld{};
  long long output_batch_stride{};
  int batches{};
};
inline cublasStatus_t submit_column_batched_gemm(const ColumnBatchedGemmView& view) {
  return cublasDgemmStridedBatched(view.handle, view.transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   view.transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, view.rows,
                                   view.columns, view.reduction, view.alpha, view.left,
                                   view.left_ld, view.left_batch_stride, view.right, view.right_ld,
                                   view.right_batch_stride, view.beta, view.output, view.output_ld,
                                   view.output_batch_stride, view.batches);
}

// Keep optional-provider discovery dependent and C++17-compatible, including
// runtimes whose BLAS headers do not declare SYRK at all.
template <class Handle>
auto column_syrk_capability(Handle handle, int order, int reduction, const double* input,
                            double* output)
    -> decltype(cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, order, reduction, input,
                            input, reduction, input, output, order),
                std::true_type{});
auto column_syrk_capability(...) -> std::false_type;

template <class Handle>
inline constexpr bool column_syrk_available = decltype(column_syrk_capability(
    std::declval<Handle>(), 0, 0, std::declval<const double*>(), std::declval<double*>()))::value;

/** Borrowed FP64 Gram update: C = alpha op(A) op(A)^T + beta C.
 * SYRK updates only the requested triangle. A provider without SYRK uses GEMM
 * and updates both triangles without extra storage. Callers must consume only
 * the requested triangle until they mirror it, regardless of the provider.
 */
template <class Handle>
struct ColumnGramView {
  Handle handle{};
  bool transpose{}, lower{};
  int order{}, reduction{};
  const double* alpha{};
  const double* input{};
  int input_ld{};
  const double* beta{};
  double* output{};
  int output_ld{};
};

/** Report triangular versus full-product work even on submission failure.
 * A SYRK error is returned unchanged, never retried as GEMM: beta may preserve
 * existing adjoints, so replay after a partial update would be unsafe.
 */
template <class Handle>
inline cublasStatus_t submit_column_gram(const ColumnGramView<Handle>& view,
                                         bool* triangular = nullptr) {
  if (triangular) *triangular = column_syrk_available<Handle>;
  if constexpr (column_syrk_available<Handle>) {
    return cublasDsyrk(view.handle, view.lower ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER,
                       view.transpose ? CUBLAS_OP_T : CUBLAS_OP_N, view.order, view.reduction,
                       view.alpha, view.input, view.input_ld, view.beta, view.output,
                       view.output_ld);
  } else {
    return submit_column_gemm({view.handle, view.transpose, !view.transpose, view.order, view.order,
                               view.reduction, view.alpha, view.input, view.input_ld, view.input,
                               view.input_ld, view.beta, view.output, view.output_ld});
  }
}

struct ColumnGemvView {
  cublasHandle_t handle{};
  bool transpose{};
  int rows{}, columns{};
  const double* alpha{};
  const double* matrix{};
  int ld{};
  const double* input{};
  int input_stride{};
  const double* beta{};
  double* output{};
  int output_stride{};
};
inline cublasStatus_t submit_column_gemv(const ColumnGemvView& view) {
  return cublasDgemv(view.handle, view.transpose ? CUBLAS_OP_T : CUBLAS_OP_N, view.rows,
                     view.columns, view.alpha, view.matrix, view.ld, view.input, view.input_stride,
                     view.beta, view.output, view.output_stride);
}

// Some CUDA-compatible runtimes intentionally omit GEAM. Keep the original
// dependent capability test within the provider, so the scientific owner can
// retain its generated transpose fallback without spelling a vendor API.
// The shared tensor header is also parsed by C++17 runtime compilation.
// Use dependent overload substitution rather than a C++20 requires expression.
template <class Handle>
auto column_geam_capability(Handle handle, int m, int n, const double* a, double* output)
    -> decltype(cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, m, n, a, a, n, a, a, n, output, m),
                std::true_type{});
auto column_geam_capability(...) -> std::false_type;

template <class Handle>
inline constexpr bool column_geam_available = decltype(column_geam_capability(
    std::declval<Handle>(), 0, 0, std::declval<const double*>(), std::declval<double*>()))::value;

template <class Handle>
struct ColumnGeamView {
  Handle handle{};
  bool transpose_left{}, transpose_right{};
  int rows{}, columns{};
  const double* alpha{};
  const double* left{};
  int left_ld{};
  const double* beta{};
  const double* right{};
  int right_ld{};
  double* output{};
  int output_ld{};
};
template <class Handle>
inline cublasStatus_t submit_column_geam(const ColumnGeamView<Handle>& view) {
  return cublasDgeam(view.handle, view.transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
                     view.transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N, view.rows, view.columns,
                     view.alpha, view.left, view.left_ld, view.beta, view.right, view.right_ld,
                     view.output, view.output_ld);
}

/** Choose deterministic split-K partition count for tall-skinny FP64 GEMM.
 *
 * Returns 1 (plain GEMM fallback) when scratch cannot hold at least two
 * [rows, columns] partial matrices, when reduction is below 2 * min_chunk, or
 * on non-positive dimensions. Safe against rows * columns overflow.
 */
inline int select_splitk_column_gemm_splits(int rows, int columns, int reduction,
                                            std::size_t scratch_elements, int max_splits = 64,
                                            int min_chunk = 4096) noexcept {
  if (rows <= 0 || columns <= 0 || reduction <= 0 || max_splits < 2 || min_chunk <= 0) return 1;
  const std::size_t m = static_cast<std::size_t>(rows);
  const std::size_t n = static_cast<std::size_t>(columns);
  if (m > scratch_elements / n) return 1;
  const std::size_t output_elements = m * n;
  const std::size_t by_scratch = scratch_elements / output_elements;
  const std::size_t by_reduction =
      static_cast<std::size_t>(reduction) / static_cast<std::size_t>(min_chunk);
  const std::size_t limit = std::min(static_cast<std::size_t>(max_splits), by_scratch);
  const std::size_t selected = std::min(limit, by_reduction);
  return selected >= 2 ? static_cast<int>(selected) : 1;
}

/** Shape-aware deterministic split-K FP64 column-major GEMM view.
 *
 * Evaluates C = alpha * op(A) * op(B) + beta * C using caller-borrowed
 * scratch when K >> (rows, columns) underutilizes GPU SMs as one GEMM.
 * Splits K into S equal strided-batched chunks, reduces partials in fixed
 * ascending split order (no atomics), and folds any remainder with a single
 * trailing GEMM. alpha and beta are host pointers matching CUBLAS_POINTER_MODE_HOST.
 * Falls back directly to submit_column_gemm when S < 2 or scratch/stream is null.
 */
struct ColumnSplitKGemmView {
  cublasHandle_t handle{};
  cudaStream_t stream{};
  bool transpose_left{}, transpose_right{};
  int rows{}, columns{}, reduction{};
  const double* alpha{};
  const double* left{};
  int left_ld{};
  const double* right{};
  int right_ld{};
  const double* beta{};
  double* output{};
  int output_ld{};
  double* scratch{};
  std::size_t scratch_elements{};
  int max_splits{64};
  int min_chunk{4096};
};

#if defined(__CUDACC__)
/** Deterministically fold S tightly packed [rows, columns] partials into output. */
static __global__ void reduce_splitk_column_matrix_kernel(const double* partials, double* output,
                                                          int rows, int columns, int output_ld,
                                                          double beta, int splits) {
  const std::size_t row_count = static_cast<std::size_t>(rows);
  const std::size_t count = row_count * static_cast<std::size_t>(columns);
  for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    double sum = 0.0;
    for (int split = 0; split < splits; ++split) {
      sum += partials[static_cast<std::size_t>(split) * count + index];
    }
    const std::size_t row = index % row_count;
    const std::size_t col = index / row_count;
    double& dst = output[col * static_cast<std::size_t>(output_ld) + row];
    dst = (beta == 0.0) ? sum : (beta * dst + sum);
  }
}

inline cublasStatus_t submit_splitk_column_gemm(const ColumnSplitKGemmView& view,
                                                cudaError_t* reduction_error = nullptr,
                                                int* used_splits = nullptr) {
  if (reduction_error) *reduction_error = cudaSuccess;
  const int splits =
      (view.scratch != nullptr && view.stream != nullptr)
          ? select_splitk_column_gemm_splits(view.rows, view.columns, view.reduction,
                                             view.scratch_elements, view.max_splits, view.min_chunk)
          : 1;
  if (used_splits) *used_splits = splits;
  if (splits < 2) {
    return submit_column_gemm({view.handle, view.transpose_left, view.transpose_right, view.rows,
                               view.columns, view.reduction, view.alpha, view.left, view.left_ld,
                               view.right, view.right_ld, view.beta, view.output, view.output_ld});
  }
  const int chunk = view.reduction / splits;
  const int tail = view.reduction - chunk * splits;
  const long long left_stride =
      view.transpose_left ? static_cast<long long>(chunk)
                          : static_cast<long long>(chunk) * static_cast<long long>(view.left_ld);
  const long long right_stride =
      view.transpose_right ? static_cast<long long>(chunk) * static_cast<long long>(view.right_ld)
                           : static_cast<long long>(chunk);
  const std::size_t count =
      static_cast<std::size_t>(view.rows) * static_cast<std::size_t>(view.columns);
  const double zero = 0.0;
  const auto batched = submit_column_batched_gemm(
      {view.handle, view.transpose_left, view.transpose_right, view.rows, view.columns, chunk,
       view.alpha, view.left, view.left_ld, left_stride, view.right, view.right_ld, right_stride,
       &zero, view.scratch, view.rows, static_cast<long long>(count), splits});
  if (batched != CUBLAS_STATUS_SUCCESS) return batched;
  reduce_splitk_column_matrix_kernel<<<blocks(static_cast<I>(count), 128), 128, 0, view.stream>>>(
      view.scratch, view.output, view.rows, view.columns, view.output_ld,
      view.beta ? *view.beta : 0.0, splits);
  const cudaError_t kernel_error = cudaGetLastError();
  if (reduction_error) *reduction_error = kernel_error;
  if (kernel_error != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (tail > 0) {
    const double one = 1.0;
    return submit_column_gemm(
        {view.handle, view.transpose_left, view.transpose_right, view.rows, view.columns, tail,
         view.alpha, view.left + static_cast<long long>(splits) * left_stride, view.left_ld,
         view.right + static_cast<long long>(splits) * right_stride, view.right_ld, &one,
         view.output, view.output_ld});
  }
  return CUBLAS_STATUS_SUCCESS;
}
#endif  // defined(__CUDACC__)

// Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T.
// Arguments expose every transpose, leading dimension, stride and beta.
// Borrow an already admitted provider handle. Ownership, workspace and stream
// lifetime stay with the caller; all ordinary/batched row-major dispatch shares
// this tensor adapter. No provider discovery or implicit allocation occurs here.
inline void gemm(cublasHandle_t handle, char a_trans, char b_trans, int m, int n, int k,
                 const double* a, const double* b, double* c, I a_stride, I b_stride, I c_stride,
                 int batches, double alpha, double beta) {
  const auto ta = a_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const auto tb = b_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const int lda = a_trans == 'N' ? k : m;
  const int ldb = b_trans == 'N' ? n : k;
  if (batches == 1) {
    blas_check(cublasDgemm(handle, tb, ta, n, m, k, &alpha, b, ldb, a, lda, &beta, c, n));
  } else {
    blas_check(cublasDgemmStridedBatched(handle, tb, ta, n, m, k, &alpha, b, ldb, b_stride, a, lda,
                                         a_stride, &beta, c, n, c_stride, batches));
  }
}
inline void gemm(Context& context, char a_trans, char b_trans, int m, int n, int k, const double* a,
                 const double* b, double* c, I a_stride, I b_stride, I c_stride, int batches,
                 double beta) {
  gemm(context.handle, a_trans, b_trans, m, n, k, a, b, c, a_stride, b_stride, c_stride, batches,
       1.0, beta);
}
// FP32 callers select CUBLAS_PEDANTIC_MATH when preparing the plan.
inline void gemm(Context& context, char a_trans, char b_trans, int m, int n, int k, const float* a,
                 const float* b, float* c, I a_stride, I b_stride, I c_stride, int batches,
                 float beta) {
  const float alpha = 1.0f;
  const auto ta = a_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const auto tb = b_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const int lda = a_trans == 'N' ? k : m;
  const int ldb = b_trans == 'N' ? n : k;
  if (batches == 1) {
    blas_check(cublasSgemm(context.handle, tb, ta, n, m, k, &alpha, b, ldb, a, lda, &beta, c, n));
  } else {
    blas_check(cublasSgemmStridedBatched(context.handle, tb, ta, n, m, k, &alpha, b, ldb, b_stride,
                                         a, lda, a_stride, &beta, c, n, c_stride, batches));
  }
}
}  // namespace generativeqc_tensor
