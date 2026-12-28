#pragma once

#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "tensor/cuda_runtime.cuh"
#include "tensor/native_contraction.hpp"

#if GENERATIVEQC_HAS_CUTENSOR
#include "tensor/cuda_cutensor.cuh"
#endif
#if GENERATIVEQC_HAS_CUBLASLT
#include "tensor/cuda_cublaslt.cuh"
#endif
#if GENERATIVEQC_HAS_CUTLASS
#include "tensor/cuda_cutlass.cuh"
#endif

namespace generativeqc::tensor {

/** Shared native provider resources, prepared once outside iteration/capture.
 * The conservative retained allowance is charged by the enclosing arena owner;
 * observed handle plus optional workspace growth is bounded as well. No implicit
 * BLAS workspace is allowed. Allocation failure alone admits a bounded fallback.
 */
class CudaContractionContext {
 public:
  static constexpr std::size_t kProviderAllowance = 96ULL << 20;
  static constexpr std::size_t kOptionalWorkspaceBytes = 4ULL << 20;
  CudaContractionContext() = default;
  CudaContractionContext(const CudaContractionContext&) = delete;
  CudaContractionContext& operator=(const CudaContractionContext&) = delete;
  ~CudaContractionContext() { reset(); }

  /** Own optional storage within the existing provider allowance, never on replay.
   * Zero preserves existing callers. Device OOM or excess observed growth drops
   * the workspace before refusing the provider; host bookkeeping errors escape. */
  bool prepare(cudaStream_t stream, std::size_t workspace_bytes = 0) {
    if (handle_ || prepared_) throw std::logic_error("contraction context is already prepared");
    if (workspace_bytes > kOptionalWorkspaceBytes)
      throw std::invalid_argument("optional contraction workspace exceeds its fixed bound");
    cudaStreamCaptureStatus capture{};
    generativeqc_tensor::cuda_check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("contraction preparation is forbidden during capture");
    std::lock_guard<std::mutex> lock(runtime::allocation_measurement_mutex);
    try {
      generativeqc_tensor::cuda_check(cudaGetDevice(&device_));
      std::size_t before{}, after{}, total{};
      generativeqc_tensor::cuda_check(cudaMemGetInfo(&before, &total));
      const auto status = cublasCreate(&handle_);
      if (status == CUBLAS_STATUS_ALLOC_FAILED) {
        release_locked();
        (void)cudaGetLastError();
        return false;
      }
      generativeqc_tensor::blas_check(status);
      stream_ = stream;
      generativeqc_tensor::blas_check(cublasSetStream(handle_, stream_));
      generativeqc_tensor::blas_check(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
      generativeqc_tensor::blas_check(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
      generativeqc_tensor::blas_check(cublasSetWorkspace(handle_, nullptr, 0));
      if (workspace_bytes) {
        bool host_oom = false;
        const auto allocation =
            runtime::resource_cuda_malloc(&workspace_, workspace_bytes, &host_oom);
        if (host_oom) throw std::bad_alloc();
        if (allocation == cudaErrorMemoryAllocation) {
          (void)cudaGetLastError();
        } else {
          generativeqc_tensor::cuda_check(allocation);
          workspace_bytes_ = workspace_bytes;
          generativeqc_tensor::blas_check(
              cublasSetWorkspace(handle_, workspace_, workspace_bytes_));
        }
      }
      generativeqc_tensor::blas_check(cublasGetVersion(handle_, &provider_version_));
      generativeqc_tensor::cuda_check(cudaRuntimeGetVersion(&runtime_version_));
      generativeqc_tensor::cuda_check(cudaMemGetInfo(&after, &total));
      if (before > after && before - after > kProviderAllowance && workspace_) {
        discard_workspace_locked();
        generativeqc_tensor::cuda_check(cudaMemGetInfo(&after, &total));
      }
      retained_bytes_ = before > after ? before - after : 0;
      if (before > after && before - after > kProviderAllowance) {
        release_locked();
        return false;
      }
      ++generation_;
      prepared_ = true;
      return true;
    } catch (const generativeqc_tensor::DeviceAllocationError&) {
      release_locked();
      (void)cudaGetLastError();
      return false;
    } catch (...) {
      reset_locked();
      throw;
    }
  }

  /** Bind the complete generated fallback on the same caller-owned stream.
   * Used only during preparation after an optional provider is unavailable. */
  void prepare_generated(cudaStream_t stream) {
    if (handle_ || prepared_) throw std::logic_error("contraction context already prepared");
    cudaStreamCaptureStatus capture{};
    generativeqc_tensor::cuda_check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("generated contraction preparation during capture");
    generativeqc_tensor::cuda_check(cudaGetDevice(&device_));
    stream_ = stream;
    provider_version_ = 0;
    generativeqc_tensor::cuda_check(cudaRuntimeGetVersion(&runtime_version_));
    retained_bytes_ = 0;
    prepared_ = true;
    ++generation_;
  }

  void reset() noexcept {
    std::lock_guard<std::mutex> lock(runtime::allocation_measurement_mutex);
    reset_locked();
  }

  /** Drop optional storage before the arena owner sacrifices its numeric plan.
   * Drain the prepared device/stream and invalidate old tables, including a
   * default-stream binding. Repeated zero-workspace releases change nothing. */
  bool release_workspace() {
    std::lock_guard<std::mutex> lock(runtime::allocation_measurement_mutex);
    if (!workspace_) return false;
    runtime::CudaDeviceScope guard(device_, generativeqc_tensor::cuda_check);
    discard_workspace_locked();
    ++generation_;
    return true;
  }

  // Optional-resource fallback is a live operation, unlike destructor cleanup:
  // a driver or destroy failure must propagate instead of admitting a retry.
  // The caller holds allocation_measurement_mutex and the prepared device.
  void release_locked() {
    if (handle_) {
      if (stream_) generativeqc_tensor::cuda_check(cudaStreamSynchronize(stream_));
      generativeqc_tensor::blas_check(cublasDestroy(handle_));
      handle_ = nullptr;
    }
    if (workspace_) generativeqc_tensor::cuda_check(runtime::resource_cuda_free(workspace_));
    workspace_ = nullptr;
    workspace_bytes_ = 0;
    handle_ = nullptr;
    stream_ = nullptr;
    prepared_ = false;
    retained_bytes_ = 0;
    ++generation_;
  }

  // The arena owner already holds allocation_measurement_mutex when releasing
  // all retained storage together. This avoids recursively taking that lock.
  void reset_locked() noexcept {
    if (handle_ || workspace_) {
      int previous = device_;
      (void)cudaGetDevice(&previous);
      (void)cudaSetDevice(device_);
      if (stream_) (void)cudaStreamSynchronize(stream_);
      if (handle_) (void)cublasDestroy(handle_);
      if (workspace_) (void)runtime::resource_cuda_free(workspace_);
      (void)cudaSetDevice(previous);
    }
    handle_ = nullptr;
    workspace_ = nullptr;
    workspace_bytes_ = 0;
    stream_ = nullptr;
    prepared_ = false;
    retained_bytes_ = 0;
    ++generation_;
  }

  cublasHandle_t handle() const noexcept { return handle_; }
  cudaStream_t stream() const noexcept { return stream_; }
  int device() const noexcept { return device_; }
  int provider_version() const noexcept { return provider_version_; }
  int runtime_version() const noexcept { return runtime_version_; }
  std::size_t generation() const noexcept { return generation_; }
  std::size_t retained_bytes() const noexcept { return retained_bytes_; }
  std::size_t workspace_bytes() const noexcept { return workspace_bytes_; }
  bool prepared() const noexcept { return prepared_; }

 private:
  void discard_workspace_locked() {
    generativeqc_tensor::cuda_check(cudaStreamSynchronize(stream_));
    generativeqc_tensor::blas_check(cublasSetWorkspace(handle_, nullptr, 0));
    generativeqc_tensor::cuda_check(runtime::resource_cuda_free(workspace_));
    workspace_ = nullptr;
    workspace_bytes_ = 0;
  }

  cublasHandle_t handle_{};
  void* workspace_{};
  std::size_t workspace_bytes_{};
  cudaStream_t stream_{};
  int device_{}, provider_version_{}, runtime_version_{};
  std::size_t generation_{};
  std::size_t retained_bytes_{};
  bool prepared_{};
};

template <class T>
struct CudaContractionDeviceOnlyTag;

#if defined(__CUDACC__)
// Device-only kernels and launch helpers follow; host-only C++ callers above
// remain usable without nvcc, and test slices ending at `template <class T>`
// stop cleanly right after `CudaContractionContext` with no unmatched `#if`.

template <class T>
static __global__ void audit_contraction(const T* values, std::size_t count, int* error,
                                         std::size_t columns = 0,
                                         std::size_t leading_dimension = 0) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(blockDim.x) * gridDim.x)
    if (!isfinite(values[columns ? (i / columns) * leading_dimension + i % columns : i]))
      atomicCAS(error, 0, 1);
}

struct IndependentPairPointers {
  const double* left[2];
  const double* right[2];
  double* outputs[2];
};

#if !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
/** Publish borrowed addresses on the consumer stream. Reusing the same table
 * after a preceding GEMM needs no host staging allocation or broadcast copy. */
static __global__ void bind_independent_pair_pointers(IndependentPairPointers* table,
                                                      const double* first_left,
                                                      const double* second_left,
                                                      const double* first_right,
                                                      const double* second_right,
                                                      double* first_output, double* second_output) {
  table->left[0] = first_left;
  table->left[1] = second_left;
  table->right[0] = first_right;
  table->right[1] = second_right;
  table->outputs[0] = first_output;
  table->outputs[1] = second_output;
}
#endif

/** Backend implementation identities, supplied only by compiler/provider
 * preparation. Scientific request metadata never includes this choice. */
enum class ContractionAlgorithm : std::uint8_t {
  PedanticBlas,
  GeneratedOrdered,
  CutensorAffine,
  CublasLtMatmul,
  CutlassAot
};

/** Optional-provider rejection is distinct from malformed science or execution
 * failures. Only this exception authorizes preparation of an admitted fallback. */
class ContractionPreparationUnavailable : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/** Per-plan ceilings, supplied by provider qualification and admitted by the
 * enclosing owner before preparation. Zero defaults intentionally admit no
 * opaque optional-provider host storage. There is no production reservation heuristic.
 * host_bytes includes the native plan object and opaque provider host storage;
 * descriptor/pointer tables are charged separately by storage_bytes().
 * cache_bytes covers context-retained AOT modules and is not reclaimed when
 * an optional descriptor or an unpublished batch is released. */
struct ContractionProviderReservation {
  std::size_t workspace_bytes{}, provider_bytes{}, host_bytes{}, cache_bytes{};

  std::size_t total_bytes(std::size_t plans) const {
    auto result = checked_add(checked_add(workspace_bytes, provider_bytes), cache_bytes);
    return contraction_product(checked_add(result, host_bytes), plans);
  }

  static std::size_t checked_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
      throw std::length_error("native contraction resource overflow");
    return a + b;
  }
};

#if defined(GENERATIVEQC_TEST_HOOKS)
// Provider-layer qualification controls, absent from production builds and
// method APIs. Negative means no injection; zero rejects the next preparation.
inline thread_local ContractionProviderReservation cutensor_reservation_for_test;
inline thread_local ContractionProviderReservation cublaslt_reservation_for_test;
inline thread_local int cutensor_preparations_before_rejection_for_test = -1;
inline thread_local int cublaslt_preparations_before_rejection_for_test = -1;
inline thread_local int cutlass_preparations_before_rejection_for_test = -1;
#endif

/** Resource evidence is independent of build availability. No production
 * cuTENSOR resource profile is qualified yet, including lazy execution storage.
 * Endpoint qualification may inject explicit test reservations without turning
 * synthetic limits into production defaults. */
inline ContractionProviderReservation qualified_cutensor_reservation() noexcept {
#if GENERATIVEQC_HAS_CUTENSOR && defined(GENERATIVEQC_TEST_HOOKS)
  return cutensor_reservation_for_test;
#else
  return {};
#endif
}

inline std::size_t cutensor_provider_version() noexcept {
#if GENERATIVEQC_HAS_CUTENSOR
  return cutensorGetVersion();
#else
  return 0;
#endif
}

/** cuBLASLt remains unavailable to production selection without measured
 * simultaneous host/cache/provider and lazy-execution resource bounds. */
inline ContractionProviderReservation qualified_cublaslt_reservation() noexcept {
#if GENERATIVEQC_HAS_CUBLASLT && defined(GENERATIVEQC_TEST_HOOKS)
  return cublaslt_reservation_for_test;
#else
  return {};
#endif
}

inline std::size_t cublaslt_provider_version() noexcept {
#if GENERATIVEQC_HAS_CUBLASLT
  return cublasLtGetVersion();
#else
  return 0;
#endif
}

template <class T>
__device__ T contraction_multiply(T a, T b) {
  if constexpr (std::is_same_v<T, double>)
    return __dmul_rn(a, b);
  else
    return __fmul_rn(a, b);
}
template <class T>
__device__ T contraction_add(T a, T b) {
  if constexpr (std::is_same_v<T, double>)
    return __dadd_rn(a, b);
  else
    return __fadd_rn(a, b);
}

/** Exact increasing-k matrix lowering of the validated semantic einsum.
 * Padding is never visited. beta==0 never reads output; every scalar multiply
 * and add has explicit RN semantics, including FP32 accumulation. */
template <class T>
static __global__ void generated_contraction(const T* a, const T* b, T* output, std::size_t count,
                                             std::size_t m, std::size_t n, std::size_t k,
                                             std::size_t lda, std::size_t ldb, std::size_t ldc,
                                             bool ta, bool tb, T alpha, T beta, int* error) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(blockDim.x) * gridDim.x) {
    const auto batch = i / (m * n), row = i / n % m, col = i % n;
    T value = 0;
    for (std::size_t reduction = 0; reduction < k; ++reduction) {
      const auto ai = batch * m * k + (ta ? reduction * lda + row : row * lda + reduction);
      const auto bi = batch * k * n + (tb ? col * ldb + reduction : reduction * ldb + col);
      value = contraction_add(value, contraction_multiply(a[ai], b[bi]));
    }
    const auto ci = batch * m * n + row * ldc + col;
    value = contraction_multiply(alpha, value);
    if (beta != T(0)) value = contraction_add(value, contraction_multiply(beta, output[ci]));
    if (!isfinite(value)) atomicCAS(error, 0, 1);
    output[ci] = value;
  }
}

/** Fused batch weighting preserves the incumbent increasing-k FMA chain.
 * Only the weighted publication is checked, as in the original fused consumer;
 * invalid publications become zero while the device error remains sticky. */
template <class T>
static __global__ void generated_batch_scaled_contraction(
    const T* left, const T* right, const T* scale, T* output, std::size_t count, std::size_t rows,
    std::size_t columns, std::size_t reduction_extent, std::size_t left_stride,
    std::size_t right_stride, std::size_t output_stride, bool transpose_left, bool transpose_right,
    T coefficient, int* error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const auto batch = index / (rows * columns), row = index / columns % rows,
               column = index % columns;
    T value = 0;
    for (std::size_t reduction = 0; reduction < reduction_extent; ++reduction) {
      const auto left_index =
          batch * rows * reduction_extent +
          (transpose_left ? reduction * left_stride + row : row * left_stride + reduction);
      const auto right_index =
          batch * reduction_extent * columns +
          (transpose_right ? column * right_stride + reduction : reduction * right_stride + column);
      if constexpr (std::is_same_v<T, double>)
        value = __fma_rn(left[left_index], right[right_index], value);
      else
        value = __fmaf_rn(left[left_index], right[right_index], value);
    }
    value = contraction_multiply(scale[batch], contraction_multiply(coefficient, value));
    if (!isfinite(value)) {
      atomicCAS(error, 0, 1);
      value = 0;
    }
    output[batch * rows * columns + row * output_stride + column] = value;
  }
}

/** Library output is an unobservable intermediate in the publication buffer.
 * Combine scaling and finite checks in one pass, with no extra numeric cache. */
template <class T>
static __global__ void publish_batch_scaled_contraction(T* output, const T* scale,
                                                        std::size_t count, std::size_t rows,
                                                        std::size_t columns,
                                                        std::size_t output_stride, int* error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const auto batch = index / (rows * columns), row = index / columns % rows,
               column = index % columns;
    const auto address = batch * rows * columns + row * output_stride + column;
    T value = contraction_multiply(scale[batch], output[address]);
    if (!isfinite(value)) {
      atomicCAS(error, 0, 1);
      value = 0;
    }
    output[address] = value;
  }
}

/** Execute the compiler's existing scalar helper at every increasing-k step.
 * The helper owns rounding and input/update checks. Invalid intermediate work
 * cannot be hidden by later cancellation or a zero publication weight. */
template <class Step>
static __global__ void generated_checked_contraction(
    const double* left, const double* right, const double* scale, double* output, std::size_t count,
    std::size_t rows, std::size_t columns, std::size_t reduction_extent, std::size_t left_stride,
    std::size_t right_stride, std::size_t output_stride, bool transpose_left, bool transpose_right,
    int* error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const auto batch = index / (rows * columns), row = index / columns % rows,
               column = index % columns;
    double value = 0;
    bool valid = true;
    for (std::size_t reduction = 0; reduction < reduction_extent; ++reduction) {
      const auto ai =
          batch * rows * reduction_extent +
          (transpose_left ? reduction * left_stride + row : row * left_stride + reduction);
      const auto bi =
          batch * reduction_extent * columns +
          (transpose_right ? column * right_stride + reduction : reduction * right_stride + column);
      bool updated;
      if constexpr (requires { Step::right_symmetrization; }) {
        // The prepared recipe proves a single square RHS. This second
        // readonly view uses the same allocation, including any row padding.
        updated =
            Step::update(left[ai], right[bi], right[column * right_stride + reduction], value);
      } else {
        updated = Step::update(left[ai], right[bi], value);
      }
      if (!updated) {
        valid = false;
        break;
      }
    }
    if (valid && scale) {
      double published = 0;
      valid = Step::publish(scale[batch], value, published);
      value = published;
    }
    if (!valid) {
      atomicCAS(error, 0, 1);
      value = 0;
    }
    output[batch * rows * columns + row * output_stride + column] = value;
  }
}

/** Execute an already validated matrix recipe. Shared by fixed-shape tables
 * and bounded runtime domains; this function performs no planning/allocation.
 * The owner proves stream/device/lifetime and accounts logical work separately. */
template <class T, class CheckedStep = void>
void execute_matrix_contraction(const CudaContractionContext& context, const ContractionRequest& r,
                                ContractionAlgorithm algorithm, cudaStream_t stream, const T* a,
                                const T* b, T* output, int* error, const T* batch_scale = nullptr) {
  if (algorithm != ContractionAlgorithm::GeneratedOrdered &&
      algorithm != ContractionAlgorithm::PedanticBlas)
    throw std::logic_error("matrix executor received an unprepared implementation");
  constexpr auto dtype = std::is_same_v<T, double> ? PrecisionDtype::Fp64 : PrecisionDtype::Fp32;
  if (r.precision.storage_dtype != dtype || !a || !b || !output || !error)
    throw std::invalid_argument("native contraction buffer dtype/address mismatch");
  const auto overlaps = [](const void* left, std::size_t left_bytes, const void* right,
                           std::size_t right_bytes) {
    const auto l = reinterpret_cast<std::uintptr_t>(left);
    const auto r = reinterpret_cast<std::uintptr_t>(right);
    return l <= r ? r - l < left_bytes : l - r < right_bytes;
  };
  if (overlaps(a, r.operands[0].storage_elements() * sizeof(T), output,
               r.operands[2].storage_elements() * sizeof(T)) ||
      overlaps(b, r.operands[1].storage_elements() * sizeof(T), output,
               r.operands[2].storage_elements() * sizeof(T)) ||
      (batch_scale && overlaps(batch_scale, r.batches * sizeof(T), output,
                               r.operands[2].storage_elements() * sizeof(T))))
    throw std::invalid_argument("native contraction output must not alias its inputs");
  const T alpha = static_cast<T>(r.coefficient), beta = static_cast<T>(r.beta);
  if (!std::isfinite(alpha) || !std::isfinite(beta))
    throw std::invalid_argument("contraction coefficient is not representable");
  const auto ta = r.a_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const auto tb = r.b_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
  const auto m = int(r.m), n = int(r.n), k = int(r.k), batches = int(r.batches);
  const int lda = int(r.leading_dimension(0)), ldb = int(r.leading_dimension(1)),
            ldc = int(r.leading_dimension(2));
  // The matrix layout implements the original einsum: C^T = op(B)^T op(A)^T.
  // Batches are explicitly materialized by TensorIR, including broadcasts.
  if (algorithm == ContractionAlgorithm::GeneratedOrdered) {
    if constexpr (!std::is_void_v<CheckedStep>) {
      generated_checked_contraction<CheckedStep>
          <<<generativeqc_tensor::blocks(r.output_elements(), 128), 128, 0, stream>>>(
              a, b, batch_scale, output, r.output_elements(), r.m, r.n, r.k, lda, ldb, ldc,
              r.a_trans == 'T', r.b_trans == 'T', error);
    } else if (batch_scale) {
      generated_batch_scaled_contraction<<<generativeqc_tensor::blocks(r.output_elements(), 128),
                                           128, 0, stream>>>(
          a, b, batch_scale, output, r.output_elements(), r.m, r.n, r.k, lda, ldb, ldc,
          r.a_trans == 'T', r.b_trans == 'T', alpha, error);
    } else {
      generated_contraction<<<generativeqc_tensor::blocks(r.output_elements(), 256), 256, 0,
                              stream>>>(a, b, output, r.output_elements(), r.m, r.n, r.k, lda, ldb,
                                        ldc, r.a_trans == 'T', r.b_trans == 'T', alpha, beta,
                                        error);
    }
    generativeqc_tensor::cuda_check(cudaGetLastError());
  } else {
    cublasStatus_t status;
    if constexpr (std::is_same_v<T, double>) {
      status = batches == 1 ? cublasDgemm(context.handle(), tb, ta, n, m, k, &alpha, b, ldb, a, lda,
                                          &beta, output, ldc)
                            : cublasDgemmStridedBatched(context.handle(), tb, ta, n, m, k, &alpha,
                                                        b, ldb, r.k * r.n, a, lda, r.m * r.k, &beta,
                                                        output, n, r.m * r.n, batches);
    } else {
      status = batches == 1 ? cublasSgemm(context.handle(), tb, ta, n, m, k, &alpha, b, ldb, a, lda,
                                          &beta, output, ldc)
                            : cublasSgemmStridedBatched(context.handle(), tb, ta, n, m, k, &alpha,
                                                        b, ldb, r.k * r.n, a, lda, r.m * r.k, &beta,
                                                        output, n, r.m * r.n, batches);
    }
    // Execution and arithmetic failures propagate. Only preparation-time OOM
    // may change schedule; a failed enqueue must never silently replay work.
    generativeqc_tensor::blas_check(status);
    const auto count = r.output_elements();
    if (batch_scale) {
      publish_batch_scaled_contraction<<<generativeqc_tensor::blocks(count, 256), 256, 0, stream>>>(
          output, batch_scale, count, r.m, r.n, ldc, error);
    } else {
      audit_contraction<<<generativeqc_tensor::blocks(static_cast<generativeqc_tensor::I>(count),
                                                      256),
                          256, 0, stream>>>(output, count, error, r.n, ldc);
    }
    generativeqc_tensor::cuda_check(cudaGetLastError());
  }
}

/** Traverse two original matrix/vector contractions in one checked region.
 * Both reductions advance together. The compiler helper owns every input and
 * update check, so either failure zeroes both publications without exposing a
 * successful partial output. The square matrix is one borrowed allocation. */
template <class Step>
static __global__ void generated_checked_transpose_pair(const double* matrix,
                                                        const double* first_vector,
                                                        const double* second_vector,
                                                        double* first_output, double* second_output,
                                                        std::size_t count, std::size_t columns,
                                                        int* error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const auto batch = index / columns, row = index % columns;
    double first = 0, second = 0;
    bool valid = true;
    for (std::size_t k = 0; k < columns; ++k) {
      if (!Step::update(matrix[(batch * columns + row) * columns + k],
                        matrix[(batch * columns + k) * columns + row],
                        first_vector[batch * columns + k], second_vector[batch * columns + k],
                        first, second)) {
        valid = false;
        break;
      }
    }
    if (!valid) atomicCAS(error, 0, 1);
    first_output[index] = valid ? first : 0;
    second_output[index] = valid ? second : 0;
  }
}

/** Prepared projection of the canonical compiler requests for one AOT stage.
 * Each stage has at most a full batch and a tail batch. All descriptor storage,
 * validation and provider setup occur before execution; replay only selects an
 * already prepared shape and changes borrowed tensor addresses. The enclosing
 * native owner keeps both the table and its borrowed context alive together.
 */
class PreparedContractions {
 public:
  // Graph launches need their own replay work accounting. Until that owner is
  // connected, reject capture instead of counting only the capture enqueue.
  static constexpr bool supports_capture = false;
  /** Caller-owned, stream-exclusive scratch for independent FP64 products.
   * CuMetal retains ordinary execution instead of depending on an unavailable
   * pointer-batched entry. This size is charged before execution, never here. */
  static constexpr std::size_t independent_pair_storage_bytes() {
#if GENERATIVEQC_CUDA_PROVIDER_CUMETAL
    return 0;
#else
    return sizeof(IndependentPairPointers);
#endif
  }
  // Include owner records, bounded variant storage and a conservative second
  // descriptor copy live during construction. No cache grows during replay.
  static constexpr std::size_t storage_bytes(std::size_t requests, std::size_t variants = 1) {
    return sizeof(PreparedContractions) + 2 * sizeof(Variant) +
           2 * variants * requests *
               (sizeof(ContractionRequest) + sizeof(ContractionAlgorithm) +
                sizeof(ContractionOperand)
#if GENERATIVEQC_HAS_CUTENSOR
                + sizeof(std::unique_ptr<CudaCutensorContraction>)
#endif
#if GENERATIVEQC_HAS_CUBLASLT
                + sizeof(std::unique_ptr<CudaCublasLtContraction>)
#endif
#if GENERATIVEQC_HAS_CUTLASS
                + sizeof(std::unique_ptr<CudaCutlassContraction>)
#endif
               );
  }

  /** Bind one shape transactionally. Optional provider plans are fully prepared
   * before publishing the variant; rejection releases all provisional plans and
   * leaves executable variants unchanged. Context-retained module charges survive
   * rejection and release, and must remain in the enclosing owner's budget.
   * A hard retaining-load failure quarantines this table, including its older
   * variants. Neither release nor a fresh plan can readmit an unknown overrun.
   * The caller owns fallback selection and budgets
   * reservation.total_bytes(number_of_optional_plans) in addition to the table.
   * A mixed table must supply ceilings valid for every selected provider.
   * Pure affine requests need no matrix recipe when that provider is selected.
   * CUTLASS requires the actual AOT artifact digest as execution provenance. */
  void add(std::size_t o, std::size_t v, std::size_t q, std::vector<ContractionRequest> requests,
           CudaContractionContext& context, std::size_t& calls, std::size_t& summands,
           std::vector<ContractionAlgorithm> algorithms = {},
           ContractionProviderReservation reservation = {}, std::string_view artifact = {},
           std::vector<ContractionOperand> batch_scales = {}) {
    require_safe_retained_cache();
    if (variants_.size() == 2) throw std::length_error("native contraction batch variant bound");
    if (!context.prepared()) throw std::logic_error("native contraction provider is not prepared");
    if (algorithms.empty()) algorithms.assign(requests.size(), ContractionAlgorithm::PedanticBlas);
    if (algorithms.size() != requests.size() || algorithms.capacity() > algorithms.size())
      throw std::invalid_argument("native contraction algorithm table bound");
    if (batch_scales.empty()) batch_scales.resize(requests.size());
    if (batch_scales.size() != requests.size() || batch_scales.capacity() > batch_scales.size())
      throw std::invalid_argument("native contraction batch-scale table bound");
    for (std::size_t slot = 0; slot < requests.size(); ++slot) {
      requests[slot].validate_batch_scale(batch_scales[slot]);
      if (!requests[slot].checked_update_identity.empty() &&
          algorithms[slot] != ContractionAlgorithm::GeneratedOrdered)
        throw ContractionPreparationUnavailable(
            "provider does not implement ordered scalar checks");
      if (batch_scales[slot].rank && algorithms[slot] != ContractionAlgorithm::GeneratedOrdered &&
          algorithms[slot] != ContractionAlgorithm::PedanticBlas)
        throw ContractionPreparationUnavailable("provider does not implement weighted publication");
    }
    for (auto algorithm : algorithms) {
      if ((algorithm != ContractionAlgorithm::PedanticBlas &&
           algorithm != ContractionAlgorithm::GeneratedOrdered &&
           algorithm != ContractionAlgorithm::CutensorAffine &&
           algorithm != ContractionAlgorithm::CublasLtMatmul &&
           algorithm != ContractionAlgorithm::CutlassAot) ||
          (algorithm == ContractionAlgorithm::PedanticBlas && !context.handle()))
        throw std::invalid_argument("native contraction provider unavailable");
#if !GENERATIVEQC_HAS_CUTENSOR
      if (algorithm == ContractionAlgorithm::CutensorAffine)
        throw ContractionPreparationUnavailable("cuTENSOR was not enabled in this build");
#endif
#if !GENERATIVEQC_HAS_CUTLASS
      if (algorithm == ContractionAlgorithm::CutlassAot)
        throw ContractionPreparationUnavailable("CUTLASS was not enabled in this build");
#endif
#if !GENERATIVEQC_HAS_CUBLASLT
      if (algorithm == ContractionAlgorithm::CublasLtMatmul)
        throw ContractionPreparationUnavailable("cuBLASLt was not enabled in this build");
#endif
    }
    cudaStreamCaptureStatus capture{};
    generativeqc_tensor::cuda_check(cudaStreamIsCapturing(context.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("native descriptor preparation is forbidden during capture");
    for (const auto& variant : variants_)
      if (variant.o == o && variant.v == v && variant.q == q)
        throw std::invalid_argument("duplicate native contraction batch variant");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (algorithms[i] == ContractionAlgorithm::CutensorAffine ||
          algorithms[i] == ContractionAlgorithm::CublasLtMatmul ||
          algorithms[i] == ContractionAlgorithm::CutlassAot)
        requests[i].validate_affine();
      else
        requests[i].validate();
    }
    if (variants_.empty()) variants_.reserve(2);
    if (variants_.capacity() > 2 || requests.capacity() > requests.size())
      throw std::length_error("native descriptor allocation exceeds admitted bound");
    if (context_ && (context_ != &context || generation_ != context.generation()))
      throw std::invalid_argument("native contraction table cannot mix contexts");
    if (calls_ && (calls_ != &calls || summands_ != &summands))
      throw std::invalid_argument("native contraction table cannot mix work counters");
    int device{};
    generativeqc_tensor::cuda_check(cudaGetDevice(&device));
    if (device != context.device()) throw std::logic_error("native preparation device changed");
    if (retained_cache_bytes_ && device != retained_cache_device_)
      throw std::logic_error("native contraction retained module device changed");
    Variant variant{o, v, q, std::move(requests), std::move(algorithms), std::move(batch_scales)};
#if GENERATIVEQC_HAS_CUTENSOR || GENERATIVEQC_HAS_CUBLASLT || GENERATIVEQC_HAS_CUTLASS
    // All optional families can be live together during preparation. Include
    // retained cache charges from earlier attempts before allocating new plans.
    const auto count =
        std::count_if(variant.algorithms.begin(), variant.algorithms.end(), [](auto algorithm) {
          return algorithm == ContractionAlgorithm::CutensorAffine ||
                 algorithm == ContractionAlgorithm::CublasLtMatmul ||
                 algorithm == ContractionAlgorithm::CutlassAot;
        });
    (void)ContractionProviderReservation::checked_add(retained_cache_bytes_,
                                                      reservation.total_bytes(count));
#if GENERATIVEQC_HAS_CUTENSOR || GENERATIVEQC_HAS_CUBLASLT
    const auto prepare_optional = [&]<class Plan>(std::vector<std::unique_ptr<Plan>>& plans,
                                                  ContractionAlgorithm algorithm) {
      if (std::find(variant.algorithms.begin(), variant.algorithms.end(), algorithm) ==
          variant.algorithms.end())
        return;
      if (reservation.host_bytes < sizeof(Plan))
        throw ContractionPreparationUnavailable(
            "optional provider host reservation is insufficient");
      plans.resize(variant.requests.size());
      if (plans.capacity() > plans.size())
        throw std::length_error("native provider pointer table exceeds admitted bound");
      for (std::size_t i = 0; i < variant.requests.size(); ++i) {
        if (variant.algorithms[i] != algorithm) continue;
#if defined(GENERATIVEQC_TEST_HOOKS)
        auto& remaining = algorithm == ContractionAlgorithm::CutensorAffine
                              ? cutensor_preparations_before_rejection_for_test
                              : cublaslt_preparations_before_rejection_for_test;
        if (remaining == 0)
          throw ContractionPreparationUnavailable("injected optional provider rejection");
        if (remaining > 0) --remaining;
#endif
        auto& plan = plans[i];
        plan = std::make_unique<Plan>();
        if (!plan->prepare(variant.requests[i], context.stream(), reservation.workspace_bytes,
                           reservation.provider_bytes, reservation.host_bytes))
          throw ContractionPreparationUnavailable(std::string(plan->rejection()));
      }
    };
#endif
    try {
#if GENERATIVEQC_HAS_CUTENSOR
      prepare_optional(variant.cutensor, ContractionAlgorithm::CutensorAffine);
#endif
#if GENERATIVEQC_HAS_CUBLASLT
      prepare_optional(variant.cublaslt, ContractionAlgorithm::CublasLtMatmul);
#endif
#if GENERATIVEQC_HAS_CUTLASS
      if (std::find(variant.algorithms.begin(), variant.algorithms.end(),
                    ContractionAlgorithm::CutlassAot) != variant.algorithms.end()) {
        if (reservation.host_bytes < sizeof(CudaCutlassContraction) || !reservation.cache_bytes)
          throw ContractionPreparationUnavailable("CUTLASS host/module reservation missing");
        variant.cutlass.resize(variant.requests.size());
        if (variant.cutlass.capacity() > variant.cutlass.size())
          throw std::length_error("native CUTLASS pointer table exceeds admitted bound");
        for (std::size_t i = 0; i < variant.requests.size(); ++i) {
          if (variant.algorithms[i] != ContractionAlgorithm::CutlassAot) continue;
#if defined(GENERATIVEQC_TEST_HOOKS)
          auto& remaining = cutlass_preparations_before_rejection_for_test;
          if (remaining == 0)
            throw ContractionPreparationUnavailable("injected CUTLASS preparation rejection");
          if (remaining > 0) --remaining;
#endif
          auto& plan = variant.cutlass[i];
          plan = std::make_unique<CudaCutlassContraction>();
          const auto remember_modules = [&] {
            const auto charge = plan->module_bytes();
            if (!charge) return;
            retained_cache_device_ = device;
            if (charge > std::numeric_limits<std::size_t>::max() - retained_cache_bytes_) {
              retained_cache_bytes_ = std::numeric_limits<std::size_t>::max();
              retained_cache_quarantined_ = true;
              throw std::length_error("native contraction retained module accounting overflow");
            }
            retained_cache_bytes_ += charge;
          };
          bool ready{};
          try {
            ready = plan->prepare(variant.requests[i], context.stream(), artifact,
                                  reservation.host_bytes, reservation.cache_bytes);
          } catch (...) {
            // No fallback may assume that a failed loader returned its modules
            // to CUDA or stayed inside its reservation. A fresh plan publishes
            // module_bytes only once loading begins. Preserve the failure and
            // known charge floor before this provisional owner disappears.
            if (plan->module_bytes()) retained_cache_quarantined_ = true;
            remember_modules();
            throw;
          }
          remember_modules();
          if (!ready) throw ContractionPreparationUnavailable("CUTLASS preparation unavailable");
        }
      }
#else
      (void)artifact;
#endif
    } catch (...) {
      // Failure of the second family must also drain the first family's plans.
      release_variant(variant);
      throw;
    }
#else
    (void)reservation;
    (void)artifact;
#endif
    variants_.push_back(std::move(variant));
    context_ = &context;
    generation_ = context.generation();
    calls_ = &calls;
    summands_ = &summands;
  }

  explicit operator bool() const noexcept { return !variants_.empty(); }

  /** Unsafe retained loading requires enclosing CUDA-context reconciliation.
   * The owner must carry both this state and the charge across table destruction;
   * release() does not clear it. There is no local reset/requalification API. */
  bool retained_cache_quarantined() const noexcept { return retained_cache_quarantined_; }

  /** Exact prepared workspace and observed provider device growth. Opaque
   * library host storage keeps its reservation; CUTLASS reports its exact native
   * plan size. Both exclude storage_bytes(). Cache charges include prior failed
   * preparations and released plans, not only the executable variants. Under
   * quarantine cache_bytes is only the known charge floor, not a measured bound
   * on all retained memory; SIZE_MAX also represents an unrepresentable sum. */
  ContractionProviderReservation optional_resources() const {
    ContractionProviderReservation result;
    result.cache_bytes = retained_cache_bytes_;
#if GENERATIVEQC_HAS_CUTENSOR || GENERATIVEQC_HAS_CUBLASLT
    const auto accumulate = [&](const auto& plans) {
      for (const auto& plan : plans) {
        if (!plan) continue;
        result.workspace_bytes = ContractionProviderReservation::checked_add(
            result.workspace_bytes, plan->workspace_bytes());
        result.provider_bytes = ContractionProviderReservation::checked_add(result.provider_bytes,
                                                                            plan->provider_bytes());
        result.host_bytes =
            ContractionProviderReservation::checked_add(result.host_bytes, plan->host_bytes());
      }
    };
    for (const auto& variant : variants_) {
#if GENERATIVEQC_HAS_CUTENSOR
      accumulate(variant.cutensor);
#endif
#if GENERATIVEQC_HAS_CUBLASLT
      accumulate(variant.cublaslt);
#endif
    }
#endif
#if GENERATIVEQC_HAS_CUTLASS
    for (const auto& variant : variants_)
      for (const auto& plan : variant.cutlass)
        if (plan)
          result.host_bytes =
              ContractionProviderReservation::checked_add(result.host_bytes, plan->host_bytes());
#endif
    return result;
  }

#if GENERATIVEQC_HAS_CUTENSOR
  /** Inspect each prepared optional plan without search, allocation or replay.
   * Logical variant dimensions and slot identify the owning compiler operation;
   * the callback receives resolved shape/precision and actual fixed plan policy.
   * No plan pointer or borrowed tensor address is exposed as an identity. */
  template <class F>
  void visit_optional_provenance(F&& consume) const {
    require_safe_retained_cache();
    if (!variants_.empty() &&
        (!context_ || !context_->prepared() || generation_ != context_->generation()))
      throw std::logic_error("stale native contraction context; prepare again");
    for (const auto& variant : variants_)
      for (std::size_t slot = 0; slot < variant.cutensor.size(); ++slot)
        if (variant.cutensor[slot])
          consume(variant.o, variant.v, variant.q, slot, variant.cutensor[slot]->provenance());
  }
#endif

#if GENERATIVEQC_HAS_CUBLASLT
  /** Provider-typed visitor keeps algorithm provenance available without
   * forcing existing cuTENSOR visitors to understand a different record type. */
  template <class F>
  void visit_matmul_provenance(F&& consume) const {
    require_safe_retained_cache();
    if (!variants_.empty() &&
        (!context_ || !context_->prepared() || generation_ != context_->generation()))
      throw std::logic_error("stale native contraction context; prepare again");
    for (const auto& variant : variants_)
      for (std::size_t slot = 0; slot < variant.cublaslt.size(); ++slot)
        if (variant.cublaslt[slot])
          consume(variant.o, variant.v, variant.q, slot, variant.cublaslt[slot]->provenance());
  }
#endif
#if GENERATIVEQC_HAS_CUTLASS
  /** Inspect resolved AOT provenance without retaining execution addresses. */
  template <class F>
  void visit_aot_provenance(F&& consume) const {
    require_safe_retained_cache();
    if (!variants_.empty() &&
        (!context_ || !context_->prepared() || generation_ != context_->generation()))
      throw std::logic_error("stale native contraction context; prepare again");
    for (const auto& variant : variants_)
      for (std::size_t slot = 0; slot < variant.cutlass.size(); ++slot)
        if (variant.cutlass[slot])
          consume(variant.o, variant.v, variant.q, slot, variant.cutlass[slot]->provenance());
  }
#endif
  /** Drain executable plans before fallback. optional_resources().cache_bytes
   * remains charged; the enclosing owner must carry it across table destruction
   * too if that owner continues using the same CUDA context. Quarantine also
   * survives release, so unsafe retaining failures cannot use this fallback. */
  void release() {
    for (auto& variant : variants_) release_variant(variant);
    variants_.clear();
    context_ = nullptr;
    calls_ = summands_ = nullptr;
  }

  template <class T, class CheckedStep = void>
  void execute(std::size_t slot, std::size_t o, std::size_t v, std::size_t q, cudaStream_t stream,
               const T* a, const T* b, T* output, int* error,
               const T* batch_scale = nullptr) const {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>);
    const auto* selected = &bound_variant(o, v, q, stream);
    if (slot >= selected->requests.size())
      throw std::logic_error("native contraction shape changed; prepare again");
    const auto& r = selected->requests[slot];
    if (r.checked_transpose_pair_role)
      throw std::invalid_argument("coupled checked contractions require joint execution");
    if constexpr (std::is_void_v<CheckedStep>) {
      if (!r.checked_update_identity.empty())
        throw std::invalid_argument("checked contraction requires its compiler scalar helper");
    } else {
      static_assert(std::is_same_v<T, double>);
      if (r.checked_update_identity.empty() ||
          r.checked_update_identity != CheckedStep::update_identity ||
          r.checked_publication_identity != CheckedStep::publication_identity)
        throw std::invalid_argument("scalar helper differs from the prepared contraction");
      constexpr bool symmetric = requires { CheckedStep::right_symmetrization; };
      if (r.checked_right_symmetrization != symmetric)
        throw std::invalid_argument("scalar helper differs from its prepared input views");
    }
    if (bool(selected->batch_scales[slot].rank) != bool(batch_scale))
      throw std::invalid_argument("contraction batch-scale input differs from prepared region");
    // Semantic work remains valid for both matrix and general affine layouts.
    const auto work = r.affine_summands();
    if (*calls_ == std::numeric_limits<std::size_t>::max() ||
        work > std::numeric_limits<std::size_t>::max() - *summands_)
      throw std::length_error("native contraction diagnostic counter overflow");
#if GENERATIVEQC_HAS_CUTENSOR
    if (selected->algorithms[slot] == ContractionAlgorithm::CutensorAffine) {
      selected->cutensor[slot]->execute(stream, a, b, output, error);
      ++*calls_;
      *summands_ += work;
      return;
    }
#endif
#if GENERATIVEQC_HAS_CUBLASLT
    if (selected->algorithms[slot] == ContractionAlgorithm::CublasLtMatmul) {
      selected->cublaslt[slot]->execute(stream, a, b, output, error);
      ++*calls_;
      *summands_ += work;
      return;
    }
#endif
#if GENERATIVEQC_HAS_CUTLASS
    if (selected->algorithms[slot] == ContractionAlgorithm::CutlassAot) {
      selected->cutlass[slot]->execute(stream, a, b, output, error);
      ++*calls_;
      *summands_ += work;
      return;
    }
#endif
    execute_matrix_contraction<T, CheckedStep>(*context_, r, selected->algorithms[slot], stream, a,
                                               b, output, error, batch_scale);
    ++*calls_;
    *summands_ += work;
  }

  /** Query an already-prepared independent pair without choosing a provider.
   * Checked/scaled/mixed/batched requests retain their original execution.
   * Binding, context generation, device and capture errors remain hard errors. */
  bool independent_pair_supported(std::size_t slot, std::size_t occupied, std::size_t virtuals,
                                  std::size_t auxiliary, cudaStream_t stream) const {
    const auto& selected = bound_variant(occupied, virtuals, auxiliary, stream);
    return independent_pair_compatible(selected, slot);
  }

  /** Apply one original request to two independent sets of borrowed views.
   * The caller owns aligned device scratch until this stream drains, and cannot
   * reuse it concurrently on another stream. No allocation/provider preparation
   * occurs here. Sharing read-only inputs is legal; every output must be disjoint
   * from both inputs of both products and from scratch. All refusals/counter
   * checks precede enqueue, and execution failures never retry partial work.
   * One dispatch counts two semantic products and every original finite value. */
  void execute_independent_pair(std::size_t slot, std::size_t occupied, std::size_t virtuals,
                                std::size_t auxiliary, cudaStream_t stream,
                                const double* first_left, const double* second_left,
                                const double* first_right, const double* second_right,
                                double* first_output, double* second_output, int* error,
                                void* pointer_storage, std::size_t pointer_bytes) const {
    const auto& selected = bound_variant(occupied, virtuals, auxiliary, stream);
    if (!independent_pair_compatible(selected, slot))
      throw std::logic_error("native contraction has no prepared independent-pair recipe");
#if !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
    const auto& request = selected.requests[slot];
    if (!first_left || !second_left || !first_right || !second_right || !first_output ||
        !second_output || !error || !pointer_storage ||
        pointer_bytes < independent_pair_storage_bytes() ||
        reinterpret_cast<std::uintptr_t>(pointer_storage) % alignof(IndependentPairPointers))
      throw std::invalid_argument("independent contraction pair buffer/scratch mismatch");
    const auto overlaps = [](const void* first, std::size_t first_bytes, const void* second,
                             std::size_t second_bytes) {
      const auto first_address = reinterpret_cast<std::uintptr_t>(first);
      const auto second_address = reinterpret_cast<std::uintptr_t>(second);
      return first_address <= second_address ? second_address - first_address < first_bytes
                                             : first_address - second_address < second_bytes;
    };
    const auto left_bytes =
        contraction_product(request.operands[0].storage_elements(), sizeof(double));
    const auto right_bytes =
        contraction_product(request.operands[1].storage_elements(), sizeof(double));
    const auto output_bytes =
        contraction_product(request.operands[2].storage_elements(), sizeof(double));
    if (overlaps(first_output, output_bytes, second_output, output_bytes))
      throw std::invalid_argument("independent contraction outputs must be disjoint");
    for (const auto* output : {first_output, second_output}) {
      for (const auto* input : {first_left, second_left})
        if (overlaps(output, output_bytes, input, left_bytes))
          throw std::invalid_argument("independent contraction output aliases an input");
      for (const auto* input : {first_right, second_right})
        if (overlaps(output, output_bytes, input, right_bytes))
          throw std::invalid_argument("independent contraction output aliases an input");
      if (overlaps(pointer_storage, independent_pair_storage_bytes(), output, output_bytes))
        throw std::invalid_argument("independent contraction scratch aliases an output");
      if (overlaps(error, sizeof(int), output, output_bytes))
        throw std::invalid_argument("independent contraction arithmetic state aliases an output");
    }
    for (const auto* input : {first_left, second_left}) {
      if (overlaps(pointer_storage, independent_pair_storage_bytes(), input, left_bytes))
        throw std::invalid_argument("independent contraction scratch aliases an input");
      if (overlaps(error, sizeof(int), input, left_bytes))
        throw std::invalid_argument("independent contraction arithmetic state aliases an input");
    }
    for (const auto* input : {first_right, second_right}) {
      if (overlaps(pointer_storage, independent_pair_storage_bytes(), input, right_bytes))
        throw std::invalid_argument("independent contraction scratch aliases an input");
      if (overlaps(error, sizeof(int), input, right_bytes))
        throw std::invalid_argument("independent contraction arithmetic state aliases an input");
    }
    if (overlaps(pointer_storage, independent_pair_storage_bytes(), error, sizeof(int)))
      throw std::invalid_argument("independent contraction scratch aliases arithmetic state");
    const auto work = contraction_product(request.affine_summands(), 2);
    if (*calls_ == std::numeric_limits<std::size_t>::max() ||
        work > std::numeric_limits<std::size_t>::max() - *summands_)
      throw std::length_error("native contraction diagnostic counter overflow");
    auto* table = static_cast<IndependentPairPointers*>(pointer_storage);
    bind_independent_pair_pointers<<<1, 1, 0, stream>>>(table, first_left, second_left, first_right,
                                                        second_right, first_output, second_output);
    generativeqc_tensor::cuda_check(cudaGetLastError());
    const auto transpose_left = request.a_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
    const auto transpose_right = request.b_trans == 'N' ? CUBLAS_OP_N : CUBLAS_OP_T;
    const double alpha = request.coefficient, beta = request.beta;
    generativeqc_tensor::blas_check(cublasDgemmBatched(
        context_->handle(), transpose_right, transpose_left, int(request.n), int(request.m),
        int(request.k), &alpha, table->right, int(request.leading_dimension(1)), table->left,
        int(request.leading_dimension(0)), &beta, table->outputs, int(request.leading_dimension(2)),
        2));
    const auto count = request.output_elements();
    const auto leading_output = request.leading_dimension(2);
    // Dense adjacent cubes share one scan without omitting any finite check.
    // Padded or unrelated outputs keep their two original affine scans.
    if (leading_output == request.n && second_output == first_output + count) {
      const auto combined = contraction_product(count, 2);
      audit_contraction<<<generativeqc_tensor::blocks(combined, 256), 256, 0, stream>>>(
          first_output, combined, error);
    } else {
      for (const auto* output : {first_output, second_output})
        audit_contraction<<<generativeqc_tensor::blocks(count, 256), 256, 0, stream>>>(
            output, count, error, request.n, leading_output);
    }
    generativeqc_tensor::cuda_check(cudaGetLastError());
    ++*calls_;
    *summands_ += work;
#endif
  }

  /** Execute a compiler-proven forward/transpose pair with joint checked
   * publication. All binding, pointer and counter checks occur
   * before enqueue; failure never falls back to separate partial contractions. */
  template <class Step>
  void execute_checked_transpose_pair(std::size_t first_slot, std::size_t second_slot,
                                      std::size_t o, std::size_t v, std::size_t q,
                                      cudaStream_t stream, const double* matrix,
                                      const double* first_vector, const double* second_vector,
                                      double* first_output, double* second_output,
                                      int* error) const {
    const auto& selected = bound_variant(o, v, q, stream);
    if (first_slot >= selected.requests.size() || second_slot >= selected.requests.size())
      throw std::out_of_range("unknown coupled contraction sites");
    const auto& first = selected.requests[first_slot];
    const auto& second = selected.requests[second_slot];
    if (first.checked_transpose_pair_role != 1 || second.checked_transpose_pair_role != 2 ||
        first.checked_update_identity != Step::update_identity ||
        second.checked_update_identity != Step::update_identity ||
        first.scientific_identity != second.scientific_identity ||
        first.batches != second.batches || first.m != second.m ||
        selected.batch_scales[first_slot].rank || selected.batch_scales[second_slot].rank ||
        selected.algorithms[first_slot] != ContractionAlgorithm::GeneratedOrdered ||
        selected.algorithms[second_slot] != ContractionAlgorithm::GeneratedOrdered)
      throw std::invalid_argument("scalar helper differs from the coupled contraction binding");
    if (!matrix || !first_vector || !second_vector || !first_output || !second_output || !error)
      throw std::invalid_argument("coupled contraction buffer address mismatch");
    const auto overlaps = [](const void* a, std::size_t a_bytes, const void* b,
                             std::size_t b_bytes) {
      const auto left = reinterpret_cast<std::uintptr_t>(a);
      const auto right = reinterpret_cast<std::uintptr_t>(b);
      return left <= right ? right - left < a_bytes : left - right < b_bytes;
    };
    const auto vector_bytes = contraction_product(first.output_elements(), sizeof(double));
    const auto matrix_bytes =
        contraction_product(first.operands[0].storage_elements(), sizeof(double));
    for (const auto* output : {first_output, second_output})
      if (overlaps(output, vector_bytes, matrix, matrix_bytes) ||
          overlaps(output, vector_bytes, first_vector, vector_bytes) ||
          overlaps(output, vector_bytes, second_vector, vector_bytes))
        throw std::invalid_argument("coupled contraction output aliases a readonly input");
    if (overlaps(first_output, vector_bytes, second_output, vector_bytes))
      throw std::invalid_argument("coupled contraction outputs overlap");
    const auto work = contraction_product(first.summands(), 2);
    if (*calls_ > std::numeric_limits<std::size_t>::max() - 2 ||
        work > std::numeric_limits<std::size_t>::max() - *summands_)
      throw std::length_error("native contraction diagnostic counter overflow");
    const auto count = first.output_elements();
    generated_checked_transpose_pair<Step>
        <<<generativeqc_tensor::blocks(count, 256), 256, 0, stream>>>(
            matrix, first_vector, second_vector, first_output, second_output, count, first.m,
            error);
    generativeqc_tensor::cuda_check(cudaGetLastError());
    *calls_ += 2;
    *summands_ += work;
  }

 private:
  void require_safe_retained_cache() const {
    if (retained_cache_quarantined_)
      throw std::logic_error("native contraction retained module loading requires reconciliation");
  }
  struct Variant {
    std::size_t o, v, q;
    std::vector<ContractionRequest> requests;
    std::vector<ContractionAlgorithm> algorithms;
    std::vector<ContractionOperand> batch_scales;
#if GENERATIVEQC_HAS_CUTENSOR
    std::vector<std::unique_ptr<CudaCutensorContraction>> cutensor;
#endif
#if GENERATIVEQC_HAS_CUBLASLT
    std::vector<std::unique_ptr<CudaCublasLtContraction>> cublaslt;
#endif
#if GENERATIVEQC_HAS_CUTLASS
    std::vector<std::unique_ptr<CudaCutlassContraction>> cutlass;
#endif
  };
  static bool independent_pair_compatible(const Variant& selected, std::size_t slot) {
    if (slot >= selected.requests.size())
      throw std::logic_error("native contraction shape changed; prepare again");
#if GENERATIVEQC_CUDA_PROVIDER_CUMETAL
    return false;
#else
    const auto& request = selected.requests[slot];
    return selected.algorithms[slot] == ContractionAlgorithm::PedanticBlas &&
           request.precision.is_strict_fp64() &&
           request.publication_dtype == PrecisionDtype::Fp64 && request.batches == 1 &&
           request.checked_update_identity.empty() &&
           request.checked_publication_identity.empty() && !request.checked_right_symmetrization &&
           !request.checked_transpose_pair_role && !selected.batch_scales[slot].rank;
#endif
  }
  const Variant& bound_variant(std::size_t o, std::size_t v, std::size_t q,
                               cudaStream_t stream) const {
    // Every execution entry, including joint checked publication, must honor
    // context-retained module quarantine before looking up an older binding.
    require_safe_retained_cache();
    if (!context_ || !context_->prepared() || generation_ != context_->generation() ||
        stream != context_->stream())
      throw std::logic_error("stale native contraction context; prepare again");
    cudaStreamCaptureStatus capture{};
    generativeqc_tensor::cuda_check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("native contraction capture requires replay work accounting");
    int device{};
    generativeqc_tensor::cuda_check(cudaGetDevice(&device));
    if (device != context_->device()) throw std::logic_error("native contraction device changed");
    for (const auto& variant : variants_)
      if (variant.o == o && variant.v == v && variant.q == q) return variant;
    throw std::logic_error("native contraction shape changed; prepare again");
  }
  static void release_variant(Variant& variant) {
#if GENERATIVEQC_HAS_CUTENSOR
    for (auto& plan : variant.cutensor)
      if (plan) plan->release();
#endif
#if GENERATIVEQC_HAS_CUBLASLT
    for (auto& plan : variant.cublaslt)
      if (plan) plan->release();
#endif
#if GENERATIVEQC_HAS_CUTLASS
    for (auto& plan : variant.cutlass)
      if (plan) plan->release();
#endif
    (void)variant;
  }
  std::vector<Variant> variants_;
  CudaContractionContext* context_{};
  std::size_t generation_{};
  std::size_t retained_cache_bytes_{};
  int retained_cache_device_{};
  bool retained_cache_quarantined_{};
  std::size_t *calls_{}, *summands_{};
};

#endif  // defined(__CUDACC__)

/** Borrowed-handle strict-IEEE BLAS submission helpers for callers that already own a
 * prepared CudaContractionContext handle on an admitted stream. */
inline cublasStatus_t borrowed_set_pedantic_math(cublasHandle_t handle) {
  return cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
}

inline cublasStatus_t borrowed_dgemm(cublasHandle_t handle, cublasOperation_t op_a,
                                     cublasOperation_t op_b, int m, int n, int k, double alpha,
                                     const double* a, int lda, const double* b, int ldb,
                                     double beta, double* c, int ldc) {
  return cublasDgemm(handle, op_a, op_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
}

inline cublasStatus_t borrowed_sgemm(cublasHandle_t handle, cublasOperation_t op_a,
                                     cublasOperation_t op_b, int m, int n, int k, float alpha,
                                     const float* a, int lda, const float* b, int ldb, float beta,
                                     float* c, int ldc) {
  return cublasSgemm(handle, op_a, op_b, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
}

inline cublasStatus_t borrowed_dgemm_strided_batched(cublasHandle_t handle, cublasOperation_t op_a,
                                                     cublasOperation_t op_b, int m, int n, int k,
                                                     double alpha, const double* a, int lda,
                                                     long long stride_a, const double* b, int ldb,
                                                     long long stride_b, double beta, double* c,
                                                     int ldc, long long stride_c, int batch) {
  return cublasDgemmStridedBatched(handle, op_a, op_b, m, n, k, &alpha, a, lda, stride_a, b, ldb,
                                   stride_b, &beta, c, ldc, stride_c, batch);
}

inline cublasStatus_t borrowed_sgemm_strided_batched(cublasHandle_t handle, cublasOperation_t op_a,
                                                     cublasOperation_t op_b, int m, int n, int k,
                                                     float alpha, const float* a, int lda,
                                                     long long stride_a, const float* b, int ldb,
                                                     long long stride_b, float beta, float* c,
                                                     int ldc, long long stride_c, int batch) {
  return cublasSgemmStridedBatched(handle, op_a, op_b, m, n, k, &alpha, a, lda, stride_a, b, ldb,
                                   stride_b, &beta, c, ldc, stride_c, batch);
}

}  // namespace generativeqc::tensor
