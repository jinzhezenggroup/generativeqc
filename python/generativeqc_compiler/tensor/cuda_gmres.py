"""Build-time CUDA schedules for generic restarted right-preconditioned GMRES.

This is generic FP64 linear algebra, not a second scientific derivative algebra.
The native response owner supplies the operator, storage, stream, finite limits
and graph ownership. The generated iteration controller keeps the stop decision
and numerical scalars on the device.
No method, occupation, density, XC or integral policy belongs in this schedule.
"""


def emit_cuda_gmres() -> str:
    """Emit deterministic kernels; importing/generating needs no CUDA runtime.

    One block owns each reduction, so no atomics reorder floating reductions.
    Norms use a scaled sum of squares rather than dot(x,x), including for tiny
    RHSs. Two-pass MGS is selectable; every candidate gets a true residual test,
    so neither a projected residual nor an Arnoldi breakdown publishes a result.
    """
    return r"""#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "response/cuda_gmres.hpp"

namespace generativeqc::response::cuda_gmres_detail {
using Status = CudaGmresStatus;
constexpr unsigned threads = 256;
struct State : CudaGmresDeviceReceipt {
  int breakdown;
  std::size_t column;
  double norm_before;
  double norm_after;
};

__device__ void fail(State* state, Status status) {
  atomicCAS(&state->code, 0, static_cast<int>(status));
}

__device__ int status_code(State* state) {
  // Peer lanes/blocks can report failure while a vector kernel is entering.
  // Only the flag is polled here; stream/barrier ordering owns other state.
  return atomicCAS(&state->code, 0, 0);
}

__global__ void validate(const double* rhs, const double* diagonal, std::size_t count,
                         double floor, const int* upstream, State* state) {
  if (upstream && *upstream) {
    if (!blockIdx.x && !threadIdx.x) fail(state, Status::nonfinite_input);
    return;
  }
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x) {
    if (!isfinite(rhs[index])) fail(state, Status::nonfinite_input);
    if (diagonal && (!isfinite(diagonal[index]) || fabs(diagonal[index]) <= floor))
      fail(state, Status::invalid_preconditioner);
  }
}

__device__ __forceinline__ void lassq(double value, double& scale, double& inv_scale, double& sum) {
  const double magnitude = fabs(value);
  if (magnitude == 0.0) return;
  if (scale < magnitude) {
    // Cache 1/scale inside the safe exponent band so the common branch avoids
    // a per-element FP64 division while preserving exact scaling for 1e-250..1e200.
    const double next_inv =
        (magnitude >= 0x1p-500 && magnitude <= 0x1p+500) ? (1.0 / magnitude) : 0.0;
    const double ratio = next_inv != 0.0 ? (scale * next_inv) : (scale / magnitude);
    sum = fma(sum, ratio * ratio, 1.0);
    scale = magnitude;
    inv_scale = next_inv;
  } else {
    const double ratio = inv_scale != 0.0 ? (magnitude * inv_scale) : (magnitude / scale);
    sum = fma(ratio, ratio, sum);
  }
}

__device__ __forceinline__ void merge_lassq(double& scale, double& sum,
                                            double other_scale, double other_sum) {
  if (other_scale == 0.0) return;
  if (scale < other_scale) {
    const double ratio = scale / other_scale;
    sum = fma(sum, ratio * ratio, other_sum);
    scale = other_scale;
  } else {
    const double ratio = other_scale / scale;
    sum = fma(other_sum, ratio * ratio, sum);
  }
}

__global__ void norm(const double* __restrict__ values, std::size_t count, double* output,
                     State* state, Status failure) {
  constexpr unsigned warps = threads / 32;
  __shared__ double warp_scales[warps], warp_sums[warps];
  __shared__ int active;
  if (!threadIdx.x) active = state->code == 0;
  __syncthreads();
  if (!active) return;
  double scale = 0.0, inv_scale = 0.0, sum = 0.0;
  for (std::size_t index = threadIdx.x; index < count; index += blockDim.x) {
    const double value = values[index];
    if (!isfinite(value)) fail(state, failure);
    else lassq(value, scale, inv_scale, sum);
  }
  const unsigned lane = threadIdx.x & 31U;
  for (unsigned offset = 16; offset; offset >>= 1) {
    const double other_scale = __shfl_down_sync(0xffffffffU, scale, offset);
    const double other_sum = __shfl_down_sync(0xffffffffU, sum, offset);
    if (lane < offset) merge_lassq(scale, sum, other_scale, other_sum);
  }
  if (lane == 0U) {
    warp_scales[threadIdx.x >> 5] = scale;
    warp_sums[threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 32U) {
    scale = threadIdx.x < warps ? warp_scales[threadIdx.x] : 0.0;
    sum = threadIdx.x < warps ? warp_sums[threadIdx.x] : 0.0;
    for (unsigned offset = warps / 2; offset; offset >>= 1) {
      const double other_scale = __shfl_down_sync(0xffffffffU, scale, offset);
      const double other_sum = __shfl_down_sync(0xffffffffU, sum, offset);
      if (lane < offset) merge_lassq(scale, sum, other_scale, other_sum);
    }
    if (!threadIdx.x && !status_code(state)) {
      const double result = scale * sqrt(sum);
      if (!isfinite(result)) fail(state, failure);
      else *output = result;
    }
  }
}

__global__ void initial(State* state, double relative, double absolute, bool seeded) {
  if (state->code) return;
  if (!seeded) state->residual_norm = state->rhs_norm;
  state->tolerance = fmax(absolute, relative * state->rhs_norm);
  if (state->residual_norm <= state->tolerance)
    state->code = static_cast<int>(Status::converged);
}

__global__ void cycle(State* state, double* target) {
  if (!state->column) target[0] = state->residual_norm;
}

__global__ void prepare_direction(const double* __restrict__ residual,
                                  double* __restrict__ basis, double* __restrict__ base,
                                  const double* __restrict__ candidate,
                                  const double* __restrict__ diagonal,
                                  double* __restrict__ directions,
                                  double* __restrict__ action_input,
                                  std::size_t count, State* state) {
  const auto column = state->column;
  const bool has_iterations = state->iterations != 0;
  const double residual_norm = state->residual_norm;
  // Hoist reciprocal only inside the safe exponent band so extreme tiny/huge
  // norms (e.g. 1e-250, 1e200) preserve exact division without overflow/underflow.
  const bool use_reciprocal =
      !column && isfinite(residual_norm) && residual_norm >= 0x1p-500 && residual_norm <= 0x1p+500;
  const double inv_residual_norm = use_reciprocal ? (1.0 / residual_norm) : 0.0;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x) {
    double basis_value;
    if (!column) {
      if (has_iterations) base[index] = candidate[index];
      const double normalized = use_reciprocal ? (residual[index] * inv_residual_norm)
                                               : (residual[index] / residual_norm);
      if (!isfinite(normalized)) fail(state, Status::numerical_failure);
      basis[index] = normalized;
      basis_value = normalized;
    } else {
      basis_value = basis[column * count + index];
    }
    const auto entry = column * count + index;
    const double value = diagonal ? basis_value / diagonal[index] : basis_value;
    if (!isfinite(value)) fail(state, Status::invalid_preconditioner);
    directions[entry] = action_input[index] = value;
  }
}

// One block owns each MGS projection as before. Keeping the row loop in this
// same block avoids O(restart**2) graph nodes and uses warp-shuffle tree
// reductions to cut shared memory and barrier overhead per MGS step.
__global__ void orthogonalize(const double* __restrict__ basis, double* __restrict__ work,
                              double* __restrict__ hessenberg, std::size_t count,
                              std::size_t leading, unsigned passes, State* state) {
  constexpr unsigned warps = threads / 32;
  __shared__ double warp_partial[warps];
  __shared__ int failed;
  const auto column = state->column;
  auto* entries = hessenberg + column * leading;
  for (unsigned pass = 0; pass < passes; ++pass) {
    for (std::size_t row = 0; row <= column; ++row) {
      if (!threadIdx.x) failed = state->code;
      __syncthreads();
      if (failed) return;
      const auto* __restrict__ left = basis + row * count;
      // Use four independent Kahan lanes per thread to expose ILP/MLP inside
      // the single-CTA dot product while preserving compensated accuracy.
      double sum0 = 0.0, corr0 = 0.0;
      double sum1 = 0.0, corr1 = 0.0;
      double sum2 = 0.0, corr2 = 0.0;
      double sum3 = 0.0, corr3 = 0.0;
      const std::size_t step = blockDim.x;
      const std::size_t stride4 = step * 4;
      std::size_t index = threadIdx.x;
      for (; index + 3 * step < count; index += stride4) {
        const std::size_t i1 = index + step;
        const std::size_t i2 = index + 2 * step;
        const std::size_t i3 = index + 3 * step;
        const double l0 = left[index], w0 = work[index];
        const double l1 = left[i1], w1 = work[i1];
        const double l2 = left[i2], w2 = work[i2];
        const double l3 = left[i3], w3 = work[i3];
        const double adj0 = l0 * w0 - corr0;
        const double adj1 = l1 * w1 - corr1;
        const double adj2 = l2 * w2 - corr2;
        const double adj3 = l3 * w3 - corr3;
        const double nxt0 = sum0 + adj0;
        const double nxt1 = sum1 + adj1;
        const double nxt2 = sum2 + adj2;
        const double nxt3 = sum3 + adj3;
        corr0 = (nxt0 - sum0) - adj0;
        corr1 = (nxt1 - sum1) - adj1;
        corr2 = (nxt2 - sum2) - adj2;
        corr3 = (nxt3 - sum3) - adj3;
        sum0 = nxt0;
        sum1 = nxt1;
        sum2 = nxt2;
        sum3 = nxt3;
      }
      for (; index < count; index += step) {
        const double adj0 = left[index] * work[index] - corr0;
        const double nxt0 = sum0 + adj0;
        corr0 = (nxt0 - sum0) - adj0;
        sum0 = nxt0;
      }
      double sum = (sum0 + sum1) + (sum2 + sum3);
      for (unsigned offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
      if ((threadIdx.x & 31U) == 0U) warp_partial[threadIdx.x >> 5] = sum;
      __syncthreads();
      if (threadIdx.x < 32U) {
        double block_sum = threadIdx.x < warps ? warp_partial[threadIdx.x] : 0.0;
        for (unsigned offset = warps / 2; offset; offset >>= 1)
          block_sum += __shfl_down_sync(0xffffffffU, block_sum, offset);
        if (!threadIdx.x) warp_partial[0] = block_sum;
      }
      __syncthreads();
      const double projection = warp_partial[0];
      if (!isfinite(projection)) {
        if (!threadIdx.x) fail(state, Status::numerical_failure);
        return;
      }
      std::size_t axpy_idx = threadIdx.x;
      for (; axpy_idx + 3 * step < count; axpy_idx += stride4) {
        const std::size_t i1 = axpy_idx + step;
        const std::size_t i2 = axpy_idx + 2 * step;
        const std::size_t i3 = axpy_idx + 3 * step;
        const double v0 = work[axpy_idx] - projection * left[axpy_idx];
        const double v1 = work[i1] - projection * left[i1];
        const double v2 = work[i2] - projection * left[i2];
        const double v3 = work[i3] - projection * left[i3];
        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) {
          fail(state, Status::numerical_failure);
        } else {
          work[axpy_idx] = v0;
          work[i1] = v1;
          work[i2] = v2;
          work[i3] = v3;
        }
      }
      for (; axpy_idx < count; axpy_idx += step) {
        const double value = work[axpy_idx] - projection * left[axpy_idx];
        if (!isfinite(value)) fail(state, Status::numerical_failure);
        else work[axpy_idx] = value;
      }
      if (!threadIdx.x) {
        const double entry = pass ? entries[row] + projection : projection;
        if (!isfinite(entry)) fail(state, Status::numerical_failure);
        else entries[row] = entry;
      }
      __syncthreads();
    }
  }
}

__global__ void normalize(const double* __restrict__ work, double* __restrict__ basis,
                          std::size_t count, State* state) {
  if (status_code(state) || state->breakdown) return;
  auto* __restrict__ output = basis + (state->column + 1) * count;
  const double norm_after = state->norm_after;
  const bool use_reciprocal =
      isfinite(norm_after) && norm_after >= 0x1p-500 && norm_after <= 0x1p+500;
  const double inv_norm_after = use_reciprocal ? (1.0 / norm_after) : 0.0;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x) {
    const double value = use_reciprocal ? (work[index] * inv_norm_after)
                                        : (work[index] / norm_after);
    if (!isfinite(value)) fail(state, Status::numerical_failure);
    else output[index] = value;
  }
}

__global__ void arnoldi(double* hessenberg, std::size_t leading, State* state, double relative) {
  if (state->code) return;
  hessenberg[state->column * leading + state->column + 1] = state->norm_after;
  state->breakdown = state->norm_after <= relative * state->norm_before;
}

__global__ void rotate(double* hessenberg, double* cosine, double* sine, double* target,
                       double* coefficients, std::size_t leading, State* state) {
  if (state->code) return;
  const auto column = state->column;
  double* current = hessenberg + column * leading;
  for (std::size_t row = 0; row < column; ++row) {
    const double upper = cosine[row] * current[row] + sine[row] * current[row + 1];
    current[row + 1] = -sine[row] * current[row] + cosine[row] * current[row + 1];
    current[row] = upper;
  }
  const double radius = hypot(current[column], current[column + 1]);
  if (!isfinite(radius)) { fail(state, Status::numerical_failure); return; }
  if (radius == 0.0) { fail(state, Status::breakdown); return; }
  cosine[column] = current[column] / radius;
  sine[column] = current[column + 1] / radius;
  current[column] = radius;
  current[column + 1] = 0.0;
  target[column + 1] = -sine[column] * target[column];
  target[column] *= cosine[column];
  for (std::size_t reverse = column + 1; reverse; --reverse) {
    const std::size_t row = reverse - 1;
    double value = target[row];
    for (std::size_t index = row + 1; index <= column; ++index)
      value -= hessenberg[index * leading + row] * coefficients[index];
    const double divisor = hessenberg[row * leading + row];
    if (divisor == 0.0) { fail(state, Status::breakdown); return; }
    value /= divisor;
    if (!isfinite(value)) { fail(state, Status::numerical_failure); return; }
    coefficients[row] = value;
  }
}

__global__ void candidate(const double* __restrict__ base,
                          const double* __restrict__ directions,
                          const double* __restrict__ coefficients, double* __restrict__ output,
                          std::size_t count, State* state) {
  if (status_code(state)) return;
  const auto columns = state->column + 1;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x) {
    double value = base[index];
    std::size_t column = 0;
    for (; column + 4 <= columns; column += 4) {
      value += directions[column * count + index] * coefficients[column];
      value += directions[(column + 1) * count + index] * coefficients[column + 1];
      value += directions[(column + 2) * count + index] * coefficients[column + 2];
      value += directions[(column + 3) * count + index] * coefficients[column + 3];
    }
    for (; column < columns; ++column)
      value += directions[column * count + index] * coefficients[column];
    if (!isfinite(value)) fail(state, Status::numerical_failure);
    else output[index] = value;
  }
}

__global__ void residual(const double* rhs, const double* image, double* output,
                         std::size_t count, State* state) {
  if (status_code(state)) return;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x) {
    const double value = rhs[index] - image[index];
    if (!isfinite(value)) fail(state, Status::nonfinite_operator);
    else output[index] = value;
  }
}

__global__ void complete_iteration(State* state, std::size_t restart, std::size_t limit,
                                    cudaGraphConditionalHandle condition) {
  ++state->iterations;
  if (!state->code) {
    if (state->residual_norm <= state->tolerance)
      state->code = static_cast<int>(Status::converged);
    else if (state->breakdown) state->code = static_cast<int>(Status::breakdown);
    else if (state->iterations == limit) state->code = static_cast<int>(Status::iteration_limit);
    else if (++state->column == restart) {
      state->column = 0;
      ++state->restarts;
    }
  }
  cudaGraphSetConditional(condition, state->code == 0);
}

__global__ void start_iteration(State* state, cudaGraphConditionalHandle condition) {
  cudaGraphSetConditional(condition, state->code == 0);
}

__global__ void copy_converged(const double* base, const double* candidate, double* solution,
                               std::size_t count, const State* state) {
  if (state->code != static_cast<int>(Status::converged)) return;
  const auto* accepted = state->iterations ? candidate : base;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += std::size_t(blockDim.x) * gridDim.x)
    solution[index] = accepted[index];
}
}  // namespace generativeqc::response::cuda_gmres_detail
"""
