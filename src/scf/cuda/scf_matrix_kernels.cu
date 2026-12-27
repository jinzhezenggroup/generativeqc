#include <math_constants.h>

#include <cmath>

#include "scf/cuda/matrix_index.cuh"
#include "scf/cuda/scf_incremental_policy.cuh"
#include "scf/cuda/scf_matrix_kernels.hpp"

namespace generativeqc::scf::cuda_execution {

namespace {

constexpr int kMatrixTileDim = 16;
constexpr int kReduceThreads = 256;
constexpr unsigned int kMaxGridBlocks = 65535U;

__device__ __forceinline__ unsigned long long warp_reduce_max_ull(unsigned long long value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other = __shfl_down_sync(0xffffffffU, value, offset);
    if (other > value) value = other;
  }
  return value;
}

__device__ __forceinline__ unsigned long long block_reduce_max_ull(unsigned long long value) {
  __shared__ unsigned long long warp_max[kReduceThreads / 32];
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned int warp = threadIdx.x >> 5;
  value = warp_reduce_max_ull(value);
  if (lane == 0U) warp_max[warp] = value;
  __syncthreads();
  if (warp == 0U) {
    value = (lane < (kReduceThreads / 32)) ? warp_max[lane] : 0ULL;
    value = warp_reduce_max_ull(value);
  }
  return value;
}

/** Block-reduced incremental density difference; preserves exact IEEE-754 bit-order max
 *  (including NaN/+Inf) with 256x fewer global atomics than per-thread atomicMax. */
__global__ void prepare_incremental_density_reduced_kernel(std::size_t elements,
                                                           const double* density,
                                                           const double* anchor_density,
                                                           double* delta_density,
                                                           double* max_abs_delta_density) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  unsigned long long local_bits = 0ULL;
  for (std::size_t element = tid; element < elements; element += stride) {
    const double delta = density[element] - anchor_density[element];
    delta_density[element] = delta;
    const unsigned long long bits =
        static_cast<unsigned long long>(__double_as_longlong(fabs(delta)));
    if (bits > local_bits) local_bits = bits;
  }
  const unsigned long long block_bits = block_reduce_max_ull(local_bits);
  if (threadIdx.x == 0 && block_bits > 0ULL) {
    atomicMax(reinterpret_cast<unsigned long long*>(max_abs_delta_density), block_bits);
  }
}

/** 2D per-system block-reduced incremental direct-JK preparation. Every thread in a block
 *  owns elements of the same `system = blockIdx.y`, allowing uniform active/rebuild checks
 *  and one block-level atomicMax per block instead of one per element. */
__global__ void prepare_incremental_direct_jk_reduced_kernel(
    std::int32_t spin_count, std::int32_t nbf, std::uint32_t rebuild_interval,
    double density_rms_threshold, const double* density_rms, const double* density,
    const double* hcore, const std::uint8_t* active, double* anchor_density, double* anchor_fock,
    double* delta_density, std::uint32_t* delta_updates, std::uint8_t* full_build,
    unsigned long long* full_build_count, unsigned long long* delta_build_count,
    double* max_abs_delta_density) {
  const std::size_t system = static_cast<std::size_t>(blockIdx.y);
  if (active != nullptr && active[system] == 0) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * static_cast<std::size_t>(nbf);
  const std::size_t vector_size = static_cast<std::size_t>(spin_count) * matrix_size;
  const std::size_t system_offset = system * vector_size;

  const std::uint32_t updates = delta_updates[system];
  const bool first_build = updates == kIncrementalDirectJkUnanchored;
  const bool full_energy_refinement = updates == kIncrementalDirectJkFullEnergyRefinement;
  const bool periodic_rebuild = !first_build && !full_energy_refinement && rebuild_interval != 0U &&
                                updates >= rebuild_interval;
  bool density_rebuild = false;
  if (!first_build && density_rms_threshold > 0.0) {
    const double previous_rms = density_rms[system];
    density_rebuild = !isfinite(previous_rms) || previous_rms > density_rms_threshold;
  }
  const bool rebuild = first_build || periodic_rebuild || density_rebuild || full_energy_refinement;

  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  if (tid == 0U) {
    full_build[system] = rebuild ? 1U : 0U;
    if (rebuild)
      full_build_count[system] += 1ULL;
    else
      delta_build_count[system] += 1ULL;
  }

  unsigned long long local_bits = 0ULL;
  for (std::size_t local = tid; local < vector_size; local += stride) {
    const std::size_t element = system_offset + local;
    const std::size_t physical_element = local % matrix_size;
    const double current = density[element];
    const double delta = rebuild ? current : current - anchor_density[element];
    delta_density[element] = delta;
    if (rebuild) {
      anchor_fock[element] = hcore[system * matrix_size + physical_element];
    } else {
      const unsigned long long bits =
          static_cast<unsigned long long>(__double_as_longlong(fabs(delta)));
      if (bits > local_bits) local_bits = bits;
    }
  }

  if (!rebuild) {
    const unsigned long long block_bits = block_reduce_max_ull(local_bits);
    if (threadIdx.x == 0 && block_bits > 0ULL) {
      atomicMax(reinterpret_cast<unsigned long long*>(max_abs_delta_density + system), block_bits);
    }
  }
}

/** Coalesced 16x16 shared-memory tiled symmetric overlap orthogonalizer S^{-1/2} = V * D^{-1/2} *
 * V^T. Precomputes 1/sqrt(eigenvalue) once per k-tile instead of per (row, col, k) element. */
__global__ void build_orthogonalizer_tiled_kernel(std::int32_t nbf, const double* eigenvectors,
                                                  const double* eigenvalues,
                                                  const std::uint8_t* active,
                                                  double* orthogonalizer, std::uint8_t* failed) {
  const std::size_t system = static_cast<std::size_t>(blockIdx.z);
  if (active != nullptr && active[system] == 0) return;

  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const double* vectors = eigenvectors + system * matrix_size;
  const double* values = eigenvalues + system * n;

  const std::size_t row_base = static_cast<std::size_t>(blockIdx.x) * kMatrixTileDim;
  const std::size_t col_base = static_cast<std::size_t>(blockIdx.y) * kMatrixTileDim;
  const std::size_t tx = threadIdx.x;
  const std::size_t ty = threadIdx.y;
  const std::size_t row = row_base + tx;
  const std::size_t col = col_base + ty;

  __shared__ double s_left[kMatrixTileDim][kMatrixTileDim + 1];
  __shared__ double s_right[kMatrixTileDim][kMatrixTileDim + 1];
  __shared__ double s_inv_sqrt[kMatrixTileDim];
  __shared__ int s_failed;

  if (tx == 0 && ty == 0) s_failed = 0;
  __syncthreads();

  double result = 0.0;
  for (std::size_t k0 = 0; k0 < n; k0 += kMatrixTileDim) {
    if (ty == 0) {
      const std::size_t k = k0 + tx;
      if (k < n) {
        const double val = values[k];
        if (!(val > 1.0e-10) || !isfinite(val)) {
          s_failed = 1;
          failed[system] = 1;
          s_inv_sqrt[tx] = 0.0;
        } else {
          s_inv_sqrt[tx] = 1.0 / sqrt(val);
        }
      } else {
        s_inv_sqrt[tx] = 0.0;
      }
    }
    __syncthreads();
    if (s_failed != 0) return;

    const std::size_t k_load = k0 + ty;
    s_left[ty][tx] = (row < n && k_load < n) ? vectors[matrix_index(row, k_load, n)] : 0.0;
    const std::size_t col_load = col_base + tx;
    s_right[ty][tx] = (col_load < n && k_load < n)
                          ? vectors[matrix_index(col_load, k_load, n)] * s_inv_sqrt[ty]
                          : 0.0;
    __syncthreads();

#pragma unroll
    for (int tk = 0; tk < kMatrixTileDim; ++tk) {
      result += s_left[tk][tx] * s_right[tk][ty];
    }
    __syncthreads();
  }

  if (row < n && col < n) {
    orthogonalizer[system * matrix_size + matrix_index(row, col, n)] = result;
  }
}

/** Coalesced 16x16 shared-memory tiled column-major batched matrix product supporting all
 *  transpose modes, partial reduction ranks, scaling, and optional per-spin broadcasting. */
__global__ void matrix_product_tiled_kernel(std::int32_t spin_count, std::int32_t nbf,
                                            const double* left, bool left_is_spin,
                                            bool transpose_left, const double* right,
                                            bool right_is_spin, bool transpose_right,
                                            const std::uint8_t* active, double* output,
                                            double scale, std::int32_t reduction_rank) {
  const std::size_t state = static_cast<std::size_t>(blockIdx.z);
  const std::size_t system = state / static_cast<std::size_t>(spin_count);
  if (active != nullptr && active[system] == 0) return;

  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t rank = reduction_rank < 0 ? n : static_cast<std::size_t>(reduction_rank);
  const double* a = left + (left_is_spin ? state : system) * matrix_size;
  const double* b = right + (right_is_spin ? state : system) * matrix_size;

  const std::size_t row_base = static_cast<std::size_t>(blockIdx.x) * kMatrixTileDim;
  const std::size_t col_base = static_cast<std::size_t>(blockIdx.y) * kMatrixTileDim;
  const std::size_t tx = threadIdx.x;
  const std::size_t ty = threadIdx.y;

  __shared__ double s_left[kMatrixTileDim][kMatrixTileDim + 1];
  __shared__ double s_right[kMatrixTileDim][kMatrixTileDim + 1];

  double value = 0.0;
  for (std::size_t k0 = 0; k0 < rank; k0 += kMatrixTileDim) {
    if (!transpose_left) {
      const std::size_t r = row_base + tx;
      const std::size_t k = k0 + ty;
      s_left[ty][tx] = (r < n && k < rank) ? a[matrix_index(r, k, n)] : 0.0;
    } else {
      const std::size_t k = k0 + tx;
      const std::size_t r = row_base + ty;
      s_left[tx][ty] = (r < n && k < rank) ? a[matrix_index(k, r, n)] : 0.0;
    }
    if (!transpose_right) {
      const std::size_t k = k0 + tx;
      const std::size_t c = col_base + ty;
      s_right[tx][ty] = (c < n && k < rank) ? b[matrix_index(k, c, n)] : 0.0;
    } else {
      const std::size_t c = col_base + tx;
      const std::size_t k = k0 + ty;
      s_right[ty][tx] = (c < n && k < rank) ? b[matrix_index(c, k, n)] : 0.0;
    }
    __syncthreads();

#pragma unroll
    for (int tk = 0; tk < kMatrixTileDim; ++tk) {
      value += s_left[tk][tx] * s_right[tk][ty];
    }
    __syncthreads();
  }

  const std::size_t row = row_base + tx;
  const std::size_t col = col_base + ty;
  if (row < n && col < n) {
    output[state * matrix_size + matrix_index(row, col, n)] = scale * value;
  }
}

}  // namespace

__global__ void copy_matrix_kernel(std::size_t elements, const double* source,
                                   double* destination) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element < elements) destination[element] = source[element];
}

__global__ void add_matrix_kernel(std::size_t elements, const double* addend, double* destination) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element < elements) destination[element] += addend[element];
}

__global__ void prepare_incremental_density_kernel(std::size_t elements, const double* density,
                                                   const double* anchor_density,
                                                   double* delta_density,
                                                   double* max_abs_delta_density) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= elements) return;
  const double delta = density[element] - anchor_density[element];
  delta_density[element] = delta;
  const double magnitude = fabs(delta);
  atomicMax(reinterpret_cast<unsigned long long*>(max_abs_delta_density),
            static_cast<unsigned long long>(__double_as_longlong(magnitude)));
}

/** Copy complete per-system matrices selected by a device-resident mask. */
__global__ void copy_selected_matrices_kernel(std::int32_t batch_size,
                                              std::int32_t matrices_per_system, std::int32_t nbf,
                                              const std::uint8_t* selected, const double* source,
                                              double* destination) {
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t matrix_count = static_cast<std::size_t>(batch_size) * matrices_per_system;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= matrix_count * matrix_size) return;
  const std::size_t state = element / matrix_size;
  const std::size_t system = state / static_cast<std::size_t>(matrices_per_system);
  if (selected[system] != 0) destination[element] = source[element];
}

__global__ void extract_matrix_diagonals_kernel(std::int32_t batch_size,
                                                std::int32_t matrices_per_system, std::int32_t nbf,
                                                const std::uint8_t* selected,
                                                const double* matrices, double* diagonals) {
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_count = static_cast<std::size_t>(batch_size) * matrices_per_system;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= matrix_count * n) return;
  const std::size_t state = element / n;
  const std::size_t system = state / static_cast<std::size_t>(matrices_per_system);
  if (selected[system] == 0) return;
  const std::size_t column = element % n;
  const std::size_t matrix_offset = state * n * n;
  diagonals[element] = matrices[matrix_offset + matrix_index(column, column, n)];
}

__global__ void build_orthogonalizer_kernel(std::int32_t batch_size, std::int32_t nbf,
                                            const double* eigenvectors, const double* eigenvalues,
                                            const std::uint8_t* active, double* orthogonalizer,
                                            std::uint8_t* failed) {
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= static_cast<std::size_t>(batch_size) * matrix_size) return;
  const std::int32_t system = static_cast<std::int32_t>(element / matrix_size);
  if (active != nullptr && active[system] == 0) return;
  const std::size_t local = element % matrix_size;
  const std::size_t row = local % n;
  const std::size_t column = local / n;
  const double* vectors = eigenvectors + static_cast<std::size_t>(system) * matrix_size;
  const double* values = eigenvalues + static_cast<std::size_t>(system) * n;
  double result = 0.0;
  for (std::size_t orbital = 0; orbital < n; ++orbital) {
    if (!(values[orbital] > 1.0e-10) || !isfinite(values[orbital])) {
      failed[system] = 1;
      return;
    }
    result += vectors[matrix_index(row, orbital, n)] * vectors[matrix_index(column, orbital, n)] /
              sqrt(values[orbital]);
  }
  orthogonalizer[element] = result;
}

__global__ void matrix_product_kernel(std::int32_t batch_size, std::int32_t nbf, const double* left,
                                      bool transpose_left, const double* right,
                                      const std::uint8_t* active, double* output, double scale,
                                      bool transpose_right, std::int32_t reduction_rank) {
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= static_cast<std::size_t>(batch_size) * matrix_size) return;
  const std::int32_t system = static_cast<std::int32_t>(element / matrix_size);
  if (active != nullptr && active[system] == 0) return;
  const std::size_t local = element % matrix_size;
  const std::size_t row = local % n;
  const std::size_t column = local / n;
  const std::size_t offset = static_cast<std::size_t>(system) * matrix_size;
  double value = 0.0;
  const auto rank = reduction_rank < 0 ? n : static_cast<std::size_t>(reduction_rank);
  for (std::size_t k = 0; k < rank; ++k) {
    const std::size_t left_index =
        transpose_left ? matrix_index(k, row, n) : matrix_index(row, k, n);
    const auto right_index =
        transpose_right ? matrix_index(column, k, n) : matrix_index(k, column, n);
    value += left[offset + left_index] * right[offset + right_index];
  }
  output[element] = scale * value;
}

__global__ void broadcast_spin_matrix_kernel(std::int32_t batch_size, std::int32_t spin_count,
                                             std::int32_t nbf, const double* physical_matrices,
                                             const std::uint8_t* active, double* spin_matrices) {
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t spin_elements = static_cast<std::size_t>(batch_size) * spin_count * matrix_size;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= spin_elements) return;
  const std::size_t state = element / matrix_size;
  const std::size_t system = state / static_cast<std::size_t>(spin_count);
  if (active != nullptr && active[system] == 0) return;
  spin_matrices[element] = physical_matrices[system * matrix_size + element % matrix_size];
}

__global__ void spin_matrix_product_kernel(std::int32_t batch_size, std::int32_t spin_count,
                                           std::int32_t nbf, const double* left, bool left_is_spin,
                                           bool transpose_left, const double* right,
                                           bool right_is_spin, const std::uint8_t* active,
                                           double* output) {
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t state_count = static_cast<std::size_t>(batch_size) * spin_count;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= state_count * matrix_size) return;
  const std::size_t state = element / matrix_size;
  const std::size_t system = state / static_cast<std::size_t>(spin_count);
  if (active != nullptr && active[system] == 0) return;
  const std::size_t local = element % matrix_size;
  const std::size_t row = local % n;
  const std::size_t column = local / n;
  const std::size_t left_offset = (left_is_spin ? state : system) * matrix_size;
  const std::size_t right_offset = (right_is_spin ? state : system) * matrix_size;
  double value = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t left_index =
        transpose_left ? matrix_index(k, row, n) : matrix_index(row, k, n);
    value += left[left_offset + left_index] * right[right_offset + matrix_index(k, column, n)];
  }
  output[element] = value;
}

__global__ void clear_active_matrices_kernel(std::int32_t batch_size,
                                             std::int32_t matrices_per_system, std::int32_t nbf,
                                             const std::uint8_t* active, double* matrices) {
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t matrix_count = static_cast<std::size_t>(batch_size) * matrices_per_system;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= matrix_count * matrix_size) return;
  const std::size_t state = element / matrix_size;
  const std::size_t system = state / static_cast<std::size_t>(matrices_per_system);
  if (active[system] != 0) matrices[element] = 0.0;
}

/** Subtract the second GEMM product from the first in a batched matrix set. */
__global__ void subtract_matrix_batches_kernel(std::int32_t batch_size,
                                               std::int32_t matrices_per_system, std::int32_t nbf,
                                               const double* subtract, const std::uint8_t* active,
                                               double* minuend) {
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(batch_size) *
                            static_cast<std::size_t>(matrices_per_system) * matrix_size;
  if (element >= total) return;
  const std::size_t state = element / matrix_size;
  const std::size_t system = state / static_cast<std::size_t>(matrices_per_system);
  if (active != nullptr && active[system] == 0) return;
  minuend[element] -= subtract[element];
}

/**
 * Build ΔD against the retained provider anchor. A 0xffffffff update
 * count denotes the first build. Later full rebuilds happen after the configured
 * number of delta applications or while the previous accepted density RMS is
 * still above the late-SCF gate. A stationary screened HF item can instead
 * latch full-only energy refinement for the rest of this solve through the
 * convergence controller, which also discards the cross-operator energy baseline.
 * Resetting the Fock anchor to hcore
 * makes the downstream builder usable for both cases: it always computes hcore + G(input).
 */
__global__ void prepare_incremental_direct_jk_kernel(
    std::int32_t batch_size, std::int32_t spin_count, std::int32_t nbf,
    std::uint32_t rebuild_interval, double density_rms_threshold, const double* density_rms,
    const double* density, const double* hcore, const std::uint8_t* active, double* anchor_density,
    double* anchor_fock, double* delta_density, std::uint32_t* delta_updates,
    std::uint8_t* full_build, unsigned long long* full_build_count,
    unsigned long long* delta_build_count, double* max_abs_delta_density) {
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t vector_size = static_cast<std::size_t>(spin_count) * matrix_size;
  const std::size_t total = static_cast<std::size_t>(batch_size) * vector_size;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= total) return;
  const std::size_t system = element / vector_size;
  if (active != nullptr && active[system] == 0) return;
  const std::size_t local = element % vector_size;
  const std::size_t physical_element = element % matrix_size;
  const std::uint32_t updates = delta_updates[system];
  const bool first_build = updates == kIncrementalDirectJkUnanchored;
  const bool full_energy_refinement = updates == kIncrementalDirectJkFullEnergyRefinement;
  const bool periodic_rebuild = !first_build && !full_energy_refinement && rebuild_interval != 0U &&
                                updates >= rebuild_interval;
  bool density_rebuild = false;
  if (!first_build && density_rms_threshold > 0.0) {
    const double previous_rms = density_rms[system];
    density_rebuild = !isfinite(previous_rms) || previous_rms > density_rms_threshold;
  }
  const bool rebuild = first_build || periodic_rebuild || density_rebuild || full_energy_refinement;
  if (local == 0U) {
    full_build[system] = rebuild ? 1U : 0U;
    if (rebuild)
      full_build_count[system] += 1ULL;
    else
      delta_build_count[system] += 1ULL;
  }

  const double current = density[element];
  const double delta = rebuild ? current : current - anchor_density[element];
  delta_density[element] = delta;
  if (rebuild) {
    anchor_fock[element] = hcore[system * matrix_size + physical_element];
  }

  if (!rebuild) {
    const double magnitude = fabs(delta);
    atomicMax(reinterpret_cast<unsigned long long*>(max_abs_delta_density + system),
              static_cast<unsigned long long>(__double_as_longlong(magnitude)));
  }
}

/** Only full builds replace a screened anchor; unscreened anchors may roll forward. */
__global__ void finalize_incremental_direct_jk_kernel(
    std::int32_t batch_size, std::int32_t spin_count, std::int32_t nbf,
    bool fixed_full_density_anchor, const double* density, const double* hcore,
    const std::uint8_t* active, double* anchor_density, double* anchor_fock, double* fock,
    std::uint32_t* delta_updates, const std::uint8_t* full_build) {
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t vector_size = static_cast<std::size_t>(spin_count) * matrix_size;
  const std::size_t total = static_cast<std::size_t>(batch_size) * vector_size;
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= total) return;
  const std::size_t system = element / vector_size;
  if (active != nullptr && active[system] == 0) return;
  const std::size_t local = element % vector_size;
  const std::size_t physical_element = element % matrix_size;
  // A full provider result is already F[D]. Preserve it bitwise rather than
  // adding and subtracting hcore, which can reintroduce energy-tail noise.
  const double combined =
      full_build[system] != 0U
          ? fock[element]
          : fock[element] + anchor_fock[element] - hcore[system * matrix_size + physical_element];
  fock[element] = combined;
  if (!fixed_full_density_anchor || full_build[system] != 0U) {
    anchor_density[element] = density[element];
    anchor_fock[element] = combined;
  }
  if (local == 0U && delta_updates[system] != kIncrementalDirectJkFullEnergyRefinement) {
    delta_updates[system] = full_build[system] != 0U ? 0U : delta_updates[system] + 1U;
  }
}

void launch_copy_matrix_kernel(dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
                               std::size_t elements, const double* source, double* destination) {
  copy_matrix_kernel<<<grid, block, shared_bytes, stream>>>(elements, source, destination);
}

void launch_add_matrix_kernel(dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream,
                              std::size_t elements, const double* addend, double* destination) {
  add_matrix_kernel<<<grid, block, shared_bytes, stream>>>(elements, addend, destination);
}

void launch_prepare_incremental_density_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                               cudaStream_t stream, std::size_t elements,
                                               const double* density, const double* anchor_density,
                                               double* delta_density,
                                               double* max_abs_delta_density) {
  (void)grid;
  (void)block;
  (void)shared_bytes;
  if (elements == 0) return;
  const std::size_t blocks_64 = (elements + kReduceThreads - 1) / kReduceThreads;
  const unsigned int launch_blocks =
      blocks_64 > kMaxGridBlocks ? kMaxGridBlocks : static_cast<unsigned int>(blocks_64);
  prepare_incremental_density_reduced_kernel<<<launch_blocks, kReduceThreads, 0, stream>>>(
      elements, density, anchor_density, delta_density, max_abs_delta_density);
}

void launch_copy_selected_matrices_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                          cudaStream_t stream, std::int32_t batch_size,
                                          std::int32_t matrices_per_system, std::int32_t nbf,
                                          const std::uint8_t* selected, const double* source,
                                          double* destination) {
  copy_selected_matrices_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, matrices_per_system, nbf, selected, source, destination);
}

void launch_extract_matrix_diagonals_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                            cudaStream_t stream, std::int32_t batch_size,
                                            std::int32_t matrices_per_system, std::int32_t nbf,
                                            const std::uint8_t* selected, const double* matrices,
                                            double* diagonals) {
  extract_matrix_diagonals_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, matrices_per_system, nbf, selected, matrices, diagonals);
}

void launch_build_orthogonalizer_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                        cudaStream_t stream, std::int32_t batch_size,
                                        std::int32_t nbf, const double* eigenvectors,
                                        const double* eigenvalues, const std::uint8_t* active,
                                        double* orthogonalizer, std::uint8_t* failed) {
  if (batch_size > 0 && static_cast<unsigned int>(batch_size) <= kMaxGridBlocks && nbf > 0) {
    const unsigned int tiles = static_cast<unsigned int>(
        (static_cast<std::size_t>(nbf) + kMatrixTileDim - 1) / kMatrixTileDim);
    build_orthogonalizer_tiled_kernel<<<dim3(tiles, tiles, static_cast<unsigned int>(batch_size)),
                                        dim3(kMatrixTileDim, kMatrixTileDim), 0, stream>>>(
        nbf, eigenvectors, eigenvalues, active, orthogonalizer, failed);
    return;
  }
  build_orthogonalizer_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, nbf, eigenvectors, eigenvalues, active, orthogonalizer, failed);
}

void launch_matrix_product_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                  cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf,
                                  const double* left, bool transpose_left, const double* right,
                                  const std::uint8_t* active, double* output, double scale,
                                  bool transpose_right, std::int32_t reduction_rank) {
  if (transpose_left && batch_size > 0 && static_cast<unsigned int>(batch_size) <= kMaxGridBlocks &&
      nbf > 0) {
    const unsigned int tiles = static_cast<unsigned int>(
        (static_cast<std::size_t>(nbf) + kMatrixTileDim - 1) / kMatrixTileDim);
    matrix_product_tiled_kernel<<<dim3(tiles, tiles, static_cast<unsigned int>(batch_size)),
                                  dim3(kMatrixTileDim, kMatrixTileDim), 0, stream>>>(
        1, nbf, left, true, transpose_left, right, true, transpose_right, active, output, scale,
        reduction_rank);
    return;
  }
  matrix_product_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, nbf, left, transpose_left, right, active, output, scale, transpose_right,
      reduction_rank);
}

void launch_broadcast_spin_matrix_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                         cudaStream_t stream, std::int32_t batch_size,
                                         std::int32_t spin_count, std::int32_t nbf,
                                         const double* physical_matrices,
                                         const std::uint8_t* active, double* spin_matrices) {
  broadcast_spin_matrix_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, spin_count, nbf, physical_matrices, active, spin_matrices);
}

void launch_spin_matrix_product_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                       cudaStream_t stream, std::int32_t batch_size,
                                       std::int32_t spin_count, std::int32_t nbf,
                                       const double* left, bool left_is_spin, bool transpose_left,
                                       const double* right, bool right_is_spin,
                                       const std::uint8_t* active, double* output) {
  const std::size_t states =
      (batch_size > 0 && spin_count > 0)
          ? static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(spin_count)
          : 0U;
  if (transpose_left && states > 0 && states <= kMaxGridBlocks && nbf > 0) {
    const unsigned int tiles = static_cast<unsigned int>(
        (static_cast<std::size_t>(nbf) + kMatrixTileDim - 1) / kMatrixTileDim);
    matrix_product_tiled_kernel<<<dim3(tiles, tiles, static_cast<unsigned int>(states)),
                                  dim3(kMatrixTileDim, kMatrixTileDim), 0, stream>>>(
        spin_count, nbf, left, left_is_spin, transpose_left, right, right_is_spin, false, active,
        output, 1.0, -1);
    return;
  }
  spin_matrix_product_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, spin_count, nbf, left, left_is_spin, transpose_left, right, right_is_spin, active,
      output);
}

void launch_clear_active_matrices_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                         cudaStream_t stream, std::int32_t batch_size,
                                         std::int32_t matrices_per_system, std::int32_t nbf,
                                         const std::uint8_t* active, double* matrices) {
  clear_active_matrices_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, matrices_per_system, nbf, active, matrices);
}

void launch_subtract_matrix_batches_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                           cudaStream_t stream, std::int32_t batch_size,
                                           std::int32_t matrices_per_system, std::int32_t nbf,
                                           const double* subtract, const std::uint8_t* active,
                                           double* minuend) {
  subtract_matrix_batches_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, matrices_per_system, nbf, subtract, active, minuend);
}

void launch_prepare_incremental_direct_jk_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::int32_t batch_size,
    std::int32_t spin_count, std::int32_t nbf, std::uint32_t rebuild_interval,
    double density_rms_threshold, const double* density_rms, const double* density,
    const double* hcore, const std::uint8_t* active, double* anchor_density, double* anchor_fock,
    double* delta_density, std::uint32_t* delta_updates, std::uint8_t* full_build,
    unsigned long long* full_build_count, unsigned long long* delta_build_count,
    double* max_abs_delta_density) {
  if (batch_size > 0 && static_cast<unsigned int>(batch_size) <= kMaxGridBlocks && spin_count > 0 &&
      nbf > 0) {
    const std::size_t vector_size = static_cast<std::size_t>(spin_count) *
                                    static_cast<std::size_t>(nbf) * static_cast<std::size_t>(nbf);
    const std::size_t blocks_64 = (vector_size + kReduceThreads - 1) / kReduceThreads;
    const unsigned int x_blocks =
        blocks_64 > kMaxGridBlocks ? kMaxGridBlocks : static_cast<unsigned int>(blocks_64);
    prepare_incremental_direct_jk_reduced_kernel<<<
        dim3(x_blocks, static_cast<unsigned int>(batch_size)), kReduceThreads, 0, stream>>>(
        spin_count, nbf, rebuild_interval, density_rms_threshold, density_rms, density, hcore,
        active, anchor_density, anchor_fock, delta_density, delta_updates, full_build,
        full_build_count, delta_build_count, max_abs_delta_density);
    return;
  }
  prepare_incremental_direct_jk_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, spin_count, nbf, rebuild_interval, density_rms_threshold, density_rms, density,
      hcore, active, anchor_density, anchor_fock, delta_density, delta_updates, full_build,
      full_build_count, delta_build_count, max_abs_delta_density);
}

void launch_finalize_incremental_direct_jk_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::int32_t batch_size,
    std::int32_t spin_count, std::int32_t nbf, bool fixed_full_density_anchor,
    const double* density, const double* hcore, const std::uint8_t* active, double* anchor_density,
    double* anchor_fock, double* fock, std::uint32_t* delta_updates,
    const std::uint8_t* full_build) {
  finalize_incremental_direct_jk_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, spin_count, nbf, fixed_full_density_anchor, density, hcore, active,
      anchor_density, anchor_fock, fock, delta_updates, full_build);
}

}  // namespace generativeqc::scf::cuda_execution
