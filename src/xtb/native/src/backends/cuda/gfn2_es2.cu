#include <cmath>
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <cstddef>
#include <cstdint>
#include <limits>

#include "backends/cuda/gfn2_es2.cuh"
#include "generated_gfn2_es2_native.hpp"

namespace generativeqc::xtb::detail::cuda {

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kEnergyThreadsPerBlock = 1024;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
constexpr int kEnergyWarpsPerBlock = kEnergyThreadsPerBlock / kWarpSize;
constexpr std::int64_t kInt64Maximum = 9223372036854775807LL;

__device__ bool warp_reduce_checked_sum(double lane_value, bool lane_ok, double* out_sum) {
  bool ok = __all_sync(0xffffffffu, lane_ok);
  double val = lane_ok ? lane_value : 0.0;
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const double other = __shfl_down_sync(0xffffffffu, val, offset);
    if (ok) {
      const double updated = val + other;
      if (!isfinite(updated)) {
        ok = false;
      } else {
        val = updated;
      }
    }
  }
  ok = __shfl_sync(0xffffffffu, ok ? 1 : 0, 0) != 0;
  *out_sum = val;
  return ok;
}

unsigned int multi_block_factor(std::int64_t total_work, std::int64_t batch_size,
                                std::int64_t work_per_block) noexcept {
  if (total_work <= 0 || batch_size <= 0 || work_per_block <= 0) {
    return 1u;
  }
  const std::int64_t avg_work = (total_work + batch_size - 1) / batch_size;
  const std::int64_t needed = (avg_work + work_per_block - 1) / work_per_block;
  const std::int64_t clamped_batch = batch_size < 256 ? batch_size : 256;
  const std::int64_t target_per_sys = 256 / clamped_batch;
  const std::int64_t cap = target_per_sys < 32 ? target_per_sys : 32;
  const std::int64_t blocks = needed < cap ? needed : cap;
  return blocks > 1 ? static_cast<unsigned int>(blocks) : 1u;
}

__device__ void record_error(std::uint32_t* device_error, Gfn2ES2DeviceError error) {
  atomicCAS(device_error, static_cast<std::uint32_t>(Gfn2ES2DeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ bool sequence_is_valid(const std::uint32_t* device_error) {
  return atomicAdd(const_cast<std::uint32_t*>(device_error), 0u) ==
         static_cast<std::uint32_t>(Gfn2ES2DeviceError::kSuccess);
}

struct SystemRanges {
  std::int64_t atom_begin;
  std::int64_t atom_end;
  std::int64_t shell_begin;
  std::int64_t shell_end;
  std::int64_t matrix_begin;
  std::int64_t matrix_end;
};

/* Validate every offset before it can participate in later pointer indexing. */
__device__ void load_and_validate_system(const Gfn2ES2DeviceBatch& batch, std::int64_t system,
                                         SystemRanges* ranges, int* valid,
                                         std::uint32_t* device_error) {
  if (threadIdx.x == 0) {
    if (!sequence_is_valid(device_error)) {
      *valid = 0;
    } else {
      ranges->atom_begin = batch.atom_offsets[system];
      ranges->atom_end = batch.atom_offsets[system + 1];
      ranges->shell_begin = batch.batch_shell_offsets[system];
      ranges->shell_end = batch.batch_shell_offsets[system + 1];
      ranges->matrix_begin = batch.matrix_offsets[system];
      ranges->matrix_end = batch.matrix_offsets[system + 1];
      const std::int64_t shells = ranges->shell_end - ranges->shell_begin;
      const bool square_representable =
          shells >= 0 && (shells == 0 || shells <= kInt64Maximum / shells);
      *valid =
          ranges->atom_begin >= 0 && ranges->atom_begin <= ranges->atom_end &&
          ranges->atom_end <= batch.total_atoms && ranges->shell_begin >= 0 &&
          ranges->shell_begin <= ranges->shell_end && ranges->shell_end <= batch.total_shells &&
          ranges->matrix_begin >= 0 && ranges->matrix_begin <= ranges->matrix_end &&
          ranges->matrix_end <= batch.total_matrix_elements && square_representable &&
          ranges->matrix_end - ranges->matrix_begin == shells * shells &&
          (system != 0 ||
           (ranges->atom_begin == 0 && ranges->shell_begin == 0 && ranges->matrix_begin == 0)) &&
          (system + 1 != batch.batch_size ||
           (ranges->atom_end == batch.total_atoms && ranges->shell_end == batch.total_shells &&
            ranges->matrix_end == batch.total_matrix_elements));
      if (*valid != 0) {
        *valid = batch.atom_shell_offsets[ranges->atom_begin] == ranges->shell_begin &&
                 batch.atom_shell_offsets[ranges->atom_end] == ranges->shell_end;
      }
      if (*valid == 0) {
        record_error(device_error, Gfn2ES2DeviceError::kInvalidOffsets);
      }
    }
  }
  __syncthreads();
  if (*valid == 0) {
    return;
  }

  for (std::int64_t atom = ranges->atom_begin + threadIdx.x; atom < ranges->atom_end;
       atom += blockDim.x) {
    const std::int64_t shell_begin = batch.atom_shell_offsets[atom];
    const std::int64_t shell_end = batch.atom_shell_offsets[atom + 1];
    if (shell_begin < ranges->shell_begin || shell_begin >= shell_end ||
        shell_end > ranges->shell_end) {
      record_error(device_error, Gfn2ES2DeviceError::kInvalidOffsets);
      atomicExch(valid, 0);
    }
  }
  for (std::int64_t shell = ranges->shell_begin + threadIdx.x; shell < ranges->shell_end;
       shell += blockDim.x) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const double hardness = batch.shell_hardness[shell];
    if (atom < ranges->atom_begin || atom >= ranges->atom_end ||
        shell < batch.atom_shell_offsets[atom] || shell >= batch.atom_shell_offsets[atom + 1] ||
        !(hardness > 0.0) || !isfinite(hardness)) {
      record_error(device_error, Gfn2ES2DeviceError::kInvalidShellMetadata);
      atomicExch(valid, 0);
    }
  }
  __syncthreads();
}

__device__ void validate_positions(const Gfn2ES2DeviceBatch& batch, const SystemRanges& ranges,
                                   const double* positions, int* valid,
                                   std::uint32_t* device_error) {
  for (std::int64_t atom = ranges.atom_begin + threadIdx.x; atom < ranges.atom_end;
       atom += blockDim.x) {
    const std::int64_t coordinate = atom * 3;
    if (!isfinite(positions[coordinate]) || !isfinite(positions[coordinate + 1]) ||
        !isfinite(positions[coordinate + 2])) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfinitePosition);
      atomicExch(valid, 0);
    }
  }
  __syncthreads();
}

__device__ void validate_shell_charges(const SystemRanges& ranges, const double* shell_charges,
                                       int* valid, std::uint32_t* device_error) {
  for (std::int64_t shell = ranges.shell_begin + threadIdx.x; shell < ranges.shell_end;
       shell += blockDim.x) {
    if (!isfinite(shell_charges[shell])) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteShellCharge);
      atomicExch(valid, 0);
    }
  }
  __syncthreads();
}

__device__ bool arithmetic_hardness(double first, double second, double* average) {
  return generativeqc::xtb::generated::evaluate_gfn2_es2_arithmetic_hardness(first, second,
                                                                             *average);
}

__device__ bool softened_kernel(double dx, double dy, double dz, double first_hardness,
                                double second_hardness, double* kernel) {
  double average = 0.0;
  if (!arithmetic_hardness(first_hardness, second_hardness, &average)) {
    return false;
  }
  return generativeqc::xtb::generated::evaluate_gfn2_es2_kernel_from_hardness(dx, dy, dz, average,
                                                                              *kernel);
}

__global__ void geometry_preflight_kernel(Gfn2ES2DeviceBatch batch, const double* positions,
                                          double* matrix_scratch, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  load_and_validate_system(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }
  validate_positions(batch, ranges, positions, &valid, device_error);
  if (valid == 0) {
    return;
  }

  // Warp-per-row traversal eliminates 64-bit div/mod, hoists row metadata once
  // per row, coalesces writes across column_shell, and scales across gridDim.y.
  const std::int64_t shells = ranges.shell_end - ranges.shell_begin;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t local_row = warp_id; local_row < shells; local_row += warp_stride) {
    const std::int64_t row_shell = ranges.shell_begin + local_row;
    const std::int64_t row_atom = batch.shell_to_atom[row_shell];
    const double row_hardness = batch.shell_hardness[row_shell];
    const std::int64_t row_coord = row_atom * 3;
    const double rx = positions[row_coord];
    const double ry = positions[row_coord + 1];
    const double rz = positions[row_coord + 2];
    const std::int64_t row_offset = ranges.matrix_begin + local_row * shells;

    for (std::int64_t local_col = lane; local_col < shells; local_col += kWarpSize) {
      const std::int64_t column_shell = ranges.shell_begin + local_col;
      const std::int64_t column_atom = batch.shell_to_atom[column_shell];
      const double column_hardness = batch.shell_hardness[column_shell];
      double kernel = 0.0;
      bool finite_result = true;
      if (row_atom == column_atom) {
        finite_result = arithmetic_hardness(row_hardness, column_hardness, &kernel);
        if (!finite_result) {
          record_error(device_error, Gfn2ES2DeviceError::kNonfiniteHardnessArithmetic);
        }
      } else {
        const std::int64_t column_coord = column_atom * 3;
        const double dx = rx - positions[column_coord];
        const double dy = ry - positions[column_coord + 1];
        const double dz = rz - positions[column_coord + 2];
        if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) {
          record_error(device_error, Gfn2ES2DeviceError::kCoordinateDifferenceOverflow);
          finite_result = false;
        } else if (!softened_kernel(dx, dy, dz, row_hardness, column_hardness, &kernel)) {
          record_error(device_error, Gfn2ES2DeviceError::kNonfiniteKernelArithmetic);
          finite_result = false;
        }
      }
      if (finite_result) {
        matrix_scratch[row_offset + local_col] = kernel;
      }
    }
  }
}

__global__ void potential_preflight_kernel(Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache,
                                           const double* shell_charges, double* shell_scratch,
                                           std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  load_and_validate_system(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }

  // Warp-per-row dot product coalesces coulomb_matrix and shell_charges reads
  // across the 32 lanes and scales across gridDim.y for large systems.
  const std::int64_t shells = ranges.shell_end - ranges.shell_begin;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t local_row = warp_id; local_row < shells; local_row += warp_stride) {
    const std::int64_t row_offset = ranges.matrix_begin + local_row * shells;
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t local_col = lane; local_col < shells; local_col += kWarpSize) {
      const double kernel = cache.coulomb_matrix[row_offset + local_col];
      const double charge = shell_charges[ranges.shell_begin + local_col];
      if (!(kernel > 0.0) || !isfinite(kernel)) {
        record_error(device_error, Gfn2ES2DeviceError::kInvalidCacheMatrix);
        lane_ok = false;
        break;
      }
      if (!isfinite(charge)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteShellCharge);
        lane_ok = false;
        break;
      }
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_potential(kernel, charge,
                                                                       lane_potential)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfinitePotentialArithmetic);
        lane_ok = false;
        break;
      }
    }
    const bool all_lanes_ok = __all_sync(0xffffffffu, lane_ok);
    double row_potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &row_potential);
    if (all_lanes_ok && !sum_ok && lane == 0) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfinitePotentialArithmetic);
    }
    if (lane == 0 && sum_ok) {
      shell_scratch[ranges.shell_begin + local_row] = row_potential;
    }
  }
}

__global__ void energy_preflight_kernel(Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache,
                                        const double* shell_charges, const double* energies,
                                        double* batch_scratch, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  __shared__ double partial_energy[kEnergyWarpsPerBlock];
  load_and_validate_system(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }

  // Warp-per-row coalesced matvec with 32 warps per block (1024 threads) to
  // maximize memory-level parallelism on single-block per-system reductions.
  const std::int64_t shells = ranges.shell_end - ranges.shell_begin;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  double warp_energy = 0.0;
  bool warp_ok = true;

  for (std::int64_t local_row = warp_id; local_row < shells; local_row += kEnergyWarpsPerBlock) {
    const double row_charge = shell_charges[ranges.shell_begin + local_row];
    if (!isfinite(row_charge)) {
      if (lane == 0) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteShellCharge);
      }
      warp_ok = false;
      break;
    }
    const std::int64_t row_offset = ranges.matrix_begin + local_row * shells;
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t local_col = lane; local_col < shells; local_col += kWarpSize) {
      const double kernel = cache.coulomb_matrix[row_offset + local_col];
      const double column_charge = shell_charges[ranges.shell_begin + local_col];
      if (!(kernel > 0.0) || !isfinite(kernel)) {
        record_error(device_error, Gfn2ES2DeviceError::kInvalidCacheMatrix);
        lane_ok = false;
        break;
      }
      if (!isfinite(column_charge)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteShellCharge);
        lane_ok = false;
        break;
      }
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_potential(kernel, column_charge,
                                                                       lane_potential)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic);
        lane_ok = false;
        break;
      }
    }
    const bool all_lanes_ok = __all_sync(0xffffffffu, lane_ok);
    double row_potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &row_potential);
    if (!sum_ok) {
      if (all_lanes_ok && lane == 0) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic);
      }
      warp_ok = false;
      break;
    }
    if (lane == 0 && warp_ok) {
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_energy(row_charge, row_potential,
                                                                    warp_energy)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic);
        warp_ok = false;
      }
    }
  }

  if (lane == 0) {
    partial_energy[warp_id] = warp_ok ? warp_energy : 0.0;
  }
  __syncthreads();

  if (threadIdx.x == 0 && sequence_is_valid(device_error)) {
    double total = 0.0;
    for (int w = 0; w < kEnergyWarpsPerBlock; ++w) {
      const double updated = total + partial_energy[w];
      if (!isfinite(updated)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic);
        return;
      }
      total = updated;
    }
    const double seed = energies[system];
    if (!isfinite(seed)) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergySeed);
      return;
    }
    const double updated = seed + total;
    if (!isfinite(updated)) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic);
      return;
    }
    batch_scratch[system] = updated;
  }
}

__global__ void gradient_preflight_kernel(Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache,
                                          const double* positions, const double* shell_charges,
                                          double* gradient_scratch, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  load_and_validate_system(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }
  validate_positions(batch, ranges, positions, &valid, device_error);
  if (valid == 0) {
    return;
  }
  validate_shell_charges(ranges, shell_charges, &valid, device_error);
  if (valid == 0) {
    return;
  }

  // Warp-per-atom owner-computes traversal: each warp owns first_atom and
  // sweeps all second_atom != first_atom, exploiting Newton's 3rd law symmetry
  // (project(w, -dr) == -project(w, dr)) to eliminate all global atomicAdd calls.
  const std::int64_t shells = ranges.shell_end - ranges.shell_begin;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t first_atom = ranges.atom_begin + warp_id; first_atom < ranges.atom_end;
       first_atom += warp_stride) {
    const std::int64_t first_coord = first_atom * 3;
    const double fx = positions[first_coord];
    const double fy = positions[first_coord + 1];
    const double fz = positions[first_coord + 2];
    const std::int64_t first_shell_begin = batch.atom_shell_offsets[first_atom];
    const std::int64_t first_shell_end = batch.atom_shell_offsets[first_atom + 1];

    double lane_gx = 0.0;
    double lane_gy = 0.0;
    double lane_gz = 0.0;
    bool lane_ok = true;

    for (std::int64_t second_atom = ranges.atom_begin + lane; second_atom < ranges.atom_end;
         second_atom += kWarpSize) {
      if (second_atom == first_atom) {
        continue;
      }
      const std::int64_t second_coord = second_atom * 3;
      const double dx = fx - positions[second_coord];
      const double dy = fy - positions[second_coord + 1];
      const double dz = fz - positions[second_coord + 2];
      if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) {
        record_error(device_error, Gfn2ES2DeviceError::kCoordinateDifferenceOverflow);
        lane_ok = false;
        break;
      }
      const std::int64_t second_shell_begin = batch.atom_shell_offsets[second_atom];
      const std::int64_t second_shell_end = batch.atom_shell_offsets[second_atom + 1];
      double weighted_derivative = 0.0;
      for (std::int64_t first_shell = first_shell_begin; first_shell < first_shell_end && lane_ok;
           ++first_shell) {
        const double first_charge = shell_charges[first_shell];
        const std::int64_t row_base =
            ranges.matrix_begin + (first_shell - ranges.shell_begin) * shells;
        for (std::int64_t second_shell = second_shell_begin; second_shell < second_shell_end;
             ++second_shell) {
          const double second_charge = shell_charges[second_shell];
          const double kernel =
              cache.coulomb_matrix[row_base + (second_shell - ranges.shell_begin)];
          if (!(kernel > 0.0) || !isfinite(kernel)) {
            record_error(device_error, Gfn2ES2DeviceError::kInvalidCacheMatrix);
            lane_ok = false;
            break;
          }
          double shell_weight = 0.0;
          if (!generativeqc::xtb::generated::evaluate_gfn2_es2_cached_gradient_weight(
                  kernel, first_charge, second_charge, shell_weight)) {
            record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
            lane_ok = false;
            break;
          }
          const double updated = weighted_derivative + shell_weight;
          if (!isfinite(updated)) {
            record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
            lane_ok = false;
            break;
          }
          weighted_derivative = updated;
        }
      }
      if (!lane_ok) {
        break;
      }
      double pair_gradient[3]{};
      if (!generativeqc::xtb::generated::project_gfn2_es2_gradient(
              weighted_derivative, dx, dy, dz, pair_gradient[0], pair_gradient[1],
              pair_gradient[2])) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
        lane_ok = false;
        break;
      }
      const double next_gx = lane_gx + pair_gradient[0];
      const double next_gy = lane_gy + pair_gradient[1];
      const double next_gz = lane_gz + pair_gradient[2];
      if (!isfinite(next_gx) || !isfinite(next_gy) || !isfinite(next_gz)) {
        record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
        lane_ok = false;
        break;
      }
      lane_gx = next_gx;
      lane_gy = next_gy;
      lane_gz = next_gz;
    }

    const bool all_lanes_ok = __all_sync(0xffffffffu, lane_ok);
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    const bool ok_x = warp_reduce_checked_sum(lane_gx, lane_ok, &gx);
    const bool ok_y = warp_reduce_checked_sum(lane_gy, lane_ok, &gy);
    const bool ok_z = warp_reduce_checked_sum(lane_gz, lane_ok, &gz);
    const bool sum_ok = ok_x && ok_y && ok_z;
    if (all_lanes_ok && !sum_ok && lane == 0) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
    }
    if (lane == 0 && sum_ok) {
      gradient_scratch[first_coord] = gx;
      gradient_scratch[first_coord + 1] = gy;
      gradient_scratch[first_coord + 2] = gz;
    }
  }
}

__global__ void gradient_seed_preflight_kernel(std::int64_t coordinate_count,
                                               const double* gradient_scratch,
                                               const double* gradients,
                                               std::uint32_t* device_error) {
  if (!sequence_is_valid(device_error)) {
    return;
  }
  for (std::int64_t coordinate = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       coordinate < coordinate_count;
       coordinate += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    const double seed = gradients[coordinate];
    const double updated = seed + gradient_scratch[coordinate];
    if (!isfinite(seed)) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientSeed);
    } else if (!isfinite(gradient_scratch[coordinate]) || !isfinite(updated)) {
      record_error(device_error, Gfn2ES2DeviceError::kNonfiniteGradientArithmetic);
    }
  }
}

__global__ void copy_if_success_kernel(std::int64_t count, const double* source, double* target,
                                       const std::uint32_t* device_error) {
  if (!sequence_is_valid(device_error)) {
    return;
  }
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    target[index] = source[index];
  }
}

__global__ void add_if_success_kernel(std::int64_t count, const double* source, double* target,
                                      const std::uint32_t* device_error) {
  if (!sequence_is_valid(device_error)) {
    return;
  }
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    target[index] += source[index];
  }
}

__device__ void record_scc_plan_error(std::uint32_t* plan_error, Gfn2ES2DeviceError error) {
  atomicCAS(plan_error, static_cast<std::uint32_t>(Gfn2ES2DeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ void record_scc_system_error(std::uint32_t* system_errors, std::int64_t system,
                                        Gfn2ES2DeviceError error) {
  atomicCAS(system_errors + system, static_cast<std::uint32_t>(Gfn2ES2DeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ bool scc_member_is_active(const Gfn2SccIterationDeviceActivity& activity,
                                     const std::uint32_t* system_errors,
                                     const std::uint32_t* plan_error, std::int64_t system) {
  /* Canonical sequence and member activity always precede numerical reads. */
  if (atomicAdd(const_cast<std::uint32_t*>(activity.sequence_active), 0u) != 1u ||
      activity.active_mask[system] != 1u) {
    return false;
  }
  return atomicAdd(const_cast<std::uint32_t*>(plan_error), 0u) == 0u &&
         atomicAdd(const_cast<std::uint32_t*>(system_errors) + system, 0u) == 0u;
}

/* Device offset contents are a plan-level contract and are checked once before physics reads. */
__global__ void es2_scc_plan_preflight_kernel(Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache,
                                              std::uint64_t geometry_generation,
                                              Gfn2SccIterationDeviceActivity activity,
                                              std::uint32_t* plan_error) {
  __shared__ int sequence_active;
  __shared__ int any_active;
  if (threadIdx.x == 0) {
    sequence_active = atomicAdd(const_cast<std::uint32_t*>(activity.sequence_active), 0u) == 1u;
    any_active = 0;
  }
  __syncthreads();
  if (sequence_active == 0) {
    return;
  }
  for (std::int64_t system = threadIdx.x; system < batch.batch_size; system += blockDim.x) {
    if (activity.active_mask[system] == 1u) {
      atomicExch(&any_active, 1);
    }
  }
  __syncthreads();
  if (any_active == 0 || atomicAdd(plan_error, 0u) != 0u) {
    return;
  }
  if (threadIdx.x == 0 &&
      (geometry_generation == 0u || cache.geometry_generation != geometry_generation ||
       cache.plan_token != batch.plan_token)) {
    record_scc_plan_error(plan_error, Gfn2ES2DeviceError::kInvalidCacheMatrix);
  }
  __syncthreads();
  if (atomicAdd(plan_error, 0u) != 0u) {
    return;
  }
  for (std::int64_t system = threadIdx.x; system < batch.batch_size; system += blockDim.x) {
    /* Inactive topology is generation-local poison by contract. Only an active
     * member may authorize reads of its ragged boundaries and atom partition. */
    if (activity.active_mask[system] != 1u) {
      continue;
    }
    const std::int64_t atom_begin = batch.atom_offsets[system];
    const std::int64_t atom_end = batch.atom_offsets[system + 1];
    const std::int64_t shell_begin = batch.batch_shell_offsets[system];
    const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
    const std::int64_t matrix_begin = batch.matrix_offsets[system];
    const std::int64_t matrix_end = batch.matrix_offsets[system + 1];
    bool valid = atom_begin >= 0 && atom_begin <= atom_end && atom_end <= batch.total_atoms &&
                 shell_begin >= 0 && shell_begin <= shell_end && shell_end <= batch.total_shells &&
                 matrix_begin >= 0 && matrix_begin <= matrix_end &&
                 matrix_end <= batch.total_matrix_elements;
    if (valid) {
      const std::int64_t shells = shell_end - shell_begin;
      const bool square_representable = shells == 0 || shells <= kInt64Maximum / shells;
      valid = square_representable && matrix_end - matrix_begin == shells * shells;
    }
    if (valid && system == 0) {
      valid = atom_begin == 0 && shell_begin == 0 && matrix_begin == 0;
    }
    if (valid && system + 1 == batch.batch_size) {
      valid = atom_end == batch.total_atoms && shell_end == batch.total_shells &&
              matrix_end == batch.total_matrix_elements;
    }
    if (valid) {
      valid = batch.atom_shell_offsets[atom_begin] == shell_begin &&
              batch.atom_shell_offsets[atom_end] == shell_end;
    }
    if (valid) {
      for (std::int64_t atom = atom_begin; atom < atom_end; ++atom) {
        const std::int64_t atom_shell_begin = batch.atom_shell_offsets[atom];
        const std::int64_t atom_shell_end = batch.atom_shell_offsets[atom + 1];
        if (atom_shell_begin < shell_begin || atom_shell_begin > atom_shell_end ||
            atom_shell_end > shell_end) {
          valid = false;
          break;
        }
      }
    }
    if (!valid) {
      record_scc_plan_error(plan_error, Gfn2ES2DeviceError::kInvalidOffsets);
    }
  }
}

__global__ void es2_scc_potential_preflight_kernel(
    Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache, Gfn2SccIterationDeviceActivity activity,
    const double* shell_charges, double* shell_scratch, std::uint32_t* system_errors,
    const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  if (threadIdx.x == 0) {
    active = scc_member_is_active(activity, system_errors, plan_error, system) ? 1 : 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }

  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t matrix_begin = batch.matrix_offsets[system];
  const std::int64_t shells = shell_end - shell_begin;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t local_row = warp_id; local_row < shells; local_row += warp_stride) {
    const std::int64_t row_offset = matrix_begin + local_row * shells;
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t local_col = lane; local_col < shells; local_col += kWarpSize) {
      const double kernel = cache.coulomb_matrix[row_offset + local_col];
      const double charge = shell_charges[shell_begin + local_col];
      if (!(kernel > 0.0) || !isfinite(kernel)) {
        record_scc_system_error(system_errors, system, Gfn2ES2DeviceError::kInvalidCacheMatrix);
        lane_ok = false;
        break;
      }
      if (!isfinite(charge)) {
        record_scc_system_error(system_errors, system, Gfn2ES2DeviceError::kNonfiniteShellCharge);
        lane_ok = false;
        break;
      }
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_potential(kernel, charge,
                                                                       lane_potential)) {
        record_scc_system_error(system_errors, system,
                                Gfn2ES2DeviceError::kNonfinitePotentialArithmetic);
        lane_ok = false;
        break;
      }
    }
    const bool all_lanes_ok = __all_sync(0xffffffffu, lane_ok);
    double row_potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &row_potential);
    if (all_lanes_ok && !sum_ok && lane == 0) {
      record_scc_system_error(system_errors, system,
                              Gfn2ES2DeviceError::kNonfinitePotentialArithmetic);
    }
    if (lane == 0 && sum_ok) {
      shell_scratch[shell_begin + local_row] = row_potential;
    }
  }
}

__global__ void es2_scc_publish_potential_kernel(
    Gfn2ES2DeviceBatch batch, Gfn2SccIterationDeviceActivity activity, const double* shell_scratch,
    double* shell_potentials, const std::uint32_t* system_errors, const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (!scc_member_is_active(activity, system_errors, plan_error, system)) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  for (std::int64_t shell = shell_begin + threadIdx.x; shell < shell_end; shell += blockDim.x) {
    shell_potentials[shell] = shell_scratch[shell];
  }
}

__global__ void es2_scc_energy_preflight_kernel(Gfn2ES2DeviceBatch batch, Gfn2ES2DeviceCache cache,
                                                Gfn2SccIterationDeviceActivity activity,
                                                const double* shell_charges, double* batch_scratch,
                                                std::uint32_t* system_errors,
                                                const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  __shared__ int failure_code;
  __shared__ double partial[kEnergyWarpsPerBlock];
  if (threadIdx.x == 0) {
    active = scc_member_is_active(activity, system_errors, plan_error, system) ? 1 : 0;
    failure_code = 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t matrix_begin = batch.matrix_offsets[system];
  const std::int64_t shells = shell_end - shell_begin;

  // Warp-per-row coalesced matvec with 32 warps per block (1024 threads) to
  // maximize memory-level parallelism on single-block per-system reductions.
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  double warp_energy = 0.0;
  bool warp_ok = true;

  for (std::int64_t local_row = warp_id; local_row < shells; local_row += kEnergyWarpsPerBlock) {
    const double row_charge = shell_charges[shell_begin + local_row];
    if (!isfinite(row_charge)) {
      if (lane == 0) {
        atomicCAS(&failure_code, 0, static_cast<int>(Gfn2ES2DeviceError::kNonfiniteShellCharge));
      }
      warp_ok = false;
      break;
    }
    const std::int64_t row_offset = matrix_begin + local_row * shells;
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t local_col = lane; local_col < shells; local_col += kWarpSize) {
      const double kernel = cache.coulomb_matrix[row_offset + local_col];
      const double column_charge = shell_charges[shell_begin + local_col];
      if (!(kernel > 0.0) || !isfinite(kernel)) {
        atomicCAS(&failure_code, 0, static_cast<int>(Gfn2ES2DeviceError::kInvalidCacheMatrix));
        lane_ok = false;
        break;
      }
      if (!isfinite(column_charge)) {
        atomicCAS(&failure_code, 0, static_cast<int>(Gfn2ES2DeviceError::kNonfiniteShellCharge));
        lane_ok = false;
        break;
      }
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_potential(kernel, column_charge,
                                                                       lane_potential)) {
        atomicCAS(&failure_code, 0,
                  static_cast<int>(Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic));
        lane_ok = false;
        break;
      }
    }
    const bool all_lanes_ok = __all_sync(0xffffffffu, lane_ok);
    double row_potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &row_potential);
    if (!sum_ok) {
      if (all_lanes_ok && lane == 0) {
        atomicCAS(&failure_code, 0,
                  static_cast<int>(Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic));
      }
      warp_ok = false;
      break;
    }
    if (lane == 0 && warp_ok) {
      if (!generativeqc::xtb::generated::accumulate_gfn2_es2_energy(row_charge, row_potential,
                                                                    warp_energy)) {
        atomicCAS(&failure_code, 0,
                  static_cast<int>(Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic));
        warp_ok = false;
      }
    }
  }

  if (lane == 0) {
    partial[warp_id] = warp_ok ? warp_energy : 0.0;
  }
  __syncthreads();
  if (threadIdx.x != 0) {
    return;
  }
  double total = 0.0;
  for (int w = 0; w < kEnergyWarpsPerBlock && failure_code == 0; ++w) {
    const double updated = total + partial[w];
    if (!isfinite(updated)) {
      atomicCAS(&failure_code, 0, static_cast<int>(Gfn2ES2DeviceError::kNonfiniteEnergyArithmetic));
    } else {
      total = updated;
    }
  }
  if (failure_code != 0) {
    record_scc_system_error(system_errors, system, static_cast<Gfn2ES2DeviceError>(failure_code));
    return;
  }
  batch_scratch[system] = total;
}

__global__ void es2_scc_publish_energy_kernel(Gfn2SccIterationDeviceActivity activity,
                                              const double* batch_scratch,
                                              double* component_energies,
                                              const std::uint32_t* system_errors,
                                              const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (threadIdx.x == 0 && scc_member_is_active(activity, system_errors, plan_error, system)) {
    component_energies[system] = batch_scratch[system];
  }
}

bool count_bytes(std::int64_t count, std::size_t element_size, std::size_t* bytes) noexcept {
  if (count < 0 ||
      static_cast<std::uint64_t>(count) >
          static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) ||
      static_cast<std::uint64_t>(count) >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / element_size)) {
    return false;
  }
  *bytes = static_cast<std::size_t>(count) * element_size;
  return true;
}

bool ranges_overlap(const void* first, std::size_t first_bytes, const void* second,
                    std::size_t second_bytes) noexcept {
  if (first_bytes == 0u || second_bytes == 0u) {
    return false;
  }
  const auto first_begin = reinterpret_cast<std::uintptr_t>(first);
  const auto second_begin = reinterpret_cast<std::uintptr_t>(second);
  if (first_begin > std::numeric_limits<std::uintptr_t>::max() - first_bytes ||
      second_begin > std::numeric_limits<std::uintptr_t>::max() - second_bytes) {
    return true;
  }
  const auto first_end = first_begin + first_bytes;
  const auto second_end = second_begin + second_bytes;
  return first_begin < second_end && second_begin < first_end;
}

bool is_aligned(const void* pointer, std::size_t alignment) noexcept {
  return reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0u;
}

struct MemoryRange {
  const void* data;
  std::size_t bytes;
};

template <std::size_t N>
bool pairwise_disjoint(const MemoryRange (&ranges)[N]) noexcept {
  for (std::size_t first = 0; first < N; ++first) {
    for (std::size_t second = first + 1u; second < N; ++second) {
      if (ranges_overlap(ranges[first].data, ranges[first].bytes, ranges[second].data,
                         ranges[second].bytes)) {
        return false;
      }
    }
  }
  return true;
}

struct CommonBytes {
  std::size_t atom_offsets;
  std::size_t batch_shell_offsets;
  std::size_t atom_shell_offsets;
  std::size_t matrix_offsets;
  std::size_t shell_to_atom;
  std::size_t shell_hardness;
  std::size_t positions;
  std::size_t matrix;
  std::size_t shells;
  std::size_t batch;
  std::size_t gradients;
};

cudaError_t validate_common(const Gfn2ES2DeviceBatch& batch, std::uint32_t* device_error,
                            CommonBytes* bytes) noexcept {
  if (batch.batch_size <= 0 || batch.total_atoms <= 0 || batch.total_shells <= 0 ||
      batch.total_matrix_elements <= 0 || batch.plan_token == 0 ||
      batch.batch_size == std::numeric_limits<std::int64_t>::max() ||
      batch.total_atoms == std::numeric_limits<std::int64_t>::max() ||
      batch.atom_offset_count != batch.batch_size + 1 ||
      batch.batch_shell_offset_count != batch.batch_size + 1 ||
      batch.atom_shell_offset_count != batch.total_atoms + 1 ||
      batch.matrix_offset_count != batch.batch_size + 1 ||
      batch.shell_to_atom_count != batch.total_shells ||
      batch.shell_hardness_count != batch.total_shells || batch.atom_offsets == nullptr ||
      batch.batch_shell_offsets == nullptr || batch.atom_shell_offsets == nullptr ||
      batch.matrix_offsets == nullptr || batch.shell_to_atom == nullptr ||
      batch.shell_hardness == nullptr || device_error == nullptr ||
      !is_aligned(batch.atom_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.batch_shell_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.atom_shell_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.matrix_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_to_atom, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_hardness, alignof(double)) ||
      !is_aligned(device_error, alignof(std::uint32_t))) {
    return cudaErrorInvalidValue;
  }
  if (static_cast<std::uint64_t>(batch.batch_size) >
      static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return cudaErrorInvalidConfiguration;
  }
  std::int64_t coordinate_count = 0;
  if (batch.total_atoms > std::numeric_limits<std::int64_t>::max() / 3) {
    return cudaErrorInvalidValue;
  }
  coordinate_count = batch.total_atoms * 3;
  if (!count_bytes(batch.atom_offset_count, sizeof(std::int64_t), &bytes->atom_offsets) ||
      !count_bytes(batch.batch_shell_offset_count, sizeof(std::int64_t),
                   &bytes->batch_shell_offsets) ||
      !count_bytes(batch.atom_shell_offset_count, sizeof(std::int64_t),
                   &bytes->atom_shell_offsets) ||
      !count_bytes(batch.matrix_offset_count, sizeof(std::int64_t), &bytes->matrix_offsets) ||
      !count_bytes(batch.shell_to_atom_count, sizeof(std::int64_t), &bytes->shell_to_atom) ||
      !count_bytes(batch.shell_hardness_count, sizeof(double), &bytes->shell_hardness) ||
      !count_bytes(coordinate_count, sizeof(double), &bytes->positions) ||
      !count_bytes(batch.total_matrix_elements, sizeof(double), &bytes->matrix) ||
      !count_bytes(batch.total_shells, sizeof(double), &bytes->shells) ||
      !count_bytes(batch.batch_size, sizeof(double), &bytes->batch) ||
      !count_bytes(coordinate_count, sizeof(double), &bytes->gradients)) {
    return cudaErrorInvalidValue;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes->atom_offsets},
                             {batch.batch_shell_offsets, bytes->batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes->atom_shell_offsets},
                             {batch.matrix_offsets, bytes->matrix_offsets},
                             {batch.shell_to_atom, bytes->shell_to_atom},
                             {batch.shell_hardness, bytes->shell_hardness},
                             {device_error, sizeof(*device_error)}};
  return pairwise_disjoint(ranges) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t validate_cache(const Gfn2ES2DeviceBatch& batch,
                           const Gfn2ES2DeviceCache& cache) noexcept {
  if (cache.coulomb_matrix == nullptr || cache.matrix_elements != batch.total_matrix_elements ||
      cache.plan_token != batch.plan_token || !is_aligned(cache.coulomb_matrix, alignof(double))) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t validate_scc_control(const Gfn2ES2DeviceBatch& batch, const Gfn2ES2DeviceCache& cache,
                                 std::uint64_t geometry_generation,
                                 const Gfn2SccIterationDeviceActivity& activity,
                                 std::uint32_t* system_errors, std::uint32_t* plan_error,
                                 CommonBytes* bytes, std::size_t* system_error_bytes) noexcept {
  cudaError_t status = validate_common(batch, plan_error, bytes);
  if (status != cudaSuccess) {
    return status;
  }
  if (cache.coulomb_matrix == nullptr || cache.matrix_elements != batch.total_matrix_elements ||
      !is_aligned(cache.coulomb_matrix, alignof(double)) || activity.active_mask == nullptr ||
      activity.sequence_active == nullptr || activity.batch_elements != batch.batch_size ||
      activity.sequence_elements != 1 || activity.plan_token != batch.plan_token ||
      system_errors == nullptr || !is_aligned(activity.sequence_active, alignof(std::uint32_t)) ||
      !is_aligned(system_errors, alignof(std::uint32_t)) ||
      !is_aligned(plan_error, alignof(std::uint32_t)) ||
      !count_bytes(batch.batch_size, sizeof(std::uint32_t), system_error_bytes)) {
    return cudaErrorInvalidValue;
  }
  (void)geometry_generation;
  return cudaSuccess;
}

cudaError_t copy_grid(std::int64_t count, unsigned int* blocks) noexcept {
  if (count <= 0) {
    return cudaErrorInvalidValue;
  }
  const std::uint64_t block_count =
      (static_cast<std::uint64_t>(count) + kThreadsPerBlock - 1u) / kThreadsPerBlock;
  if (block_count == 0u || block_count > std::numeric_limits<unsigned int>::max()) {
    return cudaErrorInvalidConfiguration;
  }
  *blocks = static_cast<unsigned int>(block_count);
  return cudaSuccess;
}

cudaError_t check_launch() noexcept { return cudaGetLastError(); }

}  // namespace

cudaError_t reset_gfn2_es2_device_error_cuda(std::uint32_t* device_error,
                                             cudaStream_t stream) noexcept {
  if (device_error == nullptr || !is_aligned(device_error, alignof(std::uint32_t))) {
    return cudaErrorInvalidValue;
  }
  return cudaMemsetAsync(device_error, 0, sizeof(*device_error), stream);
}

cudaError_t reset_gfn2_es2_scc_errors_cuda(std::int64_t batch_size, std::uint32_t* system_errors,
                                           std::uint32_t* plan_error,
                                           cudaStream_t stream) noexcept {
  std::size_t system_error_bytes = 0;
  if (batch_size <= 0 || system_errors == nullptr || plan_error == nullptr ||
      !is_aligned(system_errors, alignof(std::uint32_t)) ||
      !is_aligned(plan_error, alignof(std::uint32_t)) ||
      !count_bytes(batch_size, sizeof(std::uint32_t), &system_error_bytes) ||
      ranges_overlap(system_errors, system_error_bytes, plan_error, sizeof(*plan_error))) {
    return cudaErrorInvalidValue;
  }
  cudaError_t status = cudaMemsetAsync(system_errors, 0, system_error_bytes, stream);
  return status == cudaSuccess ? cudaMemsetAsync(plan_error, 0, sizeof(*plan_error), stream)
                               : status;
}

cudaError_t update_gfn2_es2_geometry_cache_cuda(const Gfn2ES2DeviceBatch& batch,
                                                const double* positions,
                                                const Gfn2ES2DeviceCache& cache,
                                                const Gfn2ES2DeviceWorkspace& workspace,
                                                std::uint32_t* device_error,
                                                cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  cudaError_t status = validate_common(batch, device_error, &bytes);
  if (status != cudaSuccess) {
    return status;
  }
  status = validate_cache(batch, cache);
  if (status != cudaSuccess || positions == nullptr || workspace.matrix_scratch == nullptr ||
      workspace.matrix_elements < batch.total_matrix_elements ||
      !is_aligned(positions, alignof(double)) ||
      !is_aligned(workspace.matrix_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {device_error, sizeof(*device_error)},
                             {positions, bytes.positions},
                             {cache.coulomb_matrix, bytes.matrix},
                             {workspace.matrix_scratch, bytes.matrix},
                             {&batch, sizeof(batch)},
                             {&cache, sizeof(cache)},
                             {&workspace, sizeof(workspace)}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  unsigned int blocks = 0;
  status = copy_grid(batch.total_matrix_elements, &blocks);
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 geom_grid(static_cast<unsigned int>(batch.batch_size),
                       multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
  geometry_preflight_kernel<<<geom_grid, kThreadsPerBlock, 0, stream>>>(
      batch, positions, workspace.matrix_scratch, device_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  copy_if_success_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      batch.total_matrix_elements, workspace.matrix_scratch, cache.coulomb_matrix, device_error);
  return check_launch();
}

cudaError_t evaluate_gfn2_es2_potential_cuda(const Gfn2ES2DeviceBatch& batch,
                                             const Gfn2ES2DeviceCache& cache,
                                             const double* shell_charges, double* shell_potentials,
                                             const Gfn2ES2DeviceWorkspace& workspace,
                                             std::uint32_t* device_error,
                                             cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  cudaError_t status = validate_common(batch, device_error, &bytes);
  if (status != cudaSuccess) {
    return status;
  }
  status = validate_cache(batch, cache);
  if (status != cudaSuccess || shell_charges == nullptr || shell_potentials == nullptr ||
      workspace.shell_scratch == nullptr || workspace.shell_elements < batch.total_shells ||
      !is_aligned(shell_charges, alignof(double)) ||
      !is_aligned(shell_potentials, alignof(double)) ||
      !is_aligned(workspace.shell_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {device_error, sizeof(*device_error)},
                             {cache.coulomb_matrix, bytes.matrix},
                             {shell_charges, bytes.shells},
                             {shell_potentials, bytes.shells},
                             {workspace.shell_scratch, bytes.shells},
                             {&batch, sizeof(batch)},
                             {&cache, sizeof(cache)},
                             {&workspace, sizeof(workspace)}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  unsigned int blocks = 0;
  status = copy_grid(batch.total_shells, &blocks);
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 pot_grid(static_cast<unsigned int>(batch.batch_size),
                      multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
  potential_preflight_kernel<<<pot_grid, kThreadsPerBlock, 0, stream>>>(
      batch, cache, shell_charges, workspace.shell_scratch, device_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  copy_if_success_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      batch.total_shells, workspace.shell_scratch, shell_potentials, device_error);
  return check_launch();
}

cudaError_t add_gfn2_es2_energy_cuda(const Gfn2ES2DeviceBatch& batch,
                                     const Gfn2ES2DeviceCache& cache, const double* shell_charges,
                                     double* energies, const Gfn2ES2DeviceWorkspace& workspace,
                                     std::uint32_t* device_error, cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  cudaError_t status = validate_common(batch, device_error, &bytes);
  if (status != cudaSuccess) {
    return status;
  }
  status = validate_cache(batch, cache);
  if (status != cudaSuccess || shell_charges == nullptr || energies == nullptr ||
      workspace.batch_scratch == nullptr || workspace.batch_elements < batch.batch_size ||
      !is_aligned(shell_charges, alignof(double)) || !is_aligned(energies, alignof(double)) ||
      !is_aligned(workspace.batch_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {device_error, sizeof(*device_error)},
                             {cache.coulomb_matrix, bytes.matrix},
                             {shell_charges, bytes.shells},
                             {energies, bytes.batch},
                             {workspace.batch_scratch, bytes.batch},
                             {&batch, sizeof(batch)},
                             {&cache, sizeof(cache)},
                             {&workspace, sizeof(workspace)}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  unsigned int blocks = 0;
  status = copy_grid(batch.batch_size, &blocks);
  if (status != cudaSuccess) {
    return status;
  }
  energy_preflight_kernel<<<static_cast<unsigned int>(batch.batch_size), kEnergyThreadsPerBlock, 0,
                            stream>>>(batch, cache, shell_charges, energies,
                                      workspace.batch_scratch, device_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  copy_if_success_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      batch.batch_size, workspace.batch_scratch, energies, device_error);
  return check_launch();
}

cudaError_t add_gfn2_es2_gradient_cuda(const Gfn2ES2DeviceBatch& batch,
                                       const Gfn2ES2DeviceCache& cache, const double* positions,
                                       std::uint64_t geometry_generation,
                                       const double* shell_charges, double* gradients,
                                       const Gfn2ES2DeviceWorkspace& workspace,
                                       std::uint32_t* device_error, cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  cudaError_t status = validate_common(batch, device_error, &bytes);
  if (status != cudaSuccess) {
    return status;
  }
  status = validate_cache(batch, cache);
  if (status != cudaSuccess || geometry_generation != cache.geometry_generation ||
      positions == nullptr || shell_charges == nullptr || gradients == nullptr ||
      workspace.gradient_scratch == nullptr ||
      workspace.gradient_elements < batch.total_atoms * 3 ||
      !is_aligned(positions, alignof(double)) || !is_aligned(shell_charges, alignof(double)) ||
      !is_aligned(gradients, alignof(double)) ||
      !is_aligned(workspace.gradient_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {device_error, sizeof(*device_error)},
                             {cache.coulomb_matrix, bytes.matrix},
                             {positions, bytes.positions},
                             {shell_charges, bytes.shells},
                             {gradients, bytes.gradients},
                             {workspace.gradient_scratch, bytes.gradients},
                             {&batch, sizeof(batch)},
                             {&cache, sizeof(cache)},
                             {&workspace, sizeof(workspace)}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  unsigned int blocks = 0;
  status = copy_grid(batch.total_atoms * 3, &blocks);
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 grad_grid(static_cast<unsigned int>(batch.batch_size),
                       multi_block_factor(batch.total_atoms, batch.batch_size, kWarpsPerBlock));
  gradient_preflight_kernel<<<grad_grid, kThreadsPerBlock, 0, stream>>>(
      batch, cache, positions, shell_charges, workspace.gradient_scratch, device_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  gradient_seed_preflight_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      batch.total_atoms * 3, workspace.gradient_scratch, gradients, device_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  add_if_success_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      batch.total_atoms * 3, workspace.gradient_scratch, gradients, device_error);
  return check_launch();
}

cudaError_t evaluate_gfn2_es2_scc_potential_cuda(
    const Gfn2ES2DeviceBatch& batch, const Gfn2ES2DeviceCache& cache,
    std::uint64_t geometry_generation, const Gfn2SccIterationDeviceActivity& activity,
    const double* mixed_shell_charges, double* shell_potentials,
    const Gfn2ES2DeviceWorkspace& workspace, std::uint32_t* system_errors,
    std::uint32_t* plan_error, cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  std::size_t system_error_bytes = 0;
  cudaError_t status = validate_scc_control(batch, cache, geometry_generation, activity,
                                            system_errors, plan_error, &bytes, &system_error_bytes);
  if (status != cudaSuccess || mixed_shell_charges == nullptr || shell_potentials == nullptr ||
      workspace.shell_scratch == nullptr || workspace.shell_elements < batch.total_shells ||
      !is_aligned(mixed_shell_charges, alignof(double)) ||
      !is_aligned(shell_potentials, alignof(double)) ||
      !is_aligned(workspace.shell_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {cache.coulomb_matrix, bytes.matrix},
                             {activity.active_mask, static_cast<std::size_t>(batch.batch_size)},
                             {activity.sequence_active, sizeof(*activity.sequence_active)},
                             {system_errors, system_error_bytes},
                             {plan_error, sizeof(*plan_error)},
                             {mixed_shell_charges, bytes.shells},
                             {shell_potentials, bytes.shells},
                             {workspace.shell_scratch, bytes.shells}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  es2_scc_plan_preflight_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
      batch, cache, geometry_generation, activity, plan_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 scc_pot_grid(static_cast<unsigned int>(batch.batch_size),
                          multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
  es2_scc_potential_preflight_kernel<<<scc_pot_grid, kThreadsPerBlock, 0, stream>>>(
      batch, cache, activity, mixed_shell_charges, workspace.shell_scratch, system_errors,
      plan_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  es2_scc_publish_potential_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock,
                                     0, stream>>>(batch, activity, workspace.shell_scratch,
                                                  shell_potentials, system_errors, plan_error);
  return check_launch();
}

cudaError_t evaluate_gfn2_es2_scc_energy_cuda(
    const Gfn2ES2DeviceBatch& batch, const Gfn2ES2DeviceCache& cache,
    std::uint64_t geometry_generation, const Gfn2SccIterationDeviceActivity& activity,
    const double* raw_shell_charges, double* component_energies,
    const Gfn2ES2DeviceWorkspace& workspace, std::uint32_t* system_errors,
    std::uint32_t* plan_error, cudaStream_t stream) noexcept {
  CommonBytes bytes{};
  std::size_t system_error_bytes = 0;
  cudaError_t status = validate_scc_control(batch, cache, geometry_generation, activity,
                                            system_errors, plan_error, &bytes, &system_error_bytes);
  if (status != cudaSuccess || raw_shell_charges == nullptr || component_energies == nullptr ||
      workspace.batch_scratch == nullptr || workspace.batch_elements < batch.batch_size ||
      !is_aligned(raw_shell_charges, alignof(double)) ||
      !is_aligned(component_energies, alignof(double)) ||
      !is_aligned(workspace.batch_scratch, alignof(double))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange ranges[]{{batch.atom_offsets, bytes.atom_offsets},
                             {batch.batch_shell_offsets, bytes.batch_shell_offsets},
                             {batch.atom_shell_offsets, bytes.atom_shell_offsets},
                             {batch.matrix_offsets, bytes.matrix_offsets},
                             {batch.shell_to_atom, bytes.shell_to_atom},
                             {batch.shell_hardness, bytes.shell_hardness},
                             {cache.coulomb_matrix, bytes.matrix},
                             {activity.active_mask, static_cast<std::size_t>(batch.batch_size)},
                             {activity.sequence_active, sizeof(*activity.sequence_active)},
                             {system_errors, system_error_bytes},
                             {plan_error, sizeof(*plan_error)},
                             {raw_shell_charges, bytes.shells},
                             {component_energies, bytes.batch},
                             {workspace.batch_scratch, bytes.batch}};
  if (!pairwise_disjoint(ranges)) {
    return cudaErrorInvalidValue;
  }
  es2_scc_plan_preflight_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
      batch, cache, geometry_generation, activity, plan_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  es2_scc_energy_preflight_kernel<<<static_cast<unsigned int>(batch.batch_size),
                                    kEnergyThreadsPerBlock, 0, stream>>>(
      batch, cache, activity, raw_shell_charges, workspace.batch_scratch, system_errors,
      plan_error);
  status = check_launch();
  if (status != cudaSuccess) {
    return status;
  }
  es2_scc_publish_energy_kernel<<<static_cast<unsigned int>(batch.batch_size), 1, 0, stream>>>(
      activity, workspace.batch_scratch, component_energies, system_errors, plan_error);
  return check_launch();
}

}  // namespace generativeqc::xtb::detail::cuda
