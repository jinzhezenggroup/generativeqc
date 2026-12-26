#include <cmath>
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <cstdint>
#include <limits>

#include "backends/cuda/gfn2_parameters.cuh"
#include "backends/cuda/gfn2_repulsion.cuh"
#include "generated_gfn2_pair_native.hpp"
#include "runtime/cuda_atomic.cuh"

namespace generativeqc::xtb::detail::cuda {

using generativeqc::runtime::atomic_add_fp64;
namespace {

constexpr int kValidateThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = 4;
constexpr int kAtomThreadsPerBlock = kWarpsPerBlock * 32;
constexpr unsigned int kMaxGridBlocks = 65535u;
constexpr double kCutoffSquaredBohr = 25.0 * 25.0;
constexpr double kMinimumDistanceSquared = 1.0e-24;

__device__ void record_error(std::uint32_t* device_error, Gfn2RepulsionDeviceError error) {
  atomicCAS(device_error, static_cast<std::uint32_t>(Gfn2RepulsionDeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ __forceinline__ double warp_reduce_sum(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ std::int64_t find_system_for_atom(const std::int64_t* atom_offsets,
                                                             std::int64_t batch_size,
                                                             std::int64_t atom) {
  if (batch_size == 1) {
    return 0;
  }
  std::int64_t lo = 0;
  std::int64_t hi = batch_size;
  while (lo + 1 < hi) {
    const std::int64_t mid = lo + ((hi - lo) >> 1);
    if (atom_offsets[mid] <= atom) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/*
 * Phase 1: validate every system offset and every atom (including empty/singleton
 * systems and atoms with no neighbors inside the cutoff) across the full device.
 */
__global__ void gfn2_repulsion_validate_kernel(Gfn2RepulsionDeviceBatch batch,
                                               std::uint32_t* device_error) {
  const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

  for (std::int64_t system = tid; system < batch.batch_size; system += stride) {
    const std::int64_t begin = batch.atom_offsets[system];
    const std::int64_t end = batch.atom_offsets[system + 1];
    const bool valid = begin >= 0 && begin <= end && end <= batch.total_atoms &&
                       (system != 0 || begin == 0) &&
                       (system + 1 != batch.batch_size || end == batch.total_atoms);
    if (!valid) {
      record_error(device_error, Gfn2RepulsionDeviceError::kInvalidOffsets);
    }
  }

  for (std::int64_t atom = tid; atom < batch.total_atoms; atom += stride) {
    const std::int32_t atomic_number = batch.atomic_numbers[atom];
    if (atomic_number < 1 ||
        atomic_number > static_cast<std::int32_t>(parameters::gfn2::kElementCount)) {
      record_error(device_error, Gfn2RepulsionDeviceError::kInvalidAtomicNumberOrParameter);
      continue;
    }

    const parameters::gfn2::ElementParameters element = g_gfn2_elements[atomic_number - 1];
    if (element.atomic_number != atomic_number || !(element.arep > 0.0) || !(element.zeff > 0.0) ||
        !isfinite(element.arep) || !isfinite(element.zeff)) {
      record_error(device_error, Gfn2RepulsionDeviceError::kInvalidAtomicNumberOrParameter);
    }

    const std::int64_t coordinate = atom * 3;
    if (!isfinite(batch.positions[coordinate]) || !isfinite(batch.positions[coordinate + 1]) ||
        !isfinite(batch.positions[coordinate + 2])) {
      record_error(device_error, Gfn2RepulsionDeviceError::kNonfinitePosition);
    }
  }
}

/*
 * Phase 2: symmetrized warp-per-atom multi-block evaluation.
 * Each warp owns one atom `first` and cooperatively evaluates all partners
 * `second != first` in its system, accumulating 0.5 * pair.energy and full
 * force on `first` with zero global atomics on `forces` and at most one energy
 * atomic per distinct system per block.
 */
__global__ void gfn2_repulsion_atoms_kernel(Gfn2RepulsionDeviceBatch batch, double* energies,
                                            double* forces, std::uint32_t* device_error) {
  if (*device_error != static_cast<std::uint32_t>(Gfn2RepulsionDeviceError::kSuccess)) {
    return;
  }

  __shared__ std::int64_t warp_systems[kWarpsPerBlock];
  __shared__ double warp_energies[kWarpsPerBlock];

  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const std::int64_t total_atom_blocks = (batch.total_atoms + kWarpsPerBlock - 1) / kWarpsPerBlock;

  for (std::int64_t atom_block = static_cast<std::int64_t>(blockIdx.x);
       atom_block < total_atom_blocks; atom_block += static_cast<std::int64_t>(gridDim.x)) {
    const std::int64_t first = atom_block * kWarpsPerBlock + warp_in_block;
    const bool active_atom = first < batch.total_atoms;
    std::int64_t system = -1;
    double local_energy = 0.0;

    if (active_atom) {
      std::int64_t begin = 0;
      std::int64_t end = batch.total_atoms;
      if (lane == 0) {
        system = find_system_for_atom(batch.atom_offsets, batch.batch_size, first);
        begin = batch.atom_offsets[system];
        end = batch.atom_offsets[system + 1];
      }
      system =
          static_cast<std::int64_t>(__shfl_sync(0xffffffffu, static_cast<long long>(system), 0));
      begin = static_cast<std::int64_t>(__shfl_sync(0xffffffffu, static_cast<long long>(begin), 0));
      end = static_cast<std::int64_t>(__shfl_sync(0xffffffffu, static_cast<long long>(end), 0));

      const std::int32_t first_atomic_number = batch.atomic_numbers[first];
      const parameters::gfn2::ElementParameters first_element =
          g_gfn2_elements[first_atomic_number - 1];
      const double first_sqrt_alpha = sqrt(first_element.arep);
      const std::int64_t first_coordinate = first * 3;
      const double first_x = batch.positions[first_coordinate];
      const double first_y = batch.positions[first_coordinate + 1];
      const double first_z = batch.positions[first_coordinate + 2];
      double first_fx = 0.0;
      double first_fy = 0.0;
      double first_fz = 0.0;

      for (std::int64_t second = begin + lane; second < end; second += 32) {
        if (second == first) {
          continue;
        }
        const std::int64_t second_coordinate = second * 3;
        const double dx = first_x - batch.positions[second_coordinate];
        const double dy = first_y - batch.positions[second_coordinate + 1];
        const double dz = first_z - batch.positions[second_coordinate + 2];
        const double distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared <= kMinimumDistanceSquared) {
          record_error(device_error, Gfn2RepulsionDeviceError::kCoincidentAtoms);
          continue;
        }
        if (distance_squared > kCutoffSquaredBohr) {
          continue;
        }

        const std::int32_t second_atomic_number = batch.atomic_numbers[second];
        const parameters::gfn2::ElementParameters second_element =
            g_gfn2_elements[second_atomic_number - 1];
        const double distance = sqrt(distance_squared);
        const bool light_pair = first_atomic_number <= 2 && second_atomic_number <= 2;
        const double pair_alpha = first_sqrt_alpha * sqrt(second_element.arep);
        const double pair_charge = first_element.zeff * second_element.zeff;
        generativeqc::xtb::generated::Gfn2RepulsionPairResult pair{};
        if (!generativeqc::xtb::generated::evaluate_gfn2_repulsion_pair(
                distance, pair_alpha, pair_charge, light_pair, pair)) {
          record_error(device_error, Gfn2RepulsionDeviceError::kNonfinitePairArithmetic);
          continue;
        }
        local_energy += 0.5 * pair.energy;

        if (forces != nullptr) {
          double fx = 0.0;
          double fy = 0.0;
          double fz = 0.0;
          if (!generativeqc::xtb::generated::project_gfn2_pair_radial_adjoint(
                  pair.distance_derivative, -1.0, 1.0 / distance, dx, dy, dz, fx, fy, fz)) {
            record_error(device_error, Gfn2RepulsionDeviceError::kNonfinitePairArithmetic);
            continue;
          }
          first_fx += fx;
          first_fy += fy;
          first_fz += fz;
        }
      }

      local_energy = warp_reduce_sum(local_energy);
      if (forces != nullptr) {
        first_fx = warp_reduce_sum(first_fx);
        first_fy = warp_reduce_sum(first_fy);
        first_fz = warp_reduce_sum(first_fz);
        if (lane == 0) {
          forces[first_coordinate] += first_fx;
          forces[first_coordinate + 1] += first_fy;
          forces[first_coordinate + 2] += first_fz;
        }
      }
    }

    if (lane == 0) {
      warp_systems[warp_in_block] = active_atom ? system : -1;
      warp_energies[warp_in_block] = active_atom ? local_energy : 0.0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      for (int w = 0; w < kWarpsPerBlock; ++w) {
        const std::int64_t sys = warp_systems[w];
        if (sys < 0) {
          continue;
        }
        double sum = warp_energies[w];
        warp_systems[w] = -1;
        for (int other = w + 1; other < kWarpsPerBlock; ++other) {
          if (warp_systems[other] == sys) {
            sum += warp_energies[other];
            warp_systems[other] = -1;
          }
        }
        if (sum != 0.0) {
          atomic_add_fp64(&energies[sys], sum);
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace

cudaError_t add_gfn2_repulsion_cuda(const Gfn2RepulsionDeviceBatch& batch, double* energies,
                                    double* forces, std::uint32_t* device_error,
                                    cudaStream_t stream) noexcept {
  if (batch.batch_size <= 0 || batch.total_atoms <= 0 || batch.atom_offsets == nullptr ||
      batch.atomic_numbers == nullptr || batch.positions == nullptr || energies == nullptr ||
      device_error == nullptr) {
    return cudaErrorInvalidValue;
  }
  /* CUDA devices expose at most INT_MAX blocks in grid.x. */
  if (static_cast<std::uint64_t>(batch.batch_size) >
      static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return cudaErrorInvalidConfiguration;
  }
  if (batch.total_atoms > std::numeric_limits<std::int64_t>::max() / 3) {
    return cudaErrorInvalidValue;
  }

  const cudaError_t reset_status = cudaMemsetAsync(device_error, 0, sizeof(*device_error), stream);
  if (reset_status != cudaSuccess) {
    return reset_status;
  }

  const std::int64_t validate_items =
      batch.total_atoms > batch.batch_size ? batch.total_atoms : batch.batch_size;
  const std::int64_t validate_blocks_64 =
      (validate_items + kValidateThreadsPerBlock - 1) / kValidateThreadsPerBlock;
  const unsigned int validate_blocks =
      validate_blocks_64 > static_cast<std::int64_t>(kMaxGridBlocks)
          ? kMaxGridBlocks
          : static_cast<unsigned int>(validate_blocks_64);
  gfn2_repulsion_validate_kernel<<<validate_blocks, kValidateThreadsPerBlock, 0, stream>>>(
      batch, device_error);
  const cudaError_t validate_launch_status = cudaGetLastError();
  if (validate_launch_status != cudaSuccess) {
    return validate_launch_status;
  }

  const std::int64_t atom_blocks_64 = (batch.total_atoms + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const unsigned int atom_blocks = atom_blocks_64 > static_cast<std::int64_t>(kMaxGridBlocks)
                                       ? kMaxGridBlocks
                                       : static_cast<unsigned int>(atom_blocks_64);
  gfn2_repulsion_atoms_kernel<<<atom_blocks, kAtomThreadsPerBlock, 0, stream>>>(
      batch, energies, forces, device_error);
  return cudaGetLastError();
}

}  // namespace generativeqc::xtb::detail::cuda
