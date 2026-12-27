#include <cmath>
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <cstddef>
#include <cstdint>
#include <limits>

#include "backends/cuda/gfn2_external_point_charges.cuh"
#include "generated_gfn2_external_point_charge_force.hpp"
#include "runtime/cuda_atomic.cuh"

namespace generativeqc::xtb::detail::cuda {

using generativeqc::runtime::atomic_add_fp64;
namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
constexpr int kShellTileSize = 128;

__device__ bool softened_inverse_distance(double dx, double dy, double dz,
                                          double inverse_average_hardness,
                                          double* inverse_distance) {
  if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz) || !isfinite(inverse_average_hardness)) {
    return false;
  }
  const double max_c =
      fmax(fmax(fabs(dx), fabs(dy)), fmax(fabs(dz), fabs(inverse_average_hardness)));
  // Fast hardware rsqrt inside the overflow/underflow-safe band [1e-140, 1e140];
  // outside this band fall back to nested hypot to match the CPU reference envelope.
  if (max_c >= 1.0e-140 && max_c <= 1.0e140) {
    const double r2 =
        dx * dx + dy * dy + dz * dz + inverse_average_hardness * inverse_average_hardness;
    if (!(r2 > 0.0) || !isfinite(r2)) {
      return false;
    }
    const double inv_r = rsqrt(r2);
    if (!(inv_r > 0.0) || !isfinite(inv_r)) {
      return false;
    }
    *inverse_distance = inv_r;
    return true;
  }
  const double softened = hypot(hypot(dx, dy), hypot(dz, inverse_average_hardness));
  const double inv_r = 1.0 / softened;
  if (!(softened > 0.0) || !isfinite(softened) || !(inv_r > 0.0) || !isfinite(inv_r)) {
    return false;
  }
  *inverse_distance = inv_r;
  return true;
}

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
                                std::int64_t work_per_block,
                                std::int64_t max_blocks_per_system = 64) noexcept {
  if (total_work <= 0 || batch_size <= 0 || work_per_block <= 0) {
    return 1u;
  }
  const std::int64_t avg_work = (total_work + batch_size - 1) / batch_size;
  const std::int64_t needed = (avg_work + work_per_block - 1) / work_per_block;
  const std::int64_t clamped_batch = batch_size < 256 ? batch_size : 256;
  const std::int64_t target_per_sys = 256 / clamped_batch;
  const std::int64_t cap =
      target_per_sys < max_blocks_per_system ? target_per_sys : max_blocks_per_system;
  const std::int64_t blocks = needed < cap ? needed : cap;
  return blocks > 1 ? static_cast<unsigned int>(blocks) : 1u;
}

__device__ void record_error(std::uint32_t* device_error,
                             Gfn2ExternalPointChargeDeviceError error) {
  atomicCAS(device_error, static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

/* Atomically accumulate without ever publishing a nonfinite output value. */
__device__ bool checked_atomic_add(double* address, double increment, std::uint32_t* device_error) {
  auto* bits = reinterpret_cast<unsigned long long*>(address);
  unsigned long long observed = atomicCAS(bits, 0ULL, 0ULL);
  while (true) {
    const double current = __longlong_as_double(static_cast<long long>(observed));
    const double updated = current + increment;
    if (!isfinite(current) || !isfinite(updated)) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      return false;
    }
    const unsigned long long desired =
        static_cast<unsigned long long>(__double_as_longlong(updated));
    const unsigned long long previous = atomicCAS(bits, observed, desired);
    if (previous == observed) {
      return true;
    }
    observed = previous;
  }
}

struct SystemRanges {
  std::int64_t atom_begin;
  std::int64_t atom_end;
  std::int64_t shell_begin;
  std::int64_t shell_end;
  std::int64_t point_begin;
  std::int64_t point_end;
};

/*
 * Validate the plan portion needed by all three stages before any result for
 * this system is written. The shared valid flag gives each system a local
 * failure boundary while device_error records the first batch-wide reason.
 */
__device__ void load_and_validate_ranges(const Gfn2ExternalPointChargeDeviceBatch& batch,
                                         std::int64_t system, SystemRanges* ranges, int* valid,
                                         std::uint32_t* device_error) {
  if (threadIdx.x == 0) {
    /* Preserve an upstream failure and avoid dereferencing any dependent input. */
    if (atomicAdd(device_error, 0u) !=
        static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess)) {
      *valid = 0;
    } else {
      ranges->atom_begin = batch.atom_offsets[system];
      ranges->atom_end = batch.atom_offsets[system + 1];
      ranges->shell_begin = batch.batch_shell_offsets[system];
      ranges->shell_end = batch.batch_shell_offsets[system + 1];
      ranges->point_begin = batch.point_charge_offsets[system];
      ranges->point_end = batch.point_charge_offsets[system + 1];
      *valid =
          ranges->atom_begin >= 0 && ranges->atom_begin <= ranges->atom_end &&
          ranges->atom_end <= batch.total_atoms && ranges->shell_begin >= 0 &&
          ranges->shell_begin <= ranges->shell_end && ranges->shell_end <= batch.total_shells &&
          ranges->point_begin >= 0 && ranges->point_begin <= ranges->point_end &&
          ranges->point_end <= batch.total_point_charges &&
          (system != 0 ||
           (ranges->atom_begin == 0 && ranges->shell_begin == 0 && ranges->point_begin == 0)) &&
          (system + 1 != batch.batch_size ||
           (ranges->atom_end == batch.total_atoms && ranges->shell_end == batch.total_shells &&
            ranges->point_end == batch.total_point_charges));
      if (*valid == 0) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kInvalidOffsets);
      }
    }
  }
  __syncthreads();
  if (*valid == 0) {
    return;
  }

  for (std::int64_t shell = ranges->shell_begin + threadIdx.x; shell < ranges->shell_end;
       shell += blockDim.x) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const double hardness = batch.shell_hardness[shell];
    if (atom < ranges->atom_begin || atom >= ranges->atom_end || !(hardness > 0.0) ||
        !isfinite(hardness)) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kInvalidShellMetadata);
      atomicExch(valid, 0);
    }
  }
  __syncthreads();
}

__device__ void validate_geometry(const Gfn2ExternalPointChargeDeviceBatch& batch,
                                  const SystemRanges& ranges, int* valid,
                                  std::uint32_t* device_error) {
  for (std::int64_t atom = ranges.atom_begin + threadIdx.x; atom < ranges.atom_end;
       atom += blockDim.x) {
    const std::int64_t coordinate = atom * 3;
    if (!isfinite(batch.qm_positions[coordinate]) ||
        !isfinite(batch.qm_positions[coordinate + 1]) ||
        !isfinite(batch.qm_positions[coordinate + 2])) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfiniteQmPosition);
      atomicExch(valid, 0);
    }
  }
  for (std::int64_t point = ranges.point_begin + threadIdx.x; point < ranges.point_end;
       point += blockDim.x) {
    const std::int64_t coordinate = point * 3;
    const double hardness = batch.point_hardnesses[point];
    if (!isfinite(batch.point_positions[coordinate]) ||
        !isfinite(batch.point_positions[coordinate + 1]) ||
        !isfinite(batch.point_positions[coordinate + 2]) || !isfinite(batch.point_charges[point]) ||
        !(hardness > 0.0) || !isfinite(hardness)) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kInvalidPointChargeInput);
      atomicExch(valid, 0);
    }
  }
  __syncthreads();
}

__global__ void external_point_charge_potential_validate_kernel(
    Gfn2ExternalPointChargeDeviceBatch batch, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  load_and_validate_ranges(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }
  validate_geometry(batch, ranges, &valid, device_error);
}

__global__ void external_point_charge_potential_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                       double* shell_potentials,
                                                       std::uint32_t* device_error) {
  if (atomicAdd(device_error, 0u) !=
      static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess)) {
    return;
  }
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];

  // Warp-per-shell coalesced sweep over external point charges across gridDim.y.
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t shell = shell_begin + warp_id; shell < shell_end; shell += warp_stride) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const std::int64_t atom_coordinate = atom * 3;
    const double atom_x = batch.qm_positions[atom_coordinate];
    const double atom_y = batch.qm_positions[atom_coordinate + 1];
    const double atom_z = batch.qm_positions[atom_coordinate + 2];
    const double shell_hardness = batch.shell_hardness[shell];
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t point = point_begin + lane; point < point_end; point += kWarpSize) {
      const std::int64_t point_coordinate = point * 3;
      const double dx = atom_x - batch.point_positions[point_coordinate];
      const double dy = atom_y - batch.point_positions[point_coordinate + 1];
      const double dz = atom_z - batch.point_positions[point_coordinate + 2];
      const double inverse_average_hardness =
          2.0 / (shell_hardness + batch.point_hardnesses[point]);
      double inv_distance = 0.0;
      if (!softened_inverse_distance(dx, dy, dz, inverse_average_hardness, &inv_distance)) {
        lane_ok = false;
        break;
      }
      const double contribution = batch.point_charges[point] * inv_distance;
      const double updated_potential = lane_potential + contribution;
      if (!isfinite(contribution) || !isfinite(updated_potential)) {
        lane_ok = false;
        break;
      }
      lane_potential = updated_potential;
    }
    double potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &potential);
    if (lane == 0) {
      if (!sum_ok) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        shell_potentials[shell] = potential;
      }
    }
  }
}

__global__ void external_point_charge_energy_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                    const double* shell_charges,
                                                    const double* shell_potentials,
                                                    double* energies, std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  __shared__ double energy_sums[kThreadsPerBlock];
  load_and_validate_ranges(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }

  double local_energy = 0.0;
  for (std::int64_t shell = ranges.shell_begin + threadIdx.x; shell < ranges.shell_end;
       shell += blockDim.x) {
    const double charge = shell_charges[shell];
    const double potential = shell_potentials[shell];
    if (!isfinite(charge) || !isfinite(potential)) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfiniteShellValue);
      atomicExch(&valid, 0);
    } else {
      const double contribution = charge * potential;
      const double updated_energy = local_energy + contribution;
      if (!isfinite(contribution) || !isfinite(updated_energy)) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
        atomicExch(&valid, 0);
      } else {
        local_energy = updated_energy;
      }
    }
  }
  energy_sums[threadIdx.x] = local_energy;
  __syncthreads();
  if (valid == 0) {
    return;
  }

  for (int stride = kThreadsPerBlock / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      const double combined = energy_sums[threadIdx.x] + energy_sums[threadIdx.x + stride];
      if (!isfinite(combined)) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
        atomicExch(&valid, 0);
      } else {
        energy_sums[threadIdx.x] = combined;
      }
    }
    __syncthreads();
    if (valid == 0) {
      return;
    }
  }
  if (threadIdx.x == 0) {
    /* One block owns each system, so the final checked accumulation is race-free. */
    const double current_energy = energies[system];
    const double updated_energy = current_energy + energy_sums[0];
    if (!isfinite(current_energy) || !isfinite(updated_energy)) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
    } else {
      energies[system] = updated_energy;
    }
  }
}

__device__ void record_pc_scc_plan_error(std::uint32_t* plan_error,
                                         Gfn2ExternalPointChargeDeviceError error) {
  atomicCAS(plan_error, static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ void record_pc_scc_system_error(std::uint32_t* system_errors, std::int64_t system,
                                           Gfn2ExternalPointChargeDeviceError error) {
  atomicCAS(system_errors + system,
            static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess),
            static_cast<std::uint32_t>(error));
}

__device__ bool pc_scc_member_is_active(const Gfn2SccIterationDeviceActivity& activity,
                                        const std::uint32_t* system_errors,
                                        const std::uint32_t* plan_error, std::int64_t system) {
  if (atomicAdd(const_cast<std::uint32_t*>(activity.sequence_active), 0u) != 1u ||
      activity.active_mask[system] != 1u) {
    return false;
  }
  return atomicAdd(const_cast<std::uint32_t*>(plan_error), 0u) == 0u &&
         atomicAdd(const_cast<std::uint32_t*>(system_errors) + system, 0u) == 0u;
}

__global__ void pc_scc_plan_preflight_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                             Gfn2ExternalPointChargeDeviceCache cache,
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
      (batch.plan_token == 0u || cache.plan_token != batch.plan_token ||
       geometry_generation == 0u || cache.geometry_generation != geometry_generation)) {
    record_pc_scc_plan_error(plan_error, Gfn2ExternalPointChargeDeviceError::kCacheMismatch);
  }
  __syncthreads();
  if (atomicAdd(plan_error, 0u) != 0u) {
    return;
  }
  for (std::int64_t system = threadIdx.x; system < batch.batch_size; system += blockDim.x) {
    if (activity.active_mask[system] != 1u) {
      continue;
    }
    const std::int64_t atom_begin = batch.atom_offsets[system];
    const std::int64_t atom_end = batch.atom_offsets[system + 1];
    const std::int64_t shell_begin = batch.batch_shell_offsets[system];
    const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
    const std::int64_t point_begin = batch.point_charge_offsets[system];
    const std::int64_t point_end = batch.point_charge_offsets[system + 1];
    bool valid = atom_begin >= 0 && atom_begin <= atom_end && atom_end <= batch.total_atoms &&
                 shell_begin >= 0 && shell_begin <= shell_end && shell_end <= batch.total_shells &&
                 point_begin >= 0 && point_begin <= point_end &&
                 point_end <= batch.total_point_charges;
    if (valid && system == 0) {
      valid = atom_begin == 0 && shell_begin == 0 && point_begin == 0;
    }
    if (valid && system + 1 == batch.batch_size) {
      valid = atom_end == batch.total_atoms && shell_end == batch.total_shells &&
              point_end == batch.total_point_charges;
    }
    if (!valid) {
      record_pc_scc_plan_error(plan_error, Gfn2ExternalPointChargeDeviceError::kInvalidOffsets);
    }
  }
}

__global__ void pc_scc_potential_validate_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                 Gfn2SccIterationDeviceActivity activity,
                                                 std::uint32_t* system_errors,
                                                 const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  if (threadIdx.x == 0) {
    active = pc_scc_member_is_active(activity, system_errors, plan_error, system) ? 1 : 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t atom_begin = batch.atom_offsets[system];
  const std::int64_t atom_end = batch.atom_offsets[system + 1];
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  for (std::int64_t shell = shell_begin + threadIdx.x; shell < shell_end; shell += blockDim.x) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const double hardness = batch.shell_hardness[shell];
    if (atom < atom_begin || atom >= atom_end || !(hardness > 0.0) || !isfinite(hardness)) {
      record_pc_scc_system_error(system_errors, system,
                                 Gfn2ExternalPointChargeDeviceError::kInvalidShellMetadata);
    }
  }
  for (std::int64_t atom = atom_begin + threadIdx.x; atom < atom_end; atom += blockDim.x) {
    const std::int64_t coordinate = atom * 3;
    if (!isfinite(batch.qm_positions[coordinate]) ||
        !isfinite(batch.qm_positions[coordinate + 1]) ||
        !isfinite(batch.qm_positions[coordinate + 2])) {
      record_pc_scc_system_error(system_errors, system,
                                 Gfn2ExternalPointChargeDeviceError::kNonfiniteQmPosition);
    }
  }
  for (std::int64_t point = point_begin + threadIdx.x; point < point_end; point += blockDim.x) {
    const std::int64_t coordinate = point * 3;
    const double hardness = batch.point_hardnesses[point];
    if (!isfinite(batch.point_positions[coordinate]) ||
        !isfinite(batch.point_positions[coordinate + 1]) ||
        !isfinite(batch.point_positions[coordinate + 2]) || !isfinite(batch.point_charges[point]) ||
        !(hardness > 0.0) || !isfinite(hardness)) {
      record_pc_scc_system_error(system_errors, system,
                                 Gfn2ExternalPointChargeDeviceError::kInvalidPointChargeInput);
    }
  }
}

__global__ void pc_scc_potential_compute_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                Gfn2SccIterationDeviceActivity activity,
                                                double* shell_scratch, std::uint32_t* system_errors,
                                                const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  if (threadIdx.x == 0) {
    active = pc_scc_member_is_active(activity, system_errors, plan_error, system) ? 1 : 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t shell = shell_begin + warp_id; shell < shell_end; shell += warp_stride) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const std::int64_t atom_coordinate = atom * 3;
    const double atom_x = batch.qm_positions[atom_coordinate];
    const double atom_y = batch.qm_positions[atom_coordinate + 1];
    const double atom_z = batch.qm_positions[atom_coordinate + 2];
    const double shell_hardness = batch.shell_hardness[shell];
    double lane_potential = 0.0;
    bool lane_ok = true;
    for (std::int64_t point = point_begin + lane; point < point_end; point += kWarpSize) {
      const std::int64_t point_coordinate = point * 3;
      const double dx = atom_x - batch.point_positions[point_coordinate];
      const double dy = atom_y - batch.point_positions[point_coordinate + 1];
      const double dz = atom_z - batch.point_positions[point_coordinate + 2];
      const double inverse_average_hardness =
          2.0 / (shell_hardness + batch.point_hardnesses[point]);
      double inv_distance = 0.0;
      if (!softened_inverse_distance(dx, dy, dz, inverse_average_hardness, &inv_distance)) {
        lane_ok = false;
        break;
      }
      const double contribution = batch.point_charges[point] * inv_distance;
      const double updated = lane_potential + contribution;
      if (!isfinite(contribution) || !isfinite(updated)) {
        lane_ok = false;
        break;
      }
      lane_potential = updated;
    }
    double potential = 0.0;
    const bool sum_ok = warp_reduce_checked_sum(lane_potential, lane_ok, &potential);
    if (lane == 0) {
      if (!sum_ok) {
        record_pc_scc_system_error(system_errors, system,
                                   Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        shell_scratch[shell] = potential;
      }
    }
  }
}

__global__ void pc_scc_potential_publish_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                Gfn2SccIterationDeviceActivity activity,
                                                const double* shell_scratch, double* shell_cache,
                                                const std::uint32_t* system_errors,
                                                const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  if (!pc_scc_member_is_active(activity, system_errors, plan_error, system)) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  for (std::int64_t shell = shell_begin + threadIdx.x; shell < shell_end; shell += blockDim.x) {
    shell_cache[shell] = shell_scratch[shell];
  }
}

__global__ void pc_scc_energy_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                     Gfn2SccIterationDeviceActivity activity,
                                     const double* shell_charges, const double* shell_potentials,
                                     double* component_energies, std::uint32_t* system_errors,
                                     const std::uint32_t* plan_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  __shared__ double warp_sums[kWarpsPerBlock];
  __shared__ int failure_code;
  if (threadIdx.x == 0) {
    active = pc_scc_member_is_active(activity, system_errors, plan_error, system) ? 1 : 0;
    failure_code = 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  double local_energy = 0.0;
  bool lane_ok = true;
  for (std::int64_t shell = shell_begin + threadIdx.x; shell < shell_end; shell += blockDim.x) {
    const double charge = shell_charges[shell];
    const double potential = shell_potentials[shell];
    if (!isfinite(charge) || !isfinite(potential)) {
      atomicCAS(&failure_code, 0,
                static_cast<int>(Gfn2ExternalPointChargeDeviceError::kNonfiniteShellValue));
      lane_ok = false;
      break;
    }
    const double updated = fma(charge, potential, local_energy);
    if (!isfinite(updated)) {
      atomicCAS(&failure_code, 0,
                static_cast<int>(Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic));
      lane_ok = false;
      break;
    }
    local_energy = updated;
  }
  double warp_total = 0.0;
  const bool warp_ok = warp_reduce_checked_sum(local_energy, lane_ok, &warp_total);
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  if (lane == 0) {
    if (!warp_ok) {
      atomicCAS(&failure_code, 0,
                static_cast<int>(Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic));
    }
    warp_sums[warp_id] = warp_total;
  }
  __syncthreads();
  if (threadIdx.x != 0) {
    return;
  }
  double total = 0.0;
  for (int w = 0; w < kWarpsPerBlock && failure_code == 0; ++w) {
    const double updated = total + warp_sums[w];
    if (!isfinite(updated)) {
      atomicCAS(&failure_code, 0,
                static_cast<int>(Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic));
    } else {
      total = updated;
    }
  }
  if (failure_code != 0) {
    record_pc_scc_system_error(system_errors, system,
                               static_cast<Gfn2ExternalPointChargeDeviceError>(failure_code));
    return;
  }
  component_energies[system] = total;
}

struct PointChargePairForce {
  double x;
  double y;
  double z;
};

/*
 * Evaluate one softened shell/point pair once so the legacy and gated force
 * paths cannot drift in sign, screening, or coincident-coordinate behavior.
 */
__device__ bool evaluate_point_charge_pair_force(double atom_x, double atom_y, double atom_z,
                                                 double point_x, double point_y, double point_z,
                                                 double shell_hardness, double point_hardness,
                                                 double shell_charge, double point_charge,
                                                 PointChargePairForce* force) {
  const double dx = atom_x - point_x;
  const double dy = atom_y - point_y;
  const double dz = atom_z - point_z;
  if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) {
    return false;
  }
  if (dx == 0.0 && dy == 0.0 && dz == 0.0) {
    *force = {0.0, 0.0, 0.0};
    return true;
  }
  const double inverse_average_hardness = 2.0 / (shell_hardness + point_hardness);
  double inverse_distance = 0.0;
  return softened_inverse_distance(dx, dy, dz, inverse_average_hardness, &inverse_distance) &&
         generativeqc::xtb::generated::evaluate_gfn2_external_point_charge_force(
             inverse_distance, shell_charge, point_charge, dx, dy, dz, force->x, force->y,
             force->z);
}

__global__ void external_point_charge_force_validate_kernel(
    Gfn2ExternalPointChargeDeviceBatch batch, const double* shell_charges,
    std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int valid;
  load_and_validate_ranges(batch, system, &ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }
  validate_geometry(batch, ranges, &valid, device_error);
  if (valid == 0) {
    return;
  }
  for (std::int64_t shell = ranges.shell_begin + threadIdx.x; shell < ranges.shell_end;
       shell += blockDim.x) {
    if (!isfinite(shell_charges[shell])) {
      record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfiniteShellValue);
    }
  }
}

__global__ void external_point_charge_qm_force_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                      const double* shell_charges,
                                                      double* qm_forces,
                                                      std::uint32_t* device_error) {
  if (atomicAdd(device_error, 0u) !=
      static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess)) {
    return;
  }
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t shell = shell_begin + warp_id; shell < shell_end; shell += warp_stride) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const std::int64_t atom_coordinate = atom * 3;
    const double atom_x = batch.qm_positions[atom_coordinate];
    const double atom_y = batch.qm_positions[atom_coordinate + 1];
    const double atom_z = batch.qm_positions[atom_coordinate + 2];
    const double shell_hardness = batch.shell_hardness[shell];
    const double shell_charge = shell_charges[shell];
    double lane_fx = 0.0;
    double lane_fy = 0.0;
    double lane_fz = 0.0;
    bool lane_ok = true;

    for (std::int64_t point = point_begin + lane; point < point_end; point += kWarpSize) {
      const std::int64_t point_coordinate = point * 3;
      PointChargePairForce force{};
      if (!evaluate_point_charge_pair_force(
              atom_x, atom_y, atom_z, batch.point_positions[point_coordinate],
              batch.point_positions[point_coordinate + 1],
              batch.point_positions[point_coordinate + 2], shell_hardness,
              batch.point_hardnesses[point], shell_charge, batch.point_charges[point], &force)) {
        lane_ok = false;
        break;
      }
      const double nx = lane_fx + force.x;
      const double ny = lane_fy + force.y;
      const double nz = lane_fz + force.z;
      if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
        lane_ok = false;
        break;
      }
      lane_fx = nx;
      lane_fy = ny;
      lane_fz = nz;
    }

    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    const bool ok_x = warp_reduce_checked_sum(lane_fx, lane_ok, &fx);
    const bool ok_y = warp_reduce_checked_sum(lane_fy, lane_ok, &fy);
    const bool ok_z = warp_reduce_checked_sum(lane_fz, lane_ok, &fz);
    if (lane == 0) {
      if (!ok_x || !ok_y || !ok_z) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        (void)(checked_atomic_add(&qm_forces[atom_coordinate], fx, device_error) &&
               checked_atomic_add(&qm_forces[atom_coordinate + 1], fy, device_error) &&
               checked_atomic_add(&qm_forces[atom_coordinate + 2], fz, device_error));
      }
    }
  }
}

/* Owner-computes point-charge force pass: each thread owns one MM point charge
 * and sweeps QM shells tiled in shared memory, eliminating all global FP64
 * atomics on point_forces. */
__global__ void external_point_charge_point_force_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                                         const double* shell_charges,
                                                         double* point_forces,
                                                         std::uint32_t* device_error) {
  if (atomicAdd(device_error, 0u) !=
      static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess)) {
    return;
  }
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  const std::int64_t point_count = point_end - point_begin;
  const std::int64_t tid =
      static_cast<std::int64_t>(blockIdx.y) * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.y) * static_cast<std::int64_t>(blockDim.x);

  __shared__ double sh_x[kShellTileSize];
  __shared__ double sh_y[kShellTileSize];
  __shared__ double sh_z[kShellTileSize];
  __shared__ double sh_h[kShellTileSize];
  __shared__ double sh_q[kShellTileSize];

  for (std::int64_t base = static_cast<std::int64_t>(blockIdx.y) * blockDim.x; base < point_count;
       base += stride) {
    const std::int64_t local_point = base + threadIdx.x;
    const bool has_point = local_point < point_count;
    const std::int64_t point = point_begin + local_point;
    double px = 0.0;
    double py = 0.0;
    double pz = 0.0;
    double ph = 1.0;
    double pq = 0.0;
    if (has_point) {
      const std::int64_t pc = point * 3;
      px = batch.point_positions[pc];
      py = batch.point_positions[pc + 1];
      pz = batch.point_positions[pc + 2];
      ph = batch.point_hardnesses[point];
      pq = batch.point_charges[point];
    }
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    bool finite_ok = true;

    for (std::int64_t tile = shell_begin; tile < shell_end; tile += kShellTileSize) {
      const std::int64_t tile_len =
          (shell_end - tile) < kShellTileSize ? (shell_end - tile) : kShellTileSize;
      if (threadIdx.x < tile_len) {
        const std::int64_t s = tile + threadIdx.x;
        const std::int64_t ac = batch.shell_to_atom[s] * 3;
        sh_x[threadIdx.x] = batch.qm_positions[ac];
        sh_y[threadIdx.x] = batch.qm_positions[ac + 1];
        sh_z[threadIdx.x] = batch.qm_positions[ac + 2];
        sh_h[threadIdx.x] = batch.shell_hardness[s];
        sh_q[threadIdx.x] = shell_charges[s];
      }
      __syncthreads();
      if (has_point && finite_ok) {
        for (std::int64_t k = 0; k < tile_len; ++k) {
          PointChargePairForce force{};
          if (!evaluate_point_charge_pair_force(sh_x[k], sh_y[k], sh_z[k], px, py, pz, sh_h[k], ph,
                                                sh_q[k], pq, &force)) {
            finite_ok = false;
            break;
          }
          const double nx = fx - force.x;
          const double ny = fy - force.y;
          const double nz = fz - force.z;
          if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
            finite_ok = false;
            break;
          }
          fx = nx;
          fy = ny;
          fz = nz;
        }
      }
      __syncthreads();
    }

    if (has_point) {
      if (!finite_ok) {
        record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        const std::int64_t pc = point * 3;
        const double ux = point_forces[pc] + fx;
        const double uy = point_forces[pc + 1] + fy;
        const double uz = point_forces[pc + 2] + fz;
        if (!isfinite(point_forces[pc]) || !isfinite(point_forces[pc + 1]) ||
            !isfinite(point_forces[pc + 2]) || !isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
          record_error(device_error, Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
        } else {
          point_forces[pc] = ux;
          point_forces[pc + 1] = uy;
          point_forces[pc + 2] = uz;
        }
      }
    }
  }
  (void)tid;
}

__global__ void capture_pc_force_sequence_kernel(
    const std::uint32_t* device_error, Gfn2ExternalPointChargeForceDeviceWorkspace workspace) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *workspace.sequence_active =
        atomicAdd(const_cast<std::uint32_t*>(device_error), 0u) ==
                static_cast<std::uint32_t>(Gfn2ExternalPointChargeDeviceError::kSuccess)
            ? 1u
            : 0u;
  }
}

__device__ bool pc_force_sequence_is_active(
    const Gfn2ExternalPointChargeForceDeviceWorkspace& workspace) {
  return atomicAdd(workspace.sequence_active, 0u) == 1u;
}

__device__ void record_pc_force_system_error(std::uint32_t* system_errors, std::int64_t system,
                                             std::uint32_t* device_error,
                                             Gfn2ExternalPointChargeDeviceError error) {
  record_pc_scc_system_error(system_errors, system, error);
  record_error(device_error, error);
}

/* Status is intentionally not read for an unrequested member. */
__device__ bool load_pc_force_gate(const Gfn2ForceDeviceActivity& activity, std::int64_t system,
                                   int* selected, std::uint32_t* system_errors,
                                   std::uint32_t* device_error) {
  if (threadIdx.x == 0) {
    *selected = 0;
    const std::uint8_t requested = activity.requested_mask[system];
    if (requested > 1u) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kInvalidForceRequest);
    } else if (requested == 1u &&
               activity.system_statuses[system] == GENERATIVEQC_XTB_STATUS_SUCCESS) {
      *selected = 1;
    }
  }
  __syncthreads();
  return *selected != 0 && atomicAdd(system_errors + system, 0u) == 0u;
}

__global__ void pc_gated_force_validate_kernel(
    Gfn2ExternalPointChargeDeviceBatch batch, Gfn2ForceDeviceActivity activity,
    const double* shell_charges, double* qm_forces, double* point_forces,
    Gfn2ExternalPointChargeForceDeviceWorkspace workspace, std::uint32_t* system_errors,
    std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ SystemRanges ranges;
  __shared__ int selected;
  __shared__ int valid;
  if (!pc_force_sequence_is_active(workspace) ||
      !load_pc_force_gate(activity, system, &selected, system_errors, device_error)) {
    return;
  }
  if (threadIdx.x == 0) {
    ranges.atom_begin = batch.atom_offsets[system];
    ranges.atom_end = batch.atom_offsets[system + 1];
    ranges.shell_begin = batch.batch_shell_offsets[system];
    ranges.shell_end = batch.batch_shell_offsets[system + 1];
    ranges.point_begin = batch.point_charge_offsets[system];
    ranges.point_end = batch.point_charge_offsets[system + 1];
    valid =
        ranges.atom_begin >= 0 && ranges.atom_begin <= ranges.atom_end &&
                ranges.atom_end <= batch.total_atoms && ranges.shell_begin >= 0 &&
                ranges.shell_begin <= ranges.shell_end && ranges.shell_end <= batch.total_shells &&
                ranges.point_begin >= 0 && ranges.point_begin <= ranges.point_end &&
                ranges.point_end <= batch.total_point_charges &&
                (system != 0 ||
                 (ranges.atom_begin == 0 && ranges.shell_begin == 0 && ranges.point_begin == 0)) &&
                (system + 1 != batch.batch_size ||
                 (ranges.atom_end == batch.total_atoms && ranges.shell_end == batch.total_shells &&
                  ranges.point_end == batch.total_point_charges))
            ? 1
            : 0;
    if (valid == 0) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kInvalidOffsets);
    }
  }
  __syncthreads();
  if (valid == 0) {
    return;
  }

  if (qm_forces != nullptr) {
    for (std::int64_t coordinate = ranges.atom_begin * 3 + threadIdx.x;
         coordinate < ranges.atom_end * 3; coordinate += blockDim.x) {
      workspace.qm_scratch[coordinate] = 0.0;
    }
  }
  if (point_forces != nullptr) {
    for (std::int64_t coordinate = ranges.point_begin * 3 + threadIdx.x;
         coordinate < ranges.point_end * 3; coordinate += blockDim.x) {
      workspace.point_scratch[coordinate] = 0.0;
    }
  }
  for (std::int64_t atom = ranges.atom_begin + threadIdx.x; atom < ranges.atom_end;
       atom += blockDim.x) {
    const std::int64_t coordinate = atom * 3;
    if (!isfinite(batch.qm_positions[coordinate]) ||
        !isfinite(batch.qm_positions[coordinate + 1]) ||
        !isfinite(batch.qm_positions[coordinate + 2])) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kNonfiniteQmPosition);
    }
  }
  for (std::int64_t point = ranges.point_begin + threadIdx.x; point < ranges.point_end;
       point += blockDim.x) {
    const std::int64_t coordinate = point * 3;
    const double hardness = batch.point_hardnesses[point];
    if (!isfinite(batch.point_positions[coordinate]) ||
        !isfinite(batch.point_positions[coordinate + 1]) ||
        !isfinite(batch.point_positions[coordinate + 2]) || !isfinite(batch.point_charges[point]) ||
        !(hardness > 0.0) || !isfinite(hardness)) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kInvalidPointChargeInput);
    }
  }
  for (std::int64_t shell = ranges.shell_begin + threadIdx.x; shell < ranges.shell_end;
       shell += blockDim.x) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const double hardness = batch.shell_hardness[shell];
    if (atom < ranges.atom_begin || atom >= ranges.atom_end || !(hardness > 0.0) ||
        !isfinite(hardness)) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kInvalidShellMetadata);
    } else if (!isfinite(shell_charges[shell])) {
      record_pc_force_system_error(system_errors, system, device_error,
                                   Gfn2ExternalPointChargeDeviceError::kNonfiniteShellValue);
    }
  }
}

__global__ void pc_gated_qm_force_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                         Gfn2ForceDeviceActivity activity,
                                         const double* shell_charges,
                                         Gfn2ExternalPointChargeForceDeviceWorkspace workspace,
                                         std::uint32_t* system_errors,
                                         std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  if (threadIdx.x == 0) {
    active = (pc_force_sequence_is_active(workspace) && activity.requested_mask[system] == 1u &&
              activity.system_statuses[system] == GENERATIVEQC_XTB_STATUS_SUCCESS &&
              atomicAdd(system_errors + system, 0u) == 0u)
                 ? 1
                 : 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const std::int64_t warp_id =
      static_cast<std::int64_t>(blockIdx.y) * kWarpsPerBlock + (threadIdx.x >> 5);
  const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.y) * kWarpsPerBlock;

  for (std::int64_t shell = shell_begin + warp_id; shell < shell_end; shell += warp_stride) {
    const std::int64_t atom = batch.shell_to_atom[shell];
    const std::int64_t atom_coordinate = atom * 3;
    const double atom_x = batch.qm_positions[atom_coordinate];
    const double atom_y = batch.qm_positions[atom_coordinate + 1];
    const double atom_z = batch.qm_positions[atom_coordinate + 2];
    const double shell_hardness = batch.shell_hardness[shell];
    const double shell_charge = shell_charges[shell];
    double lane_fx = 0.0;
    double lane_fy = 0.0;
    double lane_fz = 0.0;
    bool lane_ok = true;
    for (std::int64_t point = point_begin + lane; point < point_end; point += kWarpSize) {
      const std::int64_t point_coordinate = point * 3;
      PointChargePairForce force{};
      if (!evaluate_point_charge_pair_force(
              atom_x, atom_y, atom_z, batch.point_positions[point_coordinate],
              batch.point_positions[point_coordinate + 1],
              batch.point_positions[point_coordinate + 2], shell_hardness,
              batch.point_hardnesses[point], shell_charge, batch.point_charges[point], &force)) {
        lane_ok = false;
        break;
      }
      lane_fx += force.x;
      lane_fy += force.y;
      lane_fz += force.z;
      if (!isfinite(lane_fx) || !isfinite(lane_fy) || !isfinite(lane_fz)) {
        lane_ok = false;
        break;
      }
    }
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    const bool ok_x = warp_reduce_checked_sum(lane_fx, lane_ok, &fx);
    const bool ok_y = warp_reduce_checked_sum(lane_fy, lane_ok, &fy);
    const bool ok_z = warp_reduce_checked_sum(lane_fz, lane_ok, &fz);
    if (lane == 0) {
      if (!ok_x || !ok_y || !ok_z) {
        record_pc_force_system_error(system_errors, system, device_error,
                                     Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        atomic_add_fp64(&workspace.qm_scratch[atom_coordinate], fx);
        atomic_add_fp64(&workspace.qm_scratch[atom_coordinate + 1], fy);
        atomic_add_fp64(&workspace.qm_scratch[atom_coordinate + 2], fz);
      }
    }
  }
}

__global__ void pc_gated_point_force_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                            Gfn2ForceDeviceActivity activity,
                                            const double* shell_charges,
                                            Gfn2ExternalPointChargeForceDeviceWorkspace workspace,
                                            std::uint32_t* system_errors,
                                            std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  if (threadIdx.x == 0) {
    active = (pc_force_sequence_is_active(workspace) && activity.requested_mask[system] == 1u &&
              activity.system_statuses[system] == GENERATIVEQC_XTB_STATUS_SUCCESS &&
              atomicAdd(system_errors + system, 0u) == 0u)
                 ? 1
                 : 0;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t shell_begin = batch.batch_shell_offsets[system];
  const std::int64_t shell_end = batch.batch_shell_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];
  const std::int64_t point_count = point_end - point_begin;
  const std::int64_t stride =
      static_cast<std::int64_t>(gridDim.y) * static_cast<std::int64_t>(blockDim.x);

  __shared__ double sh_x[kShellTileSize];
  __shared__ double sh_y[kShellTileSize];
  __shared__ double sh_z[kShellTileSize];
  __shared__ double sh_h[kShellTileSize];
  __shared__ double sh_q[kShellTileSize];

  for (std::int64_t base = static_cast<std::int64_t>(blockIdx.y) * blockDim.x; base < point_count;
       base += stride) {
    const std::int64_t local_point = base + threadIdx.x;
    const bool has_point = local_point < point_count;
    const std::int64_t point = point_begin + local_point;
    double px = 0.0;
    double py = 0.0;
    double pz = 0.0;
    double ph = 1.0;
    double pq = 0.0;
    if (has_point) {
      const std::int64_t pc = point * 3;
      px = batch.point_positions[pc];
      py = batch.point_positions[pc + 1];
      pz = batch.point_positions[pc + 2];
      ph = batch.point_hardnesses[point];
      pq = batch.point_charges[point];
    }
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    bool finite_ok = true;

    for (std::int64_t tile = shell_begin; tile < shell_end; tile += kShellTileSize) {
      const std::int64_t tile_len =
          (shell_end - tile) < kShellTileSize ? (shell_end - tile) : kShellTileSize;
      if (threadIdx.x < tile_len) {
        const std::int64_t s = tile + threadIdx.x;
        const std::int64_t ac = batch.shell_to_atom[s] * 3;
        sh_x[threadIdx.x] = batch.qm_positions[ac];
        sh_y[threadIdx.x] = batch.qm_positions[ac + 1];
        sh_z[threadIdx.x] = batch.qm_positions[ac + 2];
        sh_h[threadIdx.x] = batch.shell_hardness[s];
        sh_q[threadIdx.x] = shell_charges[s];
      }
      __syncthreads();
      if (has_point && finite_ok) {
        for (std::int64_t k = 0; k < tile_len; ++k) {
          PointChargePairForce force{};
          if (!evaluate_point_charge_pair_force(sh_x[k], sh_y[k], sh_z[k], px, py, pz, sh_h[k], ph,
                                                sh_q[k], pq, &force)) {
            finite_ok = false;
            break;
          }
          fx -= force.x;
          fy -= force.y;
          fz -= force.z;
          if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
            finite_ok = false;
            break;
          }
        }
      }
      __syncthreads();
    }

    if (has_point) {
      if (!finite_ok) {
        record_pc_force_system_error(system_errors, system, device_error,
                                     Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
      } else {
        const std::int64_t pc = point * 3;
        workspace.point_scratch[pc] = fx;
        workspace.point_scratch[pc + 1] = fy;
        workspace.point_scratch[pc + 2] = fz;
      }
    }
  }
}

__global__ void pc_gated_force_publish_kernel(Gfn2ExternalPointChargeDeviceBatch batch,
                                              Gfn2ForceDeviceActivity activity, double* qm_forces,
                                              double* point_forces,
                                              Gfn2ExternalPointChargeForceDeviceWorkspace workspace,
                                              std::uint32_t* system_errors,
                                              std::uint32_t* device_error) {
  const std::int64_t system = static_cast<std::int64_t>(blockIdx.x);
  __shared__ int active;
  __shared__ int valid;
  if (threadIdx.x == 0) {
    active = (pc_force_sequence_is_active(workspace) && activity.requested_mask[system] == 1u &&
              activity.system_statuses[system] == GENERATIVEQC_XTB_STATUS_SUCCESS &&
              atomicAdd(system_errors + system, 0u) == 0u)
                 ? 1
                 : 0;
    valid = 1;
  }
  __syncthreads();
  if (active == 0) {
    return;
  }
  const std::int64_t atom_begin = batch.atom_offsets[system];
  const std::int64_t atom_end = batch.atom_offsets[system + 1];
  const std::int64_t point_begin = batch.point_charge_offsets[system];
  const std::int64_t point_end = batch.point_charge_offsets[system + 1];

  if (qm_forces != nullptr) {
    for (std::int64_t coordinate = atom_begin * 3 + threadIdx.x; coordinate < atom_end * 3;
         coordinate += blockDim.x) {
      const double current = qm_forces[coordinate];
      const double increment = workspace.qm_scratch[coordinate];
      if (!isfinite(current) || !isfinite(increment) || !isfinite(current + increment)) {
        record_pc_force_system_error(system_errors, system, device_error,
                                     Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
        atomicExch(&valid, 0);
      }
    }
  }
  if (point_forces != nullptr) {
    for (std::int64_t coordinate = point_begin * 3 + threadIdx.x; coordinate < point_end * 3;
         coordinate += blockDim.x) {
      const double current = point_forces[coordinate];
      const double increment = workspace.point_scratch[coordinate];
      if (!isfinite(current) || !isfinite(increment) || !isfinite(current + increment)) {
        record_pc_force_system_error(system_errors, system, device_error,
                                     Gfn2ExternalPointChargeDeviceError::kNonfinitePairArithmetic);
        atomicExch(&valid, 0);
      }
    }
  }
  __syncthreads();
  if (valid == 0 || atomicAdd(system_errors + system, 0u) != 0u) {
    return;
  }

  if (qm_forces != nullptr) {
    for (std::int64_t coordinate = atom_begin * 3 + threadIdx.x; coordinate < atom_end * 3;
         coordinate += blockDim.x) {
      qm_forces[coordinate] += workspace.qm_scratch[coordinate];
    }
  }
  if (point_forces != nullptr) {
    for (std::int64_t coordinate = point_begin * 3 + threadIdx.x; coordinate < point_end * 3;
         coordinate += blockDim.x) {
      point_forces[coordinate] += workspace.point_scratch[coordinate];
    }
  }
}

cudaError_t validate_common_launcher_arguments(const Gfn2ExternalPointChargeDeviceBatch& batch,
                                               std::uint32_t* device_error) noexcept {
  if (batch.batch_size <= 0 || batch.total_atoms <= 0 || batch.total_shells <= 0 ||
      batch.total_point_charges < 0 || batch.atom_offsets == nullptr ||
      batch.batch_shell_offsets == nullptr || batch.point_charge_offsets == nullptr ||
      batch.shell_to_atom == nullptr || batch.shell_hardness == nullptr ||
      device_error == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (static_cast<std::uint64_t>(batch.batch_size) >
      static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return cudaErrorInvalidConfiguration;
  }
  if (batch.total_atoms > std::numeric_limits<std::int64_t>::max() / 3 ||
      batch.total_point_charges > std::numeric_limits<std::int64_t>::max() / 3) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

bool count_bytes(std::int64_t count, std::size_t element_size, std::size_t* bytes) noexcept {
  if (count < 0 ||
      static_cast<std::uint64_t>(count) >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / element_size)) {
    return false;
  }
  *bytes = static_cast<std::size_t>(count) * element_size;
  return true;
}

bool ranges_overlap(const void* first, std::size_t first_bytes, const void* second,
                    std::size_t second_bytes) noexcept {
  if (first == nullptr || second == nullptr || first_bytes == 0u || second_bytes == 0u) {
    return false;
  }
  const std::uintptr_t first_begin = reinterpret_cast<std::uintptr_t>(first);
  const std::uintptr_t second_begin = reinterpret_cast<std::uintptr_t>(second);
  if (first_begin > std::numeric_limits<std::uintptr_t>::max() - first_bytes ||
      second_begin > std::numeric_limits<std::uintptr_t>::max() - second_bytes) {
    return true;
  }
  return first_begin < second_begin + second_bytes && second_begin < first_begin + first_bytes;
}

bool is_aligned(const void* pointer, std::size_t alignment) noexcept {
  return pointer != nullptr && reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0u;
}

struct MemoryRange {
  const void* data = nullptr;
  std::size_t bytes = 0u;
};

template <std::size_t N, std::size_t M>
bool ranges_disjoint(const MemoryRange (&first)[N], const MemoryRange (&second)[M]) noexcept {
  for (const MemoryRange& left : first) {
    for (const MemoryRange& right : second) {
      if (ranges_overlap(left.data, left.bytes, right.data, right.bytes)) {
        return false;
      }
    }
  }
  return true;
}

template <std::size_t N>
bool pairwise_disjoint(const MemoryRange (&ranges)[N]) noexcept {
  for (std::size_t first = 0u; first < N; ++first) {
    for (std::size_t second = first + 1u; second < N; ++second) {
      if (ranges_overlap(ranges[first].data, ranges[first].bytes, ranges[second].data,
                         ranges[second].bytes)) {
        return false;
      }
    }
  }
  return true;
}

cudaError_t validate_scc_launcher_arguments(const Gfn2ExternalPointChargeDeviceBatch& batch,
                                            const Gfn2SccIterationDeviceActivity& activity,
                                            const Gfn2ExternalPointChargeDeviceCache& cache,
                                            std::uint32_t* system_errors,
                                            std::uint32_t* plan_error) noexcept {
  cudaError_t status = validate_common_launcher_arguments(batch, plan_error);
  std::size_t system_error_bytes = 0u;
  std::size_t shell_bytes = 0u;
  std::size_t offset_bytes = 0u;
  std::size_t shell_index_bytes = 0u;
  if (status != cudaSuccess || batch.plan_token == 0u || activity.active_mask == nullptr ||
      activity.sequence_active == nullptr || activity.batch_elements != batch.batch_size ||
      activity.sequence_elements != 1 || activity.plan_token != batch.plan_token ||
      cache.shell_potentials == nullptr || cache.shell_elements != batch.total_shells ||
      system_errors == nullptr || !is_aligned(batch.atom_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.batch_shell_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.point_charge_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_to_atom, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_hardness, alignof(double)) ||
      !is_aligned(activity.sequence_active, alignof(std::uint32_t)) ||
      !is_aligned(cache.shell_potentials, alignof(double)) ||
      !is_aligned(system_errors, alignof(std::uint32_t)) ||
      !is_aligned(plan_error, alignof(std::uint32_t)) ||
      !count_bytes(batch.batch_size, sizeof(std::uint32_t), &system_error_bytes) ||
      !count_bytes(batch.total_shells, sizeof(double), &shell_bytes) ||
      !count_bytes(batch.batch_size + 1, sizeof(std::int64_t), &offset_bytes) ||
      !count_bytes(batch.total_shells, sizeof(std::int64_t), &shell_index_bytes)) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange controls[]{{activity.active_mask, static_cast<std::size_t>(batch.batch_size)},
                               {activity.sequence_active, sizeof(*activity.sequence_active)},
                               {system_errors, system_error_bytes},
                               {plan_error, sizeof(*plan_error)}};
  const MemoryRange common_reads[]{
      {batch.atom_offsets, offset_bytes},         {batch.batch_shell_offsets, offset_bytes},
      {batch.point_charge_offsets, offset_bytes}, {batch.shell_to_atom, shell_index_bytes},
      {batch.shell_hardness, shell_bytes},        {cache.shell_potentials, shell_bytes}};
  if (!pairwise_disjoint(controls) || !ranges_disjoint(controls, common_reads)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

cudaError_t validate_gated_force_launcher_arguments(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const Gfn2ForceDeviceActivity& activity,
    const double* shell_charges, double* qm_forces, double* point_forces,
    const Gfn2ExternalPointChargeForceDeviceWorkspace& workspace, std::uint32_t* system_errors,
    std::uint32_t* device_error) noexcept {
  cudaError_t status = validate_common_launcher_arguments(batch, device_error);
  std::size_t offset_bytes = 0u;
  std::size_t shell_index_bytes = 0u;
  std::size_t shell_bytes = 0u;
  std::size_t atom_coordinate_bytes = 0u;
  std::size_t point_coordinate_bytes = 0u;
  std::size_t point_bytes = 0u;
  std::size_t system_error_bytes = 0u;
  if (status != cudaSuccess || batch.plan_token == 0u || batch.qm_positions == nullptr ||
      shell_charges == nullptr || (qm_forces == nullptr && point_forces == nullptr) ||
      activity.requested_mask == nullptr || activity.system_statuses == nullptr ||
      activity.batch_elements != batch.batch_size || activity.plan_token != batch.plan_token ||
      workspace.plan_token != batch.plan_token || workspace.sequence_active == nullptr ||
      workspace.sequence_elements < 1 || system_errors == nullptr ||
      (batch.total_point_charges != 0 &&
       (batch.point_positions == nullptr || batch.point_charges == nullptr ||
        batch.point_hardnesses == nullptr)) ||
      (qm_forces != nullptr &&
       (workspace.qm_scratch == nullptr || workspace.qm_elements < batch.total_atoms * 3)) ||
      (point_forces != nullptr && batch.total_point_charges != 0 &&
       (workspace.point_scratch == nullptr ||
        workspace.point_elements < batch.total_point_charges * 3)) ||
      !is_aligned(batch.atom_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.batch_shell_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.point_charge_offsets, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_to_atom, alignof(std::int64_t)) ||
      !is_aligned(batch.shell_hardness, alignof(double)) ||
      !is_aligned(batch.qm_positions, alignof(double)) ||
      !is_aligned(shell_charges, alignof(double)) ||
      !is_aligned(activity.requested_mask, alignof(std::uint8_t)) ||
      !is_aligned(activity.system_statuses, alignof(generativeqc_xtb_status_t)) ||
      !is_aligned(workspace.sequence_active, alignof(std::uint32_t)) ||
      !is_aligned(system_errors, alignof(std::uint32_t)) ||
      !is_aligned(device_error, alignof(std::uint32_t)) ||
      (batch.total_point_charges != 0 && (!is_aligned(batch.point_positions, alignof(double)) ||
                                          !is_aligned(batch.point_charges, alignof(double)) ||
                                          !is_aligned(batch.point_hardnesses, alignof(double)))) ||
      (qm_forces != nullptr && (!is_aligned(qm_forces, alignof(double)) ||
                                !is_aligned(workspace.qm_scratch, alignof(double)))) ||
      (point_forces != nullptr && (!is_aligned(point_forces, alignof(double)) ||
                                   (batch.total_point_charges != 0 &&
                                    !is_aligned(workspace.point_scratch, alignof(double))))) ||
      !count_bytes(batch.batch_size + 1, sizeof(std::int64_t), &offset_bytes) ||
      !count_bytes(batch.total_shells, sizeof(std::int64_t), &shell_index_bytes) ||
      !count_bytes(batch.total_shells, sizeof(double), &shell_bytes) ||
      !count_bytes(batch.total_atoms * 3, sizeof(double), &atom_coordinate_bytes) ||
      !count_bytes(batch.total_point_charges * 3, sizeof(double), &point_coordinate_bytes) ||
      !count_bytes(batch.total_point_charges, sizeof(double), &point_bytes) ||
      !count_bytes(batch.batch_size, sizeof(std::uint32_t), &system_error_bytes)) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }

  const MemoryRange reads[]{{batch.atom_offsets, offset_bytes},
                            {batch.batch_shell_offsets, offset_bytes},
                            {batch.point_charge_offsets, offset_bytes},
                            {batch.shell_to_atom, shell_index_bytes},
                            {batch.shell_hardness, shell_bytes},
                            {batch.qm_positions, atom_coordinate_bytes},
                            {batch.point_positions, point_coordinate_bytes},
                            {batch.point_charges, point_bytes},
                            {batch.point_hardnesses, point_bytes},
                            {shell_charges, shell_bytes},
                            {activity.requested_mask, static_cast<std::size_t>(batch.batch_size)},
                            {activity.system_statuses, system_error_bytes}};
  const MemoryRange writes[]{
      {qm_forces, qm_forces == nullptr ? 0u : atom_coordinate_bytes},
      {point_forces, point_forces == nullptr ? 0u : point_coordinate_bytes},
      {workspace.qm_scratch, qm_forces == nullptr ? 0u : atom_coordinate_bytes},
      {workspace.point_scratch, point_forces == nullptr ? 0u : point_coordinate_bytes},
      {workspace.sequence_active, sizeof(*workspace.sequence_active)},
      {system_errors, system_error_bytes},
      {device_error, sizeof(*device_error)}};
  if (!pairwise_disjoint(writes) || !ranges_disjoint(reads, writes)) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

}  // namespace

cudaError_t reset_gfn2_external_point_charge_device_error_cuda(std::uint32_t* device_error,
                                                               cudaStream_t stream) noexcept {
  if (device_error == nullptr) {
    return cudaErrorInvalidValue;
  }
  return cudaMemsetAsync(device_error, 0, sizeof(*device_error), stream);
}

cudaError_t reset_gfn2_external_point_charge_scc_errors_cuda(std::int64_t batch_size,
                                                             std::uint32_t* system_errors,
                                                             std::uint32_t* plan_error,
                                                             cudaStream_t stream) noexcept {
  std::size_t system_error_bytes = 0u;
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

cudaError_t reset_gfn2_external_point_charge_force_errors_cuda(std::int64_t batch_size,
                                                               std::uint32_t* system_errors,
                                                               std::uint32_t* device_error,
                                                               cudaStream_t stream) noexcept {
  return reset_gfn2_external_point_charge_scc_errors_cuda(batch_size, system_errors, device_error,
                                                          stream);
}

cudaError_t evaluate_gfn2_external_point_charge_potential_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, double* shell_potentials,
    std::uint32_t* device_error, cudaStream_t stream) noexcept {
  cudaError_t status = validate_common_launcher_arguments(batch, device_error);
  if (status != cudaSuccess || batch.qm_positions == nullptr || shell_potentials == nullptr ||
      (batch.total_point_charges != 0 &&
       (batch.point_positions == nullptr || batch.point_charges == nullptr ||
        batch.point_hardnesses == nullptr))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  external_point_charge_potential_validate_kernel<<<static_cast<unsigned int>(batch.batch_size),
                                                    kThreadsPerBlock, 0, stream>>>(batch,
                                                                                   device_error);
  status = cudaGetLastError();
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 pot_grid(static_cast<unsigned int>(batch.batch_size),
                      multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
  external_point_charge_potential_kernel<<<pot_grid, kThreadsPerBlock, 0, stream>>>(
      batch, shell_potentials, device_error);
  return cudaGetLastError();
}

cudaError_t add_gfn2_external_point_charge_energy_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const double* shell_charges,
    const double* shell_potentials, double* energies, std::uint32_t* device_error,
    cudaStream_t stream) noexcept {
  cudaError_t status = validate_common_launcher_arguments(batch, device_error);
  if (status != cudaSuccess || shell_charges == nullptr || shell_potentials == nullptr ||
      energies == nullptr) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  external_point_charge_energy_kernel<<<static_cast<unsigned int>(batch.batch_size),
                                        kThreadsPerBlock, 0, stream>>>(
      batch, shell_charges, shell_potentials, energies, device_error);
  return cudaGetLastError();
}

cudaError_t add_gfn2_external_point_charge_forces_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const double* shell_charges, double* qm_forces,
    double* point_forces, std::uint32_t* device_error, cudaStream_t stream) noexcept {
  cudaError_t status = validate_common_launcher_arguments(batch, device_error);
  if (status != cudaSuccess || batch.qm_positions == nullptr || shell_charges == nullptr ||
      (qm_forces == nullptr && point_forces == nullptr) ||
      (batch.total_point_charges != 0 &&
       (batch.point_positions == nullptr || batch.point_charges == nullptr ||
        batch.point_hardnesses == nullptr))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  external_point_charge_force_validate_kernel<<<static_cast<unsigned int>(batch.batch_size),
                                                kThreadsPerBlock, 0, stream>>>(batch, shell_charges,
                                                                               device_error);
  status = cudaGetLastError();
  if (status != cudaSuccess) {
    return status;
  }
  if (qm_forces != nullptr) {
    const dim3 qm_grid(static_cast<unsigned int>(batch.batch_size),
                       multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
    external_point_charge_qm_force_kernel<<<qm_grid, kThreadsPerBlock, 0, stream>>>(
        batch, shell_charges, qm_forces, device_error);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }
  if (point_forces != nullptr) {
    const dim3 pt_grid(
        static_cast<unsigned int>(batch.batch_size),
        multi_block_factor(batch.total_point_charges, batch.batch_size, kThreadsPerBlock, 128));
    external_point_charge_point_force_kernel<<<pt_grid, kThreadsPerBlock, 0, stream>>>(
        batch, shell_charges, point_forces, device_error);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}

cudaError_t add_gfn2_external_point_charge_gated_forces_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const Gfn2ForceDeviceActivity& activity,
    const double* shell_charges, double* qm_forces, double* point_forces,
    const Gfn2ExternalPointChargeForceDeviceWorkspace& workspace, std::uint32_t* system_errors,
    std::uint32_t* device_error, cudaStream_t stream) noexcept {
  cudaError_t status =
      validate_gated_force_launcher_arguments(batch, activity, shell_charges, qm_forces,
                                              point_forces, workspace, system_errors, device_error);
  if (status != cudaSuccess) {
    return status;
  }
  capture_pc_force_sequence_kernel<<<1, 1, 0, stream>>>(device_error, workspace);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  pc_gated_force_validate_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock, 0,
                                   stream>>>(batch, activity, shell_charges, qm_forces,
                                             point_forces, workspace, system_errors, device_error);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  if (qm_forces != nullptr) {
    const dim3 qm_grid(static_cast<unsigned int>(batch.batch_size),
                       multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
    pc_gated_qm_force_kernel<<<qm_grid, kThreadsPerBlock, 0, stream>>>(
        batch, activity, shell_charges, workspace, system_errors, device_error);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }
  if (point_forces != nullptr) {
    const dim3 pt_grid(
        static_cast<unsigned int>(batch.batch_size),
        multi_block_factor(batch.total_point_charges, batch.batch_size, kThreadsPerBlock, 128));
    pc_gated_point_force_kernel<<<pt_grid, kThreadsPerBlock, 0, stream>>>(
        batch, activity, shell_charges, workspace, system_errors, device_error);
    status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
      return status;
    }
  }
  pc_gated_force_publish_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock, 0,
                                  stream>>>(batch, activity, qm_forces, point_forces, workspace,
                                            system_errors, device_error);
  return cudaPeekAtLastError();
}

cudaError_t update_gfn2_external_point_charge_scc_potential_cache_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const Gfn2SccIterationDeviceActivity& activity,
    const Gfn2ExternalPointChargeDeviceCache& cache, std::uint64_t geometry_generation,
    const Gfn2ExternalPointChargeDeviceWorkspace& workspace, std::uint32_t* system_errors,
    std::uint32_t* plan_error, cudaStream_t stream) noexcept {
  cudaError_t status =
      validate_scc_launcher_arguments(batch, activity, cache, system_errors, plan_error);
  std::size_t shell_bytes = 0u;
  std::size_t atom_coordinate_bytes = 0u;
  std::size_t point_coordinate_bytes = 0u;
  std::size_t point_bytes = 0u;
  std::size_t system_error_bytes = 0u;
  std::size_t offset_bytes = 0u;
  std::size_t shell_index_bytes = 0u;
  if (status != cudaSuccess || batch.qm_positions == nullptr ||
      workspace.shell_scratch == nullptr || workspace.shell_elements < batch.total_shells ||
      (batch.total_point_charges != 0 &&
       (batch.point_positions == nullptr || batch.point_charges == nullptr ||
        batch.point_hardnesses == nullptr)) ||
      !is_aligned(batch.qm_positions, alignof(double)) ||
      (batch.total_point_charges != 0 && (!is_aligned(batch.point_positions, alignof(double)) ||
                                          !is_aligned(batch.point_charges, alignof(double)) ||
                                          !is_aligned(batch.point_hardnesses, alignof(double)))) ||
      !is_aligned(workspace.shell_scratch, alignof(double)) ||
      !count_bytes(batch.total_shells, sizeof(double), &shell_bytes) ||
      !count_bytes(batch.total_atoms * 3, sizeof(double), &atom_coordinate_bytes) ||
      !count_bytes(batch.total_point_charges * 3, sizeof(double), &point_coordinate_bytes) ||
      !count_bytes(batch.total_point_charges, sizeof(double), &point_bytes) ||
      !count_bytes(batch.batch_size, sizeof(std::uint32_t), &system_error_bytes) ||
      !count_bytes(batch.batch_size + 1, sizeof(std::int64_t), &offset_bytes) ||
      !count_bytes(batch.total_shells, sizeof(std::int64_t), &shell_index_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, cache.shell_potentials, shell_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.qm_positions,
                     atom_coordinate_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.point_positions,
                     point_coordinate_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.point_charges, point_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.point_hardnesses, point_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, activity.active_mask,
                     static_cast<std::size_t>(batch.batch_size)) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, activity.sequence_active,
                     sizeof(*activity.sequence_active)) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, system_errors, system_error_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, plan_error, sizeof(*plan_error)) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.atom_offsets, offset_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.batch_shell_offsets,
                     offset_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.point_charge_offsets,
                     offset_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.shell_to_atom,
                     shell_index_bytes) ||
      ranges_overlap(workspace.shell_scratch, shell_bytes, batch.shell_hardness, shell_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, system_errors, system_error_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, plan_error, sizeof(*plan_error)) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.atom_offsets, offset_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.batch_shell_offsets,
                     offset_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.point_charge_offsets,
                     offset_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.shell_to_atom, shell_index_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.shell_hardness, shell_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.qm_positions,
                     atom_coordinate_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.point_positions,
                     point_coordinate_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.point_charges, point_bytes) ||
      ranges_overlap(cache.shell_potentials, shell_bytes, batch.point_hardnesses, point_bytes)) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  const MemoryRange controls[]{{activity.active_mask, static_cast<std::size_t>(batch.batch_size)},
                               {activity.sequence_active, sizeof(*activity.sequence_active)},
                               {system_errors, system_error_bytes},
                               {plan_error, sizeof(*plan_error)}};
  const MemoryRange geometry_reads[]{{batch.qm_positions, atom_coordinate_bytes},
                                     {batch.point_positions, point_coordinate_bytes},
                                     {batch.point_charges, point_bytes},
                                     {batch.point_hardnesses, point_bytes}};
  if (!ranges_disjoint(controls, geometry_reads)) {
    return cudaErrorInvalidValue;
  }
  pc_scc_plan_preflight_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
      batch, cache, geometry_generation, activity, plan_error);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  pc_scc_potential_validate_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock,
                                     0, stream>>>(batch, activity, system_errors, plan_error);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  const dim3 scc_pot_grid(static_cast<unsigned int>(batch.batch_size),
                          multi_block_factor(batch.total_shells, batch.batch_size, kWarpsPerBlock));
  pc_scc_potential_compute_kernel<<<scc_pot_grid, kThreadsPerBlock, 0, stream>>>(
      batch, activity, workspace.shell_scratch, system_errors, plan_error);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  pc_scc_potential_publish_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock,
                                    0, stream>>>(batch, activity, workspace.shell_scratch,
                                                 cache.shell_potentials, system_errors, plan_error);
  return cudaPeekAtLastError();
}

cudaError_t evaluate_gfn2_external_point_charge_scc_energy_cuda(
    const Gfn2ExternalPointChargeDeviceBatch& batch, const Gfn2SccIterationDeviceActivity& activity,
    const Gfn2ExternalPointChargeDeviceCache& cache, std::uint64_t geometry_generation,
    const double* raw_shell_charges, double* component_energies, std::uint32_t* system_errors,
    std::uint32_t* plan_error, cudaStream_t stream) noexcept {
  cudaError_t status =
      validate_scc_launcher_arguments(batch, activity, cache, system_errors, plan_error);
  std::size_t shell_bytes = 0u;
  std::size_t energy_bytes = 0u;
  std::size_t system_error_bytes = 0u;
  std::size_t offset_bytes = 0u;
  std::size_t shell_index_bytes = 0u;
  if (status != cudaSuccess || raw_shell_charges == nullptr || component_energies == nullptr ||
      !is_aligned(raw_shell_charges, alignof(double)) ||
      !is_aligned(component_energies, alignof(double)) ||
      !count_bytes(batch.total_shells, sizeof(double), &shell_bytes) ||
      !count_bytes(batch.batch_size, sizeof(double), &energy_bytes) ||
      !count_bytes(batch.batch_size, sizeof(std::uint32_t), &system_error_bytes) ||
      !count_bytes(batch.batch_size + 1, sizeof(std::int64_t), &offset_bytes) ||
      !count_bytes(batch.total_shells, sizeof(std::int64_t), &shell_index_bytes) ||
      ranges_overlap(raw_shell_charges, shell_bytes, cache.shell_potentials, shell_bytes) ||
      ranges_overlap(component_energies, energy_bytes, raw_shell_charges, shell_bytes) ||
      ranges_overlap(component_energies, energy_bytes, cache.shell_potentials, shell_bytes) ||
      ranges_overlap(component_energies, energy_bytes, activity.active_mask,
                     static_cast<std::size_t>(batch.batch_size)) ||
      ranges_overlap(component_energies, energy_bytes, activity.sequence_active,
                     sizeof(*activity.sequence_active)) ||
      ranges_overlap(component_energies, energy_bytes, batch.atom_offsets, offset_bytes) ||
      ranges_overlap(component_energies, energy_bytes, batch.batch_shell_offsets, offset_bytes) ||
      ranges_overlap(component_energies, energy_bytes, batch.point_charge_offsets, offset_bytes) ||
      ranges_overlap(component_energies, energy_bytes, batch.shell_to_atom, shell_index_bytes) ||
      ranges_overlap(component_energies, energy_bytes, batch.shell_hardness, shell_bytes) ||
      ranges_overlap(component_energies, energy_bytes, system_errors, system_error_bytes) ||
      ranges_overlap(component_energies, energy_bytes, plan_error, sizeof(*plan_error)) ||
      ranges_overlap(raw_shell_charges, shell_bytes, system_errors, system_error_bytes) ||
      ranges_overlap(raw_shell_charges, shell_bytes, plan_error, sizeof(*plan_error)) ||
      ranges_overlap(raw_shell_charges, shell_bytes, activity.active_mask,
                     static_cast<std::size_t>(batch.batch_size)) ||
      ranges_overlap(raw_shell_charges, shell_bytes, activity.sequence_active,
                     sizeof(*activity.sequence_active))) {
    return status == cudaSuccess ? cudaErrorInvalidValue : status;
  }
  pc_scc_plan_preflight_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
      batch, cache, geometry_generation, activity, plan_error);
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) {
    return status;
  }
  pc_scc_energy_kernel<<<static_cast<unsigned int>(batch.batch_size), kThreadsPerBlock, 0,
                         stream>>>(batch, activity, raw_shell_charges, cache.shell_potentials,
                                   component_energies, system_errors, plan_error);
  return cudaPeekAtLastError();
}

}  // namespace generativeqc::xtb::detail::cuda
