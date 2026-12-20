#include <math_constants.h>

#include <cmath>

#include "scf/cuda/matrix_index.cuh"
#include "scf/cuda/scf_constants.hpp"
#include "scf/cuda/scf_convergence_kernels.hpp"
#include "scf/cuda/scf_convergence_policy.cuh"

namespace generativeqc::scf::cuda_execution {

__global__ void physical_residual_rms_kernel(std::size_t size, const double* residual,
                                             double* result) {
  double maximum = 0.0;
  for (std::size_t index = threadIdx.x; index < size; index += blockDim.x)
    maximum = isfinite(residual[index]) ? fmax(maximum, fabs(residual[index])) : CUDART_INF;
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1)
    maximum = fmax(maximum, __shfl_down_sync(0xffffffffU, maximum, delta));
  maximum = __shfl_sync(0xffffffffU, maximum, 0);
  double square = 0.0;
  if (maximum > 0.0 && isfinite(maximum)) {
    for (std::size_t index = threadIdx.x; index < size; index += blockDim.x) {
      const double scaled = residual[index] / maximum;
      square += scaled * scaled;
    }
    for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1)
      square += __shfl_down_sync(0xffffffffU, square, delta);
  }
  if (threadIdx.x == 0)
    *result = isfinite(maximum) ? maximum * sqrt(square / static_cast<double>(size)) : maximum;
}

void launch_physical_residual_rms(cudaStream_t stream, std::size_t size, const double* residual,
                                  double* result) {
  physical_residual_rms_kernel<<<1, 32, 0, stream>>>(size, residual, result);
}

__global__ void compute_energy_kernel(std::int32_t batch_size, std::int32_t nbf,
                                      const double* density, const double* hcore,
                                      const double* fock, const double* nuclear_repulsion,
                                      const std::uint8_t* active, double* energy) {
  // One warp owns one system.  The previous one-thread-per-system mapping
  // made the N^2 contraction and its global-memory latency completely serial
  // at large AO counts; all callers launch exactly one 32-thread block per
  // system, which also keeps this graph-capture-safe.
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || (active != nullptr && active[system] == 0)) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t offset = static_cast<std::size_t>(system) * matrix_size;
  double value = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
    value += 0.5 * density[offset + element] * (hcore[offset + element] + fock[offset + element]);
  }
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, delta);
  }
  // Wider blocks fold warp sums in warp order; the order depends only on the
  // launch width, and a single warp keeps the incumbent arithmetic exactly.
  if (blockDim.x > warpSize) {
    __shared__ double partial[32];
    const unsigned warps = blockDim.x / warpSize;
    if (threadIdx.x % warpSize == 0) partial[threadIdx.x / warpSize] = value;
    __syncthreads();
    if (threadIdx.x < warpSize) {
      value = threadIdx.x < warps ? partial[threadIdx.x] : 0.0;
      for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, delta);
      }
    }
  }
  if (threadIdx.x == 0) energy[system] = nuclear_repulsion[system] + value;
}

__global__ void compute_uhf_energy_kernel(std::int32_t batch_size, std::int32_t nbf,
                                          const double* density, const double* hcore,
                                          const double* fock, const double* nuclear_repulsion,
                                          const std::uint8_t* active, double* energy) {
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || (active != nullptr && active[system] == 0)) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t physical_offset = static_cast<std::size_t>(system) * matrix_size;
  const std::size_t alpha_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const std::size_t beta_offset = alpha_offset + matrix_size;
  double value = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
    value += 0.5 * density[alpha_offset + element] *
             (hcore[physical_offset + element] + fock[alpha_offset + element]);
    value += 0.5 * density[beta_offset + element] *
             (hcore[physical_offset + element] + fock[beta_offset + element]);
  }
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, delta);
  }
  if (threadIdx.x == 0) energy[system] = nuclear_repulsion[system] + value;
}

__global__ void uhf_spin_overlap_trace_kernel(std::int32_t batch_size, std::int32_t nbf,
                                              const double* overlap_density, double* trace) {
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size) return;
  const std::size_t n = static_cast<std::size_t>(nbf);
  const std::size_t matrix_size = n * n;
  const std::size_t alpha_offset = static_cast<std::size_t>(system) * 2 * matrix_size;
  const double* alpha_sd = overlap_density + alpha_offset;
  const double* beta_sd = alpha_sd + matrix_size;
  double value = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
    const std::size_t row = element / n;
    const std::size_t col = element - row * n;
    value += alpha_sd[element] * beta_sd[col * n + row];
  }
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, delta);
  }
  if (blockDim.x > warpSize) {
    __shared__ double partial[32];
    const unsigned warps = blockDim.x / warpSize;
    if (threadIdx.x % warpSize == 0) partial[threadIdx.x / warpSize] = value;
    __syncthreads();
    if (threadIdx.x < warpSize) {
      value = threadIdx.x < warps ? partial[threadIdx.x] : 0.0;
      for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, delta);
      }
    }
  }
  if (threadIdx.x == 0) trace[system] = value;
}

// Shared-policy convergence state transitions.
template <bool RetainConvergedDensity, unsigned ReductionThreads = 32>
__global__ void update_convergence_kernel(
    std::int32_t batch_size, std::int32_t nbf, double energy_tolerance, double density_tolerance,
    bool guard_energy_roundoff, const double* energy, double* previous_energy,
    const double* next_density, double* density, std::uint8_t* active, std::uint8_t* converged,
    std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual, const std::uint32_t* approximate_item_census,
    bool qualified_owner, std::uint32_t* incremental_delta_updates,
    const unsigned long long* incremental_delta_build_count, ReferenceStartup reference_startup,
    bool orbital_gradient) {
  // One block owns one system. Only the explicitly selected specialization
  // widens the matrix walk; lane zero retains the same scalar state policy.
  static_assert(ReductionThreads == 32 || ReductionThreads == 256);
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t offset = static_cast<std::size_t>(system) * matrix_size;
  const bool safeguard = reference_startup.history_count && reference_startup.history_head;
  const bool target_operator =
      approximate_item_census == nullptr || approximate_item_census[system] == 0;
  double physical_maximum = 0.0;
  double square = 0.0;
  if constexpr (ReductionThreads == 32) {
    physical_maximum = maximum_physical_residual(
        physical_residual && target_operator ? physical_residual + offset : nullptr, matrix_size,
        orbital_gradient);
    for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
      const double delta = next_density[offset + element] - density[offset + element];
      square += delta * delta;
      if constexpr (!RetainConvergedDensity) {
        if (!safeguard) density[offset + element] = next_density[offset + element];
      }
    }
    for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
      square += __shfl_down_sync(0xffffffffU, square, delta);
    }
  } else {
    constexpr unsigned warps = ReductionThreads / 32;
    __shared__ double warp_squares[warps], warp_maxima[warps];
    for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
      if (physical_residual && target_operator) {
        const double value = physical_residual[offset + element];
        physical_maximum = !isfinite(value)   ? CUDART_INF
                           : orbital_gradient ? physical_maximum + value * value
                                              : fmax(physical_maximum, fabs(value));
      }
      const double delta = next_density[offset + element] - density[offset + element];
      square += delta * delta;
      if constexpr (!RetainConvergedDensity) {
        if (!safeguard) density[offset + element] = next_density[offset + element];
      }
    }
    for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
      square += __shfl_down_sync(0xffffffffU, square, delta);
      const double peer = __shfl_down_sync(0xffffffffU, physical_maximum, delta);
      physical_maximum = orbital_gradient ? physical_maximum + peer : fmax(physical_maximum, peer);
    }
    if (threadIdx.x % 32 == 0) {
      warp_squares[threadIdx.x / 32] = square;
      warp_maxima[threadIdx.x / 32] = physical_maximum;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      square = threadIdx.x < warps ? warp_squares[threadIdx.x] : 0.0;
      physical_maximum = threadIdx.x < warps ? warp_maxima[threadIdx.x] : 0.0;
      for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
        square += __shfl_down_sync(0xffffffffU, square, delta);
        const double peer = __shfl_down_sync(0xffffffffU, physical_maximum, delta);
        physical_maximum =
            orbital_gradient ? physical_maximum + peer : fmax(physical_maximum, peer);
      }
      if (orbital_gradient) physical_maximum = sqrt(0.5 * physical_maximum);
    }
  }
  int copy_next_density = 0;
  int damp_next_density = 0;
  if (threadIdx.x == 0) {
    const std::uint32_t iteration = iterations[system] + 1;
    const bool has_energy_baseline = isfinite(previous_energy[system]);
    const double change =
        has_energy_baseline ? fabs(energy[system] - previous_energy[system]) : CUDART_INF;
    const double rms = sqrt(square / static_cast<double>(matrix_size));
    iterations[system] = iteration;
    energy_change[system] = change;
    density_rms[system] = rms;
    const auto energy_refinement = begin_hf_full_energy_refinement(
        system, energy[system], energy_tolerance, density_tolerance, rms, physical_maximum,
        target_operator && physical_residual != nullptr, qualified_owner, incremental_delta_updates,
        incremental_delta_build_count, orbital_gradient);
    const bool did_converge =
        energy_refinement == HfEnergyRefinementTransition::none &&
        hf_iteration_converged(energy[system], previous_energy[system], energy_tolerance,
                               density_tolerance, rms, physical_maximum, guard_energy_roundoff,
                               qualified_owner, orbital_gradient);
    if (did_converge) {
      converged[system] = 1;
      active[system] = 0;
    } else {
      previous_energy[system] =
          energy_refinement == HfEnergyRefinementTransition::discard_delta_baseline
              ? CUDART_INF
              : energy[system];
      copy_next_density = 1;
      if (safeguard && iteration <= kReferenceStartupIterations &&
          rms > kReferenceStartupDensityRms) {
        damp_next_density = 1;
        reference_startup.history_count[system] = 0;
        reference_startup.history_head[system] = 0;
      }
    }
  }
  if constexpr (ReductionThreads == 32) {
    copy_next_density = __shfl_sync(0xffffffffU, copy_next_density, 0);
    damp_next_density = __shfl_sync(0xffffffffU, damp_next_density, 0);
  } else {
    __shared__ int block_copy_next_density, block_damp_next_density;
    if (threadIdx.x == 0) {
      block_copy_next_density = copy_next_density;
      block_damp_next_density = damp_next_density;
    }
    __syncthreads();
    copy_next_density = block_copy_next_density;
    damp_next_density = block_damp_next_density;
  }
  if (RetainConvergedDensity || safeguard) {
    // The raw Fock matrix still corresponds to P_n. Advance to P_{n+1} only
    // when another SCF iteration is required, so finalization can reuse the
    // already computed F(P_n) after convergence instead of rebuilding it.
    if (!RetainConvergedDensity || copy_next_density != 0) {
      for (std::size_t element = threadIdx.x; element < matrix_size; element += blockDim.x) {
        density[offset + element] = damp_next_density ? 0.5 * density[offset + element] +
                                                            0.5 * next_density[offset + element]
                                                      : next_density[offset + element];
      }
    }
  }
}

template <bool RetainConvergedDensity>
__global__ void update_uhf_convergence_kernel(
    std::int32_t batch_size, std::int32_t nbf, double energy_tolerance, double density_tolerance,
    bool guard_energy_roundoff, const double* energy, double* previous_energy,
    const double* next_density, double* density, std::uint8_t* active, std::uint8_t* converged,
    std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual, const std::uint32_t* approximate_item_census,
    bool /*qualified_owner*/, std::uint32_t* incremental_delta_updates,
    const unsigned long long* incremental_delta_build_count) {
  // Keep UHF's two spin matrices under one warp so the convergence reduction
  // and scalar state transition have the same ordering as RHF.
  const std::int32_t system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t matrix_size = static_cast<std::size_t>(nbf) * nbf;
  const std::size_t vector_size = 2 * matrix_size;
  const std::size_t offset = static_cast<std::size_t>(system) * vector_size;
  const bool target_operator =
      approximate_item_census == nullptr || approximate_item_census[system] == 0;
  const double physical_maximum = maximum_physical_residual(
      physical_residual && target_operator ? physical_residual + offset : nullptr, vector_size);
  double square = 0.0;
  for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
    const double delta = next_density[offset + element] - density[offset + element];
    square += delta * delta;
    if constexpr (!RetainConvergedDensity) {
      density[offset + element] = next_density[offset + element];
    }
  }
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1) {
    square += __shfl_down_sync(0xffffffffU, square, delta);
  }
  int copy_next_density = 0;
  if (threadIdx.x == 0) {
    const bool has_energy_baseline = isfinite(previous_energy[system]);
    const double change =
        has_energy_baseline ? fabs(energy[system] - previous_energy[system]) : CUDART_INF;
    const double rms = sqrt(square / static_cast<double>(vector_size));
    // Preserve the existing UHF baseline update semantics, including the
    // converged iteration, because it is observable by the next warm replay.
    const double baseline = previous_energy[system];
    energy_change[system] = change;
    density_rms[system] = rms;
    ++iterations[system];
    const auto energy_refinement = begin_hf_full_energy_refinement(
        system, energy[system], energy_tolerance, density_tolerance, rms, physical_maximum,
        target_operator && physical_residual != nullptr, false, incremental_delta_updates,
        incremental_delta_build_count);
    previous_energy[system] =
        energy_refinement == HfEnergyRefinementTransition::discard_delta_baseline ? CUDART_INF
                                                                                  : energy[system];
    const bool did_converge =
        energy_refinement == HfEnergyRefinementTransition::none &&
        hf_iteration_converged(energy[system], baseline, energy_tolerance, density_tolerance, rms,
                               physical_maximum, guard_energy_roundoff);
    if (did_converge) {
      converged[system] = 1;
      active[system] = 0;
    } else {
      copy_next_density = 1;
    }
  }
  copy_next_density = __shfl_sync(0xffffffffU, copy_next_density, 0);
  if constexpr (RetainConvergedDensity) {
    // Preserve each system's spin densities paired with its raw alpha/beta
    // Fock matrices until per-system finalization selects reuse or rebuild.
    if (copy_next_density != 0) {
      for (std::size_t element = threadIdx.x; element < vector_size; element += blockDim.x) {
        density[offset + element] = next_density[offset + element];
      }
    }
  }
}

__global__ void validate_force_residual_kernel(std::int32_t batch_size, std::int32_t spin_count,
                                               std::int32_t nbf, double density_tolerance,
                                               const double* residual, std::uint8_t* active,
                                               std::uint8_t* converged, std::uint32_t* tested_count,
                                               std::uint8_t* tested_items, double energy_tolerance,
                                               bool qualified_owner, bool orbital_gradient) {
  const auto system = static_cast<std::int32_t>(blockIdx.x);
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t size = static_cast<std::size_t>(spin_count) * nbf * nbf;
  const double maximum =
      maximum_physical_residual(residual + system * size, size, orbital_gradient);
  if (threadIdx.x == 0) {
    atomicAdd(tested_count, 1U);
    if (tested_items != nullptr) tested_items[system] = 1U;
    if (!hf_physical_stationarity_met(maximum, energy_tolerance, density_tolerance,
                                      qualified_owner && spin_count == 1, orbital_gradient)) {
      // The canonical projection can change the physical residual. An accepted
      // iterative state alone never licenses forces from a worse final state.
      active[system] = 0;
      converged[system] = 0;
    }
  }
}

__global__ void tail_rhf_loop_kernel(std::int32_t batch_size, std::uint32_t maximum_iterations,
                                     const std::uint8_t* active, const std::uint32_t* iterations) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  bool continue_loop = false;
  for (std::int32_t system = 0; system < batch_size; ++system) {
    continue_loop =
        continue_loop || (active[system] == 1 && iterations[system] < maximum_iterations);
  }
  if (!continue_loop) return;

  // Re-launch the currently executing one-iteration Graph on its tail stream.
  // This is the same device-resident early-stop pattern used by xTBloom: the
  // host submits one Graph and never polls convergence between iterations.
  const cudaGraphExec_t current = cudaGetCurrentGraphExec();
  if (current != nullptr) {
    (void)cudaGraphLaunch(current, cudaStreamGraphTailLaunch);
  }
}

__global__ void select_converged_kernel(std::int32_t batch_size, const std::uint8_t* converged,
                                        const std::uint8_t* failed, std::uint8_t* active) {
  const std::int32_t system =
      static_cast<std::int32_t>(static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
  if (system < batch_size) {
    active[system] = converged[system] == 1 && failed[system] == 0 ? 1 : 0;
  }
}

/**
 * Enter the exact target-precision refinement for the items that used the mixed
 * iterative operator: their energy baseline and DIIS history were built from a
 * different operator, so both are cleared and the item continues from the mixed
 * density in exact FP64. A screened-reference stage requests all items, since
 * its target also changes back to the unscreened operator. Otherwise items
 * outside the census keep their verdict. A failed item is never revived.
 */
__global__ void enter_target_refinement_kernel(
    std::int32_t batch_size, const std::uint32_t* item_census, std::uint8_t* active,
    std::uint8_t* converged, const std::uint8_t* failed, std::uint32_t* iterations,
    double* previous_energy, double* energy_change, double* density_rms, std::uint32_t* diis_count,
    std::uint32_t* diis_head, bool refine_all) {
  const std::int32_t system =
      static_cast<std::int32_t>(static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
  if (system >= batch_size) return;
  if (failed[system] != 0) return;
  if (!refine_all && (item_census == nullptr || item_census[system] == 0U)) {
    active[system] = 0;
    return;
  }
  active[system] = 1;
  converged[system] = 0;
  iterations[system] = 0;
  previous_energy[system] = CUDART_INF;
  energy_change[system] = CUDART_INF;
  density_rms[system] = CUDART_INF;
  diis_count[system] = 0;
  diis_head[system] = 0;
}

/**
 * Partition converged systems between retained-Fock reuse and exact rebuild.
 *
 * A converged system still owns P_n/F(P_n) because the templated convergence
 * kernel did not advance its density. Only a looser final step restores
 * P_{n+1} and becomes active for the legacy Fock builder. The reuse mask is
 * retained until forces finish so the accepted P_{n+1} warm state can then be
 * restored independently for every system in the bucket.
 */
__global__ void select_final_fock_rebuild_kernel(std::int32_t batch_size, double reuse_density_rms,
                                                 const double* density_rms,
                                                 const std::uint8_t* converged,
                                                 const std::uint8_t* failed,
                                                 std::uint8_t* reuse_mask, std::uint8_t* active,
                                                 std::uint32_t* rebuild_count) {
  const std::int32_t system =
      static_cast<std::int32_t>(static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
  if (system >= batch_size) return;
  const bool valid = converged[system] == 1 && failed[system] == 0;
  const bool reuse = valid && density_rms[system] <= reuse_density_rms;
  reuse_mask[system] = reuse ? 1 : 0;
  active[system] = valid && !reuse ? 1 : 0;
  if (active[system] != 0) atomicAdd(rebuild_count, 1U);
}

void launch_compute_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                  cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf,
                                  const double* density, const double* hcore, const double* fock,
                                  const double* nuclear_repulsion, const std::uint8_t* active,
                                  double* energy) {
  compute_energy_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, nbf, density, hcore, fock, nuclear_repulsion, active, energy);
}

void launch_compute_uhf_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                      cudaStream_t stream, std::int32_t batch_size,
                                      std::int32_t nbf, const double* density, const double* hcore,
                                      const double* fock, const double* nuclear_repulsion,
                                      const std::uint8_t* active, double* energy) {
  compute_uhf_energy_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, nbf, density, hcore, fock, nuclear_repulsion, active, energy);
}

void launch_update_convergence_kernel(
    bool retain_converged_density, dim3 grid, dim3 block, std::size_t shared_bytes,
    cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf, double energy_tolerance,
    double density_tolerance, bool guard_energy_roundoff, const double* energy,
    double* previous_energy, const double* next_density, double* density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual, const std::uint32_t* approximate_item_census,
    bool qualified_owner, std::uint32_t* incremental_delta_updates,
    const unsigned long long* incremental_delta_build_count, ReferenceStartup reference_startup,
    bool orbital_gradient) {
  if (retain_converged_density) {
    if (block.x == 256 && block.y == 1 && block.z == 1) {
      update_convergence_kernel<true, 256><<<grid, block, shared_bytes, stream>>>(
          batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
          previous_energy, next_density, density, active, converged, iterations, energy_change,
          density_rms, physical_residual, approximate_item_census, qualified_owner,
          incremental_delta_updates, incremental_delta_build_count, reference_startup,
          orbital_gradient);
    } else {
      update_convergence_kernel<true><<<grid, block, shared_bytes, stream>>>(
          batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
          previous_energy, next_density, density, active, converged, iterations, energy_change,
          density_rms, physical_residual, approximate_item_census, qualified_owner,
          incremental_delta_updates, incremental_delta_build_count, reference_startup,
          orbital_gradient);
    }
  } else {
    if (block.x == 256 && block.y == 1 && block.z == 1) {
      update_convergence_kernel<false, 256><<<grid, block, shared_bytes, stream>>>(
          batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
          previous_energy, next_density, density, active, converged, iterations, energy_change,
          density_rms, physical_residual, approximate_item_census, qualified_owner,
          incremental_delta_updates, incremental_delta_build_count, reference_startup,
          orbital_gradient);
    } else {
      update_convergence_kernel<false><<<grid, block, shared_bytes, stream>>>(
          batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
          previous_energy, next_density, density, active, converged, iterations, energy_change,
          density_rms, physical_residual, approximate_item_census, qualified_owner,
          incremental_delta_updates, incremental_delta_build_count, reference_startup,
          orbital_gradient);
    }
  }
}

void launch_update_uhf_convergence_kernel(
    bool retain_converged_density, dim3 grid, dim3 block, std::size_t shared_bytes,
    cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf, double energy_tolerance,
    double density_tolerance, bool guard_energy_roundoff, const double* energy,
    double* previous_energy, const double* next_density, double* density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual, const std::uint32_t* approximate_item_census,
    bool qualified_owner, std::uint32_t* incremental_delta_updates,
    const unsigned long long* incremental_delta_build_count) {
  if (retain_converged_density) {
    update_uhf_convergence_kernel<true><<<grid, block, shared_bytes, stream>>>(
        batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
        previous_energy, next_density, density, active, converged, iterations, energy_change,
        density_rms, physical_residual, approximate_item_census, qualified_owner,
        incremental_delta_updates, incremental_delta_build_count);
  } else {
    update_uhf_convergence_kernel<false><<<grid, block, shared_bytes, stream>>>(
        batch_size, nbf, energy_tolerance, density_tolerance, guard_energy_roundoff, energy,
        previous_energy, next_density, density, active, converged, iterations, energy_change,
        density_rms, physical_residual, approximate_item_census, qualified_owner,
        incremental_delta_updates, incremental_delta_build_count);
  }
}

void launch_validate_force_residual_kernel(cudaStream_t stream, std::int32_t batch_size,
                                           std::int32_t spin_count, std::int32_t nbf,
                                           double density_tolerance,
                                           const double* physical_residual, std::uint8_t* active,
                                           std::uint8_t* converged, std::uint32_t* tested_count,
                                           std::uint8_t* tested_items, double energy_tolerance,
                                           bool qualified_owner, bool orbital_gradient) {
  validate_force_residual_kernel<<<batch_size, 32, 0, stream>>>(
      batch_size, spin_count, nbf, density_tolerance, physical_residual, active, converged,
      tested_count, tested_items, energy_tolerance, qualified_owner, orbital_gradient);
}

void launch_tail_rhf_loop_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                 cudaStream_t stream, std::int32_t batch_size,
                                 std::uint32_t maximum_iterations, const std::uint8_t* active,
                                 const std::uint32_t* iterations) {
  tail_rhf_loop_kernel<<<grid, block, shared_bytes, stream>>>(batch_size, maximum_iterations,
                                                              active, iterations);
}

void launch_select_converged_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                    cudaStream_t stream, std::int32_t batch_size,
                                    const std::uint8_t* converged, const std::uint8_t* failed,
                                    std::uint8_t* active) {
  select_converged_kernel<<<grid, block, shared_bytes, stream>>>(batch_size, converged, failed,
                                                                 active);
}

void launch_enter_target_refinement_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                           cudaStream_t stream, std::int32_t batch_size,
                                           const std::uint32_t* item_census, std::uint8_t* active,
                                           std::uint8_t* converged, const std::uint8_t* failed,
                                           std::uint32_t* iterations, double* previous_energy,
                                           double* energy_change, double* density_rms,
                                           std::uint32_t* diis_count, std::uint32_t* diis_head,
                                           bool refine_all) {
  enter_target_refinement_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, item_census, active, converged, failed, iterations, previous_energy,
      energy_change, density_rms, diis_count, diis_head, refine_all);
}

void launch_select_final_fock_rebuild_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                             cudaStream_t stream, std::int32_t batch_size,
                                             double reuse_density_rms, const double* density_rms,
                                             const std::uint8_t* converged,
                                             const std::uint8_t* failed, std::uint8_t* reuse_mask,
                                             std::uint8_t* active, std::uint32_t* rebuild_count) {
  select_final_fock_rebuild_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, reuse_density_rms, density_rms, converged, failed, reuse_mask, active,
      rebuild_count);
}

void launch_uhf_spin_overlap_trace_kernel(cudaStream_t stream, std::int32_t batch_size,
                                          std::int32_t nbf, const double* overlap_density,
                                          double* trace) {
  if (batch_size <= 0 || nbf <= 0) return;
  uhf_spin_overlap_trace_kernel<<<static_cast<unsigned>(batch_size), 128, 0, stream>>>(
      batch_size, nbf, overlap_density, trace);
}

}  // namespace generativeqc::scf::cuda_execution
