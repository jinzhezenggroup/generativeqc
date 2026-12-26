#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "generated_scf_density_cuda.cuh"
#include "scf/cuda/df_scf_kernels.hpp"
#include "scf/cuda/scf_convergence_policy.cuh"

namespace generativeqc::scf::cuda_df {
using cuda_execution::hf_iteration_converged;
using cuda_execution::maximum_physical_residual;

__global__ void density_exchange_factor_kernel(std::size_t nbf, std::size_t rank,
                                               const double* vectors, const double* values,
                                               double* factor) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < nbf * rank) {
    const std::size_t offset = nbf - rank;
    factor[k] = vectors[offset * nbf + k] * sqrt(values[offset + k / nbf]);
  }
}

__global__ void density_exchange_error_kernel(std::size_t elements, const double* density,
                                              const double* reconstructed, double* errors) {
  __shared__ double maxima[256], squares[256];
  double maximum = 0, sum = 0;
  for (std::size_t k = threadIdx.x; k < elements; k += blockDim.x) {
    const double error = fabs(density[k] - reconstructed[k]);
    // fmax alone would hide NaNs. Reject nonfinite reconstruction explicitly.
    maximum = isfinite(error) ? fmax(maximum, error) : CUDART_INF;
    sum += error * error;
  }
  maxima[threadIdx.x] = maximum;
  squares[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned width = 128; width; width >>= 1) {
    if (threadIdx.x < width) {
      maxima[threadIdx.x] = fmax(maxima[threadIdx.x], maxima[threadIdx.x + width]);
      squares[threadIdx.x] += squares[threadIdx.x + width];
    }
    __syncthreads();
  }
  if (!threadIdx.x) {
    errors[0] = maxima[0];
    errors[1] = sqrt(squares[0] / elements);
  }
}

void launch_density_exchange_factor(cudaStream_t stream, std::size_t nbf, std::size_t rank,
                                    const double* vectors, const double* values, double* factor) {
  if (rank)
    density_exchange_factor_kernel<<<(nbf * rank + 255) / 256, 256, 0, stream>>>(nbf, rank, vectors,
                                                                                 values, factor);
}

void launch_density_exchange_error(cudaStream_t stream, std::size_t elements, const double* density,
                                   const double* reconstructed, double* errors) {
  density_exchange_error_kernel<<<1, 256, 0, stream>>>(elements, density, reconstructed, errors);
}

__global__ void store_device_final_frame_kernel(
    std::size_t nbf, const double* coefficients, const double* eigenvalues, const int* info,
    const std::uint8_t* active, const std::uint32_t* iterations, double* retained_coefficients,
    double* retained_values, std::uint64_t* generations, int* retained_info) {
  const auto item = static_cast<std::size_t>(blockIdx.x);
  if (!active[item]) return;
  for (std::size_t k = threadIdx.x; k < nbf * nbf; k += blockDim.x)
    retained_coefficients[item * nbf * nbf + k] = coefficients[item * nbf * nbf + k];
  for (std::size_t k = threadIdx.x; k < nbf; k += blockDim.x)
    retained_values[item * nbf + k] = eigenvalues[item * nbf + k];
  if (threadIdx.x == 0) {
    // Imported D is generation one. The pending projection will commit the
    // next generation, including an item that converges in this iteration.
    generations[item] = static_cast<std::uint64_t>(iterations[item]) + 2;
    retained_info[item] = info[item];
  }
}

void launch_store_device_final_frame_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                            cudaStream_t stream, std::size_t nbf,
                                            const double* coefficients, const double* eigenvalues,
                                            const int* info, const std::uint8_t* active,
                                            const std::uint32_t* iterations,
                                            double* retained_coefficients, double* retained_values,
                                            std::uint64_t* generations, int* retained_info) {
  store_device_final_frame_kernel<<<grid, block, shared_bytes, stream>>>(
      nbf, coefficients, eigenvalues, info, active, iterations, retained_coefficients,
      retained_values, generations, retained_info);
}

__global__ void store_device_occupied_kernel(std::size_t nbf, std::size_t maximum_rank,
                                             const std::int32_t* occupied,
                                             const double* coefficients, const std::uint8_t* active,
                                             const std::uint32_t* iterations, double* factors,
                                             std::uint32_t* generations) {
  const auto system = static_cast<std::size_t>(blockIdx.x);
  if (!active[system]) return;
  const auto stride = nbf * maximum_rank;
  for (std::size_t element = threadIdx.x; element < stride; element += blockDim.x)
    factors[system * stride + element] = element / nbf < static_cast<std::size_t>(occupied[system])
                                             ? coefficients[system * nbf * nbf + element]
                                             : 0.0;
  if (threadIdx.x == 0) generations[system] = iterations[system] + 1;
}

__global__ void validate_device_occupied_kernel(std::size_t batch_size,
                                                const std::uint32_t* iterations,
                                                const std::uint32_t* alpha_generations,
                                                const std::uint32_t* beta_generations, int* error,
                                                bool retained_seed) {
  const auto system = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (system >= batch_size) return;
  if ((!iterations[system] && !retained_seed) || alpha_generations[system] != iterations[system] ||
      (beta_generations && beta_generations[system] != iterations[system]))
    atomicExch(error, 1);
}

void launch_store_device_occupied_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                         cudaStream_t stream, std::size_t nbf,
                                         std::size_t maximum_rank, const std::int32_t* occupied,
                                         const double* coefficients, const std::uint8_t* active,
                                         const std::uint32_t* iterations, double* factors,
                                         std::uint32_t* generations) {
  store_device_occupied_kernel<<<grid, block, shared_bytes, stream>>>(
      nbf, maximum_rank, occupied, coefficients, active, iterations, factors, generations);
}

void launch_validate_device_occupied_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                            cudaStream_t stream, std::size_t batch_size,
                                            const std::uint32_t* iterations,
                                            const std::uint32_t* alpha_generations,
                                            const std::uint32_t* beta_generations, int* error,
                                            bool retained_seed) {
  validate_device_occupied_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, iterations, alpha_generations, beta_generations, error, retained_seed);
}

// Existing DF arithmetic and reduction order; host orchestration compiles separately.
__global__ void assemble_rhf_fock_kernel(std::size_t elements, const double* hcore,
                                         const double* coulomb, const double* exchange,
                                         double* fock, std::uint64_t* completed_builds) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= elements) return;
  fock[element] = hcore[element] + coulomb[element] - 0.5 * exchange[element];
  // Exactly one thread records the physical pass on the owning stream. Graph
  // capture does not execute this store; every actual replay/tail does.
  if (element == 0 && completed_builds) ++*completed_builds;
}

__global__ void assemble_uhf_fock_kernel(std::size_t elements, const double* hcore,
                                         const double* coulomb, const double* alpha_exchange,
                                         const double* beta_exchange, double* alpha_fock,
                                         double* beta_fock, std::uint64_t* completed_builds) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= elements) return;
  alpha_fock[element] = hcore[element] + coulomb[element] - alpha_exchange[element];
  beta_fock[element] = hcore[element] + coulomb[element] - beta_exchange[element];
  // Both spin Focks are one physical build per item on this owning stream.
  if (element == 0) ++*completed_builds;
}

// Deterministic CTA reduction: every lane folds its strided partition, warps
// fold lane order, then warp zero folds warp order. Thread zero receives the
// result; the partition and combination order depend only on Threads.
template <unsigned Threads, bool Maximum = false>
__device__ double df_block_reduce(double value) {
  static_assert(Threads % 32 == 0 && Threads <= 1024);
  const auto combine = [](double left, double right) {
    return Maximum ? fmax(left, right) : left + right;
  };
  for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1)
    value = combine(value, __shfl_down_sync(0xffffffffU, value, delta));
  if constexpr (Threads == 32) {
    return value;
  } else {
    constexpr unsigned warps = Threads / 32;
    __shared__ double partial[warps];
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = value;
    __syncthreads();
    double total = 0.0;
    if (threadIdx.x < 32) {
      total = threadIdx.x < warps ? partial[threadIdx.x] : 0.0;
      for (unsigned delta = warpSize / 2; delta != 0; delta >>= 1)
        total = combine(total, __shfl_down_sync(0xffffffffU, total, delta));
    }
    // Keep partial[] stable until every warp has been folded.
    __syncthreads();
    return total;
  }
}

template <unsigned Threads>
__global__ void compute_device_energy_kernel(std::size_t batch_size, std::size_t nbf,
                                             const double* density, const double* hcore,
                                             const double* fock, const double* nuclear_repulsion,
                                             double* energy) {
  const std::size_t system = blockIdx.x;
  if (system >= batch_size) return;
  const std::size_t matrix_elements = nbf * nbf;
  const std::size_t offset = system * matrix_elements;
  double value = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    value += 0.5 * density[offset + element] * (hcore[offset + element] + fock[offset + element]);
  }
  value = df_block_reduce<Threads>(value);
  if (threadIdx.x == 0) energy[system] = value + nuclear_repulsion[system];
}

template <unsigned Threads>
__global__ void compute_device_uhf_energy_kernel(std::size_t batch_size, std::size_t nbf,
                                                 const double* alpha_density,
                                                 const double* beta_density, const double* hcore,
                                                 const double* alpha_fock, const double* beta_fock,
                                                 const double* nuclear_repulsion, double* energy) {
  const std::size_t system = blockIdx.x;
  if (system >= batch_size) return;
  const std::size_t matrix_elements = nbf * nbf;
  const std::size_t physical_offset = system * matrix_elements;
  const std::size_t spin_offset = system * matrix_elements;
  double value = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    value += 0.5 * alpha_density[spin_offset + element] *
             (hcore[physical_offset + element] + alpha_fock[spin_offset + element]);
    value += 0.5 * beta_density[spin_offset + element] *
             (hcore[physical_offset + element] + beta_fock[spin_offset + element]);
  }
  value = df_block_reduce<Threads>(value);
  if (threadIdx.x == 0) energy[system] = value + nuclear_repulsion[system];
}

template <unsigned Threads>
__global__ void update_device_convergence_kernel(
    std::size_t batch_size, std::size_t nbf, double energy_tolerance, double density_tolerance,
    const double* energy, double* previous_energy, const double* next_density, double* density,
    std::uint8_t* active, std::uint8_t* converged, std::uint32_t* iterations, double* energy_change,
    double* density_rms, const double* physical_residual, bool qualified_owner,
    bool orbital_gradient) {
  const std::size_t system = blockIdx.x;
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t matrix_elements = nbf * nbf;
  const std::size_t offset = system * matrix_elements;
  // Same scalar policy as maximum_physical_residual(): any nonfinite entry
  // is infinite, otherwise max |r| or, for the MO gradient, sqrt(sum r^2 / 2).
  double physical = 0.0;
  if (physical_residual) {
    for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
      const double value = physical_residual[offset + element];
      physical = !isfinite(value)   ? CUDART_INF
                 : orbital_gradient ? physical + value * value
                                    : fmax(physical, fabs(value));
    }
    physical = orbital_gradient ? df_block_reduce<Threads>(physical)
                                : df_block_reduce<Threads, true>(physical);
  }
  const double physical_maximum = orbital_gradient ? sqrt(0.5 * physical) : physical;
  double square = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    const double delta = next_density[offset + element] - density[offset + element];
    square += delta * delta;
  }
  square = df_block_reduce<Threads>(square);
  if (threadIdx.x == 0) {
    const std::uint32_t iteration = iterations[system] + 1;
    const bool has_baseline = isfinite(previous_energy[system]);
    const double change =
        has_baseline ? fabs(energy[system] - previous_energy[system]) : CUDART_INF;
    const double rms = sqrt(square / static_cast<double>(matrix_elements));
    iterations[system] = iteration;
    energy_change[system] = change;
    density_rms[system] = rms;
    if (hf_iteration_converged(energy[system], previous_energy[system], energy_tolerance,
                               density_tolerance, rms, physical_maximum, true, qualified_owner,
                               orbital_gradient)) {
      converged[system] = 1;
      active[system] = 0;
    } else {
      previous_energy[system] = energy[system];
    }
  }
  // Every iteration advances the resident density, including the converged
  // one.  This makes the final host copy the density associated with the
  // convergence test and avoids a second device-to-device staging pass. Each
  // lane copies only the elements it alone read above.
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    density[offset + element] = next_density[offset + element];
  }
}

__global__ void tail_cuda_density_fitting_scf_graph_kernel(std::int32_t batch_size,
                                                           std::uint32_t maximum_iterations,
                                                           const std::uint8_t* active,
                                                           const std::uint32_t* iterations) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  bool continue_loop = false;
  for (std::int32_t system = 0; system < batch_size; ++system) {
    continue_loop =
        continue_loop || (active[system] != 0 && iterations[system] < maximum_iterations);
  }
  if (!continue_loop) return;
  const cudaGraphExec_t current = cudaGetCurrentGraphExec();
  if (current != nullptr) {
    (void)cudaGraphLaunch(current, cudaStreamGraphTailLaunch);
  }
}

template <unsigned Threads>
__global__ void update_device_uhf_convergence_kernel(
    std::size_t batch_size, std::size_t nbf, double energy_tolerance, double density_tolerance,
    const double* energy, double* previous_energy, const double* next_alpha,
    const double* next_beta, double* alpha_density, double* beta_density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual) {
  const std::size_t system = blockIdx.x;
  if (system >= batch_size || active[system] == 0) return;
  const std::size_t matrix_elements = nbf * nbf;
  const std::size_t offset = system * matrix_elements;
  // DF DIIS stores the two physical spin residuals adjacent within each item.
  double physical = 0.0;
  if (physical_residual) {
    const double* residual_slice = physical_residual + 2 * offset;
    const std::size_t residual_elements = 2 * matrix_elements;
    for (std::size_t element = threadIdx.x; element < residual_elements; element += Threads) {
      const double value = residual_slice[element];
      physical = !isfinite(value) ? CUDART_INF : fmax(physical, fabs(value));
    }
    physical = df_block_reduce<Threads, true>(physical);
  }
  double square = 0.0;
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    const double da = next_alpha[offset + element] - alpha_density[offset + element];
    const double db = next_beta[offset + element] - beta_density[offset + element];
    square += da * da + db * db;
  }
  square = df_block_reduce<Threads>(square);
  if (threadIdx.x == 0) {
    const std::uint32_t iteration = iterations[system] + 1;
    const bool has_baseline = isfinite(previous_energy[system]);
    const double change =
        has_baseline ? fabs(energy[system] - previous_energy[system]) : CUDART_INF;
    const double rms = sqrt(square / static_cast<double>(2 * matrix_elements));
    iterations[system] = iteration;
    energy_change[system] = change;
    density_rms[system] = rms;
    if (hf_iteration_converged(energy[system], previous_energy[system], energy_tolerance,
                               density_tolerance, rms, physical)) {
      converged[system] = 1;
      active[system] = 0;
    } else {
      previous_energy[system] = energy[system];
    }
  }
  for (std::size_t element = threadIdx.x; element < matrix_elements; element += Threads) {
    alpha_density[offset + element] = next_alpha[offset + element];
    beta_density[offset + element] = next_beta[offset + element];
  }
}

void launch_assemble_rhf_fock_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                     cudaStream_t stream, std::size_t elements, const double* hcore,
                                     const double* coulomb, const double* exchange, double* fock,
                                     std::uint64_t* completed_builds) {
  assemble_rhf_fock_kernel<<<grid, block, shared_bytes, stream>>>(elements, hcore, coulomb,
                                                                  exchange, fock, completed_builds);
}
void launch_assemble_uhf_fock_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                     cudaStream_t stream, std::size_t elements, const double* hcore,
                                     const double* coulomb, const double* alpha_exchange,
                                     const double* beta_exchange, double* alpha_fock,
                                     double* beta_fock, std::uint64_t* completed_builds) {
  assemble_uhf_fock_kernel<<<grid, block, shared_bytes, stream>>>(
      elements, hcore, coulomb, alpha_exchange, beta_exchange, alpha_fock, beta_fock,
      completed_builds);
}
void launch_build_device_density_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                        cudaStream_t stream, std::size_t batch_size,
                                        std::size_t nbf, const std::int32_t* occupied,
                                        const double* coefficients, double occupation_weight,
                                        double* density) {
  // Bind DF's existing unmasked scalar-weight view to the common TensorIR
  // density schedule; stream, launch domain and publication remain caller-owned.
  generated::occupied_density_kernel<0><<<grid, block, shared_bytes, stream>>>(
      batch_size, 1, nbf, occupied, coefficients, nullptr, density, occupation_weight);
}
void launch_compute_device_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                         cudaStream_t stream, std::size_t batch_size,
                                         std::size_t nbf, const double* density,
                                         const double* hcore, const double* fock,
                                         const double* nuclear_repulsion, double* energy) {
  if (block.x == kDfMatrixReductionThreads && block.y == 1 && block.z == 1)
    compute_device_energy_kernel<kDfMatrixReductionThreads><<<grid, block, shared_bytes, stream>>>(
        batch_size, nbf, density, hcore, fock, nuclear_repulsion, energy);
  else  // The original one-warp owner.
    compute_device_energy_kernel<32><<<grid, 32, shared_bytes, stream>>>(
        batch_size, nbf, density, hcore, fock, nuclear_repulsion, energy);
}
void launch_compute_device_uhf_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                             cudaStream_t stream, std::size_t batch_size,
                                             std::size_t nbf, const double* alpha_density,
                                             const double* beta_density, const double* hcore,
                                             const double* alpha_fock, const double* beta_fock,
                                             const double* nuclear_repulsion, double* energy) {
  if (block.x == kDfMatrixReductionThreads && block.y == 1 && block.z == 1)
    compute_device_uhf_energy_kernel<kDfMatrixReductionThreads>
        <<<grid, block, shared_bytes, stream>>>(batch_size, nbf, alpha_density, beta_density, hcore,
                                                alpha_fock, beta_fock, nuclear_repulsion, energy);
  else  // The original one-warp owner.
    compute_device_uhf_energy_kernel<32>
        <<<grid, 32, shared_bytes, stream>>>(batch_size, nbf, alpha_density, beta_density, hcore,
                                             alpha_fock, beta_fock, nuclear_repulsion, energy);
}
void launch_update_device_convergence_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::size_t batch_size,
    std::size_t nbf, double energy_tolerance, double density_tolerance, const double* energy,
    double* previous_energy, const double* next_density, double* density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual, bool qualified_owner, bool orbital_gradient) {
  const auto launch = [&]<unsigned Threads>() {
    update_device_convergence_kernel<Threads><<<grid, Threads, shared_bytes, stream>>>(
        batch_size, nbf, energy_tolerance, density_tolerance, energy, previous_energy, next_density,
        density, active, converged, iterations, energy_change, density_rms, physical_residual,
        qualified_owner, orbital_gradient);
  };
  if (block.x == kDfMatrixReductionThreads && block.y == 1 && block.z == 1)
    launch.template operator()<kDfMatrixReductionThreads>();
  else  // The original one-warp owner.
    launch.template operator()<32>();
}
void launch_tail_cuda_density_fitting_scf_graph_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::int32_t batch_size,
    std::uint32_t maximum_iterations, const std::uint8_t* active, const std::uint32_t* iterations) {
  tail_cuda_density_fitting_scf_graph_kernel<<<grid, block, shared_bytes, stream>>>(
      batch_size, maximum_iterations, active, iterations);
}
void launch_update_device_uhf_convergence_kernel(
    dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream, std::size_t batch_size,
    std::size_t nbf, double energy_tolerance, double density_tolerance, const double* energy,
    double* previous_energy, const double* next_alpha, const double* next_beta,
    double* alpha_density, double* beta_density, std::uint8_t* active, std::uint8_t* converged,
    std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual) {
  const auto launch = [&]<unsigned Threads>() {
    update_device_uhf_convergence_kernel<Threads><<<grid, Threads, shared_bytes, stream>>>(
        batch_size, nbf, energy_tolerance, density_tolerance, energy, previous_energy, next_alpha,
        next_beta, alpha_density, beta_density, active, converged, iterations, energy_change,
        density_rms, physical_residual);
  };
  if (block.x == kDfMatrixReductionThreads && block.y == 1 && block.z == 1)
    launch.template operator()<kDfMatrixReductionThreads>();
  else  // The original one-warp owner.
    launch.template operator()<32>();
}
}  // namespace generativeqc::scf::cuda_df
