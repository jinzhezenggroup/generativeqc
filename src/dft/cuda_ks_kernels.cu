#include <math_constants.h>

#include <algorithm>
#include <cmath>

#include "dft/cuda_ks_kernels.hpp"
#include "dft/energy_change.hpp"
#include "scf/solver/occupation_policy.hpp"

namespace generativeqc::dft::cuda_ks_detail {
namespace {
__global__ void core_guess_frontier_tie_kernel(std::size_t dimension, int occupied_beta,
                                               const double* energies, int* tied) {
  *tied = 0;
  if (occupied_beta <= 0 || static_cast<std::size_t>(occupied_beta) >= dimension) return;
  const auto first = occupied_beta > 1 ? static_cast<std::size_t>(occupied_beta - 2) : 0U;
  const auto last = min(dimension - 2, static_cast<std::size_t>(occupied_beta));
  for (auto orbital = first; orbital <= last; ++orbital) {
    const double gap = energies[orbital + 1] - energies[orbital];
    if (gap >= 0.0 && gap <= 1e-10) *tied = 1;
  }
}

__global__ void break_core_guess_ties_kernel(std::size_t dimension, double* core_guess) {
  const auto row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < dimension)
    core_guess[row * (dimension + 1)] += 1e-8 * static_cast<double>(row) / dimension;
}

__global__ void orient_core_guess_orbitals_kernel(std::size_t dimension, double* coefficients) {
  const auto column = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= dimension) return;
  double maximum = 0.0;
  for (std::size_t row = 0; row < dimension; ++row)
    maximum = fmax(maximum, fabs(coefficients[column * dimension + row]));
  for (std::size_t pivot = 0; pivot < dimension; ++pivot) {
    const double value = coefficients[column * dimension + pivot];
    if (fabs(value) < maximum * (1.0 - 1e-12)) continue;
    if (value < 0.0)
      for (std::size_t row = 0; row < dimension; ++row)
        coefficients[column * dimension + row] = -coefficients[column * dimension + row];
    return;
  }
}

__global__ void merge_grid_contributions_kernel(std::size_t elements, double* potential,
                                                double* totals, int* error,
                                                const double* nonlocal_potential,
                                                const double* nonlocal_totals,
                                                const int* nonlocal_error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
       index += std::size_t(blockDim.x) * gridDim.x)
    potential[index] += nonlocal_potential[index];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    totals[0] += nonlocal_totals[0];
    if (*nonlocal_error != 0) *error = *nonlocal_error;
  }
}

__global__ void reset_control_kernel(unsigned spins, int occupied_alpha, int occupied_beta,
                                     Control* control, std::uint8_t* enabled,
                                     std::uint8_t* spin_enabled) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *control = {};
  control->previous_energy = CUDART_INF;
  control->active = 1;
  *enabled = 1;
  spin_enabled[0] = static_cast<std::uint8_t>(occupied_alpha > 0);
  if (spins == 2) spin_enabled[1] = static_cast<std::uint8_t>(occupied_beta > 0);
}

__global__ void fock_kernel(std::size_t matrix, unsigned spins, const double* hcore,
                            const double* coulomb, const double* exchange,
                            double exchange_coefficient, const double* range_exchange,
                            double range_exchange_coefficient, const double* potential,
                            const std::uint8_t* enabled, double* fock) {
  if (enabled != nullptr && *enabled == 0) return;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < spins * matrix;
       i += std::size_t(blockDim.x) * gridDim.x) {
    const double exact = exchange != nullptr ? exchange_coefficient * exchange[i] : 0.0;
    const double range =
        range_exchange != nullptr ? range_exchange_coefficient * range_exchange[i] : 0.0;
    fock[i] = hcore[i % matrix] + coulomb[i % matrix] + exact + range + potential[i];
  }
}

__global__ void frontier_rotation_density_kernel(std::size_t dimension, const double* density,
                                                 const double* homo, const double* lumo,
                                                 double sine, double cosine, double* output) {
  const auto matrix = dimension * dimension;
  for (std::size_t element = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; element < matrix;
       element += std::size_t(blockDim.x) * gridDim.x) {
    const auto row = element / dimension, column = element % dimension;
    const double h_row = homo[row], h_column = homo[column];
    const double l_row = lumo[row], l_column = lumo[column];
    // 2(c'c'^T - hh^T) with c' = cos h + sin l; the S-trace change is zero.
    const double change = sine * sine * (l_row * l_column - h_row * h_column) +
                          sine * cosine * (h_row * l_column + l_row * h_column);
    output[element] = density[element] + 2.0 * change;
  }
}

__global__ void frontier_rotation_orbital_column_kernel(std::size_t dimension, const double* homo,
                                                        const double* lumo, double sine,
                                                        double cosine, double* output) {
  for (std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; row < dimension;
       row += std::size_t(blockDim.x) * gridDim.x) {
    output[row] = cosine * homo[row] + sine * lumo[row];
  }
}

__global__ void cold_start_fock_kernel(std::size_t elements, const double* physical_fock,
                                       double* previous_proposal, double* proposal, bool damp) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const double value =
        damp ? 0.5 * (physical_fock[index] + previous_proposal[index]) : physical_fock[index];
    previous_proposal[index] = proposal[index] = value;
  }
}

__global__ void stabilize_uks_kernel(std::size_t matrix, const double* overlap,
                                     const double* occupied_projector, const std::uint8_t* enabled,
                                     double* proposal_fock) {
  if (enabled != nullptr && *enabled == 0) return;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < 2 * matrix;
       i += std::size_t(blockDim.x) * gridDim.x)
    proposal_fock[i] += 0.1 * (overlap[i % matrix] - occupied_projector[i]);
}

__global__ void uks_frontier_gap_kernel(std::size_t dimension, std::size_t alpha, std::size_t beta,
                                        const double* energies, const std::uint8_t* enabled,
                                        Scalars* output) {
  if (!*enabled) return;
  const double alpha_gap =
      alpha && alpha < dimension ? energies[alpha] - energies[alpha - 1] : CUDART_INF;
  const double beta_gap = beta && beta < dimension
                              ? energies[dimension + beta] - energies[dimension + beta - 1]
                              : CUDART_INF;
  output->frontier_gap = fmin(alpha_gap, beta_gap);
}

__global__ void occupation_scores(std::size_t dimension, const double* metric,
                                  const double* projected, const std::uint8_t* enabled,
                                  double* scores) {
  if (!*enabled) return;
  const std::size_t orbital = blockIdx.x;
  __shared__ double partial[64];
  double fit = 0.0;
  for (std::size_t row = threadIdx.x; row < dimension; row += blockDim.x) {
    const auto entry = orbital * dimension + row;
    fit += metric[entry] * projected[entry];
  }
  partial[threadIdx.x] = fit;
  for (unsigned span = blockDim.x / 2; span; span /= 2) {
    __syncthreads();
    if (threadIdx.x < span) partial[threadIdx.x] += partial[threadIdx.x + span];
  }
  if (threadIdx.x == 0) scores[orbital] = partial[0];
}

__global__ void select_occupation(std::size_t dimension, int alpha, int beta, const double* scores,
                                  const std::uint8_t* enabled, double* selected) {
  if (!*enabled) return;
  const auto entry = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry >= 2 * dimension) return;
  const auto orbital = entry % dimension;
  const auto offset = entry - orbital;
  const auto occupied = static_cast<std::size_t>(offset == 0 ? alpha : beta);
  std::size_t rank = 0;
  for (std::size_t other = 0; other < dimension && rank < occupied; ++other)
    rank +=
        scf::solver::better_occupation_fit(scores[offset + other], other, scores[entry], orbital);
  selected[entry] = rank < occupied;
}

__global__ void order_occupation(std::size_t dimension, int alpha, int beta, const double* selected,
                                 const double* coefficients, const double* energies,
                                 const std::uint8_t* enabled, double* ordered_coefficients,
                                 double* ordered_energies) {
  if (!*enabled) return;
  const auto entry = std::size_t(blockIdx.x);
  const auto orbital = entry % dimension;
  const auto offset = entry - orbital;
  __shared__ std::size_t destination;
  if (threadIdx.x == 0) {
    const bool occupied = selected[entry] != 0.0;
    destination = offset + (occupied ? 0 : (offset == 0 ? alpha : beta));
    for (std::size_t other = 0; other < orbital; ++other)
      destination += (selected[offset + other] != 0.0) == occupied;
    if (energies) ordered_energies[destination] = energies[entry];
  }
  __syncthreads();
  for (std::size_t row = threadIdx.x; row < dimension; row += blockDim.x)
    ordered_coefficients[destination * dimension + row] = coefficients[entry * dimension + row];
}

__global__ void sum_spin_density_kernel(std::size_t matrix, const double* density,
                                        const std::uint8_t* enabled, double* total_density_out) {
  if (enabled != nullptr && *enabled == 0) return;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < matrix;
       idx += std::size_t(blockDim.x) * gridDim.x) {
    total_density_out[idx] = density[idx] + density[matrix + idx];
  }
}

__global__ void periodic_lowdin_charges_kernel(std::size_t n, std::size_t natoms,
                                               const std::uint32_t* ao_atom,
                                               const double* ionic_charges, const double* b_shift,
                                               const double* a_response, const double* sh_d,
                                               const double* s_half, const std::uint8_t* enabled,
                                               double* q_out, double* v_out, double* energy_out) {
  if (enabled != nullptr && *enabled == 0) return;
  for (std::size_t i = threadIdx.x; i < natoms; i += blockDim.x) q_out[i] = ionic_charges[i];
  __syncthreads();
  for (std::size_t mu = threadIdx.x; mu < n; mu += blockDim.x) {
    const double* shd_row = sh_d + mu * n;
    const double* sh_row = s_half + mu * n;
    double pop = 0.0;
    for (std::size_t nu = 0; nu < n; ++nu) pop += shd_row[nu] * sh_row[nu];
    atomicAdd(&q_out[ao_atom[mu]], -pop);
  }
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < natoms; i += blockDim.x) {
    const double bi = b_shift != nullptr ? b_shift[i] : 0.0;
    double aq = 0.0;
    if (a_response != nullptr) {
      const double* a_row = a_response + i * natoms;
      for (std::size_t j = 0; j < natoms; ++j) aq += a_row[j] * q_out[j];
    }
    v_out[i] = bi + aq;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double e_lin = 0.0;
    double e_quad = 0.0;
    for (std::size_t i = 0; i < natoms; ++i) {
      if (b_shift != nullptr) e_lin += q_out[i] * b_shift[i];
      if (a_response != nullptr) {
        const double* a_row = a_response + i * natoms;
        double aq = 0.0;
        for (std::size_t j = 0; j < natoms; ++j) aq += a_row[j] * q_out[j];
        e_quad += q_out[i] * aq;
      }
    }
    *energy_out = e_lin + 0.5 * e_quad;
  }
}

__global__ void periodic_lowdin_scale_rows_kernel(std::size_t n, const std::uint32_t* ao_atom,
                                                  const double* v_atom, const double* s_half,
                                                  const std::uint8_t* enabled, double* out) {
  if (enabled != nullptr && *enabled == 0) return;
  const std::size_t matrix = n * n;
  // Column-major storage: element idx = col * n + row scales row by v_atom[ao_atom[row]]
  // so out = diag(V) * S^{1/2} in column-major layout.
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < matrix;
       idx += std::size_t(blockDim.x) * gridDim.x) {
    const std::size_t row = idx % n;
    out[idx] = v_atom[ao_atom[row]] * s_half[idx];
  }
}

__global__ void periodic_lowdin_sub_fock_kernel(std::size_t n, unsigned spins, const double* df_mat,
                                                const std::uint8_t* enabled, double* fock) {
  if (enabled != nullptr && *enabled == 0) return;
  const std::size_t matrix = n * n;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < spins * matrix;
       idx += std::size_t(blockDim.x) * gridDim.x) {
    const std::size_t elem = idx % matrix;
    const std::size_t mu = elem / n;
    const std::size_t nu = elem - mu * n;
    fock[idx] -= 0.5 * (df_mat[elem] + df_mat[nu * n + mu]);
  }
}

__device__ void accumulate_diagnostic_trace(double value, double& sum, double& correction) {
  const double next = __dadd_rn(sum, value);
  correction += fabs(sum) >= fabs(value) ? (sum - next) + value : (value - next) + sum;
  sum = next;
}

// One fixed block owns the complete reduction. This uses bounded shared storage,
// needs no arena allocation, and has no arrival-order-dependent floating atomics.
// Both words of each compensated trace survive the ordered lane merge.
constexpr unsigned kDiagnosticThreads = 256;
struct DiagnosticPartial {
  double energy[3], correction[3];
  double error2[2], change2[2], electrons[2];
  double maximum_residual;
};

__global__ void diagnostic_kernel(std::size_t matrix, unsigned spins, const double* density,
                                  const double* proposal, const double* residual,
                                  const double* hcore, const double* overlap, const double* coulomb,
                                  const double* exchange, double exchange_coefficient,
                                  const double* range_exchange, double range_exchange_coefficient,
                                  const double* xc_totals, const int* xc_error, const int* jk_error,
                                  const int* range_jk_error, const int* nonlocal_domain_error,
                                  const int* nonlocal_pair_error, const int* solver_info,
                                  const std::uint8_t* enabled, Scalars* output,
                                  bool retain_orbital_gradient, bool retain_spin_overlap_trace,
                                  const double* periodic_energy = nullptr) {
  // The mask is immutable for this launch, so inactive blocks exit collectively.
  if (enabled != nullptr && *enabled == 0) return;
  __shared__ DiagnosticPartial partials[kDiagnosticThreads];
  DiagnosticPartial lane{};
  // Balanced contiguous partitions retain matrix source order within each spin.
  // Quotient/remainder bounds avoid overflowing matrix * lane for large inputs.
  const std::size_t quotient = matrix / blockDim.x;
  const std::size_t remainder = matrix % blockDim.x;
  const std::size_t begin =
      quotient * threadIdx.x + (threadIdx.x < remainder ? threadIdx.x : remainder);
  const std::size_t end = begin + quotient + (threadIdx.x < remainder ? 1 : 0);
  for (unsigned spin = 0; spin < spins; ++spin) {
    const auto offset = spin * matrix;
    for (std::size_t index = begin; index < end; ++index) {
      const double density_value = density[offset + index];
      const double change = proposal[offset + index] - density_value;
      accumulate_diagnostic_trace(density_value * hcore[index], lane.energy[0], lane.correction[0]);
      accumulate_diagnostic_trace(0.5 * density_value * coulomb[index], lane.energy[1],
                                  lane.correction[1]);
      if (exchange != nullptr)
        accumulate_diagnostic_trace(
            0.5 * density_value * exchange_coefficient * exchange[offset + index], lane.energy[2],
            lane.correction[2]);
      if (range_exchange != nullptr)
        accumulate_diagnostic_trace(
            0.5 * density_value * range_exchange_coefficient * range_exchange[offset + index],
            lane.energy[2], lane.correction[2]);
      lane.electrons[spin] += density_value * overlap[index];
      lane.error2[spin] += residual[offset + index] * residual[offset + index];
      lane.maximum_residual = fmax(lane.maximum_residual, fabs(residual[offset + index]));
      lane.change2[spin] += change * change;
    }
  }
  partials[threadIdx.x] = lane;
  __syncthreads();
  if (threadIdx.x != 0) return;

  DiagnosticPartial total{};
  for (unsigned index = 0; index < blockDim.x; ++index) {
    const auto& part = partials[index];
    for (unsigned term = 0; term < 3; ++term) {
      accumulate_diagnostic_trace(part.energy[term], total.energy[term], total.correction[term]);
      accumulate_diagnostic_trace(part.correction[term], total.energy[term],
                                  total.correction[term]);
    }
    for (unsigned spin = 0; spin < spins; ++spin) {
      total.electrons[spin] += part.electrons[spin];
      total.error2[spin] += part.error2[spin];
      total.change2[spin] += part.change2[spin];
    }
    total.maximum_residual = fmax(total.maximum_residual, part.maximum_residual);
  }
  Scalars result{};
  if (retain_orbital_gradient) result.orbital_gradient = output->orbital_gradient;
  if (retain_spin_overlap_trace) result.spin_overlap_trace = output->spin_overlap_trace;
  result.failure = (*xc_error != 0 ? 1 : 0) | (*jk_error != 0 ? 2 : 0) |
                   (range_jk_error != nullptr && *range_jk_error != 0 ? 16 : 0) |
                   (nonlocal_domain_error != nullptr && *nonlocal_domain_error != 0 ? 32 : 0) |
                   (nonlocal_pair_error != nullptr && *nonlocal_pair_error != 0 ? 64 : 0);
  result.xc = xc_totals[0];
  result.periodic_energy = periodic_energy != nullptr ? *periodic_energy : 0.0;
  result.grid_electrons[0] = xc_totals[1];
  result.grid_electrons[1] = xc_totals[2];
  result.one_electron = total.energy[0] + total.correction[0];
  result.hartree = total.energy[1] + total.correction[1];
  result.exact_exchange = total.energy[2] + total.correction[2];
  // Do not round the individual traces before summing the electronic energy.
  // Their low words can decide a strict energy gate even at stationary density.
  for (unsigned term = 0; term < 3; ++term) {
    accumulate_diagnostic_trace(total.energy[term], result.electronic_energy,
                                result.electronic_energy_correction);
    accumulate_diagnostic_trace(total.correction[term], result.electronic_energy,
                                result.electronic_energy_correction);
  }
  accumulate_diagnostic_trace(result.xc, result.electronic_energy,
                              result.electronic_energy_correction);
  if (periodic_energy != nullptr) {
    accumulate_diagnostic_trace(result.periodic_energy, result.electronic_energy,
                                result.electronic_energy_correction);
  }
  result.maximum_residual = total.maximum_residual;
  for (unsigned spin = 0; spin < spins; ++spin) {
    const double error2 = total.error2[spin], change2 = total.change2[spin];
    const double electrons = total.electrons[spin];
    if (solver_info[spin] != 0) result.failure |= 4;
    if (!isfinite(error2) || !isfinite(change2) || !isfinite(electrons)) result.failure |= 8;
    result.residual = fmax(result.residual, sqrt(error2 / matrix));
    result.density_change = fmax(result.density_change, sqrt(change2 / matrix));
    result.residual_rms += error2 / matrix / spins;
    result.density_rms += change2 / matrix / spins;
    if (spins == 1)
      result.electrons[0] = result.electrons[1] = 0.5 * electrons;
    else
      result.electrons[spin] = electrons;
  }
  result.residual_rms = sqrt(result.residual_rms);
  result.density_rms = sqrt(result.density_rms);
  if (!isfinite(result.one_electron) || !isfinite(result.hartree) ||
      !isfinite(result.exact_exchange) || !isfinite(result.xc) || !isfinite(result.periodic_energy))
    result.failure |= 8;
  *output = result;
}

__global__ void spin_overlap_trace_kernel(std::size_t n, const double* overlap_density,
                                          const std::uint8_t* enabled, Scalars* output) {
  if (enabled != nullptr && *enabled == 0) return;
  __shared__ double partial_sum[kDiagnosticThreads];
  __shared__ double partial_corr[kDiagnosticThreads];
  const std::size_t matrix = n * n;
  const double* alpha_sd = overlap_density;
  const double* beta_sd = overlap_density + matrix;
  const std::size_t quotient = matrix / blockDim.x;
  const std::size_t remainder = matrix % blockDim.x;
  const std::size_t begin =
      quotient * threadIdx.x + (threadIdx.x < remainder ? threadIdx.x : remainder);
  const std::size_t end = begin + quotient + (threadIdx.x < remainder ? 1 : 0);
  double sum = 0.0;
  double corr = 0.0;
  for (std::size_t index = begin; index < end; ++index) {
    const std::size_t row = index / n;
    const std::size_t col = index - row * n;
    accumulate_diagnostic_trace(alpha_sd[index] * beta_sd[col * n + row], sum, corr);
  }
  partial_sum[threadIdx.x] = sum;
  partial_corr[threadIdx.x] = corr;
  __syncthreads();
  if (threadIdx.x != 0) return;
  double total_sum = 0.0;
  double total_corr = 0.0;
  for (unsigned lane = 0; lane < blockDim.x; ++lane) {
    accumulate_diagnostic_trace(partial_sum[lane], total_sum, total_corr);
    accumulate_diagnostic_trace(partial_corr[lane], total_sum, total_corr);
  }
  output->spin_overlap_trace = total_sum + total_corr;
}

__global__ void advance_kernel(std::size_t matrix, unsigned spins, double nuclear_repulsion,
                               int occupied_alpha, int occupied_beta, double energy_tolerance,
                               double density_tolerance, unsigned max_iterations, bool warm_updates,
                               Scalars* current, Control* control, const double* proposal,
                               double* density, double* warm, std::uint8_t* enabled,
                               std::uint8_t* spin_enabled) {
  __shared__ int active_at_entry;
  __shared__ int copy_density;
  __shared__ int publish_warm;
  // All threads must observe one entry decision before thread zero can make
  // this iteration terminal; late warps still owe their warm-density copies.
  if (threadIdx.x == 0) active_at_entry = control->active;
  __syncthreads();
  if (active_at_entry == 0) return;
  if (threadIdx.x == 0) {
    copy_density = 0;
    publish_warm = 0;
    const auto iteration = control->iterations + 1U;
    const double energy = nuclear_repulsion + current->periodic_energy + current->one_electron +
                          current->hartree + current->exact_exchange + current->xc;
    const double change = detail::electronic_energy_change(
        current->electronic_energy, current->electronic_energy_correction, control->previous_energy,
        control->previous_energy_correction);
    current->energy_change = change;
    control->iterations = iteration;
    bool failed = current->failure != 0 || !isfinite(energy);
    if (fabs(current->electrons[0] - occupied_alpha) > 1e-8 ||
        fabs(current->electrons[1] - occupied_beta) > 1e-8)
      failed = true;
    if (failed) {
      control->failed = 1;
      control->converged = 0;
      control->active = 0;
    } else {
      const bool converged = iteration > 1 && change < energy_tolerance &&
                             current->density_change < density_tolerance &&
                             current->residual < fmin(1e-9, density_tolerance) &&
                             current->maximum_residual < fmin(1e-9, density_tolerance);
      control->converged = converged ? 1 : 0;
      control->active = (!converged && iteration < max_iterations) ? 1 : 0;
      copy_density = control->active;
      publish_warm = control->converged && warm_updates;
      control->previous_energy = current->electronic_energy;
      control->previous_energy_correction = current->electronic_energy_correction;
    }
    *enabled = static_cast<std::uint8_t>(control->active != 0);
    spin_enabled[0] = static_cast<std::uint8_t>(control->active != 0 && occupied_alpha > 0);
    if (spins == 2)
      spin_enabled[1] = static_cast<std::uint8_t>(control->active != 0 && occupied_beta > 0);
  }
  __syncthreads();
  const std::size_t elements = spins * matrix;
  for (std::size_t i = threadIdx.x; i < elements; i += blockDim.x) {
    if (publish_warm) warm[i] = density[i];
    if (copy_density) density[i] = proposal[i];
  }
}
}  // namespace

void reset_control(cudaStream_t stream, unsigned spins, int occupied_alpha, int occupied_beta,
                   Control* control, std::uint8_t* enabled, std::uint8_t* spin_enabled) {
  reset_control_kernel<<<1, 1, 0, stream>>>(spins, occupied_alpha, occupied_beta, control, enabled,
                                            spin_enabled);
}

void assemble_fock(cudaStream_t stream, std::size_t n, unsigned spins, const double* hcore,
                   const double* coulomb, const double* exchange, double exchange_coefficient,
                   const double* range_exchange, double range_exchange_coefficient,
                   const double* potential, const std::uint8_t* enabled, double* fock) {
  const auto blocks = std::min<std::size_t>((spins * n * n + 127) / 128, 65535);
  fock_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      n * n, spins, hcore, coulomb, exchange, exchange_coefficient, range_exchange,
      range_exchange_coefficient, potential, enabled, fock);
}

void sum_spin_density(cudaStream_t stream, std::size_t matrix, const double* density,
                      const std::uint8_t* enabled, double* total_density_out) {
  const auto blocks = std::min<std::size_t>((matrix + 127) / 128, 65535);
  sum_spin_density_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      matrix, density, enabled, total_density_out);
}

void periodic_lowdin_charges_and_potential(cudaStream_t stream, std::size_t n, std::size_t natoms,
                                           const std::uint32_t* ao_atom,
                                           const double* ionic_charges, const double* b_shift,
                                           const double* a_response, const double* sh_d,
                                           const double* s_half, const std::uint8_t* enabled,
                                           double* scratch_q, double* scratch_v,
                                           double* periodic_energy_out) {
  periodic_lowdin_charges_kernel<<<1, 256, 0, stream>>>(n, natoms, ao_atom, ionic_charges, b_shift,
                                                        a_response, sh_d, s_half, enabled,
                                                        scratch_q, scratch_v, periodic_energy_out);
}

void periodic_lowdin_scale_rows(cudaStream_t stream, std::size_t n, const std::uint32_t* ao_atom,
                                const double* v_atom, const double* s_half,
                                const std::uint8_t* enabled, double* out) {
  const auto blocks = std::min<std::size_t>((n * n + 127) / 128, 65535);
  periodic_lowdin_scale_rows_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      n, ao_atom, v_atom, s_half, enabled, out);
}

void periodic_lowdin_sub_fock(cudaStream_t stream, std::size_t n, unsigned spins,
                              const double* df_mat, const std::uint8_t* enabled, double* fock) {
  const auto blocks = std::min<std::size_t>((spins * n * n + 127) / 128, 65535);
  periodic_lowdin_sub_fock_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      n, spins, df_mat, enabled, fock);
}

void merge_grid_contributions(cudaStream_t stream, std::size_t elements, double* potential,
                              double* totals, int* error, const double* nonlocal_potential,
                              const double* nonlocal_totals, const int* nonlocal_error) {
  const auto blocks = std::min<std::size_t>((elements + 127) / 128, 65535);
  merge_grid_contributions_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      elements, potential, totals, error, nonlocal_potential, nonlocal_totals, nonlocal_error);
}

void core_guess_frontier_tie(cudaStream_t stream, std::size_t dimension, int occupied_beta,
                             const double* energies, int* tied) {
  core_guess_frontier_tie_kernel<<<1, 1, 0, stream>>>(dimension, occupied_beta, energies, tied);
}

void break_core_guess_ties(cudaStream_t stream, std::size_t dimension, double* core_guess) {
  break_core_guess_ties_kernel<<<static_cast<unsigned>((dimension + 127) / 128), 128, 0, stream>>>(
      dimension, core_guess);
}

void orient_core_guess_orbitals(cudaStream_t stream, std::size_t dimension, double* coefficients) {
  orient_core_guess_orbitals_kernel<<<static_cast<unsigned>((dimension + 127) / 128), 128, 0,
                                      stream>>>(dimension, coefficients);
}

void frontier_rotation_density(cudaStream_t stream, std::size_t dimension, const double* density,
                               const double* homo, const double* lumo, double angle,
                               double* output) {
  const auto blocks = std::min<std::size_t>((dimension * dimension + 127) / 128, 65535);
  frontier_rotation_density_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      dimension, density, homo, lumo, std::sin(angle), std::cos(angle), output);
}

void frontier_rotation_orbital_column(cudaStream_t stream, std::size_t dimension,
                                      const double* homo, const double* lumo, double angle,
                                      double* output) {
  const auto blocks = std::min<std::size_t>((dimension + 127) / 128, 65535);
  frontier_rotation_orbital_column_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      dimension, homo, lumo, std::sin(angle), std::cos(angle), output);
}

void cold_start_fock(cudaStream_t stream, std::size_t elements, const double* physical_fock,
                     double* previous_proposal, double* proposal, bool damp) {
  const auto blocks = std::min<std::size_t>((elements + 127) / 128, 65535);
  cold_start_fock_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      elements, physical_fock, previous_proposal, proposal, damp);
}

void stabilize_uks_proposal(cudaStream_t stream, std::size_t n, const double* overlap,
                            const double* occupied_projector, const std::uint8_t* enabled,
                            double* proposal_fock) {
  const auto blocks = std::min<std::size_t>((2 * n * n + 127) / 128, 65535);
  stabilize_uks_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
      n * n, overlap, occupied_projector, enabled, proposal_fock);
}

__global__ void orbital_gradient_kernel(std::size_t matrix, const double* residual,
                                        const std::uint8_t* enabled, Scalars* output) {
  if (enabled != nullptr && *enabled == 0) return;
  __shared__ double partials[kDiagnosticThreads];
  double sum = 0.0;
  for (std::size_t index = threadIdx.x; index < matrix; index += blockDim.x)
    sum += residual[index] * residual[index];
  partials[threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.x != 0) return;
  double total = 0.0;
  for (unsigned index = 0; index < blockDim.x; ++index) total += partials[index];
  output->orbital_gradient = sqrt(0.5 * total);
}

void orbital_gradient(cudaStream_t stream, std::size_t n, const double* transformed_residual,
                      const std::uint8_t* enabled, Scalars* output) {
  orbital_gradient_kernel<<<1, kDiagnosticThreads, 0, stream>>>(n * n, transformed_residual,
                                                                enabled, output);
}

void spin_overlap_trace(cudaStream_t stream, std::size_t n, const double* overlap_density,
                        const std::uint8_t* enabled, Scalars* output) {
  spin_overlap_trace_kernel<<<1, kDiagnosticThreads, 0, stream>>>(n, overlap_density, enabled,
                                                                  output);
}

void diagnostics(cudaStream_t stream, std::size_t n, unsigned spins, const double* density,
                 const double* proposal, const double* residual, const double* hcore,
                 const double* overlap, const double* coulomb, const double* exchange,
                 double exchange_coefficient, const double* range_exchange,
                 double range_exchange_coefficient, const double* xc_totals, const int* xc_error,
                 const int* jk_error, const int* range_jk_error, const int* nonlocal_domain_error,
                 const int* nonlocal_pair_error, const int* solver_info,
                 const std::uint8_t* enabled, Scalars* output, bool retain_orbital_gradient,
                 bool retain_spin_overlap_trace, const double* periodic_energy) {
  diagnostic_kernel<<<1, kDiagnosticThreads, 0, stream>>>(
      n * n, spins, density, proposal, residual, hcore, overlap, coulomb, exchange,
      exchange_coefficient, range_exchange, range_exchange_coefficient, xc_totals, xc_error,
      jk_error, range_jk_error, nonlocal_domain_error, nonlocal_pair_error, solver_info, enabled,
      output, retain_orbital_gradient, retain_spin_overlap_trace, periodic_energy);
}

void uks_frontier_gap(cudaStream_t stream, std::size_t dimension, int alpha, int beta,
                      const double* energies, const std::uint8_t* enabled, Scalars* output) {
  uks_frontier_gap_kernel<<<1, 1, 0, stream>>>(dimension, alpha, beta, energies, enabled, output);
}

void follow_uks_root(cudaStream_t stream, std::size_t dimension, int alpha, int beta,
                     const double* metric_coefficients, const double* projected_coefficients,
                     const double* coefficients, const double* energies,
                     const std::uint8_t* enabled, double* scores, double* selected,
                     double* ordered_coefficients, double* ordered_energies) {
  constexpr unsigned threads = 64;
  const auto orbitals = static_cast<unsigned>(2 * dimension);
  occupation_scores<<<orbitals, threads, 0, stream>>>(dimension, metric_coefficients,
                                                      projected_coefficients, enabled, scores);
  select_occupation<<<(orbitals + threads - 1) / threads, threads, 0, stream>>>(
      dimension, alpha, beta, scores, enabled, selected);
  order_occupation<<<orbitals, threads, 0, stream>>>(dimension, alpha, beta, selected, coefficients,
                                                     energies, enabled, ordered_coefficients,
                                                     ordered_energies);
}

void advance(cudaStream_t stream, std::size_t n, unsigned spins, double nuclear_repulsion,
             int occupied_alpha, int occupied_beta, double energy_tolerance,
             double density_tolerance, unsigned max_iterations, bool warm_updates, Scalars* current,
             Control* control, const double* proposal, double* density, double* warm,
             std::uint8_t* enabled, std::uint8_t* spin_enabled) {
  advance_kernel<<<1, 256, 0, stream>>>(n * n, spins, nuclear_repulsion, occupied_alpha,
                                        occupied_beta, energy_tolerance, density_tolerance,
                                        max_iterations, warm_updates, current, control, proposal,
                                        density, warm, enabled, spin_enabled);
}
}  // namespace generativeqc::dft::cuda_ks_detail
