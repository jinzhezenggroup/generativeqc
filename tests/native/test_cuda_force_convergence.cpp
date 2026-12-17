/** Physical stationarity must survive tiny DIIS steps, localized spin errors,
 * nonfinite entries and inactive neighbors. Run only in a Slurm allocation. */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "scf/cuda/df_scf_kernels.hpp"
#include "scf/cuda/direct_density_bounds.hpp"
#include "scf/cuda/scf_constants.hpp"
#include "scf/cuda/scf_convergence_kernels.hpp"
#include "scf/cuda/scf_diis_kernels.hpp"
#include "scf/cuda/scf_incremental_policy.cuh"
#include "scf/cuda/scf_matrix_kernels.hpp"

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template <class T>
struct Device {
  T* data{};
  std::size_t size{};
  explicit Device(const std::vector<T>& values) : size(values.size()) {
    check(cudaMalloc(&data, size * sizeof(T)));
    check(cudaMemcpy(data, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> read() const {
    std::vector<T> values(size);
    check(cudaMemcpy(values.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
  }
};

/** Compare the actual density-bound reduction with independent scalar shell
 * blocks. Tiny/partial warps, multi-iteration walks, inactive neighbors and
 * opposite-spin cancellation must all reach the shared-memory handoff safely. */
void check_density_bounds(unsigned spins, unsigned threads, bool masked, bool tiny) {
  using namespace generativeqc::scf::cuda_execution;
  const unsigned systems = tiny ? 1 : 3, n = tiny ? 2 : 35, matrix = n * n;
  const std::vector<unsigned> shell_sizes =
      tiny ? std::vector<unsigned>{1, 1} : std::vector<unsigned>{1, 3, 6, 10, 15};
  const unsigned shells = shell_sizes.size();
  std::vector<std::int64_t> offsets{0};
  std::vector<std::int32_t> first, second, owners;
  for (unsigned system = 0; system < systems; ++system) {
    for (unsigned shell = 0; shell < shells; ++shell) {
      offsets.push_back(offsets.back() + shell_sizes[shell]);
      for (unsigned other = 0; other <= shell; ++other) {
        first.push_back(system * shells + shell);
        second.push_back(system * shells + other);
        owners.push_back(system);
      }
    }
  }
  std::vector<double> values(static_cast<std::size_t>(systems) * spins * matrix);
  for (std::size_t element = 0; element < values.size(); ++element)
    values[element] = (static_cast<int>((element * 17) % 257) - 128) / 64.0;
  const std::vector<std::uint8_t> mask =
      tiny ? std::vector<std::uint8_t>{1} : std::vector<std::uint8_t>{1, 0, 1};
  Device<std::int64_t> device_offsets(offsets);
  Device<std::int32_t> device_first(first), device_second(second), device_owners(owners);
  Device<double> density(values);
  Device<std::uint8_t> active(mask);
  Device<ShellPairDensityBounds> bounds(std::vector<ShellPairDensityBounds>(first.size()));
  DeviceBatch batch{};
  batch.batch_size = systems;
  batch.direct_nbf = n;
  batch.total_shell_pairs = first.size();
  batch.shell_direct_ao_offsets = device_offsets.data;
  batch.shell_pair_first = device_first.data;
  batch.shell_pair_second = device_second.data;
  batch.shell_pair_systems = device_owners.data;
  // Match the production captured iteration as well as its tiny shell blocks.
  cudaStream_t stream{};
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_reduce_shell_pair_density_bounds_kernel(
      spins == 2, first.size(), threads, 3 * threads * sizeof(double), stream, batch, density.data,
      masked ? active.data : nullptr, bounds.data);
  check(cudaGetLastError());
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  check(cudaGraphLaunch(executable, stream));
  check(cudaStreamSynchronize(stream));
  check(cudaGraphExecDestroy(executable));
  check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
  const auto actual = bounds.read();
  const auto stride = static_cast<std::int64_t>(n);
  const auto matrix_stride = static_cast<std::int64_t>(matrix);
  const auto spin_count = static_cast<std::int64_t>(spins);
  for (std::size_t pair = 0; pair < first.size(); ++pair) {
    const auto system = static_cast<std::int64_t>(owners[pair]);
    ShellPairDensityBounds expected{};
    if (!masked || mask[static_cast<std::size_t>(system)]) {
      for (auto row = offsets[first[pair]]; row < offsets[first[pair] + 1]; ++row)
        for (auto column = offsets[second[pair]]; column < offsets[second[pair] + 1]; ++column) {
          const auto i = row - system * stride, j = column - system * stride;
          for (const auto element : {i * stride + j, j * stride + i}) {
            const double alpha =
                values[static_cast<std::size_t>(system * spin_count * matrix_stride + element)];
            const double beta = spins == 2
                                    ? values[static_cast<std::size_t>(
                                          (system * spin_count + 1) * matrix_stride + element)]
                                    : 0;
            expected.coulomb = std::max(expected.coulomb, std::abs(alpha + beta));
            expected.exchange_alpha = std::max(expected.exchange_alpha, std::abs(alpha));
            expected.exchange_beta = std::max(expected.exchange_beta, std::abs(beta));
          }
        }
    }
    if (actual[pair].coulomb != expected.coulomb ||
        actual[pair].exchange_alpha != expected.exchange_alpha ||
        actual[pair].exchange_beta != expected.exchange_beta)
      throw std::runtime_error("density-bound reduction changed a scalar shell-block maximum");
  }
}

void check_convergence(unsigned spins, bool retain, bool require_physical, bool approximate,
                       double tolerance, double energy_tolerance = 1e-12,
                       double allowed_residual = 0.0, bool qualified_owner = false) {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned n = 8, batch = 6;
  const std::size_t size = static_cast<std::size_t>(spins) * n * n;
  const double bound = allowed_residual > 0 ? allowed_residual : std::min(1e-8, tolerance);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> residual(batch * size, 0);
  const double peaks[]{bound / 2, bound, 3 * bound, nan, std::numeric_limits<double>::infinity(),
                       nan};
  for (unsigned i = 0; i < batch; ++i) residual[(i + 1) * size - 1] = peaks[i];
  Device<double> d_residual(residual), density(std::vector<double>(batch * size, 0.25)),
      next(std::vector<double>(batch * size, 0.25 + 1e-12)), energy(std::vector<double>(batch, -1)),
      previous(std::vector<double>(batch, -1)), change(std::vector<double>(batch, nan)),
      rms(std::vector<double>(batch, nan));
  Device<std::uint8_t> active(std::vector<std::uint8_t>{1, 1, 1, 1, 1, 0}),
      converged(std::vector<std::uint8_t>(batch, 0));
  Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 1));
  Device<std::uint32_t> census(std::vector<std::uint32_t>{0, 0, 1, 1, 0, 0});
  const auto launch = [spins](auto... arguments) {
    if (spins == 1)
      launch_update_convergence_kernel(arguments...);
    else
      launch_update_uhf_convergence_kernel(arguments...);
  };
  launch(retain, batch, 32, 0, nullptr, batch, n, energy_tolerance, tolerance, false, energy.data,
         previous.data, next.data, density.data, active.data, converged.data, iterations.data,
         change.data, rms.data, require_physical ? d_residual.data : nullptr,
         approximate ? census.data : nullptr, qualified_owner, nullptr, nullptr);
  check(cudaGetLastError());
  const auto flags = converged.read();
  const auto counts = iterations.read();
  const auto density_out = density.read();
  for (unsigned i = 0; i < batch; ++i) {
    const bool expected = i < 5 && (!require_physical || i < 2 || (approximate && i < 4));
    if (flags[i] != expected || counts[i] != (i == 5 ? 1U : 2U))
      throw std::runtime_error("tiny density step bypassed the physical force criterion");
    const double expected_density = i == 5 || (retain && expected) ? 0.25 : 0.25 + 1e-12;
    if (density_out[i * size] != expected_density)
      throw std::runtime_error("physical convergence changed density-retention semantics");
  }

  if (require_physical && !approximate) {
    // Exercise the fitted owner independently with the same adversarial
    // residuals, including unsupported loose UHF and unqualified RHF owners.
    Device<double> df_alpha(std::vector<double>(batch * n * n, 0.25)),
        df_beta(std::vector<double>(batch * n * n, 0.25)),
        df_next(std::vector<double>(batch * n * n, 0.25 + 1e-12)),
        df_previous(std::vector<double>(batch, -1));
    Device<std::uint8_t> df_active(std::vector<std::uint8_t>{1, 1, 1, 1, 1, 0}),
        df_converged(std::vector<std::uint8_t>(batch, 0));
    Device<std::uint32_t> df_iterations(std::vector<std::uint32_t>(batch, 1));
    if (spins == 1)
      generativeqc::scf::cuda_df::launch_update_device_convergence_kernel(
          batch, 32, 0, nullptr, batch, n, energy_tolerance, tolerance, energy.data,
          df_previous.data, df_next.data, df_alpha.data, df_active.data, df_converged.data,
          df_iterations.data, change.data, rms.data, d_residual.data, qualified_owner);
    else
      generativeqc::scf::cuda_df::launch_update_device_uhf_convergence_kernel(
          batch, 32, 0, nullptr, batch, n, energy_tolerance, tolerance, energy.data,
          df_previous.data, df_next.data, df_next.data, df_alpha.data, df_beta.data, df_active.data,
          df_converged.data, df_iterations.data, change.data, rms.data, d_residual.data);
    check(cudaGetLastError());
    if (df_converged.read() != flags)
      throw std::runtime_error("direct and DF owner admission disagree");
  }

  // The rebuilt force determinant must be checked separately: iteration
  // acceptance says nothing about a later projection's physical residual.
  Device<std::uint8_t> final_active(std::vector<std::uint8_t>{1, 1, 1, 1, 1, 0}),
      final_converged(std::vector<std::uint8_t>{1, 1, 1, 1, 1, 0});
  Device<std::uint32_t> tested(std::vector<std::uint32_t>{0});
  // The kernel reports per-item participation separately from the aggregate
  // counter so callers can distinguish inactive items from rejected ones.
  Device<std::uint8_t> tested_items(std::vector<std::uint8_t>(batch, 0));
  launch_validate_force_residual_kernel(nullptr, batch, spins, n, tolerance, d_residual.data,
                                        final_active.data, final_converged.data, tested.data,
                                        tested_items.data, energy_tolerance, qualified_owner);
  check(cudaGetLastError());
  if (final_converged.read() != std::vector<std::uint8_t>{1, 1, 0, 0, 0, 0} ||
      final_active.read() != std::vector<std::uint8_t>{1, 1, 0, 0, 0, 0} || tested.read()[0] != 5 ||
      tested_items.read() != std::vector<std::uint8_t>{1, 1, 1, 1, 1, 0})
    throw std::runtime_error("force validation missed a bad determinant or lost rejected work");
}
/** Independent fixtures from the 768-AO diagnosis plus adversarial states.
 * Both kernel families must reach the same verdict, including first-step
 * baseline admission, localized beta residuals and nonfinite observations. */
void check_direct_df_acceptance(unsigned spins) {
  constexpr unsigned n = 8, batch = 11;
  const std::size_t matrix = n * n, size = spins * matrix;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> energies(batch, -2431.0), baselines(batch, -2431.0),
      residual(batch * size, 0.0), density(batch * size, 0.25), next(batch * size, 0.25 + 1e-12);
  baselines[0] += 4.55e-12;  // Measured DF third-step scale: within the common guard.
  baselines[1] += 2.01e-10;  // Measured seed-to-canonical scale: still rejected.
  baselines[2] = infinity;   // An absent baseline is not a zero energy change.
  energies[3] = nan;
  for (std::size_t k = 4 * size; k < 5 * size; ++k) next[k] += 2e-10;
  residual[6 * size - 1] = 2e-10;  // UHF error lies only in beta.
  residual[7 * size - 1] = nan;
  energies[7] = infinity;
  next[9 * size - 1] = nan;
  // Item 9 has a valid baseline at iteration zero; item 10 is inactive and
  // must preserve its counters/flags even though every input is invalid.
  energies[10] = baselines[10] = nan;
  const std::vector<std::uint8_t> expected{1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0};
  for (bool fitted : {false, true}) {
    Device<double> d_energy(energies), previous(baselines), d_residual(residual),
        change(std::vector<double>(batch, nan)), rms(std::vector<double>(batch, nan));
    std::vector<std::uint8_t> mask(batch, 1);
    mask.back() = 0;
    Device<std::uint8_t> active(mask), converged(std::vector<std::uint8_t>(batch, 0));
    Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 0));
    if (!fitted) {
      Device<double> current(density), proposal(next);
      const auto launch = [spins](auto... arguments) {
        if (spins == 1)
          generativeqc::scf::cuda_execution::launch_update_convergence_kernel(arguments...);
        else
          generativeqc::scf::cuda_execution::launch_update_uhf_convergence_kernel(arguments...);
      };
      launch(false, batch, 32, 0, nullptr, batch, n, 1e-12, 1e-10, true, d_energy.data,
             previous.data, proposal.data, current.data, active.data, converged.data,
             iterations.data, change.data, rms.data, d_residual.data, nullptr, false, nullptr,
             nullptr);
      check(cudaGetLastError());
    } else {
      std::vector<double> alpha(batch * matrix), beta(batch * matrix), next_alpha(batch * matrix),
          next_beta(batch * matrix);
      for (unsigned item = 0; item < batch; ++item)
        for (std::size_t k = 0; k < matrix; ++k) {
          alpha[item * matrix + k] = density[item * size + k];
          next_alpha[item * matrix + k] = next[item * size + k];
          if (spins == 2) {
            beta[item * matrix + k] = density[item * size + matrix + k];
            next_beta[item * matrix + k] = next[item * size + matrix + k];
          }
        }
      Device<double> da(alpha), db(beta), na(next_alpha), nb(next_beta);
      if (spins == 1)
        generativeqc::scf::cuda_df::launch_update_device_convergence_kernel(
            batch, 32, 0, nullptr, batch, n, 1e-12, 1e-10, d_energy.data, previous.data, na.data,
            da.data, active.data, converged.data, iterations.data, change.data, rms.data,
            d_residual.data);
      else
        generativeqc::scf::cuda_df::launch_update_device_uhf_convergence_kernel(
            batch, 32, 0, nullptr, batch, n, 1e-12, 1e-10, d_energy.data, previous.data, na.data,
            nb.data, da.data, db.data, active.data, converged.data, iterations.data, change.data,
            rms.data, d_residual.data);
      check(cudaGetLastError());
    }
    if (converged.read() != expected)
      throw std::runtime_error("direct/DF RHF/UHF acceptance differs from independent fixtures");
    const auto changes = change.read();
    if (!(changes[0] > 1e-12 && changes[0] < 1e-11) || !std::isinf(changes[2]))
      throw std::runtime_error("roundoff policy hid the raw energy delta or missing baseline");
    const auto counts = iterations.read();
    if (counts.back() != 0 ||
        !std::all_of(counts.begin(), counts.end() - 1, [](auto value) { return value == 1; }))
      throw std::runtime_error("shared acceptance changed work counts or inactive isolation");
  }
}
/** Exercise the real multi-CTA controller and convergence kernels together.
 * A manufactured stationary tail must retire deltas, reject a reconstructed
 * baseline, and require consecutive full evaluations. Neighbors retain their
 * own warm/coarse/invalid/inactive state, for both spin and density lifetimes. */
void check_incremental_energy_refinement(unsigned spins, bool retain, bool standard,
                                         unsigned reduction_threads = 32) {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned batch = 10, basis_size = 16;
  const double tolerance = standard ? 1e-5 : 1e-9;
  const double energy_tolerance = standard ? 1e-9 : 1e-12;
  const double physical_tolerance = standard && spins == 1 ? 1e-5 : std::min(1e-8, tolerance);
  const std::size_t matrix_size = basis_size * basis_size;
  const std::size_t vector_size = spins * matrix_size;
  const std::size_t total = batch * vector_size;
  const unsigned blocks = static_cast<unsigned>((total + 127) / 128);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> energies(batch, -1200.0), baselines(batch, -1200.0);
  baselines[0] += 1e-6;
  baselines[8] += 1e-6;
  energies[6] = nan;
  std::vector<double> residual(total, 0.0), proposal(total, 0.25 + 1e-12);
  residual[2 * vector_size - 1] = physical_tolerance / 2;
  residual[4 * vector_size - 1] = 20 * physical_tolerance;
  residual[5 * vector_size - 1] = nan;
  residual[9 * vector_size - 1] = physical_tolerance / 2;
  residual[10 * vector_size - 1] = physical_tolerance / 2;
  proposal[8 * vector_size - 1] += 20 * tolerance * std::sqrt(static_cast<double>(vector_size));
  Device<double> energy(energies), previous(baselines), physical(residual), next(proposal),
      density(std::vector<double>(total, 0.25)), change(std::vector<double>(batch, nan)),
      rms(std::vector<double>(batch, nan));
  Device<std::uint8_t> active(std::vector<std::uint8_t>{1, 1, 1, 1, 0, 1, 1, 1, 1, 1}),
      converged(std::vector<std::uint8_t>(batch, 0)), full(std::vector<std::uint8_t>(batch, 0));
  Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 0)),
      updates(std::vector<std::uint32_t>{2, 2, 0, 2, 2, 2, 2, 2, 0, 0}),
      census(std::vector<std::uint32_t>{0, 0, 0, 0, 0, 1, 0, 0, 0, 0});
  Device<unsigned long long> full_count(std::vector<unsigned long long>(batch, 0)),
      delta_count(std::vector<unsigned long long>{2, 2, 0, 2, 2, 2, 2, 2, 0, 2});
  const auto launch = [spins](auto... arguments) {
    if (spins == 1)
      launch_update_convergence_kernel(arguments...);
    else
      launch_update_uhf_convergence_kernel(arguments...);
  };
  const auto converge = [&] {
    launch(retain, batch, reduction_threads, 0, nullptr, batch, basis_size, energy_tolerance,
           tolerance, true, energy.data, previous.data, next.data, density.data, active.data,
           converged.data, iterations.data, change.data, rms.data, physical.data, census.data,
           standard, updates.data, delta_count.data);
    check(cudaGetLastError());
  };
  converge();
  auto states = updates.read();
  auto flags = converged.read();
  const auto baseline_after = previous.read();
  if (states[0] != kIncrementalDirectJkFullEnergyRefinement ||
      states[1] != kIncrementalDirectJkFullEnergyRefinement || flags[0] || flags[1] ||
      !std::isinf(baseline_after[0]) || !std::isinf(baseline_after[1]) ||
      !(change.read()[0] > 1e-9))
    throw std::runtime_error("stationary delta tail retained a reconstructed energy baseline");
  if (flags[2] != 1 || states[2] != kIncrementalDirectJkFullEnergyRefinement || states[3] != 2 ||
      states[4] != 2 || states[5] != 2 || states[6] != 2 || states[7] != 2 || flags[3] ||
      flags[4] || flags[6] || flags[7] || iterations.read()[4] != 0)
    throw std::runtime_error("full-energy fallback contaminated a neighboring item");
  if (states[8] != kIncrementalDirectJkFullEnergyRefinement ||
      states[9] != kIncrementalDirectJkFullEnergyRefinement || flags[8] || flags[9] ||
      baseline_after[8] != energies[8] || baseline_after[9] != energies[9])
    throw std::runtime_error("stationary full evaluation lost its usable energy baseline");

  const double full_provider_value = std::nextafter(1.0, 0.0);
  Device<double> hcore(std::vector<double>(batch * matrix_size, 0.5)),
      anchor_density(std::vector<double>(total, 97.0)),
      anchor_fock(std::vector<double>(total, 98.0)), delta(std::vector<double>(total, 99.0)),
      fock(std::vector<double>(total, full_provider_value)),
      maximum(std::vector<double>(batch, 0.0));
  for (unsigned full_iteration = 1; full_iteration <= 2; ++full_iteration) {
    launch_prepare_incremental_direct_jk_kernel(
        blocks, 128, 0, nullptr, batch, spins, basis_size, 0, 0.0, rms.data, density.data,
        hcore.data, active.data, anchor_density.data, anchor_fock.data, delta.data, updates.data,
        full.data, full_count.data, delta_count.data, maximum.data);
    check(cudaGetLastError());
    const auto inputs = delta.read();
    const auto densities = density.read();
    if (full.read()[0] != 1 || full.read()[1] != 1 ||
        !std::equal(inputs.begin(), inputs.begin() + 2 * vector_size, densities.begin()))
      throw std::runtime_error("full-only fallback fed a density delta to the provider");
    launch_finalize_incremental_direct_jk_kernel(
        blocks, 128, 0, nullptr, batch, spins, basis_size, true, density.data, hcore.data,
        active.data, anchor_density.data, anchor_fock.data, fock.data, updates.data, full.data);
    check(cudaGetLastError());
    states = updates.read();
    const auto provider_result = fock.read();
    if (!std::all_of(provider_result.begin(), provider_result.begin() + 2 * vector_size,
                     [=](double value) { return value == full_provider_value; }))
      throw std::runtime_error("full fallback changed the provider's physical Fock");
    const auto full_counts = full_count.read();
    const auto delta_counts = delta_count.read();
    if (states[0] != kIncrementalDirectJkFullEnergyRefinement ||
        states[1] != kIncrementalDirectJkFullEnergyRefinement || full_counts[0] != full_iteration ||
        full_counts[1] != full_iteration || delta_counts[0] != 2 || delta_counts[1] != 2 ||
        full_counts[4] != 0 || anchor_density.read()[4 * vector_size] != 97.0)
      throw std::runtime_error("full-energy fallback was not sticky or lost work accounting");
    converge();
    flags = converged.read();
    const bool expected_convergence = full_iteration == 2;
    if (flags[0] != expected_convergence || flags[1] != expected_convergence)
      throw std::runtime_error("fallback did not require two consecutive full Focks");
    if (!flags[8] || !flags[9] || delta_count.read()[8] != 0 || delta_count.read()[9] != 2 ||
        full_count.read()[8] != 1 || full_count.read()[9] != 1)
      throw std::runtime_error("stationary full-energy tail introduced unnecessary delta work");
  }
}

/** Near-stationary deltas retire before acceptance. Neither a full baseline nor
 * full-only mode may turn the phase-selection margin into a stopping margin. */
void check_incremental_approach(unsigned spins, bool standard, bool density_limited,
                                unsigned reduction_threads = 32) {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned batch = 3, basis_size = 8;
  const double tolerance = standard ? 1e-5 : 1e-9;
  const double energy_tolerance = standard ? 1e-9 : 1e-12;
  const double physical_tolerance = standard && spins == 1 ? 1e-5 : std::min(1e-8, tolerance);
  const std::size_t vector_size = spins * basis_size * basis_size;
  std::vector<double> residual(batch * vector_size, 0.0);
  std::vector<double> proposal(batch * vector_size, 0.25);
  for (unsigned item = 0; item < batch; ++item) {
    if (density_limited)
      proposal[item * vector_size] += 5 * tolerance * std::sqrt(static_cast<double>(vector_size));
    else
      residual[item * vector_size] = 5 * physical_tolerance;
  }
  Device<double> energy(std::vector<double>(batch, -1200.0)),
      previous(std::vector<double>(batch, -1200.0)), physical(residual), next(proposal),
      density(std::vector<double>(batch * vector_size, 0.25)),
      change(std::vector<double>(batch, 0.0)), rms(std::vector<double>(batch, 0.0));
  Device<std::uint8_t> active(std::vector<std::uint8_t>(batch, 1)),
      converged(std::vector<std::uint8_t>(batch, 0));
  Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 0)),
      updates(std::vector<std::uint32_t>{2, 0, 0});
  Device<unsigned long long> delta_count(std::vector<unsigned long long>{2, 2, 0});
  const auto launch = [spins](auto... arguments) {
    if (spins == 1)
      launch_update_convergence_kernel(arguments...);
    else
      launch_update_uhf_convergence_kernel(arguments...);
  };
  for (unsigned evaluation = 0; evaluation < 3; ++evaluation) {
    const std::vector<double> unchanged_density(batch * vector_size, 0.25);
    check(cudaMemcpy(density.data, unchanged_density.data(),
                     unchanged_density.size() * sizeof(double), cudaMemcpyHostToDevice));
    launch(false, batch, reduction_threads, 0, nullptr, batch, basis_size, energy_tolerance,
           tolerance, true, energy.data, previous.data, next.data, density.data, active.data,
           converged.data, iterations.data, change.data, rms.data, physical.data, nullptr, standard,
           updates.data, delta_count.data);
    check(cudaGetLastError());
    if (updates.read() !=
            std::vector<std::uint32_t>(batch, kIncrementalDirectJkFullEnergyRefinement) ||
        converged.read() != std::vector<std::uint8_t>(batch, 0))
      throw std::runtime_error("early full-only selection relaxed the physical acceptance gates");
    if (evaluation == 0 && (!std::isinf(previous.read()[0]) || previous.read()[1] != -1200.0 ||
                            previous.read()[2] != -1200.0))
      throw std::runtime_error("early refinement confused full and delta energy baselines");
  }
}
/** Independent scalar RMS/retention oracle for the actual 32/256 launchers.
 * Residual peaks sit in the matrix tail, including other warps and nonfinite
 * entries. The exact density boundary is dyadic; other deltas include signed
 * cancellation and a serial long-double sum independent of the device tree. */
void check_rhf_matrix_walk(unsigned n, unsigned reduction_threads, bool retain, bool graph,
                           unsigned residual_route = 0) {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned batch = 7;
  const auto matrix = static_cast<std::size_t>(n) * n;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  const double tolerance = std::ldexp(1.0, -24), physical_bound = 1e-8;
  std::vector<double> old(batch * matrix), proposal(batch * matrix), residual(batch * matrix, 0.0);
  std::vector<long double> square(batch, 0.0L);
  for (unsigned item = 0; item < batch; ++item) {
    for (std::size_t k = 0; k < matrix; ++k) {
      const auto index = item * matrix + k;
      old[index] = item == 1 ? 0.0 : (k % 2 ? -0.25 : 0.25);
      proposal[index] = old[index] + (static_cast<int>(k % 13) - 6) * 1e-12;
      if (item == 1) proposal[index] = tolerance;
      if (item == batch - 1) {
        old[index] = nan;
        proposal[index] = 97.0;
      }
      const double delta = proposal[index] - old[index];
      square[item] += static_cast<long double>(delta) * delta;
    }
  }
  residual[3 * matrix - 1] = physical_bound;
  residual[4 * matrix - 1] = std::nextafter(physical_bound, infinity);
  residual[5 * matrix - 1] = nan;
  residual[6 * matrix - 1] = infinity;
  residual[7 * matrix - 1] = nan;
  Device<double> density(old), next(proposal), physical(residual),
      energy(std::vector<double>(batch, -1.0)), previous(std::vector<double>(batch, -1.0)),
      change(std::vector<double>(batch, -7.0)), rms(std::vector<double>(batch, -8.0));
  Device<std::uint8_t> active(std::vector<std::uint8_t>{1, 1, 1, 1, 1, 1, 0}),
      converged(std::vector<std::uint8_t>{0, 0, 0, 0, 0, 0, 9});
  Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 3)),
      census(std::vector<std::uint32_t>(batch, 1));
  const auto launch = [&](cudaStream_t stream) {
    launch_update_convergence_kernel(
        retain, batch, reduction_threads, 0, stream, batch, n, 1e-12, tolerance, false, energy.data,
        previous.data, next.data, density.data, active.data, converged.data, iterations.data,
        change.data, rms.data, residual_route == 1 ? nullptr : physical.data,
        residual_route == 2 ? census.data : nullptr);
    check(cudaGetLastError());
  };
  if (graph) {
    cudaStream_t stream{};
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch(stream);
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(captured));
    check(cudaStreamDestroy(stream));
  } else {
    launch(nullptr);
  }
  const auto flags = converged.read(), mask = active.read();
  const auto count = iterations.read();
  const auto current = density.read(), rms_out = rms.read(), delta_energy = change.read(),
             baseline = previous.read();
  for (unsigned item = 0; item < batch; ++item) {
    const bool inactive = item == batch - 1;
    const bool accepted = !inactive && item != 1 && (item < 3 || residual_route != 0);
    if (flags[item] != (inactive ? 9 : accepted) || mask[item] != (!inactive && !accepted) ||
        count[item] != (inactive ? 3U : 4U) || baseline[item] != -1.0 ||
        delta_energy[item] != (inactive ? -7.0 : 0.0))
      throw std::runtime_error("RHF block reduction changed scalar acceptance or inactive state");
    const double expected_rms = std::sqrt(static_cast<double>(square[item] / matrix));
    // Positive-square accumulation: bound multiply/add rounds per thread,
    // the fixed warp/block trees, division and sqrt via gamma_k. This compares
    // arithmetic only; it never changes the kernel's physical stopping limit.
    const double unit_roundoff = std::numeric_limits<double>::epsilon() / 2;
    const auto steps = 2 * ((matrix + reduction_threads - 1) / reduction_threads) + 14;
    const double gamma = steps * unit_roundoff / (1 - steps * unit_roundoff);
    if ((inactive && rms_out[item] != -8.0) ||
        (!inactive && (!std::isfinite(rms_out[item]) || rms_out[item] < 0.0 ||
                       std::abs(rms_out[item] - expected_rms) > 4 * gamma * expected_rms)))
      throw std::runtime_error("RHF block RMS differs from independent full-matrix arithmetic");
    for (std::size_t k = 0; k < matrix; ++k) {
      const auto index = item * matrix + k;
      const double expected = inactive || (retain && accepted) ? old[index] : proposal[index];
      if (!(current[index] == expected || (std::isnan(current[index]) && std::isnan(expected))))
        throw std::runtime_error("RHF block copy lost a matrix tail or converged density");
    }
  }
}
void check_reference_diis_scaling() {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned matrix_size = 4, history = 3;
  for (const double scale : {1.0, 1e-10, 1e-100, 1e100}) {
    Device<double> fock{std::vector<double>(matrix_size)},
        residual{std::vector<double>(matrix_size)};
    Device<double> fock_history{std::vector<double>(matrix_size * history)};
    Device<double> residual_history{std::vector<double>(matrix_size * history)};
    Device<double> system{std::vector<double>((history + 1) * (history + 1))};
    Device<double> coefficients{std::vector<double>(history + 1)};
    Device<double> effective{std::vector<double>(matrix_size)};
    Device<std::uint32_t> count({0}), head({0});
    Device<std::uint8_t> active({1});
    for (unsigned sample = 1; sample <= 6; ++sample) {
      const std::vector<double> matrix{3.0 * sample - 2.0, 0, 0, 4.0 * sample - 1.0};
      const std::vector<double> error{0, scale * sample, -scale * sample, 0};
      check(cudaMemcpy(fock.data, matrix.data(), matrix_size * sizeof(double),
                       cudaMemcpyHostToDevice));
      check(cudaMemcpy(residual.data, error.data(), matrix_size * sizeof(double),
                       cudaMemcpyHostToDevice));
      launch_update_diis_kernel(1, 32, 0, nullptr, 1, 2, 1, history, fock.data, residual.data,
                                active.data, fock_history.data, residual_history.data, system.data,
                                coefficients.data, count.data, head.data, effective.data, true);
      const auto result = effective.read();
      if (sample >= 2 && (std::abs(result[0] + 2.0) > 1e-10 || std::abs(result[3] + 1.0) > 1e-10))
        throw std::runtime_error(
            "physical-reference DIIS lost scale invariance or ring retirement");
    }
  }
}

void check_reference_residual_diagnostics() {
  using namespace generativeqc::scf::cuda_execution;
  for (const double scale : {0.0, 1e-200, 1e-10, 1.0, 1e200}) {
    std::vector<double> values(37, 0.0);
    values[0] = scale;
    values[36] = -2 * scale;
    Device<double> residual(values), result({-1.0});
    launch_physical_residual_rms(nullptr, values.size(), residual.data, result.data);
    const double expected = std::hypot(values[0], values[36]) / std::sqrt(double(values.size()));
    if (std::abs(result.read()[0] - expected) > std::abs(expected) * 1e-14)
      throw std::runtime_error("physical commutator diagnostic overflowed or underflowed");
  }
  for (const double nonfinite :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    Device<double> residual({0.0, nonfinite}), result({0.0});
    launch_physical_residual_rms(nullptr, residual.size, residual.data, result.data);
    if (std::isfinite(result.read()[0]))
      throw std::runtime_error("nonfinite physical residual was hidden in diagnostics");
  }
}

void check_reference_startup(bool retain, unsigned threads, unsigned basis_size) {
  using namespace generativeqc::scf::cuda_execution;
  const std::size_t matrix_size = static_cast<std::size_t>(basis_size) * basis_size;
  for (const unsigned before : {0U, kReferenceStartupIterations - 1, kReferenceStartupIterations}) {
    std::vector<double> initial(2 * matrix_size, 97.0), next(2 * matrix_size, -4.0);
    std::fill_n(initial.begin(), matrix_size, 0.0);
    std::fill_n(next.begin(), matrix_size, 0.0);
    initial[0] = 2.0;
    next[matrix_size - 1] = 2.0;
    Device<double> density(initial), proposal(next);
    Device<double> physical(std::vector<double>(2 * matrix_size, 0.0));
    Device<double> energy({-1, -1}), previous({-1, -1}), change({-1, -1}), rms({-1, -1});
    Device<std::uint8_t> active({1, 0}), converged({0, 0});
    Device<std::uint32_t> iterations({before, 0}), history({3, 7}), head({2, 5});
    launch_update_convergence_kernel(
        retain, 2, threads, 0, nullptr, 2, basis_size, 1e-9, 0.1, true, energy.data, previous.data,
        proposal.data, density.data, active.data, converged.data, iterations.data, change.data,
        rms.data, physical.data, nullptr, false, nullptr, nullptr, {history.data, head.data});
    const bool mixed = before < kReferenceStartupIterations;
    const auto values = density.read();
    if (converged.read()[0] || std::abs(rms.read()[0] - std::sqrt(8.0 / matrix_size)) > 1e-14)
      throw std::runtime_error("startup mixing manufactured density convergence");
    for (std::size_t element = 0; element < values.size(); ++element) {
      const double expected = element >= matrix_size ? initial[element]
                              : mixed                ? 0.5 * (initial[element] + next[element])
                                                     : next[element];
      if (values[element] != expected)
        throw std::runtime_error("cold reference lost convex density or inactive neighbor");
    }
    if (history.read()[0] != (mixed ? 0U : 3U) || head.read()[0] != (mixed ? 0U : 2U) ||
        history.read()[1] != 7 || head.read()[1] != 5)
      throw std::runtime_error("startup DIIS retirement escaped its bounded active item");
  }
  for (const double delta : {1e-12, 1e-2}) {
    Device<double> density({1, 0, 0, 1}), proposal({1 + delta, 0, 0, 1 - delta});
    Device<double> physical({0, 0, 0, 0});
    Device<double> energy({-1}), previous({-1}), change({-1}), rms({-1});
    Device<std::uint8_t> active({1}), converged({0});
    Device<std::uint32_t> iterations({0}), history({3}), head({2});
    launch_update_convergence_kernel(
        retain, 1, threads, 0, nullptr, 1, 2, 1e-9, 1e-10, true, energy.data, previous.data,
        proposal.data, density.data, active.data, converged.data, iterations.data, change.data,
        rms.data, physical.data, nullptr, false, nullptr, nullptr, {history.data, head.data});
    const bool accepted = delta < 1e-10;
    const auto values = density.read();
    if (bool(converged.read()[0]) != accepted || bool(active.read()[0]) == accepted)
      throw std::runtime_error("small cold-reference proposals changed acceptance");
    if (values[0] != (retain && accepted ? 1 : 1 + delta) ||
        values[3] != (retain && accepted ? 1 : 1 - delta))
      throw std::runtime_error("cold startup changed the retained converged density/Fock pair");
    if (history.read()[0] != 3 || head.read()[0] != 2)
      throw std::runtime_error("small cold-reference proposals unnecessarily retired DIIS");
  }
}
void check_orbital_gradient_convergence(unsigned threads, bool retain, bool graph,
                                        bool fitted = false) {
  using namespace generativeqc::scf::cuda_execution;
  constexpr unsigned basis_size = 33, batch = 5, matrix = basis_size * basis_size;
  constexpr double energy_tolerance = 1e-9;
  const double gradient_tolerance = std::sqrt(energy_tolerance);
  std::vector<double> values(batch * matrix, 0.0);
  for (unsigned item = 0; item < batch; ++item) {
    const double entry = (item == 0 ? 0.5 : 2.0) * gradient_tolerance / std::sqrt(basis_size - 1.0);
    for (unsigned column = 1; column < basis_size; ++column) {
      values[item * matrix + column] = entry;
      values[item * matrix + column * basis_size] = -entry;
    }
  }
  values[3 * matrix - 1] = std::numeric_limits<double>::quiet_NaN();
  values[4 * matrix - 1] = std::numeric_limits<double>::infinity();
  Device<double> residual(values), density(std::vector<double>(batch * matrix, 0.25)),
      next(std::vector<double>(batch * matrix, 0.25 + 2e-5)),
      energy(std::vector<double>(batch, -1.0)), previous(std::vector<double>(batch, -1.0)),
      change(std::vector<double>(batch, 0.0)), rms(std::vector<double>(batch, 0.0));
  Device<std::uint8_t> active(std::vector<std::uint8_t>{1, 1, 1, 1, 0}),
      converged(std::vector<std::uint8_t>(batch, 0));
  Device<std::uint32_t> iterations(std::vector<std::uint32_t>(batch, 0));
  const auto launch = [&](cudaStream_t stream) {
    if (fitted) {
      generativeqc::scf::cuda_df::launch_update_device_convergence_kernel(
          batch, 32, 0, stream, batch, basis_size, energy_tolerance, 1e-5, energy.data,
          previous.data, next.data, density.data, active.data, converged.data, iterations.data,
          change.data, rms.data, residual.data, true, true);
    } else {
      launch_update_convergence_kernel(retain, batch, threads, 0, stream, batch, basis_size,
                                       energy_tolerance, 1e-5, false, energy.data, previous.data,
                                       next.data, density.data, active.data, converged.data,
                                       iterations.data, change.data, rms.data, residual.data,
                                       nullptr, false, nullptr, nullptr, {}, true);
    }
    check(cudaGetLastError());
  };
  if (graph) {
    cudaStream_t stream{};
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch(stream);
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(captured));
    check(cudaStreamDestroy(stream));
  } else {
    launch(nullptr);
  }
  if (converged.read() != std::vector<std::uint8_t>{1, 0, 0, 0, 0})
    throw std::runtime_error("physical MO-gradient convergence did not use the full norm");
  Device<std::uint8_t> final_active(std::vector<std::uint8_t>{1, 1, 1, 1, 0}),
      final_converged(std::vector<std::uint8_t>{1, 1, 1, 1, 9}),
      tested(std::vector<std::uint8_t>(batch, 0));
  Device<std::uint32_t> count(std::vector<std::uint32_t>(1, 0));
  launch_validate_force_residual_kernel(nullptr, batch, 1, basis_size, 1e-5, residual.data,
                                        final_active.data, final_converged.data, count.data,
                                        tested.data, energy_tolerance, false, true);
  check(cudaGetLastError());
  if (final_converged.read() != std::vector<std::uint8_t>{1, 0, 0, 0, 9} || count.read()[0] != 4)
    throw std::runtime_error("final physical MO-gradient validation disagrees with iteration");
}
}  // namespace

int main(int argc, char** argv) {
  const bool block_only = argc == 2 && std::string_view(argv[1]) == "--rhf-block-convergence";
  if (argc != 1 && !block_only) return 2;
  if (!block_only && !std::getenv("SLURM_JOB_ID")) return 77;
  try {
    check(cudaSetDevice(0));
    for (unsigned threads : {32U, 256U})
      for (bool retain : {false, true})
        for (bool graph : {false, true}) check_orbital_gradient_convergence(threads, retain, graph);
    for (bool graph : {false, true}) check_orbital_gradient_convergence(32, false, graph, true);
    if (block_only) {
      for (unsigned threads : {32U, 256U}) {
        for (bool retain : {false, true}) {
          for (unsigned basis_size : {2U, 17U})
            check_reference_startup(retain, threads, basis_size);
          for (unsigned n : {1U, 3U, 17U, 33U, 768U})
            for (bool graph : {false, true}) check_rhf_matrix_walk(n, threads, retain, graph);
          for (unsigned route : {1U, 2U}) check_rhf_matrix_walk(33, threads, retain, true, route);
          for (bool standard : {false, true})
            check_incremental_energy_refinement(1, retain, standard, threads);
        }
        for (bool standard : {false, true})
          for (bool density_limited : {false, true})
            check_incremental_approach(1, standard, density_limited, threads);
      }
      std::cout << "RHF 32/256 matrix-walk and energy-refinement controls passed\n";
      return 0;
    }
    check_reference_diis_scaling();
    check_reference_residual_diagnostics();
    for (unsigned threads : {32U, 256U})
      for (bool retain : {false, true})
        for (unsigned basis_size : {2U, 17U}) check_reference_startup(retain, threads, basis_size);
    for (unsigned spins : {1U, 2U})
      for (unsigned threads : {32U, 128U, 256U})
        for (bool masked : {false, true})
          for (bool tiny : {false, true}) check_density_bounds(spins, threads, masked, tiny);
    for (unsigned spins : {1U, 2U})
      for (bool standard : {false, true})
        for (bool density_limited : {false, true})
          check_incremental_approach(spins, standard, density_limited);
    for (unsigned spins : {1U, 2U})
      for (bool retain : {false, true})
        for (bool standard : {false, true})
          check_incremental_energy_refinement(spins, retain, standard);
    for (unsigned spins : {1U, 2U}) check_direct_df_acceptance(spins);
    for (unsigned spins : {1U, 2U})
      for (bool retain : {false, true})
        for (bool physical : {false, true})
          for (bool approximate : {false, true})
            for (double tolerance : {1e-10, 1e-6})
              check_convergence(spins, retain, physical, approximate, tolerance);
    // Standard admits a bounded residual; a tight energy request restores the
    // original ceiling. Check both iteration and rebuilt-force consumers,
    // including localized beta errors, NaNs and inactive neighbors.
    for (unsigned spins : {1U, 2U}) {
      check_convergence(spins, true, true, false, 1e-5, 1e-9, spins == 1 ? 1e-5 : 1e-8, true);
      // Explicit loose controls do not qualify ECP/unknown owners. UHF stays
      // strict even if a caller accidentally supplies restricted admission.
      check_convergence(spins, true, true, false, 1e-5, 1e-9, 1e-8, false);
      check_convergence(spins, true, true, false, 1e-5, 1e-12, 1e-8);
    }
    std::cout << "Physical force convergence and final-state rejection passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
