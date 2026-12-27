#include "scf/stationary_integral_gradient.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "dft/ao_grid.hpp"
#include "generated_native_range_force.hpp"
#include "generated_stationary_integral_weights.hpp"
#include "integrals/coulomb_derivative_envelope.hpp"
#include "integrals/ecp.hpp"
#include "integrals/eri_symmetry.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_usage.hpp"
#include "runtime/web_threads.hpp"
#include "scf/fock_prepared.hpp"

namespace generativeqc::scf {
namespace {
using ForceEnvelope = integrals::CoulombDerivativeEnvelope;

std::size_t canonical_pair_index(std::size_t first, std::size_t second) noexcept {
  if (first < second) std::swap(first, second);
  return first * (first + 1) / 2 + second;
}

/** The optional table fits in the workspace released by the one-electron
 * sources. Invalid or out-of-domain shells are never screened. */
std::vector<ForceEnvelope::FirstOrders> force_pair_bounds(const core::System& system,
                                                          std::size_t available_bytes) {
  constexpr std::size_t maximum_shells = 720;
  const auto count = system.shells.size();
  if (system.basis_representation != core::kCartesianBasis || !count || count > maximum_shells)
    return {};
  const auto pairs = canonical_pair_index(count, 0);
  if (pairs > available_bytes / sizeof(ForceEnvelope::FirstOrders)) return {};
  try {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::vector<ForceEnvelope::FirstOrders> bounds(pairs, {infinity, infinity});
    if (runtime::vector_bytes(bounds) > available_bytes) return {};
    for (std::size_t first = 0; first < count; ++first)
      for (std::size_t second = 0; second <= first; ++second) {
        const auto& left = system.shells[first];
        const auto& right = system.shells[second];
        if (left.primitives.size() > 16 || right.primitives.size() > 16) continue;
        if (const auto pair =
                ForceEnvelope::first_order_pair(left, right, system.atoms[left.atom_index].position,
                                                system.atoms[right.atom_index].position))
          bounds[canonical_pair_index(first, second)] = *pair;
      }
    return bounds;
  } catch (const std::bad_alloc&) {
    return {};
  }
}

double omitted_force_bound(double previous, double integral_bound,
                           std::span<const double> weights) {
  double maximum = 0;
  for (const auto weight : weights) {
    if (!std::isfinite(weight)) return std::numeric_limits<double>::infinity();
    maximum = std::max(maximum, std::abs(weight));
  }
  return ForceEnvelope::upper(previous + ForceEnvelope::upper(integral_bound * maximum));
}
}  // namespace

bool cpu_stationary_direct_force_work_admitted(const core::System& system, bool hybrid,
                                               std::size_t grid_points,
                                               std::size_t tile_points) noexcept {
  try {
    if (!tile_points) return false;
    std::size_t primitive_sum = 0;
    for (const auto& shell : system.shells) {
      if (shell.angular_momentum > 3) return false;
      for (const auto& expansion :
           molecule::ao_expansions(shell.angular_momentum, system.basis_representation))
        primitive_sum = runtime::size_add(
            primitive_sum, runtime::size_mul(shell.primitives.size(), expansion.size()));
    }
    const auto atoms = system.atoms.size();
    if (!atoms) return false;
    const auto pairs = runtime::size_mul(atoms, atoms - 1) / 2;
    const auto square = runtime::size_mul(primitive_sum, primitive_sum);
    const auto records = runtime::size_add(
        pairs,
        runtime::size_add(runtime::size_mul(hybrid ? 2 : 1, runtime::size_mul(square, square)),
                          runtime::size_mul(runtime::size_add(atoms, 2), square)));
    const auto tiles = runtime::size_add(grid_points / tile_points,
                                         static_cast<std::size_t>(grid_points % tile_points != 0));
    const auto visits =
        runtime::size_mul(pairs, runtime::size_add(runtime::size_mul(2, grid_points), tiles));
    // Source work is streamed; a historical qualification size is not a
    // mathematical capability limit. Check representability, then let owned
    // workspace and the caller's resource ledger admit the actual buffers.
    (void)records;
    (void)visits;
    return true;
  } catch (...) {
    return false;
  }
}

std::size_t cpu_stationary_direct_integral_gradient_capacity(const core::System& system,
                                                             bool hybrid, bool unrestricted,
                                                             bool include_ecp_residual) {
  using runtime::size_add;
  using runtime::size_mul;
  const auto basis = molecule::ao_count(system);
  const auto matrix = size_mul(basis, basis);
  const auto coordinates = size_mul(system.atoms.size(), 3);
  std::size_t largest_shell{};
  for (const auto& shell : system.shells)
    largest_shell = std::max(largest_shell, molecule::shell_ao_count(shell.angular_momentum,
                                                                     system.basis_representation));
  const auto largest_pair = size_mul(largest_shell, largest_shell);
  const auto largest_quartet = size_mul(largest_pair, largest_pair);
  const auto elements =
      size_add(size_add(size_mul(matrix, unrestricted ? 7 : 3), size_mul(coordinates, 6)),
               size_mul(size_add(largest_quartet, 12), hybrid ? 2 : 1));
  const auto offsets = size_mul(size_add(system.shells.size(), 1), sizeof(std::size_t));
  auto base = size_add(size_mul(elements, sizeof(double)), offsets);
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t nshells = system.shells.size();
  const std::size_t pair_count = (nshells % 2 == 0) ? size_mul(nshells / 2, size_add(nshells, 1))
                                                    : size_mul(nshells, (nshells + 1) / 2);
  const unsigned web_nthreads = runtime::web_threads::worker_count(pair_count);
  if (web_nthreads > 1U) {
    const std::size_t pair_table_bytes = size_mul(pair_count, sizeof(std::array<std::size_t, 2>));
    const std::size_t source_bytes = size_mul(size_mul(4, coordinates), sizeof(double));
    const std::size_t worker_quartet_bytes =
        size_mul(size_add(largest_quartet, 12), size_mul(hybrid ? 2 : 1, sizeof(double)));
    const std::size_t per_worker_bytes = size_add(source_bytes, worker_quartet_bytes);
    const std::size_t threaded_extra = size_add(
        pair_table_bytes, size_mul(static_cast<std::size_t>(web_nthreads), per_worker_bytes));
    base = size_add(base, threaded_extra);
  }
#endif
  return size_add(base,
                  include_ecp_residual ? integrals::ecp_gradient_workspace_capacity(system) : 0);
}

CpuStationaryIntegralGradient cpu_stationary_integral_gradient(
    const PreparedFockPlan& target, std::span<const double> density,
    std::span<const double> weighted_density, std::size_t maximum_numeric_bytes,
    std::span<const double> beta_density, std::span<const double> beta_weighted_density,
    CpuStationaryForceScreening screening, bool include_ecp_residual,
    CpuStationaryForceExchange exchange) {
  const auto& strategy = target.strategy();
  const bool hybrid =
      strategy.spec.exchange.present && exchange == CpuStationaryForceExchange::PreparedFullRange;
  const auto exact = [](const FockTermSpec& term) {
    return !term.present || (term.approximation == FockApproximation::Exact &&
                             term.op == FockOperator::FullRange && term.omega == 0.0);
  };
  const bool unrestricted = strategy.spec.spin == FockSpin::Unrestricted;
  if (strategy.backend != FockBackend::Cpu ||
      (strategy.spec.spin != FockSpin::Restricted && !unrestricted) ||
      !exact(strategy.spec.coulomb) || !exact(strategy.spec.exchange) ||
      !strategy.spec.coulomb.present || strategy.spec.coulomb.coefficient != 1.0 ||
      (strategy.spec.exchange.present && (!std::isfinite(strategy.spec.exchange.coefficient) ||
                                          strategy.spec.exchange.coefficient >= 0.0)))
    throw std::invalid_argument("stationary GGA integral weights disagree with the prepared model");
  const auto& system = target.system();
  if (!cpu_stationary_direct_force_work_admitted(system, hybrid, 0, 1))
    throw std::invalid_argument("stationary Direct integral work exceeds its qualified envelope");
  const auto nbf = target.one_electron().nbf;
  const auto matrix = runtime::size_mul(nbf, nbf);
  const auto ncoord = runtime::size_mul(system.atoms.size(), 3);
  const auto valid_matrix = [matrix](std::span<const double> values) {
    return values.size() == matrix && std::all_of(values.begin(), values.end(), [](double value) {
             return std::isfinite(value);
           });
  };
  if (!valid_matrix(density) || !valid_matrix(weighted_density) ||
      (unrestricted ? (!valid_matrix(beta_density) || !valid_matrix(beta_weighted_density))
                    : (!beta_density.empty() || !beta_weighted_density.empty())))
    throw std::invalid_argument("stationary Direct D/W is inconsistent or nonfinite");
  // Admit before allocating offsets or weights. The checked-grid ECP fallback
  // uses the same producer-specific bound here as in preparation.
  const auto capacity = cpu_stationary_direct_integral_gradient_capacity(
      system, hybrid, unrestricted, include_ecp_residual);
  if (capacity > maximum_numeric_bytes) throw std::bad_alloc();
  runtime::host_trace::Region trace("cpu_direct_stationary_integrals", nbf);
  std::vector<std::size_t> offsets;
  offsets.reserve(runtime::size_add(system.shells.size(), 1));
  offsets.push_back(0);
  std::size_t largest_shell = 0;
  for (const auto& shell : system.shells) {
    const auto count =
        molecule::ao_expansions(shell.angular_momentum, system.basis_representation).size();
    offsets.push_back(runtime::size_add(offsets.back(), count));
    largest_shell = std::max(largest_shell, count);
  }
  if (offsets.back() != nbf) throw std::invalid_argument("stationary Direct AO ordering mismatch");
  const auto largest_pair = runtime::size_mul(largest_shell, largest_shell);
  const auto largest_quartet = runtime::size_mul(largest_pair, largest_pair);
  CpuStationaryIntegralGradient result;
  result.numeric_capacity = capacity;
  result.sources.assign(runtime::size_mul(4, ncoord), 0.0);
  std::vector<double> flattened_density, flattened_weighted_density;
  std::span<const double> source_density = density, source_weighted_density = weighted_density;
  if (unrestricted) {
    flattened_density.resize(runtime::size_mul(2, matrix));
    flattened_weighted_density.resize(flattened_density.size());
    std::copy(density.begin(), density.end(), flattened_density.begin());
    std::copy(beta_density.begin(), beta_density.end(), flattened_density.begin() + matrix);
    std::copy(weighted_density.begin(), weighted_density.end(), flattened_weighted_density.begin());
    std::copy(beta_weighted_density.begin(), beta_weighted_density.end(),
              flattened_weighted_density.begin() + matrix);
    source_density = flattened_density;
    source_weighted_density = flattened_weighted_density;
  }
  {
    std::vector<double> hcore_weights(matrix), pulay_weights(matrix);
    for (std::size_t left = 0; left < nbf; ++left)
      for (std::size_t right = 0; right < nbf; ++right) {
        const std::int64_t indices[]{static_cast<std::int64_t>(left),
                                     static_cast<std::int64_t>(right)};
        const auto slot = left * nbf + right;
        hcore_weights[slot] =
            unrestricted ? generated::pbe_uks::one_electron(
                               source_density.data(), source_weighted_density.data(), nbf, indices)
                         : generated::pbe::one_electron(
                               source_density.data(), source_weighted_density.data(), nbf, indices);
        pulay_weights[slot] =
            unrestricted ? generated::pbe_uks::overlap_pulay(
                               source_density.data(), source_weighted_density.data(), nbf, indices)
                         : generated::pbe::overlap_pulay(
                               source_density.data(), source_weighted_density.data(), nbf, indices);
      }
    const std::vector<double> zeros(matrix, 0.0);
    const auto hcore = [&] {
      runtime::host_trace::Region phase("cpu_stationary_hcore", nbf);
      return integrals::contract_weighted_one_electron_derivative(system, zeros, hcore_weights,
                                                                  false, include_ecp_residual);
    }();
    const auto pulay = [&] {
      runtime::host_trace::Region phase("cpu_stationary_pulay", nbf);
      return integrals::contract_weighted_one_electron_derivative(system, pulay_weights, zeros,
                                                                  false);
    }();
    std::copy(hcore.begin(), hcore.end(), result.sources.begin());
    std::copy(pulay.begin(), pulay.end(), result.sources.begin() + ncoord);
  }
  const auto base_retained_capacity = runtime::vector_capacities(
      offsets, result.sources, flattened_density, flattened_weighted_density);
  const auto quartet_weight_bytes =
      runtime::size_mul(runtime::size_mul(hybrid ? 2 : 1, largest_quartet), sizeof(double));
  const auto quartet_output_bytes = runtime::size_mul(hybrid ? 24 : 12, sizeof(double));
  const auto with_output = runtime::size_add(
      runtime::size_add(base_retained_capacity, quartet_weight_bytes), quartet_output_bytes);
  const auto bounds =
      screening == CpuStationaryForceScreening::Conservative && with_output < capacity
          ? force_pair_bounds(system, capacity - with_output)
          : std::vector<ForceEnvelope::FirstOrders>{};
  const auto shared_retained =
      runtime::size_add(base_retained_capacity, runtime::vector_bytes(bounds));
  const auto serial_peak = runtime::size_add(
      runtime::size_add(shared_retained, quartet_weight_bytes), quartet_output_bytes);
  result.numeric_capacity = std::max(result.numeric_capacity, serial_peak);
  if (result.numeric_capacity > maximum_numeric_bytes) throw std::bad_alloc();
  // Fold ordered cotangents, not integral values or density assumptions. Each
  // distinct shell permutation appears once; repeated shells already enumerate
  // their full AO component block and must not acquire an extra multiplicity.
  const auto eri_permutations = integrals::eri_permutations({0, 1, 2, 3});
  runtime::host_trace::Region two_electron_phase("cpu_stationary_two_electron", nbf);
  bool run_serial = true;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t nshells = system.shells.size();
  const std::size_t pair_count = (nshells % 2 == 0)
                                     ? runtime::size_mul(nshells / 2, runtime::size_add(nshells, 1))
                                     : runtime::size_mul(nshells, (nshells + 1) / 2);
  const unsigned web_nthreads = runtime::web_threads::worker_count(pair_count);
  // Keep worker count determined purely by problem shape (never clamped down by
  // maximum_numeric_bytes) so floating-point accumulation order is identical
  // across callers and tight workspace boundaries reject deterministically.
  if (web_nthreads > 1U) {
    const std::size_t source_bytes = runtime::size_mul(result.sources.size(), sizeof(double));
    const std::size_t worker_quartet_bytes =
        runtime::size_add(quartet_weight_bytes, quartet_output_bytes);
    std::size_t pair_table_bytes = 0;
    std::size_t per_worker_bytes = 0;
    std::size_t worker_total_bytes = 0;
    std::size_t threaded_needed = 0;
    if (!runtime::checked_multiply(pair_count, sizeof(std::array<std::size_t, 2>),
                                   pair_table_bytes) ||
        !runtime::checked_add(source_bytes, worker_quartet_bytes, per_worker_bytes) ||
        !runtime::checked_multiply(static_cast<std::size_t>(web_nthreads), per_worker_bytes,
                                   worker_total_bytes) ||
        !runtime::checked_add(shared_retained, pair_table_bytes, threaded_needed) ||
        !runtime::checked_add(threaded_needed, worker_total_bytes, threaded_needed) ||
        threaded_needed > maximum_numeric_bytes)
      throw std::bad_alloc();
    run_serial = false;
    std::vector<std::array<std::size_t, 2>> shell_pairs;
    shell_pairs.reserve(pair_count);
    for (std::size_t first = 0; first < nshells; ++first)
      for (std::size_t second = 0; second <= first; ++second)
        shell_pairs.push_back({first, second});
    struct ThreadForceAccum {
      std::vector<double> sources;
      double omitted_j{0.0};
      double omitted_k{0.0};
      std::uint64_t screened{0};
      std::uint64_t quartets{0};
      std::uint64_t primitives{0};
    };
    std::vector<ThreadForceAccum> accums(web_nthreads);
    std::size_t actual_accum_bytes = 0;
    for (auto& acc : accums) {
      acc.sources.assign(result.sources.size(), 0.0);
      actual_accum_bytes =
          runtime::size_add(actual_accum_bytes, runtime::vector_bytes(acc.sources));
    }
    const auto threaded_live_capacity = runtime::size_add(
        runtime::size_add(shared_retained, runtime::vector_bytes(shell_pairs)),
        runtime::size_add(
            actual_accum_bytes,
            runtime::size_mul(static_cast<std::size_t>(web_nthreads), worker_quartet_bytes)));
    result.numeric_capacity = std::max(result.numeric_capacity, threaded_live_capacity);
    if (result.numeric_capacity > maximum_numeric_bytes) throw std::bad_alloc();
    runtime::sample_cpu_capacity(threaded_live_capacity);
    // Interleaved static partitioning balances the triangular quartet work while
    // keeping per-thread floating-point summation order bit-for-bit reproducible.
    constexpr double budget_per_source = 5e-10;  // Eh/Bohr global bound
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      auto& acc = accums[tid];
      const double thread_budget = budget_per_source / static_cast<double>(active);
      std::vector<double> local_coulomb, local_exchange;
      local_coulomb.reserve(largest_quartet);
      if (hybrid) local_exchange.reserve(largest_quartet);
      for (std::size_t p = tid; p < shell_pairs.size(); p += active) {
        const auto [first, second] = shell_pairs[p];
        const auto atom = system.shells[first].atom_index;
        const bool same_ab = (system.shells[second].atom_index == atom);
        for (std::size_t q = 0; q <= p; ++q) {
          const auto [third, fourth] = shell_pairs[q];
          if (same_ab && system.shells[third].atom_index == atom &&
              system.shells[fourth].atom_index == atom)
            continue;
          const std::array<std::size_t, 4> shells{first, second, third, fourth};
          std::array<std::array<std::size_t, 4>, 8> orbit{};
          std::size_t orbit_size = 0;
          for (const auto& candidate : eri_permutations) {
            const auto same_shells = [&](const auto& retained) {
              for (std::size_t slot = 0; slot < shells.size(); ++slot)
                if (shells[candidate[slot]] != shells[retained[slot]]) return false;
              return true;
            };
            if (std::none_of(orbit.begin(), orbit.begin() + orbit_size, same_shells))
              orbit[orbit_size++] = candidate;
          }
          local_coulomb.clear();
          local_exchange.clear();
          for (std::size_t ao_first = offsets[first]; ao_first < offsets[first + 1]; ++ao_first)
            for (std::size_t ao_second = offsets[second]; ao_second < offsets[second + 1];
                 ++ao_second)
              for (std::size_t ao_third = offsets[third]; ao_third < offsets[third + 1]; ++ao_third)
                for (std::size_t ao_fourth = offsets[fourth]; ao_fourth < offsets[fourth + 1];
                     ++ao_fourth) {
                  const std::array<std::size_t, 4> aos{ao_first, ao_second, ao_third, ao_fourth};
                  double coulomb = 0.0, exchange = 0.0;
                  for (std::size_t permutation = 0; permutation < orbit_size; ++permutation) {
                    const auto& slots = orbit[permutation];
                    const std::int64_t indices[]{static_cast<std::int64_t>(aos[slots[0]]),
                                                 static_cast<std::int64_t>(aos[slots[1]]),
                                                 static_cast<std::int64_t>(aos[slots[2]]),
                                                 static_cast<std::int64_t>(aos[slots[3]])};
                    coulomb +=
                        unrestricted
                            ? generated::pbe_uks::coulomb(source_density.data(),
                                                          source_weighted_density.data(), nbf,
                                                          indices)
                            : generated::pbe::coulomb(source_density.data(),
                                                      source_weighted_density.data(), nbf, indices);
                    if (hybrid) {
                      const auto ac = aos[slots[0]] * nbf + aos[slots[2]];
                      const auto bd = aos[slots[1]] * nbf + aos[slots[3]];
                      double pairing = source_density[ac] * source_density[bd];
                      if (unrestricted)
                        pairing += source_density[matrix + ac] * source_density[matrix + bd];
                      exchange += 0.5 * strategy.spec.exchange.coefficient * pairing;
                    }
                  }
                  local_coulomb.push_back(coulomb);
                  if (hybrid) local_exchange.push_back(exchange);
                }
          const std::array<std::span<const double>, 2> channels{local_coulomb, local_exchange};
          if (!bounds.empty()) {
            const auto& ab = bounds[canonical_pair_index(first, second)];
            const auto& cd = bounds[canonical_pair_index(third, fourth)];
            const auto derivative_bound = ForceEnvelope::upper(ForceEnvelope::upper(ab[1] * cd[0]) +
                                                               ForceEnvelope::upper(ab[0] * cd[1]));
            if (std::isfinite(derivative_bound)) {
              const auto omitted_j =
                  omitted_force_bound(acc.omitted_j, derivative_bound, channels[0]);
              const auto omitted_k =
                  hybrid ? omitted_force_bound(acc.omitted_k, derivative_bound, channels[1]) : 0.0;
              if (omitted_j <= thread_budget && omitted_k <= thread_budget) {
                acc.omitted_j = omitted_j;
                acc.omitted_k = omitted_k;
                ++acc.screened;
                continue;
              }
            }
          }
          std::uint64_t evaluations = 0;
          const auto derivatives = integrals::contract_weighted_eri_shell_derivatives(
              system, shells, std::span(channels).first(hybrid ? 2 : 1), &evaluations,
              integrals::WeightedEriDerivativeExecution::PackagedCpu);
          if (evaluations > std::numeric_limits<std::uint64_t>::max() - acc.primitives)
            throw std::overflow_error("stationary Direct primitive work count overflow");
          acc.primitives += evaluations;
          if (acc.quartets == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("stationary Direct shell work count overflow");
          ++acc.quartets;
          for (std::size_t channel = 0; channel < derivatives.size(); ++channel)
            for (std::size_t slot = 0; slot < shells.size(); ++slot)
              for (std::size_t axis = 0; axis < 3; ++axis)
                acc.sources[(2 + channel) * ncoord + 3 * system.shells[shells[slot]].atom_index +
                            axis] += derivatives[channel][3 * slot + axis];
        }
      }
    });
    for (const auto& acc : accums) {
      for (std::size_t i = 0; i < result.sources.size(); ++i) result.sources[i] += acc.sources[i];
      if (acc.omitted_j != 0.0) {
        result.omitted_coulomb_bound =
            result.omitted_coulomb_bound != 0.0
                ? ForceEnvelope::upper(result.omitted_coulomb_bound + acc.omitted_j)
                : acc.omitted_j;
      }
      if (acc.omitted_k != 0.0) {
        result.omitted_exchange_bound =
            result.omitted_exchange_bound != 0.0
                ? ForceEnvelope::upper(result.omitted_exchange_bound + acc.omitted_k)
                : acc.omitted_k;
      }
      result.screened_quartets += acc.screened;
      if (acc.quartets > std::numeric_limits<std::uint64_t>::max() - result.shell_quartets)
        throw std::overflow_error("stationary Direct shell work count overflow");
      result.shell_quartets += acc.quartets;
      if (acc.primitives > std::numeric_limits<std::uint64_t>::max() - result.primitive_evaluations)
        throw std::overflow_error("stationary Direct primitive work count overflow");
      result.primitive_evaluations += acc.primitives;
    }
  }
#endif
  if (run_serial) {
    std::vector<double> coulomb_weights, exchange_weights;
    coulomb_weights.reserve(largest_quartet);
    if (hybrid) exchange_weights.reserve(largest_quartet);
    const auto retained_capacity = runtime::size_add(
        shared_retained, runtime::vector_capacities(coulomb_weights, exchange_weights));
    result.numeric_capacity = std::max(result.numeric_capacity,
                                       runtime::size_add(retained_capacity, quartet_output_bytes));
    if (result.numeric_capacity > maximum_numeric_bytes) throw std::bad_alloc();
    integrals::for_each_unique_eri_quartet(system.shells.size(), [&](const auto& shells) {
      const auto [first, second, third, fourth] = shells;
      // Moving every slot together is a translation, even for distinct
      // shells on one center. Keep independent-slot jets in the integral
      // provider; only this physical nuclear contraction may elide them.
      const auto atom = system.shells[first].atom_index;
      if (system.shells[second].atom_index == atom && system.shells[third].atom_index == atom &&
          system.shells[fourth].atom_index == atom)
        return;
      std::array<std::array<std::size_t, 4>, 8> orbit{};
      std::size_t orbit_size = 0;
      for (const auto& candidate : eri_permutations) {
        const auto same_shells = [&](const auto& retained) {
          for (std::size_t slot = 0; slot < shells.size(); ++slot)
            if (shells[candidate[slot]] != shells[retained[slot]]) return false;
          return true;
        };
        if (std::none_of(orbit.begin(), orbit.begin() + orbit_size, same_shells))
          orbit[orbit_size++] = candidate;
      }
      coulomb_weights.clear();
      exchange_weights.clear();
      for (std::size_t ao_first = offsets[first]; ao_first < offsets[first + 1]; ++ao_first)
        for (std::size_t ao_second = offsets[second]; ao_second < offsets[second + 1]; ++ao_second)
          for (std::size_t ao_third = offsets[third]; ao_third < offsets[third + 1]; ++ao_third)
            for (std::size_t ao_fourth = offsets[fourth]; ao_fourth < offsets[fourth + 1];
                 ++ao_fourth) {
              const std::array<std::size_t, 4> aos{ao_first, ao_second, ao_third, ao_fourth};
              double coulomb = 0.0, exchange = 0.0;
              for (std::size_t permutation = 0; permutation < orbit_size; ++permutation) {
                const auto& slots = orbit[permutation];
                const std::int64_t indices[]{static_cast<std::int64_t>(aos[slots[0]]),
                                             static_cast<std::int64_t>(aos[slots[1]]),
                                             static_cast<std::int64_t>(aos[slots[2]]),
                                             static_cast<std::int64_t>(aos[slots[3]])};
                coulomb +=
                    unrestricted
                        ? generated::pbe_uks::coulomb(source_density.data(),
                                                      source_weighted_density.data(), nbf, indices)
                        : generated::pbe::coulomb(source_density.data(),
                                                  source_weighted_density.data(), nbf, indices);
                if (hybrid) {
                  // TensorIR ordered cotangent, including asymmetric D:
                  // K coefficient / 2 * sum_spin D[a,c] D[b,d].
                  const auto ac = aos[slots[0]] * nbf + aos[slots[2]];
                  const auto bd = aos[slots[1]] * nbf + aos[slots[3]];
                  double pairing = source_density[ac] * source_density[bd];
                  if (unrestricted)
                    pairing += source_density[matrix + ac] * source_density[matrix + bd];
                  exchange += 0.5 * strategy.spec.exchange.coefficient * pairing;
                }
              }
              coulomb_weights.push_back(coulomb);
              if (hybrid) exchange_weights.push_back(exchange);
            }
      const std::array<std::span<const double>, 2> channels{coulomb_weights, exchange_weights};
      if (!bounds.empty()) {
        const auto& ab = bounds[canonical_pair_index(first, second)];
        const auto& cd = bounds[canonical_pair_index(third, fourth)];
        // Coulomb Cauchy–Schwarz applied to both terms of the product rule.
        // Bounds sum component norms; weights already fold the full shell orbit.
        const auto derivative_bound = ForceEnvelope::upper(ForceEnvelope::upper(ab[1] * cd[0]) +
                                                           ForceEnvelope::upper(ab[0] * cd[1]));
        // Independent unsigned ledgers bound the omitted J and K contribution
        // at every atom-axis (even repeated centers); never screen on cancellation.
        constexpr double budget_per_source = 5e-10;  // Eh/Bohr, not a quartet cutoff
        if (std::isfinite(derivative_bound)) {
          const auto omitted_j =
              omitted_force_bound(result.omitted_coulomb_bound, derivative_bound, channels[0]);
          const auto omitted_k = hybrid ? omitted_force_bound(result.omitted_exchange_bound,
                                                              derivative_bound, channels[1])
                                        : 0.0;
          if (omitted_j <= budget_per_source && omitted_k <= budget_per_source) {
            result.omitted_coulomb_bound = omitted_j;
            result.omitted_exchange_bound = omitted_k;
            ++result.screened_quartets;
            return;
          }
        }
      }
      std::uint64_t evaluations = 0;
      const auto derivatives = integrals::contract_weighted_eri_shell_derivatives(
          system, shells, std::span(channels).first(hybrid ? 2 : 1), &evaluations,
          integrals::WeightedEriDerivativeExecution::PackagedCpu);
      if (evaluations > std::numeric_limits<std::uint64_t>::max() - result.primitive_evaluations)
        throw std::overflow_error("stationary Direct primitive work count overflow");
      result.primitive_evaluations += evaluations;
      if (result.shell_quartets == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("stationary Direct shell work count overflow");
      ++result.shell_quartets;
      const auto live_capacity =
          runtime::size_add(retained_capacity, runtime::vector_bytes(derivatives));
      result.numeric_capacity = std::max(result.numeric_capacity, live_capacity);
      if (result.numeric_capacity > maximum_numeric_bytes) throw std::bad_alloc();
      runtime::sample_cpu_capacity(live_capacity);
      for (std::size_t channel = 0; channel < derivatives.size(); ++channel)
        for (std::size_t slot = 0; slot < shells.size(); ++slot)
          for (std::size_t axis = 0; axis < 3; ++axis)
            result.sources[(2 + channel) * ncoord + 3 * system.shells[shells[slot]].atom_index +
                           axis] += derivatives[channel][3 * slot + axis];
      // Sample a long stream at completed shell boundaries, not in primitive kernels.
      if (result.shell_quartets % (1u << 18) == 0) {
        runtime::df_progress::number("eri_shell_submissions_at_sample", result.shell_quartets);
        runtime::df_progress::number("eri_primitive_evaluations_at_sample",
                                     result.primitive_evaluations);
      }
    });
  }
  if (!std::all_of(result.sources.begin(), result.sources.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("stationary Direct integral sources are nonfinite");
  runtime::df_progress::number("eri_shell_submissions", result.shell_quartets);
  runtime::df_progress::number("eri_shell_screened", result.screened_quartets);
  runtime::df_progress::number("eri_primitive_evaluations", result.primitive_evaluations);
  runtime::df_progress::label("eri_primitive_backend", "packaged_cpu_aot");
  runtime::df_progress::number("owned_numeric_capacity_bytes", result.numeric_capacity);
  return result;
}

std::size_t cpu_stationary_exact_lr_gradient_capacity(std::size_t atoms, std::size_t nao) {
  constexpr std::size_t quartet_page = 256;
  const auto coordinates = runtime::size_mul(atoms, 3);
  const auto indices = runtime::size_mul(4 * quartet_page, sizeof(std::int64_t));
  const auto weights = runtime::size_mul(quartet_page, sizeof(double));
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t pair_count = (nao % 2 == 0)
                                     ? runtime::size_mul(nao / 2, runtime::size_add(nao, 1))
                                     : runtime::size_mul(nao, runtime::size_add(nao, 1) / 2);
  const unsigned nthreads = runtime::web_threads::worker_count(pair_count);
  if (nthreads > 1U) {
    const std::size_t per_worker_bytes =
        runtime::size_add(runtime::size_mul(runtime::size_mul(coordinates, 2), sizeof(double)),
                          runtime::size_add(indices, weights));
    const std::size_t base_bytes = runtime::size_mul(coordinates, sizeof(double));
    const std::size_t pair_table_bytes =
        runtime::size_mul(pair_count, sizeof(std::array<std::size_t, 2>));
    const std::size_t workers_bytes =
        runtime::size_mul(static_cast<std::size_t>(nthreads), per_worker_bytes);
    return runtime::size_add(base_bytes, runtime::size_add(pair_table_bytes, workers_bytes));
  }
#else
  (void)nao;
#endif
  const auto published_and_partial =
      runtime::size_mul(runtime::size_mul(coordinates, 3), sizeof(double));
  return runtime::size_add(published_and_partial, runtime::size_add(indices, weights));
}

namespace {
CpuStationaryExactLrGradient cpu_stationary_exact_range_correction(
    const dft::AoBasis& basis, std::span<const double> density,
    std::span<const double> beta_density, unsigned spins, double resolved_coefficient, double omega,
    std::size_t maximum_numeric_bytes, bool short_range) {
  constexpr std::size_t quartet_page = 256;
  if (!native_range_force_available || !basis.natom || !basis.nao || !basis.nprimitive ||
      (spins != 1 && spins != 2) || !std::isfinite(resolved_coefficient) || !std::isfinite(omega) ||
      omega <= 0.0 || !maximum_numeric_bytes ||
      (spins == 1 ? !beta_density.empty()
                  : beta_density.size() != runtime::size_mul(basis.nao, basis.nao)))
    throw std::invalid_argument("invalid prepared exact LR derivative inputs");
  const auto matrix = runtime::size_mul(basis.nao, basis.nao);
  if (density.size() != matrix ||
      !std::all_of(density.begin(), density.end(),
                   [](double value) { return std::isfinite(value); }) ||
      !std::all_of(beta_density.begin(), beta_density.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("prepared exact LR density shape or values are invalid");
  if (basis.nao > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    throw std::overflow_error("prepared exact LR AO index exceeds int64");

  const auto coordinates = runtime::size_mul(basis.natom, 3);
  if (cpu_stationary_exact_lr_gradient_capacity(basis.natom, basis.nao) > maximum_numeric_bytes)
    throw std::bad_alloc();
  CpuStationaryExactLrGradient result;
  result.sources.resize(coordinates);
  const auto add_work = [](std::uint64_t& total, std::uint64_t amount) {
    if (amount > std::numeric_limits<std::uint64_t>::max() - total)
      throw std::overflow_error("prepared exact LR work count overflow");
    total += amount;
  };
  const auto evaluate =
      short_range ? generativeqc_native_short_range_force_cpu : generativeqc_native_range_force_cpu;
  const auto quartet_weight = [&](const std::array<std::size_t, 4>& quartet) {
    double canonical_weight = 0.0;
    integrals::for_each_eri_permutation(quartet, [&](const auto& ordered) {
      const auto left = ordered[0] * basis.nao + ordered[2];
      const auto right = ordered[1] * basis.nao + ordered[3];
      double pairing = density[left] * density[right];
      if (spins == 2) pairing += beta_density[left] * beta_density[right];
      const auto contribution = 0.5 * resolved_coefficient * pairing;
      if (!std::isfinite(contribution))
        throw std::runtime_error("prepared exact LR cotangent is nonfinite");
      canonical_weight += contribution;
      if (!std::isfinite(canonical_weight))
        throw std::runtime_error("prepared exact LR folded cotangent is nonfinite");
    });
    return canonical_weight;
  };
  // Exact zero / sub-1e-18 density pairings contribute zero to the nuclear
  // gradient; skip them without touching the recurrence kernel.
  constexpr double kZeroWeightTolerance = 1e-18;

  bool ran_parallel = false;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
  const std::size_t pair_count = (basis.nao % 2 == 0)
                                     ? runtime::size_mul(basis.nao / 2, basis.nao + 1)
                                     : runtime::size_mul(basis.nao, (basis.nao + 1) / 2);
  // Keep worker count determined purely by problem shape (never clamped down by
  // maximum_numeric_bytes) so floating-point accumulation order is identical
  // across callers and transactional lease boundaries reject deterministically.
  const unsigned nthreads = runtime::web_threads::worker_count(pair_count);
  if (nthreads > 1U) {
    const std::size_t per_worker_bytes = runtime::size_add(
        runtime::size_mul(runtime::size_mul(coordinates, 2), sizeof(double)),
        runtime::size_add(runtime::size_mul(4 * quartet_page, sizeof(std::int64_t)),
                          runtime::size_mul(quartet_page, sizeof(double))));
    const std::size_t base_bytes = runtime::size_mul(coordinates, sizeof(double));
    std::size_t pair_table_bytes = 0;
    std::size_t workers_bytes = 0;
    std::size_t threaded_needed = 0;
    if (!runtime::checked_multiply(pair_count, sizeof(std::array<std::size_t, 2>),
                                   pair_table_bytes) ||
        !runtime::checked_multiply(static_cast<std::size_t>(nthreads), per_worker_bytes,
                                   workers_bytes) ||
        !runtime::checked_add(base_bytes, pair_table_bytes, threaded_needed) ||
        !runtime::checked_add(threaded_needed, workers_bytes, threaded_needed) ||
        threaded_needed > maximum_numeric_bytes)
      throw std::bad_alloc();
    ran_parallel = true;
    std::vector<std::array<std::size_t, 2>> ao_pairs;
    ao_pairs.reserve(pair_count);
    for (std::size_t first = 0; first < basis.nao; ++first)
      for (std::size_t second = 0; second <= first; ++second) ao_pairs.push_back({first, second});
    struct WorkerRangeAccum {
      std::vector<double> sources;
      std::uint64_t canonical_ao_quartets{0};
      std::uint64_t primitive_records{0};
      std::uint64_t recurrence_evaluations{0};
    };
    std::vector<WorkerRangeAccum> accums(nthreads);
    for (auto& acc : accums) acc.sources.assign(coordinates, 0.0);
    const std::size_t threaded_capacity = runtime::size_add(
        runtime::size_add(runtime::vector_bytes(result.sources), runtime::vector_bytes(ao_pairs)),
        workers_bytes);
    if (threaded_capacity > maximum_numeric_bytes) throw std::bad_alloc();
    result.numeric_capacity = threaded_capacity;
    runtime::sample_cpu_capacity(threaded_capacity);

    runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned active) {
      auto& acc = accums[tid];
      std::vector<double> local_partial(coordinates);
      std::vector<std::int64_t> local_indices;
      std::vector<double> local_weights;
      local_indices.reserve(4 * quartet_page);
      local_weights.reserve(quartet_page);
      const auto flush = [&] {
        if (local_weights.empty()) return;
        std::uint64_t visits[2]{};
        const auto status = evaluate(
            basis.packed.data(), basis.natom, basis.nprimitive, basis.nao, local_indices.data(),
            local_weights.data(), local_weights.size(), false, local_partial.data(), visits, omega);
        if (status != 0) throw std::runtime_error("prepared exact native LR recurrence failed");
        add_work(acc.primitive_records, visits[0]);
        add_work(acc.recurrence_evaluations, visits[1]);
        for (std::size_t c = 0; c < coordinates; ++c) {
          acc.sources[c] += local_partial[c];
          if (!std::isfinite(acc.sources[c]))
            throw std::runtime_error("prepared exact LR gradient is nonfinite");
        }
        local_indices.clear();
        local_weights.clear();
      };
      for (std::size_t p = tid; p < ao_pairs.size(); p += active) {
        const auto [first, second] = ao_pairs[p];
        for (std::size_t q = 0; q <= p; ++q) {
          const auto [third, fourth] = ao_pairs[q];
          const std::array<std::size_t, 4> quartet{first, second, third, fourth};
          const double canonical_weight = quartet_weight(quartet);
          if (std::abs(canonical_weight) <= kZeroWeightTolerance) continue;
          for (const auto index : quartet)
            local_indices.push_back(static_cast<std::int64_t>(index));
          local_weights.push_back(canonical_weight);
          add_work(acc.canonical_ao_quartets, 1);
          if (local_weights.size() == quartet_page) flush();
        }
      }
      flush();
    });
    for (const auto& acc : accums) {
      add_work(result.canonical_ao_quartets, acc.canonical_ao_quartets);
      add_work(result.primitive_records, acc.primitive_records);
      add_work(result.recurrence_evaluations, acc.recurrence_evaluations);
      for (std::size_t c = 0; c < coordinates; ++c) result.sources[c] += acc.sources[c];
    }
  }
#endif
  if (!ran_parallel) {
    std::vector<double> partial(coordinates);
    std::vector<std::int64_t> indices;
    std::vector<double> weights;
    indices.reserve(4 * quartet_page);
    weights.reserve(quartet_page);
    const auto measured_capacity =
        runtime::size_add(runtime::vector_capacities(result.sources, partial, indices, weights),
                          runtime::size_mul(coordinates, sizeof(double)));
    if (measured_capacity > maximum_numeric_bytes) throw std::bad_alloc();
    result.numeric_capacity = measured_capacity;
    runtime::sample_cpu_capacity(measured_capacity);

    const auto submit = [&] {
      if (weights.empty()) return;
      std::uint64_t visits[2]{};
      const auto status =
          evaluate(basis.packed.data(), basis.natom, basis.nprimitive, basis.nao, indices.data(),
                   weights.data(), weights.size(), false, partial.data(), visits, omega);
      if (status != 0) throw std::runtime_error("prepared exact native LR recurrence failed");
      add_work(result.primitive_records, visits[0]);
      add_work(result.recurrence_evaluations, visits[1]);
      for (std::size_t coordinate = 0; coordinate < coordinates; ++coordinate) {
        result.sources[coordinate] += partial[coordinate];
        if (!std::isfinite(result.sources[coordinate]))
          throw std::runtime_error("prepared exact LR gradient is nonfinite");
      }
      indices.clear();
      weights.clear();
    };
    integrals::for_each_unique_eri_quartet(basis.nao, [&](const auto& quartet) {
      const double canonical_weight = quartet_weight(quartet);
      if (std::abs(canonical_weight) <= kZeroWeightTolerance) return;
      for (const auto index : quartet) indices.push_back(static_cast<std::int64_t>(index));
      weights.push_back(canonical_weight);
      add_work(result.canonical_ao_quartets, 1);
      if (weights.size() == quartet_page) submit();
    });
    submit();
  }
  if (!std::all_of(result.sources.begin(), result.sources.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("prepared exact LR source is nonfinite");
  return result;
}
}  // namespace

CpuStationaryExactLrGradient cpu_stationary_exact_lr_correction(
    const dft::AoBasis& basis, std::span<const double> density,
    std::span<const double> beta_density, unsigned spins, double resolved_coefficient, double omega,
    std::size_t maximum_numeric_bytes) {
  return cpu_stationary_exact_range_correction(basis, density, beta_density, spins,
                                               resolved_coefficient, omega, maximum_numeric_bytes,
                                               false);
}

bool cpu_stationary_direct_range_available() noexcept { return native_range_force_available; }

std::size_t cpu_stationary_direct_range_capacity(std::size_t atoms, std::size_t nao) {
  const auto retained_short = runtime::size_mul(atoms, 3 * sizeof(double));
  return runtime::size_add(cpu_stationary_exact_lr_gradient_capacity(atoms, nao), retained_short);
}

std::array<CpuStationaryExactLrGradient, 2> cpu_stationary_direct_range_derivatives(
    const dft::AoBasis& basis, std::span<const double> density,
    std::span<const double> beta_density, unsigned spins, double short_coefficient,
    double long_coefficient, double omega, std::size_t maximum_numeric_bytes) {
  if (cpu_stationary_direct_range_capacity(basis.natom, basis.nao) > maximum_numeric_bytes)
    throw std::bad_alloc();
  auto short_range = cpu_stationary_exact_range_correction(
      basis, density, beta_density, spins, short_coefficient, omega, maximum_numeric_bytes, true);
  const auto retained = runtime::vector_bytes(short_range.sources);
  if (retained >= maximum_numeric_bytes) throw std::bad_alloc();
  auto long_range =
      cpu_stationary_exact_lr_correction(basis, density, beta_density, spins, long_coefficient,
                                         omega, maximum_numeric_bytes - retained);
  long_range.numeric_capacity = runtime::size_add(long_range.numeric_capacity, retained);
  runtime::sample_cpu_capacity(long_range.numeric_capacity);
  return {std::move(short_range), std::move(long_range)};
}

CpuStationaryExactLrGradient cpu_stationary_range_correction(const PreparedFockPlan& target,
                                                             const dft::AoBasis& basis,
                                                             const ResolvedFockBuild& correction,
                                                             std::span<const double> density,
                                                             std::span<const double> beta_density,
                                                             std::size_t maximum_bytes) {
  const auto& term = correction.spec.exchange;
  const auto& primary = target.strategy();
  const auto spin = primary.spec.spin;
  if (primary.backend != FockBackend::Cpu || correction.backend != FockBackend::Cpu ||
      (spin != FockSpin::Restricted && spin != FockSpin::Unrestricted) ||
      basis.natom != target.system().atoms.size() || basis.nao != target.one_electron().nbf ||
      correction.spec.coulomb.present || correction.spec.spin != primary.spec.spin ||
      !term.present || term.op != FockOperator::LongRange ||
      term.approximation != FockApproximation::Exact ||
      !cpu_stationary_direct_force_work_admitted(target.system(), true, 0, 1))
    throw std::invalid_argument("native CPU range force exceeds its operator/work domain");
  return cpu_stationary_exact_lr_correction(basis, density, beta_density,
                                            spin == FockSpin::Unrestricted ? 2 : 1,
                                            term.coefficient, term.omega, maximum_bytes);
}
}  // namespace generativeqc::scf
