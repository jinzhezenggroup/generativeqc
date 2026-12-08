#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace generativeqc::methods {

/** Closed-shell frontier stability policy for converged CUDA KS states (#3606).
 * The residual, canonical-density and energy gates accept any stationary
 * point, including an aufbau internal saddle. A state whose energy decreases
 * along its canonical HOMO->LUMO rotation is such a saddle. Only a strictly
 * lower state that passes the same probe is published; otherwise the item
 * fails closed. The probe tests one direction, so it is not a full real
 * orbital-Hessian stability analysis or a global-minimum proof. */
struct KsFrontierPolicy {
  /** Detection angle (radians); one strict J/K/XC evaluation per probe. */
  double probe_angle{0.1};
  /** Line search from an unstable state; restarts begin at its lowest angles. */
  std::array<double, 3> search_angles{0.3, 0.6, 0.9};
  /** Hartree. Far above route/roundoff differences, far below saddle curvature. */
  double threshold{1.0e-6};
  unsigned max_restarts{3};
  std::size_t seeds_per_search{2};
};

enum class KsFrontierVerdict { Accept, Search, Retry };

/** Classify one probed converged state against the lowest unstable energy
 * escaped so far. A state that is not strictly lower is never published. */
constexpr KsFrontierVerdict classify_frontier_state(double energy, double probe_change,
                                                    double ceiling, double threshold) noexcept {
  if (!(energy < ceiling - threshold)) return KsFrontierVerdict::Retry;
  return probe_change >= -threshold ? KsFrontierVerdict::Accept : KsFrontierVerdict::Search;
}

/** Strictly downhill line-search angles ordered by energy, lowest first. */
inline std::vector<double> rank_frontier_angles(const std::vector<double>& angles,
                                                const std::vector<double>& changes,
                                                double threshold, std::size_t limit) {
  std::vector<std::size_t> order;
  for (std::size_t index = 0; index < std::min(angles.size(), changes.size()); ++index)
    if (std::isfinite(angles[index]) && std::isfinite(changes[index]) &&
        changes[index] < -threshold)
      order.push_back(index);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return changes[a] < changes[b]; });
  if (order.size() > limit) order.resize(limit);
  std::vector<double> ranked;
  ranked.reserve(order.size());
  for (const auto index : order) ranked.push_back(angles[index]);
  return ranked;
}

/** Per-item restart ledger for one execution. Seeds are host restricted
 * densities exported from the most recent unstable state. */
struct KsFrontierState {
  double ceiling{std::numeric_limits<double>::infinity()};
  std::deque<std::vector<double>> seeds;
  std::vector<double> active_seed;
  unsigned restarts{};
  std::uint64_t probe_energies{}, discarded_iterations{}, discarded_fock_builds{};
  /** 0 not probed, 1 stable, 2 lower stable state after a restart, 3 unavailable. */
  std::uint64_t outcome{};
  /** True once a probe error or saddle-recovery failure has terminated the item. */
  bool terminal_failure{};
  std::string record;
};

}  // namespace generativeqc::methods
