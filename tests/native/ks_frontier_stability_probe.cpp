#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

#include "methods/ks_frontier_stability.hpp"

using generativeqc::methods::classify_frontier_state;
using generativeqc::methods::KsFrontierPolicy;
using generativeqc::methods::KsFrontierVerdict;
using generativeqc::methods::rank_frontier_angles;

int main() {
  const KsFrontierPolicy policy;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double t = policy.threshold;
  // First converged state: any finite energy is below the open ceiling.
  assert(classify_frontier_state(-396.32306, 1.26e-3, inf, t) == KsFrontierVerdict::Accept);
  assert(classify_frontier_state(-396.21321, -9.57e-4, inf, t) == KsFrontierVerdict::Search);
  // Curvature at the threshold is still stable; below it is a saddle.
  assert(classify_frontier_state(-1.0, -t, inf, t) == KsFrontierVerdict::Accept);
  assert(classify_frontier_state(-1.0, -2 * t, inf, t) == KsFrontierVerdict::Search);
  // A restart must end strictly lower than the escaped saddle.
  assert(classify_frontier_state(-396.21321, 1e-3, -396.21321, t) == KsFrontierVerdict::Retry);
  assert(classify_frontier_state(-396.21321 + 1e-3, 1e-3, -396.21321, t) ==
         KsFrontierVerdict::Retry);
  assert(classify_frontier_state(-396.21321 - 0.5 * t, 1e-3, -396.21321, t) ==
         KsFrontierVerdict::Retry);
  assert(classify_frontier_state(-396.32306, 1e-3, -396.21321, t) == KsFrontierVerdict::Accept);
  assert(classify_frontier_state(-396.30, -1e-3, -396.21321, t) == KsFrontierVerdict::Search);
  // Nonfinite energies are never published.
  assert(classify_frontier_state(nan, 1e-3, inf, t) == KsFrontierVerdict::Retry);
  assert(classify_frontier_state(inf, 1e-3, inf, t) == KsFrontierVerdict::Retry);

  // Line search: only strictly downhill angles, lowest energy first, bounded.
  const std::vector<double> angles{0.3, 0.6, 0.9, 0.1};
  const std::vector<double> changes{-8.4e-3, -3.1e-2, -2.0e-2, -9.6e-4};
  auto ranked = rank_frontier_angles(angles, changes, t, policy.seeds_per_search);
  assert((ranked == std::vector<double>{0.6, 0.9}));
  ranked = rank_frontier_angles(angles, changes, t, 10);
  assert((ranked == std::vector<double>{0.6, 0.9, 0.3, 0.1}));
  assert(rank_frontier_angles({0.3, 0.6}, {1e-3, -0.5 * t}, t, 2).empty());
  assert((rank_frontier_angles({0.3, nan, 0.9}, {-1e-2, -1.0, nan}, t, 3) ==
          std::vector<double>{0.3}));
  // Mismatched spans use only their common prefix.
  assert((rank_frontier_angles({0.3, 0.6, 0.9}, {-1e-2}, t, 3) == std::vector<double>{0.3}));
  // Policy defaults remain a bounded, nonzero search.
  assert(policy.probe_angle > 0 && policy.max_restarts >= 1 && policy.seeds_per_search >= 1);
  for (const double angle : policy.search_angles) assert(angle > policy.probe_angle);
  return 0;
}
