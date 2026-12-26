"""CPU adjoint contraction of native atomic measures through the Becke graphs.

One forward and one reverse pair pass per point replace coordinate-wise JVP
traversals. Local scalar partials are differentiated from Graph roots and the
normalized-product reverse traversal is emitted by the compiler for CPU/CUDA.

Rationale: .agents/notes/implemented/architecture/2026-09-20-becke-adjoint-compiler-owner.md
"""

import ctypes as ct
import typing
from pathlib import Path

import numpy as np

from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.native_runtime import compile_runtime
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.common.source_cache import cache_source
from generativeqc_compiler.dft.grid import checked_int
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .grid_center_pair import emit_center_pair_layout
from .grid_response import grid_response_program

_GRID_ADJOINT_SOURCE = r"""#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__)
#define GENERATIVEQC_GRID_HD __host__ __device__
#else
#define GENERATIVEQC_GRID_HD
#endif

@CENTER_PAIR_LAYOUT@
namespace generativeqc_grid_adjoint {
using generativeqc_grid_pair_geometry::CenterPair;
using generativeqc_grid_pair_geometry::center_pair_index;
GENERATIVEQC_GRID_HD inline double portable_abs(double value) { return value < 0.0 ? -value : value; }
GENERATIVEQC_GRID_HD inline float portable_abs(float value) { return value < 0.0f ? -value : value; }
GENERATIVEQC_GRID_HD inline float portable_exp(float value) { return ::expf(value); }

GENERATIVEQC_GRID_HD inline double portable_exp(double value) {
#if defined(__CUDA_ARCH__)
  return ::exp(value);
#else
  return std::exp(value);
#endif
}

// Exact O(1) inverse of center_pair_index(a, b) = a * (a - 1) / 2 + b (0 <= b < a).
// Self-correcting guard loops guarantee exactness for every size_t pair index.
GENERATIVEQC_GRID_HD inline size_t triangular_row(size_t index) {
#if defined(__CUDA_ARCH__)
  const double root = ::sqrt(8.0 * static_cast<double>(index) + 1.0);
#else
  const double root = std::sqrt(8.0 * static_cast<double>(index) + 1.0);
#endif
  size_t a = static_cast<size_t>((root - 1.0) * 0.5) + 1;
  if (a == 0) a = 1;
  while (center_pair_index(a, 0) > index) --a;
  while (center_pair_index(a + 1, 0) <= index) ++a;
  return a;
}

// Shared two-pass Becke reverse composition. Runtime owners supply O(natom)
// scratch per worker and transactional reduction storage. Local mathematical
// partials come exclusively from the compiler's grid_response Graphs.
template <class Arithmetic = double, class Norm>
GENERATIVEQC_GRID_HD std::array<Arithmetic, 4> distance(const double* a, const double* b, Norm norm,
                                              bool& valid) {
  Arithmetic delta[3], scale = 0;
  for (size_t k = 0; k < 3; ++k) {
    // Preserve translations before narrowing the point-relative geometry.
    delta[k] = static_cast<Arithmetic>(a[k] - b[k]);
    scale = std::max(scale, portable_abs(delta[k]));
  }
  if (!(scale > 0) || !std::isfinite(scale)) {
    valid = false;
    return {};
  }
  const Arithmetic inv_scale = Arithmetic(1) / scale;
  // Require inv_scale to be normal (non-subnormal and finite) so multiplying by
  // inv_scale never loses precision near DBL_MAX/FLT_MAX or flushes to 0 under FTZ.
  auto result =
      (inv_scale >= std::numeric_limits<Arithmetic>::min() && std::isfinite(inv_scale))
          ? norm(delta[0] * inv_scale, delta[1] * inv_scale, delta[2] * inv_scale)
          : norm(delta[0] / scale, delta[1] / scale, delta[2] / scale);
  result[0] *= scale;
  for (double v : result)
    if (!std::isfinite(v)) {
      valid = false;
      return {};
    }
  return result;
}

template <class Norm, class PrepareRatio>
GENERATIVEQC_GRID_HD bool prepare_center_geometry(const double* centers, size_t na,
                                                  double tolerance, CenterPair* pairs,
                                                  Norm norm, PrepareRatio prepare_ratio) {
  bool valid = true;
  for (size_t a = 0; a < na; ++a) {
    for (size_t k = 0; k < 3; ++k)
      if (!std::isfinite(centers[3 * a + k])) return false;
    for (size_t b = 0; b < a; ++b) {
      const auto separation = distance(centers + 3 * a, centers + 3 * b, norm, valid);
      if (!valid || separation[0] <= tolerance) return false;
      if (pairs) pairs[center_pair_index(a, b)] = {separation, prepare_ratio(separation[0])};
    }
  }
  return valid;
}
// The adjustment is frozen elemental metadata; its geometry derivatives are
// zero. The common scalar graph supplies its mu derivative for every schedule.
@TREUTLER_ADJUSTMENT@
template <class Norm, class Ratio, class Arithmetic = double>
struct DirectCenterGeometry {
  const double* centers;
  Norm norm;
  Ratio ratio;
  const double* radii{};
  GENERATIVEQC_GRID_HD std::array<Arithmetic, 4> separation(size_t a, size_t b, bool& valid) const {
    return distance<Arithmetic>(centers + 3 * a, centers + 3 * b, norm, valid);
  }
  GENERATIVEQC_GRID_HD std::array<Arithmetic, 3> coordinate(Arithmetic difference, size_t a, size_t b,
                                                      Arithmetic separation) const {
    return adjust_coordinate(ratio(difference, separation), a, b, radii);
  }
};
template <class PreparedRatio, class Arithmetic = double>
struct PreparedCenterGeometry {
  const CenterPair* pairs;
  PreparedRatio ratio;
  const double* radii{};
  GENERATIVEQC_GRID_HD std::array<Arithmetic, 4> separation(size_t a, size_t b, bool&) const {
    const auto& stored = pairs[center_pair_index(a, b)].distance;
    return {Arithmetic(stored[0]), Arithmetic(stored[1]), Arithmetic(stored[2]), Arithmetic(stored[3])};
  }
  GENERATIVEQC_GRID_HD std::array<Arithmetic, 3> coordinate(Arithmetic difference, size_t a, size_t b,
                                                      Arithmetic) const {
    const auto& stored = pairs[center_pair_index(a, b)].ratio;
    const Arithmetic narrowed[2]{Arithmetic(stored[0]), Arithmetic(stored[1])};
    return adjust_coordinate(ratio(difference, narrowed), a, b, radii);
  }
};


// Point-dependent state belongs to one point worker only. The cooperative
// schedule retains it until every reverse pair has consumed the forward pass.
template <class Arithmetic>
struct BasicPointPair {
  std::array<Arithmetic, 2> ratio;
  std::array<Arithmetic, 2> factor;
  std::array<Arithmetic, 2> logarithm[2];
};
using PointPair = BasicPointPair<double>;
static_assert(sizeof(PointPair) == 8 * sizeof(double));
template <bool RetainLogs = true, class Arithmetic, class Geometry, class Log, class Pair>
GENERATIVEQC_GRID_HD BasicPointPair<Arithmetic> point_pair(Arithmetic difference, size_t a, size_t b,
                                         Arithmetic separation, Geometry geometry,
                                         Log logarithm, Pair pair) {
  const auto r = geometry.coordinate(difference, a, b, separation);
  const bool clipped = portable_abs(r[0]) >= 1;
  auto f = pair(std::clamp(r[0], Arithmetic(-1), Arithmetic(1)));
  if (clipped || f[0] < 0 || f[0] > 1) f[1] = 0;
  f[0] = std::clamp(f[0], Arithmetic(0), Arithmetic(1));
  BasicPointPair<Arithmetic> result{{r[1], r[2]}, f, {}};
  for (size_t side = 0; side < 2; ++side) {
    const Arithmetic v = side ? 1 - f[0] : f[0];
    if constexpr (RetainLogs)
      if (v > 0) result.logarithm[side] = logarithm(v);
  }
  return result;
}
template <bool RetainedLogs, class Arithmetic, class Logs, class Products, class Bars, class Zeros, class Log>
GENERATIVEQC_GRID_HD inline Arithmetic pair_adjoint(const BasicPointPair<Arithmetic>& state, size_t a, size_t b,
                                                Logs logs, Products products,
                                                Bars bar_product, Zeros zeros,
                                                Arithmetic maximum, Log logarithm) {
  // Saturated branches have exactly zero pullback. Skip before exponentiation
  // to avoid inf*0. One exact zero leaves the other factors; two kill the JVP.
  if (state.factor[1] == 0) return 0;
  Arithmetic bar_mu = 0;
  for (size_t side = 0; side < 2; ++side) {
    const size_t atom = side ? b : a;
    const Arithmetic v = side ? 1 - state.factor[0] : state.factor[0];
    Arithmetic derivative = 0;
    if (!zeros[atom]) {
      if constexpr (RetainedLogs) derivative = products[atom] * state.logarithm[side][1];
      else derivative = products[atom] * logarithm(v)[1];
    }
    else if (zeros[atom] == 1 && v == 0)
      derivative = portable_exp(logs[atom] - maximum);
    bar_mu += (side ? -1 : 1) * bar_product[atom] * derivative * state.factor[1];
  }
  return bar_mu;
}

template <class Logs, class Zeros>
GENERATIVEQC_GRID_HD inline auto maximum_log_product(size_t na, Logs logs, Zeros zeros) {
  using Arithmetic = std::decay_t<decltype(logs[0])>;
  Arithmetic maximum = -std::numeric_limits<Arithmetic>::infinity();
  for (size_t a = 0; a < na; ++a)
    if (!zeros[a]) maximum = std::max(maximum, logs[a]);
  return maximum;
}
template <class Arithmetic>
GENERATIVEQC_GRID_HD inline Arithmetic normalized_product_value(Arithmetic logarithm,
    size_t zeros, Arithmetic maximum) {
  return zeros ? 0 : portable_exp(logarithm - maximum);
}
template <class Products, class Ratio>
GENERATIVEQC_GRID_HD auto normalized_product_objective(size_t na, size_t owner,
    Products products, Ratio ratio) {
  double total = 0;
  // Preserve atom order even when the products were evaluated in parallel.
  for (size_t atom = 0; atom < na; ++atom) total += products[atom];
  return ratio(products[owner], total);
}
template <class Objective, class Arithmetic>
GENERATIVEQC_GRID_HD inline Arithmetic normalized_product_bar(size_t atom, size_t owner,
    Arithmetic seed, Objective objective) {
  return seed * (objective[2] + (atom == owner ? objective[1] : 0));
}
template <class Arithmetic, class Logs, class Products, class Bars, class Zeros, class Ratio>
GENERATIVEQC_GRID_HD Arithmetic normalized_product_adjoint(size_t na, size_t owner, Arithmetic seed,
    Logs logs, Products products, Bars bar_product, Zeros zeros,
    Arithmetic maximum, Ratio ratio) {
  Arithmetic total = 0;
  for (size_t a = 0; a < na; ++a) {
    products[a] = normalized_product_value(logs[a], zeros[a], maximum);
    total += products[a];
  }
  // The selected objective uses the SAME ratio graph. A frozen log scale
  // cancels between numerator and denominator.
  const auto objective = ratio(products[owner], total);
  for (size_t a = 0; a < na; ++a)
    bar_product[a] = normalized_product_bar(a, owner, seed, objective);
  // Indexed consumers broadcast this same denominator adjoint instead of
  // materializing it for products whose first derivatives are annihilated.
  // Preserve the dense branch's addition and multiplication order.
  return seed * (objective[2] + Arithmetic(0));
}
template <class Arithmetic, class Accumulation>
GENERATIVEQC_GRID_HD inline void point_motion_adjoint(size_t na, size_t owner,
    const Arithmetic* bar_distance, const std::array<Arithmetic, 4>* distances, Accumulation* gradient) {
  Accumulation owner_grad[3]{0, 0, 0};
  for (size_t a = 0; a < na; ++a) {
    const Arithmetic bd = bar_distance[a];
    for (size_t k = 0; k < 3; ++k) {
      const Arithmetic value = bd * distances[a][k + 1];
      gradient[3 * a + k] -= value;
      owner_grad[k] += value;
    }
  }
  for (size_t k = 0; k < 3; ++k) gradient[3 * owner + k] += owner_grad[k];
}

template <class Arithmetic, class Accumulation, class Norm, class Ratio, class Log, class Pair, class Geometry>
GENERATIVEQC_GRID_HD bool contract_point_impl(const double* point, const double* centers, size_t na,
                                   size_t owner, Arithmetic seed, Accumulation* gradient, Arithmetic* logs,
                                   Arithmetic* products, Arithmetic* bar_product, Arithmetic* bar_distance,
                                   size_t* zeros, std::array<Arithmetic, 4>* distances, Norm norm,
                                   Ratio ratio, Log logarithm, Pair pair, Geometry geometry) {
  bool valid = true;
  for (size_t a = 0; a < na; ++a) distances[a] = distance<Arithmetic>(point, centers + 3 * a, norm, valid);
  if (!valid) return false;
  if (na == 1) return true;
  for (size_t a = 0; a < na; ++a) logs[a] = 0;
  for (size_t a = 0; a < na; ++a) zeros[a] = 0;
  for (size_t a = 0; a < na; ++a) bar_distance[a] = 0;
  for (size_t a = 0; a < na; ++a) {
    const Arithmetic dist_a = distances[a][0];
    Arithmetic log_a = logs[a];
    size_t zero_a = zeros[a];
    for (size_t b = 0; b < a; ++b) {
      const Arithmetic separation = geometry.separation(a, b, valid)[0];
      const auto state = point_pair(dist_a - distances[b][0], a, b, separation,
                                    geometry, logarithm, pair);
      const auto& f = state.factor;
      if (f[0] > 0) log_a += state.logarithm[0][0];
      else ++zero_a;
      if (1 - f[0] > 0) logs[b] += state.logarithm[1][0];
      else ++zeros[b];
    }
    logs[a] = log_a;
    zeros[a] = zero_a;
  }
  const Arithmetic maximum = maximum_log_product(na, logs, zeros);
  if (!std::isfinite(maximum)) return false;
  normalized_product_adjoint(na, owner, seed, logs, products, bar_product, zeros, maximum, ratio);
  for (size_t a = 0; a < na; ++a) {
    const Arithmetic dist_a = distances[a][0];
    Arithmetic bar_dist_a = bar_distance[a];
    Accumulation ga0 = gradient[3 * a], ga1 = gradient[3 * a + 1], ga2 = gradient[3 * a + 2];
    for (size_t b = 0; b < a; ++b) {
      const auto separation = geometry.separation(a, b, valid);
      const auto state = point_pair<false>(dist_a - distances[b][0], a, b, separation[0],
                                    geometry, logarithm, pair);
      if (state.factor[1] == 0) continue;
      const Arithmetic bar_mu = pair_adjoint<false>(state, a, b, logs, products, bar_product, zeros, maximum, logarithm);
      const Arithmetic bd = bar_mu * state.ratio[0];
      bar_dist_a += bd;
      bar_distance[b] -= bd;
      const Arithmetic grad_scale = bar_mu * state.ratio[1];
      const Arithmetic v0 = grad_scale * separation[1];
      const Arithmetic v1 = grad_scale * separation[2];
      const Arithmetic v2 = grad_scale * separation[3];
      ga0 += v0;
      ga1 += v1;
      ga2 += v2;
      gradient[3 * b] -= v0;
      gradient[3 * b + 1] -= v1;
      gradient[3 * b + 2] -= v2;
    }
    bar_distance[a] = bar_dist_a;
    gradient[3 * a] = ga0;
    gradient[3 * a + 1] = ga1;
    gradient[3 * a + 2] = ga2;
  }
  point_motion_adjoint(na, owner, bar_distance, distances, gradient);
  return valid;
}
// Keep the bounded direct route for owners without retained geometry capacity.
template <class Arithmetic, class Accumulation, class Norm, class Ratio, class Log, class Pair>
GENERATIVEQC_GRID_HD bool contract_point(const double* point, const double* centers, size_t na,
                                   size_t owner, Arithmetic seed, Accumulation* gradient, Arithmetic* logs,
                                   Arithmetic* products, Arithmetic* bar_product, Arithmetic* bar_distance,
                                   size_t* zeros, std::array<Arithmetic, 4>* distances, Norm norm,
                                   Ratio ratio, Log logarithm, Pair pair, const double* radii = nullptr) {
  return contract_point_impl(point, centers, na, owner, seed, gradient, logs, products,
                             bar_product, bar_distance, zeros, distances, norm, ratio,
                             logarithm, pair, DirectCenterGeometry<Norm, Ratio, Arithmetic>{centers, norm, ratio, radii});
}
template <class Arithmetic, class Accumulation, class Norm, class Ratio, class Log, class Pair, class PreparedRatio>
GENERATIVEQC_GRID_HD bool contract_point_prepared(const double* point, const double* centers, size_t na,
                                   size_t owner, Arithmetic seed, Accumulation* gradient, Arithmetic* logs,
                                   Arithmetic* products, Arithmetic* bar_product, Arithmetic* bar_distance,
                                   size_t* zeros, std::array<Arithmetic, 4>* distances, Norm norm,
                                   Ratio ratio, Log logarithm, Pair pair,
                                   const CenterPair* pairs, PreparedRatio prepared_ratio, const double* radii = nullptr) {
  if (!pairs) return contract_point(point, centers, na, owner, seed, gradient, logs, products,
                                   bar_product, bar_distance, zeros, distances, norm, ratio,
                                   logarithm, pair, radii);
  return contract_point_impl(point, centers, na, owner, seed, gradient, logs, products,
                             bar_product, bar_distance, zeros, distances, norm, ratio,
                             logarithm, pair, PreparedCenterGeometry<PreparedRatio, Arithmetic>{pairs, prepared_ratio, radii});
}

// A full block owns one point worker. No floating-point atomic operations and
// no cross-point state: barriers delimit distance, forward, reverse and gather
// lifetimes. Team::sync is a block barrier (also host-thread emulatable).
template <class Arithmetic, class Accumulation, class Team, class Norm, class Ratio, class Log, class Pair, class Geometry>
GENERATIVEQC_GRID_HD bool contract_point_cooperative_impl(
    const double* point, const double* centers, size_t na, size_t owner, Arithmetic seed,
    Accumulation* gradient, Arithmetic* logs, Arithmetic* products, Arithmetic* bar_product,
    Arithmetic* bar_distance, size_t* zeros, std::array<Arithmetic, 4>* distances,
    BasicPointPair<Arithmetic>* states, Team team, Norm norm, Ratio ratio, Log logarithm, Pair pair,
    Geometry geometry) {
  for (size_t a = team.rank(); a < na; a += team.size()) {
    bool valid = true;
    distances[a] = distance<Arithmetic>(point, centers + 3 * a, norm, valid);
    if (!valid) distances[a][0] = 0;
  }
  team.sync();
  // Every participant makes the same decision, including inactive atom lanes.
  for (size_t a = 0; a < na; ++a)
    if (!(distances[a][0] > 0)) return false;
  if (na == 1) { team.sync(); return true; }
  const size_t count = na * (na - 1) / 2;
  for (size_t index = team.rank(); index < count; index += team.size()) {
    const size_t a = triangular_row(index);
    const size_t b = index - center_pair_index(a, 0);
    bool valid = true;
    const auto separation = geometry.separation(a, b, valid);
    states[index] = point_pair(distances[a][0] - distances[b][0], a, b, separation[0],
                               geometry, logarithm, pair);
    if (!valid) states[index].factor[0] = std::numeric_limits<Arithmetic>::quiet_NaN();
  }
  team.sync();
  for (size_t index = 0; index < count; ++index)
    if (!std::isfinite(states[index].factor[0])) return false;
  for (size_t atom = team.rank(); atom < na; atom += team.size()) {
    Arithmetic log_acc = 0;
    size_t zero_acc = 0;
    // For one atom this is exactly its subsequence of the triangular traversal.
    const size_t row_base = center_pair_index(atom, 0);
    for (size_t other = 0; other < atom; ++other) {
      const auto& state = states[row_base + other];
      if (state.factor[0] > 0) log_acc += state.logarithm[0][0];
      else ++zero_acc;
    }
    for (size_t other = atom + 1; other < na; ++other) {
      const auto& state = states[center_pair_index(other, atom)];
      if (1 - state.factor[0] > 0) log_acc += state.logarithm[1][0];
      else ++zero_acc;
    }
    logs[atom] = log_acc;
    zeros[atom] = zero_acc;
  }
  team.sync();
  const Arithmetic maximum = maximum_log_product(na, logs, zeros);
  if (!std::isfinite(maximum)) return false;
  if (team.rank() == 0)
    normalized_product_adjoint(na, owner, seed, logs, products, bar_product, zeros, maximum, ratio);
  team.sync();
  for (size_t index = team.rank(); index < count; index += team.size()) {
    const size_t a = triangular_row(index);
    const size_t b = index - center_pair_index(a, 0);
    auto& state = states[index];
    std::array<Arithmetic, 4> pullback{};
    bool valid = true;
    const auto separation = geometry.separation(a, b, valid);
    // Do not multiply zero slope by a potentially infinite ratio derivative.
    if (state.factor[1] != 0) {
      const Arithmetic bar_mu = pair_adjoint<true>(state, a, b, logs, products, bar_product, zeros, maximum, logarithm);
      pullback[0] = bar_mu * state.ratio[0];
      const Arithmetic grad_scale = bar_mu * state.ratio[1];
      for (size_t k = 0; k < 3; ++k)
        pullback[k + 1] = grad_scale * separation[k + 1];
    }
    // Forward fields have one reverse consumer. Reuse their shared bytes only
    // after that consumer finishes; the following barrier publishes pullbacks.
    state.ratio = {pullback[0], pullback[1]};
    state.factor = {pullback[2], pullback[3]};
  }
  team.sync();
  for (size_t atom = team.rank(); atom < na; atom += team.size()) {
    Arithmetic bd_acc = 0;
    Accumulation gx = gradient[3 * atom];
    Accumulation gy = gradient[3 * atom + 1];
    Accumulation gz = gradient[3 * atom + 2];
    const size_t row_base = center_pair_index(atom, 0);
    for (size_t other = 0; other < atom; ++other) {
      const auto& state = states[row_base + other];
      bd_acc += state.ratio[0];
      gx += state.ratio[1];
      gy += state.factor[0];
      gz += state.factor[1];
    }
    for (size_t other = atom + 1; other < na; ++other) {
      const auto& state = states[center_pair_index(other, atom)];
      bd_acc -= state.ratio[0];
      gx -= state.ratio[1];
      gy -= state.factor[0];
      gz -= state.factor[1];
    }
    bar_distance[atom] = bd_acc;
    gradient[3 * atom] = gx;
    gradient[3 * atom + 1] = gy;
    gradient[3 * atom + 2] = gz;
  }
  team.sync();
  // This cheap ordered final traversal keeps owner movement accumulation in the
  // original order and avoids any concurrent writers to the selected center.
  if (team.rank() == 0) point_motion_adjoint(na, owner, bar_distance, distances, gradient);
  team.sync();
  return true;
}
template <class Arithmetic, class Accumulation, class Team, class Norm, class Ratio, class Log, class Pair, class PreparedRatio>
GENERATIVEQC_GRID_HD bool contract_point_cooperative(
    const double* point, const double* centers, size_t na, size_t owner, Arithmetic seed,
    Accumulation* gradient, Arithmetic* logs, Arithmetic* products, Arithmetic* bar_product,
    Arithmetic* bar_distance, size_t* zeros, std::array<Arithmetic, 4>* distances,
    BasicPointPair<Arithmetic>* states, Team team, Norm norm, Ratio ratio, Log logarithm, Pair pair,
    const CenterPair* pairs, PreparedRatio prepared_ratio, const double* radii = nullptr) {
  if (pairs)
    return contract_point_cooperative_impl(point, centers, na, owner, seed, gradient, logs,
        products, bar_product, bar_distance, zeros, distances, states, team, norm, ratio,
        logarithm, pair, PreparedCenterGeometry<PreparedRatio, Arithmetic>{pairs, prepared_ratio, radii});
  return contract_point_cooperative_impl(point, centers, na, owner, seed, gradient, logs,
      products, bar_product, bar_distance, zeros, distances, states, team, norm, ratio,
      logarithm, pair, DirectCenterGeometry<Norm, Ratio, Arithmetic>{centers, norm, ratio, radii});
}

// Large domains stream a bounded strip of triangular rows through one block.
// Each atom owns its log/gradient entries and gathers only incident strip edges,
// in its original triangular order. Normalization separates two complete pair
// passes; rematerialization keeps storage O(rows*natom), not O(natom^2).
// Team::all publishes votes collectively and completes every participant's read
// before a later vote can overwrite the same shared flag.
template <class Arithmetic, class Accumulation, class Team, class Norm, class Ratio, class Log, class Pair, class Geometry>
GENERATIVEQC_GRID_HD bool contract_point_tiled_cooperative_impl(
    const double* point, const double* centers, size_t na, size_t owner, Arithmetic seed,
    Accumulation* gradient, Arithmetic* logs, Arithmetic* products, Arithmetic* bar_product,
    Arithmetic* bar_distance, size_t* zeros, std::array<Arithmetic, 4>* distances,
    BasicPointPair<Arithmetic>* states, size_t rows, Team team, Norm norm, Ratio ratio, Log logarithm,
    Pair pair, Geometry geometry) {
  if (!rows) return false;
  bool point_valid = true;
  for (size_t atom = team.rank(); atom < na; atom += team.size()) {
    bool valid = true;
    distances[atom] = distance<Arithmetic>(point, centers + 3 * atom, norm, valid);
    point_valid = point_valid && valid;
    logs[atom] = 0;
    zeros[atom] = 0;
    bar_distance[atom] = 0;
  }
  if (!team.all(point_valid)) return false;
  if (na == 1) { team.sync(); return true; }
  Arithmetic maximum = 0;
  for (size_t pass = 0; pass < 2; ++pass) {
    for (size_t begin = 1; begin < na; begin += rows) {
      const size_t end = std::min(na, begin + rows);
      const size_t offset = center_pair_index(begin, 0);
      const size_t count = center_pair_index(end, 0) - offset;
      bool tile_valid = true;
      for (size_t index = team.rank(); index < count; index += team.size()) {
        const size_t global_index = offset + index;
        const size_t a = triangular_row(global_index);
        const size_t b = global_index - center_pair_index(a, 0);
        bool valid = true;
        const auto separation = geometry.separation(a, b, valid);
        auto state = pass == 0
            ? point_pair(distances[a][0] - distances[b][0], a, b, separation[0],
                         geometry, logarithm, pair)
            : point_pair<false>(distances[a][0] - distances[b][0], a, b, separation[0],
                                geometry, logarithm, pair);
        tile_valid = tile_valid && valid && std::isfinite(state.factor[0]);
        if (pass == 1) {
          std::array<Arithmetic, 4> pullback{};
          if (state.factor[1] != 0) {
            const Arithmetic bar_mu = pair_adjoint<false>(state, a, b, logs, products,
                bar_product, zeros, maximum, logarithm);
            pullback[0] = bar_mu * state.ratio[0];
            const Arithmetic grad_scale = bar_mu * state.ratio[1];
            for (size_t k = 0; k < 3; ++k)
              pullback[k + 1] = grad_scale * separation[k + 1];
          }
          state.ratio = {pullback[0], pullback[1]};
          state.factor = {pullback[2], pullback[3]};
        }
        states[index] = state;
      }
      // The team vote publishes the strip and makes failures collective without
      // every participant rescanning all pair states.
      if (!team.all(tile_valid)) return false;
      for (size_t atom = team.rank(); atom < na; atom += team.size()) {
        // Lower neighbors exist only in atom's own row; upper neighbors exist
        // only in the strip's later rows. Every edge is read twice in total.
        const size_t lower = atom >= begin && atom < end ? atom : 0;
        const size_t upper_begin = std::max(atom + 1, begin);
        const size_t upper = end > upper_begin ? end - upper_begin : 0;
        if (lower + upper == 0) continue;
        if (pass == 0) {
          Arithmetic log_acc = logs[atom];
          size_t zero_acc = zeros[atom];
          if (lower) {
            const size_t row_base = center_pair_index(atom, 0) - offset;
            for (size_t b = 0; b < lower; ++b) {
              const auto& state = states[row_base + b];
              if (state.factor[0] > 0) log_acc += state.logarithm[0][0];
              else ++zero_acc;
            }
          }
          for (size_t a = upper_begin; a < upper_begin + upper; ++a) {
            const auto& state = states[center_pair_index(a, atom) - offset];
            if (1 - state.factor[0] > 0) log_acc += state.logarithm[1][0];
            else ++zero_acc;
          }
          logs[atom] = log_acc;
          zeros[atom] = zero_acc;
        } else {
          Arithmetic bd_acc = bar_distance[atom];
          Accumulation gx = gradient[3 * atom];
          Accumulation gy = gradient[3 * atom + 1];
          Accumulation gz = gradient[3 * atom + 2];
          if (lower) {
            const size_t row_base = center_pair_index(atom, 0) - offset;
            for (size_t b = 0; b < lower; ++b) {
              const auto& state = states[row_base + b];
              bd_acc += state.ratio[0];
              gx += state.ratio[1];
              gy += state.factor[0];
              gz += state.factor[1];
            }
          }
          for (size_t a = upper_begin; a < upper_begin + upper; ++a) {
            const auto& state = states[center_pair_index(a, atom) - offset];
            bd_acc -= state.ratio[0];
            gx -= state.ratio[1];
            gy -= state.factor[0];
            gz -= state.factor[1];
          }
          bar_distance[atom] = bd_acc;
          gradient[3 * atom] = gx;
          gradient[3 * atom + 1] = gy;
          gradient[3 * atom + 2] = gz;
        }
      }
      team.sync();  // all incident-edge consumers finish before strip reuse
    }
    if (pass == 0) {
      maximum = maximum_log_product(na, logs, zeros);
      if (!std::isfinite(maximum)) return false;
      if (team.rank() == 0)
        normalized_product_adjoint(na, owner, seed, logs, products, bar_product, zeros,
                                   maximum, ratio);
      team.sync();
    }
  }
  if (team.rank() == 0) point_motion_adjoint(na, owner, bar_distance, distances, gradient);
  team.sync();
  return true;
}
template <class Arithmetic, class Accumulation, class Team, class Norm, class Ratio, class Log, class Pair, class PreparedRatio>
GENERATIVEQC_GRID_HD bool contract_point_tiled_cooperative(
    const double* point, const double* centers, size_t na, size_t owner, Arithmetic seed,
    Accumulation* gradient, Arithmetic* logs, Arithmetic* products, Arithmetic* bar_product,
    Arithmetic* bar_distance, size_t* zeros, std::array<Arithmetic, 4>* distances,
    BasicPointPair<Arithmetic>* states, size_t rows, Team team, Norm norm, Ratio ratio, Log logarithm, Pair pair,
    const CenterPair* pairs, PreparedRatio prepared_ratio, const double* radii = nullptr) {
  if (pairs)
    return contract_point_tiled_cooperative_impl(point, centers, na, owner, seed, gradient,
        logs, products, bar_product, bar_distance, zeros, distances, states, rows, team,
        norm, ratio, logarithm, pair, PreparedCenterGeometry<PreparedRatio, Arithmetic>{pairs, prepared_ratio, radii});
  return contract_point_tiled_cooperative_impl(point, centers, na, owner, seed, gradient,
      logs, products, bar_product, bar_distance, zeros, distances, states, rows, team,
      norm, ratio, logarithm, pair, DirectCenterGeometry<Norm, Ratio, Arithmetic>{centers, norm, ratio, radii});
}
}  // namespace generativeqc_grid_adjoint
#undef GENERATIVEQC_GRID_HD
"""


def emit_grid_adjoint() -> str:
    """Emit the shared bounded Becke normalized-product reverse traversal."""
    program = grid_response_program("treutler_adjust")
    graph, primal = program.graph, program.roots[0]
    slope = graph.differentiate(primal, graph.variable("mu"))
    # The elemental adjustment depends only on the immutable radius pair, so
    # owners that revisit a pair may evaluate it once and pass it explicitly.
    functions = [
        (
            "GENERATIVEQC_GRID_HD inline double coordinate_adjustment(size_t a, size_t b, const double* radii) {\n"
            "const double ratio = std::sqrt(radii[b] / radii[a]);\n"
            "return std::clamp(.25 * (ratio - 1.0 / ratio), -.5, .5);}"
        )
    ]
    # Emit each supported arithmetic type through the existing typed lowerer;
    # no second algebra or token rewriting supplies the correction derivative.
    for scalar_type in ("double", "float"):
        emitter = ScalarCEmitter(
            graph, {"mu": "mu", "adjustment": "adjustment"}, scalar_type=scalar_type
        )
        emitter.emit((primal, slope))
        functions.append(
            "\n".join(
                [
                    f"GENERATIVEQC_GRID_HD std::array<{scalar_type},3> adjust_coordinate_with(std::array<{scalar_type},3> value, {scalar_type} adjustment) {{",
                    f"using Arithmetic = {scalar_type};",
                    "const bool clipped = value[0] <= -1 || value[0] >= 1;",
                    "const Arithmetic mu = std::clamp(value[0], Arithmetic(-1), Arithmetic(1));",
                    *emitter.lines,
                    "return {"
                    + emitter.reference(primal)
                    + ", clipped ? Arithmetic(0) : value[1] * "
                    + emitter.reference(slope)
                    + ", clipped ? Arithmetic(0) : value[2] * "
                    + emitter.reference(slope)
                    + "};}",
                    f"GENERATIVEQC_GRID_HD std::array<{scalar_type},3> adjust_coordinate(std::array<{scalar_type},3> value, size_t a, size_t b, const double* radii) {{",
                    "if (!radii) return value;",
                    f"return adjust_coordinate_with(value, {scalar_type}(coordinate_adjustment(a, b, radii)));}}",
                ]
            )
        )
    return _GRID_ADJOINT_SOURCE.replace(
        "@CENTER_PAIR_LAYOUT@", emit_center_pair_layout()
    ).replace("@TREUTLER_ADJUSTMENT@", "\n".join(functions))


def _emit_prepared_ratio(
    *, device: bool, scalar_type: str = "double", suffix: str = ""
) -> str:
    """Cut geometry-only nodes from the existing ratio AD graph, without rewriting it."""
    program = grid_response_program("ratio")
    graph, primal = program.graph, program.roots[0]
    roots = (
        primal,
        *(graph.differentiate(primal, graph.variable(n)) for n in ("a", "b")),
    )
    order = tuple(graph.topological_order(roots))
    dependent = {}
    for identifier in order:
        node = graph.nodes[identifier]
        dependent[identifier] = (
            node.operation == "variable" and node.payload == "a"
        ) or any(dependent[argument] for argument in node.arguments)
    boundary = {
        argument
        for identifier in order
        if dependent[identifier]
        for argument in graph.nodes[identifier].arguments
        if not dependent[argument]
        and graph.nodes[argument].operation not in ("constant", "variable")
    }
    boundary.update(root.identifier for root in roots if not dependent[root.identifier])
    # The retained ABI is reciprocal(R), -pow(R, -2), including the original
    # operation order. Fail generation if the authoritative graph changes it.
    retained = tuple(identifier for identifier in order if identifier in boundary)
    if len(retained) != 2:
        raise ValueError("unexpected geometry-only ratio graph boundary")
    from generativeqc_compiler.integral.expr import Expr

    expressions = tuple(Expr(graph, identifier) for identifier in retained)
    prefix = "__device__" if device else "static"
    prepare = ScalarCEmitter(graph, {"b": "b"}, scalar_type=scalar_type)
    prepare.emit(expressions)
    consume = ScalarCEmitter(graph, {"a": "a", "b": "b"}, scalar_type=scalar_type)
    # Bind every invariant node, not just the cut, so emission cannot leave dead
    # reciprocal/pow work in the pointwise body.
    for identifier in order:
        if not dependent[identifier]:
            consume.names[identifier] = "unused_geometry_node"
    for index, identifier in enumerate(retained):
        consume.names[identifier] = f"geometry[{index}]"
    consume.emit(roots)
    if "unused_geometry_node" in "\n".join(consume.lines):
        raise ValueError("incomplete geometry-only ratio graph boundary")
    return (
        "\n".join(
            [
                f"{prefix} std::array<{scalar_type}, 2> local_ratio_geometry{suffix}({scalar_type} b) {{",
                *prepare.lines,
                "return {"
                + ", ".join(prepare.reference(root) for root in expressions)
                + "};",
                "}",
                f"{prefix} std::array<{scalar_type}, 3> local_ratio_prepared{suffix}({scalar_type} a, const {scalar_type}* geometry) {{",
                *consume.lines,
                "return {"
                + ", ".join(consume.reference(root) for root in roots)
                + "};",
                "}",
            ]
        )
        + "\n"
    )


def emit_grid_partials(
    iterations: typing.Any = 3,
    *,
    device: typing.Any = False,
    scalar_type: str = "double",
    suffix: str = "",
) -> typing.Any:
    """Shared local AD construction for CPU and CUDA traversal owners."""
    lines = []
    identities = {}
    lines.append(
        _emit_prepared_ratio(device=device, scalar_type=scalar_type, suffix=suffix)
    )
    for kind, names in (
        ("norm", ("x", "y", "z")),
        ("ratio", ("a", "b")),
        ("log", ("p",)),
        ("becke", ("mu",)),
    ):
        program = grid_response_program(kind, iterations)
        graph, primal = program.graph, program.roots[0]
        roots = (
            primal,
            *(graph.differentiate(primal, graph.variable(name)) for name in names),
        )
        emitter = ScalarCEmitter(
            graph, {name: name for name in names}, scalar_type=scalar_type
        )
        emitter.emit(roots)
        lines += [
            f"{'__device__' if device else 'static'} std::array<{scalar_type}, {len(roots)}> local_{kind}{suffix}({', '.join(scalar_type + ' ' + name for name in names)}) {{",
            *emitter.lines,
            "return {" + ", ".join(emitter.reference(root) for root in roots) + "};",
            "}",
        ]
        identities[kind] = program.identity
    identity = canonical_hash({"schema": "grid-cpu-adjoint-v1", "programs": identities})
    lines.append(f"// Shared grid graphs: {identity}")
    return "\n".join(lines) + "\n"


def emit_grid_contraction(iterations: typing.Any = 3) -> typing.Any:
    """Generate the bounded Becke adjoint from compiler-owned composition."""
    lines = [
        emit_grid_adjoint(),
        '#include "grid_response_cpu.hpp"',
        emit_grid_partials(iterations),
    ]
    lines += [
        'extern "C" int grid_contract(const double* points, size_t np, const double* centers, size_t na, const int64_t* owners, const double* seeds, double* output, size_t no, size_t budget, size_t max_pairs, double tolerance) noexcept {',
        "return generativeqc_grid_cpu::contract(points, np, centers, na, owners, seeds, output, no, budget, max_pairs, tolerance, local_norm, local_ratio, local_log, local_becke, local_ratio_geometry, local_ratio_prepared);",
        "}",
    ]
    lines += [
        'extern "C" int grid_contract_radii(const double* points, size_t np, const double* centers, size_t na, const int64_t* owners, const double* seeds, double* output, size_t no, size_t budget, size_t max_pairs, double tolerance, const double* radii) noexcept {',
        "return generativeqc_grid_cpu::contract(points, np, centers, na, owners, seeds, output, no, budget, max_pairs, tolerance, local_norm, local_ratio, local_log, local_becke, local_ratio_geometry, local_ratio_prepared, radii);",
        "}",
    ]
    return "\n".join(lines) + "\n"


class NativeGridContraction:
    """Strict FP64 CPU ABI; seeds are energy-density times raw atomic measure.

    Points move with their integer owner. The result contracts into ALL nuclear
    coordinates, with no point/atom/coordinate Jacobian and no scalar interpreter.
    max_bytes covers native scratch plus conservative adapter staging; it is not
    a simultaneous endpoint/SCF resource reservation.
    """

    def __init__(
        self,
        *,
        compiler: typing.Any,
        cache: typing.Any,
        iterations: typing.Any = 3,
        max_bytes: typing.Any = 8 * 1024 * 1024,
        max_pair_visits: typing.Any = 100_000_000,
    ) -> None:
        if not isinstance(compiler, CppCompilerAdapter):
            raise TypeError("native grid requires a CPU compiler adapter")
        checked_int(max_bytes, "grid byte budget", high=(1 << 63) - 1)
        checked_int(max_pair_visits, "grid work budget", low=0, high=(1 << 63) - 1)
        self.max_pair_visits = max_pair_visits
        self.max_bytes = max_bytes
        source = emit_grid_contraction(iterations)
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (canonical_hash(source) + ".cpp")
        cache_source(path, source)
        header = asset_path("src/dft/grid_response_cpu.hpp")
        self.artifact = compile_runtime(
            compiler,
            cache,
            path,
            headers=(header,),
            options=("-ffp-contract=off", f"-I{header.parent}"),
        )
        self.identity = self.artifact.metadata["key"]
        self.library = ct.CDLL(str(self.artifact.library))
        self.call = self.library.grid_contract
        self.call.argtypes = [
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_int64),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_double,
        ]
        self.call.restype = ct.c_int
        self.call_radii = self.library.grid_contract_radii
        self.call_radii.argtypes = [*self.call.argtypes, ct.POINTER(ct.c_double)]
        self.call_radii.restype = ct.c_int

    def contract(
        self,
        points: typing.Any,
        centers: typing.Any,
        owners: typing.Any,
        seeds: typing.Any,
        *,
        coincident_tolerance: typing.Any = 1e-12,
        atomic_radii: typing.Any = None,
    ) -> typing.Any:
        """Return a detached gradient, publishing nothing on a late native error."""
        points, centers, owners, seeds = map(
            np.asarray, (points, centers, owners, seeds)
        )
        if (
            points.ndim != 2
            or points.shape[1:] != (3,)
            or centers.ndim != 2
            or centers.shape[1:] != (3,)
            or not len(centers)
        ):
            raise ValueError("grid points/centers require (n,3) and nonempty centers")
        npnt, natom = len(points), len(centers)
        if atomic_radii is not None:
            atomic_radii = np.ascontiguousarray(atomic_radii, dtype=np.float64)
            if (
                atomic_radii.shape != (natom,)
                or not np.isfinite(atomic_radii).all()
                or np.any(atomic_radii <= 0)
            ):
                raise ValueError(
                    "partition radii must be finite positive values per atom"
                )
        if (1 + 2 * npnt) * natom * (natom - 1) // 2 > self.max_pair_visits:
            raise ValueError("grid work budget exceeded")
        if (
            8 * (10 * npnt + (30 + int(atomic_radii is not None)) * natom)
            > self.max_bytes
        ):
            raise ValueError("grid byte budget exceeded")
        if (
            owners.shape != (npnt,)
            or owners.dtype != np.int64
            or seeds.shape != (npnt,)
        ):
            raise ValueError("grid owners require int64 and seeds require point shape")
        if any(
            v.dtype != np.float64 or not np.isfinite(v).all()
            for v in (points, centers, seeds)
        ):
            raise ValueError("grid inputs require finite float64")
        points, centers, owners, seeds = map(
            np.ascontiguousarray, (points, centers, owners, seeds)
        )
        output = np.empty((natom, 3))
        ptr = lambda a: a.ctypes.data_as(ct.POINTER(ct.c_double))
        call = self.call if atomic_radii is None else self.call_radii
        code = call(
            ptr(points),
            npnt,
            ptr(centers),
            natom,
            owners.ctypes.data_as(ct.POINTER(ct.c_int64)),
            ptr(seeds),
            ptr(output),
            output.size,
            self.max_bytes,
            self.max_pair_visits,
            coincident_tolerance,
            *([] if atomic_radii is None else [ptr(atomic_radii)]),
        )
        if code:
            raise ValueError(
                f"native grid contraction failed ({code}); invalid or nonsmooth inputs"
            )
        return immutable(output)
