#pragma once

#include <cstddef>
#include <initializer_list>
#include <limits>

#include "runtime/bounded_workspace.hpp"

namespace generativeqc::dft::projection_capacity {

// Charge complete products without constructing a potentially overflowing
// extent. Projection callers validate positive extents before charging work.
inline bool charge(std::size_t& remaining, std::initializer_list<std::size_t> factors) noexcept {
  std::size_t count = 1;
  for (const auto factor : factors)
    if (!runtime::checked_multiply(count, factor, count) || count > remaining) return false;
  remaining -= count;
  return true;
}

inline constexpr auto blas_limit = std::size_t(std::numeric_limits<int>::max());

inline constexpr std::size_t transition_tile_points(bool complete, std::size_t order) noexcept {
  return complete && order <= 128 ? 64 : 128;
}

/** Screen launch-dominated Direct setup only when ordinary small column replay
 * is available. Before charging J/K, repairs or a factor, XC must enqueue at
 * least one update per transition tile. Compare that floor with the generous
 * proxy of a full rotation span per Hessian RHS; this is not a time estimate. */
inline bool direct_projection_amortized(std::size_t order, std::size_t points,
                                        std::size_t rotations, std::size_t rhs,
                                        bool cheap_column_replay) noexcept {
  if (!points || !rotations || !rhs) return false;
  const auto tiles = 1 + (points - 1) / transition_tile_points(true, order);
  return !cheap_column_replay || rotations > tiles / rhs;
}

// Bound both the AO-to-MO jet transform and the transition Gram construction.
// Neither an unusually small active space nor a small grid authorizes an
// unchecked AO panel or BLAS extent.
inline bool fitted_grid(std::size_t order, std::size_t occupied, std::size_t points,
                        std::size_t axes, std::size_t work) noexcept {
  std::size_t rotations{};
  return order <= blas_limit && occupied && occupied < order && points >= 4096 &&
         points <= blas_limit && (axes == 4 || axes == 5) &&
         runtime::checked_multiply(occupied, order - occupied, rotations) &&
         rotations <= blas_limit && charge(work, {4, points, order, order}) &&
         charge(work, {axes, points, rotations, rotations});
}

// Independently bound the fitted AO gather, both AO-to-OV transforms,
// metric whitening, and Gram update. The owner also leases the live panels.
inline bool fitted_coulomb(std::size_t order, std::size_t occupied, std::size_t auxiliary,
                           std::size_t remaining) noexcept {
  std::size_t rotations{};
  return order <= blas_limit && occupied && occupied < order && auxiliary &&
         auxiliary <= blas_limit &&
         runtime::checked_multiply(occupied, order - occupied, rotations) &&
         rotations <= blas_limit && charge(remaining, {auxiliary, order, order}) &&
         charge(remaining, {auxiliary, order, order, occupied}) &&
         charge(remaining, {auxiliary, order, rotations}) &&
         charge(remaining, {auxiliary, auxiliary, rotations}) &&
         charge(remaining, {auxiliary, rotations, rotations});
}

struct Metric {
  std::size_t coordinates{}, rotations{}, rhs{}, rows{}, jets{}, projected{}, fields{}, offsets{},
      refused{}, bytes{};
};

/** The optional overlap-density RHS uses a single arena. Size all GEMMs and
 * visit the full dense overlap audit in the work quote, then size each live
 * panel independently. A refusal leaves the ordinary induced action intact. */
inline bool metric(std::size_t order, std::size_t atoms, std::size_t occupied, std::size_t points,
                   std::size_t tile, std::size_t remaining, std::size_t byte_limit,
                   Metric& result) noexcept {
  Metric plan;
  std::size_t square{}, row_elements{}, jet_elements{}, projected_elements{}, field_elements{},
      rhs_elements{};
  if (!atoms || !points || !tile || tile > blas_limit / 8 || !occupied || occupied >= order ||
      order > blas_limit / 3 || atoms > blas_limit / 3 ||
      !runtime::checked_multiply(occupied, order - occupied, plan.rotations) ||
      plan.rotations > blas_limit)
    return false;
  plan.coordinates = 3 * atoms;
  if (!charge(remaining, {plan.coordinates, order, order}) ||
      !charge(remaining, {28, points, order, order}) ||
      !charge(remaining, {4, points, order, occupied}) ||
      !charge(remaining, {5, points, plan.rotations, plan.coordinates}) ||
      !runtime::checked_multiply(order, order, square) ||
      !runtime::checked_multiply(3, square, row_elements) ||
      !runtime::checked_multiply(8 * tile, order, jet_elements) ||
      !runtime::checked_multiply(3, jet_elements, projected_elements) ||
      !runtime::checked_multiply(5 * tile, plan.coordinates, field_elements) ||
      !runtime::checked_multiply(plan.rotations, plan.coordinates, rhs_elements))
    return false;
  runtime::WorkspaceLayout layout;
  if (!layout.append<double>(rhs_elements, plan.rhs) ||
      !layout.append<double>(row_elements, plan.rows) ||
      !layout.append<double>(jet_elements, plan.jets) ||
      !layout.append<double>(projected_elements, plan.projected) ||
      !layout.append<double>(field_elements, plan.fields) ||
      !layout.append<int>(atoms + 1, plan.offsets) || !layout.append<int>(1, plan.refused) ||
      layout.bytes() > byte_limit)
    return false;
  plan.bytes = layout.bytes();
  result = plan;
  return true;
}

}  // namespace generativeqc::dft::projection_capacity
