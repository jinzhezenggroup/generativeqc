#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "scf/reference/mean_field.hpp"
#include "scf/solver/occupation_policy.hpp"
#include "scf/solver/validation_products.hpp"

namespace generativeqc::scf::solver {

/** Select the highest-overlap integer occupations of an already diagonalized
 * operator. Move selected eigenpairs first, keeping energy order within each
 * block. In particular, no physical eigenvalue is shifted or relabeled. */
inline reference::EigenResult follow_occupied_root(reference::EigenResult frame,
                                                   const reference::Matrix& density,
                                                   const reference::Matrix& overlap,
                                                   std::size_t occupied) {
  const auto dimension = frame.values.size();
  if (occupied == 0 || occupied == dimension) return frame;
  const ValidationProducts multiply({}, /*prefer_provider=*/dimension >= 16);
  const auto metric_coefficients = multiply(overlap, frame.vectors, dimension);
  const auto projected = multiply(density, metric_coefficients, dimension);
  std::vector<double> scores(dimension);
  std::vector<std::size_t> order(dimension);
  std::iota(order.begin(), order.end(), 0);
  for (std::size_t row = 0; row < dimension; ++row)
    for (std::size_t orbital = 0; orbital < dimension; ++orbital) {
      const auto entry = row * dimension + orbital;
      scores[orbital] += metric_coefficients[entry] * projected[entry];
    }
  const auto boundary = order.begin() + occupied;
  std::nth_element(order.begin(), boundary, order.end(), [&](auto left, auto right) {
    return better_occupation_fit(scores[left], left, scores[right], right);
  });
  std::sort(order.begin(), boundary);
  std::sort(boundary, order.end());
  auto selected = frame;
  for (std::size_t orbital = 0; orbital < dimension; ++orbital) {
    const auto source = order[orbital];
    selected.values[orbital] = frame.values[source];
    for (std::size_t row = 0; row < dimension; ++row)
      selected.vectors[row * dimension + orbital] = frame.vectors[row * dimension + source];
  }
  return selected;
}

}  // namespace generativeqc::scf::solver
