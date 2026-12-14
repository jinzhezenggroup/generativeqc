#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <stdexcept>

#include "runtime/bounded_workspace.hpp"

namespace generativeqc::dft {

/** The native CPU stationary integral consumer's declared source/weight capacity.
 * Provider recurrence temporaries and allocator overhead are not part of this cap.
 */
inline constexpr std::size_t cpu_stationary_force_source_bytes = 256u << 20;

/** Value, Cartesian gradient, and Cartesian Hessian AO tiles for host XC.
 * A semilocal meta-GGA uses the first-order tile during SCF and the
 * second-order tile for its nuclear pullback. Its tau values are point-local,
 * not another allocated AO or grid panel. */
inline std::size_t host_xc_ao_tile_elements(std::size_t aos, std::size_t points,
                                            unsigned derivative_order) {
  constexpr std::size_t planes[] = {1, 4, 10};
  if (derivative_order >= std::size(planes))
    throw std::invalid_argument("unsupported host XC AO derivative order");
  return runtime::size_mul(planes[derivative_order], runtime::size_mul(aos, points));
}

/** Becke logs and partitions, then one log derivative per atom and its average. */
inline std::size_t partition_derivative_elements(std::size_t atoms) {
  using runtime::size_add;
  using runtime::size_mul;
  return size_add(size_mul(3, size_mul(atoms, atoms)), size_mul(5, atoms));
}

/** Numeric buffers owned by the stationary semilocal XC pullback, including
 * the AO tile and whole-grid weight cotangents still live in the Becke phase.
 * Borrowed grid, AO basis and spin D/W are accounted by their owners.
 */
inline std::size_t cpu_stationary_xc_workspace_bytes(std::size_t atoms, std::size_t aos,
                                                     std::size_t points, std::size_t tile) {
  using runtime::size_add;
  using runtime::size_mul;
  const auto ao_tile = host_xc_ao_tile_elements(aos, std::min(tile, points), 2);
  const auto gradient_and_jets = size_add(size_mul(6, atoms), size_mul(4, aos));
  return size_mul(sizeof(double), size_add(size_add(ao_tile, size_add(gradient_and_jets, points)),
                                           atoms > 1 ? partition_derivative_elements(atoms) : 0));
}

}  // namespace generativeqc::dft
