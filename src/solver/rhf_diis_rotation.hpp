#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace generativeqc::scf::detail {

// Guard only the representation of the occupied space used to propose the next
// RHF DIIS step. This is never a convergence test. The block rotation stays in
// the occupied space, so each dot product in Cocc Cocc^T should change only at
// rounding scale. Bound it by the largest squared row norm of Cocc.
inline bool same_rhf_density(std::span<const double> current, std::span<const double> rotated,
                             std::size_t nbf, std::size_t n_occ) {
  if (!n_occ || n_occ > nbf || current.size() != rotated.size() || current.size() / nbf != nbf ||
      current.size() % nbf != 0) {
    return false;
  }
  double scale = 0.0;
  for (std::size_t i = 0; i < nbf; ++i) {
    scale = std::max(scale, current[i * nbf + i]);
  }
  const double budget = 32.0 * std::numeric_limits<double>::epsilon() * n_occ * scale;
  if (!(scale > 0.0) || !std::isfinite(budget)) return false;
  for (std::size_t i = 0; i < current.size(); ++i) {
    if (!(std::abs(current[i] - rotated[i]) <= budget)) return false;
  }
  return true;
}

}  // namespace generativeqc::scf::detail
