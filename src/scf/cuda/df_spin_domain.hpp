#pragma once

#include <algorithm>
#include <stdexcept>

#include "core/types.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf::cuda_execution {

/** Qualified CUDA DF spin-domain admission (#3203):
 * - Restricted full DF admits orbital shells through g (l <= 4).
 * - Unrestricted full DF admits orbital shells through g (l <= 4) for
 *   all-electron real-spherical systems, and through f (l <= 3) for Cartesian
 *   or ECP systems.
 */
inline void require_cuda_df_spin_domain(const core::System& orbital, FockSpin spin) {
  if (spin != FockSpin::Unrestricted) return;
  const bool no_ecp_cores = std::all_of(orbital.atoms.begin(), orbital.atoms.end(),
                                        [](const core::Atom& atom) { return atom.ecp_core == 0; });
  const bool spherical_all_electron = orbital.basis_representation == core::kSphericalBasis &&
                                      orbital.ecp_terms.empty() && no_ecp_cores;
  const unsigned max_l = spherical_all_electron ? 4U : 3U;
  for (const auto& shell : orbital.shells) {
    if (shell.angular_momentum > max_l) {
      throw std::invalid_argument(spherical_all_electron
                                      ? "unrestricted all-electron spherical CUDA DF supports "
                                        "orbital shells through g (l <= 4)"
                                      : "unrestricted Cartesian/ECP CUDA DF supports orbital "
                                        "shells only through f (l <= 3)");
    }
  }
}

}  // namespace generativeqc::scf::cuda_execution
