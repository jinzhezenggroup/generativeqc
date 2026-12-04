#pragma once

#include <algorithm>
#include <stdexcept>

#include "core/types.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf::cuda_execution {

/** Return true when `orbital` carries a complete, qualified small-core Br/I
 * scalar MDF ECP (Br Z=35 ECP10MDF or I Z=53 ECP28MDF) in a real-spherical basis.
 * Incomplete ECP metadata (nonzero ecp_core with empty ecp_terms), non-Br/I ECP
 * cores, or Cartesian bases return false so admission remains fail-closed.
 */
inline bool is_qualified_small_core_halide_ecp(const core::System& orbital) noexcept {
  if (orbital.basis_representation != core::kSphericalBasis || orbital.ecp_terms.empty()) {
    return false;
  }
  bool has_ecp_atom = false;
  for (const auto& atom : orbital.atoms) {
    if (atom.ecp_core == 0) continue;
    const bool valid_br = (atom.atomic_number == 35 && atom.ecp_core == 10);
    const bool valid_i = (atom.atomic_number == 53 && atom.ecp_core == 28);
    if (!valid_br && !valid_i) return false;
    has_ecp_atom = true;
  }
  if (!has_ecp_atom) return false;
  for (const auto& term : orbital.ecp_terms) {
    if (term.atom_index >= orbital.atoms.size() || orbital.atoms[term.atom_index].ecp_core == 0) {
      return false;
    }
  }
  return true;
}

/** Qualified CUDA DF spin-domain admission (#3203, #3529):
 * - Restricted full DF admits orbital shells through g (l <= 4).
 * - Unrestricted full DF admits orbital shells through g (l <= 4) for:
 *   1. all-electron real-spherical systems; and
 *   2. qualified small-core Br/I scalar MDF ECP real-spherical systems in
 *      singlet or doublet states (`("uhf", 1)` / `("uhf", 2)`), because scalar
 *      MDF ECPs are spin-independent one-electron operators.
 * - Cartesian systems, unsupported/incomplete ECPs, and higher-multiplicity ECP
 *   states remain fail-closed above f (l > 3).
 */
inline void require_cuda_df_spin_domain(const core::System& orbital, FockSpin spin) {
  if (spin != FockSpin::Unrestricted) return;
  const bool no_ecp_cores = std::all_of(orbital.atoms.begin(), orbital.atoms.end(),
                                        [](const core::Atom& atom) { return atom.ecp_core == 0; });
  const bool spherical_all_electron = orbital.basis_representation == core::kSphericalBasis &&
                                      orbital.ecp_terms.empty() && no_ecp_cores;
  const bool qualified_halide_ecp = (orbital.multiplicity == 1 || orbital.multiplicity == 2) &&
                                    is_qualified_small_core_halide_ecp(orbital);
  const bool admits_orbital_g = spherical_all_electron || qualified_halide_ecp;
  const unsigned max_l = admits_orbital_g ? 4U : 3U;
  for (const auto& shell : orbital.shells) {
    if (shell.angular_momentum > max_l) {
      throw std::invalid_argument(
          admits_orbital_g
              ? "unrestricted spherical CUDA DF supports orbital shells through g (l <= 4)"
              : "unrestricted Cartesian/unqualified-ECP CUDA DF supports orbital shells only "
                "through f (l <= 3)");
    }
  }
}

}  // namespace generativeqc::scf::cuda_execution
