#ifndef GENERATIVEQC_INTEGRALS_ECP_F12_CATALOG_HPP
#define GENERATIVEQC_INTEGRALS_ECP_F12_CATALOG_HPP

#include <cstddef>

#include "core/types.hpp"

namespace generativeqc::integrals {

/** Return the small-core Stuttgart-Cologne MDF core electron count for supported
 * F12 heavy halogens (#3204): 10 for Br (ECP10MDF) and 28 for I (ECP28MDF);
 * returns 0 for elements without a bundled small-core F12 ECP record.
 */
[[nodiscard]] int small_core_mdf_ecp_electrons(int atomic_number) noexcept;

/** Attach the canonical small-core Stuttgart-Cologne scalar ECP (ECP10MDF for Br,
 * ECP28MDF for I; Peterson et al., J. Chem. Phys. 119, 11113 (2003)) to every
 * Br/I atom in `orbital_system`.
 *
 * Updates `atom.ecp_core` and appends `core::EcpTerm` records for each matching
 * atom. Auxiliary/OptRI systems must remain free of ECP assignments (#3204).
 * Returns the number of atoms that received an ECP attachment.
 */
std::size_t attach_small_core_mdf_ecp(core::System& orbital_system);

/** Return true iff `system` uses a real-spherical basis, carries at least one
 * ECP atom, and every ECP atom matches the canonical small-core Stuttgart-Cologne
 * scalar potential (Br Z=35 ECP10MDF or I Z=53 ECP28MDF) with exact channel,
 * power, exponent, and coefficient parameters (zero-coefficient local channel
 * terms are permitted for BSE/NWChem records) (#3529).
 */
[[nodiscard]] bool is_qualified_small_core_mdf_ecp_system(const core::System& system) noexcept;

/** Validate #3204 ECP assignment invariants across OBS, CABS/OptRI, and DF
 * auxiliary systems:
 * - CABS and DF auxiliary basis records must carry zero `ecp_terms`.
 * - Each atom's `ecp_core` on CABS/DF auxiliary must either be 0 (ECP-free
 *   auxiliary record) or match `obs_system.atoms[i].ecp_core`.
 */
void validate_f12_ecp_assignment(const core::System& obs_system, const core::System& cabs_system,
                                 const core::System& df_aux_system);

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_ECP_F12_CATALOG_HPP
