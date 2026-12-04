#ifndef GENERATIVEQC_INTEGRALS_ECP_F12_CATALOG_HPP
#define GENERATIVEQC_INTEGRALS_ECP_F12_CATALOG_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

#include "core/types.hpp"

namespace generativeqc::integrals {

namespace detail {

struct RawSmallCoreMdfEcpEntry {
  int channel;  // -1 for local, 0=s, 1=p, 2=d, 3=f
  unsigned power;
  double exponent;
  double coefficient;
};

// Stuttgart-Cologne ECP10MDF for Br (Z=35, 10 core electrons, Z_eff=25).
// Source: Peterson et al., J. Chem. Phys. 119, 11113 (2003); verified against
// BSE / PySCF cc-pvdz-pp.
inline constexpr RawSmallCoreMdfEcpEntry kBrEcp10Mdf[] = {
    // s channel (l = 0)
    {0, 2, 70.024257, 49.962834},
    {0, 2, 31.178412, 370.014205},
    {0, 2, 7.156593, 10.241439},
    // p channel (l = 1)
    {1, 2, 46.773471, 99.112244},
    {1, 2, 46.184120, 198.253046},
    {1, 2, 21.713858, 28.261740},
    {1, 2, 20.941792, 56.623366},
    // d channel (l = 2)
    {2, 2, 50.698839, -18.605853},
    {2, 2, 50.644764, -27.923280},
    {2, 2, 15.447509, -0.379693},
    {2, 2, 15.500259, -0.780583},
    {2, 2, 2.800391, 0.035968},
    {2, 2, 1.077480, 0.094397},
    // f channel (l = 3)
    {3, 2, 14.465606, -1.091269},
    {3, 2, 21.234065, -2.887691},
};

// Stuttgart-Cologne ECP28MDF for I (Z=53, 28 core electrons, Z_eff=25).
// Source: Peterson et al., J. Chem. Phys. 119, 11113 (2003); verified against
// BSE / PySCF cc-pvdz-pp and tests/data/conventional_ecp_cbs/native_basis_tz.json.
inline constexpr RawSmallCoreMdfEcpEntry kIEcp28Mdf[] = {
    // s channel (l = 0)
    {0, 2, 40.033376, 49.989649},
    {0, 2, 17.300576, 281.006556},
    {0, 2, 8.851720, 61.416739},
    // p channel (l = 1)
    {1, 2, 15.720141, 67.416239},
    {1, 2, 15.208222, 134.807696},
    {1, 2, 8.294186, 14.566548},
    {1, 2, 7.753949, 28.968422},
    // d channel (l = 2)
    {2, 2, 13.817751, 35.538756},
    {2, 2, 13.587805, 53.339759},
    {2, 2, 6.947630, 9.716466},
    {2, 2, 6.960099, 14.977500},
    // f channel (l = 3)
    {3, 2, 18.522950, -20.176618},
    {3, 2, 18.251035, -26.088077},
    {3, 2, 7.557901, -0.220434},
    {3, 2, 7.597404, -0.221646},
};

}  // namespace detail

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
 *
 * Defined inline so header-only admission gates (e.g., `df_spin_domain.hpp`)
 * enforce the single canonical table without introducing link dependencies on
 * standalone host probes.
 */
[[nodiscard]] inline bool is_qualified_small_core_mdf_ecp_system(
    const core::System& system) noexcept {
  if (system.basis_representation != core::kSphericalBasis || system.ecp_terms.empty()) {
    return false;
  }
  for (const auto& term : system.ecp_terms) {
    if (term.atom_index >= system.atoms.size() || system.atoms[term.atom_index].ecp_core == 0 ||
        !std::isfinite(term.exponent) || term.exponent <= 0.0 || !std::isfinite(term.coefficient)) {
      return false;
    }
  }
  bool has_ecp_atom = false;
  for (std::size_t atom_index = 0; atom_index < system.atoms.size(); ++atom_index) {
    const auto& atom = system.atoms[atom_index];
    if (atom.ecp_core == 0) {
      continue;
    }
    const detail::RawSmallCoreMdfEcpEntry* table = nullptr;
    std::size_t table_size = 0;
    if (atom.atomic_number == 35 && atom.ecp_core == 10) {
      table = detail::kBrEcp10Mdf;
      table_size = std::size(detail::kBrEcp10Mdf);
    } else if (atom.atomic_number == 53 && atom.ecp_core == 28) {
      table = detail::kIEcp28Mdf;
      table_size = std::size(detail::kIEcp28Mdf);
    } else {
      return false;
    }
    has_ecp_atom = true;
    // Stack-only match tracker keeps this predicate allocation-free and noexcept.
    bool matched[16] = {};
    if (table_size > std::size(matched)) {
      return false;
    }
    for (const auto& term : system.ecp_terms) {
      if (term.atom_index != atom_index) {
        continue;
      }
      // BSE/NWChem records include a zero-coefficient local g channel (-1).
      if (term.channel == -1 && term.coefficient == 0.0) {
        continue;
      }
      bool found = false;
      for (std::size_t k = 0; k < table_size; ++k) {
        if (matched[k]) {
          continue;
        }
        const auto& expected = table[k];
        if (term.channel == expected.channel && term.power == expected.power &&
            std::abs(term.exponent - expected.exponent) <=
                1.0e-12 * std::max(1.0, std::abs(expected.exponent)) &&
            std::abs(term.coefficient - expected.coefficient) <=
                1.0e-12 * std::max(1.0, std::abs(expected.coefficient))) {
          matched[k] = true;
          found = true;
          break;
        }
      }
      if (!found) {
        return false;
      }
    }
    for (std::size_t k = 0; k < table_size; ++k) {
      if (!matched[k]) {
        return false;
      }
    }
  }
  return has_ecp_atom;
}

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
