#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "molecule/basis_geometry_identity.hpp"

namespace generativeqc::molecule {

/** Immutable scalar molecular source, including ECPs, external electrostatics,
 * and periodic boundary conditions. Coulomb-only caches retain
 * BasisGeometryIdentity. Physical reference/response owners must also bind
 * ionic populations and every potential parameter, even when supplied orbitals
 * or matrices happen to be bitwise unchanged. Method, fitting and backend
 * policies remain additional consumer-specific bindings. */
class ScalarHamiltonianIdentity {
 public:
  explicit ScalarHamiltonianIdentity(const core::System& system) : geometry_(system) {
    const auto geometry_bytes = BasisGeometryIdentity::required_storage_bytes(system);
    words_.reserve((required_storage_bytes(system) - geometry_bytes) / sizeof(std::uint64_t));
    visit(system, [&](std::uint64_t word) {
      words_.push_back(word);
      return true;
    });
  }

  /** Bound the complete logical payload without allocating a snapshot. */
  static std::size_t required_storage_bytes(const core::System& system) {
    const auto geometry_bytes = BasisGeometryIdentity::required_storage_bytes(system);
    const auto maximum = std::min(
        std::vector<std::uint64_t>{}.max_size(),
        (std::numeric_limits<std::size_t>::max() - geometry_bytes) / sizeof(std::uint64_t));
    std::size_t words = 0;
    visit(system, [&](std::uint64_t) {
      if (words == maximum) throw std::length_error("scalar Hamiltonian identity is too large");
      ++words;
      return true;
    });
    return geometry_bytes + words * sizeof(std::uint64_t);
  }

  [[nodiscard]] bool matches(const core::System& system) const noexcept {
    if (!geometry_.matches(system)) return false;
    std::size_t index = 0;
    return visit(system,
                 [&](std::uint64_t word) {
                   return index < words_.size() && words_[index++] == word;
                 }) &&
           index == words_.size();
  }

  [[nodiscard]] std::size_t storage_bytes() const noexcept {
    return geometry_.storage_bytes() + words_.capacity() * sizeof(std::uint64_t);
  }

 private:
  template <class Sink>
  static bool visit(const core::System& system, Sink&& sink) {
    if (!sink(2) || !sink(static_cast<std::uint64_t>(system.charge)) ||
        !sink(static_cast<std::uint64_t>(system.electron_count)) || !sink(system.multiplicity) ||
        !sink(system.ecp_terms.size()))
      return false;
    for (const auto& term : system.ecp_terms)
      if (!sink(term.atom_index) || !sink(static_cast<std::uint64_t>(term.channel)) ||
          !sink(term.power) || !sink(std::bit_cast<std::uint64_t>(term.exponent)) ||
          !sink(std::bit_cast<std::uint64_t>(term.coefficient)))
        return false;
    // Bind external electrostatic embedding (QM/MM point charges and periodic
    // Mulliken response terms) so systems sharing QM geometry/basis with
    // different embedding fields never collide in reference/response caches.
    const auto& ext = system.external_electrostatics;
    if (!sink(ext.point_charges.size())) return false;
    for (const auto& pc : ext.point_charges)
      if (!sink(std::bit_cast<std::uint64_t>(pc.position[0])) ||
          !sink(std::bit_cast<std::uint64_t>(pc.position[1])) ||
          !sink(std::bit_cast<std::uint64_t>(pc.position[2])) ||
          !sink(std::bit_cast<std::uint64_t>(pc.charge)))
        return false;
    if (!sink(ext.periodic_mm_shift.size())) return false;
    for (double value : ext.periodic_mm_shift)
      if (!sink(std::bit_cast<std::uint64_t>(value))) return false;
    if (!sink(ext.periodic_image_response.size())) return false;
    for (double value : ext.periodic_image_response)
      if (!sink(std::bit_cast<std::uint64_t>(value))) return false;
    // Bind periodic boundary conditions, lattice, k-point mesh, and smearing.
    const auto& periodic = system.periodic;
    const std::uint64_t pbc_mask =
        (periodic.enabled ? 1ULL : 0ULL) | (periodic.pbc[0] ? 2ULL : 0ULL) |
        (periodic.pbc[1] ? 4ULL : 0ULL) | (periodic.pbc[2] ? 8ULL : 0ULL);
    if (!sink(pbc_mask)) return false;
    for (double entry : periodic.lattice)
      if (!sink(std::bit_cast<std::uint64_t>(entry))) return false;
    if (!sink(periodic.kpoints.size())) return false;
    for (const auto& kp : periodic.kpoints)
      if (!sink(std::bit_cast<std::uint64_t>(kp.fractional[0])) ||
          !sink(std::bit_cast<std::uint64_t>(kp.fractional[1])) ||
          !sink(std::bit_cast<std::uint64_t>(kp.fractional[2])) ||
          !sink(std::bit_cast<std::uint64_t>(kp.weight)))
        return false;
    if (!sink(static_cast<std::uint64_t>(periodic.occupation_scheme)) ||
        !sink(std::bit_cast<std::uint64_t>(periodic.smearing_width_eh)))
      return false;
    return true;
  }

  BasisGeometryIdentity geometry_;
  std::vector<std::uint64_t> words_;
};

}  // namespace generativeqc::molecule
