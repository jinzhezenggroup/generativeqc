#pragma once

#include <algorithm>
#include <cstddef>

#include "core/types.hpp"

namespace generativeqc::dft {

struct CompactRangeDfWorkload {
  bool singleton_restricted_cuda_fp64{};
  bool spherical_all_electron{};
  bool concurrent_exchange_owners{};
  bool nonlocal_correlation{};
  bool explicit_resource_contract{};
  std::size_t orbital_aos{}, auxiliary_aos{}, orbital_max_l{}, auxiliary_max_l{};
};

inline bool compact_range_df_all_electron(const core::System& system) noexcept {
  return system.ecp_terms.empty() && std::none_of(system.atoms.begin(), system.atoms.end(),
                                                 [](const auto& atom) { return atom.ecp_core != 0; });
}

constexpr bool compact_range_df_resource_contract(bool explicit_layout, bool capacity,
                                                    std::size_t reference_budget,
                                                    std::size_t density_fitting_budget) noexcept {
  return explicit_layout || capacity || reference_budget || density_fitting_budget;
}

// Shared qualification for automatic policies on the two radial KS owners.
constexpr bool compact_range_df(CompactRangeDfWorkload work) noexcept {
  return work.singleton_restricted_cuda_fp64 && work.spherical_all_electron &&
         work.concurrent_exchange_owners && !work.nonlocal_correlation &&
         !work.explicit_resource_contract && work.orbital_aos >= 64 &&
         work.orbital_aos <= 124 && work.auxiliary_aos >= 376 && work.auxiliary_aos <= 761 &&
         work.auxiliary_aos < 1024 && work.orbital_max_l <= 2 && work.auxiliary_max_l <= 4;
}

}  // namespace generativeqc::dft
