#pragma once

#include <algorithm>
#include <cstddef>

#include "core/types.hpp"
#include "runtime/cuda_fp64_matrix_policy.hpp"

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
  return system.ecp_terms.empty() &&
         std::none_of(system.atoms.begin(), system.atoms.end(),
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
         !work.explicit_resource_contract && work.orbital_aos >= 64 && work.orbital_aos <= 124 &&
         work.auxiliary_aos >= 376 && work.auxiliary_aos <= 761 && work.auxiliary_aos < 1024 &&
         work.orbital_max_l <= 2 && work.auxiliary_max_l <= 4;
}

constexpr std::size_t kCompactRangeDfXcTile = 8192;

constexpr bool compact_range_df_xc_automatic(bool in_scope, bool both_owners_fitted,
                                             bool automatic_scf, bool automatic_force,
                                             int compute_major, int fp32_fp64_ratio) noexcept {
  return in_scope && both_owners_fitted && automatic_scf && automatic_force &&
         runtime::cuda_fp64_matrix_acceleration_supported(compute_major, fp32_fp64_ratio);
}

constexpr bool compact_range_df_xc_descended(bool eligible, std::size_t executed_tile) noexcept {
  return eligible && executed_tile < kCompactRangeDfXcTile;
}

constexpr bool compact_range_df_indexed_vxc(bool fitted_owner, std::size_t tile,
                                            bool batch_launcher) noexcept {
  return fitted_owner && tile == kCompactRangeDfXcTile && !batch_launcher;
}

// The resident AO allocation is already represented in live_after. Use the
// original quote too, so a concurrent release cannot increase the shared cap.
constexpr std::size_t compact_range_df_potential_budget(std::size_t provider_cap,
                                                        std::size_t live_before,
                                                        std::size_t resident_ao,
                                                        std::size_t live_after) noexcept {
  const auto remainder = live_before - std::min(live_before, resident_ao);
  return std::min({provider_cap, remainder, live_after});
}

}  // namespace generativeqc::dft
