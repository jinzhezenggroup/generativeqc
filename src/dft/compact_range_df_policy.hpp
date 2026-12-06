#pragma once

#include <cstddef>

namespace generativeqc::dft {

struct CompactRangeDfWorkload {
  bool singleton_restricted_cuda_fp64{};
  bool spherical_all_electron{};
  bool concurrent_exchange_owners{};
  bool nonlocal_correlation{};
  bool explicit_resource_contract{};
  std::size_t orbital_aos{}, auxiliary_aos{}, orbital_max_l{}, auxiliary_max_l{};
};

// Shared qualification for automatic policies on the two radial KS owners.
constexpr bool compact_range_df(CompactRangeDfWorkload work) noexcept {
  return work.singleton_restricted_cuda_fp64 && work.spherical_all_electron &&
         work.concurrent_exchange_owners && !work.nonlocal_correlation &&
         !work.explicit_resource_contract && work.orbital_aos >= 64 &&
         work.orbital_aos <= 124 && work.auxiliary_aos >= 376 && work.auxiliary_aos <= 761 &&
         work.auxiliary_aos < 1024 && work.orbital_max_l <= 2 && work.auxiliary_max_l <= 4;
}

constexpr std::size_t kCompactRangeDfXcTile = 8192;

constexpr bool compact_range_df_indexed_vxc(bool fitted_owner, std::size_t tile,
                                             bool batch_launcher) noexcept {
  return fitted_owner && tile == kCompactRangeDfXcTile && !batch_launcher;
}

}  // namespace generativeqc::dft
