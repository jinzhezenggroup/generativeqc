#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace generativeqc::dft {

/** Observations from an eager native CUDA KS solve and its stationary force.
 * Producers copy host selection facts. There are no device probes at readback.
 */
struct KsExecutionSelection {
  static constexpr auto unavailable = std::numeric_limits<std::uint64_t>::max();
  static constexpr std::size_t field_count = 20;

  std::uint64_t full_range_storage{unavailable}, erf_storage{unavailable};
  bool full_range_packed_by_policy{}, erf_packed_by_policy{}, df_erf_response_refused{};
  std::uint64_t exact_erf_actions{}, geometry_rys_actions{}, gpu_replay_erf_actions{};
  std::uint64_t erf_force_panel{unavailable};
  bool capacity_spectral_panel{};
  std::uint64_t scf_tile_points{}, force_tile_points{unavailable};
  bool compact_xc_eligible{}, compact_xc_force_matched{}, compact_xc_descended{};
  std::uint64_t xc_builds{}, indexed_xc_builds{}, occupied_xc_provisional_builds{};
  std::uint64_t warm_energy_rebase_builds{};
  bool compact_range_df_eligible{};

  /** Report actual submitted operators, not eligibility or a planned source. */
  constexpr void observe_erf(bool geometry_rys, bool gpu_replay) noexcept {
    ++exact_erf_actions;
    geometry_rys_actions += geometry_rys;
    gpu_replay_erf_actions += gpu_replay;
  }

  // Fixed ordering for the private *_get_ks_execution_selection_v1 copy-out.
  constexpr std::array<std::uint64_t, field_count> values() const noexcept {
    return {full_range_storage,
            erf_storage,
            full_range_packed_by_policy,
            erf_packed_by_policy,
            df_erf_response_refused,
            exact_erf_actions,
            geometry_rys_actions,
            gpu_replay_erf_actions,
            erf_force_panel,
            capacity_spectral_panel,
            scf_tile_points,
            force_tile_points,
            compact_xc_eligible,
            compact_xc_force_matched,
            compact_xc_descended,
            xc_builds,
            indexed_xc_builds,
            occupied_xc_provisional_builds,
            warm_energy_rebase_builds,
            compact_range_df_eligible};
  }
};

}  // namespace generativeqc::dft
