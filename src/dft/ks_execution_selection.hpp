#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "generativeqc/generativeqc.h"
#include "scf/fock_build.hpp"

namespace generativeqc::dft {

/** Observations from an eager native CUDA KS solve and its stationary force.
 * Producers copy host selection facts. There are no device probes at readback.
 */
struct KsExecutionSelection {
  static constexpr auto unavailable = std::numeric_limits<std::uint64_t>::max();
  static constexpr std::size_t field_count = 25;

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
  // Closed-shell HOMO->LUMO stability probe of the accepted state (#3606):
  // rotated-density energy evaluations, downhill restarts started, and the
  // iterations/Fock builds of every discarded converged or restarted attempt.
  // Outcome: 0 not probed, 1 stable, 2 lower stable state after a downhill
  // restart, 3 probe unavailable for this owner (state published unchecked).
  std::uint64_t frontier_probe_energies{}, frontier_restarts{};
  std::uint64_t frontier_discarded_iterations{}, frontier_discarded_fock_builds{};
  std::uint64_t frontier_outcome{};

  constexpr void observe_fitted_storage(scf::FockOperator op, std::uint64_t storage,
                                        bool packed_by_policy) noexcept {
    if (op == scf::FockOperator::LongRange) {
      erf_storage = storage;
      erf_packed_by_policy = packed_by_policy;
    } else if (op == scf::FockOperator::FullRange) {
      full_range_storage = storage;
      full_range_packed_by_policy = packed_by_policy;
    }
  }

  /** Report actual submitted operators, not eligibility or a planned source. */
  constexpr void observe_erf(bool geometry_rys, bool gpu_replay) noexcept {
    ++exact_erf_actions;
    geometry_rys_actions += geometry_rys;
    gpu_replay_erf_actions += gpu_replay;
  }

  constexpr void observe_fused_range(generativeqc_status status,
                                     const scf::FockTermSpec& exchange) noexcept {
    if (status == GENERATIVEQC_STATUS_SUCCESS && exchange.present &&
        exchange.approximation == scf::FockApproximation::Exact &&
        exchange.op == scf::FockOperator::LongRange)
      observe_erf(false, false);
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
            compact_range_df_eligible,
            frontier_probe_energies,
            frontier_restarts,
            frontier_discarded_iterations,
            frontier_discarded_fock_builds,
            frontier_outcome};
  }
};

}  // namespace generativeqc::dft
