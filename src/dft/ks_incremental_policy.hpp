#pragma once

#include <cstddef>

namespace generativeqc::dft {

/** Bound guarded automatic cold Direct defaults separately from the
 * explicit incremental controller. The caller already owns default Standard
 * FP64 controls; no public resource ledger can borrow uncounted anchor space. */
struct KsIncrementalColdAutoDomain {
  bool requested{};
  std::size_t public_aos{};
  std::size_t atoms{};
  bool exact_fp64_direct_hybrid{};
  bool standard_default_grid{};
  bool through_d_shells{};
  bool all_electron{};
  bool no_resource_ledger{};
  bool exact_fp64_direct_coulomb{};
};

constexpr bool admit_ks_incremental_cold_auto(KsIncrementalColdAutoDomain domain) noexcept {
  const bool hybrid =
      domain.exact_fp64_direct_hybrid && domain.public_aos >= 64 && domain.atoms >= 2;
  // Pure Coulomb reuses the fixed-anchor controller and bounded proposal
  // mode. Its larger domain amortizes storage; small systems keep full builds.
  const bool coulomb =
      domain.exact_fp64_direct_coulomb && domain.public_aos >= 512 && domain.atoms >= 48;
  return domain.requested && (hybrid || coulomb) && domain.standard_default_grid &&
         domain.through_d_shells && domain.all_electron && domain.no_resource_ledger;
}

/** Optional anchor state may use at most a small share of the observed headroom
 * after the known ordinary allocations. Keep room for downstream solver/force
 * work and other CUDA owners. The observation is advisory, not a capacity lease. */
constexpr bool admit_ks_incremental_anchor(std::size_t ordinary_bytes,
                                           std::size_t incremental_bytes,
                                           std::size_t free_bytes) noexcept {
  return ordinary_bytes < incremental_bytes && ordinary_bytes < free_bytes &&
         incremental_bytes - ordinary_bytes <= (free_bytes - ordinary_bytes) / 16;
}

/** Select each solve from its prepared capability and seed provenance.
 * Retained same-geometry warm proof stays ordinary. Explicit opt-in preserves
 * its broader external-seed contract. */
constexpr bool ks_incremental_solve_active(bool prepared_active, bool automatic, bool ordinary_warm,
                                           bool supplied_density,
                                           bool admitted_owned_seed) noexcept {
  return prepared_active && !ordinary_warm &&
         (!automatic || !supplied_density || admitted_owned_seed);
}

/** Bound an incremental proposal epoch whose consumer requires a fresh physical
 * full-density closure. These are provisional SCF operators, not a certificate
 * of the accumulated screening error. The closing full-Fock energy pair and
 * canonical proof remain mandatory; callers without that ownership retain the
 * exact controller's ordinary screened cadence. Zero may not create an
 * unbounded screened proposal chain, even when periodic exact refresh is off.
 */
constexpr unsigned ks_incremental_proposal_interval(bool audited_proposals,
                                                    unsigned requested_interval,
                                                    unsigned ordinary_interval) noexcept {
  if (!audited_proposals) return ordinary_interval;
  constexpr unsigned maximum_proposals = 8;
  return requested_interval && requested_interval < maximum_proposals ? requested_interval
                                                                      : maximum_proposals;
}

/** A coarser cutoff accelerates only the first eight provisional delta actions
 * in a solve, across refresh epochs. Exhaustion restores the prepared cutoff;
 * neither warm/full builds nor unscreened requests may inherit this policy.
 * This is a proposal heuristic, not a bound on accumulated Fock error. Only
 * the independent full-density tail may certify the final state.
 */
constexpr double ks_incremental_proposal_screening(bool audited_delta, unsigned delta_builds,
                                                   double prepared_screening) noexcept {
  return audited_delta && delta_builds > 0 && delta_builds <= 8 && prepared_screening > 0.0 &&
                 prepared_screening < 1e-9
             ? 1e-9
             : prepared_screening;
}

}  // namespace generativeqc::dft
