#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "dft/semilocal_family.hpp"
#include "scf/cuda/rhf_policy.hpp"

namespace generativeqc::dft {

/** The independently qualified domain for the orthonormal Pulay metric. */
struct CudaKsDiisMetricDomain {
  unsigned spins{};
  std::uint32_t functional{};
  bool exact_primary{}, semilocal_only{}, strict_fp64{}, all_electron{};
};

/** Fit orbital rotations rather than the arbitrary scale of nonorthogonal AOs.
 * This changes proposals only: the physical AO residual, iteration budget and
 * unshifted canonical-density proof remain independent acceptance gates.
 * Admitted for strict-FP64 all-electron restricted KS (independent of
 * functional or DF/Direct route) and the qualified exact-primary semilocal UKS
 * domain. */
constexpr bool cuda_ks_orthogonal_diis_requested(const CudaKsDiisMetricDomain& domain) noexcept {
  if (!domain.strict_fp64 || !domain.all_electron) return false;
  if (domain.spins == 1) return true;
  return domain.spins == 2 && domain.functional == semilocal_family_code(SemilocalFamily::Pbe) &&
         domain.exact_primary && domain.semilocal_only;
}

/** Skip pushing the unrelaxed iteration-0 Fock matrix of a native cold initial
 * guess (Huckel or Hcore) into Pulay DIIS history, matching standard
 * diis_start_cycle = 1 practice. Warm, imported, and transported densities
 * retain iteration-0 DIIS entry immediately. */
constexpr bool cuda_ks_skip_cold_seed_diis(unsigned spins, bool native_cold_seed,
                                           bool warm_start) noexcept {
  return spins == 1 && native_cold_seed && !warm_start;
}

/** Large KS residuals amortize the pending-row launch and separately charged
 * physical-slot Gram cache. Small owners retain the serial schedule. The
 * resource query and constructor must use the same admission rule; the plan
 * then retains its reducer through warm replay and final closure.
 *
 * Explicit shared selectors keep their existing meaning, including the serial
 * rollback and alternative cooperative reducer. HF selection is unaffected. */
inline bool cuda_ks_incremental_diis_gram_requested(std::size_t aos, unsigned history) {
  if (history < 2) return false;
  if (std::getenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM"))
    return scf::cuda_execution::incremental_diis_gram_requested();
  // Compact and large KS residuals (>= 32 AOs, >= 1024 elements) benefit from
  // one-row staged ordered Gram accumulation instead of single-warp full-Gram
  // recomputation while preserving the exact scalar FP64 reduction order.
  if (aos < 32) return false;
  // An automatically admitted cache also makes the subordinate selector active.
  // Validate it during capacity queries, before any owner can be allocated.
  (void)scf::cuda_execution::ordered_incremental_diis_gram_requested();
  return true;
}

}  // namespace generativeqc::dft
