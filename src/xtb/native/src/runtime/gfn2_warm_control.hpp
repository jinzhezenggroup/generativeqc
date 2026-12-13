#ifndef GENERATIVEQC_XTB_RUNTIME_GFN2_WARM_CONTROL_HPP
#define GENERATIVEQC_XTB_RUNTIME_GFN2_WARM_CONTROL_HPP

#include <cstdint>
#include <vector>

namespace generativeqc::xtb::detail {

/*
 * Explicit per-system provenance distinguishing true warm SCC electronic-state
 * reuse (atomic/shell charges and dipole/quadrupole multipoles) from mere
 * workspace/runtime reuse.
 */
enum class Gfn2SccDisposition : std::uint32_t {
  kFreshRequested = 0u,
  kWarmStateReused = 1u,
  kWarmFallbackToFresh = 2u,
  kFreshNoPriorState = 3u,
  kFreshCleared = 4u,
  kFreshPriorSolveFailed = 5u,
  kFreshTopologyOrPolicyChanged = 6u,
  kFreshInvalidatedState = 7u,
};

/*
 * Optional per-system warm-start and item-isolation controls shared by the
 * native CPU and CUDA GFN2 execution caches. Empty masks use the batch-wide
 * descriptor defaults (all systems active, warm requested iff options use
 * GENERATIVEQC_XTB_SCC_START_WARM, warm checkpoint updates enabled).
 */
struct Gfn2BatchExecutionControl {
  // Optional length batch_size: 1 = run item, 0 = skip/isolate without mutating checkpoint.
  std::vector<std::uint8_t> active_mask;
  // Optional length batch_size: 1 = request warm SCC state reuse, 0 = force fresh SAD.
  std::vector<std::uint8_t> warm_start_mask;
  // Optional length batch_size: 1 = allow updating/invalidating checkpoint, 0 = freeze.
  std::vector<std::uint8_t> update_warm_mask;
  // Batch-wide default when update_warm_mask is empty.
  bool update_warm_checkpoints = true;
  // When true, a warm SCC attempt that fails with SCC_NOT_CONVERGED or
  // EIGENSOLVER_FAILED retries cleanly from fresh SAD before reporting failure.
  bool allow_warm_fallback = true;
};

/*
 * Per-system provenance returned after a native CPU or CUDA GFN2 execution.
 * workspace_reused tracks whether the retained topology/plan workspace survived
 * without rebuild; warm_scc_state_used tracks only genuine electronic multipole
 * warm-starting.
 */
struct Gfn2BatchExecutionTelemetry {
  std::vector<std::uint8_t> workspace_reused;
  std::vector<std::uint8_t> warm_scc_state_used;
  std::vector<std::uint8_t> warm_scc_fallback;
  std::vector<Gfn2SccDisposition> scc_disposition;
};

}  // namespace generativeqc::xtb::detail

#endif  // GENERATIVEQC_XTB_RUNTIME_GFN2_WARM_CONTROL_HPP
