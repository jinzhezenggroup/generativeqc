#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_ADAPTIVE_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_ADAPTIVE_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"

namespace generativeqc::local_cc {

/** Calibrated local-CC threshold ladder mapped onto the unified sparse DLPNO runtime (#184).
 *
 * Each step strictly tightens spatial PAO/fitting, occupied-pair, pair-energy, PNO, TNO, and
 * triple screening windows while preserving the caller's smooth/hard mode, triples model,
 * force request, CUDA flag, and memory budgets.
 */
enum class LocalCcThresholdProfile {
  Loose = 0,
  Normal = 1,
  Tight = 2,
  VeryTight = 3,
  Canonical = 4,
};

/** Dominant local-space approximation channel attributed by discarded-space diagnostics. */
enum class LocalCcErrorChannel {
  Converged = 0,
  PairScreening = 1,
  PaoDomain = 2,
  PnoTruncation = 3,
  TnoTriples = 4,
};

/** Stopping status of an adaptive local-CC refinement trajectory. */
enum class AdaptiveLocalCcStopReason {
  TargetMet = 0,
  CanonicalReached = 1,
  MaxStepsReached = 2,
  BudgetExhausted = 3,
};

/** Apply a calibrated threshold profile onto `options` without overwriting backend, triples model,
 *  force, or memory-budget controls. */
void apply_local_cc_profile(SparseDlpnoOptions& options, LocalCcThresholdProfile profile);

/** Return a canonical human-readable name for a profile or error channel. */
[[nodiscard]] const char* local_cc_profile_name(LocalCcThresholdProfile profile) noexcept;
[[nodiscard]] const char* local_cc_error_channel_name(LocalCcErrorChannel channel) noexcept;
[[nodiscard]] const char* adaptive_stop_reason_name(AdaptiveLocalCcStopReason reason) noexcept;

/** Per-pair discarded-space diagnostic record keeping pairwise cancellation and rank crossings
 *  explicitly visible (#184). */
struct PairDiscardedErrorRecord {
  std::size_t i{0};
  std::size_t j{0};
  bool is_weak_mp2_only{false};
  std::size_t d_pao{0};
  std::size_t r_pno{0};
  /** Sum of (1 - w_k) * n_k over the raw PNO spectrum (zero for negative numerical roundoff). */
  double discarded_pno_occupation_weight{0.0};
  double retained_pno_occupation_weight{0.0};
  double discarded_pno_occupation_fraction{0.0};
  /** Smallest relative gap between adjacent eigenvalues straddling the PNO window boundary. */
  double boundary_eigenvalue_gap{1.0};
  bool boundary_near_degenerate{false};
  /** Perturbative virtual-truncation delta E_MP2(PAO) - E_MP2(PNO) (Hartree). */
  double mp2_pno_energy_delta_eh{0.0};
  /** Full PAO-space LMP2 pair energy (Hartree); non-zero weak-pair screening proxy. */
  double mp2_pair_energy_pao_eh{0.0};
};

/** Estimator 1: Gauge-invariant discarded occupation / eigenvalue spectrum heuristic. */
struct DiscardedOccupationEstimate {
  double total_discarded_pno_weight{0.0};
  double total_retained_pno_weight{0.0};
  double discarded_pno_fraction{0.0};
  double max_pair_discarded_weight{0.0};
  double total_discarded_pao_weight{0.0};
  double total_discarded_tno_weight{0.0};
  std::size_t near_degenerate_boundary_pairs{0};
};

/** Estimator 2: Perturbative LMP2 virtual-truncation and weak-pair screening energy estimate.
 *
 * Explicitly reports both the signed sum and the pairwise absolute sum so cancellation across
 * pairs is never obscured by a small net scalar.
 */
struct PerturbativeDiscardedEstimate {
  double pno_mp2_delta_signed_eh{0.0};
  double pno_mp2_delta_abs_sum_eh{0.0};
  double max_pair_mp2_delta_eh{0.0};
  double weak_pair_mp2_energy_abs_sum_eh{0.0};
  double screened_pair_fraction{0.0};
  /** Ratio pairwise_abs_sum / max(|signed_sum|, 1e-15); values >> 1 indicate cancellation. */
  double cancellation_ratio{1.0};
};

/** Estimator 3: Enlarged-test-space coupled CC energy & force delta (comparing the current
 *  local space against a strictly tighter test space on the same DF-RHF Hamiltonian). */
struct EnlargedSpaceDeltaEstimate {
  bool evaluated{false};
  LocalCcThresholdProfile test_profile{LocalCcThresholdProfile::Tight};
  double delta_total_energy_eh{0.0};
  double abs_delta_total_energy_eh{0.0};
  double delta_mp2_energy_eh{0.0};
  double delta_ccsd_energy_eh{0.0};
  double delta_triples_energy_eh{0.0};
  bool forces_evaluated{false};
  double max_abs_force_delta_eh_per_bohr{0.0};
  double rms_force_delta_eh_per_bohr{0.0};
  /** Nonvariational coupled CC notice: enlarged-space delta is an empirical refinement signal,
   *  not a guaranteed rigorous upper bound on canonical error. */
  bool nonvariational_coupled_cc{true};
};

/** Unified three-estimator discarded-space error report for one sparse DLPNO evaluation. */
struct DiscardedSpaceErrorReport {
  LocalCcThresholdProfile profile{LocalCcThresholdProfile::Normal};
  DiscardedOccupationEstimate occupation{};
  PerturbativeDiscardedEstimate perturbative{};
  EnlargedSpaceDeltaEstimate enlarged_space{};
  LocalCcErrorChannel dominant_channel{LocalCcErrorChannel::Converged};
  /** Conservative combined scalar refinement proxy (Hartree): max of |enlarged-space delta|
   *  (when evaluated), |signed perturbative PNO-MP2 delta|, and 0.1 * pairwise abs PNO-MP2 sum
   *  to guard against accidental sign cancellation. */
  double composite_energy_error_proxy_eh{0.0};
  std::vector<PairDiscardedErrorRecord> pairs;
};

/** Compute Estimators 1 & 2 directly from a converged `SparseDlpnoResult` produced with
 *  `export_pair_diagnostics = true`, and optionally populate Estimator 3 from a strictly tighter
 *  test-space `SparseDlpnoResult` on the same molecular system. */
[[nodiscard]] DiscardedSpaceErrorReport estimate_discarded_space_error(
    const SparseDlpnoResult& current, LocalCcThresholdProfile current_profile,
    const SparseDlpnoResult* enlarged_test_result = nullptr,
    LocalCcThresholdProfile enlarged_profile = LocalCcThresholdProfile::Tight,
    double degeneracy_relative_tol = 1.0e-3);

/** Configuration for adaptive pair/domain budget refinement on top of `compute_sparse_dlpno_cpu`.
 */
struct AdaptiveLocalCcOptions {
  /** Base sparse DLPNO configuration (controls mode, triples, compute_forces, use_cuda, memory
   *  budgets, tolerances, and localization). Thresholds are initialized from `initial_profile`
   *  unless `start_from_base_thresholds == true`. */
  SparseDlpnoOptions base_options{};
  LocalCcThresholdProfile initial_profile{LocalCcThresholdProfile::Loose};
  /** If true, step 0 uses `base_options` thresholds directly before stepping along the ladder. */
  bool start_from_base_thresholds{false};
  /** Target total-energy accuracy proxy relative to the enlarged space (Hartree; must be > 0). */
  double target_energy_error_eh{1.0e-3};
  /** Optional force-aware refinement target (Eh/bohr; 0 disables force gating). Requires
   *  `base_options.compute_forces == true` when positive (#185 handoff). */
  double target_force_error_eh_per_bohr{0.0};
  /** Hard finite ceiling on refinement evaluations (including the initial evaluation). */
  std::size_t max_refinement_steps{5};
  /** Allow final fallback to `LocalCcThresholdProfile::Canonical` when tighter local profiles
   *  still exceed the target. */
  bool allow_canonical_fallback{true};
  /** Relative eigenvalue gap tolerance for boundary near-degeneracy flagging. */
  double degeneracy_relative_tol{1.0e-3};
};

/** Per-step accuracy, work, memory, and marginal-cost record along an adaptive trajectory. */
struct AdaptiveRefinementStep {
  std::size_t step_index{0};
  LocalCcThresholdProfile profile{LocalCcThresholdProfile::Loose};
  double total_energy_eh{0.0};
  double total_corr_energy_eh{0.0};
  DiscardedSpaceErrorReport error_report{};
  SparseDlpnoWorkStats work_stats{};
  double wall_seconds{0.0};
  double cumulative_wall_seconds{0.0};
  double marginal_wall_seconds{0.0};
  double energy_recovered_eh{0.0};
  double marginal_seconds_per_mha{0.0};
  bool target_satisfied{false};
};

/** Complete adaptive local-CC result: final converged `SparseDlpnoResult` plus full audit trace. */
struct AdaptiveLocalCcResult {
  SparseDlpnoResult final_result{};
  LocalCcThresholdProfile final_profile{LocalCcThresholdProfile::Normal};
  AdaptiveLocalCcStopReason stop_reason{AdaptiveLocalCcStopReason::TargetMet};
  bool target_met{false};
  double cumulative_wall_seconds{0.0};
  std::vector<AdaptiveRefinementStep> steps;
};

/** Run adaptive discarded-space error estimation and pair/domain budget refinement on top of the
 *  unified native sparse DLPNO engine (CPU or bucketed CUDA via `options.base_options.use_cuda`).
 *
 * Validates all targets, budgets, and force preconditions fail-closed before running electronic
 * structure work. Every intermediate evaluation is retained in `steps` for full auditability.
 */
[[nodiscard]] AdaptiveLocalCcResult compute_adaptive_sparse_dlpno(
    const core::System& obs_system, const core::System& df_aux_system,
    const AdaptiveLocalCcOptions& options = {});

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_ADAPTIVE_HPP
