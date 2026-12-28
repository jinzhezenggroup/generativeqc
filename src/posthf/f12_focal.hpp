#ifndef GENERATIVEQC_POSTHF_F12_FOCAL_HPP
#define GENERATIVEQC_POSTHF_F12_FOCAL_HPP

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {

/** One basis-set slot (OBS + CABS + DF auxiliary, optional separate JK auxiliary) at cardinal `n`.
 */
struct F12BasisSlot {
  core::System obs_system;
  core::System cabs_system;
  core::System df_aux_system;
  std::optional<core::System> df_jk_aux_system;
  /** Basis cardinal number (e.g. 2=DZ, 3=TZ, 4=QZ); used for CBS extrapolation weights. */
  int cardinal{3};
  /** Slater geminal exponent beta in bohr^-1 for this cardinal basis. */
  double slater_beta{1.0};
};

/** Optional additive correction slot (OBS + DF correlation auxiliary + optional separate JK
 * auxiliary) for ΔCV or ΔSR (#3205, #3588 2.1a). */
struct F12AdditiveSlot {
  core::System obs_system;
  core::System df_aux_system;
  F12CorrectionOptions options{};
  std::optional<core::System> df_jk_aux_system;
};

/** Extrapolation law for two-point HF+CABS CBS extrapolation (#3588 Part 3). */
enum class F12HfExtrapolationLaw {
  /** Exponential Karton-Martin / Peterson law `E(n) = E_CBS + A exp(-alpha * n)`. */
  Exponential = 0,
  /** Inverse power law `E(n) = E_CBS + A n^{-p}` (default p = 5.0; matches compiler CBS). */
  InversePower = 1,
};

/** Optional Smooth DLPNO provider settings for dispatching upstream `execute_f12_focal_cpu`
 * through the unified native `generativeqc::local_cc` Smooth DLPNO focal engine.
 * When `enabled == false` (default), canonical F12 focal execution is 100% unchanged. */
struct F12FocalSmoothDlpnoOptions {
  bool enabled{false};
  /** Run all-ones FullCanonical limit (disables PNO/spatial truncation for regression parity). */
  bool full_canonical{false};
  bool localize_occupied{true};
  std::size_t n_frozen_core{0};
  double pno_n_lo{1.0e-7};
  double pno_n_hi{3.33e-7};
  bool enable_mp2_pno{false};
  double mp2_n_lo{5.0e-9};
  double mp2_n_hi{1.0e-8};
  bool enable_pao_domain{false};
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};
  bool enable_local_fitting{false};
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  double fit_gamma{1.0};
  bool enable_pair_screening{false};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};
  /** Use iterative local (T1) / (T1+) instead of semicanonical (T0) / (T0+). */
  bool use_local_t1{false};
  bool enable_tno_filter{false};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};
  bool enable_triple_screening{false};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};
  bool enable_triple_local_fitting{false};
  double triple_fit_lo{1.0e-4};
  double triple_fit_hi{1.0e-2};
  double triple_fit_gamma{1.0};
  /** Route closed-shell RHF F12 slots through native Pair-Local MP2-F12/3C(FIX) & Local
   * CCSD-F12b (`compute_smooth_pair_local_f12_cpu`) instead of the hybrid molecular-F12 +
   * conventional local-CC route (#3605 §6.6-§6.7). */
  bool use_pair_local_f12{false};
  bool enable_local_cabs{false};
  double cabs_lo{1.0e-4};
  double cabs_hi{1.0e-2};
  /** Use matched two-sided local ΔCV when delta_cv_slot is provided (#3605 §6.7). */
  bool use_local_delta_cv{false};
};

/** Reference geometry and independently recorded primary DF-UHF identity for a displacement. */
struct F12FocalUhfReference {
  std::vector<double> positions_bohr;
  double df_hf_energy{0.0};
  double homo_alpha{0.0};
  double homo_beta{0.0};
  double energy_tolerance{0.0};
  double minimum_occupied_overlap{0.99};
};

/** Componentwise F12 focal-point transaction request (#3206).
 *
 * Supports single-cardinal or two-point CBS extrapolation for HF+CABS
 * (`exp(-alpha * n)`, default alpha = 1.63) and MP2-F12 correlation (`n^{-p}`,
 * default p = 3.0), optional ΔCCSD-F12b + selectable triples (`None`, `(T)`,
 * `(T+)`, energy-only Köhn `(T)-F12`), and optional ΔCV and ΔSR corrections.
 * Linear focal combination of energies and analytic forces runs through the
 * build-time AOT `f12_focal_combine` kernel with identical weights.
 */
struct F12FocalRequest {
  /** Primary (or lower-cardinal) HF+CABS + MP2-F12 slot (required). */
  F12BasisSlot primary_slot;
  /** Optional higher-cardinal slot for two-point CBS extrapolation of HF+CABS and MP2-F12. */
  std::optional<F12BasisSlot> high_cardinal_slot;
  /** HF+CABS extrapolation law (default Exponential; InversePower with p=5 matches compiler CBS).
   */
  F12HfExtrapolationLaw hf_cbs_law{F12HfExtrapolationLaw::Exponential};
  /** Exponential CBS parameter alpha for HF+CABS extrapolation (default 1.63). */
  double hf_cbs_alpha{1.63};
  /** Inverse-power CBS exponent p for HF+CABS when `hf_cbs_law == InversePower` (default 5.0). */
  double hf_cbs_exponent{5.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding HF+CABS extrapolation law. */
  std::optional<std::array<double, 2>> hf_cbs_weights;
  /** Power-law CBS exponent p for MP2-F12 correlation extrapolation (default 3.0). */
  double corr_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding MP2-F12 extrapolation law. */
  std::optional<std::array<double, 2>> corr_cbs_weights;
  /** Optional slot for high-level ΔCCSD-F12b = E(CCSD-F12b) - E(MP2-F12) (+ same-slot triples
   * when `triples_slot` is unset, #3201/#3202/#3588). */
  std::optional<F12BasisSlot> ccsd_slot;
  /** Optional higher-cardinal CC slot for two-point CBS extrapolation of ΔCCSD-F12b (supported
   * in both canonical F12 focal and Smooth DLPNO modes, #3588 2.1a). */
  std::optional<F12BasisSlot> high_ccsd_slot;
  bool ccsd_enable_f12{true};
  /** Power-law CBS exponent p for two-point ΔCCSD-F12b extrapolation (default 3.0). */
  double ccsd_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights for two-point ΔCCSD-F12b extrapolation. */
  std::optional<std::array<double, 2>> ccsd_cbs_weights;
  /** Optional independent lower/single basis slot for perturbative triples (e.g. ordinary (T)
   * on `aug-cc-pVDZ` decoupled from F12-dressed `ccsd_slot`, #3588 2.1a). When unset, triples
   * are evaluated on `ccsd_slot` (and `high_ccsd_slot` if set). */
  std::optional<F12BasisSlot> triples_slot;
  /** Optional independent upper basis slot for two-point CBS extrapolation of triples (#3588). */
  std::optional<F12BasisSlot> high_triples_slot;
  /** Whether independent `triples_slot`/`high_triples_slot` enable F12 dressing (default false
   * so independent triples evaluate ordinary CCSD(T) on ordinary bases, #3588 2.1a). */
  bool triples_enable_f12{false};
  /** Power-law CBS exponent p for two-point triples extrapolation (default 3.0). */
  double triples_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights for two-point triples extrapolation. */
  std::optional<std::array<double, 2>> triples_cbs_weights;
  F12TriplesModel triples_model{F12TriplesModel::None};
  /** Optional Smooth DLPNO provider configuration (default disabled => canonical F12 focal). */
  F12FocalSmoothDlpnoOptions smooth_dlpno{};
  /** Optional additive core-valence DF-MP2 correction slot (#3205). */
  std::optional<F12AdditiveSlot> delta_cv_slot;
  /** Optional additive scalar-relativistic (X2C/DLU) DF-MP2 correction slot (#3205). */
  std::optional<F12AdditiveSlot> delta_sr_slot;
  /** Request analytic Cartesian nuclear forces alongside energies. */
  bool compute_forces{false};
  /** When `compute_forces` is true, compute individual per-component forces in `result.components`.
   * Set to false when only `result.total_forces` is needed so each slot executes a single fused
   * RI-cotangent pullback instead of 3-5 separate CPHF + nuclear derivative pullbacks.
   * Contract: when `compute_component_forces == false`, every `result.components[k].forces` is
   * returned empty (`size() == 0`) and only `result.total_forces` is populated. */
  bool compute_component_forces{true};
  /** Force open-shell UHF across all slots (auto-enabled when primary multiplicity != 1). */
  bool unrestricted{false};
  /** Optional reference to follow in the canonical UHF energy-only transaction. */
  std::optional<F12FocalUhfReference> uhf_reference;
  /** Number of frozen-core spatial orbitals propagated to valence MP2-F12, CC, and triples slots
   * (0 = all-active; must match `delta_cv_slot.options.n_frozen_valence` when ΔCV is enabled,
   * #3588). Overridden when `frozen_core_policy` is set. When `smooth_dlpno.enabled` is true,
   * setting both `n_frozen_core` and `smooth_dlpno.n_frozen_core` to distinct nonzero values
   * throws `std::invalid_argument`; otherwise the nonzero value is propagated to the Smooth DLPNO
   * slots and ΔCV check. */
  std::size_t n_frozen_core{0};
  /** Optional unified frozen-core shell policy threaded into MP2-F12, CC, triples, ΔCV, and ΔSR
   * (#3588 2.2a). */
  std::optional<F12FrozenCorePolicy> frozen_core_policy;
  /** Select frozen occupied orbitals by Löwdin `(Z, ecp_core, l)` shell character when
   * `frozen_core_policy` is set (#3588 2.2a). */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) across the frozen-core boundary (0.0 disables, default
   * 0.05 Eh, #3588 2.2a). */
  double frozen_core_min_shell_gap_eh{kDefaultFrozenCoreMinShellGapEh};
  /** Optional opt-in D1 multireference quarantine cutoff (e.g. 0.14; default unset so high-D1
   * open-shell systems like CN emit a Gate D warning without being quarantined, #3588 2.2b). */
  std::optional<double> d1_quarantine_threshold;
  /** Shared numerical/linalg options. */
  double metric_relative_threshold{1.0e-10};
  double cabs_eigenvalue_threshold{1.0e-8};
  /** Project the converged primary-slot occupied subspace onto higher-cardinal, CCSD,
   * ΔCV, and ΔSR slots to lock all slots onto the same electronic root (#3528). */
  bool cross_basis_warm_start{true};
  /** Enforce internal RHF->RHF stability verification and downhill restarts (#3528). */
  bool enforce_internal_stability{true};
  /** Optional read-only RHF->UHF external stability diagnostic on the primary slot (#3528). */
  bool check_external_stability{false};
  scf::UhfStabilityOptions stability_options{};
  /** Optional caller memory budgets in bytes (0 = auto-size to available RAM/VRAM, #3602 §5). */
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-component record emitted by a focal-point transaction (#3206, #3588). */
struct F12FocalComponentRecord {
  std::string name;
  double weight{1.0};
  double energy{0.0};
  std::vector<double> forces;
  /** Basis identity, effective method, and per-stage executed backend telemetry for this component
   * (#3588 2.1b/2.3, #3621 §3a). */
  int cardinal{0};
  std::size_t n_obs_ao{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  /** Executed method identity for this component (populated on both canonical and Smooth routes;
   * empty only when unavailable). */
  std::string method_identity;
  F12ExecutionBackends execution_backends{};
  double wall_sec{0.0};
  double posthf_sec{0.0};
};

/** Per-slot occupied MO and CABS rank record for same-root displacement validation (#3206). */
struct F12FocalSlotContinuityState {
  std::string slot_name;
  std::size_t n_occ{0};
  std::size_t n_occ_beta{0};
  std::size_t n_cabs{0};
  std::size_t n_obs_ao{0};
  std::vector<double> mo_coefficients_obs;
  std::vector<double> mo_coefficients_obs_beta;
};

/** Effective frozen-core selection method recorded per executed focal slot (#3602 §6). */
enum class F12FrozenCoreSelectionMethod {
  NumericCount = 0,
  EnergyOrderedPolicy = 1,
  ShellCharacterPolicy = 2,
  ExplicitIndices = 3,
};

/** Per-slot projection overlap, orbital-stability, split HF, and frozen-core record (#3588, #3602).
 *
 * `projection_min_singular_value` and `projection_min_singular_value_beta` are strictly gated by
 * `warm_started`: non-warm-started slots record `0.0` rather than a default `1.0`.
 */
struct F12FocalSlotStabilityRecord {
  std::string slot_name;
  int cardinal{0};
  bool is_unrestricted{false};
  bool warm_started{false};
  double projection_min_singular_value{0.0};
  double projection_min_singular_value_beta{0.0};
  bool stability_checked{false};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  /** Split DF-HF and HF+CABS energies recorded per slot (#3602 §6). */
  bool has_df_hf_energy{false};
  double df_hf_energy{0.0};
  bool has_hf_cabs_energy{false};
  double hf_cabs_energy{0.0};
  /** Per-slot resolved frozen core indices, effective selection method, and boundary gap (#3602).
   */
  F12FrozenCoreSelectionMethod frozen_selection_method{F12FrozenCoreSelectionMethod::NumericCount};
  std::vector<std::size_t> frozen_occupied_indices;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
};

/** Zero-iteration reference and correlated diagnostics aggregated by the focal driver (#3528). */
struct F12FocalDiagnostics {
  double homo_energy{0.0};
  double lumo_energy{0.0};
  /** Spin-resolved HOMO energies for UHF (`has_spin_resolved_homo == true`, #3602 §6). */
  double homo_alpha{0.0};
  double homo_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::optional<double> t1_diagnostic;
  std::optional<double> d1_diagnostic;
  std::optional<double> max_abs_t1;
  std::optional<double> max_abs_t2;
  std::size_t primary_stability_restarts{0};
  std::optional<scf::UhfStabilityResult> primary_internal_stability;
  std::optional<scf::UhfStabilityResult> primary_external_stability;
  /** Independent projection-overlap and stability records for every evaluated slot (#3588). */
  std::vector<F12FocalSlotStabilityRecord> slot_stability_reports;
};

/** Input metrics for size-intensive zero-reference focal sanity gates A/B/C/D (#3528). */
struct F12FocalSanityGateInput {
  std::size_t n_valence_electrons{0};
  int charge{0};
  std::optional<double> hf_d;
  std::optional<double> hf_t;
  std::optional<double> hf_q;
  std::optional<double> hf_cabs_d;
  std::optional<double> hf_cabs_t;
  std::optional<double> hf_cabs_q;
  std::optional<double> mp2_f12_d;
  std::optional<double> mp2_f12_t;
  std::optional<double> mp2_f12_q;
  std::optional<double> cc_inc_d;
  std::optional<double> cc_inc_t;
  std::optional<double> ord_t_d;
  std::optional<double> ord_t_t;
  std::optional<double> hf_ord_d;
  std::optional<double> hf_ord_t;
  std::optional<double> homo_energy;
  std::optional<double> s_squared;
  std::optional<double> spin_contamination;
  std::optional<double> t1_diagnostic;
  std::optional<double> d1_diagnostic;
  std::optional<double> max_abs_t1;
  std::optional<double> max_abs_t2;
  std::optional<bool> external_stable;
  /** Full tri-state external stability status (CertifiedStable, Unstable,
   * InconclusiveSubspaceLimit) so Inconclusive is never silently collapsed to stable (#3621 §3a).
   */
  std::optional<scf::OrbitalStabilityStatus> external_stability_status;
  /** True for open-shell UHF transactions where RHF->UHF external stability is not applicable. */
  bool is_unrestricted{false};
  std::optional<double> external_lowest_eigenvalue;
  /** Optional opt-in D1 quarantine cutoff (default unset, #3588 2.2b). */
  std::optional<double> d1_quarantine_threshold;
};

/** Execution status of one individual sanity-gate check (#3588 2.2b). */
struct F12FocalSanityCheckStatus {
  std::string check_name;
  bool executed{false};
  bool passed{true};
  std::string missing_inputs;
  std::string detail;
};

/** Structured size-intensive zero-reference sanity gate report (Gates A/B/C/D, #3528). */
struct F12FocalSanityGateReport {
  bool passed{true};
  bool quarantined{false};
  bool hf_unbound_anion{false};
  std::size_t n_valence_electrons{0};
  std::vector<std::string> quarantine_reasons;
  std::vector<std::string> warnings;
  std::vector<std::string> gate_a_hard_flags;
  std::vector<std::string> gate_a_warnings;
  std::vector<std::string> gate_b_hard_flags;
  std::vector<std::string> gate_b_warnings;
  std::vector<std::string> gate_c_hard_flags;
  std::vector<std::string> gate_c_warnings;
  std::vector<std::string> gate_d_hard_flags;
  std::vector<std::string> gate_d_warnings;
  /** Per-check executed/skipped ledger with explicit missing input names (#3588 2.2b). */
  std::vector<F12FocalSanityCheckStatus> check_statuses;
};

/** Result of cross-basis occupied-subspace density projection (#3528). */
struct CrossBasisProjectionResult {
  /** Target AO spin-orbital density `D = C_occ C_occ^T` `[n_dst_ao, n_dst_ao]` (trace(D S)=n_occ).
   */
  std::vector<double> density;
  /** Target orthonormal occupied MO coefficients `[n_dst_ao, n_occ]`. */
  std::vector<double> mo_occ_dst;
  double min_singular_value{0.0};
  double projection_residual{0.0};
};

/** Reference SCF identity and occupied overlap with the converged displaced primary root. */
struct F12FocalUhfReferenceResult {
  double df_hf_energy{0.0};
  double homo_alpha{0.0};
  double homo_beta{0.0};
  double s_squared{0.0};
  double occupied_overlap_alpha{0.0};
  double occupied_overlap_beta{0.0};
};

/** Complete result of a native componentwise F12 focal-point transaction (#3206, #3530). */
struct F12FocalResult {
  double total_energy{0.0};
  std::vector<double> total_forces;
  double hf_cabs_energy{0.0};
  double mp2_f12_corr_energy{0.0};
  double delta_ccsd_f12b_energy{0.0};
  double triples_energy{0.0};
  double delta_cv_energy{0.0};
  double delta_sr_energy{0.0};
  bool is_unrestricted{false};
  std::optional<F12FocalUhfReferenceResult> uhf_reference;
  /** True when executed through the Smooth DLPNO focal provider (`request.smooth_dlpno.enabled`).
   */
  bool used_smooth_dlpno{false};
  /** Explicit provenance flag when Smooth DLPNO uses molecular F12 + conventional local CC. */
  bool is_hybrid_f12_conventional_cc{false};
  /** Explicit provenance flag when Smooth DLPNO uses native pair-local MP2-F12 & CCSD-F12b. */
  bool is_pair_local_f12{false};
  /** True when Smooth DLPNO ΔCV used the matched two-sided local CV/valence difference. */
  bool used_local_delta_cv{false};
  /** Machine-readable identity of the Smooth DLPNO F12/CC method executed. */
  std::string smooth_f12_method_identity;
  /** Machine-readable identity of the active low-order MP2 / MP2-F12 virtual model (#3621 §3a). */
  std::string smooth_low_order_model_identity;
  bool smooth_pao_domain_active{false};
  bool smooth_mp2_pno_active{false};
  bool smooth_cc_pno_active{false};
  double smooth_mean_pao_rank{0.0};
  double smooth_mean_mp2_pno_rank{0.0};
  double smooth_mean_pno_rank{0.0};
  double smooth_mean_local_fit_rank{0.0};
  double smooth_mean_local_cabs_rank{0.0};
  /** Aggregated Smooth pair-local stage timings (seconds, #3621 §4). */
  double smooth_df_rhf_session_sec{0.0};
  double smooth_cabs_singles_sec{0.0};
  double smooth_domain_and_fit_sec{0.0};
  double smooth_mp2_f12_sec{0.0};
  double smooth_ccsd_f12_sec{0.0};
  double smooth_triples_sec{0.0};
  double smooth_reverse_mp2_f12_sec{0.0};
  double smooth_reverse_ccsd_lambda_sec{0.0};
  double smooth_reverse_cphf_sec{0.0};
  std::size_t smooth_correlation_work{0};
  /** Aggregated CUDA execution telemetry across instrumented Smooth DLPNO focal stages (pair-local
   *  F12/CC/Λ, local ΔCV, and sparse CC/Λ/triples; #3621 §5). Uninstrumented canonical additive
   *  stages (`delta_cv`, `delta_sr`) report their executed backend in
   *  `components[*].execution_backends` and `execution_backends`. */
  std::size_t smooth_cuda_forward_batches{0};
  std::size_t smooth_cuda_forward_kernels{0};
  std::size_t smooth_cuda_reverse_batches{0};
  std::size_t smooth_cuda_reverse_kernels{0};
  std::size_t smooth_cuda_h2d_bytes{0};
  std::size_t smooth_cuda_d2h_bytes{0};
  std::size_t smooth_cuda_sync_count{0};
  std::size_t smooth_cuda_peak_device_bytes{0};
  std::vector<F12FocalComponentRecord> components;
  std::size_t contraction_work{0};
  /** Reference primary-slot state for same-root displacement validation (#3206). */
  std::size_t primary_n_occ{0};
  std::size_t primary_n_occ_beta{0};
  std::size_t primary_n_cabs{0};
  std::size_t primary_n_obs_ao{0};
  std::vector<double> primary_mo_coefficients_obs;
  std::vector<double> primary_mo_coefficients_obs_beta;
  /** Continuity state for every F12 slot contributing to this focal result (#3206). */
  std::vector<F12FocalSlotContinuityState> slot_continuity_states;
  /** Zero-iteration reference/CCSD diagnostics and size-intensive sanity gate report (#3528). */
  F12FocalDiagnostics diagnostics;
  F12FocalSanityGateReport sanity_report;
  /** Aggregated per-stage executed backends across all evaluated focal components (#3588 2.3). */
  F12ExecutionBackends execution_backends{};
  /** Effective executed triples model, Köhn truncation descriptor, and ordered (T+) vectors
   * (#3602 §2/§3a/§6). */
  F12EffectiveTriplesModel effective_triples_model{F12EffectiveTriplesModel::None};
  std::string kohn_tf12_truncation;
  /** Focal slot name and linear weight corresponding to the single-endpoint (T+) arrays below. */
  std::string tplus_decomposition_slot;
  double tplus_decomposition_weight{0.0};
  std::vector<double> tplus_mp2_occ_alpha;
  std::vector<double> tplus_f12_occ_alpha;
  std::vector<double> tplus_triples_occ_alpha;
  std::vector<double> tplus_scale_factors_alpha;
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_beta;
  std::vector<double> tplus_scale_factors_beta;
};

/** Same-root continuity diagnostic between reference and displaced geometries (#3206). */
struct SameRootDiagnostic {
  bool cabs_rank_matched{false};
  double min_occupied_singular_value{0.0};
  bool passed{false};
};

/** Result of energy-only 4-point Richardson FD forces with same-root verification (#3206). */
struct F12FocalRichardsonFdResult {
  double reference_energy{0.0};
  std::vector<double> forces;  // [3*natoms], non-requested coords left 0.0
  double min_observed_singular_value{1.0};
  std::size_t displacement_evaluations{0};
};

/** Project a converged occupied subspace onto a different AO basis at the same geometry (#3528).
 *
 * Computes the metric-projected occupied span `C_proj = S_dst^{-1} S_cross C_occ_src`,
 * Lowdin-orthonormalizes it in the `S_dst` metric (`G = C_proj^T S_dst C_proj`), and forms
 * the idempotent AO spin-orbital density `D_dst = C_occ_dst C_occ_dst^T` satisfying
 * `tr(D_dst S_dst) = n_occ` and `D_dst S_dst D_dst = D_dst`.
 */
[[nodiscard]] CrossBasisProjectionResult project_occupied_subspace_density_cpu(
    const core::System& obs_src, const std::vector<double>& c_mo_src, std::size_t n_occ,
    const core::System& obs_dst, const tensor::CpuLinalgPlan& plan = {});

/** Evaluate size-intensive zero-reference focal sanity gates A/B/C/D and soft anion check (#3528).
 */
[[nodiscard]] F12FocalSanityGateReport evaluate_f12_focal_sanity_gates(
    const F12FocalSanityGateInput& input);

/** Verify occupied-subspace SVD overlap and CABS rank continuity across a geometry step. */
[[nodiscard]] SameRootDiagnostic check_same_root_continuity_cpu(
    const core::System& obs_ref, const std::vector<double>& c_mo_ref, std::size_t n_occ,
    std::size_t n_cabs_ref, const core::System& obs_disp, const std::vector<double>& c_mo_disp,
    std::size_t n_cabs_disp, double min_sigma_threshold = 0.99, bool strict = true,
    const tensor::CpuLinalgPlan& plan = {});

/** Execute a native componentwise F12 focal-point transaction on CPU (#3206). */
[[nodiscard]] F12FocalResult execute_f12_focal_cpu(const F12FocalRequest& request);

#if GENERATIVEQC_HAS_CUDA
/** Execute a native componentwise F12 focal-point transaction on a CUDA device (#3588 2.3).
 *
 * Dispatches low-order MP2-F12 and additive ΔCV/ΔSR slots (both RHF and frozen-core UHF,
 * energy-only and analytic forces) to CUDA kernels and high-order CCSD-F12b/triples slots
 * to CPU while recording exact per-stage and per-component executed backends.
 */
[[nodiscard]] F12FocalResult execute_f12_focal_cuda_device(const F12FocalRequest& request,
                                                           int device_id);
#endif

/** Evaluate energy-only 4-point Richardson FD forces for any F12 focal request (including
 * DF-CCSD-F12b + (T+)/Köhn (T)-F12), enforcing same-root CABS-rank and occupied-SVD continuity
 * at every displaced geometry (#3206). */
[[nodiscard]] F12FocalRichardsonFdResult evaluate_focal_richardson_fd_forces_cpu(
    const F12FocalRequest& request, const std::vector<std::size_t>& coords,
    double step_bohr = 5.0e-4, double min_sigma_threshold = 0.99);

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_FOCAL_HPP
