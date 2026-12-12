#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_focal.hpp"
#include "posthf/smooth_dlpno_local_f12.hpp"
#include "posthf/smooth_dlpno_local_f12_uhf.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "posthf/smooth_dlpno_uhf.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {

/** Selectable local perturbative triples model for Smooth DLPNO focal-point recipes. */
enum class SmoothFocalTriplesModel {
  None = 0,
  /** Semicanonical local (T0). */
  LocalT0 = 1,
  /** Iterative local (T1) with full off-diagonal localized occupied Fock couplings. */
  LocalT1 = 2,
  /** Per-localized-orbital Kállay (T+) scaling built explicitly on top of the local (T0)
   * parent and matched local-MP2 / localized semicanonical diagonal-Fock MP2-F12 ratios (with
   * exact AOT cotangent chain-rule forces). The localized F12 per-orbital input F_i uses the
   * rotated occupied Fock diagonal, so it is a separate semicanonical approximation whose sum
   * generally differs from the separately evaluated canonical f12_correction_energy under
   * non-degenerate occupied mixing. */
  LocalT0Plus = 3,
  /** Per-localized-orbital Kállay (T+) scaling built explicitly on top of the local (T1)
   * parent and matched local-MP2 / localized semicanonical diagonal-Fock MP2-F12 ratios (with
   * exact AOT cotangent chain-rule forces). The localized F12 per-orbital input F_i uses the
   * rotated occupied Fock diagonal, so it is a separate semicanonical approximation whose sum
   * generally differs from the separately evaluated canonical f12_correction_energy under
   * non-degenerate occupied mixing. */
  LocalT1Plus = 4,
};

/** One basis-set slot (OBS + optional CABS + DF auxiliary + optional JK auxiliary) at cardinal n.
 */
struct SmoothDlpnoFocalSlot {
  core::System obs_system;
  std::optional<core::System> cabs_system;
  core::System df_aux_system;
  std::optional<core::System> df_jk_aux_system;
  /** Basis cardinal number (e.g. 2=DZ, 3=TZ, 4=QZ) used for CBS extrapolation weights. */
  int cardinal{3};
  /** Slater geminal exponent beta in bohr^-1 (used when enable_f12 && cabs_system present). */
  double slater_beta{1.0};
};

/** Unified public request for Smooth DLPNO-F12 / UHF / ECP multi-cardinal focal-point energy
 * and exact analytic Cartesian nuclear forces (-dE/dR). */
struct SmoothDlpnoFocalRequest {
  /** Primary (or lower-cardinal) basis slot for HF[+CABS] and local MP2[-F12]. */
  SmoothDlpnoFocalSlot primary_slot;
  /** Optional higher-cardinal basis slot for two-point CBS extrapolation of HF[+CABS]
   * and local MP2[-F12]. */
  std::optional<SmoothDlpnoFocalSlot> high_cardinal_slot;
  /** HF+CABS extrapolation law (default Exponential; InversePower with p=5 matches compiler CBS).
   */
  f12::F12HfExtrapolationLaw hf_cbs_law{f12::F12HfExtrapolationLaw::Exponential};
  /** Exponential CBS parameter alpha for HF[+CABS] extrapolation (default 1.63). */
  double hf_cbs_alpha{1.63};
  /** Inverse-power CBS exponent p for HF[+CABS] when `hf_cbs_law == InversePower` (default 5.0). */
  double hf_cbs_exponent{5.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding HF[+CABS] CBS law. */
  std::optional<std::array<double, 2>> hf_cbs_weights;
  /** Power-law CBS exponent p for MP2[-F12] correlation extrapolation (default 3.0). */
  double corr_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding MP2[-F12] CBS law. */
  std::optional<std::array<double, 2>> corr_cbs_weights;

  /** Optional dedicated slot for local CC increment (and same-slot triples when `triples_slot` is
   * unset). */
  std::optional<SmoothDlpnoFocalSlot> ccsd_slot;
  /** Optional higher-cardinal CC slot for two-point CBS extrapolation of local CC increment. */
  std::optional<SmoothDlpnoFocalSlot> high_ccsd_slot;
  /** Enable F12 on CC slot(s) independently of primary_slot CABS (#3621 §3a). */
  bool ccsd_enable_f12{true};
  /** Power-law CBS exponent p for two-point ΔCC extrapolation (default 3.0). */
  double ccsd_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding ΔCC CBS law. */
  std::optional<std::array<double, 2>> ccsd_cbs_weights;

  /** Optional independent basis slot for local perturbative triples (#3621 §3a). */
  std::optional<SmoothDlpnoFocalSlot> triples_slot;
  /** Optional independent higher-cardinal basis slot for two-point CBS extrapolation of triples. */
  std::optional<SmoothDlpnoFocalSlot> high_triples_slot;
  /** Enable F12 on independent triples_slot / high_triples_slot (default false). */
  bool triples_enable_f12{false};
  /** Power-law CBS exponent p for two-point triples extrapolation (default 3.0). */
  double triples_cbs_exponent{3.0};
  /** Optional explicit `[w_low, w_high]` linear weights overriding triples CBS law. */
  std::optional<std::array<double, 2>> triples_cbs_weights;

  /** Enable matched CABS singles + F12/3C(FIX) geminal correction when cabs_system is supplied
   * on the primary/high_cardinal slots. */
  bool enable_f12{true};
  /** Route closed-shell RHF F12 slots through the native Pair-Local MP2-F12/3C(FIX) + Local
   * CCSD-F12b solver (`compute_smooth_pair_local_f12_cpu`) instead of the hybrid molecular-F12 +
   * conventional local-CC recipe (#3605 §6.6-§6.7). Supports distinct `df_jk_aux_system` and
   * returns exact matched `E_local_CCSD-F12b(B_CC) - E_matched_local_MP2-F12(B_CC)`. */
  bool use_pair_local_f12{false};
  /** Enable smooth basis-invariant pair-local CABS+ projector (when `use_pair_local_f12`). */
  bool enable_local_cabs{false};
  double cabs_lo{1.0e-4};
  double cabs_hi{1.0e-2};
  /** Evaluate closed-shell RHF ΔCV as a matched two-sided local CV minus local valence difference
   * in the same CV basis, determinant, and local fitting model (#3605 §6.7). */
  bool use_local_delta_cv{false};
  /** Include local CCSD increment (set false for standalone local MP2[-F12] focal recipes). */
  bool include_ccsd{true};
  /** Local perturbative triples / (T+) model. */
  SmoothFocalTriplesModel triples_model{SmoothFocalTriplesModel::None};
  /** When true alongside a `(T+)` triples model, use conventional local CCSD amplitudes scaled by
   * matched same-slot MP2-F12 ratios (`F12EffectiveTriplesModel::TPlusConventionalAmplitudes`)
   * rather than F12b-coupled amplitudes (`TPlusF12CoupledAmplitudes`) (#3621 §3a). */
  bool tplus_conventional_amplitudes{false};
  /** Optional unified frozen-core shell policy (#3621 §3a, aligned with #3602). */
  std::optional<f12::F12FrozenCorePolicy> frozen_core_policy;
  /** Select frozen occupied orbitals by Löwdin `(Z, ecp_core, l)` shell character when
   * `frozen_core_policy` is set. */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) across the frozen-core boundary. */
  double frozen_core_min_shell_gap_eh{f12::kDefaultFrozenCoreMinShellGapEh};

  /** Closed-shell Smooth DLPNO spatial + PNO + triples options (used when closed-shell &
   * !force_uhf). */
  SmoothLocalTriplesOptions rhf_options{};
  /** Open-shell Smooth DLPNO UHF options (used when multiplicity > 1 or force_uhf == true). */
  SmoothUhfDlpnoOptions uhf_options{};
  /** Force open-shell UHF route even for multiplicity == 1. */
  bool force_uhf{false};

  /** Optional additive core-valence correction slot (ΔCV). */
  std::optional<f12::F12AdditiveSlot> delta_cv_slot;
  /** Optional additive scalar-relativistic X2C-1e/DLU correction slot (ΔSR, closed-shell). */
  std::optional<f12::F12AdditiveSlot> delta_sr_slot;

  /** Compute exact analytic Cartesian nuclear forces (-dE/dR, Eh/bohr). */
  bool compute_forces{false};
  /** Best-effort cross-basis SCF initial guess: project the converged closed-shell primary
   * occupied subspace onto higher-cardinal, CCSD, ΔCV, and ΔSR slots when no explicit seed targets
   * that slot. If projection fails the slot starts cold, and if the projected guess fails at
   * runtime the driver retries cold; convergence to the primary electronic root is not certified.
   */
  bool cross_basis_warm_start{true};
  /** Shared F12 metric and CABS+ thresholds. */
  double metric_relative_threshold{1.0e-10};
  double cabs_eigenvalue_threshold{1.0e-8};
  /** Optional host/device memory budgets in bytes (0 = unbounded). */
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-component energy, weight, basis/method/backend metadata, and analytic force record emitted
 * by the focal driver. */
struct SmoothDlpnoFocalComponent {
  std::string name;
  double weight{1.0};
  double energy{0.0};
  std::vector<double> forces;
  int cardinal{0};
  std::size_t n_obs_ao{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::string method_identity;
  std::string backend_name{"cpu"};
  f12::F12ExecutionBackends execution_backends{};
  double wall_sec{0.0};
  double posthf_sec{0.0};
};

/** Solver and selector provenance recorded with every focal evaluation. */
struct SmoothDlpnoFocalProvenance {
  bool is_open_shell_uhf{false};
  bool f12_active{false};
  /** Explicitly true when F12 is active alongside conventional local CCSD increments
   * (hybrid recipe: molecular DF-MP2-F12/3C(FIX) + conventional local CCSD increment). */
  bool is_hybrid_f12_conventional_cc{false};
  /** Explicitly true when F12 slots ran through the native pair-local MP2-F12/3C(FIX) & local
   * CCSD-F12b solver (#3605 §6.6-§6.7). Mutually exclusive with `is_hybrid_f12_conventional_cc`. */
  bool is_pair_local_f12{false};
  /** True when ΔCV used the matched two-sided local CV/valence difference (#3605 §6.7). */
  bool used_local_delta_cv{false};
  /** Machine-readable identity of the active F12 / correlation recipe. */
  std::string f12_method_identity;
  /** Machine-readable identity of the active low-order MP2 / MP2-F12 virtual model (#3621 §3a). */
  std::string low_order_model_identity;
  bool pao_domain_active{false};
  bool mp2_pno_active{false};
  bool cc_pno_active{false};
  double mean_pao_rank{0.0};
  double mean_mp2_pno_rank{0.0};
  double mean_pno_rank{0.0};
  double mean_local_fit_rank{0.0};
  double mean_local_cabs_rank{0.0};
  /** Per-slot solver identities and execution backends recorded in evaluation order. */
  std::vector<std::string> slot_solver_identities;
  std::vector<std::string> slot_backends;
  bool cbs_hf_mp2_active{false};
  bool cbs_ccsd_active{false};
  bool cbs_triples_active{false};
  bool has_ecp{false};
  std::size_t n_frozen_core{0};
  std::vector<std::size_t> cabs_ranks;
  double same_root_max_hf_diff{0.0};
  double same_root_max_subspace_error{0.0};
  SmoothFocalTriplesModel triples_model{SmoothFocalTriplesModel::None};
  SmoothTriplesModel triples_parent_model{SmoothTriplesModel::None};
  f12::F12EffectiveTriplesModel effective_triples_model{f12::F12EffectiveTriplesModel::None};
  std::string tplus_decomposition_slot;
  double tplus_decomposition_weight{0.0};
  std::vector<double> tplus_mp2_occ;
  std::vector<double> tplus_f12_occ;
  std::vector<double> tplus_triples_occ;
  double tplus_scale_factor{1.0};
  double tplus_high_scale_factor{1.0};
  std::vector<double> tplus_orbital_scales;
  std::vector<double> tplus_high_orbital_scales;
  /** Spin-resolved beta-channel (T+) provenance for open-shell UHF (#3621 §2c). */
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_beta;
  std::vector<double> tplus_orbital_scales_beta;
  std::vector<double> tplus_high_orbital_scales_beta;
  double tplus_cotangent_mp2{0.0};
  double tplus_cotangent_f12{0.0};
  double tplus_cotangent_triples{0.0};
  std::size_t contraction_work{0};
  /** Post-HF correlation contraction work across all evaluated pair-local slots (#3621 §4). */
  std::size_t correlation_work{0};
  /** Aggregated per-stage wall-time breakdown across all evaluated pair-local slots (#3621 §4). */
  SmoothPairLocalF12TimingBreakdown timing{};
  /** Aggregated CUDA execution telemetry across instrumented Smooth DLPNO focal stages (pair-local
   *  F12/CC/Λ, local ΔCV, and sparse CC/Λ/triples; #3621 §5). Uninstrumented canonical additive
   *  stages (`delta_cv`, `delta_sr`) report their executed backend in
   *  `components[*].execution_backends`. */
  std::size_t cuda_forward_batches{0};
  std::size_t cuda_forward_kernels{0};
  std::size_t cuda_reverse_batches{0};
  std::size_t cuda_reverse_kernels{0};
  std::size_t cuda_h2d_bytes{0};
  std::size_t cuda_d2h_bytes{0};
  std::size_t cuda_sync_count{0};
  std::size_t cuda_peak_device_bytes{0};
};

/** Complete result of a unified Smooth DLPNO focal-point evaluation (energy-only or E+F). */
struct SmoothDlpnoFocalResult {
  double hf_cabs_energy{0.0};
  double local_mp2_f12_energy{0.0};
  double local_cc_increment_energy{0.0};
  double local_triples_energy{0.0};
  double delta_cv_energy{0.0};
  double delta_sr_energy{0.0};
  double total_energy{0.0};

  // Relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr, length 3*natoms when computed):
  std::vector<double> hf_cabs_forces;
  std::vector<double> local_mp2_f12_forces;
  std::vector<double> local_cc_increment_forces;
  std::vector<double> local_triples_forces;
  std::vector<double> delta_cv_forces;
  std::vector<double> delta_sr_forces;
  std::vector<double> total_forces;

  std::vector<SmoothDlpnoFocalComponent> components;
  SmoothDlpnoFocalProvenance provenance{};
  /** Primary-slot bare HF energy (without CABS singles), used for SCF stability and Gate C checks.
   */
  double primary_hf_energy{0.0};
  /** High-cardinal-slot bare HF energy (without CABS singles) when high_cardinal_slot ran. */
  std::optional<double> high_cardinal_hf_energy;
  /** Continuity state for every evaluated Smooth focal slot (primary, high_cardinal, ccsd,
   * high_ccsd), enabling same-root validation in Richardson FD drivers. */
  std::vector<f12::F12FocalSlotContinuityState> slot_continuity_states;
  /** Per-slot warm-start projection provenance, initial-guess status, and post-SCF spin-resolved
   * occupied subspace overlap records (#3621 §2c). */
  struct SlotWarmStartProvenance {
    std::string slot_name;
    int cardinal{0};
    bool is_unrestricted{false};
    /** Initial-guess mode actually used: "caller_seed", "projected_warm_start", "cold_start",
     * or "cold_start_fallback". */
    std::string initial_guess_mode{"cold_start"};
    bool warm_started{false};
    double projection_min_singular_value_alpha{0.0};
    double projection_min_singular_value_beta{0.0};
    /** Post-SCF occupied subspace overlap sigma_min(C_primary^T S_cross C_slot) per spin channel
     * (1.0 on primary slot; measured against primary slot on every upper/secondary slot). */
    double post_scf_occupied_overlap_alpha{0.0};
    double post_scf_occupied_overlap_beta{0.0};
    std::string fallback_reason;
  };
  std::vector<SlotWarmStartProvenance> slot_warm_start_records;
  std::vector<f12::F12FocalSlotStabilityRecord> slot_stability_reports;
  /** Primary-slot UHF spin/orbital diagnostics (#3621 §2c). */
  double primary_homo_energy{0.0};
  double primary_lumo_energy{0.0};
  double primary_homo_alpha{0.0};
  double primary_homo_beta{0.0};
  bool primary_has_spin_resolved_homo{false};
  double primary_s_squared{0.0};
  double primary_spin_contamination{0.0};
};

/** Execute the unified public Smooth DLPNO focal-point route (energy + optional analytic forces).
 */
[[nodiscard]] SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cpu(
    const SmoothDlpnoFocalRequest& request);

/** Matching strict energy-only public Smooth DLPNO focal-point endpoint (identical energies and
 * provenance, forces omitted). Used for independent energy-only finite-difference qualification. */
[[nodiscard]] SmoothDlpnoFocalResult execute_smooth_dlpno_focal_energy_cpu(
    const SmoothDlpnoFocalRequest& request);

#if GENERATIVEQC_HAS_CUDA
/** Execute the unified public Smooth DLPNO focal-point route on a CUDA device (#3621 §5),
 * dispatching pair-local RHF slots, local/canonical ΔCV, ΔSR, hybrid F12, and focal combination
 * to CUDA while accurately recording per-stage and per-component executed backends. */
[[nodiscard]] SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cuda_device(
    const SmoothDlpnoFocalRequest& request, int device_id);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP
