#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_focal.hpp"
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
   * (`exp(-alpha * n)`) and local MP2[-F12] (`n^{-p}`). */
  std::optional<SmoothDlpnoFocalSlot> high_cardinal_slot;
  /** Exponential CBS parameter alpha for HF[+CABS] extrapolation (default 1.63). */
  double hf_cbs_alpha{1.63};
  /** Power-law CBS exponent p for correlation extrapolation (default 3.0). */
  double corr_cbs_exponent{3.0};

  /** Optional dedicated slot for local CC increment and local triples (defaults to primary_slot).
   */
  std::optional<SmoothDlpnoFocalSlot> ccsd_slot;
  /** Optional higher-cardinal CC slot for two-point CBS extrapolation of local CC + triples. */
  std::optional<SmoothDlpnoFocalSlot> high_ccsd_slot;

  /** Enable matched CABS singles + F12/3C(FIX) geminal correction when cabs_system is supplied. */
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
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-component energy, weight, and analytic force record emitted by the focal driver. */
struct SmoothDlpnoFocalComponent {
  std::string name;
  double weight{1.0};
  double energy{0.0};
  std::vector<double> forces;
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
  /** Per-slot solver identities and execution backends recorded in evaluation order. */
  std::vector<std::string> slot_solver_identities;
  std::vector<std::string> slot_backends;
  bool cbs_hf_mp2_active{false};
  bool cbs_ccsd_active{false};
  bool has_ecp{false};
  std::size_t n_frozen_core{0};
  std::vector<std::size_t> cabs_ranks;
  double same_root_max_hf_diff{0.0};
  double same_root_max_subspace_error{0.0};
  SmoothFocalTriplesModel triples_model{SmoothFocalTriplesModel::None};
  SmoothTriplesModel triples_parent_model{SmoothTriplesModel::None};
  double tplus_scale_factor{1.0};
  double tplus_high_scale_factor{1.0};
  std::vector<double> tplus_orbital_scales;
  std::vector<double> tplus_high_orbital_scales;
  double tplus_cotangent_mp2{0.0};
  double tplus_cotangent_f12{0.0};
  double tplus_cotangent_triples{0.0};
  std::size_t contraction_work{0};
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
};

/** Execute the unified public Smooth DLPNO focal-point route (energy + optional analytic forces).
 */
[[nodiscard]] SmoothDlpnoFocalResult execute_smooth_dlpno_focal_cpu(
    const SmoothDlpnoFocalRequest& request);

/** Matching strict energy-only public Smooth DLPNO focal-point endpoint (identical energies and
 * provenance, forces omitted). Used for independent energy-only finite-difference qualification. */
[[nodiscard]] SmoothDlpnoFocalResult execute_smooth_dlpno_focal_energy_cpu(
    const SmoothDlpnoFocalRequest& request);

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_FOCAL_HPP
