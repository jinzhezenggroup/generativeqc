#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {

/** Configuration for native closed-shell Pair-Local MP2-F12/3C(FIX) & Local CCSD-F12b
 * (#3605 §6.6-§6.7).
 *
 * Uses `f12::MolecularF12ForceSession` for the shared closed-shell DF-RHF reference (with
 * optional distinct JK auxiliary basis `df_jk_aux_system`), CABS+ orthogonalization, and all
 * four Slater geminal integral operators, while applying smooth C2 pair screening, embedded
 * pair-local correlation fitting `K_ij`, basis-invariant pair-local CABS+ projectors `M_cabs_ij`,
 * and smooth PNO virtual projectors `P_pno_ij` through compiler-generated TensorIR AOT kernels.
 *
 * Physical limits guaranteed by construction (energy and exact analytic force):
 * - All-one full support (`localize_occupied=false`, all domain/PNO layers disabled): recovers
 *   canonical `f12::compute_molecular_df_mp2_f12_cpu` and
 * `f12::compute_molecular_df_ccsd_f12b_cpu`.
 * - `enable_f12 = false`: CABS singles and F12 geminal corrections vanish identically, reducing
 *   to smooth local ordinary DF-MP2 / DF-CCSD.
 * - `include_ccsd = false`: `delta_local_ccsd_f12b_energy` and `delta_local_ccsd_f12b_forces`
 *   vanish identically while preserving the exact matched pair-local MP2-F12 energy and force.
 */
struct SmoothPairLocalF12Options {
  /** Optional separate JK-fitting auxiliary system for DF-RHF and extended DF Fock/exchange.
   * When null, `df_aux_system` serves both JK and correlation fitting. */
  const core::System* df_jk_aux_system{nullptr};
  /** Slater geminal exponent beta (bohr^-1). */
  double slater_beta{1.0};
  /** Relative spectral threshold for DF Coulomb metrics. */
  double metric_relative_threshold{1.0e-10};
  /** Eigenvalue cutoff for CABS+ orthogonalization. */
  double cabs_eigenvalue_threshold{1.0e-8};
  /** Number of lowest canonical occupied spatial orbitals frozen from correlation. */
  std::size_t n_frozen_core{0};
  /** Optional unified frozen-core shell policy (#3621 §3a, aligned with #3602). */
  std::optional<f12::F12FrozenCorePolicy> frozen_core_policy;
  /** Select frozen occupied orbitals by Löwdin `(Z, ecp_core, l)` shell character when
   * `frozen_core_policy` is set. */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) across the frozen-core boundary. */
  double frozen_core_min_shell_gap_eh{f12::kDefaultFrozenCoreMinShellGapEh};
  /** Enable CABS singles and F12/3C(FIX) + F12b geminal couplings. */
  bool enable_f12{true};
  /** Include F12b geminal terms inside the CCSD amplitude equations. Set false with
   * `enable_f12 = true` to evaluate `TPlusConventionalAmplitudes` (conventional CC amplitudes
   * scaled by matched same-slot MP2-F12 ratios) in a single session (#3621 §3a). */
  bool enable_f12_ccsd_coupling{true};
  /** Solve local CCSD-F12b and return exact matched `delta_local_ccsd_f12b`. */
  bool include_ccsd{true};
  /** Compute relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr). */
  bool compute_forces{false};
  /** Localize active occupied orbitals with Pipek-Mezey (exact CPL forces included). */
  bool localize_occupied{false};

  /** Smooth C2 pair screening weight `w_pair(i, j)` based on occupied Mulliken overlap. */
  bool enable_pair_screening{false};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};

  /** Smooth C2 PAO virtual domain projector `F_pao[ij] = U_v^T diag(w_pao[ij]) U_v` (#3621 §3a). */
  bool enable_pao_domain{false};
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};
  bool use_pao_spectral_quintic{false};
  double pao_spec_lo{0.05};
  double pao_spec_hi{0.25};

  /** Smooth embedded pair-local correlation fitting `K_ij = W_ij (W_ij J W_ij + gamma(I-W^2))^-1
   * W_ij`. */
  bool enable_local_fitting{false};
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  double fit_gamma{1.0};

  /** Smooth basis-invariant pair-local CABS+ projector `M_cabs_ij = sym(C_cabs^T W_ri S_ri
   * C_cabs)`. */
  bool enable_local_cabs{false};
  double cabs_lo{1.0e-4};
  double cabs_hi{1.0e-2};

  /** Independent smooth C2 quintic spectral MP2-PNO virtual projector (#3621 §3a). */
  bool enable_mp2_pno{false};
  double mp2_n_lo{5.0e-9};
  double mp2_n_hi{1.0e-8};

  /** Smooth C2 quintic spectral CC-PNO virtual projector `P_pno_ij = f(D_ij; pno_n_lo, pno_n_hi)`.
   */
  bool enable_pno_filter{false};
  double pno_n_lo{1.0e-7};
  double pno_n_hi{3.33e-7};
  /** Positive energy scale kappa (Eh) for dimensionally consistent anchored singles residual
   * `(I - W_ii)(kappa * T1_i) + W_ii R1_i^{CC/F12} = 0` (#3621 §2b). */
  double kappa{1.0};

  /** Optional single-pass local perturbative triples / per-occupied (T+) on the same session
   * (#3621 §3a). Supports distinct `df_jk_aux_system` and both `TPlusF12CoupledAmplitudes`
   * and `TPlusConventionalAmplitudes`. */
  SmoothTriplesModel triples_model{SmoothTriplesModel::None};
  bool enable_tplus_scaling{false};
  bool enable_tno_filter{false};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};
  bool enable_triple_screening{false};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};
  bool enable_triple_local_fitting{false};
  /** Iterative (T1) residual tolerance and maximum iteration cap (#3621 §3a). */
  double t1_tolerance{1.0e-9};
  std::size_t t1_max_iterations{80};

  /** CCSD and Lambda convergence tolerances (effective caps mirror canonical DF-CCSD-F12b). */
  double amplitude_tolerance{1.0e-10};
  double energy_tolerance{1.0e-10};
  std::size_t max_iterations{128};
  std::size_t v_tile_size{16};

  /** Optional warm-start AO spin-orbital density for cross-basis same-root SCF locking. */
  std::vector<double> initial_density;
  /** Skip the `session.hf_forces()` analytic DF-RHF gradient when the caller does not consume
   * `hf_forces` (e.g. dedicated CCSD, triples, or ΔCV slots). */
  bool skip_hf_forces{false};
  /** Skip redundant separate ordinary-MP2 CPHF pullback when F12 is active and the caller only
   * consumes `local_mp2_f12_forces` (used internally by `SmoothDlpnoFocal` to avoid duplicate
   * CPHF/3c derivative solves). */
  bool skip_separate_mp2_ord_forces{false};
  /** Skip low-order CABS singles, ordinary MP2, and MP2-F12 force pullbacks when the caller only
   * consumes `delta_local_ccsd_f12b_forces` and/or `triples_forces` (e.g. a dedicated CCSD/triples
   * focal slot). */
  bool skip_low_order_forces{false};
  /** Skip the `delta_local_ccsd_f12b_forces` Lambda + CPHF solve when the caller only consumes
   * `triples_forces` (e.g. an independent triples focal slot). */
  bool skip_delta_ccsd_forces{false};
  /** Optional host/device memory budgets in bytes (0 = unbounded). */
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Stage-level wall-time breakdown (seconds) for Pair-Local MP2-F12 / CCSD-F12b (#3621 §4). */
struct SmoothPairLocalF12TimingBreakdown {
  double df_rhf_session_sec{0.0};
  double cabs_singles_sec{0.0};
  double domain_and_fit_sec{0.0};
  double mp2_f12_sec{0.0};
  double ccsd_f12_sec{0.0};
  double triples_sec{0.0};
  double reverse_mp2_f12_sec{0.0};
  double reverse_ccsd_lambda_sec{0.0};
  double reverse_cphf_sec{0.0};
};

/** Complete energy breakdown, relaxed analytic nuclear forces, and domain/solver provenance
 * of a closed-shell Pair-Local MP2-F12/3C(FIX) & Local CCSD-F12b evaluation (#3605 §6.6-§6.7). */
struct SmoothPairLocalF12Result {
  double hf_energy{0.0};
  double cabs_singles_energy{0.0};
  /** Ordinary local MP2 correlation energy (pair-local correlation fit, all pairs). */
  double mp2_ordinary_energy{0.0};
  /** Pair-local MP2-F12/3C(FIX) geminal increment (`local_mp2_f12_energy - mp2_ordinary_energy`).
   */
  double mp2_f12_correction_energy{0.0};
  /** Total matched pair-local MP2-F12 correlation energy (`mp2_ordinary + mp2_f12_correction`). */
  double local_mp2_f12_energy{0.0};
  /** Exact matched high-order local CCSD-F12b increment `E_local_CCSD-F12b -
   * E_matched_local_MP2-F12`. */
  double delta_local_ccsd_f12b_energy{0.0};
  /** Total local CCSD-F12b correlation energy (`local_mp2_f12 + delta_local_ccsd_f12b`). */
  double local_ccsd_f12b_corr_energy{0.0};
  /** Unscaled local perturbative triples energy (`(T0)` or `(T1)`). */
  double conventional_triples_energy{0.0};
  /** Effective triples energy (`(T0)`, `(T1)`, or per-orbital Kállay `(T+)`). */
  double triples_energy{0.0};
  /** Complete electronic energy (`hf + cabs_singles + local_mp2_f12 + delta_local_ccsd_f12b +
   * triples`). */
  double total_energy{0.0};

  // Relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr, length 3*natoms when
  // compute_forces):
  std::vector<double> hf_forces;
  std::vector<double> cabs_singles_forces;
  std::vector<double> mp2_ordinary_forces;
  std::vector<double> mp2_f12_correction_forces;
  std::vector<double> local_mp2_f12_forces;
  std::vector<double> delta_local_ccsd_f12b_forces;
  std::vector<double> triples_forces;
  std::vector<double> total_forces;

  // Dimensions, domain/rank provenance, and solver telemetry:
  std::size_t n_occ_full{0};
  std::size_t n_frozen_core{0};
  std::vector<std::size_t> frozen_occupied_indices;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  std::size_t n_act{0};
  std::size_t n_vir{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::size_t n_obs_ao{0};
  bool separate_jk_fit{false};
  bool f12_active{false};
  bool f12_ccsd_coupling_active{false};
  bool ccsd_active{false};
  bool localized_occupied{false};
  bool pao_domain_active{false};
  bool mp2_pno_active{false};
  bool cc_pno_active{false};
  std::size_t corr_metric_rank{0};
  double mean_pair_weight{1.0};
  double min_pair_weight{1.0};
  double mean_pao_rank{0.0};
  double min_pao_rank{0.0};
  double mean_local_fit_rank{0.0};
  double min_local_fit_rank{0.0};
  double mean_local_cabs_rank{0.0};
  double min_local_cabs_rank{0.0};
  double mean_mp2_pno_rank{0.0};
  double min_mp2_pno_rank{0.0};
  double mean_pno_rank{0.0};
  double min_pno_rank{0.0};
  f12::F12EffectiveTriplesModel effective_triples_model{f12::F12EffectiveTriplesModel::None};
  double tplus_scale_factor{1.0};
  std::vector<double> tplus_orbital_scales;
  std::vector<double> triples_occ_energies;
  double tplus_cotangent_mp2{0.0};
  double tplus_cotangent_f12{0.0};
  double tplus_cotangent_triples{0.0};
  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t lambda_iterations{0};
  double lambda_residual_norm{0.0};
  double cpl_residual_norm{0.0};
  std::size_t contraction_work{0};
  /** Post-HF correlation contraction work only (excluding global DF-HF/Fock & CPHF mean-field). */
  std::size_t correlation_work{0};
  std::string method_identity;
  std::string low_order_model_identity;
  std::string backend_name{"cpu"};
  /** Per-stage actual executed backends (energy, response/VJP, nuclear forces, overall; #3621 §5).
   */
  f12::F12ExecutionBackends execution_backends{};
  /** Executed backend attributed specifically to the local CC increment stage (distinguishes a
   *  CPU dense-CC fallback under a tight device budget from CUDA low-order MP2-F12; #3621 §5). */
  std::string cc_backend_name{"cpu"};
  f12::F12ExecutionBackends cc_execution_backends{};
  /** Cumulative CUDA execution telemetry when executed on CUDA (#3621 §5). */
  std::size_t cuda_forward_batches{0};
  std::size_t cuda_forward_kernels{0};
  std::size_t cuda_reverse_batches{0};
  std::size_t cuda_reverse_kernels{0};
  std::size_t cuda_h2d_bytes{0};
  std::size_t cuda_d2h_bytes{0};
  std::size_t cuda_sync_count{0};
  std::size_t cuda_peak_device_bytes{0};

  // Reference orbitals and overlap for same-root focal continuity checks:
  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  std::vector<double> localization_rotation;
  /** Per-active-occupied-orbital ordinary local MP2 & F12/3C(FIX) decomposition (for (T+)). */
  std::vector<double> mp2_occ_energies;
  std::vector<double> f12_occ_energies;
  /** Per-stage wall-time breakdown separating mean-field/CPHF from post-HF correlation stages. */
  SmoothPairLocalF12TimingBreakdown timing{};
};

/** Evaluate closed-shell Pair-Local MP2-F12/3C(FIX) and optional Local CCSD-F12b energy and
 * relaxed analytic nuclear forces (-dE/dR) on CPU (#3605 §6.6-§6.7). */
[[nodiscard]] SmoothPairLocalF12Result compute_smooth_pair_local_f12_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12Options& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Evaluate closed-shell Pair-Local MP2-F12/3C(FIX) and optional Local CCSD-F12b energy and
 * relaxed analytic nuclear forces (-dE/dR) on a CUDA device under `device_memory_budget_bytes`
 * (#3621 §5). */
[[nodiscard]] SmoothPairLocalF12Result compute_smooth_pair_local_f12_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id = 0,
    const SmoothPairLocalF12Options& options = {});
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP
