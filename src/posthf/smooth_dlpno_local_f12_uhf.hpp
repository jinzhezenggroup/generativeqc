#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_HPP

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/smooth_dlpno_local_f12.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {

/** Configuration for native open-shell UHF/ECP Pair-Local MP2-F12/3C(FIX), Local UCCSD-F12b +
 * Lambda, and spin-resolved per-orbital UHF (T0)/(T1)/(T+) (#3621 §2c).
 *
 * Uses `f12::MolecularUhfF12ForceSession` for the shared open-shell DF-UHF reference (with
 * optional distinct JK auxiliary basis `df_jk_aux_system`, small-core scalar MDF ECP up to l <= 6,
 * and unified frozen-core / shell-character selection), CABS+ orthogonalization, and all four
 * Slater geminal integral operators.
 *
 * Physical limits guaranteed by construction (energy and exact analytic force):
 * - All-one full support (both `localize_occupied = false` and `true`): UHF pair-local MP2-F12
 *   and local UCCSD-F12b match canonical `f12::compute_molecular_df_mp2_f12_cpu` and
 *   `f12::compute_molecular_df_ccsd_f12b_cpu` to `< 1e-12 Eh` / `< 1e-10 Eh/bohr`.
 * - Full-support canonical-occupied `(T+)` matches the identical canonical UHF `(T+)` variant
 *   (`TPlusF12CoupledAmplitudes` or `TPlusConventionalAmplitudes`) to `< 1e-12 Eh` /
 *   `< 1e-10 Eh/bohr`.
 * - Zero CC-PNO weights with `include_ccsd = true`: dimensionally consistent anchored singles and
 *   MP2-anchored doubles converge cleanly to `delta_local_ccsd_f12b = 0`.
 */
struct SmoothPairLocalF12UhfOptions {
  /** Optional separate JK-fitting auxiliary system for DF-UHF and extended DF Fock/exchange.
   * When null, `df_aux_system` serves both JK and correlation fitting. */
  const core::System* df_jk_aux_system{nullptr};
  /** Slater geminal exponent beta (bohr^-1). */
  double slater_beta{1.0};
  /** Relative spectral threshold for DF Coulomb metrics. */
  double metric_relative_threshold{1.0e-10};
  /** Eigenvalue cutoff for CABS+ orthogonalization. */
  double cabs_eigenvalue_threshold{1.0e-8};
  /** Number of lowest canonical occupied spatial orbitals frozen per spin channel. */
  std::size_t n_frozen_core{0};
  /** Optional explicit frozen occupied indices (alpha; beta defaults to alpha if empty). */
  std::vector<std::size_t> frozen_occupied_indices;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  /** Optional unified frozen-core shell policy (#3621 §2c, aligned with #3602). */
  std::optional<f12::F12FrozenCorePolicy> frozen_core_policy;
  /** Select frozen occupied orbitals by Löwdin `(Z, ecp_core, l)` shell character when
   * `frozen_core_policy` is set. */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) across the frozen-core boundary. */
  double frozen_core_min_shell_gap_eh{f12::kDefaultFrozenCoreMinShellGapEh};
  /** Enable CABS singles and F12/3C(FIX) + F12b geminal couplings. */
  bool enable_f12{true};
  /** Include F12b geminal terms inside the UCCSD amplitude equations. Set false with
   * `enable_f12 = true` to evaluate `TPlusConventionalAmplitudes` in a single session. */
  bool enable_f12_ccsd_coupling{true};
  /** Solve local UCCSD-F12b and return exact matched `delta_local_ccsd_f12b`. */
  bool include_ccsd{true};
  /** Compute relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr). */
  bool compute_forces{false};
  /** Localize active alpha and beta occupied orbitals independently via Pipek-Mezey (exact CPL
   * forces included). */
  bool localize_occupied{false};

  /** Smooth C2 pair screening weight `w_pair(i, j)` based on occupied Mulliken overlap. */
  bool enable_pair_screening{false};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};

  /** Smooth C2 PAO virtual domain projector `F_pao = U_v^T diag(w_pao) U_v`. */
  bool enable_pao_domain{false};
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};

  /** Smooth embedded pair-local correlation fitting `K_ij = W (W J W + gamma(I-W^2))^-1 W`. */
  bool enable_local_fitting{false};
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  double fit_gamma{1.0};

  /** Smooth basis-invariant pair-local CABS+ projector `M_cabs = sym(C_cabs^T W_ri S_ri C_cabs)`.
   */
  bool enable_local_cabs{false};
  double cabs_lo{1.0e-4};
  double cabs_hi{1.0e-2};

  /** Independent smooth C2 quintic spectral MP2-PNO virtual projector. */
  bool enable_mp2_pno{false};
  double mp2_n_lo{5.0e-9};
  double mp2_n_hi{1.0e-8};

  /** Smooth C2 quintic spectral CC-PNO virtual projector `P_pno = f(D; pno_n_lo, pno_n_hi)`. */
  bool enable_pno_filter{false};
  double pno_n_lo{1.0e-7};
  double pno_n_hi{3.33e-7};
  /** Positive energy scale kappa (Eh) for dimensionally consistent anchored singles residual
   * `(I - W_ii)(kappa * T1_i) + W_ii R1_i^{CC/F12} = 0`. */
  double kappa{1.0};

  /** Single-pass spin-resolved local perturbative triples / per-orbital UHF `(T+)`. */
  SmoothTriplesModel triples_model{SmoothTriplesModel::None};
  bool enable_tplus_scaling{false};
  bool enable_tno_filter{false};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};
  bool enable_triple_screening{false};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};
  double t1_tolerance{1.0e-10};
  std::size_t t1_max_iterations{80};

  /** UCCSD and Lambda convergence tolerances. */
  double amplitude_tolerance{1.0e-10};
  double energy_tolerance{1.0e-10};
  std::size_t max_iterations{128};
  std::size_t v_tile_size{16};

  /** Optional warm-start AO alpha/beta spin densities for cross-basis same-root SCF locking. */
  std::vector<double> initial_density_alpha;
  std::vector<double> initial_density_beta;

  /** Skip unused force pullbacks when invoked from a multi-slot focal driver. */
  bool skip_hf_forces{false};
  bool skip_separate_mp2_ord_forces{false};
  bool skip_low_order_forces{false};
  bool skip_delta_ccsd_forces{false};

  /** Optional host/device memory budgets in bytes (0 = unbounded). */
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Complete energy breakdown, relaxed analytic nuclear forces, and spin-resolved provenance of an
 * open-shell UHF/ECP Pair-Local MP2-F12/3C(FIX) & Local UCCSD-F12b + (T+) evaluation (#3621 §2c).
 */
struct SmoothPairLocalF12UhfResult {
  double hf_energy{0.0};
  double cabs_singles_energy{0.0};
  double mp2_ordinary_energy{0.0};
  double mp2_f12_correction_energy{0.0};
  double local_mp2_f12_energy{0.0};
  double delta_local_ccsd_f12b_energy{0.0};
  double local_ccsd_f12b_corr_energy{0.0};
  double conventional_triples_energy{0.0};
  double triples_energy{0.0};
  double total_energy{0.0};

  // Reference spin/orbital diagnostics:
  double spin_squared{0.0};
  double spin_contamination{0.0};
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};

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
  std::size_t n_occ_alpha_full{0};
  std::size_t n_occ_beta_full{0};
  std::size_t n_frozen_core{0};
  std::vector<std::size_t> frozen_occupied_indices_alpha;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  std::size_t n_act_alpha{0};
  std::size_t n_act_beta{0};
  std::size_t n_vir_alpha{0};
  std::size_t n_vir_beta{0};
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
  double mean_local_fit_rank{0.0};
  double mean_local_cabs_rank{0.0};
  double mean_mp2_pno_rank{0.0};
  double mean_pno_rank{0.0};

  // Spin-resolved per-orbital (T+) provenance (#3621 §2c):
  SmoothTriplesModel triples_parent_model{SmoothTriplesModel::None};
  f12::F12EffectiveTriplesModel effective_triples_model{f12::F12EffectiveTriplesModel::None};
  double tplus_scale_factor{1.0};
  std::vector<double> tplus_mp2_occ_alpha;
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_alpha;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_alpha;
  std::vector<double> tplus_triples_occ_beta;
  std::vector<double> tplus_orbital_scales_alpha;
  std::vector<double> tplus_orbital_scales_beta;
  double tplus_cotangent_mp2{0.0};
  double tplus_cotangent_f12{0.0};
  double tplus_cotangent_triples{0.0};

  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t lambda_iterations{0};
  double lambda_residual_norm{0.0};
  double cpl_residual_alpha{0.0};
  double cpl_residual_beta{0.0};
  std::size_t contraction_work{0};
  std::size_t correlation_work{0};
  std::string method_identity;
  std::string low_order_model_identity;
  std::string backend_name{"cpu"};
  f12::F12ExecutionBackends execution_backends{};
  std::string cc_backend_name{"cpu"};
  f12::F12ExecutionBackends cc_execution_backends{};
  std::size_t cuda_forward_batches{0};
  std::size_t cuda_forward_kernels{0};
  std::size_t cuda_reverse_batches{0};
  std::size_t cuda_reverse_kernels{0};
  std::size_t cuda_h2d_bytes{0};
  std::size_t cuda_d2h_bytes{0};
  std::size_t cuda_sync_count{0};
  std::size_t cuda_peak_device_bytes{0};
  SmoothPairLocalF12TimingBreakdown timing{};

  /** Converged canonical OBS MO coefficients (for cross-basis UHF warm-start projection and
   * same-root continuity checks). */
  std::vector<double> mo_coefficients_obs_alpha;
  std::vector<double> mo_coefficients_obs_beta;
};

/** Evaluate open-shell UHF/ECP Pair-Local MP2-F12/3C(FIX), Local UCCSD-F12b + Lambda, and
 * optional spin-resolved per-orbital (T0)/(T1)/(T+) energy and exact analytic nuclear forces on
 * CPU (#3621 §2c). */
[[nodiscard]] SmoothPairLocalF12UhfResult compute_smooth_pair_local_f12_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12UhfOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Evaluate open-shell UHF/ECP Pair-Local MP2-F12/3C(FIX), Local UCCSD-F12b + Lambda, and
 * optional spin-resolved per-orbital (T0)/(T1)/(T+) energy and exact analytic nuclear forces on
 * CUDA device `device_id` (#3621 §2c). */
[[nodiscard]] SmoothPairLocalF12UhfResult compute_smooth_pair_local_f12_uhf_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id,
    const SmoothPairLocalF12UhfOptions& options = {});
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_HPP
