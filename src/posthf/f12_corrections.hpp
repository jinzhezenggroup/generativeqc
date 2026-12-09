#ifndef GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP
#define GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/x2c_1e.hpp"
#include "posthf/f12_runtime.hpp"
#include "solver/orbital_stability.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {

/** Per-stage executed backend telemetry for native F12 workflows (#3588 2.3).
 *
 * Records where each stage actually ran (`kCpuReferenceBackend`, `kCudaBackend`, or
 * `kHybridCudaBackend` when a stage combines GPU contractions/VJPs with host CPHF/integral
 * pullback). `overall_backend` aggregates only the stages executed by the request.
 */
struct F12ExecutionBackends {
  core::Backend overall_backend{core::kCpuReferenceBackend};
  core::Backend energy_backend{core::kCpuReferenceBackend};
  core::Backend response_backend{core::kCpuReferenceBackend};
  core::Backend force_backend{core::kCpuReferenceBackend};
};

/** Combine two executed backend tags into an accurate aggregate backend (#3588 2.3). */
[[nodiscard]] inline core::Backend merge_f12_backends(core::Backend a, core::Backend b) noexcept {
  if (a == b) return a;
  return core::kHybridCudaBackend;
}

/** Correlation-space frozen-core policy (#3529, Peterson/Hill cc-pVXZ-F12 & W1-F12).
 *
 * Unifies Na, Mg, and Al (Z <= 13) to freeze 1s only (1 spatial orbital) in both
 * valence spaces so shallow 2s2p semi-core electrons are correlated in the main
 * valence space and additive ΔCV vanishes identically on pure Na/Mg/Al systems.
 */
enum class F12FrozenCorePolicy {
  AllActive = 0,
  ValenceFrozenCore = 1,
  ValenceFrozenCoreSpd = 2,
  CoreValenceActive = 3,
};

/** Schema version for the unified Z <= 13 shallow semi-core frozen-core definition (#3529). */
inline constexpr int kF12FrozenCoreDefinitionVersion = 3;

/** Default minimum orbital-energy gap (Eh) required across a frozen-core boundary (#3588 2.2a). */
inline constexpr double kDefaultFrozenCoreMinShellGapEh = 0.05;

/** Diagnostic result of checking an energy-ordered frozen-core boundary gap (#3588 2.2a). */
struct FrozenCoreShellGapResult {
  double boundary_gap_eh{0.0};
  std::size_t nearest_below{0};
  std::optional<std::size_t> nearest_above;
  bool passed{true};
};

/** Result of shell-character frozen-core occupied orbital selection (#3588 2.2a). */
struct FrozenCoreShellSelectionResult {
  std::vector<std::size_t> frozen_indices;
  std::vector<std::size_t> active_indices;
  double min_frozen_active_gap_eh{0.0};
  double min_core_shell_weight{1.0};
  bool is_prefix{true};
};

/** Return the frozen spatial orbital count for a single atom under `policy` (#3529). */
[[nodiscard]] std::size_t f12_frozen_core_orbitals_for_atom(
    int atomic_number, int ecp_core_electrons = 0,
    F12FrozenCorePolicy policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd);

/** Return the total frozen spatial orbital count summed over all atoms in `system` (#3529). */
[[nodiscard]] std::size_t f12_frozen_core_orbitals_for_system(
    const core::System& system,
    F12FrozenCorePolicy policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd);

/** Measure the minimum orbital-energy gap |eps[active] - eps[frozen]| across a frozen/active
 * occupied partition (`std::nullopt` when either side is empty or `orbital_energies` is empty). */
[[nodiscard]] inline std::optional<double> measure_frozen_core_boundary_gap_eh(
    std::span<const double> orbital_energies, std::size_t n_occ_full,
    const std::vector<std::size_t>& frozen_indices) {
  if (orbital_energies.size() < n_occ_full || frozen_indices.empty() ||
      frozen_indices.size() >= n_occ_full) {
    return std::nullopt;
  }
  std::vector<bool> is_frozen(n_occ_full, false);
  for (std::size_t idx : frozen_indices) {
    if (idx < n_occ_full) is_frozen[idx] = true;
  }
  double min_gap = std::numeric_limits<double>::infinity();
  for (std::size_t f : frozen_indices) {
    if (f >= n_occ_full) continue;
    for (std::size_t a = 0; a < n_occ_full; ++a) {
      if (is_frozen[a]) continue;
      const double gap = std::abs(orbital_energies[a] - orbital_energies[f]);
      if (std::isfinite(gap)) {
        min_gap = std::min(min_gap, gap);
      }
    }
  }
  if (!std::isfinite(min_gap)) return std::nullopt;
  return min_gap;
}

/** Check whether an energy-ordered frozen-core prefix `n_frozen` splits a near-degenerate
 * occupied shell (`eps[n_frozen] - eps[n_frozen - 1] < min_gap_eh`). When `strict` is true,
 * throws `std::invalid_argument` naming the nearest admissible counts below and above (#3588). */
[[nodiscard]] FrozenCoreShellGapResult check_frozen_core_shell_gap_cpu(
    std::span<const double> orbital_energies, std::size_t n_frozen, std::size_t n_occ,
    double min_gap_eh = kDefaultFrozenCoreMinShellGapEh, bool strict = true,
    const char* spin_label = nullptr);

/** Select frozen-core occupied orbital indices by Löwdin `(Z, ecp_core, l)` shell character
 * under `policy`, recovering complete core shells even when shallow semi-core orbitals
 * (e.g. Na 2s vs I 4d) invert energy ordering (#3588 2.2a). */
[[nodiscard]] FrozenCoreShellSelectionResult select_frozen_core_orbitals_cpu(
    const core::System& obs_system, std::span<const double> overlap,
    std::span<const double> mo_coefficients, std::span<const double> orbital_energies,
    std::size_t n_occ, F12FrozenCorePolicy policy,
    double min_gap_eh = kDefaultFrozenCoreMinShellGapEh, const tensor::CpuLinalgPlan& plan = {},
    const char* spin_label = nullptr, bool allow_empty = false);

/** Options shared by native #3205 ΔSR (spin-free X2C-1e / DLU-X2C-1e) and ΔCV drivers. */
struct F12CorrectionOptions {
  /** Number of frozen-core spatial orbitals for valence correlation (e.g., 1 for O/C/N/F). */
  std::size_t n_frozen_valence{0};
  /** Number of frozen-core spatial orbitals for core-valence correlation (0 = all-active). */
  std::size_t n_frozen_cv{0};
  /** Optional shell-selection policy overriding `n_frozen_valence` (and `n_frozen_cv` via
   * `cv_frozen_core_policy` when set) across both nonrelativistic and relativistic references. */
  std::optional<F12FrozenCorePolicy> frozen_core_policy;
  std::optional<F12FrozenCorePolicy> cv_frozen_core_policy;
  /** Select explicit frozen occupied indices by `(Z, ecp_core, l)` Löwdin shell character when
   * `frozen_core_policy` (or `cv_frozen_core_policy`) is set (#3588 2.2a). */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) required between frozen and active occupied orbitals
   * (0.0 disables the shell-gap guard; default 0.05 Eh, #3588 2.2a). */
  double frozen_core_min_shell_gap_eh{kDefaultFrozenCoreMinShellGapEh};
  /** Optional explicit frozen occupied orbital indices for valence / CV correlation (override
   * lowest-energy prefixes when non-empty). */
  std::vector<std::size_t> frozen_valence_indices{};
  std::vector<std::size_t> frozen_valence_indices_beta{};
  std::vector<std::size_t> frozen_cv_indices{};
  std::vector<std::size_t> frozen_cv_indices_beta{};
  /** Optional separate JK density-fitting auxiliary system for DF-HF SCF, HF forces, CPHF, and
   * separable DF-MP2 response (#3588 2.1a). When null, `df_aux_system` is used for both JK and
   * MP2 correlation fits. */
  const core::System* df_jk_aux_system{nullptr};
  /** Relative eigenvalue cutoff for DF Coulomb metric whitening J^{-1/2}. */
  double metric_relative_threshold{1.0e-10};
  /** Closed-shell DF-RHF SCF energy tolerance (Hartree). */
  double scf_energy_tolerance{1.0e-12};
  /** Closed-shell DF-RHF SCF orthonormal commutator tolerance. */
  double scf_commutator_tolerance{1.0e-10};
  /** Maximum SCF iterations. */
  std::size_t scf_max_iterations{128};
  /** Whether to compute exact analytic Cartesian nuclear forces (-dE/dR). */
  bool compute_forces{true};
  /** Use open-shell DF-UHF / DF-UMP2 (auto-enabled when obs_system.multiplicity != 1). */
  bool unrestricted{false};
  /** Optional warm-start AO spin-orbital density `D = C_occ C_occ^T` `[nbf, nbf]` (trace = `n_occ`)
   * for RHF cross-basis or NR->SR occupied-subspace continuation (#3528, #3531). */
  std::vector<double> initial_density{};
  /** Optional warm-start AO spin densities `[nbf, nbf]` for open-shell UHF continuation (#3588). */
  std::vector<double> initial_density_alpha{};
  std::vector<double> initial_density_beta{};
  /** Use Paige-Saunders preconditioned MINRES (`solve_minres_resident`, gap floor 1e-2) for
   * symmetric RHF CPHF Z-vector solves instead of restarted GMRES (#3531). */
  bool use_minres_cphf{true};
  /** Optional retained `X2c1eState` reused directly by ΔSR without rebuilding X2C-1e (#3531). */
  const integrals::X2c1eState* retained_x2c_state{nullptr};
  /** Spin-free X2C-1e / DLU-X2C-1e configuration (used by ΔSR). */
  integrals::X2c1eOptions x2c{};
  /** Enforce Seeger-Pople internal RHF->RHF or UHF->UHF stability check on ΔCV/ΔSR determinants
   * (#3602 §6). Enabled by the focal driver whenever `request.enforce_internal_stability` is set.
   */
  bool enforce_internal_stability{false};
  /** Tuning controls for Seeger-Pople internal stability checks on ΔCV/ΔSR determinants. */
  scf::UhfStabilityOptions stability_options{};
  /** Optional host memory budget in bytes for CPHF/auxiliary workspaces (0 = auto, #3602 §5). */
  std::size_t host_memory_budget_bytes{0};
  /** Optional device memory budget in bytes for CUDA ΔCV/ΔSR workspaces (0 = auto, #3602 §5). */
  std::size_t device_memory_budget_bytes{0};
  /** Host linear algebra plan (OpenBLAS / scalar). */
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Result of a native #3205 core-valence correction ΔCV = E_MP2(CV) - E_MP2(valence)
 * evaluated on the exact same converged DF-HF determinant and DF factors.
 */
struct DeltaCvResult {
  double hf_energy{0.0};
  double mp2_valence_energy{0.0};
  double mp2_cv_energy{0.0};
  double delta_cv_energy{0.0};
  bool is_unrestricted{false};
  std::size_t n_occ{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_obs_ao{0};
  std::size_t n_frozen_valence{0};
  std::size_t n_frozen_cv{0};
  /** Converged canonical MO coefficients `[n_obs_ao, n_mo]` for displacement continuity (#3588). */
  std::vector<double> mo_coefficients_obs;
  std::vector<double> mo_coefficients_obs_beta;
  /** Resolved frozen orbital indices on the shared determinant (#3588 2.2a). */
  std::vector<std::size_t> frozen_valence_indices;
  std::vector<std::size_t> frozen_valence_indices_beta;
  std::vector<std::size_t> frozen_cv_indices;
  std::vector<std::size_t> frozen_cv_indices_beta;
  /** Measured frozen-core boundary orbital-energy gap (Eh) for the valence space (#3602 §6). */
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  /** Internal SCF stability status and downhill restart count (#3602 §6). */
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔCV [3 * n_atoms]. */
  std::vector<double> delta_cv_forces;
  /** Exact analytic Cartesian nuclear forces of valence DF-MP2 correlation [3 * n_atoms]. */
  std::vector<double> mp2_valence_forces;
  /** Exact analytic Cartesian nuclear forces of CV DF-MP2 correlation [3 * n_atoms]. */
  std::vector<double> mp2_cv_forces;
  /** Per-stage executed backends (energy, CPHF/response, nuclear force pullback, #3588 2.3). */
  F12ExecutionBackends execution_backends{};
};

/** Result of a native #3205 scalar-relativistic correction ΔSR = E(X2C-1e) - E(nonrel)
 * at both DF-HF and total DF-MP2 levels, with each Hamiltonian using its own converged orbitals
 * while retaining identical scalar ECPs on heavy atoms on both sides.
 */
struct DeltaSrResult {
  double hf_nonrel_energy{0.0};
  double hf_x2c_energy{0.0};
  double delta_sr_hf_energy{0.0};
  double mp2_nonrel_energy{0.0};
  double mp2_x2c_energy{0.0};
  double delta_sr_mp2_corr_energy{0.0};
  double delta_sr_total_energy{0.0};
  bool is_unrestricted{false};
  std::size_t n_occ{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_obs_ao{0};
  /** Converged NR and X2C canonical MO coefficients for displacement continuity (#3588). */
  std::vector<double> mo_coefficients_obs_nonrel;
  std::vector<double> mo_coefficients_obs_nonrel_beta;
  std::vector<double> mo_coefficients_obs_x2c;
  std::vector<double> mo_coefficients_obs_x2c_beta;
  /** Resolved frozen orbital indices on NR and X2C references (#3588 2.2a). */
  std::vector<std::size_t> frozen_indices_nonrel;
  std::vector<std::size_t> frozen_indices_nonrel_beta;
  std::vector<std::size_t> frozen_indices_x2c;
  std::vector<std::size_t> frozen_indices_x2c_beta;
  /** Measured frozen-core boundary orbital-energy gaps (Eh) for NR and X2C (#3602 §6). */
  bool has_boundary_shell_gap_nonrel{false};
  double boundary_shell_gap_eh_nonrel{0.0};
  bool has_boundary_shell_gap_x2c{false};
  double boundary_shell_gap_eh_x2c{0.0};
  /** Internal SCF stability status and downhill restart counts for NR and X2C (#3602 §6). */
  std::size_t stability_restarts_nonrel{0};
  std::optional<scf::UhfStabilityResult> internal_stability_nonrel;
  std::size_t stability_restarts_x2c{0};
  std::optional<scf::UhfStabilityResult> internal_stability_x2c;
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔSR at DF-HF [3 * n_atoms]. */
  std::vector<double> delta_sr_hf_forces;
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔSR at total DF-MP2 [3 * n_atoms]. */
  std::vector<double> delta_sr_total_forces;
  /** Nonrelativistic total DF-MP2 forces [3 * n_atoms]. */
  std::vector<double> total_nonrel_forces;
  /** Relativistic X2C-1e total DF-MP2 forces [3 * n_atoms]. */
  std::vector<double> total_x2c_forces;
  /** SCF iteration counts for NR and warm-started X2C references (#3531). */
  std::size_t scf_iterations_nonrel{0};
  std::size_t scf_iterations_x2c{0};
  /** True iff the X2C solve converged from the NR density warm-start (false on cold fallback). */
  bool x2c_used_warm_start{false};
  /** True iff the CUDA device path completed without falling back to CPU. */
  bool executed_on_cuda{false};
  /** Per-stage executed backends (energy, CPHF/response, nuclear force pullback, #3588 2.3). */
  F12ExecutionBackends execution_backends{};
};

/** Evaluate #3205 same-determinant DF-MP2 core-valence energy and analytic nuclear forces. */
[[nodiscard]] DeltaCvResult compute_delta_cv_df_mp2_cpu(const core::System& obs_system,
                                                        const core::System& df_aux_system,
                                                        const F12CorrectionOptions& options = {});

/** Evaluate #3205 spin-free X2C-1e / DLU-X2C-1e scalar-relativistic ΔSR energy and
 * analytic nuclear forces at DF-HF and total DF-MP2 levels (with NR->SR warm-start).
 */
[[nodiscard]] DeltaSrResult compute_delta_sr_df_mp2_cpu(const core::System& obs_system,
                                                        const core::System& df_aux_system,
                                                        const F12CorrectionOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Evaluate device-resident CUDA DF-MP2 ΔCV energy and analytic nuclear forces using
 * budgeted 4 MiB cuBLAS workspace pools, CudaStackGrowthScope, and device-resident
 * preconditioned MINRES CPHF with bounded CPU fallback (#3531).
 */
[[nodiscard]] DeltaCvResult compute_delta_cv_df_mp2_cuda_device(
    const core::System& obs_system, const core::System& df_aux_system, int device_id,
    const F12CorrectionOptions& options = {});

/** Evaluate device-resident CUDA spin-free X2C-1e / DLU-X2C-1e ΔSR energy and analytic
 * nuclear forces with retained X2c1eState reuse, NR->SR density warm-start, budgeted 4 MiB
 * cuBLAS pools, CudaStackGrowthScope, and device-resident MINRES CPHF (#3531).
 */
[[nodiscard]] DeltaSrResult compute_delta_sr_df_mp2_cuda_device(
    const core::System& obs_system, const core::System& df_aux_system, int device_id,
    const F12CorrectionOptions& options = {});
#endif

/** Evaluate #3202 Kállay (T+) energy and exact cotangents using build-time AOT kernels.
 *
 * Applies Eq. (12)-(13) (DOI 10.1063/5.0057426) with exponent-scaled bilinear arithmetic
 * over packed active occupied orbitals; validates structural-inactivity and nonsingular
 * MP2 denominators for both RHF and UHF spin blocks.
 */
[[nodiscard]] TPlusResult compute_tplus_correction_cpu(std::span<const double> mp2_occ,
                                                       std::span<const double> f12_increment_occ,
                                                       std::span<const double> triples_occ,
                                                       std::span<const bool> inactive_mask = {});

/** Result of energy-only closed-shell RHF singlet Köhn extended-SP (T)-F12 (#3202). */
struct KohnTf12EnergyResult {
  double conventional_triples_energy{0.0};
  double f12_virtual_coupling_energy{0.0};
  double f12_cabs_triples_energy{0.0};
  double total_tf12_energy{0.0};
  std::size_t contraction_work{0};
  /** Explicit name of the retained (T)-F12 term subset (#3588 1.3a). */
  std::string truncation_name;
};

/** Streaming callback filling single-triple `[nv, nv, nx]` slices (`w_cabs`, `v_cabs`)
 * for occupied triple `(i, j, k)` without materializing full `[no, no, no, nv, nv, nx]` tensors. */
using KohnTf12CabsTripleProvider = std::function<void(std::size_t, std::size_t, std::size_t,
                                                      std::span<double>, std::span<double>)>;

/** Evaluate #3202 energy-only closed-shell RHF singlet Köhn extended-SP (T)-F12.
 *
 * Enforces the explicit #3202 contract:
 * - Closed-shell RHF singlet only (`is_closed_shell_singlet = true`); rejects UHF.
 * - Energy-only (`request_forces = false`); rejects explicit (T)-F12 force requests.
 * - Reduces identically to conventional closed-shell RCCSD(T) when both the virtual geminal
 *   coupling intermediates (`f_virt_cabs`, `c_tilde`) and the CABS triples block (`w_cabs`,
 *   `v_cabs`, or streaming `cabs_triple_provider`) vanish (or `n_cabs == 0`). Both F12 blocks
 *   are independently optional.
 *
 * Input layouts (row-major FP64, active occupied `no`, virtual `nv`, CABS `nx`):
 * - `eps_occ`: `[no]`, `eps_vir`: `[nv]`, `eps_cabs`: `[nx]`
 * - `t1`: `[no, nv]`, `t2`: `[no, no, nv, nv]`
 * - `v_ovov`: `[no, nv, no, nv]` representing `(ia|jb)`
 * - `v_vvvo`: `[nv, nv, nv, no]` representing `(ab|ci)`
 * - `v_ooov`: `[no, no, no, nv]` representing `(ij|ka)`
 * - `f_virt_cabs`: `[no, nv, nv, nx]` (optional empty -> zero geminal coupling)
 * - `c_tilde`: `[no, no, nx, nv]` (optional empty -> zero geminal coupling)
 * - `w_cabs`, `v_cabs`: `[no, no, no, nv, nv, nx]` (optional empty; mutually exclusive with
 *   `cabs_triple_provider`)
 * - `cabs_triple_provider`: optional streaming callback filling `[nv, nv, nx]` slices per
 *   `(i, j, k)` triple with `O(nv^2 * nx)` working memory (#3588 1.3a)
 */
[[nodiscard]] KohnTf12EnergyResult compute_kohn_tf12_energy_cpu(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_cabs, std::span<const double> eps_occ,
    std::span<const double> eps_vir, std::span<const double> eps_cabs, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> v_ovov, std::span<const double> v_vvvo,
    std::span<const double> v_ooov, std::span<const double> f_virt_cabs = {},
    std::span<const double> c_tilde = {}, std::span<const double> w_cabs = {},
    std::span<const double> v_cabs = {}, bool is_closed_shell_singlet = true,
    bool request_forces = false, const tensor::CpuLinalgPlan& linalg_plan = {},
    const KohnTf12CabsTripleProvider& cabs_triple_provider = {});

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP
