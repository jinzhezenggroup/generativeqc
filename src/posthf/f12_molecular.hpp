#ifndef GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP
#define GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/generativeqc.hpp"
#include "posthf/f12_corrections.hpp"
#include "solver/orbital_stability.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::f12 {

/** Typed host-RAM capacity error raised before panel construction when a tight
 * `host_budget_mib` cannot accommodate even a single auxiliary shell tile (#3531).
 */
class HostBudgetCapacityError : public generativeqc::Error {
 public:
  HostBudgetCapacityError(std::string phase, std::size_t required_bytes, std::size_t allowed_bytes)
      : generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                            "F12 host budget exceeded in " + phase + ": required " +
                                std::to_string(required_bytes) + " bytes > allowed " +
                                std::to_string(allowed_bytes) + " bytes"),
        phase_(std::move(phase)),
        required_bytes_(required_bytes),
        allowed_bytes_(allowed_bytes) {}

  [[nodiscard]] const std::string& phase() const noexcept { return phase_; }
  [[nodiscard]] std::size_t required_bytes() const noexcept { return required_bytes_; }
  [[nodiscard]] std::size_t allowed_bytes() const noexcept { return allowed_bytes_; }

 private:
  std::string phase_;
  std::size_t required_bytes_{0};
  std::size_t allowed_bytes_{0};
};

/** Default Ozaki-4 gating thresholds for full-rank CABS overlap cotangent (#3531). */
inline constexpr double kOzakiCabsFrameColNormThreshold = 2.0e3;
inline constexpr double kOzakiCabsOverlapCondThreshold = 1.0e6;

/** Configuration for an end-to-end native closed-shell DF-MP2-F12/3C(FIX) calculation. */
struct MolecularDfMp2F12Options {
  /** Slater-type geminal exponent beta in bohr^-1 (f(r) = -exp(-beta*r)/beta). */
  double slater_beta{1.0};
  /** Relative eigenvalue threshold for Coulomb DF metric whitening J^{-1/2}. */
  double metric_relative_threshold{1.0e-10};
  /** Eigenvalue cutoff for canonical orthogonalization of the CABS+ complement. */
  double cabs_eigenvalue_threshold{1.0e-8};
  /** Closed-shell DF-RHF SCF energy convergence tolerance (Hartree). */
  double scf_energy_tolerance{1.0e-12};
  /** Closed-shell DF-RHF SCF density RMS convergence tolerance. */
  double scf_density_tolerance{1.0e-10};
  /** Maximum closed-shell DF-RHF SCF iterations. */
  std::size_t scf_max_iterations{128};
  /** Compute analytic Cartesian nuclear forces for HF, CABS singles, ordinary MP2,
   * and F12/3C(FIX) via compiler-generated reverse-mode AOT kernels and RHF CPHF (#3199/#3200). */
  bool compute_forces{false};
  /** Optional separate JK density-fitting auxiliary system for DF-RHF and extended DF Fock
   * (#3200). When null, `df_aux_system` is used for both JK and correlation DF fits. */
  const core::System* df_jk_aux_system{nullptr};
  /** Optional hard host-RAM ceiling in MiB for adaptive auxiliary row tiling (#3531).
   * Zero leaves panels untiled; positive values apply a 4/5 headroom ceiling, automatically
   * tile whole auxiliary shells when needed, and fail closed with HostBudgetCapacityError if
   * even the widest single auxiliary shell cannot fit. */
  std::size_t host_budget_mib{0};
  /** Optional explicit cap on auxiliary functions per panel tile (0 = auto from host_budget_mib).
   */
  std::size_t max_aux_tile_rows{0};
  /** Condition-gating thresholds for compensated Ozaki-4 full-rank CABS overlap cotangent (#3531).
   */
  double ozaki_cabs_frame_col_norm_threshold{kOzakiCabsFrameColNormThreshold};
  double ozaki_cabs_overlap_cond_threshold{kOzakiCabsOverlapCondThreshold};
  /** Force open-shell DF-UHF reference and spin-resolved 3C(FIX) evaluation even when
   * `obs_system.multiplicity == 1`. Automatically enabled when `obs_system.multiplicity != 1`. */
  bool unrestricted{false};
  /** Optional warm-start AO spin-orbital density `D = C_occ C_occ^T` `[n_obs_ao, n_obs_ao]`
   * (trace = `n_occ`) for RHF cross-basis occupied-subspace continuation (#3528). */
  std::vector<double> initial_density{};
  /** Optional warm-start AO spin densities `[n_obs_ao, n_obs_ao]` for open-shell UHF cross-basis
   * occupied-subspace continuation (#3588 2.2b). */
  std::vector<double> initial_density_alpha{};
  std::vector<double> initial_density_beta{};
  /** Enforce Seeger-Pople internal RHF->RHF or UHF->UHF stability verification with downhill
   * restarts (#3528, #3588). Never switches closed-shell RHF to broken-symmetry UHF. */
  bool enforce_internal_stability{true};
  /** Optional read-only Seeger-Pople external RHF->UHF stability diagnostic (#3528). */
  bool check_external_stability{false};
  /** Tuning controls for Seeger-Pople internal/external orbital stability checks (#3528). */
  scf::UhfStabilityOptions stability_options{};
  /** Number of lowest canonical occupied spatial orbitals frozen from MP2/F12/CC/triples
   * correlation pairs (0 = all active). Core orbitals remain in HF, Fock, CABS singles, and Q_12.
   * Supported across CPU RHF/UHF and CUDA paths (#3588). */
  std::size_t n_frozen_core{0};
  /** Optional shell-selection policy overriding `n_frozen_core` (#3588 2.2a). */
  std::optional<F12FrozenCorePolicy> frozen_core_policy;
  /** Select explicit frozen occupied orbital indices by Löwdin `(Z, ecp_core, l)` shell character
   * when `frozen_core_policy` is set (#3588 2.2a). */
  bool use_shell_character_frozen_core{false};
  /** Minimum orbital-energy gap (Eh) across the frozen-core boundary (0.0 disables, default
   * 0.05 Eh, #3588 2.2a). */
  double frozen_core_min_shell_gap_eh{kDefaultFrozenCoreMinShellGapEh};
  /** Optional explicit canonical occupied orbital indices to freeze (sorted or unsorted,
   * strictly in `[0, n_occ)` with no duplicates). When non-empty, overrides the lowest-prefix
   * `n_frozen_core` cut for RHF or UHF alpha spin (e.g. shell-character frozen-core selection
   * when semi-core ordering crosses a frozen shell boundary). */
  std::vector<std::size_t> frozen_occupied_indices{};
  /** Optional explicit canonical beta occupied orbital indices to freeze for open-shell UHF.
   * When empty and `frozen_occupied_indices` is non-empty, `frozen_occupied_indices` is used
   * for both spins; otherwise freezes the lowest `n_frozen_core` beta orbitals. */
  std::vector<std::size_t> frozen_occupied_indices_beta{};
  /** Optional active occupied orthogonal rotation U [n_act, n_act] (row-major: L = C_act * U)
   * to evaluate semicanonical per-localized-orbital F12/3C(FIX) energies F_i in the caller's
   * localized frame using the rotated occupied Fock diagonal (e.g., for size-consistent
   * per-orbital Kállay (T+)). Under identity or degenerate-subspace rotations, sum_i F_i equals
   * canonical f12_correction_energy; under non-degenerate occupied mixing, F_i is a separate
   * semicanonical localized approximation whose sum generally differs from the canonical total
   * f12_correction_energy (which is still computed and returned unchanged). Closed-shell CPU
   * RHF only; open-shell UHF CPU and CUDA fail closed if non-empty. */
  std::vector<double> active_occupied_rotation{};
  /** Optional caller canonical active occupied MOs C_act [n_obs_ao, n_act] used to align sign
   * and degenerate canonical gauges between two SCF solves via O = (C_f12_act)^T S C_act.
   * Closed-shell CPU RHF only; open-shell UHF CPU and CUDA fail closed if non-empty. */
  std::vector<double> reference_active_occ_mo{};
  /** Optional callback receiving per-active-orbital F12 energies F_i [n_act] (in the rotated
   * active frame when active_occupied_rotation is supplied, otherwise in canonical order) and
   * returning per-orbital weights w_i [n_act] whose weighted force -d(sum_i w_i F_i)/dR and
   * rotation cotangent d/dU_loc are computed on the same prepared F12 bundle when compute_forces
   * is true. Closed-shell CPU RHF only; open-shell UHF CPU and CUDA fail closed if set. */
  std::function<std::vector<double>(const std::vector<double>&)> f12_orbital_weight_callback{};
  /** Allow an empty CABS basis (`cabs_system.shells.empty()`) for non-F12 conventional CCSD/(T)
   * slots so callers need not supply an unused OptRI basis (#3602 §3a). */
  bool allow_empty_cabs{false};
  /** Skip F12 geminal integral construction when only conventional Coulomb DF is needed
   * (non-F12 CCSD/(T) slots, #3602 §3a). */
  bool skip_f12_geminals{false};
  /** Optional host/device memory budgets in bytes (0 = auto, #3602 §5). */
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  /** Enable CUDA acceleration for AO<->MO transforms, extended DF Fock, CABS, Coulomb fit
   *  response, MO<->AO pullbacks, and CPHF Fock responses inside `MolecularF12ForceSession`
   *  (#3621 §5). */
  bool use_cuda{false};
  int cuda_device_id{0};
  /** Optional linear weights for fused single-pullback force evaluation (`total_forces` only).
   * When set, `cabs_singles`, `mp2_ordinary`, and `f12_correction` RI cotangents are linearly
   * combined before pullback so only 1 CPHF solve and 1 nuclear derivative contraction run.
   * All fields have no default values and must be explicitly specified by the caller. */
  struct FusedForceWeights {
    double w_hf;
    double w_cabs;
    double w_mp2_ord;
    double w_mp2_f12;
  };
  std::optional<FusedForceWeights> fused_force_weights{};
  /** Internal MP2-only focal slots need HF+CABS and the sum of both correlation terms.
   * Standalone callers keep separate forces by default. Total-only weights take precedence. */
  bool combine_correlation_forces{false};
  /** Host linear algebra plan (OpenBLAS / scalar) for CPU contractions & eigensolves. */
  tensor::CpuLinalgPlan linalg_plan{};
};

namespace detail {

/** Solve the DF-UHF reference with the molecular F12 solver controls and JK basis. */
[[nodiscard]] scf::DfUhfStabilitySolveResult solve_f12_df_uhf(
    const core::System& obs_system, const core::System& jk_aux_system,
    const MolecularDfMp2F12Options& options, int cuda_device_id);

}  // namespace detail

/** Complete energy breakdown, optional analytic nuclear forces, and diagnostics of a native
 * DF-MP2-F12/3C(FIX) calculation (closed-shell RHF or open-shell UHF). */
struct MolecularDfMp2F12Result {
  double hf_energy{0.0};
  double cabs_singles_energy{0.0};
  double mp2_ordinary_energy{0.0};
  double f12_correction_energy{0.0};
  double total_energy{0.0};
  bool is_unrestricted{false};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_vir_alpha{0};
  std::size_t n_vir_beta{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::size_t n_obs_ao{0};
  std::size_t scf_iterations{0};
  double cabs_max_residual{0.0};
  std::size_t contraction_work{0};
  /** Analytic Cartesian forces (-dE/dR, Eh/bohr, length 3*natoms) when compute_forces is true. */
  std::vector<double> hf_forces;
  std::vector<double> cabs_singles_forces;
  std::vector<double> mp2_ordinary_forces;
  std::vector<double> f12_correction_forces;
  /** Replaces the two separate correlation vectors only when combine_correlation_forces is set. */
  std::vector<double> mp2_f12_corr_forces;
  std::vector<double> total_forces;
  /** Converged canonical OBS occupied/virtual MO matrix [n_obs_ao, n_occ + n_vir] (alpha for UHF)
   * and OBS overlap [n_obs_ao, n_obs_ao] for same-root subspace continuity checks (#3206). */
  std::vector<double> mo_coefficients_obs;
  /** Converged canonical beta OBS MO matrix [n_obs_ao, n_mo_obs] for UHF (empty for RHF). */
  std::vector<double> mo_coefficients_obs_beta;
  std::vector<double> obs_overlap;
  /** Adaptive auxiliary row tiling and Ozaki-4 CABS cotangent dispatch telemetry (#3531). */
  std::size_t aux_tile_count_jk{1};
  std::size_t aux_tile_count_corr{1};
  bool used_ozaki_cabs_cotangent{false};
  /** Canonical OBS orbital energies `[n_occ + n_vir]` and zero-iteration frontier energies (#3528).
   */
  std::vector<double> orbital_energies_obs;
  double homo_energy{0.0};
  double lumo_energy{0.0};
  /** Spin-resolved HOMO energies for UHF (`has_spin_resolved_homo == true`, #3602 §6). */
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};
  /** Exact UHF expectation value <S^2> and spin contamination <S^2> - S(S+1) (0 for RHF, #3588). */
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;
  /** Number of frozen-core occupied orbitals excluded from MP2/F12 correlation pairs. */
  std::size_t n_frozen_core{0};
  /** Resolved frozen canonical occupied indices (alpha/RHF and UHF beta, #3588 2.2a). */
  std::vector<std::size_t> frozen_occupied_indices;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  /** Measured minimum frozen/active orbital-energy boundary gap in Eh (#3602 §6). */
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  /** Per-active-orbital F12/3C(FIX) energies F_i [n_occ - n_frozen_core] in the active occupied
   * frame (canonical when active_occupied_rotation is empty, summing to f12_correction_energy;
   * semicanonical diagonal-Fock approximation in the rotated frame when active_occupied_rotation
   * is supplied, whose sum may differ from canonical f12_correction_energy under non-degenerate
   * occupied mixing). */
  std::vector<double> orbital_f12_energies;
  /** Weighted nuclear forces -d(sum_i w_i F_i)/dR [3*natoms] when f12_orbital_weight_callback
   * returns non-empty weights and compute_forces is true. */
  std::vector<double> weighted_f12_forces;
  /** Exact cotangent d(sum_i w_i F_i)/dU_loc [n_act, n_act] in the caller's
   * active_occupied_rotation basis for Coupled-Perturbed Localization (CPL) pullback. */
  std::vector<double> bar_active_occupied_rotation;
  /** Maximum entrywise subspace alignment error max_{i,j} |(O^T O - I)_{ij}| when
   * reference_active_occ_mo is provided. */
  double same_root_subspace_error{0.0};
  /** Per-stage executed backends (energy, response/VJP, nuclear force pullback, #3588 2.3). */
  F12ExecutionBackends execution_backends{};
};

/** Resolve sorted active canonical occupied indices in `[0, n_occ_full)` from either an
 * explicit frozen index list or a lowest-energy prefix `n_frozen_core` (#3588).
 *
 * Rejects out-of-range, duplicate, or all-frozen selections (`active.empty()` when `n_occ_full > 0`
 * unless `allow_empty` is true, e.g. a 0-active-beta spin channel with active alpha).
 */
[[nodiscard]] inline std::vector<std::size_t> resolve_active_occupied_indices(
    std::size_t n_occ_full, std::size_t n_frozen_core,
    const std::vector<std::size_t>& explicit_frozen, const char* label, bool allow_empty = false) {
  std::vector<bool> is_frozen(n_occ_full, false);
  if (!explicit_frozen.empty()) {
    if (n_frozen_core != 0 && explicit_frozen.size() != n_frozen_core) {
      throw std::invalid_argument(std::string(label) +
                                  ": frozen_occupied_indices length conflicts with n_frozen_core");
    }
    for (std::size_t idx : explicit_frozen) {
      if (idx >= n_occ_full) {
        throw std::invalid_argument(std::string(label) +
                                    ": frozen_occupied_indices entry out of occupied range");
      }
      if (is_frozen[idx]) {
        throw std::invalid_argument(std::string(label) +
                                    ": duplicate entry in frozen_occupied_indices");
      }
      is_frozen[idx] = true;
    }
  } else {
    if (n_frozen_core > n_occ_full) {
      throw std::invalid_argument(std::string(label) +
                                  ": n_frozen_core exceeds occupied orbital count");
    }
    for (std::size_t i = 0; i < n_frozen_core; ++i) {
      is_frozen[i] = true;
    }
  }
  std::vector<std::size_t> active;
  active.reserve(n_occ_full);
  for (std::size_t i = 0; i < n_occ_full; ++i) {
    if (!is_frozen[i]) active.push_back(i);
  }
  if (!allow_empty && active.empty()) {
    throw std::invalid_argument(std::string(label) +
                                ": frozen-core selection leaves zero active occupied orbitals");
  }
  return active;
}

/** Reject frozen-core selections that split a degenerate or near-degenerate occupied shell.
 *
 * Uses the same 1e-8 Eh boundary tolerance as DF-MP2 in `f12_corrections.cpp` so canonical
 * correlation energies and analytic forces never depend on the arbitrary SCF orbital rotation
 * inside a degenerate occupied shell.
 */
inline void validate_frozen_core_orbital_gap(std::size_t n_occ_full,
                                             const std::vector<std::size_t>& active_occ,
                                             const std::vector<double>& orbital_energies_or_fock,
                                             std::size_t stride, const char* label) {
  if (active_occ.empty() || active_occ.size() >= n_occ_full) return;
  constexpr double kFrozenGapTolerance = 1.0e-8;
  std::vector<bool> is_active(n_occ_full, false);
  for (std::size_t idx : active_occ) {
    if (idx < n_occ_full) is_active[idx] = true;
  }
  auto eps = [&](std::size_t idx) {
    return stride == 1 ? orbital_energies_or_fock[idx]
                       : orbital_energies_or_fock[idx * stride + idx];
  };
  for (std::size_t f = 0; f < n_occ_full; ++f) {
    if (is_active[f]) continue;
    const double ef = eps(f);
    for (std::size_t a : active_occ) {
      const double gap = eps(a) - ef;
      if (!std::isfinite(gap) || std::abs(gap) <= kFrozenGapTolerance) {
        throw std::invalid_argument(
            std::string(label) +
            ": frozen-core boundary splits degenerate or near-degenerate occupied orbitals; "
            "freeze or activate the entire degenerate shell");
      }
    }
  }
}

/** Resolved active and frozen canonical occupied indices for one spin channel (#3588 2.2a). */
struct ResolvedMolecularOccupiedSpace {
  std::vector<std::size_t> active_indices;
  std::vector<std::size_t> frozen_indices;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
};

/** Resolve active and frozen occupied canonical indices from explicit indices, a policy
 * (optionally via Löwdin shell-character selection), or a lowest-energy prefix, while enforcing
 * the configured frozen-core boundary shell-gap guard (#3588 2.2a). */
[[nodiscard]] inline ResolvedMolecularOccupiedSpace resolve_molecular_occupied_space_cpu(
    const core::System& obs_system, std::span<const double> overlap,
    std::span<const double> mo_coefficients, std::span<const double> orbital_energies,
    std::size_t n_occ_full, std::size_t n_frozen_core,
    const std::vector<std::size_t>& explicit_frozen,
    const std::optional<F12FrozenCorePolicy>& policy, bool use_shell_char, double min_gap_eh,
    const tensor::CpuLinalgPlan& plan, const char* label, bool allow_empty = false,
    const char* spin_label = nullptr) {
  ResolvedMolecularOccupiedSpace out;
  if (!explicit_frozen.empty()) {
    out.active_indices = resolve_active_occupied_indices(n_occ_full, n_frozen_core, explicit_frozen,
                                                         label, allow_empty);
    out.frozen_indices = explicit_frozen;
    std::sort(out.frozen_indices.begin(), out.frozen_indices.end());
    if (min_gap_eh > 0.0 && !out.frozen_indices.empty() && !orbital_energies.empty()) {
      bool is_prefix = true;
      for (std::size_t k = 0; k < out.frozen_indices.size(); ++k) {
        if (out.frozen_indices[k] != k) is_prefix = false;
      }
      if (is_prefix) {
        (void)check_frozen_core_shell_gap_cpu(orbital_energies, out.frozen_indices.size(),
                                              n_occ_full, min_gap_eh, true, spin_label);
      } else {
        for (std::size_t f : out.frozen_indices) {
          for (std::size_t a : out.active_indices) {
            const double gap = std::abs(orbital_energies[a] - orbital_energies[f]);
            if (!std::isfinite(gap) || gap < min_gap_eh) {
              throw std::invalid_argument(
                  std::string(label) +
                  ": explicit frozen-core selection splits a near-degenerate shell");
            }
          }
        }
      }
    }
    if (const auto gap =
            measure_frozen_core_boundary_gap_eh(orbital_energies, n_occ_full, out.frozen_indices);
        gap.has_value()) {
      out.has_boundary_shell_gap = true;
      out.boundary_shell_gap_eh = *gap;
    }
    return out;
  }
  if (policy.has_value()) {
    if (use_shell_char) {
      const auto sel = select_frozen_core_orbitals_cpu(obs_system, overlap, mo_coefficients,
                                                       orbital_energies, n_occ_full, *policy,
                                                       min_gap_eh, plan, spin_label, allow_empty);
      out.frozen_indices = sel.frozen_indices;
      out.active_indices = sel.active_indices;
      if (!allow_empty && out.active_indices.empty()) {
        throw std::invalid_argument(std::string(label) +
                                    ": frozen-core selection leaves zero active occupied orbitals");
      }
      if (const auto gap =
              measure_frozen_core_boundary_gap_eh(orbital_energies, n_occ_full, out.frozen_indices);
          gap.has_value()) {
        out.has_boundary_shell_gap = true;
        out.boundary_shell_gap_eh = *gap;
      }
      return out;
    }
    n_frozen_core = f12_frozen_core_orbitals_for_system(obs_system, *policy);
  }
  out.active_indices = resolve_active_occupied_indices(n_occ_full, n_frozen_core, explicit_frozen,
                                                       label, allow_empty);
  out.frozen_indices.resize(n_frozen_core);
  for (std::size_t i = 0; i < n_frozen_core; ++i) out.frozen_indices[i] = i;
  if (n_frozen_core > 0 && min_gap_eh > 0.0 && !orbital_energies.empty()) {
    (void)check_frozen_core_shell_gap_cpu(orbital_energies, n_frozen_core, n_occ_full, min_gap_eh,
                                          true, spin_label);
  }
  if (const auto gap =
          measure_frozen_core_boundary_gap_eh(orbital_energies, n_occ_full, out.frozen_indices);
      gap.has_value()) {
    out.has_boundary_shell_gap = true;
    out.boundary_shell_gap_eh = *gap;
  }
  return out;
}

/** Prepared MO-basis molecular F12 state shared by CPU and CUDA execution paths.
 *
 * All arrays are row-major FP64 in the orthonormal extended RI frame
 * `[occ | vir | cabs]` (size `n_ri = n_occ + n_vir + n_cabs`):
 * - `hcore_ri`: `[n_ri, n_ri]`
 * - `raw_coulomb_all`: `[n_aux_jk, n_ri, n_ri]` (JK auxiliary basis)
 * - `fit_occ`: `[n_aux_jk, n_occ, n_ri]` (JK auxiliary basis, for `extended_df_fock`)
 * - `fit_by_occ[i]` and `raw_*_by_occ[i]`: `[n_aux, n_ri]` per occupied orbital `i`
 *   (correlation auxiliary basis)
 * - `metric_*`: `[n_aux, n_aux]` (correlation auxiliary basis)
 */
struct PreparedMolecularF12State {
  double hf_energy{0.0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_cabs{0};
  std::size_t n_ri{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::size_t n_obs_ao{0};
  std::size_t scf_iterations{0};
  std::size_t aux_tile_count_jk{1};
  std::size_t aux_tile_count_corr{1};
  bool used_inverse_cholesky_whitening{false};
  bool corr_used_inverse_cholesky{false};
  double jk_metric_condition_number{1.0};
  double corr_metric_condition_number{1.0};
  [[nodiscard]] bool needs_compensated_corr_pairs() const noexcept {
    return corr_used_inverse_cholesky || corr_metric_condition_number > 1.0e7;
  }

  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  std::vector<double> orbital_energies_obs;
  double homo_energy{0.0};
  double lumo_energy{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;

  std::vector<double> hcore_ri;
  std::vector<double> fock_ri;
  std::vector<double> exchange_ri;
  std::vector<double> raw_coulomb_all;
  std::vector<double> fit_occ;

  std::vector<std::vector<double>> fit_by_occ;
  std::vector<std::vector<double>> raw_coulomb_by_occ;
  std::vector<std::vector<double>> raw_f12_by_occ;
  std::vector<std::vector<double>> raw_f12_squared_by_occ;
  std::vector<std::vector<double>> raw_f12_over_coulomb_by_occ;
  std::vector<std::vector<double>> raw_double_commutator_by_occ;

  std::vector<double> metric_f12;
  std::vector<double> metric_f12_squared;
  std::vector<double> metric_f12_over_coulomb;
  std::vector<double> metric_double_commutator;
};

/** Return true when a full-rank CABS overlap cotangent exceeds the frame column norm
 * (`col_norm_threshold`) or OBS overlap condition number (`cond_threshold`) gates and
 * requires compensated Ozaki-4 / double-double arithmetic (#3531).
 */
[[nodiscard]] bool cabs_overlap_cotangent_needs_ozaki_cpu(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_ri_ao,
    std::span<const double> cabs_frame, std::size_t n_cabs,
    double col_norm_threshold = kOzakiCabsFrameColNormThreshold,
    double cond_threshold = kOzakiCabsOverlapCondThreshold, const tensor::CpuLinalgPlan& plan = {});

/** Compute the full-rank CABS overlap cotangent `bar_S = -sym(O bar_C C^T) - 0.5 C sym(C^T bar_C)
 * C^T` with condition-gated dispatch between fast FP64 BLAS and compensated Ozaki-4 double-double
 * (#3531).
 */
[[nodiscard]] std::vector<double> compute_full_rank_cabs_overlap_cotangent_cpu(
    std::span<const double> overlap_ri, std::size_t n_obs_ao, std::size_t n_ri_ao,
    std::span<const double> cabs_frame, std::span<const double> cabs_frame_bar, std::size_t n_cabs,
    double col_norm_threshold = kOzakiCabsFrameColNormThreshold,
    double cond_threshold = kOzakiCabsOverlapCondThreshold, bool* used_ozaki_out = nullptr,
    const tensor::CpuLinalgPlan& plan = {});

/** Validate symmetry and canonical OBS reproduction of the extended DF Fock matrix (#3528).
 *
 * Uses a scale-aware tolerance `fock_tol = 2e-8 + 2e-10 * max(1, max|eps_obs|)` for overall
 * symmetry and high-virtual entries while keeping a tight `2e-8` bound on occupied-row
 * entries (`occ_error <= 2e-8`). Symmetrizes `fock_ri` in place when valid; throws on
 * non-finite values, asymmetry, or OBS canonical mismatch.
 */
void validate_and_symmetrize_extended_df_fock_cpu(std::span<double> fock_ri, std::size_t n_ri,
                                                  std::size_t n_occ,
                                                  std::span<const double> obs_orbital_energies,
                                                  double jk_metric_condition_number = 1.0);

struct MolecularF12RiCotangents;

namespace detail {
void eval_rhf_mp2_f12_pairs_dd_cuda(
    int cuda_device_id, const PreparedMolecularF12State& state, const std::vector<double>& fock_ri,
    const std::vector<double>& exchange_ri, const std::vector<std::size_t>& active_occ,
    bool compute_forces, double& mp2_energy_out, double& f12_energy_out,
    std::vector<double>& orbital_f12_energies_out, MolecularF12RiCotangents* mp2_cot,
    MolecularF12RiCotangents* f12_cot, const tensor::CpuLinalgPlan& plan, std::size_t& total_work);
}  // namespace detail

/** Prepare the closed-shell DF-RHF reference, CABS+ frame, and MO-transformed F12 DF tensors. */
[[nodiscard]] PreparedMolecularF12State prepare_molecular_df_mp2_f12(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfMp2F12Options& options = {});

/** Closed-shell RI-MO and OBS correlation DF cotangent bundle pulled back to Cartesian nuclear
 * forces (-dE/dR) through extended DF Fock VJP, CABS+ frame derivatives, and RHF CPHF (#3530). */
struct MolecularF12RiCotangents {
  std::vector<double> bar_fock;               // [n_ri, n_ri]
  std::vector<double> bar_exchange;           // [n_ri, n_ri]
  std::vector<double> bar_fit_corr;           // [n_aux, n_occ, n_ri]
  std::vector<double> bar_raw_coul_corr;      // [n_aux, n_occ, n_ri]
  std::vector<double> bar_raw_f12;            // [n_aux, n_occ, n_ri]
  std::vector<double> bar_raw_f12_sq;         // [n_aux, n_occ, n_ri]
  std::vector<double> bar_raw_f12_over_r;     // [n_aux, n_occ, n_ri]
  std::vector<double> bar_raw_comm;           // [n_aux, n_occ, n_ri]
  std::vector<double> bar_metric_f12;         // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_sq;      // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_over_r;  // [n_aux, n_aux]
  std::vector<double> bar_metric_comm;        // [n_aux, n_aux]
  /** Optional full-OBS correlation DF cotangents for CCSD / (T) / V_sp [n_aux, n_mo, n_mo]. */
  std::vector<double> bar_b_mo_corr;
  std::vector<double> bar_fit_coul_obs;
  std::vector<double> bar_raw_coul_obs;
  /** Optional extra cotangents for pair-local F12/CCSD-F12b domain, metric, CABS+, and CPL
   * pullbacks (#3605 §6.6-§6.7). Leave empty when unused. */
  std::vector<double> bar_metric_corr_extra;  // [n_aux, n_aux]
  std::vector<double> bar_c_ri_extra;         // [n_ri_ao, n_ri]
  std::vector<double> bar_s_ri_ao_extra;      // [n_ri_ao, n_ri_ao]
  std::vector<double> bar_c_obs_extra;        // [n_obs_ao, n_mo_obs]
  std::vector<double> bar_s_obs_ao_extra;     // [n_obs_ao, n_obs_ao]
  std::vector<double> bar_3c_obs_ao_extra;    // [n_obs_ao, n_obs_ao, n_aux]

  MolecularF12RiCotangents() = default;
  MolecularF12RiCotangents(std::size_t n_occ, std::size_t n_ri, std::size_t n_aux)
      : bar_fock(n_ri * n_ri, 0.0),
        bar_exchange(n_ri * n_ri, 0.0),
        bar_fit_corr(n_aux * n_occ * n_ri, 0.0),
        bar_raw_coul_corr(n_aux * n_occ * n_ri, 0.0),
        bar_raw_f12(n_aux * n_occ * n_ri, 0.0),
        bar_raw_f12_sq(n_aux * n_occ * n_ri, 0.0),
        bar_raw_f12_over_r(n_aux * n_occ * n_ri, 0.0),
        bar_raw_comm(n_aux * n_occ * n_ri, 0.0),
        bar_metric_f12(n_aux * n_aux, 0.0),
        bar_metric_f12_sq(n_aux * n_aux, 0.0),
        bar_metric_f12_over_r(n_aux * n_aux, 0.0),
        bar_metric_comm(n_aux * n_aux, 0.0) {}
};

inline void axpy_ri_cotangents(MolecularF12RiCotangents& dst, double alpha,
                               const MolecularF12RiCotangents& src) {
  if (alpha == 0.0) return;
  auto add_vec = [alpha](std::vector<double>& y, const std::vector<double>& x, const char* field) {
    if (x.empty()) return;
    if (y.empty()) {
      y.assign(x.size(), 0.0);
    } else if (y.size() != x.size()) {
      throw std::invalid_argument(std::string("axpy_ri_cotangents size mismatch for ") + field +
                                  ": dst=" + std::to_string(y.size()) +
                                  " src=" + std::to_string(x.size()));
    }
    for (std::size_t i = 0; i < x.size(); ++i) y[i] += alpha * x[i];
  };
  add_vec(dst.bar_fock, src.bar_fock, "bar_fock");
  add_vec(dst.bar_exchange, src.bar_exchange, "bar_exchange");
  add_vec(dst.bar_fit_corr, src.bar_fit_corr, "bar_fit_corr");
  add_vec(dst.bar_raw_coul_corr, src.bar_raw_coul_corr, "bar_raw_coul_corr");
  add_vec(dst.bar_raw_f12, src.bar_raw_f12, "bar_raw_f12");
  add_vec(dst.bar_raw_f12_sq, src.bar_raw_f12_sq, "bar_raw_f12_sq");
  add_vec(dst.bar_raw_f12_over_r, src.bar_raw_f12_over_r, "bar_raw_f12_over_r");
  add_vec(dst.bar_raw_comm, src.bar_raw_comm, "bar_raw_comm");
  add_vec(dst.bar_metric_f12, src.bar_metric_f12, "bar_metric_f12");
  add_vec(dst.bar_metric_f12_sq, src.bar_metric_f12_sq, "bar_metric_f12_sq");
  add_vec(dst.bar_metric_f12_over_r, src.bar_metric_f12_over_r, "bar_metric_f12_over_r");
  add_vec(dst.bar_metric_comm, src.bar_metric_comm, "bar_metric_comm");
  add_vec(dst.bar_b_mo_corr, src.bar_b_mo_corr, "bar_b_mo_corr");
  add_vec(dst.bar_fit_coul_obs, src.bar_fit_coul_obs, "bar_fit_coul_obs");
  add_vec(dst.bar_raw_coul_obs, src.bar_raw_coul_obs, "bar_raw_coul_obs");
  add_vec(dst.bar_metric_corr_extra, src.bar_metric_corr_extra, "bar_metric_corr_extra");
  add_vec(dst.bar_c_ri_extra, src.bar_c_ri_extra, "bar_c_ri_extra");
  add_vec(dst.bar_s_ri_ao_extra, src.bar_s_ri_ao_extra, "bar_s_ri_ao_extra");
  add_vec(dst.bar_c_obs_extra, src.bar_c_obs_extra, "bar_c_obs_extra");
  add_vec(dst.bar_s_obs_ao_extra, src.bar_s_obs_ao_extra, "bar_s_obs_ao_extra");
}

inline void scale_ri_cotangents(MolecularF12RiCotangents& dst, double alpha) {
  auto scale_vec = [alpha](std::vector<double>& y) {
    if (alpha == 1.0) return;
    for (double& v : y) v *= alpha;
  };
  scale_vec(dst.bar_fock);
  scale_vec(dst.bar_exchange);
  scale_vec(dst.bar_fit_corr);
  scale_vec(dst.bar_raw_coul_corr);
  scale_vec(dst.bar_raw_f12);
  scale_vec(dst.bar_raw_f12_sq);
  scale_vec(dst.bar_raw_f12_over_r);
  scale_vec(dst.bar_raw_comm);
  scale_vec(dst.bar_metric_f12);
  scale_vec(dst.bar_metric_f12_sq);
  scale_vec(dst.bar_metric_f12_over_r);
  scale_vec(dst.bar_metric_comm);
  scale_vec(dst.bar_b_mo_corr);
  scale_vec(dst.bar_fit_coul_obs);
  scale_vec(dst.bar_raw_coul_obs);
  scale_vec(dst.bar_metric_corr_extra);
  scale_vec(dst.bar_c_ri_extra);
  scale_vec(dst.bar_s_ri_ao_extra);
  scale_vec(dst.bar_c_obs_extra);
  scale_vec(dst.bar_s_obs_ao_extra);
}

inline bool is_zero_ri_cotangents(const MolecularF12RiCotangents& c) noexcept {
  auto is_zero = [](const std::vector<double>& v) noexcept {
    for (double x : v) {
      if (x != 0.0) return false;
    }
    return true;
  };
  return is_zero(c.bar_fock) && is_zero(c.bar_exchange) && is_zero(c.bar_fit_corr) &&
         is_zero(c.bar_raw_coul_corr) && is_zero(c.bar_raw_f12) && is_zero(c.bar_raw_f12_sq) &&
         is_zero(c.bar_raw_f12_over_r) && is_zero(c.bar_raw_comm) && is_zero(c.bar_metric_f12) &&
         is_zero(c.bar_metric_f12_sq) && is_zero(c.bar_metric_f12_over_r) &&
         is_zero(c.bar_metric_comm) && is_zero(c.bar_b_mo_corr) && is_zero(c.bar_fit_coul_obs) &&
         is_zero(c.bar_raw_coul_obs) && is_zero(c.bar_metric_corr_extra) &&
         is_zero(c.bar_c_ri_extra) && is_zero(c.bar_s_ri_ao_extra) && is_zero(c.bar_c_obs_extra) &&
         is_zero(c.bar_s_obs_ao_extra);
}

namespace detail {
struct FullMolecularF12Bundle;
struct FullMolecularUhfF12Bundle;
}  // namespace detail

#if GENERATIVEQC_HAS_CUDA
namespace cuda_ops {
struct MolF12CudaContext;
}  // namespace cuda_ops
#endif

/** Reusable closed-shell RHF F12 preparation and exact nuclear-force pullback session (#3530).
 *
 * Allows downstream correlated owners (`f12_ccsd.cpp`) to reuse the identical DF-RHF reference,
 * CABS+ frame, correlation OBS DF factors, and exact weighted-derivative / CPHF pullback engine
 * without re-solving SCF or re-building AO integrals.
 */
class MolecularF12ForceSession {
 public:
  [[nodiscard]] static MolecularF12ForceSession prepare(
      const core::System& obs_system, const core::System& cabs_system,
      const core::System& df_aux_system, bool with_derivatives,
      const MolecularDfMp2F12Options& options = {}, bool build_obs_corr_df = true,
      bool retain_local_f12_domain_data = false, int cuda_device_id = -1,
      bool retain_obs_three_center_corr = false);

  [[nodiscard]] const PreparedMolecularF12State& state() const;
  [[nodiscard]] std::size_t ncoord() const noexcept;
  [[nodiscard]] std::size_t n_ri_ao() const noexcept;
  [[nodiscard]] std::size_t n_cabs_ao() const noexcept;
  [[nodiscard]] const std::vector<double>& c_ri() const;
  [[nodiscard]] const std::vector<double>& s_ri() const;
  [[nodiscard]] const std::vector<double>& corr_coulomb_metric() const;
  [[nodiscard]] const std::vector<double>& corr_coulomb_metric_whitener() const;
  [[nodiscard]] std::size_t corr_coulomb_metric_rank() const noexcept;
  [[nodiscard]] const std::vector<double>& raw_coul_obs() const;
  [[nodiscard]] const std::vector<double>& obs_three_center_corr() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs() const;
  [[nodiscard]] std::vector<double> hf_forces() const;
  [[nodiscard]] std::vector<double> pullback_forces(const MolecularF12RiCotangents& cot,
                                                    std::size_t& work_acc,
                                                    bool* used_ozaki_out = nullptr) const;
#if GENERATIVEQC_HAS_CUDA
  [[nodiscard]] cuda_ops::MolF12CudaContext* cuda_context() const noexcept;
#endif
  // Scalar contractions invariant to rotations within the retained CABS.
  [[nodiscard]] std::vector<double> pullback_subspace_forces(const MolecularF12RiCotangents& cot,
                                                             std::size_t& work_acc,
                                                             bool* used_ozaki_out = nullptr) const;

 private:
  explicit MolecularF12ForceSession(std::shared_ptr<detail::FullMolecularF12Bundle> impl);
  std::shared_ptr<detail::FullMolecularF12Bundle> impl_;
};

/** Prepared spin-resolved open-shell UHF MO-basis molecular F12 state (#3530). */
struct PreparedMolecularUhfF12State {
  double hf_energy{0.0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_vir_alpha{0};
  std::size_t n_vir_beta{0};
  std::size_t n_mo_obs{0};
  std::size_t n_cabs{0};
  std::size_t n_ri{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::size_t n_obs_ao{0};
  std::size_t scf_iterations{0};
  std::size_t aux_tile_count_jk{1};
  std::size_t aux_tile_count_corr{1};
  bool used_inverse_cholesky_whitening{false};
  bool corr_used_inverse_cholesky{false};
  double corr_metric_condition_number{1.0};
  [[nodiscard]] bool needs_compensated_corr_pairs() const noexcept {
    return corr_used_inverse_cholesky || corr_metric_condition_number > 1.0e7;
  }
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::vector<double> orbital_energies_obs_alpha;
  std::vector<double> orbital_energies_obs_beta;

  std::vector<double> mo_coefficients_obs_alpha;  // [n_obs_ao, n_mo_obs]
  std::vector<double> mo_coefficients_obs_beta;   // [n_obs_ao, n_mo_obs]
  std::vector<double> obs_overlap;                // [n_obs_ao, n_obs_ao]
  std::vector<double> cross_overlap_ri;           // [n_ri, n_ri] = C_ri_alpha^T S_ri C_ri_beta

  std::vector<double> hcore_ri_alpha;         // [n_ri, n_ri]
  std::vector<double> hcore_ri_beta;          // [n_ri, n_ri]
  std::vector<double> fock_ri_alpha;          // [n_ri, n_ri]
  std::vector<double> fock_ri_beta;           // [n_ri, n_ri]
  std::vector<double> exchange_ri_alpha;      // [n_ri, n_ri]
  std::vector<double> exchange_ri_beta;       // [n_ri, n_ri]
  std::vector<double> raw_coulomb_all_alpha;  // [n_aux_jk, n_ri, n_ri]
  std::vector<double> raw_coulomb_all_beta;   // [n_aux_jk, n_ri, n_ri]
  std::vector<double> fit_occ_alpha;          // [n_aux_jk, n_occ_alpha, n_ri]
  std::vector<double> fit_occ_beta;           // [n_aux_jk, n_occ_beta, n_ri]

  std::vector<std::vector<double>> fit_by_occ_alpha;
  std::vector<std::vector<double>> raw_coulomb_by_occ_alpha;
  std::vector<std::vector<double>> raw_f12_by_occ_alpha;
  std::vector<std::vector<double>> raw_f12_squared_by_occ_alpha;
  std::vector<std::vector<double>> raw_f12_over_coulomb_by_occ_alpha;
  std::vector<std::vector<double>> raw_double_commutator_by_occ_alpha;

  std::vector<std::vector<double>> fit_by_occ_beta;
  std::vector<std::vector<double>> raw_coulomb_by_occ_beta;
  std::vector<std::vector<double>> raw_f12_by_occ_beta;
  std::vector<std::vector<double>> raw_f12_squared_by_occ_beta;
  std::vector<std::vector<double>> raw_f12_over_coulomb_by_occ_beta;
  std::vector<std::vector<double>> raw_double_commutator_by_occ_beta;

  std::vector<double> metric_f12;
  std::vector<double> metric_f12_squared;
  std::vector<double> metric_f12_over_coulomb;
  std::vector<double> metric_double_commutator;
};

/** Spin-resolved UHF RI-MO and OBS correlation DF cotangent bundle pulled back to Cartesian
 * nuclear forces (-dE/dR) through UHF extended Fock, CABS+, and coupled UHF CPHF (#3530). */
struct MolecularF12UhfRiCotangents {
  std::vector<double> bar_fock_alpha;            // [n_ri, n_ri]
  std::vector<double> bar_fock_beta;             // [n_ri, n_ri]
  std::vector<double> bar_exchange_alpha;        // [n_ri, n_ri]
  std::vector<double> bar_exchange_beta;         // [n_ri, n_ri]
  std::vector<double> bar_cross_overlap;         // [n_ri, n_ri]
  std::vector<double> bar_fit_corr_alpha;        // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_raw_coul_corr_alpha;   // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_raw_f12_alpha;         // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_raw_f12_sq_alpha;      // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_raw_f12_over_r_alpha;  // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_raw_comm_alpha;        // [n_aux, n_occ_alpha, n_ri]
  std::vector<double> bar_fit_corr_beta;         // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_raw_coul_corr_beta;    // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_raw_f12_beta;          // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_raw_f12_sq_beta;       // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_raw_f12_over_r_beta;   // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_raw_comm_beta;         // [n_aux, n_occ_beta, n_ri]
  std::vector<double> bar_metric_f12;            // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_sq;         // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_over_r;     // [n_aux, n_aux]
  std::vector<double> bar_metric_comm;           // [n_aux, n_aux]
  /** Optional full-OBS correlation DF cotangents for UCCSD / (T) / V_sp [n_aux, n_mo, n_mo]. */
  std::vector<double> bar_b_mo_corr_alpha;
  std::vector<double> bar_fit_coul_obs_alpha;
  std::vector<double> bar_raw_coul_obs_alpha;
  std::vector<double> bar_b_mo_corr_beta;
  std::vector<double> bar_fit_coul_obs_beta;
  std::vector<double> bar_raw_coul_obs_beta;
  /** Optional extra cotangents for UHF pair-local F12/UCCSD-F12b domain, metric, CABS+, and CPL
   * pullbacks (#3621 §2c). Leave empty when unused. */
  std::vector<double> bar_metric_corr_extra;  // [n_aux, n_aux]
  std::vector<double> bar_c_ri_alpha_extra;   // [n_ri_ao, n_ri]
  std::vector<double> bar_c_ri_beta_extra;    // [n_ri_ao, n_ri]
  std::vector<double> bar_s_ri_ao_extra;      // [n_ri_ao, n_ri_ao]
  std::vector<double> bar_c_obs_alpha_extra;  // [n_obs_ao, n_mo_obs]
  std::vector<double> bar_c_obs_beta_extra;   // [n_obs_ao, n_mo_obs]
  std::vector<double> bar_s_obs_ao_extra;     // [n_obs_ao, n_obs_ao]

  MolecularF12UhfRiCotangents() = default;
  MolecularF12UhfRiCotangents(std::size_t n_occ_alpha, std::size_t n_occ_beta, std::size_t n_ri,
                              std::size_t n_aux)
      : bar_fock_alpha(n_ri * n_ri, 0.0),
        bar_fock_beta(n_ri * n_ri, 0.0),
        bar_exchange_alpha(n_ri * n_ri, 0.0),
        bar_exchange_beta(n_ri * n_ri, 0.0),
        bar_cross_overlap(n_ri * n_ri, 0.0),
        bar_fit_corr_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_raw_coul_corr_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_raw_f12_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_raw_f12_sq_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_raw_f12_over_r_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_raw_comm_alpha(n_aux * n_occ_alpha * n_ri, 0.0),
        bar_fit_corr_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_raw_coul_corr_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_raw_f12_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_raw_f12_sq_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_raw_f12_over_r_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_raw_comm_beta(n_aux * n_occ_beta * n_ri, 0.0),
        bar_metric_f12(n_aux * n_aux, 0.0),
        bar_metric_f12_sq(n_aux * n_aux, 0.0),
        bar_metric_f12_over_r(n_aux * n_aux, 0.0),
        bar_metric_comm(n_aux * n_aux, 0.0) {}
};

inline void axpy_uhf_ri_cotangents(MolecularF12UhfRiCotangents& dst, double alpha,
                                   const MolecularF12UhfRiCotangents& src) {
  if (alpha == 0.0) return;
  auto add_vec = [alpha](std::vector<double>& y, const std::vector<double>& x, const char* field) {
    if (x.empty()) return;
    if (y.empty()) {
      y.assign(x.size(), 0.0);
    } else if (y.size() != x.size()) {
      throw std::invalid_argument(std::string("axpy_uhf_ri_cotangents size mismatch for ") + field +
                                  ": dst=" + std::to_string(y.size()) +
                                  " src=" + std::to_string(x.size()));
    }
    for (std::size_t i = 0; i < x.size(); ++i) y[i] += alpha * x[i];
  };
  add_vec(dst.bar_fock_alpha, src.bar_fock_alpha, "bar_fock_alpha");
  add_vec(dst.bar_fock_beta, src.bar_fock_beta, "bar_fock_beta");
  add_vec(dst.bar_exchange_alpha, src.bar_exchange_alpha, "bar_exchange_alpha");
  add_vec(dst.bar_exchange_beta, src.bar_exchange_beta, "bar_exchange_beta");
  add_vec(dst.bar_cross_overlap, src.bar_cross_overlap, "bar_cross_overlap");
  add_vec(dst.bar_fit_corr_alpha, src.bar_fit_corr_alpha, "bar_fit_corr_alpha");
  add_vec(dst.bar_raw_coul_corr_alpha, src.bar_raw_coul_corr_alpha, "bar_raw_coul_corr_alpha");
  add_vec(dst.bar_raw_f12_alpha, src.bar_raw_f12_alpha, "bar_raw_f12_alpha");
  add_vec(dst.bar_raw_f12_sq_alpha, src.bar_raw_f12_sq_alpha, "bar_raw_f12_sq_alpha");
  add_vec(dst.bar_raw_f12_over_r_alpha, src.bar_raw_f12_over_r_alpha, "bar_raw_f12_over_r_alpha");
  add_vec(dst.bar_raw_comm_alpha, src.bar_raw_comm_alpha, "bar_raw_comm_alpha");
  add_vec(dst.bar_fit_corr_beta, src.bar_fit_corr_beta, "bar_fit_corr_beta");
  add_vec(dst.bar_raw_coul_corr_beta, src.bar_raw_coul_corr_beta, "bar_raw_coul_corr_beta");
  add_vec(dst.bar_raw_f12_beta, src.bar_raw_f12_beta, "bar_raw_f12_beta");
  add_vec(dst.bar_raw_f12_sq_beta, src.bar_raw_f12_sq_beta, "bar_raw_f12_sq_beta");
  add_vec(dst.bar_raw_f12_over_r_beta, src.bar_raw_f12_over_r_beta, "bar_raw_f12_over_r_beta");
  add_vec(dst.bar_raw_comm_beta, src.bar_raw_comm_beta, "bar_raw_comm_beta");
  add_vec(dst.bar_metric_f12, src.bar_metric_f12, "bar_metric_f12");
  add_vec(dst.bar_metric_f12_sq, src.bar_metric_f12_sq, "bar_metric_f12_sq");
  add_vec(dst.bar_metric_f12_over_r, src.bar_metric_f12_over_r, "bar_metric_f12_over_r");
  add_vec(dst.bar_metric_comm, src.bar_metric_comm, "bar_metric_comm");
  add_vec(dst.bar_b_mo_corr_alpha, src.bar_b_mo_corr_alpha, "bar_b_mo_corr_alpha");
  add_vec(dst.bar_fit_coul_obs_alpha, src.bar_fit_coul_obs_alpha, "bar_fit_coul_obs_alpha");
  add_vec(dst.bar_raw_coul_obs_alpha, src.bar_raw_coul_obs_alpha, "bar_raw_coul_obs_alpha");
  add_vec(dst.bar_b_mo_corr_beta, src.bar_b_mo_corr_beta, "bar_b_mo_corr_beta");
  add_vec(dst.bar_fit_coul_obs_beta, src.bar_fit_coul_obs_beta, "bar_fit_coul_obs_beta");
  add_vec(dst.bar_raw_coul_obs_beta, src.bar_raw_coul_obs_beta, "bar_raw_coul_obs_beta");
}

namespace detail {

// The ordinary and explicit terms have the same CBS weight *within this slot*.
// Sum their adjoints before the linear response solve. Keep HF and CABS out
// of this sum so the caller can apply an independent reference weight.
template <class Cotangent, class Axpy, class Pullback>
void finish_mp2_force_components(MolecularDfMp2F12Result& result, std::size_t ncoord, bool combine,
                                 std::optional<Cotangent>& ordinary,
                                 std::optional<Cotangent>& correction, Axpy add,
                                 Pullback pullback) {
  if (combine) {
    add(*correction, 1.0, *ordinary);
    ordinary.reset();
    result.mp2_f12_corr_forces = pullback(*correction);
  } else {
    result.mp2_ordinary_forces = pullback(*ordinary);
    result.f12_correction_forces = pullback(*correction);
  }
  result.total_forces.resize(ncoord);
  for (std::size_t c = 0; c < ncoord; ++c) {
    const double reference = result.hf_forces[c] + result.cabs_singles_forces[c];
    result.total_forces[c] =
        combine ? reference + result.mp2_f12_corr_forces[c]
                : reference + result.mp2_ordinary_forces[c] + result.f12_correction_forces[c];
  }
}

}  // namespace detail

inline void scale_uhf_ri_cotangents(MolecularF12UhfRiCotangents& dst, double alpha) {
  auto scale_vec = [alpha](std::vector<double>& y) {
    if (alpha == 1.0) return;
    for (double& v : y) v *= alpha;
  };
  scale_vec(dst.bar_fock_alpha);
  scale_vec(dst.bar_fock_beta);
  scale_vec(dst.bar_exchange_alpha);
  scale_vec(dst.bar_exchange_beta);
  scale_vec(dst.bar_cross_overlap);
  scale_vec(dst.bar_fit_corr_alpha);
  scale_vec(dst.bar_raw_coul_corr_alpha);
  scale_vec(dst.bar_raw_f12_alpha);
  scale_vec(dst.bar_raw_f12_sq_alpha);
  scale_vec(dst.bar_raw_f12_over_r_alpha);
  scale_vec(dst.bar_raw_comm_alpha);
  scale_vec(dst.bar_fit_corr_beta);
  scale_vec(dst.bar_raw_coul_corr_beta);
  scale_vec(dst.bar_raw_f12_beta);
  scale_vec(dst.bar_raw_f12_sq_beta);
  scale_vec(dst.bar_raw_f12_over_r_beta);
  scale_vec(dst.bar_raw_comm_beta);
  scale_vec(dst.bar_metric_f12);
  scale_vec(dst.bar_metric_f12_sq);
  scale_vec(dst.bar_metric_f12_over_r);
  scale_vec(dst.bar_metric_comm);
  scale_vec(dst.bar_b_mo_corr_alpha);
  scale_vec(dst.bar_fit_coul_obs_alpha);
  scale_vec(dst.bar_raw_coul_obs_alpha);
  scale_vec(dst.bar_b_mo_corr_beta);
  scale_vec(dst.bar_fit_coul_obs_beta);
  scale_vec(dst.bar_raw_coul_obs_beta);
}

inline bool is_zero_uhf_ri_cotangents(const MolecularF12UhfRiCotangents& c) noexcept {
  auto is_zero = [](const std::vector<double>& v) noexcept {
    for (double x : v) {
      if (x != 0.0) return false;
    }
    return true;
  };
  return is_zero(c.bar_fock_alpha) && is_zero(c.bar_fock_beta) && is_zero(c.bar_exchange_alpha) &&
         is_zero(c.bar_exchange_beta) && is_zero(c.bar_cross_overlap) &&
         is_zero(c.bar_fit_corr_alpha) && is_zero(c.bar_raw_coul_corr_alpha) &&
         is_zero(c.bar_raw_f12_alpha) && is_zero(c.bar_raw_f12_sq_alpha) &&
         is_zero(c.bar_raw_f12_over_r_alpha) && is_zero(c.bar_raw_comm_alpha) &&
         is_zero(c.bar_fit_corr_beta) && is_zero(c.bar_raw_coul_corr_beta) &&
         is_zero(c.bar_raw_f12_beta) && is_zero(c.bar_raw_f12_sq_beta) &&
         is_zero(c.bar_raw_f12_over_r_beta) && is_zero(c.bar_raw_comm_beta) &&
         is_zero(c.bar_metric_f12) && is_zero(c.bar_metric_f12_sq) &&
         is_zero(c.bar_metric_f12_over_r) && is_zero(c.bar_metric_comm) &&
         is_zero(c.bar_b_mo_corr_alpha) && is_zero(c.bar_fit_coul_obs_alpha) &&
         is_zero(c.bar_raw_coul_obs_alpha) && is_zero(c.bar_b_mo_corr_beta) &&
         is_zero(c.bar_fit_coul_obs_beta) && is_zero(c.bar_raw_coul_obs_beta);
}

/** Reusable open-shell UHF F12 preparation and exact nuclear-force pullback session (#3530). */
class MolecularUhfF12ForceSession {
 public:
  [[nodiscard]] static MolecularUhfF12ForceSession prepare(
      const core::System& obs_system, const core::System& cabs_system,
      const core::System& df_aux_system, bool with_derivatives,
      const MolecularDfMp2F12Options& options = {}, int cuda_device_id = -1,
      bool build_obs_corr_df = true);

  [[nodiscard]] const PreparedMolecularUhfF12State& state() const;
  [[nodiscard]] std::size_t ncoord() const noexcept;
  [[nodiscard]] std::size_t n_ri_ao() const noexcept;
  [[nodiscard]] std::size_t n_cabs_ao() const noexcept;
  [[nodiscard]] const std::vector<double>& c_ri_alpha() const;
  [[nodiscard]] const std::vector<double>& c_ri_beta() const;
  [[nodiscard]] const std::vector<double>& s_ri() const;
  [[nodiscard]] const std::vector<double>& corr_coulomb_metric() const;
  [[nodiscard]] const std::vector<double>& corr_coulomb_metric_whitener() const;
  [[nodiscard]] std::size_t corr_coulomb_metric_rank() const noexcept;
  [[nodiscard]] const std::vector<double>& raw_coul_obs_alpha() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr_alpha() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs_alpha() const;
  [[nodiscard]] const std::vector<double>& raw_coul_obs_beta() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr_beta() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs_beta() const;
  [[nodiscard]] std::vector<double> hf_forces() const;
  [[nodiscard]] std::vector<double> pullback_forces(const MolecularF12UhfRiCotangents& cot,
                                                    std::size_t& work_acc) const;
  // Scalar contractions invariant to rotations within the retained CABS.
  [[nodiscard]] std::vector<double> pullback_subspace_forces(const MolecularF12UhfRiCotangents& cot,
                                                             std::size_t& work_acc) const;

 private:
  explicit MolecularUhfF12ForceSession(std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl);
  std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl_;
};

/** Resolve the effective F12 host memory budget in bytes from both MiB and byte limits,
 * enforcing the smaller positive limit and clamping MiB-to-bytes overflow. */
inline std::size_t resolve_f12_host_budget_bytes(std::size_t host_budget_mib,
                                                 std::size_t host_memory_budget_bytes) noexcept {
  const std::size_t mib_bytes = (host_budget_mib > (std::numeric_limits<std::size_t>::max() >> 20))
                                    ? std::numeric_limits<std::size_t>::max()
                                    : (host_budget_mib << 20);
  if (host_memory_budget_bytes > 0 && mib_bytes > 0) {
    return std::min(host_memory_budget_bytes, mib_bytes);
  }
  return (host_memory_budget_bytes > 0) ? host_memory_budget_bytes : mib_bytes;
}

/** Evaluate end-to-end closed-shell RHF or open-shell UHF DF-MP2-F12/3C(FIX) on CPU using
 * build-time AOT kernels (automatically uses UHF when `obs_system.multiplicity != 1` or
 * `options.unrestricted == true`). */
[[nodiscard]] MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfMp2F12Options& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Evaluate end-to-end closed-shell DF-MP2-F12/3C(FIX) on CUDA using build-time AOT kernels.
 *
 * The borrowed `handle` must use `CUBLAS_POINTER_MODE_HOST` and must already be
 * bound to `stream` so caller-owned custom cuBLAS workspaces are never cleared
 * by `cublasSetStream`.
 */
[[nodiscard]] MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, cublasHandle_t handle, cudaStream_t stream = nullptr,
    const MolecularDfMp2F12Options& options = {});

/** Evaluate end-to-end closed-shell DF-MP2-F12/3C(FIX) on a CUDA device using a
 * bounded RAII CudaContractionContext (no caller-supplied cuBLAS handle needed). */
[[nodiscard]] MolecularDfMp2F12Result compute_molecular_df_mp2_f12_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id, const MolecularDfMp2F12Options& options = {});
#endif

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP
