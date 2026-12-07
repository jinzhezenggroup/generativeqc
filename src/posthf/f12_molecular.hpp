#ifndef GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP
#define GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP

#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/generativeqc.hpp"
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
  double cabs_eigenvalue_threshold{1.0e-6};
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
   * (trace = `n_occ`) for cross-basis occupied-subspace continuation (#3528). */
  std::vector<double> initial_density{};
  /** Enforce Seeger-Pople internal RHF->RHF stability checking with multi-angle downhill
   * damped-DIIS restarts (#3528). Never switches closed-shell RHF to broken-symmetry UHF. */
  bool enforce_internal_stability{true};
  /** Optional read-only Seeger-Pople external RHF->UHF stability diagnostic (#3528). */
  bool check_external_stability{false};
  /** Tuning controls for Seeger-Pople internal/external orbital stability checks (#3528). */
  scf::UhfStabilityOptions stability_options{};
  /** Number of lowest canonical occupied spatial orbitals frozen from MP2/F12/CC/triples
   * correlation pairs (0 = all active). Core orbitals remain in HF, Fock, CABS singles, and Q_12.
   * Supported across CPU RHF/UHF and CUDA paths (#3588). */
  std::size_t n_frozen_core{0};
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
  /** Host linear algebra plan (OpenBLAS / scalar) for CPU contractions & eigensolves. */
  tensor::CpuLinalgPlan linalg_plan{};
};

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
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;
  /** Number of frozen-core occupied orbitals excluded from MP2/F12 correlation pairs. */
  std::size_t n_frozen_core{0};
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

  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  std::vector<double> orbital_energies_obs;
  double homo_energy{0.0};
  double lumo_energy{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;

  std::vector<double> hcore_ri;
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
                                                  std::span<const double> obs_orbital_energies);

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

namespace detail {
struct FullMolecularF12Bundle;
struct FullMolecularUhfF12Bundle;
}  // namespace detail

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
      const MolecularDfMp2F12Options& options = {});

  [[nodiscard]] const PreparedMolecularF12State& state() const;
  [[nodiscard]] std::size_t ncoord() const noexcept;
  [[nodiscard]] const std::vector<double>& raw_coul_obs() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs() const;
  [[nodiscard]] std::vector<double> hf_forces() const;
  [[nodiscard]] std::vector<double> pullback_forces(const MolecularF12RiCotangents& cot,
                                                    std::size_t& work_acc) const;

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
  bool used_inverse_cholesky_whitening{false};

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

/** Reusable open-shell UHF F12 preparation and exact nuclear-force pullback session (#3530). */
class MolecularUhfF12ForceSession {
 public:
  [[nodiscard]] static MolecularUhfF12ForceSession prepare(
      const core::System& obs_system, const core::System& cabs_system,
      const core::System& df_aux_system, bool with_derivatives,
      const MolecularDfMp2F12Options& options = {});

  [[nodiscard]] const PreparedMolecularUhfF12State& state() const;
  [[nodiscard]] std::size_t ncoord() const noexcept;
  [[nodiscard]] const std::vector<double>& raw_coul_obs_alpha() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr_alpha() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs_alpha() const;
  [[nodiscard]] const std::vector<double>& raw_coul_obs_beta() const;
  [[nodiscard]] const std::vector<double>& b_mo_corr_beta() const;
  [[nodiscard]] const std::vector<double>& fit_coul_obs_beta() const;
  [[nodiscard]] std::vector<double> hf_forces() const;
  [[nodiscard]] std::vector<double> pullback_forces(const MolecularF12UhfRiCotangents& cot,
                                                    std::size_t& work_acc) const;

 private:
  explicit MolecularUhfF12ForceSession(std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl);
  std::shared_ptr<detail::FullMolecularUhfF12Bundle> impl_;
};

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
