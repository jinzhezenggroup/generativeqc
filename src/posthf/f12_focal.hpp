#ifndef GENERATIVEQC_POSTHF_F12_FOCAL_HPP
#define GENERATIVEQC_POSTHF_F12_FOCAL_HPP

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

/** Optional additive correction slot (OBS + DF auxiliary) for ΔCV or ΔSR (#3205). */
struct F12AdditiveSlot {
  core::System obs_system;
  core::System df_aux_system;
  F12CorrectionOptions options{};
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
  /** Exponential CBS parameter alpha for HF+CABS extrapolation (default 1.63). */
  double hf_cbs_alpha{1.63};
  /** Power-law CBS exponent p for MP2-F12 correlation extrapolation (default 3.0). */
  double corr_cbs_exponent{3.0};
  /** Optional slot for high-level ΔCCSD-F12b = E(CCSD-F12b) - E(MP2-F12) + triples (#3201/#3202).
   */
  std::optional<F12BasisSlot> ccsd_slot;
  bool ccsd_enable_f12{true};
  F12TriplesModel triples_model{F12TriplesModel::None};
  /** Optional additive core-valence DF-MP2 correction slot (#3205). */
  std::optional<F12AdditiveSlot> delta_cv_slot;
  /** Optional additive scalar-relativistic (X2C/DLU) DF-MP2 correction slot (#3205). */
  std::optional<F12AdditiveSlot> delta_sr_slot;
  /** Request analytic Cartesian nuclear forces alongside energies. */
  bool compute_forces{false};
  /** Force open-shell UHF across all slots (auto-enabled when primary multiplicity != 1). */
  bool unrestricted{false};
  /** Shared numerical/linalg options. */
  double metric_relative_threshold{1.0e-10};
  double cabs_eigenvalue_threshold{1.0e-6};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-component record emitted by a focal-point transaction. */
struct F12FocalComponentRecord {
  std::string name;
  double weight{1.0};
  double energy{0.0};
  std::vector<double> forces;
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

/** Verify occupied-subspace SVD overlap and CABS rank continuity across a geometry step. */
[[nodiscard]] SameRootDiagnostic check_same_root_continuity_cpu(
    const core::System& obs_ref, const std::vector<double>& c_mo_ref, std::size_t n_occ,
    std::size_t n_cabs_ref, const core::System& obs_disp, const std::vector<double>& c_mo_disp,
    std::size_t n_cabs_disp, double min_sigma_threshold = 0.99, bool strict = true,
    const tensor::CpuLinalgPlan& plan = {});

/** Execute a native componentwise F12 focal-point transaction on CPU (#3206). */
[[nodiscard]] F12FocalResult execute_f12_focal_cpu(const F12FocalRequest& request);

/** Evaluate energy-only 4-point Richardson FD forces for any F12 focal request (including
 * DF-CCSD-F12b + (T+)/Köhn (T)-F12), enforcing same-root CABS-rank and occupied-SVD continuity
 * at every displaced geometry (#3206). */
[[nodiscard]] F12FocalRichardsonFdResult evaluate_focal_richardson_fd_forces_cpu(
    const F12FocalRequest& request, const std::vector<std::size_t>& coords,
    double step_bohr = 5.0e-4, double min_sigma_threshold = 0.99);

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_FOCAL_HPP
