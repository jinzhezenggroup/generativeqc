#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_molecular.hpp"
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
  /** Enable CABS singles and F12/3C(FIX) + F12b geminal couplings. */
  bool enable_f12{true};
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

  /** Smooth C2 quintic spectral PNO virtual projector `P_pno_ij = f(D_ij; pno_n_lo, pno_n_hi)`. */
  bool enable_pno_filter{false};
  double pno_n_lo{1.0e-7};
  double pno_n_hi{3.33e-7};

  /** CCSD and Lambda convergence tolerances (effective caps mirror canonical DF-CCSD-F12b). */
  double amplitude_tolerance{1.0e-10};
  double energy_tolerance{1.0e-10};
  std::size_t max_iterations{128};
  std::size_t v_tile_size{16};

  /** Optional warm-start AO spin-orbital density for cross-basis same-root SCF locking. */
  std::vector<double> initial_density;
  tensor::CpuLinalgPlan linalg_plan{};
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
  /** Complete electronic energy (`hf + cabs_singles + local_mp2_f12 + delta_local_ccsd_f12b`). */
  double total_energy{0.0};

  // Relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr, length 3*natoms when
  // compute_forces):
  std::vector<double> hf_forces;
  std::vector<double> cabs_singles_forces;
  std::vector<double> mp2_ordinary_forces;
  std::vector<double> mp2_f12_correction_forces;
  std::vector<double> local_mp2_f12_forces;
  std::vector<double> delta_local_ccsd_f12b_forces;
  std::vector<double> total_forces;

  // Dimensions, domain/rank provenance, and solver telemetry:
  std::size_t n_occ_full{0};
  std::size_t n_frozen_core{0};
  std::size_t n_act{0};
  std::size_t n_vir{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_aux_jk{0};
  std::size_t n_obs_ao{0};
  bool separate_jk_fit{false};
  bool f12_active{false};
  bool ccsd_active{false};
  bool localized_occupied{false};
  std::size_t corr_metric_rank{0};
  double mean_pair_weight{1.0};
  double min_pair_weight{1.0};
  double mean_local_fit_rank{0.0};
  double min_local_fit_rank{0.0};
  double mean_local_cabs_rank{0.0};
  double min_local_cabs_rank{0.0};
  double mean_pno_rank{0.0};
  double min_pno_rank{0.0};
  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t lambda_iterations{0};
  double lambda_residual_norm{0.0};
  double cpl_residual_norm{0.0};
  std::size_t contraction_work{0};
  std::string method_identity;
  std::string backend_name{"cpu"};

  // Reference orbitals and overlap for same-root focal continuity checks:
  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  std::vector<double> localization_rotation;
  /** Per-active-occupied-orbital ordinary local MP2 & F12/3C(FIX) decomposition (for (T+)). */
  std::vector<double> mp2_occ_energies;
  std::vector<double> f12_occ_energies;
};

/** Evaluate closed-shell Pair-Local MP2-F12/3C(FIX) and optional Local CCSD-F12b energy and
 * relaxed analytic nuclear forces (-dE/dR) on CPU (#3605 §6.6-§6.7). */
[[nodiscard]] SmoothPairLocalF12Result compute_smooth_pair_local_f12_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12Options& options = {});

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_HPP
