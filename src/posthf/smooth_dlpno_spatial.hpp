#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPATIAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPATIAL_HPP

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::local_cc {

/** Virtual PNO compression policy for the local DF-MP2 baseline. */
enum class SmoothMp2Mode {
  /** Retain all virtual directions in each pair's spatial domain (no MP2-PNO truncation). */
  FullParent = 0,
  /** Hard MP2-PNO cutoff at n >= mp2_n_hi (control, energy-only). */
  HardMp2Pno = 1,
  /** Smooth C2 quintic spectral filter W_ij^{MP2} = f(D_ij; n_lo, n_hi) with exact forces. */
  SmoothMp2Pno = 2,
};

/** Calibrated closed-shell RHF-MP2 PNO occupation-window presets from the design draft. */
enum class SmoothMp2Preset {
  Custom = 0,
  /** smooth-normal RHF-MP2: (5.0e-9, 1.0e-8). */
  SmoothNormal = 1,
  /** smooth-tight RHF-MP2: (5.0e-10, 1.0e-9). */
  SmoothTight = 2,
};

/** Resolve (mp2_n_lo, mp2_n_hi) for a SmoothMp2Preset. */
[[nodiscard]] std::pair<double, double> resolve_smooth_mp2_window(SmoothMp2Preset preset,
                                                                  double custom_n_lo,
                                                                  double custom_n_hi);

/** Configuration for moving smooth spatial domains (PAO virtual, local DF fitting,
 * and occupied-pair screening), smooth local DF-MP2, and coupled Smooth PNO DF-CCSD. */
struct SmoothSpatialDlpnoOptions {
  // (A) Smooth PAO virtual domain via A_ij = U_v^T diag(w_pao[ij]) U_v, U_v = S^{1/2} C_vir.
  bool enable_pao_domain{false};
  /** Quintic transition window on SO(3)-invariant atom-summed d_atom[i, A] = sum_{mu in A}
   * (S L)_{mu, i}^2 for per-atom PAO admission (all AOs on atom A share weight w_pao_atom[i, A]).
   */
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};
  /** Optional smoothstep on eigenvalues of A_ij (false => identity F_sp = A_ij). */
  bool use_pao_spectral_quintic{false};
  double pao_spec_lo{0.05};
  double pao_spec_hi{0.25};

  // (B) Smooth local density-fitting metric M_ij = W_ij J W_ij + gamma (I - W_ij^2),
  //     K_fit[ij] = W_ij M_ij^{-1} W_ij (strictly SPD, zero-weight sparse-droppable).
  bool enable_local_fitting{false};
  /** Quintic transition window on atom-summed d_atom[i, A] = sum_{mu in A} (S L)_{mu, i}^2. */
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  /** Positive diagonal regularization gamma (Hartree) in M_ij = W J W + gamma (I - W^2). */
  double fit_gamma{1.0};

  // (C) Smooth occupied-pair screening on SO(3)-invariant s_pair[ij] = sum_A d_atom[i,A]
  // d_atom[j,A].
  bool enable_pair_screening{false};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};

  /** Drop exact zero-weight PAOs and auxiliary functions from sparse contractions.
   * Must be invariant (< 1e-14) vs false for value, residuals, and analytic forces. */
  bool drop_zero_weight_sparse{true};

  /** Hard spatial-domain control (energy-only): replaces C2 quintic spatial weights
   * (PAO atom weights, PAO Gram spectral filter, local fitting weights, and pair weights)
   * with step indicators at the upper thresholds (pao_hi, pao_spec_hi, fit_hi, pair_hi),
   * genuinely changing parent domain membership, local metric M_ij, and integrals.
   * Analytic force requests fail closed when hard_spatial_domain == true. */
  bool hard_spatial_domain{false};

  // Local MP2 virtual compression settings.
  SmoothMp2Mode mp2_mode{SmoothMp2Mode::FullParent};
  SmoothMp2Preset mp2_preset{SmoothMp2Preset::Custom};
  double mp2_n_lo{5.0e-9};
  double mp2_n_hi{1.0e-8};

  // Coupled Smooth PNO DF-CCSD settings (when include_ccsd == false, runs standalone local MP2).
  bool include_ccsd{false};
  SmoothPnoCcsdOptions ccsd_options{};
};

/** Per-occupied-pair spatial + PNO diagnostic record (both hard selectors & smooth weights). */
struct SmoothSpatialPairDiagnostic {
  std::size_t i{0};
  std::size_t j{0};
  std::size_t hard_pao_count{0};    // count(d_i >= pao_hi or d_j >= pao_hi)
  std::size_t active_pao_count{0};  // count(w_pao[ij] > 0)
  std::size_t hard_fit_count{0};    // count(d_atom_i >= fit_hi or d_atom_j >= fit_hi)
  std::size_t active_fit_count{0};  // count(w_fit[ij] > 0)
  std::vector<std::size_t> hard_pao_members;
  std::vector<std::size_t> active_pao_members;
  std::vector<std::size_t> hard_fit_members;
  std::vector<std::size_t> active_fit_members;
  std::size_t fit_metric_rank{0};
  double fit_metric_min_diag{0.0};
  /** Identifies the metric factorization/scope reported by fit_metric_rank/min_diag:
   *  "global_df", "local_cholesky", "local_spectral_nonzero", or "empty". */
  std::string fit_metric_path;
  double pair_strength{0.0};
  double pair_weight{1.0};
  bool hard_pair_kept{true};
  std::size_t mp2_hard_pno_rank{0};
  std::size_t mp2_partial_pno_count{0};
  std::size_t cc_hard_pno_rank{0};
  std::size_t cc_partial_pno_count{0};
  std::size_t pao_gram_hard_rank{0};
  std::vector<double> pno_occupations;
  std::vector<double> mp2_pno_weights;
  std::vector<double> cc_pno_weights;
};

/** Complete energy, componentwise analytic forces, and spatial/PNO diagnostics. */
struct SmoothSpatialDlpnoResult {
  double hf_energy{0.0};
  double mp2_corr_energy{0.0};
  double local_cc_increment_energy{0.0};
  double corr_energy{0.0};
  double total_energy{0.0};

  // Componentwise analytic Cartesian forces (-dE/dR, Eh/bohr) when ccsd_options.compute_forces:
  std::vector<double> hf_forces;            // [3*natoms]
  std::vector<double> mp2_forces;           // [3*natoms] = -dE_c^{loc-MP2}/dR
  std::vector<double> cc_increment_forces;  // [3*natoms] = -d(E_corr - E_c^{loc-MP2})/dR
  std::vector<double> corr_forces;          // [3*natoms] = mp2_forces + cc_increment_forces
  std::vector<double> total_forces;         // [3*natoms] = hf_forces + corr_forces

  std::size_t n_occ{0};
  std::size_t n_frozen_core{0};
  std::size_t n_active_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::size_t scf_iterations{0};
  std::size_t localization_sweeps{0};
  std::size_t ccsd_iterations{0};
  std::size_t lambda_iterations{0};
  double cpl_residual_norm{0.0};
  std::vector<double> localization_rotation;  // [n_active_occ, n_active_occ]
  std::vector<double> localized_occ_coeffs;   // [nbf, n_active_occ]
  std::size_t global_metric_rank{0};
  std::vector<double> orbital_mp2_energies;   // [n_active_occ], sums to mp2_corr_energy
  std::vector<double> canonical_mo_coeffs;    // [nbf, n_occ + n_vir]
  std::vector<double> canonical_mo_energies;  // [n_occ + n_vir]
  std::vector<double> obs_overlap;            // [nbf, nbf]
  std::vector<double> scf_density;            // [nbf, nbf] = C_occ C_occ^T
  std::vector<SmoothSpatialPairDiagnostic> pair_diagnostics;
  std::size_t contraction_work{0};
};

/** Evaluate standalone smooth local DF-MP2 or moving-domain coupled Spatial+PNO DF-CCSD
 * energy and exact componentwise analytic Cartesian forces (-dE/dR) on CPU. */
[[nodiscard]] SmoothSpatialDlpnoResult compute_smooth_spatial_dlpno_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothSpatialDlpnoOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Verify CUDA AOT smooth spatial kernels (PAO Gram, combined filter, and reverse-mode VJPs)
 * against CPU AOT kernels on the caller's stream-bound cuBLAS handle; returns max discrepancy. */
[[nodiscard]] double verify_smooth_spatial_cuda_kernels_device(cublasHandle_t handle,
                                                               cudaStream_t stream,
                                                               std::size_t n_ao = 16,
                                                               std::size_t n_vir = 12);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPATIAL_HPP
