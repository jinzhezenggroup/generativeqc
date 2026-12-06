#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_UHF_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_UHF_HPP

#include <cstddef>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::local_cc {

/** Configuration for open-shell UHF Smooth DLPNO MP2 / CCSD / (T0) / (T1) energy and
 * exact analytic Cartesian nuclear forces (-dE/dR).
 *
 * Handles arbitrary spin multiplicities including empty minority-spin channels
 * (e.g., H2 triplet with n_occ_beta == 0) and small-core scalar MDF ECP systems
 * (Br ECP10MDF, I ECP28MDF) with exact heavy-atom ECP center-motion derivatives.
 */
struct SmoothUhfDlpnoOptions {
  /** Smooth PNO filtering mode for spin-resolved virtual spaces (aa, bb, ab_a, ab_b). */
  SmoothPnoMode mode{SmoothPnoMode::SmoothQuintic};
  /** Smooth C2 quintic PNO occupation transition window [n_lo, n_hi]. */
  double n_lo{1.0e-7};
  double n_hi{3.33e-7};
  /** Smooth occupied-pair screening on s_pair[sigma,tau,ij] = sum_A d_i^sigma(A) d_j^tau(A). */
  bool enable_pair_screening{false};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};
  /** Spin-resolved moving smooth PAO virtual domain F_sp = U_v^T diag(w_pao) U_v (U_v = S^{1/2}
   * C_vir) on SO(3)-invariant atom-summed orbital weights d_atom[i, A]. */
  bool enable_pao_domain{false};
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};
  /** Spin-resolved regularized local DF fitting M_ij = W J W + gamma(I - W^2), K = W M^{-1} W. */
  bool enable_local_fitting{false};
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  double fit_gamma{1.0};
  /** Independent virtual PNO compression for the local UMP2 baseline (FullParent or
   * SmoothMp2Pno). */
  SmoothMp2Mode mp2_mode{SmoothMp2Mode::FullParent};
  double mp2_n_lo{5.0e-9};
  double mp2_n_hi{1.0e-8};
  /** Localize active alpha and beta occupied spaces independently via Pipek-Mezey (Mulliken). */
  bool localize_occupied{true};
  /** Apply diagonal-pair PNO filter W_ii to singles residual when mode != FullCanonical. */
  bool filter_singles{true};
  /** Number of frozen-core spatial orbitals per spin channel (0 = all active). */
  std::size_t n_frozen_core{0};
  /** Include coupled DF-UCCSD correlation (false runs standalone smooth local UHF MP2). */
  bool include_ccsd{true};
  /** Optional open-shell local perturbative triples model (None, LocalT0, LocalT1). */
  SmoothTriplesModel triples_model{SmoothTriplesModel::None};
  /** Smooth C2 quintic TNO filter W_ijk^{TNO} on averaged triple pair densities. */
  bool enable_tno_filter{false};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};
  /** Smooth C2 quintic occupied-triple screening. */
  bool enable_triple_screening{false};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};

  /** Positive damping scalar kappa in F = kappa(I - M)(T - T0) + M(R_CCSD). */
  double kappa{1.0};
  /** Compute exact relaxed analytic Cartesian forces (-dE/dR, Eh/bohr). */
  bool compute_forces{false};
  /** Diagnostic ablation flag: omit Fréchet filter derivatives dW/dD (must fail FD inside band). */
  bool omit_filter_response_for_test{false};

  // Numerical tolerances & iteration limits:
  double metric_relative_threshold{1.0e-10};
  double scf_energy_tolerance{1.0e-12};
  double scf_commutator_tolerance{1.0e-10};
  std::size_t scf_max_iterations{200};
  double localization_tolerance{1.0e-11};
  std::size_t localization_max_sweeps{200};
  double ccsd_tolerance{1.0e-10};
  std::size_t ccsd_max_iterations{160};
  double lambda_tolerance{1.0e-10};
  std::size_t lambda_max_iterations{180};
  double t1_tolerance{1.0e-11};
  std::size_t t1_max_iterations{80};
  double cphf_tolerance{1.0e-11};
  std::size_t cphf_max_iterations{200};

  /** Optional initial alpha/beta PM rotations (for reverse-scan invariance checks). */
  std::vector<double> initial_rotation_alpha;
  std::vector<double> initial_rotation_beta;

  /** Optional external initial AO spin-density matrices dm0_alpha / dm0_beta [nbf, nbf]
   * (e.g., from upstream DF-GPU UKS or DF-UHF) to warm-start DF-UHF reconvergence. */
  std::vector<double> initial_density_alpha;
  std::vector<double> initial_density_beta;

  tensor::CpuLinalgPlan linalg_plan{};
};

/** Complete result of an open-shell UHF Smooth DLPNO MP2 / CCSD / (T0) / (T1) calculation. */
struct SmoothUhfDlpnoResult {
  double hf_energy{0.0};
  double mp2_corr_energy{0.0};
  double local_cc_increment_energy{0.0};
  double ccsd_corr_energy{0.0};
  double triples_energy{0.0};
  double total_corr_energy{0.0};
  double total_energy{0.0};
  double spin_squared{0.0};  // <S^2> of the converged DF-UHF reference

  // Relaxed componentwise analytic Cartesian forces (-dE/dR, Eh/bohr, length 3*natoms):
  std::vector<double> hf_forces;
  std::vector<double> mp2_forces;
  std::vector<double> cc_increment_forces;
  std::vector<double> triples_forces;
  std::vector<double> total_forces;

  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_act_alpha{0};
  std::size_t n_act_beta{0};
  std::size_t n_vir_alpha{0};
  std::size_t n_vir_beta{0};
  std::size_t n_aux{0};
  std::size_t scf_iterations{0};
  std::size_t ccsd_iterations{0};
  std::size_t lambda_iterations{0};
  std::size_t triples_iterations{0};
  std::size_t triples_lambda_iterations{0};
  std::size_t partial_pno_count{0};
  std::size_t hard_pno_rank_sum{0};
  std::size_t mp2_partial_pno_count{0};
  std::size_t partial_tno_count{0};
  std::size_t hard_tno_rank_sum{0};
  double cpl_residual_alpha{0.0};
  double cpl_residual_beta{0.0};
  std::vector<double> rotation_alpha;
  std::vector<double> rotation_beta;
  std::vector<double> canonical_mo_alpha;
  std::vector<double> canonical_mo_beta;
  std::vector<double> scf_density_alpha;
  std::vector<double> scf_density_beta;
  std::size_t contraction_work{0};
};

/** Evaluate open-shell UHF Smooth DLPNO MP2 / CCSD / (T0) / (T1) energy and exact relaxed
 * componentwise analytic Cartesian forces (-dE/dR) on CPU. */
[[nodiscard]] SmoothUhfDlpnoResult compute_smooth_uhf_dlpno_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothUhfDlpnoOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Verify CUDA AOT open-shell UHF smooth PNO kernels (asymmetric alpha-beta filter, weighted
 * residual, opposite-spin pair densities, and compiler-transposed VJPs) against CPU AOT on the
 * caller's stream-bound cuBLAS handle. */
[[nodiscard]] double verify_smooth_uhf_pno_cuda_kernels_device(cublasHandle_t handle,
                                                               cudaStream_t stream,
                                                               std::size_t n_va = 6,
                                                               std::size_t n_vb = 8);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_UHF_HPP
