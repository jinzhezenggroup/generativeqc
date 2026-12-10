#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_TRIPLES_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_TRIPLES_HPP

#include <cstddef>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::local_cc {

/** Local perturbative triples model evaluated on top of the Smooth DLPNO CCSD solution. */
enum class SmoothTriplesModel {
  /** Disabled (triples energy and forces are zero). */
  None = 0,
  /** Semicanonical local (T0) with diagonal localized occupied Fock energies f_ii + f_jj + f_kk. */
  LocalT0 = 1,
  /** Improved iterative local (T1) retaining full off-diagonal localized occupied Fock couplings
   * f_mi and exact iterative Lambda_3 adjoint response. */
  LocalT1 = 2,
};

/** Configuration for closed-shell Smooth DLPNO local (T0) and iterative (T1) energy & forces. */
struct SmoothLocalTriplesOptions {
  /** Underlying moving-domain spatial + local MP2 + weighted CCSD options (include_ccsd forced
   * true). */
  SmoothSpatialDlpnoOptions spatial_cc_options{};

  /** Selected local perturbative triples model. */
  SmoothTriplesModel model{SmoothTriplesModel::LocalT0};

  /** Enable smooth C2 quintic triple natural orbital (TNO) filter W_ijk^{TNO} = f(D_ijk^{TNO})
   * where D_ijk^{TNO} = (D_ij + D_ik + D_jk) / 3. */
  bool enable_tno_filter{false};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};

  /** Enable smooth C2 quintic occupied-triple screening on atom-summed descriptors
   * s_trip[ijk] = sum_A d_atom[i, A] d_atom[j, A] d_atom[k, A], which are strictly
   * SO(3)-invariant for real-spherical AO shells (Cartesian d and higher shells do not
   * retain strict Euclidean invariance under unmetricized component summation). */
  bool enable_triple_screening{false};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};

  /** Enable smooth C2 triple-local regularized density fitting
   * M_ijk = W_ijk J W_ijk + gamma (I - W_ijk^2), K_fit[ijk] = W_ijk M_ijk^{-1} W_ijk,
   * where w_ijk[A] = 1 - (1 - w_i[A])(1 - w_j[A])(1 - w_k[A]) is SO(3)-invariant and
   * reduces identically to global DF in the all-unit limit. */
  bool enable_triple_local_fitting{false};
  double triple_fit_lo{1.0e-4};
  double triple_fit_hi{1.0e-2};
  double triple_fit_gamma{1.0};

  /** Iterative (T1) amplitude and Lambda_3 convergence controls. */
  double t1_tolerance{1.0e-11};
  std::size_t t1_max_iterations{80};
};

/** Complete energy, relaxed componentwise analytic forces, and triples diagnostics. */
struct SmoothLocalTriplesResult {
  double hf_energy{0.0};
  double mp2_corr_energy{0.0};
  double local_cc_increment_energy{0.0};
  double ccsd_corr_energy{0.0};
  double triples_energy{0.0};
  double total_corr_energy{0.0};
  double total_energy{0.0};

  // Relaxed componentwise analytic Cartesian forces (-dE/dR, Eh/bohr):
  std::vector<double> hf_forces;            // [3*natoms]
  std::vector<double> mp2_forces;           // [3*natoms]
  std::vector<double> cc_increment_forces;  // [3*natoms]
  std::vector<double> triples_forces;  // [3*natoms] = -dE_3/dR (relaxed through CCSD+CPL+CPHF!)
  std::vector<double> total_forces;    // [3*natoms] = hf + mp2 + cc_inc + triples

  SmoothTriplesModel model{SmoothTriplesModel::None};
  std::size_t n_occ{0};
  std::size_t n_frozen_core{0};
  std::size_t n_active_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::vector<double> orbital_mp2_energies;
  std::vector<double> orbital_triples_energies;
  std::vector<double> localization_rotation;
  std::vector<double> canonical_mo_coeffs;
  std::vector<double> canonical_mo_energies;
  std::vector<double> obs_overlap;
  std::vector<double> scf_density;
  std::size_t ccsd_iterations{0};
  std::size_t lambda_iterations{0};
  std::size_t triples_iterations{0};
  std::size_t triples_lambda_iterations{0};
  std::size_t active_triple_count{0};
  std::size_t hard_triple_count{0};
  std::size_t hard_tno_rank_sum{0};
  std::size_t partial_tno_count{0};
  double cpl_residual_norm{0.0};
  std::size_t contraction_work{0};
};

/** Evaluate closed-shell Smooth DLPNO CCSD + local (T0) or iterative (T1) energy and exact
 * relaxed componentwise analytic Cartesian nuclear forces (-dE/dR) on CPU. */
[[nodiscard]] SmoothLocalTriplesResult compute_smooth_local_triples_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Verify CUDA AOT smooth local triples kernels (3-leg TNO filter, spin-adapted energy, and
 * reverse-mode VJPs) against CPU AOT kernels on the caller's stream-bound cuBLAS handle. */
[[nodiscard]] double verify_smooth_local_triples_cuda_kernels_device(cublasHandle_t handle,
                                                                     cudaStream_t stream,
                                                                     std::size_t n_vir = 6);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_TRIPLES_HPP
