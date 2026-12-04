#ifndef GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP
#define GENERATIVEQC_POSTHF_F12_MOLECULAR_HPP

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "core/types.hpp"
#include "solver/orbital_stability.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::f12 {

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
  /** Host linear algebra plan (OpenBLAS / scalar) for CPU contractions & eigensolves. */
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Complete energy breakdown, optional analytic nuclear forces, and diagnostics of a native
 * DF-MP2-F12/3C(FIX) calculation. */
struct MolecularDfMp2F12Result {
  double hf_energy{0.0};
  double cabs_singles_energy{0.0};
  double mp2_ordinary_energy{0.0};
  double f12_correction_energy{0.0};
  double total_energy{0.0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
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
  /** Converged canonical OBS occupied/virtual MO matrix [n_obs_ao, n_occ + n_vir] and OBS
   * overlap [n_obs_ao, n_obs_ao] for same-root subspace continuity checks (#3206). */
  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  /** Canonical OBS orbital energies `[n_occ + n_vir]` and zero-iteration frontier energies (#3528).
   */
  std::vector<double> orbital_energies_obs;
  double homo_energy{0.0};
  double lumo_energy{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;
};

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

/** Evaluate end-to-end closed-shell DF-MP2-F12/3C(FIX) on CPU using build-time AOT kernels. */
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
