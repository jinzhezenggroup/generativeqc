#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_HPP

#include <cstddef>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::local_cc {

/** PNO truncation / smoothing mode for closed-shell local DF-CCSD. */
enum class SmoothPnoMode {
  /** Full canonical/untruncated DF-RCCSD (all weights = 1). */
  FullCanonical = 0,
  /** Conventional hard PNO truncation at n >= n_hi with matched MP2 recovery. */
  HardPnoMp2Recovery = 1,
  /** Step-function weight f(n) = 1_{n >= n_hi} in the candidate residual (excluded directions
   * stay pinned to MP2 and couple into retained residuals, isolating transition-band effects). */
  StepWeight = 2,
  /** Smooth C2 quintic spectral filter W_ij = f(D_ij) with exact analytic Fréchet response. */
  SmoothQuintic = 3,
};

/** Calibrated occupation-window presets for SmoothQuintic PNO filtering. */
enum class SmoothPnoPreset {
  Custom = 0,
  /** smooth-normal: (1.0e-7, 3.33e-7). */
  SmoothNormal = 1,
  /** smooth-tight: (5.0e-8, 1.0e-7). */
  SmoothTight = 2,
  /** Control window sharing upper edge with smooth-normal: (1.665e-7, 3.33e-7). */
  SmoothNormalControl = 3,
  /** Original water-dimer discovery window: (8.0e-8, 1.2e-7). */
  WaterDimerDiscovery = 4,
};

/** Resolve (n_lo, n_hi) for a preset (returns custom values unchanged for Preset::Custom). */
[[nodiscard]] std::pair<double, double> resolve_smooth_pno_window(SmoothPnoPreset preset,
                                                                  double custom_n_lo,
                                                                  double custom_n_hi);

/** C2 quintic smoothstep f(x) = 6x^5 - 15x^4 + 10x^3 on [n_lo, n_hi] (0 below, 1 above). */
[[nodiscard]] double quintic_smoothstep(double n, double n_lo, double n_hi) noexcept;

/** First derivative df/dn of the C2 quintic smoothstep (vanishes at both endpoints). */
[[nodiscard]] double quintic_smoothstep_deriv(double n, double n_lo, double n_hi) noexcept;

/** Result of native Pipek-Mezey occupied localization with Mulliken atomic populations. */
struct PipekMezeyResult {
  std::size_t n_ao{0};
  std::size_t n_occ{0};
  std::size_t n_atoms{0};
  std::vector<int> ao_atoms;             // [n_ao]
  std::vector<double> rotation;          // U [n_occ, n_occ], row-major: L = C_occ * U
  std::vector<double> localized_occ;     // L [n_ao, n_occ], row-major
  std::vector<double> populations;       // Q^A_ii [n_atoms, n_occ]
  std::vector<double> mulliken_ops_loc;  // Q^A_ij [n_atoms, n_occ, n_occ]
  double initial_objective{0.0};
  double objective{0.0};
  double gradient_max{0.0};
  std::size_t sweeps{0};
};

/** Configuration for closed-shell fixed-parent Smooth PNO DF-CCSD energy & analytic forces. */
struct SmoothPnoCcsdOptions {
  SmoothPnoMode mode{SmoothPnoMode::SmoothQuintic};
  SmoothPnoPreset preset{SmoothPnoPreset::Custom};
  /** Lower and upper PNO occupation edges (used when preset == Custom). */
  double n_lo{8.0e-8};
  double n_hi{1.2e-7};
  /** Positive energy scale kappa (Hartree) for the MP2-pinning term (I - M)[kappa(T - T0)]. */
  double kappa{1.0};
  /** Apply one-leg smooth filter W_ii to singles residual (default true in SmoothQuintic). */
  bool filter_singles{true};
  /** Optional explicit initial orthogonal occupied rotation U_init [n_occ, n_occ] for PM. */
  std::vector<double> initial_localization_rotation;
  /** Optional warm-start AO spin-orbital density D = C_occ C_occ^T [nbf, nbf] (trace(D S)=n_occ)
   * to seed closed-shell DF-RHF SCF onto a projected cross-basis root. */
  std::vector<double> initial_density;
  /** Skip occupied localization (keep canonical occupied orbitals, e.g. for controls). */
  bool localize_occupied{true};
  /** Number of lowest canonical occupied spatial orbitals frozen from correlation (0 = all active).
   * Honored by the spatial, triples, and focal drivers; standalone `compute_smooth_pno_ccsd_cpu`
   * fails closed with std::invalid_argument when nonzero. */
  std::size_t n_frozen_core{0};
  /** Compute full relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr). */
  bool compute_forces{false};
  /** Diagnostic ablation flag: omit Fréchet filter derivative dW/dD (must fail FD inside band). */
  bool omit_filter_response_for_test{false};
  /** Convergence and numerical controls. */
  double metric_relative_threshold{1.0e-10};
  double scf_energy_tolerance{1.0e-12};
  double scf_density_tolerance{1.0e-11};
  std::size_t scf_max_iterations{128};
  /** Explicit opt-in FP64 commutator-floor fallback (dRMS < 1e-13, max_grad < 1e-9,
   *  dE < 1e-13 * |E_tot|) for large scalar-FP64 systems where exact 1e-12 absolute dE
   *  sits below summation rounding noise; default false enforces exact scf_energy_tolerance. */
  bool allow_scf_fp64_floor_fallback{false};
  double localization_tolerance{1.0e-12};
  std::size_t localization_max_sweeps{400};
  double ccsd_amplitude_tolerance{1.0e-11};
  double ccsd_energy_tolerance{1.0e-12};
  std::size_t ccsd_max_iterations{128};
  double lambda_tolerance{1.0e-11};
  std::size_t lambda_max_iterations{160};
  std::size_t ladder_aux_tile{16};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-occupied-pair diagnostic record emitted by Smooth PNO DF-CCSD. */
struct SmoothPnoPairDiagnostic {
  std::size_t i{0};
  std::size_t j{0};
  std::vector<double> occupations;  // ascending PNO eigenvalues n_a^(ij)
  std::vector<double> weights;      // filter weights f(n_a^(ij))
  std::size_t hard_rank_hi{0};      // count(n >= n_hi)
  std::size_t active_rank_lo{0};    // count(n > n_lo)
};

/** Complete energy, optional analytic forces, and diagnostics of Smooth PNO DF-CCSD. */
struct SmoothPnoCcsdResult {
  double hf_energy{0.0};
  double mp2_corr_energy{0.0};
  double local_cc_increment_energy{0.0};
  double corr_energy{0.0};
  double total_energy{0.0};
  std::vector<double> hf_forces;     // [3*natoms] when compute_forces == true
  std::vector<double> corr_forces;   // [3*natoms] when compute_forces == true
  std::vector<double> total_forces;  // [3*natoms] when compute_forces == true
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::size_t scf_iterations{0};
  std::size_t localization_sweeps{0};
  double localization_objective{0.0};
  double localization_gradient{0.0};
  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t lambda_iterations{0};
  double lambda_residual_norm{0.0};
  double cpl_residual_norm{0.0};
  double resolved_n_lo{0.0};
  double resolved_n_hi{0.0};
  std::vector<double> localization_rotation;  // [n_occ, n_occ]
  std::vector<SmoothPnoPairDiagnostic> pair_diagnostics;
  std::size_t contraction_work{0};
};

/** Run Pipek-Mezey (Mulliken) occupied orbital localization on host. */
[[nodiscard]] PipekMezeyResult localize_pipek_mezey_mulliken(
    const core::System& system, const std::vector<double>& c_occ,
    const std::vector<double>& overlap, std::size_t n_occ, double tolerance = 1.0e-12,
    std::size_t max_sweeps = 400, const std::vector<double>& initial_rotation = {},
    const tensor::CpuLinalgPlan& plan = {});

/** Evaluate exact closed-shell fixed-parent Smooth PNO DF-CCSD energy and relaxed analytic
 * Cartesian nuclear forces (-dE/dR) on CPU using build-time compiled AOT kernels. */
[[nodiscard]] SmoothPnoCcsdResult compute_smooth_pno_ccsd_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothPnoCcsdOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Verify CUDA AOT smooth PNO kernels (pair density, weighted residual, and reverse-mode VJPs)
 * against CPU AOT kernels on the caller's stream-bound cuBLAS handle; returns max discrepancy. */
[[nodiscard]] double verify_smooth_pno_cuda_kernels_device(cublasHandle_t handle,
                                                           cudaStream_t stream,
                                                           std::size_t n_vir = 12);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_HPP
