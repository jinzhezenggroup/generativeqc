#ifndef GENERATIVEQC_POSTHF_DLPNO_CCSD_T_HPP
#define GENERATIVEQC_POSTHF_DLPNO_CCSD_T_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {

/** Closed-shell definition-faithful DLPNO coupled-cluster method variants (Issue #245 / [LCC05]).
 *
 * Keeps DLPNO-CCSD, semicanonical DLPNO-CCSD(T0), and iterative DLPNO-CCSD(T1) strictly distinct:
 * - Ccsd:   Riplinger & Neese, J. Chem. Phys. 138, 034106 (2013)
 * - CcsdT0: Riplinger, Sandhoefer, Hansen & Neese, J. Chem. Phys. 139, 134101 (2013)
 * - CcsdT1: Guo et al., J. Chem. Phys. 148, 011101 (2018)
 */
enum class DlpnoMethod {
  /** Coupled-cluster singles and doubles without perturbative triples. */
  Ccsd = 0,
  /** Semicanonical local triples (diagonal localized occupied Fock energies f_ii). */
  CcsdT0 = 1,
  /** Improved iterative local triples retaining full off-diagonal localized occupied Fock
   *  couplings f_mi across neighboring triples. */
  CcsdT1 = 2,
};

/** Calibrated closed-shell hard-cutoff DLPNO threshold presets (Liakos et al., J. Phys. Chem. A
 *  123, 2019; Riplinger & Neese 2013; Guo et al. 2018).
 *
 * Every preset fixes all constituent pair, PAO-domain, local-fitting, PNO, TNO, and triple
 * cutoffs together and exposes the complete expanded specification in DlpnoProvenanceMetadata.
 */
enum class DlpnoPreset {
  LoosePNO = 0,
  NormalPNO = 1,
  TightPNO = 2,
  VeryTightPNO = 3,
  /** Unscreened full-space canonical DF-CCSD / DF-CCSD(T) limit on the same sparse runtime. */
  CanonicalReference = 4,
};

/** Complete expanded threshold and convention record attached to every DLPNO result. */
struct DlpnoThresholdSpec {
  double t_cut_pno{3.33e-7};
  double t_cut_pairs{1.0e-4};
  double t_cut_tno{1.0e-9};
  double t_cut_pao_atom{1.0e-3};
  double t_cut_pao_ortho{1.0e-5};
  double t_cut_fit_atom{1.0e-3};
  double t_cut_pair_overlap{1.0e-4};
  double t_cut_triple_overlap{1.0e-5};
  bool localize_occupied{true};
  bool filter_singles{true};
  bool enable_pao_domain{true};
  bool enable_local_fitting{true};
  bool enable_pair_screening{true};
  bool enable_pair_energy_screening{true};
  bool enable_tno_filter{true};
  bool enable_triple_screening{true};
  bool hard_pno_mp2_recovery{true};
  bool hard_spatial_domain{true};
};

/** Auditable provenance metadata pinned to literature definitions and expanded thresholds. */
struct DlpnoProvenanceMetadata {
  std::string method_name;
  std::string preset_name;
  std::string literature_definition;
  std::string localization_scheme;
  std::string integral_convention;
  std::string triples_convention;
  DlpnoThresholdSpec thresholds{};
};

/** Options for definition-faithful closed-shell hard-cutoff DLPNO-CCSD / (T0) / (T1).
 *
 * Scope contract (Issue #245):
 * - Closed-shell RHF (`multiplicity == 1`), all-electron (no ECPs), energy-only.
 * - Requesting `compute_forces == true`, open-shell systems, or ECP systems fails closed.
 * - Executes strictly on the unified native sparse engine (`compute_sparse_dlpno_cpu`, CPU or
 *   bucketed CUDA) with zero silent fallback to canonical CC.
 */
struct DlpnoCcsdTOptions {
  DlpnoMethod method{DlpnoMethod::CcsdT0};
  DlpnoPreset preset{DlpnoPreset::NormalPNO};
  std::size_t n_frozen_core{0};
  /** Pipek-Mezey occupied localization (enabled by default; may be disabled for canonical
   *  orbital invariance checks). */
  bool localize_occupied{true};
  /** Execute bounded sparse contractions on CUDA/cuBLAS when compiled with CUDA support. */
  bool use_cuda{false};
  /** Energy-only contract: setting compute_forces=true always throws std::invalid_argument. */
  bool compute_forces{false};

  // Explicit memory budgets (0 = unlimited; positive values fail closed before allocation):
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};
  std::size_t gpu_bucket_alignment{4};

  /** Export per-pair and per-triple domain/PNO/TNO diagnostics in the result. */
  bool export_diagnostics{false};

  /** Optional custom threshold override. When true, `custom_thresholds` is used and result
   *  provenance labels the preset as "Custom" rather than an advertised *PNO preset name. */
  bool use_custom_thresholds{false};
  DlpnoThresholdSpec custom_thresholds{};

  // Solver convergence tolerances:
  double metric_relative_threshold{1.0e-10};
  double scf_energy_tolerance{1.0e-12};
  double scf_density_tolerance{1.0e-11};
  std::size_t scf_max_iterations{128};
  bool allow_scf_fp64_floor_fallback{false};
  double localization_tolerance{1.0e-12};
  std::size_t localization_max_sweeps{400};
  double lmp2_tolerance{1.0e-10};
  std::size_t lmp2_max_iterations{80};
  double ccsd_amplitude_tolerance{1.0e-9};
  double ccsd_energy_tolerance{1.0e-10};
  std::size_t ccsd_max_iterations{100};
  double t1_tolerance{1.0e-9};
  std::size_t t1_max_iterations{60};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Complete energy decomposition, solver convergence, provenance, timings, and work statistics. */
struct DlpnoCcsdTResult {
  DlpnoMethod method{DlpnoMethod::CcsdT0};
  DlpnoPreset preset{DlpnoPreset::NormalPNO};
  DlpnoProvenanceMetadata provenance{};

  // Separated energy components (Hartree):
  double hf_energy{0.0};
  double lmp2_corr_energy{0.0};
  double weak_pair_and_pno_recovery_energy{0.0};
  double ccsd_corr_energy{0.0};
  /** 0.0 for Ccsd, E_(T0) for CcsdT0, E_(T1) for CcsdT1. */
  double triples_energy{0.0};
  double total_corr_energy{0.0};
  double total_energy{0.0};

  // Solver convergence diagnostics (kept distinct from truncation error):
  std::size_t scf_iterations{0};
  std::size_t localization_sweeps{0};
  std::size_t lmp2_iterations{0};
  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t triples_iterations{0};

  // Per-stage timings and bounded memory/work/GPU telemetry:
  SparseDlpnoTimingBreakdown timing{};
  SparseDlpnoWorkStats stats{};

  // Optional domain/PNO/TNO diagnostics (populated only when export_diagnostics == true):
  std::vector<SparsePairDiagnostic> pair_diagnostics;
  std::vector<SparseTripleDiagnostic> triple_diagnostics;
};

/** Canonical string name for a DLPNO method variant. */
[[nodiscard]] std::string dlpno_method_name(DlpnoMethod method);

/** Canonical string name for a DLPNO threshold preset. */
[[nodiscard]] std::string dlpno_preset_name(DlpnoPreset preset);

/** Return the complete expanded threshold specification for a published DLPNO preset. */
[[nodiscard]] DlpnoThresholdSpec resolve_dlpno_thresholds(DlpnoPreset preset,
                                                          bool localize_occupied = true);

/** Translate DlpnoCcsdTOptions into unified SparseDlpnoOptions (validating fail-closed rules). */
[[nodiscard]] SparseDlpnoOptions build_sparse_dlpno_options(const DlpnoCcsdTOptions& options);

/** Execute definition-faithful closed-shell hard-cutoff DLPNO-CCSD / (T0) / (T1) on the unified
 *  native sparse engine (CPU or bucketed CUDA). */
[[nodiscard]] DlpnoCcsdTResult compute_dlpno_ccsd_t(const core::System& obs_system,
                                                    const core::System& df_aux_system,
                                                    const DlpnoCcsdTOptions& options = {});

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_DLPNO_CCSD_T_HPP
