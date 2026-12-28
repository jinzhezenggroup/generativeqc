#ifndef GENERATIVEQC_POSTHF_F12_CCSD_HPP
#define GENERATIVEQC_POSTHF_F12_CCSD_HPP

#include <array>
#include <cstddef>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_molecular.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {

/** Selectable perturbative triples model paired with DF-CCSD-F12b (#3202, #3206, #3602). */
enum class F12TriplesModel {
  None = 0,
  ConventionalT = 1,
  TPlus = 2,
  KohnTf12EnergyOnly = 3,
  /** Kállay (T+) using conventional DF-CCSD amplitudes scaled by same-slot MP2-F12 q_i (#3602). */
  TPlusConventionalAmplitudes = 4,
};

/** Effective perturbative triples model actually executed (#3602 §2/§3a/§6). */
enum class F12EffectiveTriplesModel {
  None = 0,
  ConventionalT = 1,
  TPlusF12CoupledAmplitudes = 2,
  TPlusConventionalAmplitudes = 3,
  KohnTf12EnergyOnly = 4,
};

/** Return the canonical snake_case name of an effective triples model (#3602 §2/§3a/§6). */
[[nodiscard]] inline const char* f12_effective_triples_model_name(
    F12EffectiveTriplesModel model) noexcept {
  switch (model) {
    case F12EffectiveTriplesModel::None:
      return "none";
    case F12EffectiveTriplesModel::ConventionalT:
      return "conventional_t";
    case F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes:
      return "tplus_f12_coupled_amplitudes";
    case F12EffectiveTriplesModel::TPlusConventionalAmplitudes:
      return "tplus_conventional_amplitudes";
    case F12EffectiveTriplesModel::KohnTf12EnergyOnly:
      return "kohn_tf12_energy_only";
  }
  return "none";
}

/** Configuration for a native closed-shell DF-CCSD-F12b calculation (#3201, #3202).
 *
 * Uses the identical closed-shell DF-RHF reference, CABS+ orthogonalization,
 * Slater geminal beta, and density-fitting auxiliary basis as DF-MP2-F12/3C(FIX),
 * while streaming the 4-virtual particle-particle ladder and projected F12b V
 * couplings through build-time compiled AOT tiles without ever allocating a
 * dense O(V^4) ERI tensor.
 */
struct MolecularDfCcsdF12Options {
  /** Shared DF-MP2-F12 / DF-RHF / CABS+ options (slater_beta, thresholds, optional JK aux). */
  MolecularDfMp2F12Options mp2_f12{};
  /** Enable F12b geminal couplings (set false to reduce exactly to conventional DF-RCCSD). */
  bool enable_f12{true};
  /** Perturbative triples model evaluated on the converged CCSD(-F12b) amplitudes. */
  F12TriplesModel triples_model{F12TriplesModel::None};
  /** When `triples_model == TPlusConventionalAmplitudes` and only the triples energy/forces are
   * needed (e.g. an independent focal `triples_slot`), skip solving the separate F12b-coupled
   * CCSD amplitudes so only conventional DF-CCSD + MP2-F12 weights are solved (#3602 §3a). */
  bool skip_f12_ccsd_amplitudes{false};
  /** When only delta_ccsd_f12b / triples forces are consumed (e.g. focal ccsd/triples slots),
   * skip pulling back unused CABS-singles, ordinary-MP2, and MP2-F12 force components. */
  bool skip_mp2_cabs_force_pullback{false};
  /** When only triples forces are consumed (e.g. focal triples slots or internal (T+) sub-call),
   * skip solving the CCSD-energy Lambda system and pulling back delta_ccsd_f12b forces. */
  bool skip_delta_ccsd_force_pullback{false};
  /** CCSD amplitude residual RMS convergence threshold. Effective threshold is capped at
   * `std::min(amplitude_tolerance, 1.0e-11)` for both energy-only and force runs so finite
   * differences and analytic gradients share identical amplitude convergence.
   * RHF additionally requires a final FP64 absolute residual L2 norm below 1e-12. */
  double amplitude_tolerance{1.0e-10};
  /** CCSD correlation energy convergence threshold (Hartree). Effective threshold is capped at
   * `std::min(energy_tolerance, 1.0e-12)` for both energy-only and force runs. */
  double energy_tolerance{1.0e-10};
  /** Maximum CCSD amplitude iterations. */
  std::size_t max_iterations{128};
  /** Auxiliary batch tile size for the build-time AOT `ucc_df_ladder_primal` kernel. */
  std::size_t ladder_aux_tile{16};
  /** Virtual block tile size for the build-time AOT `cc_f12_v_tile` kernel. */
  std::size_t v_tile_size{16};
  /** Optional linear weights for fused single-pullback force evaluation (`total_forces` only).
   * When set, all non-zero component RI cotangents are linearly combined before pullback so only
   * 1 CPHF solve and 1 nuclear derivative contraction run for the entire slot.
   * All fields have no default values and must be explicitly specified by the caller. */
  struct FusedForceWeights {
    double w_hf;
    double w_cabs;
    double w_mp2_ord;
    double w_mp2_f12;
    double w_delta_cc;
    double w_triples;
  };
  std::optional<FusedForceWeights> fused_force_weights{};
};

/** Complete energy breakdown, optional analytic nuclear forces, and diagnostics of a native
 * DF-CCSD-F12b calculation (#3201, #3530) for closed-shell RHF or open-shell UHF. */
struct MolecularDfCcsdF12Result {
  double hf_energy{0.0};
  double cabs_singles_energy{0.0};
  double mp2_ordinary_energy{0.0};
  double mp2_f12_correction_energy{0.0};
  double ccsd_conventional_corr_energy{0.0};
  double ccsd_f12b_corr_energy{0.0};
  /** Exact focal increment E(CCSD-F12b) - E(MP2-F12) on the identical reference/CABS/DF space. */
  double delta_ccsd_f12b_energy{0.0};
  /** Perturbative triples energy according to `options.triples_model`. */
  double conventional_triples_energy{0.0};
  double triples_energy{0.0};
  /** Effective triples model actually executed (#3602 §2/§3a/§6). */
  F12EffectiveTriplesModel effective_triples_model{F12EffectiveTriplesModel::None};
  /** Energy-only RHF Köhn (T)-F12 component breakdown & explicit truncation name (#3588 1.3a). */
  double kohn_tf12_vir_coupling_energy{0.0};
  double kohn_tf12_cabs_triples_energy{0.0};
  std::string kohn_tf12_truncation;
  /** Per-active-occupied-orbital Kállay (T+) diagnostics (#3588 1.3b, #3602 §3a).
   * Concatenated vectors preserve backward compatibility; spin-resolved `_alpha` / `_beta`
   * vectors expose exact per-spin, orbital-ordered decomposition (RHF stores spatial orbitals
   * in `_alpha` and leaves `_beta` empty). */
  std::vector<double> tplus_mp2_occ;
  std::vector<double> tplus_f12_occ;
  std::vector<double> tplus_triples_occ;
  std::vector<double> tplus_scale_factors;
  std::vector<double> tplus_mp2_occ_alpha;
  std::vector<double> tplus_f12_occ_alpha;
  std::vector<double> tplus_triples_occ_alpha;
  std::vector<double> tplus_scale_factors_alpha;
  std::vector<double> tplus_mp2_occ_beta;
  std::vector<double> tplus_f12_occ_beta;
  std::vector<double> tplus_triples_occ_beta;
  std::vector<double> tplus_scale_factors_beta;
  double total_energy{0.0};
  bool is_unrestricted{false};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_vir_alpha{0};
  std::size_t n_vir_beta{0};
  /** Number of frozen-core occupied orbitals excluded from CC/MP2/triples (#3588).
   * For RHF this equals both spin channels; for UHF it reports the alpha frozen count
   * (see `n_frozen_core_alpha` and `n_frozen_core_beta` for spin-resolved counts). */
  std::size_t n_frozen_core{0};
  std::size_t n_frozen_core_alpha{0};
  std::size_t n_frozen_core_beta{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_obs_ao{0};
  std::size_t ccsd_iterations{0};
  double final_residual_norm{0.0};
  std::size_t contraction_work{0};
  /** Amplitude diagnostics (Lee-Taylor T1, Janssen-Nielsen D1, max|t1|, max|t2|). */
  double t1_diagnostic{0.0};
  double d1_diagnostic{0.0};
  double max_abs_t1{0.0};
  double max_abs_t2{0.0};
  /** 16-slot spin-blocked triples execution telemetry buffer (#3530):
   * slots 0..9 sector/contraction telemetry, 10..11 reverse/split3 flags,
   * slots 12..15 trailing T1, D1, max|t1|, max|t2| diagnostics. */
  std::array<double, 16> triples_telemetry{};
  /** Analytic Cartesian nuclear forces (-dE/dR, Eh/bohr, length 3*natoms) when compute_forces=true.
   */
  std::vector<double> hf_forces;
  std::vector<double> cabs_singles_forces;
  std::vector<double> mp2_ordinary_forces;
  std::vector<double> mp2_f12_correction_forces;
  std::vector<double> delta_ccsd_f12b_forces;
  std::vector<double> triples_forces;
  std::vector<double> total_forces;
  /** Reference OBS MO coefficients (alpha for UHF) and overlap for same-root checks (#3206). */
  std::vector<double> mo_coefficients_obs;
  /** Reference beta OBS MO coefficients for UHF (empty for RHF). */
  std::vector<double> mo_coefficients_obs_beta;
  std::vector<double> obs_overlap;
  /** Zero-iteration reference frontier orbital energies, UHF spin, and stability (#3528, #3588). */
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double homo_energy_alpha{0.0};
  double homo_energy_beta{0.0};
  bool has_spin_resolved_homo{false};
  double s_squared{0.0};
  double spin_contamination{0.0};
  std::size_t stability_restarts{0};
  std::optional<scf::UhfStabilityResult> internal_stability;
  std::optional<scf::UhfStabilityResult> external_stability;
  std::vector<std::size_t> frozen_occupied_indices;
  std::vector<std::size_t> frozen_occupied_indices_beta;
  bool has_boundary_shell_gap{false};
  double boundary_shell_gap_eh{0.0};
  /** Per-stage executed backends (energy, response/Lambda, force pullback). */
  F12ExecutionBackends execution_backends{};
};

/** Execute native closed-shell RHF or open-shell UHF DF-CCSD-F12b (and optional (T)/(T+)/
 * energy-only RHF Köhn (T)-F12) with optional analytic nuclear forces on CPU (#3201, #3530).
 *
 * Automatically dispatches to open-shell UHF when `obs_system.multiplicity != 1` or
 * `options.mp2_f12.unrestricted == true`. `F12TriplesModel::KohnTf12EnergyOnly` is available
 * only for energy-only RHF calculations (rejected when `options.mp2_f12.unrestricted == true`,
 * `obs_system.multiplicity != 1`, or `options.compute_forces == true`). When
 * `options.enable_f12 == false`, reduces exactly to conventional DF-RCCSD / DF-UCCSD (and
 * conventional `(T)` when `(T)` or `(T+)` is requested). Never allocates a dense O(V^4) ERI
 * tensor in primal, Lambda, or nuclear-gradient pullback stages.
 */
[[nodiscard]] MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Execute closed-shell RHF or open-shell UHF DF-CCSD-F12b, Lambda, and (T)/(T+) on CUDA
 * via build-time compiler-generated CUDA AOT kernels and cuBLAS (#3602 §4). */
[[nodiscard]] MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options = {},
    int device_id = 0);
#endif

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_CCSD_HPP
