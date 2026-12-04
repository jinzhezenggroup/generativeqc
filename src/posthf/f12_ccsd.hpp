#ifndef GENERATIVEQC_POSTHF_F12_CCSD_HPP
#define GENERATIVEQC_POSTHF_F12_CCSD_HPP

#include <cstddef>
#include <vector>

#include "core/types.hpp"
#include "posthf/f12_molecular.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {

/** Selectable perturbative triples model paired with DF-CCSD-F12b (#3202, #3206). */
enum class F12TriplesModel {
  None = 0,
  ConventionalT = 1,
  TPlus = 2,
  KohnTf12EnergyOnly = 3,
};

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
  /** CCSD amplitude residual RMS convergence threshold. */
  double amplitude_tolerance{1.0e-10};
  /** CCSD correlation energy convergence threshold (Hartree). */
  double energy_tolerance{1.0e-10};
  /** Maximum CCSD amplitude iterations. */
  std::size_t max_iterations{128};
  /** Auxiliary batch tile size for the build-time AOT `ucc_df_ladder_primal` kernel. */
  std::size_t ladder_aux_tile{16};
  /** Virtual block tile size for the build-time AOT `cc_f12_v_tile` kernel. */
  std::size_t v_tile_size{16};
};

/** Complete energy breakdown and diagnostics of a native DF-CCSD-F12b calculation (#3201). */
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
  double total_energy{0.0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_cabs{0};
  std::size_t n_aux{0};
  std::size_t n_obs_ao{0};
  std::size_t ccsd_iterations{0};
  double final_residual_norm{0.0};
  std::size_t contraction_work{0};
  /** Reference OBS MO coefficients and overlap for same-root displacement checks (#3206). */
  std::vector<double> mo_coefficients_obs;
  std::vector<double> obs_overlap;
  /** Zero-iteration reference and CCSD multireference amplitude diagnostics (#3528):
   * - `t1_diagnostic`: Lee-Taylor (1989) `||t1_spatial||_F / sqrt(n_occ)`
   * - `d1_diagnostic`: Janssen-Nielsen (1998) `sigma_max(t1_spatial)`
   * - `max_abs_t1`, `max_abs_t2`: infinity norms of converged singles and doubles amplitudes.
   */
  double homo_energy{0.0};
  double lumo_energy{0.0};
  double t1_diagnostic{0.0};
  double d1_diagnostic{0.0};
  double max_abs_t1{0.0};
  double max_abs_t2{0.0};
};

/** Execute native closed-shell DF-CCSD-F12b (and optional (T)/(T+)/Köhn (T)-F12) on CPU.
 *
 * When `options.enable_f12 == false`, reduces exactly to conventional closed-shell
 * DF-RCCSD (and conventional `(T)` when requested). Never allocates a dense O(V^4) ERI tensor.
 */
[[nodiscard]] MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options = {});

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_CCSD_HPP
