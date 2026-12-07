#ifndef GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP
#define GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "integrals/x2c_1e.hpp"
#include "posthf/f12_runtime.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {

/** Options shared by native #3205 ΔSR (spin-free X2C-1e / DLU-X2C-1e) and ΔCV drivers. */
struct F12CorrectionOptions {
  /** Number of frozen-core spatial orbitals for valence correlation (e.g., 1 for O/C/N/F). */
  std::size_t n_frozen_valence{0};
  /** Number of frozen-core spatial orbitals for core-valence correlation (0 = all-active). */
  std::size_t n_frozen_cv{0};
  /** Relative eigenvalue cutoff for DF Coulomb metric whitening J^{-1/2}. */
  double metric_relative_threshold{1.0e-10};
  /** Closed-shell DF-RHF SCF energy tolerance (Hartree). */
  double scf_energy_tolerance{1.0e-12};
  /** Closed-shell DF-RHF SCF orthonormal commutator tolerance. */
  double scf_commutator_tolerance{1.0e-10};
  /** Maximum SCF iterations. */
  std::size_t scf_max_iterations{128};
  /** Whether to compute exact analytic Cartesian nuclear forces (-dE/dR). */
  bool compute_forces{true};
  /** Use open-shell DF-UHF / DF-UMP2 (auto-enabled when obs_system.multiplicity != 1). */
  bool unrestricted{false};
  /** Optional warm-start AO spin-orbital density `D = C_occ C_occ^T` `[nbf, nbf]` (trace = `n_occ`)
   * for cross-basis or NR->SR occupied-subspace continuation (#3528, #3531). */
  std::vector<double> initial_density{};
  /** Use Paige-Saunders preconditioned MINRES (`solve_minres_resident`, gap floor 1e-2) for
   * symmetric RHF CPHF Z-vector solves instead of restarted GMRES (#3531). */
  bool use_minres_cphf{true};
  /** Optional retained `X2c1eState` reused directly by ΔSR without rebuilding X2C-1e (#3531). */
  const integrals::X2c1eState* retained_x2c_state{nullptr};
  /** Spin-free X2C-1e / DLU-X2C-1e configuration (used by ΔSR). */
  integrals::X2c1eOptions x2c{};
  /** Host linear algebra plan (OpenBLAS / scalar). */
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Correlation-space frozen-core policy (#3529, Peterson/Hill cc-pVXZ-F12 & W1-F12).
 *
 * Unifies Na, Mg, and Al (Z <= 13) to freeze 1s only (1 spatial orbital) in both
 * valence spaces so shallow 2s2p semi-core electrons are correlated in the main
 * valence space and additive ΔCV vanishes identically on pure Na/Mg/Al systems.
 */
enum class F12FrozenCorePolicy {
  AllActive = 0,
  ValenceFrozenCore = 1,
  ValenceFrozenCoreSpd = 2,
  CoreValenceActive = 3,
};

/** Schema version for the unified Z <= 13 shallow semi-core frozen-core definition (#3529). */
inline constexpr int kF12FrozenCoreDefinitionVersion = 3;

/** Return the frozen spatial orbital count for a single atom under `policy` (#3529). */
[[nodiscard]] std::size_t f12_frozen_core_orbitals_for_atom(
    int atomic_number, int ecp_core_electrons = 0,
    F12FrozenCorePolicy policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd);

/** Return the total frozen spatial orbital count summed over all atoms in `system` (#3529). */
[[nodiscard]] std::size_t f12_frozen_core_orbitals_for_system(
    const core::System& system,
    F12FrozenCorePolicy policy = F12FrozenCorePolicy::ValenceFrozenCoreSpd);

/** Result of a native #3205 core-valence correction ΔCV = E_MP2(CV) - E_MP2(valence)
 * evaluated on the exact same converged DF-RHF determinant and DF factors.
 */
struct DeltaCvResult {
  double hf_energy{0.0};
  double mp2_valence_energy{0.0};
  double mp2_cv_energy{0.0};
  double delta_cv_energy{0.0};
  bool is_unrestricted{false};
  std::size_t n_occ{0};
  std::size_t n_occ_alpha{0};
  std::size_t n_occ_beta{0};
  std::size_t n_frozen_valence{0};
  std::size_t n_frozen_cv{0};
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔCV [3 * n_atoms]. */
  std::vector<double> delta_cv_forces;
  /** Exact analytic Cartesian nuclear forces of valence DF-MP2 correlation [3 * n_atoms]. */
  std::vector<double> mp2_valence_forces;
  /** Exact analytic Cartesian nuclear forces of CV DF-MP2 correlation [3 * n_atoms]. */
  std::vector<double> mp2_cv_forces;
};

/** Result of a native #3205 scalar-relativistic correction ΔSR = E(X2C-1e) - E(nonrel)
 * at both DF-HF and total DF-MP2 levels, with each Hamiltonian using its own converged orbitals
 * while retaining identical scalar ECPs on heavy atoms on both sides.
 */
struct DeltaSrResult {
  double hf_nonrel_energy{0.0};
  double hf_x2c_energy{0.0};
  double delta_sr_hf_energy{0.0};
  double mp2_nonrel_energy{0.0};
  double mp2_x2c_energy{0.0};
  double delta_sr_mp2_corr_energy{0.0};
  double delta_sr_total_energy{0.0};
  bool is_unrestricted{false};
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔSR at DF-HF [3 * n_atoms]. */
  std::vector<double> delta_sr_hf_forces;
  /** Exact analytic Cartesian nuclear forces (-dE/dR) of ΔSR at total DF-MP2 [3 * n_atoms]. */
  std::vector<double> delta_sr_total_forces;
  /** Nonrelativistic total DF-MP2 forces [3 * n_atoms]. */
  std::vector<double> total_nonrel_forces;
  /** Relativistic X2C-1e total DF-MP2 forces [3 * n_atoms]. */
  std::vector<double> total_x2c_forces;
  /** SCF iteration counts for NR and warm-started X2C references (#3531). */
  std::size_t scf_iterations_nonrel{0};
  std::size_t scf_iterations_x2c{0};
  /** True iff the CUDA device path completed without falling back to CPU. */
  bool executed_on_cuda{false};
};

/** Evaluate #3205 same-determinant DF-MP2 core-valence energy and analytic nuclear forces. */
[[nodiscard]] DeltaCvResult compute_delta_cv_df_mp2_cpu(const core::System& obs_system,
                                                        const core::System& df_aux_system,
                                                        const F12CorrectionOptions& options = {});

/** Evaluate #3205 spin-free X2C-1e / DLU-X2C-1e scalar-relativistic ΔSR energy and
 * analytic nuclear forces at DF-HF and total DF-MP2 levels (with NR->SR warm-start).
 */
[[nodiscard]] DeltaSrResult compute_delta_sr_df_mp2_cpu(const core::System& obs_system,
                                                        const core::System& df_aux_system,
                                                        const F12CorrectionOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Evaluate device-resident CUDA DF-MP2 ΔCV energy and analytic nuclear forces using
 * budgeted 4 MiB cuBLAS workspace pools, CudaStackGrowthScope, and device-resident
 * preconditioned MINRES CPHF with bounded CPU fallback (#3531).
 */
[[nodiscard]] DeltaCvResult compute_delta_cv_df_mp2_cuda_device(
    const core::System& obs_system, const core::System& df_aux_system, int device_id,
    const F12CorrectionOptions& options = {});

/** Evaluate device-resident CUDA spin-free X2C-1e / DLU-X2C-1e ΔSR energy and analytic
 * nuclear forces with retained X2c1eState reuse, NR->SR density warm-start, budgeted 4 MiB
 * cuBLAS pools, CudaStackGrowthScope, and device-resident MINRES CPHF (#3531).
 */
[[nodiscard]] DeltaSrResult compute_delta_sr_df_mp2_cuda_device(
    const core::System& obs_system, const core::System& df_aux_system, int device_id,
    const F12CorrectionOptions& options = {});
#endif

/** Evaluate #3202 Kállay (T+) energy and exact cotangents using build-time AOT kernels.
 *
 * Applies Eq. (12)-(13) (DOI 10.1063/5.0057426) with exponent-scaled bilinear arithmetic
 * over packed active occupied orbitals; validates structural-inactivity and nonsingular
 * MP2 denominators for both RHF and UHF spin blocks.
 */
[[nodiscard]] TPlusResult compute_tplus_correction_cpu(std::span<const double> mp2_occ,
                                                       std::span<const double> f12_increment_occ,
                                                       std::span<const double> triples_occ,
                                                       std::span<const bool> inactive_mask = {});

/** Result of energy-only closed-shell RHF singlet Köhn extended-SP (T)-F12 (#3202). */
struct KohnTf12EnergyResult {
  double conventional_triples_energy{0.0};
  double f12_virtual_coupling_energy{0.0};
  double f12_cabs_triples_energy{0.0};
  double total_tf12_energy{0.0};
  std::size_t contraction_work{0};
  /** Explicit name of the retained (T)-F12 term subset (#3588 1.3a). */
  std::string truncation_name;
};

/** Streaming callback filling single-triple `[nv, nv, nx]` slices (`w_cabs`, `v_cabs`)
 * for occupied triple `(i, j, k)` without materializing full `[no, no, no, nv, nv, nx]` tensors. */
using KohnTf12CabsTripleProvider = std::function<void(std::size_t, std::size_t, std::size_t,
                                                      std::span<double>, std::span<double>)>;

/** Evaluate #3202 energy-only closed-shell RHF singlet Köhn extended-SP (T)-F12.
 *
 * Enforces the explicit #3202 contract:
 * - Closed-shell RHF singlet only (`is_closed_shell_singlet = true`); rejects UHF.
 * - Energy-only (`request_forces = false`); rejects explicit (T)-F12 force requests.
 * - Reduces identically to conventional closed-shell RCCSD(T) when both the virtual geminal
 *   coupling intermediates (`f_virt_cabs`, `c_tilde`) and the CABS triples block (`w_cabs`,
 *   `v_cabs`, or streaming `cabs_triple_provider`) vanish (or `n_cabs == 0`). Both F12 blocks
 *   are independently optional.
 *
 * Input layouts (row-major FP64, active occupied `no`, virtual `nv`, CABS `nx`):
 * - `eps_occ`: `[no]`, `eps_vir`: `[nv]`, `eps_cabs`: `[nx]`
 * - `t1`: `[no, nv]`, `t2`: `[no, no, nv, nv]`
 * - `v_ovov`: `[no, nv, no, nv]` representing `(ia|jb)`
 * - `v_vvvo`: `[nv, nv, nv, no]` representing `(ab|ci)`
 * - `v_ooov`: `[no, no, no, nv]` representing `(ij|ka)`
 * - `f_virt_cabs`: `[no, nv, nv, nx]` (optional empty -> zero geminal coupling)
 * - `c_tilde`: `[no, no, nx, nv]` (optional empty -> zero geminal coupling)
 * - `w_cabs`, `v_cabs`: `[no, no, no, nv, nv, nx]` (optional empty; mutually exclusive with
 *   `cabs_triple_provider`)
 * - `cabs_triple_provider`: optional streaming callback filling `[nv, nv, nx]` slices per
 *   `(i, j, k)` triple with `O(nv^2 * nx)` working memory (#3588 1.3a)
 */
[[nodiscard]] KohnTf12EnergyResult compute_kohn_tf12_energy_cpu(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_cabs, std::span<const double> eps_occ,
    std::span<const double> eps_vir, std::span<const double> eps_cabs, std::span<const double> t1,
    std::span<const double> t2, std::span<const double> v_ovov, std::span<const double> v_vvvo,
    std::span<const double> v_ooov, std::span<const double> f_virt_cabs = {},
    std::span<const double> c_tilde = {}, std::span<const double> w_cabs = {},
    std::span<const double> v_cabs = {}, bool is_closed_shell_singlet = true,
    bool request_forces = false, const tensor::CpuLinalgPlan& linalg_plan = {},
    const KohnTf12CabsTripleProvider& cabs_triple_provider = {});

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_CORRECTIONS_HPP
