#ifndef GENERATIVEQC_INTEGRALS_X2C_1E_HPP
#define GENERATIVEQC_INTEGRALS_X2C_1E_HPP

#include <cstddef>
#include <span>
#include <vector>

#include "core/types.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::integrals {

/** Relativistic one-electron AO integrals (S, T, V, W = p·V·p, optional scalar ECP)
 * and their exact analytic nuclear derivatives for spin-free X2C-1e / DLU-X2C-1e (#3205).
 */
struct RelativisticOneElectronData {
  std::size_t nbf{0};
  std::size_t ncoord{0};
  double nuclear_repulsion{0.0};
  std::vector<double> nuclear_repulsion_derivative;
  std::vector<double> overlap;
  std::vector<double> kinetic;
  std::vector<double> nuclear;
  std::vector<double> pvp;
  std::vector<double> ecp;
  std::vector<double> overlap_derivative;
  std::vector<double> kinetic_derivative;
  std::vector<double> nuclear_derivative;
  std::vector<double> pvp_derivative;
  std::vector<double> ecp_derivative;
};

/** Evaluate S, T, V, optional W = p·V·p, and optional ECP with exact Jet nuclear derivatives.
 * Passing `include_pvp = false` skips all p·V·p attraction recurrences (used for the public
 * contracted basis when X2C decoupling operates on the uncontracted working basis).
 */
[[nodiscard]] RelativisticOneElectronData build_relativistic_one_electron_integrals(
    const core::System& system, bool include_derivatives = true, bool include_pvp = true);

/** Configuration for spin-free one-electron X2C / DLU-X2C Hamiltonian construction (#3205).
 *
 * - `dlu = true`: Diagonal Local approximation to the Unitary decoupling transformation
 *   (Peng, Middendorf, Weigend, Reiher, J. Chem. Phys. 138, 184105 (2013)). Atomic
 *   decoupling blocks (X_A, R_A) are built from isolated all-electron atoms; atoms carrying
 *   a scalar ECP use kinetic operator block `X_A = I`, `p·V·p` operator block `X_W,A = 0`,
 *   and renormalization `R_A = I`. This reproduces `T + V` on the scalar-ECP diagonal block
 *   before adding the residual ECP, keeping identical ECPs on both nonrelativistic and
 *   relativistic sides without double-counting relativistic core effects.
 * - `dlu = false`: Full molecular spin-free X2C-1e decoupling matching PySCF `sfx2c1e()`,
 *   with exact Cheng-Gauss analytic nuclear derivatives of X and R.
 * - `uncontract = true`: Decontract shells (deduplicating identical exponents per atom/l)
 *   before solving the modified Dirac equation and contract h^{X2C} back to the public AO
 *   basis, matching PySCF's default `xuncontract=True`.
 */
struct X2c1eOptions {
  /** Speed of light in atomic units (CODATA / PySCF `lib.param.LIGHT_SPEED`). */
  double speed_of_light{137.03599967994};
  /** Use atomic-block DLU-X2C-1e (`true`) or full molecular X2C-1e (`false`). */
  bool dlu{true};
  /** Decontract primitive shells prior to X2C-1e decoupling. */
  bool uncontract{true};
  /** Minimum eigenvalue threshold for metric/kinetic inverse square roots. */
  double eigenvalue_threshold{1.0e-12};
  /** Host linear algebra plan (OpenBLAS / scalar). */
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Spin-free X2C-1e / DLU-X2C-1e one-electron Hamiltonian and exact nuclear derivatives. */
struct X2c1eState {
  std::size_t nbf{0};
  std::size_t nbf_decoupled{0};
  std::size_t ncoord{0};
  bool dlu{true};
  bool uncontracted{true};
  double speed_of_light{137.03599967994};
  double nuclear_repulsion{0.0};
  std::vector<double> nuclear_repulsion_derivative;
  /** Public-AO overlap matrix S [nbf, nbf]. */
  std::vector<double> overlap;
  /** Public-AO overlap nuclear derivatives dS/dR [ncoord, nbf, nbf]. */
  std::vector<double> overlap_derivative;
  /** Nonrelativistic public-AO core Hamiltonian T + V + V_ECP [nbf, nbf]. */
  std::vector<double> hcore_nonrel;
  /** Nonrelativistic core Hamiltonian derivatives [ncoord, nbf, nbf]. */
  std::vector<double> hcore_nonrel_derivative;
  /** Spin-free X2C-1e / DLU-X2C-1e public-AO core Hamiltonian [nbf, nbf]. */
  std::vector<double> hcore_x2c;
  /** Exact analytic nuclear derivatives dh^{X2C}/dR [ncoord, nbf, nbf]. */
  std::vector<double> hcore_x2c_derivative;

  /** Compute Δh_SR = h^{X2C} - h^{NR} [nbf, nbf] (identical scalar ECP cancels out). */
  [[nodiscard]] std::vector<double> hcore_delta() const {
    std::vector<double> delta(hcore_x2c.size(), 0.0);
    for (std::size_t k = 0; k < delta.size() && k < hcore_nonrel.size(); ++k) {
      delta[k] = hcore_x2c[k] - hcore_nonrel[k];
    }
    return delta;
  }

  /** Approximate host bytes retained by this X2c1eState (#3531). */
  [[nodiscard]] std::size_t retained_bytes() const noexcept {
    return sizeof(double) *
           (nuclear_repulsion_derivative.size() + overlap.size() + overlap_derivative.size() +
            hcore_nonrel.size() + hcore_nonrel_derivative.size() + hcore_x2c.size() +
            hcore_x2c_derivative.size());
  }
};

/** Contract a symmetric public-AO weight matrix `weight_ao` `[nbf, nbf]` against the
 * retained `X2c1eState`'s relativistic delta-hcore derivative `d/dR Tr(W * (h^{X2C} - h^{NR}))`
 * (`[ncoord]`), returning zero when `hcore_x2c_derivative` is identical to
 * `hcore_nonrel_derivative`.
 */
[[nodiscard]] std::vector<double> contract_weighted_x2c1e_delta_hcore_derivative(
    const X2c1eState& state, std::span<const double> weight_ao);

/** Build spin-free X2C-1e or DLU-X2C-1e one-electron Hamiltonian and optional
 * exact analytic nuclear derivatives (#3205).
 */
[[nodiscard]] X2c1eState build_x2c_1e_state(const core::System& system,
                                            bool include_derivatives = true,
                                            const X2c1eOptions& options = {});

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_X2C_1E_HPP
