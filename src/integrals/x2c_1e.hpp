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

/** Spin-free one-electron X2C Hamiltonian variant (#3205, #3588 Track D). */
enum class X2c1eVariant {
  /** Atomic-block DLU decoupling with local atomic renormalization R = (+) R_A (`dlu_local_r`).
   * Scalar-ECP atoms stay nonrelativistic (X_A = I, X_W,A = 0, R_A = I), and dX/dR = dR/dR = 0. */
  DluLocalR,
  /** Atomic-block DLU decoupling X = (+) X_A (scalar-ECP atoms: X_A = I, X_W,A = 0) with full
   * molecular renormalization R = S^{-1/2} (S^{-1/2} S_nesc S^{-1/2})^{-1/2} S^{1/2} and exact
   * Daleckii-Krein dR/dR nuclear derivatives (`dlu_molecular_r`). */
  DluMolecularR,
  /** Full molecular spin-free X2C-1e decoupling matching PySCF `sfx2c1e()` (`full_x2c_1e`),
   * with exact Cheng-Gauss dX/dR and dR/dR nuclear derivatives. Rejected on mixed AE/ECP systems
   * to prevent double-counting scalar relativity on ECP centers. */
  FullX2c1e,
};

/** Configuration for spin-free one-electron X2C / DLU-X2C Hamiltonian construction (#3205, #3588).
 */
struct X2c1eOptions {
  /** Speed of light in atomic units (CODATA / PySCF `lib.param.LIGHT_SPEED`). */
  double speed_of_light{137.03599967994};
  /** One-electron X2C decoupling / renormalization variant (`DluLocalR`, `DluMolecularR`,
   * or `FullX2c1e`). */
  X2c1eVariant variant{X2c1eVariant::DluLocalR};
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
  X2c1eVariant variant{X2c1eVariant::DluLocalR};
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
