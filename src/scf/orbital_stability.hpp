#ifndef GENERATIVEQC_SCF_ORBITAL_STABILITY_HPP
#define GENERATIVEQC_SCF_ORBITAL_STABILITY_HPP

#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::scf {

/** Outcome of an internal real UHF/RHF orbital Hessian stability analysis (#3203).
 *
 * A finite sampled subspace search without a certified complement bound never
 * reports `CertifiedStable`; it returns `InconclusiveSubspaceLimit` when no
 * negative curvature is found inside the sampled subspace.
 */
enum class OrbitalStabilityStatus {
  CertifiedStable,
  Unstable,
  InconclusiveSubspaceLimit,
};

/** Controls for Seeger-Pople internal orbital stability analysis (#3203). */
struct UhfStabilityOptions {
  /** Maximum number of occupied-virtual rotation directions searched. */
  std::size_t max_subspace_directions{60};
  /** Eigenvalues strictly below `-instability_threshold` are classified unstable. */
  double instability_threshold{1.0e-5};
  /** Davidson residual tolerance on the lowest Ritz pair. */
  double davidson_residual_tolerance{1.0e-7};
  /** Maximum Davidson iterations when total rotation dimension exceeds subspace cap. */
  std::size_t max_davidson_iterations{100};
  /** Host linear algebra plan (OpenBLAS / scalar). */
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Result of a Seeger-Pople internal orbital stability check. */
struct UhfStabilityResult {
  OrbitalStabilityStatus status{OrbitalStabilityStatus::InconclusiveSubspaceLimit};
  double lowest_eigenvalue{0.0};
  double residual_norm{0.0};
  std::size_t total_rotation_dim{0};
  std::size_t searched_subspace_dim{0};
  bool full_space_certified{false};
  /** Lowest-eigenvalue direction [alpha (n_occ_a * n_vir_a) | beta (n_occ_b * n_vir_b)]. */
  std::vector<double> lowest_eigenvector;
};

/** Matrix-free linear operator interface for generic stability checks (including
 * synthetic negative-control tests such as the 61-direction counterexample).
 */
using StabilityMatrixAction = std::function<std::vector<double>(std::span<const double>)>;

/** Compute the symmetric inverse square root S^{-1/2} [nbf, nbf] of an AO overlap matrix. */
[[nodiscard]] std::vector<double> symmetric_overlap_inv_sqrt(
    std::span<const double> overlap, std::size_t nbf, double eigenvalue_threshold = 1.0e-10,
    const tensor::CpuLinalgPlan& plan = {});

/** Compute the physical commutator infinity norm in the symmetric orthonormal frame:
 * `|| S^{-1/2} (F D S - S D F) S^{-1/2} ||_inf`.
 *
 * Unlike the raw AO commutator `||F D S - S D F||_inf`, this catches sizable
 * orbital gradients hidden by an ill-conditioned diffuse AO metric (#3203).
 */
[[nodiscard]] double orthonormal_physical_commutator_norm(
    std::span<const double> fock, std::span<const double> density, std::span<const double> overlap,
    std::span<const double> sym_inv_sqrt, std::size_t nbf, const tensor::CpuLinalgPlan& plan = {});

/** Apply the exact density-fitted Seeger-Pople real internal UHF stability
 * matrix `M = A + B` to a concatenated orbital rotation vector `[x_alpha | x_beta]`:
 *
 *   ((A+B) x)^sigma_{ia} = (eps^sigma_a - eps^sigma_i) x^sigma_{ia}
 *     + 2 sum_{tau, jb} (ia|jb)^{sigma,tau} x^tau_{jb}
 *     - sum_{jb} [(ij|ab)^sigma + (ib|ja)^sigma] x^sigma_{jb}
 *
 * Inputs `b_alpha` and `b_beta` are MO-transformed whitened DF three-center
 * tensors of shape `[n_aux, n_mo, n_mo]` satisfying `(pq|rs) = sum_P B_{P,pq} B_{P,rs}`.
 */
[[nodiscard]] std::vector<double> apply_df_uhf_stability_hessian(
    std::size_t n_aux, std::size_t n_mo, std::size_t n_occ_a, std::size_t n_occ_b,
    std::span<const double> eps_a, std::span<const double> eps_b, std::span<const double> b_alpha,
    std::span<const double> b_beta, std::span<const double> trial_vec,
    const tensor::CpuLinalgPlan& plan = {});

/** Run internal stability eigenvalue search on an arbitrary symmetric linear operator
 * with explicit diagonal preconditioner and strict certified-vs-inconclusive accounting.
 */
[[nodiscard]] UhfStabilityResult check_internal_stability_operator(
    std::span<const double> diagonal, const StabilityMatrixAction& action,
    const UhfStabilityOptions& options = {});

/** Run Seeger-Pople internal real UHF stability check on a converged DF-UHF state. */
[[nodiscard]] UhfStabilityResult check_df_uhf_internal_stability(
    std::size_t n_aux, std::size_t n_mo, std::size_t n_occ_a, std::size_t n_occ_b,
    std::span<const double> eps_a, std::span<const double> eps_b, std::span<const double> b_alpha,
    std::span<const double> b_beta, const UhfStabilityOptions& options = {});

/** Apply an exact orthogonal orbital rotation `C' = C exp(step * K)` for one spin
 * channel, where `K` is the antisymmetric matrix built from `rotation_ov` `[n_occ, n_vir]`.
 */
[[nodiscard]] std::vector<double> rotate_mo_coefficients_orthogonal(
    std::span<const double> mo_coeff, std::size_t nbf, std::size_t n_mo, std::size_t n_occ,
    std::span<const double> rotation_ov, double step, const tensor::CpuLinalgPlan& plan = {});

/** Options for end-to-end DF-UHF with orthonormal commutator convergence and
 * optional internal stability checking + downhill determinant restart (#3203).
 */
struct DfUhfStabilitySolveOptions {
  double metric_relative_threshold{1.0e-10};
  double scf_energy_tolerance{1.0e-12};
  double scf_orthonormal_commutator_tolerance{1.0e-9};
  std::size_t scf_max_iterations{128};
  bool check_internal_stability{true};
  bool follow_instability{true};
  std::size_t max_stability_restarts{4};
  double downhill_step{0.35};
  UhfStabilityOptions stability{};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Complete converged DF-UHF state with orthonormal commutator and stability diagnostics. */
struct DfUhfStabilitySolveResult {
  double total_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ_a{0};
  std::size_t n_occ_b{0};
  std::size_t scf_iterations{0};
  std::size_t stability_restarts{0};
  double max_orthonormal_commutator{0.0};
  UhfStabilityResult stability;
  std::vector<double> c_alpha;    // [nbf, n_mo]
  std::vector<double> c_beta;     // [nbf, n_mo]
  std::vector<double> eps_alpha;  // [n_mo]
  std::vector<double> eps_beta;   // [n_mo]
};

/** Solve DF-UHF on CPU with symmetric-orthogonalizer commutator convergence and
 * optional Seeger-Pople internal stability check + downhill restart (#3203).
 */
[[nodiscard]] DfUhfStabilitySolveResult run_df_uhf_with_stability_cpu(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const DfUhfStabilitySolveOptions& options = {});

}  // namespace generativeqc::scf

#endif  // GENERATIVEQC_SCF_ORBITAL_STABILITY_HPP
