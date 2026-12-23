#ifndef GENERATIVEQC_INTEGRALS_EXTERNAL_ELECTROSTATICS_HPP
#define GENERATIVEQC_INTEGRALS_EXTERNAL_ELECTROSTATICS_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"

namespace generativeqc::integrals {

/** Validate external point charges and optional periodic Mulliken embedding
 * against the QM system geometry. Rejects nonfinite values, point charges
 * coincident with QM nuclei, and asymmetric periodic image-response matrices. */
bool validate_external_electrostatics(const core::System& system, std::string* detail = nullptr);

/** Nuclear-to-external-point-charge Coulomb repulsion energy (Hartree):
 *   sum_{I,m} Z_I^ion * q_m / |R_I - R_m|. */
[[nodiscard]] double external_point_charge_nuclear_energy(const core::System& system);

/** Add external point-charge core potential V_ext and nuclear-point repulsion
 * into a Cartesian-AO one-electron Hcore matrix and scalar nuclear_repulsion.
 *
 * V_ext(i, j) = -sum_m q_m <i | 1 / |r - R_m| | j>
 *
 * Leaves hcore_derivative untouched so force paths never double-count external
 * point charges; analytic external gradients are evaluated post-SCF via
 * evaluate_external_point_charge_gradients_cpu / _cuda.
 */
void add_external_point_charge_one_electron_cartesian(const core::System& system,
                                                      std::vector<double>& hcore_cartesian,
                                                      double& nuclear_repulsion);

/** Evaluate analytic QM and MM energy gradients (+dE/dR, Hartree/Bohr) from
 * real-space external point charges at the converged total AO density D:
 *
 *   qm_gradient_add[3*I + a] += d/dR_{I,a} [E_nuc(QM-MM) + Tr(D V_ext)]
 *   mm_gradient_out[3*m + a]  = d/dR_{m,a} [E_nuc(QM-MM) + Tr(D V_ext)]
 *
 * Uses local 6-slot translational-invariant Jets so sum(dE/dR_qm) + sum(dE/dR_mm) = 0
 * to machine precision without forming coordinate-major AO tensors.
 */
void evaluate_external_point_charge_gradients_cpu(const core::System& system,
                                                  std::span<const double> total_density,
                                                  std::vector<double>& qm_gradient_add,
                                                  std::vector<double>& mm_gradient_out);

/** Pull back a public (Cartesian or spherical) AO density matrix to Cartesian AOs. */
[[nodiscard]] std::vector<double> pullback_public_density_to_cartesian(
    const core::System& system, std::span<const double> public_density);

#if GENERATIVEQC_HAS_CUDA
/** CUDA-accelerated external point-charge one-electron V_ext + nuclear repulsion.
 * Falls back transparently to CPU for shells with angular momentum l > 3. */
bool add_external_point_charge_one_electron_cartesian_cuda(int device_id,
                                                           const core::System& system,
                                                           std::vector<double>& hcore_cartesian,
                                                           double& nuclear_repulsion,
                                                           std::string& detail);

/** CUDA-accelerated analytic QM and MM gradients (+dE/dR) for real-space external
 * point charges. Falls back transparently to CPU for shells with l > 3. */
bool evaluate_external_point_charge_gradients_cuda(int device_id, const core::System& system,
                                                   std::span<const double> total_density,
                                                   std::vector<double>& qm_gradient_add,
                                                   std::vector<double>& mm_gradient_out,
                                                   std::string& detail);
#endif

/** Map each public AO index to its owning QM atom index. */
[[nodiscard]] std::vector<std::uint32_t> public_ao_atom_indices(const core::System& system);

/** Compute the symmetric square root S^{1/2} = U diag(sqrt(lambda)) U^T of a
 * row-major symmetric positive-definite AO overlap matrix S (n x n). */
[[nodiscard]] std::vector<double> compute_overlap_sqrt(std::span<const double> overlap,
                                                       std::size_t n);

/** Compute Mulliken atomic charges q_I = Z_I^ion - sum_{mu in I} (D S)_{mu,mu}
 * from total AO density D = P_alpha + P_beta and symmetric overlap S. */
[[nodiscard]] std::vector<double> compute_mulliken_charges(const core::System& system,
                                                           std::span<const double> total_density,
                                                           std::span<const double> overlap);

struct PeriodicMullikenEvaluation {
  /** E_per = q^T b + 0.5 * q^T A q (Hartree). */
  double energy{};
  /** Tr(D * dF_per) = -sum_I (Z_I^ion - q_I) * V_I (Hartree). */
  double fock_density_dot{};
  /** Variational periodic atomic charges (Lowdin when periodic embedding is active,
   * Mulliken otherwise). Lowdin populations n_mu = (S^{1/2} D S^{1/2})_{mu,mu} in [0, 2]
   * prevent variational charge collapse on diffuse basis sets (e.g. ma-def2-svp-pol). */
  std::vector<double> mulliken_charges;
  /** V_I = b_I + (A q)_I (Hartree). */
  std::vector<double> atom_potential;
};

/** Evaluate self-consistent periodic Lowdin embedding energy and accumulate
 *   dF = -S^{1/2} diag(V_{atom(mu)}) S^{1/2}
 * into any non-empty Fock output span(s). When periodic embedding is inactive,
 * returns standard Mulliken charges with zero periodic energy/Fock shift. */
[[nodiscard]] PeriodicMullikenEvaluation evaluate_periodic_mulliken(
    const core::System& system, std::span<const double> total_density,
    std::span<const double> overlap, std::span<double> fock_add_alpha = {},
    std::span<double> fock_add_beta = {});

/** Add the explicit fixed-density overlap-derivative nuclear gradient of
 * periodic Lowdin E_per = q^T b + 0.5 * q^T A q via the exact Daleckii-Krein
 * Frechet derivative of S^{1/2} into qm_gradient_add (+dE/dR, Hartree/Bohr). */
void add_periodic_mulliken_nuclear_gradient(const core::System& system,
                                            std::span<const double> total_density,
                                            std::span<const double> overlap,
                                            std::span<const double> atom_potential,
                                            std::vector<double>& qm_gradient_add);

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_EXTERNAL_ELECTROSTATICS_HPP
