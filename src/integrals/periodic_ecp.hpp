#ifndef GENERATIVEQC_INTEGRALS_PERIODIC_ECP_HPP
#define GENERATIVEQC_INTEGRALS_PERIODIC_ECP_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"

namespace generativeqc::integrals {

/** Returns true if any atom carries an effective core potential or residual
 * ECP Gaussian terms. */
[[nodiscard]] bool system_has_ecp(const core::System& system) noexcept;

/** Accumulate periodic residual ECP Bloch matrix elements V_ecp(k) into
 * `nuclear_k` (one row-major nbf x nbf Hermitian matrix per k-point).
 *
 * The ionic Coulomb tail -Z_eff / r is already evaluated by periodic nuclear
 * attraction using `atom.ionic_charge()`; this routine adds the short-range
 * local and semilocal angular-momentum projector terms using the shared
 * generated ECP radial/angular quadrature kernels across periodic AO images.
 */
bool add_periodic_ecp_kpoints(const core::PeriodicCell& cell, const core::System& system,
                              const std::vector<core::PeriodicKPoint>& kpoints,
                              double screening_tolerance,
                              std::vector<std::vector<std::complex<double>>>& nuclear_k,
                              std::string& error);

/** Gamma-point overload accumulating real symmetric V_ecp into `nuclear`. */
bool add_periodic_ecp_gamma(const core::PeriodicCell& cell, const core::System& system,
                            double screening_tolerance, std::vector<double>& nuclear,
                            std::string& error);

/** Accumulate exact analytic periodic residual ECP nuclear gradient dE_ecp/dR
 * [3 * nat] (Hartree/Bohr) and/or homogeneous strain derivative
 * dE_ecp/d(eps_{a,b}) [9, row-major] (Hartree) for total Bloch density
 * matrices `densities_k` (for UKS, pass D_alpha(k) + D_beta(k)).
 * Either output pointer may be null.
 */
bool add_periodic_ecp_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& system,
    const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k, double screening_tolerance,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error);

/** Gamma-point overload accumulating analytic residual ECP nuclear gradient
 * and/or homogeneous strain derivative for real symmetric density `density`. */
bool add_periodic_ecp_gamma_derivatives(const core::PeriodicCell& cell, const core::System& system,
                                        const std::vector<double>& density,
                                        double screening_tolerance, std::vector<double>* grad_out,
                                        std::array<double, 9>* strain_grad_out, std::string& error);

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_PERIODIC_ECP_HPP
