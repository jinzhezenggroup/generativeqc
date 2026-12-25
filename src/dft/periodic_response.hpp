#ifndef GENERATIVEQC_DFT_PERIODIC_RESPONSE_HPP
#define GENERATIVEQC_DFT_PERIODIC_RESPONSE_HPP

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "dft/dispersion/periodic_dispersion.hpp"
#include "dft/periodic_rks.hpp"
#include "generativeqc/c_api/types.h"

namespace generativeqc::dft {

/** Solver options for periodic CPKS HVP and primitive-cell q-point DFPT. */
struct PeriodicResponseOptions {
  double tolerance{1.0e-9};
  unsigned max_iterations{64};
  std::uint64_t dispersion_maximum_bytes{0};
  bool use_cuda{false};
  int device_id{0};
};

/** Output from native matrix-free periodic CPKS HVP (P8.1). */
struct PeriodicCpksHvpResult {
  bool converged{false};
  generativeqc_status failure_status{GENERATIVEQC_STATUS_SUCCESS};
  unsigned iterations{0};
  double residual{0.0};
  /** Hessian-vector product (d^2 E / dR^2) * v [3 * nat] (Hartree / Bohr^2 for dimensionless v). */
  std::vector<double> hvp;
};

/** Output from native primitive-cell q-point DFPT force-constant calculation (P8.3). */
struct PeriodicDfptQPointResult {
  bool converged{false};
  generativeqc_status failure_status{GENERATIVEQC_STATUS_SUCCESS};
  unsigned total_iterations{0};
  double max_residual{0.0};
  /** Pre-symmetrization Hermiticity residual max |Phi_raw(q) - Phi_raw(q)^H| (Hartree / Bohr^2). */
  double raw_symmetry_error{0.0};
  std::size_t natoms{0};
  /** Row-major (3 * nat) x (3 * nat) Hermitian cell-origin force-constant matrix
   * Phi(q) = sum_R Phi(0 k1 alpha, R k2 beta) exp(+i q.R) (Hartree / Bohr^2). */
  std::vector<std::complex<double>> force_constants_q;
};

/** Compute an analytic periodic Kohn-Sham atomic HVP (H @ v) via matrix-free
 * Sternheimer CPKS linear response from a converged periodic SCF state without
 * re-solving SCF on displaced geometries. */
bool solve_periodic_cpks_hvp(const core::System& orbital_system,
                             const core::System* auxiliary_basis,
                             const PeriodicRksOptions& rks_options,
                             const PeriodicRksResult& converged_scf,
                             const std::optional<methods::named_ks::Dispersion>& dispersion,
                             const std::vector<double>& direction,
                             const PeriodicResponseOptions& response_options,
                             PeriodicCpksHvpResult& result, std::string& error);

/** Compute the primitive-cell harmonic force-constant matrix Phi(q) at an
 * arbitrary fractional wavevector `q_fractional` via primitive-cell DFPT
 * linear response without supercell expansion. */
bool solve_periodic_dfpt_qpoint(const core::System& orbital_system,
                                const core::System* auxiliary_basis,
                                const PeriodicRksOptions& rks_options,
                                const PeriodicRksResult& converged_scf,
                                const std::optional<methods::named_ks::Dispersion>& dispersion,
                                const std::array<double, 3>& q_fractional,
                                const PeriodicResponseOptions& response_options,
                                PeriodicDfptQPointResult& result, std::string& error);

}  // namespace generativeqc::dft

#endif  // GENERATIVEQC_DFT_PERIODIC_RESPONSE_HPP
