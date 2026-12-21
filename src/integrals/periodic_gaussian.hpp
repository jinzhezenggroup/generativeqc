#ifndef GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP
#define GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"

namespace generativeqc::integrals {

/** Deterministic Gamma-point periodic one-electron operators (overlap, kinetic,
 * Ewald-split electron-nuclear attraction, and ion-ion Ewald energy).
 *
 * All matrices are row-major nbf x nbf FP64 in the public AO basis ordering
 * (Cartesian or real-spherical) matching molecular GenerativeQC conventions.
 */
struct PeriodicOneElectronGamma {
  std::size_t nbf{};
  std::vector<double> overlap;
  std::vector<double> kinetic;
  std::vector<double> nuclear;
  double ion_ewald_energy{};
  double ewald_eta{};
};

/** Options controlling periodic Gamma-point Gaussian integrals and RS-GDF. */
struct PeriodicGaussianOptions {
  /** Screening tolerance for real-space and reciprocal-space lattice sums. */
  double screening_tolerance{1.0e-13};
  /** Optional positive override for nuclear/ion Ewald splitting eta (Bohr^-1). */
  double ewald_eta_override{0.0};
  /** Optional positive override for RS-GDF Coulomb range-separation omega (Bohr^-1). */
  double df_omega_override{0.0};
  /** Relative eigenvalue threshold for the diagonally equilibrated periodic DF Coulomb metric
   * inverse. */
  double df_metric_threshold{1.0e-9};
  /** Maximum retained memory (bytes) for the Gamma-point 3-center DF tensor.
   * Zero selects the default bounded 512 MiB cap. */
  std::size_t df_memory_budget_bytes{512ull * 1024ull * 1024ull};
};

/** Build a deterministic PySCF-compatible even-tempered auxiliary basis
 * (uncontracted spherical Gaussians, beta = 2.0) covering all orbital shell
 * products of `orbital_system`. */
bool make_even_tempered_auxiliary_basis(const core::System& orbital_system,
                                        core::System& aux_system, std::string& error,
                                        double beta = 2.0);

/** Compute the exact 3-D neutral-cell ion-ion Ewald energy (Hartree) using
 * tinfoil (G = 0 omitted) boundary conditions with neutralizing background
 * -pi/(2 V eta^2) (sum_I Z_I)^2. Matches pyscf.pbc.gto.Cell.energy_nuc(). */
bool evaluate_periodic_ion_ewald(const core::PeriodicCell& cell,
                                 const std::vector<core::Atom>& atoms, double eta_override,
                                 double tolerance, double& energy_out, double& eta_used,
                                 std::string& error);

/** Build Gamma-point periodic overlap S, kinetic T, exact Ewald-split
 * electron-nuclear attraction V_nuc (G = 0 omitted), and ion-ion Ewald energy. */
bool build_periodic_one_electron_gamma(const core::PeriodicCell& cell,
                                       const core::System& orbital_system,
                                       const PeriodicGaussianOptions& options,
                                       PeriodicOneElectronGamma& out, std::string& error);

/** Bounded Gamma-point Range-Separated Periodic Gaussian Density Fitting
 * (RS-GDF) Coulomb builder.
 *
 * Evaluates exact G != 0 periodic 2-center metric (P|Q) and 3-center integrals
 * (mu nu|P) by splitting 1/r = erfc(omega r)/r (real space via positive-interval
 * short-range radial moments) + erf(omega r)/r (exact analytical Gaussian
 * Fourier transform in reciprocal space) minus the exact G = 0 background
 * -pi/(V omega^2) Q_P Q_Q (and -pi/(V omega^2) S_{mu nu} Q_P).
 *
 * Both (P|Q) and (mu nu|P) are mathematically independent of omega.
 */
struct PeriodicRsGdfGamma {
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t nbf_pair{};
  double omega{};
  std::size_t retained_bytes{};

  /** Symmetric packed-pair x naux 3-center integrals (mu >= nu, row-major). */
  std::vector<double> three_center_packed;
  /** Half-transformed DF factor L = (mu nu | P) * M^{-1/2} [nbf_pair x metric_rank]
   * so J[D] = L * (L^T * D_packed) is strictly PSD with sqrt(kappa) conditioning. */
  std::vector<double> three_center_fit;
  /** Symmetric naux x naux periodic Coulomb metric (P|Q)_{G!=0}. */
  std::vector<double> metric;
  /** Pseudoinverse of metric via equilibrated eigendecomposition. */
  std::vector<double> metric_inverse;
  std::size_t metric_rank{};

  /** Build the periodic Coulomb matrix J[D] (row-major nbf x nbf) for a
   * symmetric Gamma-point AO density matrix D. */
  bool build_coulomb_j(const std::vector<double>& density, std::vector<double>& j_matrix,
                       std::string& error) const;
};

/** Construct the Gamma-point RS-GDF Coulomb engine with explicit byte accounting. */
bool build_periodic_rs_gdf_gamma(const core::PeriodicCell& cell, const core::System& orbital_system,
                                 const core::System& auxiliary_system,
                                 const std::vector<double>& overlap,
                                 const PeriodicGaussianOptions& options, PeriodicRsGdfGamma& out,
                                 std::string& error);

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP
