#ifndef GENERATIVEQC_DFT_PERIODIC_RKS_HPP
#define GENERATIVEQC_DFT_PERIODIC_RKS_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "dft/grid.hpp"
#include "integrals/periodic_gaussian.hpp"

namespace generativeqc::dft {

/** Options controlling CPU Gamma-point periodic RKS PBE execution. */
struct PeriodicRksOptions {
  unsigned max_iterations{100};
  unsigned diis_history{8};
  double energy_tolerance{1.0e-9};
  double density_tolerance{1.0e-6};
  double screening_tolerance{1.0e-13};
  /** Canonical overlap orthogonalization cutoff (matches PySCF lindep=1e-7). */
  double overlap_lindep_threshold{1.0e-7};
  /** Periodic Becke quadrature level (matches Treutler level 3 default). */
  unsigned grid_level{kDefaultTreutlerLevel};
  /** Optional explicit grid specification (used for Bragg partition radii). */
  GridSpec grid_spec{default_grid_spec()};
  /** Optional positive overrides for Ewald/RS-GDF verification. */
  double ewald_eta_override{0.0};
  double df_omega_override{0.0};
  double df_metric_threshold{1.0e-9};
  std::size_t df_memory_budget_bytes{512ull * 1024ull * 1024ull};
};

/** Decomposed result and diagnostics from Gamma-point periodic RKS PBE. */
struct PeriodicRksResult {
  bool converged{false};
  unsigned iterations{0};
  double total_energy{};
  double ion_ewald_energy{};
  double kinetic_energy{};
  double nuclear_energy{};
  double hartree_energy{};
  double xc_energy{};
  double energy_change{};
  double density_rms{};
  double residual_rms{};
  double electron_count{};
  double quadrature_electrons{};
  double ewald_eta{};
  double df_omega{};
  std::size_t grid_points{};
  std::size_t canonical_mo_count{};
  std::size_t df_retained_bytes{};
  std::vector<double> density;
  std::vector<double> fock;
  std::vector<double> orbital_energies;
};

/** Run native CPU Gamma-point all-electron periodic RKS PBE using:
 *  - generic PeriodicCell lattice transforms,
 *  - exact Ewald-split one-electron operators (S, T, V_nuc, E_ion),
 *  - bounded Range-Separated Periodic Gaussian Density Fitting (RS-GDF) J[D],
 *  - periodic Becke unit-cell quadrature feeding the shared compiler-owned
 *    generativeqc::dft::point::evaluate PBE XC evaluator, and
 *  - canonical Lowdin orthogonalization with DIIS acceleration.
 */
bool run_periodic_pbe_rks_cpu(const core::System& orbital_system,
                              const core::System* auxiliary_basis,
                              const PeriodicRksOptions& options, PeriodicRksResult& result,
                              std::string& error);

}  // namespace generativeqc::dft

#endif  // GENERATIVEQC_DFT_PERIODIC_RKS_HPP
