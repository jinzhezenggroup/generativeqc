#ifndef GENERATIVEQC_DFT_PERIODIC_RKS_HPP
#define GENERATIVEQC_DFT_PERIODIC_RKS_HPP

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "core/types.hpp"
#include "dft/grid.hpp"
#include "dft/xc.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "molecule/basis.hpp"

namespace generativeqc::dft {

/** XC functional admitted by the periodic all-electron RKS solver. */
enum class PeriodicXcFunctional : std::uint8_t {
  Pbe = 0,
  R2scan = 1,
  Pbe0 = 2,
  Hse06 = 3,
  Program = 4,
};

/** Options controlling CPU/CUDA Gamma-point periodic RKS (PBE / r2SCAN) execution. */
struct PeriodicRksOptions {
  PeriodicXcFunctional xc_functional{PeriodicXcFunctional::Pbe};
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
  /** When true, also compute exact analytic periodic atomic forces (-dE/dR). */
  bool compute_forces{false};
  /** When true, also compute exact analytic Cauchy stress (1/V) dE/d(eps) [3x3]. */
  bool compute_stress{false};
  /** When true, execute the complex Bloch k-point path even for Gamma-only input
   * (used by tests verifying exact Gamma-limit parity of the general-k solver). */
  bool force_kpoint_path{false};
  /** Electronic occupation scheme and smearing width sigma (Hartree). */
  core::PeriodicOccupationScheme occupation_scheme{core::PeriodicOccupationScheme::Fixed};
  double smearing_width_eh{0.0};
  /** When true, run spin-polarized collinear UKS (separate alpha/beta channels). */
  bool unrestricted{false};
  /** Short-range screening parameter omega (Bohr^-1) for screened hybrids (HSE06 default 0.11). */
  double exchange_sr_omega{0.11};
  /** Optional compiler-generated semilocal point program (used when xc_functional == Program). */
  const SemilocalPointProgram* semilocal_program{nullptr};
  /** Optional automatic LibXC CUDA functional code (used when xc_functional == Program). */
  std::uint32_t cuda_functional_code{0};
  /** Exact full-range exchange fraction (for Program global hybrids; Pbe0/Hse06 default to 0.25).
   */
  double exact_exchange_fraction{0.0};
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
  double exact_exchange_energy{};
  double xc_energy{};
  /** Electronic internal energy E_int = E_ion + E_kin + E_nuc + E_J + E_xc (Hartree). */
  double internal_energy{};
  /** Electronic entropy contribution E_ent = -T*S (Hartree; 0 for fixed occupations). */
  double entropy_energy{};
  /** Chemical potential / Fermi level mu (Hartree; valid when has_smearing is true). */
  double fermi_level{};
  /** Beta-spin chemical potential (Hartree; valid when unrestricted && has_smearing). */
  double fermi_level_beta{};
  bool has_smearing{false};
  bool unrestricted{false};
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
  std::size_t nbf{};
  std::vector<double> density;
  std::vector<double> fock;
  std::vector<double> orbital_energies;
  std::vector<double> orbital_energies_beta;
  /** Retained converged SCF Brillouin-zone state for immutable non-SCF band/DOS evaluation.
   * For RKS, scf_densities_k holds the total spin-paired density D(k); for UKS,
   * scf_densities_k holds D_alpha(k) and scf_densities_beta_k holds D_beta(k). */
  std::vector<core::PeriodicKPoint> scf_kpoints;
  std::vector<std::vector<std::complex<double>>> scf_densities_k;
  std::vector<std::vector<std::complex<double>>> scf_densities_beta_k;
  std::vector<double> scf_df_coeffs;
  /** Analytic periodic atomic forces -dE/dR [3 * nat] (Hartree/Bohr) when requested. */
  std::vector<double> forces;
  /** Analytic periodic Cauchy stress (1/V) dE/d(eps) [9, row-major] (Hartree/Bohr^3). */
  std::array<double, 9> stress{};
  bool has_stress{false};
};

/** Result of non-SCF periodic band-structure evaluation from a converged SCF state. */
struct PeriodicBandStructureResult {
  std::size_t n_kpoints{};
  std::size_t n_bands{};
  std::size_t n_atoms{};
  /** Band eigenvalues [n_kpoints * n_bands] (row-major, ascending per k-point, Hartree). */
  std::vector<double> eigenvalues;
  /** Optional Mulliken atom projections [n_kpoints * n_bands * n_atoms] (sum_A P_{k,i,A} == 1). */
  std::vector<double> atom_projections;
};

/** Run native CPU Gamma-point all-electron periodic RKS PBE using:
 *  - generic PeriodicCell lattice transforms,
 *  - exact Ewald-split one-electron operators (S, T, V_nuc, E_ion),
 *  - bounded Range-Separated Periodic Gaussian Density Fitting (RS-GDF) J[D],
 *  - periodic Becke unit-cell quadrature feeding the shared compiler-owned
 *    generativeqc::dft::point::evaluate PBE XC evaluator, and
 *  - canonical Lowdin orthogonalization with DIIS acceleration.
 */
namespace detail {

/** Precomputed public AO shell metadata for periodic Bloch-sum grid evaluation. */
struct PeriodicGridShell {
  std::size_t atom_index{};
  std::size_t ao_begin{};
  std::size_t ao_count{};
  unsigned l{};
  double min_exponent{};
  double cutoff_radius_sq{};
  std::array<double, 3> center{};
  std::vector<core::Primitive> primitives;
  std::vector<molecule::CartesianComponent> cart_components;
  std::vector<double> cart_to_ao;
};

/** Periodic Becke unit-cell quadrature grid (wrapped Bohr coordinates, weights,
 * and owner-atom metadata for analytic Becke weight derivatives). */
struct PeriodicUnitCellGrid {
  std::vector<double> points;
  std::vector<double> weights;
  std::vector<std::uint32_t> owner_atom;
  std::vector<double> owner_shifted;

  [[nodiscard]] std::size_t size() const noexcept { return weights.size(); }
};

std::vector<PeriodicGridShell> prepare_periodic_grid_shells(const core::System& system,
                                                            double screening,
                                                            std::size_t& total_ao);

struct BeckeClusterImage {
  std::size_t atom{};
  std::array<double, 3> pos{};
};

/** Precomputed fixed periodic Becke atom-image cluster centered on [-0.5, 0.5)^3. */
struct PeriodicBeckeCluster {
  std::size_t nat{};
  std::vector<std::array<double, 3>> wrapped_atoms;
  std::vector<BeckeClusterImage> images;
  std::vector<double> a_adj_atom;
  std::vector<double> rab;
  std::vector<double> inv_rab;
  std::vector<double> inv_rab2;
  std::vector<double> rab_vec;
  std::vector<double> pair_a_adj;
};

bool build_periodic_becke_cluster(const core::PeriodicCell& cell, const core::System& system,
                                  const GridSpec& spec, PeriodicBeckeCluster& cluster,
                                  std::string& error);

bool build_periodic_becke_grid(const core::PeriodicCell& cell, const core::System& system,
                               const GridSpec& spec, unsigned level, PeriodicUnitCellGrid& grid,
                               std::string& error);

bool build_periodic_canonical_orthogonalizer(const std::vector<double>& overlap, std::size_t nbf,
                                             double lindep_threshold, std::vector<double>& x_mat,
                                             std::size_t& nmo, std::string& error);

/** Result of solving Brillouin-zone smeared metallic occupations for spin-paired RKS. */
struct PeriodicSmearedOccupationResult {
  /** Spatial orbital occupations n_{m,i} = 2 * f((eps_{m,i} - mu) / sigma) per k-point. */
  std::vector<std::vector<double>> occupations_k;
  /** Chemical potential / Fermi level mu in Hartree. */
  double fermi_level{};
  /** Electronic entropy contribution E_ent (Hartree) so Mermin free energy is E_int + E_ent. */
  double entropy_energy{};
};

/** Solve spin-paired RKS smeared occupations across the Brillouin zone so that
 * sum_{m, i} w_m * n_{m, i} == nelec using Fermi-Dirac, Gaussian, or Methfessel-Paxton (order 1).
 * The returned entropy_energy satisfies d(E_int + E_ent)/dn_{m,i} = mu for exact variational
 * forces and Cauchy stress of the Mermin free energy A = E_int + E_ent. */
bool solve_periodic_smeared_occupations(core::PeriodicOccupationScheme scheme,
                                        double smearing_width_eh, double nelec,
                                        const std::vector<std::vector<double>>& eps_k,
                                        const std::vector<double>& weights_k,
                                        PeriodicSmearedOccupationResult& out, std::string& error);

/** Solve single-spin UKS smeared occupations f_{m,i}^sigma (bounded in [0, 1] for
 * Fermi-Dirac and Gaussian, and allowing the small standard Methfessel-Paxton order-1
 * overshoot) so that sum_{m, i} w_m * f_{m, i}^sigma == n_spin, handling empty
 * (n_spin == 0) and completely filled (n_spin == n_mo) channels exactly with
 * variational entropy. */
bool solve_periodic_smeared_spin_occupations(core::PeriodicOccupationScheme scheme,
                                             double smearing_width_eh, double n_spin,
                                             const std::vector<std::vector<double>>& eps_k,
                                             const std::vector<double>& weights_k,
                                             PeriodicSmearedOccupationResult& out,
                                             std::string& error);

/** Build complex canonical Lowdin orthogonalizer X(k) [nbf x nmo] for a complex
 * Hermitian Bloch overlap matrix S(k) [nbf x nbf]. */
bool build_periodic_canonical_orthogonalizer_complex_pub(
    const std::vector<std::complex<double>>& overlap, std::size_t nbf, double lindep_threshold,
    std::vector<std::complex<double>>& x_mat, std::size_t& nmo, std::string& error);

/** Solve complex Hermitian generalized eigenvalue problem F C = S C eps in
 * canonical orthogonalized basis X [nbf x nmo]. */
void solve_canonical_roothaan_complex_pub(const std::vector<std::complex<double>>& fock,
                                          const std::vector<std::complex<double>>& x_mat,
                                          std::size_t nbf, std::size_t nmo,
                                          std::vector<double>& eps_out,
                                          std::vector<std::complex<double>>& coeff_out);

/** Evaluate fixed-density periodic RKS k-point Fock matrices F(k) and/or exact
 * analytic fixed-density atomic forces -dE/dR(D, W) without running SCF. */
bool evaluate_periodic_rks_fixed_density_fock_and_forces_cpu(
    const core::System& orbital_system, const core::System* auxiliary_basis,
    const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>* energy_weighted_densities_k,
    const PeriodicRksOptions& options,
    std::vector<std::vector<std::complex<double>>>* overlap_k_out,
    std::vector<std::vector<std::complex<double>>>* fock_k_out, std::vector<double>* forces_out,
    std::string& error);

/** Evaluate periodic RKS point XC energy density and first derivatives
 * (v_rho, v_gx, v_gy, v_gz, v_tau) for any admitted PeriodicXcFunctional. */
bool evaluate_periodic_xc_point_rks_pub(PeriodicXcFunctional functional, double exchange_sr_omega,
                                        const SemilocalPointProgram* semilocal_program, double rho,
                                        double gx, double gy, double gz, double tau,
                                        double& exc_out, double& vr_out, double& vgx_out,
                                        double& vgy_out, double& vgz_out, double& vt_out);

/** Compute the symmetric 5x5 local XC kernel Hessian wrt (rho, gx, gy, gz, tk = 2*tau).
 * Uses exact analytic second-order AD for PBE, PBE0, HSE06, and LDA (via ResponseJet
 * and Dual2Second), and 4th-order Richardson-extrapolated derivatives for r2SCAN and
 * general compiled semilocal point programs. */
void compute_periodic_xc_hessian_5x5_rks_cpu(PeriodicXcFunctional functional,
                                             double exchange_sr_omega,
                                             const SemilocalPointProgram* semilocal_program,
                                             bool needs_tau, double rho, double gx, double gy,
                                             double gz, double tk, double h5[5][5]) noexcept;

/** Evaluate Bloch AO values and Cartesian gradients on a contiguous slice
 * `[point_offset, point_offset + point_count)` of the periodic unit-cell Becke
 * grid for arbitrary k-points `{k_m}` without materializing the full grid. */
bool evaluate_periodic_bloch_ao_grid_slice_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, std::size_t point_offset, std::size_t point_count,
    const std::vector<core::PeriodicKPoint>& kpoints, double screening_tolerance,
    std::vector<std::vector<std::complex<double>>>& val_k_out,
    std::vector<std::vector<std::complex<double>>>& gx_k_out,
    std::vector<std::vector<std::complex<double>>>& gy_k_out,
    std::vector<std::vector<std::complex<double>>>& gz_k_out, std::string& error);

/** Evaluate Bloch AO values and Cartesian gradients on the periodic unit-cell
 * Becke grid for arbitrary k-points {k_m}. Output layout per k-point is
 * row-major [npts x nbf]. */
bool evaluate_periodic_bloch_ao_grid_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, const std::vector<core::PeriodicKPoint>& kpoints,
    double screening_tolerance, std::vector<std::vector<std::complex<double>>>& val_k_out,
    std::vector<std::vector<std::complex<double>>>& gx_k_out,
    std::vector<std::vector<std::complex<double>>>& gy_k_out,
    std::vector<std::vector<std::complex<double>>>& gz_k_out, std::string& error);

/** Evaluate primitive-cell q-modulated Becke XC skeleton first-order matrix
 * elements V_xc,skel^(1)(k_m + q, k_m; mode) and second-order skeleton force-
 * constant matrix Phi^(xc,skel)(q) directly on the primitive unit cell. */
bool evaluate_periodic_becke_xc_qpoint_skeleton_cpu(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const PeriodicUnitCellGrid& grid, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::array<double, 3>& q_fractional,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const PeriodicRksOptions& options,
    std::vector<std::vector<std::vector<std::complex<double>>>>& vxc1_skel_kq_out,
    std::vector<std::complex<double>>& phi_xc_skel_q_out, std::string& error);

}  // namespace detail

bool run_periodic_pbe_rks_cpu(const core::System& orbital_system,
                              const core::System* auxiliary_basis,
                              const PeriodicRksOptions& options, PeriodicRksResult& result,
                              std::string& error);

/** Evaluate non-SCF periodic Kohn-Sham band eigenvalues (and optional Mulliken atom
 * projections) at arbitrary Brillouin-zone k-points `band_kpoints` from a converged,
 * immutable `scf_state` without running SCF or mutating `scf_state`. */
bool evaluate_periodic_rks_bands_cpu(const core::System& orbital_system,
                                     const core::System* auxiliary_basis,
                                     const PeriodicRksOptions& options,
                                     const PeriodicRksResult& scf_state,
                                     const std::vector<core::PeriodicKPoint>& band_kpoints,
                                     bool compute_projections, PeriodicBandStructureResult& out,
                                     std::string& error);

}  // namespace generativeqc::dft

#endif  // GENERATIVEQC_DFT_PERIODIC_RKS_HPP
