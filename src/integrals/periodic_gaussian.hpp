#ifndef GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP
#define GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP

#include <array>
#include <complex>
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
  /** Optional positive short-range screening parameter omega_sr (Bohr^-1) for
   * screened exact exchange erfc(omega_sr * r) / r (e.g. HSE06 omega = 0.11).
   * Zero selects full-range 1/r Coulomb exchange (G != 0 + Madelung). */
  double exchange_sr_omega{0.0};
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
  /** Equilibrated metric inverse square-root V_scaled [naux x metric_rank] such
   * that M^{-1} = V_scaled * V_scaled^T and fitted coefficients c = V_scaled * (L^T D). */
  std::vector<double> metric_inv_sqrt;
  /** Symmetric naux x naux periodic Coulomb metric (P|Q)_{G!=0}. */
  std::vector<double> metric;
  /** Pseudoinverse of metric via equilibrated eigendecomposition. */
  std::vector<double> metric_inverse;
  std::size_t metric_rank{};

  /** Build the periodic Coulomb matrix J[D] (row-major nbf x nbf) for a
   * symmetric Gamma-point AO density matrix D. */
  bool build_coulomb_j(const std::vector<double>& density, std::vector<double>& j_matrix,
                       std::string& error) const;

  /** Build the periodic RS-GDF exact-exchange matrix K^df[D] (row-major nbf x nbf)
   * K^df_{mu nu} = sum_r (L^r D (L^r)^T)_{mu nu} for a symmetric Gamma-point density D
   * (G != 0 part; the G = 0 Ewald/Madelung term is added at the SCF level). */
  bool build_exchange_k(const std::vector<double>& density, std::vector<double>& k_matrix,
                        std::string& error) const;

  /** Compute the sqrt(kappa)-conditioned fitted auxiliary coefficients
   * c = M^{-1} b = V_scaled * (L^T * D_packed) [naux] for density D. */
  bool build_fitted_coefficients(const std::vector<double>& density,
                                 std::vector<double>& coeffs_out, std::string& error) const;
};

/** Construct the Gamma-point RS-GDF Coulomb engine with explicit byte accounting. */
bool build_periodic_rs_gdf_gamma(const core::PeriodicCell& cell, const core::System& orbital_system,
                                 const core::System& auxiliary_system,
                                 const std::vector<double>& overlap,
                                 const PeriodicGaussianOptions& options, PeriodicRsGdfGamma& out,
                                 std::string& error);

/** Evaluate exact analytic nuclear gradient dE_ion/dR_I [3 * nat] (Hartree/Bohr)
 * and/or homogeneous strain derivative dE_ion/d(eps_{a,b}) [9, row-major] (Hartree)
 * of the 3-D neutral-cell ion-ion Ewald energy. Either output pointer may be null. */
bool evaluate_periodic_ion_ewald_derivatives(const core::PeriodicCell& cell,
                                             const std::vector<core::Atom>& atoms,
                                             double eta_override, double tolerance,
                                             std::vector<double>* grad_out,
                                             std::array<double, 9>* strain_grad_out,
                                             std::string& error);

#if GENERATIVEQC_HAS_CUDA
/** CUDA-accelerated exact analytic nuclear gradient dE_ion/dR_I [3 * nat]
 * and/or homogeneous strain derivative dE_ion/d(eps_{a,b}) [9, row-major] of
 * the 3-D neutral-cell ion-ion Ewald energy. */
bool evaluate_periodic_ion_ewald_derivatives_cuda(const core::PeriodicCell& cell,
                                                  const std::vector<core::Atom>& atoms,
                                                  int device_id, double eta_override,
                                                  double tolerance, std::vector<double>* grad_out,
                                                  std::array<double, 9>* strain_grad_out,
                                                  std::string& error);
#endif

/** Evaluate exact analytic nuclear gradient dE_ion/dR_I [3 * nat] (Hartree/Bohr)
 * of the 3-D neutral-cell ion-ion Ewald energy. */
bool evaluate_periodic_ion_ewald_gradient(const core::PeriodicCell& cell,
                                          const std::vector<core::Atom>& atoms, double eta_override,
                                          double tolerance, std::vector<double>& grad_out,
                                          std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] (Hartree/Bohr) and/or
 * homogeneous strain derivative dE/d(eps_{a,b}) [9, row-major] (Hartree) of the
 * periodic one-electron and Pulay terms:
 *   -Tr(W dS) + Tr(D dT) + Tr(D dV_nuc).
 * Either output pointer may be null. */
bool evaluate_periodic_one_electron_gamma_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<double>& density, const std::vector<double>& energy_weighted_density,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] (Hartree/Bohr) of the
 * periodic one-electron and Pulay terms:
 *   -Tr(W dS/dR_I) + Tr(D dT/dR_I) + Tr(D dV_nuc/dR_I),
 * where D is the symmetric Gamma-point AO density and W is the symmetric
 * energy-weighted density 2 C_occ eps_occ C_occ^T. */
bool evaluate_periodic_one_electron_gamma_gradient(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<double>& density, const std::vector<double>& energy_weighted_density,
    const PeriodicGaussianOptions& options, std::vector<double>& grad_out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] (Hartree/Bohr) and/or
 * homogeneous strain derivative dE_J/d(eps_{a,b}) [9, row-major] (Hartree) of the
 * periodic RS-GDF Hartree energy E_J = c^T b - 1/2 c^T M c.
 * Either output pointer may be null. */
bool evaluate_periodic_rs_gdf_gamma_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfGamma& df,
    const std::vector<double>& density, const PeriodicGaussianOptions& options,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] (Hartree/Bohr) of the
 * periodic RS-GDF Hartree energy E_J = 1/2 b^T M^{-1} b = c^T b - 1/2 c^T M c:
 *   dE_J/dR_I = c^T (db/dR_I) - 1/2 c^T (dM/dR_I) c,
 * contracting D_{mu nu} and c_P on the fly with zero 4-D gradient storage. */
bool evaluate_periodic_rs_gdf_gamma_gradient(const core::PeriodicCell& cell,
                                             const core::System& orbital_system,
                                             const core::System& auxiliary_system,
                                             const PeriodicRsGdfGamma& df,
                                             const std::vector<double>& density,
                                             const PeriodicGaussianOptions& options,
                                             std::vector<double>& grad_out, std::string& error);

/** Complex Hermitian Bloch one-electron operators S(k), T(k), V_nuc(k) at
 * arbitrary Brillouin-zone k-points {k_m, w_m}. */
struct PeriodicOneElectronKPoints {
  std::size_t nbf{};
  std::vector<core::PeriodicKPoint> kpoints;
  std::vector<std::vector<std::complex<double>>> overlap_k;
  std::vector<std::vector<std::complex<double>>> kinetic_k;
  std::vector<std::vector<std::complex<double>>> nuclear_k;
  double ion_ewald_energy{};
  double ewald_eta{};
};

/** Build complex Hermitian Bloch one-electron operators S(k), T(k), V_nuc(k)
 * and neutral-cell ion-ion Ewald energy at arbitrary Brillouin-zone k-points. */
bool build_periodic_one_electron_kpoints(const core::PeriodicCell& cell,
                                         const core::System& orbital_system,
                                         const std::vector<core::PeriodicKPoint>& kpoints,
                                         const PeriodicGaussianOptions& options,
                                         PeriodicOneElectronKPoints& out, std::string& error);

/** Bounded k-point Range-Separated Periodic Gaussian Density Fitting (RS-GDF)
 * Coulomb builder. Because the total crystal electron density is cell-periodic
 * (q = 0), the auxiliary 2-center metric M(q=0) and its inverse square root
 * M^{-1/2} are purely real and shared across all k-points, while the half-
 * transformed 3-center factors L(k_m) are stored as Hermitian-packed real and
 * imaginary blocks [nbf_pair x metric_rank] per k-point. */
struct PeriodicRsGdfKPoints {
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t nbf_pair{};
  double omega{};
  std::size_t retained_bytes{};
  std::size_t metric_rank{};
  std::vector<core::PeriodicKPoint> kpoints;

  std::vector<std::vector<double>> three_center_fit_re;
  std::vector<std::vector<double>> three_center_fit_im;
  std::vector<double> metric_inv_sqrt;
  std::vector<double> metric;
  std::vector<double> metric_inverse;

  /** Build complex Hermitian Coulomb matrices J(k_m) from complex Hermitian
   * densities D(k_m) weighted by kpoints[m].weight. */
  bool build_coulomb_j(const std::vector<std::vector<std::complex<double>>>& densities_k,
                       std::vector<std::vector<std::complex<double>>>& j_matrices_k,
                       std::string& error) const;

  /** Compute the real q = 0 fitted auxiliary coefficients c [naux] from complex
   * Hermitian densities D(k_m) weighted by kpoints[m].weight. */
  bool build_fitted_coefficients(const std::vector<std::vector<std::complex<double>>>& densities_k,
                                 std::vector<double>& coeffs_out, std::string& error) const;

  /** Project real q = 0 fitted auxiliary coefficients c [naux] into the
   * metric-orthonormal basis q = V_scaled^T * M * c [metric_rank] for gauge-invariant
   * non-SCF Coulomb J(k_b) evaluation on arbitrary band k-points. */
  bool compute_q_from_fitted_coefficients(const std::vector<double>& coeffs,
                                          std::vector<double>& q_out, std::string& error) const;

  /** Build complex Hermitian Coulomb matrices J(k_b) at this engine's k-points
   * from pre-fitted q = 0 auxiliary coefficients c [naux] (non-SCF band path). */
  bool build_coulomb_j_from_fitted_coefficients(
      const std::vector<double>& coeffs,
      std::vector<std::vector<std::complex<double>>>& j_matrices_k, std::string& error) const;
};

/** Construct the bounded k-point RS-GDF Coulomb engine with explicit byte accounting. */
bool build_periodic_rs_gdf_kpoints(const core::PeriodicCell& cell,
                                   const core::System& orbital_system,
                                   const core::System& auxiliary_system,
                                   const std::vector<core::PeriodicKPoint>& kpoints,
                                   const std::vector<std::vector<std::complex<double>>>& overlap_k,
                                   const PeriodicGaussianOptions& options,
                                   PeriodicRsGdfKPoints& out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] and/or homogeneous strain
 * derivative [9, row-major] of periodic k-point one-electron and Pulay terms:
 *   sum_k w_k ( -Tr[W(k) dS(k)] + Tr[D(k) dT(k)] + Tr[D(k) dV_nuc(k)] ). */
bool evaluate_periodic_one_electron_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>& energy_weighted_densities_k,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] and/or homogeneous strain
 * derivative [9, row-major] of periodic k-point RS-GDF Hartree energy. */
bool evaluate_periodic_rs_gdf_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfKPoints& df,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error);

/** Infer the uniform 3-D k-point mesh dimensions (nk0, nk1, nk2) from a list
 * of Brillouin-zone k-points. Empty input denotes Gamma-only (1, 1, 1).
 * Fails closed when k-points do not form an equally weighted uniform 3-D grid. */
bool infer_uniform_kpoint_mesh(const std::vector<core::PeriodicKPoint>& kpoints,
                               std::array<std::size_t, 3>& kmesh_out, std::string& error);

/** Evaluate the Born-von Karman supercell Ewald/Madelung constant xi_Mad(A_sc)
 * (Hartree) and optionally its homogeneous strain derivative d(xi_Mad)/d(eps) [9],
 * matching pyscf.pbc.tools.pbc.madelung(cell, kpts) to machine precision. */
bool evaluate_periodic_madelung_constant(const core::PeriodicCell& cell,
                                         const std::array<std::size_t, 3>& kmesh,
                                         double eta_override, double tolerance,
                                         double& madelung_out,
                                         std::array<double, 9>* d_madelung_d_eps_out,
                                         std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] and/or homogeneous strain
 * derivative [9, row-major] of the Gamma-point RS-GDF exact-exchange energy
 *   E_K^df = -(a_x / 4) Tr[D K^df[D]]
 * (G != 0 part; the G = 0 Madelung derivative is handled separately). */
bool evaluate_periodic_rs_gdf_gamma_exchange_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfGamma& df,
    const std::vector<double>& density, double exact_exchange_fraction,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error);

/** Bounded general Brillouin-zone k-point RS-GDF exact-exchange engine.
 *
 * For each unique momentum transfer q_u = wrap(k_n - k_m), stores the Hermitian
 * auxiliary Coulomb metric inverse square-root V(q_u) [naux x rank(u)] such that
 * M(q_u)^{-1} = V(q_u) V(q_u)^H, and for each k-point pair (m, n), stores the
 * half-transformed 3-center factor L(m, n) = V(q_u)^H B(k_m, k_n) in split
 * real/imaginary layout [(nbf * rank(u)) x nbf] (row = mu * rank + r, col = lam)
 * so that K^df(k_m) = sum_n w_n sum_r L^r(m,n) D(k_n) L^r(m,n)^H reduces to
 * real BLAS-3 GEMM contractions on both CPU and CUDA. */
struct PeriodicRsGdfKPointsExchange {
  struct QBlock {
    std::array<double, 3> q_frac{};
    std::array<double, 3> q_cart{};
    bool is_zero{false};
    std::size_t rank{0};
    /** Complex V(q_u) [naux x rank], split into real and imaginary arrays. */
    std::vector<double> v_scaled_re;
    std::vector<double> v_scaled_im;
  };

  std::size_t nbf{};
  std::size_t naux{};
  double omega{};
  /** Short-range screening omega_sr (Bohr^-1); 0.0 for full-range 1/r exchange. */
  double sr_omega{};
  std::size_t retained_bytes{};
  std::vector<core::PeriodicKPoint> kpoints;
  /** Optional right-hand (SCF) k-points when left != right (non-SCF band exchange).
   * When empty, defaults to `kpoints`. */
  std::vector<core::PeriodicKPoint> kpoints_right;
  std::vector<QBlock> q_blocks;
  /** Index into q_blocks for k-point pair (m * nk + n). */
  std::vector<std::size_t> pair_to_q;
  /** Half-transformed L(m, n) in row-major [(nbf * rank(q)) x nbf], split re/im. */
  std::vector<std::vector<double>> l_pair_re;
  std::vector<std::vector<double>> l_pair_im;

  /** Build complex Hermitian RS-GDF exact-exchange matrices K^df(k_m) [nbf x nbf]
   * from complex Hermitian densities D(k_n) (G != 0 part). */
  bool build_exchange_k(const std::vector<std::vector<std::complex<double>>>& densities_k,
                        std::vector<std::vector<std::complex<double>>>& k_matrices_k,
                        std::string& error) const;
};

/** Construct the bounded general k-point RS-GDF exact-exchange engine. */
bool build_periodic_rs_gdf_kpoints_exchange(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& overlap_k,
    const PeriodicGaussianOptions& options, PeriodicRsGdfKPointsExchange& out, std::string& error);

/** Evaluate exact analytic nuclear gradient [3 * nat] and/or homogeneous strain
 * derivative [9, row-major] of the general k-point RS-GDF exact-exchange energy
 *   E_K^df = -(a_x / 4) sum_m w_m Tr[D(k_m) K^df(k_m)]
 * (G != 0 part; the G = 0 Madelung derivative is handled separately). */
bool evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfKPointsExchange& exx_df,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    double exact_exchange_fraction, const PeriodicGaussianOptions& options,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error);

/** Evaluate non-SCF periodic RS-GDF exact-exchange matrices K(k_b) [nbf x nbf]
 * at arbitrary band k-points `band_kpoints` from a converged SCF density
 * `scf_densities_k` on `scf_kpoints`, including the exact Ewald/Madelung G = 0
 * singularity treatment whenever k_b == k_n (mod reciprocal lattice).
 * Automatically chunks `band_kpoints` to remain within `options.df_memory_budget_bytes`. */
bool build_periodic_rs_gdf_band_exchange_k(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& scf_kpoints,
    const std::vector<std::vector<std::complex<double>>>& scf_densities_k,
    const std::vector<core::PeriodicKPoint>& band_kpoints,
    const std::vector<std::vector<std::complex<double>>>& band_overlap_k,
    const PeriodicGaussianOptions& options,
    std::vector<std::vector<std::complex<double>>>& k_band_out, std::string& error);

/** Evaluate exact closed-form 3-D neutral-cell ion-ion Ewald harmonic force-
 * constant matrix at arbitrary fractional phonon wavevector `q_fractional`:
 *   C^ion_{k1 alpha, k2 beta}(q) = sum_R (d^2 E_ion / dR_{0 k1 alpha} dR_{R k2 beta}) exp(+i q.R)
 * returned as row-major (3 * nat) x (3 * nat) complex Hermitian matrix (Hartree/Bohr^2). */
bool evaluate_periodic_ion_ewald_qpoint_hessian(const core::PeriodicCell& cell,
                                                const std::vector<core::Atom>& atoms,
                                                const std::array<double, 3>& q_fractional,
                                                double eta_override, double tolerance,
                                                std::vector<std::complex<double>>& hessian_q_out,
                                                std::string& error);

/** Single-momentum-transfer q-point RS-GDF Coulomb response engine for
 * primitive-cell DFPT. Stores the Hermitian auxiliary metric inverse square
 * root V(q) [naux x rank] (M(q)^{-1} = V(q) V(q)^H) and half-transformed
 * 3-center factors L(k_m + q, k_m) [rank x nbf x nbf] so linearized q-Hartree
 * response dJ(k_m + q, k_m)[dD^q] executes as two matrix-vector products. */
struct PeriodicRsGdfQPoint {
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t rank{};
  double omega{};
  std::array<double, 3> q_frac{};
  std::array<double, 3> q_cart{};
  bool q_is_zero{false};
  std::vector<core::PeriodicKPoint> kpoints;
  /** Complex V(q) [naux x rank] such that M(q)^{-1} = V(q) V(q)^H. */
  std::vector<std::complex<double>> v_scaled;
  /** Complex raw auxiliary metric M(q) [naux x naux]. */
  std::vector<std::complex<double>> metric_q;
  /** Complex half-transformed L_r(k_m + q, k_m) [rank x nbf x nbf] per k-point m. */
  std::vector<std::vector<std::complex<double>>> l_kq;

  /** Apply linearized q-modulated Hartree operator dJ(k_m + q, k_m)[dD^q] from
   * density perturbations dD_kq[m] (row at k_m + q, col at k_m, nbf x nbf). */
  bool apply_coulomb_j_q(const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
                         std::vector<std::vector<std::complex<double>>>& delta_j_kq,
                         std::string& error) const;
};

/** Primitive-cell q-point DFPT integral bundle: single-q RS-GDF Coulomb
 * response engine plus exact q-modulated 1e & RS-GDF first-order skeleton
 * perturbations (S^(1), H_core^(1), J_skel^(1)) and second-order skeleton
 * force-constant matrices Phi^(1e)(q) and Phi^(DF,skel)(q). */
struct PeriodicQPointDfptIntegrals {
  PeriodicRsGdfQPoint q_gdf;
  /** First-order overlap S^(1)(k_m + q, k_m; mode) [nmodes][nk][nbf * nbf]. */
  std::vector<std::vector<std::vector<std::complex<double>>>> s1_kq;
  /** First-order core Hamiltonian H_core^(1)(k_m + q, k_m; mode) [nmodes][nk][nbf * nbf]. */
  std::vector<std::vector<std::vector<std::complex<double>>>> h1_kq;
  /** First-order fixed-density RS-GDF Hartree J_skel^(1)(k_m + q, k_m; mode) [nmodes][nk][nbf *
   * nbf]. */
  std::vector<std::vector<std::vector<std::complex<double>>>> j1_skel_kq;
  /** Second-order 1e skeleton force-constant matrix [nmodes * nmodes] (Hartree/Bohr^2). */
  std::vector<std::complex<double>> phi_1e_q;
  /** Second-order RS-GDF Dunlap skeleton force-constant matrix [nmodes * nmodes] (Hartree/Bohr^2).
   */
  std::vector<std::complex<double>> phi_df_skel_q;
};

/** Build exact primitive-cell q-point DFPT 1e and RS-GDF perturbations and
 * second-order skeleton matrices at arbitrary fractional phonon wavevector q.
 * Enforces positive `options.df_memory_budget_bytes` before allocating q-point
 * DF factors; sets `*budget_exceeded = true` (when non-null) on refusal. */
bool build_periodic_qpoint_dfpt_integrals(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::array<double, 3>& q_fractional,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>& energy_weighted_densities_k,
    const std::vector<double>& fitted_coeffs_q0, const PeriodicGaussianOptions& options,
    PeriodicQPointDfptIntegrals& out, std::string& error, bool* budget_exceeded = nullptr);

}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_PERIODIC_GAUSSIAN_HPP
