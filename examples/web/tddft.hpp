#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "dft/ao_grid.hpp"
#include "dft/grid.hpp"
#include "dft/xc.hpp"
#include "dft/xc_point.hpp"
#include "electronic_properties.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/packed_spherical_eri.hpp"
#include "integrals/s_integrals.hpp"
#include "methods/dft_method_preparation.hpp"
#include "methods/named_ks_catalog.hpp"
#include "runtime/web_threads.hpp"
#include "scf/density_fitting.hpp"
#include "scf/reference/linalg.hpp"

namespace web_spectra {

inline constexpr double kHartreeToEv = 27.211386245988;
inline constexpr double kHartreeToCm1 = 219474.63136320;
inline constexpr double kEvNmProduct = 1239.8419843320026;
inline constexpr double kBohrToAngstrom = 0.529177210903;
// CODATA 2022 fine-structure constant alpha = 1 / 137.035999084 -> alpha^2 * 1e6 ppm.
inline constexpr double kFineStructureAlpha = 1.0 / 137.035999084;
inline constexpr double kShieldingPpmFactor = kFineStructureAlpha * kFineStructureAlpha * 1.0e6;
// Rosenfeld rotatory strength conversion: e * a_0 * mu_B in 10^-40 erg*esu*cm/G (= 10^-40 esu^2
// cm^2).
inline constexpr double kRotatoryAuToCgs40 = 235.72180394;

struct TransitionComponent {
  std::size_t occ{};   // 0-based occupied MO index
  std::size_t virt{};  // 0-based virtual MO index (relative to nocc, actual MO = nocc + virt)
  double weight{};     // contribution fraction (sums ~ 1.0)
};

struct NtoPair {
  double weight{};
  std::vector<double> hole_ao;      // AO coefficients of hole NTO (size nao)
  std::vector<double> particle_ao;  // AO coefficients of particle NTO (size nao)
};

struct HoleElectronIndices {
  double sr{};             // spatial overlap integral S_r in [0, 1]
  double d_angstrom{};     // charge-transfer distance D (Angstrom)
  double h_angstrom{};     // average spatial extent H (Angstrom)
  double h_ct_angstrom{};  // extent along CT direction H_CT (Angstrom)
  double t_angstrom{};     // separation index t = D - H_CT (Angstrom; >0 CT, <=0 LE)
  std::array<double, 3> r_hole_angstrom{};
  std::array<double, 3> r_elec_angstrom{};
  bool is_charge_transfer{false};
};

struct ExcitedState {
  std::size_t index{};  // 1-based state index
  double energy_ha{};
  double energy_ev{};
  double wavelength_nm{};
  double wavenumber_cm1{};
  double oscillator_strength{};
  std::array<double, 3> transition_dipole_au{};
  std::array<double, 3> magnetic_dipole_au{};
  double rotatory_strength_len_cgs40{};
  double rotatory_strength_vel_cgs40{};
  double residual_norm{};
  std::vector<TransitionComponent> transitions;
  std::vector<NtoPair> ntos;
  HoleElectronIndices hole_electron;
};

struct TddftResult {
  std::string method;
  std::string formal_model;  // "CIS", "TDHF", "TDA-DFT", "TD-DFT"
  bool rpa{false};
  bool triplet{false};
  bool used_df{false};
  std::size_t nocc{};
  std::size_t nvirt{};
  std::size_t nao{};
  std::size_t davidson_iterations{};
  bool converged{false};
  bool stagnated{false};
  std::vector<ExcitedState> states;
};

struct PolarizabilityResult {
  std::string method;
  bool used_df{false};
  std::array<std::array<double, 3>, 3> tensor_bohr3{};
  double isotropic_bohr3{};
  double isotropic_ang3{};
  double anisotropy_bohr3{};
  double anisotropy_ang3{};
  std::size_t cg_iterations{};
  bool converged{false};
};

struct NmrAtomShielding {
  std::size_t atom_index{};
  int atomic_number{};
  double isotropic_ppm{};
  double diamagnetic_ppm{};
  double paramagnetic_ppm{};
  double anisotropy_ppm{};
  std::optional<double> shift_ppm;      // delta = sigma_ref - sigma_iso when ref is available
  std::optional<double> reference_ppm;  // sigma_ref used for chemical shift
  std::string reference_label;
  std::array<std::array<double, 3>, 3> tensor_ppm{};
};

struct NmrResult {
  std::string method;
  std::string gauge_model{"Becke-IGAIM/CSGT"};
  bool coupled_cphf{false};
  bool converged{true};
  std::vector<NmrAtomShielding> atoms;
};

struct RamanModeResult {
  std::size_t mode_index{};
  double frequency_cm1{};
  double raman_activity_ang4_amu{};
  double depolarization_ratio{};
  double alpha_prime_iso{};
  double gamma_prime_sq{};
};

/** 1D McMurchie-Davidson Hermite expansion table E[i][j][t] supporting i, j <= 4
 * (needed when shifting ket angular momentum j -> j+1 for r and nabla integrals on f shells). */
inline void build_md_e_table_5(unsigned max_i, unsigned max_j, double alpha, double beta, double ax,
                               double bx, double e[5][5][9]) {
  const double p = alpha + beta;
  const double inv_2p = 0.5 / p;
  const double mu = alpha * beta / p;
  const double ab = ax - bx;
  const double px = (alpha * ax + beta * bx) / p;
  const double pa = px - ax;
  const double pb = px - bx;
  for (unsigned i = 0; i <= max_i; ++i)
    for (unsigned j = 0; j <= max_j; ++j)
      for (unsigned t = 0; t <= max_i + max_j; ++t) e[i][j][t] = 0.0;
  e[0][0][0] = std::exp(-mu * ab * ab);
  for (unsigned i = 1; i <= max_i; ++i) {
    for (unsigned t = 0; t <= i; ++t) {
      double val = pa * e[i - 1][0][t];
      if (t > 0) val += inv_2p * e[i - 1][0][t - 1];
      if (t + 1 <= i - 1) val += static_cast<double>(t + 1) * e[i - 1][0][t + 1];
      e[i][0][t] = val;
    }
  }
  for (unsigned j = 1; j <= max_j; ++j) {
    for (unsigned i = 0; i <= max_i; ++i) {
      for (unsigned t = 0; t <= i + j; ++t) {
        double val = pb * e[i][j - 1][t];
        if (t > 0) val += inv_2p * e[i][j - 1][t - 1];
        if (t + 1 <= i + j - 1) val += static_cast<double>(t + 1) * e[i][j - 1][t + 1];
        e[i][j][t] = val;
      }
    }
  }
}

/** Exact analytic 1-electron AO integrals for:
 *  - nabla[axis](mu, nu) = <phi_mu | d/dr_axis | phi_nu>  (antisymmetric)
 *  - ang_mom[axis](mu, nu) = <phi_mu | ((r - origin) x nabla)_axis | phi_nu> (antisymmetric)
 * Uses normalized public-AO Cartesian expansions from AoBasis (exact through f shells, l <= 3). */
inline void build_nabla_and_angular_momentum(const generativeqc::dft::AoBasis& basis,
                                             const std::array<double, 3>& origin,
                                             std::array<Eigen::MatrixXd, 3>& nabla,
                                             std::array<Eigen::MatrixXd, 3>& ang_mom) {
  const std::size_t nao = basis.nao;
  const auto n = static_cast<Eigen::Index>(nao);
  for (int a = 0; a < 3; ++a) {
    nabla[a] = Eigen::MatrixXd::Zero(n, n);
    ang_mom[a] = Eigen::MatrixXd::Zero(n, n);
  }
  const double* centers = basis.packed.data();
  const double* primitives = centers + 3 * basis.natom;
  const double* aos = primitives + 2 * basis.nprimitive;

  struct ShellGroup {
    std::size_t atom{};
    std::size_t prim_begin{};
    std::size_t prim_count{};
    std::size_t ao_begin{};
    std::size_t ao_count{};
    unsigned max_l{};
  };
  std::vector<ShellGroup> shells;
  for (std::size_t ao = 0; ao < nao;) {
    const double* first = aos + 16 * ao;
    const auto atom = static_cast<std::size_t>(first[0]);
    const auto prim_begin = static_cast<std::size_t>(first[1]);
    const auto prim_count = static_cast<std::size_t>(first[2]);
    std::size_t count = 1;
    unsigned max_l = 0;
    auto update_l = [&](const double* rec) {
      const auto nterms = static_cast<unsigned>(rec[3]);
      for (unsigned t = 0; t < nterms && t < 3; ++t) {
        max_l = std::max(max_l,
                         static_cast<unsigned>(rec[4 + 4 * t] + rec[5 + 4 * t] + rec[6 + 4 * t]));
      }
    };
    update_l(first);
    while (ao + count < nao) {
      const double* rec = aos + 16 * (ao + count);
      if (rec[0] != first[0] || rec[1] != first[1] || rec[2] != first[2]) break;
      update_l(rec);
      ++count;
    }
    shells.push_back({atom, prim_begin, prim_count, ao, count, max_l});
    ao += count;
  }

  double ex[5][5][9], ey[5][5][9], ez[5][5][9];
  for (std::size_t sa = 0; sa < shells.size(); ++sa) {
    const auto& ga = shells[sa];
    const double* ra = centers + 3 * ga.atom;
    for (std::size_t sb = 0; sb < shells.size(); ++sb) {
      const auto& gb = shells[sb];
      const double* rb = centers + 3 * gb.atom;
      const double bo_x = rb[0] - origin[0];
      const double bo_y = rb[1] - origin[1];
      const double bo_z = rb[2] - origin[2];
      const double dx = ra[0] - rb[0];
      const double dy = ra[1] - rb[1];
      const double dz = ra[2] - rb[2];
      const double rab2 = dx * dx + dy * dy + dz * dz;

      for (std::size_t pa = 0; pa < ga.prim_count; ++pa) {
        const double alpha = primitives[2 * (ga.prim_begin + pa)];
        const double ca = primitives[2 * (ga.prim_begin + pa) + 1];
        for (std::size_t pb = 0; pb < gb.prim_count; ++pb) {
          const double beta = primitives[2 * (gb.prim_begin + pb)];
          const double cb = primitives[2 * (gb.prim_begin + pb) + 1];
          const double p = alpha + beta;
          const double mu = alpha * beta / p;
          if (mu * rab2 > 45.0) continue;
          const double pref = ca * cb * std::pow(std::numbers::pi / p, 1.5);
          // Need j up to gb.max_l + 1 for both (r - O) and d/dr on ket.
          build_md_e_table_5(ga.max_l, gb.max_l + 1, alpha, beta, ra[0], rb[0], ex);
          build_md_e_table_5(ga.max_l, gb.max_l + 1, alpha, beta, ra[1], rb[1], ey);
          build_md_e_table_5(ga.max_l, gb.max_l + 1, alpha, beta, ra[2], rb[2], ez);

          for (std::size_t i = 0; i < ga.ao_count; ++i) {
            const auto row = static_cast<Eigen::Index>(ga.ao_begin + i);
            const double* rec_a = aos + 16 * (ga.ao_begin + i);
            const auto na_terms = static_cast<unsigned>(rec_a[3]);
            for (std::size_t j = 0; j < gb.ao_count; ++j) {
              const auto col = static_cast<Eigen::Index>(gb.ao_begin + j);
              const double* rec_b = aos + 16 * (gb.ao_begin + j);
              const auto nb_terms = static_cast<unsigned>(rec_b[3]);
              double px_sum = 0.0, py_sum = 0.0, pz_sum = 0.0;
              double lx_sum = 0.0, ly_sum = 0.0, lz_sum = 0.0;
              for (unsigned ta = 0; ta < na_terms && ta < 3; ++ta) {
                const auto ix = static_cast<unsigned>(rec_a[4 + 4 * ta]);
                const auto iy = static_cast<unsigned>(rec_a[5 + 4 * ta]);
                const auto iz = static_cast<unsigned>(rec_a[6 + 4 * ta]);
                const double wa = rec_a[7 + 4 * ta];
                for (unsigned tb = 0; tb < nb_terms && tb < 3; ++tb) {
                  const auto jx = static_cast<unsigned>(rec_b[4 + 4 * tb]);
                  const auto jy = static_cast<unsigned>(rec_b[5 + 4 * tb]);
                  const auto jz = static_cast<unsigned>(rec_b[6 + 4 * tb]);
                  const double wb = rec_b[7 + 4 * tb];
                  const double w = pref * wa * wb;
                  const double sx = ex[ix][jx][0];
                  const double sy = ey[iy][jy][0];
                  const double sz = ez[iz][jz][0];
                  // <i| d/dx |j> = j * S_{i, j-1} - 2*beta * S_{i, j+1}
                  const double dx1 = (jx > 0 ? static_cast<double>(jx) * ex[ix][jx - 1][0] : 0.0) -
                                     2.0 * beta * ex[ix][jx + 1][0];
                  const double dy1 = (jy > 0 ? static_cast<double>(jy) * ey[iy][jy - 1][0] : 0.0) -
                                     2.0 * beta * ey[iy][jy + 1][0];
                  const double dz1 = (jz > 0 ? static_cast<double>(jz) * ez[iz][jz - 1][0] : 0.0) -
                                     2.0 * beta * ez[iz][jz + 1][0];
                  // <i| (x - O_x) |j> = S_{i, j+1} + (B_x - O_x) * S_{i, j}
                  const double rx1 = ex[ix][jx + 1][0] + bo_x * sx;
                  const double ry1 = ey[iy][jy + 1][0] + bo_y * sy;
                  const double rz1 = ez[iz][jz + 1][0] + bo_z * sz;

                  px_sum += w * dx1 * sy * sz;
                  py_sum += w * sx * dy1 * sz;
                  pz_sum += w * sx * sy * dz1;

                  // (r - O) x nabla:
                  // Lx = (y-Oy)*dz - (z-Oz)*dy
                  // Ly = (z-Oz)*dx - (x-Ox)*dz
                  // Lz = (x-Ox)*dy - (y-Oy)*dx
                  lx_sum += w * sx * (ry1 * dz1 - dy1 * rz1);
                  ly_sum += w * sy * (rz1 * dx1 - dz1 * rx1);
                  lz_sum += w * sz * (rx1 * dy1 - dx1 * ry1);
                }
              }
              nabla[0](row, col) += px_sum;
              nabla[1](row, col) += py_sum;
              nabla[2](row, col) += pz_sum;
              ang_mom[0](row, col) += lx_sum;
              ang_mom[1](row, col) += ly_sum;
              ang_mom[2](row, col) += lz_sum;
            }
          }
        }
      }
    }
  }
  // Enforce exact skew-symmetry to remove roundoff noise.
  for (int a = 0; a < 3; ++a) {
    nabla[a] = (0.5 * (nabla[a] - nabla[a].transpose())).eval();
    ang_mom[a] = (0.5 * (ang_mom[a] - ang_mom[a].transpose())).eval();
  }
}

/** Resolved closed-shell response Hamiltonian specification (RHF or any named RKS functional). */
struct ResponseMethodSpec {
  std::string method_name;
  bool is_dft{false};
  double c_hf_full{1.0};
  double c_hf_lr{0.0};
  double range_omega{0.0};
  bool has_nonlocal_correlation{false};
  bool has_dispersion{false};
  bool has_pt2{false};
  unsigned ingredient_mask{0};  // 1=LDA, 7=GGA, 15=mGGA
  generativeqc::dft::GridSpec grid_spec{generativeqc::dft::default_grid_spec()};
  std::function<generativeqc::dft::SemilocalPointValue(const double[2], const double (&)[2][3],
                                                       const double[2])>
      eval_point;
};

/** Resolve any closed-shell RHF or named RKS method name into its exact response kernel spec. */
inline ResponseMethodSpec resolve_response_method(std::string_view method_name, unsigned grid_level,
                                                  bool allow_unrestricted = false) {
  ResponseMethodSpec spec;
  spec.method_name = std::string(method_name);
  if (method_name == "rhf" || (allow_unrestricted && method_name == "uhf")) {
    spec.is_dft = false;
    spec.c_hf_full = 1.0;
    spec.c_hf_lr = 0.0;
    spec.grid_spec = generativeqc::dft::default_grid_spec();
    spec.grid_spec.radial_points = std::min(grid_level > 0 ? grid_level : 3u, 3u);
    return spec;
  }

  // Handle legacy aliases identically to bridge.cpp.
  std::string_view canonical = method_name;
  if (method_name == "lda-rks")
    canonical = "lda_xc_pw-rks";
  else if (method_name == "lda-uks")
    canonical = "lda_xc_pw-uks";
  else if (method_name == "pbe-d4-rks")
    canonical = "pbe-d4(bj-eeq-atm)-rks";
  else if (method_name == "pbe-d4-uks")
    canonical = "pbe-d4(bj-eeq-atm)-uks";

  const auto* named = generativeqc::methods::named_ks::find_method(canonical);
  if (!named) {
    throw std::invalid_argument(
        "Excited-state / response properties require closed-shell RHF or a named KS-DFT method.");
  }
  if (!allow_unrestricted && named->spin != 1) {
    throw std::invalid_argument(
        "Closed-shell TD-DFT / polarizability / NMR requires a restricted (RHF / RKS) state.");
  }

  auto desc = generativeqc::default_method_descriptor(named->spin == 2 ? "pbe-uks" : "pbe-rks");
  generativeqc::KsGrid default_grid;
  default_grid.radial_points = grid_level > 0 ? grid_level : 3u;
  generativeqc_ks_options ks_opts{};
  ks_opts.struct_size = sizeof(ks_opts);
  ks_opts.abi_version = GENERATIVEQC_ABI_VERSION;
  ks_opts.grid_version = default_grid.version;
  ks_opts.radial_points = default_grid.radial_points;
  ks_opts.angular_polar = default_grid.angular_polar;
  ks_opts.angular_azimuth = default_grid.angular_azimuth;
  ks_opts.partition_iterations = default_grid.partition_iterations;
  ks_opts.coincident_tolerance = default_grid.coincident_tolerance;
  ks_opts.tile_points = default_grid.tile_points;
  ks_opts.force_tile_points = default_grid.force_tile_points;
  ks_opts.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  ks_opts.nonlocal_maximum_bytes = 256ull << 20;
  generativeqc::methods::named_ks::electronic_options(*named, ks_opts);
  desc.ks_options = &ks_opts;

  generativeqc::methods::detail::NativeKsExecutionPlan plan;
  auto scf_opts =
      generativeqc::methods::detail::dft_options(desc, GENERATIVEQC_BACKEND_CPU_REFERENCE, plan);
  spec.is_dft = true;
  spec.has_nonlocal_correlation = plan.nonlocal_correlation;
  spec.has_dispersion = named->dispersion.kind != 0 || named->dispersion.composite_profile != 0;
  spec.has_pt2 = named->pt2.active();
  spec.grid_spec = generativeqc::dft::default_grid_spec();
  spec.grid_spec.radial_points = default_grid.radial_points;

  if (plan.range_exchange) {
    // erfc(omega*r)/r = 1/r - erf(omega*r)/r
    spec.c_hf_full = plan.short_range_exchange;
    spec.c_hf_lr = plan.long_range_exchange - plan.short_range_exchange;
    spec.range_omega = plan.range_omega;
  } else {
    spec.c_hf_full = plan.full_range_exchange;
    spec.c_hf_lr = 0.0;
    spec.range_omega = 0.0;
  }

  if (plan.automatic_program) {
    const auto* prog = plan.automatic_program;
    generativeqc::dft::validate_semilocal_point_program(*prog);
    spec.ingredient_mask = prog->ingredient_mask;
    spec.eval_point = [prog](const double rho[2], const double (&grad)[2][3], const double tau[2]) {
      return prog->evaluate(rho, grad, tau);
    };
    return spec;
  }

  const double ex_scale = scf_opts.semilocal_exchange_scale;
  const double corr_scale = scf_opts.semilocal_correlation_scale;
  switch (plan.semilocal_family) {
    case generativeqc::dft::SemilocalFamily::Lda:
      spec.ingredient_mask = 1U;
      spec.eval_point = [ex_scale, corr_scale](const double rho[2], const double (&grad)[2][3],
                                               const double[2]) {
        const auto v = generativeqc::dft::point::evaluate(false, rho, grad, ex_scale, corr_scale);
        generativeqc::dft::SemilocalPointValue out{};
        if (v.valid) {
          out.energy = v.energy;
          out.rho[0] = v.rho[0];
          out.rho[1] = v.rho[1];
        }
        return out;
      };
      break;
    case generativeqc::dft::SemilocalFamily::Pbe:
      spec.ingredient_mask = 7U;
      spec.eval_point = [ex_scale, corr_scale](const double rho[2], const double (&grad)[2][3],
                                               const double[2]) {
        const auto v = generativeqc::dft::point::evaluate(true, rho, grad, ex_scale, corr_scale);
        generativeqc::dft::SemilocalPointValue out{};
        if (v.valid) {
          out.energy = v.energy;
          out.rho[0] = v.rho[0];
          out.rho[1] = v.rho[1];
          for (int s = 0; s < 2; ++s)
            for (int k = 0; k < 3; ++k) out.gradient[s][k] = v.gradient[s][k];
        }
        return out;
      };
      break;
    case generativeqc::dft::SemilocalFamily::B3lyp:
      spec.ingredient_mask = 7U;
      spec.eval_point = [](const double rho[2], const double (&grad)[2][3], const double[2]) {
        return generativeqc::dft::evaluate_b3lyp_point(rho, grad);
      };
      break;
    case generativeqc::dft::SemilocalFamily::R2scan:
      spec.ingredient_mask = 15U;
      spec.eval_point = [](const double rho[2], const double (&grad)[2][3], const double tau[2]) {
        return generativeqc::dft::evaluate_r2scan_point(rho, grad, tau);
      };
      break;
    case generativeqc::dft::SemilocalFamily::Wb97mv:
      spec.ingredient_mask = 15U;
      spec.eval_point = [](const double rho[2], const double (&grad)[2][3], const double tau[2]) {
        return generativeqc::dft::evaluate_wb97mv_point(rho, grad, tau);
      };
      break;
    case generativeqc::dft::SemilocalFamily::GqcRxn3c:
      spec.ingredient_mask = 15U;
      spec.eval_point = [](const double rho[2], const double (&grad)[2][3], const double tau[2]) {
        return generativeqc::dft::evaluate_gqc_rxn3c_point(rho, grad, tau);
      };
      break;
  }
  if (!spec.eval_point) {
    throw std::invalid_argument(
        "Response/ROKS evaluator does not support this semilocal XC family.");
  }
  return spec;
}

/** Unified closed-shell linear-response operator for TD-DFT (TDA/RPA), Static Polarizability,
 * and Coupled Magnetic CPHF/CPKS (NMR).
 *
 * Conventions (spin-adapted closed-shell):
 *   A_{ia,jb} + B_{ia,jb} = (eps_a - eps_i) d_ij d_ab
 *                           + 4 (ia|jb) [singlet]
 *                           - c_hf [(ij|ab) + (ib|aj)]
 *                           + 4 f_xc^{S/T}_{ia,jb}
 *   A_{ia,jb} - B_{ia,jb} = (eps_a - eps_i) d_ij d_ab
 *                           - c_hf [(ij|ab) - (ib|aj)]
 */
class ResponseOperator {
 public:
  ResponseOperator(const generativeqc::core::System& system,
                   const generativeqc::dft::AoBasis& basis, std::size_t nocc,
                   const generativeqc::scf::reference::EigenResult& channel,
                   const ResponseMethodSpec& method,
                   const generativeqc::core::System* auxiliary_system = nullptr,
                   bool need_xc_grid = true)
      : system_(system),
        basis_(basis),
        method_(method),
        nao_(basis.nao),
        nocc_(nocc),
        nvirt_(nao_ > nocc ? nao_ - nocc : 0),
        nia_(nocc_ * nvirt_) {
    if (!nao_ || !nocc_ || !nvirt_)
      throw std::invalid_argument(
          "Response calculation requires at least 1 occupied and 1 virtual MO.");

    const auto n = static_cast<Eigen::Index>(nao_);
    const auto no = static_cast<Eigen::Index>(nocc_);
    const auto nv = static_cast<Eigen::Index>(nvirt_);
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c_all(
        channel.vectors.data(), n, n);
    c_occ_ = c_all.leftCols(no);
    c_virt_ = c_all.rightCols(nv);

    eps_occ_.resize(no);
    for (Eigen::Index i = 0; i < no; ++i) eps_occ_[i] = channel.values[static_cast<std::size_t>(i)];
    eps_virt_.resize(nv);
    for (Eigen::Index a = 0; a < nv; ++a)
      eps_virt_[a] = channel.values[static_cast<std::size_t>(no + a)];

    diag_de_.resize(static_cast<Eigen::Index>(nia_));
    for (std::size_t i = 0; i < nocc_; ++i) {
      for (std::size_t a = 0; a < nvirt_; ++a) {
        diag_de_[static_cast<Eigen::Index>(i * nvirt_ + a)] =
            eps_virt_[static_cast<Eigen::Index>(a)] - eps_occ_[static_cast<Eigen::Index>(i)];
      }
    }
    d0_ = 2.0 * (c_occ_ * c_occ_.transpose());

    // Prepare 2-electron integral source (DF 3-center when auxiliary basis is supplied,
    // otherwise bounded packed 4-center spherical ERIs or streamed shell-direct ERIs).
    const bool need_lr = std::abs(method_.c_hf_lr) > 1e-14 && method_.range_omega > 0.0;
    if (auxiliary_system) {
      used_df_ = true;
      auto raw_df = generativeqc::integrals::build_density_fitting_integrals(
          system_, *auxiliary_system, false, 0.0);
      auto metric = generativeqc::scf::factor_density_fitting_metric(raw_df.metric, raw_df.naux);
      df_b_ = generativeqc::scf::orthonormalize_density_fitting_three_center(
          raw_df.three_center, raw_df.nbf, metric, true);
      if (need_lr) {
        auto raw_lr = generativeqc::integrals::build_density_fitting_integrals(
            system_, *auxiliary_system, false, method_.range_omega);
        auto metric_lr =
            generativeqc::scf::factor_density_fitting_metric(raw_lr.metric, raw_lr.naux);
        df_b_lr_ = generativeqc::scf::orthonormalize_density_fitting_three_center(
            raw_lr.three_center, raw_lr.nbf, metric_lr, true);
      }
    } else {
      constexpr std::size_t kMaxPackedEriBytes = 96ULL << 20;
      const auto req_bytes = generativeqc::integrals::PackedSphericalEri::required_bytes(nao_);
      if (req_bytes <= kMaxPackedEriBytes) {
        packed_eri_.emplace(
            generativeqc::integrals::build_packed_coulomb_eri(system_, kMaxPackedEriBytes));
      } else {
        shell_stream_ = std::make_unique<generativeqc::integrals::CoulombShellStream>(
            system_, 1e-12, 32ULL << 20);
      }
      if (need_lr) {
        // Dense range-separated ERI fallback is bounded by 64 MiB (nao <= 53).
        if (nao_ <= 53) {
          lr_eri_ = generativeqc::integrals::build_range_eri(
              system_, generativeqc::integrals::CoulombRange::Long, method_.range_omega);
        } else {
          throw std::length_error(
              "Range-separated hybrid TD-DFT without auxiliary fitting basis exceeds browser "
              "memory limit (add a fitting basis such as def2-universal-jkfit).");
        }
      }
    }

    // Prepare DFT molecular grid and cached ground-state features for XC kernel / Hole-Electron /
    // NMR.
    if (need_xc_grid && method_.is_dft) {
      prepare_grid_and_xc_reference();
    }
  }

  void ensure_grid() {
    if (!grid_) {
      grid_.emplace(system_, method_.grid_spec);
    }
  }

  [[nodiscard]] std::size_t nao() const noexcept { return nao_; }
  [[nodiscard]] std::size_t nocc() const noexcept { return nocc_; }
  [[nodiscard]] std::size_t nvirt() const noexcept { return nvirt_; }
  [[nodiscard]] std::size_t nia() const noexcept { return nia_; }
  [[nodiscard]] bool used_df() const noexcept { return used_df_; }
  [[nodiscard]] bool has_hf_exchange() const noexcept {
    return std::abs(method_.c_hf_full) > 1e-14 || std::abs(method_.c_hf_lr) > 1e-14;
  }
  [[nodiscard]] const Eigen::MatrixXd& c_occ() const noexcept { return c_occ_; }
  [[nodiscard]] const Eigen::MatrixXd& c_virt() const noexcept { return c_virt_; }
  [[nodiscard]] const Eigen::VectorXd& eps_occ() const noexcept { return eps_occ_; }
  [[nodiscard]] const Eigen::VectorXd& eps_virt() const noexcept { return eps_virt_; }
  [[nodiscard]] const Eigen::VectorXd& diag_de() const noexcept { return diag_de_; }
  [[nodiscard]] const generativeqc::dft::MolecularGrid& grid() {
    ensure_grid();
    return *grid_;
  }
  [[nodiscard]] const generativeqc::dft::AoBasis& basis() const noexcept { return basis_; }
  [[nodiscard]] const generativeqc::core::System& system() const noexcept { return system_; }
  [[nodiscard]] const ResponseMethodSpec& method() const noexcept { return method_; }

  /** Compute (A + B) * z for spin-adapted vector z (length nocc * nvirt).
   * When triplet == false: singlet (includes Coulomb 2*J[D_+] and singlet XC kernel).
   * When triplet == true:  triplet (zero Coulomb, triplet XC kernel). */
  Eigen::VectorXd apply_a_plus_b(const Eigen::VectorXd& z, bool triplet = false) const {
    const Eigen::MatrixXd z_mat = unflatten_ov(z);
    const Eigen::MatrixXd t_ao = c_occ_ * z_mat * c_virt_.transpose();
    const Eigen::MatrixXd d_sym = t_ao + t_ao.transpose();

    Eigen::MatrixXd j_mat, k_sym, k_dummy;
    const bool need_j = !triplet;
    const bool need_k_full = std::abs(method_.c_hf_full) > 1e-14;
    contract_jk(d_sym, Eigen::MatrixXd(), need_j, need_k_full, false, j_mat, k_sym, k_dummy);

    Eigen::MatrixXd f_resp =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nao_), static_cast<Eigen::Index>(nao_));
    if (need_j) f_resp.noalias() += 2.0 * j_mat;
    if (need_k_full) f_resp.noalias() -= method_.c_hf_full * k_sym;
    if (std::abs(method_.c_hf_lr) > 1e-14) {
      Eigen::MatrixXd k_lr_sym, k_lr_dummy;
      contract_lr_k(d_sym, Eigen::MatrixXd(), true, false, k_lr_sym, k_lr_dummy);
      f_resp.noalias() -= method_.c_hf_lr * k_lr_sym;
    }
    if (method_.is_dft && grid_) {
      // 2 * dV_xc[D_+] = 2 * (f_aa +/- f_ab) * sum (psi_j psi_b Z_jb) = 4 f_xc^{S/T} Z.
      f_resp.noalias() += 2.0 * contract_xc_kernel(d_sym, triplet);
    }

    const Eigen::MatrixXd mo_resp = c_occ_.transpose() * f_resp * c_virt_;
    return diag_de_.cwiseProduct(z) + flatten_ov(mo_resp);
  }

  /** Compute (A - B) * w for spin-adapted vector w (length nocc * nvirt).
   * Pure DFT (c_hf == 0) is strictly diagonal! */
  Eigen::VectorXd apply_a_minus_b(const Eigen::VectorXd& w) const {
    if (!has_hf_exchange()) {
      return diag_de_.cwiseProduct(w);
    }
    const Eigen::MatrixXd w_mat = unflatten_ov(w);
    const Eigen::MatrixXd t_ao = c_occ_ * w_mat * c_virt_.transpose();
    const Eigen::MatrixXd d_anti = t_ao - t_ao.transpose();

    Eigen::MatrixXd f_resp =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nao_), static_cast<Eigen::Index>(nao_));
    if (std::abs(method_.c_hf_full) > 1e-14) {
      Eigen::MatrixXd j_dummy, k_dummy, k_anti;
      contract_jk(Eigen::MatrixXd(), d_anti, false, false, true, j_dummy, k_dummy, k_anti);
      f_resp.noalias() -= method_.c_hf_full * k_anti;
    }
    if (std::abs(method_.c_hf_lr) > 1e-14) {
      Eigen::MatrixXd k_lr_dummy, k_lr_anti;
      contract_lr_k(Eigen::MatrixXd(), d_anti, false, true, k_lr_dummy, k_lr_anti);
      f_resp.noalias() -= method_.c_hf_lr * k_lr_anti;
    }
    const Eigen::MatrixXd mo_resp = c_occ_.transpose() * f_resp * c_virt_;
    return diag_de_.cwiseProduct(w) + flatten_ov(mo_resp);
  }

  /** Compute TDA matrix-vector product A * x = 0.5 * ((A+B)x + (A-B)x) in a single ERI sweep. */
  Eigen::VectorXd apply_tda(const Eigen::VectorXd& x, bool triplet = false) const {
    const Eigen::MatrixXd x_mat = unflatten_ov(x);
    const Eigen::MatrixXd t_ao = c_occ_ * x_mat * c_virt_.transpose();
    const Eigen::MatrixXd d_sym = t_ao + t_ao.transpose();
    const Eigen::MatrixXd d_anti =
        has_hf_exchange() ? (t_ao - t_ao.transpose()).eval() : Eigen::MatrixXd();

    Eigen::MatrixXd j_mat, k_sym, k_anti;
    const bool need_j = !triplet;
    const bool need_k_full = std::abs(method_.c_hf_full) > 1e-14;
    contract_jk(d_sym, d_anti, need_j, need_k_full, need_k_full, j_mat, k_sym, k_anti);

    Eigen::MatrixXd f_resp =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nao_), static_cast<Eigen::Index>(nao_));
    if (need_j) f_resp.noalias() += j_mat;
    if (need_k_full) f_resp.noalias() -= 0.5 * method_.c_hf_full * (k_sym + k_anti);
    if (std::abs(method_.c_hf_lr) > 1e-14) {
      Eigen::MatrixXd k_lr_sym, k_lr_anti;
      contract_lr_k(d_sym, d_anti, true, true, k_lr_sym, k_lr_anti);
      f_resp.noalias() -= 0.5 * method_.c_hf_lr * (k_lr_sym + k_lr_anti);
    }
    if (method_.is_dft && grid_) {
      f_resp.noalias() += contract_xc_kernel(d_sym, triplet);
    }
    const Eigen::MatrixXd mo_resp = c_occ_.transpose() * f_resp * c_virt_;
    return diag_de_.cwiseProduct(x) + flatten_ov(mo_resp);
  }

  /** Preconditioned Conjugate Gradient solve for SPD linear system M * x = b. */
  template <typename ApplyFn>
  std::pair<Eigen::VectorXd, std::size_t> solve_pcg(ApplyFn&& apply_fn, const Eigen::VectorXd& b,
                                                    double rel_tol = 1e-9,
                                                    std::size_t max_iter = 60,
                                                    bool* converged_out = nullptr) const {
    const Eigen::Index dim = b.size();
    const double b_norm = b.norm();
    if (b_norm < 1e-15) {
      if (converged_out) *converged_out = true;
      return {Eigen::VectorXd::Zero(dim), 0};
    }
    Eigen::VectorXd inv_diag(dim);
    for (Eigen::Index k = 0; k < dim; ++k) {
      const double d = std::abs(diag_de_[k]) > 1e-8 ? diag_de_[k] : 1e-8;
      inv_diag[k] = 1.0 / d;
    }
    Eigen::VectorXd x = inv_diag.cwiseProduct(b);
    Eigen::VectorXd r = b - apply_fn(x);
    Eigen::VectorXd z = inv_diag.cwiseProduct(r);
    Eigen::VectorXd p = z;
    double rz = r.dot(z);
    std::size_t iter = 0;
    bool ok = r.norm() <= rel_tol * b_norm;
    for (; iter < max_iter && !ok; ++iter) {
      const Eigen::VectorXd ap = apply_fn(p);
      const double pap = p.dot(ap);
      if (std::abs(pap) < 1e-30) break;
      const double alpha = rz / pap;
      x.noalias() += alpha * p;
      r.noalias() -= alpha * ap;
      if (r.norm() <= rel_tol * b_norm) {
        ok = true;
        ++iter;
        break;
      }
      z = inv_diag.cwiseProduct(r);
      const double rz_new = r.dot(z);
      const double beta = rz_new / rz;
      p = z + beta * p;
      rz = rz_new;
    }
    if (converged_out) *converged_out = ok;
    return {x, iter};
  }

  [[nodiscard]] Eigen::MatrixXd unflatten_ov(const Eigen::VectorXd& v) const {
    Eigen::MatrixXd m(static_cast<Eigen::Index>(nocc_), static_cast<Eigen::Index>(nvirt_));
    for (std::size_t i = 0; i < nocc_; ++i)
      for (std::size_t a = 0; a < nvirt_; ++a)
        m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a)) =
            v[static_cast<Eigen::Index>(i * nvirt_ + a)];
    return m;
  }

  [[nodiscard]] Eigen::VectorXd flatten_ov(const Eigen::MatrixXd& m) const {
    Eigen::VectorXd v(static_cast<Eigen::Index>(nia_));
    for (std::size_t i = 0; i < nocc_; ++i)
      for (std::size_t a = 0; a < nvirt_; ++a)
        v[static_cast<Eigen::Index>(i * nvirt_ + a)] =
            m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
    return v;
  }

 private:
  void prepare_grid_and_xc_reference() {
    ensure_grid();
    const std::size_t npts = grid_->point_count();
    const unsigned order = (method_.ingredient_mask > 1U) ? 1U : 0U;
    xc_order_ = order;
    const std::size_t jets = (order == 0) ? 1U : 4U;

    // Cache AO grid values when within 48 MiB to make every Davidson / CPHF step blazing fast.
    constexpr std::size_t kMaxAoCacheBytes = 48ULL << 20;
    const std::size_t cache_elems = jets * npts * nao_;
    if (cache_elems <= kMaxAoCacheBytes / sizeof(double)) {
      ao_cache_.resize(cache_elems);
      constexpr std::size_t tile = 256;
      const std::size_t ntiles = (npts + tile - 1) / tile;
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
      generativeqc::runtime::web_threads::run_parallel(
          nthreads, [&](unsigned tid, unsigned workers) {
            std::vector<double> local(jets * tile * nao_);
            for (std::size_t t = tid; t < ntiles; t += workers) {
              const std::size_t begin = t * tile;
              const std::size_t count = std::min(tile, npts - begin);
              basis_.evaluate(grid_->points().data() + 3 * begin, count, order, 0, nao_,
                              local.data(), jets * count * nao_);
              for (std::size_t j = 0; j < jets; ++j) {
                std::copy(local.data() + j * count * nao_, local.data() + (j + 1) * count * nao_,
                          ao_cache_.data() + (j * npts + begin) * nao_);
              }
            }
          });
      has_ao_cache_ = true;
    }

    // Precompute ground-state total features (rho0, grad0_xyz, tau0) on every grid point.
    rho0_.assign(npts, 0.0);
    if (order >= 1) grad0_.assign(3 * npts, 0.0);
    const bool need_tau = (method_.ingredient_mask & 8U) != 0;
    if (need_tau) tau0_.assign(npts, 0.0);

    constexpr std::size_t tile = 256;
    const std::size_t ntiles = (npts + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      std::vector<double> ao_buf;
      if (!has_ao_cache_) ao_buf.resize(jets * tile * nao_);
      const auto n = static_cast<Eigen::Index>(nao_);
      const auto no = static_cast<Eigen::Index>(nocc_);
      Eigen::MatrixXd psi(tile, no);
      Eigen::MatrixXd dpsi[3];
      if (order >= 1) {
        for (int k = 0; k < 3; ++k) dpsi[k].resize(tile, no);
      }
      for (std::size_t t = tid; t < ntiles; t += workers) {
        const std::size_t begin = t * tile;
        const std::size_t count = std::min(tile, npts - begin);
        const auto c_idx = static_cast<Eigen::Index>(count);
        const double* phi_ptr = nullptr;
        const double* dphi_ptr[3]{nullptr, nullptr, nullptr};
        if (has_ao_cache_) {
          phi_ptr = ao_cache_.data() + begin * nao_;
          if (order >= 1) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] =
                  ao_cache_.data() + ((static_cast<std::size_t>(k) + 1) * npts + begin) * nao_;
          }
        } else {
          basis_.evaluate(grid_->points().data() + 3 * begin, count, order, 0, nao_, ao_buf.data(),
                          jets * count * nao_);
          phi_ptr = ao_buf.data();
          if (order >= 1) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] = ao_buf.data() + (static_cast<std::size_t>(k) + 1) * count * nao_;
          }
        }
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            phi(phi_ptr, c_idx, n);
        psi.topRows(c_idx).noalias() = phi * c_occ_;
        if (order >= 1) {
          for (int k = 0; k < 3; ++k) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dk(dphi_ptr[k], c_idx, n);
            dpsi[k].topRows(c_idx).noalias() = dk * c_occ_;
          }
        }
        for (Eigen::Index p = 0; p < c_idx; ++p) {
          const std::size_t g = begin + static_cast<std::size_t>(p);
          const double r = 2.0 * psi.row(p).squaredNorm();
          rho0_[g] = r;
          if (order >= 1) {
            for (int k = 0; k < 3; ++k) {
              grad0_[3 * g + k] = 4.0 * psi.row(p).dot(dpsi[k].row(p));
            }
          }
          if (need_tau) {
            // GenerativeQC native total tau convention: tau_total = sum_k |grad psi_i|^2 (sum over
            // doubly occupied -> factor 2 * 0.5 = 1.0).
            double t_val = 0.0;
            for (int k = 0; k < 3; ++k) t_val += dpsi[k].row(p).squaredNorm();
            tau0_[g] = t_val;
          }
        }
      }
    });
  }

  /** Contract adiabatic XC kernel f_xc^{S/T} with symmetric AO density perturbation D_sym:
   *  Returns dV_xc[D_sym] = d/dh [ V_xc_alpha(D0/2 + h*D_sym/2, D0/2 +/- h*D_sym/2) ]_{h=0}
   *  so that:
   *    TDA A*x uses +1 * dV_xc[D_+]
   *    RPA (A+B)*z uses +2 * dV_xc[D_+]
   */
  Eigen::MatrixXd contract_xc_kernel(const Eigen::MatrixXd& d_sym, bool triplet) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    const std::size_t npts = grid_->point_count();
    const unsigned order = xc_order_;
    const std::size_t jets = (order == 0) ? 1U : 4U;
    const bool need_tau = (method_.ingredient_mask & 8U) != 0;
    const double* weights = grid_->weights().data();
    const double spin_sign = triplet ? -1.0 : 1.0;

    constexpr std::size_t tile = 256;
    const std::size_t ntiles = (npts + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
    std::vector<Eigen::MatrixXd> thread_v(nthreads, Eigen::MatrixXd::Zero(n, n));

    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      std::vector<double> ao_buf;
      if (!has_ao_cache_) ao_buf.resize(jets * tile * nao_);
      Eigen::MatrixXd pd(tile, n);
      Eigen::MatrixXd dpd[3];
      if (need_tau) {
        for (int k = 0; k < 3; ++k) dpd[k].resize(tile, n);
      }
      Eigen::MatrixXd w0(tile, n);
      Eigen::MatrixXd wk[3];
      if (need_tau) {
        for (int k = 0; k < 3; ++k) wk[k].resize(tile, n);
      }
      Eigen::MatrixXd v_loc = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd v_tau_loc;
      if (need_tau) v_tau_loc = Eigen::MatrixXd::Zero(n, n);

      for (std::size_t t = tid; t < ntiles; t += workers) {
        const std::size_t begin = t * tile;
        const std::size_t count = std::min(tile, npts - begin);
        const auto c_idx = static_cast<Eigen::Index>(count);
        const double* phi_ptr = nullptr;
        const double* dphi_ptr[3]{nullptr, nullptr, nullptr};
        if (has_ao_cache_) {
          phi_ptr = ao_cache_.data() + begin * nao_;
          if (order >= 1) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] =
                  ao_cache_.data() + ((static_cast<std::size_t>(k) + 1) * npts + begin) * nao_;
          }
        } else {
          basis_.evaluate(grid_->points().data() + 3 * begin, count, order, 0, nao_, ao_buf.data(),
                          jets * count * nao_);
          phi_ptr = ao_buf.data();
          if (order >= 1) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] = ao_buf.data() + (static_cast<std::size_t>(k) + 1) * count * nao_;
          }
        }

        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            phi(phi_ptr, c_idx, n);
        pd.topRows(c_idx).noalias() = phi * d_sym;
        if (need_tau) {
          for (int k = 0; k < 3; ++k) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dk(dphi_ptr[k], c_idx, n);
            dpd[k].topRows(c_idx).noalias() = dk * d_sym;
          }
        }

        bool tile_nonzero = false;
        for (Eigen::Index p = 0; p < c_idx; ++p) {
          const std::size_t g = begin + static_cast<std::size_t>(p);
          const double r0 = rho0_[g];
          const double wt = weights[g];
          if (r0 <= 1e-13 || wt == 0.0) {
            w0.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) wk[k].row(p).setZero();
            }
            continue;
          }

          // Linear perturbation features from symmetric D_sym:
          const double dr = phi.row(p).dot(pd.row(p));
          double dg[3]{0.0, 0.0, 0.0};
          if (order >= 1) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              dg[k] = 2.0 * dkp.dot(pd.row(p));
            }
          }
          double dt = 0.0;
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              dt += 0.5 * dkp.dot(dpd[k].row(p));
            }
          }

          const double r0_half = 0.5 * r0;
          const double dr_half = 0.5 * dr;
          const double g0_half[3] = {order >= 1 ? 0.5 * grad0_[3 * g + 0] : 0.0,
                                     order >= 1 ? 0.5 * grad0_[3 * g + 1] : 0.0,
                                     order >= 1 ? 0.5 * grad0_[3 * g + 2] : 0.0};
          const double dg_half[3] = {0.5 * dg[0], 0.5 * dg[1], 0.5 * dg[2]};
          const double t0_half = need_tau ? 0.5 * tau0_[g] : 0.0;
          const double dt_half = 0.5 * dt;

          // Choose central finite-difference step h keeping rho_a, rho_b, tau_a, tau_b strictly
          // positive.
          double h = 1e-6;
          if (std::abs(dr_half) > 0.0) {
            h = std::min(h, 0.1 * r0_half / std::abs(dr_half));
          }
          if (need_tau && std::abs(dt_half) > 0.0 && t0_half > 1e-14) {
            h = std::min(h, 0.1 * t0_half / std::abs(dt_half));
          }
          if (h < 1e-13) {
            w0.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) wk[k].row(p).setZero();
            }
            continue;
          }

          const double rho_p[2] = {r0_half + h * dr_half, r0_half + spin_sign * h * dr_half};
          const double rho_m[2] = {r0_half - h * dr_half, r0_half - spin_sign * h * dr_half};
          const double grad_p[2][3] = {
              {g0_half[0] + h * dg_half[0], g0_half[1] + h * dg_half[1],
               g0_half[2] + h * dg_half[2]},
              {g0_half[0] + spin_sign * h * dg_half[0], g0_half[1] + spin_sign * h * dg_half[1],
               g0_half[2] + spin_sign * h * dg_half[2]}};
          const double grad_m[2][3] = {
              {g0_half[0] - h * dg_half[0], g0_half[1] - h * dg_half[1],
               g0_half[2] - h * dg_half[2]},
              {g0_half[0] - spin_sign * h * dg_half[0], g0_half[1] - spin_sign * h * dg_half[1],
               g0_half[2] - spin_sign * h * dg_half[2]}};
          const double tau_p[2] = {std::max(0.0, t0_half + h * dt_half),
                                   std::max(0.0, t0_half + spin_sign * h * dt_half)};
          const double tau_m[2] = {std::max(0.0, t0_half - h * dt_half),
                                   std::max(0.0, t0_half - spin_sign * h * dt_half)};

          const auto vp = method_.eval_point(rho_p, grad_p, tau_p);
          const auto vm = method_.eval_point(rho_m, grad_m, tau_m);
          const double inv_2h = 0.5 / h;
          const double dvr = (vp.rho[0] - vm.rho[0]) * inv_2h;
          double dvg[3]{0.0, 0.0, 0.0};
          if (order >= 1) {
            for (int k = 0; k < 3; ++k) dvg[k] = (vp.gradient[0][k] - vm.gradient[0][k]) * inv_2h;
          }
          const double dvk = need_tau ? (vp.kinetic[0] - vm.kinetic[0]) * inv_2h : 0.0;

          if (!std::isfinite(dvr) || !std::isfinite(dvg[0]) || !std::isfinite(dvg[1]) ||
              !std::isfinite(dvg[2]) || !std::isfinite(dvk)) {
            w0.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) wk[k].row(p).setZero();
            }
            continue;
          }

          tile_nonzero = true;
          // Half-symmetrized panel: V_sym = phi^T * w0 + (phi^T * w0)^T.
          w0.row(p) = (0.5 * wt * dvr) * phi.row(p);
          if (order >= 1) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              w0.row(p).noalias() += (wt * dvg[k]) * dkp;
            }
          }
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              wk[k].row(p) = (wt * dvk) * dkp;
            }
          }
        }

        if (tile_nonzero) {
          v_loc.noalias() += phi.transpose() * w0.topRows(c_idx);
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  dk(dphi_ptr[k], c_idx, n);
              v_tau_loc.noalias() += dk.transpose() * wk[k].topRows(c_idx);
            }
          }
        }
      }
      thread_v[tid] = v_loc + v_loc.transpose();
      if (need_tau) thread_v[tid].noalias() += v_tau_loc;
    });

    Eigen::MatrixXd v_tot = Eigen::MatrixXd::Zero(n, n);
    for (unsigned t = 0; t < nthreads; ++t) v_tot.noalias() += thread_v[t];
    return (0.5 * (v_tot + v_tot.transpose())).eval();
  }

  /** Contract full-range Coulomb J[D_sym] and Exchange K[D_sym], K[D_anti] in AO basis. */
  void contract_jk(const Eigen::MatrixXd& d_sym, const Eigen::MatrixXd& d_anti, bool do_j,
                   bool do_ks, bool do_ka, Eigen::MatrixXd& j_out, Eigen::MatrixXd& ks_out,
                   Eigen::MatrixXd& ka_out) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    if (do_j) j_out = Eigen::MatrixXd::Zero(n, n);
    if (do_ks) ks_out = Eigen::MatrixXd::Zero(n, n);
    if (do_ka) ka_out = Eigen::MatrixXd::Zero(n, n);
    if (!do_j && !do_ks && !do_ka) return;

    if (used_df_) {
      contract_df_jk(*df_b_, d_sym, d_anti, do_j, do_ks, do_ka, j_out, ks_out, ka_out);
      return;
    }

    if (packed_eri_) {
      const auto& eri = *packed_eri_;
      const std::size_t npairs = nao_ * (nao_ + 1) / 2;
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(npairs);
      std::vector<Eigen::MatrixXd> tj, tks, tka;
      if (do_j) tj.assign(nthreads, Eigen::MatrixXd::Zero(n, n));
      if (do_ks) tks.assign(nthreads, Eigen::MatrixXd::Zero(n, n));
      if (do_ka) tka.assign(nthreads, Eigen::MatrixXd::Zero(n, n));

      // Row-major contiguous views of d_sym / d_anti for fast inner-loop indexing.
      std::vector<double> ds_flat, da_flat;
      if (do_j || do_ks) {
        ds_flat.resize(nao_ * nao_);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            ds_flat.data(), n, n) = d_sym;
      }
      if (do_ka) {
        da_flat.resize(nao_ * nao_);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            da_flat.data(), n, n) = d_anti;
      }

      generativeqc::runtime::web_threads::run_parallel(
          nthreads, [&](unsigned tid, unsigned workers) {
            std::vector<double> lj(do_j ? nao_ * nao_ : 0, 0.0);
            std::vector<double> lks(do_ks ? nao_ * nao_ : 0, 0.0);
            std::vector<double> lka(do_ka ? nao_ * nao_ : 0, 0.0);
            for (std::size_t i = tid; i < nao_; i += workers) {
              for (std::size_t j = 0; j <= i; ++j) {
                const std::size_t ij = i * (i + 1) / 2 + j;
                const int nab = (i == j) ? 1 : 2;
                const std::size_t ab[2][2] = {{i, j}, {j, i}};
                for (std::size_t k = 0; k <= i; ++k) {
                  const std::size_t l_max = (k == i) ? j : k;
                  for (std::size_t l = 0; l <= l_max; ++l) {
                    const double val = eri.value(i, j, k, l);
                    if (std::abs(val) < 1e-15) continue;
                    const std::size_t kl = k * (k + 1) / 2 + l;
                    const int ncd = (k == l) ? 1 : 2;
                    const std::size_t cd[2][2] = {{k, l}, {l, k}};
                    for (int p = 0; p < nab; ++p) {
                      const auto a = ab[p][0], b = ab[p][1];
                      for (int q = 0; q < ncd; ++q) {
                        const auto c = cd[q][0], d = cd[q][1];
                        if (do_j) lj[a * nao_ + b] += val * ds_flat[c * nao_ + d];
                        if (do_ks) lks[a * nao_ + c] += val * ds_flat[b * nao_ + d];
                        if (do_ka) lka[a * nao_ + c] += val * da_flat[b * nao_ + d];
                        if (ij != kl) {
                          if (do_j) lj[c * nao_ + d] += val * ds_flat[a * nao_ + b];
                          if (do_ks) lks[c * nao_ + a] += val * ds_flat[d * nao_ + b];
                          if (do_ka) lka[c * nao_ + a] += val * da_flat[d * nao_ + b];
                        }
                      }
                    }
                  }
                }
              }
            }
            if (do_j)
              tj[tid] = Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                  lj.data(), n, n);
            if (do_ks)
              tks[tid] = Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                  lks.data(), n, n);
            if (do_ka)
              tka[tid] = Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
                  lka.data(), n, n);
          });

      for (unsigned t = 0; t < nthreads; ++t) {
        if (do_j) j_out.noalias() += tj[t];
        if (do_ks) ks_out.noalias() += tks[t];
        if (do_ka) ka_out.noalias() += tka[t];
      }
      return;
    }

    // Streamed shell-direct fallback for large molecules without auxiliary fitting basis.
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(nao_);
    std::vector<std::vector<double>> lj(do_j ? nthreads : 0, std::vector<double>(nao_ * nao_, 0.0));
    std::vector<std::vector<double>> lks(do_ks ? nthreads : 0,
                                         std::vector<double>(nao_ * nao_, 0.0));
    std::vector<std::vector<double>> lka(do_ka ? nthreads : 0,
                                         std::vector<double>(nao_ * nao_, 0.0));
    std::vector<double> ds_flat, da_flat;
    if (do_j || do_ks) {
      ds_flat.resize(nao_ * nao_);
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
          ds_flat.data(), n, n) = d_sym;
    }
    if (do_ka) {
      da_flat.resize(nao_ * nao_);
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
          da_flat.data(), n, n) = d_anti;
    }
    shell_stream_->visit_parallel(
        nthreads, [&](unsigned tid, const std::array<std::size_t, 4>& idx, double val) {
          if (std::abs(val) < 1e-15) return;
          const auto [i0, j0] = std::minmax(idx[0], idx[1]);
          const auto [k0, l0] = std::minmax(idx[2], idx[3]);
          std::size_t i = j0, j = i0, k = l0, l = k0;
          std::size_t ij = i * (i + 1) / 2 + j;
          std::size_t kl = k * (k + 1) / 2 + l;
          if (ij < kl) {
            std::swap(i, k);
            std::swap(j, l);
            std::swap(ij, kl);
          }
          const int nab = (i == j) ? 1 : 2;
          const int ncd = (k == l) ? 1 : 2;
          const std::size_t ab[2][2] = {{i, j}, {j, i}};
          const std::size_t cd[2][2] = {{k, l}, {l, k}};
          for (int p = 0; p < nab; ++p) {
            const auto a = ab[p][0], b = ab[p][1];
            for (int q = 0; q < ncd; ++q) {
              const auto c = cd[q][0], d = cd[q][1];
              if (do_j) lj[tid][a * nao_ + b] += val * ds_flat[c * nao_ + d];
              if (do_ks) lks[tid][a * nao_ + c] += val * ds_flat[b * nao_ + d];
              if (do_ka) lka[tid][a * nao_ + c] += val * da_flat[b * nao_ + d];
              if (ij != kl) {
                if (do_j) lj[tid][c * nao_ + d] += val * ds_flat[a * nao_ + b];
                if (do_ks) lks[tid][c * nao_ + a] += val * ds_flat[d * nao_ + b];
                if (do_ka) lka[tid][c * nao_ + a] += val * da_flat[d * nao_ + b];
              }
            }
          }
        });
    for (unsigned t = 0; t < nthreads; ++t) {
      if (do_j)
        j_out.noalias() += Eigen::Map<
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            lj[t].data(), n, n);
      if (do_ks)
        ks_out.noalias() += Eigen::Map<
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            lks[t].data(), n, n);
      if (do_ka)
        ka_out.noalias() += Eigen::Map<
            const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            lka[t].data(), n, n);
    }
  }

  void contract_df_jk(const generativeqc::scf::DensityFittingThreeCenter& b_tensor,
                      const Eigen::MatrixXd& d_sym, const Eigen::MatrixXd& d_anti, bool do_j,
                      bool do_ks, bool do_ka, Eigen::MatrixXd& j_out, Eigen::MatrixXd& ks_out,
                      Eigen::MatrixXd& ka_out) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    const std::size_t naux = b_tensor.naux;
    const std::size_t n2 = nao_ * nao_;
    const bool has_aux_major = b_tensor.auxiliary_major_values.size() == naux * n2;
    if (!has_aux_major && b_tensor.values.size() != n2 * naux) {
      throw std::runtime_error("Density-fitting three-center tensor is unpopulated.");
    }

    if (do_j) {
      std::vector<double> d_flat(n2);
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
          d_flat.data(), n, n) = d_sym;
      Eigen::Map<const Eigen::VectorXd> d_vec(d_flat.data(), static_cast<Eigen::Index>(n2));
      Eigen::VectorXd j_vec;
      if (has_aux_major) {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            b_mat(b_tensor.auxiliary_major_values.data(), static_cast<Eigen::Index>(naux),
                  static_cast<Eigen::Index>(n2));
        const Eigen::VectorXd gamma = b_mat * d_vec;
        j_vec = b_mat.transpose() * gamma;
      } else {
        // Pair-major fallback ((mu * nbf + nu) * naux + Q) used when the Q-major cache is absent
        // (e.g. small AO bases with nao < 16).
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            b_pair(b_tensor.values.data(), static_cast<Eigen::Index>(n2),
                   static_cast<Eigen::Index>(naux));
        const Eigen::VectorXd gamma = b_pair.transpose() * d_vec;
        j_vec = b_pair * gamma;
      }
      j_out =
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
              j_vec.data(), n, n);
    }
    if (do_ks || do_ka) {
      const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(naux);
      std::vector<Eigen::MatrixXd> tks(do_ks ? nthreads : 0, Eigen::MatrixXd::Zero(n, n));
      std::vector<Eigen::MatrixXd> tka(do_ka ? nthreads : 0, Eigen::MatrixXd::Zero(n, n));
      generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid,
                                                                     unsigned workers) {
        Eigen::MatrixXd tmp(n, n);
        Eigen::MatrixXd bq_buf;
        if (!has_aux_major) bq_buf.resize(n, n);
        for (std::size_t q = tid; q < naux; q += workers) {
          if (has_aux_major) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                bq(b_tensor.auxiliary_major_values.data() + q * n2, n, n);
            if (do_ks) {
              tmp.noalias() = bq * d_sym;
              tks[tid].noalias() += tmp * bq;
            }
            if (do_ka) {
              tmp.noalias() = bq * d_anti;
              tka[tid].noalias() += tmp * bq;
            }
          } else {
            for (std::size_t mu = 0; mu < nao_; ++mu) {
              for (std::size_t nu = 0; nu < nao_; ++nu) {
                bq_buf(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) =
                    b_tensor.values[(mu * nao_ + nu) * naux + q];
              }
            }
            if (do_ks) {
              tmp.noalias() = bq_buf * d_sym;
              tks[tid].noalias() += tmp * bq_buf;
            }
            if (do_ka) {
              tmp.noalias() = bq_buf * d_anti;
              tka[tid].noalias() += tmp * bq_buf;
            }
          }
        }
      });
      for (unsigned t = 0; t < nthreads; ++t) {
        if (do_ks) ks_out.noalias() += tks[t];
        if (do_ka) ka_out.noalias() += tka[t];
      }
    }
  }

  void contract_lr_k(const Eigen::MatrixXd& d_sym, const Eigen::MatrixXd& d_anti, bool do_ks,
                     bool do_ka, Eigen::MatrixXd& ks_out, Eigen::MatrixXd& ka_out) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    if (do_ks) ks_out = Eigen::MatrixXd::Zero(n, n);
    if (do_ka) ka_out = Eigen::MatrixXd::Zero(n, n);
    if (df_b_lr_) {
      Eigen::MatrixXd j_dummy;
      contract_df_jk(*df_b_lr_, d_sym, d_anti, false, do_ks, do_ka, j_dummy, ks_out, ka_out);
      return;
    }
    if (lr_eri_.empty()) return;
    // Dense chemists' [mu, lam, nu, sig] contraction: K(mu, nu) = sum_{lam,sig} (mu lam | nu sig)
    // D(lam, sig).
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(nao_);
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      for (std::size_t mu = tid; mu < nao_; mu += workers) {
        for (std::size_t nu = 0; nu < nao_; ++nu) {
          double s_val = 0.0, a_val = 0.0;
          for (std::size_t lam = 0; lam < nao_; ++lam) {
            const std::size_t base = ((mu * nao_ + lam) * nao_ + nu) * nao_;
            for (std::size_t sig = 0; sig < nao_; ++sig) {
              const double e = lr_eri_[base + sig];
              if (do_ks)
                s_val += e * d_sym(static_cast<Eigen::Index>(lam), static_cast<Eigen::Index>(sig));
              if (do_ka)
                a_val += e * d_anti(static_cast<Eigen::Index>(lam), static_cast<Eigen::Index>(sig));
            }
          }
          if (do_ks) ks_out(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) = s_val;
          if (do_ka) ka_out(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) = a_val;
        }
      }
    });
  }

  const generativeqc::core::System& system_;
  const generativeqc::dft::AoBasis& basis_;
  ResponseMethodSpec method_;
  std::size_t nao_{};
  std::size_t nocc_{};
  std::size_t nvirt_{};
  std::size_t nia_{};
  bool used_df_{false};

  Eigen::MatrixXd c_occ_;
  Eigen::MatrixXd c_virt_;
  Eigen::VectorXd eps_occ_;
  Eigen::VectorXd eps_virt_;
  Eigen::VectorXd diag_de_;
  Eigen::MatrixXd d0_;

  std::optional<generativeqc::scf::DensityFittingThreeCenter> df_b_;
  std::optional<generativeqc::scf::DensityFittingThreeCenter> df_b_lr_;
  std::optional<generativeqc::integrals::PackedSphericalEri> packed_eri_;
  std::unique_ptr<generativeqc::integrals::CoulombShellStream> shell_stream_;
  std::vector<double> lr_eri_;

  std::optional<generativeqc::dft::MolecularGrid> grid_;
  unsigned xc_order_{0};
  bool has_ao_cache_{false};
  std::vector<double> ao_cache_;
  std::vector<double> rho0_;
  std::vector<double> grad0_;
  std::vector<double> tau0_;
};

/** Spin-polarized UKS XC second-derivative kernel contraction (dV_xc^alpha, dV_xc^beta)
 * for unrestricted KS-DFT orbital stability analysis via central finite differences of
 * method.eval_point(rho[2], grad[2][3], tau[2]) along symmetric AO perturbations (da, db). */
class UksXcKernel {
 public:
  UksXcKernel(const generativeqc::core::System& system, const generativeqc::dft::AoBasis& basis,
              std::size_t nocc_a, const generativeqc::scf::reference::EigenResult& ch_a,
              std::size_t nocc_b, const generativeqc::scf::reference::EigenResult& ch_b,
              ResponseMethodSpec method)
      : basis_(basis), method_(std::move(method)), nao_(basis.nao) {
    if (!method_.is_dft || !method_.eval_point) return;
    const auto n = static_cast<Eigen::Index>(nao_);
    auto density_from = [n](const generativeqc::scf::reference::EigenResult& ch, std::size_t nocc) {
      Eigen::MatrixXd p = Eigen::MatrixXd::Zero(n, n);
      if (!nocc) return p;
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> c(
          ch.vectors.data(), n, n);
      const auto co = c.leftCols(static_cast<Eigen::Index>(nocc));
      p.noalias() = co * co.transpose();
      return p;
    };
    const Eigen::MatrixXd pa = density_from(ch_a, nocc_a);
    const Eigen::MatrixXd pb = density_from(ch_b, nocc_b);

    grid_.emplace(system, method_.grid_spec);
    const std::size_t npts = grid_->point_count();
    xc_order_ = (method_.ingredient_mask & 14U) ? 1U : 0U;
    const std::size_t jets = (xc_order_ == 0U) ? 1U : 4U;
    const bool need_tau = (method_.ingredient_mask & 8U) != 0U;

    rho0_[0].assign(npts, 0.0);
    rho0_[1].assign(npts, 0.0);
    if (xc_order_ >= 1U) {
      grad0_[0].assign(3 * npts, 0.0);
      grad0_[1].assign(3 * npts, 0.0);
    }
    if (need_tau) {
      tau0_[0].assign(npts, 0.0);
      tau0_[1].assign(npts, 0.0);
    }

    const std::size_t ao_cache_bytes = jets * npts * nao_ * sizeof(double);
    has_ao_cache_ = (ao_cache_bytes <= (32ULL << 20));
    if (has_ao_cache_) ao_cache_.resize(jets * npts * nao_);

    constexpr std::size_t tile = 256;
    const std::size_t ntiles = (npts + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      std::vector<double> ao_buf(jets * tile * nao_);
      Eigen::MatrixXd pa_phi(tile, n), pb_phi(tile, n);
      Eigen::MatrixXd dpa[3], dpb[3];
      if (need_tau) {
        for (int k = 0; k < 3; ++k) {
          dpa[k].resize(tile, n);
          dpb[k].resize(tile, n);
        }
      }
      for (std::size_t t = tid; t < ntiles; t += workers) {
        const std::size_t begin = t * tile;
        const std::size_t count = std::min(tile, npts - begin);
        const auto c_idx = static_cast<Eigen::Index>(count);
        basis_.evaluate(grid_->points().data() + 3 * begin, count, xc_order_, 0, nao_,
                        ao_buf.data(), jets * count * nao_);
        if (has_ao_cache_) {
          for (std::size_t j = 0; j < jets; ++j) {
            std::memcpy(ao_cache_.data() + (j * npts + begin) * nao_,
                        ao_buf.data() + j * count * nao_, count * nao_ * sizeof(double));
          }
        }
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            phi(ao_buf.data(), c_idx, n);
        pa_phi.topRows(c_idx).noalias() = phi * pa;
        pb_phi.topRows(c_idx).noalias() = phi * pb;
        if (need_tau) {
          for (int k = 0; k < 3; ++k) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dk(ao_buf.data() + static_cast<std::size_t>(k + 1) * count * nao_, c_idx, n);
            dpa[k].topRows(c_idx).noalias() = dk * pa;
            dpb[k].topRows(c_idx).noalias() = dk * pb;
          }
        }
        for (Eigen::Index p = 0; p < c_idx; ++p) {
          const std::size_t g = begin + static_cast<std::size_t>(p);
          rho0_[0][g] = std::max(0.0, phi.row(p).dot(pa_phi.row(p)));
          rho0_[1][g] = std::max(0.0, phi.row(p).dot(pb_phi.row(p)));
          if (xc_order_ >= 1U) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  ao_buf.data() +
                      (static_cast<std::size_t>(k + 1) * count + static_cast<std::size_t>(p)) *
                          nao_,
                  n);
              grad0_[0][3 * g + k] = 2.0 * dkp.dot(pa_phi.row(p));
              grad0_[1][3 * g + k] = 2.0 * dkp.dot(pb_phi.row(p));
            }
          }
          if (need_tau) {
            double ta = 0.0, tb = 0.0;
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  ao_buf.data() +
                      (static_cast<std::size_t>(k + 1) * count + static_cast<std::size_t>(p)) *
                          nao_,
                  n);
              ta += 0.5 * dkp.dot(dpa[k].row(p));
              tb += 0.5 * dkp.dot(dpb[k].row(p));
            }
            tau0_[0][g] = std::max(0.0, ta);
            tau0_[1][g] = std::max(0.0, tb);
          }
        }
      }
    });
  }

  /** Contract (da_sym, db_sym) through the spin-polarized XC kernel (f_aa, f_ab, f_ba, f_bb),
   * returning exact symmetric AO matrices (dV_xc^alpha, dV_xc^beta). */
  std::pair<Eigen::MatrixXd, Eigen::MatrixXd> contract(const Eigen::MatrixXd& da_sym,
                                                       const Eigen::MatrixXd& db_sym) const {
    const auto n = static_cast<Eigen::Index>(nao_);
    if (!grid_ || !method_.is_dft || !method_.eval_point) {
      return {Eigen::MatrixXd::Zero(n, n), Eigen::MatrixXd::Zero(n, n)};
    }
    const std::size_t npts = grid_->point_count();
    const unsigned order = xc_order_;
    const std::size_t jets = (order == 0U) ? 1U : 4U;
    const bool need_tau = (method_.ingredient_mask & 8U) != 0U;
    const double* weights = grid_->weights().data();

    constexpr std::size_t tile = 256;
    const std::size_t ntiles = (npts + tile - 1) / tile;
    const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
    std::vector<Eigen::MatrixXd> tva(nthreads, Eigen::MatrixXd::Zero(n, n));
    std::vector<Eigen::MatrixXd> tvb(nthreads, Eigen::MatrixXd::Zero(n, n));

    generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
      std::vector<double> ao_buf;
      if (!has_ao_cache_) ao_buf.resize(jets * tile * nao_);
      Eigen::MatrixXd pda(tile, n), pdb(tile, n);
      Eigen::MatrixXd dpda[3], dpdb[3];
      if (need_tau) {
        for (int k = 0; k < 3; ++k) {
          dpda[k].resize(tile, n);
          dpdb[k].resize(tile, n);
        }
      }
      Eigen::MatrixXd w0a(tile, n), w0b(tile, n);
      Eigen::MatrixXd wka[3], wkb[3];
      if (need_tau) {
        for (int k = 0; k < 3; ++k) {
          wka[k].resize(tile, n);
          wkb[k].resize(tile, n);
        }
      }
      Eigen::MatrixXd va_loc = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd vb_loc = Eigen::MatrixXd::Zero(n, n);
      Eigen::MatrixXd vta_loc, vtb_loc;
      if (need_tau) {
        vta_loc = Eigen::MatrixXd::Zero(n, n);
        vtb_loc = Eigen::MatrixXd::Zero(n, n);
      }

      for (std::size_t t = tid; t < ntiles; t += workers) {
        const std::size_t begin = t * tile;
        const std::size_t count = std::min(tile, npts - begin);
        const auto c_idx = static_cast<Eigen::Index>(count);
        const double* phi_ptr = nullptr;
        const double* dphi_ptr[3]{nullptr, nullptr, nullptr};
        if (has_ao_cache_) {
          phi_ptr = ao_cache_.data() + begin * nao_;
          if (order >= 1U) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] =
                  ao_cache_.data() + ((static_cast<std::size_t>(k) + 1) * npts + begin) * nao_;
          }
        } else {
          basis_.evaluate(grid_->points().data() + 3 * begin, count, order, 0, nao_, ao_buf.data(),
                          jets * count * nao_);
          phi_ptr = ao_buf.data();
          if (order >= 1U) {
            for (int k = 0; k < 3; ++k)
              dphi_ptr[k] = ao_buf.data() + (static_cast<std::size_t>(k) + 1) * count * nao_;
          }
        }

        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            phi(phi_ptr, c_idx, n);
        pda.topRows(c_idx).noalias() = phi * da_sym;
        pdb.topRows(c_idx).noalias() = phi * db_sym;
        if (need_tau) {
          for (int k = 0; k < 3; ++k) {
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                dk(dphi_ptr[k], c_idx, n);
            dpda[k].topRows(c_idx).noalias() = dk * da_sym;
            dpdb[k].topRows(c_idx).noalias() = dk * db_sym;
          }
        }

        bool tile_nonzero = false;
        for (Eigen::Index p = 0; p < c_idx; ++p) {
          const std::size_t g = begin + static_cast<std::size_t>(p);
          const double r0[2] = {rho0_[0][g], rho0_[1][g]};
          const double wt = weights[g];
          if (r0[0] + r0[1] <= 1e-13 || wt == 0.0) {
            w0a.row(p).setZero();
            w0b.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) {
                wka[k].row(p).setZero();
                wkb[k].row(p).setZero();
              }
            }
            continue;
          }
          const double dr[2] = {phi.row(p).dot(pda.row(p)), phi.row(p).dot(pdb.row(p))};
          double dg[2][3]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
          if (order >= 1U) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              dg[0][k] = 2.0 * dkp.dot(pda.row(p));
              dg[1][k] = 2.0 * dkp.dot(pdb.row(p));
            }
          }
          double dt[2]{0.0, 0.0};
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              dt[0] += 0.5 * dkp.dot(dpda[k].row(p));
              dt[1] += 0.5 * dkp.dot(dpdb[k].row(p));
            }
          }
          double h = 1e-6;
          for (int s = 0; s < 2; ++s) {
            if (r0[s] > 1e-13 && std::abs(dr[s]) > 0.0)
              h = std::min(h, 0.1 * r0[s] / std::abs(dr[s]));
            if (need_tau && tau0_[s][g] > 1e-14 && std::abs(dt[s]) > 0.0)
              h = std::min(h, 0.1 * tau0_[s][g] / std::abs(dt[s]));
          }
          if (h < 1e-13) {
            w0a.row(p).setZero();
            w0b.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) {
                wka[k].row(p).setZero();
                wkb[k].row(p).setZero();
              }
            }
            continue;
          }
          const double g0[2][3] = {
              {order >= 1U ? grad0_[0][3 * g + 0] : 0.0, order >= 1U ? grad0_[0][3 * g + 1] : 0.0,
               order >= 1U ? grad0_[0][3 * g + 2] : 0.0},
              {order >= 1U ? grad0_[1][3 * g + 0] : 0.0, order >= 1U ? grad0_[1][3 * g + 1] : 0.0,
               order >= 1U ? grad0_[1][3 * g + 2] : 0.0}};
          const double t0[2] = {need_tau ? tau0_[0][g] : 0.0, need_tau ? tau0_[1][g] : 0.0};
          const double rho_p[2] = {std::max(0.0, r0[0] + h * dr[0]),
                                   std::max(0.0, r0[1] + h * dr[1])};
          const double rho_m[2] = {std::max(0.0, r0[0] - h * dr[0]),
                                   std::max(0.0, r0[1] - h * dr[1])};
          const double grad_p[2][3] = {
              {g0[0][0] + h * dg[0][0], g0[0][1] + h * dg[0][1], g0[0][2] + h * dg[0][2]},
              {g0[1][0] + h * dg[1][0], g0[1][1] + h * dg[1][1], g0[1][2] + h * dg[1][2]}};
          const double grad_m[2][3] = {
              {g0[0][0] - h * dg[0][0], g0[0][1] - h * dg[0][1], g0[0][2] - h * dg[0][2]},
              {g0[1][0] - h * dg[1][0], g0[1][1] - h * dg[1][1], g0[1][2] - h * dg[1][2]}};
          const double tau_p[2] = {std::max(0.0, t0[0] + h * dt[0]),
                                   std::max(0.0, t0[1] + h * dt[1])};
          const double tau_m[2] = {std::max(0.0, t0[0] - h * dt[0]),
                                   std::max(0.0, t0[1] - h * dt[1])};

          const auto vp = method_.eval_point(rho_p, grad_p, tau_p);
          const auto vm = method_.eval_point(rho_m, grad_m, tau_m);
          const double inv_2h = 0.5 / h;
          const double dvra = (vp.rho[0] - vm.rho[0]) * inv_2h;
          const double dvrb = (vp.rho[1] - vm.rho[1]) * inv_2h;
          double dvga[3]{0.0, 0.0, 0.0}, dvgb[3]{0.0, 0.0, 0.0};
          if (order >= 1U) {
            for (int k = 0; k < 3; ++k) {
              dvga[k] = (vp.gradient[0][k] - vm.gradient[0][k]) * inv_2h;
              dvgb[k] = (vp.gradient[1][k] - vm.gradient[1][k]) * inv_2h;
            }
          }
          const double dvka = need_tau ? (vp.kinetic[0] - vm.kinetic[0]) * inv_2h : 0.0;
          const double dvkb = need_tau ? (vp.kinetic[1] - vm.kinetic[1]) * inv_2h : 0.0;
          if (!std::isfinite(dvra) || !std::isfinite(dvrb) || !std::isfinite(dvga[0]) ||
              !std::isfinite(dvga[1]) || !std::isfinite(dvga[2]) || !std::isfinite(dvgb[0]) ||
              !std::isfinite(dvgb[1]) || !std::isfinite(dvgb[2]) || !std::isfinite(dvka) ||
              !std::isfinite(dvkb)) {
            w0a.row(p).setZero();
            w0b.row(p).setZero();
            if (need_tau) {
              for (int k = 0; k < 3; ++k) {
                wka[k].row(p).setZero();
                wkb[k].row(p).setZero();
              }
            }
            continue;
          }

          tile_nonzero = true;
          w0a.row(p) = (0.5 * wt * dvra) * phi.row(p);
          w0b.row(p) = (0.5 * wt * dvrb) * phi.row(p);
          if (order >= 1U) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              w0a.row(p).noalias() += (wt * dvga[k]) * dkp;
              w0b.row(p).noalias() += (wt * dvgb[k]) * dkp;
            }
          }
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<const Eigen::RowVectorXd> dkp(
                  dphi_ptr[k] + static_cast<std::size_t>(p) * nao_, n);
              wka[k].row(p) = (wt * dvka) * dkp;
              wkb[k].row(p) = (wt * dvkb) * dkp;
            }
          }
        }
        if (tile_nonzero) {
          va_loc.noalias() += phi.transpose() * w0a.topRows(c_idx);
          vb_loc.noalias() += phi.transpose() * w0b.topRows(c_idx);
          if (need_tau) {
            for (int k = 0; k < 3; ++k) {
              Eigen::Map<
                  const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                  dk(dphi_ptr[k], c_idx, n);
              vta_loc.noalias() += dk.transpose() * wka[k].topRows(c_idx);
              vtb_loc.noalias() += dk.transpose() * wkb[k].topRows(c_idx);
            }
          }
        }
      }
      tva[tid] = va_loc + va_loc.transpose();
      tvb[tid] = vb_loc + vb_loc.transpose();
      if (need_tau) {
        tva[tid].noalias() += vta_loc;
        tvb[tid].noalias() += vtb_loc;
      }
    });

    Eigen::MatrixXd va = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd vb = Eigen::MatrixXd::Zero(n, n);
    for (unsigned t = 0; t < nthreads; ++t) {
      va.noalias() += tva[t];
      vb.noalias() += tvb[t];
    }
    return {(0.5 * (va + va.transpose())).eval(), (0.5 * (vb + vb.transpose())).eval()};
  }

 private:
  const generativeqc::dft::AoBasis& basis_;
  ResponseMethodSpec method_;
  std::size_t nao_{};
  std::optional<generativeqc::dft::MolecularGrid> grid_;
  unsigned xc_order_{0};
  bool has_ao_cache_{false};
  std::vector<double> ao_cache_;
  std::vector<double> rho0_[2];
  std::vector<double> grad0_[2];
  std::vector<double> tau0_[2];
};

/** Compute Multiwfn-style Hole-Electron spatial overlap/CT indices on the molecular grid
 * from the state's NTO decomposition (rho_hole = sum_k lambda_k |psi_h,k|^2,
 * rho_elec = sum_k lambda_k |psi_e,k|^2). */
inline HoleElectronIndices compute_hole_electron_indices(
    const generativeqc::dft::AoBasis& basis, const generativeqc::dft::MolecularGrid& grid,
    const std::vector<NtoPair>& all_ntos) {
  HoleElectronIndices out{};
  if (all_ntos.empty()) return out;
  const std::size_t nao = basis.nao;
  const std::size_t npts = grid.point_count();
  const double* pts = grid.points().data();
  const double* wts = grid.weights().data();

  // Retain all NTO pairs carrying > 1e-4 weight (typically 1-4 pairs cover > 99.99%).
  std::vector<const NtoPair*> active;
  double w_sum = 0.0;
  for (const auto& pair : all_ntos) {
    if (pair.weight > 1e-4 && pair.hole_ao.size() == nao && pair.particle_ao.size() == nao) {
      active.push_back(&pair);
      w_sum += pair.weight;
    }
  }
  if (active.empty() || w_sum <= 0.0) return out;
  const std::size_t nk = active.size();
  const auto n = static_cast<Eigen::Index>(nao);
  Eigen::MatrixXd c_h(n, static_cast<Eigen::Index>(nk));
  Eigen::MatrixXd c_e(n, static_cast<Eigen::Index>(nk));
  std::vector<double> lam(nk);
  for (std::size_t k = 0; k < nk; ++k) {
    lam[k] = active[k]->weight / w_sum;
    for (std::size_t mu = 0; mu < nao; ++mu) {
      c_h(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(k)) = active[k]->hole_ao[mu];
      c_e(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(k)) = active[k]->particle_ao[mu];
    }
  }

  // Pass 1: integrate Sr, norm_h, norm_e, centroids r_h, r_e, and full 3x3 second moments.
  struct Accum {
    double nh{0.0}, ne{0.0}, sr{0.0};
    std::array<double, 3> rh{0.0, 0.0, 0.0}, re{0.0, 0.0, 0.0};
    std::array<double, 3> r2h{0.0, 0.0, 0.0}, r2e{0.0, 0.0, 0.0};
    // Mixed second moments [xy, xz, yz] for rotationally invariant directional variance
    // u^T Sigma u.
    std::array<double, 3> rxy_h{0.0, 0.0, 0.0}, rxy_e{0.0, 0.0, 0.0};
  };
  constexpr std::size_t tile = 256;
  const std::size_t ntiles = (npts + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
  std::vector<Accum> tacc(nthreads);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::vector<double> ao_buf(tile * nao);
    Eigen::MatrixXd psi_h(tile, static_cast<Eigen::Index>(nk));
    Eigen::MatrixXd psi_e(tile, static_cast<Eigen::Index>(nk));
    Accum loc;
    for (std::size_t t = tid; t < ntiles; t += workers) {
      const std::size_t begin = t * tile;
      const std::size_t count = std::min(tile, npts - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      basis.evaluate(pts + 3 * begin, count, 0, 0, nao, ao_buf.data(), count * nao);
      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          ao_buf.data(), c_idx, n);
      psi_h.topRows(c_idx).noalias() = phi * c_h;
      psi_e.topRows(c_idx).noalias() = phi * c_e;
      for (Eigen::Index p = 0; p < c_idx; ++p) {
        const std::size_t g = begin + static_cast<std::size_t>(p);
        const double w = wts[g];
        if (w == 0.0) continue;
        double rho_h = 0.0, rho_e = 0.0;
        for (std::size_t k = 0; k < nk; ++k) {
          const double vh = psi_h(p, static_cast<Eigen::Index>(k));
          const double ve = psi_e(p, static_cast<Eigen::Index>(k));
          rho_h += lam[k] * vh * vh;
          rho_e += lam[k] * ve * ve;
        }
        const double wh = w * rho_h;
        const double we = w * rho_e;
        loc.nh += wh;
        loc.ne += we;
        if (rho_h > 0.0 && rho_e > 0.0) loc.sr += w * std::sqrt(rho_h * rho_e);
        const double x = pts[3 * g + 0];
        const double y = pts[3 * g + 1];
        const double z = pts[3 * g + 2];
        loc.rh[0] += wh * x;
        loc.rh[1] += wh * y;
        loc.rh[2] += wh * z;
        loc.re[0] += we * x;
        loc.re[1] += we * y;
        loc.re[2] += we * z;
        loc.r2h[0] += wh * x * x;
        loc.r2h[1] += wh * y * y;
        loc.r2h[2] += wh * z * z;
        loc.rxy_h[0] += wh * x * y;
        loc.rxy_h[1] += wh * x * z;
        loc.rxy_h[2] += wh * y * z;
        loc.r2e[0] += we * x * x;
        loc.r2e[1] += we * y * y;
        loc.r2e[2] += we * z * z;
        loc.rxy_e[0] += we * x * y;
        loc.rxy_e[1] += we * x * z;
        loc.rxy_e[2] += we * y * z;
      }
    }
    tacc[tid] = loc;
  });

  Accum tot;
  for (const auto& a : tacc) {
    tot.nh += a.nh;
    tot.ne += a.ne;
    tot.sr += a.sr;
    for (int k = 0; k < 3; ++k) {
      tot.rh[k] += a.rh[k];
      tot.re[k] += a.re[k];
      tot.r2h[k] += a.r2h[k];
      tot.r2e[k] += a.r2e[k];
      tot.rxy_h[k] += a.rxy_h[k];
      tot.rxy_e[k] += a.rxy_e[k];
    }
  }
  if (tot.nh <= 1e-10 || tot.ne <= 1e-10) return out;

  out.sr = std::clamp(tot.sr / std::sqrt(tot.nh * tot.ne), 0.0, 1.0);
  std::array<double, 3> rh{}, re{}, sig_h{}, sig_e{};
  Eigen::Matrix3d cov_h = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d cov_e = Eigen::Matrix3d::Zero();
  for (int k = 0; k < 3; ++k) {
    rh[k] = tot.rh[k] / tot.nh;
    re[k] = tot.re[k] / tot.ne;
    const double vh = std::max(0.0, tot.r2h[k] / tot.nh - rh[k] * rh[k]);
    const double ve = std::max(0.0, tot.r2e[k] / tot.ne - re[k] * re[k]);
    cov_h(k, k) = vh;
    cov_e(k, k) = ve;
    sig_h[k] = std::sqrt(vh);
    sig_e[k] = std::sqrt(ve);
    out.r_hole_angstrom[k] = rh[k] * kBohrToAngstrom;
    out.r_elec_angstrom[k] = re[k] * kBohrToAngstrom;
  }
  cov_h(0, 1) = cov_h(1, 0) = tot.rxy_h[0] / tot.nh - rh[0] * rh[1];
  cov_h(0, 2) = cov_h(2, 0) = tot.rxy_h[1] / tot.nh - rh[0] * rh[2];
  cov_h(1, 2) = cov_h(2, 1) = tot.rxy_h[2] / tot.nh - rh[1] * rh[2];
  cov_e(0, 1) = cov_e(1, 0) = tot.rxy_e[0] / tot.ne - re[0] * re[1];
  cov_e(0, 2) = cov_e(2, 0) = tot.rxy_e[1] / tot.ne - re[0] * re[2];
  cov_e(1, 2) = cov_e(2, 1) = tot.rxy_e[2] / tot.ne - re[1] * re[2];

  const double dx = re[0] - rh[0];
  const double dy = re[1] - rh[1];
  const double dz = re[2] - rh[2];
  const double d_bohr = std::hypot(dx, dy, dz);
  const double sig_h_norm = std::hypot(sig_h[0], sig_h[1], sig_h[2]);
  const double sig_e_norm = std::hypot(sig_e[0], sig_e[1], sig_e[2]);
  const double h_bohr = 0.5 * (sig_h_norm + sig_e_norm);
  double h_ct_bohr = h_bohr;
  if (d_bohr > 1e-10) {
    // Rotationally invariant directional width along unit centroid-separation vector u:
    //   H_CT = 0.5 * (sqrt(u^T Sigma_h u) + sqrt(u^T Sigma_e u)).
    const Eigen::Vector3d u(dx / d_bohr, dy / d_bohr, dz / d_bohr);
    const double var_h_u = std::max(0.0, u.dot(cov_h * u));
    const double var_e_u = std::max(0.0, u.dot(cov_e * u));
    h_ct_bohr = 0.5 * (std::sqrt(var_h_u) + std::sqrt(var_e_u));
  }
  out.d_angstrom = d_bohr * kBohrToAngstrom;
  out.h_angstrom = h_bohr * kBohrToAngstrom;
  out.h_ct_angstrom = h_ct_bohr * kBohrToAngstrom;
  out.t_angstrom = (d_bohr - h_ct_bohr) * kBohrToAngstrom;
  out.is_charge_transfer = (out.t_angstrom > 0.0);
  return out;
}

/** Run closed-shell TD-DFT / CIS (TDA or full RPA, Singlet or Triplet) via Davidson iteration,
 * computing UV-Vis oscillator strengths, ECD rotatory strengths (length & velocity gauges),
 * dominant transitions, NTOs, and Multiwfn Hole-Electron spatial indices. */
inline TddftResult solve_tddft(ResponseOperator& op, std::size_t requested_roots, bool use_rpa,
                               bool triplet) {
  if (!triplet && op.method().has_nonlocal_correlation) {
    throw std::invalid_argument(
        "Singlet TD-DFT is not yet supported for nonlocal-correlation (VV10) functionals such as " +
        op.method().method_name +
        " because the nonlocal response kernel f_c^NL is omitted; use a functional without VV10 "
        "(e.g. B3LYP, PBE0, CAM-B3LYP, r2SCAN, or PBE).");
  }
  const std::size_t nia = op.nia();
  const std::size_t n_roots =
      std::clamp<std::size_t>(requested_roots, 1, std::min<std::size_t>(nia, 20));
  const auto dim = static_cast<Eigen::Index>(nia);

  // Order single excitations by ascending orbital energy gap eps_a - eps_i.
  std::vector<std::size_t> order(nia);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
    return op.diag_de()[static_cast<Eigen::Index>(a)] < op.diag_de()[static_cast<Eigen::Index>(b)];
  });

  // Initial orthonormal trial subspace.
  const std::size_t init_sub =
      std::min<std::size_t>(nia, std::max<std::size_t>(n_roots + 4, 2 * n_roots));
  const std::size_t max_sub = std::min<std::size_t>(nia, std::max<std::size_t>(n_roots * 8, 48));
  std::vector<Eigen::VectorXd> basis_u;
  basis_u.reserve(max_sub);
  for (std::size_t k = 0; k < init_sub; ++k) {
    Eigen::VectorXd e = Eigen::VectorXd::Zero(dim);
    e[static_cast<Eigen::Index>(order[k])] = 1.0;
    basis_u.push_back(std::move(e));
  }

  auto orthogonalize_append = [&](std::vector<Eigen::VectorXd>& sub, Eigen::VectorXd v) -> bool {
    // Two-pass Modified Gram-Schmidt for numerical stability.
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& u : sub) v.noalias() -= u.dot(v) * u;
    }
    const double nrm = v.norm();
    if (nrm > 1e-8) {
      sub.push_back(v / nrm);
      return true;
    }
    return false;
  };

  Eigen::VectorXd evals(static_cast<Eigen::Index>(n_roots));
  std::vector<Eigen::VectorXd> x_vecs(n_roots);
  std::vector<Eigen::VectorXd> y_vecs(n_roots);
  std::vector<double> residuals(n_roots, 0.0);
  bool converged = false;
  bool stagnated = false;
  std::size_t iter = 0;
  constexpr std::size_t kMaxIter = 60;
  constexpr double kResTol = 1e-5;

  if (!use_rpa) {
    // --- TDA / CIS: Hermitian Davidson for A * X = omega * X ---
    std::vector<Eigen::VectorXd> au;
    au.reserve(max_sub);
    for (; iter < kMaxIter; ++iter) {
      while (au.size() < basis_u.size()) {
        au.push_back(op.apply_tda(basis_u[au.size()], triplet));
      }
      const auto m = static_cast<Eigen::Index>(basis_u.size());
      Eigen::MatrixXd h_sub(m, m);
      for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = i; j < m; ++j) {
          const double v =
              basis_u[static_cast<std::size_t>(i)].dot(au[static_cast<std::size_t>(j)]);
          h_sub(i, j) = v;
          h_sub(j, i) = v;
        }
      }
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(h_sub);
      if (es.info() != Eigen::Success)
        throw std::runtime_error("Davidson subspace diagonalization failed.");

      std::vector<Eigen::VectorXd> new_dirs;
      bool all_ok = true;
      for (std::size_t r = 0; r < n_roots; ++r) {
        const auto ri = static_cast<Eigen::Index>(r);
        const double omega = es.eigenvalues()[ri];
        evals[ri] = omega;
        Eigen::VectorXd x = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd ax = Eigen::VectorXd::Zero(dim);
        for (Eigen::Index k = 0; k < m; ++k) {
          const double c = es.eigenvectors()(k, ri);
          x.noalias() += c * basis_u[static_cast<std::size_t>(k)];
          ax.noalias() += c * au[static_cast<std::size_t>(k)];
        }
        const Eigen::VectorXd res = ax - omega * x;
        const double rn = res.norm();
        residuals[r] = rn;
        x_vecs[r] = std::move(x);
        y_vecs[r] = Eigen::VectorXd::Zero(dim);
        if (rn > kResTol) {
          all_ok = false;
          Eigen::VectorXd pre(dim);
          for (Eigen::Index p = 0; p < dim; ++p) {
            double denom = op.diag_de()[p] - omega;
            if (std::abs(denom) < 0.05) denom = (denom >= 0.0 ? 0.05 : -0.05);
            pre[p] = res[p] / denom;
          }
          new_dirs.push_back(std::move(pre));
        }
      }
      if (all_ok) {
        converged = true;
        ++iter;
        break;
      }
      if (basis_u.size() + new_dirs.size() > max_sub) {
        // Thick restart retaining current Ritz vectors.
        std::vector<Eigen::VectorXd> next_u;
        next_u.reserve(max_sub);
        const std::size_t keep =
            std::min<std::size_t>(basis_u.size(), std::max(n_roots + 4, 2 * n_roots));
        for (std::size_t r = 0; r < keep; ++r) {
          Eigen::VectorXd v = Eigen::VectorXd::Zero(dim);
          for (Eigen::Index k = 0; k < m; ++k)
            v.noalias() += es.eigenvectors()(k, static_cast<Eigen::Index>(r)) *
                           basis_u[static_cast<std::size_t>(k)];
          orthogonalize_append(next_u, std::move(v));
        }
        basis_u = std::move(next_u);
        au.clear();
      }
      std::size_t added = 0;
      for (auto& d : new_dirs) {
        if (basis_u.size() >= nia) break;
        if (orthogonalize_append(basis_u, std::move(d))) ++added;
      }
      if (added == 0) {
        // At least one root failed the residual gate (`all_ok == false`), yet no new
        // linearly independent correction direction could be appended: report stagnation
        // rather than claiming convergence.
        stagnated = true;
        ++iter;
        break;
      }
    }
  } else if (!op.has_hf_exchange()) {
    // --- Pure-DFT Full RPA (c_hf == 0): (A - B) = diag(eps_a - eps_i) is strictly diagonal.
    // Solve the exact symmetric Casida eigenproblem M * c = omega^2 * c where
    // M = D^(1/2) (A + B) D^(1/2), then recover Z = D^(1/2) c / sqrt(w), W = sqrt(w) D^(-1/2) c.
    Eigen::VectorXd sqrt_de(dim), inv_sqrt_de(dim);
    for (Eigen::Index p = 0; p < dim; ++p) {
      const double d = std::max(1e-12, op.diag_de()[p]);
      sqrt_de[p] = std::sqrt(d);
      inv_sqrt_de[p] = 1.0 / sqrt_de[p];
    }
    auto apply_casida = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
      return sqrt_de.cwiseProduct(op.apply_a_plus_b(sqrt_de.cwiseProduct(v), triplet));
    };
    std::vector<Eigen::VectorXd> mu;
    mu.reserve(max_sub);
    for (; iter < kMaxIter; ++iter) {
      while (mu.size() < basis_u.size()) {
        mu.push_back(apply_casida(basis_u[mu.size()]));
      }
      const auto m = static_cast<Eigen::Index>(basis_u.size());
      Eigen::MatrixXd m_sub(m, m);
      for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = i; j < m; ++j) {
          const double v =
              basis_u[static_cast<std::size_t>(i)].dot(mu[static_cast<std::size_t>(j)]);
          m_sub(i, j) = m_sub(j, i) = v;
        }
      }
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(m_sub);
      if (es.info() != Eigen::Success)
        throw std::runtime_error("Pure-DFT Casida subspace diagonalization failed.");

      std::vector<Eigen::VectorXd> new_dirs;
      bool all_ok = true;
      for (std::size_t r = 0; r < n_roots; ++r) {
        const auto ri = static_cast<Eigen::Index>(r);
        const double w2 = es.eigenvalues()[ri];
        const double omega = w2 > 0.0 ? std::sqrt(w2) : -std::sqrt(-w2);
        evals[ri] = omega;
        const double abs_w = std::max(std::abs(omega), 1e-8);
        Eigen::VectorXd c = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd mc = Eigen::VectorXd::Zero(dim);
        for (Eigen::Index k = 0; k < m; ++k) {
          const double coeff = es.eigenvectors()(k, ri);
          c.noalias() += coeff * basis_u[static_cast<std::size_t>(k)];
          mc.noalias() += coeff * mu[static_cast<std::size_t>(k)];
        }
        const Eigen::VectorXd res = mc - w2 * c;
        // Scale Casida residual by 1/(2*omega) to match linear-response residual units.
        const double rn = res.norm() / std::max(2.0 * abs_w, 1.0);
        residuals[r] = rn;
        const Eigen::VectorXd z_vec = sqrt_de.cwiseProduct(c) / std::sqrt(abs_w);
        const Eigen::VectorXd w_vec = inv_sqrt_de.cwiseProduct(c) * std::sqrt(abs_w);
        x_vecs[r] = 0.5 * (z_vec + w_vec);
        y_vecs[r] = 0.5 * (z_vec - w_vec);
        if (rn > kResTol) {
          all_ok = false;
          Eigen::VectorXd pre(dim);
          for (Eigen::Index p = 0; p < dim; ++p) {
            double denom = op.diag_de()[p] * op.diag_de()[p] - w2;
            if (std::abs(denom) < 0.02) denom = (denom >= 0.0 ? 0.02 : -0.02);
            pre[p] = res[p] / denom;
          }
          new_dirs.push_back(std::move(pre));
        }
      }
      if (all_ok) {
        converged = true;
        ++iter;
        break;
      }
      if (basis_u.size() + new_dirs.size() > max_sub) {
        std::vector<Eigen::VectorXd> next_u;
        next_u.reserve(max_sub);
        const std::size_t keep =
            std::min<std::size_t>(basis_u.size(), std::max(n_roots + 4, 2 * n_roots));
        for (std::size_t r = 0; r < keep; ++r) {
          Eigen::VectorXd v = Eigen::VectorXd::Zero(dim);
          for (Eigen::Index k = 0; k < m; ++k)
            v.noalias() += es.eigenvectors()(k, static_cast<Eigen::Index>(r)) *
                           basis_u[static_cast<std::size_t>(k)];
          orthogonalize_append(next_u, std::move(v));
        }
        basis_u = std::move(next_u);
        mu.clear();
      }
      std::size_t added = 0;
      for (auto& d : new_dirs) {
        if (basis_u.size() >= nia) break;
        if (orthogonalize_append(basis_u, std::move(d))) ++added;
      }
      if (added == 0) {
        stagnated = true;
        ++iter;
        break;
      }
    }
  } else {
    // --- Hybrid / HF Full RPA: Paired-subspace Davidson for (A+B)Z = w*W, (A-B)W = w*Z ---
    std::vector<Eigen::VectorXd> ap_u;
    std::vector<Eigen::VectorXd> am_u;
    ap_u.reserve(max_sub);
    am_u.reserve(max_sub);
    for (; iter < kMaxIter; ++iter) {
      while (ap_u.size() < basis_u.size()) {
        const std::size_t idx = ap_u.size();
        ap_u.push_back(op.apply_a_plus_b(basis_u[idx], triplet));
        am_u.push_back(op.apply_a_minus_b(basis_u[idx]));
      }
      const auto m = static_cast<Eigen::Index>(basis_u.size());
      Eigen::MatrixXd a_plus(m, m), a_minus(m, m);
      for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = i; j < m; ++j) {
          const double vp =
              basis_u[static_cast<std::size_t>(i)].dot(ap_u[static_cast<std::size_t>(j)]);
          const double vm =
              basis_u[static_cast<std::size_t>(i)].dot(am_u[static_cast<std::size_t>(j)]);
          a_plus(i, j) = a_plus(j, i) = vp;
          a_minus(i, j) = a_minus(j, i) = vm;
        }
      }
      // Eigendecompose symmetric positive-definite A_- = V Lambda V^T.
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_m(a_minus);
      if (es_m.info() != Eigen::Success)
        throw std::runtime_error("RPA subspace (A-B) eigendecomposition failed.");
      Eigen::VectorXd sqrt_l(m), inv_sqrt_l(m);
      for (Eigen::Index k = 0; k < m; ++k) {
        const double lam = std::max(1e-12, es_m.eigenvalues()[k]);
        sqrt_l[k] = std::sqrt(lam);
        inv_sqrt_l[k] = 1.0 / sqrt_l[k];
      }
      const Eigen::MatrixXd am_half =
          es_m.eigenvectors() * sqrt_l.asDiagonal() * es_m.eigenvectors().transpose();
      const Eigen::MatrixXd am_inv_half =
          es_m.eigenvectors() * inv_sqrt_l.asDiagonal() * es_m.eigenvectors().transpose();

      Eigen::MatrixXd m_sym = am_half * a_plus * am_half;
      m_sym = (0.5 * (m_sym + m_sym.transpose())).eval();
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(m_sym);
      if (es.info() != Eigen::Success)
        throw std::runtime_error("RPA subspace Casida eigendecomposition failed.");

      std::vector<Eigen::VectorXd> new_dirs;
      bool all_ok = true;
      for (std::size_t r = 0; r < n_roots; ++r) {
        const auto ri = static_cast<Eigen::Index>(r);
        const double w2 = es.eigenvalues()[ri];
        const double omega = w2 > 0.0 ? std::sqrt(w2) : -std::sqrt(-w2);
        evals[ri] = omega;
        const double abs_w = std::max(std::abs(omega), 1e-8);
        const Eigen::VectorXd c = es.eigenvectors().col(ri);
        // z_sub = (1/sqrt(w)) * A_-^(1/2) c, w_sub = sqrt(w) * A_-^(-1/2) c  => z^T w = 1!
        const Eigen::VectorXd z_sub = (am_half * c) / std::sqrt(abs_w);
        const Eigen::VectorXd w_sub = (am_inv_half * c) * std::sqrt(abs_w);

        Eigen::VectorXd z_vec = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd w_vec = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd ap_z = Eigen::VectorXd::Zero(dim);
        Eigen::VectorXd am_w = Eigen::VectorXd::Zero(dim);
        for (Eigen::Index k = 0; k < m; ++k) {
          const auto ku = static_cast<std::size_t>(k);
          z_vec.noalias() += z_sub[k] * basis_u[ku];
          w_vec.noalias() += w_sub[k] * basis_u[ku];
          ap_z.noalias() += z_sub[k] * ap_u[ku];
          am_w.noalias() += w_sub[k] * am_u[ku];
        }
        const Eigen::VectorXd res_z = ap_z - omega * w_vec;
        const Eigen::VectorXd res_w = am_w - omega * z_vec;
        const double rn = std::hypot(res_z.norm(), res_w.norm());
        residuals[r] = rn;
        x_vecs[r] = 0.5 * (z_vec + w_vec);
        y_vecs[r] = 0.5 * (z_vec - w_vec);

        if (rn > kResTol) {
          all_ok = false;
          Eigen::VectorXd pre_z(dim), pre_w(dim);
          for (Eigen::Index p = 0; p < dim; ++p) {
            double d1 = op.diag_de()[p] - omega;
            if (std::abs(d1) < 0.05) d1 = (d1 >= 0.0 ? 0.05 : -0.05);
            double d2 = op.diag_de()[p] + omega;
            if (std::abs(d2) < 0.05) d2 = (d2 >= 0.0 ? 0.05 : -0.05);
            pre_z[p] = 0.5 * (res_z[p] + res_w[p]) / d1;
            pre_w[p] = 0.5 * (res_z[p] - res_w[p]) / d2;
          }
          new_dirs.push_back(std::move(pre_z));
          if (op.has_hf_exchange() && pre_w.norm() > 1e-6) {
            new_dirs.push_back(std::move(pre_w));
          }
        }
      }
      if (all_ok) {
        converged = true;
        ++iter;
        break;
      }
      if (basis_u.size() + new_dirs.size() > max_sub) {
        std::vector<Eigen::VectorXd> next_u;
        next_u.reserve(max_sub);
        for (std::size_t r = 0; r < n_roots; ++r) {
          orthogonalize_append(next_u, x_vecs[r] + y_vecs[r]);
          if (op.has_hf_exchange()) orthogonalize_append(next_u, x_vecs[r] - y_vecs[r]);
        }
        basis_u = std::move(next_u);
        ap_u.clear();
        am_u.clear();
      }
      std::size_t added = 0;
      for (auto& d : new_dirs) {
        if (basis_u.size() >= nia) break;
        if (orthogonalize_append(basis_u, std::move(d))) ++added;
      }
      if (added == 0) {
        stagnated = true;
        ++iter;
        break;
      }
    }
  }

  // Compute exact 1e electric dipole (r), nabla, and angular momentum (r - R_c) x nabla in MO (occ,
  // virt) basis.
  const std::size_t nao = op.nao();
  const auto n = static_cast<Eigen::Index>(nao);
  std::vector<double> r_ao_buf(3 * nao * nao, 0.0);
  generativeqc::integrals::position_integrals(op.system(), r_ao_buf);

  std::array<double, 3> charge_center{0.0, 0.0, 0.0};
  double z_sum = 0.0;
  for (const auto& atom : op.system().atoms) {
    const double q = static_cast<double>(atom.ionic_charge());
    for (int k = 0; k < 3; ++k) charge_center[k] += q * atom.position[k];
    z_sum += q;
  }
  if (z_sum > 0.0) {
    for (int k = 0; k < 3; ++k) charge_center[k] /= z_sum;
  }

  std::array<Eigen::MatrixXd, 3> nabla_ao, ang_mom_ao;
  build_nabla_and_angular_momentum(op.basis(), charge_center, nabla_ao, ang_mom_ao);

  std::array<Eigen::VectorXd, 3> r_ov, nab_ov, L_ov;
  for (int k = 0; k < 3; ++k) {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> r_mat(
        r_ao_buf.data() + static_cast<std::size_t>(k) * nao * nao, n, n);
    r_ov[k] = op.flatten_ov(op.c_occ().transpose() * r_mat * op.c_virt());
    nab_ov[k] = op.flatten_ov(op.c_occ().transpose() * nabla_ao[k] * op.c_virt());
    L_ov[k] = op.flatten_ov(op.c_occ().transpose() * ang_mom_ao[k] * op.c_virt());
  }

  // Ensure grid is available for Multiwfn Hole-Electron indices (works for both HF and DFT).
  const auto& grid = op.grid();

  TddftResult result;
  result.method = op.method().method_name;
  if (!op.method().is_dft)
    result.formal_model = use_rpa ? "TDHF (RPA)" : "CIS";
  else
    result.formal_model = use_rpa ? "TD-DFT (RPA)" : "TDA-DFT";
  result.rpa = use_rpa;
  result.triplet = triplet;
  result.used_df = op.used_df();
  result.nocc = op.nocc();
  result.nvirt = op.nvirt();
  result.nao = nao;
  result.davidson_iterations = iter;
  result.converged = converged;
  result.stagnated = stagnated;
  result.states.reserve(n_roots);

  for (std::size_t r = 0; r < n_roots; ++r) {
    ExcitedState st;
    st.index = r + 1;
    st.energy_ha = evals[static_cast<Eigen::Index>(r)];
    st.energy_ev = st.energy_ha * kHartreeToEv;
    st.wavelength_nm = st.energy_ev > 1e-6 ? kEvNmProduct / st.energy_ev : 0.0;
    st.wavenumber_cm1 = st.energy_ha * kHartreeToCm1;
    st.residual_norm = residuals[r];

    const Eigen::VectorXd z_sa = x_vecs[r] + y_vecs[r];
    const Eigen::VectorXd w_sa = x_vecs[r] - y_vecs[r];

    if (!triplet) {
      std::array<double, 3> r_0n{}, v_0n{}, L_0n{};
      for (int k = 0; k < 3; ++k) {
        r_0n[k] = std::numbers::sqrt2 * r_ov[k].dot(z_sa);
        L_0n[k] = std::numbers::sqrt2 * L_ov[k].dot(w_sa);
        v_0n[k] = (std::abs(st.energy_ha) > 1e-8)
                      ? (std::numbers::sqrt2 * nab_ov[k].dot(w_sa) / st.energy_ha)
                      : 0.0;
        st.transition_dipole_au[k] = -r_0n[k];     // mu = -r
        st.magnetic_dipole_au[k] = 0.5 * L_0n[k];  // Im(<0|m|n>) in units of 2*mu_B -> 0.5*L
      }
      const double mu2 = r_0n[0] * r_0n[0] + r_0n[1] * r_0n[1] + r_0n[2] * r_0n[2];
      st.oscillator_strength = std::max(0.0, (2.0 / 3.0) * st.energy_ha * mu2);
      const double r_dot_L = r_0n[0] * L_0n[0] + r_0n[1] * L_0n[1] + r_0n[2] * L_0n[2];
      const double v_dot_L = v_0n[0] * L_0n[0] + v_0n[1] * L_0n[1] + v_0n[2] * L_0n[2];
      st.rotatory_strength_len_cgs40 = kRotatoryAuToCgs40 * r_dot_L;
      st.rotatory_strength_vel_cgs40 = kRotatoryAuToCgs40 * v_dot_L;
    }

    // Dominant single-excitation transitions (weight = X_ia^2 - Y_ia^2, normalized).
    std::vector<TransitionComponent> comps;
    comps.reserve(nia);
    double total_w = 0.0;
    for (std::size_t i = 0; i < op.nocc(); ++i) {
      for (std::size_t a = 0; a < op.nvirt(); ++a) {
        const auto idx = static_cast<Eigen::Index>(i * op.nvirt() + a);
        const double w = x_vecs[r][idx] * x_vecs[r][idx] - y_vecs[r][idx] * y_vecs[r][idx];
        total_w += std::max(0.0, w);
        if (w > 0.01) comps.push_back({i, a, w});
      }
    }
    if (total_w > 0.0) {
      for (auto& c : comps) c.weight /= total_w;
    }
    std::ranges::sort(comps, [](const auto& a, const auto& b) { return a.weight > b.weight; });
    if (comps.size() > 5) comps.resize(5);
    st.transitions = std::move(comps);

    // Natural Transition Orbitals (SVD of transition density T = X + Y, Martin 2003).
    const Eigen::MatrixXd t_mat = op.unflatten_ov(z_sa);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(t_mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto& svals = svd.singularValues();
    const double s2_sum = svals.squaredNorm();
    std::vector<NtoPair> all_ntos;
    if (s2_sum > 1e-16) {
      const Eigen::Index nk = svals.size();
      const Eigen::MatrixXd hole_ao = op.c_occ() * svd.matrixU();
      const Eigen::MatrixXd part_ao = op.c_virt() * svd.matrixV();
      for (Eigen::Index k = 0; k < nk; ++k) {
        const double lam = (svals[k] * svals[k]) / s2_sum;
        if (lam < 1e-4 && k >= 1) break;
        NtoPair pair;
        pair.weight = lam;
        pair.hole_ao.resize(nao);
        pair.particle_ao.resize(nao);
        for (std::size_t mu = 0; mu < nao; ++mu) {
          pair.hole_ao[mu] = hole_ao(static_cast<Eigen::Index>(mu), k);
          pair.particle_ao[mu] = part_ao(static_cast<Eigen::Index>(mu), k);
        }
        all_ntos.push_back(std::move(pair));
      }
    }
    st.hole_electron = compute_hole_electron_indices(op.basis(), grid, all_ntos);
    // Retain top 2 NTO pairs per state for instant 3D WebGL isosurface rendering.
    if (all_ntos.size() > 2) all_ntos.resize(2);
    st.ntos = std::move(all_ntos);

    result.states.push_back(std::move(st));
  }
  return result;
}

/** Exact analytic CPHF/CPKS static electric dipole polarizability tensor:
 *    alpha_{ab} = 4 * r_a^T (A + B)^{-1} r_b   (Bohr^3).
 * Solved via preconditioned CG on the exact (A + B) singlet linear-response operator. */
inline PolarizabilityResult solve_static_polarizability(ResponseOperator& op) {
  if (op.method().has_nonlocal_correlation) {
    throw std::invalid_argument(
        "Static polarizability is not yet supported for nonlocal-correlation (VV10) functionals "
        "such as " +
        op.method().method_name +
        " because the nonlocal response kernel f_c^NL is omitted; use a functional without VV10 "
        "(e.g. B3LYP, PBE0, r2SCAN, or PBE).");
  }
  const std::size_t nao = op.nao();
  const auto n = static_cast<Eigen::Index>(nao);
  std::vector<double> r_ao_buf(3 * nao * nao, 0.0);
  generativeqc::integrals::position_integrals(op.system(), r_ao_buf);

  std::array<Eigen::VectorXd, 3> r_ov;
  for (int k = 0; k < 3; ++k) {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> r_mat(
        r_ao_buf.data() + static_cast<std::size_t>(k) * nao * nao, n, n);
    r_ov[k] = op.flatten_ov(op.c_occ().transpose() * r_mat * op.c_virt());
  }

  std::array<Eigen::VectorXd, 3> u_ov;
  std::size_t total_iters = 0;
  bool all_conv = true;
  for (int b = 0; b < 3; ++b) {
    bool ok = false;
    auto [sol, it] =
        op.solve_pcg([&](const Eigen::VectorXd& v) { return op.apply_a_plus_b(v, false); }, r_ov[b],
                     1e-9, 80, &ok);
    u_ov[b] = std::move(sol);
    total_iters += it;
    all_conv = all_conv && ok;
  }

  PolarizabilityResult res;
  res.method = op.method().method_name;
  res.used_df = op.used_df();
  res.cg_iterations = total_iters;
  res.converged = all_conv;

  Eigen::Matrix3d alpha;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) alpha(a, b) = 4.0 * r_ov[a].dot(u_ov[b]);
  alpha = (0.5 * (alpha + alpha.transpose())).eval();
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) res.tensor_bohr3[a][b] = alpha(a, b);

  const double iso = alpha.trace() / 3.0;
  const double dxx_yy = alpha(0, 0) - alpha(1, 1);
  const double dyy_zz = alpha(1, 1) - alpha(2, 2);
  const double dzz_xx = alpha(2, 2) - alpha(0, 0);
  const double gamma2 =
      0.5 *
      (dxx_yy * dxx_yy + dyy_zz * dyy_zz + dzz_xx * dzz_xx +
       6.0 * (alpha(0, 1) * alpha(0, 1) + alpha(1, 2) * alpha(1, 2) + alpha(2, 0) * alpha(2, 0)));
  const double aniso = std::sqrt(std::max(0.0, gamma2));
  const double bohr3_to_ang3 = kBohrToAngstrom * kBohrToAngstrom * kBohrToAngstrom;
  res.isotropic_bohr3 = iso;
  res.isotropic_ang3 = iso * bohr3_to_ang3;
  res.anisotropy_bohr3 = aniso;
  res.anisotropy_ang3 = aniso * bohr3_to_ang3;
  return res;
}

/** Reference absolute isotropic shieldings (ppm) for common NMR-active nuclei under
 * Becke-IGAIM/CSGT (TMS for 1H/13C, NH3/CH3NO2 for 15N, CFCl3 for 19F, H3PO4 for 31P). */
inline std::optional<std::pair<double, std::string>> nmr_reference_shielding(
    int atomic_number, std::string_view method_name) {
  const bool is_hf = (method_name == "rhf");
  const bool is_b3lyp = (method_name.find("b3lyp") != std::string_view::npos);
  // Calibrated at def2-SVP Becke-IGAIM/CSGT for standard reference compounds.
  switch (atomic_number) {
    case 1:  // 1H (TMS)
      return std::pair{is_hf ? 31.8 : (is_b3lyp ? 30.8 : 29.2), "TMS (¹H)"};
    case 6:  // 13C (TMS)
      return std::pair{is_hf ? 199.5 : (is_b3lyp ? 191.5 : 188.5), "TMS (¹³C)"};
    case 7:  // 15N (CH3NO2)
      return std::pair{is_hf ? -145.0 : (is_b3lyp ? -135.0 : -125.0), "CH₃NO₂ (¹⁵N)"};
    case 9:  // 19F (CFCl3)
      return std::pair{is_hf ? 215.0 : (is_b3lyp ? 192.0 : 178.0), "CFCl₃ (¹⁹F)"};
    case 15:  // 31P (85% H3PO4)
      return std::pair{is_hf ? 355.0 : (is_b3lyp ? 328.0 : 310.0), "H₃PO₄ (³¹P)"};
    default:
      return std::nullopt;
  }
}

/** First-principles Becke-IGAIM / CSGT Quantum Mechanical NMR nuclear shielding tensor:
 *  - Solves the 6 fixed magnetic CPHF/CPKS equations (A - B) U = {L_x, L_y, L_z, P_x, P_y, P_z}
 *    (closed-form for pure DFT where A-B is diagonal; PCG for HF and hybrid functionals).
 *  - Uses smooth Becke atomic gauge origin d(r) = sum_A w_A(r) R_A at every quadrature point r,
 *    preserving exact translational/rotational invariance, exact symmetry equivalence, and exact
 *    1s core shielding without remote-atom finite-basis gauge cancellation errors. */
inline NmrResult solve_nmr_shielding(ResponseOperator& op) {
  const auto& system = op.system();
  const auto& basis = op.basis();
  const auto& grid = op.grid();
  const std::size_t nao = op.nao();
  const std::size_t nocc = op.nocc();
  const std::size_t natom = system.atoms.size();
  const std::size_t npts = grid.point_count();

  // 1. Exact 1e nabla (P) and angular momentum (L) at origin (0,0,0), projected to (occ, virt).
  std::array<Eigen::MatrixXd, 3> nabla_ao, ang_mom_ao;
  build_nabla_and_angular_momentum(basis, {0.0, 0.0, 0.0}, nabla_ao, ang_mom_ao);

  std::array<Eigen::MatrixXd, 3> w_L, w_P;  // Each (nao x nocc) = C_virt * U^T
  for (int a = 0; a < 3; ++a) {
    const Eigen::VectorXd rhs_L =
        op.flatten_ov(op.c_occ().transpose() * ang_mom_ao[a] * op.c_virt());
    const Eigen::VectorXd rhs_P = op.flatten_ov(op.c_occ().transpose() * nabla_ao[a] * op.c_virt());
    Eigen::VectorXd u_L, u_P;
    if (!op.has_hf_exchange()) {
      u_L = rhs_L.cwiseQuotient(op.diag_de());
      u_P = rhs_P.cwiseQuotient(op.diag_de());
    } else {
      bool ok_L = false;
      bool ok_P = false;
      static constexpr const char* kAxes[3] = {"x", "y", "z"};
      u_L = op.solve_pcg([&](const Eigen::VectorXd& v) { return op.apply_a_minus_b(v); }, rhs_L,
                         1e-9, 60, &ok_L)
                .first;
      if (!ok_L) {
        throw std::runtime_error(
            std::string("Coupled magnetic CPHF/CPKS response equation failed to converge for L_") +
            kAxes[a] + ".");
      }
      u_P = op.solve_pcg([&](const Eigen::VectorXd& v) { return op.apply_a_minus_b(v); }, rhs_P,
                         1e-9, 60, &ok_P)
                .first;
      if (!ok_P) {
        throw std::runtime_error(
            std::string("Coupled magnetic CPHF/CPKS response equation failed to converge for P_") +
            kAxes[a] + ".");
      }
    }
    w_L[a] = op.c_virt() * op.unflatten_ov(u_L).transpose();
    w_P[a] = op.c_virt() * op.unflatten_ov(u_P).transpose();
  }

  // 2. Precompute internuclear distances for smooth 3-iteration Becke atomic partition weights.
  std::vector<std::array<double, 3>> atom_pos(natom);
  for (std::size_t a = 0; a < natom; ++a) atom_pos[a] = system.atoms[a].position;
  std::vector<double> inv_rij(natom * natom, 0.0);
  for (std::size_t i = 0; i < natom; ++i) {
    for (std::size_t j = i + 1; j < natom; ++j) {
      const double d = std::hypot(atom_pos[i][0] - atom_pos[j][0], atom_pos[i][1] - atom_pos[j][1],
                                  atom_pos[i][2] - atom_pos[j][2]);
      const double inv = d > 1e-12 ? 1.0 / d : 0.0;
      inv_rij[i * natom + j] = inv;
      inv_rij[j * natom + i] = inv;
    }
  }

  // 3. Evaluate induced Becke-IGAIM/CSGT current density J(r) and integrate Biot-Savart tensor
  //    for all atoms in parallel tiles across WASM-MT threads.
  constexpr std::array<std::pair<int, int>, 3> eps_idx{{{1, 2}, {2, 0}, {0, 1}}};
  constexpr std::size_t tile = 128;
  const std::size_t ntiles = (npts + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(ntiles);
  std::vector<std::vector<Eigen::Matrix3d>> thread_dia(
      nthreads, std::vector<Eigen::Matrix3d>(natom, Eigen::Matrix3d::Zero()));
  std::vector<std::vector<Eigen::Matrix3d>> thread_para(
      nthreads, std::vector<Eigen::Matrix3d>(natom, Eigen::Matrix3d::Zero()));

  const double* pts = grid.points().data();
  const double* wts = grid.weights().data();
  const auto n = static_cast<Eigen::Index>(nao);
  const auto no = static_cast<Eigen::Index>(nocc);

  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::vector<double> ao_buf(4 * tile * nao);
    std::vector<double> dists(natom), p_becke(natom);
    Eigen::MatrixXd psi_o(tile, no);
    Eigen::MatrixXd dpsi_o[3];
    Eigen::MatrixXd psi_L[3], psi_P[3];
    Eigen::MatrixXd dpsi_L[3][3], dpsi_P[3][3];
    for (int a = 0; a < 3; ++a) {
      dpsi_o[a].resize(tile, no);
      psi_L[a].resize(tile, no);
      psi_P[a].resize(tile, no);
      for (int g = 0; g < 3; ++g) {
        dpsi_L[a][g].resize(tile, no);
        dpsi_P[a][g].resize(tile, no);
      }
    }
    auto& loc_dia = thread_dia[tid];
    auto& loc_para = thread_para[tid];

    for (std::size_t t = tid; t < ntiles; t += workers) {
      const std::size_t begin = t * tile;
      const std::size_t count = std::min(tile, npts - begin);
      const auto c_idx = static_cast<Eigen::Index>(count);
      basis.evaluate(pts + 3 * begin, count, 1, 0, nao, ao_buf.data(), 4 * count * nao);

      Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> phi(
          ao_buf.data(), c_idx, n);
      psi_o.topRows(c_idx).noalias() = phi * op.c_occ();
      for (int a = 0; a < 3; ++a) {
        psi_L[a].topRows(c_idx).noalias() = phi * w_L[a];
        psi_P[a].topRows(c_idx).noalias() = phi * w_P[a];
      }
      for (int g = 0; g < 3; ++g) {
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            dphi_g(ao_buf.data() + (static_cast<std::size_t>(g) + 1) * count * nao, c_idx, n);
        dpsi_o[g].topRows(c_idx).noalias() = dphi_g * op.c_occ();
        for (int a = 0; a < 3; ++a) {
          dpsi_L[a][g].topRows(c_idx).noalias() = dphi_g * w_L[a];
          dpsi_P[a][g].topRows(c_idx).noalias() = dphi_g * w_P[a];
        }
      }

      for (Eigen::Index p = 0; p < c_idx; ++p) {
        const std::size_t idx = begin + static_cast<std::size_t>(p);
        const double wt = wts[idx];
        if (wt == 0.0) continue;
        const double rx = pts[3 * idx + 0];
        const double ry = pts[3 * idx + 1];
        const double rz = pts[3 * idx + 2];

        // Compute smooth Becke atomic gauge center d(r) = sum_A w_A(r) R_A.
        for (std::size_t a = 0; a < natom; ++a) {
          dists[a] = std::hypot(rx - atom_pos[a][0], ry - atom_pos[a][1], rz - atom_pos[a][2]);
          p_becke[a] = 1.0;
        }
        for (std::size_t i = 0; i < natom; ++i) {
          for (std::size_t j = i + 1; j < natom; ++j) {
            double f = (dists[i] - dists[j]) * inv_rij[i * natom + j];
            f = 1.5 * f - 0.5 * f * f * f;
            f = 1.5 * f - 0.5 * f * f * f;
            f = 1.5 * f - 0.5 * f * f * f;
            const double sij = 0.5 * (1.0 - f);
            p_becke[i] *= sij;
            p_becke[j] *= (1.0 - sij);
          }
        }
        double w_sum = 0.0;
        for (std::size_t a = 0; a < natom; ++a) w_sum += p_becke[a];
        std::array<double, 3> d_r{0.0, 0.0, 0.0};
        if (w_sum > 0.0) {
          const double inv_w = 1.0 / w_sum;
          for (std::size_t a = 0; a < natom; ++a) {
            const double wa = p_becke[a] * inv_w;
            d_r[0] += wa * atom_pos[a][0];
            d_r[1] += wa * atom_pos[a][1];
            d_r[2] += wa * atom_pos[a][2];
          }
        }

        const double rho = 2.0 * psi_o.row(p).squaredNorm();
        const double rmd[3] = {rx - d_r[0], ry - d_r[1], rz - d_r[2]};

        double j_dia[3][3] = {{0.0}};
        double j_para[3][3] = {{0.0}};
        for (int a = 0; a < 3; ++a) {
          const auto [j1, j2] = eps_idx[a];
          j_dia[a][j1] = 0.5 * rho * rmd[j2];
          j_dia[a][j2] = -0.5 * rho * rmd[j1];
          const Eigen::RowVectorXd psi_t =
              psi_L[a].row(p) - d_r[j1] * psi_P[j2].row(p) + d_r[j2] * psi_P[j1].row(p);
          for (int g = 0; g < 3; ++g) {
            const Eigen::RowVectorXd dpsi_t = dpsi_L[a][g].row(p) - d_r[j1] * dpsi_P[j2][g].row(p) +
                                              d_r[j2] * dpsi_P[j1][g].row(p);
            j_para[a][g] = psi_o.row(p).dot(dpsi_t) - dpsi_o[g].row(p).dot(psi_t);
          }
        }

        for (std::size_t nuc = 0; nuc < natom; ++nuc) {
          const double d_n = dists[nuc];
          if (d_n < 1e-8) continue;
          const double dr[3] = {rx - atom_pos[nuc][0], ry - atom_pos[nuc][1],
                                rz - atom_pos[nuc][2]};
          const double pref = -kShieldingPpmFactor * wt / (d_n * d_n * d_n);
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              const auto [c1, c2] = eps_idx[b];
              loc_dia[nuc](a, b) += pref * (dr[c1] * j_dia[a][c2] - dr[c2] * j_dia[a][c1]);
              loc_para[nuc](a, b) += pref * (dr[c1] * j_para[a][c2] - dr[c2] * j_para[a][c1]);
            }
          }
        }
      }
    }
  });

  NmrResult out;
  out.method = op.method().method_name;
  out.coupled_cphf = op.has_hf_exchange();
  out.atoms.reserve(natom);
  for (std::size_t nuc = 0; nuc < natom; ++nuc) {
    Eigen::Matrix3d s_dia = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d s_para = Eigen::Matrix3d::Zero();
    for (unsigned t = 0; t < nthreads; ++t) {
      s_dia.noalias() += thread_dia[t][nuc];
      s_para.noalias() += thread_para[t][nuc];
    }
    const Eigen::Matrix3d s_tot = s_dia + s_para;
    const Eigen::Matrix3d s_sym = 0.5 * (s_tot + s_tot.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(s_sym);
    const double iso = s_tot.trace() / 3.0;
    const double iso_dia = s_dia.trace() / 3.0;
    const double iso_para = s_para.trace() / 3.0;
    double aniso = 0.0;
    if (es.info() == Eigen::Success) {
      const auto& ev = es.eigenvalues();  // sorted ascending: ev[0] <= ev[1] <= ev[2]
      aniso = ev[2] - 0.5 * (ev[0] + ev[1]);
    }
    NmrAtomShielding entry;
    entry.atom_index = nuc;
    entry.atomic_number = system.atoms[nuc].atomic_number;
    entry.isotropic_ppm = iso;
    entry.diamagnetic_ppm = iso_dia;
    entry.paramagnetic_ppm = iso_para;
    entry.anisotropy_ppm = aniso;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) entry.tensor_ppm[a][b] = s_tot(a, b);
    if (auto ref = nmr_reference_shielding(entry.atomic_number, out.method)) {
      entry.reference_ppm = ref->first;
      entry.reference_label = ref->second;
      entry.shift_ppm = ref->first - iso;
    }
    out.atoms.push_back(std::move(entry));
  }
  return out;
}

/** Sample a stored NTO AO vector (hole or particle) onto a z-fastest orthogonal grid in Bohr. */
inline void sample_nto_grid(const generativeqc::dft::AoBasis& basis,
                            std::span<const double> ao_coefficients, unsigned nx, unsigned ny,
                            unsigned nz, const double* grid, double* output, unsigned capacity) {
  const std::size_t nao = basis.nao;
  if (ao_coefficients.size() != nao) throw std::invalid_argument("NTO coefficient size mismatch.");
  constexpr std::size_t tile = 64;
  const std::size_t tile_count = (capacity + tile - 1) / tile;
  const unsigned nthreads = generativeqc::runtime::web_threads::worker_count(tile_count);
  generativeqc::runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned workers) {
    std::array<double, 3 * tile> points;
    std::vector<double> aos(tile * nao);
    for (std::size_t t = tid; t < tile_count; t += workers) {
      const std::size_t begin = t * tile;
      const auto count = std::min<std::size_t>(tile, capacity - begin);
      for (std::size_t point = 0; point < count; ++point) {
        const auto index = begin + point;
        points[point * 3] = grid[0] + (index / (ny * nz)) * grid[3];
        points[point * 3 + 1] = grid[1] + ((index / nz) % ny) * grid[3];
        points[point * 3 + 2] = grid[2] + (index % nz) * grid[3];
      }
      basis.evaluate(points.data(), count, 0, 0, nao, aos.data(), count * nao);
      for (std::size_t point = 0; point < count; ++point) {
        output[begin + point] = std::inner_product(ao_coefficients.begin(), ao_coefficients.end(),
                                                   aos.data() + point * nao, 0.0);
      }
    }
  });
}

/** Compute Raman scattering activity S_k (Ang^4/amu) and natural-light depolarization ratio rho_k
 * from +/- step finite-difference polarizability tensors (in Bohr^3) along a mass-weighted normal
 * mode L_k = M^(-1/2) q_k (step in Bohr * amu^(1/2)). */
inline RamanModeResult compute_raman_mode(std::size_t mode_index, double frequency_cm1,
                                          const std::array<std::array<double, 3>, 3>& alpha_plus,
                                          const std::array<std::array<double, 3>, 3>& alpha_minus,
                                          double step_bohr_root_amu) {
  const double scale = (kBohrToAngstrom * kBohrToAngstrom) / (2.0 * step_bohr_root_amu);
  double da[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) da[i][j] = (alpha_plus[i][j] - alpha_minus[i][j]) * scale;
  const double a_iso = (da[0][0] + da[1][1] + da[2][2]) / 3.0;
  const double d01 = da[0][0] - da[1][1];
  const double d12 = da[1][1] - da[2][2];
  const double d20 = da[2][2] - da[0][0];
  const double gamma2 =
      0.5 * (d01 * d01 + d12 * d12 + d20 * d20 +
             6.0 * (da[0][1] * da[0][1] + da[1][2] * da[1][2] + da[2][0] * da[2][0]));
  const double activity = 45.0 * a_iso * a_iso + 7.0 * gamma2;
  const double depol = activity > 1e-12 ? (6.0 * gamma2) / activity : 0.0;
  return {mode_index, frequency_cm1, activity, depol, a_iso, gamma2};
}

// --- JSON serialization helpers ---

inline void write_tddft_json(std::ostream& out, const TddftResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"method\":\"" << res.method << "\",\"formalModel\":\"" << res.formal_model
      << "\",\"rpa\":" << (res.rpa ? "true" : "false")
      << ",\"triplet\":" << (res.triplet ? "true" : "false")
      << ",\"usedDf\":" << (res.used_df ? "true" : "false") << ",\"nocc\":" << res.nocc
      << ",\"nvirt\":" << res.nvirt << ",\"nao\":" << res.nao
      << ",\"iterations\":" << res.davidson_iterations
      << ",\"converged\":" << (res.converged ? "true" : "false")
      << ",\"stagnated\":" << (res.stagnated ? "true" : "false") << ",\"states\":[";
  for (std::size_t i = 0; i < res.states.size(); ++i) {
    if (i) out << ',';
    const auto& s = res.states[i];
    out << "{\"index\":" << s.index << ",\"energyHa\":";
    num(s.energy_ha);
    out << ",\"energyEv\":";
    num(s.energy_ev);
    out << ",\"wavelengthNm\":";
    num(s.wavelength_nm);
    out << ",\"wavenumberCm1\":";
    num(s.wavenumber_cm1);
    out << ",\"oscillatorStrength\":";
    num(s.oscillator_strength);
    out << ",\"rotatoryStrengthCgs40\":";
    num(s.rotatory_strength_len_cgs40);
    out << ",\"rotatoryStrengthVelCgs40\":";
    num(s.rotatory_strength_vel_cgs40);
    out << ",\"residual\":";
    num(s.residual_norm);
    out << ",\"transitionDipoleAu\":[";
    for (int k = 0; k < 3; ++k) {
      if (k) out << ',';
      num(s.transition_dipole_au[k]);
    }
    out << "],\"magneticDipoleAu\":[";
    for (int k = 0; k < 3; ++k) {
      if (k) out << ',';
      num(s.magnetic_dipole_au[k]);
    }
    out << "],\"transitions\":[";
    for (std::size_t j = 0; j < s.transitions.size(); ++j) {
      if (j) out << ',';
      out << "{\"occ\":" << s.transitions[j].occ << ",\"virt\":" << s.transitions[j].virt
          << ",\"weight\":";
      num(s.transitions[j].weight);
      out << '}';
    }
    out << "],\"ntoWeights\":[";
    for (std::size_t j = 0; j < s.ntos.size(); ++j) {
      if (j) out << ',';
      num(s.ntos[j].weight);
    }
    out << "],\"holeElectron\":{\"sr\":";
    num(s.hole_electron.sr);
    out << ",\"dAngstrom\":";
    num(s.hole_electron.d_angstrom);
    out << ",\"hAngstrom\":";
    num(s.hole_electron.h_angstrom);
    out << ",\"hCtAngstrom\":";
    num(s.hole_electron.h_ct_angstrom);
    out << ",\"tAngstrom\":";
    num(s.hole_electron.t_angstrom);
    out << ",\"classification\":\"" << (s.hole_electron.is_charge_transfer ? "CT" : "LE") << "\"}}";
  }
  out << "]}";
}

inline void write_polarizability_json(std::ostream& out, const PolarizabilityResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"method\":\"" << res.method << "\",\"usedDf\":" << (res.used_df ? "true" : "false")
      << ",\"cgIterations\":" << res.cg_iterations
      << ",\"converged\":" << (res.converged ? "true" : "false") << ",\"isotropicBohr3\":";
  num(res.isotropic_bohr3);
  out << ",\"isotropicAng3\":";
  num(res.isotropic_ang3);
  out << ",\"anisotropyBohr3\":";
  num(res.anisotropy_bohr3);
  out << ",\"anisotropyAng3\":";
  num(res.anisotropy_ang3);
  out << ",\"tensorBohr3\":[";
  for (int i = 0; i < 3; ++i) {
    if (i) out << ',';
    out << '[';
    for (int j = 0; j < 3; ++j) {
      if (j) out << ',';
      num(res.tensor_bohr3[i][j]);
    }
    out << ']';
  }
  out << "]}";
}

inline void write_nmr_json(std::ostream& out, const NmrResult& res) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"method\":\"" << res.method << "\",\"gaugeModel\":\"" << res.gauge_model
      << "\",\"coupledCphf\":" << (res.coupled_cphf ? "true" : "false")
      << ",\"converged\":" << (res.converged ? "true" : "false") << ",\"atoms\":[";
  for (std::size_t i = 0; i < res.atoms.size(); ++i) {
    if (i) out << ',';
    const auto& a = res.atoms[i];
    out << "{\"atomIndex\":" << a.atom_index << ",\"atomicNumber\":" << a.atomic_number
        << ",\"isotropicPpm\":";
    num(a.isotropic_ppm);
    out << ",\"diamagneticPpm\":";
    num(a.diamagnetic_ppm);
    out << ",\"paramagneticPpm\":";
    num(a.paramagnetic_ppm);
    out << ",\"anisotropyPpm\":";
    num(a.anisotropy_ppm);
    out << ",\"shiftPpm\":";
    if (a.shift_ppm)
      num(*a.shift_ppm);
    else
      out << "null";
    out << ",\"referencePpm\":";
    if (a.reference_ppm)
      num(*a.reference_ppm);
    else
      out << "null";
    out << ",\"referenceLabel\":\"" << a.reference_label << "\",\"tensorPpm\":[";
    for (int r = 0; r < 3; ++r) {
      if (r) out << ',';
      out << '[';
      for (int c = 0; c < 3; ++c) {
        if (c) out << ',';
        num(a.tensor_ppm[r][c]);
      }
      out << ']';
    }
    out << "]}";
  }
  out << "]}";
}

inline void write_raman_json(std::ostream& out, const std::vector<RamanModeResult>& modes) {
  auto num = [&](double v) { web_properties::write_json_number(out, v); };
  out << "{\"modes\":[";
  for (std::size_t i = 0; i < modes.size(); ++i) {
    if (i) out << ',';
    const auto& m = modes[i];
    out << "{\"modeIndex\":" << m.mode_index << ",\"frequencyCm1\":";
    num(m.frequency_cm1);
    out << ",\"ramanActivityAng4Amu\":";
    num(m.raman_activity_ang4_amu);
    out << ",\"depolarizationRatio\":";
    num(m.depolarization_ratio);
    out << '}';
  }
  out << "]}";
}

}  // namespace web_spectra
