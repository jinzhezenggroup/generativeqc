#include "integrals/periodic_gaussian.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "core/finite_reductions.hpp"
#include "integrals/periodic_ecp.hpp"
#include "integrals/range_moments.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_threads.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::integrals {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
constexpr double kZeroDistEps = 1.4901161193847656e-8;
constexpr unsigned kMaxRangeOrder = 14u;

/** Precomputed public-AO-to-Cartesian expansion for a shell. */
struct ShellBasisInfo {
  std::size_t atom_index{};
  std::size_t ao_begin{};
  std::size_t ao_count{};
  unsigned l{};
  double min_exponent{};
  double max_abs_coeff{};
  std::array<double, 3> center{};
  std::vector<core::Primitive> primitives;
  std::vector<molecule::CartesianComponent> cart_components;
  /** Row-major [ao_count x cart_count] transform combining spherical expansion
   * coefficients and Cartesian angular normalization. */
  std::vector<double> cart_to_ao;
};

std::vector<ShellBasisInfo> prepare_shell_info(const core::System& system, std::size_t& total_ao) {
  std::vector<ShellBasisInfo> out;
  out.reserve(system.shells.size());
  total_ao = 0;
  for (const core::Shell& shell : system.shells) {
    ShellBasisInfo info;
    info.atom_index = shell.atom_index;
    info.l = shell.angular_momentum;
    info.center = system.atoms[shell.atom_index].position;
    info.primitives = shell.primitives;
    info.min_exponent = std::numeric_limits<double>::infinity();
    info.max_abs_coeff = 0.0;
    for (const auto& prim : shell.primitives) {
      if (prim.exponent < info.min_exponent) info.min_exponent = prim.exponent;
      const double ac = std::abs(prim.coefficient);
      if (ac > info.max_abs_coeff) info.max_abs_coeff = ac;
    }
    info.cart_components = molecule::cartesian_components(info.l);
    const std::size_t ncart = info.cart_components.size();
    const auto expansions = molecule::ao_expansions(info.l, system.basis_representation);
    info.ao_begin = total_ao;
    info.ao_count = expansions.size();
    total_ao += info.ao_count;
    info.cart_to_ao.assign(info.ao_count * ncart, 0.0);
    for (std::size_t a = 0; a < info.ao_count; ++a) {
      for (const auto& term : expansions[a]) {
        const double norm = molecule::cartesian_component_normalization(term.component);
        for (std::size_t c = 0; c < ncart; ++c) {
          if (info.cart_components[c] == term.component) {
            info.cart_to_ao[a * ncart + c] += term.coefficient * norm;
            break;
          }
        }
      }
    }
    out.push_back(std::move(info));
  }
  return out;
}

/** 1-D McMurchie-Davidson Hermite expansion table E(i, j, t) for 0<=i<=li,
 * 0<=j<=lj, 0<=t<=i+j. Flat indexing: ((i * (lj+1) + j) * (li+lj+1) + t). */
struct Hermite1D {
  unsigned li{};
  unsigned lj{};
  unsigned tdim{};
  std::vector<double> data;

  [[nodiscard]] double at(unsigned i, unsigned j, unsigned t) const noexcept {
    if (t > i + j) return 0.0;
    return data[(static_cast<std::size_t>(i) * (lj + 1u) + j) * tdim + t];
  }

  double& mut(unsigned i, unsigned j, unsigned t) noexcept {
    return data[(static_cast<std::size_t>(i) * (lj + 1u) + j) * tdim + t];
  }
};

Hermite1D build_hermite_1d(unsigned li, unsigned lj, double alpha, double beta, double x_a,
                           double x_b) {
  const double p = alpha + beta;
  const double inv_2p = 0.5 / p;
  const double x_ab = x_a - x_b;
  const double x_p = (alpha * x_a + beta * x_b) / p;
  const double x_pa = x_p - x_a;
  const double x_pb = x_p - x_b;
  const double mu = (alpha * beta) / p;

  Hermite1D e;
  e.li = li;
  e.lj = lj;
  e.tdim = li + lj + 1u;
  e.data.assign(static_cast<std::size_t>(li + 1u) * (lj + 1u) * e.tdim, 0.0);
  e.mut(0, 0, 0) = std::exp(-mu * x_ab * x_ab);

  for (unsigned i = 0; i < li; ++i) {
    for (unsigned t = 0; t <= i + 1u; ++t) {
      double val = x_pa * e.at(i, 0, t);
      if (t > 0) val += inv_2p * e.at(i, 0, t - 1u);
      if (t + 1u <= i) val += static_cast<double>(t + 1u) * e.at(i, 0, t + 1u);
      e.mut(i + 1u, 0, t) = val;
    }
  }
  for (unsigned j = 0; j < lj; ++j) {
    for (unsigned i = 0; i <= li; ++i) {
      for (unsigned t = 0; t <= i + j + 1u; ++t) {
        double val = x_pb * e.at(i, j, t);
        if (t > 0) val += inv_2p * e.at(i, j, t - 1u);
        if (t + 1u <= i + j) val += static_cast<double>(t + 1u) * e.at(i, j, t + 1u);
        e.mut(i, j + 1u, t) = val;
      }
    }
  }
  return e;
}

/** 1-D Hermite coefficients E(i, 0, t) for a single Gaussian centered at origin
 * (x^i exp(-alpha x^2) = sum_t E(i, 0, t) (d/dA)^t exp(-alpha (x-A)^2)). */
Hermite1D build_single_hermite_1d(unsigned l, double alpha) {
  return build_hermite_1d(l, 0u, alpha, 0.0, 0.0, 0.0);
}

/** Fill McMurchie-Davidson short-range Coulomb auxiliary tensor in caller-owned
 * scratch without zeroing unused cubic slots: every recurrence read accesses an entry
 * written by an earlier total-order layer (total - 1 or total - 2). */
inline bool fill_sr_coulomb_r_scratch(unsigned lmax, double rho, double rx, double ry, double rz,
                                      double omega, std::vector<double>& scratch) {
  if (lmax > kMaxRangeOrder) return false;
  const double r2 = rx * rx + ry * ry + rz * rz;
  const double T = rho * r2;
  double moments[kMaxRangeOrder + 1u]{};
  if (!bounded_range_moments<kMaxRangeOrder>(lmax, T, rho, CoulombRange::Short, omega, moments)) {
    return false;
  }

  const unsigned dim = lmax + 1u;
  const std::size_t stride_n = static_cast<std::size_t>(dim) * dim * dim;
  const std::size_t total_size = static_cast<std::size_t>(lmax + 1u) * stride_n;
  if (scratch.size() < total_size) scratch.resize(total_size);
  double* const sc = scratch.data();
  auto idx = [dim, stride_n](unsigned n, unsigned t, unsigned u,
                             unsigned v) noexcept -> std::size_t {
    return static_cast<std::size_t>(n) * stride_n + (static_cast<std::size_t>(t) * dim + u) * dim +
           v;
  };

  double neg2rho_pow = 1.0;
  for (unsigned n = 0; n <= lmax; ++n) {
    sc[static_cast<std::size_t>(n) * stride_n] = neg2rho_pow * moments[n];
    neg2rho_pow *= -2.0 * rho;
  }

  for (unsigned total = 1; total <= lmax; ++total) {
    for (unsigned n = 0; n <= lmax - total; ++n) {
      for (unsigned t = 0; t <= total; ++t) {
        for (unsigned u = 0; u <= total - t; ++u) {
          const unsigned v = total - t - u;
          double val = 0.0;
          if (t > 0) {
            val = rx * sc[idx(n + 1u, t - 1u, u, v)];
            if (t > 1) val += static_cast<double>(t - 1u) * sc[idx(n + 1u, t - 2u, u, v)];
          } else if (u > 0) {
            val = ry * sc[idx(n + 1u, 0, u - 1u, v)];
            if (u > 1) val += static_cast<double>(u - 1u) * sc[idx(n + 1u, 0, u - 2u, v)];
          } else {
            val = rz * sc[idx(n + 1u, 0, 0, v - 1u)];
            if (v > 1) val += static_cast<double>(v - 1u) * sc[idx(n + 1u, 0, 0, v - 2u)];
          }
          sc[idx(n, t, u, v)] = val;
        }
      }
    }
  }
  return true;
}

/** Build McMurchie-Davidson short-range Coulomb auxiliary tensor R^0_{t,u,v}
 * for t+u+v <= Lmax using positive-interval short-range radial moments
 * F_n^{SR}(T, rho, omega). Indexing: (t * dim + u) * dim + v with dim = Lmax+1. */
bool build_sr_coulomb_r(unsigned lmax, double rho, double rx, double ry, double rz, double omega,
                        std::vector<double>& scratch, std::vector<double>& r0_out) {
  if (!fill_sr_coulomb_r_scratch(lmax, rho, rx, ry, rz, omega, scratch)) return false;
  const unsigned dim = lmax + 1u;
  const std::size_t stride_n = static_cast<std::size_t>(dim) * dim * dim;
  r0_out.assign(stride_n, 0.0);
  const double* const sc = scratch.data();
  for (unsigned t = 0; t <= lmax; ++t) {
    for (unsigned u = 0; u <= lmax - t; ++u) {
      const std::size_t off = (static_cast<std::size_t>(t) * dim + u) * dim;
      for (unsigned v = 0; v <= lmax - t - u; ++v) {
        r0_out[off + v] = sc[off + v];
      }
    }
  }
  return true;
}

/** Accumulate valid tetrahedral R^0_{t,u,v} (t+u+v <= lmax) directly into r_sum
 * without intermediate copy or unused cubic-slot traffic. */
inline bool add_sr_coulomb_r(unsigned lmax, double rho, double rx, double ry, double rz,
                             double omega, std::vector<double>& scratch,
                             std::vector<double>& r_sum) {
  if (!fill_sr_coulomb_r_scratch(lmax, rho, rx, ry, rz, omega, scratch)) return false;
  const unsigned dim = lmax + 1u;
  const double* const sc = scratch.data();
  double* const dst = r_sum.data();
  for (unsigned t = 0; t <= lmax; ++t) {
    for (unsigned u = 0; u <= lmax - t; ++u) {
      const std::size_t off = (static_cast<std::size_t>(t) * dim + u) * dim;
      for (unsigned v = 0; v <= lmax - t - u; ++v) {
        dst[off + v] += sc[off + v];
      }
    }
  }
  return true;
}

/** Accumulate tetrahedral R^0_{t,u,v} into r_sum and (optionally) r_i * R^0 into r_vec_sum. */
inline bool add_sr_coulomb_r_with_vec(unsigned lmax, double rho, double rx, double ry, double rz,
                                      double omega, bool need_vec, std::vector<double>& scratch,
                                      std::vector<double>& r_sum,
                                      std::vector<double> r_vec_sum[3]) {
  if (!fill_sr_coulomb_r_scratch(lmax, rho, rx, ry, rz, omega, scratch)) return false;
  const unsigned dim = lmax + 1u;
  const double* const sc = scratch.data();
  double* const dst = r_sum.data();
  if (need_vec) {
    double* const vx = r_vec_sum[0].data();
    double* const vy = r_vec_sum[1].data();
    double* const vz = r_vec_sum[2].data();
    for (unsigned t = 0; t <= lmax; ++t) {
      for (unsigned u = 0; u <= lmax - t; ++u) {
        const std::size_t off = (static_cast<std::size_t>(t) * dim + u) * dim;
        for (unsigned v = 0; v <= lmax - t - u; ++v) {
          const double rv = sc[off + v];
          dst[off + v] += rv;
          vx[off + v] += rx * rv;
          vy[off + v] += ry * rv;
          vz[off + v] += rz * rv;
        }
      }
    }
  } else {
    for (unsigned t = 0; t <= lmax; ++t) {
      for (unsigned u = 0; u <= lmax - t; ++u) {
        const std::size_t off = (static_cast<std::size_t>(t) * dim + u) * dim;
        for (unsigned v = 0; v <= lmax - t - u; ++v) {
          dst[off + v] += sc[off + v];
        }
      }
    }
  }
  return true;
}

double select_default_ewald_eta(const core::PeriodicCell& cell) noexcept {
  const double vol = cell.volume();
  // Balanced direct/reciprocal Ewald splitting parameter scaled by V^(-1/3).
  const double raw = 2.0 / std::cbrt(std::max(vol, 1.0));
  return std::clamp(raw, 0.18, 0.85);
}

double select_default_df_omega(const core::PeriodicCell& cell) noexcept {
  const double vol = cell.volume();
  // Favor reciprocal-space BLAS GEMM over expensive real-space high-L moment loops.
  const double raw = 2.2 / std::cbrt(std::max(vol, 1.0));
  return std::clamp(raw, 0.22, 0.80);
}

double search_erfc_cutoff(double eff_alpha, double tol, unsigned lmax = 0u) noexcept {
  double lo = 0.0;
  double hi = 1.0;
  auto val = [eff_alpha, lmax](double r) {
    if (r <= 0.0) return std::numeric_limits<double>::infinity();
    const double poly =
        (lmax == 0u) ? 1.0 : std::pow(1.0 + eff_alpha * r, static_cast<double>(lmax));
    return poly * std::erfc(eff_alpha * r) / r;
  };
  while (val(hi) > tol && hi < 500.0) hi *= 2.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (val(mid) > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

double search_recip_ewald_cutoff(double alpha, double vol, double tol,
                                 unsigned lmax = 0u) noexcept {
  double lo = 0.0;
  double hi = 1.0;
  auto val = [alpha, vol, lmax](double g) {
    if (g <= 0.0) return std::numeric_limits<double>::infinity();
    const double poly = (lmax == 0u) ? 1.0 : std::pow(1.0 + g, static_cast<double>(lmax));
    return poly * (4.0 * kPi / vol) * std::exp(-0.25 * g * g / (alpha * alpha)) / (g * g);
  };
  while (val(hi) > tol && hi < 500.0) hi *= 2.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (val(mid) > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

inline std::array<double, 3> min_image_displacement(const core::PeriodicCell& cell,
                                                    const std::array<double, 3>& first,
                                                    const std::array<double, 3>& second) noexcept {
  return cell.fractional_to_cartesian(cell.minimum_image_fractional_difference(first, second));
}

/** Compute minimum-image lattice shift shift_b0 = n_b0 * L such that
 * shb.center + shift_b0 is the nearest periodic image of shb to sha.
 * Retains exact floating-point integer shifts without int32 narrowing. */
inline void min_image_shift_b0(const core::PeriodicCell& cell,
                               const std::array<double, 3>& b_center,
                               const std::array<double, 3>& a_center,
                               std::array<double, 3>& shift_b0,
                               std::array<double, 3>& n_b0) noexcept {
  const std::array<double, 3> diff{b_center[0] - a_center[0], b_center[1] - a_center[1],
                                   b_center[2] - a_center[2]};
  const auto f_ba = cell.cartesian_to_fractional(diff);
  n_b0 = {-std::round(f_ba[0]), -std::round(f_ba[1]), -std::round(f_ba[2])};
  shift_b0 = cell.fractional_to_cartesian(n_b0);
}

/** Exact fractional cycles of (kr * n) mod 1 via FMA TwoProd (hi + lo = kr * n).
 * For any finite binary64 |kr| <= 0.5 and integer n, TwoProd is bit-exact and
 * reducing hi and lo modulo 1 preserves all fractional bits without overflow. */
inline double exact_frac_cycles_mul(double kr, double n) noexcept {
  const double hi = kr * n;
  const double lo = std::fma(kr, n, -hi);
  return (hi - std::round(hi)) + (lo - std::round(lo));
}

/** Evaluate exp(i * 2*pi * k_frac . (n_b0 + tr_shift)) with modulo-1 reduction
 * on k_frac before multiplication and FMA TwoProd reduction so huge reciprocal
 * coordinates (e.g. 1e308) and large lattice shifts preserve exact phase. */
inline void bloch_phase_from_shifts(const std::array<double, 3>& k_frac,
                                    const std::array<double, 3>& n_b0,
                                    const std::array<std::int32_t, 3>& tr_shift, double& cos_out,
                                    double& sin_out) noexcept {
  double cycles = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double kr = k_frac[d] - std::round(k_frac[d]);
    cycles += exact_frac_cycles_mul(kr, n_b0[d]) +
              exact_frac_cycles_mul(kr, static_cast<double>(tr_shift[d]));
  }
  cycles -= std::round(cycles);
  const double theta = 2.0 * kPi * cycles;
  cos_out = std::cos(theta);
  sin_out = std::sin(theta);
}

/** Collect unique half-sphere non-zero reciprocal vectors G > 0 within |G| <= g_cut.
 * Each entry represents the pair (+G, -G) because Gamma-point densities are real. */
bool collect_half_sphere_g_vectors(const core::PeriodicCell& cell, double g_cut,
                                   std::vector<core::ReciprocalVector>& gvecs, std::string& error) {
  std::vector<core::ReciprocalVector> all_g;
  if (!cell.enumerate_reciprocal_vectors(g_cut, core::kDefaultMaxLatticeImages, all_g, error)) {
    return false;
  }
  gvecs.clear();
  gvecs.reserve(all_g.size() / 2u + 1u);
  for (const auto& gv : all_g) {
    const int hx = gv.index[0];
    const int hy = gv.index[1];
    const int hz = gv.index[2];
    if (hx > 0 || (hx == 0 && (hy > 0 || (hy == 0 && hz > 0)))) {
      gvecs.push_back(gv);
    }
  }
  return true;
}

/** Collect all direct lattice translation vectors T within |T| <= r_cut + half_diag,
 * sorted by norm_squared ascending so per-primitive cutoff loops can break early. */
bool collect_direct_translations(const core::PeriodicCell& cell, double r_cut,
                                 std::vector<core::LatticeTranslation>& trans, std::string& error) {
  const auto& dnorms = cell.direct_norms();
  const double max_r = r_cut + 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  if (!cell.enumerate_lattice_translations(max_r, core::kDefaultMaxLatticeImages, true, trans,
                                           error)) {
    return false;
  }
  std::sort(trans.begin(), trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });
  return true;
}

/** Compute 1-D Fourier sum S(G) = sum_{t=0}^{i+j} E(i, j, t) (i G)^t as (re, im). */
inline void hermite_fourier_1d(const Hermite1D& e, unsigned i, unsigned j, double g, double& re,
                               double& im) noexcept {
  re = 0.0;
  im = 0.0;
  double g_pow = 1.0;
  const unsigned tmax = i + j;
  for (unsigned t = 0; t <= tmax; ++t) {
    const double coeff = e.at(i, j, t) * g_pow;
    switch (t & 3u) {
      case 0u:
        re += coeff;
        break;
      case 1u:
        im += coeff;
        break;
      case 2u:
        re -= coeff;
        break;
      case 3u:
        im -= coeff;
        break;
    }
    g_pow *= g;
  }
}

/** Compute exact analytical Gamma-point Fourier transform rho_{pair}(G) =
 * sum_T <phi_mu^0 | exp(i G.r) | phi_nu^T> for all packed pairs mu >= nu and
 * all G in `gvecs`. Outputs row-major [n_pair x n_g] real and imaginary parts. */
bool evaluate_ft_ao_pairs_gamma(const core::PeriodicCell& cell,
                                const std::vector<ShellBasisInfo>& shells, std::size_t nbf,
                                const std::vector<core::ReciprocalVector>& gvecs, double tolerance,
                                std::vector<double>& ft_re, std::vector<double>& ft_im,
                                std::string& error) {
  const std::size_t n_pair = nbf * (nbf + 1u) / 2u;
  const std::size_t ng = gvecs.size();
  ft_re.assign(n_pair * ng, 0.0);
  ft_im.assign(n_pair * ng, 0.0);
  if (ng == 0u || shells.empty()) return true;

  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& s : shells) {
    if (s.min_exponent < min_exp) min_exp = s.min_exponent;
  }
  const double log_tol = std::max(1.0, -std::log(std::max(tolerance, 1.0e-15)) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));

  std::vector<core::LatticeTranslation> trans;
  if (!collect_direct_translations(cell, max_pair_r, trans, error)) return false;

  // Precompute max G^2 for early primitive decay check.
  std::vector<double> gx(ng), gy(ng), gz(ng), g2(ng);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    gx[ig] = gvecs[ig].vector[0];
    gy[ig] = gvecs[ig].vector[1];
    gz[ig] = gvecs[ig].vector[2];
    g2[ig] = gvecs[ig].norm_squared;
  }

  struct FtPairTask {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<FtPairTask> pair_tasks;
  pair_tasks.reserve(shells.size() * (shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) {
      pair_tasks.push_back({si, sj});
    }
  }
  const unsigned hw_ft = runtime::web_threads::max_web_threads();
  const unsigned nthreads_ft =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw_ft, 32u), pair_tasks.size()));
  detail::run_df_host_parallel_workers(nthreads_ft, [&](unsigned tid, unsigned nt) {
    std::vector<double> cart_re;
    std::vector<double> cart_im;
    for (std::size_t idx = tid; idx < pair_tasks.size(); idx += nt) {
      const std::size_t si = pair_tasks[idx].si;
      const std::size_t sj = pair_tasks[idx].sj;
      const auto& sha = shells[si];
      const std::size_t na_cart = sha.cart_components.size();
      const auto& shb = shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();
      const std::size_t cart_block = na_cart * nb_cart;

      // Minimum-image displacement R_b - R_a so T=0 is centered on nearest image.
      const auto min_ba = min_image_displacement(cell, shb.center, sha.center);
      const std::array<double, 3> shift_b0{
          sha.center[0] + min_ba[0] - shb.center[0],
          sha.center[1] + min_ba[1] - shb.center[1],
          sha.center[2] + min_ba[2] - shb.center[2],
      };
      // Since shift_b0 is a lattice vector, exp(i G . shift_b0) = 1 identically!
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      cart_re.assign(cart_block * ng, 0.0);
      cart_im.assign(cart_block * ng, 0.0);

      for (const auto& tr : trans) {
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;

            const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
            const double inv_4p = 0.25 / p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            const Hermite1D ex =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[0], bpos[0]);
            const Hermite1D ey =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[1], bpos[1]);
            const Hermite1D ez =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[2], bpos[2]);

            for (std::size_t ig = 0; ig < ng; ++ig) {
              const double g_decay = std::exp(-g2[ig] * inv_4p);
              if (g_decay < 1.0e-18) continue;
              const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
              const double scale = pre * g_decay;
              const double cgp = scale * std::cos(gp);
              const double sgp = scale * std::sin(gp);

              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                  hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                  hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                  hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);

                  // Multiply (fx_r + i fx_i)(fy_r + i fy_i)(fz_r + i fz_i)(cgp + i sgp).
                  const double fxy_r = fx_r * fy_r - fx_i * fy_i;
                  const double fxy_i = fx_r * fy_i + fx_i * fy_r;
                  const double fxyz_r = fxy_r * fz_r - fxy_i * fz_i;
                  const double fxyz_i = fxy_r * fz_i + fxy_i * fz_r;

                  const std::size_t slot = (ca * nb_cart + cb) * ng + ig;
                  cart_re[slot] += fxyz_r * cgp - fxyz_i * sgp;
                  cart_im[slot] += fxyz_r * sgp + fxyz_i * cgp;
                }
              }
            }
          }
        }
      }

      // Project Cartesian block to public AOs and accumulate into disjoint packed rows (mu >= nu).
      for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
        const std::size_t mu = sha.ao_begin + aa;
        for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
          const std::size_t nu = shb.ao_begin + ab;
          if (mu < nu) continue;
          const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
          double* dst_re = ft_re.data() + pair_idx * ng;
          double* dst_im = ft_im.data() + pair_idx * ng;
          for (std::size_t ca = 0; ca < na_cart; ++ca) {
            const double wa = sha.cart_to_ao[aa * na_cart + ca];
            if (wa == 0.0) continue;
            for (std::size_t cb = 0; cb < nb_cart; ++cb) {
              const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
              if (w == 0.0) continue;
              const double* src_re = cart_re.data() + (ca * nb_cart + cb) * ng;
              const double* src_im = cart_im.data() + (ca * nb_cart + cb) * ng;
              for (std::size_t ig = 0; ig < ng; ++ig) {
                dst_re[ig] += w * src_re[ig];
                dst_im[ig] += w * src_im[ig];
              }
            }
          }
        }
      }
    }
  });
  return true;
}

/** Evaluate cos(k.T)- and sin(k.T)-weighted analytical AO pair Fourier transforms
 * for all k-points {k_m} on the G > 0 half-sphere so that for any real cell-periodic
 * potential V(G) (V(-G) = V*(G)),
 *   Re[O^LR_{mu nu}(k_m)] = 2 sum_{G>0} Re[V*(G) * rho_c(k_m; G)],
 *   Im[O^LR_{mu nu}(k_m)] = 2 sum_{G>0} Re[V*(G) * rho_s(k_m; G)]. */
bool evaluate_ft_ao_pairs_kpoints(const core::PeriodicCell& cell,
                                  const std::vector<ShellBasisInfo>& shells, std::size_t nbf,
                                  const std::vector<core::PeriodicKPoint>& kpoints,
                                  const std::vector<core::ReciprocalVector>& gvecs,
                                  double tolerance, std::vector<std::vector<double>>& ft_c_re,
                                  std::vector<std::vector<double>>& ft_c_im,
                                  std::vector<std::vector<double>>& ft_s_re,
                                  std::vector<std::vector<double>>& ft_s_im, std::string& error) {
  const std::size_t nk = kpoints.size();
  const std::size_t nbf_pair = nbf * (nbf + 1u) / 2u;
  const std::size_t ng = gvecs.size();
  ft_c_re.assign(nk, std::vector<double>(nbf_pair * ng, 0.0));
  ft_c_im.assign(nk, std::vector<double>(nbf_pair * ng, 0.0));
  ft_s_re.assign(nk, std::vector<double>(nbf_pair * ng, 0.0));
  ft_s_im.assign(nk, std::vector<double>(nbf_pair * ng, 0.0));
  if (ng == 0u || nbf == 0u || nk == 0u) return true;

  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& s : shells) min_exp = std::min(min_exp, s.min_exponent);
  const double log_tol = std::max(1.0, -std::log(std::max(tolerance, 1.0e-15)) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));

  std::vector<core::LatticeTranslation> trans;
  if (!collect_direct_translations(cell, max_pair_r, trans, error)) return false;

  std::vector<double> gx(ng), gy(ng), gz(ng), g2(ng);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    gx[ig] = gvecs[ig].vector[0];
    gy[ig] = gvecs[ig].vector[1];
    gz[ig] = gvecs[ig].vector[2];
    g2[ig] = gvecs[ig].norm_squared;
  }

  std::vector<double> cos_k(nk, 0.0);
  std::vector<double> sin_k(nk, 0.0);
  std::vector<double> tr_cart_re;
  std::vector<double> tr_cart_im;
  std::vector<double> ao_re;
  std::vector<double> ao_im;

  for (std::size_t si = 0; si < shells.size(); ++si) {
    const auto& sha = shells[si];
    const std::size_t na_cart = sha.cart_components.size();
    for (std::size_t sj = 0; sj <= si; ++sj) {
      const auto& shb = shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();
      const std::size_t cart_block = na_cart * nb_cart;

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      ao_re.resize(ng);
      ao_im.resize(ng);

      for (const auto& tr : trans) {
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;

        tr_cart_re.assign(cart_block * ng, 0.0);
        tr_cart_im.assign(cart_block * ng, 0.0);
        bool any_prim = false;
        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;
            any_prim = true;

            const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
            const double inv_4p = 0.25 / p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            const Hermite1D ex =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[0], bpos[0]);
            const Hermite1D ey =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[1], bpos[1]);
            const Hermite1D ez =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[2], bpos[2]);

            for (std::size_t ig = 0; ig < ng; ++ig) {
              const double g_decay = std::exp(-g2[ig] * inv_4p);
              if (g_decay < 1.0e-18) continue;
              const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
              const double scale = pre * g_decay;
              const double cgp = scale * std::cos(gp);
              const double sgp = scale * std::sin(gp);

              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                  hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                  hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                  hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);
                  const double fxy_r = fx_r * fy_r - fx_i * fy_i;
                  const double fxy_i = fx_r * fy_i + fx_i * fy_r;
                  const double h_r = fxy_r * fz_r - fxy_i * fz_i;
                  const double h_i = fxy_r * fz_i + fxy_i * fz_r;
                  const std::size_t off = (ca * nb_cart + cb) * ng + ig;
                  tr_cart_re[off] += h_r * cgp - h_i * sgp;
                  tr_cart_im[off] += h_r * sgp + h_i * cgp;
                }
              }
            }
          }
        }
        if (!any_prim) continue;

        for (std::size_t m = 0; m < nk; ++m) {
          bloch_phase_from_shifts(kpoints[m].fractional, n_b0, tr.shift, cos_k[m], sin_k[m]);
        }

        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            if (mu < nu) continue;
            std::fill(ao_re.begin(), ao_re.end(), 0.0);
            std::fill(ao_im.begin(), ao_im.end(), 0.0);
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                const double* src_re = tr_cart_re.data() + (ca * nb_cart + cb) * ng;
                const double* src_im = tr_cart_im.data() + (ca * nb_cart + cb) * ng;
                for (std::size_t ig = 0; ig < ng; ++ig) {
                  ao_re[ig] += w * src_re[ig];
                  ao_im[ig] += w * src_im[ig];
                }
              }
            }
            const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
            for (std::size_t m = 0; m < nk; ++m) {
              const double ck = cos_k[m];
              const double sk = sin_k[m];
              double* dst_cr = ft_c_re[m].data() + pair_idx * ng;
              double* dst_ci = ft_c_im[m].data() + pair_idx * ng;
              double* dst_sr = ft_s_re[m].data() + pair_idx * ng;
              double* dst_si = ft_s_im[m].data() + pair_idx * ng;
              for (std::size_t ig = 0; ig < ng; ++ig) {
                dst_cr[ig] += ck * ao_re[ig];
                dst_ci[ig] += ck * ao_im[ig];
                dst_sr[ig] += sk * ao_re[ig];
                dst_si[ig] += sk * ao_im[ig];
              }
            }
          }
        }
      }
    }
  }
  return true;
}

/** Compute exact analytical Fourier transform chi_P(G) = int chi_P(r) exp(i G.r) dr
 * for all auxiliary functions P and all G in `gvecs`, plus exact monopole charges Q_P. */
void evaluate_ft_aux_gamma(const std::vector<ShellBasisInfo>& aux_shells, std::size_t naux,
                           const std::vector<core::ReciprocalVector>& gvecs,
                           std::vector<double>& ft_re, std::vector<double>& ft_im,
                           std::vector<double>& monopoles) {
  const std::size_t ng = gvecs.size();
  ft_re.assign(naux * ng, 0.0);
  ft_im.assign(naux * ng, 0.0);
  monopoles.assign(naux, 0.0);

  for (const auto& sh : aux_shells) {
    const std::size_t ncart = sh.cart_components.size();
    std::vector<double> cart_re(ncart * ng, 0.0);
    std::vector<double> cart_im(ncart * ng, 0.0);
    std::vector<double> cart_q(ncart, 0.0);

    for (const auto& prim : sh.primitives) {
      const double a = prim.exponent;
      const double pre = prim.coefficient * std::pow(kPi / a, 1.5);
      const double inv_4a = 0.25 / a;
      const Hermite1D e = build_single_hermite_1d(sh.l, a);

      // Exact G = 0 monopole charge.
      for (std::size_t c = 0; c < ncart; ++c) {
        const auto& lc = sh.cart_components[c];
        cart_q[c] += pre * e.at(lc[0], 0, 0) * e.at(lc[1], 0, 0) * e.at(lc[2], 0, 0);
      }

      for (std::size_t ig = 0; ig < ng; ++ig) {
        const double g_decay = std::exp(-gvecs[ig].norm_squared * inv_4a);
        if (g_decay < 1.0e-18) continue;
        const double gx = gvecs[ig].vector[0];
        const double gy = gvecs[ig].vector[1];
        const double gz = gvecs[ig].vector[2];
        const double ga = gx * sh.center[0] + gy * sh.center[1] + gz * sh.center[2];
        const double scale = pre * g_decay;
        const double cga = scale * std::cos(ga);
        const double sga = scale * std::sin(ga);

        for (std::size_t c = 0; c < ncart; ++c) {
          const auto& lc = sh.cart_components[c];
          double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
          hermite_fourier_1d(e, lc[0], 0u, gx, fx_r, fx_i);
          hermite_fourier_1d(e, lc[1], 0u, gy, fy_r, fy_i);
          hermite_fourier_1d(e, lc[2], 0u, gz, fz_r, fz_i);
          const double fxy_r = fx_r * fy_r - fx_i * fy_i;
          const double fxy_i = fx_r * fy_i + fx_i * fy_r;
          const double fxyz_r = fxy_r * fz_r - fxy_i * fz_i;
          const double fxyz_i = fxy_r * fz_i + fxy_i * fz_r;
          cart_re[c * ng + ig] += fxyz_r * cga - fxyz_i * sga;
          cart_im[c * ng + ig] += fxyz_r * sga + fxyz_i * cga;
        }
      }
    }

    for (std::size_t a = 0; a < sh.ao_count; ++a) {
      const std::size_t p_idx = sh.ao_begin + a;
      double q = 0.0;
      double* dst_re = ft_re.data() + p_idx * ng;
      double* dst_im = ft_im.data() + p_idx * ng;
      for (std::size_t c = 0; c < ncart; ++c) {
        const double w = sh.cart_to_ao[a * ncart + c];
        if (w == 0.0) continue;
        q += w * cart_q[c];
        const double* src_re = cart_re.data() + c * ng;
        const double* src_im = cart_im.data() + c * ng;
        for (std::size_t ig = 0; ig < ng; ++ig) {
          dst_re[ig] += w * src_re[ig];
          dst_im[ig] += w * src_im[ig];
        }
      }
      monopoles[p_idx] = q;
    }
  }
}

}  // namespace

bool make_even_tempered_auxiliary_basis(const core::System& orbital_system,
                                        core::System& aux_system, std::string& error, double beta) {
  if (!(beta > 1.0) || !std::isfinite(beta)) {
    error = "even-tempered auxiliary basis beta must be finite and > 1";
    return false;
  }
  if (orbital_system.atoms.empty() || orbital_system.shells.empty()) {
    error = "orbital system must contain atoms and shells to generate an auxiliary basis";
    return false;
  }

  // Group exponent bounds per element and orbital angular momentum.
  struct ElemBounds {
    unsigned max_l{0};
    std::map<unsigned, std::pair<double, double>> l_exp_bounds;
  };
  std::map<int, ElemBounds> elem_bounds;
  for (const core::Shell& sh : orbital_system.shells) {
    if (sh.atom_index >= orbital_system.atoms.size() || sh.primitives.empty()) {
      error = "invalid shell while constructing even-tempered auxiliary basis";
      return false;
    }
    const int z = orbital_system.atoms[sh.atom_index].atomic_number;
    auto& eb = elem_bounds[z];
    if (sh.angular_momentum > eb.max_l) eb.max_l = sh.angular_momentum;
    auto it = eb.l_exp_bounds.find(sh.angular_momentum);
    double emin = std::numeric_limits<double>::infinity();
    double emax = 0.0;
    if (it != eb.l_exp_bounds.end()) {
      emin = it->second.first;
      emax = it->second.second;
    }
    for (const auto& prim : sh.primitives) {
      if (prim.exponent < emin) emin = prim.exponent;
      if (prim.exponent > emax) emax = prim.exponent;
    }
    eb.l_exp_bounds[sh.angular_momentum] = {emin, emax};
  }

  // Build uncontracted spherical auxiliary shells for each element.
  struct AuxShellSpec {
    unsigned l{};
    double exponent{};
  };
  std::map<int, std::vector<AuxShellSpec>> elem_aux;
  for (const auto& [z, eb] : elem_bounds) {
    const unsigned max_aux_l = std::min<unsigned>(std::max<unsigned>(2u * eb.max_l, 1u), 4u);
    auto& specs = elem_aux[z];
    double all_lo = std::numeric_limits<double>::infinity();
    double all_hi = 0.0;
    for (const auto& [l1, b1] : eb.l_exp_bounds) {
      all_lo = std::min(all_lo, 2.0 * b1.first);
      all_hi = std::max(all_hi, 2.0 * b1.second);
    }
    for (unsigned L = 0; L <= max_aux_l; ++L) {
      double alpha_lo = std::numeric_limits<double>::infinity();
      double alpha_hi = 0.0;
      for (const auto& [l1, b1] : eb.l_exp_bounds) {
        for (const auto& [l2, b2] : eb.l_exp_bounds) {
          if (l1 + l2 < L) continue;
          alpha_lo = std::min(alpha_lo, b1.first + b2.first);
          alpha_hi = std::max(alpha_hi, b1.second + b2.second);
        }
      }
      if (!std::isfinite(alpha_lo) || !(alpha_hi > 0.0)) {
        alpha_lo = all_lo;
        alpha_hi = all_hi;
      }
      if (!std::isfinite(alpha_lo) || !(alpha_hi > 0.0)) continue;
      // Cover the full orbital product exponent range from alpha_lo up to alpha_hi.
      const double start = alpha_lo / std::sqrt(beta);
      const double stop = alpha_hi * std::sqrt(beta);
      double a = start;
      int guard = 0;
      while (a <= stop * (1.0 + 1.0e-12) && guard < 64) {
        specs.push_back({L, a});
        a *= beta;
        ++guard;
      }
    }
  }

  aux_system = {};
  aux_system.atoms = orbital_system.atoms;
  aux_system.charge = orbital_system.charge;
  aux_system.multiplicity = orbital_system.multiplicity;
  aux_system.electron_count = orbital_system.electron_count;
  aux_system.basis_representation = core::kSphericalBasis;
  aux_system.periodic = orbital_system.periodic;

  for (std::size_t atom_idx = 0; atom_idx < orbital_system.atoms.size(); ++atom_idx) {
    const int z = orbital_system.atoms[atom_idx].atomic_number;
    const auto it = elem_aux.find(z);
    if (it == elem_aux.end() || it->second.empty()) {
      error = "failed to derive even-tempered auxiliary basis for element";
      return false;
    }
    for (const auto& spec : it->second) {
      core::Shell sh;
      sh.atom_index = static_cast<std::uint32_t>(atom_idx);
      sh.angular_momentum = spec.l;
      sh.primitives.push_back({spec.exponent, 1.0});
      aux_system.shells.push_back(std::move(sh));
    }
  }

  std::string norm_err;
  if (molecule::validate_and_normalize(aux_system, norm_err, 5u) != GENERATIVEQC_STATUS_SUCCESS) {
    error = "failed to normalize even-tempered auxiliary basis: " + norm_err;
    return false;
  }
  return true;
}

bool evaluate_periodic_ion_ewald(const core::PeriodicCell& cell,
                                 const std::vector<core::Atom>& atoms, double eta_override,
                                 double tolerance, double& energy_out, double& eta_used,
                                 std::string& error) {
  if (atoms.empty()) {
    error = "periodic ion Ewald requires at least one atom";
    return false;
  }
  const double eta = (eta_override > 0.0 && std::isfinite(eta_override))
                         ? eta_override
                         : select_default_ewald_eta(cell);
  eta_used = eta;
  const double vol = cell.volume();
  const double tol = std::clamp(tolerance, 1.0e-15, 1.0e-8);

  double max_z = 0.0;
  double sum_z = 0.0;
  double sum_z2 = 0.0;
  for (const auto& atom : atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
    sum_z2 += z * z;
  }
  const double z2_scale = std::max(1.0, max_z * max_z);

  const double dir_cut = search_erfc_cutoff(eta, tol / z2_scale);
  const double rec_cut = search_recip_ewald_cutoff(eta, vol, tol / z2_scale);

  std::vector<core::LatticeTranslation> dtrans;
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_direct_translations(cell, dir_cut, dtrans, error)) return false;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;

  double e_dir = 0.0;
  const std::size_t nat = atoms.size();
  for (std::size_t i = 0; i < nat; ++i) {
    const double zi = static_cast<double>(atoms[i].ionic_charge());
    for (std::size_t j = 0; j <= i; ++j) {
      const double zj = static_cast<double>(atoms[j].ionic_charge());
      const double weight = (i == j) ? 0.5 : 1.0;
      const auto base = (i == j)
                            ? std::array<double, 3>{0.0, 0.0, 0.0}
                            : min_image_displacement(cell, atoms[i].position, atoms[j].position);
      double pair_sum = 0.0;
      for (const auto& tr : dtrans) {
        const double dx = base[0] + tr.vector[0];
        const double dy = base[1] + tr.vector[1];
        const double dz = base[2] + tr.vector[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r < kZeroDistEps || r > dir_cut) continue;
        pair_sum += std::erfc(eta * r) / r;
      }
      e_dir += weight * zi * zj * pair_sum;
    }
  }

  // Reciprocal sum over half-sphere (factor 2 cancels 1/2 in 2*pi/V -> 4*pi/V).
  const double inv_4eta2 = 0.25 / (eta * eta);
  double e_rec = 0.0;
  for (const auto& gv : gvecs) {
    double s_re = 0.0;
    double s_im = 0.0;
    for (const auto& atom : atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im += z * std::sin(gr);
    }
    const double coeff =
        (4.0 * kPi / vol) * std::exp(-gv.norm_squared * inv_4eta2) / gv.norm_squared;
    e_rec += coeff * (s_re * s_re + s_im * s_im);
  }

  const double e_self = -(eta / kSqrtPi) * sum_z2;
  const double e_bg = -(kPi / (2.0 * vol * eta * eta)) * sum_z * sum_z;
  energy_out = e_dir + e_rec + e_self + e_bg;
  if (!std::isfinite(energy_out)) {
    error = "non-finite periodic ion Ewald energy";
    return false;
  }
  return true;
}

bool build_periodic_one_electron_gamma(const core::PeriodicCell& cell,
                                       const core::System& orbital_system,
                                       const PeriodicGaussianOptions& options,
                                       PeriodicOneElectronGamma& out, std::string& error) {
  std::size_t nbf = 0;
  const auto shells = prepare_shell_info(orbital_system, nbf);
  if (nbf == 0u) {
    error = "periodic one-electron integral build requires non-empty AO basis";
    return false;
  }
  for (const auto& sh : shells) {
    if (sh.l > 4u) {
      error = "periodic Gamma-point Gaussian integrals currently support shells through g (l <= 4)";
      return false;
    }
  }

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  double eta = 0.0;
  double ion_ewald = 0.0;
  if (!evaluate_periodic_ion_ewald(cell, orbital_system.atoms, options.ewald_eta_override, tol,
                                   ion_ewald, eta, error)) {
    return false;
  }

  out = {};
  out.nbf = nbf;
  out.overlap.assign(nbf * nbf, 0.0);
  out.kinetic.assign(nbf * nbf, 0.0);
  out.nuclear.assign(nbf * nbf, 0.0);
  out.ion_ewald_energy = ion_ewald;
  out.ewald_eta = eta;

  unsigned max_orb_l = 0u;
  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& sh : shells) {
    if (sh.min_exponent < min_exp) min_exp = sh.min_exponent;
    if (sh.l > max_orb_l) max_orb_l = sh.l;
  }
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));

  std::vector<core::LatticeTranslation> pair_trans;
  if (!collect_direct_translations(cell, max_pair_r, pair_trans, error)) return false;

  // Short-range nuclear attraction cutoff using effective eta for diffuse pairs.
  double max_z = 0.0;
  double sum_z = 0.0;
  for (const auto& atom : orbital_system.atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
  }
  const double min_pair_p = 2.0 * min_exp;
  const double eff_eta_sr = 1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / std::max(min_pair_p, 1.0e-6));
  const double nuc_sr_cut =
      search_erfc_cutoff(eff_eta_sr, tol / std::max(1.0, max_z), 2u * max_orb_l);
  std::vector<core::LatticeTranslation> nuc_trans;
  if (!collect_direct_translations(cell, nuc_sr_cut, nuc_trans, error)) return false;

  // 1. Real-space periodic overlap S, kinetic T, and short-range nuclear attraction V_nuc^SR.
  for (std::size_t si = 0; si < shells.size(); ++si) {
    const auto& sha = shells[si];
    const std::size_t na_cart = sha.cart_components.size();
    for (std::size_t sj = 0; sj <= si; ++sj) {
      const auto& shb = shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();

      const auto min_ba = min_image_displacement(cell, shb.center, sha.center);
      const std::array<double, 3> shift_b0{
          sha.center[0] + min_ba[0] - shb.center[0],
          sha.center[1] + min_ba[1] - shb.center[1],
          sha.center[2] + min_ba[2] - shb.center[2],
      };
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      std::vector<double> cart_s(na_cart * nb_cart, 0.0);
      std::vector<double> cart_t(na_cart * nb_cart, 0.0);
      std::vector<double> cart_v_sr(na_cart * nb_cart, 0.0);
      std::vector<double> r_scratch;
      std::vector<double> r0;
      const auto& dnorms_1e = cell.direct_norms();
      const double half_diag_1e = 0.5 * (dnorms_1e[0] + dnorms_1e[1] + dnorms_1e[2]);

      for (const auto& tr : pair_trans) {
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;

            const double cc = pa.coefficient * pb.coefficient;
            const double sqrt_pi_p = std::sqrt(kPi / p);
            const double ov_pre = cc * sqrt_pi_p * sqrt_pi_p * sqrt_pi_p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            // Build Hermite with j+2 headroom for kinetic energy.
            const Hermite1D ex = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            auto kin_1d = [&](const Hermite1D& e, unsigned i, unsigned j) {
              double val = pb.exponent * static_cast<double>(2u * j + 1u) * e.at(i, j, 0) -
                           2.0 * pb.exponent * pb.exponent * e.at(i, j + 2u, 0);
              if (j >= 2u) {
                val -= 0.5 * static_cast<double>(j * (j - 1u)) * e.at(i, j - 2u, 0);
              }
              return val;
            };

            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const auto& lb = shb.cart_components[cb];
                const double sx = ex.at(la[0], lb[0], 0);
                const double sy = ey.at(la[1], lb[1], 0);
                const double sz = ez.at(la[2], lb[2], 0);
                const double tx = kin_1d(ex, la[0], lb[0]);
                const double ty = kin_1d(ey, la[1], lb[1]);
                const double tz = kin_1d(ez, la[2], lb[2]);
                cart_s[ca * nb_cart + cb] += ov_pre * sx * sy * sz;
                cart_t[ca * nb_cart + cb] += ov_pre * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
              }
            }

            // Short-range nuclear attraction -sum_{C, T_C} Z_C <a|erfc(eta r_C)/r_C|b>.
            const unsigned lmax = sha.l + shb.l;
            const unsigned rdim = lmax + 1u;
            const double eff_eta = 1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / p);
            const double p_cut = search_erfc_cutoff(eff_eta, tol / std::max(1.0, max_z), lmax);
            const double p_cut_sq = p_cut * p_cut;
            const double nuc_pre = cc * (2.0 * kPi / p);

            std::vector<double> r_sum(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
            bool any_nuc = false;
            const std::array<double, 3> p_center{px, py, pz};
            for (const auto& atom : orbital_system.atoms) {
              const double z = static_cast<double>(atom.ionic_charge());
              if (z == 0.0) continue;
              const auto base_pc = min_image_displacement(cell, p_center, atom.position);
              const double tr_break_sq = (p_cut + half_diag_1e) * (p_cut + half_diag_1e);
              for (const auto& ntr : nuc_trans) {
                if (ntr.norm_squared > tr_break_sq) break;
                const double rx = base_pc[0] - ntr.vector[0];
                const double ry = base_pc[1] - ntr.vector[1];
                const double rz = base_pc[2] - ntr.vector[2];
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 > p_cut_sq) continue;
                if (!build_sr_coulomb_r(lmax, p, rx, ry, rz, eta, r_scratch, r0)) {
                  error = "short-range Coulomb moment evaluation failed in periodic V_nuc";
                  return false;
                }
                for (std::size_t idx = 0; idx < r_sum.size(); ++idx) {
                  r_sum[idx] -= z * r0[idx];
                }
                any_nuc = true;
              }
            }

            if (any_nuc) {
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  double v_acc = 0.0;
                  for (unsigned t = 0; t <= la[0] + lb[0]; ++t) {
                    const double et = ex.at(la[0], lb[0], t);
                    if (et == 0.0) continue;
                    for (unsigned u = 0; u <= la[1] + lb[1]; ++u) {
                      const double eu = et * ey.at(la[1], lb[1], u);
                      if (eu == 0.0) continue;
                      const std::size_t base_idx = (static_cast<std::size_t>(t) * rdim + u) * rdim;
                      for (unsigned v = 0; v <= la[2] + lb[2]; ++v) {
                        v_acc += eu * ez.at(la[2], lb[2], v) * r_sum[base_idx + v];
                      }
                    }
                  }
                  cart_v_sr[ca * nb_cart + cb] += nuc_pre * v_acc;
                }
              }
            }
          }
        }
      }

      // Transform Cartesian shell block to public AOs and fill symmetric matrices.
      for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
        const std::size_t mu = sha.ao_begin + aa;
        for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
          const std::size_t nu = shb.ao_begin + ab;
          if (mu < nu) continue;
          double sv = 0.0;
          double tv = 0.0;
          double vv = 0.0;
          for (std::size_t ca = 0; ca < na_cart; ++ca) {
            const double wa = sha.cart_to_ao[aa * na_cart + ca];
            if (wa == 0.0) continue;
            for (std::size_t cb = 0; cb < nb_cart; ++cb) {
              const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
              if (w == 0.0) continue;
              const std::size_t cidx = ca * nb_cart + cb;
              sv += w * cart_s[cidx];
              tv += w * cart_t[cidx];
              vv += w * cart_v_sr[cidx];
            }
          }
          out.overlap[mu * nbf + nu] = sv;
          out.overlap[nu * nbf + mu] = sv;
          out.kinetic[mu * nbf + nu] = tv;
          out.kinetic[nu * nbf + mu] = tv;
          out.nuclear[mu * nbf + nu] = vv;
          out.nuclear[nu * nbf + mu] = vv;
        }
      }
    }
  }

  // 2. Long-range reciprocal-space nuclear attraction:
  //    V_nuc^LR_{mu nu} = -(4*pi/V) sum_{G!=0} exp(-G^2/(4 eta^2))/G^2 S_nuc(G)^* rho_{mu nu}(G)
  // Using half-sphere G > 0, factor 2 combines (+G, -G) cleanly as purely real.
  const double vol = cell.volume();
  const double rec_cut =
      search_recip_ewald_cutoff(eta, vol, tol / std::max(1.0, max_z), 2u * max_orb_l);
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;

  std::vector<double> ft_re;
  std::vector<double> ft_im;
  if (!evaluate_ft_ao_pairs_gamma(cell, shells, nbf, gvecs, tol, ft_re, ft_im, error)) {
    return false;
  }

  const std::size_t ng = gvecs.size();
  const double inv_4eta2 = 0.25 / (eta * eta);
  std::vector<double> nuc_w_re(ng, 0.0);
  std::vector<double> nuc_w_im(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const auto& gv = gvecs[ig];
    double s_re = 0.0;
    double s_im = 0.0;
    for (const auto& atom : orbital_system.atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im -= z * std::sin(gr);  // S_nuc(G) = sum_I Z_I exp(-i G.R_I)
    }
    // For V(r) = -(4*pi/V) sum_{G!=0} exp(i G.(r - R_I))/G^2, the matrix element is
    // -(4*pi/V) sum_{G!=0} exp(-G^2/(4 eta^2))/G^2 * S_nuc(G) * rho_{mu nu}(G),
    // where S_nuc(G) = sum_I Z_I exp(-i G.R_I). Summing the G > 0 half-sphere multiplies
    // the real part Re[S_nuc(G) * rho_{mu nu}(G)] by 2.
    const double coeff =
        -2.0 * (4.0 * kPi / vol) * std::exp(-gv.norm_squared * inv_4eta2) / gv.norm_squared;
    nuc_w_re[ig] = coeff * s_re;
    nuc_w_im[ig] = coeff * s_im;
  }

  // Exact G = 0 background removal for -erfc(eta r)/r adds +(pi/(V eta^2)) (sum Z) S_{mu nu}.
  const double bg_coeff = (kPi / (vol * eta * eta)) * sum_z;
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
      const double* r_re = ft_re.data() + pair_idx * ng;
      const double* r_im = ft_im.data() + pair_idx * ng;
      double lr = 0.0;
      for (std::size_t ig = 0; ig < ng; ++ig) {
        // Re[(s_re + i s_im) * (r_re + i r_im)] = s_re * r_re - s_im * r_im.
        lr += nuc_w_re[ig] * r_re[ig] - nuc_w_im[ig] * r_im[ig];
      }
      const double val = out.nuclear[mu * nbf + nu] + lr + bg_coeff * out.overlap[mu * nbf + nu];
      out.nuclear[mu * nbf + nu] = val;
      out.nuclear[nu * nbf + mu] = val;
    }
  }
  if (!add_periodic_ecp_gamma(cell, orbital_system, options.screening_tolerance, out.nuclear,
                              error)) {
    return false;
  }
  return true;
}

bool PeriodicRsGdfGamma::build_coulomb_j(const std::vector<double>& density,
                                         std::vector<double>& j_matrix, std::string& error) const {
  if (density.size() != nbf * nbf) {
    error = "PeriodicRsGdfGamma::build_coulomb_j density size mismatch";
    return false;
  }
  j_matrix.assign(nbf * nbf, 0.0);
  if (metric_rank == 0u || nbf_pair == 0u) return true;

  // Pack symmetric density D_packed[mu>=nu] = (2 - delta_{mu nu}) D_{mu nu}.
  std::vector<double> d_packed(nbf_pair, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu < mu; ++nu) {
      d_packed[mu * (mu + 1u) / 2u + nu] = density[mu * nbf + nu] + density[nu * nbf + mu];
    }
    d_packed[mu * (mu + 1u) / 2u + mu] = density[mu * nbf + mu];
  }

  // Strictly PSD half-transformed contraction: q = L^T * d_packed, j_packed = L * q.
  std::vector<double> q(metric_rank, 0.0);
  tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit.data(), d_packed.data(), q.data(),
                   1.0, 0.0);
  std::vector<double> j_packed(nbf_pair, 0.0);
  tensor::cpu_gemv('N', nbf_pair, metric_rank, three_center_fit.data(), q.data(), j_packed.data(),
                   1.0, 0.0);

  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const double val = j_packed[mu * (mu + 1u) / 2u + nu];
      j_matrix[mu * nbf + nu] = val;
      j_matrix[nu * nbf + mu] = val;
    }
  }
  return true;
}

bool build_periodic_rs_gdf_gamma(const core::PeriodicCell& cell, const core::System& orbital_system,
                                 const core::System& auxiliary_system,
                                 const std::vector<double>& overlap,
                                 const PeriodicGaussianOptions& options, PeriodicRsGdfGamma& out,
                                 std::string& error) {
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  if (nbf == 0u || naux == 0u) {
    error = "periodic RS-GDF requires non-empty orbital and auxiliary bases";
    return false;
  }
  if (overlap.size() != nbf * nbf) {
    error = "periodic RS-GDF overlap size mismatch";
    return false;
  }
  for (const auto& s : orb_shells) {
    if (s.l > 4u) {
      error = "periodic RS-GDF currently supports orbital shells through g (l <= 4)";
      return false;
    }
  }
  for (const auto& s : aux_shells) {
    if (s.l > 5u) {
      error = "periodic RS-GDF currently supports auxiliary shells through h (l <= 5)";
      return false;
    }
  }

  const std::size_t nbf_pair = nbf * (nbf + 1u) / 2u;
  const std::size_t budget = options.df_memory_budget_bytes == 0u ? (512ull * 1024ull * 1024ull)
                                                                  : options.df_memory_budget_bytes;
  if (nbf_pair > std::numeric_limits<std::size_t>::max() / naux ||
      naux > std::numeric_limits<std::size_t>::max() / naux) {
    error = "periodic RS-GDF tensor extent overflows size_t";
    return false;
  }
  const std::size_t three_c_bytes = 2u * nbf_pair * naux * sizeof(double);
  // Bound retained metric, metric_inverse, and metric_inv_sqrt (rank <= naux).
  const std::size_t metric_bytes = 3u * naux * naux * sizeof(double);
  if (three_c_bytes + metric_bytes > budget) {
    error = "periodic RS-GDF tensor exceeds configured memory budget";
    return false;
  }

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double omega = (options.df_omega_override > 0.0 && std::isfinite(options.df_omega_override))
                           ? options.df_omega_override
                           : select_default_df_omega(cell);
  const double vol = cell.volume();

  out = {};
  out.nbf = nbf;
  out.naux = naux;
  out.nbf_pair = nbf_pair;
  out.omega = omega;
  out.retained_bytes = three_c_bytes + metric_bytes;
  out.three_center_packed.assign(nbf_pair * naux, 0.0);
  out.metric.assign(naux * naux, 0.0);

  // Find minimum exponents and maximum angular momenta for deterministic screening.
  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l;

  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));

  // Reciprocal vectors for long-range erf(omega r)/r Coulomb (scaled for max angular momentum).
  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;
  const std::size_t ng = gvecs.size();

  // Analytical Fourier transforms rho_{mu nu}(G) and chi_P(G) + monopoles Q_P.
  std::vector<double> ft_orb_re, ft_orb_im;
  if (!evaluate_ft_ao_pairs_gamma(cell, orb_shells, nbf, gvecs, tol, ft_orb_re, ft_orb_im, error)) {
    return false;
  }
  std::vector<double> ft_aux_re, ft_aux_im, aux_monopoles;
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs, ft_aux_re, ft_aux_im, aux_monopoles);

  // Reciprocal weights: 2 * (4*pi/V) * exp(-G^2/(4 omega^2)) / G^2 (half-sphere).
  const double inv_4w2 = 0.25 / (omega * omega);
  std::vector<double> g_weights(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    g_weights[ig] = 2.0 * (4.0 * kPi / vol) * std::exp(-gvecs[ig].norm_squared * inv_4w2) /
                    gvecs[ig].norm_squared;
  }
  const double bg_prefactor = -kPi / (vol * omega * omega);

  // Precompute weighted auxiliary FT tables for BLAS GEMM long-range contractions.
  std::vector<double> w_aux_re(naux * ng, 0.0);
  std::vector<double> w_aux_im(naux * ng, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t ig = 0; ig < ng; ++ig) {
      w_aux_re[p * ng + ig] = g_weights[ig] * ft_aux_re[p * ng + ig];
      w_aux_im[p * ng + ig] = g_weights[ig] * ft_aux_im[p * ng + ig];
    }
  }

  // --- 1. Periodic 2-center auxiliary Coulomb metric (P|Q)_{G!=0} ------------
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  // Precompute single-Gaussian Hermite tables for every auxiliary shell/primitive.
  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  const auto& cell_dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (cell_dnorms[0] + cell_dnorms[1] + cell_dnorms[2]);

  // Parallelized real-space short-range 2-center metric with factored Hermite contraction.
  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> aux_shell_pairs;
  aux_shell_pairs.reserve(aux_shells.size() * (aux_shells.size() + 1u) / 2u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    for (std::size_t sq = 0; sq <= sp; ++sq) {
      aux_shell_pairs.push_back({sp, sq});
    }
  }
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads_2c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), aux_shell_pairs.size()));
  std::atomic<bool> failed_2c{false};
  std::mutex err_mutex_2c;
  detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nthreads) {
    std::vector<double> r_scratch_2c;
    std::vector<double> r0;
    std::vector<double> r_sum;
    std::vector<double> r_q;
    std::vector<double> cart_sr;
    for (std::size_t task_idx = tid; task_idx < aux_shell_pairs.size(); task_idx += nthreads) {
      if (failed_2c.load(std::memory_order_relaxed)) return;
      const std::size_t sp = aux_shell_pairs[task_idx].sp;
      const std::size_t sq = aux_shell_pairs[task_idx].sq;
      const auto& shp = aux_shells[sp];
      const std::size_t np_cart = shp.cart_components.size();
      const auto& shq = aux_shells[sq];
      const std::size_t nq_cart = shq.cart_components.size();
      const unsigned lmax = shp.l + shq.l;
      if (lmax > kMaxRangeOrder) {
        std::lock_guard<std::mutex> lk(err_mutex_2c);
        error = "periodic RS-GDF 2-center angular momentum exceeds validated moment bound";
        failed_2c.store(true, std::memory_order_relaxed);
        return;
      }
      const unsigned rdim = lmax + 1u;
      const unsigned pdim = shp.l + 1u;
      const auto base_pq = min_image_displacement(cell, shp.center, shq.center);

      cart_sr.assign(np_cart * nq_cart, 0.0);
      for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
        const double gp = shp.primitives[ip].exponent;
        const double cp = shp.primitives[ip].coefficient;
        const auto& ep = aux_hermites[sp][ip];
        for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
          const double gq = shq.primitives[iq].exponent;
          const double cq = shq.primitives[iq].coefficient;
          const auto& eq = aux_hermites[sq][iq];
          const double rho = (gp * gq) / (gp + gq);
          const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
          const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
          const double pcut_sq = pcut * pcut;
          const double pre = cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

          r_sum.assign(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
          bool any = false;
          const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
          for (const auto& tr : trans_2c) {
            if (tr.norm_squared > tr_break_sq) break;
            const double rx = base_pq[0] - tr.vector[0];
            const double ry = base_pq[1] - tr.vector[1];
            const double rz = base_pq[2] - tr.vector[2];
            if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
            if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch_2c, r0)) {
              std::lock_guard<std::mutex> lk(err_mutex_2c);
              error = "short-range 2-center Coulomb moment failed in periodic RS-GDF";
              failed_2c.store(true, std::memory_order_relaxed);
              return;
            }
            for (std::size_t k = 0; k < r_sum.size(); ++k) r_sum[k] += r0[k];
            any = true;
          }
          if (!any) continue;

          // Factored Hermite contraction: contract q indices first into r_q[tx,ty,tz, cq_i],
          // then contract p indices. Reduces g-g work by >10x vs 6-deep nested loops.
          r_q.assign(static_cast<std::size_t>(pdim) * pdim * pdim * nq_cart, 0.0);
          for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
            const auto& lq = shq.cart_components[cq_i];
            for (unsigned tx = 0; tx <= shp.l; ++tx) {
              for (unsigned ty = 0; ty <= shp.l - tx; ++ty) {
                for (unsigned tz = 0; tz <= shp.l - tx - ty; ++tz) {
                  double acc = 0.0;
                  for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                    const double egx = eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                    if (egx == 0.0) continue;
                    for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                      const double egy = egx * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                      if (egy == 0.0) continue;
                      const std::size_t row_off =
                          (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                      for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                        const double egz = egy * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                        acc += egz * r_sum[row_off + tz + gz_t];
                      }
                    }
                  }
                  const std::size_t qidx =
                      (((static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz) * nq_cart) + cq_i;
                  r_q[qidx] = pre * acc;
                }
              }
            }
          }

          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
            const auto& lp = shp.cart_components[cp_i];
            double* dst = cart_sr.data() + cp_i * nq_cart;
            for (unsigned tx = 0; tx <= lp[0]; ++tx) {
              const double etx = ep.at(lp[0], 0, tx);
              if (etx == 0.0) continue;
              for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                const double ety = etx * ep.at(lp[1], 0, ty);
                if (ety == 0.0) continue;
                for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                  const double etz = ety * ep.at(lp[2], 0, tz);
                  if (etz == 0.0) continue;
                  const double* src =
                      r_q.data() +
                      ((static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz) * nq_cart;
                  for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
                    dst[cq_i] += etz * src[cq_i];
                  }
                }
              }
            }
          }
        }
      }

      // Distinct shell pairs (sp, sq) write disjoint lower-triangle blocks of out.metric.
      for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
        const std::size_t p_idx = shp.ao_begin + ap;
        for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
          const std::size_t q_idx = shq.ao_begin + aq;
          if (p_idx < q_idx) continue;
          double sr = 0.0;
          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
            const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
            if (wp == 0.0) continue;
            for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
              const double w = wp * shq.cart_to_ao[aq * nq_cart + cq_i];
              if (w == 0.0) continue;
              sr += w * cart_sr[cp_i * nq_cart + cq_i];
            }
          }
          out.metric[p_idx * naux + q_idx] = sr;
        }
      }
    }
  });
  if (failed_2c.load(std::memory_order_relaxed)) return false;

  // Symmetrize SR metric, then add LR reciprocal part via BLAS GEMM + G=0 background.
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q < p; ++q) {
      out.metric[q * naux + p] = out.metric[p * naux + q];
    }
  }
  if (ng > 0u) {
    tensor::cpu_gemm('N', 'T', naux, naux, ng, ft_aux_re.data(), w_aux_re.data(), out.metric.data(),
                     1.0, 1.0);
    tensor::cpu_gemm('N', 'T', naux, naux, ng, ft_aux_im.data(), w_aux_im.data(), out.metric.data(),
                     1.0, 1.0);
  }
  for (std::size_t p = 0; p < naux; ++p) {
    const double qp = aux_monopoles[p];
    for (std::size_t q = 0; q <= p; ++q) {
      const double bg = bg_prefactor * qp * aux_monopoles[q];
      const double sym = 0.5 * (out.metric[p * naux + q] + out.metric[q * naux + p]) + bg;
      out.metric[p * naux + q] = sym;
      out.metric[q * naux + p] = sym;
    }
  }

  // Diagonally equilibrate the periodic Coulomb metric M_tilde = D^{-1/2} M D^{-1/2}
  // before eigendecomposition so tight core and diffuse valence auxiliary shells share
  // an O(1) dimensionless spectrum (preventing tight core shells from being dropped by
  // relative-to-max eigenvalue cutoffs).
  std::vector<double> inv_sqrt_diag(naux, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double d = out.metric[p * naux + p];
    if (d > 1.0e-30 && std::isfinite(d)) {
      inv_sqrt_diag[p] = 1.0 / std::sqrt(d);
    }
  }
  std::vector<double> equilibrated_metric(naux * naux, 0.0);
  for (std::size_t i = 0; i < naux; ++i) {
    const double si = inv_sqrt_diag[i];
    if (si == 0.0) continue;
    for (std::size_t j = 0; j <= i; ++j) {
      const double val = out.metric[i * naux + j] * si * inv_sqrt_diag[j];
      equilibrated_metric[i * naux + j] = val;
      equilibrated_metric[j * naux + i] = val;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(equilibrated_metric, naux);
  double max_eig = 0.0;
  for (double ev : eig.values) max_eig = std::max(max_eig, ev);
  if (!(max_eig > 0.0) || !std::isfinite(max_eig)) {
    error = "periodic RS-GDF Coulomb metric has no positive eigenvalues";
    return false;
  }
  const double eig_cut = std::max(options.df_metric_threshold, 1.0e-14);
  std::vector<std::size_t> kept_modes;
  kept_modes.reserve(naux);
  for (std::size_t k = 0; k < naux; ++k) {
    if (eig.values[k] > eig_cut) kept_modes.push_back(k);
  }
  out.metric_rank = kept_modes.size();
  out.metric_inverse.assign(naux * naux, 0.0);
  std::vector<double> v_scaled;
  if (out.metric_rank > 0u) {
    // V_scaled[i, r] = inv_sqrt_diag[i] * eig.vectors[i, k_r] / sqrt(ev_{k_r});
    // M^{-1} = V_scaled * V_scaled^T.
    v_scaled.assign(naux * out.metric_rank, 0.0);
    for (std::size_t r = 0; r < out.metric_rank; ++r) {
      const std::size_t k = kept_modes[r];
      const double inv_sqrt_ev = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t i = 0; i < naux; ++i) {
        v_scaled[i * out.metric_rank + r] =
            inv_sqrt_diag[i] * eig.vectors[i * naux + k] * inv_sqrt_ev;
      }
    }
    tensor::cpu_gemm('N', 'T', naux, naux, out.metric_rank, v_scaled.data(), v_scaled.data(),
                     out.metric_inverse.data(), 1.0, 0.0);
  }

  // --- 2. Periodic 3-center Coulomb integrals (mu nu | P)_{G!=0} --------------
  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;

  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  // 2a. Short-range real-space 3-center part (parallelized across (si, sj) tasks).
  // Hoist per-(pa, pb, sp, ip) cutoff table and thread-local scratch buffers so the
  // inner lattice-translation loop performs zero heap allocations or bisections.
  struct Task3c {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<Task3c> orb_shell_pairs;
  orb_shell_pairs.reserve(orb_shells.size() * (orb_shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) {
      orb_shell_pairs.push_back({si, sj});
    }
  }
  // Schedule high-angular-momentum diffuse orbital pairs first with dynamic stealing
  // to avoid strided thread imbalance on small unit cells.
  std::stable_sort(orb_shell_pairs.begin(), orb_shell_pairs.end(),
                   [&](const Task3c& a, const Task3c& b) {
                     const unsigned la = orb_shells[a.si].l + orb_shells[a.sj].l;
                     const unsigned lb = orb_shells[b.si].l + orb_shells[b.sj].l;
                     if (la != lb) return la > lb;
                     return std::min(orb_shells[a.si].min_exponent, orb_shells[a.sj].min_exponent) <
                            std::min(orb_shells[b.si].min_exponent, orb_shells[b.sj].min_exponent);
                   });

  std::atomic<bool> failed_3c{false};
  std::atomic<std::size_t> next_task_3c{0u};
  std::mutex err_mutex;
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), orb_shell_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned, unsigned) {
    std::vector<double> local_scratch;
    std::vector<double> local_r0;
    std::vector<double> r_sum;
    std::vector<double> r_aux;
    std::vector<double> sub_cart;
    std::vector<double> cart_3c;
    // Per-(sp, ip) hoisted cutoffs for current (p = pa + pb).
    std::vector<double> pcut_sq_cache;
    std::vector<double> inv_eff_w2_cache;
    std::vector<double> tr_c_break_sq_cache;
    std::vector<double> pre_factor_cache;

    std::size_t total_aux_prims = 0;
    std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      aux_prim_offsets[sp] = total_aux_prims;
      total_aux_prims += aux_shells[sp].primitives.size();
    }
    aux_prim_offsets[aux_shells.size()] = total_aux_prims;
    pcut_sq_cache.resize(total_aux_prims);
    inv_eff_w2_cache.resize(total_aux_prims);
    tr_c_break_sq_cache.resize(total_aux_prims);
    pre_factor_cache.resize(total_aux_prims);

    for (std::size_t task_idx = next_task_3c.fetch_add(1u, std::memory_order_relaxed);
         task_idx < orb_shell_pairs.size();
         task_idx = next_task_3c.fetch_add(1u, std::memory_order_relaxed)) {
      if (failed_3c.load(std::memory_order_relaxed)) return;
      const std::size_t si = orb_shell_pairs[task_idx].si;
      const std::size_t sj = orb_shell_pairs[task_idx].sj;
      const auto& sha = orb_shells[si];
      const std::size_t na_cart = sha.cart_components.size();
      const auto& shb = orb_shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();
      const auto min_ba = min_image_displacement(cell, shb.center, sha.center);
      const std::array<double, 3> shift_b0{
          sha.center[0] + min_ba[0] - shb.center[0],
          sha.center[1] + min_ba[1] - shb.center[1],
          sha.center[2] + min_ba[2] - shb.center[2],
      };

      // Accumulate [na_cart * nb_cart x naux] for this orbital shell pair.
      cart_3c.assign(na_cart * nb_cart * naux, 0.0);

      // Iterate primitive pairs (pa, pb) outside tr_b so per-(p, aux_prim)
      // cutoffs are computed ONCE instead of per lattice translation!
      for (const auto& pa : sha.primitives) {
        for (const auto& pb : shb.primitives) {
          const double p = pa.exponent + pb.exponent;
          const double mu = (pa.exponent * pb.exponent) / p;
          const double cab = pa.coefficient * pb.coefficient;
          const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu, 1.0e-12);
          const double prim_tr_b_break_sq =
              (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

          for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
            const auto& shp = aux_shells[sp];
            const std::size_t base_off = aux_prim_offsets[sp];
            for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
              const double gp = shp.primitives[ip].exponent;
              const double cp = shp.primitives[ip].coefficient;
              const double rho = (p * gp) / (p + gp);
              const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
              const double pcut = search_erfc_cutoff(eff_w, tol, sha.l + shb.l + shp.l);
              pcut_sq_cache[base_off + ip] = pcut * pcut;
              inv_eff_w2_cache[base_off + ip] = 1.0 / (eff_w * eff_w);
              tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
              pre_factor_cache[base_off + ip] =
                  cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
            }
          }

          for (const auto& tr_b : orb_pair_trans) {
            if (tr_b.norm_squared > prim_tr_b_break_sq) break;
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr_b.vector[0],
                shb.center[1] + shift_b0[1] + tr_b.vector[1],
                shb.center[2] + shift_b0[2] + tr_b.vector[2],
            };
            const double dx = sha.center[0] - bpos[0];
            const double dy = sha.center[1] - bpos[1];
            const double dz = sha.center[2] - bpos[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;
            if (ab2 > prim_ab_cut_sq) continue;
            // Orbital pair carries Gaussian decay exp(-mu * ab2); tighten the short-range
            // erfc cutoff while preserving a 12 + 2*(la+lb) e-fold margin (accounting for
            // Hermite polynomial prefactors and DF metric conditioning) and r >= 1 Bohr.
            const double pair_decay_excess =
                std::max(0.0, mu * ab2 - (12.0 + 2.0 * static_cast<double>(sha.l + shb.l)));

            const std::array<double, 3> p_center{
                (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
            };
            const Hermite1D ex =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[0], bpos[0]);
            const Hermite1D ey =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[1], bpos[1]);
            const Hermite1D ez =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[2], bpos[2]);

            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t np_cart = shp.cart_components.size();
              const unsigned lmax = sha.l + shb.l + shp.l;
              if (lmax > kMaxRangeOrder) {
                std::lock_guard<std::mutex> lk(err_mutex);
                error = "periodic RS-GDF 3-center angular momentum exceeds validated moment bound";
                failed_3c.store(true, std::memory_order_relaxed);
                return;
              }
              const unsigned rdim = lmax + 1u;
              const auto base_pc = min_image_displacement(cell, p_center, shp.center);
              const std::size_t base_off = aux_prim_offsets[sp];

              sub_cart.assign(na_cart * nb_cart * np_cart, 0.0);
              bool any_shell = false;
              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const auto& ep = aux_hermites[sp][ip];
                const double rho = (p * gp) / (p + gp);
                double pcut_sq = pcut_sq_cache[base_off + ip];
                double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                if (pair_decay_excess > 0.0) {
                  pcut_sq =
                      std::max(1.0, pcut_sq - pair_decay_excess * inv_eff_w2_cache[base_off + ip]);
                  const double eff_r = std::sqrt(pcut_sq) + half_diag;
                  tr_c_break_sq = eff_r * eff_r;
                }
                const double pre = pre_factor_cache[base_off + ip];

                r_sum.assign(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
                bool any = false;
                for (const auto& tr_c : trans_3c) {
                  if (tr_c.norm_squared > tr_c_break_sq) break;
                  const double rx = base_pc[0] - tr_c.vector[0];
                  const double ry = base_pc[1] - tr_c.vector[1];
                  const double rz = base_pc[2] - tr_c.vector[2];
                  if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                  if (!add_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, local_scratch, r_sum)) {
                    std::lock_guard<std::mutex> lk(err_mutex);
                    error = "short-range 3-center Coulomb moment failed in periodic RS-GDF";
                    failed_3c.store(true, std::memory_order_relaxed);
                    return;
                  }
                  any = true;
                }
                if (!any) continue;
                any_shell = true;

                // Contract auxiliary Hermite indices first into aux-contracted R_ab(t,u,v, cp_i).
                const unsigned lab = sha.l + shb.l;
                const unsigned ab_dim = lab + 1u;
                r_aux.assign(static_cast<std::size_t>(ab_dim) * ab_dim * ab_dim * np_cart, 0.0);
                for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                  const auto& lp = shp.cart_components[cp_i];
                  for (unsigned tx = 0; tx <= lab; ++tx) {
                    for (unsigned ty = 0; ty <= lab - tx; ++ty) {
                      for (unsigned tz = 0; tz <= lab - tx - ty; ++tz) {
                        double acc = 0.0;
                        for (unsigned gx_t = 0; gx_t <= lp[0]; ++gx_t) {
                          const double egx = ep.at(lp[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                          if (egx == 0.0) continue;
                          for (unsigned gy_t = 0; gy_t <= lp[1]; ++gy_t) {
                            const double egy =
                                egx * ep.at(lp[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                            if (egy == 0.0) continue;
                            const std::size_t row_off =
                                (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                            for (unsigned gz_t = 0; gz_t <= lp[2]; ++gz_t) {
                              const double egz =
                                  egy * ep.at(lp[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                              acc += egz * r_sum[row_off + tz + gz_t];
                            }
                          }
                        }
                        const std::size_t aidx =
                            (((static_cast<std::size_t>(tx) * ab_dim + ty) * ab_dim + tz) *
                             np_cart) +
                            cp_i;
                        r_aux[aidx] = pre * acc;
                      }
                    }
                  }
                }

                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const auto& lb = shb.cart_components[cb];
                    double* dst = sub_cart.data() + (ca * nb_cart + cb) * np_cart;
                    for (unsigned tx = 0; tx <= la[0] + lb[0]; ++tx) {
                      const double etx = ex.at(la[0], lb[0], tx);
                      if (etx == 0.0) continue;
                      for (unsigned ty = 0; ty <= la[1] + lb[1]; ++ty) {
                        const double ety = etx * ey.at(la[1], lb[1], ty);
                        if (ety == 0.0) continue;
                        for (unsigned tz = 0; tz <= la[2] + lb[2]; ++tz) {
                          const double etz = ety * ez.at(la[2], lb[2], tz);
                          if (etz == 0.0) continue;
                          const double* src =
                              r_aux.data() +
                              ((static_cast<std::size_t>(tx) * ab_dim + ty) * ab_dim + tz) *
                                  np_cart;
                          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                            dst[cp_i] += etz * src[cp_i];
                          }
                        }
                      }
                    }
                  }
                }
              }

              if (!any_shell) continue;
              // Transform auxiliary Cartesian components to public auxiliary AOs.
              for (std::size_t ab_c = 0; ab_c < na_cart * nb_cart; ++ab_c) {
                const double* src = sub_cart.data() + ab_c * np_cart;
                double* dst = cart_3c.data() + ab_c * naux + shp.ao_begin;
                for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                  double acc = 0.0;
                  for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                    acc += shp.cart_to_ao[ap * np_cart + cp_i] * src[cp_i];
                  }
                  dst[ap] += acc;
                }
              }
            }
          }
        }
      }

      // Transform orbital Cartesian pair block to packed public orbital AOs (mu >= nu).
      // Distinct shell pairs (si, sj) write disjoint rows of three_center_packed!
      for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
        const std::size_t mu = sha.ao_begin + aa;
        for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
          const std::size_t nu = shb.ao_begin + ab;
          if (mu < nu) continue;
          const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
          double* dst = out.three_center_packed.data() + pair_idx * naux;
          for (std::size_t ca = 0; ca < na_cart; ++ca) {
            const double wa = sha.cart_to_ao[aa * na_cart + ca];
            if (wa == 0.0) continue;
            for (std::size_t cb = 0; cb < nb_cart; ++cb) {
              const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
              if (w == 0.0) continue;
              const double* src = cart_3c.data() + (ca * nb_cart + cb) * naux;
              for (std::size_t p = 0; p < naux; ++p) dst[p] += w * src[p];
            }
          }
        }
      }
    }
  });
  if (failed_3c.load(std::memory_order_relaxed)) return false;

  // 2b. Add long-range reciprocal-space 3-center part via BLAS GEMM + G = 0 background.
  if (ng > 0u) {
    tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_orb_re.data(), w_aux_re.data(),
                     out.three_center_packed.data(), 1.0, 1.0);
    tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_orb_im.data(), w_aux_im.data(),
                     out.three_center_packed.data(), 1.0, 1.0);
  }

  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
      const double s_mn = overlap[mu * nbf + nu];
      double* dst = out.three_center_packed.data() + pair_idx * naux;
      for (std::size_t p = 0; p < naux; ++p) {
        dst[p] += bg_prefactor * s_mn * aux_monopoles[p];
      }
    }
  }

  // Half-transform L = three_center_packed * V_scaled [nbf_pair x metric_rank]
  // for strictly PSD, sqrt(kappa)-conditioned J[D] reconstruction.
  out.three_center_fit.assign(nbf_pair * out.metric_rank, 0.0);
  if (out.metric_rank > 0u && nbf_pair > 0u) {
    tensor::cpu_gemm('N', 'N', nbf_pair, out.metric_rank, naux, out.three_center_packed.data(),
                     v_scaled.data(), out.three_center_fit.data(), 1.0, 0.0);
  }
  out.metric_inv_sqrt = std::move(v_scaled);
  out.retained_bytes =
      (out.three_center_packed.size() + out.three_center_fit.size() + out.metric_inv_sqrt.size() +
       out.metric.size() + out.metric_inverse.size()) *
      sizeof(double);

  return true;
}

bool PeriodicRsGdfGamma::build_fitted_coefficients(const std::vector<double>& density,
                                                   std::vector<double>& coeffs_out,
                                                   std::string& error) const {
  if (density.size() != nbf * nbf) {
    error = "PeriodicRsGdfGamma::build_fitted_coefficients density size mismatch";
    return false;
  }
  coeffs_out.assign(naux, 0.0);
  if (metric_rank == 0u || nbf_pair == 0u) return true;

  std::vector<double> d_packed(nbf_pair, 0.0);
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    for (std::size_t nu = 0; nu < mu; ++nu) {
      d_packed[mu * (mu + 1u) / 2u + nu] = density[mu * nbf + nu] + density[nu * nbf + mu];
    }
    d_packed[mu * (mu + 1u) / 2u + mu] = density[mu * nbf + mu];
  }
  std::vector<double> q(metric_rank, 0.0);
  tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit.data(), d_packed.data(), q.data(),
                   1.0, 0.0);
  tensor::cpu_gemv('N', naux, metric_rank, metric_inv_sqrt.data(), q.data(), coeffs_out.data(), 1.0,
                   0.0);
  return true;
}

bool evaluate_periodic_ion_ewald_derivatives(const core::PeriodicCell& cell,
                                             const std::vector<core::Atom>& atoms,
                                             double eta_override, double tolerance,
                                             std::vector<double>* grad_out,
                                             std::array<double, 9>* strain_grad_out,
                                             std::string& error) {
  const std::size_t nat = atoms.size();
  if (nat == 0u) {
    error = "periodic ion Ewald derivatives require at least one atom";
    return false;
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;

  const double eta = (eta_override > 0.0 && std::isfinite(eta_override))
                         ? eta_override
                         : select_default_ewald_eta(cell);
  const double vol = cell.volume();
  const double tol = std::clamp(tolerance, 1.0e-15, 1.0e-8);

  double max_z = 0.0;
  double sum_z = 0.0;
  for (const auto& atom : atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
  }
  const double z2_scale = std::max(1.0, max_z * max_z);

  const double dir_cut = search_erfc_cutoff(eta, tol / z2_scale, 1u);
  const double rec_cut = search_recip_ewald_cutoff(eta, vol, tol / z2_scale, 1u);

  std::vector<core::LatticeTranslation> dtrans;
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_direct_translations(cell, dir_cut, dtrans, error)) return false;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const double tr_break_sq = (dir_cut + half_diag) * (dir_cut + half_diag);
  const double two_eta_over_sqrtpi = 2.0 * eta / kSqrtPi;

  // 1. Direct-space pair gradient and virial stress.
  // For forces, i == j vanishes by inversion symmetry; for strain, i == j with T != 0 contributes.
  for (std::size_t i = 0; i < nat; ++i) {
    const double zi = static_cast<double>(atoms[i].ionic_charge());
    const std::size_t j_end = (strain_grad_out != nullptr) ? (i + 1u) : i;
    for (std::size_t j = 0; j < j_end; ++j) {
      const double zj = static_cast<double>(atoms[j].ionic_charge());
      const double zij = zi * zj;
      const double pair_fac = (i == j) ? 0.5 : 1.0;
      const auto base = min_image_displacement(cell, atoms[i].position, atoms[j].position);
      double gx = 0.0, gy = 0.0, gz = 0.0;
      for (const auto& tr : dtrans) {
        if (tr.norm_squared > tr_break_sq) break;
        const double dx = base[0] + tr.vector[0];
        const double dy = base[1] + tr.vector[1];
        const double dz = base[2] + tr.vector[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = std::sqrt(r2);
        if (r < kZeroDistEps || r > dir_cut) continue;
        const double f =
            -(std::erfc(eta * r) / r + two_eta_over_sqrtpi * std::exp(-eta * eta * r2)) / r2;
        if (grad_out != nullptr && i != j) {
          gx += f * dx;
          gy += f * dy;
          gz += f * dz;
        }
        if (strain_grad_out != nullptr) {
          const double w = pair_fac * zij * f;
          const double d[3]{dx, dy, dz};
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += w * d[a] * d[b];
            }
          }
        }
      }
      if (grad_out != nullptr && i != j) {
        (*grad_out)[3u * i] += zij * gx;
        (*grad_out)[3u * i + 1u] += zij * gy;
        (*grad_out)[3u * i + 2u] += zij * gz;
        (*grad_out)[3u * j] -= zij * gx;
        (*grad_out)[3u * j + 1u] -= zij * gy;
        (*grad_out)[3u * j + 2u] -= zij * gz;
      }
    }
  }

  // 2. Reciprocal-space gradient and strain derivative (half-sphere G > 0).
  const double inv_4eta2 = 0.25 / (eta * eta);
  for (const auto& gv : gvecs) {
    double s_re = 0.0;
    double s_im = 0.0;
    for (const auto& atom : atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im += z * std::sin(gr);
    }
    const double exp_g = std::exp(-gv.norm_squared * inv_4eta2) / gv.norm_squared;
    if (grad_out != nullptr) {
      const double coeff = (8.0 * kPi / vol) * exp_g;
      for (std::size_t i = 0; i < nat; ++i) {
        const double z = static_cast<double>(atoms[i].ionic_charge());
        const double gr = gv.vector[0] * atoms[i].position[0] +
                          gv.vector[1] * atoms[i].position[1] + gv.vector[2] * atoms[i].position[2];
        const double fac = coeff * z * (-s_re * std::sin(gr) + s_im * std::cos(gr));
        (*grad_out)[3u * i] += fac * gv.vector[0];
        (*grad_out)[3u * i + 1u] += fac * gv.vector[1];
        (*grad_out)[3u * i + 2u] += fac * gv.vector[2];
      }
    }
    if (strain_grad_out != nullptr) {
      // Half-sphere E_LR = (4*pi/V) * exp(-G^2/(4*eta^2))/G^2 * |S(G)|^2;
      // G.R_I is strain-invariant so only V and G^2 differentiate.
      const double e_g = (4.0 * kPi / vol) * exp_g * (s_re * s_re + s_im * s_im);
      const double k_g = 2.0 * (1.0 / gv.norm_squared + inv_4eta2);
      for (int a = 0; a < 3; ++a) {
        (*strain_grad_out)[static_cast<std::size_t>(3 * a + a)] -= e_g;
        for (int b = 0; b < 3; ++b) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] +=
              e_g * k_g * gv.vector[a] * gv.vector[b];
        }
      }
    }
  }

  // 3. G = 0 neutralizing background -pi/(2 V eta^2) (sum Z)^2 strain derivative.
  if (strain_grad_out != nullptr) {
    const double bg_strain = (kPi / (2.0 * vol * eta * eta)) * sum_z * sum_z;
    (*strain_grad_out)[0] += bg_strain;
    (*strain_grad_out)[4] += bg_strain;
    (*strain_grad_out)[8] += bg_strain;
  }
  return true;
}

bool evaluate_periodic_ion_ewald_gradient(const core::PeriodicCell& cell,
                                          const std::vector<core::Atom>& atoms, double eta_override,
                                          double tolerance, std::vector<double>& grad_out,
                                          std::string& error) {
  return evaluate_periodic_ion_ewald_derivatives(cell, atoms, eta_override, tolerance, &grad_out,
                                                 nullptr, error);
}

namespace {

inline double hermite_deriv_a(const Hermite1D& e, unsigned i, unsigned j, unsigned t,
                              double alpha) noexcept {
  double val = 2.0 * alpha * e.at(i + 1u, j, t);
  if (i > 0u) val -= static_cast<double>(i) * e.at(i - 1u, j, t);
  return val;
}

inline double hermite_deriv_b(const Hermite1D& e, unsigned i, unsigned j, unsigned t,
                              double beta) noexcept {
  double val = 2.0 * beta * e.at(i, j + 1u, t);
  if (j > 0u) val -= static_cast<double>(j) * e.at(i, j - 1u, t);
  return val;
}

inline void hermite_fourier_1d_deriv_a(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                                       double g, double& re, double& im) noexcept {
  double re_p = 0.0, im_p = 0.0;
  hermite_fourier_1d(e, i + 1u, j, g, re_p, im_p);
  re = 2.0 * alpha * re_p;
  im = 2.0 * alpha * im_p;
  if (i > 0u) {
    double re_m = 0.0, im_m = 0.0;
    hermite_fourier_1d(e, i - 1u, j, g, re_m, im_m);
    re -= static_cast<double>(i) * re_m;
    im -= static_cast<double>(i) * im_m;
  }
}

/** Exact derivative d/dg of sum_{t=0}^{i+j} E_t^{ij} (i*g)^t = sum_{t=1}^{i+j} t E_t^{ij} i^t
 * g^{t-1}. */
inline void hermite_fourier_1d_deriv_g(const Hermite1D& e, unsigned i, unsigned j, double g,
                                       double& re, double& im) noexcept {
  re = 0.0;
  im = 0.0;
  const unsigned tmax = i + j;
  double g_pow = 1.0;
  for (unsigned t = 1u; t <= tmax; ++t) {
    const double coeff = static_cast<double>(t) * e.at(i, j, t) * g_pow;
    switch (t & 3u) {
      case 0u:
        re += coeff;
        break;
      case 1u:
        im += coeff;
        break;
      case 2u:
        re -= coeff;
        break;
      case 3u:
        im -= coeff;
        break;
    }
    g_pow *= g;
  }
}

/** Transform a symmetric AO matrix block M[sha, shb] into Cartesian primitive block
 * M_cart[na_cart x nb_cart] = cart_to_ao_a^T * M_block * cart_to_ao_b, multiplied by
 * `pair_scale` (1.0 if si == sj else 2.0). */
void transform_ao_block_to_cart(const ShellBasisInfo& sha, const ShellBasisInfo& shb,
                                const std::vector<double>& ao_mat, std::size_t nbf,
                                double pair_scale, std::vector<double>& cart_out) {
  const std::size_t na_cart = sha.cart_components.size();
  const std::size_t nb_cart = shb.cart_components.size();
  cart_out.assign(na_cart * nb_cart, 0.0);
  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
    const std::size_t mu = sha.ao_begin + aa;
    for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
      const std::size_t nu = shb.ao_begin + ab;
      const double dm = pair_scale * ao_mat[mu * nbf + nu];
      if (dm == 0.0) continue;
      for (std::size_t ca = 0; ca < na_cart; ++ca) {
        const double wa = sha.cart_to_ao[aa * na_cart + ca];
        if (wa == 0.0) continue;
        const double w_dm = wa * dm;
        double* dst = cart_out.data() + ca * nb_cart;
        for (std::size_t cb = 0; cb < nb_cart; ++cb) {
          const double wb = shb.cart_to_ao[ab * nb_cart + cb];
          if (wb != 0.0) dst[cb] += w_dm * wb;
        }
      }
    }
  }
}

struct KPointMatrixView {
  const std::vector<core::PeriodicKPoint>* kpoints{nullptr};
  const std::vector<std::vector<std::complex<double>>>* matrices{nullptr};
};

/** Precompute per-k-point real and imaginary Cartesian shell-pair blocks so
 * the effective real-space density block at lattice shift n_true = n_b0 + tr.shift
 * is a fast weighted cos/sin combination across k-points:
 *   D_eff(n_true) = sum_m w_m (cos(2*pi k_m.n_true) Re D(k_m) + sin(2*pi k_m.n_true) Im D(k_m)). */
void precompute_kpoint_cart_blocks(const ShellBasisInfo& sha, const ShellBasisInfo& shb,
                                   const KPointMatrixView& view, std::size_t nbf, double pair_scale,
                                   std::vector<double>& cart_re_k, std::vector<double>& cart_im_k) {
  const std::size_t nk = view.kpoints->size();
  const std::size_t na_cart = sha.cart_components.size();
  const std::size_t nb_cart = shb.cart_components.size();
  const std::size_t nblock = na_cart * nb_cart;
  cart_re_k.assign(nk * nblock, 0.0);
  cart_im_k.assign(nk * nblock, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    const double wk = (*view.kpoints)[m].weight * pair_scale;
    const auto& mat = (*view.matrices)[m];
    double* dst_re = cart_re_k.data() + m * nblock;
    double* dst_im = cart_im_k.data() + m * nblock;
    for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
      const std::size_t mu = sha.ao_begin + aa;
      for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
        const std::size_t nu = shb.ao_begin + ab;
        const auto val = mat[mu * nbf + nu];
        const double dr = wk * val.real();
        const double di = wk * val.imag();
        if (dr == 0.0 && di == 0.0) continue;
        for (std::size_t ca = 0; ca < na_cart; ++ca) {
          const double wa = sha.cart_to_ao[aa * na_cart + ca];
          if (wa == 0.0) continue;
          const double wr = wa * dr;
          const double wi = wa * di;
          double* row_re = dst_re + ca * nb_cart;
          double* row_im = dst_im + ca * nb_cart;
          for (std::size_t cb = 0; cb < nb_cart; ++cb) {
            const double wb = shb.cart_to_ao[ab * nb_cart + cb];
            if (wb != 0.0) {
              row_re[cb] += wr * wb;
              row_im[cb] += wi * wb;
            }
          }
        }
      }
    }
  }
}

inline void eval_kpoint_cart_block_for_shift(const std::vector<core::PeriodicKPoint>& kpoints,
                                             const std::array<double, 3>& n_b0,
                                             const std::array<std::int32_t, 3>& tr_shift,
                                             const std::vector<double>& cart_re_k,
                                             const std::vector<double>& cart_im_k,
                                             std::size_t nblock, std::vector<double>& cart_out) {
  cart_out.assign(nblock, 0.0);
  const std::size_t nk = kpoints.size();
  for (std::size_t m = 0; m < nk; ++m) {
    double ck = 1.0;
    double sk = 0.0;
    bloch_phase_from_shifts(kpoints[m].fractional, n_b0, tr_shift, ck, sk);
    const double* src_re = cart_re_k.data() + m * nblock;
    const double* src_im = cart_im_k.data() + m * nblock;
    for (std::size_t c = 0; c < nblock; ++c) {
      cart_out[c] += ck * src_re[c] + sk * src_im[c];
    }
  }
}

/** Accumulate orbital-center nuclear gradients and/or strain derivatives of
 * Re[ sum_{G>0} W(G) * rho(G) ] (holding W(G) and exp(i G.P) fixed for strain),
 * and simultaneously compute total density FT rho(G) if requested. */
bool accumulate_ft_ao_orbital_derivatives(
    const core::PeriodicCell& cell, const std::vector<ShellBasisInfo>& shells, std::size_t nbf,
    const std::vector<double>& density, const std::vector<core::ReciprocalVector>& gvecs,
    const std::vector<double>& w_re, const std::vector<double>& w_im, double tolerance,
    std::vector<double>* grad_out, std::array<double, 9>* strain_out,
    std::vector<double>* total_rho_re, std::vector<double>* total_rho_im, std::string& error,
    const KPointMatrixView* k_density = nullptr) {
  const std::size_t ng = gvecs.size();
  if (total_rho_re != nullptr) total_rho_re->assign(ng, 0.0);
  if (total_rho_im != nullptr) total_rho_im->assign(ng, 0.0);
  if (ng == 0u || shells.empty()) return true;

  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& s : shells) min_exp = std::min(min_exp, s.min_exponent);
  const double log_tol = std::max(1.0, -std::log(std::max(tolerance, 1.0e-15)) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));

  std::vector<core::LatticeTranslation> trans;
  if (!collect_direct_translations(cell, max_pair_r, trans, error)) return false;
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  std::vector<double> gx(ng), gy(ng), gz(ng), g2(ng);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    gx[ig] = gvecs[ig].vector[0];
    gy[ig] = gvecs[ig].vector[1];
    gz[ig] = gvecs[ig].vector[2];
    g2[ig] = gvecs[ig].norm_squared;
  }

  struct PairTask {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<PairTask> tasks;
  tasks.reserve(shells.size() * (shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) tasks.push_back({si, sj});
  }

  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks.size()));
  std::vector<std::vector<double>> tls_grad;
  if (grad_out != nullptr) {
    tls_grad.assign(nthreads, std::vector<double>(grad_out->size(), 0.0));
  }
  std::vector<std::array<double, 9>> tls_strain(nthreads, std::array<double, 9>{});
  std::vector<std::vector<double>> tls_rho_re(nthreads);
  std::vector<std::vector<double>> tls_rho_im(nthreads);
  if (total_rho_re != nullptr) {
    for (unsigned t = 0; t < nthreads; ++t) {
      tls_rho_re[t].assign(ng, 0.0);
      tls_rho_im[t].assign(ng, 0.0);
    }
  }

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_out != nullptr);

  detail::run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned nt) {
    double* lg = need_grad ? tls_grad[tid].data() : nullptr;
    auto& ls = tls_strain[tid];
    double* lr_re = (total_rho_re != nullptr) ? tls_rho_re[tid].data() : nullptr;
    double* lr_im = (total_rho_im != nullptr) ? tls_rho_im[tid].data() : nullptr;
    std::vector<double> d_cart, d_cart_re_k, d_cart_im_k;

    for (std::size_t idx = tid; idx < tasks.size(); idx += nt) {
      const std::size_t si = tasks[idx].si;
      const std::size_t sj = tasks[idx].sj;
      const auto& sha = shells[si];
      const auto& shb = shells[sj];
      const std::size_t na_cart = sha.cart_components.size();
      const std::size_t nb_cart = shb.cart_components.size();
      const double pair_scale = (si == sj) ? 1.0 : 2.0;

      if (k_density != nullptr) {
        precompute_kpoint_cart_blocks(sha, shb, *k_density, nbf, pair_scale, d_cart_re_k,
                                      d_cart_im_k);
      } else {
        transform_ao_block_to_cart(sha, shb, density, nbf, pair_scale, d_cart);
      }

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut = std::sqrt(log_tol / std::max(pair_alpha_eff, 1.0e-8));
      const double pair_rcut_sq = pair_rcut * pair_rcut;
      const double tr_break_sq = (pair_rcut + half_diag) * (pair_rcut + half_diag);

      double ga[3]{0.0, 0.0, 0.0};
      double gb[3]{0.0, 0.0, 0.0};

      for (const auto& tr : trans) {
        if (tr.norm_squared > tr_break_sq) break;
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;
        if (k_density != nullptr) {
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_b0, tr.shift, d_cart_re_k,
                                           d_cart_im_k, na_cart * nb_cart, d_cart);
        }
        const double d_vec[3]{dx, dy, dz};

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;

            const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
            const double inv_4p = 0.25 / p;
            const double inv_2p = 0.5 / p;
            const double alpha_over_p = pa.exponent / p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            for (std::size_t ig = 0; ig < ng; ++ig) {
              const double g_decay = std::exp(-g2[ig] * inv_4p);
              if (g_decay < 1.0e-18) continue;
              const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
              const double scale = pre * g_decay;
              const double cgp = scale * std::cos(gp);
              const double sgp = scale * std::sin(gp);

              double r_re = 0.0, r_im = 0.0;
              double dax_re = 0.0, dax_im = 0.0;
              double day_re = 0.0, day_im = 0.0;
              double daz_re = 0.0, daz_im = 0.0;
              double dgx_re = 0.0, dgx_im = 0.0;
              double dgy_re = 0.0, dgy_im = 0.0;
              double dgz_re = 0.0, dgz_im = 0.0;

              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double dm = d_cart[ca * nb_cart + cb];
                  if (dm == 0.0) continue;
                  const auto& lb = shb.cart_components[cb];
                  double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                  hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                  hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                  hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);

                  double dfx_r, dfx_i, dfy_r, dfy_i, dfz_r, dfz_i;
                  hermite_fourier_1d_deriv_a(ex, la[0], lb[0], pa.exponent, gx[ig], dfx_r, dfx_i);
                  hermite_fourier_1d_deriv_a(ey, la[1], lb[1], pa.exponent, gy[ig], dfy_r, dfy_i);
                  hermite_fourier_1d_deriv_a(ez, la[2], lb[2], pa.exponent, gz[ig], dfz_r, dfz_i);

                  auto mul3 = [&](double xr, double xi, double yr, double yi, double zr, double zi,
                                  double& out_r, double& out_i) {
                    const double xyr = xr * yr - xi * yi;
                    const double xyi = xr * yi + xi * yr;
                    out_r = xyr * zr - xyi * zi;
                    out_i = xyr * zi + xyi * zr;
                  };
                  double tr_r, tr_i;
                  mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
                  r_re += dm * tr_r;
                  r_im += dm * tr_i;

                  mul3(dfx_r, dfx_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
                  dax_re += dm * tr_r;
                  dax_im += dm * tr_i;

                  mul3(fx_r, fx_i, dfy_r, dfy_i, fz_r, fz_i, tr_r, tr_i);
                  day_re += dm * tr_r;
                  day_im += dm * tr_i;

                  mul3(fx_r, fx_i, fy_r, fy_i, dfz_r, dfz_i, tr_r, tr_i);
                  daz_re += dm * tr_r;
                  daz_im += dm * tr_i;

                  if (need_strain && (la[0] + lb[0] + la[1] + lb[1] + la[2] + lb[2] > 0u)) {
                    double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
                    hermite_fourier_1d_deriv_g(ex, la[0], lb[0], gx[ig], dgx1_r, dgx1_i);
                    hermite_fourier_1d_deriv_g(ey, la[1], lb[1], gy[ig], dgy1_r, dgy1_i);
                    hermite_fourier_1d_deriv_g(ez, la[2], lb[2], gz[ig], dgz1_r, dgz1_i);

                    mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
                    dgx_re += dm * tr_r;
                    dgx_im += dm * tr_i;

                    mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, tr_r, tr_i);
                    dgy_re += dm * tr_r;
                    dgy_im += dm * tr_i;

                    mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, tr_r, tr_i);
                    dgz_re += dm * tr_r;
                    dgz_im += dm * tr_i;
                  }
                }
              }

              // Multiply by exp(i G . P) * pre * g_decay.
              const double rho_r = r_re * cgp - r_im * sgp;
              const double rho_i = r_re * sgp + r_im * cgp;
              if (lr_re != nullptr) {
                lr_re[ig] += rho_r;
                lr_im[ig] += rho_i;
              }
              const double gx_a_r = dax_re * cgp - dax_im * sgp;
              const double gx_a_i = dax_re * sgp + dax_im * cgp;
              const double gy_a_r = day_re * cgp - day_im * sgp;
              const double gy_a_i = day_re * sgp + day_im * cgp;
              const double gz_a_r = daz_re * cgp - daz_im * sgp;
              const double gz_a_i = daz_re * sgp + daz_im * cgp;

              const double wr = w_re[ig];
              const double wi = w_im[ig];
              const double da_val[3]{wr * gx_a_r - wi * gx_a_i, wr * gy_a_r - wi * gy_a_i,
                                     wr * gz_a_r - wi * gz_a_i};
              const double sum_val_fac = wr * (-rho_i) - wi * rho_r;

              if (need_grad) {
                ga[0] += da_val[0];
                ga[1] += da_val[1];
                ga[2] += da_val[2];
                gb[0] += gx[ig] * sum_val_fac - da_val[0];
                gb[1] += gy[ig] * sum_val_fac - da_val[1];
                gb[2] += gz[ig] * sum_val_fac - da_val[2];
              }
              if (need_strain) {
                const double g_vec[3]{gx[ig], gy[ig], gz[ig]};
                const double w_rho = wr * rho_r - wi * rho_i;
                const double dg_r[3]{dgx_re * cgp - dgx_im * sgp, dgy_re * cgp - dgy_im * sgp,
                                     dgz_re * cgp - dgz_im * sgp};
                const double dg_i[3]{dgx_re * sgp + dgx_im * cgp, dgy_re * sgp + dgy_im * cgp,
                                     dgz_re * sgp + dgz_im * cgp};
                const double w_dg[3]{wr * dg_r[0] - wi * dg_i[0], wr * dg_r[1] - wi * dg_i[1],
                                     wr * dg_r[2] - wi * dg_i[2]};
                // Holding G.P constant:
                // d_eps F = (d_A F - i G (alpha/p) F) * d^T + (G G^T)/(2p) F - G (d_G H)^T.
                for (int a = 0; a < 3; ++a) {
                  const double d_tilde_d_a = da_val[a] - alpha_over_p * g_vec[a] * sum_val_fac;
                  for (int b = 0; b < 3; ++b) {
                    ls[static_cast<std::size_t>(3 * a + b)] +=
                        d_tilde_d_a * d_vec[b] + g_vec[a] * (inv_2p * g_vec[b] * w_rho - w_dg[b]);
                  }
                }
              }
            }
          }
        }
      }

      if (need_grad) {
        lg[3u * sha.atom_index] += ga[0];
        lg[3u * sha.atom_index + 1u] += ga[1];
        lg[3u * sha.atom_index + 2u] += ga[2];
        lg[3u * shb.atom_index] += gb[0];
        lg[3u * shb.atom_index + 1u] += gb[1];
        lg[3u * shb.atom_index + 2u] += gb[2];
      }
    }
  });

  for (unsigned t = 0; t < nthreads; ++t) {
    if (need_grad) {
      for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_grad[t][k];
    }
    if (need_strain) {
      for (std::size_t k = 0; k < 9u; ++k) (*strain_out)[k] += tls_strain[t][k];
    }
    if (total_rho_re != nullptr) {
      for (std::size_t ig = 0; ig < ng; ++ig) {
        (*total_rho_re)[ig] += tls_rho_re[t][ig];
        (*total_rho_im)[ig] += tls_rho_im[t][ig];
      }
    }
  }
  return true;
}

}  // namespace

bool evaluate_periodic_one_electron_derivatives_impl(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<double>& density, const std::vector<double>& energy_weighted_density,
    const KPointMatrixView* k_density, const KPointMatrixView* k_wmat,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  std::size_t nbf = 0;
  const auto shells = prepare_shell_info(orbital_system, nbf);
  const std::size_t nat = orbital_system.atoms.size();
  if (nbf == 0u || nat == 0u) {
    error = "periodic one-electron derivatives require non-empty atoms and AO basis";
    return false;
  }
  if (k_density == nullptr) {
    if (density.size() != nbf * nbf || energy_weighted_density.size() != nbf * nbf) {
      error = "periodic one-electron derivatives density matrix size mismatch";
      return false;
    }
  } else {
    if (k_wmat == nullptr || k_density->kpoints == nullptr || k_density->matrices == nullptr ||
        k_wmat->matrices == nullptr || k_density->kpoints->empty() ||
        k_density->matrices->size() != k_density->kpoints->size() ||
        k_wmat->matrices->size() != k_density->kpoints->size()) {
      error = "periodic k-point one-electron derivatives density view mismatch";
      return false;
    }
    for (std::size_t m = 0; m < k_density->kpoints->size(); ++m) {
      if ((*k_density->matrices)[m].size() != nbf * nbf ||
          (*k_wmat->matrices)[m].size() != nbf * nbf) {
        error = "periodic k-point one-electron derivatives matrix size mismatch";
        return false;
      }
    }
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double eta = (options.ewald_eta_override > 0.0 && std::isfinite(options.ewald_eta_override))
                         ? options.ewald_eta_override
                         : select_default_ewald_eta(cell);
  const double vol = cell.volume();

  unsigned max_orb_l = 0u;
  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& sh : shells) {
    if (sh.l > 4u) {
      error = "periodic one-electron gradient supports shells through g (l <= 4)";
      return false;
    }
    min_exp = std::min(min_exp, sh.min_exponent);
    max_orb_l = std::max(max_orb_l, sh.l);
  }

  double max_z = 0.0;
  double sum_z = 0.0;
  for (const auto& atom : orbital_system.atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
  }
  const double bg_coeff = (kPi / (vol * eta * eta)) * sum_z;

  // Combine Pulay -W and V_nuc G=0 background +(pi/(V eta^2))(sum Z) D on dS/dR.
  std::vector<double> s_weight;
  std::vector<std::vector<std::complex<double>>> s_weight_k;
  KPointMatrixView k_sweight_view{};
  if (k_density == nullptr) {
    s_weight.assign(nbf * nbf, 0.0);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      s_weight[i] = -energy_weighted_density[i] + bg_coeff * density[i];
    }
  } else {
    const std::size_t nk = k_density->kpoints->size();
    s_weight_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      s_weight_k[m].resize(nbf * nbf);
      const auto& dk = (*k_density->matrices)[m];
      const auto& wk = (*k_wmat->matrices)[m];
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        s_weight_k[m][i] = -wk[i] + bg_coeff * dk[i];
      }
    }
    k_sweight_view = {k_density->kpoints, &s_weight_k};
  }

  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));
  std::vector<core::LatticeTranslation> pair_trans;
  if (!collect_direct_translations(cell, max_pair_r, pair_trans, error)) return false;

  const double eff_eta_sr =
      1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / std::max(2.0 * min_exp, 1.0e-6));
  const double nuc_sr_cut =
      search_erfc_cutoff(eff_eta_sr, tol / std::max(1.0, max_z), 2u * max_orb_l + 1u);
  std::vector<core::LatticeTranslation> nuc_trans;
  if (!collect_direct_translations(cell, nuc_sr_cut, nuc_trans, error)) return false;

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  // 1. Real-space S, T, and short-range V_nuc gradients (parallelized over shell pairs).
  struct PairTask {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<PairTask> tasks;
  tasks.reserve(shells.size() * (shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) tasks.push_back({si, sj});
  }
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks.size()));
  std::vector<std::vector<double>> tls_grad;
  if (need_grad) tls_grad.assign(nthreads, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_strain(nthreads, std::array<double, 9>{});
  std::vector<double> tls_tr_ds(nthreads, 0.0);
  std::atomic<bool> failed{false};
  std::mutex err_mutex;

  detail::run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned nt) {
    double* lg = need_grad ? tls_grad[tid].data() : nullptr;
    auto& ls = tls_strain[tid];
    double& l_tr_ds = tls_tr_ds[tid];
    std::vector<double> d_cart, sw_cart;
    std::vector<double> d_cart_re_k, d_cart_im_k, sw_cart_re_k, sw_cart_im_k;
    std::vector<double> r_scratch, r0, r_atom, r_tot;
    std::vector<double> r_vec_tot[3];

    for (std::size_t idx = tid; idx < tasks.size(); idx += nt) {
      if (failed.load(std::memory_order_relaxed)) return;
      const std::size_t si = tasks[idx].si;
      const std::size_t sj = tasks[idx].sj;
      const auto& sha = shells[si];
      const auto& shb = shells[sj];
      const std::size_t na_cart = sha.cart_components.size();
      const std::size_t nb_cart = shb.cart_components.size();
      const double pair_scale = (si == sj) ? 1.0 : 2.0;

      if (k_density != nullptr) {
        precompute_kpoint_cart_blocks(sha, shb, *k_density, nbf, pair_scale, d_cart_re_k,
                                      d_cart_im_k);
        precompute_kpoint_cart_blocks(sha, shb, k_sweight_view, nbf, pair_scale, sw_cart_re_k,
                                      sw_cart_im_k);
      } else {
        transform_ao_block_to_cart(sha, shb, density, nbf, pair_scale, d_cart);
        transform_ao_block_to_cart(sha, shb, s_weight, nbf, pair_scale, sw_cart);
      }

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut = std::sqrt(log_tol / std::max(pair_alpha_eff, 1.0e-8));
      const double pair_rcut_sq = pair_rcut * pair_rcut;
      const double tr_break_sq = (pair_rcut + half_diag) * (pair_rcut + half_diag);

      const unsigned lmax_grad = sha.l + shb.l + 1u;
      if (lmax_grad > kMaxRangeOrder) {
        std::lock_guard<std::mutex> lk(err_mutex);
        error = "periodic one-electron gradient angular momentum exceeds validated moment bound";
        failed.store(true, std::memory_order_relaxed);
        return;
      }
      const unsigned rdim = lmax_grad + 1u;
      const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;

      for (const auto& tr : pair_trans) {
        if (tr.norm_squared > tr_break_sq) break;
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;
        if (k_density != nullptr) {
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_b0, tr.shift, d_cart_re_k,
                                           d_cart_im_k, na_cart * nb_cart, d_cart);
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_b0, tr.shift, sw_cart_re_k,
                                           sw_cart_im_k, na_cart * nb_cart, sw_cart);
        }

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;

            const double cc = pa.coefficient * pb.coefficient;
            const double sqrt_pi_p = std::sqrt(kPi / p);
            const double ov_pre = cc * sqrt_pi_p * sqrt_pi_p * sqrt_pi_p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            auto kin_1d = [&](const Hermite1D& e, unsigned i, unsigned j) {
              double val = pb.exponent * static_cast<double>(2u * j + 1u) * e.at(i, j, 0) -
                           2.0 * pb.exponent * pb.exponent * e.at(i, j + 2u, 0);
              if (j >= 2u) val -= 0.5 * static_cast<double>(j * (j - 1u)) * e.at(i, j - 2u, 0);
              return val;
            };
            auto kin_1d_da = [&](const Hermite1D& e, unsigned i, unsigned j) {
              double val = 2.0 * pa.exponent * kin_1d(e, i + 1u, j);
              if (i > 0u) val -= static_cast<double>(i) * kin_1d(e, i - 1u, j);
              return val;
            };

            // 1a. Overlap (Pulay + background) and kinetic gradients / strain derivatives.
            // Forces skip same-atom pairs, while strain includes periodic images with d != 0.
            if (need_strain || sha.atom_index != shb.atom_index) {
              double g_st[3]{0.0, 0.0, 0.0};
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double dm = d_cart[ca * nb_cart + cb];
                  const double sw = sw_cart[ca * nb_cart + cb];
                  if (dm == 0.0 && sw == 0.0) continue;
                  const auto& lb = shb.cart_components[cb];
                  const double sx = ex.at(la[0], lb[0], 0);
                  const double sy = ey.at(la[1], lb[1], 0);
                  const double sz = ez.at(la[2], lb[2], 0);
                  if (need_strain) {
                    l_tr_ds += ov_pre * dm * sx * sy * sz;
                  }
                  const double dsx = hermite_deriv_a(ex, la[0], lb[0], 0u, pa.exponent);
                  const double dsy = hermite_deriv_a(ey, la[1], lb[1], 0u, pa.exponent);
                  const double dsz = hermite_deriv_a(ez, la[2], lb[2], 0u, pa.exponent);

                  const double tx = kin_1d(ex, la[0], lb[0]);
                  const double ty = kin_1d(ey, la[1], lb[1]);
                  const double tz = kin_1d(ez, la[2], lb[2]);
                  const double dtx = kin_1d_da(ex, la[0], lb[0]);
                  const double dty = kin_1d_da(ey, la[1], lb[1]);
                  const double dtz = kin_1d_da(ez, la[2], lb[2]);

                  g_st[0] += ov_pre * (sw * dsx * sy * sz +
                                       dm * (dtx * sy * sz + dsx * ty * sz + dsx * sy * tz));
                  g_st[1] += ov_pre * (sw * sx * dsy * sz +
                                       dm * (tx * dsy * sz + sx * dty * sz + sx * dsy * tz));
                  g_st[2] += ov_pre * (sw * sx * sy * dsz +
                                       dm * (tx * sy * dsz + sx * ty * dsz + sx * sy * dtz));
                }
              }
              if (need_grad && sha.atom_index != shb.atom_index) {
                lg[3u * sha.atom_index] += g_st[0];
                lg[3u * sha.atom_index + 1u] += g_st[1];
                lg[3u * sha.atom_index + 2u] += g_st[2];
                lg[3u * shb.atom_index] -= g_st[0];
                lg[3u * shb.atom_index + 1u] -= g_st[1];
                lg[3u * shb.atom_index + 2u] -= g_st[2];
              }
              if (need_strain) {
                const double d_vec[3]{dx, dy, dz};
                for (int a = 0; a < 3; ++a) {
                  for (int b = 0; b < 3; ++b) {
                    ls[static_cast<std::size_t>(3 * a + b)] += g_st[a] * d_vec[b];
                  }
                }
              }
            }

            // 1b. Short-range nuclear attraction gradients (Hellmann-Feynman + orbital Pulay).
            const double eff_eta = 1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / p);
            const double p_cut = search_erfc_cutoff(eff_eta, tol / std::max(1.0, max_z), lmax_grad);
            const double p_cut_sq = p_cut * p_cut;
            const double nuc_pre = cc * (2.0 * kPi / p);
            const double nuc_tr_break_sq = (p_cut + half_diag) * (p_cut + half_diag);
            const std::array<double, 3> p_center{px, py, pz};

            // Pre-contract Cartesian pair weights into Hermite tensors E_tot[t,u,v] and
            // E_da_{x,y,z}[t,u,v] (for t+u+v <= sha.l + shb.l + 1).
            const unsigned lab = sha.l + shb.l;
            const unsigned hdim = lab + 2u;
            std::vector<double> h_val(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
            std::vector<double> h_dax(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
            std::vector<double> h_day(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
            std::vector<double> h_daz(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double dm = d_cart[ca * nb_cart + cb];
                if (dm == 0.0) continue;
                const auto& lb = shb.cart_components[cb];
                const unsigned tx_m = la[0] + lb[0] + 1u;
                const unsigned ty_m = la[1] + lb[1] + 1u;
                const unsigned tz_m = la[2] + lb[2] + 1u;
                for (unsigned t = 0; t <= tx_m; ++t) {
                  const double et = ex.at(la[0], lb[0], t);
                  const double det = hermite_deriv_a(ex, la[0], lb[0], t, pa.exponent);
                  if (et == 0.0 && det == 0.0) continue;
                  for (unsigned u = 0; u <= ty_m; ++u) {
                    const double eu = ey.at(la[1], lb[1], u);
                    const double deu = hermite_deriv_a(ey, la[1], lb[1], u, pa.exponent);
                    if (eu == 0.0 && deu == 0.0) continue;
                    const std::size_t off = (static_cast<std::size_t>(t) * hdim + u) * hdim;
                    for (unsigned v = 0; v <= tz_m; ++v) {
                      const double ev = ez.at(la[2], lb[2], v);
                      const double dev = hermite_deriv_a(ez, la[2], lb[2], v, pa.exponent);
                      if (ev == 0.0 && dev == 0.0) continue;
                      const double w = dm * nuc_pre;
                      if (t <= la[0] + lb[0] && u <= la[1] + lb[1] && v <= la[2] + lb[2]) {
                        h_val[off + v] += w * et * eu * ev;
                      }
                      h_dax[off + v] += w * det * eu * ev;
                      h_day[off + v] += w * et * deu * ev;
                      h_daz[off + v] += w * et * eu * dev;
                    }
                  }
                }
              }
            }

            r_tot.assign(r_size, 0.0);
            if (need_strain) {
              for (int b = 0; b < 3; ++b) r_vec_tot[b].assign(r_size, 0.0);
            }
            bool any_tot = false;
            double sum_gc[3]{0.0, 0.0, 0.0};

            for (std::size_t atom_c = 0; atom_c < nat; ++atom_c) {
              const double z = static_cast<double>(orbital_system.atoms[atom_c].ionic_charge());
              if (z == 0.0) continue;
              const auto base_pc =
                  min_image_displacement(cell, p_center, orbital_system.atoms[atom_c].position);
              r_atom.assign(r_size, 0.0);
              bool any_c = false;
              for (const auto& ntr : nuc_trans) {
                if (ntr.norm_squared > nuc_tr_break_sq) break;
                const double rx = base_pc[0] - ntr.vector[0];
                const double ry = base_pc[1] - ntr.vector[1];
                const double rz = base_pc[2] - ntr.vector[2];
                if (rx * rx + ry * ry + rz * rz > p_cut_sq) continue;
                if (!build_sr_coulomb_r(lmax_grad, p, rx, ry, rz, eta, r_scratch, r0)) {
                  std::lock_guard<std::mutex> lk(err_mutex);
                  error = "short-range Coulomb moment failed in periodic V_nuc gradient";
                  failed.store(true, std::memory_order_relaxed);
                  return;
                }
                for (std::size_t k = 0; k < r_size; ++k) r_atom[k] += r0[k];
                if (need_strain) {
                  const double zrx = -z * rx;
                  const double zry = -z * ry;
                  const double zrz = -z * rz;
                  for (std::size_t k = 0; k < r_size; ++k) {
                    const double rv = r0[k];
                    r_vec_tot[0][k] += zrx * rv;
                    r_vec_tot[1][k] += zry * rv;
                    r_vec_tot[2][k] += zrz * rv;
                  }
                }
                any_c = true;
              }
              if (!any_c) continue;
              any_tot = true;
              for (std::size_t k = 0; k < r_size; ++k) r_tot[k] -= z * r_atom[k];

              // Hellmann-Feynman nuclear gradient on atom_c: +Z_C * sum h_val * R^0_{t+1, u, v}.
              double gc[3]{0.0, 0.0, 0.0};
              for (unsigned t = 0; t <= lab; ++t) {
                for (unsigned u = 0; u <= lab - t; ++u) {
                  const std::size_t hoff = (static_cast<std::size_t>(t) * hdim + u) * hdim;
                  for (unsigned v = 0; v <= lab - t - u; ++v) {
                    const double hv = h_val[hoff + v];
                    if (hv == 0.0) continue;
                    const double zh = z * hv;
                    gc[0] +=
                        zh * r_atom[((static_cast<std::size_t>(t + 1u) * rdim + u) * rdim) + v];
                    gc[1] +=
                        zh * r_atom[((static_cast<std::size_t>(t) * rdim + (u + 1u)) * rdim) + v];
                    gc[2] +=
                        zh * r_atom[((static_cast<std::size_t>(t) * rdim + u) * rdim) + (v + 1u)];
                  }
                }
              }
              if (need_grad) {
                lg[3u * atom_c] += gc[0];
                lg[3u * atom_c + 1u] += gc[1];
                lg[3u * atom_c + 2u] += gc[2];
              }
              sum_gc[0] += gc[0];
              sum_gc[1] += gc[1];
              sum_gc[2] += gc[2];
            }

            if (any_tot) {
              double ga[3]{0.0, 0.0, 0.0};
              for (unsigned t = 0; t <= lmax_grad; ++t) {
                for (unsigned u = 0; u <= lmax_grad - t; ++u) {
                  const std::size_t hoff = (static_cast<std::size_t>(t) * hdim + u) * hdim;
                  const std::size_t roff = (static_cast<std::size_t>(t) * rdim + u) * rdim;
                  for (unsigned v = 0; v <= lmax_grad - t - u; ++v) {
                    const double rv = r_tot[roff + v];
                    ga[0] += h_dax[hoff + v] * rv;
                    ga[1] += h_day[hoff + v] * rv;
                    ga[2] += h_daz[hoff + v] * rv;
                  }
                }
              }
              if (need_grad) {
                // Translational invariance: d_A + d_B + sum_C d_{R_C} = 0 -> d_B = -d_A - sum_C
                // d_{R_C}.
                lg[3u * sha.atom_index] += ga[0];
                lg[3u * sha.atom_index + 1u] += ga[1];
                lg[3u * sha.atom_index + 2u] += ga[2];
                lg[3u * shb.atom_index] -= ga[0] + sum_gc[0];
                lg[3u * shb.atom_index + 1u] -= ga[1] + sum_gc[1];
                lg[3u * shb.atom_index + 2u] -= ga[2] + sum_gc[2];
              }
              if (need_strain) {
                // d_eps V_sr = (d_A + (alpha/p) sum_C d_C) * d^T + sum_{C,S} (-Z_C * r_PC) *
                // dR/dr_PC.
                const double alpha_over_p = pa.exponent / p;
                const double d_vec[3]{dx, dy, dz};
                for (int a = 0; a < 3; ++a) {
                  const double d_rel_a = ga[a] + alpha_over_p * sum_gc[a];
                  for (int b = 0; b < 3; ++b) {
                    ls[static_cast<std::size_t>(3 * a + b)] += d_rel_a * d_vec[b];
                  }
                }
                for (unsigned t = 0; t <= lab; ++t) {
                  for (unsigned u = 0; u <= lab - t; ++u) {
                    const std::size_t hoff = (static_cast<std::size_t>(t) * hdim + u) * hdim;
                    for (unsigned v = 0; v <= lab - t - u; ++v) {
                      const double hv = h_val[hoff + v];
                      if (hv == 0.0) continue;
                      const std::size_t ix =
                          ((static_cast<std::size_t>(t + 1u) * rdim + u) * rdim) + v;
                      const std::size_t iy =
                          ((static_cast<std::size_t>(t) * rdim + (u + 1u)) * rdim) + v;
                      const std::size_t iz =
                          ((static_cast<std::size_t>(t) * rdim + u) * rdim) + (v + 1u);
                      for (int b = 0; b < 3; ++b) {
                        ls[static_cast<std::size_t>(0 * 3 + b)] += hv * r_vec_tot[b][ix];
                        ls[static_cast<std::size_t>(1 * 3 + b)] += hv * r_vec_tot[b][iy];
                        ls[static_cast<std::size_t>(2 * 3 + b)] += hv * r_vec_tot[b][iz];
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  if (failed.load(std::memory_order_relaxed)) return false;

  double tr_ds = 0.0;
  for (unsigned t = 0; t < nthreads; ++t) {
    if (need_grad) {
      for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_grad[t][k];
    }
    if (need_strain) {
      for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_strain[t][k];
      tr_ds += tls_tr_ds[t];
    }
  }
  if (need_strain) {
    // Volume derivative of V_nuc G=0 background +(pi/(V eta^2))(sum Z) Tr(D S).
    const double bg_vol = -bg_coeff * tr_ds;
    (*strain_grad_out)[0] += bg_vol;
    (*strain_grad_out)[4] += bg_vol;
    (*strain_grad_out)[8] += bg_vol;
  }

  // 2. Long-range reciprocal-space V_nuc gradient and strain derivative.
  const double rec_cut =
      search_recip_ewald_cutoff(eta, vol, tol / std::max(1.0, max_z), 2u * max_orb_l + 1u);
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;
  const std::size_t ng = gvecs.size();
  const double inv_4eta2 = 0.25 / (eta * eta);

  std::vector<double> nuc_w_re(ng, 0.0);
  std::vector<double> nuc_w_im(ng, 0.0);
  std::vector<double> nuc_coeff(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const auto& gv = gvecs[ig];
    double s_re = 0.0, s_im = 0.0;
    for (const auto& atom : orbital_system.atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im -= z * std::sin(gr);
    }
    const double coeff =
        -2.0 * (4.0 * kPi / vol) * std::exp(-gv.norm_squared * inv_4eta2) / gv.norm_squared;
    nuc_coeff[ig] = coeff;
    nuc_w_re[ig] = coeff * s_re;
    nuc_w_im[ig] = coeff * s_im;
  }

  std::vector<double> rho_re, rho_im;
  if (!accumulate_ft_ao_orbital_derivatives(cell, shells, nbf, density, gvecs, nuc_w_re, nuc_w_im,
                                            tol, grad_out, strain_grad_out, &rho_re, &rho_im, error,
                                            k_density)) {
    return false;
  }

  // Hellmann-Feynman reciprocal nuclear gradient and kernel/volume strain derivative.
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const auto& gv = gvecs[ig];
    const double rr = rho_re[ig];
    const double ri = rho_im[ig];
    if (need_grad) {
      const double c = nuc_coeff[ig];
      for (std::size_t atom_c = 0; atom_c < nat; ++atom_c) {
        const double z = static_cast<double>(orbital_system.atoms[atom_c].ionic_charge());
        const double gr = gv.vector[0] * orbital_system.atoms[atom_c].position[0] +
                          gv.vector[1] * orbital_system.atoms[atom_c].position[1] +
                          gv.vector[2] * orbital_system.atoms[atom_c].position[2];
        const double fac = c * z * (-std::sin(gr) * rr + std::cos(gr) * ri);
        (*grad_out)[3u * atom_c] += fac * gv.vector[0];
        (*grad_out)[3u * atom_c + 1u] += fac * gv.vector[1];
        (*grad_out)[3u * atom_c + 2u] += fac * gv.vector[2];
      }
    }
    if (need_strain) {
      // Kernel/volume derivative of coeff(G) * Re[S_nuc(G) * rho(G)].
      const double e_g = nuc_w_re[ig] * rr - nuc_w_im[ig] * ri;
      const double k_g = 2.0 * (1.0 / gv.norm_squared + inv_4eta2);
      for (int a = 0; a < 3; ++a) {
        (*strain_grad_out)[static_cast<std::size_t>(3 * a + a)] -= e_g;
        for (int b = 0; b < 3; ++b) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] +=
              e_g * k_g * gv.vector[a] * gv.vector[b];
        }
      }
    }
  }
  if (k_density == nullptr) {
    if (!add_periodic_ecp_gamma_derivatives(cell, orbital_system, density,
                                            options.screening_tolerance, grad_out, strain_grad_out,
                                            error)) {
      return false;
    }
  } else {
    if (!add_periodic_ecp_kpoints_derivatives(cell, orbital_system, *k_density->kpoints,
                                              *k_density->matrices, options.screening_tolerance,
                                              grad_out, strain_grad_out, error)) {
      return false;
    }
  }
  return true;
}

bool evaluate_periodic_one_electron_gamma_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<double>& density, const std::vector<double>& energy_weighted_density,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  return evaluate_periodic_one_electron_derivatives_impl(cell, orbital_system, density,
                                                         energy_weighted_density, nullptr, nullptr,
                                                         options, grad_out, strain_grad_out, error);
}

bool evaluate_periodic_one_electron_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>& energy_weighted_densities_k,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  static const std::vector<double> kEmpty;
  const KPointMatrixView d_view{&kpoints, &densities_k};
  const KPointMatrixView w_view{&kpoints, &energy_weighted_densities_k};
  return evaluate_periodic_one_electron_derivatives_impl(cell, orbital_system, kEmpty, kEmpty,
                                                         &d_view, &w_view, options, grad_out,
                                                         strain_grad_out, error);
}

bool evaluate_periodic_one_electron_gamma_gradient(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const std::vector<double>& density, const std::vector<double>& energy_weighted_density,
    const PeriodicGaussianOptions& options, std::vector<double>& grad_out, std::string& error) {
  return evaluate_periodic_one_electron_gamma_derivatives(
      cell, orbital_system, density, energy_weighted_density, options, &grad_out, nullptr, error);
}

bool evaluate_periodic_rs_gdf_derivatives_impl(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, std::size_t df_nbf, std::size_t df_naux, double omega,
    std::size_t metric_rank, const std::vector<double>& coeffs, const std::vector<double>& density,
    const KPointMatrixView* k_density, const PeriodicGaussianOptions& options,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error) {
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  const std::size_t nat = orbital_system.atoms.size();
  if (nbf != df_nbf || naux != df_naux || nat == 0u || coeffs.size() != naux) {
    error = "periodic RS-GDF derivatives basis/system mismatch";
    return false;
  }
  if (auxiliary_system.atoms.size() != nat) {
    error = "periodic RS-GDF derivatives require matching orbital and auxiliary atom counts";
    return false;
  }
  for (std::size_t i = 0; i < nat; ++i) {
    const auto& oa = orbital_system.atoms[i];
    const auto& aa = auxiliary_system.atoms[i];
    const double dx = oa.position[0] - aa.position[0];
    const double dy = oa.position[1] - aa.position[1];
    const double dz = oa.position[2] - aa.position[2];
    if (oa.atomic_number != aa.atomic_number || (dx * dx + dy * dy + dz * dz) > 1.0e-18) {
      error =
          "periodic RS-GDF derivatives require matching orbital and auxiliary atom ordering and "
          "geometry";
      return false;
    }
  }
  for (const auto& sh : aux_shells) {
    if (sh.atom_index >= nat) {
      error = "periodic RS-GDF auxiliary shell atom index exceeds orbital atom count";
      return false;
    }
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if (grad_out == nullptr && strain_grad_out == nullptr) return true;
  if (metric_rank == 0u) return true;

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double vol = cell.volume();
  const double bg_prefactor = -kPi / (vol * omega * omega);

  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l + 1u;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l + 1u;
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  // Precompute auxiliary Cartesian weights c_cart[sp][cp_i] = sum_ap c[ao_begin+ap] * cart_to_ao.
  std::vector<std::vector<double>> aux_c_cart(aux_shells.size());
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const auto& shp = aux_shells[sp];
    const std::size_t np_cart = shp.cart_components.size();
    aux_c_cart[sp].assign(np_cart, 0.0);
    for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
      const double cp = coeffs[shp.ao_begin + ap];
      if (cp == 0.0) continue;
      for (std::size_t ci = 0; ci < np_cart; ++ci) {
        aux_c_cart[sp][ci] += cp * shp.cart_to_ao[ap * np_cart + ci];
      }
    }
  }

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  // --- 1. Reciprocal space: LR 2c + LR 3c + G=0 background dS/dR ------------
  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;
  const std::size_t ng = gvecs.size();

  std::vector<double> ft_aux_re, ft_aux_im, aux_monopoles;
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs, ft_aux_re, ft_aux_im, aux_monopoles);

  // Total fitted density FT F(G) = sum_P c_P chi_P(G) and per-atom F_I(G).
  std::vector<double> f_re(ng, 0.0), f_im(ng, 0.0);
  std::vector<double> f_atom_re(nat * ng, 0.0), f_atom_im(nat * ng, 0.0);
  double total_aux_charge = 0.0;
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const auto& shp = aux_shells[sp];
    const std::size_t atom_c = shp.atom_index;
    double* far = f_atom_re.data() + atom_c * ng;
    double* fai = f_atom_im.data() + atom_c * ng;
    for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
      const std::size_t p_idx = shp.ao_begin + ap;
      const double cp = coeffs[p_idx];
      if (cp == 0.0) continue;
      total_aux_charge += cp * aux_monopoles[p_idx];
      const double* pr = ft_aux_re.data() + p_idx * ng;
      const double* pi = ft_aux_im.data() + p_idx * ng;
      for (std::size_t ig = 0; ig < ng; ++ig) {
        const double vr = cp * pr[ig];
        const double vi = cp * pi[ig];
        f_re[ig] += vr;
        f_im[ig] += vi;
        far[ig] += vr;
        fai[ig] += vi;
      }
    }
  }

  const double inv_4w2 = 0.25 / (omega * omega);
  std::vector<double> g_weights(ng, 0.0);
  std::vector<double> w_3c_re(ng, 0.0), w_3c_im(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const double wg = 2.0 * (4.0 * kPi / vol) * std::exp(-gvecs[ig].norm_squared * inv_4w2) /
                      gvecs[ig].norm_squared;
    g_weights[ig] = wg;
    // Re[ w_G * F^*(G) * rho(G) ] -> w_re = w_G * F_re, w_im = -w_G * F_im.
    w_3c_re[ig] = wg * f_re[ig];
    w_3c_im[ig] = -wg * f_im[ig];
  }

  // 1a. Orbital-center LR 3-center gradient/strain + accumulate total density FT rho(G).
  std::vector<double> rho_re, rho_im;
  if (!accumulate_ft_ao_orbital_derivatives(cell, orb_shells, nbf, density, gvecs, w_3c_re, w_3c_im,
                                            tol, grad_out, strain_grad_out, &rho_re, &rho_im, error,
                                            k_density)) {
    return false;
  }

  // 1b. Auxiliary-center LR 3-center and LR 2-center gradients.
  if (need_grad) {
    for (std::size_t atom_c = 0; atom_c < nat; ++atom_c) {
      const double* far = f_atom_re.data() + atom_c * ng;
      const double* fai = f_atom_im.data() + atom_c * ng;
      double gx_acc = 0.0, gy_acc = 0.0, gz_acc = 0.0;
      for (std::size_t ig = 0; ig < ng; ++ig) {
        const double wg = g_weights[ig];
        // 3c aux: wg * G * (-F_{C,im} * rho_re + F_{C,re} * rho_im)
        // 2c aux: wg * G * (+F_re * F_{C,im} - F_im * F_{C,re})
        const double fac =
            wg * (fai[ig] * (f_re[ig] - rho_re[ig]) + far[ig] * (rho_im[ig] - f_im[ig]));
        gx_acc += fac * gvecs[ig].vector[0];
        gy_acc += fac * gvecs[ig].vector[1];
        gz_acc += fac * gvecs[ig].vector[2];
      }
      (*grad_out)[3u * atom_c] += gx_acc;
      (*grad_out)[3u * atom_c + 1u] += gy_acc;
      (*grad_out)[3u * atom_c + 2u] += gz_acc;
    }
  }

  // 1c. Reciprocal-space LR kernel/volume and auxiliary-FT strain derivatives.
  if (need_strain) {
    // Kernel/volume derivative of sum_{G>0} w_G * (Re[F^*(G) rho(G)] - 1/2 |F(G)|^2).
    for (std::size_t ig = 0; ig < ng; ++ig) {
      const auto& gv = gvecs[ig];
      const double e_g = g_weights[ig] * ((f_re[ig] * rho_re[ig] + f_im[ig] * rho_im[ig]) -
                                          0.5 * (f_re[ig] * f_re[ig] + f_im[ig] * f_im[ig]));
      const double k_g = 2.0 * (1.0 / gv.norm_squared + inv_4w2);
      for (int a = 0; a < 3; ++a) {
        (*strain_grad_out)[static_cast<std::size_t>(3 * a + a)] -= e_g;
        for (int b = 0; b < 3; ++b) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] +=
              e_g * k_g * gv.vector[a] * gv.vector[b];
        }
      }
    }

    // Auxiliary FT G-derivative: sum_{G>0} w_G Re[(-G_a dF/dG_b)^* (rho - F)].
    std::vector<double> df_dg_re[3];
    std::vector<double> df_dg_im[3];
    for (int b = 0; b < 3; ++b) {
      df_dg_re[b].assign(ng, 0.0);
      df_dg_im[b].assign(ng, 0.0);
    }
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      const auto& shp = aux_shells[sp];
      const std::size_t np_cart = shp.cart_components.size();
      for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
        const double a_exp = shp.primitives[ip].exponent;
        const double pre = shp.primitives[ip].coefficient * std::pow(kPi / a_exp, 1.5);
        const double inv_4a = 0.25 / a_exp;
        const double inv_2a = 0.5 / a_exp;
        const auto& ep = aux_hermites[sp][ip];
        for (std::size_t ig = 0; ig < ng; ++ig) {
          const double g_decay = std::exp(-gvecs[ig].norm_squared * inv_4a);
          if (g_decay < 1.0e-18) continue;
          const double gx_v = gvecs[ig].vector[0];
          const double gy_v = gvecs[ig].vector[1];
          const double gz_v = gvecs[ig].vector[2];
          const double ga = gx_v * shp.center[0] + gy_v * shp.center[1] + gz_v * shp.center[2];
          const double scale = pre * g_decay;
          const double cga = scale * std::cos(ga);
          const double sga = scale * std::sin(ga);

          double h_r = 0.0, h_i = 0.0;
          double dhx_r = 0.0, dhx_i = 0.0;
          double dhy_r = 0.0, dhy_i = 0.0;
          double dhz_r = 0.0, dhz_i = 0.0;
          for (std::size_t ci = 0; ci < np_cart; ++ci) {
            const double w = aux_c_cart[sp][ci];
            if (w == 0.0) continue;
            const auto& lc = shp.cart_components[ci];
            double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
            hermite_fourier_1d(ep, lc[0], 0u, gx_v, fx_r, fx_i);
            hermite_fourier_1d(ep, lc[1], 0u, gy_v, fy_r, fy_i);
            hermite_fourier_1d(ep, lc[2], 0u, gz_v, fz_r, fz_i);
            auto mul3 = [](double xr, double xi, double yr, double yi, double zr, double zi,
                           double& out_r, double& out_i) {
              const double xyr = xr * yr - xi * yi;
              const double xyi = xr * yi + xi * yr;
              out_r = xyr * zr - xyi * zi;
              out_i = xyr * zi + xyi * zr;
            };
            double tr_r, tr_i;
            mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
            h_r += w * tr_r;
            h_i += w * tr_i;
            if (lc[0] + lc[1] + lc[2] > 0u) {
              double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
              hermite_fourier_1d_deriv_g(ep, lc[0], 0u, gx_v, dgx1_r, dgx1_i);
              hermite_fourier_1d_deriv_g(ep, lc[1], 0u, gy_v, dgy1_r, dgy1_i);
              hermite_fourier_1d_deriv_g(ep, lc[2], 0u, gz_v, dgz1_r, dgz1_i);
              mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
              dhx_r += w * tr_r;
              dhx_i += w * tr_i;
              mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, tr_r, tr_i);
              dhy_r += w * tr_r;
              dhy_i += w * tr_i;
              mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, tr_r, tr_i);
              dhz_r += w * tr_r;
              dhz_i += w * tr_i;
            }
          }
          const double f0_r = h_r * cga - h_i * sga;
          const double f0_i = h_r * sga + h_i * cga;
          df_dg_re[0][ig] += (dhx_r * cga - dhx_i * sga) - inv_2a * gx_v * f0_r;
          df_dg_im[0][ig] += (dhx_r * sga + dhx_i * cga) - inv_2a * gx_v * f0_i;
          df_dg_re[1][ig] += (dhy_r * cga - dhy_i * sga) - inv_2a * gy_v * f0_r;
          df_dg_im[1][ig] += (dhy_r * sga + dhy_i * cga) - inv_2a * gy_v * f0_i;
          df_dg_re[2][ig] += (dhz_r * cga - dhz_i * sga) - inv_2a * gz_v * f0_r;
          df_dg_im[2][ig] += (dhz_r * sga + dhz_i * cga) - inv_2a * gz_v * f0_i;
        }
      }
    }
    for (std::size_t ig = 0; ig < ng; ++ig) {
      const double wg = g_weights[ig];
      const double dr_re = rho_re[ig] - f_re[ig];
      const double dr_im = rho_im[ig] - f_im[ig];
      for (int a = 0; a < 3; ++a) {
        const double mga = -wg * gvecs[ig].vector[a];
        for (int b = 0; b < 3; ++b) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] +=
              mga * (df_dg_re[b][ig] * dr_re + df_dg_im[b][ig] * dr_im);
        }
      }
    }
  }

  // --- 2. Real-space short-range 2-center metric gradient/strain -1/2 c^T dM^SR c ---
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> tasks_2c;
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const std::size_t sq_end = need_strain ? (sp + 1u) : sp;
    for (std::size_t sq = 0; sq < sq_end; ++sq) {
      if (need_strain || aux_shells[sp].atom_index != aux_shells[sq].atom_index) {
        tasks_2c.push_back({sp, sq});
      }
    }
  }
  const unsigned hw = runtime::web_threads::max_web_threads();
  std::atomic<bool> failed_df{false};
  std::mutex err_mutex_df;

  if (!tasks_2c.empty()) {
    const unsigned nthreads_2c =
        static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks_2c.size()));
    std::vector<std::vector<double>> tls_g2;
    if (need_grad) tls_g2.assign(nthreads_2c, std::vector<double>(3u * nat, 0.0));
    std::vector<std::array<double, 9>> tls_s2(nthreads_2c, std::array<double, 9>{});
    detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g2[tid].data() : nullptr;
      auto& ls = tls_s2[tid];
      std::vector<double> r_scratch, r0, r_sum;
      std::vector<double> r_vec_sum[3];
      for (std::size_t idx = tid; idx < tasks_2c.size(); idx += nt) {
        if (failed_df.load(std::memory_order_relaxed)) return;
        const std::size_t sp = tasks_2c[idx].sp;
        const std::size_t sq = tasks_2c[idx].sq;
        const auto& shp = aux_shells[sp];
        const auto& shq = aux_shells[sq];
        const std::size_t np_cart = shp.cart_components.size();
        const std::size_t nq_cart = shq.cart_components.size();
        const unsigned lmax = shp.l + shq.l + 1u;
        if (lmax > kMaxRangeOrder) {
          std::lock_guard<std::mutex> lk(err_mutex_df);
          error = "periodic RS-GDF 2-center gradient angular momentum exceeds validated bound";
          failed_df.store(true, std::memory_order_relaxed);
          return;
        }
        const unsigned rdim = lmax + 1u;
        const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
        const auto base_pq = min_image_displacement(cell, shp.center, shq.center);
        const double pair_fac = (sp == sq) ? -0.5 : -1.0;

        double gp_tot[3]{0.0, 0.0, 0.0};
        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double gp = shp.primitives[ip].exponent;
          const double cp = shp.primitives[ip].coefficient;
          const auto& ep = aux_hermites[sp][ip];
          // Contract Cartesian weights c_p into Hermite vector hp[tx, ty, tz].
          const unsigned pdim = shp.l + 1u;
          std::vector<double> hp(static_cast<std::size_t>(pdim) * pdim * pdim, 0.0);
          for (std::size_t ci = 0; ci < np_cart; ++ci) {
            const double w = aux_c_cart[sp][ci];
            if (w == 0.0) continue;
            const auto& lp = shp.cart_components[ci];
            for (unsigned tx = 0; tx <= lp[0]; ++tx) {
              const double etx = w * ep.at(lp[0], 0, tx);
              if (etx == 0.0) continue;
              for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                const double ety = etx * ep.at(lp[1], 0, ty);
                if (ety == 0.0) continue;
                for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                  hp[(static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz] +=
                      ety * ep.at(lp[2], 0, tz);
                }
              }
            }
          }

          for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
            const double gq = shq.primitives[iq].exponent;
            const double cq = shq.primitives[iq].coefficient;
            const auto& eq = aux_hermites[sq][iq];
            const unsigned qdim = shq.l + 1u;
            std::vector<double> hq(static_cast<std::size_t>(qdim) * qdim * qdim, 0.0);
            for (std::size_t cj = 0; cj < nq_cart; ++cj) {
              const double w = aux_c_cart[sq][cj];
              if (w == 0.0) continue;
              const auto& lq = shq.cart_components[cj];
              for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                const double egx = w * eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                if (egx == 0.0) continue;
                for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                  const double egy = egx * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                  if (egy == 0.0) continue;
                  for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                    hq[(static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t] +=
                        egy * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                  }
                }
              }
            }

            const double rho = (gp * gq) / (gp + gq);
            const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
            const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
            const double pcut_sq = pcut * pcut;
            const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
            const double pre =
                cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

            r_sum.assign(r_size, 0.0);
            if (need_strain) {
              for (int b = 0; b < 3; ++b) r_vec_sum[b].assign(r_size, 0.0);
            }
            bool any = false;
            for (const auto& tr : trans_2c) {
              if (tr.norm_squared > tr_break_sq) break;
              const double rx = base_pq[0] - tr.vector[0];
              const double ry = base_pq[1] - tr.vector[1];
              const double rz = base_pq[2] - tr.vector[2];
              const double r2 = rx * rx + ry * ry + rz * rz;
              if (r2 > pcut_sq) continue;
              if (r2 < kZeroDistEps * kZeroDistEps && shp.atom_index == shq.atom_index) continue;
              if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                std::lock_guard<std::mutex> lk(err_mutex_df);
                error = "short-range 2-center Coulomb moment failed in periodic RS-GDF gradient";
                failed_df.store(true, std::memory_order_relaxed);
                return;
              }
              if (need_grad && shp.atom_index != shq.atom_index) {
                for (std::size_t k = 0; k < r_size; ++k) r_sum[k] += r0[k];
              }
              if (need_strain) {
                for (std::size_t k = 0; k < r_size; ++k) {
                  const double rv = r0[k];
                  r_vec_sum[0][k] += rx * rv;
                  r_vec_sum[1][k] += ry * rv;
                  r_vec_sum[2][k] += rz * rv;
                }
              }
              any = true;
            }
            if (!any) continue;

            const double mpre = pair_fac * pre;
            const bool do_grad_pair = (need_grad && shp.atom_index != shq.atom_index);
            for (unsigned tx = 0; tx <= shp.l; ++tx) {
              for (unsigned ty = 0; ty <= shp.l - tx; ++ty) {
                for (unsigned tz = 0; tz <= shp.l - tx - ty; ++tz) {
                  const double vp = hp[(static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz];
                  if (vp == 0.0) continue;
                  const double vpre = mpre * vp;
                  for (unsigned gx_t = 0; gx_t <= shq.l; ++gx_t) {
                    for (unsigned gy_t = 0; gy_t <= shq.l - gx_t; ++gy_t) {
                      for (unsigned gz_t = 0; gz_t <= shq.l - gx_t - gy_t; ++gz_t) {
                        const double vq =
                            hq[(static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t];
                        if (vq == 0.0) continue;
                        const double w = vpre * vq;
                        const unsigned xt = tx + gx_t;
                        const unsigned yt = ty + gy_t;
                        const unsigned zt = tz + gz_t;
                        const std::size_t ix =
                            ((static_cast<std::size_t>(xt + 1u) * rdim + yt) * rdim) + zt;
                        const std::size_t iy =
                            ((static_cast<std::size_t>(xt) * rdim + (yt + 1u)) * rdim) + zt;
                        const std::size_t iz =
                            ((static_cast<std::size_t>(xt) * rdim + yt) * rdim) + (zt + 1u);
                        if (do_grad_pair) {
                          gp_tot[0] += w * r_sum[ix];
                          gp_tot[1] += w * r_sum[iy];
                          gp_tot[2] += w * r_sum[iz];
                        }
                        if (need_strain) {
                          for (int b = 0; b < 3; ++b) {
                            ls[static_cast<std::size_t>(0 * 3 + b)] += w * r_vec_sum[b][ix];
                            ls[static_cast<std::size_t>(1 * 3 + b)] += w * r_vec_sum[b][iy];
                            ls[static_cast<std::size_t>(2 * 3 + b)] += w * r_vec_sum[b][iz];
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }

        if (need_grad && shp.atom_index != shq.atom_index) {
          lg[3u * shp.atom_index] += gp_tot[0];
          lg[3u * shp.atom_index + 1u] += gp_tot[1];
          lg[3u * shp.atom_index + 2u] += gp_tot[2];
          lg[3u * shq.atom_index] -= gp_tot[0];
          lg[3u * shq.atom_index + 1u] -= gp_tot[1];
          lg[3u * shq.atom_index + 2u] -= gp_tot[2];
        }
      }
    });
    if (failed_df.load(std::memory_order_relaxed)) return false;
    for (unsigned t = 0; t < nthreads_2c; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g2[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s2[t][k];
      }
    }
  }

  // --- 3. Real-space short-range 3-center gradient + G=0 background dS/dR ----
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));
  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;

  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  // Precompute auxiliary Hermite vectors h_aux[sp][ip][gx, gy, gz] contracted with c_cart.
  std::vector<std::vector<std::vector<double>>> aux_h_contracted(aux_shells.size());
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const auto& shp = aux_shells[sp];
    const std::size_t np_cart = shp.cart_components.size();
    const unsigned pdim = shp.l + 1u;
    aux_h_contracted[sp].resize(shp.primitives.size());
    for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
      const auto& ep = aux_hermites[sp][ip];
      auto& hc = aux_h_contracted[sp][ip];
      hc.assign(static_cast<std::size_t>(pdim) * pdim * pdim, 0.0);
      for (std::size_t ci = 0; ci < np_cart; ++ci) {
        const double w = aux_c_cart[sp][ci];
        if (w == 0.0) continue;
        const auto& lp = shp.cart_components[ci];
        for (unsigned gx_t = 0; gx_t <= lp[0]; ++gx_t) {
          const double egx = w * ep.at(lp[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
          if (egx == 0.0) continue;
          for (unsigned gy_t = 0; gy_t <= lp[1]; ++gy_t) {
            const double egy = egx * ep.at(lp[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
            if (egy == 0.0) continue;
            for (unsigned gz_t = 0; gz_t <= lp[2]; ++gz_t) {
              hc[(static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim + gz_t] +=
                  egy * ep.at(lp[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
            }
          }
        }
      }
    }
  }

  struct Task3c {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<Task3c> tasks_3c;
  tasks_3c.reserve(orb_shells.size() * (orb_shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) tasks_3c.push_back({si, sj});
  }
  std::stable_sort(tasks_3c.begin(), tasks_3c.end(), [&](const Task3c& a, const Task3c& b) {
    const unsigned la = orb_shells[a.si].l + orb_shells[a.sj].l;
    const unsigned lb = orb_shells[b.si].l + orb_shells[b.sj].l;
    if (la != lb) return la > lb;
    return std::min(orb_shells[a.si].min_exponent, orb_shells[a.sj].min_exponent) <
           std::min(orb_shells[b.si].min_exponent, orb_shells[b.sj].min_exponent);
  });
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks_3c.size()));
  std::atomic<std::size_t> next_task_3c{0u};
  std::vector<std::vector<double>> tls_g3;
  if (need_grad) tls_g3.assign(nthreads_3c, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_s3(nthreads_3c, std::array<double, 9>{});
  std::vector<double> tls_tr_ds(nthreads_3c, 0.0);
  const double bg_d_scale = bg_prefactor * total_aux_charge;

  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned) {
    double* lg = need_grad ? tls_g3[tid].data() : nullptr;
    auto& ls = tls_s3[tid];
    double& l_tr_ds = tls_tr_ds[tid];
    std::vector<double> d_cart, d_cart_re_k, d_cart_im_k, r_scratch, r_sum;
    std::vector<double> r_vec_sum[3];
    std::vector<double> pcut_sq_cache, inv_eff_w2_cache, tr_c_break_sq_cache, pre_factor_cache;
    std::vector<std::uint8_t> aux_prim_nonzero;

    std::size_t total_aux_prims = 0;
    std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      aux_prim_offsets[sp] = total_aux_prims;
      total_aux_prims += aux_shells[sp].primitives.size();
    }
    aux_prim_offsets[aux_shells.size()] = total_aux_prims;
    pcut_sq_cache.resize(total_aux_prims);
    inv_eff_w2_cache.resize(total_aux_prims);
    tr_c_break_sq_cache.resize(total_aux_prims);
    pre_factor_cache.resize(total_aux_prims);
    aux_prim_nonzero.assign(total_aux_prims, 0u);
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      const std::size_t base_off = aux_prim_offsets[sp];
      for (std::size_t ip = 0; ip < aux_shells[sp].primitives.size(); ++ip) {
        double max_hc = 0.0;
        (void)core::finite_max_abs(aux_h_contracted[sp][ip], max_hc);
        // Scale by |cp| (primitive normalization grows with exponent^((l+3/2)/2) while
        // Hermite expansion entries shrink with (2*gp)^(-l)) so tight high-L auxiliary
        // primitives are never falsely skipped before cp is multiplied in.
        const double cp_abs = std::abs(aux_shells[sp].primitives[ip].coefficient);
        aux_prim_nonzero[base_off + ip] = (max_hc * cp_abs > 1.0e-22) ? 1u : 0u;
      }
    }

    for (std::size_t idx = next_task_3c.fetch_add(1u, std::memory_order_relaxed);
         idx < tasks_3c.size(); idx = next_task_3c.fetch_add(1u, std::memory_order_relaxed)) {
      if (failed_df.load(std::memory_order_relaxed)) return;
      const std::size_t si = tasks_3c[idx].si;
      const std::size_t sj = tasks_3c[idx].sj;
      const auto& sha = orb_shells[si];
      const auto& shb = orb_shells[sj];
      const std::size_t na_cart = sha.cart_components.size();
      const std::size_t nb_cart = shb.cart_components.size();
      const double pair_scale = (si == sj) ? 1.0 : 2.0;

      if (k_density != nullptr) {
        precompute_kpoint_cart_blocks(sha, shb, *k_density, nbf, pair_scale, d_cart_re_k,
                                      d_cart_im_k);
      } else {
        transform_ao_block_to_cart(sha, shb, density, nbf, pair_scale, d_cart);
      }

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);

      const unsigned lab_grad = sha.l + shb.l + 1u;
      const unsigned hdim = lab_grad + 1u;
      std::vector<double> h_dax(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
      std::vector<double> h_day(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
      std::vector<double> h_daz(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
      std::vector<double> h_dbx(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
      std::vector<double> h_dby(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);
      std::vector<double> h_dbz(static_cast<std::size_t>(hdim) * hdim * hdim, 0.0);

      for (const auto& pa : sha.primitives) {
        for (const auto& pb : shb.primitives) {
          const double p = pa.exponent + pb.exponent;
          const double mu = (pa.exponent * pb.exponent) / p;
          const double cab = pa.coefficient * pb.coefficient;
          const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu, 1.0e-12);
          const double prim_tr_b_break_sq =
              (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

          for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
            const auto& shp = aux_shells[sp];
            const std::size_t base_off = aux_prim_offsets[sp];
            for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
              if (!aux_prim_nonzero[base_off + ip]) continue;
              const double gp = shp.primitives[ip].exponent;
              const double cp = shp.primitives[ip].coefficient;
              const double rho = (p * gp) / (p + gp);
              const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
              const double pcut = search_erfc_cutoff(eff_w, tol, sha.l + shb.l + shp.l + 1u);
              pcut_sq_cache[base_off + ip] = pcut * pcut;
              inv_eff_w2_cache[base_off + ip] = 1.0 / (eff_w * eff_w);
              tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
              pre_factor_cache[base_off + ip] =
                  cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
            }
          }

          for (const auto& tr_b : orb_pair_trans) {
            if (tr_b.norm_squared > prim_tr_b_break_sq) break;
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr_b.vector[0],
                shb.center[1] + shift_b0[1] + tr_b.vector[1],
                shb.center[2] + shift_b0[2] + tr_b.vector[2],
            };
            const double dx = sha.center[0] - bpos[0];
            const double dy = sha.center[1] - bpos[1];
            const double dz = sha.center[2] - bpos[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;
            if (ab2 > prim_ab_cut_sq) continue;
            const double pair_decay_excess =
                std::max(0.0, mu * ab2 - (12.0 + 2.0 * static_cast<double>(sha.l + shb.l)));
            if (k_density != nullptr) {
              eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_b0, tr_b.shift, d_cart_re_k,
                                               d_cart_im_k, na_cart * nb_cart, d_cart);
            }

            const std::array<double, 3> p_center{
                (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
            };
            const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            // G = 0 background term: -(pi/(V omega^2)) (sum_P c_P Q_P) * Tr(D dS).
            if ((need_strain || sha.atom_index != shb.atom_index) && bg_d_scale != 0.0) {
              const double ov_pre_s = cab * std::pow(kPi / p, 1.5);
              const double ov_pre = ov_pre_s * bg_d_scale;
              double gbg[3]{0.0, 0.0, 0.0};
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double dm = d_cart[ca * nb_cart + cb];
                  if (dm == 0.0) continue;
                  const auto& lb = shb.cart_components[cb];
                  const double sx = ex.at(la[0], lb[0], 0);
                  const double sy = ey.at(la[1], lb[1], 0);
                  const double sz = ez.at(la[2], lb[2], 0);
                  if (need_strain) {
                    l_tr_ds += dm * ov_pre_s * sx * sy * sz;
                  }
                  gbg[0] +=
                      dm * ov_pre * hermite_deriv_a(ex, la[0], lb[0], 0u, pa.exponent) * sy * sz;
                  gbg[1] +=
                      dm * ov_pre * sx * hermite_deriv_a(ey, la[1], lb[1], 0u, pa.exponent) * sz;
                  gbg[2] +=
                      dm * ov_pre * sx * sy * hermite_deriv_a(ez, la[2], lb[2], 0u, pa.exponent);
                }
              }
              if (need_grad && sha.atom_index != shb.atom_index) {
                lg[3u * sha.atom_index] += gbg[0];
                lg[3u * sha.atom_index + 1u] += gbg[1];
                lg[3u * sha.atom_index + 2u] += gbg[2];
                lg[3u * shb.atom_index] -= gbg[0];
                lg[3u * shb.atom_index + 1u] -= gbg[1];
                lg[3u * shb.atom_index + 2u] -= gbg[2];
              }
              if (need_strain) {
                const double d_vec[3]{dx, dy, dz};
                for (int a = 0; a < 3; ++a) {
                  for (int b = 0; b < 3; ++b) {
                    ls[static_cast<std::size_t>(3 * a + b)] += gbg[a] * d_vec[b];
                  }
                }
              }
            }

            // Pre-contract d_cart into orbital derivative Hermite tensors h_da, h_db.
            std::fill(h_dax.begin(), h_dax.end(), 0.0);
            std::fill(h_day.begin(), h_day.end(), 0.0);
            std::fill(h_daz.begin(), h_daz.end(), 0.0);
            std::fill(h_dbx.begin(), h_dbx.end(), 0.0);
            std::fill(h_dby.begin(), h_dby.end(), 0.0);
            std::fill(h_dbz.begin(), h_dbz.end(), 0.0);
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double dm = d_cart[ca * nb_cart + cb];
                if (dm == 0.0) continue;
                const auto& lb = shb.cart_components[cb];
                const unsigned tx_m = la[0] + lb[0] + 1u;
                const unsigned ty_m = la[1] + lb[1] + 1u;
                const unsigned tz_m = la[2] + lb[2] + 1u;
                for (unsigned tx = 0; tx <= tx_m; ++tx) {
                  const double et = ex.at(la[0], lb[0], tx);
                  const double dat = hermite_deriv_a(ex, la[0], lb[0], tx, pa.exponent);
                  const double dbt = hermite_deriv_b(ex, la[0], lb[0], tx, pb.exponent);
                  if (et == 0.0 && dat == 0.0 && dbt == 0.0) continue;
                  for (unsigned ty = 0; ty <= ty_m; ++ty) {
                    const double eu = ey.at(la[1], lb[1], ty);
                    const double dau = hermite_deriv_a(ey, la[1], lb[1], ty, pa.exponent);
                    const double dbu = hermite_deriv_b(ey, la[1], lb[1], ty, pb.exponent);
                    if (eu == 0.0 && dau == 0.0 && dbu == 0.0) continue;
                    const std::size_t off = (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                    for (unsigned tz = 0; tz <= tz_m; ++tz) {
                      const double ev = ez.at(la[2], lb[2], tz);
                      const double dav = hermite_deriv_a(ez, la[2], lb[2], tz, pa.exponent);
                      const double dbv = hermite_deriv_b(ez, la[2], lb[2], tz, pb.exponent);
                      if (ev == 0.0 && dav == 0.0 && dbv == 0.0) continue;
                      h_dax[off + tz] += dm * dat * eu * ev;
                      h_day[off + tz] += dm * et * dau * ev;
                      h_daz[off + tz] += dm * et * eu * dav;
                      h_dbx[off + tz] += dm * dbt * eu * ev;
                      h_dby[off + tz] += dm * et * dbu * ev;
                      h_dbz[off + tz] += dm * et * eu * dbv;
                    }
                  }
                }
              }
            }

            const double alpha_over_p = pa.exponent / p;
            const double beta_over_p = pb.exponent / p;
            const double d_vec[3]{dx, dy, dz};
            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const bool all_same_atom =
                  (sha.atom_index == shb.atom_index && sha.atom_index == shp.atom_index);
              if (!need_strain && all_same_atom) continue;
              const unsigned lmax = lab_grad + shp.l;
              if (lmax > kMaxRangeOrder) {
                std::lock_guard<std::mutex> lk(err_mutex_df);
                error =
                    "periodic RS-GDF 3-center gradient angular momentum exceeds validated bound";
                failed_df.store(true, std::memory_order_relaxed);
                return;
              }
              const unsigned rdim = lmax + 1u;
              const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
              const unsigned pdim = shp.l + 1u;
              const auto base_pc = min_image_displacement(cell, p_center, shp.center);
              const std::size_t base_off = aux_prim_offsets[sp];

              double ga[3]{0.0, 0.0, 0.0};
              double gb[3]{0.0, 0.0, 0.0};
              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                if (!aux_prim_nonzero[base_off + ip]) continue;
                const double gp = shp.primitives[ip].exponent;
                const double rho = (p * gp) / (p + gp);
                double pcut_sq = pcut_sq_cache[base_off + ip];
                double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                if (pair_decay_excess > 0.0) {
                  pcut_sq =
                      std::max(1.0, pcut_sq - pair_decay_excess * inv_eff_w2_cache[base_off + ip]);
                  const double eff_r = std::sqrt(pcut_sq) + half_diag;
                  tr_c_break_sq = eff_r * eff_r;
                }
                const double pre = pre_factor_cache[base_off + ip];

                r_sum.assign(r_size, 0.0);
                if (need_strain) {
                  for (int b = 0; b < 3; ++b) r_vec_sum[b].assign(r_size, 0.0);
                }
                bool any = false;
                for (const auto& tr_c : trans_3c) {
                  if (tr_c.norm_squared > tr_c_break_sq) break;
                  const double rx = base_pc[0] - tr_c.vector[0];
                  const double ry = base_pc[1] - tr_c.vector[1];
                  const double rz = base_pc[2] - tr_c.vector[2];
                  if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                  if (!add_sr_coulomb_r_with_vec(lmax, rho, rx, ry, rz, omega, need_strain,
                                                 r_scratch, r_sum, r_vec_sum)) {
                    std::lock_guard<std::mutex> lk(err_mutex_df);
                    error =
                        "short-range 3-center Coulomb moment failed in periodic RS-GDF gradient";
                    failed_df.store(true, std::memory_order_relaxed);
                    return;
                  }
                  any = true;
                }
                if (!any) continue;

                const auto& hc = aux_h_contracted[sp][ip];
                for (unsigned tx = 0; tx <= lab_grad; ++tx) {
                  for (unsigned ty = 0; ty <= lab_grad - tx; ++ty) {
                    const std::size_t hoff = (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                    for (unsigned tz = 0; tz <= lab_grad - tx - ty; ++tz) {
                      const double dax = h_dax[hoff + tz];
                      const double day = h_day[hoff + tz];
                      const double daz = h_daz[hoff + tz];
                      const double dbx = h_dbx[hoff + tz];
                      const double dby = h_dby[hoff + tz];
                      const double dbz = h_dbz[hoff + tz];
                      if (dax == 0.0 && day == 0.0 && daz == 0.0 && dbx == 0.0 && dby == 0.0 &&
                          dbz == 0.0) {
                        continue;
                      }
                      double r_acc = 0.0;
                      double rv_acc[3]{0.0, 0.0, 0.0};
                      for (unsigned gx_t = 0; gx_t <= shp.l; ++gx_t) {
                        for (unsigned gy_t = 0; gy_t <= shp.l - gx_t; ++gy_t) {
                          const std::size_t roff =
                              (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                          const std::size_t coff =
                              (static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim;
                          for (unsigned gz_t = 0; gz_t <= shp.l - gx_t - gy_t; ++gz_t) {
                            const double cval = hc[coff + gz_t];
                            if (cval == 0.0) continue;
                            const std::size_t ridx = roff + tz + gz_t;
                            r_acc += cval * r_sum[ridx];
                            if (need_strain) {
                              rv_acc[0] += cval * r_vec_sum[0][ridx];
                              rv_acc[1] += cval * r_vec_sum[1][ridx];
                              rv_acc[2] += cval * r_vec_sum[2][ridx];
                            }
                          }
                        }
                      }
                      const double rv = pre * r_acc;
                      ga[0] += dax * rv;
                      ga[1] += day * rv;
                      ga[2] += daz * rv;
                      gb[0] += dbx * rv;
                      gb[1] += dby * rv;
                      gb[2] += dbz * rv;
                      if (need_strain) {
                        const double dab[3]{dax + dbx, day + dby, daz + dbz};
                        for (int a = 0; a < 3; ++a) {
                          for (int b = 0; b < 3; ++b) {
                            ls[static_cast<std::size_t>(3 * a + b)] += dab[a] * (pre * rv_acc[b]);
                          }
                        }
                      }
                    }
                  }
                }
              }

              if (need_grad && !all_same_atom) {
                // Translational invariance: d_C = -(d_A + d_B).
                lg[3u * sha.atom_index] += ga[0];
                lg[3u * sha.atom_index + 1u] += ga[1];
                lg[3u * sha.atom_index + 2u] += ga[2];
                lg[3u * shb.atom_index] += gb[0];
                lg[3u * shb.atom_index + 1u] += gb[1];
                lg[3u * shb.atom_index + 2u] += gb[2];
                lg[3u * shp.atom_index] -= ga[0] + gb[0];
                lg[3u * shp.atom_index + 1u] -= ga[1] + gb[1];
                lg[3u * shp.atom_index + 2u] -= ga[2] + gb[2];
              }
              if (need_strain) {
                // Relative orbital-pair virial: ((beta/p)*d_A - (alpha/p)*d_B) * d^T.
                for (int a = 0; a < 3; ++a) {
                  const double d_rel_a = beta_over_p * ga[a] - alpha_over_p * gb[a];
                  for (int b = 0; b < 3; ++b) {
                    ls[static_cast<std::size_t>(3 * a + b)] += d_rel_a * d_vec[b];
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  if (failed_df.load(std::memory_order_relaxed)) return false;

  double tr_ds = 0.0;
  for (unsigned t = 0; t < nthreads_3c; ++t) {
    if (need_grad) {
      for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g3[t][k];
    }
    if (need_strain) {
      for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s3[t][k];
      tr_ds += tls_tr_ds[t];
    }
  }
  if (need_strain) {
    // Volume derivatives of G=0 backgrounds:
    // 3c bg: -(pi/(V omega^2)) Q_aux Tr(D S)  -> -bg_prefactor * Q_aux * Tr(D S) * I
    // 2c bg: -1/2 * (-(pi/(V omega^2)) Q_aux^2) -> +0.5 * bg_prefactor * Q_aux^2 * I
    const double bg_vol = -bg_prefactor * total_aux_charge * tr_ds +
                          0.5 * bg_prefactor * total_aux_charge * total_aux_charge;
    (*strain_grad_out)[0] += bg_vol;
    (*strain_grad_out)[4] += bg_vol;
    (*strain_grad_out)[8] += bg_vol;
  }
  return true;
}

bool evaluate_periodic_rs_gdf_gamma_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfGamma& df,
    const std::vector<double>& density, const PeriodicGaussianOptions& options,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error) {
  std::vector<double> coeffs;
  if (!df.build_fitted_coefficients(density, coeffs, error)) return false;
  return evaluate_periodic_rs_gdf_derivatives_impl(
      cell, orbital_system, auxiliary_system, df.nbf, df.naux, df.omega, df.metric_rank, coeffs,
      density, nullptr, options, grad_out, strain_grad_out, error);
}

bool evaluate_periodic_rs_gdf_kpoints_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfKPoints& df,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  std::vector<double> coeffs;
  if (!df.build_fitted_coefficients(densities_k, coeffs, error)) return false;
  static const std::vector<double> kEmpty;
  const KPointMatrixView d_view{&df.kpoints, &densities_k};
  return evaluate_periodic_rs_gdf_derivatives_impl(
      cell, orbital_system, auxiliary_system, df.nbf, df.naux, df.omega, df.metric_rank, coeffs,
      kEmpty, &d_view, options, grad_out, strain_grad_out, error);
}

bool evaluate_periodic_rs_gdf_gamma_gradient(const core::PeriodicCell& cell,
                                             const core::System& orbital_system,
                                             const core::System& auxiliary_system,
                                             const PeriodicRsGdfGamma& df,
                                             const std::vector<double>& density,
                                             const PeriodicGaussianOptions& options,
                                             std::vector<double>& grad_out, std::string& error) {
  return evaluate_periodic_rs_gdf_gamma_derivatives(cell, orbital_system, auxiliary_system, df,
                                                    density, options, &grad_out, nullptr, error);
}

bool build_periodic_one_electron_kpoints(const core::PeriodicCell& cell,
                                         const core::System& orbital_system,
                                         const std::vector<core::PeriodicKPoint>& kpoints,
                                         const PeriodicGaussianOptions& options,
                                         PeriodicOneElectronKPoints& out, std::string& error) {
  if (kpoints.empty()) {
    error = "periodic k-point one-electron integrals require at least one k-point";
    return false;
  }
  std::size_t nbf = 0;
  const auto shells = prepare_shell_info(orbital_system, nbf);
  if (nbf == 0u || orbital_system.atoms.empty()) {
    error = "periodic one-electron integrals require non-empty atoms and AO basis";
    return false;
  }
  unsigned max_orb_l = 0u;
  double min_exp = std::numeric_limits<double>::infinity();
  for (const auto& sh : shells) {
    if (sh.l > 4u) {
      error = "periodic Gaussian integrals currently support shells through g (l <= 4)";
      return false;
    }
    min_exp = std::min(min_exp, sh.min_exponent);
    max_orb_l = std::max(max_orb_l, sh.l);
  }

  const std::size_t nk = kpoints.size();
  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  double ion_energy = 0.0;
  double eta = 0.0;
  if (!evaluate_periodic_ion_ewald(cell, orbital_system.atoms, options.ewald_eta_override, tol,
                                   ion_energy, eta, error)) {
    return false;
  }

  out = {};
  out.nbf = nbf;
  out.kpoints = kpoints;
  out.ion_ewald_energy = ion_energy;
  out.ewald_eta = eta;
  out.overlap_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  out.kinetic_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  out.nuclear_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));

  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_pair_r = std::sqrt(2.0 * log_tol / std::max(min_exp, 1.0e-6));
  std::vector<core::LatticeTranslation> pair_trans;
  if (!collect_direct_translations(cell, max_pair_r, pair_trans, error)) return false;

  double max_z = 0.0;
  double sum_z = 0.0;
  for (const auto& atom : orbital_system.atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
  }
  const double eff_eta_sr =
      1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / std::max(2.0 * min_exp, 1.0e-6));
  const double nuc_sr_cut =
      search_erfc_cutoff(eff_eta_sr, tol / std::max(1.0, max_z), 2u * max_orb_l);
  std::vector<core::LatticeTranslation> nuc_trans;
  if (!collect_direct_translations(cell, nuc_sr_cut, nuc_trans, error)) return false;

  const auto& dnorms_1e = cell.direct_norms();
  const double half_diag_1e = 0.5 * (dnorms_1e[0] + dnorms_1e[1] + dnorms_1e[2]);
  std::vector<double> cos_k(nk, 0.0);
  std::vector<double> sin_k(nk, 0.0);
  std::vector<double> r_scratch;
  std::vector<double> r0;

  // 1. Real-space S(k), T(k), and short-range V_nuc^SR(k).
  for (std::size_t si = 0; si < shells.size(); ++si) {
    const auto& sha = shells[si];
    const std::size_t na_cart = sha.cart_components.size();
    for (std::size_t sj = 0; sj <= si; ++sj) {
      const auto& shb = shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      std::vector<double> cart_s(na_cart * nb_cart, 0.0);
      std::vector<double> cart_t(na_cart * nb_cart, 0.0);
      std::vector<double> cart_v_sr(na_cart * nb_cart, 0.0);

      for (const auto& tr : pair_trans) {
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;

        std::fill(cart_s.begin(), cart_s.end(), 0.0);
        std::fill(cart_t.begin(), cart_t.end(), 0.0);
        std::fill(cart_v_sr.begin(), cart_v_sr.end(), 0.0);
        bool any_prim = false;

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu = (pa.exponent * pb.exponent) / p;
            if (mu * ab2 > log_tol + 4.0) continue;
            any_prim = true;

            const double cc = pa.coefficient * pb.coefficient;
            const double sqrt_pi_p = std::sqrt(kPi / p);
            const double ov_pre = cc * sqrt_pi_p * sqrt_pi_p * sqrt_pi_p;
            const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
            const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
            const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

            const Hermite1D ex = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l, shb.l + 2u, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            auto kin_1d = [&](const Hermite1D& e, unsigned i, unsigned j) {
              double val = pb.exponent * static_cast<double>(2u * j + 1u) * e.at(i, j, 0) -
                           2.0 * pb.exponent * pb.exponent * e.at(i, j + 2u, 0);
              if (j >= 2u) val -= 0.5 * static_cast<double>(j * (j - 1u)) * e.at(i, j - 2u, 0);
              return val;
            };

            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const auto& lb = shb.cart_components[cb];
                const double sx = ex.at(la[0], lb[0], 0);
                const double sy = ey.at(la[1], lb[1], 0);
                const double sz = ez.at(la[2], lb[2], 0);
                cart_s[ca * nb_cart + cb] += ov_pre * sx * sy * sz;

                const double tx = kin_1d(ex, la[0], lb[0]);
                const double ty = kin_1d(ey, la[1], lb[1]);
                const double tz = kin_1d(ez, la[2], lb[2]);
                cart_t[ca * nb_cart + cb] += ov_pre * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
              }
            }

            const unsigned lmax = sha.l + shb.l;
            const unsigned rdim = lmax + 1u;
            std::vector<double> r_sum(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
            const std::array<double, 3> p_center{px, py, pz};
            const double nuc_pre = -cc * (2.0 * kPi / p);
            const double eff_w_prim = 1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / p);
            const double prim_pcut =
                search_erfc_cutoff(eff_w_prim, tol / std::max(1.0, max_z), lmax);
            const double prim_pcut_sq = prim_pcut * prim_pcut;
            const double prim_tr_break_sq = (prim_pcut + half_diag_1e) * (prim_pcut + half_diag_1e);

            bool any_sr = false;
            for (const auto& atom : orbital_system.atoms) {
              const double z = static_cast<double>(atom.ionic_charge());
              if (z == 0.0) continue;
              const auto base_pc = min_image_displacement(cell, p_center, atom.position);
              for (const auto& tr_c : nuc_trans) {
                if (tr_c.norm_squared > prim_tr_break_sq) break;
                const double rx = base_pc[0] - tr_c.vector[0];
                const double ry = base_pc[1] - tr_c.vector[1];
                const double rz = base_pc[2] - tr_c.vector[2];
                if (rx * rx + ry * ry + rz * rz > prim_pcut_sq) continue;
                if (!build_sr_coulomb_r(lmax, p, rx, ry, rz, eta, r_scratch, r0)) {
                  error = "short-range nuclear moment evaluation failed in k-point periodic DFT";
                  return false;
                }
                for (std::size_t k = 0; k < r_sum.size(); ++k) r_sum[k] += z * r0[k];
                any_sr = true;
              }
            }
            if (any_sr) {
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  double v_acc = 0.0;
                  for (unsigned t = 0; t <= la[0] + lb[0]; ++t) {
                    const double et = ex.at(la[0], lb[0], t);
                    if (et == 0.0) continue;
                    for (unsigned u = 0; u <= la[1] + lb[1]; ++u) {
                      const double eu = et * ey.at(la[1], lb[1], u);
                      if (eu == 0.0) continue;
                      const std::size_t base_idx = (static_cast<std::size_t>(t) * rdim + u) * rdim;
                      for (unsigned v = 0; v <= la[2] + lb[2]; ++v) {
                        v_acc += eu * ez.at(la[2], lb[2], v) * r_sum[base_idx + v];
                      }
                    }
                  }
                  cart_v_sr[ca * nb_cart + cb] += nuc_pre * v_acc;
                }
              }
            }
          }
        }
        if (!any_prim) continue;

        for (std::size_t m = 0; m < nk; ++m) {
          bloch_phase_from_shifts(kpoints[m].fractional, n_b0, tr.shift, cos_k[m], sin_k[m]);
        }

        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            if (mu < nu) continue;
            double sv = 0.0, tv = 0.0, vv = 0.0;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                const std::size_t cidx = ca * nb_cart + cb;
                sv += w * cart_s[cidx];
                tv += w * cart_t[cidx];
                vv += w * cart_v_sr[cidx];
              }
            }
            for (std::size_t m = 0; m < nk; ++m) {
              const std::complex<double> phase{cos_k[m], sin_k[m]};
              out.overlap_k[m][mu * nbf + nu] += sv * phase;
              out.kinetic_k[m][mu * nbf + nu] += tv * phase;
              out.nuclear_k[m][mu * nbf + nu] += vv * phase;
            }
          }
        }
      }
    }
  }

  // 2. Long-range reciprocal-space nuclear attraction V_nuc^LR(k) + G=0 background.
  const double vol = cell.volume();
  const double rec_cut =
      search_recip_ewald_cutoff(eta, vol, tol / std::max(1.0, max_z), 2u * max_orb_l);
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;

  std::vector<std::vector<double>> ft_c_re, ft_c_im, ft_s_re, ft_s_im;
  if (!evaluate_ft_ao_pairs_kpoints(cell, shells, nbf, kpoints, gvecs, tol, ft_c_re, ft_c_im,
                                    ft_s_re, ft_s_im, error)) {
    return false;
  }

  const std::size_t ng = gvecs.size();
  const double inv_4eta2 = 0.25 / (eta * eta);
  std::vector<double> nuc_w_re(ng, 0.0);
  std::vector<double> nuc_w_im(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const auto& gv = gvecs[ig];
    double s_re = 0.0, s_im = 0.0;
    for (const auto& atom : orbital_system.atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im -= z * std::sin(gr);
    }
    const double coeff =
        -2.0 * (4.0 * kPi / vol) * std::exp(-gv.norm_squared * inv_4eta2) / gv.norm_squared;
    nuc_w_re[ig] = coeff * s_re;
    nuc_w_im[ig] = coeff * s_im;
  }

  const double bg_coeff = (kPi / (vol * eta * eta)) * sum_z;
  for (std::size_t m = 0; m < nk; ++m) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
        const double* cr = ft_c_re[m].data() + pair_idx * ng;
        const double* ci = ft_c_im[m].data() + pair_idx * ng;
        const double* sr = ft_s_re[m].data() + pair_idx * ng;
        const double* si = ft_s_im[m].data() + pair_idx * ng;
        double lr_re = 0.0, lr_im = 0.0;
        for (std::size_t ig = 0; ig < ng; ++ig) {
          lr_re += nuc_w_re[ig] * cr[ig] - nuc_w_im[ig] * ci[ig];
          lr_im += nuc_w_re[ig] * sr[ig] - nuc_w_im[ig] * si[ig];
        }
        auto s_val = out.overlap_k[m][mu * nbf + nu];
        auto t_val = out.kinetic_k[m][mu * nbf + nu];
        auto v_val =
            out.nuclear_k[m][mu * nbf + nu] + std::complex<double>{lr_re, lr_im} + bg_coeff * s_val;
        if (mu == nu) {
          s_val = {s_val.real(), 0.0};
          t_val = {t_val.real(), 0.0};
          v_val = {v_val.real(), 0.0};
          out.overlap_k[m][mu * nbf + mu] = s_val;
          out.kinetic_k[m][mu * nbf + mu] = t_val;
          out.nuclear_k[m][mu * nbf + mu] = v_val;
        } else {
          out.overlap_k[m][mu * nbf + nu] = s_val;
          out.overlap_k[m][nu * nbf + mu] = std::conj(s_val);
          out.kinetic_k[m][mu * nbf + nu] = t_val;
          out.kinetic_k[m][nu * nbf + mu] = std::conj(t_val);
          out.nuclear_k[m][mu * nbf + nu] = v_val;
          out.nuclear_k[m][nu * nbf + mu] = std::conj(v_val);
        }
      }
    }
  }
  if (!add_periodic_ecp_kpoints(cell, orbital_system, kpoints, options.screening_tolerance,
                                out.nuclear_k, error)) {
    return false;
  }
  return true;
}

bool PeriodicRsGdfKPoints::build_coulomb_j(
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    std::vector<std::vector<std::complex<double>>>& j_matrices_k, std::string& error) const {
  const std::size_t nk = kpoints.size();
  if (densities_k.size() != nk) {
    error = "PeriodicRsGdfKPoints::build_coulomb_j k-point count mismatch";
    return false;
  }
  j_matrices_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  if (metric_rank == 0u || nbf_pair == 0u) return true;

  std::vector<double> q(metric_rank, 0.0);
  std::vector<double> d_re(nbf_pair, 0.0);
  std::vector<double> d_im(nbf_pair, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    if (densities_k[m].size() != nbf * nbf) {
      error = "PeriodicRsGdfKPoints::build_coulomb_j density size mismatch";
      return false;
    }
    const double wk = kpoints[m].weight;
    const auto& dm = densities_k[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const auto val = dm[mu * nbf + nu];
        const std::size_t p = mu * (mu + 1u) / 2u + nu;
        d_re[p] = 2.0 * wk * val.real();
        d_im[p] = 2.0 * wk * val.imag();
      }
      const std::size_t diag = mu * (mu + 1u) / 2u + mu;
      d_re[diag] = wk * dm[mu * nbf + mu].real();
      d_im[diag] = 0.0;
    }
    tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit_re[m].data(), d_re.data(),
                     q.data(), 1.0, 1.0);
    tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit_im[m].data(), d_im.data(),
                     q.data(), 1.0, 1.0);
  }

  std::vector<double> j_re(nbf_pair, 0.0);
  std::vector<double> j_im(nbf_pair, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    tensor::cpu_gemv('N', nbf_pair, metric_rank, three_center_fit_re[m].data(), q.data(),
                     j_re.data(), 1.0, 0.0);
    tensor::cpu_gemv('N', nbf_pair, metric_rank, three_center_fit_im[m].data(), q.data(),
                     j_im.data(), 1.0, 0.0);
    auto& jm = j_matrices_k[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const std::size_t p = mu * (mu + 1u) / 2u + nu;
        const std::complex<double> val{j_re[p], j_im[p]};
        jm[mu * nbf + nu] = val;
        jm[nu * nbf + mu] = std::conj(val);
      }
      const std::size_t diag = mu * (mu + 1u) / 2u + mu;
      jm[mu * nbf + mu] = {j_re[diag], 0.0};
    }
  }
  return true;
}

bool PeriodicRsGdfKPoints::build_fitted_coefficients(
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    std::vector<double>& coeffs_out, std::string& error) const {
  const std::size_t nk = kpoints.size();
  if (densities_k.size() != nk) {
    error = "PeriodicRsGdfKPoints::build_fitted_coefficients k-point count mismatch";
    return false;
  }
  coeffs_out.assign(naux, 0.0);
  if (metric_rank == 0u || nbf_pair == 0u) return true;

  std::vector<double> q(metric_rank, 0.0);
  std::vector<double> d_re(nbf_pair, 0.0);
  std::vector<double> d_im(nbf_pair, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    if (densities_k[m].size() != nbf * nbf) {
      error = "PeriodicRsGdfKPoints::build_fitted_coefficients density size mismatch";
      return false;
    }
    const double wk = kpoints[m].weight;
    const auto& dm = densities_k[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const auto val = dm[mu * nbf + nu];
        const std::size_t p = mu * (mu + 1u) / 2u + nu;
        d_re[p] = 2.0 * wk * val.real();
        d_im[p] = 2.0 * wk * val.imag();
      }
      const std::size_t diag = mu * (mu + 1u) / 2u + mu;
      d_re[diag] = wk * dm[mu * nbf + mu].real();
      d_im[diag] = 0.0;
    }
    tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit_re[m].data(), d_re.data(),
                     q.data(), 1.0, 1.0);
    tensor::cpu_gemv('T', nbf_pair, metric_rank, three_center_fit_im[m].data(), d_im.data(),
                     q.data(), 1.0, 1.0);
  }
  tensor::cpu_gemv('N', naux, metric_rank, metric_inv_sqrt.data(), q.data(), coeffs_out.data(), 1.0,
                   0.0);
  return true;
}

bool PeriodicRsGdfKPoints::compute_q_from_fitted_coefficients(const std::vector<double>& coeffs,
                                                              std::vector<double>& q_out,
                                                              std::string& error) const {
  if (coeffs.size() != naux) {
    error = "PeriodicRsGdfKPoints::compute_q_from_fitted_coefficients coefficient size mismatch";
    return false;
  }
  q_out.assign(metric_rank, 0.0);
  if (metric_rank == 0u || naux == 0u) return true;
  // b = M * c is independent of metric eigenvector gauge; q = V_scaled^T * b maps c
  // onto this engine's metric-orthonormal basis so L(k_b) * q == B(k_b) * c exactly.
  std::vector<double> b(naux, 0.0);
  tensor::cpu_gemv('N', naux, naux, metric.data(), coeffs.data(), b.data(), 1.0, 0.0);
  tensor::cpu_gemv('T', naux, metric_rank, metric_inv_sqrt.data(), b.data(), q_out.data(), 1.0,
                   0.0);
  return true;
}

bool PeriodicRsGdfKPoints::build_coulomb_j_from_fitted_coefficients(
    const std::vector<double>& coeffs, std::vector<std::vector<std::complex<double>>>& j_matrices_k,
    std::string& error) const {
  const std::size_t nk = kpoints.size();
  j_matrices_k.assign(nk, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  if (metric_rank == 0u || nbf_pair == 0u) return true;
  std::vector<double> q;
  if (!compute_q_from_fitted_coefficients(coeffs, q, error)) return false;

  std::vector<double> j_re(nbf_pair, 0.0);
  std::vector<double> j_im(nbf_pair, 0.0);
  for (std::size_t m = 0; m < nk; ++m) {
    tensor::cpu_gemv('N', nbf_pair, metric_rank, three_center_fit_re[m].data(), q.data(),
                     j_re.data(), 1.0, 0.0);
    tensor::cpu_gemv('N', nbf_pair, metric_rank, three_center_fit_im[m].data(), q.data(),
                     j_im.data(), 1.0, 0.0);
    auto& jm = j_matrices_k[m];
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu < mu; ++nu) {
        const std::size_t p = mu * (mu + 1u) / 2u + nu;
        const std::complex<double> val{j_re[p], j_im[p]};
        jm[mu * nbf + nu] = val;
        jm[nu * nbf + mu] = std::conj(val);
      }
      const std::size_t diag = mu * (mu + 1u) / 2u + mu;
      jm[mu * nbf + mu] = {j_re[diag], 0.0};
    }
  }
  return true;
}

bool build_periodic_rs_gdf_kpoints(const core::PeriodicCell& cell,
                                   const core::System& orbital_system,
                                   const core::System& auxiliary_system,
                                   const std::vector<core::PeriodicKPoint>& kpoints,
                                   const std::vector<std::vector<std::complex<double>>>& overlap_k,
                                   const PeriodicGaussianOptions& options,
                                   PeriodicRsGdfKPoints& out, std::string& error) {
  if (kpoints.empty() || overlap_k.size() != kpoints.size()) {
    error = "periodic k-point RS-GDF requires matching k-points and overlap matrices";
    return false;
  }
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  if (nbf == 0u || naux == 0u) {
    error = "periodic RS-GDF requires non-empty orbital and auxiliary bases";
    return false;
  }
  const std::size_t nk = kpoints.size();
  for (std::size_t m = 0; m < nk; ++m) {
    if (overlap_k[m].size() != nbf * nbf) {
      error = "periodic k-point RS-GDF overlap size mismatch";
      return false;
    }
  }
  for (const auto& s : orb_shells) {
    if (s.l > 4u) {
      error = "periodic RS-GDF currently supports orbital shells through g (l <= 4)";
      return false;
    }
  }
  for (const auto& s : aux_shells) {
    if (s.l > 5u) {
      error = "periodic RS-GDF currently supports auxiliary shells through h (l <= 5)";
      return false;
    }
  }

  const std::size_t nbf_pair = nbf * (nbf + 1u) / 2u;
  const std::size_t budget = options.df_memory_budget_bytes == 0u ? (512ull * 1024ull * 1024ull)
                                                                  : options.df_memory_budget_bytes;
  if (nbf_pair > std::numeric_limits<std::size_t>::max() / naux ||
      nk > std::numeric_limits<std::size_t>::max() / (2u * nbf_pair * naux * sizeof(double))) {
    error = "periodic k-point RS-GDF tensor extent overflows size_t";
    return false;
  }
  const std::size_t three_c_bytes = 2u * nk * nbf_pair * naux * sizeof(double);
  const std::size_t metric_bytes = 3u * naux * naux * sizeof(double);
  if (three_c_bytes + metric_bytes > budget) {
    error = "periodic k-point RS-GDF tensor exceeds configured memory budget";
    return false;
  }

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double omega = (options.df_omega_override > 0.0 && std::isfinite(options.df_omega_override))
                           ? options.df_omega_override
                           : select_default_df_omega(cell);
  const double vol = cell.volume();

  out = {};
  out.nbf = nbf;
  out.naux = naux;
  out.nbf_pair = nbf_pair;
  out.omega = omega;
  out.kpoints = kpoints;
  out.metric.assign(naux * naux, 0.0);

  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l;
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));

  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;
  const std::size_t ng = gvecs.size();

  std::vector<std::vector<double>> ft_c_re, ft_c_im, ft_s_re, ft_s_im;
  if (!evaluate_ft_ao_pairs_kpoints(cell, orb_shells, nbf, kpoints, gvecs, tol, ft_c_re, ft_c_im,
                                    ft_s_re, ft_s_im, error)) {
    return false;
  }
  std::vector<double> ft_aux_re, ft_aux_im, aux_monopoles;
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs, ft_aux_re, ft_aux_im, aux_monopoles);

  const double inv_4w2 = 0.25 / (omega * omega);
  std::vector<double> g_weights(ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    g_weights[ig] = 2.0 * (4.0 * kPi / vol) * std::exp(-gvecs[ig].norm_squared * inv_4w2) /
                    gvecs[ig].norm_squared;
  }
  const double bg_prefactor = -kPi / (vol * omega * omega);

  std::vector<double> w_aux_re(naux * ng, 0.0);
  std::vector<double> w_aux_im(naux * ng, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t ig = 0; ig < ng; ++ig) {
      w_aux_re[p * ng + ig] = g_weights[ig] * ft_aux_re[p * ng + ig];
      w_aux_im[p * ng + ig] = g_weights[ig] * ft_aux_im[p * ng + ig];
    }
  }

  // --- 1. Real q = 0 2-center auxiliary Coulomb metric (P|Q)_{G!=0} ----------
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> aux_shell_pairs;
  aux_shell_pairs.reserve(aux_shells.size() * (aux_shells.size() + 1u) / 2u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    for (std::size_t sq = 0; sq <= sp; ++sq) aux_shell_pairs.push_back({sp, sq});
  }

  std::atomic<bool> failed_2c{false};
  std::mutex err_mutex_2c;
  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads_2c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), aux_shell_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nthreads) {
    std::vector<double> local_scratch, local_r0, r_sum, cart_2c;
    for (std::size_t task_idx = tid; task_idx < aux_shell_pairs.size(); task_idx += nthreads) {
      if (failed_2c.load(std::memory_order_relaxed)) return;
      const std::size_t sp = aux_shell_pairs[task_idx].sp;
      const std::size_t sq = aux_shell_pairs[task_idx].sq;
      const auto& shp = aux_shells[sp];
      const auto& shq = aux_shells[sq];
      const std::size_t np_cart = shp.cart_components.size();
      const std::size_t nq_cart = shq.cart_components.size();
      const unsigned lmax = shp.l + shq.l;
      if (lmax > kMaxRangeOrder) {
        std::lock_guard<std::mutex> lk(err_mutex_2c);
        error = "periodic RS-GDF 2-center angular momentum exceeds validated moment bound";
        failed_2c.store(true, std::memory_order_relaxed);
        return;
      }
      const unsigned rdim = lmax + 1u;
      const auto base_pq = min_image_displacement(cell, shp.center, shq.center);
      cart_2c.assign(np_cart * nq_cart, 0.0);

      for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
        const double gp = shp.primitives[ip].exponent;
        const double cp = shp.primitives[ip].coefficient;
        const auto& ep = aux_hermites[sp][ip];
        for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
          const double gq = shq.primitives[iq].exponent;
          const double cq = shq.primitives[iq].coefficient;
          const auto& eq = aux_hermites[sq][iq];
          const double rho = (gp * gq) / (gp + gq);
          const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
          const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
          const double pcut_sq = pcut * pcut;
          const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
          const double pre = cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

          r_sum.assign(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
          bool any = false;
          for (const auto& tr : trans_2c) {
            if (tr.norm_squared > tr_break_sq) break;
            const double rx = base_pq[0] - tr.vector[0];
            const double ry = base_pq[1] - tr.vector[1];
            const double rz = base_pq[2] - tr.vector[2];
            if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
            if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, local_scratch, local_r0)) {
              std::lock_guard<std::mutex> lk(err_mutex_2c);
              error = "short-range 2-center Coulomb moment failed in periodic RS-GDF";
              failed_2c.store(true, std::memory_order_relaxed);
              return;
            }
            for (std::size_t k = 0; k < r_sum.size(); ++k) r_sum[k] += local_r0[k];
            any = true;
          }
          if (!any) continue;
          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
            const auto& lp = shp.cart_components[cp_i];
            for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
              const auto& lq = shq.cart_components[cq_i];
              double acc = 0.0;
              for (unsigned tx = 0; tx <= lp[0]; ++tx) {
                const double epx = ep.at(lp[0], 0, tx);
                if (epx == 0.0) continue;
                for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                  const double eqx = epx * eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                  if (eqx == 0.0) continue;
                  for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                    const double epy = eqx * ep.at(lp[1], 0, ty);
                    if (epy == 0.0) continue;
                    for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                      const double eqy = epy * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                      if (eqy == 0.0) continue;
                      const std::size_t row_off =
                          (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                      for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                        const double epz = eqy * ep.at(lp[2], 0, tz);
                        if (epz == 0.0) continue;
                        for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                          const double eqz =
                              epz * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                          acc += eqz * r_sum[row_off + tz + gz_t];
                        }
                      }
                    }
                  }
                }
              }
              cart_2c[cp_i * nq_cart + cq_i] += pre * acc;
            }
          }
        }
      }
      for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
        const std::size_t p_idx = shp.ao_begin + ap;
        for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
          const std::size_t q_idx = shq.ao_begin + aq;
          if (p_idx < q_idx) continue;
          double val = 0.0;
          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
            const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
            if (wp == 0.0) continue;
            for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
              const double w = wp * shq.cart_to_ao[aq * nq_cart + cq_i];
              if (w != 0.0) val += w * cart_2c[cp_i * nq_cart + cq_i];
            }
          }
          out.metric[p_idx * naux + q_idx] = val;
        }
      }
    }
  });
  if (failed_2c.load(std::memory_order_relaxed)) return false;

  if (ng > 0u) {
    tensor::cpu_gemm('N', 'T', naux, naux, ng, ft_aux_re.data(), w_aux_re.data(), out.metric.data(),
                     1.0, 1.0);
    tensor::cpu_gemm('N', 'T', naux, naux, ng, ft_aux_im.data(), w_aux_im.data(), out.metric.data(),
                     1.0, 1.0);
  }
  for (std::size_t p = 0; p < naux; ++p) {
    for (std::size_t q = 0; q <= p; ++q) {
      const double v =
          out.metric[p * naux + q] + bg_prefactor * aux_monopoles[p] * aux_monopoles[q];
      out.metric[p * naux + q] = v;
      out.metric[q * naux + p] = v;
    }
  }

  std::vector<double> inv_sqrt_diag(naux, 1.0);
  for (std::size_t i = 0; i < naux; ++i) {
    const double d = out.metric[i * naux + i];
    if (!(d > 0.0) || !std::isfinite(d)) {
      error = "periodic k-point RS-GDF Coulomb metric has non-positive diagonal entry";
      return false;
    }
    inv_sqrt_diag[i] = 1.0 / std::sqrt(d);
  }
  std::vector<double> equilibrated_metric(naux * naux, 0.0);
  for (std::size_t i = 0; i < naux; ++i) {
    const double si = inv_sqrt_diag[i];
    for (std::size_t j = 0; j <= i; ++j) {
      const double val = out.metric[i * naux + j] * si * inv_sqrt_diag[j];
      equilibrated_metric[i * naux + j] = val;
      equilibrated_metric[j * naux + i] = val;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(equilibrated_metric, naux);
  double max_eig = 0.0;
  for (double ev : eig.values) max_eig = std::max(max_eig, ev);
  if (!(max_eig > 0.0) || !std::isfinite(max_eig)) {
    error = "periodic k-point RS-GDF Coulomb metric has no positive eigenvalues";
    return false;
  }
  const double eig_cut = std::max(options.df_metric_threshold, 1.0e-14);
  std::vector<std::size_t> kept_modes;
  kept_modes.reserve(naux);
  for (std::size_t k = 0; k < naux; ++k) {
    if (eig.values[k] > eig_cut) kept_modes.push_back(k);
  }
  out.metric_rank = kept_modes.size();
  out.metric_inverse.assign(naux * naux, 0.0);
  std::vector<double> v_scaled;
  if (out.metric_rank > 0u) {
    v_scaled.assign(naux * out.metric_rank, 0.0);
    for (std::size_t r = 0; r < out.metric_rank; ++r) {
      const std::size_t k = kept_modes[r];
      const double inv_sqrt_ev = 1.0 / std::sqrt(eig.values[k]);
      for (std::size_t i = 0; i < naux; ++i) {
        v_scaled[i * out.metric_rank + r] =
            inv_sqrt_diag[i] * eig.vectors[i * naux + k] * inv_sqrt_ev;
      }
    }
    tensor::cpu_gemm('N', 'T', naux, naux, out.metric_rank, v_scaled.data(), v_scaled.data(),
                     out.metric_inverse.data(), 1.0, 0.0);
  }

  // --- 2. Complex k-point 3-center Coulomb integrals (mu nu; k | P)_{G!=0} ----
  std::vector<std::vector<double>> three_c_re(nk, std::vector<double>(nbf_pair * naux, 0.0));
  std::vector<std::vector<double>> three_c_im(nk, std::vector<double>(nbf_pair * naux, 0.0));

  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;
  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  struct Task3c {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<Task3c> orb_shell_pairs;
  orb_shell_pairs.reserve(orb_shells.size() * (orb_shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) orb_shell_pairs.push_back({si, sj});
  }

  std::atomic<bool> failed_3c{false};
  std::mutex err_mutex;
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), orb_shell_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nthreads) {
    std::vector<double> local_scratch, local_r0, r_sum, r_aux, sub_cart, sub_aux_ao, ao_block;
    std::vector<double> pcut_sq_cache, tr_c_break_sq_cache, pre_factor_cache;
    std::vector<double> cos_k(nk, 0.0), sin_k(nk, 0.0);

    std::size_t total_aux_prims = 0;
    std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      aux_prim_offsets[sp] = total_aux_prims;
      total_aux_prims += aux_shells[sp].primitives.size();
    }
    aux_prim_offsets[aux_shells.size()] = total_aux_prims;
    pcut_sq_cache.resize(total_aux_prims);
    tr_c_break_sq_cache.resize(total_aux_prims);
    pre_factor_cache.resize(total_aux_prims);

    for (std::size_t task_idx = tid; task_idx < orb_shell_pairs.size(); task_idx += nthreads) {
      if (failed_3c.load(std::memory_order_relaxed)) return;
      const std::size_t si = orb_shell_pairs[task_idx].si;
      const std::size_t sj = orb_shell_pairs[task_idx].sj;
      const auto& sha = orb_shells[si];
      const std::size_t na_cart = sha.cart_components.size();
      const auto& shb = orb_shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();
      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);

      for (const auto& pa : sha.primitives) {
        for (const auto& pb : shb.primitives) {
          const double p = pa.exponent + pb.exponent;
          const double mu = (pa.exponent * pb.exponent) / p;
          const double cab = pa.coefficient * pb.coefficient;
          const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu, 1.0e-12);
          const double prim_tr_b_break_sq =
              (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

          for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
            const auto& shp = aux_shells[sp];
            const std::size_t base_off = aux_prim_offsets[sp];
            for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
              const double gp = shp.primitives[ip].exponent;
              const double cp = shp.primitives[ip].coefficient;
              const double rho = (p * gp) / (p + gp);
              const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
              const double pcut = search_erfc_cutoff(eff_w, tol, sha.l + shb.l + shp.l);
              pcut_sq_cache[base_off + ip] = pcut * pcut;
              tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
              pre_factor_cache[base_off + ip] =
                  cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
            }
          }

          for (const auto& tr_b : orb_pair_trans) {
            if (tr_b.norm_squared > prim_tr_b_break_sq) break;
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr_b.vector[0],
                shb.center[1] + shift_b0[1] + tr_b.vector[1],
                shb.center[2] + shift_b0[2] + tr_b.vector[2],
            };
            const double dx = sha.center[0] - bpos[0];
            const double dy = sha.center[1] - bpos[1];
            const double dz = sha.center[2] - bpos[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;
            if (ab2 > prim_ab_cut_sq) continue;

            for (std::size_t m = 0; m < nk; ++m) {
              bloch_phase_from_shifts(kpoints[m].fractional, n_b0, tr_b.shift, cos_k[m], sin_k[m]);
            }

            const std::array<double, 3> p_center{
                (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
            };
            const Hermite1D ex =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[0], bpos[0]);
            const Hermite1D ey =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[1], bpos[1]);
            const Hermite1D ez =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[2], bpos[2]);

            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t np_cart = shp.cart_components.size();
              const unsigned lmax = sha.l + shb.l + shp.l;
              if (lmax > kMaxRangeOrder) {
                std::lock_guard<std::mutex> lk(err_mutex);
                error = "periodic RS-GDF 3-center angular momentum exceeds validated moment bound";
                failed_3c.store(true, std::memory_order_relaxed);
                return;
              }
              const unsigned rdim = lmax + 1u;
              const auto base_pc = min_image_displacement(cell, p_center, shp.center);
              const std::size_t base_off = aux_prim_offsets[sp];

              sub_cart.assign(na_cart * nb_cart * np_cart, 0.0);
              bool any_shell = false;
              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const auto& ep = aux_hermites[sp][ip];
                const double rho = (p * gp) / (p + gp);
                const double pcut_sq = pcut_sq_cache[base_off + ip];
                const double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                const double pre = pre_factor_cache[base_off + ip];

                r_sum.assign(static_cast<std::size_t>(rdim) * rdim * rdim, 0.0);
                bool any = false;
                for (const auto& tr_c : trans_3c) {
                  if (tr_c.norm_squared > tr_c_break_sq) break;
                  const double rx = base_pc[0] - tr_c.vector[0];
                  const double ry = base_pc[1] - tr_c.vector[1];
                  const double rz = base_pc[2] - tr_c.vector[2];
                  if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                  if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, local_scratch, local_r0)) {
                    std::lock_guard<std::mutex> lk(err_mutex);
                    error = "short-range 3-center Coulomb moment failed in periodic RS-GDF";
                    failed_3c.store(true, std::memory_order_relaxed);
                    return;
                  }
                  for (std::size_t k = 0; k < r_sum.size(); ++k) r_sum[k] += local_r0[k];
                  any = true;
                }
                if (!any) continue;
                any_shell = true;

                const unsigned lab = sha.l + shb.l;
                const unsigned ab_dim = lab + 1u;
                r_aux.assign(static_cast<std::size_t>(ab_dim) * ab_dim * ab_dim * np_cart, 0.0);
                for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                  const auto& lp = shp.cart_components[cp_i];
                  for (unsigned tx = 0; tx <= lab; ++tx) {
                    for (unsigned ty = 0; ty <= lab - tx; ++ty) {
                      for (unsigned tz = 0; tz <= lab - tx - ty; ++tz) {
                        double acc = 0.0;
                        for (unsigned gx_t = 0; gx_t <= lp[0]; ++gx_t) {
                          const double egx = ep.at(lp[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                          if (egx == 0.0) continue;
                          for (unsigned gy_t = 0; gy_t <= lp[1]; ++gy_t) {
                            const double egy =
                                egx * ep.at(lp[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                            if (egy == 0.0) continue;
                            const std::size_t row_off =
                                (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                            for (unsigned gz_t = 0; gz_t <= lp[2]; ++gz_t) {
                              const double egz =
                                  egy * ep.at(lp[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                              acc += egz * r_sum[row_off + tz + gz_t];
                            }
                          }
                        }
                        const std::size_t aidx =
                            (((static_cast<std::size_t>(tx) * ab_dim + ty) * ab_dim + tz) *
                             np_cart) +
                            cp_i;
                        r_aux[aidx] = pre * acc;
                      }
                    }
                  }
                }
                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const auto& lb = shb.cart_components[cb];
                    double* dst = sub_cart.data() + (ca * nb_cart + cb) * np_cart;
                    for (unsigned tx = 0; tx <= la[0] + lb[0]; ++tx) {
                      const double etx = ex.at(la[0], lb[0], tx);
                      if (etx == 0.0) continue;
                      for (unsigned ty = 0; ty <= la[1] + lb[1]; ++ty) {
                        const double ety = etx * ey.at(la[1], lb[1], ty);
                        if (ety == 0.0) continue;
                        for (unsigned tz = 0; tz <= la[2] + lb[2]; ++tz) {
                          const double etz = ety * ez.at(la[2], lb[2], tz);
                          if (etz == 0.0) continue;
                          const double* src =
                              r_aux.data() +
                              ((static_cast<std::size_t>(tx) * ab_dim + ty) * ab_dim + tz) *
                                  np_cart;
                          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                            dst[cp_i] += etz * src[cp_i];
                          }
                        }
                      }
                    }
                  }
                }
              }
              if (!any_shell) continue;

              // Transform aux Cartesian -> aux AO, then orbital Cartesian -> orbital AO, and
              // scatter with exp(+i 2*pi k.n_true) into disjoint pair_idx rows across k-points.
              sub_aux_ao.assign(na_cart * nb_cart * shp.ao_count, 0.0);
              for (std::size_t ab_c = 0; ab_c < na_cart * nb_cart; ++ab_c) {
                const double* src = sub_cart.data() + ab_c * np_cart;
                double* dst = sub_aux_ao.data() + ab_c * shp.ao_count;
                for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                  double acc = 0.0;
                  for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                    acc += shp.cart_to_ao[ap * np_cart + cp_i] * src[cp_i];
                  }
                  dst[ap] = acc;
                }
              }
              ao_block.resize(shp.ao_count);
              for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
                const std::size_t mu = sha.ao_begin + aa;
                for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                  const std::size_t nu = shb.ao_begin + ab;
                  if (mu < nu) continue;
                  std::fill(ao_block.begin(), ao_block.end(), 0.0);
                  for (std::size_t ca = 0; ca < na_cart; ++ca) {
                    const double wa = sha.cart_to_ao[aa * na_cart + ca];
                    if (wa == 0.0) continue;
                    for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                      const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                      if (w == 0.0) continue;
                      const double* src = sub_aux_ao.data() + (ca * nb_cart + cb) * shp.ao_count;
                      for (std::size_t ap = 0; ap < shp.ao_count; ++ap) ao_block[ap] += w * src[ap];
                    }
                  }
                  const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
                  const std::size_t row_off = pair_idx * naux + shp.ao_begin;
                  for (std::size_t m = 0; m < nk; ++m) {
                    const double ck = cos_k[m];
                    const double sk = sin_k[m];
                    double* dst_re = three_c_re[m].data() + row_off;
                    double* dst_im = three_c_im[m].data() + row_off;
                    for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                      dst_re[ap] += ck * ao_block[ap];
                      dst_im[ap] += sk * ao_block[ap];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  if (failed_3c.load(std::memory_order_relaxed)) return false;

  // 2b. Add LR reciprocal-space 3c + G=0 background and half-transform L(k) = 3c(k) * V_scaled.
  out.three_center_fit_re.resize(nk);
  out.three_center_fit_im.resize(nk);
  std::size_t total_fit_elems = 0u;
  for (std::size_t m = 0; m < nk; ++m) {
    if (ng > 0u) {
      tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_c_re[m].data(), w_aux_re.data(),
                       three_c_re[m].data(), 1.0, 1.0);
      tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_c_im[m].data(), w_aux_im.data(),
                       three_c_re[m].data(), 1.0, 1.0);
      tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_s_re[m].data(), w_aux_re.data(),
                       three_c_im[m].data(), 1.0, 1.0);
      tensor::cpu_gemm('N', 'T', nbf_pair, naux, ng, ft_s_im[m].data(), w_aux_im.data(),
                       three_c_im[m].data(), 1.0, 1.0);
    }
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
        const auto s_mn = overlap_k[m][mu * nbf + nu];
        double* dst_re = three_c_re[m].data() + pair_idx * naux;
        double* dst_im = three_c_im[m].data() + pair_idx * naux;
        for (std::size_t p = 0; p < naux; ++p) {
          dst_re[p] += bg_prefactor * s_mn.real() * aux_monopoles[p];
          dst_im[p] += bg_prefactor * s_mn.imag() * aux_monopoles[p];
        }
      }
    }
    out.three_center_fit_re[m].assign(nbf_pair * out.metric_rank, 0.0);
    out.three_center_fit_im[m].assign(nbf_pair * out.metric_rank, 0.0);
    if (out.metric_rank > 0u && nbf_pair > 0u) {
      tensor::cpu_gemm('N', 'N', nbf_pair, out.metric_rank, naux, three_c_re[m].data(),
                       v_scaled.data(), out.three_center_fit_re[m].data(), 1.0, 0.0);
      tensor::cpu_gemm('N', 'N', nbf_pair, out.metric_rank, naux, three_c_im[m].data(),
                       v_scaled.data(), out.three_center_fit_im[m].data(), 1.0, 0.0);
    }
    total_fit_elems += out.three_center_fit_re[m].size() + out.three_center_fit_im[m].size();
  }
  out.metric_inv_sqrt = std::move(v_scaled);
  out.retained_bytes = (total_fit_elems + out.metric_inv_sqrt.size() + out.metric.size() +
                        out.metric_inverse.size()) *
                       sizeof(double);
  return true;
}

// ============================================================================
// Phase P6: Periodic Exact Exchange (RS-GDF K + Madelung G=0 + Derivatives)
// ============================================================================

bool infer_uniform_kpoint_mesh(const std::vector<core::PeriodicKPoint>& kpoints,
                               std::array<std::size_t, 3>& kmesh_out, std::string& error) {
  if (kpoints.empty()) {
    kmesh_out = {1u, 1u, 1u};
    return true;
  }
  const std::size_t nk = kpoints.size();
  const double expected_w = 1.0 / static_cast<double>(nk);
  constexpr double kTol = 1.0e-9;

  auto wrap01 = [](double x) {
    double w = x - std::floor(x);
    if (w >= 1.0 - 1.0e-12) w = 0.0;
    return w;
  };

  std::array<std::vector<double>, 3> uniq;
  std::vector<std::array<double, 3>> wrapped(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    if (!std::isfinite(kpoints[m].weight) || std::abs(kpoints[m].weight - expected_w) > 1.0e-7) {
      error = "periodic hybrid RKS exact exchange requires equally weighted uniform k-point meshes";
      return false;
    }
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(kpoints[m].fractional[d])) {
        error = "periodic k-point fractional coordinate is non-finite";
        return false;
      }
      const double f = wrap01(kpoints[m].fractional[d]);
      wrapped[m][d] = f;
      bool found = false;
      for (double u : uniq[d]) {
        const double diff = std::abs(f - u);
        if (diff <= kTol || std::abs(diff - 1.0) <= kTol) {
          found = true;
          break;
        }
      }
      if (!found) uniq[d].push_back(f);
    }
  }

  for (int d = 0; d < 3; ++d) {
    std::sort(uniq[d].begin(), uniq[d].end());
    const std::size_t nd = uniq[d].size();
    if (nd == 0u) {
      error = "periodic k-point mesh dimension is empty";
      return false;
    }
    const double step = 1.0 / static_cast<double>(nd);
    for (std::size_t i = 0; i < nd; ++i) {
      const double next = (i + 1u < nd) ? uniq[d][i + 1u] : (uniq[d][0] + 1.0);
      if (std::abs((next - uniq[d][i]) - step) > kTol) {
        error = "periodic hybrid RKS exact exchange requires a uniform 3-D k-point mesh";
        return false;
      }
    }
    kmesh_out[d] = nd;
  }

  if (kmesh_out[0] * kmesh_out[1] * kmesh_out[2] != nk) {
    error = "periodic hybrid RKS exact exchange requires a complete uniform 3-D k-point mesh";
    return false;
  }

  // Verify every grid point appears exactly once.
  std::vector<bool> seen(nk, false);
  for (std::size_t m = 0; m < nk; ++m) {
    std::array<std::size_t, 3> idx{};
    for (int d = 0; d < 3; ++d) {
      bool matched = false;
      for (std::size_t i = 0; i < uniq[d].size(); ++i) {
        const double diff = std::abs(wrapped[m][d] - uniq[d][i]);
        if (diff <= kTol || std::abs(diff - 1.0) <= kTol) {
          idx[d] = i;
          matched = true;
          break;
        }
      }
      if (!matched) {
        error = "periodic hybrid RKS k-point does not lie on inferred uniform mesh";
        return false;
      }
    }
    const std::size_t flat = (idx[0] * kmesh_out[1] + idx[1]) * kmesh_out[2] + idx[2];
    if (seen[flat]) {
      error = "periodic hybrid RKS k-point mesh contains duplicate points";
      return false;
    }
    seen[flat] = true;
  }
  return true;
}

bool evaluate_periodic_madelung_constant(const core::PeriodicCell& cell,
                                         const std::array<std::size_t, 3>& kmesh,
                                         double eta_override, double tolerance,
                                         double& madelung_out,
                                         std::array<double, 9>* d_madelung_d_eps_out,
                                         std::string& error) {
  if (kmesh[0] == 0u || kmesh[1] == 0u || kmesh[2] == 0u) {
    error = "periodic Madelung constant requires positive k-mesh dimensions";
    return false;
  }
  // Construct Born-von Karman supercell A_sc with rows kmesh[d] * a_d.
  std::array<double, 9> sc_lattice = cell.lattice();
  for (int row = 0; row < 3; ++row) {
    const double scale = static_cast<double>(kmesh[row]);
    for (int col = 0; col < 3; ++col) {
      sc_lattice[static_cast<std::size_t>(row * 3 + col)] *= scale;
    }
  }
  core::PeriodicCell sc_cell;
  if (!core::PeriodicCell::create(sc_lattice, cell.pbc(), sc_cell, error)) return false;

  core::Atom unit_charge{};
  unit_charge.atomic_number = 1;
  unit_charge.position = {0.0, 0.0, 0.0};
  const std::vector<core::Atom> unit_atoms{unit_charge};

  double e_ion = 0.0;
  double eta_used = 0.0;
  if (!evaluate_periodic_ion_ewald(sc_cell, unit_atoms, eta_override, tolerance, e_ion, eta_used,
                                   error)) {
    return false;
  }
  madelung_out = -2.0 * e_ion;

  if (d_madelung_d_eps_out != nullptr) {
    std::array<double, 9> sc_strain{};
    if (!evaluate_periodic_ion_ewald_derivatives(sc_cell, unit_atoms, eta_override, tolerance,
                                                 nullptr, &sc_strain, error)) {
      return false;
    }
    for (std::size_t i = 0; i < 9u; ++i) {
      (*d_madelung_d_eps_out)[i] = -2.0 * sc_strain[i];
    }
  }
  return true;
}

bool PeriodicRsGdfGamma::build_exchange_k(const std::vector<double>& density,
                                          std::vector<double>& k_matrix, std::string& error) const {
  if (density.size() != nbf * nbf) {
    error = "PeriodicRsGdfGamma::build_exchange_k density size mismatch";
    return false;
  }
  k_matrix.assign(nbf * nbf, 0.0);
  if (metric_rank == 0u || nbf == 0u) return true;

  // Tile over auxiliary modes r in chunks bounded to ~64 MiB so L_block and B_block
  // stay memory-bounded while contracting via two full-size BLAS-3 DGEMMs:
  //   L_block[(mu * r_cnt + rl), lam] * D[lam, sig] -> B_block[(mu * r_cnt + rl), sig]
  //   K[mu, nu] += sum_{rl, sig} B_block[mu, rl * nbf + sig] * L_block[nu, rl * nbf + sig].
  constexpr std::size_t kTileBytes = 64ull * 1024ull * 1024ull;
  const std::size_t bytes_per_mode = std::max<std::size_t>(1u, nbf * nbf * sizeof(double));
  const std::size_t r_tile =
      std::max<std::size_t>(1u, std::min(metric_rank, kTileBytes / (2u * bytes_per_mode)));

  std::vector<double> l_block(nbf * r_tile * nbf, 0.0);
  std::vector<double> b_block(nbf * r_tile * nbf, 0.0);
  for (std::size_t r0 = 0; r0 < metric_rank; r0 += r_tile) {
    const std::size_t r_cnt = std::min(r_tile, metric_rank - r0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
        const double* src = three_center_fit.data() + pair_idx * metric_rank + r0;
        for (std::size_t rl = 0; rl < r_cnt; ++rl) {
          const double val = src[rl];
          l_block[(mu * r_cnt + rl) * nbf + nu] = val;
          l_block[(nu * r_cnt + rl) * nbf + mu] = val;
        }
      }
    }
    tensor::cpu_gemm('N', 'N', nbf * r_cnt, nbf, nbf, l_block.data(), density.data(),
                     b_block.data(), 1.0, 0.0);
    tensor::cpu_gemm('N', 'T', nbf, nbf, r_cnt * nbf, b_block.data(), l_block.data(),
                     k_matrix.data(), 1.0, 1.0);
  }
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const double sym = 0.5 * (k_matrix[i * nbf + j] + k_matrix[j * nbf + i]);
      k_matrix[i * nbf + j] = sym;
      k_matrix[j * nbf + i] = sym;
    }
  }
  return true;
}

bool evaluate_periodic_rs_gdf_gamma_exchange_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfGamma& df,
    const std::vector<double>& density, double exact_exchange_fraction,
    const PeriodicGaussianOptions& options, std::vector<double>* grad_out,
    std::array<double, 9>* strain_grad_out, std::string& error) {
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  const std::size_t nat = orbital_system.atoms.size();
  if (nbf != df.nbf || naux != df.naux || nat == 0u || density.size() != nbf * nbf) {
    error = "periodic RS-GDF Gamma exchange derivatives basis/density mismatch";
    return false;
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if ((grad_out == nullptr && strain_grad_out == nullptr) || df.metric_rank == 0u ||
      exact_exchange_fraction == 0.0) {
    return true;
  }

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);
  const double ax = exact_exchange_fraction;
  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double omega = df.omega;
  const double vol = cell.volume();
  const double bg_prefactor = -kPi / (vol * omega * omega);
  const std::size_t rank = df.metric_rank;
  const std::size_t nbf_pair = df.nbf_pair;

  // Step 0: Build mode-resolved response tensors:
  //   D_L_D[r] = D * L^r * D  (symmetric nbf x nbf, stored packed [nbf_pair x rank] with
  //                            off-diagonal factor 2 for trace, plus unpacked for D_bg),
  //   X[r, r'] = Tr[L^r * D * L^{r'} * D]  [rank x rank],
  //   Gamma_P[P, pair] = sum_r V_scaled[P, r] * (D_L_D_sym)[pair, r],
  //   Lambda[R, S] = (V_scaled * X * V_scaled^T)[R, S].
  std::vector<double> d_l_d_sym(nbf_pair * rank, 0.0);     // symmetric (unweighted) values
  std::vector<double> d_l_d_packed(nbf_pair * rank, 0.0);  // (2 - delta_{mu,nu}) * val
  std::vector<double> l_mat(nbf * nbf, 0.0);
  std::vector<double> ld_mat(nbf * nbf, 0.0);
  std::vector<double> dld_mat(nbf * nbf, 0.0);
  for (std::size_t r = 0; r < rank; ++r) {
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const double val = df.three_center_fit[(mu * (mu + 1u) / 2u + nu) * rank + r];
        l_mat[mu * nbf + nu] = val;
        l_mat[nu * nbf + mu] = val;
      }
    }
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, l_mat.data(), density.data(), ld_mat.data(), 1.0,
                     0.0);
    tensor::cpu_gemm('N', 'N', nbf, nbf, nbf, density.data(), ld_mat.data(), dld_mat.data(), 1.0,
                     0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const std::size_t pair = mu * (mu + 1u) / 2u + nu;
        const double sym = 0.5 * (dld_mat[mu * nbf + nu] + dld_mat[nu * nbf + mu]);
        d_l_d_sym[pair * rank + r] = sym;
        d_l_d_packed[pair * rank + r] = (mu == nu) ? sym : (2.0 * sym);
      }
    }
  }

  // X[r, r'] = (L^T * D_L_D_packed)[r, r'].
  std::vector<double> x_mat(rank * rank, 0.0);
  tensor::cpu_gemm('T', 'N', rank, rank, nbf_pair, df.three_center_fit.data(), d_l_d_packed.data(),
                   x_mat.data(), 1.0, 0.0);
  for (std::size_t i = 0; i < rank; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const double sym = 0.5 * (x_mat[i * rank + j] + x_mat[j * rank + i]);
      x_mat[i * rank + j] = sym;
      x_mat[j * rank + i] = sym;
    }
  }

  // Lambda[R, S] = V_scaled * X * V_scaled^T  [naux x naux].
  std::vector<double> vx_mat(naux * rank, 0.0);
  tensor::cpu_gemm('N', 'N', naux, rank, rank, df.metric_inv_sqrt.data(), x_mat.data(),
                   vx_mat.data(), 1.0, 0.0);
  std::vector<double> lambda_2c(naux * naux, 0.0);
  tensor::cpu_gemm('N', 'T', naux, naux, rank, vx_mat.data(), df.metric_inv_sqrt.data(),
                   lambda_2c.data(), 1.0, 0.0);

  // Gamma_P[pair, P] = D_L_D_sym * V_scaled^T  [nbf_pair x naux].
  std::vector<double> gamma_3c(nbf_pair * naux, 0.0);
  tensor::cpu_gemm('N', 'T', nbf_pair, naux, rank, d_l_d_sym.data(), df.metric_inv_sqrt.data(),
                   gamma_3c.data(), 1.0, 0.0);

  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l + 1u;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l + 1u;
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  // --- 1. Reciprocal-space LR 3c + LR 2c exchange derivatives -----------------
  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  std::vector<core::ReciprocalVector> gvecs;
  if (!collect_half_sphere_g_vectors(cell, rec_cut, gvecs, error)) return false;
  const std::size_t ng = gvecs.size();

  std::vector<double> ft_aux_re, ft_aux_im, aux_monopoles;
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs, ft_aux_re, ft_aux_im, aux_monopoles);

  // Mode auxiliary FTs: F_r(G) = V_scaled^T * chi_aux(G)  [rank x ng].
  std::vector<double> f_mode_re(rank * ng, 0.0);
  std::vector<double> f_mode_im(rank * ng, 0.0);
  if (ng > 0u) {
    tensor::cpu_gemm('T', 'N', rank, ng, naux, df.metric_inv_sqrt.data(), ft_aux_re.data(),
                     f_mode_re.data(), 1.0, 0.0);
    tensor::cpu_gemm('T', 'N', rank, ng, naux, df.metric_inv_sqrt.data(), ft_aux_im.data(),
                     f_mode_im.data(), 1.0, 0.0);
  }

  const double inv_4w2 = 0.25 / (omega * omega);
  std::vector<double> g_weights(ng, 0.0);
  std::vector<double> wf_re(rank * ng, 0.0);
  std::vector<double> wf_im(rank * ng, 0.0);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    const double wg = 2.0 * (4.0 * kPi / vol) * std::exp(-gvecs[ig].norm_squared * inv_4w2) /
                      gvecs[ig].norm_squared;
    g_weights[ig] = wg;
    for (std::size_t r = 0; r < rank; ++r) {
      // (-a_x / 2) * wg * F_r^*(G)
      wf_re[r * ng + ig] = (-0.5 * ax * wg) * f_mode_re[r * ng + ig];
      wf_im[r * ng + ig] = (0.5 * ax * wg) * f_mode_im[r * ng + ig];
    }
  }

  // Pair-resolved reciprocal weights U_re[pair, ig], U_im[pair, ig] =
  //   sum_r d_l_d_packed[pair, r] * (-a_x/2 * wg * F_r^*(G)).
  std::vector<double> u_pair_re(nbf_pair * ng, 0.0);
  std::vector<double> u_pair_im(nbf_pair * ng, 0.0);
  if (ng > 0u) {
    tensor::cpu_gemm('N', 'N', nbf_pair, ng, rank, d_l_d_packed.data(), wf_re.data(),
                     u_pair_re.data(), 1.0, 0.0);
    tensor::cpu_gemm('N', 'N', nbf_pair, ng, rank, d_l_d_packed.data(), wf_im.data(),
                     u_pair_im.data(), 1.0, 0.0);
  }

  // 1a. Orbital-center LR 3c derivatives + accumulate ft_orb_pair(G) for mode densities rho_r(G).
  std::vector<double> ft_orb_re(nbf_pair * ng, 0.0);
  std::vector<double> ft_orb_im(nbf_pair * ng, 0.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));
  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;

  std::vector<double> gx(ng), gy(ng), gz(ng), g2(ng);
  for (std::size_t ig = 0; ig < ng; ++ig) {
    gx[ig] = gvecs[ig].vector[0];
    gy[ig] = gvecs[ig].vector[1];
    gz[ig] = gvecs[ig].vector[2];
    g2[ig] = gvecs[ig].norm_squared;
  }

  struct OrbPairTask {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<OrbPairTask> orb_tasks;
  orb_tasks.reserve(orb_shells.size() * (orb_shells.size() + 1u) / 2u);
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj <= si; ++sj) orb_tasks.push_back({si, sj});
  }

  const unsigned hw = runtime::web_threads::max_web_threads();
  const unsigned nthreads_lr =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), orb_tasks.size()));
  std::vector<std::vector<double>> tls_g_lr;
  if (need_grad) tls_g_lr.assign(nthreads_lr, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_s_lr(nthreads_lr, std::array<double, 9>{});

  if (ng > 0u && !orb_tasks.empty()) {
    detail::run_df_host_parallel_workers(nthreads_lr, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g_lr[tid].data() : nullptr;
      auto& ls = tls_s_lr[tid];
      std::vector<double> u_cart_re, u_cart_im;
      std::vector<double> pair_ft_re, pair_ft_im;
      for (std::size_t tidx = tid; tidx < orb_tasks.size(); tidx += nt) {
        const std::size_t si = orb_tasks[tidx].si;
        const std::size_t sj = orb_tasks[tidx].sj;
        const auto& sha = orb_shells[si];
        const auto& shb = orb_shells[sj];
        const std::size_t na_cart = sha.cart_components.size();
        const std::size_t nb_cart = shb.cart_components.size();
        const std::size_t nab_cart = na_cart * nb_cart;

        // Transform U_pair(mu, nu; ig) -> Cartesian U_cart[ca, cb, ig].
        // Note: u_pair already includes (2 - delta_{mu,nu}) for distinct AO pairs;
        // for si == sj, distinct AO pairs (aa, ab) appear once with mu >= nu.
        u_cart_re.assign(nab_cart * ng, 0.0);
        u_cart_im.assign(nab_cart * ng, 0.0);
        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            if (mu < nu) continue;
            const std::size_t pair = mu * (mu + 1u) / 2u + nu;
            const double* ur = u_pair_re.data() + pair * ng;
            const double* ui = u_pair_im.data() + pair * ng;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                double* dr = u_cart_re.data() + (ca * nb_cart + cb) * ng;
                double* di = u_cart_im.data() + (ca * nb_cart + cb) * ng;
                for (std::size_t ig = 0; ig < ng; ++ig) {
                  dr[ig] += w * ur[ig];
                  di[ig] += w * ui[ig];
                }
              }
            }
          }
        }

        pair_ft_re.assign(nab_cart * ng, 0.0);
        pair_ft_im.assign(nab_cart * ng, 0.0);

        const auto base_ba = min_image_displacement(cell, shb.center, sha.center);
        const std::array<double, 3> shift_b0{
            sha.center[0] + base_ba[0] - shb.center[0],
            sha.center[1] + base_ba[1] - shb.center[1],
            sha.center[2] + base_ba[2] - shb.center[2],
        };
        const double pair_alpha_eff =
            (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
        const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

        double ga[3]{0.0, 0.0, 0.0};
        double gb[3]{0.0, 0.0, 0.0};

        for (const auto& tr : orb_pair_trans) {
          const std::array<double, 3> bpos{
              shb.center[0] + shift_b0[0] + tr.vector[0],
              shb.center[1] + shift_b0[1] + tr.vector[1],
              shb.center[2] + shift_b0[2] + tr.vector[2],
          };
          const double dx = sha.center[0] - bpos[0];
          const double dy = sha.center[1] - bpos[1];
          const double dz = sha.center[2] - bpos[2];
          const double ab2 = dx * dx + dy * dy + dz * dz;
          if (ab2 > pair_rcut_sq) continue;
          const double d_vec[3]{dx, dy, dz};

          for (const auto& pa : sha.primitives) {
            for (const auto& pb : shb.primitives) {
              const double p = pa.exponent + pb.exponent;
              const double mu_exp = (pa.exponent * pb.exponent) / p;
              if (mu_exp * ab2 > log_tol + 4.0) continue;

              const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
              const double inv_4p = 0.25 / p;
              const double inv_2p = 0.5 / p;
              const double alpha_over_p = pa.exponent / p;
              const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
              const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
              const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

              const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[0], bpos[0]);
              const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[1], bpos[1]);
              const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[2], bpos[2]);

              auto mul3 = [](double xr, double xi, double yr, double yi, double zr, double zi,
                             double& out_r, double& out_i) {
                const double xyr = xr * yr - xi * yi;
                const double xyi = xr * yi + xi * yr;
                out_r = xyr * zr - xyi * zi;
                out_i = xyr * zi + xyi * zr;
              };

              for (std::size_t ig = 0; ig < ng; ++ig) {
                const double g_decay = std::exp(-g2[ig] * inv_4p);
                if (g_decay < 1.0e-18) continue;
                const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
                const double scale = pre * g_decay;
                const double cgp = scale * std::cos(gp);
                const double sgp = scale * std::sin(gp);
                const double g_vec[3]{gx[ig], gy[ig], gz[ig]};

                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const std::size_t cidx = ca * nb_cart + cb;
                    const auto& lb = shb.cart_components[cb];

                    double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                    hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                    hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                    hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);
                    double tr_r, tr_i;
                    mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
                    const double rho_r = tr_r * cgp - tr_i * sgp;
                    const double rho_i = tr_r * sgp + tr_i * cgp;
                    pair_ft_re[cidx * ng + ig] += rho_r;
                    pair_ft_im[cidx * ng + ig] += rho_i;

                    const double wr = u_cart_re[cidx * ng + ig];
                    const double wi = u_cart_im[cidx * ng + ig];
                    if (wr == 0.0 && wi == 0.0) continue;

                    double dfx_r, dfx_i, dfy_r, dfy_i, dfz_r, dfz_i;
                    hermite_fourier_1d_deriv_a(ex, la[0], lb[0], pa.exponent, gx[ig], dfx_r, dfx_i);
                    hermite_fourier_1d_deriv_a(ey, la[1], lb[1], pa.exponent, gy[ig], dfy_r, dfy_i);
                    hermite_fourier_1d_deriv_a(ez, la[2], lb[2], pa.exponent, gz[ig], dfz_r, dfz_i);

                    double dax_r, dax_i, day_r, day_i, daz_r, daz_i;
                    mul3(dfx_r, dfx_i, fy_r, fy_i, fz_r, fz_i, dax_r, dax_i);
                    mul3(fx_r, fx_i, dfy_r, dfy_i, fz_r, fz_i, day_r, day_i);
                    mul3(fx_r, fx_i, fy_r, fy_i, dfz_r, dfz_i, daz_r, daz_i);

                    const double gx_a_r = dax_r * cgp - dax_i * sgp;
                    const double gx_a_i = dax_r * sgp + dax_i * cgp;
                    const double gy_a_r = day_r * cgp - day_i * sgp;
                    const double gy_a_i = day_r * sgp + day_i * cgp;
                    const double gz_a_r = daz_r * cgp - daz_i * sgp;
                    const double gz_a_i = daz_r * sgp + daz_i * cgp;

                    const double da_val[3]{wr * gx_a_r - wi * gx_a_i, wr * gy_a_r - wi * gy_a_i,
                                           wr * gz_a_r - wi * gz_a_i};
                    const double sum_val_fac = wr * (-rho_i) - wi * rho_r;

                    if (need_grad) {
                      ga[0] += da_val[0];
                      ga[1] += da_val[1];
                      ga[2] += da_val[2];
                      gb[0] += gx[ig] * sum_val_fac - da_val[0];
                      gb[1] += gy[ig] * sum_val_fac - da_val[1];
                      gb[2] += gz[ig] * sum_val_fac - da_val[2];
                    }
                    if (need_strain) {
                      const double w_rho = wr * rho_r - wi * rho_i;
                      double w_dg[3]{0.0, 0.0, 0.0};
                      if (la[0] + lb[0] + la[1] + lb[1] + la[2] + lb[2] > 0u) {
                        double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
                        hermite_fourier_1d_deriv_g(ex, la[0], lb[0], gx[ig], dgx1_r, dgx1_i);
                        hermite_fourier_1d_deriv_g(ey, la[1], lb[1], gy[ig], dgy1_r, dgy1_i);
                        hermite_fourier_1d_deriv_g(ez, la[2], lb[2], gz[ig], dgz1_r, dgz1_i);
                        double dg_c_r[3], dg_c_i[3];
                        mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, dg_c_r[0], dg_c_i[0]);
                        mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, dg_c_r[1], dg_c_i[1]);
                        mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, dg_c_r[2], dg_c_i[2]);
                        for (int b = 0; b < 3; ++b) {
                          const double dgr = dg_c_r[b] * cgp - dg_c_i[b] * sgp;
                          const double dgi = dg_c_r[b] * sgp + dg_c_i[b] * cgp;
                          w_dg[b] = wr * dgr - wi * dgi;
                        }
                      }
                      for (int a = 0; a < 3; ++a) {
                        const double d_tilde_d_a =
                            da_val[a] - alpha_over_p * g_vec[a] * sum_val_fac;
                        for (int b = 0; b < 3; ++b) {
                          ls[static_cast<std::size_t>(3 * a + b)] +=
                              d_tilde_d_a * d_vec[b] +
                              g_vec[a] * (inv_2p * g_vec[b] * w_rho - w_dg[b]);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }

        // Transform pair_ft -> AO ft_orb_re/im[pair, ig] (disjoint pairs per task).
        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            if (mu < nu) continue;
            const std::size_t pair = mu * (mu + 1u) / 2u + nu;
            double* dst_r = ft_orb_re.data() + pair * ng;
            double* dst_i = ft_orb_im.data() + pair * ng;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                const double* src_r = pair_ft_re.data() + (ca * nb_cart + cb) * ng;
                const double* src_i = pair_ft_im.data() + (ca * nb_cart + cb) * ng;
                for (std::size_t ig = 0; ig < ng; ++ig) {
                  dst_r[ig] += w * src_r[ig];
                  dst_i[ig] += w * src_i[ig];
                }
              }
            }
          }
        }

        if (need_grad) {
          lg[3u * sha.atom_index] += ga[0];
          lg[3u * sha.atom_index + 1u] += ga[1];
          lg[3u * sha.atom_index + 2u] += ga[2];
          lg[3u * shb.atom_index] += gb[0];
          lg[3u * shb.atom_index + 1u] += gb[1];
          lg[3u * shb.atom_index + 2u] += gb[2];
        }
      }
    });

    for (unsigned t = 0; t < nthreads_lr; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g_lr[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s_lr[t][k];
      }
    }

    // Mode orbital-density FTs: rho_mode[r, ig] = d_l_d_packed^T * ft_orb  [rank x ng].
    std::vector<double> rho_mode_re(rank * ng, 0.0);
    std::vector<double> rho_mode_im(rank * ng, 0.0);
    tensor::cpu_gemm('T', 'N', rank, ng, nbf_pair, d_l_d_packed.data(), ft_orb_re.data(),
                     rho_mode_re.data(), 1.0, 0.0);
    tensor::cpu_gemm('T', 'N', rank, ng, nbf_pair, d_l_d_packed.data(), ft_orb_im.data(),
                     rho_mode_im.data(), 1.0, 0.0);

    // X * F_mode [rank x ng].
    std::vector<double> xf_re(rank * ng, 0.0);
    std::vector<double> xf_im(rank * ng, 0.0);
    tensor::cpu_gemm('N', 'N', rank, ng, rank, x_mat.data(), f_mode_re.data(), xf_re.data(), 1.0,
                     0.0);
    tensor::cpu_gemm('N', 'N', rank, ng, rank, x_mat.data(), f_mode_im.data(), xf_im.data(), 1.0,
                     0.0);

    // Effective aux-FT response H_aux[P, ig] = V_scaled * (-ax/2 * rho_mode + ax/2 * X * F_mode)
    // so that dE_LR / d(chi_P^*(G)) = wg * H_aux[P, ig] (with complex conjugate).
    std::vector<double> diff_mode_re(rank * ng, 0.0);
    std::vector<double> diff_mode_im(rank * ng, 0.0);
    for (std::size_t i = 0; i < rank * ng; ++i) {
      diff_mode_re[i] = 0.5 * ax * (xf_re[i] - rho_mode_re[i]);
      diff_mode_im[i] = 0.5 * ax * (xf_im[i] - rho_mode_im[i]);
    }
    std::vector<double> h_aux_re(naux * ng, 0.0);
    std::vector<double> h_aux_im(naux * ng, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ng, rank, df.metric_inv_sqrt.data(), diff_mode_re.data(),
                     h_aux_re.data(), 1.0, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ng, rank, df.metric_inv_sqrt.data(), diff_mode_im.data(),
                     h_aux_im.data(), 1.0, 0.0);

    // 1b. Auxiliary-center LR 3c + 2c nuclear gradient:
    //   sum_P sum_G wg * Re[(i G chi_P(G))^* * H_aux[P, G]]
    // = sum_P sum_G wg * G * (chi_P_re * H_aux_im - chi_P_im * H_aux_re).
    if (need_grad) {
      for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
        const auto& shp = aux_shells[sp];
        double gx_a = 0.0, gy_a = 0.0, gz_a = 0.0;
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          const double* pr = ft_aux_re.data() + p_idx * ng;
          const double* pi = ft_aux_im.data() + p_idx * ng;
          const double* hr = h_aux_re.data() + p_idx * ng;
          const double* hi = h_aux_im.data() + p_idx * ng;
          for (std::size_t ig = 0; ig < ng; ++ig) {
            const double fac = g_weights[ig] * (pr[ig] * hi[ig] - pi[ig] * hr[ig]);
            gx_a += fac * gx[ig];
            gy_a += fac * gy[ig];
            gz_a += fac * gz[ig];
          }
        }
        (*grad_out)[3u * shp.atom_index] += gx_a;
        (*grad_out)[3u * shp.atom_index + 1u] += gy_a;
        (*grad_out)[3u * shp.atom_index + 2u] += gz_a;
      }
    }

    // 1c. Kernel/volume + auxiliary-FT G-derivative strain contributions.
    if (need_strain) {
      for (std::size_t ig = 0; ig < ng; ++ig) {
        double term_3c = 0.0;
        double term_2c = 0.0;
        for (std::size_t r = 0; r < rank; ++r) {
          const double fr = f_mode_re[r * ng + ig];
          const double fi = f_mode_im[r * ng + ig];
          term_3c += fr * rho_mode_re[r * ng + ig] + fi * rho_mode_im[r * ng + ig];
          term_2c += fr * xf_re[r * ng + ig] + fi * xf_im[r * ng + ig];
        }
        const double e_g = g_weights[ig] * (-0.5 * ax * term_3c + 0.25 * ax * term_2c);
        const double k_g = 2.0 * (1.0 / g2[ig] + inv_4w2);
        const double gv[3]{gx[ig], gy[ig], gz[ig]};
        for (int a = 0; a < 3; ++a) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + a)] -= e_g;
          for (int b = 0; b < 3; ++b) {
            (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += e_g * k_g * gv[a] * gv[b];
          }
        }
      }

      // Auxiliary FT G-derivative: sum_P sum_G wg * Re[(-G_a d chi_P / d G_b)^* * H_aux[P, G]].
      for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
        const auto& shp = aux_shells[sp];
        const std::size_t np_cart = shp.cart_components.size();
        // Transform H_aux[P, ig] -> Cartesian H_cart[ci, ig].
        std::vector<double> hc_re(np_cart * ng, 0.0);
        std::vector<double> hc_im(np_cart * ng, 0.0);
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          const double* hr = h_aux_re.data() + p_idx * ng;
          const double* hi = h_aux_im.data() + p_idx * ng;
          for (std::size_t ci = 0; ci < np_cart; ++ci) {
            const double w = shp.cart_to_ao[ap * np_cart + ci];
            if (w == 0.0) continue;
            double* dr = hc_re.data() + ci * ng;
            double* di = hc_im.data() + ci * ng;
            for (std::size_t ig = 0; ig < ng; ++ig) {
              dr[ig] += w * hr[ig];
              di[ig] += w * hi[ig];
            }
          }
        }
        auto mul3 = [](double xr, double xi, double yr, double yi, double zr, double zi,
                       double& out_r, double& out_i) {
          const double xyr = xr * yr - xi * yi;
          const double xyi = xr * yi + xi * yr;
          out_r = xyr * zr - xyi * zi;
          out_i = xyr * zi + xyi * zr;
        };
        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double a_exp = shp.primitives[ip].exponent;
          const double pre = shp.primitives[ip].coefficient * std::pow(kPi / a_exp, 1.5);
          const double inv_4a = 0.25 / a_exp;
          const double inv_2a = 0.5 / a_exp;
          const auto& ep = aux_hermites[sp][ip];
          for (std::size_t ig = 0; ig < ng; ++ig) {
            const double g_decay = std::exp(-g2[ig] * inv_4a);
            if (g_decay < 1.0e-18) continue;
            const double ga =
                gx[ig] * shp.center[0] + gy[ig] * shp.center[1] + gz[ig] * shp.center[2];
            const double scale = pre * g_decay;
            const double cga = scale * std::cos(ga);
            const double sga = scale * std::sin(ga);
            const double gv[3]{gx[ig], gy[ig], gz[ig]};
            for (std::size_t ci = 0; ci < np_cart; ++ci) {
              const double hr = hc_re[ci * ng + ig];
              const double hi = hc_im[ci * ng + ig];
              if (hr == 0.0 && hi == 0.0) continue;
              const auto& lc = shp.cart_components[ci];
              double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
              hermite_fourier_1d(ep, lc[0], 0u, gx[ig], fx_r, fx_i);
              hermite_fourier_1d(ep, lc[1], 0u, gy[ig], fy_r, fy_i);
              hermite_fourier_1d(ep, lc[2], 0u, gz[ig], fz_r, fz_i);
              double h_r, h_i;
              mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, h_r, h_i);
              double dhr[3]{0.0, 0.0, 0.0};
              double dhi[3]{0.0, 0.0, 0.0};
              if (lc[0] + lc[1] + lc[2] > 0u) {
                double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
                hermite_fourier_1d_deriv_g(ep, lc[0], 0u, gx[ig], dgx1_r, dgx1_i);
                hermite_fourier_1d_deriv_g(ep, lc[1], 0u, gy[ig], dgy1_r, dgy1_i);
                hermite_fourier_1d_deriv_g(ep, lc[2], 0u, gz[ig], dgz1_r, dgz1_i);
                mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, dhr[0], dhi[0]);
                mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, dhr[1], dhi[1]);
                mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, dhr[2], dhi[2]);
              }
              const double f0_r = h_r * cga - h_i * sga;
              const double f0_i = h_r * sga + h_i * cga;
              const double wg = g_weights[ig];
              for (int b = 0; b < 3; ++b) {
                const double df_r = (dhr[b] * cga - dhi[b] * sga) - inv_2a * gv[b] * f0_r;
                const double df_i = (dhr[b] * sga + dhi[b] * cga) - inv_2a * gv[b] * f0_i;
                const double dot = df_r * hr + df_i * hi;
                for (int a = 0; a < 3; ++a) {
                  (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += -wg * gv[a] * dot;
                }
              }
            }
          }
        }
      }
    }
  }

  // --- 2. G = 0 background derivatives for Gamma exchange ---------------------
  // 3c bg: (-ax/2) * bg_prefactor * sum_P Q_P * Tr[Gamma_P * S]
  // 2c bg: (+ax/4) * bg_prefactor * sum_{R,S} Q_R * Lambda_{R,S} * Q_S
  {
    std::vector<double> d_bg(nbf * nbf, 0.0);
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const std::size_t pair = mu * (mu + 1u) / 2u + nu;
        const double* gp = gamma_3c.data() + pair * naux;
        double acc = 0.0;
        for (std::size_t p = 0; p < naux; ++p) acc += aux_monopoles[p] * gp[p];
        const double val = (-0.5 * ax * bg_prefactor) * acc;
        d_bg[mu * nbf + nu] = val;
        d_bg[nu * nbf + mu] = val;
      }
    }
    // Nuclear & strain derivatives of Tr[d_bg * dS] + Tr[d_bg * S] for volume term.
    double tr_dbg_s = 0.0;
    for (std::size_t si = 0; si < orb_shells.size(); ++si) {
      const auto& sha = orb_shells[si];
      const std::size_t na_cart = sha.cart_components.size();
      for (std::size_t sj = 0; sj <= si; ++sj) {
        const auto& shb = orb_shells[sj];
        const std::size_t nb_cart = shb.cart_components.size();
        const double sym_fac = (si == sj) ? 1.0 : 2.0;
        std::vector<double> d_cart(na_cart * nb_cart, 0.0);
        bool any_d = false;
        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            const double val = sym_fac * d_bg[mu * nbf + nu];
            if (val == 0.0) continue;
            any_d = true;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                d_cart[ca * nb_cart + cb] += val * wa * shb.cart_to_ao[ab * nb_cart + cb];
              }
            }
          }
        }
        if (!any_d) continue;

        const auto base_ba = min_image_displacement(cell, shb.center, sha.center);
        const std::array<double, 3> shift_b0{
            sha.center[0] + base_ba[0] - shb.center[0],
            sha.center[1] + base_ba[1] - shb.center[1],
            sha.center[2] + base_ba[2] - shb.center[2],
        };
        const double pair_alpha_eff =
            (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
        const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

        for (const auto& tr : orb_pair_trans) {
          const std::array<double, 3> bpos{
              shb.center[0] + shift_b0[0] + tr.vector[0],
              shb.center[1] + shift_b0[1] + tr.vector[1],
              shb.center[2] + shift_b0[2] + tr.vector[2],
          };
          const double dx = sha.center[0] - bpos[0];
          const double dy = sha.center[1] - bpos[1];
          const double dz = sha.center[2] - bpos[2];
          const double ab2 = dx * dx + dy * dy + dz * dz;
          if (ab2 > pair_rcut_sq) continue;
          const double d_vec[3]{dx, dy, dz};

          for (const auto& pa : sha.primitives) {
            for (const auto& pb : shb.primitives) {
              const double p = pa.exponent + pb.exponent;
              const double mu_exp = (pa.exponent * pb.exponent) / p;
              if (mu_exp * ab2 > log_tol + 4.0) continue;
              const double ov_pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
              const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[0], bpos[0]);
              const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[1], bpos[1]);
              const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[2], bpos[2]);
              double ga[3]{0.0, 0.0, 0.0};
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double w = ov_pre * d_cart[ca * nb_cart + cb];
                  if (w == 0.0) continue;
                  const auto& lb = shb.cart_components[cb];
                  const double sx = ex.at(la[0], lb[0], 0);
                  const double sy = ey.at(la[1], lb[1], 0);
                  const double sz = ez.at(la[2], lb[2], 0);
                  if (need_strain) tr_dbg_s += w * sx * sy * sz;
                  const double dsx = hermite_deriv_a(ex, la[0], lb[0], 0, pa.exponent);
                  const double dsy = hermite_deriv_a(ey, la[1], lb[1], 0, pa.exponent);
                  const double dsz = hermite_deriv_a(ez, la[2], lb[2], 0, pa.exponent);
                  ga[0] += w * dsx * sy * sz;
                  ga[1] += w * sx * dsy * sz;
                  ga[2] += w * sx * sy * dsz;
                }
              }
              if (need_grad && sha.atom_index != shb.atom_index) {
                (*grad_out)[3u * sha.atom_index] += ga[0];
                (*grad_out)[3u * sha.atom_index + 1u] += ga[1];
                (*grad_out)[3u * sha.atom_index + 2u] += ga[2];
                (*grad_out)[3u * shb.atom_index] -= ga[0];
                (*grad_out)[3u * shb.atom_index + 1u] -= ga[1];
                (*grad_out)[3u * shb.atom_index + 2u] -= ga[2];
              }
              if (need_strain) {
                for (int a = 0; a < 3; ++a) {
                  for (int b = 0; b < 3; ++b) {
                    (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += ga[a] * d_vec[b];
                  }
                }
              }
            }
          }
        }
      }
    }
    if (need_strain) {
      double q_lam_q = 0.0;
      for (std::size_t r = 0; r < naux; ++r) {
        const double qr = aux_monopoles[r];
        if (qr == 0.0) continue;
        for (std::size_t s = 0; s < naux; ++s) {
          q_lam_q += qr * lambda_2c[r * naux + s] * aux_monopoles[s];
        }
      }
      // d(1/V)/d(eps_{aa}) = -1/V:
      //   3c bg: tr_dbg_s = (-ax/2)*bg_prefactor * sum Q_P Tr[Gamma_P S] -> -tr_dbg_s
      //   2c bg: (+ax/4)*bg_prefactor * q_lam_q -> -(+ax/4)*bg_prefactor * q_lam_q
      const double bg_vol = -tr_dbg_s - (0.25 * ax * bg_prefactor) * q_lam_q;
      (*strain_grad_out)[0] += bg_vol;
      (*strain_grad_out)[4] += bg_vol;
      (*strain_grad_out)[8] += bg_vol;
    }
  }

  // --- 3. Real-space short-range 2-center derivative +(ax/4) Tr[Lambda dM^SR] ---
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> tasks_2c;
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const std::size_t sq_end = need_strain ? (sp + 1u) : sp;
    for (std::size_t sq = 0; sq < sq_end; ++sq) {
      if (need_strain || aux_shells[sp].atom_index != aux_shells[sq].atom_index) {
        tasks_2c.push_back({sp, sq});
      }
    }
  }

  std::atomic<bool> failed_exx{false};
  std::mutex err_mutex_exx;

  if (!tasks_2c.empty()) {
    const unsigned nthreads_2c =
        static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks_2c.size()));
    std::vector<std::vector<double>> tls_g2;
    if (need_grad) tls_g2.assign(nthreads_2c, std::vector<double>(3u * nat, 0.0));
    std::vector<std::array<double, 9>> tls_s2(nthreads_2c, std::array<double, 9>{});
    detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g2[tid].data() : nullptr;
      auto& ls = tls_s2[tid];
      std::vector<double> r_scratch, r0, r_sum, lam_cart;
      std::vector<double> r_vec_sum[3];
      for (std::size_t idx = tid; idx < tasks_2c.size(); idx += nt) {
        if (failed_exx.load(std::memory_order_relaxed)) return;
        const std::size_t sp = tasks_2c[idx].sp;
        const std::size_t sq = tasks_2c[idx].sq;
        const auto& shp = aux_shells[sp];
        const auto& shq = aux_shells[sq];
        const std::size_t np_cart = shp.cart_components.size();
        const std::size_t nq_cart = shq.cart_components.size();
        const unsigned lmax = shp.l + shq.l + 1u;
        if (lmax > kMaxRangeOrder) {
          std::lock_guard<std::mutex> lk(err_mutex_exx);
          error = "periodic RS-GDF 2-center exchange gradient angular momentum exceeds bound";
          failed_exx.store(true, std::memory_order_relaxed);
          return;
        }
        const double pair_fac = (sp == sq) ? (0.25 * ax) : (0.5 * ax);
        lam_cart.assign(np_cart * nq_cart, 0.0);
        bool any_lam = false;
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
            const std::size_t q_idx = shq.ao_begin + aq;
            const double lv = pair_fac * lambda_2c[p_idx * naux + q_idx];
            if (lv == 0.0) continue;
            any_lam = true;
            for (std::size_t ci = 0; ci < np_cart; ++ci) {
              const double wp = shp.cart_to_ao[ap * np_cart + ci];
              if (wp == 0.0) continue;
              for (std::size_t cj = 0; cj < nq_cart; ++cj) {
                lam_cart[ci * nq_cart + cj] += lv * wp * shq.cart_to_ao[aq * nq_cart + cj];
              }
            }
          }
        }
        if (!any_lam) continue;

        const unsigned rdim = lmax + 1u;
        const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
        const auto base_pq = min_image_displacement(cell, shp.center, shq.center);
        const unsigned pdim = shp.l + 1u;
        const unsigned qdim = shq.l + 1u;
        const std::size_t hp_size = static_cast<std::size_t>(pdim) * pdim * pdim;
        const std::size_t hq_size = static_cast<std::size_t>(qdim) * qdim * qdim;
        std::vector<double> hpq(hp_size * hq_size, 0.0);

        double gp_tot[3]{0.0, 0.0, 0.0};
        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double gp = shp.primitives[ip].exponent;
          const double cp = shp.primitives[ip].coefficient;
          const auto& ep = aux_hermites[sp][ip];
          for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
            const double gq = shq.primitives[iq].exponent;
            const double cq = shq.primitives[iq].coefficient;
            const auto& eq = aux_hermites[sq][iq];

            const double rho = (gp * gq) / (gp + gq);
            const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
            const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
            const double pcut_sq = pcut * pcut;
            const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
            const double pre =
                cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

            r_sum.assign(r_size, 0.0);
            if (need_strain) {
              for (int b = 0; b < 3; ++b) r_vec_sum[b].assign(r_size, 0.0);
            }
            bool any = false;
            for (const auto& tr : trans_2c) {
              if (tr.norm_squared > tr_break_sq) break;
              const double rx = base_pq[0] - tr.vector[0];
              const double ry = base_pq[1] - tr.vector[1];
              const double rz = base_pq[2] - tr.vector[2];
              const double r2 = rx * rx + ry * ry + rz * rz;
              if (r2 > pcut_sq) continue;
              if (r2 < kZeroDistEps * kZeroDistEps && shp.atom_index == shq.atom_index) continue;
              if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                std::lock_guard<std::mutex> lk(err_mutex_exx);
                error = "short-range 2c moment failed in periodic RS-GDF exchange gradient";
                failed_exx.store(true, std::memory_order_relaxed);
                return;
              }
              if (need_grad && shp.atom_index != shq.atom_index) {
                for (std::size_t k = 0; k < r_size; ++k) r_sum[k] += r0[k];
              }
              if (need_strain) {
                for (std::size_t k = 0; k < r_size; ++k) {
                  const double rv = r0[k];
                  r_vec_sum[0][k] += rx * rv;
                  r_vec_sum[1][k] += ry * rv;
                  r_vec_sum[2][k] += rz * rv;
                }
              }
              any = true;
            }
            if (!any) continue;

            std::fill(hpq.begin(), hpq.end(), 0.0);
            for (std::size_t ci = 0; ci < np_cart; ++ci) {
              const auto& lp = shp.cart_components[ci];
              for (std::size_t cj = 0; cj < nq_cart; ++cj) {
                const double w = pre * lam_cart[ci * nq_cart + cj];
                if (w == 0.0) continue;
                const auto& lq = shq.cart_components[cj];
                for (unsigned tx = 0; tx <= lp[0]; ++tx) {
                  const double etx = w * ep.at(lp[0], 0, tx);
                  if (etx == 0.0) continue;
                  for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                    const double ety = etx * ep.at(lp[1], 0, ty);
                    if (ety == 0.0) continue;
                    for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                      const double etz = ety * ep.at(lp[2], 0, tz);
                      if (etz == 0.0) continue;
                      const std::size_t pidx =
                          (static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz;
                      for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                        const double egx = etz * eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                        if (egx == 0.0) continue;
                        for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                          const double egy =
                              egx * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                          if (egy == 0.0) continue;
                          for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                            const std::size_t qidx =
                                (static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t;
                            hpq[pidx * hq_size + qidx] +=
                                egy * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            const bool do_grad_pair = (need_grad && shp.atom_index != shq.atom_index);
            for (unsigned tx = 0; tx <= shp.l; ++tx) {
              for (unsigned ty = 0; ty <= shp.l - tx; ++ty) {
                for (unsigned tz = 0; tz <= shp.l - tx - ty; ++tz) {
                  const std::size_t pidx = (static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz;
                  for (unsigned gx_t = 0; gx_t <= shq.l; ++gx_t) {
                    for (unsigned gy_t = 0; gy_t <= shq.l - gx_t; ++gy_t) {
                      for (unsigned gz_t = 0; gz_t <= shq.l - gx_t - gy_t; ++gz_t) {
                        const std::size_t qidx =
                            (static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t;
                        const double w = hpq[pidx * hq_size + qidx];
                        if (w == 0.0) continue;
                        const unsigned xt = tx + gx_t;
                        const unsigned yt = ty + gy_t;
                        const unsigned zt = tz + gz_t;
                        const std::size_t ix =
                            ((static_cast<std::size_t>(xt + 1u) * rdim + yt) * rdim) + zt;
                        const std::size_t iy =
                            ((static_cast<std::size_t>(xt) * rdim + (yt + 1u)) * rdim) + zt;
                        const std::size_t iz =
                            ((static_cast<std::size_t>(xt) * rdim + yt) * rdim) + (zt + 1u);
                        if (do_grad_pair) {
                          gp_tot[0] += w * r_sum[ix];
                          gp_tot[1] += w * r_sum[iy];
                          gp_tot[2] += w * r_sum[iz];
                        }
                        if (need_strain) {
                          for (int b = 0; b < 3; ++b) {
                            ls[static_cast<std::size_t>(0 * 3 + b)] += w * r_vec_sum[b][ix];
                            ls[static_cast<std::size_t>(1 * 3 + b)] += w * r_vec_sum[b][iy];
                            ls[static_cast<std::size_t>(2 * 3 + b)] += w * r_vec_sum[b][iz];
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
        if (need_grad && shp.atom_index != shq.atom_index) {
          lg[3u * shp.atom_index] += gp_tot[0];
          lg[3u * shp.atom_index + 1u] += gp_tot[1];
          lg[3u * shp.atom_index + 2u] += gp_tot[2];
          lg[3u * shq.atom_index] -= gp_tot[0];
          lg[3u * shq.atom_index + 1u] -= gp_tot[1];
          lg[3u * shq.atom_index + 2u] -= gp_tot[2];
        }
      }
    });
    if (failed_exx.load(std::memory_order_relaxed)) return false;
    for (unsigned t = 0; t < nthreads_2c; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g2[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s2[t][k];
      }
    }
  }

  // --- 4. Real-space short-range 3-center derivative -(ax/2) sum_P Tr[Gamma_P d(mu nu|P)^SR] ---
  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  std::size_t total_aux_prims = 0;
  std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    aux_prim_offsets[sp] = total_aux_prims;
    total_aux_prims += aux_shells[sp].primitives.size();
  }
  aux_prim_offsets[aux_shells.size()] = total_aux_prims;

  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), orb_tasks.size()));
  std::vector<std::vector<double>> tls_g3;
  if (need_grad) tls_g3.assign(nthreads_3c, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_s3(nthreads_3c, std::array<double, 9>{});

  if (!orb_tasks.empty()) {
    detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g3[tid].data() : nullptr;
      auto& ls = tls_s3[tid];
      std::vector<double> r_scratch, r0, r_sum;
      std::vector<double> r_vec_sum[3];
      std::vector<double> g_cart;
      std::vector<double> pcut_sq_cache(total_aux_prims);
      std::vector<double> tr_c_break_sq_cache(total_aux_prims);
      std::vector<double> pre_factor_cache(total_aux_prims);

      for (std::size_t tidx = tid; tidx < orb_tasks.size(); tidx += nt) {
        if (failed_exx.load(std::memory_order_relaxed)) return;
        const std::size_t si = orb_tasks[tidx].si;
        const std::size_t sj = orb_tasks[tidx].sj;
        const auto& sha = orb_shells[si];
        const auto& shb = orb_shells[sj];
        const std::size_t na_cart = sha.cart_components.size();
        const std::size_t nb_cart = shb.cart_components.size();
        const std::size_t nab_cart = na_cart * nb_cart;

        const auto base_ba = min_image_displacement(cell, shb.center, sha.center);
        const std::array<double, 3> shift_b0{
            sha.center[0] + base_ba[0] - shb.center[0],
            sha.center[1] + base_ba[1] - shb.center[1],
            sha.center[2] + base_ba[2] - shb.center[2],
        };

        // Precompute Cartesian-transformed (-ax/2) * (2 - delta_{mu,nu}) * Gamma[mu, nu, P]
        // for all auxiliary functions P in one block [nab_cart x naux].
        // Wait: transform per-aux shell inside the loop to keep memory tiny.
        std::vector<double> g_ao_cart(nab_cart * naux, 0.0);
        bool any_g = false;
        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t nu = shb.ao_begin + ab;
            if (mu < nu) continue;
            const std::size_t pair = mu * (mu + 1u) / 2u + nu;
            const double sym_fac = (mu == nu) ? (-0.5 * ax) : (-ax);
            const double* gp = gamma_3c.data() + pair * naux;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = sym_fac * wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                any_g = true;
                double* dst = g_ao_cart.data() + (ca * nb_cart + cb) * naux;
                for (std::size_t p = 0; p < naux; ++p) dst[p] += w * gp[p];
              }
            }
          }
        }
        if (!any_g) continue;

        const unsigned lab_grad = sha.l + shb.l + 1u;
        const unsigned hdim = lab_grad + 1u;
        const std::size_t h_size = static_cast<std::size_t>(hdim) * hdim * hdim;

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu_exp = (pa.exponent * pb.exponent) / p;
            const double cab = pa.coefficient * pb.coefficient;
            const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu_exp, 1.0e-12);
            const double prim_tr_b_break_sq =
                (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t base_off = aux_prim_offsets[sp];
              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const double cp = shp.primitives[ip].coefficient;
                const double rho = (p * gp) / (p + gp);
                const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
                const double pcut = search_erfc_cutoff(eff_w, tol, lab_grad + shp.l);
                pcut_sq_cache[base_off + ip] = pcut * pcut;
                tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
                pre_factor_cache[base_off + ip] =
                    cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
              }
            }

            const double alpha_over_p = pa.exponent / p;
            const double beta_over_p = pb.exponent / p;

            for (const auto& tr_b : orb_pair_trans) {
              if (tr_b.norm_squared > prim_tr_b_break_sq) break;
              const std::array<double, 3> bpos{
                  shb.center[0] + shift_b0[0] + tr_b.vector[0],
                  shb.center[1] + shift_b0[1] + tr_b.vector[1],
                  shb.center[2] + shift_b0[2] + tr_b.vector[2],
              };
              const double dx = sha.center[0] - bpos[0];
              const double dy = sha.center[1] - bpos[1];
              const double dz = sha.center[2] - bpos[2];
              const double ab2 = dx * dx + dy * dy + dz * dz;
              if (ab2 > prim_ab_cut_sq) continue;
              const double d_vec[3]{dx, dy, dz};

              const std::array<double, 3> p_center{
                  (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                  (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                  (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
              };
              const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[0], bpos[0]);
              const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[1], bpos[1]);
              const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[2], bpos[2]);

              for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
                const auto& shp = aux_shells[sp];
                const bool all_same_atom =
                    (sha.atom_index == shb.atom_index && sha.atom_index == shp.atom_index);
                if (!need_strain && all_same_atom) continue;
                const unsigned lmax = lab_grad + shp.l;
                if (lmax > kMaxRangeOrder) {
                  std::lock_guard<std::mutex> lk(err_mutex_exx);
                  error = "periodic RS-GDF 3c exchange gradient angular momentum exceeds bound";
                  failed_exx.store(true, std::memory_order_relaxed);
                  return;
                }
                const std::size_t np_cart = shp.cart_components.size();
                // Contract aux AO -> Cartesian for this shell: g_cart[ab_c, cp_i].
                g_cart.assign(nab_cart * np_cart, 0.0);
                for (std::size_t ab_c = 0; ab_c < nab_cart; ++ab_c) {
                  const double* src = g_ao_cart.data() + ab_c * naux + shp.ao_begin;
                  double* dst = g_cart.data() + ab_c * np_cart;
                  for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                    const double val = src[ap];
                    if (val == 0.0) continue;
                    for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                      dst[cp_i] += val * shp.cart_to_ao[ap * np_cart + cp_i];
                    }
                  }
                }

                const unsigned rdim = lmax + 1u;
                const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
                const unsigned pdim = shp.l + 1u;
                const auto base_pc = min_image_displacement(cell, p_center, shp.center);
                const std::size_t base_off = aux_prim_offsets[sp];

                // Pre-contract Hermite derivatives for each aux Cartesian component cp_i!
                std::vector<double> h_dax(np_cart * h_size, 0.0);
                std::vector<double> h_day(np_cart * h_size, 0.0);
                std::vector<double> h_daz(np_cart * h_size, 0.0);
                std::vector<double> h_dbx(np_cart * h_size, 0.0);
                std::vector<double> h_dby(np_cart * h_size, 0.0);
                std::vector<double> h_dbz(np_cart * h_size, 0.0);
                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const auto& lb = shb.cart_components[cb];
                    const double* gc = g_cart.data() + (ca * nb_cart + cb) * np_cart;
                    const unsigned tx_m = la[0] + lb[0] + 1u;
                    const unsigned ty_m = la[1] + lb[1] + 1u;
                    const unsigned tz_m = la[2] + lb[2] + 1u;
                    for (unsigned tx = 0; tx <= tx_m; ++tx) {
                      const double et = ex.at(la[0], lb[0], tx);
                      const double dat = hermite_deriv_a(ex, la[0], lb[0], tx, pa.exponent);
                      const double dbt = hermite_deriv_b(ex, la[0], lb[0], tx, pb.exponent);
                      if (et == 0.0 && dat == 0.0 && dbt == 0.0) continue;
                      for (unsigned ty = 0; ty <= ty_m; ++ty) {
                        const double eu = ey.at(la[1], lb[1], ty);
                        const double dau = hermite_deriv_a(ey, la[1], lb[1], ty, pa.exponent);
                        const double dbu = hermite_deriv_b(ey, la[1], lb[1], ty, pb.exponent);
                        if (eu == 0.0 && dau == 0.0 && dbu == 0.0) continue;
                        const std::size_t off = (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                        for (unsigned tz = 0; tz <= tz_m; ++tz) {
                          const double ev = ez.at(la[2], lb[2], tz);
                          const double dav = hermite_deriv_a(ez, la[2], lb[2], tz, pa.exponent);
                          const double dbv = hermite_deriv_b(ez, la[2], lb[2], tz, pb.exponent);
                          if (ev == 0.0 && dav == 0.0 && dbv == 0.0) continue;
                          const double c_ax = dat * eu * ev;
                          const double c_ay = et * dau * ev;
                          const double c_az = et * eu * dav;
                          const double c_bx = dbt * eu * ev;
                          const double c_by = et * dbu * ev;
                          const double c_bz = et * eu * dbv;
                          const std::size_t idx_h = off + tz;
                          for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                            const double dm = gc[cp_i];
                            if (dm == 0.0) continue;
                            const std::size_t hbase = cp_i * h_size + idx_h;
                            h_dax[hbase] += dm * c_ax;
                            h_day[hbase] += dm * c_ay;
                            h_daz[hbase] += dm * c_az;
                            h_dbx[hbase] += dm * c_bx;
                            h_dby[hbase] += dm * c_by;
                            h_dbz[hbase] += dm * c_bz;
                          }
                        }
                      }
                    }
                  }
                }

                double ga[3]{0.0, 0.0, 0.0};
                double gb[3]{0.0, 0.0, 0.0};
                for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                  const double gp = shp.primitives[ip].exponent;
                  const double rho = (p * gp) / (p + gp);
                  const double pcut_sq = pcut_sq_cache[base_off + ip];
                  const double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                  const double pre = pre_factor_cache[base_off + ip];
                  const auto& ep = aux_hermites[sp][ip];

                  r_sum.assign(r_size, 0.0);
                  if (need_strain) {
                    for (int b = 0; b < 3; ++b) r_vec_sum[b].assign(r_size, 0.0);
                  }
                  bool any = false;
                  for (const auto& tr_c : trans_3c) {
                    if (tr_c.norm_squared > tr_c_break_sq) break;
                    const double rx = base_pc[0] - tr_c.vector[0];
                    const double ry = base_pc[1] - tr_c.vector[1];
                    const double rz = base_pc[2] - tr_c.vector[2];
                    if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                    if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                      std::lock_guard<std::mutex> lk(err_mutex_exx);
                      error = "short-range 3c moment failed in periodic RS-GDF exchange gradient";
                      failed_exx.store(true, std::memory_order_relaxed);
                      return;
                    }
                    for (std::size_t k = 0; k < r_size; ++k) r_sum[k] += r0[k];
                    if (need_strain) {
                      for (std::size_t k = 0; k < r_size; ++k) {
                        const double rv = r0[k];
                        r_vec_sum[0][k] += rx * rv;
                        r_vec_sum[1][k] += ry * rv;
                        r_vec_sum[2][k] += rz * rv;
                      }
                    }
                    any = true;
                  }
                  if (!any) continue;

                  // Contract each aux Cartesian component cp_i with its Hermite factors.
                  for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                    const auto& lc = shp.cart_components[cp_i];
                    const std::size_t p_size = static_cast<std::size_t>(pdim) * pdim * pdim;
                    std::vector<double> hc(p_size, 0.0);
                    for (unsigned gx_t = 0; gx_t <= lc[0]; ++gx_t) {
                      const double egx = ep.at(lc[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                      if (egx == 0.0) continue;
                      for (unsigned gy_t = 0; gy_t <= lc[1]; ++gy_t) {
                        const double egy = egx * ep.at(lc[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                        if (egy == 0.0) continue;
                        for (unsigned gz_t = 0; gz_t <= lc[2]; ++gz_t) {
                          hc[(static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim + gz_t] =
                              egy * ep.at(lc[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                        }
                      }
                    }
                    const double* hax = h_dax.data() + cp_i * h_size;
                    const double* hay = h_day.data() + cp_i * h_size;
                    const double* haz = h_daz.data() + cp_i * h_size;
                    const double* hbx = h_dbx.data() + cp_i * h_size;
                    const double* hby = h_dby.data() + cp_i * h_size;
                    const double* hbz = h_dbz.data() + cp_i * h_size;
                    for (unsigned tx = 0; tx <= lab_grad; ++tx) {
                      for (unsigned ty = 0; ty <= lab_grad - tx; ++ty) {
                        const std::size_t hoff = (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                        for (unsigned tz = 0; tz <= lab_grad - tx - ty; ++tz) {
                          const double dax = hax[hoff + tz];
                          const double day = hay[hoff + tz];
                          const double daz = haz[hoff + tz];
                          const double dbx = hbx[hoff + tz];
                          const double dby = hby[hoff + tz];
                          const double dbz = hbz[hoff + tz];
                          if (dax == 0.0 && day == 0.0 && daz == 0.0 && dbx == 0.0 && dby == 0.0 &&
                              dbz == 0.0) {
                            continue;
                          }
                          double r_acc = 0.0;
                          double rv_acc[3]{0.0, 0.0, 0.0};
                          for (unsigned gx_t = 0; gx_t <= lc[0]; ++gx_t) {
                            for (unsigned gy_t = 0; gy_t <= lc[1]; ++gy_t) {
                              const std::size_t roff =
                                  (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                              const std::size_t coff =
                                  (static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim;
                              for (unsigned gz_t = 0; gz_t <= lc[2]; ++gz_t) {
                                const double cval = hc[coff + gz_t];
                                if (cval == 0.0) continue;
                                const std::size_t ridx = roff + tz + gz_t;
                                r_acc += cval * r_sum[ridx];
                                if (need_strain) {
                                  rv_acc[0] += cval * r_vec_sum[0][ridx];
                                  rv_acc[1] += cval * r_vec_sum[1][ridx];
                                  rv_acc[2] += cval * r_vec_sum[2][ridx];
                                }
                              }
                            }
                          }
                          const double rv = pre * r_acc;
                          ga[0] += dax * rv;
                          ga[1] += day * rv;
                          ga[2] += daz * rv;
                          gb[0] += dbx * rv;
                          gb[1] += dby * rv;
                          gb[2] += dbz * rv;
                          if (need_strain) {
                            const double dab[3]{dax + dbx, day + dby, daz + dbz};
                            for (int a = 0; a < 3; ++a) {
                              for (int b = 0; b < 3; ++b) {
                                ls[static_cast<std::size_t>(3 * a + b)] +=
                                    dab[a] * (pre * rv_acc[b]);
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }

                if (need_grad && !all_same_atom) {
                  lg[3u * sha.atom_index] += ga[0];
                  lg[3u * sha.atom_index + 1u] += ga[1];
                  lg[3u * sha.atom_index + 2u] += ga[2];
                  lg[3u * shb.atom_index] += gb[0];
                  lg[3u * shb.atom_index + 1u] += gb[1];
                  lg[3u * shb.atom_index + 2u] += gb[2];
                  lg[3u * shp.atom_index] -= ga[0] + gb[0];
                  lg[3u * shp.atom_index + 1u] -= ga[1] + gb[1];
                  lg[3u * shp.atom_index + 2u] -= ga[2] + gb[2];
                }
                if (need_strain) {
                  for (int a = 0; a < 3; ++a) {
                    const double d_rel_a = beta_over_p * ga[a] - alpha_over_p * gb[a];
                    for (int b = 0; b < 3; ++b) {
                      ls[static_cast<std::size_t>(3 * a + b)] += d_rel_a * d_vec[b];
                    }
                  }
                }
              }
            }
          }
        }
      }
    });
    if (failed_exx.load(std::memory_order_relaxed)) return false;
    for (unsigned t = 0; t < nthreads_3c; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g3[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s3[t][k];
      }
    }
  }
  return true;
}

namespace {

/** Real-symmetric 2n x 2n embedding eigensolver for complex Hermitian n x n matrix H = A + i B.
 * Extracts an exact complex orthonormal eigenbasis H * V = V * diag(values) with eigenvalues
 * sorted ascending, handling degenerate eigenspaces cleanly via complex Modified Gram-Schmidt. */
bool hermitian_eigen_real_embed(const std::vector<double>& h_re, const std::vector<double>& h_im,
                                std::size_t n, std::vector<double>& evals_out,
                                std::vector<double>& vecs_re_out, std::vector<double>& vecs_im_out,
                                std::string& error) {
  evals_out.clear();
  vecs_re_out.clear();
  vecs_im_out.clear();
  if (n == 0u) return true;

  const std::size_t n2 = 2u * n;
  std::vector<double> sym(n2 * n2, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double ar = 0.5 * (h_re[i * n + j] + h_re[j * n + i]);
      const double ai = 0.5 * (h_im[i * n + j] - h_im[j * n + i]);
      sym[i * n2 + j] = ar;
      sym[i * n2 + (n + j)] = -ai;
      sym[(n + i) * n2 + j] = ai;
      sym[(n + i) * n2 + (n + j)] = ar;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(sym), n2);
  if (eig.values.size() != n2 || eig.vectors.size() != n2 * n2) {
    error = "Hermitian real-embedded eigensolver returned invalid size";
    return false;
  }

  evals_out.reserve(n);
  vecs_re_out.assign(n * n, 0.0);
  vecs_im_out.assign(n * n, 0.0);

  // Extract n complex eigenvectors by grouping duplicated/degenerate real eigenspaces.
  std::size_t out_col = 0;
  std::size_t pos = 0;
  while (pos < n2 && out_col < n) {
    // Group contiguous eigenvalues within a tight cluster tolerance.
    const double base_ev = eig.values[pos];
    const double cluster_tol = 1.0e-8 * std::max(1.0, std::abs(base_ev));
    std::size_t end = pos + 1u;
    while (end < n2 && std::abs(eig.values[end] - base_ev) <= cluster_tol) {
      ++end;
    }
    const std::size_t cluster_size = end - pos;
    const std::size_t need_complex =
        std::min<std::size_t>(n - out_col, std::max<std::size_t>(1u, cluster_size / 2u));

    // Candidate complex vectors z_c = u_c + i v_c from columns [pos, end).
    std::vector<std::vector<double>> cand_re(cluster_size, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> cand_im(cluster_size, std::vector<double>(n, 0.0));
    for (std::size_t c = 0; c < cluster_size; ++c) {
      const std::size_t col = pos + c;
      for (std::size_t i = 0; i < n; ++i) {
        cand_re[c][i] = eig.vectors[i * n2 + col];
        cand_im[c][i] = eig.vectors[(n + i) * n2 + col];
      }
    }

    // Complex Modified Gram-Schmidt with pivoting by largest residual norm.
    // Pair each accepted vector with its own Rayleigh quotient Re(z^H H z)
    // and sort within the cluster so near-degenerate eigenvalues are never swapped.
    std::vector<bool> used(cluster_size, false);
    struct ClusterPair {
      double eval;
      std::vector<double> re;
      std::vector<double> im;
    };
    std::vector<ClusterPair> accepted;
    accepted.reserve(need_complex);
    for (std::size_t picked = 0; picked < need_complex; ++picked) {
      std::size_t best_c = cluster_size;
      double best_n2 = -1.0;
      for (std::size_t c = 0; c < cluster_size; ++c) {
        if (used[c]) continue;
        double nrm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          nrm2 += cand_re[c][i] * cand_re[c][i] + cand_im[c][i] * cand_im[c][i];
        }
        if (nrm2 > best_n2) {
          best_n2 = nrm2;
          best_c = c;
        }
      }
      if (best_c == cluster_size || best_n2 <= 1.0e-24) {
        error = "Hermitian real-embedded eigensolver failed to extract full complex eigenbasis";
        return false;
      }
      used[best_c] = true;
      const double inv_nrm = 1.0 / std::sqrt(best_n2);
      for (std::size_t i = 0; i < n; ++i) {
        cand_re[best_c][i] *= inv_nrm;
        cand_im[best_c][i] *= inv_nrm;
      }
      double rayleigh = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        const double zri = cand_re[best_c][i];
        const double zii = cand_im[best_c][i];
        double hzr = 0.0;
        double hzi = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          const double ar = 0.5 * (h_re[i * n + j] + h_re[j * n + i]);
          const double ai = 0.5 * (h_im[i * n + j] - h_im[j * n + i]);
          hzr += ar * cand_re[best_c][j] - ai * cand_im[best_c][j];
          hzi += ar * cand_im[best_c][j] + ai * cand_re[best_c][j];
        }
        rayleigh += zri * hzr + zii * hzi;
      }
      accepted.push_back({rayleigh, cand_re[best_c], cand_im[best_c]});

      // Orthogonalize remaining candidates in this cluster against the newly accepted vector.
      for (std::size_t c = 0; c < cluster_size; ++c) {
        if (used[c]) continue;
        double dot_r = 0.0;
        double dot_i = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          dot_r += cand_re[best_c][i] * cand_re[c][i] + cand_im[best_c][i] * cand_im[c][i];
          dot_i += cand_re[best_c][i] * cand_im[c][i] - cand_im[best_c][i] * cand_re[c][i];
        }
        for (std::size_t i = 0; i < n; ++i) {
          cand_re[c][i] -= dot_r * cand_re[best_c][i] - dot_i * cand_im[best_c][i];
          cand_im[c][i] -= dot_r * cand_im[best_c][i] + dot_i * cand_re[best_c][i];
        }
      }
    }
    std::sort(accepted.begin(), accepted.end(),
              [](const ClusterPair& lhs, const ClusterPair& rhs) { return lhs.eval < rhs.eval; });
    for (const auto& pair : accepted) {
      for (std::size_t i = 0; i < n; ++i) {
        vecs_re_out[i * n + out_col] = pair.re[i];
        vecs_im_out[i * n + out_col] = pair.im[i];
      }
      evals_out.push_back(pair.eval);
      ++out_col;
    }
    pos = end;
  }
  if (out_col != n) {
    error = "Hermitian real-embedded eigensolver extracted incomplete eigenbasis";
    return false;
  }
  return true;
}

/** Collect all full-sphere shifted reciprocal wavevectors k_G = G + q with
 * 0 < |G + q| <= rec_cut (omitting G + q == 0). */
bool collect_full_sphere_shifted_g_vectors(const core::PeriodicCell& cell,
                                           const std::array<double, 3>& q_cart, bool q_is_zero,
                                           double rec_cut, std::vector<core::ReciprocalVector>& out,
                                           std::string& error) {
  out.clear();
  const double q_norm =
      std::sqrt(q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]);
  std::vector<core::ReciprocalVector> raw_g;
  if (!cell.enumerate_reciprocal_vectors(rec_cut + q_norm + 1.0e-9, core::kDefaultMaxLatticeImages,
                                         raw_g, error)) {
    return false;
  }
  const double cut2 = rec_cut * rec_cut;
  out.reserve(raw_g.size() + 1u);
  if (!q_is_zero) {
    const double q2 = q_norm * q_norm;
    if (q2 > 1.0e-24 && q2 <= cut2) {
      core::ReciprocalVector gv{};
      gv.index = {0, 0, 0};
      gv.vector = q_cart;
      gv.norm_squared = q2;
      out.push_back(gv);
    }
  }
  for (const auto& gv : raw_g) {
    const double kx = gv.vector[0] + q_cart[0];
    const double ky = gv.vector[1] + q_cart[1];
    const double kz = gv.vector[2] + q_cart[2];
    const double k2 = kx * kx + ky * ky + kz * kz;
    if (k2 <= 1.0e-24 || k2 > cut2) continue;
    core::ReciprocalVector shifted{};
    shifted.index = gv.index;
    shifted.vector = {kx, ky, kz};
    shifted.norm_squared = k2;
    out.push_back(shifted);
  }
  return true;
}

/** Complex matrix multiply C = alpha * A * B + beta * C using split real/imaginary arrays. */
void complex_gemm_split(char trans_a, char trans_b, bool conj_a, bool conj_b, std::size_t m,
                        std::size_t n, std::size_t k, const double* a_re, const double* a_im,
                        const double* b_re, const double* b_im, double* c_re, double* c_im,
                        double alpha, double beta) {
  const double s_a = conj_a ? -1.0 : 1.0;
  const double s_b = conj_b ? -1.0 : 1.0;
  // Re(C) = beta*Re(C) + alpha * (A_re*B_re - (s_a*s_b)*A_im*B_im)
  // Im(C) = beta*Im(C) + alpha * (s_b*A_re*B_im + s_a*A_im*B_re)
  tensor::cpu_gemm(trans_a, trans_b, m, n, k, a_re, b_re, c_re, alpha, beta);
  tensor::cpu_gemm(trans_a, trans_b, m, n, k, a_im, b_im, c_re, -alpha * s_a * s_b, 1.0);
  tensor::cpu_gemm(trans_a, trans_b, m, n, k, a_re, b_im, c_im, alpha * s_b, beta);
  tensor::cpu_gemm(trans_a, trans_b, m, n, k, a_im, b_re, c_im, alpha * s_a, 1.0);
}

}  // namespace

bool PeriodicRsGdfKPointsExchange::build_exchange_k(
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    std::vector<std::vector<std::complex<double>>>& k_matrices_k, std::string& error) const {
  const std::vector<core::PeriodicKPoint>& kp_r = kpoints_right.empty() ? kpoints : kpoints_right;
  const std::size_t nk_l = kpoints.size();
  const std::size_t nk_r = kp_r.size();
  if (densities_k.size() != nk_r) {
    error = "PeriodicRsGdfKPointsExchange::build_exchange_k k-point count mismatch";
    return false;
  }
  for (std::size_t n = 0; n < nk_r; ++n) {
    if (densities_k[n].size() != nbf * nbf) {
      error = "PeriodicRsGdfKPointsExchange::build_exchange_k density size mismatch";
      return false;
    }
  }
  k_matrices_k.assign(nk_l, std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  if (nbf == 0u || nk_l == 0u || nk_r == 0u) return true;

  std::vector<std::vector<double>> d_re(nk_r, std::vector<double>(nbf * nbf, 0.0));
  std::vector<std::vector<double>> d_im(nk_r, std::vector<double>(nbf * nbf, 0.0));
  for (std::size_t n = 0; n < nk_r; ++n) {
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      d_re[n][i] = densities_k[n][i].real();
      d_im[n][i] = densities_k[n][i].imag();
    }
  }

  std::vector<double> t_re;
  std::vector<double> t_im;
  std::vector<double> k_re(nbf * nbf, 0.0);
  std::vector<double> k_im(nbf * nbf, 0.0);

  for (std::size_t m = 0; m < nk_l; ++m) {
    std::fill(k_re.begin(), k_re.end(), 0.0);
    std::fill(k_im.begin(), k_im.end(), 0.0);
    for (std::size_t n = 0; n < nk_r; ++n) {
      const std::size_t pidx = m * nk_r + n;
      const std::size_t rank = q_blocks[pair_to_q[pidx]].rank;
      if (rank == 0u) continue;
      const double wn = kp_r[n].weight;
      t_re.assign(nbf * rank * nbf, 0.0);
      t_im.assign(nbf * rank * nbf, 0.0);
      // T[(mu * rank + r), sig] = L(m,n)[(mu * rank + r), lam] * D(k_n)[lam, sig]
      complex_gemm_split('N', 'N', false, false, nbf * rank, nbf, nbf, l_pair_re[pidx].data(),
                         l_pair_im[pidx].data(), d_re[n].data(), d_im[n].data(), t_re.data(),
                         t_im.data(), 1.0, 0.0);
      // K(k_m)[mu, nu] += w_n * T[mu, (r, sig)] * L(m,n)^H[(r, sig), nu]
      complex_gemm_split('N', 'T', false, true, nbf, nbf, rank * nbf, t_re.data(), t_im.data(),
                         l_pair_re[pidx].data(), l_pair_im[pidx].data(), k_re.data(), k_im.data(),
                         wn, 1.0);
    }
    // Enforce exact Hermiticity K(k_m) = 0.5 * (K + K^H).
    for (std::size_t i = 0; i < nbf; ++i) {
      k_matrices_k[m][i * nbf + i] = std::complex<double>(k_re[i * nbf + i], 0.0);
      for (std::size_t j = 0; j < i; ++j) {
        const double re = 0.5 * (k_re[i * nbf + j] + k_re[j * nbf + i]);
        const double im = 0.5 * (k_im[i * nbf + j] - k_im[j * nbf + i]);
        k_matrices_k[m][i * nbf + j] = std::complex<double>(re, im);
        k_matrices_k[m][j * nbf + i] = std::complex<double>(re, -im);
      }
    }
  }
  return true;
}

namespace {

bool build_periodic_rs_gdf_kpoints_exchange_rect(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& kpoints_left,
    const std::vector<core::PeriodicKPoint>& kpoints_right,
    const std::vector<std::vector<std::complex<double>>>& overlap_left,
    const PeriodicGaussianOptions& options, PeriodicRsGdfKPointsExchange& out, std::string& error) {
  if (kpoints_left.empty() || kpoints_right.empty() || overlap_left.size() != kpoints_left.size()) {
    error = "periodic k-point RS-GDF exchange requires matching k-points and overlap matrices";
    return false;
  }
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  if (nbf == 0u || naux == 0u) {
    error = "periodic RS-GDF exchange requires non-empty orbital and auxiliary bases";
    return false;
  }
  const std::size_t nk_l = kpoints_left.size();
  const std::size_t nk_r = kpoints_right.size();
  for (std::size_t m = 0; m < nk_l; ++m) {
    if (overlap_left[m].size() != nbf * nbf) {
      error = "periodic k-point RS-GDF exchange overlap size mismatch";
      return false;
    }
  }
  for (const auto& s : orb_shells) {
    if (s.l > 4u) {
      error = "periodic RS-GDF exchange currently supports orbital shells through g (l <= 4)";
      return false;
    }
  }
  for (const auto& s : aux_shells) {
    if (s.l > 5u) {
      error = "periodic RS-GDF exchange currently supports auxiliary shells through h (l <= 5)";
      return false;
    }
  }

  // Reduce each k-point coordinate into [0, 1) before forming momentum transfers
  // q = wrap_{[-0.5, 0.5)}(k_right[n] - k_left[m]) so huge equivalent coordinates
  // (e.g. 1e308) never lose precision upon subtraction.
  const auto& recip = cell.reciprocal_lattice();
  auto wrap_unit = [](double x) {
    double w = x - std::floor(x);
    if (w >= 1.0 - 1.0e-12 || w < 1.0e-12) w = 0.0;
    return w;
  };
  auto wrap_mhalf_half = [](double x) {
    double w = x - std::round(x);
    if (std::abs(w - 0.5) <= 1.0e-11) w = -0.5;
    if (std::abs(w) <= 1.0e-12) w = 0.0;
    return w;
  };
  std::vector<std::array<double, 3>> k_unit_left(nk_l);
  for (std::size_t m = 0; m < nk_l; ++m) {
    k_unit_left[m] = {
        wrap_unit(kpoints_left[m].fractional[0]),
        wrap_unit(kpoints_left[m].fractional[1]),
        wrap_unit(kpoints_left[m].fractional[2]),
    };
  }
  std::vector<std::array<double, 3>> k_unit_right(nk_r);
  for (std::size_t n = 0; n < nk_r; ++n) {
    k_unit_right[n] = {
        wrap_unit(kpoints_right[n].fractional[0]),
        wrap_unit(kpoints_right[n].fractional[1]),
        wrap_unit(kpoints_right[n].fractional[2]),
    };
  }

  out = {};
  out.nbf = nbf;
  out.naux = naux;
  out.kpoints = kpoints_left;
  out.kpoints_right = kpoints_right;
  out.pair_to_q.assign(nk_l * nk_r, 0u);
  for (std::size_t m = 0; m < nk_l; ++m) {
    for (std::size_t n = 0; n < nk_r; ++n) {
      std::array<double, 3> qf{
          wrap_mhalf_half(k_unit_right[n][0] - k_unit_left[m][0]),
          wrap_mhalf_half(k_unit_right[n][1] - k_unit_left[m][1]),
          wrap_mhalf_half(k_unit_right[n][2] - k_unit_left[m][2]),
      };
      std::size_t found = out.q_blocks.size();
      for (std::size_t u = 0; u < out.q_blocks.size(); ++u) {
        if (std::abs(out.q_blocks[u].q_frac[0] - qf[0]) <= 1.0e-10 &&
            std::abs(out.q_blocks[u].q_frac[1] - qf[1]) <= 1.0e-10 &&
            std::abs(out.q_blocks[u].q_frac[2] - qf[2]) <= 1.0e-10) {
          found = u;
          break;
        }
      }
      if (found == out.q_blocks.size()) {
        PeriodicRsGdfKPointsExchange::QBlock qb{};
        qb.q_frac = qf;
        qb.is_zero = (std::abs(qf[0]) <= 1.0e-11 && std::abs(qf[1]) <= 1.0e-11 &&
                      std::abs(qf[2]) <= 1.0e-11);
        for (int c = 0; c < 3; ++c) {
          qb.q_cart[c] = qf[0] * recip[c] + qf[1] * recip[3 + c] + qf[2] * recip[6 + c];
        }
        out.q_blocks.push_back(std::move(qb));
      }
      out.pair_to_q[m * nk_r + n] = found;
    }
  }
  const std::size_t nq = out.q_blocks.size();

  // Fail closed on configured DF memory budget before allocating L(m, n) tensors.
  const std::size_t budget = options.df_memory_budget_bytes == 0u ? (512ull * 1024ull * 1024ull)
                                                                  : options.df_memory_budget_bytes;
  const std::size_t nbf2 = nbf * nbf;
  if (nbf2 > std::numeric_limits<std::size_t>::max() / naux ||
      nk_l * nk_r > std::numeric_limits<std::size_t>::max() / (2u * nbf2 * naux * sizeof(double))) {
    error = "periodic k-point RS-GDF exchange tensor extent overflows size_t";
    return false;
  }
  const std::size_t est_bytes =
      (2u * nk_l * nk_r * nbf2 * naux + 2u * nq * naux * naux) * sizeof(double);
  if (est_bytes > budget) {
    error = "periodic k-point RS-GDF exchange tensor exceeds configured memory budget";
    return false;
  }

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  if (!std::isfinite(options.exchange_sr_omega) || options.exchange_sr_omega < 0.0) {
    error = "periodic k-point RS-GDF exchange_sr_omega must be finite and non-negative";
    return false;
  }
  const bool is_sr = (options.exchange_sr_omega > 0.0);
  const double sr_omega = is_sr ? options.exchange_sr_omega : 0.0;
  double omega = 0.0;
  if (options.df_omega_override > 0.0 && std::isfinite(options.df_omega_override)) {
    omega = options.df_omega_override;
    if (is_sr && omega <= sr_omega) {
      error =
          "periodic RS-GDF df_omega_override must exceed exchange_sr_omega for screened exchange";
      return false;
    }
  } else {
    omega = select_default_df_omega(cell);
    if (is_sr) {
      // Choose RS-GDF splitting omega_df > omega_sr so the reciprocal-space
      // difference kernel erf(omega_df r)/r - erf(omega_sr r)/r is strictly
      // positive for all G+q != 0 and has positive finite G=0 limit
      // (pi / V) * (1/omega_sr^2 - 1/omega_df^2).
      omega = std::max(omega, 2.0 * sr_omega);
    }
  }
  out.omega = omega;
  out.sr_omega = sr_omega;
  const double vol = cell.volume();
  const double inv_4w2 = 0.25 / (omega * omega);
  const double inv_4w_sr2 = is_sr ? (0.25 / (sr_omega * sr_omega)) : 0.0;
  const double bg_prefactor =
      is_sr ? ((kPi / vol) * (1.0 / (sr_omega * sr_omega) - 1.0 / (omega * omega)))
            : (-kPi / (vol * omega * omega));

  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l;
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;
  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  const unsigned hw = runtime::web_threads::max_web_threads();
  const double eig_cut = std::max(options.df_metric_threshold, 1.0e-14);

  // Precompute shifted G-vectors and aux FTs per unique q_u.
  std::vector<std::vector<core::ReciprocalVector>> gvecs_q(nq);
  std::vector<std::vector<double>> ft_aux_re_q(nq), ft_aux_im_q(nq);
  std::vector<double> aux_monopoles;
  for (std::size_t u = 0; u < nq; ++u) {
    if (!collect_full_sphere_shifted_g_vectors(
            cell, out.q_blocks[u].q_cart, out.q_blocks[u].is_zero, rec_cut, gvecs_q[u], error)) {
      return false;
    }
    std::vector<double> monos;
    evaluate_ft_aux_gamma(aux_shells, naux, gvecs_q[u], ft_aux_re_q[u], ft_aux_im_q[u], monos);
    if (u == 0u) aux_monopoles = std::move(monos);
  }

  // --- 1. Build Hermitian 2-center metrics M(q_u) and V_scaled(q_u) -----------
  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> aux_pairs;
  aux_pairs.reserve(aux_shells.size() * (aux_shells.size() + 1u) / 2u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    for (std::size_t sq = 0; sq <= sp; ++sq) aux_pairs.push_back({sp, sq});
  }

  std::vector<std::vector<double>> m_re_q(nq, std::vector<double>(naux * naux, 0.0));
  std::vector<std::vector<double>> m_im_q(nq, std::vector<double>(naux * naux, 0.0));
  std::atomic<bool> failed_2c{false};
  std::mutex err_mutex_2c;
  const unsigned nthreads_2c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), aux_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nt) {
    std::vector<double> r_scratch, r0;
    std::vector<std::vector<double>> r_sum_re(nq), r_sum_im(nq);
    std::vector<double> cos_q(nq), sin_q(nq);
    std::vector<double> cart_re, cart_im;
    for (std::size_t idx = tid; idx < aux_pairs.size(); idx += nt) {
      if (failed_2c.load(std::memory_order_relaxed)) return;
      const std::size_t sp = aux_pairs[idx].sp;
      const std::size_t sq = aux_pairs[idx].sq;
      const auto& shp = aux_shells[sp];
      const auto& shq = aux_shells[sq];
      const std::size_t np_cart = shp.cart_components.size();
      const std::size_t nq_cart = shq.cart_components.size();
      const unsigned lmax = shp.l + shq.l;
      if (lmax > kMaxRangeOrder) {
        std::lock_guard<std::mutex> lk(err_mutex_2c);
        error = "periodic k-point RS-GDF exchange 2c angular momentum exceeds bound";
        failed_2c.store(true, std::memory_order_relaxed);
        return;
      }
      const unsigned rdim = lmax + 1u;
      const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
      std::array<double, 3> shift_q0{};
      std::array<double, 3> n_q0{};
      min_image_shift_b0(cell, shq.center, shp.center, shift_q0, n_q0);
      const std::array<double, 3> base_pq{
          shp.center[0] - (shq.center[0] + shift_q0[0]),
          shp.center[1] - (shq.center[1] + shift_q0[1]),
          shp.center[2] - (shq.center[2] + shift_q0[2]),
      };

      cart_re.assign(nq * np_cart * nq_cart, 0.0);
      cart_im.assign(nq * np_cart * nq_cart, 0.0);
      for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
        const double gp = shp.primitives[ip].exponent;
        const double cp = shp.primitives[ip].coefficient;
        const auto& ep = aux_hermites[sp][ip];
        for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
          const double gq = shq.primitives[iq].exponent;
          const double cq = shq.primitives[iq].coefficient;
          const auto& eq = aux_hermites[sq][iq];
          const double rho = (gp * gq) / (gp + gq);
          const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
          const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
          const double pcut_sq = pcut * pcut;
          const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
          const double pre = cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

          for (std::size_t u = 0; u < nq; ++u) {
            r_sum_re[u].assign(r_size, 0.0);
            r_sum_im[u].assign(r_size, 0.0);
          }
          bool any = false;
          for (const auto& tr : trans_2c) {
            if (tr.norm_squared > tr_break_sq) break;
            const double rx = base_pq[0] - tr.vector[0];
            const double ry = base_pq[1] - tr.vector[1];
            const double rz = base_pq[2] - tr.vector[2];
            if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
            if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
              std::lock_guard<std::mutex> lk(err_mutex_2c);
              error = "short-range 2c moment failed in k-point RS-GDF exchange";
              failed_2c.store(true, std::memory_order_relaxed);
              return;
            }
            for (std::size_t u = 0; u < nq; ++u) {
              double c = 1.0, s = 0.0;
              bloch_phase_from_shifts(out.q_blocks[u].q_frac, n_q0, tr.shift, c, s);
              double* dr = r_sum_re[u].data();
              double* di = r_sum_im[u].data();
              for (std::size_t k = 0; k < r_size; ++k) {
                dr[k] += c * r0[k];
                di[k] += s * r0[k];
              }
            }
            any = true;
          }
          if (!any) continue;

          for (std::size_t u = 0; u < nq; ++u) {
            double* cr = cart_re.data() + u * np_cart * nq_cart;
            double* ci = cart_im.data() + u * np_cart * nq_cart;
            for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
              const auto& lp = shp.cart_components[cp_i];
              for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
                const auto& lq = shq.cart_components[cq_i];
                double vr = 0.0, vi = 0.0;
                for (unsigned tx = 0; tx <= lp[0]; ++tx) {
                  const double etx = ep.at(lp[0], 0, tx);
                  if (etx == 0.0) continue;
                  for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                    const double ety = etx * ep.at(lp[1], 0, ty);
                    if (ety == 0.0) continue;
                    for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                      const double etz = ety * ep.at(lp[2], 0, tz);
                      if (etz == 0.0) continue;
                      for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                        const double egx = etz * eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                        if (egx == 0.0) continue;
                        for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                          const double egy =
                              egx * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                          if (egy == 0.0) continue;
                          const std::size_t roff =
                              (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) * rdim;
                          for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                            const double w =
                                egy * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                            if (w == 0.0) continue;
                            const std::size_t ridx = roff + tz + gz_t;
                            vr += w * r_sum_re[u][ridx];
                            vi += w * r_sum_im[u][ridx];
                          }
                        }
                      }
                    }
                  }
                }
                cr[cp_i * nq_cart + cq_i] += pre * vr;
                ci[cp_i * nq_cart + cq_i] += pre * vi;
              }
            }
          }
        }
      }

      for (std::size_t u = 0; u < nq; ++u) {
        const double* cr = cart_re.data() + u * np_cart * nq_cart;
        const double* ci = cart_im.data() + u * np_cart * nq_cart;
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
            const std::size_t q_idx = shq.ao_begin + aq;
            if (p_idx < q_idx) continue;
            double vr = 0.0, vi = 0.0;
            for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
              const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
              if (wp == 0.0) continue;
              for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
                const double w = wp * shq.cart_to_ao[aq * nq_cart + cq_i];
                if (w == 0.0) continue;
                vr += w * cr[cp_i * nq_cart + cq_i];
                vi += w * ci[cp_i * nq_cart + cq_i];
              }
            }
            m_re_q[u][p_idx * naux + q_idx] = vr;
            m_im_q[u][p_idx * naux + q_idx] = vi;
            if (p_idx != q_idx) {
              m_re_q[u][q_idx * naux + p_idx] = vr;
              m_im_q[u][q_idx * naux + p_idx] = -vi;
            } else {
              m_im_q[u][p_idx * naux + p_idx] = 0.0;
            }
          }
        }
      }
    }
  });
  if (failed_2c.load(std::memory_order_relaxed)) return false;

  // Add LR reciprocal 2c + (G=0 background iff q_u == 0), equilibrate, and eigendecompose M(q_u).
  std::vector<std::vector<double>> w_aux_re_q(nq), w_aux_im_q(nq);
  for (std::size_t u = 0; u < nq; ++u) {
    const std::size_t ng_u = gvecs_q[u].size();
    w_aux_re_q[u].assign(naux * ng_u, 0.0);
    w_aux_im_q[u].assign(naux * ng_u, 0.0);
    for (std::size_t ig = 0; ig < ng_u; ++ig) {
      const double g2_val = gvecs_q[u][ig].norm_squared;
      double wg = 0.0;
      if (is_sr) {
        // Cancellation-safe evaluation of (4*pi/V) * (exp(-a*g2) - exp(-b*g2)) / g2
        // where a = inv_4w2 and b = inv_4w_sr2.
        const double delta = inv_4w_sr2 - inv_4w2;
        const double x = g2_val * delta;
        const double ratio = (std::abs(x) < 1.0e-5)
                                 ? delta * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
                                 : (-std::expm1(-x) / g2_val);
        wg = (4.0 * kPi / vol) * std::exp(-g2_val * inv_4w2) * ratio;
      } else {
        wg = (4.0 * kPi / vol) * std::exp(-g2_val * inv_4w2) / g2_val;
      }
      for (std::size_t p = 0; p < naux; ++p) {
        w_aux_re_q[u][p * ng_u + ig] = wg * ft_aux_re_q[u][p * ng_u + ig];
        w_aux_im_q[u][p * ng_u + ig] = wg * ft_aux_im_q[u][p * ng_u + ig];
      }
    }
    if (ng_u > 0u) {
      // M^LR(q_u) = chi_P(G+q) * (w_G * chi_Q(G+q))^H
      complex_gemm_split('N', 'T', false, true, naux, naux, ng_u, ft_aux_re_q[u].data(),
                         ft_aux_im_q[u].data(), w_aux_re_q[u].data(), w_aux_im_q[u].data(),
                         m_re_q[u].data(), m_im_q[u].data(), 1.0, 1.0);
    }
    if (out.q_blocks[u].is_zero) {
      for (std::size_t p = 0; p < naux; ++p) {
        for (std::size_t q = 0; q < naux; ++q) {
          m_re_q[u][p * naux + q] += bg_prefactor * aux_monopoles[p] * aux_monopoles[q];
        }
      }
    }

    std::vector<double> inv_sqrt_diag(naux, 0.0);
    for (std::size_t i = 0; i < naux; ++i) {
      const double d = m_re_q[u][i * naux + i];
      if (!(d > 0.0) || !std::isfinite(d)) {
        error = "periodic k-point RS-GDF exchange metric has non-positive diagonal entry";
        return false;
      }
      inv_sqrt_diag[i] = 1.0 / std::sqrt(d);
    }
    std::vector<double> eq_re(naux * naux, 0.0), eq_im(naux * naux, 0.0);
    for (std::size_t i = 0; i < naux; ++i) {
      const double si = inv_sqrt_diag[i];
      for (std::size_t j = 0; j < naux; ++j) {
        const double s = si * inv_sqrt_diag[j];
        eq_re[i * naux + j] = m_re_q[u][i * naux + j] * s;
        eq_im[i * naux + j] = m_im_q[u][i * naux + j] * s;
      }
    }
    std::vector<double> evals, vecs_re, vecs_im;
    if (!hermitian_eigen_real_embed(eq_re, eq_im, naux, evals, vecs_re, vecs_im, error)) {
      return false;
    }
    double max_ev = 0.0;
    for (double ev : evals) max_ev = std::max(max_ev, ev);
    if (!(max_ev > 0.0) || !std::isfinite(max_ev)) {
      error = "periodic k-point RS-GDF exchange metric has no positive eigenvalues";
      return false;
    }
    std::vector<std::size_t> kept;
    kept.reserve(naux);
    for (std::size_t k = 0; k < naux; ++k) {
      if (evals[k] > eig_cut) kept.push_back(k);
    }
    const std::size_t rank = kept.size();
    out.q_blocks[u].rank = rank;
    out.q_blocks[u].v_scaled_re.assign(naux * rank, 0.0);
    out.q_blocks[u].v_scaled_im.assign(naux * rank, 0.0);
    for (std::size_t r = 0; r < rank; ++r) {
      const std::size_t k = kept[r];
      const double inv_sqrt_ev = 1.0 / std::sqrt(evals[k]);
      for (std::size_t i = 0; i < naux; ++i) {
        const double fac = inv_sqrt_diag[i] * inv_sqrt_ev;
        out.q_blocks[u].v_scaled_re[i * rank + r] = fac * vecs_re[i * naux + k];
        out.q_blocks[u].v_scaled_im[i * rank + r] = fac * vecs_im[i * naux + k];
      }
    }
  }

  // --- 2. Build 3-center B(k_m, k_n) and half-transform L(m, n) = V(q)^H B ----
  std::vector<std::vector<double>> b_sr_re(nk_l * nk_r, std::vector<double>(naux * nbf2, 0.0));
  std::vector<std::vector<double>> b_sr_im(nk_l * nk_r, std::vector<double>(naux * nbf2, 0.0));

  struct OrbPairAll {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<OrbPairAll> all_orb_pairs;
  all_orb_pairs.reserve(orb_shells.size() * orb_shells.size());
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj < orb_shells.size(); ++sj) all_orb_pairs.push_back({si, sj});
  }

  // 2a. Short-range 3-center B^SR_{P, mu lam}(k_m, k_n) for all (m, n) pairs.
  std::size_t total_aux_prims = 0;
  std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    aux_prim_offsets[sp] = total_aux_prims;
    total_aux_prims += aux_shells[sp].primitives.size();
  }
  aux_prim_offsets[aux_shells.size()] = total_aux_prims;

  std::atomic<bool> failed_3c{false};
  std::mutex err_mutex_3c;
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), all_orb_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nt) {
    std::vector<double> r_scratch, r0;
    std::vector<std::vector<double>> r_sum_re(nq), r_sum_im(nq);
    std::vector<double> sub_cart_re, sub_cart_im, sub_ao_re, sub_ao_im;
    std::vector<double> pcut_sq_cache(total_aux_prims);
    std::vector<double> tr_c_break_sq_cache(total_aux_prims);
    std::vector<double> pre_factor_cache(total_aux_prims);
    std::vector<double> cos_kn(nk_r), sin_kn(nk_r);

    for (std::size_t idx = tid; idx < all_orb_pairs.size(); idx += nt) {
      if (failed_3c.load(std::memory_order_relaxed)) return;
      const std::size_t si = all_orb_pairs[idx].si;
      const std::size_t sj = all_orb_pairs[idx].sj;
      const auto& sha = orb_shells[si];
      const auto& shb = orb_shells[sj];
      const std::size_t na_cart = sha.cart_components.size();
      const std::size_t nb_cart = shb.cart_components.size();
      const std::size_t nab_cart = na_cart * nb_cart;

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);

      for (const auto& pa : sha.primitives) {
        for (const auto& pb : shb.primitives) {
          const double p = pa.exponent + pb.exponent;
          const double mu_exp = (pa.exponent * pb.exponent) / p;
          const double cab = pa.coefficient * pb.coefficient;
          const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu_exp, 1.0e-12);
          const double prim_tr_b_break_sq =
              (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

          for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
            const auto& shp = aux_shells[sp];
            const std::size_t base_off = aux_prim_offsets[sp];
            for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
              const double gp = shp.primitives[ip].exponent;
              const double cp = shp.primitives[ip].coefficient;
              const double rho = (p * gp) / (p + gp);
              const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
              const double pcut = search_erfc_cutoff(eff_w, tol, sha.l + shb.l + shp.l);
              pcut_sq_cache[base_off + ip] = pcut * pcut;
              tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
              pre_factor_cache[base_off + ip] =
                  cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
            }
          }

          for (const auto& tr_b : orb_pair_trans) {
            if (tr_b.norm_squared > prim_tr_b_break_sq) break;
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr_b.vector[0],
                shb.center[1] + shift_b0[1] + tr_b.vector[1],
                shb.center[2] + shift_b0[2] + tr_b.vector[2],
            };
            const double dx = sha.center[0] - bpos[0];
            const double dy = sha.center[1] - bpos[1];
            const double dz = sha.center[2] - bpos[2];
            if (dx * dx + dy * dy + dz * dz > prim_ab_cut_sq) continue;

            for (std::size_t n = 0; n < nk_r; ++n) {
              bloch_phase_from_shifts(kpoints_right[n].fractional, n_b0, tr_b.shift, cos_kn[n],
                                      sin_kn[n]);
            }

            const std::array<double, 3> p_center{
                (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
            };
            const Hermite1D ex =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[0], bpos[0]);
            const Hermite1D ey =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[1], bpos[1]);
            const Hermite1D ez =
                build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent, sha.center[2], bpos[2]);

            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t np_cart = shp.cart_components.size();
              const unsigned lmax = sha.l + shb.l + shp.l;
              if (lmax > kMaxRangeOrder) {
                std::lock_guard<std::mutex> lk(err_mutex_3c);
                error = "periodic k-point RS-GDF exchange 3c angular momentum exceeds bound";
                failed_3c.store(true, std::memory_order_relaxed);
                return;
              }
              const unsigned rdim = lmax + 1u;
              const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
              std::array<double, 3> shift_c0{};
              std::array<double, 3> n_c0{};
              min_image_shift_b0(cell, shp.center, p_center, shift_c0, n_c0);
              const std::array<double, 3> base_pc{
                  p_center[0] - (shp.center[0] + shift_c0[0]),
                  p_center[1] - (shp.center[1] + shift_c0[1]),
                  p_center[2] - (shp.center[2] + shift_c0[2]),
              };
              const std::size_t base_off = aux_prim_offsets[sp];

              sub_cart_re.assign(nq * nab_cart * np_cart, 0.0);
              sub_cart_im.assign(nq * nab_cart * np_cart, 0.0);
              bool any_sp = false;

              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const double rho = (p * gp) / (p + gp);
                const double pcut_sq = pcut_sq_cache[base_off + ip];
                const double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                const double pre = pre_factor_cache[base_off + ip];
                const auto& ep = aux_hermites[sp][ip];

                for (std::size_t u = 0; u < nq; ++u) {
                  r_sum_re[u].assign(r_size, 0.0);
                  r_sum_im[u].assign(r_size, 0.0);
                }
                bool any_ip = false;
                for (const auto& tr_c : trans_3c) {
                  if (tr_c.norm_squared > tr_c_break_sq) break;
                  const double rx = base_pc[0] - tr_c.vector[0];
                  const double ry = base_pc[1] - tr_c.vector[1];
                  const double rz = base_pc[2] - tr_c.vector[2];
                  if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                  if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                    std::lock_guard<std::mutex> lk(err_mutex_3c);
                    error = "short-range 3c moment failed in k-point RS-GDF exchange";
                    failed_3c.store(true, std::memory_order_relaxed);
                    return;
                  }
                  for (std::size_t u = 0; u < nq; ++u) {
                    // Phase exp(-i q . T_c)
                    double c = 1.0, s = 0.0;
                    bloch_phase_from_shifts(out.q_blocks[u].q_frac, n_c0, tr_c.shift, c, s);
                    s = -s;
                    double* dr = r_sum_re[u].data();
                    double* di = r_sum_im[u].data();
                    for (std::size_t k = 0; k < r_size; ++k) {
                      dr[k] += c * r0[k];
                      di[k] += s * r0[k];
                    }
                  }
                  any_ip = true;
                }
                if (!any_ip) continue;
                any_sp = true;

                // Contract Hermite factors of (sha, shb, shp) for each q_u.
                for (std::size_t u = 0; u < nq; ++u) {
                  double* dst_re = sub_cart_re.data() + u * nab_cart * np_cart;
                  double* dst_im = sub_cart_im.data() + u * nab_cart * np_cart;
                  for (std::size_t ca = 0; ca < na_cart; ++ca) {
                    const auto& la = sha.cart_components[ca];
                    for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                      const auto& lb = shb.cart_components[cb];
                      const std::size_t ab_c = ca * nb_cart + cb;
                      for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                        const auto& lc = shp.cart_components[cp_i];
                        double vr = 0.0, vi = 0.0;
                        for (unsigned tx = 0; tx <= la[0] + lb[0]; ++tx) {
                          const double etx = ex.at(la[0], lb[0], tx);
                          if (etx == 0.0) continue;
                          for (unsigned ty = 0; ty <= la[1] + lb[1]; ++ty) {
                            const double ety = etx * ey.at(la[1], lb[1], ty);
                            if (ety == 0.0) continue;
                            for (unsigned tz = 0; tz <= la[2] + lb[2]; ++tz) {
                              const double etz = ety * ez.at(la[2], lb[2], tz);
                              if (etz == 0.0) continue;
                              for (unsigned gx_t = 0; gx_t <= lc[0]; ++gx_t) {
                                const double egx =
                                    etz * ep.at(lc[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                                if (egx == 0.0) continue;
                                for (unsigned gy_t = 0; gy_t <= lc[1]; ++gy_t) {
                                  const double egy =
                                      egx * ep.at(lc[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                                  if (egy == 0.0) continue;
                                  const std::size_t roff =
                                      (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) *
                                      rdim;
                                  for (unsigned gz_t = 0; gz_t <= lc[2]; ++gz_t) {
                                    const double w =
                                        egy * ep.at(lc[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                                    if (w == 0.0) continue;
                                    const std::size_t ridx = roff + tz + gz_t;
                                    vr += w * r_sum_re[u][ridx];
                                    vi += w * r_sum_im[u][ridx];
                                  }
                                }
                              }
                            }
                          }
                        }
                        dst_re[ab_c * np_cart + cp_i] += pre * vr;
                        dst_im[ab_c * np_cart + cp_i] += pre * vi;
                      }
                    }
                  }
                }
              }
              if (!any_sp) continue;

              // Transform Cartesian -> AO for (sha, shb, shp) and scatter to each (m, n) pair.
              sub_ao_re.resize(nq * sha.ao_count * shb.ao_count * shp.ao_count);
              sub_ao_im.resize(nq * sha.ao_count * shb.ao_count * shp.ao_count);
              const std::size_t ao_blk = sha.ao_count * shb.ao_count * shp.ao_count;
              std::vector<double> tmp_re(nab_cart * shp.ao_count);
              std::vector<double> tmp_im(nab_cart * shp.ao_count);
              for (std::size_t u = 0; u < nq; ++u) {
                const double* sr = sub_cart_re.data() + u * nab_cart * np_cart;
                const double* si_p = sub_cart_im.data() + u * nab_cart * np_cart;
                for (std::size_t ab_c = 0; ab_c < nab_cart; ++ab_c) {
                  for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                    double ar = 0.0, ai = 0.0;
                    for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                      const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
                      if (wp == 0.0) continue;
                      ar += wp * sr[ab_c * np_cart + cp_i];
                      ai += wp * si_p[ab_c * np_cart + cp_i];
                    }
                    tmp_re[ab_c * shp.ao_count + ap] = ar;
                    tmp_im[ab_c * shp.ao_count + ap] = ai;
                  }
                }
                double* dr = sub_ao_re.data() + u * ao_blk;
                double* di = sub_ao_im.data() + u * ao_blk;
                for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
                  for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                    double* out_r = dr + (aa * shb.ao_count + ab) * shp.ao_count;
                    double* out_i = di + (aa * shb.ao_count + ab) * shp.ao_count;
                    std::fill(out_r, out_r + shp.ao_count, 0.0);
                    std::fill(out_i, out_i + shp.ao_count, 0.0);
                    for (std::size_t ca = 0; ca < na_cart; ++ca) {
                      const double wa = sha.cart_to_ao[aa * na_cart + ca];
                      if (wa == 0.0) continue;
                      for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                        const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                        if (w == 0.0) continue;
                        const double* src_r = tmp_re.data() + (ca * nb_cart + cb) * shp.ao_count;
                        const double* src_i = tmp_im.data() + (ca * nb_cart + cb) * shp.ao_count;
                        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                          out_r[ap] += w * src_r[ap];
                          out_i[ap] += w * src_i[ap];
                        }
                      }
                    }
                  }
                }
              }

              // Multiply by exp(+i k_n . T_b) and accumulate into b_sr[m * nk_r + n][P, mu * nbf +
              // lam].
              for (std::size_t m = 0; m < nk_l; ++m) {
                for (std::size_t n = 0; n < nk_r; ++n) {
                  const std::size_t pidx = m * nk_r + n;
                  const std::size_t u = out.pair_to_q[pidx];
                  const double ck = cos_kn[n];
                  const double sk = sin_kn[n];
                  const double* sr = sub_ao_re.data() + u * ao_blk;
                  const double* si_p = sub_ao_im.data() + u * ao_blk;
                  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
                    const std::size_t mu = sha.ao_begin + aa;
                    for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                      const std::size_t lam = shb.ao_begin + ab;
                      const std::size_t col = mu * nbf + lam;
                      const double* vr = sr + (aa * shb.ao_count + ab) * shp.ao_count;
                      const double* vi = si_p + (aa * shb.ao_count + ab) * shp.ao_count;
                      for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                        const std::size_t p_idx = shp.ao_begin + ap;
                        b_sr_re[pidx][p_idx * nbf2 + col] += ck * vr[ap] - sk * vi[ap];
                        b_sr_im[pidx][p_idx * nbf2 + col] += ck * vi[ap] + sk * vr[ap];
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  if (failed_3c.load(std::memory_order_relaxed)) return false;

  // 2b. Add LR reciprocal 3c + (G=0 background iff q == 0) and half-transform L(m, n) = V(q)^H B.
  out.l_pair_re.resize(nk_l * nk_r);
  out.l_pair_im.resize(nk_l * nk_r);
  std::size_t total_l_elems = 0;

  for (std::size_t u = 0; u < nq; ++u) {
    const std::size_t ng_u = gvecs_q[u].size();
    // Collect pairs (m, n) sharing this q_u.
    std::vector<std::pair<std::size_t, std::size_t>> q_pairs;
    for (std::size_t m = 0; m < nk_l; ++m) {
      for (std::size_t n = 0; n < nk_r; ++n) {
        if (out.pair_to_q[m * nk_r + n] == u) q_pairs.push_back({m, n});
      }
    }
    if (q_pairs.empty()) continue;

    // Evaluate rho_tilde[n_idx, (mu, lam), ig] = sum_{T_b} exp(-i k_n . T_b) I_{mu lam, T_b}(k_G)
    // for all right-hand k_n on this q_u grid in one shell-pair sweep!
    if (ng_u > 0u) {
      // Compute reciprocal transforms only for right-hand k-points actually
      // referenced by q_pairs for this momentum-transfer block q_u.
      std::vector<int> n_to_local(nk_r, -1);
      std::vector<std::size_t> active_n;
      active_n.reserve(std::min(nk_r, q_pairs.size()));
      for (const auto& [m, n] : q_pairs) {
        if (n_to_local[n] < 0) {
          n_to_local[n] = static_cast<int>(active_n.size());
          active_n.push_back(n);
        }
      }
      const std::size_t n_act = active_n.size();

      std::vector<double> gx(ng_u), gy(ng_u), gz(ng_u), g2(ng_u);
      for (std::size_t ig = 0; ig < ng_u; ++ig) {
        gx[ig] = gvecs_q[u][ig].vector[0];
        gy[ig] = gvecs_q[u][ig].vector[1];
        gz[ig] = gvecs_q[u][ig].vector[2];
        g2[ig] = gvecs_q[u][ig].norm_squared;
      }

      std::vector<std::vector<double>> rho_re(n_act, std::vector<double>(nbf2 * ng_u, 0.0));
      std::vector<std::vector<double>> rho_im(n_act, std::vector<double>(nbf2 * ng_u, 0.0));
      detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nt) {
        std::vector<double> cos_mkn(n_act), sin_mkn(n_act);
        std::vector<double> cart_re, cart_im;
        for (std::size_t idx = tid; idx < all_orb_pairs.size(); idx += nt) {
          const std::size_t si = all_orb_pairs[idx].si;
          const std::size_t sj = all_orb_pairs[idx].sj;
          const auto& sha = orb_shells[si];
          const auto& shb = orb_shells[sj];
          const std::size_t na_cart = sha.cart_components.size();
          const std::size_t nb_cart = shb.cart_components.size();
          const std::size_t nab_cart = na_cart * nb_cart;

          std::array<double, 3> shift_b0{};
          std::array<double, 3> n_b0{};
          min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
          const double pair_alpha_eff =
              (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
          const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

          cart_re.assign(n_act * nab_cart * ng_u, 0.0);
          cart_im.assign(n_act * nab_cart * ng_u, 0.0);

          for (const auto& tr : orb_pair_trans) {
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr.vector[0],
                shb.center[1] + shift_b0[1] + tr.vector[1],
                shb.center[2] + shift_b0[2] + tr.vector[2],
            };
            const double dx = sha.center[0] - bpos[0];
            const double dy = sha.center[1] - bpos[1];
            const double dz = sha.center[2] - bpos[2];
            const double ab2 = dx * dx + dy * dy + dz * dz;
            if (ab2 > pair_rcut_sq) continue;

            for (std::size_t an = 0; an < n_act; ++an) {
              bloch_phase_from_shifts(kpoints_right[active_n[an]].fractional, n_b0, tr.shift,
                                      cos_mkn[an], sin_mkn[an]);
              sin_mkn[an] = -sin_mkn[an];
            }

            for (const auto& pa : sha.primitives) {
              for (const auto& pb : shb.primitives) {
                const double p = pa.exponent + pb.exponent;
                const double mu_exp = (pa.exponent * pb.exponent) / p;
                if (mu_exp * ab2 > log_tol + 4.0) continue;
                const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
                const double inv_4p = 0.25 / p;
                const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
                const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
                const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;
                const Hermite1D ex = build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent,
                                                      sha.center[0], bpos[0]);
                const Hermite1D ey = build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent,
                                                      sha.center[1], bpos[1]);
                const Hermite1D ez = build_hermite_1d(sha.l, shb.l, pa.exponent, pb.exponent,
                                                      sha.center[2], bpos[2]);

                for (std::size_t ig = 0; ig < ng_u; ++ig) {
                  const double g_decay = std::exp(-g2[ig] * inv_4p);
                  if (g_decay < 1.0e-18) continue;
                  const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
                  const double scale = pre * g_decay;
                  const double cgp = scale * std::cos(gp);
                  const double sgp = scale * std::sin(gp);

                  for (std::size_t ca = 0; ca < na_cart; ++ca) {
                    const auto& la = sha.cart_components[ca];
                    for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                      const auto& lb = shb.cart_components[cb];
                      double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                      hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                      hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                      hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);
                      const double fxy_r = fx_r * fy_r - fx_i * fy_i;
                      const double fxy_i = fx_r * fy_i + fx_i * fy_r;
                      const double fxyz_r = fxy_r * fz_r - fxy_i * fz_i;
                      const double fxyz_i = fxy_r * fz_i + fxy_i * fz_r;
                      const double ir = fxyz_r * cgp - fxyz_i * sgp;
                      const double ii = fxyz_r * sgp + fxyz_i * cgp;
                      const std::size_t cidx = ca * nb_cart + cb;
                      for (std::size_t an = 0; an < n_act; ++an) {
                        const std::size_t off = (an * nab_cart + cidx) * ng_u + ig;
                        cart_re[off] += cos_mkn[an] * ir - sin_mkn[an] * ii;
                        cart_im[off] += cos_mkn[an] * ii + sin_mkn[an] * ir;
                      }
                    }
                  }
                }
              }
            }
          }

          for (std::size_t an = 0; an < n_act; ++an) {
            const double* cr = cart_re.data() + an * nab_cart * ng_u;
            const double* ci = cart_im.data() + an * nab_cart * ng_u;
            for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
              const std::size_t mu = sha.ao_begin + aa;
              for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                const std::size_t lam = shb.ao_begin + ab;
                const std::size_t col = mu * nbf + lam;
                double* dr = rho_re[an].data() + col * ng_u;
                double* di = rho_im[an].data() + col * ng_u;
                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const double wa = sha.cart_to_ao[aa * na_cart + ca];
                  if (wa == 0.0) continue;
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                    if (w == 0.0) continue;
                    const double* sr = cr + (ca * nb_cart + cb) * ng_u;
                    const double* si_p = ci + (ca * nb_cart + cb) * ng_u;
                    for (std::size_t ig = 0; ig < ng_u; ++ig) {
                      dr[ig] += w * sr[ig];
                      di[ig] += w * si_p[ig];
                    }
                  }
                }
              }
            }
          }
        }
      });

      // Add B^LR(m, n) = w_aux(q_u) * rho_tilde(n)^H  [naux x nbf2]
      for (const auto& [m, n] : q_pairs) {
        const std::size_t pidx = m * nk_r + n;
        const std::size_t an = static_cast<std::size_t>(n_to_local[n]);
        complex_gemm_split('N', 'T', false, true, naux, nbf2, ng_u, w_aux_re_q[u].data(),
                           w_aux_im_q[u].data(), rho_re[an].data(), rho_im[an].data(),
                           b_sr_re[pidx].data(), b_sr_im[pidx].data(), 1.0, 1.0);
      }
    }

    // Add G = 0 background for q_u == 0 and half-transform L(m, n) = V(q_u)^H * B.
    const std::size_t rank = out.q_blocks[u].rank;
    std::vector<double> l_tmp_re(rank * nbf2, 0.0);
    std::vector<double> l_tmp_im(rank * nbf2, 0.0);
    for (const auto& [m, n] : q_pairs) {
      const std::size_t pidx = m * nk_r + n;
      if (out.q_blocks[u].is_zero) {
        for (std::size_t p = 0; p < naux; ++p) {
          const double pref = bg_prefactor * aux_monopoles[p];
          if (pref == 0.0) continue;
          double* dr = b_sr_re[pidx].data() + p * nbf2;
          double* di = b_sr_im[pidx].data() + p * nbf2;
          for (std::size_t col = 0; col < nbf2; ++col) {
            dr[col] += pref * overlap_left[m][col].real();
            di[col] += pref * overlap_left[m][col].imag();
          }
        }
      }
      out.l_pair_re[pidx].assign(nbf * rank * nbf, 0.0);
      out.l_pair_im[pidx].assign(nbf * rank * nbf, 0.0);
      if (rank > 0u) {
        std::fill(l_tmp_re.begin(), l_tmp_re.end(), 0.0);
        std::fill(l_tmp_im.begin(), l_tmp_im.end(), 0.0);
        complex_gemm_split('T', 'N', true, false, rank, nbf2, naux,
                           out.q_blocks[u].v_scaled_re.data(), out.q_blocks[u].v_scaled_im.data(),
                           b_sr_re[pidx].data(), b_sr_im[pidx].data(), l_tmp_re.data(),
                           l_tmp_im.data(), 1.0, 0.0);
        // Reorder [rank, mu, lam] -> [(mu * rank + r), lam] for fast 2-GEMM K build.
        for (std::size_t r = 0; r < rank; ++r) {
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double* sr = l_tmp_re.data() + r * nbf2 + mu * nbf;
            const double* si_p = l_tmp_im.data() + r * nbf2 + mu * nbf;
            double* dr = out.l_pair_re[pidx].data() + (mu * rank + r) * nbf;
            double* di = out.l_pair_im[pidx].data() + (mu * rank + r) * nbf;
            for (std::size_t lam = 0; lam < nbf; ++lam) {
              dr[lam] = sr[lam];
              di[lam] = si_p[lam];
            }
          }
        }
      }
      total_l_elems += out.l_pair_re[pidx].size() + out.l_pair_im[pidx].size();
      // Release B(m, n) immediately to keep peak memory bounded.
      std::vector<double>().swap(b_sr_re[pidx]);
      std::vector<double>().swap(b_sr_im[pidx]);
    }
  }

  std::size_t v_elems = 0;
  for (const auto& qb : out.q_blocks) {
    v_elems += qb.v_scaled_re.size() + qb.v_scaled_im.size();
  }
  out.retained_bytes = (total_l_elems + v_elems) * sizeof(double);
  return true;
}

}  // namespace

bool build_periodic_rs_gdf_kpoints_exchange(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::vector<std::vector<std::complex<double>>>& overlap_k,
    const PeriodicGaussianOptions& options, PeriodicRsGdfKPointsExchange& out, std::string& error) {
  return build_periodic_rs_gdf_kpoints_exchange_rect(
      cell, orbital_system, auxiliary_system, kpoints, kpoints, overlap_k, options, out, error);
}

bool build_periodic_rs_gdf_band_exchange_k(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& scf_kpoints,
    const std::vector<std::vector<std::complex<double>>>& scf_densities_k,
    const std::vector<core::PeriodicKPoint>& band_kpoints,
    const std::vector<std::vector<std::complex<double>>>& band_overlap_k,
    const PeriodicGaussianOptions& options,
    std::vector<std::vector<std::complex<double>>>& k_band_out, std::string& error) {
  if (scf_kpoints.empty() || scf_densities_k.size() != scf_kpoints.size() || band_kpoints.empty() ||
      band_overlap_k.size() != band_kpoints.size()) {
    error = "periodic band RS-GDF exchange requires matching SCF and band k-point inputs";
    return false;
  }
  std::size_t nbf = 0;
  std::size_t naux = 0;
  (void)prepare_shell_info(orbital_system, nbf);
  (void)prepare_shell_info(auxiliary_system, naux);
  if (nbf == 0u || naux == 0u) {
    error = "periodic band RS-GDF exchange requires non-empty orbital and auxiliary bases";
    return false;
  }

  const bool is_sr = (options.exchange_sr_omega > 0.0);
  double madelung_const = 0.0;
  if (!is_sr) {
    std::array<std::size_t, 3> scf_kmesh{1u, 1u, 1u};
    if (!infer_uniform_kpoint_mesh(scf_kpoints, scf_kmesh, error)) return false;
    if (!evaluate_periodic_madelung_constant(cell, scf_kmesh, options.ewald_eta_override,
                                             options.screening_tolerance, madelung_const, nullptr,
                                             error)) {
      return false;
    }
  }

  // Bound peak L(m, n) memory by chunking band k-points to fit inside df_memory_budget_bytes.
  const std::size_t budget = options.df_memory_budget_bytes == 0u ? (512ull * 1024ull * 1024ull)
                                                                  : options.df_memory_budget_bytes;
  const std::size_t nk_r = scf_kpoints.size();
  const std::size_t per_band_k_bytes =
      std::max<std::size_t>(1u, 2u * nk_r * (nbf * nbf * naux + naux * naux) * sizeof(double));
  const std::size_t chunk_size = std::max<std::size_t>(
      1u, std::min<std::size_t>(band_kpoints.size(), budget / per_band_k_bytes));

  auto wrap_unit = [](double x) {
    double w = x - std::floor(x);
    if (w >= 1.0 - 1.0e-12 || w < 1.0e-12) w = 0.0;
    return w;
  };
  auto wrap_mhalf_half = [](double x) {
    double w = x - std::round(x);
    if (std::abs(w - 0.5) <= 1.0e-11) w = -0.5;
    if (std::abs(w) <= 1.0e-12) w = 0.0;
    return w;
  };
  std::vector<std::array<double, 3>> scf_unit(nk_r);
  for (std::size_t n = 0; n < nk_r; ++n) {
    scf_unit[n] = {
        wrap_unit(scf_kpoints[n].fractional[0]),
        wrap_unit(scf_kpoints[n].fractional[1]),
        wrap_unit(scf_kpoints[n].fractional[2]),
    };
  }

  k_band_out.assign(band_kpoints.size(), std::vector<std::complex<double>>(nbf * nbf, {0.0, 0.0}));
  for (std::size_t b0 = 0; b0 < band_kpoints.size(); b0 += chunk_size) {
    const std::size_t b1 = std::min(band_kpoints.size(), b0 + chunk_size);
    std::vector<core::PeriodicKPoint> chunk_k(
        band_kpoints.begin() + static_cast<std::ptrdiff_t>(b0),
        band_kpoints.begin() + static_cast<std::ptrdiff_t>(b1));
    std::vector<std::vector<std::complex<double>>> chunk_ovlp(
        band_overlap_k.begin() + static_cast<std::ptrdiff_t>(b0),
        band_overlap_k.begin() + static_cast<std::ptrdiff_t>(b1));
    PeriodicRsGdfKPointsExchange chunk_exx;
    if (!build_periodic_rs_gdf_kpoints_exchange_rect(cell, orbital_system, auxiliary_system,
                                                     chunk_k, scf_kpoints, chunk_ovlp, options,
                                                     chunk_exx, error)) {
      return false;
    }
    std::vector<std::vector<std::complex<double>>> k_chunk;
    if (!chunk_exx.build_exchange_k(scf_densities_k, k_chunk, error)) return false;

    for (std::size_t m = 0; m < chunk_k.size(); ++m) {
      auto& kmat = k_band_out[b0 + m];
      kmat = std::move(k_chunk[m]);
      const std::array<double, 3> kb_u{
          wrap_unit(chunk_k[m].fractional[0]),
          wrap_unit(chunk_k[m].fractional[1]),
          wrap_unit(chunk_k[m].fractional[2]),
      };
      // Exact Ewald/Madelung G = 0 singularity correction whenever k_b == k_n (mod recip lattice)
      // for unscreened full-range Coulomb exchange (sr_omega == 0).
      if (!is_sr) {
        for (std::size_t n = 0; n < nk_r; ++n) {
          const double dq0 = wrap_mhalf_half(scf_unit[n][0] - kb_u[0]);
          const double dq1 = wrap_mhalf_half(scf_unit[n][1] - kb_u[1]);
          const double dq2 = wrap_mhalf_half(scf_unit[n][2] - kb_u[2]);
          if (std::abs(dq0) <= 1.0e-10 && std::abs(dq1) <= 1.0e-10 && std::abs(dq2) <= 1.0e-10) {
            // Add xi_Mad * S(k_b) * D(k_n) * S(k_b).
            const auto& smat = chunk_ovlp[m];
            const auto& dmat = scf_densities_k[n];
            std::vector<std::complex<double>> sd(nbf * nbf, {0.0, 0.0});
            for (std::size_t i = 0; i < nbf; ++i) {
              for (std::size_t k = 0; k < nbf; ++k) {
                const auto sik = smat[i * nbf + k];
                for (std::size_t j = 0; j < nbf; ++j) {
                  sd[i * nbf + j] += sik * dmat[k * nbf + j];
                }
              }
            }
            for (std::size_t i = 0; i < nbf; ++i) {
              for (std::size_t k = 0; k < nbf; ++k) {
                const auto sdik = sd[i * nbf + k];
                for (std::size_t j = 0; j < nbf; ++j) {
                  kmat[i * nbf + j] += madelung_const * sdik * smat[k * nbf + j];
                }
              }
            }
            break;
          }
        }
      }
      // Enforce exact Hermiticity.
      for (std::size_t i = 0; i < nbf; ++i) {
        kmat[i * nbf + i] = {kmat[i * nbf + i].real(), 0.0};
        for (std::size_t j = 0; j < i; ++j) {
          const auto avg = 0.5 * (kmat[i * nbf + j] + std::conj(kmat[j * nbf + i]));
          kmat[i * nbf + j] = avg;
          kmat[j * nbf + i] = std::conj(avg);
        }
      }
    }
  }
  return true;
}

bool evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const PeriodicRsGdfKPointsExchange& exx_df,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    double exact_exchange_fraction, const PeriodicGaussianOptions& options,
    std::vector<double>* grad_out, std::array<double, 9>* strain_grad_out, std::string& error) {
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  const std::size_t nat = orbital_system.atoms.size();
  const std::size_t nk = exx_df.kpoints.size();
  const std::size_t nq = exx_df.q_blocks.size();
  if (nbf != exx_df.nbf || naux != exx_df.naux || nat == 0u || densities_k.size() != nk) {
    error = "periodic k-point RS-GDF exchange derivatives basis/density mismatch";
    return false;
  }
  if (grad_out != nullptr) grad_out->assign(3u * nat, 0.0);
  if (strain_grad_out != nullptr) strain_grad_out->fill(0.0);
  if ((grad_out == nullptr && strain_grad_out == nullptr) || exact_exchange_fraction == 0.0 ||
      nk == 0u || nq == 0u) {
    return true;
  }

  const bool need_grad = (grad_out != nullptr);
  const bool need_strain = (strain_grad_out != nullptr);
  const double ax = exact_exchange_fraction;
  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double omega = exx_df.omega;
  const bool is_sr = (exx_df.sr_omega > 0.0);
  const double sr_omega = is_sr ? exx_df.sr_omega : 0.0;
  const double vol = cell.volume();
  const double inv_4w2 = 0.25 / (omega * omega);
  const double inv_4w_sr2 = is_sr ? (0.25 / (sr_omega * sr_omega)) : 0.0;
  const double bg_prefactor =
      is_sr ? ((kPi / vol) * (1.0 / (sr_omega * sr_omega) - 1.0 / (omega * omega)))
            : (-kPi / (vol * omega * omega));
  const std::size_t nbf2 = nbf * nbf;

  std::vector<std::vector<double>> d_re(nk, std::vector<double>(nbf2, 0.0));
  std::vector<std::vector<double>> d_im(nk, std::vector<double>(nbf2, 0.0));
  for (std::size_t m = 0; m < nk; ++m) {
    if (densities_k[m].size() != nbf2) {
      error = "periodic k-point RS-GDF exchange derivatives density size mismatch";
      return false;
    }
    for (std::size_t i = 0; i < nbf2; ++i) {
      d_re[m][i] = densities_k[m][i].real();
      d_im[m][i] = densities_k[m][i].imag();
    }
  }

  // Step 0: Build response tensors per (m, n) pair and per unique q_u:
  //   M_r(m, n) = D(k_m) * L^r(m, n) * D(k_n)  [nbf x nbf],
  //   G_tilde(m, n)[P, mu, lam] = sum_r V(q_u)[P, r] * M_r(m, n)[mu, lam]  [naux x nbf2],
  //   X(q_u)[r, r'] = sum_{(m,n)->q_u} w_m w_n sum_{mu,lam} M_r[mu,lam] * conj(L^{r'}[mu,lam]),
  //   Lambda(q_u)[R, S] = (V(q_u) * X(q_u) * V(q_u)^H)[R, S]  [naux x naux].
  std::vector<std::vector<double>> g_tilde_re(nk * nk);
  std::vector<std::vector<double>> g_tilde_im(nk * nk);
  std::vector<std::vector<double>> x_re_q(nq), x_im_q(nq);
  std::vector<std::vector<double>> lam_re_q(nq), lam_im_q(nq);
  for (std::size_t u = 0; u < nq; ++u) {
    const std::size_t rank = exx_df.q_blocks[u].rank;
    x_re_q[u].assign(rank * rank, 0.0);
    x_im_q[u].assign(rank * rank, 0.0);
    lam_re_q[u].assign(naux * naux, 0.0);
    lam_im_q[u].assign(naux * naux, 0.0);
  }

  std::vector<double> l_mat_re(nbf2), l_mat_im(nbf2);
  std::vector<double> ld_re(nbf2), ld_im(nbf2);
  for (std::size_t m = 0; m < nk; ++m) {
    for (std::size_t n = 0; n < nk; ++n) {
      const std::size_t pidx = m * nk + n;
      const std::size_t u = exx_df.pair_to_q[pidx];
      const std::size_t rank = exx_df.q_blocks[u].rank;
      g_tilde_re[pidx].assign(naux * nbf2, 0.0);
      g_tilde_im[pidx].assign(naux * nbf2, 0.0);
      if (rank == 0u) continue;

      const double wmn = exx_df.kpoints[m].weight * exx_df.kpoints[n].weight;
      std::vector<double> m_flat_re(rank * nbf2, 0.0);
      std::vector<double> m_flat_im(rank * nbf2, 0.0);
      std::vector<double> l_flat_re(rank * nbf2, 0.0);
      std::vector<double> l_flat_im(rank * nbf2, 0.0);

      for (std::size_t r = 0; r < rank; ++r) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const double* sr = exx_df.l_pair_re[pidx].data() + (mu * rank + r) * nbf;
          const double* si_p = exx_df.l_pair_im[pidx].data() + (mu * rank + r) * nbf;
          for (std::size_t lam = 0; lam < nbf; ++lam) {
            l_mat_re[mu * nbf + lam] = sr[lam];
            l_mat_im[mu * nbf + lam] = si_p[lam];
            l_flat_re[r * nbf2 + mu * nbf + lam] = sr[lam];
            l_flat_im[r * nbf2 + mu * nbf + lam] = si_p[lam];
          }
        }
        complex_gemm_split('N', 'N', false, false, nbf, nbf, nbf, l_mat_re.data(), l_mat_im.data(),
                           d_re[n].data(), d_im[n].data(), ld_re.data(), ld_im.data(), 1.0, 0.0);
        complex_gemm_split('N', 'N', false, false, nbf, nbf, nbf, d_re[m].data(), d_im[m].data(),
                           ld_re.data(), ld_im.data(), m_flat_re.data() + r * nbf2,
                           m_flat_im.data() + r * nbf2, 1.0, 0.0);
      }

      // X(q_u) += w_m * w_n * M_flat * L_flat^H  [rank x rank].
      complex_gemm_split('N', 'T', false, true, rank, rank, nbf2, m_flat_re.data(),
                         m_flat_im.data(), l_flat_re.data(), l_flat_im.data(), x_re_q[u].data(),
                         x_im_q[u].data(), wmn, 1.0);

      // G_tilde(m, n) = V(q_u) * M_flat  [naux x nbf2].
      complex_gemm_split('N', 'N', false, false, naux, nbf2, rank,
                         exx_df.q_blocks[u].v_scaled_re.data(),
                         exx_df.q_blocks[u].v_scaled_im.data(), m_flat_re.data(), m_flat_im.data(),
                         g_tilde_re[pidx].data(), g_tilde_im[pidx].data(), 1.0, 0.0);
    }
  }

  for (std::size_t u = 0; u < nq; ++u) {
    const std::size_t rank = exx_df.q_blocks[u].rank;
    if (rank == 0u) continue;
    std::vector<double> vx_re(naux * rank, 0.0), vx_im(naux * rank, 0.0);
    complex_gemm_split('N', 'N', false, false, naux, rank, rank,
                       exx_df.q_blocks[u].v_scaled_re.data(), exx_df.q_blocks[u].v_scaled_im.data(),
                       x_re_q[u].data(), x_im_q[u].data(), vx_re.data(), vx_im.data(), 1.0, 0.0);
    complex_gemm_split('N', 'T', false, true, naux, naux, rank, vx_re.data(), vx_im.data(),
                       exx_df.q_blocks[u].v_scaled_re.data(), exx_df.q_blocks[u].v_scaled_im.data(),
                       lam_re_q[u].data(), lam_im_q[u].data(), 1.0, 0.0);
  }

  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  const unsigned max_l_2c = 2u * max_aux_l + 1u;
  const unsigned max_l_3c = 2u * max_orb_l + max_aux_l + 1u;
  const double log_tol = std::max(1.0, -std::log(tol) + 2.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const unsigned hw = runtime::web_threads::max_web_threads();

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t s = 0; s < aux_shells.size(); ++s) {
    aux_hermites[s].reserve(aux_shells[s].primitives.size());
    for (const auto& pr : aux_shells[s].primitives) {
      aux_hermites[s].push_back(build_single_hermite_1d(aux_shells[s].l, pr.exponent));
    }
  }

  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;

  struct OrbPairAll {
    std::size_t si{};
    std::size_t sj{};
  };
  std::vector<OrbPairAll> all_orb_pairs;
  all_orb_pairs.reserve(orb_shells.size() * orb_shells.size());
  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    for (std::size_t sj = 0; sj < orb_shells.size(); ++sj) all_orb_pairs.push_back({si, sj});
  }

  const double rec_cut = search_recip_ewald_cutoff(omega, vol, tol, std::max(max_l_2c, max_l_3c));
  std::vector<double> aux_monopoles;

  // --- 1. Reciprocal-space LR 3c + LR 2c exchange derivatives per unique q_u ---
  for (std::size_t u = 0; u < nq; ++u) {
    if (exx_df.q_blocks[u].rank == 0u) continue;
    std::vector<core::ReciprocalVector> gvecs;
    if (!collect_full_sphere_shifted_g_vectors(cell, exx_df.q_blocks[u].q_cart,
                                               exx_df.q_blocks[u].is_zero, rec_cut, gvecs, error)) {
      return false;
    }
    const std::size_t ng = gvecs.size();
    std::vector<double> ft_aux_re, ft_aux_im, monos;
    evaluate_ft_aux_gamma(aux_shells, naux, gvecs, ft_aux_re, ft_aux_im, monos);
    if (exx_df.q_blocks[u].is_zero) aux_monopoles = std::move(monos);
    if (ng == 0u) continue;

    // Cancellation-safe evaluation of f(x) = (1 - (1 + x) * exp(-x)) / x^2
    // so -2 * d/d(g2) [(exp(-a*g2) - exp(-b*g2))/g2] = 2 * (b^2 f(b*g2) - a^2 f(a*g2))
    // never subtracts singular 1/g^4 terms at small nonzero transfers.
    auto kernel_deriv_aux = [](double x) noexcept -> double {
      if (std::abs(x) < 1.0e-3) {
        return 0.5 - x / 3.0 + (x * x) / 8.0 - (x * x * x) / 30.0 + (x * x * x * x) / 144.0;
      }
      return -(std::expm1(-x) + x * std::exp(-x)) / (x * x);
    };
    std::vector<double> gx(ng), gy(ng), gz(ng), g2(ng), g_weights(ng), g_dk_weights(ng);
    for (std::size_t ig = 0; ig < ng; ++ig) {
      gx[ig] = gvecs[ig].vector[0];
      gy[ig] = gvecs[ig].vector[1];
      gz[ig] = gvecs[ig].vector[2];
      g2[ig] = gvecs[ig].norm_squared;
      if (is_sr) {
        const double delta = inv_4w_sr2 - inv_4w2;
        const double x = g2[ig] * delta;
        const double ratio = (std::abs(x) < 1.0e-5)
                                 ? delta * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
                                 : (-std::expm1(-x) / g2[ig]);
        g_weights[ig] = (4.0 * kPi / vol) * std::exp(-g2[ig] * inv_4w2) * ratio;
        g_dk_weights[ig] =
            (8.0 * kPi / vol) * (inv_4w_sr2 * inv_4w_sr2 * kernel_deriv_aux(g2[ig] * inv_4w_sr2) -
                                 inv_4w2 * inv_4w2 * kernel_deriv_aux(g2[ig] * inv_4w2));
      } else {
        const double w_df = (4.0 * kPi / vol) * std::exp(-g2[ig] * inv_4w2) / g2[ig];
        g_weights[ig] = w_df;
        g_dk_weights[ig] = w_df * 2.0 * (1.0 / g2[ig] + inv_4w2);
      }
    }

    // Build summed pair weights per ket k_n:
    //   G_sum(n)[P, col] = sum_{m: (m,n)->q_u} w_m w_n G_tilde(m, n)[P, col].
    // Note: each (m, n) with k_n - k_m = q_u has unique m for a given n!
    std::vector<std::vector<double>> g_sum_re(nk, std::vector<double>(naux * nbf2, 0.0));
    std::vector<std::vector<double>> g_sum_im(nk, std::vector<double>(naux * nbf2, 0.0));
    std::vector<bool> n_active(nk, false);
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t n = 0; n < nk; ++n) {
        if (exx_df.pair_to_q[m * nk + n] != u) continue;
        n_active[n] = true;
        const std::size_t pidx = m * nk + n;
        const double wmn = exx_df.kpoints[m].weight * exx_df.kpoints[n].weight;
        for (std::size_t i = 0; i < naux * nbf2; ++i) {
          g_sum_re[n][i] += wmn * g_tilde_re[pidx][i];
          g_sum_im[n][i] += wmn * g_tilde_im[pidx][i];
        }
      }
    }

    // Weighted auxiliary FT: wc_aux[P, ig] = (-ax/2) * g_weights[ig] * conj(chi_P(k_G)).
    std::vector<double> wc_aux_re(naux * ng, 0.0), wc_aux_im(naux * ng, 0.0);
    for (std::size_t p = 0; p < naux; ++p) {
      for (std::size_t ig = 0; ig < ng; ++ig) {
        const double fac = -0.5 * ax * g_weights[ig];
        wc_aux_re[p * ng + ig] = fac * ft_aux_re[p * ng + ig];
        wc_aux_im[p * ng + ig] = -fac * ft_aux_im[p * ng + ig];
      }
    }

    // U(n)[col, ig] = G_sum(n)^T * wc_aux  [nbf2 x ng] so Re[U(n) * exp(-i k_n . T_b) dI] = dE_LR.
    std::vector<std::vector<double>> u_orb_re(nk), u_orb_im(nk);
    for (std::size_t n = 0; n < nk; ++n) {
      if (!n_active[n]) continue;
      u_orb_re[n].assign(nbf2 * ng, 0.0);
      u_orb_im[n].assign(nbf2 * ng, 0.0);
      complex_gemm_split('T', 'N', false, false, nbf2, ng, naux, g_sum_re[n].data(),
                         g_sum_im[n].data(), wc_aux_re.data(), wc_aux_im.data(), u_orb_re[n].data(),
                         u_orb_im[n].data(), 1.0, 0.0);
    }

    // 1a. Orbital-center LR derivatives + accumulate rho_tilde(n)[col, ig].
    std::vector<std::vector<double>> rho_re(nk), rho_im(nk);
    for (std::size_t n = 0; n < nk; ++n) {
      if (n_active[n]) {
        rho_re[n].assign(nbf2 * ng, 0.0);
        rho_im[n].assign(nbf2 * ng, 0.0);
      }
    }

    const unsigned nthreads_lr =
        static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), all_orb_pairs.size()));
    std::vector<std::vector<double>> tls_g;
    if (need_grad) tls_g.assign(nthreads_lr, std::vector<double>(3u * nat, 0.0));
    std::vector<std::array<double, 9>> tls_s(nthreads_lr, std::array<double, 9>{});

    detail::run_df_host_parallel_workers(nthreads_lr, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g[tid].data() : nullptr;
      auto& ls = tls_s[tid];
      std::vector<double> cos_mkn(nk), sin_mkn(nk);
      std::vector<double> u_cart_re, u_cart_im, pair_ft_re, pair_ft_im;
      auto mul3 = [](double xr, double xi, double yr, double yi, double zr, double zi,
                     double& out_r, double& out_i) {
        const double xyr = xr * yr - xi * yi;
        const double xyi = xr * yi + xi * yr;
        out_r = xyr * zr - xyi * zi;
        out_i = xyr * zi + xyi * zr;
      };

      for (std::size_t idx = tid; idx < all_orb_pairs.size(); idx += nt) {
        const std::size_t si = all_orb_pairs[idx].si;
        const std::size_t sj = all_orb_pairs[idx].sj;
        const auto& sha = orb_shells[si];
        const auto& shb = orb_shells[sj];
        const std::size_t na_cart = sha.cart_components.size();
        const std::size_t nb_cart = shb.cart_components.size();
        const std::size_t nab_cart = na_cart * nb_cart;

        u_cart_re.assign(nk * nab_cart * ng, 0.0);
        u_cart_im.assign(nk * nab_cart * ng, 0.0);
        for (std::size_t n = 0; n < nk; ++n) {
          if (!n_active[n]) continue;
          for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
            const std::size_t mu = sha.ao_begin + aa;
            for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
              const std::size_t lam = shb.ao_begin + ab;
              const std::size_t col = mu * nbf + lam;
              const double* ur = u_orb_re[n].data() + col * ng;
              const double* ui = u_orb_im[n].data() + col * ng;
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const double wa = sha.cart_to_ao[aa * na_cart + ca];
                if (wa == 0.0) continue;
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                  if (w == 0.0) continue;
                  double* dr = u_cart_re.data() + (n * nab_cart + ca * nb_cart + cb) * ng;
                  double* di = u_cart_im.data() + (n * nab_cart + ca * nb_cart + cb) * ng;
                  for (std::size_t ig = 0; ig < ng; ++ig) {
                    dr[ig] += w * ur[ig];
                    di[ig] += w * ui[ig];
                  }
                }
              }
            }
          }
        }

        pair_ft_re.assign(nk * nab_cart * ng, 0.0);
        pair_ft_im.assign(nk * nab_cart * ng, 0.0);

        std::array<double, 3> shift_b0{};
        std::array<double, 3> n_b0{};
        min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
        const double pair_alpha_eff =
            (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
        const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

        double ga[3]{0.0, 0.0, 0.0};
        double gb[3]{0.0, 0.0, 0.0};

        for (const auto& tr : orb_pair_trans) {
          const std::array<double, 3> bpos{
              shb.center[0] + shift_b0[0] + tr.vector[0],
              shb.center[1] + shift_b0[1] + tr.vector[1],
              shb.center[2] + shift_b0[2] + tr.vector[2],
          };
          const double dx = sha.center[0] - bpos[0];
          const double dy = sha.center[1] - bpos[1];
          const double dz = sha.center[2] - bpos[2];
          const double ab2 = dx * dx + dy * dy + dz * dz;
          if (ab2 > pair_rcut_sq) continue;
          const double d_vec[3]{dx, dy, dz};

          for (std::size_t n = 0; n < nk; ++n) {
            if (!n_active[n]) continue;
            bloch_phase_from_shifts(exx_df.kpoints[n].fractional, n_b0, tr.shift, cos_mkn[n],
                                    sin_mkn[n]);
            sin_mkn[n] = -sin_mkn[n];
          }

          for (const auto& pa : sha.primitives) {
            for (const auto& pb : shb.primitives) {
              const double p = pa.exponent + pb.exponent;
              const double mu_exp = (pa.exponent * pb.exponent) / p;
              if (mu_exp * ab2 > log_tol + 4.0) continue;
              const double pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
              const double inv_4p = 0.25 / p;
              const double inv_2p = 0.5 / p;
              const double alpha_over_p = pa.exponent / p;
              const double px = (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p;
              const double py = (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p;
              const double pz = (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p;

              const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[0], bpos[0]);
              const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[1], bpos[1]);
              const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                    sha.center[2], bpos[2]);

              for (std::size_t ig = 0; ig < ng; ++ig) {
                const double g_decay = std::exp(-g2[ig] * inv_4p);
                if (g_decay < 1.0e-18) continue;
                const double gp = gx[ig] * px + gy[ig] * py + gz[ig] * pz;
                const double scale = pre * g_decay;
                const double cgp = scale * std::cos(gp);
                const double sgp = scale * std::sin(gp);
                const double g_vec[3]{gx[ig], gy[ig], gz[ig]};

                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const std::size_t cidx = ca * nb_cart + cb;
                    const auto& lb = shb.cart_components[cb];

                    double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
                    hermite_fourier_1d(ex, la[0], lb[0], gx[ig], fx_r, fx_i);
                    hermite_fourier_1d(ey, la[1], lb[1], gy[ig], fy_r, fy_i);
                    hermite_fourier_1d(ez, la[2], lb[2], gz[ig], fz_r, fz_i);
                    double tr_r, tr_i;
                    mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, tr_r, tr_i);
                    const double rho_r = tr_r * cgp - tr_i * sgp;
                    const double rho_i = tr_r * sgp + tr_i * cgp;

                    // Sum effective weight across active k_n: w_eff = sum_n U_cart(n) * exp(-i k_n
                    // . T_b).
                    double wr = 0.0, wi = 0.0;
                    for (std::size_t n = 0; n < nk; ++n) {
                      if (!n_active[n]) continue;
                      const std::size_t off = (n * nab_cart + cidx) * ng + ig;
                      const double ck = cos_mkn[n];
                      const double sk = sin_mkn[n];
                      pair_ft_re[off] += ck * rho_r - sk * rho_i;
                      pair_ft_im[off] += ck * rho_i + sk * rho_r;
                      const double ur = u_cart_re[off];
                      const double ui = u_cart_im[off];
                      wr += ur * ck - ui * sk;
                      wi += ur * sk + ui * ck;
                    }
                    if (wr == 0.0 && wi == 0.0) continue;

                    double dfx_r, dfx_i, dfy_r, dfy_i, dfz_r, dfz_i;
                    hermite_fourier_1d_deriv_a(ex, la[0], lb[0], pa.exponent, gx[ig], dfx_r, dfx_i);
                    hermite_fourier_1d_deriv_a(ey, la[1], lb[1], pa.exponent, gy[ig], dfy_r, dfy_i);
                    hermite_fourier_1d_deriv_a(ez, la[2], lb[2], pa.exponent, gz[ig], dfz_r, dfz_i);
                    double dax_r, dax_i, day_r, day_i, daz_r, daz_i;
                    mul3(dfx_r, dfx_i, fy_r, fy_i, fz_r, fz_i, dax_r, dax_i);
                    mul3(fx_r, fx_i, dfy_r, dfy_i, fz_r, fz_i, day_r, day_i);
                    mul3(fx_r, fx_i, fy_r, fy_i, dfz_r, dfz_i, daz_r, daz_i);

                    const double gx_a_r = dax_r * cgp - dax_i * sgp;
                    const double gx_a_i = dax_r * sgp + dax_i * cgp;
                    const double gy_a_r = day_r * cgp - day_i * sgp;
                    const double gy_a_i = day_r * sgp + day_i * cgp;
                    const double gz_a_r = daz_r * cgp - daz_i * sgp;
                    const double gz_a_i = daz_r * sgp + daz_i * cgp;

                    const double da_val[3]{wr * gx_a_r - wi * gx_a_i, wr * gy_a_r - wi * gy_a_i,
                                           wr * gz_a_r - wi * gz_a_i};
                    const double sum_val_fac = wr * (-rho_i) - wi * rho_r;

                    if (need_grad) {
                      ga[0] += da_val[0];
                      ga[1] += da_val[1];
                      ga[2] += da_val[2];
                      gb[0] += gx[ig] * sum_val_fac - da_val[0];
                      gb[1] += gy[ig] * sum_val_fac - da_val[1];
                      gb[2] += gz[ig] * sum_val_fac - da_val[2];
                    }
                    if (need_strain) {
                      const double w_rho = wr * rho_r - wi * rho_i;
                      double w_dg[3]{0.0, 0.0, 0.0};
                      if (la[0] + lb[0] + la[1] + lb[1] + la[2] + lb[2] > 0u) {
                        double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
                        hermite_fourier_1d_deriv_g(ex, la[0], lb[0], gx[ig], dgx1_r, dgx1_i);
                        hermite_fourier_1d_deriv_g(ey, la[1], lb[1], gy[ig], dgy1_r, dgy1_i);
                        hermite_fourier_1d_deriv_g(ez, la[2], lb[2], gz[ig], dgz1_r, dgz1_i);
                        double dg_c_r[3], dg_c_i[3];
                        mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, dg_c_r[0], dg_c_i[0]);
                        mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, dg_c_r[1], dg_c_i[1]);
                        mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, dg_c_r[2], dg_c_i[2]);
                        for (int b = 0; b < 3; ++b) {
                          const double dgr = dg_c_r[b] * cgp - dg_c_i[b] * sgp;
                          const double dgi = dg_c_r[b] * sgp + dg_c_i[b] * cgp;
                          w_dg[b] = wr * dgr - wi * dgi;
                        }
                      }
                      for (int a = 0; a < 3; ++a) {
                        const double d_tilde_d_a =
                            da_val[a] - alpha_over_p * g_vec[a] * sum_val_fac;
                        for (int b = 0; b < 3; ++b) {
                          ls[static_cast<std::size_t>(3 * a + b)] +=
                              d_tilde_d_a * d_vec[b] +
                              g_vec[a] * (inv_2p * g_vec[b] * w_rho - w_dg[b]);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }

        for (std::size_t n = 0; n < nk; ++n) {
          if (!n_active[n]) continue;
          const double* cr = pair_ft_re.data() + n * nab_cart * ng;
          const double* ci = pair_ft_im.data() + n * nab_cart * ng;
          for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
            const std::size_t mu = sha.ao_begin + aa;
            for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
              const std::size_t lam = shb.ao_begin + ab;
              const std::size_t col = mu * nbf + lam;
              double* dr = rho_re[n].data() + col * ng;
              double* di = rho_im[n].data() + col * ng;
              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const double wa = sha.cart_to_ao[aa * na_cart + ca];
                if (wa == 0.0) continue;
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                  if (w == 0.0) continue;
                  const double* sr = cr + (ca * nb_cart + cb) * ng;
                  const double* si_p = ci + (ca * nb_cart + cb) * ng;
                  for (std::size_t ig = 0; ig < ng; ++ig) {
                    dr[ig] += w * sr[ig];
                    di[ig] += w * si_p[ig];
                  }
                }
              }
            }
          }
        }

        if (need_grad) {
          lg[3u * sha.atom_index] += ga[0];
          lg[3u * sha.atom_index + 1u] += ga[1];
          lg[3u * sha.atom_index + 2u] += ga[2];
          lg[3u * shb.atom_index] += gb[0];
          lg[3u * shb.atom_index + 1u] += gb[1];
          lg[3u * shb.atom_index + 2u] += gb[2];
        }
      }
    });

    for (unsigned t = 0; t < nthreads_lr; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s[t][k];
      }
    }

    // Build effective auxiliary response H_aux[P, ig] such that:
    //   dE_LR(q_u) / d(chi_P^*(k_G)) -> sum_P wg * Re[(d chi_P(k_G))^* * H_aux[P, ig]]:
    //   3c: (-ax/2) * sum_n G_sum(n)[P, col] * rho_tilde(n)[col, ig]
    //   2c: (+ax/2) * sum_Q Lambda(q_u)[P, Q] * chi_Q(k_G)
    // Wait: check 2c index order:
    //   +(ax/4) * sum_{R,S} Lambda^*_{RS} * (d chi_R * chi_S^* + chi_R * d chi_S^*)
    //   = +(ax/2) * Re[ sum_R (d chi_R)^* * (sum_S Lambda_{RS} * chi_S) ] (since Lambda^H =
    //   Lambda)!
    std::vector<double> rho_aux_re(naux * ng, 0.0), rho_aux_im(naux * ng, 0.0);
    for (std::size_t n = 0; n < nk; ++n) {
      if (!n_active[n]) continue;
      complex_gemm_split('N', 'N', false, false, naux, ng, nbf2, g_sum_re[n].data(),
                         g_sum_im[n].data(), rho_re[n].data(), rho_im[n].data(), rho_aux_re.data(),
                         rho_aux_im.data(), 1.0, 1.0);
    }
    std::vector<double> lam_ft_re(naux * ng, 0.0), lam_ft_im(naux * ng, 0.0);
    complex_gemm_split('N', 'N', false, false, naux, ng, naux, lam_re_q[u].data(),
                       lam_im_q[u].data(), ft_aux_re.data(), ft_aux_im.data(), lam_ft_re.data(),
                       lam_ft_im.data(), 1.0, 0.0);

    std::vector<double> h_aux_re(naux * ng, 0.0), h_aux_im(naux * ng, 0.0);
    for (std::size_t i = 0; i < naux * ng; ++i) {
      h_aux_re[i] = 0.5 * ax * (lam_ft_re[i] - rho_aux_re[i]);
      h_aux_im[i] = 0.5 * ax * (lam_ft_im[i] - rho_aux_im[i]);
    }

    // 1b. Auxiliary-center LR nuclear gradient.
    if (need_grad) {
      for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
        const auto& shp = aux_shells[sp];
        double gx_a = 0.0, gy_a = 0.0, gz_a = 0.0;
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          const double* pr = ft_aux_re.data() + p_idx * ng;
          const double* pi = ft_aux_im.data() + p_idx * ng;
          const double* hr = h_aux_re.data() + p_idx * ng;
          const double* hi = h_aux_im.data() + p_idx * ng;
          for (std::size_t ig = 0; ig < ng; ++ig) {
            const double fac = g_weights[ig] * (pr[ig] * hi[ig] - pi[ig] * hr[ig]);
            gx_a += fac * gx[ig];
            gy_a += fac * gy[ig];
            gz_a += fac * gz[ig];
          }
        }
        (*grad_out)[3u * shp.atom_index] += gx_a;
        (*grad_out)[3u * shp.atom_index + 1u] += gy_a;
        (*grad_out)[3u * shp.atom_index + 2u] += gz_a;
      }
    }

    // 1c. Kernel/volume + auxiliary-FT k_G-derivative strain contributions.
    if (need_strain) {
      for (std::size_t ig = 0; ig < ng; ++ig) {
        double term_3c = 0.0;
        double term_2c = 0.0;
        for (std::size_t p = 0; p < naux; ++p) {
          const double pr = ft_aux_re[p * ng + ig];
          const double pi = ft_aux_im[p * ng + ig];
          term_3c += pr * rho_aux_re[p * ng + ig] + pi * rho_aux_im[p * ng + ig];
          term_2c += pr * lam_ft_re[p * ng + ig] + pi * lam_ft_im[p * ng + ig];
        }
        const double coeff_g = -0.5 * ax * term_3c + 0.25 * ax * term_2c;
        const double e_g = g_weights[ig] * coeff_g;
        const double e_g_dk = g_dk_weights[ig] * coeff_g;
        const double gv[3]{gx[ig], gy[ig], gz[ig]};
        for (int a = 0; a < 3; ++a) {
          (*strain_grad_out)[static_cast<std::size_t>(3 * a + a)] -= e_g;
          for (int b = 0; b < 3; ++b) {
            (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += e_g_dk * gv[a] * gv[b];
          }
        }
      }

      auto mul3 = [](double xr, double xi, double yr, double yi, double zr, double zi,
                     double& out_r, double& out_i) {
        const double xyr = xr * yr - xi * yi;
        const double xyi = xr * yi + xi * yr;
        out_r = xyr * zr - xyi * zi;
        out_i = xyr * zi + xyi * zr;
      };
      for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
        const auto& shp = aux_shells[sp];
        const std::size_t np_cart = shp.cart_components.size();
        std::vector<double> hc_re(np_cart * ng, 0.0), hc_im(np_cart * ng, 0.0);
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          const double* hr = h_aux_re.data() + p_idx * ng;
          const double* hi = h_aux_im.data() + p_idx * ng;
          for (std::size_t ci = 0; ci < np_cart; ++ci) {
            const double w = shp.cart_to_ao[ap * np_cart + ci];
            if (w == 0.0) continue;
            double* dr = hc_re.data() + ci * ng;
            double* di = hc_im.data() + ci * ng;
            for (std::size_t ig = 0; ig < ng; ++ig) {
              dr[ig] += w * hr[ig];
              di[ig] += w * hi[ig];
            }
          }
        }
        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double a_exp = shp.primitives[ip].exponent;
          const double pre = shp.primitives[ip].coefficient * std::pow(kPi / a_exp, 1.5);
          const double inv_4a = 0.25 / a_exp;
          const double inv_2a = 0.5 / a_exp;
          const auto& ep = aux_hermites[sp][ip];
          for (std::size_t ig = 0; ig < ng; ++ig) {
            const double g_decay = std::exp(-g2[ig] * inv_4a);
            if (g_decay < 1.0e-18) continue;
            const double ga =
                gx[ig] * shp.center[0] + gy[ig] * shp.center[1] + gz[ig] * shp.center[2];
            const double scale = pre * g_decay;
            const double cga = scale * std::cos(ga);
            const double sga = scale * std::sin(ga);
            const double gv[3]{gx[ig], gy[ig], gz[ig]};
            for (std::size_t ci = 0; ci < np_cart; ++ci) {
              const double hr = hc_re[ci * ng + ig];
              const double hi = hc_im[ci * ng + ig];
              if (hr == 0.0 && hi == 0.0) continue;
              const auto& lc = shp.cart_components[ci];
              double fx_r, fx_i, fy_r, fy_i, fz_r, fz_i;
              hermite_fourier_1d(ep, lc[0], 0u, gx[ig], fx_r, fx_i);
              hermite_fourier_1d(ep, lc[1], 0u, gy[ig], fy_r, fy_i);
              hermite_fourier_1d(ep, lc[2], 0u, gz[ig], fz_r, fz_i);
              double h_r, h_i;
              mul3(fx_r, fx_i, fy_r, fy_i, fz_r, fz_i, h_r, h_i);
              double dhr[3]{0.0, 0.0, 0.0}, dhi[3]{0.0, 0.0, 0.0};
              if (lc[0] + lc[1] + lc[2] > 0u) {
                double dgx1_r, dgx1_i, dgy1_r, dgy1_i, dgz1_r, dgz1_i;
                hermite_fourier_1d_deriv_g(ep, lc[0], 0u, gx[ig], dgx1_r, dgx1_i);
                hermite_fourier_1d_deriv_g(ep, lc[1], 0u, gy[ig], dgy1_r, dgy1_i);
                hermite_fourier_1d_deriv_g(ep, lc[2], 0u, gz[ig], dgz1_r, dgz1_i);
                mul3(dgx1_r, dgx1_i, fy_r, fy_i, fz_r, fz_i, dhr[0], dhi[0]);
                mul3(fx_r, fx_i, dgy1_r, dgy1_i, fz_r, fz_i, dhr[1], dhi[1]);
                mul3(fx_r, fx_i, fy_r, fy_i, dgz1_r, dgz1_i, dhr[2], dhi[2]);
              }
              const double f0_r = h_r * cga - h_i * sga;
              const double f0_i = h_r * sga + h_i * cga;
              const double wg = g_weights[ig];
              for (int b = 0; b < 3; ++b) {
                const double df_r = (dhr[b] * cga - dhi[b] * sga) - inv_2a * gv[b] * f0_r;
                const double df_i = (dhr[b] * sga + dhi[b] * cga) - inv_2a * gv[b] * f0_i;
                const double dot = df_r * hr + df_i * hi;
                for (int a = 0; a < 3; ++a) {
                  (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += -wg * gv[a] * dot;
                }
              }
            }
          }
        }
      }
    }
  }

  // --- 2. G = 0 background derivatives (ONLY for q_u == 0, i.e., m == n) -----
  for (std::size_t u = 0; u < nq; ++u) {
    if (!exx_df.q_blocks[u].is_zero || exx_df.q_blocks[u].rank == 0u) continue;
    if (aux_monopoles.empty()) {
      std::vector<double> dummy_r, dummy_i;
      std::vector<core::ReciprocalVector> empty_g;
      evaluate_ft_aux_gamma(aux_shells, naux, empty_g, dummy_r, dummy_i, aux_monopoles);
    }

    // D_bg(k_n)[mu, lam] = (-ax/2) * bg_prefactor * sum_{m: (m,n)->q_u} w_m w_n *
    //   sum_P Q_P * G_tilde(m, n)[P, mu, lam]
    // Accumulating every zero-transfer pair (m, n) keeps background forces and
    // volume strain exact even when an explicit k-point set contains reciprocal-
    // equivalent points.
    std::vector<std::vector<double>> dbg_re(nk, std::vector<double>(nbf2, 0.0));
    std::vector<std::vector<double>> dbg_im(nk, std::vector<double>(nbf2, 0.0));
    for (std::size_t m = 0; m < nk; ++m) {
      const double wm = exx_df.kpoints[m].weight;
      for (std::size_t n = 0; n < nk; ++n) {
        if (exx_df.pair_to_q[m * nk + n] != u) continue;
        const std::size_t pidx = m * nk + n;
        const double wn = exx_df.kpoints[n].weight;
        const double fac = -0.5 * ax * bg_prefactor * wm * wn;
        for (std::size_t p = 0; p < naux; ++p) {
          const double qp = fac * aux_monopoles[p];
          if (qp == 0.0) continue;
          const double* gr = g_tilde_re[pidx].data() + p * nbf2;
          const double* gi = g_tilde_im[pidx].data() + p * nbf2;
          for (std::size_t col = 0; col < nbf2; ++col) {
            dbg_re[n][col] += qp * gr[col];
            dbg_im[n][col] += qp * gi[col];
          }
        }
      }
    }

    double tr_dbg_s = 0.0;
    for (const auto& pair : all_orb_pairs) {
      const auto& sha = orb_shells[pair.si];
      const auto& shb = orb_shells[pair.sj];
      const std::size_t na_cart = sha.cart_components.size();
      const std::size_t nb_cart = shb.cart_components.size();
      const std::size_t nab_cart = na_cart * nb_cart;

      std::vector<double> dc_re(nk * nab_cart, 0.0);
      std::vector<double> dc_im(nk * nab_cart, 0.0);
      bool any_d = false;
      for (std::size_t m = 0; m < nk; ++m) {
        for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
          const std::size_t mu = sha.ao_begin + aa;
          for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
            const std::size_t lam = shb.ao_begin + ab;
            const double vr = dbg_re[m][mu * nbf + lam];
            const double vi = dbg_im[m][mu * nbf + lam];
            if (vr == 0.0 && vi == 0.0) continue;
            any_d = true;
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const double wa = sha.cart_to_ao[aa * na_cart + ca];
              if (wa == 0.0) continue;
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                if (w == 0.0) continue;
                dc_re[m * nab_cart + ca * nb_cart + cb] += w * vr;
                dc_im[m * nab_cart + ca * nb_cart + cb] += w * vi;
              }
            }
          }
        }
      }
      if (!any_d) continue;

      std::array<double, 3> shift_b0{};
      std::array<double, 3> n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      for (const auto& tr : orb_pair_trans) {
        const std::array<double, 3> bpos{
            shb.center[0] + shift_b0[0] + tr.vector[0],
            shb.center[1] + shift_b0[1] + tr.vector[1],
            shb.center[2] + shift_b0[2] + tr.vector[2],
        };
        const double dx = sha.center[0] - bpos[0];
        const double dy = sha.center[1] - bpos[1];
        const double dz = sha.center[2] - bpos[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        if (ab2 > pair_rcut_sq) continue;
        const double d_vec[3]{dx, dy, dz};

        // Weight on real primitive overlap S_prim(T_b): sum_m Re[conj(D_bg(m)) * exp(+i k_m .
        // T_b)].
        std::vector<double> w_eff(nab_cart, 0.0);
        for (std::size_t m = 0; m < nk; ++m) {
          double ck = 1.0, sk = 0.0;
          bloch_phase_from_shifts(exx_df.kpoints[m].fractional, n_b0, tr.shift, ck, sk);
          const double* dr = dc_re.data() + m * nab_cart;
          const double* di = dc_im.data() + m * nab_cart;
          for (std::size_t c = 0; c < nab_cart; ++c) {
            w_eff[c] += dr[c] * ck + di[c] * sk;
          }
        }

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu_exp = (pa.exponent * pb.exponent) / p;
            if (mu_exp * ab2 > log_tol + 4.0) continue;
            const double ov_pre = pa.coefficient * pb.coefficient * std::pow(kPi / p, 1.5);
            const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);
            double ga[3]{0.0, 0.0, 0.0};
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const double w = ov_pre * w_eff[ca * nb_cart + cb];
                if (w == 0.0) continue;
                const auto& lb = shb.cart_components[cb];
                const double sx = ex.at(la[0], lb[0], 0);
                const double sy = ey.at(la[1], lb[1], 0);
                const double sz = ez.at(la[2], lb[2], 0);
                if (need_strain) tr_dbg_s += w * sx * sy * sz;
                const double dsx = hermite_deriv_a(ex, la[0], lb[0], 0, pa.exponent);
                const double dsy = hermite_deriv_a(ey, la[1], lb[1], 0, pa.exponent);
                const double dsz = hermite_deriv_a(ez, la[2], lb[2], 0, pa.exponent);
                ga[0] += w * dsx * sy * sz;
                ga[1] += w * sx * dsy * sz;
                ga[2] += w * sx * sy * dsz;
              }
            }
            if (need_grad && sha.atom_index != shb.atom_index) {
              (*grad_out)[3u * sha.atom_index] += ga[0];
              (*grad_out)[3u * sha.atom_index + 1u] += ga[1];
              (*grad_out)[3u * sha.atom_index + 2u] += ga[2];
              (*grad_out)[3u * shb.atom_index] -= ga[0];
              (*grad_out)[3u * shb.atom_index + 1u] -= ga[1];
              (*grad_out)[3u * shb.atom_index + 2u] -= ga[2];
            }
            if (need_strain) {
              for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                  (*strain_grad_out)[static_cast<std::size_t>(3 * a + b)] += ga[a] * d_vec[b];
                }
              }
            }
          }
        }
      }
    }

    if (need_strain) {
      double q_lam_q = 0.0;
      for (std::size_t r = 0; r < naux; ++r) {
        const double qr = aux_monopoles[r];
        if (qr == 0.0) continue;
        for (std::size_t s = 0; s < naux; ++s) {
          q_lam_q += qr * lam_re_q[u][r * naux + s] * aux_monopoles[s];
        }
      }
      const double bg_vol = -tr_dbg_s - (0.25 * ax * bg_prefactor) * q_lam_q;
      (*strain_grad_out)[0] += bg_vol;
      (*strain_grad_out)[4] += bg_vol;
      (*strain_grad_out)[8] += bg_vol;
    }
  }

  // --- 3. Real-space short-range 2-center derivative +(ax/4) sum_q Re[Tr(Lambda^H dM^SR)] ---
  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, max_l_2c);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  struct Task2c {
    std::size_t sp{};
    std::size_t sq{};
  };
  std::vector<Task2c> tasks_2c;
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const std::size_t sq_end = need_strain ? (sp + 1u) : sp;
    for (std::size_t sq = 0; sq < sq_end; ++sq) {
      if (need_strain || aux_shells[sp].atom_index != aux_shells[sq].atom_index) {
        tasks_2c.push_back({sp, sq});
      }
    }
  }

  std::atomic<bool> failed_exx{false};
  std::mutex err_mutex_exx;

  if (!tasks_2c.empty()) {
    const unsigned nthreads_2c =
        static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks_2c.size()));
    std::vector<std::vector<double>> tls_g2;
    if (need_grad) tls_g2.assign(nthreads_2c, std::vector<double>(3u * nat, 0.0));
    std::vector<std::array<double, 9>> tls_s2(nthreads_2c, std::array<double, 9>{});
    detail::run_df_host_parallel_workers(nthreads_2c, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g2[tid].data() : nullptr;
      auto& ls = tls_s2[tid];
      std::vector<double> r_scratch, r0, r_sum;
      std::vector<double> r_vec_sum[3];
      std::vector<double> lam_cart_re, lam_cart_im;
      for (std::size_t idx = tid; idx < tasks_2c.size(); idx += nt) {
        if (failed_exx.load(std::memory_order_relaxed)) return;
        const std::size_t sp = tasks_2c[idx].sp;
        const std::size_t sq = tasks_2c[idx].sq;
        const auto& shp = aux_shells[sp];
        const auto& shq = aux_shells[sq];
        const std::size_t np_cart = shp.cart_components.size();
        const std::size_t nq_cart = shq.cart_components.size();
        const unsigned lmax = shp.l + shq.l + 1u;
        if (lmax > kMaxRangeOrder) {
          std::lock_guard<std::mutex> lk(err_mutex_exx);
          error = "periodic k-point RS-GDF 2c exchange gradient angular momentum exceeds bound";
          failed_exx.store(true, std::memory_order_relaxed);
          return;
        }
        const double pair_fac = (sp == sq) ? (0.25 * ax) : (0.5 * ax);
        lam_cart_re.assign(nq * np_cart * nq_cart, 0.0);
        lam_cart_im.assign(nq * np_cart * nq_cart, 0.0);
        bool any_lam = false;
        for (std::size_t u = 0; u < nq; ++u) {
          if (exx_df.q_blocks[u].rank == 0u) continue;
          double* lr = lam_cart_re.data() + u * np_cart * nq_cart;
          double* li = lam_cart_im.data() + u * np_cart * nq_cart;
          for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
            const std::size_t p_idx = shp.ao_begin + ap;
            for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
              const std::size_t q_idx = shq.ao_begin + aq;
              const double vr = pair_fac * lam_re_q[u][p_idx * naux + q_idx];
              const double vi = pair_fac * lam_im_q[u][p_idx * naux + q_idx];
              if (vr == 0.0 && vi == 0.0) continue;
              any_lam = true;
              for (std::size_t ci = 0; ci < np_cart; ++ci) {
                const double wp = shp.cart_to_ao[ap * np_cart + ci];
                if (wp == 0.0) continue;
                for (std::size_t cj = 0; cj < nq_cart; ++cj) {
                  const double w = wp * shq.cart_to_ao[aq * nq_cart + cj];
                  if (w == 0.0) continue;
                  lr[ci * nq_cart + cj] += w * vr;
                  li[ci * nq_cart + cj] += w * vi;
                }
              }
            }
          }
        }
        if (!any_lam) continue;

        const unsigned rdim = lmax + 1u;
        std::array<double, 3> shift_q0{};
        std::array<double, 3> n_q0{};
        min_image_shift_b0(cell, shq.center, shp.center, shift_q0, n_q0);
        const std::array<double, 3> base_pq{
            shp.center[0] - (shq.center[0] + shift_q0[0]),
            shp.center[1] - (shq.center[1] + shift_q0[1]),
            shp.center[2] - (shq.center[2] + shift_q0[2]),
        };
        const unsigned pdim = shp.l + 1u;
        const unsigned qdim = shq.l + 1u;
        const std::size_t hp_size = static_cast<std::size_t>(pdim) * pdim * pdim;
        const std::size_t hq_size = static_cast<std::size_t>(qdim) * qdim * qdim;
        std::vector<double> hpq_re(nq * hp_size * hq_size, 0.0);
        std::vector<double> hpq_im(nq * hp_size * hq_size, 0.0);

        double gp_tot[3]{0.0, 0.0, 0.0};
        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double gp = shp.primitives[ip].exponent;
          const double cp = shp.primitives[ip].coefficient;
          const auto& ep = aux_hermites[sp][ip];
          for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
            const double gq = shq.primitives[iq].exponent;
            const double cq = shq.primitives[iq].coefficient;
            const auto& eq = aux_hermites[sq][iq];

            const double rho = (gp * gq) / (gp + gq);
            const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
            const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
            const double pcut_sq = pcut * pcut;
            const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
            const double pre =
                cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

            // Build hpq(q_u) for all q_u once per (ip, iq).
            std::fill(hpq_re.begin(), hpq_re.end(), 0.0);
            std::fill(hpq_im.begin(), hpq_im.end(), 0.0);
            for (std::size_t u = 0; u < nq; ++u) {
              if (exx_df.q_blocks[u].rank == 0u) continue;
              const double* lr = lam_cart_re.data() + u * np_cart * nq_cart;
              const double* li = lam_cart_im.data() + u * np_cart * nq_cart;
              double* dr = hpq_re.data() + u * hp_size * hq_size;
              double* di = hpq_im.data() + u * hp_size * hq_size;
              for (std::size_t ci = 0; ci < np_cart; ++ci) {
                const auto& lp = shp.cart_components[ci];
                for (std::size_t cj = 0; cj < nq_cart; ++cj) {
                  const double wr = pre * lr[ci * nq_cart + cj];
                  const double wi = pre * li[ci * nq_cart + cj];
                  if (wr == 0.0 && wi == 0.0) continue;
                  const auto& lq = shq.cart_components[cj];
                  for (unsigned tx = 0; tx <= lp[0]; ++tx) {
                    const double etx = ep.at(lp[0], 0, tx);
                    if (etx == 0.0) continue;
                    for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                      const double ety = etx * ep.at(lp[1], 0, ty);
                      if (ety == 0.0) continue;
                      for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                        const double etz = ety * ep.at(lp[2], 0, tz);
                        if (etz == 0.0) continue;
                        const std::size_t pidx =
                            (static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz;
                        for (unsigned gx_t = 0; gx_t <= lq[0]; ++gx_t) {
                          const double egx =
                              etz * eq.at(lq[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                          if (egx == 0.0) continue;
                          for (unsigned gy_t = 0; gy_t <= lq[1]; ++gy_t) {
                            const double egy =
                                egx * eq.at(lq[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                            if (egy == 0.0) continue;
                            for (unsigned gz_t = 0; gz_t <= lq[2]; ++gz_t) {
                              const double c =
                                  egy * eq.at(lq[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                              if (c == 0.0) continue;
                              const std::size_t qidx =
                                  (static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t;
                              dr[pidx * hq_size + qidx] += c * wr;
                              di[pidx * hq_size + qidx] += c * wi;
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            // Sum over translations T: Re[conj(Lambda(q_u)) * exp(+i q_u . T) * dR(r_pq)]!
            const bool do_grad_pair = (need_grad && shp.atom_index != shq.atom_index);
            for (const auto& tr : trans_2c) {
              if (tr.norm_squared > tr_break_sq) break;
              const double rx = base_pq[0] - tr.vector[0];
              const double ry = base_pq[1] - tr.vector[1];
              const double rz = base_pq[2] - tr.vector[2];
              const double r2 = rx * rx + ry * ry + rz * rz;
              if (r2 > pcut_sq) continue;
              if (r2 < kZeroDistEps * kZeroDistEps && shp.atom_index == shq.atom_index) continue;
              if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                std::lock_guard<std::mutex> lk(err_mutex_exx);
                error = "short-range 2c moment failed in k-point RS-GDF exchange gradient";
                failed_exx.store(true, std::memory_order_relaxed);
                return;
              }
              double r_vec[3]{rx, ry, rz};
              for (std::size_t u = 0; u < nq; ++u) {
                if (exx_df.q_blocks[u].rank == 0u) continue;
                double cq_t = 1.0, sq_t = 0.0;
                bloch_phase_from_shifts(exx_df.q_blocks[u].q_frac, n_q0, tr.shift, cq_t, sq_t);
                const double* dr = hpq_re.data() + u * hp_size * hq_size;
                const double* di = hpq_im.data() + u * hp_size * hq_size;
                for (unsigned tx = 0; tx <= shp.l; ++tx) {
                  for (unsigned ty = 0; ty <= shp.l - tx; ++ty) {
                    for (unsigned tz = 0; tz <= shp.l - tx - ty; ++tz) {
                      const std::size_t pidx =
                          (static_cast<std::size_t>(tx) * pdim + ty) * pdim + tz;
                      for (unsigned gx_t = 0; gx_t <= shq.l; ++gx_t) {
                        for (unsigned gy_t = 0; gy_t <= shq.l - gx_t; ++gy_t) {
                          for (unsigned gz_t = 0; gz_t <= shq.l - gx_t - gy_t; ++gz_t) {
                            const std::size_t qidx =
                                (static_cast<std::size_t>(gx_t) * qdim + gy_t) * qdim + gz_t;
                            // Re[conj(hpq) * exp(+i q.T)] = hpq_re * cos + hpq_im * sin
                            const double w =
                                dr[pidx * hq_size + qidx] * cq_t + di[pidx * hq_size + qidx] * sq_t;
                            if (w == 0.0) continue;
                            const unsigned xt = tx + gx_t;
                            const unsigned yt = ty + gy_t;
                            const unsigned zt = tz + gz_t;
                            const double dxr =
                                w *
                                r0[((static_cast<std::size_t>(xt + 1u) * rdim + yt) * rdim) + zt];
                            const double dyr =
                                w *
                                r0[((static_cast<std::size_t>(xt) * rdim + (yt + 1u)) * rdim) + zt];
                            const double dzr =
                                w *
                                r0[((static_cast<std::size_t>(xt) * rdim + yt) * rdim) + (zt + 1u)];
                            if (do_grad_pair) {
                              gp_tot[0] += dxr;
                              gp_tot[1] += dyr;
                              gp_tot[2] += dzr;
                            }
                            if (need_strain) {
                              for (int b = 0; b < 3; ++b) {
                                ls[static_cast<std::size_t>(0 * 3 + b)] += dxr * r_vec[b];
                                ls[static_cast<std::size_t>(1 * 3 + b)] += dyr * r_vec[b];
                                ls[static_cast<std::size_t>(2 * 3 + b)] += dzr * r_vec[b];
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
        if (need_grad && shp.atom_index != shq.atom_index) {
          lg[3u * shp.atom_index] += gp_tot[0];
          lg[3u * shp.atom_index + 1u] += gp_tot[1];
          lg[3u * shp.atom_index + 2u] += gp_tot[2];
          lg[3u * shq.atom_index] -= gp_tot[0];
          lg[3u * shq.atom_index + 1u] -= gp_tot[1];
          lg[3u * shq.atom_index + 2u] -= gp_tot[2];
        }
      }
    });
    if (failed_exx.load(std::memory_order_relaxed)) return false;
    for (unsigned t = 0; t < nthreads_2c; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g2[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s2[t][k];
      }
    }
  }

  // --- 4. Real-space short-range 3-center derivative -(ax/2) sum w_m w_n Re[G^* dB^SR] ---
  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, max_l_3c);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  std::size_t total_aux_prims = 0;
  std::vector<std::size_t> aux_prim_offsets(aux_shells.size() + 1u, 0u);
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    aux_prim_offsets[sp] = total_aux_prims;
    total_aux_prims += aux_shells[sp].primitives.size();
  }
  aux_prim_offsets[aux_shells.size()] = total_aux_prims;

  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), all_orb_pairs.size()));
  std::vector<std::vector<double>> tls_g3;
  if (need_grad) tls_g3.assign(nthreads_3c, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_s3(nthreads_3c, std::array<double, 9>{});

  if (!all_orb_pairs.empty()) {
    detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nt) {
      double* lg = need_grad ? tls_g3[tid].data() : nullptr;
      auto& ls = tls_s3[tid];
      std::vector<double> r_scratch, r0;
      std::vector<std::vector<double>> r_sum_re(nq), r_sum_im(nq);
      std::vector<std::vector<double>> rv_re[3], rv_im[3];
      for (int b = 0; b < 3; ++b) {
        rv_re[b].resize(nq);
        rv_im[b].resize(nq);
      }
      std::vector<double> pcut_sq_cache(total_aux_prims);
      std::vector<double> tr_c_break_sq_cache(total_aux_prims);
      std::vector<double> pre_factor_cache(total_aux_prims);
      std::vector<double> cos_kn(nk), sin_kn(nk);

      for (std::size_t idx = tid; idx < all_orb_pairs.size(); idx += nt) {
        if (failed_exx.load(std::memory_order_relaxed)) return;
        const std::size_t si = all_orb_pairs[idx].si;
        const std::size_t sj = all_orb_pairs[idx].sj;
        const auto& sha = orb_shells[si];
        const auto& shb = orb_shells[sj];
        const std::size_t na_cart = sha.cart_components.size();
        const std::size_t nb_cart = shb.cart_components.size();
        const std::size_t nab_cart = na_cart * nb_cart;

        // Precompute G_ao_cart[m*nk+n, ab_c, P] = (-ax/2) * w_m * w_n * G_tilde(m, n)[P, mu, lam]
        // transformed to orbital Cartesian pairs (ca, cb).
        std::vector<double> g_ao_re(nk * nk * nab_cart * naux, 0.0);
        std::vector<double> g_ao_im(nk * nk * nab_cart * naux, 0.0);
        bool any_g = false;
        for (std::size_t m = 0; m < nk; ++m) {
          for (std::size_t n = 0; n < nk; ++n) {
            const std::size_t pidx = m * nk + n;
            const double fac = -0.5 * ax * exx_df.kpoints[m].weight * exx_df.kpoints[n].weight;
            for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
              const std::size_t mu = sha.ao_begin + aa;
              for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                const std::size_t lam = shb.ao_begin + ab;
                const std::size_t col = mu * nbf + lam;
                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const double wa = sha.cart_to_ao[aa * na_cart + ca];
                  if (wa == 0.0) continue;
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const double w = fac * wa * shb.cart_to_ao[ab * nb_cart + cb];
                    if (w == 0.0) continue;
                    any_g = true;
                    double* dr = g_ao_re.data() + (pidx * nab_cart + ca * nb_cart + cb) * naux;
                    double* di = g_ao_im.data() + (pidx * nab_cart + ca * nb_cart + cb) * naux;
                    for (std::size_t p = 0; p < naux; ++p) {
                      dr[p] += w * g_tilde_re[pidx][p * nbf2 + col];
                      di[p] += w * g_tilde_im[pidx][p * nbf2 + col];
                    }
                  }
                }
              }
            }
          }
        }
        if (!any_g) continue;

        std::array<double, 3> shift_b0{};
        std::array<double, 3> n_b0{};
        min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);
        const unsigned lab_grad = sha.l + shb.l + 1u;
        const unsigned hdim = lab_grad + 1u;
        const std::size_t h_size = static_cast<std::size_t>(hdim) * hdim * hdim;

        for (const auto& pa : sha.primitives) {
          for (const auto& pb : shb.primitives) {
            const double p = pa.exponent + pb.exponent;
            const double mu_exp = (pa.exponent * pb.exponent) / p;
            const double cab = pa.coefficient * pb.coefficient;
            const double prim_ab_cut_sq = (log_tol + 2.0) / std::max(mu_exp, 1.0e-12);
            const double prim_tr_b_break_sq =
                (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);

            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t base_off = aux_prim_offsets[sp];
              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const double cp = shp.primitives[ip].coefficient;
                const double rho = (p * gp) / (p + gp);
                const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
                const double pcut = search_erfc_cutoff(eff_w, tol, lab_grad + shp.l);
                pcut_sq_cache[base_off + ip] = pcut * pcut;
                tr_c_break_sq_cache[base_off + ip] = (pcut + half_diag) * (pcut + half_diag);
                pre_factor_cache[base_off + ip] =
                    cab * cp * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
              }
            }

            const double alpha_over_p = pa.exponent / p;
            const double beta_over_p = pb.exponent / p;

            for (const auto& tr_b : orb_pair_trans) {
              if (tr_b.norm_squared > prim_tr_b_break_sq) break;
              const std::array<double, 3> bpos{
                  shb.center[0] + shift_b0[0] + tr_b.vector[0],
                  shb.center[1] + shift_b0[1] + tr_b.vector[1],
                  shb.center[2] + shift_b0[2] + tr_b.vector[2],
              };
              const double dx = sha.center[0] - bpos[0];
              const double dy = sha.center[1] - bpos[1];
              const double dz = sha.center[2] - bpos[2];
              if (dx * dx + dy * dy + dz * dz > prim_ab_cut_sq) continue;
              const double d_vec[3]{dx, dy, dz};

              for (std::size_t n = 0; n < nk; ++n) {
                bloch_phase_from_shifts(exx_df.kpoints[n].fractional, n_b0, tr_b.shift, cos_kn[n],
                                        sin_kn[n]);
              }

              // Collapse (m, n) -> q_u:
              //   G_q_eff[u, ab_c, P] = sum_{(m,n)->u} conj(G_ao(m, n)) * exp(+i k_n . T_b),
              // so Re[G_q_eff * R_q(T_c)] = sum_{(m,n)->u} Re[conj(G_ao) * exp(+i k_n . T_b - i q .
              // T_c) * R].
              std::vector<double> g_q_re(nq * nab_cart * naux, 0.0);
              std::vector<double> g_q_im(nq * nab_cart * naux, 0.0);
              for (std::size_t m = 0; m < nk; ++m) {
                for (std::size_t n = 0; n < nk; ++n) {
                  const std::size_t pidx = m * nk + n;
                  const std::size_t u = exx_df.pair_to_q[pidx];
                  const double ck = cos_kn[n];
                  const double sk = sin_kn[n];
                  const double* sr = g_ao_re.data() + pidx * nab_cart * naux;
                  const double* si_p = g_ao_im.data() + pidx * nab_cart * naux;
                  double* dr = g_q_re.data() + u * nab_cart * naux;
                  double* di = g_q_im.data() + u * nab_cart * naux;
                  for (std::size_t i = 0; i < nab_cart * naux; ++i) {
                    // (sr - i si_p) * (ck + i sk) = (sr*ck + si_p*sk) + i (sr*sk - si_p*ck)
                    dr[i] += sr[i] * ck + si_p[i] * sk;
                    di[i] += sr[i] * sk - si_p[i] * ck;
                  }
                }
              }

              const std::array<double, 3> p_center{
                  (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                  (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                  (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
              };
              const Hermite1D ex = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[0], bpos[0]);
              const Hermite1D ey = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[1], bpos[1]);
              const Hermite1D ez = build_hermite_1d(sha.l + 1u, shb.l + 1u, pa.exponent,
                                                    pb.exponent, sha.center[2], bpos[2]);

              for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
                const auto& shp = aux_shells[sp];
                const bool all_same_atom =
                    (sha.atom_index == shb.atom_index && sha.atom_index == shp.atom_index);
                if (!need_strain && all_same_atom) continue;
                const unsigned lmax = lab_grad + shp.l;
                if (lmax > kMaxRangeOrder) {
                  std::lock_guard<std::mutex> lk(err_mutex_exx);
                  error =
                      "periodic k-point RS-GDF 3c exchange gradient angular momentum exceeds bound";
                  failed_exx.store(true, std::memory_order_relaxed);
                  return;
                }
                const std::size_t np_cart = shp.cart_components.size();
                const unsigned rdim = lmax + 1u;
                const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;
                const unsigned pdim = shp.l + 1u;

                std::array<double, 3> shift_c0{};
                std::array<double, 3> n_c0{};
                min_image_shift_b0(cell, shp.center, p_center, shift_c0, n_c0);
                const std::array<double, 3> base_pc{
                    p_center[0] - (shp.center[0] + shift_c0[0]),
                    p_center[1] - (shp.center[1] + shift_c0[1]),
                    p_center[2] - (shp.center[2] + shift_c0[2]),
                };
                const std::size_t base_off = aux_prim_offsets[sp];

                // Transform aux AO -> Cartesian per q_u: gc_re/im[u, ab_c, cp_i].
                std::vector<double> gc_re(nq * nab_cart * np_cart, 0.0);
                std::vector<double> gc_im(nq * nab_cart * np_cart, 0.0);
                for (std::size_t u = 0; u < nq; ++u) {
                  for (std::size_t ab_c = 0; ab_c < nab_cart; ++ab_c) {
                    const double* sr = g_q_re.data() + (u * nab_cart + ab_c) * naux + shp.ao_begin;
                    const double* si_p =
                        g_q_im.data() + (u * nab_cart + ab_c) * naux + shp.ao_begin;
                    double* dr = gc_re.data() + (u * nab_cart + ab_c) * np_cart;
                    double* di = gc_im.data() + (u * nab_cart + ab_c) * np_cart;
                    for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                      const double vr = sr[ap];
                      const double vi = si_p[ap];
                      if (vr == 0.0 && vi == 0.0) continue;
                      for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                        const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
                        dr[cp_i] += vr * wp;
                        di[cp_i] += vi * wp;
                      }
                    }
                  }
                }

                // Build complex Hermite derivative tensors per (u, cp_i).
                const std::size_t uc_stride = np_cart * h_size;
                std::vector<double> h_dax_re(nq * uc_stride, 0.0), h_dax_im(nq * uc_stride, 0.0);
                std::vector<double> h_day_re(nq * uc_stride, 0.0), h_day_im(nq * uc_stride, 0.0);
                std::vector<double> h_daz_re(nq * uc_stride, 0.0), h_daz_im(nq * uc_stride, 0.0);
                std::vector<double> h_dbx_re(nq * uc_stride, 0.0), h_dbx_im(nq * uc_stride, 0.0);
                std::vector<double> h_dby_re(nq * uc_stride, 0.0), h_dby_im(nq * uc_stride, 0.0);
                std::vector<double> h_dbz_re(nq * uc_stride, 0.0), h_dbz_im(nq * uc_stride, 0.0);
                for (std::size_t ca = 0; ca < na_cart; ++ca) {
                  const auto& la = sha.cart_components[ca];
                  for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                    const auto& lb = shb.cart_components[cb];
                    const std::size_t ab_c = ca * nb_cart + cb;
                    const unsigned tx_m = la[0] + lb[0] + 1u;
                    const unsigned ty_m = la[1] + lb[1] + 1u;
                    const unsigned tz_m = la[2] + lb[2] + 1u;
                    for (unsigned tx = 0; tx <= tx_m; ++tx) {
                      const double et = ex.at(la[0], lb[0], tx);
                      const double dat = hermite_deriv_a(ex, la[0], lb[0], tx, pa.exponent);
                      const double dbt = hermite_deriv_b(ex, la[0], lb[0], tx, pb.exponent);
                      if (et == 0.0 && dat == 0.0 && dbt == 0.0) continue;
                      for (unsigned ty = 0; ty <= ty_m; ++ty) {
                        const double eu = ey.at(la[1], lb[1], ty);
                        const double dau = hermite_deriv_a(ey, la[1], lb[1], ty, pa.exponent);
                        const double dbu = hermite_deriv_b(ey, la[1], lb[1], ty, pb.exponent);
                        if (eu == 0.0 && dau == 0.0 && dbu == 0.0) continue;
                        const std::size_t off = (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                        for (unsigned tz = 0; tz <= tz_m; ++tz) {
                          const double ev = ez.at(la[2], lb[2], tz);
                          const double dav = hermite_deriv_a(ez, la[2], lb[2], tz, pa.exponent);
                          const double dbv = hermite_deriv_b(ez, la[2], lb[2], tz, pb.exponent);
                          if (ev == 0.0 && dav == 0.0 && dbv == 0.0) continue;
                          const double c_ax = dat * eu * ev;
                          const double c_ay = et * dau * ev;
                          const double c_az = et * eu * dav;
                          const double c_bx = dbt * eu * ev;
                          const double c_by = et * dbu * ev;
                          const double c_bz = et * eu * dbv;
                          const std::size_t idx_h = off + tz;
                          for (std::size_t u = 0; u < nq; ++u) {
                            const double* gcr = gc_re.data() + (u * nab_cart + ab_c) * np_cart;
                            const double* gci = gc_im.data() + (u * nab_cart + ab_c) * np_cart;
                            for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                              const double mr = gcr[cp_i];
                              const double mi = gci[cp_i];
                              if (mr == 0.0 && mi == 0.0) continue;
                              const std::size_t hb = u * uc_stride + cp_i * h_size + idx_h;
                              h_dax_re[hb] += mr * c_ax;
                              h_dax_im[hb] += mi * c_ax;
                              h_day_re[hb] += mr * c_ay;
                              h_day_im[hb] += mi * c_ay;
                              h_daz_re[hb] += mr * c_az;
                              h_daz_im[hb] += mi * c_az;
                              h_dbx_re[hb] += mr * c_bx;
                              h_dbx_im[hb] += mi * c_bx;
                              h_dby_re[hb] += mr * c_by;
                              h_dby_im[hb] += mi * c_by;
                              h_dbz_re[hb] += mr * c_bz;
                              h_dbz_im[hb] += mi * c_bz;
                            }
                          }
                        }
                      }
                    }
                  }
                }

                double ga[3]{0.0, 0.0, 0.0};
                double gb[3]{0.0, 0.0, 0.0};
                for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                  const double gp = shp.primitives[ip].exponent;
                  const double rho = (p * gp) / (p + gp);
                  const double pcut_sq = pcut_sq_cache[base_off + ip];
                  const double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
                  const double pre = pre_factor_cache[base_off + ip];
                  const auto& ep = aux_hermites[sp][ip];

                  for (std::size_t u = 0; u < nq; ++u) {
                    r_sum_re[u].assign(r_size, 0.0);
                    r_sum_im[u].assign(r_size, 0.0);
                    if (need_strain) {
                      for (int b = 0; b < 3; ++b) {
                        rv_re[b][u].assign(r_size, 0.0);
                        rv_im[b][u].assign(r_size, 0.0);
                      }
                    }
                  }
                  bool any_ip = false;
                  for (const auto& tr_c : trans_3c) {
                    if (tr_c.norm_squared > tr_c_break_sq) break;
                    const double rx = base_pc[0] - tr_c.vector[0];
                    const double ry = base_pc[1] - tr_c.vector[1];
                    const double rz = base_pc[2] - tr_c.vector[2];
                    if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                    if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                      std::lock_guard<std::mutex> lk(err_mutex_exx);
                      error = "short-range 3c moment failed in k-point RS-GDF exchange gradient";
                      failed_exx.store(true, std::memory_order_relaxed);
                      return;
                    }
                    for (std::size_t u = 0; u < nq; ++u) {
                      double c = 1.0, s = 0.0;
                      bloch_phase_from_shifts(exx_df.q_blocks[u].q_frac, n_c0, tr_c.shift, c, s);
                      s = -s;
                      double* dr = r_sum_re[u].data();
                      double* di = r_sum_im[u].data();
                      for (std::size_t k = 0; k < r_size; ++k) {
                        dr[k] += c * r0[k];
                        di[k] += s * r0[k];
                      }
                      if (need_strain) {
                        for (std::size_t k = 0; k < r_size; ++k) {
                          const double rr = c * r0[k];
                          const double ri = s * r0[k];
                          rv_re[0][u][k] += rx * rr;
                          rv_im[0][u][k] += rx * ri;
                          rv_re[1][u][k] += ry * rr;
                          rv_im[1][u][k] += ry * ri;
                          rv_re[2][u][k] += rz * rr;
                          rv_im[2][u][k] += rz * ri;
                        }
                      }
                    }
                    any_ip = true;
                  }
                  if (!any_ip) continue;

                  for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                    const auto& lc = shp.cart_components[cp_i];
                    const std::size_t p_size = static_cast<std::size_t>(pdim) * pdim * pdim;
                    std::vector<double> hc(p_size, 0.0);
                    for (unsigned gx_t = 0; gx_t <= lc[0]; ++gx_t) {
                      const double egx = ep.at(lc[0], 0, gx_t) * ((gx_t & 1u) ? -1.0 : 1.0);
                      if (egx == 0.0) continue;
                      for (unsigned gy_t = 0; gy_t <= lc[1]; ++gy_t) {
                        const double egy = egx * ep.at(lc[1], 0, gy_t) * ((gy_t & 1u) ? -1.0 : 1.0);
                        if (egy == 0.0) continue;
                        for (unsigned gz_t = 0; gz_t <= lc[2]; ++gz_t) {
                          hc[(static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim + gz_t] =
                              egy * ep.at(lc[2], 0, gz_t) * ((gz_t & 1u) ? -1.0 : 1.0);
                        }
                      }
                    }

                    for (std::size_t u = 0; u < nq; ++u) {
                      const std::size_t hb = u * uc_stride + cp_i * h_size;
                      const double* hax_r = h_dax_re.data() + hb;
                      const double* hax_i = h_dax_im.data() + hb;
                      const double* hay_r = h_day_re.data() + hb;
                      const double* hay_i = h_day_im.data() + hb;
                      const double* haz_r = h_daz_re.data() + hb;
                      const double* haz_i = h_daz_im.data() + hb;
                      const double* hbx_r = h_dbx_re.data() + hb;
                      const double* hbx_i = h_dbx_im.data() + hb;
                      const double* hby_r = h_dby_re.data() + hb;
                      const double* hby_i = h_dby_im.data() + hb;
                      const double* hbz_r = h_dbz_re.data() + hb;
                      const double* hbz_i = h_dbz_im.data() + hb;

                      for (unsigned tx = 0; tx <= lab_grad; ++tx) {
                        for (unsigned ty = 0; ty <= lab_grad - tx; ++ty) {
                          const std::size_t hoff =
                              (static_cast<std::size_t>(tx) * hdim + ty) * hdim;
                          for (unsigned tz = 0; tz <= lab_grad - tx - ty; ++tz) {
                            const std::size_t hi = hoff + tz;
                            const double dax_r = hax_r[hi], dax_i = hax_i[hi];
                            const double day_r = hay_r[hi], day_i = hay_i[hi];
                            const double daz_r = haz_r[hi], daz_i = haz_i[hi];
                            const double dbx_r = hbx_r[hi], dbx_i = hbx_i[hi];
                            const double dby_r = hby_r[hi], dby_i = hby_i[hi];
                            const double dbz_r = hbz_r[hi], dbz_i = hbz_i[hi];
                            if (dax_r == 0.0 && dax_i == 0.0 && day_r == 0.0 && day_i == 0.0 &&
                                daz_r == 0.0 && daz_i == 0.0 && dbx_r == 0.0 && dbx_i == 0.0 &&
                                dby_r == 0.0 && dby_i == 0.0 && dbz_r == 0.0 && dbz_i == 0.0) {
                              continue;
                            }
                            double rr = 0.0, ri = 0.0;
                            double rvr[3]{0.0, 0.0, 0.0}, rvi[3]{0.0, 0.0, 0.0};
                            for (unsigned gx_t = 0; gx_t <= lc[0]; ++gx_t) {
                              for (unsigned gy_t = 0; gy_t <= lc[1]; ++gy_t) {
                                const std::size_t roff =
                                    (static_cast<std::size_t>(tx + gx_t) * rdim + (ty + gy_t)) *
                                    rdim;
                                const std::size_t coff =
                                    (static_cast<std::size_t>(gx_t) * pdim + gy_t) * pdim;
                                for (unsigned gz_t = 0; gz_t <= lc[2]; ++gz_t) {
                                  const double cval = hc[coff + gz_t];
                                  if (cval == 0.0) continue;
                                  const std::size_t ridx = roff + tz + gz_t;
                                  rr += cval * r_sum_re[u][ridx];
                                  ri += cval * r_sum_im[u][ridx];
                                  if (need_strain) {
                                    for (int b = 0; b < 3; ++b) {
                                      rvr[b] += cval * rv_re[b][u][ridx];
                                      rvi[b] += cval * rv_im[b][u][ridx];
                                    }
                                  }
                                }
                              }
                            }
                            const double pr = pre * rr;
                            const double pi = pre * ri;
                            // Re[(d_re + i d_im) * (pr + i pi)] = d_re*pr - d_im*pi
                            ga[0] += dax_r * pr - dax_i * pi;
                            ga[1] += day_r * pr - day_i * pi;
                            ga[2] += daz_r * pr - daz_i * pi;
                            gb[0] += dbx_r * pr - dbx_i * pi;
                            gb[1] += dby_r * pr - dby_i * pi;
                            gb[2] += dbz_r * pr - dbz_i * pi;
                            if (need_strain) {
                              const double dab_r[3]{dax_r + dbx_r, day_r + dby_r, daz_r + dbz_r};
                              const double dab_i[3]{dax_i + dbx_i, day_i + dby_i, daz_i + dbz_i};
                              for (int a = 0; a < 3; ++a) {
                                for (int b = 0; b < 3; ++b) {
                                  ls[static_cast<std::size_t>(3 * a + b)] +=
                                      pre * (dab_r[a] * rvr[b] - dab_i[a] * rvi[b]);
                                }
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }

                if (need_grad && !all_same_atom) {
                  lg[3u * sha.atom_index] += ga[0];
                  lg[3u * sha.atom_index + 1u] += ga[1];
                  lg[3u * sha.atom_index + 2u] += ga[2];
                  lg[3u * shb.atom_index] += gb[0];
                  lg[3u * shb.atom_index + 1u] += gb[1];
                  lg[3u * shb.atom_index + 2u] += gb[2];
                  lg[3u * shp.atom_index] -= ga[0] + gb[0];
                  lg[3u * shp.atom_index + 1u] -= ga[1] + gb[1];
                  lg[3u * shp.atom_index + 2u] -= ga[2] + gb[2];
                }
                if (need_strain) {
                  for (int a = 0; a < 3; ++a) {
                    const double d_rel_a = beta_over_p * ga[a] - alpha_over_p * gb[a];
                    for (int b = 0; b < 3; ++b) {
                      ls[static_cast<std::size_t>(3 * a + b)] += d_rel_a * d_vec[b];
                    }
                  }
                }
              }
            }
          }
        }
      }
    });
    if (failed_exx.load(std::memory_order_relaxed)) return false;
    for (unsigned t = 0; t < nthreads_3c; ++t) {
      if (need_grad) {
        for (std::size_t k = 0; k < grad_out->size(); ++k) (*grad_out)[k] += tls_g3[t][k];
      }
      if (need_strain) {
        for (std::size_t k = 0; k < 9u; ++k) (*strain_grad_out)[k] += tls_s3[t][k];
      }
    }
  }
  return true;
}

namespace {

inline double wrap_q_mhalf_half(double x) noexcept {
  double w = x - std::round(x);
  if (std::abs(w - 0.5) <= 1.0e-11) w = -0.5;
  if (std::abs(w) <= 1.0e-12) w = 0.0;
  return w;
}

inline double da1_e(const Hermite1D& e, unsigned i, unsigned j, double alpha, unsigned t) noexcept {
  double v = 2.0 * alpha * e.at(i + 1u, j, t);
  if (i > 0u) v -= static_cast<double>(i) * e.at(i - 1u, j, t);
  return v;
}

inline double db1_e(const Hermite1D& e, unsigned i, unsigned j, double beta, unsigned t) noexcept {
  double v = 2.0 * beta * e.at(i, j + 1u, t);
  if (j > 0u) v -= static_cast<double>(j) * e.at(i, j - 1u, t);
  return v;
}

inline double da2_e(const Hermite1D& e, unsigned i, unsigned j, double alpha, unsigned t) noexcept {
  double v = 4.0 * alpha * alpha * e.at(i + 2u, j, t) -
             2.0 * alpha * static_cast<double>(2u * i + 1u) * e.at(i, j, t);
  if (i >= 2u) v += static_cast<double>(i * (i - 1u)) * e.at(i - 2u, j, t);
  return v;
}

inline double db2_e(const Hermite1D& e, unsigned i, unsigned j, double beta, unsigned t) noexcept {
  double v = 4.0 * beta * beta * e.at(i, j + 2u, t) -
             2.0 * beta * static_cast<double>(2u * j + 1u) * e.at(i, j, t);
  if (j >= 2u) v += static_cast<double>(j * (j - 1u)) * e.at(i, j - 2u, t);
  return v;
}

inline double dab_e(const Hermite1D& e, unsigned i, unsigned j, double alpha, double beta,
                    unsigned t) noexcept {
  double v = 4.0 * alpha * beta * e.at(i + 1u, j + 1u, t);
  if (j > 0u) v -= 2.0 * alpha * static_cast<double>(j) * e.at(i + 1u, j - 1u, t);
  if (i > 0u) v -= 2.0 * beta * static_cast<double>(i) * e.at(i - 1u, j + 1u, t);
  if (i > 0u && j > 0u) v += static_cast<double>(i * j) * e.at(i - 1u, j - 1u, t);
  return v;
}

inline double kin_1d_val(const Hermite1D& e, unsigned i, unsigned j, double beta) noexcept {
  double val = beta * static_cast<double>(2u * j + 1u) * e.at(i, j, 0) -
               2.0 * beta * beta * e.at(i, j + 2u, 0);
  if (j >= 2u) val -= 0.5 * static_cast<double>(j * (j - 1u)) * e.at(i, j - 2u, 0);
  return val;
}

inline double da1_kin(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                      double beta) noexcept {
  double v = 2.0 * alpha * kin_1d_val(e, i + 1u, j, beta);
  if (i > 0u) v -= static_cast<double>(i) * kin_1d_val(e, i - 1u, j, beta);
  return v;
}

inline double db1_kin(const Hermite1D& e, unsigned i, unsigned j, double beta) noexcept {
  double v = 2.0 * beta * kin_1d_val(e, i, j + 1u, beta);
  if (j > 0u) v -= static_cast<double>(j) * kin_1d_val(e, i, j - 1u, beta);
  return v;
}

inline double da2_kin(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                      double beta) noexcept {
  double v = 4.0 * alpha * alpha * kin_1d_val(e, i + 2u, j, beta) -
             2.0 * alpha * static_cast<double>(2u * i + 1u) * kin_1d_val(e, i, j, beta);
  if (i >= 2u) v += static_cast<double>(i * (i - 1u)) * kin_1d_val(e, i - 2u, j, beta);
  return v;
}

inline double db2_kin(const Hermite1D& e, unsigned i, unsigned j, double beta) noexcept {
  double v = 4.0 * beta * beta * kin_1d_val(e, i, j + 2u, beta) -
             2.0 * beta * static_cast<double>(2u * j + 1u) * kin_1d_val(e, i, j, beta);
  if (j >= 2u) v += static_cast<double>(j * (j - 1u)) * kin_1d_val(e, i, j - 2u, beta);
  return v;
}

inline double dab_kin(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                      double beta) noexcept {
  double v = 4.0 * alpha * beta * kin_1d_val(e, i + 1u, j + 1u, beta);
  if (j > 0u) v -= 2.0 * alpha * static_cast<double>(j) * kin_1d_val(e, i + 1u, j - 1u, beta);
  if (i > 0u) v -= 2.0 * beta * static_cast<double>(i) * kin_1d_val(e, i - 1u, j + 1u, beta);
  if (i > 0u && j > 0u) v += static_cast<double>(i * j) * kin_1d_val(e, i - 1u, j - 1u, beta);
  return v;
}

inline std::complex<double> hermite_ft_1d_c(const Hermite1D& e, unsigned i, unsigned j,
                                            double g) noexcept {
  double re = 0.0, im = 0.0;
  hermite_fourier_1d(e, i, j, g, re, im);
  return {re, im};
}

inline std::complex<double> da1_ft(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                                   double g) noexcept {
  auto v = 2.0 * alpha * hermite_ft_1d_c(e, i + 1u, j, g);
  if (i > 0u) v -= static_cast<double>(i) * hermite_ft_1d_c(e, i - 1u, j, g);
  return v;
}

inline std::complex<double> db1_ft(const Hermite1D& e, unsigned i, unsigned j, double beta,
                                   double g) noexcept {
  auto v = 2.0 * beta * hermite_ft_1d_c(e, i, j + 1u, g);
  if (j > 0u) v -= static_cast<double>(j) * hermite_ft_1d_c(e, i, j - 1u, g);
  return v;
}

inline std::complex<double> da2_ft(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                                   double g) noexcept {
  auto v = 4.0 * alpha * alpha * hermite_ft_1d_c(e, i + 2u, j, g) -
           2.0 * alpha * static_cast<double>(2u * i + 1u) * hermite_ft_1d_c(e, i, j, g);
  if (i >= 2u) v += static_cast<double>(i * (i - 1u)) * hermite_ft_1d_c(e, i - 2u, j, g);
  return v;
}

inline std::complex<double> db2_ft(const Hermite1D& e, unsigned i, unsigned j, double beta,
                                   double g) noexcept {
  auto v = 4.0 * beta * beta * hermite_ft_1d_c(e, i, j + 2u, g) -
           2.0 * beta * static_cast<double>(2u * j + 1u) * hermite_ft_1d_c(e, i, j, g);
  if (j >= 2u) v += static_cast<double>(j * (j - 1u)) * hermite_ft_1d_c(e, i, j - 2u, g);
  return v;
}

inline std::complex<double> dab_ft(const Hermite1D& e, unsigned i, unsigned j, double alpha,
                                   double beta, double g) noexcept {
  auto v = 4.0 * alpha * beta * hermite_ft_1d_c(e, i + 1u, j + 1u, g);
  if (j > 0u) v -= 2.0 * alpha * static_cast<double>(j) * hermite_ft_1d_c(e, i + 1u, j - 1u, g);
  if (i > 0u) v -= 2.0 * beta * static_cast<double>(i) * hermite_ft_1d_c(e, i - 1u, j + 1u, g);
  if (i > 0u && j > 0u) v += static_cast<double>(i * j) * hermite_ft_1d_c(e, i - 1u, j - 1u, g);
  return v;
}

/** 1-D Hermite derivative table for one axis (unperturbed, dA, dB, dAA, dBB, dAB). */
struct AxisHermiteDerivs {
  std::array<double, 16> e0{};
  std::array<double, 16> da{};
  std::array<double, 16> db{};
  std::array<double, 16> daa{};
  std::array<double, 16> dbb{};
  std::array<double, 16> dab{};
  unsigned t0{};
  unsigned t1{};
  unsigned t2{};
};

inline AxisHermiteDerivs build_axis_hermite_derivs(const Hermite1D& e, unsigned i, unsigned j,
                                                   double alpha, double beta) noexcept {
  AxisHermiteDerivs out{};
  out.t0 = i + j;
  out.t1 = i + j + 1u;
  out.t2 = i + j + 2u;
  for (unsigned t = 0; t <= out.t0; ++t) out.e0[t] = e.at(i, j, t);
  for (unsigned t = 0; t <= out.t1; ++t) {
    out.da[t] = da1_e(e, i, j, alpha, t);
    out.db[t] = db1_e(e, i, j, beta, t);
  }
  for (unsigned t = 0; t <= out.t2; ++t) {
    out.daa[t] = da2_e(e, i, j, alpha, t);
    out.dbb[t] = db2_e(e, i, j, beta, t);
    out.dab[t] = dab_e(e, i, j, alpha, beta, t);
  }
  return out;
}

/** Contract 1-D Hermite vectors (fx, fy, fz) against an R_{t,u,v} table (stride rdim). */
inline double contract_r_xyz(const double* fx, unsigned tx_max, const double* fy, unsigned ty_max,
                             const double* fz, unsigned tz_max, const double* r_arr,
                             unsigned rdim) noexcept {
  double acc = 0.0;
  for (unsigned tx = 0; tx <= tx_max; ++tx) {
    const double wx = fx[tx];
    if (wx == 0.0) continue;
    for (unsigned ty = 0; ty <= ty_max; ++ty) {
      const double wxy = wx * fy[ty];
      if (wxy == 0.0) continue;
      const std::size_t off = (static_cast<std::size_t>(tx) * rdim + ty) * rdim;
      for (unsigned tz = 0; tz <= tz_max; ++tz) {
        const double w = wxy * fz[tz];
        if (w != 0.0) acc += w * r_arr[off + tz];
      }
    }
  }
  return acc;
}

inline std::complex<double> contract_r_xyz_c(const double* fx, unsigned tx_max, const double* fy,
                                             unsigned ty_max, const double* fz, unsigned tz_max,
                                             const std::complex<double>* r_arr,
                                             unsigned rdim) noexcept {
  std::complex<double> acc{0.0, 0.0};
  for (unsigned tx = 0; tx <= tx_max; ++tx) {
    const double wx = fx[tx];
    if (wx == 0.0) continue;
    for (unsigned ty = 0; ty <= ty_max; ++ty) {
      const double wxy = wx * fy[ty];
      if (wxy == 0.0) continue;
      const std::size_t off = (static_cast<std::size_t>(tx) * rdim + ty) * rdim;
      for (unsigned tz = 0; tz <= tz_max; ++tz) {
        const double w = wxy * fz[tz];
        if (w != 0.0) acc += w * r_arr[off + tz];
      }
    }
  }
  return acc;
}

/** Accumulate all 9 second-order center pairs (X, Y in {A, B, C}) for a translationally
 * invariant 3-center integral (A^0, B^{T_B}, C^{T_C}) with given (I_AA, I_BB, I_AB)
 * and complex Bloch weights:
 *   w0 = w_k * D_{nu,mu} * exp(+i k . T_B)
 *   ph_b_pos = exp(+i q . T_B), ph_c_pos = exp(+i q . T_C). */
inline void accumulate_3c_hessian_9pairs(std::size_t at_a, std::size_t at_b, std::size_t at_c,
                                         const double iaa[3][3], const double ibb[3][3],
                                         const double iab[3][3], std::complex<double> w0,
                                         std::complex<double> ph_b_pos,
                                         std::complex<double> ph_c_pos, std::size_t nmodes,
                                         std::vector<std::complex<double>>& phi) noexcept {
  const std::complex<double> ph_b_neg = std::conj(ph_b_pos);
  const std::complex<double> ph_c_neg = std::conj(ph_c_pos);

  const std::complex<double> w_aa = w0;
  const std::complex<double> w_bb = w0;
  const std::complex<double> w_cc = w0;
  const std::complex<double> w_ab = w0 * ph_b_pos;
  const std::complex<double> w_ba = w0 * ph_b_neg;
  const std::complex<double> w_ac = w0 * ph_c_pos;
  const std::complex<double> w_ca = w0 * ph_c_neg;
  const std::complex<double> w_bc = w0 * ph_b_neg * ph_c_pos;
  const std::complex<double> w_cb = w0 * ph_b_pos * ph_c_neg;

  for (int a = 0; a < 3; ++a) {
    const std::size_t ma_a = 3u * at_a + static_cast<std::size_t>(a);
    const std::size_t ma_b = 3u * at_b + static_cast<std::size_t>(a);
    const std::size_t ma_c = 3u * at_c + static_cast<std::size_t>(a);
    for (int b = 0; b < 3; ++b) {
      const std::size_t mb_a = 3u * at_a + static_cast<std::size_t>(b);
      const std::size_t mb_b = 3u * at_b + static_cast<std::size_t>(b);
      const std::size_t mb_c = 3u * at_c + static_cast<std::size_t>(b);

      const double v_aa = iaa[a][b];
      const double v_bb = ibb[a][b];
      const double v_ab = iab[a][b];
      const double v_ba = iab[b][a];
      const double v_ac = -(v_aa + v_ab);
      const double v_bc = -(v_ba + v_bb);
      const double v_ca = -(v_aa + v_ba);
      const double v_cb = -(v_ab + v_bb);
      const double v_cc = v_aa + v_ab + v_ba + v_bb;

      phi[ma_a * nmodes + mb_a] += w_aa * v_aa;
      phi[ma_b * nmodes + mb_b] += w_bb * v_bb;
      phi[ma_c * nmodes + mb_c] += w_cc * v_cc;
      phi[ma_a * nmodes + mb_b] += w_ab * v_ab;
      phi[ma_b * nmodes + mb_a] += w_ba * v_ba;
      phi[ma_a * nmodes + mb_c] += w_ac * v_ac;
      phi[ma_c * nmodes + mb_a] += w_ca * v_ca;
      phi[ma_b * nmodes + mb_c] += w_bc * v_bc;
      phi[ma_c * nmodes + mb_b] += w_cb * v_cb;
    }
  }
}

/** Compute 3-D center derivatives (val, dA[3], dB[3], dAA[3][3], dBB[3][3], dAB[3][3])
 * of a scalar contracted R_{t,u,v} integral from axis Hermite derivative tables. */
inline void eval_3d_r_derivs(const AxisHermiteDerivs& hx, const AxisHermiteDerivs& hy,
                             const AxisHermiteDerivs& hz, const double* r_arr, unsigned rdim,
                             double& val, double da[3], double db[3], double daa[3][3],
                             double dbb[3][3], double dab[3][3]) noexcept {
  val = contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);

  da[0] =
      contract_r_xyz(hx.da.data(), hx.t1, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);
  da[1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.da.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  da[2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.da.data(), hz.t1, r_arr, rdim);

  db[0] =
      contract_r_xyz(hx.db.data(), hx.t1, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);
  db[1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.db.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  db[2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.db.data(), hz.t1, r_arr, rdim);

  daa[0][0] =
      contract_r_xyz(hx.daa.data(), hx.t2, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);
  daa[1][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.daa.data(), hy.t2, hz.e0.data(), hz.t0, r_arr, rdim);
  daa[2][2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.daa.data(), hz.t2, r_arr, rdim);
  daa[0][1] = daa[1][0] =
      contract_r_xyz(hx.da.data(), hx.t1, hy.da.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  daa[0][2] = daa[2][0] =
      contract_r_xyz(hx.da.data(), hx.t1, hy.e0.data(), hy.t0, hz.da.data(), hz.t1, r_arr, rdim);
  daa[1][2] = daa[2][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.da.data(), hy.t1, hz.da.data(), hz.t1, r_arr, rdim);

  dbb[0][0] =
      contract_r_xyz(hx.dbb.data(), hx.t2, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);
  dbb[1][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.dbb.data(), hy.t2, hz.e0.data(), hz.t0, r_arr, rdim);
  dbb[2][2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.dbb.data(), hz.t2, r_arr, rdim);
  dbb[0][1] = dbb[1][0] =
      contract_r_xyz(hx.db.data(), hx.t1, hy.db.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  dbb[0][2] = dbb[2][0] =
      contract_r_xyz(hx.db.data(), hx.t1, hy.e0.data(), hy.t0, hz.db.data(), hz.t1, r_arr, rdim);
  dbb[1][2] = dbb[2][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.db.data(), hy.t1, hz.db.data(), hz.t1, r_arr, rdim);

  dab[0][0] =
      contract_r_xyz(hx.dab.data(), hx.t2, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, r_arr, rdim);
  dab[1][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.dab.data(), hy.t2, hz.e0.data(), hz.t0, r_arr, rdim);
  dab[2][2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.dab.data(), hz.t2, r_arr, rdim);
  dab[0][1] =
      contract_r_xyz(hx.da.data(), hx.t1, hy.db.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  dab[1][0] =
      contract_r_xyz(hx.db.data(), hx.t1, hy.da.data(), hy.t1, hz.e0.data(), hz.t0, r_arr, rdim);
  dab[0][2] =
      contract_r_xyz(hx.da.data(), hx.t1, hy.e0.data(), hy.t0, hz.db.data(), hz.t1, r_arr, rdim);
  dab[2][0] =
      contract_r_xyz(hx.db.data(), hx.t1, hy.e0.data(), hy.t0, hz.da.data(), hz.t1, r_arr, rdim);
  dab[1][2] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.da.data(), hy.t1, hz.db.data(), hz.t1, r_arr, rdim);
  dab[2][1] =
      contract_r_xyz(hx.e0.data(), hx.t0, hy.db.data(), hy.t1, hz.da.data(), hz.t1, r_arr, rdim);
}

/** Contract a shell-pair complex AO matrix [nbf x nbf] into Cartesian [na_cart x nb_cart]
 * for (sha, shb), optionally transposing (D_{nu, mu} for Tr[D O] = sum_{mu,nu} D_{nu,mu}
 * O_{mu,nu}). */
void extract_shell_pair_cart_matrix(const ShellBasisInfo& sha, const ShellBasisInfo& shb,
                                    const std::vector<std::complex<double>>& mat, std::size_t nbf,
                                    bool transpose, std::vector<std::complex<double>>& cart_out) {
  const std::size_t na_cart = sha.cart_components.size();
  const std::size_t nb_cart = shb.cart_components.size();
  cart_out.assign(na_cart * nb_cart, {0.0, 0.0});
  std::vector<std::complex<double>> tmp(sha.ao_count * nb_cart, {0.0, 0.0});
  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
    const std::size_t mu = sha.ao_begin + aa;
    for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
      const std::size_t nu = shb.ao_begin + ab;
      const auto val = transpose ? mat[nu * nbf + mu] : mat[mu * nbf + nu];
      if (val == std::complex<double>{0.0, 0.0}) continue;
      for (std::size_t cb = 0; cb < nb_cart; ++cb) {
        const double wb = shb.cart_to_ao[ab * nb_cart + cb];
        if (wb != 0.0) tmp[aa * nb_cart + cb] += wb * val;
      }
    }
  }
  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
    for (std::size_t ca = 0; ca < na_cart; ++ca) {
      const double wa = sha.cart_to_ao[aa * na_cart + ca];
      if (wa == 0.0) continue;
      for (std::size_t cb = 0; cb < nb_cart; ++cb) {
        cart_out[ca * nb_cart + cb] += wa * tmp[aa * nb_cart + cb];
      }
    }
  }
}

/** Scatter a Cartesian shell-pair block [na_cart x nb_cart] into AO matrix [nbf x nbf]. */
inline void scatter_cart_to_ao_c(const ShellBasisInfo& sha, const ShellBasisInfo& shb,
                                 const std::complex<double>* cart, std::size_t nbf,
                                 std::vector<std::complex<double>>& ao_mat) {
  const std::size_t na_cart = sha.cart_components.size();
  const std::size_t nb_cart = shb.cart_components.size();
  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
    const std::size_t mu = sha.ao_begin + aa;
    for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
      const std::size_t nu = shb.ao_begin + ab;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t ca = 0; ca < na_cart; ++ca) {
        const double wa = sha.cart_to_ao[aa * na_cart + ca];
        if (wa == 0.0) continue;
        for (std::size_t cb = 0; cb < nb_cart; ++cb) {
          const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
          if (w != 0.0) acc += w * cart[ca * nb_cart + cb];
        }
      }
      ao_mat[mu * nbf + nu] += acc;
    }
  }
}

/** Symmetrize a complex matrix H <- 0.5 * (H + H^dagger). */
inline void symmetrize_hermitian_inplace(std::vector<std::complex<double>>& mat,
                                         std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    mat[i * n + i] = {mat[i * n + i].real(), 0.0};
    for (std::size_t j = 0; j < i; ++j) {
      const auto sym = 0.5 * (mat[i * n + j] + std::conj(mat[j * n + i]));
      mat[i * n + j] = sym;
      mat[j * n + i] = std::conj(sym);
    }
  }
}

}  // namespace

bool evaluate_periodic_ion_ewald_qpoint_hessian(const core::PeriodicCell& cell,
                                                const std::vector<core::Atom>& atoms,
                                                const std::array<double, 3>& q_fractional,
                                                double eta_override, double tolerance,
                                                std::vector<std::complex<double>>& hessian_q_out,
                                                std::string& error) {
  const std::size_t nat = atoms.size();
  if (nat == 0u) {
    error = "periodic ion Ewald q-point Hessian requires at least one atom";
    return false;
  }
  const std::size_t n3 = 3u * nat;
  hessian_q_out.assign(n3 * n3, {0.0, 0.0});

  const std::array<double, 3> q_frac{
      wrap_q_mhalf_half(q_fractional[0]),
      wrap_q_mhalf_half(q_fractional[1]),
      wrap_q_mhalf_half(q_fractional[2]),
  };
  const bool q_is_zero = (std::abs(q_frac[0]) <= 1.0e-12 && std::abs(q_frac[1]) <= 1.0e-12 &&
                          std::abs(q_frac[2]) <= 1.0e-12);
  const auto& recip = cell.reciprocal_lattice();
  const std::array<double, 3> q_cart{
      q_frac[0] * recip[0] + q_frac[1] * recip[3] + q_frac[2] * recip[6],
      q_frac[0] * recip[1] + q_frac[1] * recip[4] + q_frac[2] * recip[7],
      q_frac[0] * recip[2] + q_frac[1] * recip[5] + q_frac[2] * recip[8],
  };

  const double eta = (eta_override > 0.0 && std::isfinite(eta_override))
                         ? eta_override
                         : select_default_ewald_eta(cell);
  const double vol = cell.volume();
  const double tol = std::clamp(tolerance, 1.0e-15, 1.0e-8);

  double max_z = 0.0;
  for (const auto& atom : atoms) {
    (void)core::update_finite_max_abs(max_z, static_cast<double>(atom.ionic_charge()));
  }
  const double z2_scale = std::max(1.0, max_z * max_z);

  const double dir_cut = search_erfc_cutoff(eta, tol / z2_scale, 2u);
  const double rec_cut = search_recip_ewald_cutoff(eta, vol, tol / z2_scale, 2u);

  std::vector<core::LatticeTranslation> dtrans;
  std::vector<core::ReciprocalVector> gvecs_q, gvecs_0;
  if (!collect_direct_translations(cell, dir_cut, dtrans, error)) return false;
  if (!collect_full_sphere_shifted_g_vectors(cell, q_cart, q_is_zero, rec_cut, gvecs_q, error)) {
    return false;
  }
  if (!collect_full_sphere_shifted_g_vectors(cell, {0.0, 0.0, 0.0}, true, rec_cut, gvecs_0,
                                             error)) {
    return false;
  }

  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  const double tr_break_sq = (dir_cut + half_diag) * (dir_cut + half_diag);
  const double two_eta_over_sqrtpi = 2.0 * eta / kSqrtPi;

  // 1. Direct-space harmonic force constants.
  for (std::size_t i = 0; i < nat; ++i) {
    const double zi = static_cast<double>(atoms[i].ionic_charge());
    if (zi == 0.0) continue;
    for (std::size_t j = 0; j < nat; ++j) {
      const double zj = static_cast<double>(atoms[j].ionic_charge());
      if (zj == 0.0) continue;
      const double zij = zi * zj;
      std::array<double, 3> shift_j0{};
      std::array<double, 3> n_j0{};
      min_image_shift_b0(cell, atoms[j].position, atoms[i].position, shift_j0, n_j0);
      const std::array<double, 3> base{
          atoms[i].position[0] - (atoms[j].position[0] + shift_j0[0]),
          atoms[i].position[1] - (atoms[j].position[1] + shift_j0[1]),
          atoms[i].position[2] - (atoms[j].position[2] + shift_j0[2]),
      };

      for (const auto& tr : dtrans) {
        if (tr.norm_squared > tr_break_sq) break;
        const double dx = base[0] - tr.vector[0];
        const double dy = base[1] - tr.vector[1];
        const double dz = base[2] - tr.vector[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = std::sqrt(r2);
        if (r < kZeroDistEps || r > dir_cut) continue;

        const double erfc_er = std::erfc(eta * r);
        const double exp_er = std::exp(-eta * eta * r2);
        const double inv_r = 1.0 / r;
        const double inv_r2 = inv_r * inv_r;
        const double f = -(erfc_er * inv_r + two_eta_over_sqrtpi * exp_er) * inv_r2;
        const double g =
            (3.0 * erfc_er * inv_r + two_eta_over_sqrtpi * exp_er * (3.0 + 2.0 * eta * eta * r2)) *
            inv_r2 * inv_r2;

        double cq = 1.0, sq = 0.0;
        if (!q_is_zero) {
          bloch_phase_from_shifts(q_frac, n_j0, tr.shift, cq, sq);
        }
        const std::complex<double> ph_q{cq, sq};
        const double d[3]{dx, dy, dz};
        for (int a = 0; a < 3; ++a) {
          const std::size_t row = 3u * i + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            const double hab = zij * ((a == b ? f : 0.0) + g * d[a] * d[b]);
            hessian_q_out[row * n3 + (3u * j + static_cast<std::size_t>(b))] -= hab * ph_q;
            hessian_q_out[row * n3 + (3u * i + static_cast<std::size_t>(b))] += hab;
          }
        }
      }
    }
  }

  // 2. Reciprocal-space inter-atomic term at K = G + q != 0.
  const double inv_4eta2 = 0.25 / (eta * eta);
  for (const auto& gv : gvecs_q) {
    const double k2 = gv.norm_squared;
    if (k2 < 1.0e-24) continue;
    const double w = (4.0 * kPi / vol) * std::exp(-k2 * inv_4eta2) / k2;
    for (std::size_t i = 0; i < nat; ++i) {
      const double zi = static_cast<double>(atoms[i].ionic_charge());
      if (zi == 0.0) continue;
      for (std::size_t j = 0; j < nat; ++j) {
        const double zj = static_cast<double>(atoms[j].ionic_charge());
        if (zj == 0.0) continue;
        const double kr = gv.vector[0] * (atoms[i].position[0] - atoms[j].position[0]) +
                          gv.vector[1] * (atoms[i].position[1] - atoms[j].position[1]) +
                          gv.vector[2] * (atoms[i].position[2] - atoms[j].position[2]);
        const std::complex<double> pref =
            (w * zi * zj) * std::complex<double>{std::cos(kr), std::sin(kr)};
        for (int a = 0; a < 3; ++a) {
          const std::size_t row = 3u * i + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            hessian_q_out[row * n3 + (3u * j + static_cast<std::size_t>(b))] +=
                pref * (gv.vector[a] * gv.vector[b]);
          }
        }
      }
    }
  }

  // 3. Reciprocal-space on-site term at G != 0 (acoustic sum rule counterterm).
  for (const auto& gv : gvecs_0) {
    const double g2 = gv.norm_squared;
    if (g2 < 1.0e-24) continue;
    const double w = (4.0 * kPi / vol) * std::exp(-g2 * inv_4eta2) / g2;
    double s_re = 0.0, s_im = 0.0;
    for (const auto& atom : atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr = gv.vector[0] * atom.position[0] + gv.vector[1] * atom.position[1] +
                        gv.vector[2] * atom.position[2];
      s_re += z * std::cos(gr);
      s_im += z * std::sin(gr);
    }
    for (std::size_t i = 0; i < nat; ++i) {
      const double zi = static_cast<double>(atoms[i].ionic_charge());
      if (zi == 0.0) continue;
      const double gr = gv.vector[0] * atoms[i].position[0] + gv.vector[1] * atoms[i].position[1] +
                        gv.vector[2] * atoms[i].position[2];
      const double re_dot = std::cos(gr) * s_re + std::sin(gr) * s_im;
      const double fac = -w * zi * re_dot;
      for (int a = 0; a < 3; ++a) {
        const std::size_t row = 3u * i + static_cast<std::size_t>(a);
        for (int b = 0; b < 3; ++b) {
          hessian_q_out[row * n3 + (3u * i + static_cast<std::size_t>(b))] +=
              fac * gv.vector[a] * gv.vector[b];
        }
      }
    }
  }

  symmetrize_hermitian_inplace(hessian_q_out, n3);
  return true;
}

bool PeriodicRsGdfQPoint::apply_coulomb_j_q(
    const std::vector<std::vector<std::complex<double>>>& delta_d_kq,
    std::vector<std::vector<std::complex<double>>>& delta_j_kq, std::string& error) const {
  const std::size_t nk = kpoints.size();
  const std::size_t nbf2 = nbf * nbf;
  if (nk == 0u || delta_d_kq.size() != nk || l_kq.size() != nk) {
    error = "PeriodicRsGdfQPoint::apply_coulomb_j_q k-point count mismatch";
    return false;
  }
  std::vector<std::complex<double>> z(rank, {0.0, 0.0});
  for (std::size_t m = 0; m < nk; ++m) {
    if (delta_d_kq[m].size() != nbf2) {
      error = "PeriodicRsGdfQPoint::apply_coulomb_j_q density block size mismatch";
      return false;
    }
    const double wk = kpoints[m].weight;
    const auto* dm = delta_d_kq[m].data();
    const auto* lm = l_kq[m].data();
    for (std::size_t r = 0; r < rank; ++r) {
      const auto* lr = lm + r * nbf2;
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t idx = 0; idx < nbf2; ++idx) {
        acc += std::conj(lr[idx]) * dm[idx];
      }
      z[r] += wk * acc;
    }
  }

  delta_j_kq.assign(nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    auto* jm = delta_j_kq[m].data();
    const auto* lm = l_kq[m].data();
    for (std::size_t r = 0; r < rank; ++r) {
      const auto zr = z[r];
      if (zr == std::complex<double>{0.0, 0.0}) continue;
      const auto* lr = lm + r * nbf2;
      for (std::size_t idx = 0; idx < nbf2; ++idx) {
        jm[idx] += lr[idx] * zr;
      }
    }
  }
  return true;
}

bool build_periodic_qpoint_dfpt_integrals(
    const core::PeriodicCell& cell, const core::System& orbital_system,
    const core::System& auxiliary_system, const std::vector<core::PeriodicKPoint>& kpoints,
    const std::array<double, 3>& q_fractional,
    const std::vector<std::vector<std::complex<double>>>& densities_k,
    const std::vector<std::vector<std::complex<double>>>& energy_weighted_densities_k,
    const std::vector<double>& fitted_coeffs_q0, const PeriodicGaussianOptions& options,
    PeriodicQPointDfptIntegrals& out, std::string& error, bool* budget_exceeded) {
  if (budget_exceeded != nullptr) *budget_exceeded = false;
  const std::size_t nat = orbital_system.atoms.size();
  const std::size_t nk = kpoints.size();
  if (nat == 0u || nk == 0u) {
    error = "periodic q-point DFPT integrals require non-empty atoms and k-points";
    return false;
  }
  std::size_t nbf = 0;
  std::size_t naux = 0;
  const auto orb_shells = prepare_shell_info(orbital_system, nbf);
  const auto aux_shells = prepare_shell_info(auxiliary_system, naux);
  if (nbf == 0u || naux == 0u) {
    error = "periodic q-point DFPT integrals require non-empty orbital and auxiliary bases";
    return false;
  }
  if (densities_k.size() != nk || energy_weighted_densities_k.size() != nk ||
      fitted_coeffs_q0.size() != naux) {
    error = "periodic q-point DFPT integral input size mismatch";
    return false;
  }

  const std::size_t nmodes = 3u * nat;
  const std::size_t nbf2 = nbf * nbf;

  const std::array<double, 3> q_frac{
      wrap_q_mhalf_half(q_fractional[0]),
      wrap_q_mhalf_half(q_fractional[1]),
      wrap_q_mhalf_half(q_fractional[2]),
  };
  const bool q_is_zero = (std::abs(q_frac[0]) <= 1.0e-12 && std::abs(q_frac[1]) <= 1.0e-12 &&
                          std::abs(q_frac[2]) <= 1.0e-12);
  const auto& recip = cell.reciprocal_lattice();
  const std::array<double, 3> q_cart{
      q_frac[0] * recip[0] + q_frac[1] * recip[3] + q_frac[2] * recip[6],
      q_frac[0] * recip[1] + q_frac[1] * recip[4] + q_frac[2] * recip[7],
      q_frac[0] * recip[2] + q_frac[1] * recip[5] + q_frac[2] * recip[8],
  };

  out = {};
  out.q_gdf.nbf = nbf;
  out.q_gdf.naux = naux;
  out.q_gdf.q_frac = q_frac;
  out.q_gdf.q_cart = q_cart;
  out.q_gdf.q_is_zero = q_is_zero;
  out.q_gdf.kpoints = kpoints;

  out.s1_kq.assign(nmodes, std::vector<std::vector<std::complex<double>>>(
                               nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0})));
  out.h1_kq.assign(nmodes, std::vector<std::vector<std::complex<double>>>(
                               nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0})));
  out.j1_skel_kq.assign(nmodes, std::vector<std::vector<std::complex<double>>>(
                                    nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0})));
  out.phi_1e_q.assign(nmodes * nmodes, {0.0, 0.0});
  out.phi_df_skel_q.assign(nmodes * nmodes, {0.0, 0.0});

  const double tol = std::clamp(options.screening_tolerance, 1.0e-15, 1.0e-8);
  const double vol = cell.volume();
  const double eta = (options.ewald_eta_override > 0.0 && std::isfinite(options.ewald_eta_override))
                         ? options.ewald_eta_override
                         : select_default_ewald_eta(cell);
  const double omega = (options.df_omega_override > 0.0 && std::isfinite(options.df_omega_override))
                           ? options.df_omega_override
                           : select_default_df_omega(cell);
  out.q_gdf.omega = omega;

  double max_z = 0.0;
  double sum_z = 0.0;
  for (const auto& atom : orbital_system.atoms) {
    const double z = static_cast<double>(atom.ionic_charge());
    (void)core::update_finite_max_abs(max_z, z);
    sum_z += z;
  }
  double min_orb_exp = std::numeric_limits<double>::infinity();
  unsigned max_orb_l = 0u;
  for (const auto& s : orb_shells) {
    min_orb_exp = std::min(min_orb_exp, s.min_exponent);
    max_orb_l = std::max(max_orb_l, s.l);
  }
  double min_aux_exp = std::numeric_limits<double>::infinity();
  unsigned max_aux_l = 0u;
  for (const auto& s : aux_shells) {
    min_aux_exp = std::min(min_aux_exp, s.min_exponent);
    max_aux_l = std::max(max_aux_l, s.l);
  }
  if (2u * max_orb_l + max_aux_l + 2u > kMaxRangeOrder || 2u * max_aux_l + 2u > kMaxRangeOrder) {
    error = "periodic q-point DFPT angular momentum exceeds kMaxRangeOrder bound";
    return false;
  }

  const double log_tol = std::max(1.0, -std::log(tol) + 3.0);
  const double max_orb_pair_r = std::sqrt(2.0 * log_tol / std::max(min_orb_exp, 1.0e-6));
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);

  std::vector<core::LatticeTranslation> orb_pair_trans;
  if (!collect_direct_translations(cell, max_orb_pair_r, orb_pair_trans, error)) return false;

  const double eff_w_nuc =
      1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / std::max(2.0 * min_orb_exp, 1.0e-6));
  const double sr_cut_nuc =
      search_erfc_cutoff(eff_w_nuc, tol / std::max(1.0, max_z), 2u * max_orb_l + 2u);
  std::vector<core::LatticeTranslation> nuc_trans;
  if (!collect_direct_translations(cell, sr_cut_nuc, nuc_trans, error)) return false;

  const double min_rho_2c = 0.5 * min_aux_exp;
  const double eff_w_2c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_2c, 1.0e-6));
  const double sr_cut_2c = search_erfc_cutoff(eff_w_2c, tol, 2u * max_aux_l + 2u);
  std::vector<core::LatticeTranslation> trans_2c;
  if (!collect_direct_translations(cell, sr_cut_2c, trans_2c, error)) return false;

  const double min_rho_3c = (2.0 * min_orb_exp * min_aux_exp) / (2.0 * min_orb_exp + min_aux_exp);
  const double eff_w_3c =
      1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / std::max(min_rho_3c, 1.0e-6));
  const double sr_cut_3c = search_erfc_cutoff(eff_w_3c, tol, 2u * max_orb_l + max_aux_l + 2u);
  std::vector<core::LatticeTranslation> trans_3c;
  if (!collect_direct_translations(cell, sr_cut_3c, trans_3c, error)) return false;

  const double rec_cut_nuc =
      search_recip_ewald_cutoff(eta, vol, tol / std::max(1.0, max_z), 2u * max_orb_l + 2u);
  const double rec_cut_df = search_recip_ewald_cutoff(
      omega, vol, tol, std::max(2u * max_aux_l, 2u * max_orb_l + max_aux_l) + 2u);
  const double rec_cut_all = std::max(rec_cut_nuc, rec_cut_df);

  std::vector<core::ReciprocalVector> gvecs_0, gvecs_q;
  if (!collect_full_sphere_shifted_g_vectors(cell, {0.0, 0.0, 0.0}, true, rec_cut_all, gvecs_0,
                                             error)) {
    return false;
  }
  if (!collect_full_sphere_shifted_g_vectors(cell, q_cart, q_is_zero, rec_cut_all, gvecs_q,
                                             error)) {
    return false;
  }
  const std::size_t ng0 = gvecs_0.size();
  const std::size_t ngq = gvecs_q.size();

  // Auxiliary FTs at G != 0 and K = G + q != 0, plus monopoles Q_P.
  std::vector<double> ft_aux0_re, ft_aux0_im, aux_monopoles;
  std::vector<double> ft_auxq_re, ft_auxq_im, aux_monopoles_dummy;
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs_0, ft_aux0_re, ft_aux0_im, aux_monopoles);
  evaluate_ft_aux_gamma(aux_shells, naux, gvecs_q, ft_auxq_re, ft_auxq_im, aux_monopoles_dummy);

  double c0_monopole_sum = 0.0;
  for (std::size_t p = 0; p < naux; ++p) c0_monopole_sum += fitted_coeffs_q0[p] * aux_monopoles[p];

  // Precompute Cartesian-space unperturbed auxiliary coefficients c0_cart[sp][cp].
  std::vector<std::vector<double>> c0_cart(aux_shells.size());
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    const auto& shp = aux_shells[sp];
    const std::size_t np_cart = shp.cart_components.size();
    c0_cart[sp].assign(np_cart, 0.0);
    for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
      const double cval = fitted_coeffs_q0[shp.ao_begin + ap];
      if (cval == 0.0) continue;
      for (std::size_t cp = 0; cp < np_cart; ++cp) {
        c0_cart[sp][cp] += cval * shp.cart_to_ao[ap * np_cart + cp];
      }
    }
  }

  std::vector<std::vector<Hermite1D>> aux_hermites(aux_shells.size());
  for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
    aux_hermites[sp].reserve(aux_shells[sp].primitives.size());
    for (const auto& pr : aux_shells[sp].primitives) {
      aux_hermites[sp].push_back(build_single_hermite_1d(aux_shells[sp].l, pr.exponent));
    }
  }

  const double inv_4eta2 = 0.25 / (eta * eta);
  const double inv_4w2 = 0.25 / (omega * omega);
  const double bg_nuc = (kPi / (vol * eta * eta)) * sum_z;
  const double bg_df = -(kPi / (vol * omega * omega)) * c0_monopole_sum;
  const double bg_df_2c = -(kPi / (vol * omega * omega));

  // Precompute k+q and k-q fractional coordinates per k-point.
  std::vector<std::array<double, 3>> k_plus_q(nk), k_minus_q(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    for (int d = 0; d < 3; ++d) {
      k_plus_q[m][d] = kpoints[m].fractional[d] + q_frac[d];
      k_minus_q[m][d] = kpoints[m].fractional[d] - q_frac[d];
    }
  }

  // ============================================================================
  // PART 1: 2-center auxiliary metric M(q), V(q), M^(1)(q) c0, and c0^T M^(2)(q) c0
  // ============================================================================
  std::vector<double> m_re(naux * naux, 0.0), m_im(naux * naux, 0.0);
  std::vector<std::vector<std::complex<double>>> m1_c0(
      nmodes, std::vector<std::complex<double>>(naux, {0.0, 0.0}));
  std::vector<std::complex<double>> c0_m2_c0(nmodes * nmodes, {0.0, 0.0});

  {
    std::vector<double> r_scratch, r0;
    for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
      const auto& shp = aux_shells[sp];
      const std::size_t np_cart = shp.cart_components.size();
      for (std::size_t sq = 0; sq < aux_shells.size(); ++sq) {
        const auto& shq = aux_shells[sq];
        const std::size_t nq_cart = shq.cart_components.size();
        const unsigned lmax = shp.l + shq.l + 2u;
        const unsigned rdim = lmax + 1u;
        const std::size_t r_size = static_cast<std::size_t>(rdim) * rdim * rdim;

        std::array<double, 3> shift_q0{}, n_q0{};
        min_image_shift_b0(cell, shq.center, shp.center, shift_q0, n_q0);
        const std::array<double, 3> base_pq{
            shp.center[0] - (shq.center[0] + shift_q0[0]),
            shp.center[1] - (shq.center[1] + shift_q0[1]),
            shp.center[2] - (shq.center[2] + shift_q0[2]),
        };

        std::vector<std::complex<double>> cart_m(np_cart * nq_cart, {0.0, 0.0});
        std::vector<std::complex<double>> cart_dp(3u * np_cart * nq_cart, {0.0, 0.0});
        std::vector<std::complex<double>> cart_dq(3u * np_cart * nq_cart, {0.0, 0.0});
        double c0_dpp[3][3]{};
        std::complex<double> c0_dpq[3][3]{};

        for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
          const double gp = shp.primitives[ip].exponent;
          const double cp = shp.primitives[ip].coefficient;
          const auto& ep = aux_hermites[sp][ip];
          for (std::size_t iq = 0; iq < shq.primitives.size(); ++iq) {
            const double gq = shq.primitives[iq].exponent;
            const double cq = shq.primitives[iq].coefficient;
            const auto& eq = aux_hermites[sq][iq];
            const double rho = (gp * gq) / (gp + gq);
            const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
            const double pcut = search_erfc_cutoff(eff_w, tol, lmax);
            const double pcut_sq = pcut * pcut;
            const double tr_break_sq = (pcut + half_diag) * (pcut + half_diag);
            const double pre =
                cp * cq * (2.0 * std::pow(kPi, 2.5)) / (gp * gq * std::sqrt(gp + gq));

            std::vector<double> r_sum0(r_size, 0.0);
            std::vector<std::complex<double>> r_sumq(r_size, {0.0, 0.0});
            bool any = false;
            for (const auto& tr : trans_2c) {
              if (tr.norm_squared > tr_break_sq) break;
              const double rx = base_pq[0] - tr.vector[0];
              const double ry = base_pq[1] - tr.vector[1];
              const double rz = base_pq[2] - tr.vector[2];
              if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
              if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                error = "periodic q-point DFPT 2c SR moment failed";
                return false;
              }
              double cq_ph = 1.0, sq_ph = 0.0;
              if (!q_is_zero) bloch_phase_from_shifts(q_frac, n_q0, tr.shift, cq_ph, sq_ph);
              const std::complex<double> ph{cq_ph, sq_ph};
              for (std::size_t k = 0; k < r_size; ++k) {
                r_sum0[k] += r0[k];
                r_sumq[k] += ph * r0[k];
              }
              any = true;
            }
            if (!any) continue;

            for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
              const auto& lp = shp.cart_components[cp_i];
              const double c0p = c0_cart[sp][cp_i];
              for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
                const auto& lq = shq.cart_components[cq_i];
                const double c0pq = c0p * c0_cart[sq][cq_i];
                std::complex<double> val_q{0.0, 0.0};
                double dp_0[3]{0.0, 0.0, 0.0};
                std::complex<double> dq_q[3]{};
                double d2_0[3][3]{};
                std::complex<double> d2_q[3][3]{};

                for (unsigned tx = 0; tx <= lp[0]; ++tx) {
                  const double etx = ep.at(lp[0], 0, tx);
                  if (etx == 0.0) continue;
                  for (unsigned ty = 0; ty <= lp[1]; ++ty) {
                    const double ety = etx * ep.at(lp[1], 0, ty);
                    if (ety == 0.0) continue;
                    for (unsigned tz = 0; tz <= lp[2]; ++tz) {
                      const double etz = ety * ep.at(lp[2], 0, tz);
                      if (etz == 0.0) continue;
                      for (unsigned gx = 0; gx <= lq[0]; ++gx) {
                        const double egx = etz * eq.at(lq[0], 0, gx) * ((gx & 1u) ? -1.0 : 1.0);
                        if (egx == 0.0) continue;
                        for (unsigned gy = 0; gy <= lq[1]; ++gy) {
                          const double egy = egx * eq.at(lq[1], 0, gy) * ((gy & 1u) ? -1.0 : 1.0);
                          if (egy == 0.0) continue;
                          for (unsigned gz = 0; gz <= lq[2]; ++gz) {
                            const double w = egy * eq.at(lq[2], 0, gz) * ((gz & 1u) ? -1.0 : 1.0);
                            if (w == 0.0) continue;
                            const unsigned T = tx + gx;
                            const unsigned U = ty + gy;
                            const unsigned V = tz + gz;
                            auto ridx = [rdim](unsigned t, unsigned u, unsigned v) -> std::size_t {
                              return (static_cast<std::size_t>(t) * rdim + u) * rdim + v;
                            };
                            val_q += w * r_sumq[ridx(T, U, V)];
                            dp_0[0] += w * r_sum0[ridx(T + 1u, U, V)];
                            dp_0[1] += w * r_sum0[ridx(T, U + 1u, V)];
                            dp_0[2] += w * r_sum0[ridx(T, U, V + 1u)];
                            dq_q[0] -= w * r_sumq[ridx(T + 1u, U, V)];
                            dq_q[1] -= w * r_sumq[ridx(T, U + 1u, V)];
                            dq_q[2] -= w * r_sumq[ridx(T, U, V + 1u)];
                            if (c0pq != 0.0) {
                              for (int a = 0; a < 3; ++a) {
                                const unsigned ta = T + (a == 0 ? 1u : 0u);
                                const unsigned ua = U + (a == 1 ? 1u : 0u);
                                const unsigned va = V + (a == 2 ? 1u : 0u);
                                for (int b = 0; b < 3; ++b) {
                                  const std::size_t idx2 =
                                      ridx(ta + (b == 0 ? 1u : 0u), ua + (b == 1 ? 1u : 0u),
                                           va + (b == 2 ? 1u : 0u));
                                  d2_0[a][b] += w * r_sum0[idx2];
                                  d2_q[a][b] -= w * r_sumq[idx2];
                                }
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }
                const std::size_t pq_c = cp_i * nq_cart + cq_i;
                cart_m[pq_c] += pre * val_q;
                for (int a = 0; a < 3; ++a) {
                  cart_dp[static_cast<std::size_t>(a) * np_cart * nq_cart + pq_c] += pre * dp_0[a];
                  cart_dq[static_cast<std::size_t>(a) * np_cart * nq_cart + pq_c] += pre * dq_q[a];
                }
                if (c0pq != 0.0) {
                  const double w2 = pre * c0pq;
                  for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                      c0_dpp[a][b] += w2 * d2_0[a][b];
                      c0_dpq[a][b] += w2 * d2_q[a][b];
                    }
                  }
                }
              }
            }
          }
        }

        // Scatter 2c M(q) and M^(1)(q) c0 into AO basis.
        for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
          const std::size_t p_idx = shp.ao_begin + ap;
          for (std::size_t aq = 0; aq < shq.ao_count; ++aq) {
            const std::size_t q_idx = shq.ao_begin + aq;
            std::complex<double> mv{0.0, 0.0};
            std::complex<double> dpv[3]{}, dqv[3]{};
            for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
              const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
              if (wp == 0.0) continue;
              for (std::size_t cq_i = 0; cq_i < nq_cart; ++cq_i) {
                const double w = wp * shq.cart_to_ao[aq * nq_cart + cq_i];
                if (w == 0.0) continue;
                const std::size_t pq_c = cp_i * nq_cart + cq_i;
                mv += w * cart_m[pq_c];
                for (int a = 0; a < 3; ++a) {
                  dpv[a] += w * cart_dp[static_cast<std::size_t>(a) * np_cart * nq_cart + pq_c];
                  dqv[a] += w * cart_dq[static_cast<std::size_t>(a) * np_cart * nq_cart + pq_c];
                }
              }
            }
            m_re[p_idx * naux + q_idx] += mv.real();
            m_im[p_idx * naux + q_idx] += mv.imag();
            const double c0q = fitted_coeffs_q0[q_idx];
            if (c0q != 0.0) {
              for (int a = 0; a < 3; ++a) {
                m1_c0[3u * shp.atom_index + static_cast<std::size_t>(a)][p_idx] += c0q * dpv[a];
                m1_c0[3u * shq.atom_index + static_cast<std::size_t>(a)][p_idx] += c0q * dqv[a];
              }
            }
          }
        }
        // Accumulate c0^T M^(2,SR)(q) c0: (P,P) + (Q,Q) + (P,Q) + (Q,P).
        for (int a = 0; a < 3; ++a) {
          const std::size_t mp_a = 3u * shp.atom_index + static_cast<std::size_t>(a);
          const std::size_t mq_a = 3u * shq.atom_index + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            const std::size_t mp_b = 3u * shp.atom_index + static_cast<std::size_t>(b);
            const std::size_t mq_b = 3u * shq.atom_index + static_cast<std::size_t>(b);
            // Since (sp, sq) loops over all ordered pairs, (P,P) and (Q,Q) each appear once
            // with the same d2_0 value, while (P,Q) has exp(+iq.T_Q) and (Q,P) has exp(-iq.T_Q).
            c0_m2_c0[mp_a * nmodes + mp_b] += c0_dpp[a][b];
            c0_m2_c0[mq_a * nmodes + mq_b] += c0_dpp[a][b];
            c0_m2_c0[mp_a * nmodes + mq_b] += c0_dpq[a][b];
            c0_m2_c0[mq_a * nmodes + mp_b] += std::conj(c0_dpq[b][a]);
          }
        }
      }
    }
  }

  // Add LR reciprocal-space 2c M(q), M^(1)(q) c0, and c0^T M^(2)(q) c0.
  std::vector<std::size_t> aux_atom(naux, 0u);
  for (const auto& sh : aux_shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) aux_atom[sh.ao_begin + a] = sh.atom_index;
  }

  // Unperturbed aux density FT: rho_aux0(G) = sum_Q c0_Q chi_Q(G) [ng0].
  std::vector<std::complex<double>> rho_aux0_g(ng0, {0.0, 0.0});
  for (std::size_t ig = 0; ig < ng0; ++ig) {
    std::complex<double> acc{0.0, 0.0};
    for (std::size_t q_i = 0; q_i < naux; ++q_i) {
      const double c0q = fitted_coeffs_q0[q_i];
      if (c0q != 0.0) {
        acc += c0q * std::complex<double>{ft_aux0_re[q_i * ng0 + ig], ft_aux0_im[q_i * ng0 + ig]};
      }
    }
    rho_aux0_g[ig] = acc;
  }

  // Per-atom unperturbed aux FT at K = G + q: rho_aux_at(atom, K) = sum_{Q in atom} c0_Q chi_Q(K).
  std::vector<std::vector<std::complex<double>>> rho_aux_atom_q(
      nat, std::vector<std::complex<double>>(ngq, {0.0, 0.0}));
  for (std::size_t q_i = 0; q_i < naux; ++q_i) {
    const double c0q = fitted_coeffs_q0[q_i];
    if (c0q == 0.0) continue;
    auto& dst = rho_aux_atom_q[aux_atom[q_i]];
    for (std::size_t ig = 0; ig < ngq; ++ig) {
      dst[ig] += c0q * std::complex<double>{ft_auxq_re[q_i * ngq + ig], ft_auxq_im[q_i * ngq + ig]};
    }
  }

  // LR M(q) and M^(1,LR)(q) c0 + c0^T M^(2,LR)(q) c0.
  for (std::size_t ig = 0; ig < ngq; ++ig) {
    const double k2 = gvecs_q[ig].norm_squared;
    if (k2 < 1.0e-24) continue;
    const double wg = (4.0 * kPi / vol) * std::exp(-k2 * inv_4w2) / k2;
    const auto& kv = gvecs_q[ig].vector;
    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
      const std::complex<double> cp{ft_auxq_re[p_i * ngq + ig], ft_auxq_im[p_i * ngq + ig]};
      const std::complex<double> wcp = wg * cp;
      for (std::size_t q_i = 0; q_i < naux; ++q_i) {
        const std::complex<double> cq_conj{ft_auxq_re[q_i * ngq + ig], -ft_auxq_im[q_i * ngq + ig]};
        const auto term = wcp * cq_conj;
        m_re[p_i * naux + q_i] += term.real();
        m_im[p_i * naux + q_i] += term.imag();
      }
      // Moving Q at K = G + q: factor (-i K_a) on conj(chi_Q(K)).
      for (std::size_t at = 0; at < nat; ++at) {
        const auto term = wcp * std::conj(rho_aux_atom_q[at][ig]);
        const std::complex<double> neg_i_term{term.imag(), -term.real()};
        for (int a = 0; a < 3; ++a) {
          m1_c0[3u * at + static_cast<std::size_t>(a)][p_i] += neg_i_term * kv[a];
        }
      }
    }
    // Cross-atom (P, Q) and (Q, P) in c0^T M^(2,LR)(q) c0:
    // d/dR_P (+i K_a) and d/dR_Q (-i K_b) -> +K_a K_b * chi_P(K) * conj(chi_Q(K)).
    // Both (P_a, Q_b) and (Q_a, P_b) are included when we sum over all (at1, at2) pairs with
    // factor 2 * Re[...]? No: for complex c0^T M^(2) c0,
    // (P=a, Q=b) gives +K_a K_b * rho_a(K) * conj(rho_b(K)), and
    // (Q=a, P=b) gives +K_a K_b * conj(rho_a(K)) * rho_b(K) = conj of the (b, a) term!
    // Wait: check at K = G + q! Moving P has phase exp(-iq.T_P) and Q has exp(+iq.T_Q) -> K=G+q.
    // Moving Q has exp(-iq.T_Q) and P has exp(+iq.T_P) -> K=G-q, which by K -> -K equals
    // (+K_a K_b) * conj(rho_b(-K)) * rho_a(-K) = +K_a K_b * rho_a(K) * conj(rho_b(K))!
    // So BOTH (P=a, Q=b) AND (Q=a, P=b) equal +K_a K_b * rho_a(K) * conj(rho_b(K)), giving factor
    // 2!
    for (std::size_t at1 = 0; at1 < nat; ++at1) {
      const auto r1 = rho_aux_atom_q[at1][ig];
      for (std::size_t at2 = 0; at2 < nat; ++at2) {
        const auto prod = (2.0 * wg) * r1 * std::conj(rho_aux_atom_q[at2][ig]);
        for (int a = 0; a < 3; ++a) {
          const std::size_t ma = 3u * at1 + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            c0_m2_c0[ma * nmodes + (3u * at2 + static_cast<std::size_t>(b))] +=
                prod * kv[a] * kv[b];
          }
        }
      }
    }
  }

  // LR G != 0 terms: moving P in M^(1,LR)(q) c0, and on-site (P,P)+(Q,Q) in c0^T M^(2,LR)(q) c0.
  for (std::size_t ig = 0; ig < ng0; ++ig) {
    const double g2 = gvecs_0[ig].norm_squared;
    if (g2 < 1.0e-24) continue;
    const double wg = (4.0 * kPi / vol) * std::exp(-g2 * inv_4w2) / g2;
    const auto& gv = gvecs_0[ig].vector;
    const auto r0_conj = std::conj(rho_aux0_g[ig]);
    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
      const std::complex<double> cp{ft_aux0_re[p_i * ng0 + ig], ft_aux0_im[p_i * ng0 + ig]};
      const auto term = wg * cp * r0_conj;
      // Moving P: (+i G_a) on chi_P(G).
      const std::complex<double> pos_i_term{-term.imag(), term.real()};
      const std::size_t at = aux_atom[p_i];
      for (int a = 0; a < 3; ++a) {
        m1_c0[3u * at + static_cast<std::size_t>(a)][p_i] += pos_i_term * gv[a];
      }
      // On-site (P,P) + (Q,Q): each gets (-G_a G_b) * c0_P * Re[chi_P(G) * conj(rho_aux0(G))].
      const double c0p = fitted_coeffs_q0[p_i];
      if (c0p != 0.0) {
        const double diag_fac = -2.0 * c0p * term.real();
        for (int a = 0; a < 3; ++a) {
          const std::size_t ma = 3u * at + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            c0_m2_c0[ma * nmodes + (3u * at + static_cast<std::size_t>(b))] +=
                diag_fac * gv[a] * gv[b];
          }
        }
      }
    }
  }

  if (q_is_zero) {
    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
      for (std::size_t q_i = 0; q_i < naux; ++q_i) {
        m_re[p_i * naux + q_i] += bg_df_2c * aux_monopoles[p_i] * aux_monopoles[q_i];
      }
    }
  }

  // Symmetrize Hermitian M(q), store raw metric_q, and compute inverse square root V(q).
  out.q_gdf.metric_q.assign(naux * naux, {0.0, 0.0});
  for (std::size_t i = 0; i < naux; ++i) {
    m_im[i * naux + i] = 0.0;
    out.q_gdf.metric_q[i * naux + i] = {m_re[i * naux + i], 0.0};
    for (std::size_t j = 0; j < i; ++j) {
      const double sr = 0.5 * (m_re[i * naux + j] + m_re[j * naux + i]);
      const double si = 0.5 * (m_im[i * naux + j] - m_im[j * naux + i]);
      m_re[i * naux + j] = sr;
      m_im[i * naux + j] = si;
      m_re[j * naux + i] = sr;
      m_im[j * naux + i] = -si;
      out.q_gdf.metric_q[i * naux + j] = {sr, si};
      out.q_gdf.metric_q[j * naux + i] = {sr, -si};
    }
  }

  std::vector<double> inv_sqrt_diag(naux, 0.0);
  for (std::size_t i = 0; i < naux; ++i) {
    const double d = m_re[i * naux + i];
    if (!(d > 0.0) || !std::isfinite(d)) {
      error = "periodic q-point DFPT auxiliary metric has non-positive diagonal";
      return false;
    }
    inv_sqrt_diag[i] = 1.0 / std::sqrt(d);
  }
  std::vector<double> eq_re(naux * naux, 0.0), eq_im(naux * naux, 0.0);
  for (std::size_t i = 0; i < naux; ++i) {
    for (std::size_t j = 0; j < naux; ++j) {
      const double s = inv_sqrt_diag[i] * inv_sqrt_diag[j];
      eq_re[i * naux + j] = m_re[i * naux + j] * s;
      eq_im[i * naux + j] = m_im[i * naux + j] * s;
    }
  }
  std::vector<double> evals, vecs_re, vecs_im;
  if (!hermitian_eigen_real_embed(eq_re, eq_im, naux, evals, vecs_re, vecs_im, error)) return false;
  const double eig_cut = std::max(options.df_metric_threshold, 1.0e-14);
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < naux; ++k) {
    if (evals[k] > eig_cut) kept.push_back(k);
  }
  const std::size_t rank = kept.size();
  if (rank == 0u) {
    error = "periodic q-point DFPT auxiliary metric has zero positive eigenvalues";
    return false;
  }
  out.q_gdf.rank = rank;
  out.q_gdf.v_scaled.assign(naux * rank, {0.0, 0.0});
  for (std::size_t r = 0; r < rank; ++r) {
    const std::size_t k = kept[r];
    const double inv_sqrt_ev = 1.0 / std::sqrt(evals[k]);
    for (std::size_t i = 0; i < naux; ++i) {
      const double fac = inv_sqrt_diag[i] * inv_sqrt_ev;
      out.q_gdf.v_scaled[i * rank + r] = {fac * vecs_re[i * naux + k], fac * vecs_im[i * naux + k]};
    }
  }

  // ============================================================================
  // PART 2: 1-electron (S, T, V_nuc) and 3-center RS-GDF (B, B^(1), b^(1), c0^T b^(2))
  // ============================================================================
  // Enforce positive df_memory_budget_bytes with overflow-checked arithmetic
  // before allocating simultaneously live q-point DF tensors (v_scaled, b_kq, l_kq).
  {
    auto checked_mul = [](std::size_t a, std::size_t b, std::size_t& prod) -> bool {
      if (a == 0u || b == 0u) {
        prod = 0u;
        return true;
      }
      if (a > std::numeric_limits<std::size_t>::max() / b) return false;
      prod = a * b;
      return true;
    };
    std::size_t v_bytes = 0u;
    std::size_t b_slice = 0u;
    std::size_t b_bytes = 0u;
    std::size_t l_slice = 0u;
    std::size_t l_bytes = 0u;
    const bool dims_ok = checked_mul(naux, rank, v_bytes) &&
                         checked_mul(v_bytes, sizeof(std::complex<double>), v_bytes) &&
                         checked_mul(naux, nbf2, b_slice) && checked_mul(nk, b_slice, b_bytes) &&
                         checked_mul(b_bytes, sizeof(std::complex<double>), b_bytes) &&
                         checked_mul(rank, nbf2, l_slice) && checked_mul(nk, l_slice, l_bytes) &&
                         checked_mul(l_bytes, sizeof(std::complex<double>), l_bytes);
    const bool sum_ok = dims_ok && v_bytes <= std::numeric_limits<std::size_t>::max() - b_bytes &&
                        (v_bytes + b_bytes) <= std::numeric_limits<std::size_t>::max() - l_bytes;
    const std::size_t total_df_bytes = sum_ok ? (v_bytes + b_bytes + l_bytes) : 0u;
    if (!sum_ok ||
        (options.df_memory_budget_bytes > 0u && total_df_bytes > options.df_memory_budget_bytes)) {
      if (budget_exceeded != nullptr) *budget_exceeded = true;
      error = "periodic q-point DFPT RS-GDF factors exceed df_memory_budget_bytes";
      return false;
    }
  }
  // Unperturbed B_{P, mu nu}(k_m + q, k_m) [nk][naux * nbf2].
  std::vector<std::vector<std::complex<double>>> b_kq(
      nk, std::vector<std::complex<double>>(naux * nbf2, {0.0, 0.0}));
  // Unperturbed overlap S_0(k_m) [nk][nbf2] (needed only for the q = 0, G = 0 RS-GDF background).
  std::vector<std::vector<std::complex<double>>> s0_k_bg;
  if (q_is_zero) {
    s0_k_bg.assign(nk, std::vector<std::complex<double>>(nbf2, {0.0, 0.0}));
  }
  // First-order b^(1)_b(q)_P [nmodes][naux].
  std::vector<std::vector<std::complex<double>>> b1_q(
      nmodes, std::vector<std::complex<double>>(naux, {0.0, 0.0}));
  // Second-order S^(2) contracted with D_0 for G=0 background contributions (V_nuc & DF).
  std::vector<std::complex<double>> phi_s2_d0(nmodes * nmodes, {0.0, 0.0});

  // Precompute nuclear structure factors at G != 0: S_nuc^*(G) = sum_c Z_c exp(-i G . r_c).
  std::vector<std::complex<double>> nuc_sf0_conj(ng0, {0.0, 0.0});
  for (std::size_t ig = 0; ig < ng0; ++ig) {
    const auto& gv = gvecs_0[ig].vector;
    std::complex<double> acc{0.0, 0.0};
    for (const auto& atom : orbital_system.atoms) {
      const double z = static_cast<double>(atom.ionic_charge());
      const double gr =
          gv[0] * atom.position[0] + gv[1] * atom.position[1] + gv[2] * atom.position[2];
      acc += z * std::complex<double>{std::cos(gr), -std::sin(gr)};
    }
    nuc_sf0_conj[ig] = acc;
  }

  // Precompute weighted unperturbed LR potentials at G != 0 for V_nuc and J_0:
  //   pot_nuc0(G) = -(4pi/V) exp(-G^2/(4 eta^2))/G^2 * S_nuc^*(G)
  //   pot_df0(G)  = +(4pi/V) exp(-G^2/(4 omega^2))/G^2 * conj(rho_aux0(G))
  std::vector<std::complex<double>> pot_nuc0_g(ng0, {0.0, 0.0});
  std::vector<std::complex<double>> pot_df0_g(ng0, {0.0, 0.0});
  for (std::size_t ig = 0; ig < ng0; ++ig) {
    const double g2 = gvecs_0[ig].norm_squared;
    if (g2 < 1.0e-24) continue;
    const double wn = -(4.0 * kPi / vol) * std::exp(-g2 * inv_4eta2) / g2;
    const double wd = (4.0 * kPi / vol) * std::exp(-g2 * inv_4w2) / g2;
    pot_nuc0_g[ig] = wn * nuc_sf0_conj[ig];
    pot_df0_g[ig] = wd * std::conj(rho_aux0_g[ig]);
  }

  // Precompute shifted K = G + q nuclear weights per atom and aux weights per atom.
  std::vector<std::vector<std::complex<double>>> nuc_w_atom_q(
      nat, std::vector<std::complex<double>>(ngq, {0.0, 0.0}));
  std::vector<double> wg_nuc_q(ngq, 0.0), wg_df_q(ngq, 0.0);
  for (std::size_t ig = 0; ig < ngq; ++ig) {
    const double k2 = gvecs_q[ig].norm_squared;
    if (k2 < 1.0e-24) continue;
    wg_nuc_q[ig] = -(4.0 * kPi / vol) * std::exp(-k2 * inv_4eta2) / k2;
    wg_df_q[ig] = (4.0 * kPi / vol) * std::exp(-k2 * inv_4w2) / k2;
    const auto& kv = gvecs_q[ig].vector;
    for (std::size_t at = 0; at < nat; ++at) {
      const double z = static_cast<double>(orbital_system.atoms[at].ionic_charge());
      const double kr = kv[0] * orbital_system.atoms[at].position[0] +
                        kv[1] * orbital_system.atoms[at].position[1] +
                        kv[2] * orbital_system.atoms[at].position[2];
      nuc_w_atom_q[at][ig] = wg_nuc_q[ig] * z * std::complex<double>{std::cos(kr), -std::sin(kr)};
    }
  }

  // Accumulators for LR unperturbed electron pair density at G != 0 and K = G + q != 0:
  //   rho_el0(G) = sum_k w_k sum_{mu,nu} D_{nu,mu}(k) rho_{mu,nu}(k, k; G)
  //   rho_el_da_q(mode, K) = d(rho_el)/d(lambda_mode) at K = G + q (moving A or B).
  std::vector<std::complex<double>> rho_el0_g(ng0, {0.0, 0.0});
  std::vector<std::vector<std::complex<double>>> rho_el1_q(
      nmodes, std::vector<std::complex<double>>(ngq, {0.0, 0.0}));

  std::vector<double> r_scratch, r0;
  std::vector<std::vector<std::complex<double>>> d_cart_k(nk), w_cart_k(nk);

  for (std::size_t si = 0; si < orb_shells.size(); ++si) {
    const auto& sha = orb_shells[si];
    const std::size_t na_cart = sha.cart_components.size();
    for (std::size_t sj = 0; sj < orb_shells.size(); ++sj) {
      const auto& shb = orb_shells[sj];
      const std::size_t nb_cart = shb.cart_components.size();
      const std::size_t nab_cart = na_cart * nb_cart;

      // Extract Cartesian density blocks D^T_cart(k) and W^T_cart(k) for Tr[D O] = sum D_{nu,mu}
      // O_{mu,nu}.
      for (std::size_t m = 0; m < nk; ++m) {
        extract_shell_pair_cart_matrix(sha, shb, densities_k[m], nbf, true, d_cart_k[m]);
        extract_shell_pair_cart_matrix(sha, shb, energy_weighted_densities_k[m], nbf, true,
                                       w_cart_k[m]);
      }

      std::array<double, 3> shift_b0{}, n_b0{};
      min_image_shift_b0(cell, shb.center, sha.center, shift_b0, n_b0);

      for (const auto& pa : sha.primitives) {
        for (const auto& pb : shb.primitives) {
          const double p = pa.exponent + pb.exponent;
          const double mu_exp = (pa.exponent * pb.exponent) / p;
          const double cab = pa.coefficient * pb.coefficient;
          const double prim_ab_cut_sq = (log_tol + 4.0) / std::max(mu_exp, 1.0e-12);
          const double prim_tr_b_break_sq =
              (std::sqrt(prim_ab_cut_sq) + half_diag) * (std::sqrt(prim_ab_cut_sq) + half_diag);
          const double sqrt_pi_p = std::sqrt(kPi / p);
          const double ov_pre = cab * sqrt_pi_p * sqrt_pi_p * sqrt_pi_p;
          const double nuc_pre = -cab * (2.0 * kPi / p);
          const double inv_4p = 0.25 / p;

          const unsigned lmax_nuc = sha.l + shb.l + 2u;
          const unsigned rdim_nuc = lmax_nuc + 1u;
          const std::size_t rsize_nuc = static_cast<std::size_t>(rdim_nuc) * rdim_nuc * rdim_nuc;
          const double eff_w_n = 1.0 / std::sqrt(1.0 / (eta * eta) + 1.0 / p);
          const double pcut_n = search_erfc_cutoff(eff_w_n, tol / std::max(1.0, max_z), lmax_nuc);
          const double pcut_n_sq = pcut_n * pcut_n;
          const double tr_n_break_sq = (pcut_n + half_diag) * (pcut_n + half_diag);

          for (const auto& tr_b : orb_pair_trans) {
            if (tr_b.norm_squared > prim_tr_b_break_sq) break;
            const std::array<double, 3> bpos{
                shb.center[0] + shift_b0[0] + tr_b.vector[0],
                shb.center[1] + shift_b0[1] + tr_b.vector[1],
                shb.center[2] + shift_b0[2] + tr_b.vector[2],
            };
            const double dx_ab = sha.center[0] - bpos[0];
            const double dy_ab = sha.center[1] - bpos[1];
            const double dz_ab = sha.center[2] - bpos[2];
            if (dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab > prim_ab_cut_sq) continue;

            // Bloch phases exp(+i k.T_B), exp(+i (k+q).T_B), exp(+i q.T_B).
            std::vector<std::complex<double>> ph_k(nk), ph_kpq(nk);
            double cq_b = 1.0, sq_b = 0.0;
            if (!q_is_zero) bloch_phase_from_shifts(q_frac, n_b0, tr_b.shift, cq_b, sq_b);
            const std::complex<double> ph_qb{cq_b, sq_b};
            for (std::size_t m = 0; m < nk; ++m) {
              double ck = 1.0, sk = 0.0;
              bloch_phase_from_shifts(kpoints[m].fractional, n_b0, tr_b.shift, ck, sk);
              ph_k[m] = {ck, sk};
              ph_kpq[m] = ph_k[m] * ph_qb;
            }

            // Contracted scalar weights per Cartesian pair (ca, cb) summed over k-points:
            //   d_wt[cidx] = sum_k w_k D_{nu,mu}(k) exp(+i k . T_B)
            //   w_wt[cidx] = sum_k w_k W_{nu,mu}(k) exp(+i k . T_B)
            std::vector<std::complex<double>> d_wt(nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> w_wt(nab_cart, {0.0, 0.0});
            for (std::size_t m = 0; m < nk; ++m) {
              const std::complex<double> wph = kpoints[m].weight * ph_k[m];
              const auto* dk = d_cart_k[m].data();
              const auto* wk = w_cart_k[m].data();
              for (std::size_t c = 0; c < nab_cart; ++c) {
                d_wt[c] += wph * dk[c];
                w_wt[c] += wph * wk[c];
              }
            }

            const std::array<double, 3> p_center{
                (pa.exponent * sha.center[0] + pb.exponent * bpos[0]) / p,
                (pa.exponent * sha.center[1] + pb.exponent * bpos[1]) / p,
                (pa.exponent * sha.center[2] + pb.exponent * bpos[2]) / p,
            };

            const Hermite1D ex = build_hermite_1d(sha.l + 2u, shb.l + 4u, pa.exponent, pb.exponent,
                                                  sha.center[0], bpos[0]);
            const Hermite1D ey = build_hermite_1d(sha.l + 2u, shb.l + 4u, pa.exponent, pb.exponent,
                                                  sha.center[1], bpos[1]);
            const Hermite1D ez = build_hermite_1d(sha.l + 2u, shb.l + 4u, pa.exponent, pb.exponent,
                                                  sha.center[2], bpos[2]);

            // ---- 2a. Overlap S and Kinetic T first & second derivatives ----
            std::vector<std::complex<double>> s0_c;
            if (q_is_zero) s0_c.assign(nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> s1_da_c(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> s1_db_c(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> t1_da_c(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> t1_db_c(3u * nab_cart, {0.0, 0.0});

            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const auto& lb = shb.cart_components[cb];
                const std::size_t cidx = ca * nb_cart + cb;

                const double sx = ex.at(la[0], lb[0], 0);
                const double sy = ey.at(la[1], lb[1], 0);
                const double sz = ez.at(la[2], lb[2], 0);
                const double dsx_a = da1_e(ex, la[0], lb[0], pa.exponent, 0);
                const double dsy_a = da1_e(ey, la[1], lb[1], pa.exponent, 0);
                const double dsz_a = da1_e(ez, la[2], lb[2], pa.exponent, 0);
                const double dsx_b = db1_e(ex, la[0], lb[0], pb.exponent, 0);
                const double dsy_b = db1_e(ey, la[1], lb[1], pb.exponent, 0);
                const double dsz_b = db1_e(ez, la[2], lb[2], pb.exponent, 0);

                const double tx = kin_1d_val(ex, la[0], lb[0], pb.exponent);
                const double ty = kin_1d_val(ey, la[1], lb[1], pb.exponent);
                const double tz = kin_1d_val(ez, la[2], lb[2], pb.exponent);
                const double dtx_a = da1_kin(ex, la[0], lb[0], pa.exponent, pb.exponent);
                const double dty_a = da1_kin(ey, la[1], lb[1], pa.exponent, pb.exponent);
                const double dtz_a = da1_kin(ez, la[2], lb[2], pa.exponent, pb.exponent);
                const double dtx_b = db1_kin(ex, la[0], lb[0], pb.exponent);
                const double dty_b = db1_kin(ey, la[1], lb[1], pb.exponent);
                const double dtz_b = db1_kin(ez, la[2], lb[2], pb.exponent);

                // First derivatives of S and T.
                if (q_is_zero) s0_c[cidx] = ov_pre * sx * sy * sz;
                s1_da_c[0u * nab_cart + cidx] = ov_pre * dsx_a * sy * sz;
                s1_da_c[1u * nab_cart + cidx] = ov_pre * sx * dsy_a * sz;
                s1_da_c[2u * nab_cart + cidx] = ov_pre * sx * sy * dsz_a;
                s1_db_c[0u * nab_cart + cidx] = ov_pre * dsx_b * sy * sz;
                s1_db_c[1u * nab_cart + cidx] = ov_pre * sx * dsy_b * sz;
                s1_db_c[2u * nab_cart + cidx] = ov_pre * sx * sy * dsz_b;

                t1_da_c[0u * nab_cart + cidx] =
                    ov_pre * (dtx_a * sy * sz + dsx_a * ty * sz + dsx_a * sy * tz);
                t1_da_c[1u * nab_cart + cidx] =
                    ov_pre * (tx * dsy_a * sz + sx * dty_a * sz + sx * dsy_a * tz);
                t1_da_c[2u * nab_cart + cidx] =
                    ov_pre * (tx * sy * dsz_a + sx * ty * dsz_a + sx * sy * dtz_a);
                t1_db_c[0u * nab_cart + cidx] =
                    ov_pre * (dtx_b * sy * sz + dsx_b * ty * sz + dsx_b * sy * tz);
                t1_db_c[1u * nab_cart + cidx] =
                    ov_pre * (tx * dsy_b * sz + sx * dty_b * sz + sx * dsy_b * tz);
                t1_db_c[2u * nab_cart + cidx] =
                    ov_pre * (tx * sy * dsz_b + sx * ty * dsz_b + sx * sy * dtz_b);

                // Second derivatives of S and T (translationally invariant 2-center: A, B only).
                const double s_aa_1d[3]{da2_e(ex, la[0], lb[0], pa.exponent, 0),
                                        da2_e(ey, la[1], lb[1], pa.exponent, 0),
                                        da2_e(ez, la[2], lb[2], pa.exponent, 0)};
                const double s_bb_1d[3]{db2_e(ex, la[0], lb[0], pb.exponent, 0),
                                        db2_e(ey, la[1], lb[1], pb.exponent, 0),
                                        db2_e(ez, la[2], lb[2], pb.exponent, 0)};
                const double s_ab_1d[3]{dab_e(ex, la[0], lb[0], pa.exponent, pb.exponent, 0),
                                        dab_e(ey, la[1], lb[1], pa.exponent, pb.exponent, 0),
                                        dab_e(ez, la[2], lb[2], pa.exponent, pb.exponent, 0)};
                const double t_aa_1d[3]{da2_kin(ex, la[0], lb[0], pa.exponent, pb.exponent),
                                        da2_kin(ey, la[1], lb[1], pa.exponent, pb.exponent),
                                        da2_kin(ez, la[2], lb[2], pa.exponent, pb.exponent)};
                const double t_bb_1d[3]{db2_kin(ex, la[0], lb[0], pb.exponent),
                                        db2_kin(ey, la[1], lb[1], pb.exponent),
                                        db2_kin(ez, la[2], lb[2], pb.exponent)};
                const double t_ab_1d[3]{dab_kin(ex, la[0], lb[0], pa.exponent, pb.exponent),
                                        dab_kin(ey, la[1], lb[1], pa.exponent, pb.exponent),
                                        dab_kin(ez, la[2], lb[2], pa.exponent, pb.exponent)};

                const double s0_1d[3]{sx, sy, sz};
                const double sa_1d[3]{dsx_a, dsy_a, dsz_a};
                const double sb_1d[3]{dsx_b, dsy_b, dsz_b};
                const double t0_1d[3]{tx, ty, tz};
                const double ta_1d[3]{dtx_a, dty_a, dtz_a};
                const double tb_1d[3]{dtx_b, dty_b, dtz_b};

                double saa[3][3]{}, sbb[3][3]{}, sab[3][3]{};
                double taa[3][3]{}, tbb[3][3]{}, tab[3][3]{};
                for (int a = 0; a < 3; ++a) {
                  for (int b = 0; b < 3; ++b) {
                    if (a == b) {
                      const int c1 = (a + 1) % 3, c2 = (a + 2) % 3;
                      saa[a][a] = ov_pre * s_aa_1d[a] * s0_1d[c1] * s0_1d[c2];
                      sbb[a][a] = ov_pre * s_bb_1d[a] * s0_1d[c1] * s0_1d[c2];
                      sab[a][a] = ov_pre * s_ab_1d[a] * s0_1d[c1] * s0_1d[c2];
                      taa[a][a] =
                          ov_pre * (t_aa_1d[a] * s0_1d[c1] * s0_1d[c2] +
                                    s_aa_1d[a] * (t0_1d[c1] * s0_1d[c2] + s0_1d[c1] * t0_1d[c2]));
                      tbb[a][a] =
                          ov_pre * (t_bb_1d[a] * s0_1d[c1] * s0_1d[c2] +
                                    s_bb_1d[a] * (t0_1d[c1] * s0_1d[c2] + s0_1d[c1] * t0_1d[c2]));
                      tab[a][a] =
                          ov_pre * (t_ab_1d[a] * s0_1d[c1] * s0_1d[c2] +
                                    s_ab_1d[a] * (t0_1d[c1] * s0_1d[c2] + s0_1d[c1] * t0_1d[c2]));
                    } else {
                      const int c = 3 - a - b;
                      saa[a][b] = ov_pre * sa_1d[a] * sa_1d[b] * s0_1d[c];
                      sbb[a][b] = ov_pre * sb_1d[a] * sb_1d[b] * s0_1d[c];
                      sab[a][b] = ov_pre * sa_1d[a] * sb_1d[b] * s0_1d[c];
                      taa[a][b] = ov_pre *
                                  (ta_1d[a] * sa_1d[b] * s0_1d[c] + sa_1d[a] * ta_1d[b] * s0_1d[c] +
                                   sa_1d[a] * sa_1d[b] * t0_1d[c]);
                      tbb[a][b] = ov_pre *
                                  (tb_1d[a] * sb_1d[b] * s0_1d[c] + sb_1d[a] * tb_1d[b] * s0_1d[c] +
                                   sb_1d[a] * sb_1d[b] * t0_1d[c]);
                      tab[a][b] = ov_pre *
                                  (ta_1d[a] * sb_1d[b] * s0_1d[c] + sa_1d[a] * tb_1d[b] * s0_1d[c] +
                                   sa_1d[a] * sb_1d[b] * t0_1d[c]);
                    }
                  }
                }

                const auto dw = d_wt[cidx];
                const auto ww = w_wt[cidx];
                const auto ph_b_neg = std::conj(ph_qb);
                for (int a = 0; a < 3; ++a) {
                  const std::size_t ma_a = 3u * sha.atom_index + static_cast<std::size_t>(a);
                  const std::size_t ma_b = 3u * shb.atom_index + static_cast<std::size_t>(a);
                  for (int b = 0; b < 3; ++b) {
                    const std::size_t mb_a = 3u * sha.atom_index + static_cast<std::size_t>(b);
                    const std::size_t mb_b = 3u * shb.atom_index + static_cast<std::size_t>(b);

                    out.phi_1e_q[ma_a * nmodes + mb_a] += dw * taa[a][b] - ww * saa[a][b];
                    out.phi_1e_q[ma_b * nmodes + mb_b] += dw * tbb[a][b] - ww * sbb[a][b];
                    out.phi_1e_q[ma_a * nmodes + mb_b] += (dw * tab[a][b] - ww * sab[a][b]) * ph_qb;
                    out.phi_1e_q[ma_b * nmodes + mb_a] +=
                        (dw * tab[b][a] - ww * sab[b][a]) * ph_b_neg;

                    phi_s2_d0[ma_a * nmodes + mb_a] += dw * saa[a][b];
                    phi_s2_d0[ma_b * nmodes + mb_b] += dw * sbb[a][b];
                    phi_s2_d0[ma_a * nmodes + mb_b] += dw * sab[a][b] * ph_qb;
                    phi_s2_d0[ma_b * nmodes + mb_a] += dw * sab[b][a] * ph_b_neg;
                  }
                }
              }
            }

            // Scatter S^(1) and T^(1) into s1_kq and h1_kq (bra A gets exp(+i k.T_B),
            // ket B gets exp(+i (k+q).T_B)).
            std::vector<std::complex<double>> scaled(nab_cart);
            for (std::size_t m = 0; m < nk; ++m) {
              if (q_is_zero) {
                for (std::size_t c = 0; c < nab_cart; ++c) scaled[c] = ph_k[m] * s0_c[c];
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, s0_k_bg[m]);
              }
              for (int a = 0; a < 3; ++a) {
                const std::size_t ma = 3u * sha.atom_index + static_cast<std::size_t>(a);
                const std::size_t mb = 3u * shb.atom_index + static_cast<std::size_t>(a);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * s1_da_c[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.s1_kq[ma][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_kpq[m] * s1_db_c[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.s1_kq[mb][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * t1_da_c[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[ma][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_kpq[m] * t1_db_c[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[mb][m]);
              }
            }

            // Precompute axis Hermite derivative tables for this primitive pair (ca, cb).
            std::vector<AxisHermiteDerivs> h_axis_x(na_cart * nb_cart);
            std::vector<AxisHermiteDerivs> h_axis_y(na_cart * nb_cart);
            std::vector<AxisHermiteDerivs> h_axis_z(na_cart * nb_cart);
            for (std::size_t ca = 0; ca < na_cart; ++ca) {
              const auto& la = sha.cart_components[ca];
              for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                const auto& lb = shb.cart_components[cb];
                const std::size_t cidx = ca * nb_cart + cb;
                h_axis_x[cidx] =
                    build_axis_hermite_derivs(ex, la[0], lb[0], pa.exponent, pb.exponent);
                h_axis_y[cidx] =
                    build_axis_hermite_derivs(ey, la[1], lb[1], pa.exponent, pb.exponent);
                h_axis_z[cidx] =
                    build_axis_hermite_derivs(ez, la[2], lb[2], pa.exponent, pb.exponent);
              }
            }

            // ---- 2b. Short-range nuclear attraction V_nuc^(1,SR) and Phi_Vnuc^(2,SR) ----
            for (std::size_t at_c = 0; at_c < nat; ++at_c) {
              const double zc = static_cast<double>(orbital_system.atoms[at_c].ionic_charge());
              if (zc == 0.0) continue;
              const double z_pre = nuc_pre * zc;
              std::array<double, 3> shift_c0{}, n_c0{};
              min_image_shift_b0(cell, orbital_system.atoms[at_c].position, p_center, shift_c0,
                                 n_c0);
              const std::array<double, 3> base_pc{
                  p_center[0] - (orbital_system.atoms[at_c].position[0] + shift_c0[0]),
                  p_center[1] - (orbital_system.atoms[at_c].position[1] + shift_c0[1]),
                  p_center[2] - (orbital_system.atoms[at_c].position[2] + shift_c0[2]),
              };

              std::vector<double> r_sum0(rsize_nuc, 0.0);
              std::vector<std::complex<double>> r_sumq(rsize_nuc, {0.0, 0.0});
              bool any_nuc = false;

              for (const auto& tr_c : nuc_trans) {
                if (tr_c.norm_squared > tr_n_break_sq) break;
                const double rx = base_pc[0] - tr_c.vector[0];
                const double ry = base_pc[1] - tr_c.vector[1];
                const double rz = base_pc[2] - tr_c.vector[2];
                if (rx * rx + ry * ry + rz * rz > pcut_n_sq) continue;
                if (!build_sr_coulomb_r(lmax_nuc, p, rx, ry, rz, eta, r_scratch, r0)) {
                  error = "periodic q-point DFPT nuclear SR moment failed";
                  return false;
                }
                double cqc = 1.0, sqc = 0.0;
                if (!q_is_zero) bloch_phase_from_shifts(q_frac, n_c0, tr_c.shift, cqc, sqc);
                const std::complex<double> ph_qc{cqc, sqc};
                for (std::size_t k = 0; k < rsize_nuc; ++k) {
                  r_sum0[k] += r0[k];
                  r_sumq[k] += ph_qc * r0[k];
                }
                any_nuc = true;
              }
              if (!any_nuc) continue;

              // Evaluate V_nuc^(1,SR):
              //   moving A: uses r_sum0 with exp(+i k.T_B)
              //   moving B: uses r_sum0 with exp(+i (k+q).T_B)
              //   moving C: -(dA + dB) using r_sumq with exp(+i k.T_B)
              std::vector<std::complex<double>> vn_da(3u * nab_cart, {0.0, 0.0});
              std::vector<std::complex<double>> vn_db(3u * nab_cart, {0.0, 0.0});
              std::vector<std::complex<double>> vn_dc(3u * nab_cart, {0.0, 0.0});
              for (std::size_t cidx = 0; cidx < nab_cart; ++cidx) {
                const auto& hx = h_axis_x[cidx];
                const auto& hy = h_axis_y[cidx];
                const auto& hz = h_axis_z[cidx];
                double v0_tmp = 0.0;
                double da0[3]{}, db0[3]{}, daa0[3][3]{}, dbb0[3][3]{}, dab0[3][3]{};
                eval_3d_r_derivs(hx, hy, hz, r_sum0.data(), rdim_nuc, v0_tmp, da0, db0, daa0, dbb0,
                                 dab0);
                for (int a = 0; a < 3; ++a) {
                  vn_da[static_cast<std::size_t>(a) * nab_cart + cidx] = z_pre * da0[a];
                  vn_db[static_cast<std::size_t>(a) * nab_cart + cidx] = z_pre * db0[a];
                }
                // Moving C: -(dA + dB) contracted against r_sumq.
                const std::complex<double> dca_x =
                    contract_r_xyz_c(hx.da.data(), hx.t1, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0,
                                     r_sumq.data(), rdim_nuc);
                const std::complex<double> dca_y =
                    contract_r_xyz_c(hx.e0.data(), hx.t0, hy.da.data(), hy.t1, hz.e0.data(), hz.t0,
                                     r_sumq.data(), rdim_nuc);
                const std::complex<double> dca_z =
                    contract_r_xyz_c(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.da.data(), hz.t1,
                                     r_sumq.data(), rdim_nuc);
                const std::complex<double> dcb_x =
                    contract_r_xyz_c(hx.db.data(), hx.t1, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0,
                                     r_sumq.data(), rdim_nuc);
                const std::complex<double> dcb_y =
                    contract_r_xyz_c(hx.e0.data(), hx.t0, hy.db.data(), hy.t1, hz.e0.data(), hz.t0,
                                     r_sumq.data(), rdim_nuc);
                const std::complex<double> dcb_z =
                    contract_r_xyz_c(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.db.data(), hz.t1,
                                     r_sumq.data(), rdim_nuc);
                vn_dc[0u * nab_cart + cidx] = -z_pre * (dca_x + dcb_x);
                vn_dc[1u * nab_cart + cidx] = -z_pre * (dca_y + dcb_y);
                vn_dc[2u * nab_cart + cidx] = -z_pre * (dca_z + dcb_z);

                // Second derivatives for Phi_Vnuc^(2,SR): need both r_sum0 (for AA, BB, CC, AB, BA)
                // and r_sumq (for AC, BC -> and CA, CB by conjugation of r_sumq!).
                const auto dw = d_wt[cidx] * z_pre;
                if (std::abs(dw) > 1.0e-18) {
                  // AA, BB, CC, AB, BA from r_sum0:
                  const auto ph_b_neg = std::conj(ph_qb);
                  for (int a = 0; a < 3; ++a) {
                    const std::size_t ma_a = 3u * sha.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_b = 3u * shb.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_c = 3u * at_c + static_cast<std::size_t>(a);
                    for (int b = 0; b < 3; ++b) {
                      const std::size_t mb_a = 3u * sha.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_b = 3u * shb.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_c = 3u * at_c + static_cast<std::size_t>(b);
                      const double v_aa = daa0[a][b];
                      const double v_bb = dbb0[a][b];
                      const double v_ab = dab0[a][b];
                      const double v_ba = dab0[b][a];
                      out.phi_1e_q[ma_a * nmodes + mb_a] += dw * v_aa;
                      out.phi_1e_q[ma_b * nmodes + mb_b] += dw * v_bb;
                      out.phi_1e_q[ma_c * nmodes + mb_c] += dw * (v_aa + v_ab + v_ba + v_bb);
                      out.phi_1e_q[ma_a * nmodes + mb_b] += dw * ph_qb * v_ab;
                      out.phi_1e_q[ma_b * nmodes + mb_a] += dw * ph_b_neg * v_ba;
                    }
                  }
                  // AC, BC (using r_sumq) and CA, CB (using conj(r_sumq)):
                  std::vector<double> rq_re(rsize_nuc), rq_im(rsize_nuc);
                  for (std::size_t k = 0; k < rsize_nuc; ++k) {
                    rq_re[k] = r_sumq[k].real();
                    rq_im[k] = r_sumq[k].imag();
                  }
                  double vt_r = 0.0, vt_i = 0.0;
                  double da_r[3]{}, db_r[3]{}, daa_r[3][3]{}, dbb_r[3][3]{}, dab_r[3][3]{};
                  double da_i[3]{}, db_i[3]{}, daa_i[3][3]{}, dbb_i[3][3]{}, dab_i[3][3]{};
                  eval_3d_r_derivs(hx, hy, hz, rq_re.data(), rdim_nuc, vt_r, da_r, db_r, daa_r,
                                   dbb_r, dab_r);
                  eval_3d_r_derivs(hx, hy, hz, rq_im.data(), rdim_nuc, vt_i, da_i, db_i, daa_i,
                                   dbb_i, dab_i);
                  for (int a = 0; a < 3; ++a) {
                    const std::size_t ma_a = 3u * sha.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_b = 3u * shb.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_c = 3u * at_c + static_cast<std::size_t>(a);
                    for (int b = 0; b < 3; ++b) {
                      const std::size_t mb_a = 3u * sha.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_b = 3u * shb.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_c = 3u * at_c + static_cast<std::size_t>(b);
                      const std::complex<double> v_aa_q{daa_r[a][b], daa_i[a][b]};
                      const std::complex<double> v_bb_q{dbb_r[a][b], dbb_i[a][b]};
                      const std::complex<double> v_ab_q{dab_r[a][b], dab_i[a][b]};
                      const std::complex<double> v_ba_q{dab_r[b][a], dab_i[b][a]};
                      // AC: -(AA + AB) with +q on C
                      out.phi_1e_q[ma_a * nmodes + mb_c] += dw * (-(v_aa_q + v_ab_q));
                      // BC: -(BA + BB) with -q on B and +q on C
                      out.phi_1e_q[ma_b * nmodes + mb_c] += dw * ph_b_neg * (-(v_ba_q + v_bb_q));
                      // CA: -(AA + BA) with -q on C -> conj of r_sumq
                      const std::complex<double> v_aa_nq{daa_r[a][b], -daa_i[a][b]};
                      const std::complex<double> v_bb_nq{dbb_r[a][b], -dbb_i[a][b]};
                      const std::complex<double> v_ab_nq{dab_r[a][b], -dab_i[a][b]};
                      const std::complex<double> v_ba_nq{dab_r[b][a], -dab_i[b][a]};
                      out.phi_1e_q[ma_c * nmodes + mb_a] += dw * (-(v_aa_nq + v_ba_nq));
                      // CB: -(AB + BB) with +q on B and -q on C
                      out.phi_1e_q[ma_c * nmodes + mb_b] += dw * ph_qb * (-(v_ab_nq + v_bb_nq));
                    }
                  }
                }
              }

              for (std::size_t m = 0; m < nk; ++m) {
                for (int a = 0; a < 3; ++a) {
                  const std::size_t ma = 3u * sha.atom_index + static_cast<std::size_t>(a);
                  const std::size_t mb = 3u * shb.atom_index + static_cast<std::size_t>(a);
                  const std::size_t mc = 3u * at_c + static_cast<std::size_t>(a);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_k[m] * vn_da[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[ma][m]);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_kpq[m] * vn_db[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[mb][m]);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_k[m] * vn_dc[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[mc][m]);
                }
              }
            }

            // ---- 2c. Short-range 3-center RS-GDF: B(k+q, k), b^(1), c0^T B^(1), c0^T b^(2) ----
            for (std::size_t sp = 0; sp < aux_shells.size(); ++sp) {
              const auto& shp = aux_shells[sp];
              const std::size_t np_cart = shp.cart_components.size();
              const unsigned lmax_3c = sha.l + shb.l + shp.l + 2u;
              const unsigned rdim_3c = lmax_3c + 1u;
              const std::size_t rsize_3c = static_cast<std::size_t>(rdim_3c) * rdim_3c * rdim_3c;
              const unsigned lmax_ab = sha.l + shb.l + 2u;
              const unsigned rdim_ab = lmax_ab + 1u;
              const std::size_t rsize_ab = static_cast<std::size_t>(rdim_ab) * rdim_ab * rdim_ab;

              std::array<double, 3> shift_c0{}, n_c0{};
              min_image_shift_b0(cell, shp.center, p_center, shift_c0, n_c0);
              const std::array<double, 3> base_pc{
                  p_center[0] - (shp.center[0] + shift_c0[0]),
                  p_center[1] - (shp.center[1] + shift_c0[1]),
                  p_center[2] - (shp.center[2] + shift_c0[2]),
              };

              // Accumulate contracted R tables over auxiliary primitives ip:
              //   r_aux_q[cp][ridx_ab] : for unperturbed B(k+q, k) and b^(1)_A, b^(1)_B
              //   r_aux_0[cp][ridx_ab] : for b^(1)_P (moving P has exp(0))
              //   r_c0_0[ridx_ab]      : c0_P-contracted at q=0 (moving A,B in c0 B^(1) and
              //   AA/BB/CC/AB/BA) r_c0_q[ridx_ab]      : c0_P-contracted with exp(+i q.T_P) (moving
              //   P in c0 B^(1) and AC/BC/CA/CB)
              std::vector<std::vector<std::complex<double>>> r_aux_q(
                  np_cart, std::vector<std::complex<double>>(rsize_ab, {0.0, 0.0}));
              std::vector<std::vector<double>> r_aux_0(np_cart, std::vector<double>(rsize_ab, 0.0));
              std::vector<double> r_c0_0(rsize_ab, 0.0);
              std::vector<std::complex<double>> r_c0_q(rsize_ab, {0.0, 0.0});
              bool any_sp = false;

              for (std::size_t ip = 0; ip < shp.primitives.size(); ++ip) {
                const double gp = shp.primitives[ip].exponent;
                const double cp_coeff = shp.primitives[ip].coefficient;
                const double rho = (p * gp) / (p + gp);
                const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
                const double pcut = search_erfc_cutoff(eff_w, tol, lmax_3c);
                const double pcut_sq = pcut * pcut;
                const double tr_c_break_sq = (pcut + half_diag) * (pcut + half_diag);
                const double pre =
                    cab * cp_coeff * (2.0 * std::pow(kPi, 2.5)) / (p * gp * std::sqrt(p + gp));
                const auto& ep = aux_hermites[sp][ip];

                std::vector<double> r_ip_0(rsize_3c, 0.0);
                std::vector<std::complex<double>> r_ip_q(rsize_3c, {0.0, 0.0});
                bool any_ip = false;
                for (const auto& tr_c : trans_3c) {
                  if (tr_c.norm_squared > tr_c_break_sq) break;
                  const double rx = base_pc[0] - tr_c.vector[0];
                  const double ry = base_pc[1] - tr_c.vector[1];
                  const double rz = base_pc[2] - tr_c.vector[2];
                  if (rx * rx + ry * ry + rz * rz > pcut_sq) continue;
                  if (!build_sr_coulomb_r(lmax_3c, rho, rx, ry, rz, omega, r_scratch, r0)) {
                    error = "periodic q-point DFPT 3c SR moment failed";
                    return false;
                  }
                  double cqc = 1.0, sqc = 0.0;
                  if (!q_is_zero) bloch_phase_from_shifts(q_frac, n_c0, tr_c.shift, cqc, sqc);
                  const std::complex<double> ph_qc{cqc, sqc};
                  for (std::size_t k = 0; k < rsize_3c; ++k) {
                    r_ip_0[k] += r0[k];
                    r_ip_q[k] += ph_qc * r0[k];
                  }
                  any_ip = true;
                }
                if (!any_ip) continue;
                any_sp = true;

                // Contract auxiliary Hermite coefficients E_P(l_P; gx, gy, gz) * (-1)^{gx+gy+gz}
                // into effective AB-only R tables [rsize_ab] for each Cartesian component cp_i.
                for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                  const auto& lc = shp.cart_components[cp_i];
                  const double c0_val = c0_cart[sp][cp_i];
                  auto* dst_q = r_aux_q[cp_i].data();
                  auto* dst_0 = r_aux_0[cp_i].data();
                  for (unsigned gx = 0; gx <= lc[0]; ++gx) {
                    const double egx = pre * ep.at(lc[0], 0, gx) * ((gx & 1u) ? -1.0 : 1.0);
                    if (egx == 0.0) continue;
                    for (unsigned gy = 0; gy <= lc[1]; ++gy) {
                      const double egy = egx * ep.at(lc[1], 0, gy) * ((gy & 1u) ? -1.0 : 1.0);
                      if (egy == 0.0) continue;
                      for (unsigned gz = 0; gz <= lc[2]; ++gz) {
                        const double w = egy * ep.at(lc[2], 0, gz) * ((gz & 1u) ? -1.0 : 1.0);
                        if (w == 0.0) continue;
                        for (unsigned tx = 0; tx <= lmax_ab; ++tx) {
                          for (unsigned ty = 0; ty <= lmax_ab - tx; ++ty) {
                            const std::size_t ab_off =
                                (static_cast<std::size_t>(tx) * rdim_ab + ty) * rdim_ab;
                            const std::size_t full_off =
                                (static_cast<std::size_t>(tx + gx) * rdim_3c + (ty + gy)) *
                                    rdim_3c +
                                gz;
                            for (unsigned tz = 0; tz <= lmax_ab - tx - ty; ++tz) {
                              const double v0 = w * r_ip_0[full_off + tz];
                              const auto vq = w * r_ip_q[full_off + tz];
                              dst_0[ab_off + tz] += v0;
                              dst_q[ab_off + tz] += vq;
                              if (c0_val != 0.0) {
                                r_c0_0[ab_off + tz] += c0_val * v0;
                                r_c0_q[ab_off + tz] += c0_val * vq;
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
              if (!any_sp) continue;

              // 1) Unperturbed B_{P, mu nu}^{SR}(k+q, k) and b^(1,SR)_b(q)_P per aux component
              // cp_i.
              std::vector<std::complex<double>> b_cart_sub(np_cart * nab_cart, {0.0, 0.0});
              std::vector<std::complex<double>> b1_da_p(3u * np_cart, {0.0, 0.0});
              std::vector<std::complex<double>> b1_db_p(3u * np_cart, {0.0, 0.0});
              std::vector<std::complex<double>> b1_dp_p(3u * np_cart, {0.0, 0.0});

              for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                const auto* rq = r_aux_q[cp_i].data();
                const auto* r0p = r_aux_0[cp_i].data();
                for (std::size_t cidx = 0; cidx < nab_cart; ++cidx) {
                  const auto& hx = h_axis_x[cidx];
                  const auto& hy = h_axis_y[cidx];
                  const auto& hz = h_axis_z[cidx];
                  // Unperturbed B^{SR}(k+q, k) has phase exp(+i k.T_B) * exp(+i q.T_P) -> rq!
                  b_cart_sub[cp_i * nab_cart + cidx] = contract_r_xyz_c(
                      hx.e0.data(), hx.t0, hy.e0.data(), hy.t0, hz.e0.data(), hz.t0, rq, rdim_ab);

                  // b^(1,SR)_b(q)_P has unperturbed phase exp(+i k.T_B) * exp(-i q.T_P):
                  //   moving A: exp(+i k.T_B) * exp(-i q.T_P) -> conj(rq)
                  //   moving B: exp(+i (k+q).T_B) * exp(-i q.T_P) -> ph_qb * conj(rq)
                  //   moving P: exp(+i k.T_B) * 1 -> r0p, and d_P = -(d_A + d_B)!
                  const auto dw = d_wt[cidx];
                  if (std::abs(dw) > 1.0e-18) {
                    const auto dax_q = contract_r_xyz_c(hx.da.data(), hx.t1, hy.e0.data(), hy.t0,
                                                        hz.e0.data(), hz.t0, rq, rdim_ab);
                    const auto day_q = contract_r_xyz_c(hx.e0.data(), hx.t0, hy.da.data(), hy.t1,
                                                        hz.e0.data(), hz.t0, rq, rdim_ab);
                    const auto daz_q = contract_r_xyz_c(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0,
                                                        hz.da.data(), hz.t1, rq, rdim_ab);
                    const auto dbx_q = contract_r_xyz_c(hx.db.data(), hx.t1, hy.e0.data(), hy.t0,
                                                        hz.e0.data(), hz.t0, rq, rdim_ab);
                    const auto dby_q = contract_r_xyz_c(hx.e0.data(), hx.t0, hy.db.data(), hy.t1,
                                                        hz.e0.data(), hz.t0, rq, rdim_ab);
                    const auto dbz_q = contract_r_xyz_c(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0,
                                                        hz.db.data(), hz.t1, rq, rdim_ab);
                    b1_da_p[0u * np_cart + cp_i] += dw * std::conj(dax_q);
                    b1_da_p[1u * np_cart + cp_i] += dw * std::conj(day_q);
                    b1_da_p[2u * np_cart + cp_i] += dw * std::conj(daz_q);
                    const auto dw_b = dw * ph_qb;
                    b1_db_p[0u * np_cart + cp_i] += dw_b * std::conj(dbx_q);
                    b1_db_p[1u * np_cart + cp_i] += dw_b * std::conj(dby_q);
                    b1_db_p[2u * np_cart + cp_i] += dw_b * std::conj(dbz_q);

                    const double dax_0 = contract_r_xyz(hx.da.data(), hx.t1, hy.e0.data(), hy.t0,
                                                        hz.e0.data(), hz.t0, r0p, rdim_ab);
                    const double day_0 = contract_r_xyz(hx.e0.data(), hx.t0, hy.da.data(), hy.t1,
                                                        hz.e0.data(), hz.t0, r0p, rdim_ab);
                    const double daz_0 = contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0,
                                                        hz.da.data(), hz.t1, r0p, rdim_ab);
                    const double dbx_0 = contract_r_xyz(hx.db.data(), hx.t1, hy.e0.data(), hy.t0,
                                                        hz.e0.data(), hz.t0, r0p, rdim_ab);
                    const double dby_0 = contract_r_xyz(hx.e0.data(), hx.t0, hy.db.data(), hy.t1,
                                                        hz.e0.data(), hz.t0, r0p, rdim_ab);
                    const double dbz_0 = contract_r_xyz(hx.e0.data(), hx.t0, hy.e0.data(), hy.t0,
                                                        hz.db.data(), hz.t1, r0p, rdim_ab);
                    b1_dp_p[0u * np_cart + cp_i] -= dw * (dax_0 + dbx_0);
                    b1_dp_p[1u * np_cart + cp_i] -= dw * (day_0 + dby_0);
                    b1_dp_p[2u * np_cart + cp_i] -= dw * (daz_0 + dbz_0);
                  }
                }
              }

              // Scatter B^{SR}(k+q, k) and b^(1,SR)(q)_P to AO basis.
              std::vector<std::complex<double>> b_ao_p(nab_cart);
              for (std::size_t ap = 0; ap < shp.ao_count; ++ap) {
                const std::size_t p_idx = shp.ao_begin + ap;
                std::fill(b_ao_p.begin(), b_ao_p.end(), std::complex<double>{0.0, 0.0});
                std::complex<double> gda[3]{}, gdb[3]{}, gdp[3]{};
                for (std::size_t cp_i = 0; cp_i < np_cart; ++cp_i) {
                  const double wp = shp.cart_to_ao[ap * np_cart + cp_i];
                  if (wp == 0.0) continue;
                  const auto* src = b_cart_sub.data() + cp_i * nab_cart;
                  for (std::size_t c = 0; c < nab_cart; ++c) b_ao_p[c] += wp * src[c];
                  for (int a = 0; a < 3; ++a) {
                    gda[a] += wp * b1_da_p[static_cast<std::size_t>(a) * np_cart + cp_i];
                    gdb[a] += wp * b1_db_p[static_cast<std::size_t>(a) * np_cart + cp_i];
                    gdp[a] += wp * b1_dp_p[static_cast<std::size_t>(a) * np_cart + cp_i];
                  }
                }
                for (int a = 0; a < 3; ++a) {
                  b1_q[3u * sha.atom_index + static_cast<std::size_t>(a)][p_idx] += gda[a];
                  b1_q[3u * shb.atom_index + static_cast<std::size_t>(a)][p_idx] += gdb[a];
                  b1_q[3u * shp.atom_index + static_cast<std::size_t>(a)][p_idx] += gdp[a];
                }
                for (std::size_t m = 0; m < nk; ++m) {
                  auto* dst_p = b_kq[m].data() + p_idx * nbf2;
                  for (std::size_t c = 0; c < nab_cart; ++c) scaled[c] = ph_k[m] * b_ao_p[c];
                  // Scatter into slice [nbf x nbf] of b_kq[m] for auxiliary function p_idx.
                  for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
                    const std::size_t mu = sha.ao_begin + aa;
                    for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                      const std::size_t nu = shb.ao_begin + ab;
                      std::complex<double> acc{0.0, 0.0};
                      for (std::size_t ca = 0; ca < na_cart; ++ca) {
                        const double wa = sha.cart_to_ao[aa * na_cart + ca];
                        if (wa == 0.0) continue;
                        for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                          const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                          if (w != 0.0) acc += w * scaled[ca * nb_cart + cb];
                        }
                      }
                      dst_p[mu * nbf + nu] += acc;
                    }
                  }
                }
              }

              // 2) c0^T B^(1,SR)(k+q, k) into j1_skel_kq and c0^T b^(2,SR)(q) into phi_df_skel_q.
              std::vector<std::complex<double>> j_da(3u * nab_cart, {0.0, 0.0});
              std::vector<std::complex<double>> j_db(3u * nab_cart, {0.0, 0.0});
              std::vector<std::complex<double>> j_dp(3u * nab_cart, {0.0, 0.0});
              std::vector<double> rc0q_re(rsize_ab), rc0q_im(rsize_ab);
              for (std::size_t k = 0; k < rsize_ab; ++k) {
                rc0q_re[k] = r_c0_q[k].real();
                rc0q_im[k] = r_c0_q[k].imag();
              }
              for (std::size_t cidx = 0; cidx < nab_cart; ++cidx) {
                const auto& hx = h_axis_x[cidx];
                const auto& hy = h_axis_y[cidx];
                const auto& hz = h_axis_z[cidx];
                double vt0 = 0.0;
                double da0[3]{}, db0[3]{}, daa0[3][3]{}, dbb0[3][3]{}, dab0[3][3]{};
                eval_3d_r_derivs(hx, hy, hz, r_c0_0.data(), rdim_ab, vt0, da0, db0, daa0, dbb0,
                                 dab0);
                double vtr = 0.0, vti = 0.0;
                double dar[3]{}, dbr[3]{}, daar[3][3]{}, dbbr[3][3]{}, dabr[3][3]{};
                double dai[3]{}, dbi[3]{}, daai[3][3]{}, dbbi[3][3]{}, dabi[3][3]{};
                eval_3d_r_derivs(hx, hy, hz, rc0q_re.data(), rdim_ab, vtr, dar, dbr, daar, dbbr,
                                 dabr);
                eval_3d_r_derivs(hx, hy, hz, rc0q_im.data(), rdim_ab, vti, dai, dbi, daai, dbbi,
                                 dabi);
                for (int a = 0; a < 3; ++a) {
                  j_da[static_cast<std::size_t>(a) * nab_cart + cidx] = da0[a];
                  j_db[static_cast<std::size_t>(a) * nab_cart + cidx] = db0[a];
                  j_dp[static_cast<std::size_t>(a) * nab_cart + cidx] =
                      -std::complex<double>{dar[a] + dbr[a], dai[a] + dbi[a]};
                }

                const auto dw = d_wt[cidx];
                if (std::abs(dw) > 1.0e-18) {
                  const auto ph_b_neg = std::conj(ph_qb);
                  for (int a = 0; a < 3; ++a) {
                    const std::size_t ma_a = 3u * sha.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_b = 3u * shb.atom_index + static_cast<std::size_t>(a);
                    const std::size_t ma_p = 3u * shp.atom_index + static_cast<std::size_t>(a);
                    for (int b = 0; b < 3; ++b) {
                      const std::size_t mb_a = 3u * sha.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_b = 3u * shb.atom_index + static_cast<std::size_t>(b);
                      const std::size_t mb_p = 3u * shp.atom_index + static_cast<std::size_t>(b);
                      const double v_aa = daa0[a][b];
                      const double v_bb = dbb0[a][b];
                      const double v_ab = dab0[a][b];
                      const double v_ba = dab0[b][a];
                      out.phi_df_skel_q[ma_a * nmodes + mb_a] += dw * v_aa;
                      out.phi_df_skel_q[ma_b * nmodes + mb_b] += dw * v_bb;
                      out.phi_df_skel_q[ma_p * nmodes + mb_p] += dw * (v_aa + v_ab + v_ba + v_bb);
                      out.phi_df_skel_q[ma_a * nmodes + mb_b] += dw * ph_qb * v_ab;
                      out.phi_df_skel_q[ma_b * nmodes + mb_a] += dw * ph_b_neg * v_ba;

                      const std::complex<double> v_aa_q{daar[a][b], daai[a][b]};
                      const std::complex<double> v_bb_q{dbbr[a][b], dbbi[a][b]};
                      const std::complex<double> v_ab_q{dabr[a][b], dabi[a][b]};
                      const std::complex<double> v_ba_q{dabr[b][a], dabi[b][a]};
                      out.phi_df_skel_q[ma_a * nmodes + mb_p] += dw * (-(v_aa_q + v_ab_q));
                      out.phi_df_skel_q[ma_b * nmodes + mb_p] +=
                          dw * ph_b_neg * (-(v_ba_q + v_bb_q));

                      const std::complex<double> v_aa_nq{daar[a][b], -daai[a][b]};
                      const std::complex<double> v_bb_nq{dbbr[a][b], -dbbi[a][b]};
                      const std::complex<double> v_ab_nq{dabr[a][b], -dabi[a][b]};
                      const std::complex<double> v_ba_nq{dabr[b][a], -dabi[b][a]};
                      out.phi_df_skel_q[ma_p * nmodes + mb_a] += dw * (-(v_aa_nq + v_ba_nq));
                      out.phi_df_skel_q[ma_p * nmodes + mb_b] +=
                          dw * ph_qb * (-(v_ab_nq + v_bb_nq));
                    }
                  }
                }
              }

              for (std::size_t m = 0; m < nk; ++m) {
                for (int a = 0; a < 3; ++a) {
                  const std::size_t ma = 3u * sha.atom_index + static_cast<std::size_t>(a);
                  const std::size_t mb = 3u * shb.atom_index + static_cast<std::size_t>(a);
                  const std::size_t mp = 3u * shp.atom_index + static_cast<std::size_t>(a);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_k[m] * j_da[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[ma][m]);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_kpq[m] * j_db[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[mb][m]);
                  for (std::size_t c = 0; c < nab_cart; ++c) {
                    scaled[c] = ph_k[m] * j_dp[static_cast<std::size_t>(a) * nab_cart + c];
                  }
                  scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[mp][m]);
                }
              }
            }

            // ---- 2d. Long-range reciprocal-space V_nuc^(LR) and RS-GDF B^(LR) ----
            // 2d-i: Unshifted G != 0 (moving A or B against unperturbed V_nuc0 & J0;
            //       and AA/BB/AB/BA second derivatives; and rho_el0(G) for CC & b^(1)_P).
            std::vector<std::complex<double>> lr_vn_da(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> lr_vn_db(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> lr_j_da(3u * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> lr_j_db(3u * nab_cart, {0.0, 0.0});

            for (std::size_t ig = 0; ig < ng0; ++ig) {
              const double g2 = gvecs_0[ig].norm_squared;
              const double g_decay = std::exp(-g2 * inv_4p);
              if (g_decay < 1.0e-18) continue;
              const auto& gv = gvecs_0[ig].vector;
              const double gp_dot = gv[0] * p_center[0] + gv[1] * p_center[1] + gv[2] * p_center[2];
              const std::complex<double> g_pref =
                  (ov_pre * g_decay) * std::complex<double>{std::cos(gp_dot), std::sin(gp_dot)};
              const auto vn_w = pot_nuc0_g[ig];
              const auto df_w = pot_df0_g[ig];
              const auto ph_b_neg = std::conj(ph_qb);

              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  const std::size_t cidx = ca * nb_cart + cb;

                  const auto fx = hermite_ft_1d_c(ex, la[0], lb[0], gv[0]);
                  const auto fy = hermite_ft_1d_c(ey, la[1], lb[1], gv[1]);
                  const auto fz = hermite_ft_1d_c(ez, la[2], lb[2], gv[2]);
                  const auto f0 = g_pref * fx * fy * fz;

                  const auto fxa = da1_ft(ex, la[0], lb[0], pa.exponent, gv[0]);
                  const auto fya = da1_ft(ey, la[1], lb[1], pa.exponent, gv[1]);
                  const auto fza = da1_ft(ez, la[2], lb[2], pa.exponent, gv[2]);
                  const auto fxb = db1_ft(ex, la[0], lb[0], pb.exponent, gv[0]);
                  const auto fyb = db1_ft(ey, la[1], lb[1], pb.exponent, gv[1]);
                  const auto fzb = db1_ft(ez, la[2], lb[2], pb.exponent, gv[2]);

                  const std::complex<double> f_da[3]{g_pref * fxa * fy * fz, g_pref * fx * fya * fz,
                                                     g_pref * fx * fy * fza};
                  const std::complex<double> f_db[3]{g_pref * fxb * fy * fz, g_pref * fx * fyb * fz,
                                                     g_pref * fx * fy * fzb};

                  for (int a = 0; a < 3; ++a) {
                    lr_vn_da[static_cast<std::size_t>(a) * nab_cart + cidx] += vn_w * f_da[a];
                    lr_vn_db[static_cast<std::size_t>(a) * nab_cart + cidx] += vn_w * f_db[a];
                    lr_j_da[static_cast<std::size_t>(a) * nab_cart + cidx] += df_w * f_da[a];
                    lr_j_db[static_cast<std::size_t>(a) * nab_cart + cidx] += df_w * f_db[a];
                  }

                  const auto dw = d_wt[cidx];
                  if (std::abs(dw) > 1.0e-18) {
                    rho_el0_g[ig] += dw * f0;

                    const std::complex<double> f_aa_1d[3]{
                        da2_ft(ex, la[0], lb[0], pa.exponent, gv[0]),
                        da2_ft(ey, la[1], lb[1], pa.exponent, gv[1]),
                        da2_ft(ez, la[2], lb[2], pa.exponent, gv[2])};
                    const std::complex<double> f_bb_1d[3]{
                        db2_ft(ex, la[0], lb[0], pb.exponent, gv[0]),
                        db2_ft(ey, la[1], lb[1], pb.exponent, gv[1]),
                        db2_ft(ez, la[2], lb[2], pb.exponent, gv[2])};
                    const std::complex<double> f_ab_1d[3]{
                        dab_ft(ex, la[0], lb[0], pa.exponent, pb.exponent, gv[0]),
                        dab_ft(ey, la[1], lb[1], pa.exponent, pb.exponent, gv[1]),
                        dab_ft(ez, la[2], lb[2], pa.exponent, pb.exponent, gv[2])};
                    const std::complex<double> f0_1d[3]{fx, fy, fz};
                    const std::complex<double> fa_1d[3]{fxa, fya, fza};
                    const std::complex<double> fb_1d[3]{fxb, fyb, fzb};

                    const auto dw_vn = dw * vn_w;
                    const auto dw_df = dw * df_w;
                    for (int a = 0; a < 3; ++a) {
                      const std::size_t ma_a = 3u * sha.atom_index + static_cast<std::size_t>(a);
                      const std::size_t ma_b = 3u * shb.atom_index + static_cast<std::size_t>(a);
                      for (int b = 0; b < 3; ++b) {
                        const std::size_t mb_a = 3u * sha.atom_index + static_cast<std::size_t>(b);
                        const std::size_t mb_b = 3u * shb.atom_index + static_cast<std::size_t>(b);
                        std::complex<double> faa{}, fbb{}, fab{}, fba{};
                        if (a == b) {
                          const int c1 = (a + 1) % 3, c2 = (a + 2) % 3;
                          faa = g_pref * f_aa_1d[a] * f0_1d[c1] * f0_1d[c2];
                          fbb = g_pref * f_bb_1d[a] * f0_1d[c1] * f0_1d[c2];
                          fab = g_pref * f_ab_1d[a] * f0_1d[c1] * f0_1d[c2];
                          fba = fab;
                        } else {
                          const int c = 3 - a - b;
                          faa = g_pref * fa_1d[a] * fa_1d[b] * f0_1d[c];
                          fbb = g_pref * fb_1d[a] * fb_1d[b] * f0_1d[c];
                          fab = g_pref * fa_1d[a] * fb_1d[b] * f0_1d[c];
                          fba = g_pref * fb_1d[a] * fa_1d[b] * f0_1d[c];
                        }
                        out.phi_1e_q[ma_a * nmodes + mb_a] += dw_vn * faa;
                        out.phi_1e_q[ma_b * nmodes + mb_b] += dw_vn * fbb;
                        out.phi_1e_q[ma_a * nmodes + mb_b] += dw_vn * ph_qb * fab;
                        out.phi_1e_q[ma_b * nmodes + mb_a] += dw_vn * ph_b_neg * fba;

                        out.phi_df_skel_q[ma_a * nmodes + mb_a] += dw_df * faa;
                        out.phi_df_skel_q[ma_b * nmodes + mb_b] += dw_df * fbb;
                        out.phi_df_skel_q[ma_a * nmodes + mb_b] += dw_df * ph_qb * fab;
                        out.phi_df_skel_q[ma_b * nmodes + mb_a] += dw_df * ph_b_neg * fba;
                      }
                    }
                  }
                }
              }
            }

            for (std::size_t m = 0; m < nk; ++m) {
              for (int a = 0; a < 3; ++a) {
                const std::size_t ma = 3u * sha.atom_index + static_cast<std::size_t>(a);
                const std::size_t mb = 3u * shb.atom_index + static_cast<std::size_t>(a);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * lr_vn_da[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[ma][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_kpq[m] * lr_vn_db[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[mb][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * lr_j_da[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[ma][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_kpq[m] * lr_j_db[static_cast<std::size_t>(a) * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[mb][m]);
              }
            }

            // 2d-ii: Shifted K = G + q != 0:
            //   - Unperturbed B^{LR}_{P, mu nu}(k+q, k) = sum_K wg_df(K) rho_{mu nu}(K)
            //   conj(chi_P(K))
            //   - Moving nucleus C in V_nuc^(1,LR)(k+q, k)
            //   - Moving aux P in c0^T B^(1,LR)(k+q, k)
            //   - rho_el1_q(mode, K) for b^(1,LR)(q) and cross-terms (A,C), (B,C), (C,A), (C,B)!
            std::vector<std::complex<double>> lr_vn_dc(nmodes * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> lr_j_dp(nmodes * nab_cart, {0.0, 0.0});
            std::vector<std::complex<double>> b_lr_cart(naux * nab_cart, {0.0, 0.0});

            for (std::size_t ig = 0; ig < ngq; ++ig) {
              const double k2 = gvecs_q[ig].norm_squared;
              const double g_decay = std::exp(-k2 * inv_4p);
              if (g_decay < 1.0e-18) continue;
              const auto& kv = gvecs_q[ig].vector;
              const double kp_dot = kv[0] * p_center[0] + kv[1] * p_center[1] + kv[2] * p_center[2];
              const std::complex<double> k_pref =
                  (ov_pre * g_decay) * std::complex<double>{std::cos(kp_dot), std::sin(kp_dot)};
              const double wdf = wg_df_q[ig];
              const auto ph_b_neg = std::conj(ph_qb);

              for (std::size_t ca = 0; ca < na_cart; ++ca) {
                const auto& la = sha.cart_components[ca];
                for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                  const auto& lb = shb.cart_components[cb];
                  const std::size_t cidx = ca * nb_cart + cb;

                  const auto fx = hermite_ft_1d_c(ex, la[0], lb[0], kv[0]);
                  const auto fy = hermite_ft_1d_c(ey, la[1], lb[1], kv[1]);
                  const auto fz = hermite_ft_1d_c(ez, la[2], lb[2], kv[2]);
                  const auto f0 = k_pref * fx * fy * fz;

                  // Unperturbed B^{LR}_{P, mu nu}(k+q, k):
                  if (wdf != 0.0) {
                    const auto wf0 = wdf * f0;
                    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
                      const std::complex<double> cp_conj{ft_auxq_re[p_i * ngq + ig],
                                                         -ft_auxq_im[p_i * ngq + ig]};
                      b_lr_cart[p_i * nab_cart + cidx] += wf0 * cp_conj;
                    }
                  }

                  // Moving nucleus C (-i K_a on nuc_w_atom_q[at][ig]) and aux P (-i K_a on
                  // conj(rho_aux_atom_q[at][ig])).
                  const std::complex<double> neg_i_f0{f0.imag(), -f0.real()};
                  for (std::size_t at = 0; at < nat; ++at) {
                    const auto vn_c = neg_i_f0 * nuc_w_atom_q[at][ig];
                    const auto df_p = (wdf * neg_i_f0) * std::conj(rho_aux_atom_q[at][ig]);
                    for (int a = 0; a < 3; ++a) {
                      const std::size_t mc = 3u * at + static_cast<std::size_t>(a);
                      lr_vn_dc[mc * nab_cart + cidx] += vn_c * kv[a];
                      lr_j_dp[mc * nab_cart + cidx] += df_p * kv[a];
                    }
                  }

                  // rho_el1_q(mode, K) = sum_k w_k D_{nu,mu}(k) [ d_A (exp(+i k.T_B)) + d_B
                  // (exp(+i(k-q).T_B)) ] Wait: check phase on B! For moving B with lambda_a^*
                  // (phase -q on B) contracted with K = G + q (which has +q on C), the (B, C) pair
                  // has exp(+i(k-q).T_B)! Check b^(1,LR)(q)_P (which moves A or B with +q and P
                  // with -q):
                  //   moving A: exp(+i k.T_B) * conj(int dA chi_A chi_B exp(+i K.r))?
                  //   Let's check directly: int (d_A chi_A^0 chi_B^{T_B}) exp(-i K.r) dr =
                  //   conj(f_da(K))! WAIT: let's store BOTH rho_el1_pos_q (for b^(1)_q: +q on A/B,
                  //   -q on K -> exp(-i K.r)) and verify! Since chi_A, chi_B are REAL, conj(int
                  //   f(r) exp(+i K.r)) = int f(r) exp(-i K.r)! Check phase on B for
                  //   rho_el1_neg_q(a, K) = sum D_{nu,mu} e^{i k.T_B} (dA + e^{-i q.T_B} dB) e^{+i
                  //   K.r}: Take complex conjugate and swap mu <-> nu (D_{nu,mu}^* = D_{mu,nu}) and
                  //   T_B -> -T_B: conj(rho_el1_neg_q(a, K)) = sum D_{mu,nu} e^{-i k.T_B} (dA +
                  //   e^{+i q.T_B} dB) e^{-i K.r} Shift B to 0 and A to -T_B: = sum D_{nu,mu} e^{+i
                  //   k.T_B} (dA + e^{+i q.T_B} dB) e^{-i K.r} WHICH IS IDENTICALLY the exact +q
                  //   electron density FT at -K needed for b^(1,LR)(q)_P!!
                  const auto dw = d_wt[cidx];
                  if (std::abs(dw) > 1.0e-18) {
                    const auto fxa = da1_ft(ex, la[0], lb[0], pa.exponent, kv[0]);
                    const auto fya = da1_ft(ey, la[1], lb[1], pa.exponent, kv[1]);
                    const auto fza = da1_ft(ez, la[2], lb[2], pa.exponent, kv[2]);
                    const auto fxb = db1_ft(ex, la[0], lb[0], pb.exponent, kv[0]);
                    const auto fyb = db1_ft(ey, la[1], lb[1], pb.exponent, kv[1]);
                    const auto fzb = db1_ft(ez, la[2], lb[2], pb.exponent, kv[2]);

                    const std::complex<double> f_da[3]{
                        k_pref * fxa * fy * fz, k_pref * fx * fya * fz, k_pref * fx * fy * fza};
                    const std::complex<double> f_db[3]{
                        k_pref * fxb * fy * fz, k_pref * fx * fyb * fz, k_pref * fx * fy * fzb};
                    const auto dw_b = dw * ph_b_neg;
                    for (int a = 0; a < 3; ++a) {
                      rho_el1_q[3u * sha.atom_index + static_cast<std::size_t>(a)][ig] +=
                          dw * f_da[a];
                      rho_el1_q[3u * shb.atom_index + static_cast<std::size_t>(a)][ig] +=
                          dw_b * f_db[a];
                    }
                  }
                }
              }
            }

            // Scatter B^{LR}(k+q, k), V_nuc^(1,LR)_C, and J_skel^(1,LR)_P.
            for (std::size_t m = 0; m < nk; ++m) {
              for (std::size_t p_i = 0; p_i < naux; ++p_i) {
                auto* dst_p = b_kq[m].data() + p_i * nbf2;
                const auto* src = b_lr_cart.data() + p_i * nab_cart;
                for (std::size_t c = 0; c < nab_cart; ++c) scaled[c] = ph_k[m] * src[c];
                for (std::size_t aa = 0; aa < sha.ao_count; ++aa) {
                  const std::size_t mu = sha.ao_begin + aa;
                  for (std::size_t ab = 0; ab < shb.ao_count; ++ab) {
                    const std::size_t nu = shb.ao_begin + ab;
                    std::complex<double> acc{0.0, 0.0};
                    for (std::size_t ca = 0; ca < na_cart; ++ca) {
                      const double wa = sha.cart_to_ao[aa * na_cart + ca];
                      if (wa == 0.0) continue;
                      for (std::size_t cb = 0; cb < nb_cart; ++cb) {
                        const double w = wa * shb.cart_to_ao[ab * nb_cart + cb];
                        if (w != 0.0) acc += w * scaled[ca * nb_cart + cb];
                      }
                    }
                    dst_p[mu * nbf + nu] += acc;
                  }
                }
              }
              for (std::size_t mode = 0; mode < nmodes; ++mode) {
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * lr_vn_dc[mode * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.h1_kq[mode][m]);
                for (std::size_t c = 0; c < nab_cart; ++c) {
                  scaled[c] = ph_k[m] * lr_j_dp[mode * nab_cart + c];
                }
                scatter_cart_to_ao_c(sha, shb, scaled.data(), nbf, out.j1_skel_kq[mode][m]);
              }
            }
          }
        }
      }
    }
  }

  // ---- Finish LR reciprocal-space contractions for b^(1), Phi_1e (CC, AC/BC/CA/CB), Phi_DF ----
  // 1) G != 0: on-site (C, C) in V_nuc and (P, P) in c0^T b^(2), plus moving P in b^(1,LR)(q)_P.
  for (std::size_t ig = 0; ig < ng0; ++ig) {
    const double g2 = gvecs_0[ig].norm_squared;
    if (g2 < 1.0e-24) continue;
    const auto& gv = gvecs_0[ig].vector;
    const double wn = -(4.0 * kPi / vol) * std::exp(-g2 * inv_4eta2) / g2;
    const double wd = (4.0 * kPi / vol) * std::exp(-g2 * inv_4w2) / g2;
    const auto r_el = rho_el0_g[ig];

    // On-site nuclear (C, C): d^2/dR_C^2 exp(-i G.R_C) = -G_a G_b exp(-i G.R_C).
    for (std::size_t at = 0; at < nat; ++at) {
      const double z = static_cast<double>(orbital_system.atoms[at].ionic_charge());
      if (z == 0.0) continue;
      const double gr = gv[0] * orbital_system.atoms[at].position[0] +
                        gv[1] * orbital_system.atoms[at].position[1] +
                        gv[2] * orbital_system.atoms[at].position[2];
      const auto z_exp = z * std::complex<double>{std::cos(gr), -std::sin(gr)};
      const auto prod = -(wn * r_el * z_exp);
      for (int a = 0; a < 3; ++a) {
        const std::size_t ma = 3u * at + static_cast<std::size_t>(a);
        for (int b = 0; b < 3; ++b) {
          out.phi_1e_q[ma * nmodes + (3u * at + static_cast<std::size_t>(b))] +=
              prod * gv[a] * gv[b];
        }
      }
    }

    // Auxiliary P:
    //   - Moving P in b^(1,LR)(q)_P: (+i G_a) * wg_df(G) * chi_P(G) * conj(rho_el0(G))
    //   - On-site (P, P) in c0^T b^(2,LR): (-G_a G_b) * wg_df(G) * c0_P * conj(chi_P(G)) *
    //   rho_el0(G).
    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
      const std::complex<double> cp{ft_aux0_re[p_i * ng0 + ig], ft_aux0_im[p_i * ng0 + ig]};
      const std::size_t at = aux_atom[p_i];
      const auto term_b1 = (wd * cp) * std::conj(r_el);
      const std::complex<double> pos_i_b1{-term_b1.imag(), term_b1.real()};
      for (int a = 0; a < 3; ++a) {
        b1_q[3u * at + static_cast<std::size_t>(a)][p_i] += pos_i_b1 * gv[a];
      }
      const double c0p = fitted_coeffs_q0[p_i];
      if (c0p != 0.0) {
        const auto prod = -(wd * c0p) * std::conj(cp) * r_el;
        for (int a = 0; a < 3; ++a) {
          const std::size_t ma = 3u * at + static_cast<std::size_t>(a);
          for (int b = 0; b < 3; ++b) {
            out.phi_df_skel_q[ma * nmodes + (3u * at + static_cast<std::size_t>(b))] +=
                prod * gv[a] * gv[b];
          }
        }
      }
    }
  }

  // 2) K = G + q != 0:
  //   - Moving A/B in b^(1,LR)(q)_P = sum_K wg_df(K) * chi_P(K) * conj(rho_el1_q[mode][K])
  //   - Cross-terms (A/B, C) and (C, A/B) in Phi_1e and Phi_DF!
  for (std::size_t ig = 0; ig < ngq; ++ig) {
    const double k2 = gvecs_q[ig].norm_squared;
    if (k2 < 1.0e-24) continue;
    const auto& kv = gvecs_q[ig].vector;
    const double wdf = wg_df_q[ig];

    for (std::size_t mode = 0; mode < nmodes; ++mode) {
      const auto r1 = rho_el1_q[mode][ig];
      if (r1 == std::complex<double>{0.0, 0.0}) continue;
      // b^(1,LR)(q)_P from moving A or B:
      const auto wr1_conj = wdf * std::conj(r1);
      for (std::size_t p_i = 0; p_i < naux; ++p_i) {
        const std::complex<double> cp{ft_auxq_re[p_i * ngq + ig], ft_auxq_im[p_i * ngq + ig]};
        b1_q[mode][p_i] += cp * wr1_conj;
      }

      // Cross-terms (mode_a in {A,B}, mode_b in C/P) and Hermitian conjugate (mode_b, mode_a):
      const std::complex<double> neg_i_r1{r1.imag(), -r1.real()};
      for (std::size_t at = 0; at < nat; ++at) {
        const auto vn_term = neg_i_r1 * nuc_w_atom_q[at][ig];
        const auto df_term = (wdf * neg_i_r1) * std::conj(rho_aux_atom_q[at][ig]);
        for (int b = 0; b < 3; ++b) {
          const std::size_t mc = 3u * at + static_cast<std::size_t>(b);
          const auto v_ab = vn_term * kv[b];
          const auto d_ab = df_term * kv[b];
          out.phi_1e_q[mode * nmodes + mc] += v_ab;
          out.phi_1e_q[mc * nmodes + mode] += std::conj(v_ab);
          out.phi_df_skel_q[mode * nmodes + mc] += d_ab;
          out.phi_df_skel_q[mc * nmodes + mode] += std::conj(d_ab);
        }
      }
    }
  }

  // Add G = 0 neutralizing background terms to H_core^(1), J_skel^(1), Phi_1e, Phi_DF,
  // and at q = 0 also to B(k, k) and b^(1)(q=0)_P so RS-GDF response matches PeriodicRsGdfKPoints.
  if (q_is_zero) {
    for (std::size_t m = 0; m < nk; ++m) {
      const auto* s0m = s0_k_bg[m].data();
      for (std::size_t p_i = 0; p_i < naux; ++p_i) {
        const double pref = bg_df_2c * aux_monopoles[p_i];
        if (pref == 0.0) continue;
        auto* dst_p = b_kq[m].data() + p_i * nbf2;
        for (std::size_t idx = 0; idx < nbf2; ++idx) {
          dst_p[idx] += pref * s0m[idx];
        }
      }
    }
    for (std::size_t mode = 0; mode < nmodes; ++mode) {
      std::complex<double> tr_d0_s1{0.0, 0.0};
      for (std::size_t m = 0; m < nk; ++m) {
        const double wk = kpoints[m].weight;
        const auto* dm = densities_k[m].data();
        const auto* s1m = out.s1_kq[mode][m].data();
        std::complex<double> loc{0.0, 0.0};
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu < nbf; ++nu) {
            loc += dm[nu * nbf + mu] * s1m[mu * nbf + nu];
          }
        }
        tr_d0_s1 += wk * loc;
      }
      for (std::size_t p_i = 0; p_i < naux; ++p_i) {
        b1_q[mode][p_i] += (bg_df_2c * aux_monopoles[p_i]) * tr_d0_s1;
      }
    }
  }
  for (std::size_t mode = 0; mode < nmodes; ++mode) {
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t idx = 0; idx < nbf2; ++idx) {
        out.h1_kq[mode][m][idx] += bg_nuc * out.s1_kq[mode][m][idx];
        out.j1_skel_kq[mode][m][idx] += bg_df * out.s1_kq[mode][m][idx];
      }
    }
  }
  for (std::size_t idx = 0; idx < nmodes * nmodes; ++idx) {
    out.phi_1e_q[idx] += bg_nuc * phi_s2_d0[idx];
    out.phi_df_skel_q[idx] += bg_df * phi_s2_d0[idx];
  }

  // ============================================================================
  // PART 3: Half-transform L(k_m + q, k_m), solve c^(1)(q), finish J_skel^(1) & Phi_DF
  // ============================================================================
  out.q_gdf.l_kq.assign(nk, std::vector<std::complex<double>>(rank * nbf2, {0.0, 0.0}));
  for (std::size_t m = 0; m < nk; ++m) {
    // L_{r, mu nu} = sum_P V_{P, r}(q) * B_{P, mu nu}(k_m + q, k_m).
    // Wait: verify! We proved earlier:
    //   delta J = sum_{P, Q} B_P (V V^H)_{P, Q} delta b_Q
    //   with delta b_Q = sum_k w_k sum_{lam, sig} delta D_{lam, sig} conj(B_{Q, lam sig}).
    //   Let L_{r, mu nu} = sum_P V_{P, r} B_{P, mu nu} -> NO! Check V^H vs V^T:
    //   sum_Q V_{Q, r}^* B_{Q, lam sig}^* = (sum_Q V_{Q, r} B_{Q, lam sig})^* = L_{r, lam sig}^*!
    //   YES! L_{r, mu nu} = sum_P V_{P, r} B_{P, mu nu}!
    auto* lm = out.q_gdf.l_kq[m].data();
    const auto* bm = b_kq[m].data();
    for (std::size_t r = 0; r < rank; ++r) {
      auto* lr = lm + r * nbf2;
      for (std::size_t p_i = 0; p_i < naux; ++p_i) {
        const auto vpr = out.q_gdf.v_scaled[p_i * rank + r];
        if (vpr == std::complex<double>{0.0, 0.0}) continue;
        const auto* bp = bm + p_i * nbf2;
        for (std::size_t idx = 0; idx < nbf2; ++idx) {
          lr[idx] += vpr * bp[idx];
        }
      }
    }
  }

  // Compute y_b = V(q)^H (b^(1)_b(q) - M^(1)_b(q) c0) [rank] and c^(1)_b(q) = V(q) y_b [naux].
  // Note: (c^(1)_a)^H M(q) c^(1)_b == y_a^H y_b!
  std::vector<std::vector<std::complex<double>>> y_q(
      nmodes, std::vector<std::complex<double>>(rank, {0.0, 0.0}));
  for (std::size_t mode = 0; mode < nmodes; ++mode) {
    std::vector<std::complex<double>> rhs(naux, {0.0, 0.0});
    for (std::size_t p_i = 0; p_i < naux; ++p_i) {
      rhs[p_i] = b1_q[mode][p_i] - m1_c0[mode][p_i];
    }
    for (std::size_t r = 0; r < rank; ++r) {
      std::complex<double> acc{0.0, 0.0};
      for (std::size_t p_i = 0; p_i < naux; ++p_i) {
        acc += std::conj(out.q_gdf.v_scaled[p_i * rank + r]) * rhs[p_i];
      }
      y_q[mode][r] = acc;
    }
    // Add sum_P c^(1)_{mode, P} B_P(k_m + q, k_m) = sum_r y_{mode, r} L_r(k_m + q, k_m)
    // directly into j1_skel_kq[mode][m]!
    for (std::size_t m = 0; m < nk; ++m) {
      auto* jm = out.j1_skel_kq[mode][m].data();
      const auto* lm = out.q_gdf.l_kq[m].data();
      for (std::size_t r = 0; r < rank; ++r) {
        const auto yr = y_q[mode][r];
        if (yr == std::complex<double>{0.0, 0.0}) continue;
        const auto* lr = lm + r * nbf2;
        for (std::size_t idx = 0; idx < nbf2; ++idx) {
          jm[idx] += yr * lr[idx];
        }
      }
    }
  }

  // Finalize Dunlap variational 2nd derivative:
  //   Phi^(DF,skel)_{a,b}(q) = c0^T b^(2)_{a,b}(q) - 0.5 c0^T M^(2)_{a,b}(q) c0 + y_a^H y_b.
  for (std::size_t ma = 0; ma < nmodes; ++ma) {
    for (std::size_t mb = 0; mb < nmodes; ++mb) {
      std::complex<double> c1_term{0.0, 0.0};
      for (std::size_t r = 0; r < rank; ++r) {
        c1_term += std::conj(y_q[ma][r]) * y_q[mb][r];
      }
      out.phi_df_skel_q[ma * nmodes + mb] += -0.5 * c0_m2_c0[ma * nmodes + mb] + c1_term;
    }
  }

  symmetrize_hermitian_inplace(out.phi_1e_q, nmodes);
  symmetrize_hermitian_inplace(out.phi_df_skel_q, nmodes);
  return true;
}

}  // namespace generativeqc::integrals
