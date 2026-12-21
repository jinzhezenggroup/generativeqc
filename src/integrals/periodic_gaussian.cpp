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

#include "integrals/range_moments.hpp"
#include "integrals/s_integrals_internal.hpp"
#include "molecule/basis.hpp"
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

/** Build McMurchie-Davidson short-range Coulomb auxiliary tensor R^0_{t,u,v}
 * for t+u+v <= Lmax using positive-interval short-range radial moments
 * F_n^{SR}(T, rho, omega). Indexing: (t * dim + u) * dim + v with dim = Lmax+1.
 * Uses caller-owned scratch vector to avoid inner-loop heap allocations. */
bool build_sr_coulomb_r(unsigned lmax, double rho, double rx, double ry, double rz, double omega,
                        std::vector<double>& scratch, std::vector<double>& r0_out) {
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
  scratch.assign(total_size, 0.0);
  auto idx = [dim, stride_n](unsigned n, unsigned t, unsigned u, unsigned v) -> std::size_t {
    return static_cast<std::size_t>(n) * stride_n + (static_cast<std::size_t>(t) * dim + u) * dim +
           v;
  };

  double neg2rho_pow = 1.0;
  for (unsigned n = 0; n <= lmax; ++n) {
    scratch[idx(n, 0, 0, 0)] = neg2rho_pow * moments[n];
    neg2rho_pow *= -2.0 * rho;
  }

  for (unsigned total = 1; total <= lmax; ++total) {
    for (unsigned n = 0; n <= lmax - total; ++n) {
      for (unsigned t = 0; t <= total; ++t) {
        for (unsigned u = 0; u <= total - t; ++u) {
          const unsigned v = total - t - u;
          double val = 0.0;
          if (t > 0) {
            val = rx * scratch[idx(n + 1u, t - 1u, u, v)];
            if (t > 1) val += static_cast<double>(t - 1u) * scratch[idx(n + 1u, t - 2u, u, v)];
          } else if (u > 0) {
            val = ry * scratch[idx(n + 1u, 0, u - 1u, v)];
            if (u > 1) val += static_cast<double>(u - 1u) * scratch[idx(n + 1u, 0, u - 2u, v)];
          } else {
            val = rz * scratch[idx(n + 1u, 0, 0, v - 1u)];
            if (v > 1) val += static_cast<double>(v - 1u) * scratch[idx(n + 1u, 0, 0, v - 2u)];
          }
          scratch[idx(n, t, u, v)] = val;
        }
      }
    }
  }

  r0_out.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(stride_n));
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

  for (std::size_t si = 0; si < shells.size(); ++si) {
    const auto& sha = shells[si];
    const std::size_t na_cart = sha.cart_components.size();
    for (std::size_t sj = 0; sj <= si; ++sj) {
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
      // Verify: P = (alpha A + beta (B + shift_b0 + T)) / p has identical phase
      // modulo 2*pi when shifted by integer lattice vectors.
      const double pair_alpha_eff =
          (sha.min_exponent * shb.min_exponent) / (sha.min_exponent + shb.min_exponent);
      const double pair_rcut_sq = log_tol / std::max(pair_alpha_eff, 1.0e-8);

      std::vector<double> cart_re(cart_block * ng, 0.0);
      std::vector<double> cart_im(cart_block * ng, 0.0);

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

      // Project Cartesian block to public AOs and accumulate into packed (mu >= nu).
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
    max_z = std::max(max_z, std::abs(z));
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
    max_z = std::max(max_z, std::abs(z));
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
  const std::size_t metric_bytes = 2u * naux * naux * sizeof(double);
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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

  std::atomic<bool> failed_3c{false};
  std::mutex err_mutex;
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), orb_shell_pairs.size()));
  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nthreads) {
    std::vector<double> local_scratch;
    std::vector<double> local_r0;
    std::vector<double> r_sum;
    std::vector<double> r_aux;
    std::vector<double> sub_cart;
    std::vector<double> cart_3c;
    // Per-(sp, ip) hoisted cutoffs for current (p = pa + pb).
    std::vector<double> pcut_sq_cache;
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
  out.retained_bytes = (out.three_center_packed.size() + out.three_center_fit.size() +
                        out.metric.size() + out.metric_inverse.size()) *
                       sizeof(double);

  return true;
}

}  // namespace generativeqc::integrals
