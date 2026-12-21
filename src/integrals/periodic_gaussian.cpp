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

/** Compute minimum-image lattice shift shift_b0 = n_b0 * L such that
 * shb.center + shift_b0 is the nearest periodic image of shb to sha. */
inline void min_image_shift_b0(const core::PeriodicCell& cell,
                               const std::array<double, 3>& b_center,
                               const std::array<double, 3>& a_center,
                               std::array<double, 3>& shift_b0,
                               std::array<std::int32_t, 3>& n_b0) noexcept {
  const std::array<double, 3> diff{b_center[0] - a_center[0], b_center[1] - a_center[1],
                                   b_center[2] - a_center[2]};
  const auto f_ba = cell.cartesian_to_fractional(diff);
  n_b0 = {
      -static_cast<std::int32_t>(std::round(f_ba[0])),
      -static_cast<std::int32_t>(std::round(f_ba[1])),
      -static_cast<std::int32_t>(std::round(f_ba[2])),
  };
  shift_b0 = cell.fractional_to_cartesian(
      {static_cast<double>(n_b0[0]), static_cast<double>(n_b0[1]), static_cast<double>(n_b0[2])});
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
      std::array<std::int32_t, 3> n_b0{};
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

        const double n0 = static_cast<double>(n_b0[0] + tr.shift[0]);
        const double n1 = static_cast<double>(n_b0[1] + tr.shift[1]);
        const double n2 = static_cast<double>(n_b0[2] + tr.shift[2]);
        for (std::size_t m = 0; m < nk; ++m) {
          const auto& kf = kpoints[m].fractional;
          const double theta = 2.0 * kPi * (kf[0] * n0 + kf[1] * n1 + kf[2] * n2);
          cos_k[m] = std::cos(theta);
          sin_k[m] = std::sin(theta);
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
    max_z = std::max(max_z, std::abs(z));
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
                                             const std::array<std::int32_t, 3>& n_true,
                                             const std::vector<double>& cart_re_k,
                                             const std::vector<double>& cart_im_k,
                                             std::size_t nblock, std::vector<double>& cart_out) {
  cart_out.assign(nblock, 0.0);
  const double n0 = static_cast<double>(n_true[0]);
  const double n1 = static_cast<double>(n_true[1]);
  const double n2 = static_cast<double>(n_true[2]);
  const std::size_t nk = kpoints.size();
  for (std::size_t m = 0; m < nk; ++m) {
    const auto& kf = kpoints[m].fractional;
    const double theta = 2.0 * kPi * (kf[0] * n0 + kf[1] * n1 + kf[2] * n2);
    const double ck = std::cos(theta);
    const double sk = std::sin(theta);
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

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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
      std::array<std::int32_t, 3> n_b0{};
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
          const std::array<std::int32_t, 3> n_true{n_b0[0] + tr.shift[0], n_b0[1] + tr.shift[1],
                                                   n_b0[2] + tr.shift[2]};
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_true, d_cart_re_k, d_cart_im_k,
                                           na_cart * nb_cart, d_cart);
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
    max_z = std::max(max_z, std::abs(z));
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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
      std::array<std::int32_t, 3> n_b0{};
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
          const std::array<std::int32_t, 3> n_true{n_b0[0] + tr.shift[0], n_b0[1] + tr.shift[1],
                                                   n_b0[2] + tr.shift[2]};
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_true, d_cart_re_k, d_cart_im_k,
                                           na_cart * nb_cart, d_cart);
          eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_true, sw_cart_re_k, sw_cart_im_k,
                                           na_cart * nb_cart, sw_cart);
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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
  const unsigned nthreads_3c =
      static_cast<unsigned>(std::min<std::size_t>(std::min(hw, 32u), tasks_3c.size()));
  std::vector<std::vector<double>> tls_g3;
  if (need_grad) tls_g3.assign(nthreads_3c, std::vector<double>(3u * nat, 0.0));
  std::vector<std::array<double, 9>> tls_s3(nthreads_3c, std::array<double, 9>{});
  std::vector<double> tls_tr_ds(nthreads_3c, 0.0);
  const double bg_d_scale = bg_prefactor * total_aux_charge;

  detail::run_df_host_parallel_workers(nthreads_3c, [&](unsigned tid, unsigned nt) {
    double* lg = need_grad ? tls_g3[tid].data() : nullptr;
    auto& ls = tls_s3[tid];
    double& l_tr_ds = tls_tr_ds[tid];
    std::vector<double> d_cart, d_cart_re_k, d_cart_im_k, r_scratch, r0, r_sum;
    std::vector<double> r_vec_sum[3];
    std::vector<double> pcut_sq_cache, tr_c_break_sq_cache, pre_factor_cache;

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

    for (std::size_t idx = tid; idx < tasks_3c.size(); idx += nt) {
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
      std::array<std::int32_t, 3> n_b0{};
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
              const double gp = shp.primitives[ip].exponent;
              const double cp = shp.primitives[ip].coefficient;
              const double rho = (p * gp) / (p + gp);
              const double eff_w = 1.0 / std::sqrt(1.0 / (omega * omega) + 1.0 / rho);
              const double pcut = search_erfc_cutoff(eff_w, tol, sha.l + shb.l + shp.l + 1u);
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
            if (k_density != nullptr) {
              const std::array<std::int32_t, 3> n_true{
                  n_b0[0] + tr_b.shift[0], n_b0[1] + tr_b.shift[1], n_b0[2] + tr_b.shift[2]};
              eval_kpoint_cart_block_for_shift(*k_density->kpoints, n_true, d_cart_re_k,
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
                const double gp = shp.primitives[ip].exponent;
                const double rho = (p * gp) / (p + gp);
                const double pcut_sq = pcut_sq_cache[base_off + ip];
                const double tr_c_break_sq = tr_c_break_sq_cache[base_off + ip];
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
                  if (!build_sr_coulomb_r(lmax, rho, rx, ry, rz, omega, r_scratch, r0)) {
                    std::lock_guard<std::mutex> lk(err_mutex_df);
                    error =
                        "short-range 3-center Coulomb moment failed in periodic RS-GDF gradient";
                    failed_df.store(true, std::memory_order_relaxed);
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
    max_z = std::max(max_z, std::abs(z));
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
      std::array<std::int32_t, 3> n_b0{};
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

        const double n0 = static_cast<double>(n_b0[0] + tr.shift[0]);
        const double n1 = static_cast<double>(n_b0[1] + tr.shift[1]);
        const double n2 = static_cast<double>(n_b0[2] + tr.shift[2]);
        for (std::size_t m = 0; m < nk; ++m) {
          const auto& kf = kpoints[m].fractional;
          const double theta = 2.0 * kPi * (kf[0] * n0 + kf[1] * n1 + kf[2] * n2);
          cos_k[m] = std::cos(theta);
          sin_k[m] = std::sin(theta);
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
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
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
      std::array<std::int32_t, 3> n_b0{};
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

            const double n0 = static_cast<double>(n_b0[0] + tr_b.shift[0]);
            const double n1 = static_cast<double>(n_b0[1] + tr_b.shift[1]);
            const double n2 = static_cast<double>(n_b0[2] + tr_b.shift[2]);
            for (std::size_t m = 0; m < nk; ++m) {
              const auto& kf = kpoints[m].fractional;
              const double theta = 2.0 * kPi * (kf[0] * n0 + kf[1] * n1 + kf[2] * n2);
              cos_k[m] = std::cos(theta);
              sin_k[m] = std::sin(theta);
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

}  // namespace generativeqc::integrals
