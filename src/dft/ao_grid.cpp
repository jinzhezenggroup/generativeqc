#include "dft/ao_grid.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "dft/generated_ao_axis.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_threads.hpp"

namespace generativeqc::dft {
namespace {
std::size_t multiply(std::size_t a, std::size_t b) {
  if (b && a > SIZE_MAX / b) throw std::invalid_argument("AO tile size overflow");
  return a * b;
}

// Derivative zero keeps its direct Horner path. The bounded dispatch has no
// method, molecule, basis-name, grid-size, cache, or backend-selection policy.
double differentiated_power(unsigned l, unsigned derivative, double alpha, double x) {
  if (derivative == 0) {
    double result = 1;
    while (l) {
      result = result * x + 0.0;
      --l;
    }
    return result;
  }
  return generated_ao::axis_nonzero(l, derivative, alpha, x);
}

struct AoGridComponent {
  struct Term {
    std::array<unsigned, 3> angular;
    double weight;
  };
  std::array<Term, 3> terms;
  unsigned term_count;
};

struct ActivePrimitive {
  double alpha;
  double coeff;
#if defined(__EMSCRIPTEN__)
  double r2_cut;
#endif
};

template <std::size_t JetCount>
void zero_shell_tile(double* output, std::size_t npoint, std::size_t count, std::size_t group_begin,
                     std::size_t components, std::size_t tile_begin, std::size_t tile_end) {
  for (std::size_t jet = 0; jet < JetCount; ++jet) {
    double* jet_base = output + jet * npoint * count + group_begin;
    for (std::size_t point = tile_begin; point < tile_end; ++point) {
      double* dst = jet_base + point * count;
      for (std::size_t c = 0; c < components; ++c) dst[c] = 0.0;
    }
  }
}

#if defined(__EMSCRIPTEN__)
// Rigorous squared-distance cutoff beyond which a primitive's contribution to
// any AO jet through `order` and angular momentum <= 3 is strictly < 1e-24.
// For u = r^2 with alpha * u > 3, u^3 * exp(-alpha * u) is strictly decreasing,
// so evaluating the envelope at the tile's minimum r^2 is a strict upper bound.
double primitive_r2_cutoff(double alpha, double coeff, double max_weight, unsigned order) {
  if (coeff == 0.0 || max_weight == 0.0) return -1.0;
  if (!(alpha > 0.0)) return std::numeric_limits<double>::infinity();
  double alpha_scale = 1.0;
  const double factor = 1.0 + 2.0 * alpha;
  for (unsigned d = 0; d < order; ++d) alpha_scale *= factor;
  const double pre = std::abs(coeff) * max_weight * alpha_scale;
  const double log_pre = pre > 1.0 ? std::log(pre) : 0.0;
  // Target alpha * u - 3 * log(1 + u) >= 62 + log_pre (exp(-62) ~ 1.2e-27).
  constexpr double kTarget = 62.0;
  const double base = std::max(4.0, kTarget + log_pre);
  double u = base / alpha;
  u = std::max(4.0, base + 3.0 * std::log(1.0 + u)) / alpha;
  u = std::max(4.0, base + 3.0 * std::log(1.0 + u)) / alpha;
  return u;
}

#if defined(__wasm_simd128__)
inline void store_pair_checked(double* out0, double* out1, v128_t vec) {
  const double v0 = wasm_f64x2_extract_lane(vec, 0);
  const double v1 = wasm_f64x2_extract_lane(vec, 1);
  if (!std::isfinite(v0) || !std::isfinite(v1)) throw std::runtime_error("nonfinite AO jet result");
  *out0 = v0;
  *out1 = v1;
}
#endif

inline void store_scalar_checked(double* out, double value) {
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite AO jet result");
  *out = value;
}

template <std::size_t JetCount>
void zero_shell_point(double* output, std::size_t npoint, std::size_t count,
                      std::size_t group_begin, std::size_t components, std::size_t point) {
  for (std::size_t jet = 0; jet < JetCount; ++jet) {
    double* dst = output + (jet * npoint + point) * count + group_begin;
    for (std::size_t c = 0; c < components; ++c) dst[c] = 0.0;
  }
}

// Radial factorization for contracted Gaussians:
//   G_k(r^2) = sum_p (-2 * alpha_p)^k * c_p * exp(-alpha_p * r^2)
// Since d/dx G_k(r^2) = x * G_{k+1}(r^2), all Cartesian polynomial/derivative
// products are evaluated once per point outside the primitive contraction loop.
template <std::size_t JetCount>
void evaluate_factored_shell_points(std::size_t npoint, std::size_t count, std::size_t group_begin,
                                    std::size_t components,
                                    const std::array<AoGridComponent, 10>& expansions,
                                    bool is_pure_s, bool is_pure_p, std::size_t tile_begin,
                                    const std::size_t* active_idx, std::size_t n_active,
                                    const double* rx, const double* ry, const double* rz,
                                    const double* g0, const double* g1, const double* g2,
                                    double* output) {
  constexpr unsigned Order = JetCount == 1 ? 0 : JetCount == 4 ? 1 : 2;
  const std::size_t jet_stride = npoint * count;

  if (is_pure_s) {
    const double w = expansions[0].terms[0].weight;
    std::size_t a = 0;
#if defined(__wasm_simd128__)
    const v128_t vw = wasm_f64x2_splat(w);
    for (; a + 1 < n_active; a += 2) {
      const std::size_t t0 = active_idx[a];
      const std::size_t t1 = active_idx[a + 1];
      const std::size_t off0 = (tile_begin + t0) * count + group_begin;
      const std::size_t off1 = (tile_begin + t1) * count + group_begin;
      const v128_t vg0 = wasm_f64x2_mul(vw, wasm_f64x2_make(g0[t0], g0[t1]));
      store_pair_checked(output + off0, output + off1, vg0);
      if constexpr (Order >= 1) {
        const v128_t vx = wasm_f64x2_make(rx[t0], rx[t1]);
        const v128_t vy = wasm_f64x2_make(ry[t0], ry[t1]);
        const v128_t vz = wasm_f64x2_make(rz[t0], rz[t1]);
        const v128_t vg1 = wasm_f64x2_mul(vw, wasm_f64x2_make(g1[t0], g1[t1]));
        store_pair_checked(output + jet_stride + off0, output + jet_stride + off1,
                           wasm_f64x2_mul(vx, vg1));
        store_pair_checked(output + 2 * jet_stride + off0, output + 2 * jet_stride + off1,
                           wasm_f64x2_mul(vy, vg1));
        store_pair_checked(output + 3 * jet_stride + off0, output + 3 * jet_stride + off1,
                           wasm_f64x2_mul(vz, vg1));
        if constexpr (Order == 2) {
          const v128_t vg2 = wasm_f64x2_mul(vw, wasm_f64x2_make(g2[t0], g2[t1]));
          const v128_t x_g2 = wasm_f64x2_mul(vx, vg2);
          const v128_t y_g2 = wasm_f64x2_mul(vy, vg2);
          store_pair_checked(output + 4 * jet_stride + off0, output + 4 * jet_stride + off1,
                             wasm_f64x2_add(vg1, wasm_f64x2_mul(vx, x_g2)));
          store_pair_checked(output + 5 * jet_stride + off0, output + 5 * jet_stride + off1,
                             wasm_f64x2_mul(vy, x_g2));
          store_pair_checked(output + 6 * jet_stride + off0, output + 6 * jet_stride + off1,
                             wasm_f64x2_mul(vz, x_g2));
          store_pair_checked(output + 7 * jet_stride + off0, output + 7 * jet_stride + off1,
                             wasm_f64x2_add(vg1, wasm_f64x2_mul(vy, y_g2)));
          store_pair_checked(output + 8 * jet_stride + off0, output + 8 * jet_stride + off1,
                             wasm_f64x2_mul(vz, y_g2));
          store_pair_checked(output + 9 * jet_stride + off0, output + 9 * jet_stride + off1,
                             wasm_f64x2_add(vg1, wasm_f64x2_mul(wasm_f64x2_mul(vz, vz), vg2)));
        }
      }
    }
#endif
    for (; a < n_active; ++a) {
      const std::size_t t = active_idx[a];
      const std::size_t off = (tile_begin + t) * count + group_begin;
      const double wg0 = w * g0[t];
      store_scalar_checked(output + off, wg0);
      if constexpr (Order >= 1) {
        const double x = rx[t], y = ry[t], z = rz[t];
        const double wg1 = w * g1[t];
        store_scalar_checked(output + jet_stride + off, x * wg1);
        store_scalar_checked(output + 2 * jet_stride + off, y * wg1);
        store_scalar_checked(output + 3 * jet_stride + off, z * wg1);
        if constexpr (Order == 2) {
          const double wg2 = w * g2[t];
          store_scalar_checked(output + 4 * jet_stride + off, wg1 + x * x * wg2);
          store_scalar_checked(output + 5 * jet_stride + off, x * y * wg2);
          store_scalar_checked(output + 6 * jet_stride + off, x * z * wg2);
          store_scalar_checked(output + 7 * jet_stride + off, wg1 + y * y * wg2);
          store_scalar_checked(output + 8 * jet_stride + off, y * z * wg2);
          store_scalar_checked(output + 9 * jet_stride + off, wg1 + z * z * wg2);
        }
      }
    }
    return;
  }

  if (is_pure_p && Order <= 1) {
    const double wx = expansions[0].terms[0].weight;
    const double wy = expansions[1].terms[0].weight;
    const double wz = expansions[2].terms[0].weight;
    std::size_t a = 0;
#if defined(__wasm_simd128__)
    const v128_t vwx = wasm_f64x2_splat(wx);
    const v128_t vwy = wasm_f64x2_splat(wy);
    const v128_t vwz = wasm_f64x2_splat(wz);
    for (; a + 1 < n_active; a += 2) {
      const std::size_t t0 = active_idx[a];
      const std::size_t t1 = active_idx[a + 1];
      const std::size_t off0 = (tile_begin + t0) * count + group_begin;
      const std::size_t off1 = (tile_begin + t1) * count + group_begin;
      const v128_t vx = wasm_f64x2_make(rx[t0], rx[t1]);
      const v128_t vy = wasm_f64x2_make(ry[t0], ry[t1]);
      const v128_t vz = wasm_f64x2_make(rz[t0], rz[t1]);
      const v128_t vg0 = wasm_f64x2_make(g0[t0], g0[t1]);
      const v128_t wxg0 = wasm_f64x2_mul(vwx, vg0);
      const v128_t wyg0 = wasm_f64x2_mul(vwy, vg0);
      const v128_t wzg0 = wasm_f64x2_mul(vwz, vg0);
      store_pair_checked(output + off0, output + off1, wasm_f64x2_mul(vx, wxg0));
      store_pair_checked(output + off0 + 1, output + off1 + 1, wasm_f64x2_mul(vy, wyg0));
      store_pair_checked(output + off0 + 2, output + off1 + 2, wasm_f64x2_mul(vz, wzg0));
      if constexpr (Order == 1) {
        const v128_t vg1 = wasm_f64x2_make(g1[t0], g1[t1]);
        const v128_t wxg1 = wasm_f64x2_mul(vwx, vg1);
        const v128_t wyg1 = wasm_f64x2_mul(vwy, vg1);
        const v128_t wzg1 = wasm_f64x2_mul(vwz, vg1);
        const v128_t xx = wasm_f64x2_mul(vx, vx);
        const v128_t yy = wasm_f64x2_mul(vy, vy);
        const v128_t zz = wasm_f64x2_mul(vz, vz);
        const v128_t xy = wasm_f64x2_mul(vx, vy);
        const v128_t xz = wasm_f64x2_mul(vx, vz);
        const v128_t yz = wasm_f64x2_mul(vy, vz);
        // d/dx
        store_pair_checked(output + jet_stride + off0, output + jet_stride + off1,
                           wasm_f64x2_add(wxg0, wasm_f64x2_mul(xx, wxg1)));
        store_pair_checked(output + jet_stride + off0 + 1, output + jet_stride + off1 + 1,
                           wasm_f64x2_mul(xy, wyg1));
        store_pair_checked(output + jet_stride + off0 + 2, output + jet_stride + off1 + 2,
                           wasm_f64x2_mul(xz, wzg1));
        // d/dy
        store_pair_checked(output + 2 * jet_stride + off0, output + 2 * jet_stride + off1,
                           wasm_f64x2_mul(xy, wxg1));
        store_pair_checked(output + 2 * jet_stride + off0 + 1, output + 2 * jet_stride + off1 + 1,
                           wasm_f64x2_add(wyg0, wasm_f64x2_mul(yy, wyg1)));
        store_pair_checked(output + 2 * jet_stride + off0 + 2, output + 2 * jet_stride + off1 + 2,
                           wasm_f64x2_mul(yz, wzg1));
        // d/dz
        store_pair_checked(output + 3 * jet_stride + off0, output + 3 * jet_stride + off1,
                           wasm_f64x2_mul(xz, wxg1));
        store_pair_checked(output + 3 * jet_stride + off0 + 1, output + 3 * jet_stride + off1 + 1,
                           wasm_f64x2_mul(yz, wyg1));
        store_pair_checked(output + 3 * jet_stride + off0 + 2, output + 3 * jet_stride + off1 + 2,
                           wasm_f64x2_add(wzg0, wasm_f64x2_mul(zz, wzg1)));
      }
    }
#endif
    for (; a < n_active; ++a) {
      const std::size_t t = active_idx[a];
      const std::size_t off = (tile_begin + t) * count + group_begin;
      const double x = rx[t], y = ry[t], z = rz[t];
      const double wxg0 = wx * g0[t], wyg0 = wy * g0[t], wzg0 = wz * g0[t];
      store_scalar_checked(output + off, x * wxg0);
      store_scalar_checked(output + off + 1, y * wyg0);
      store_scalar_checked(output + off + 2, z * wzg0);
      if constexpr (Order == 1) {
        const double wxg1 = wx * g1[t], wyg1 = wy * g1[t], wzg1 = wz * g1[t];
        store_scalar_checked(output + jet_stride + off, wxg0 + x * x * wxg1);
        store_scalar_checked(output + jet_stride + off + 1, x * y * wyg1);
        store_scalar_checked(output + jet_stride + off + 2, x * z * wzg1);
        store_scalar_checked(output + 2 * jet_stride + off, x * y * wxg1);
        store_scalar_checked(output + 2 * jet_stride + off + 1, wyg0 + y * y * wyg1);
        store_scalar_checked(output + 2 * jet_stride + off + 2, y * z * wzg1);
        store_scalar_checked(output + 3 * jet_stride + off, x * z * wxg1);
        store_scalar_checked(output + 3 * jet_stride + off + 1, y * z * wyg1);
        store_scalar_checked(output + 3 * jet_stride + off + 2, wzg0 + z * z * wzg1);
      }
    }
    return;
  }

  // General s/p/d/f Cartesian or spherical expansion through Order 2.
  std::size_t a = 0;
#if defined(__wasm_simd128__)
  const v128_t v_zero = wasm_f64x2_splat(0.0);
  const v128_t v_one = wasm_f64x2_splat(1.0);
  const v128_t v_two = wasm_f64x2_splat(2.0);
  const v128_t v_three = wasm_f64x2_splat(3.0);
  const v128_t v_six = wasm_f64x2_splat(6.0);
  for (; a + 1 < n_active; a += 2) {
    const std::size_t t0 = active_idx[a];
    const std::size_t t1 = active_idx[a + 1];
    const std::size_t off0 = (tile_begin + t0) * count + group_begin;
    const std::size_t off1 = (tile_begin + t1) * count + group_begin;
    const v128_t vx = wasm_f64x2_make(rx[t0], rx[t1]);
    const v128_t vy = wasm_f64x2_make(ry[t0], ry[t1]);
    const v128_t vz = wasm_f64x2_make(rz[t0], rz[t1]);
    const v128_t vx2 = wasm_f64x2_mul(vx, vx);
    const v128_t vy2 = wasm_f64x2_mul(vy, vy);
    const v128_t vz2 = wasm_f64x2_mul(vz, vz);
    const std::array<v128_t, 4> xp{v_one, vx, vx2, wasm_f64x2_mul(vx2, vx)};
    const std::array<v128_t, 4> yp{v_one, vy, vy2, wasm_f64x2_mul(vy2, vy)};
    const std::array<v128_t, 4> zp{v_one, vz, vz2, wasm_f64x2_mul(vz2, vz)};
    const std::array<v128_t, 4> dx1{v_zero, v_one, wasm_f64x2_mul(v_two, vx),
                                    wasm_f64x2_mul(v_three, vx2)};
    const std::array<v128_t, 4> dy1{v_zero, v_one, wasm_f64x2_mul(v_two, vy),
                                    wasm_f64x2_mul(v_three, vy2)};
    const std::array<v128_t, 4> dz1{v_zero, v_one, wasm_f64x2_mul(v_two, vz),
                                    wasm_f64x2_mul(v_three, vz2)};
    const std::array<v128_t, 4> dx2{v_zero, v_zero, v_two, wasm_f64x2_mul(v_six, vx)};
    const std::array<v128_t, 4> dy2{v_zero, v_zero, v_two, wasm_f64x2_mul(v_six, vy)};
    const std::array<v128_t, 4> dz2{v_zero, v_zero, v_two, wasm_f64x2_mul(v_six, vz)};
    const v128_t vg0 = wasm_f64x2_make(g0[t0], g0[t1]);
    const v128_t vg1 = Order >= 1 ? wasm_f64x2_make(g1[t0], g1[t1]) : v_zero;
    const v128_t vg2 = Order == 2 ? wasm_f64x2_make(g2[t0], g2[t1]) : v_zero;
    const v128_t vxy = Order == 2 ? wasm_f64x2_mul(vx, vy) : v_zero;
    const v128_t vxz = Order == 2 ? wasm_f64x2_mul(vx, vz) : v_zero;
    const v128_t vyz = Order == 2 ? wasm_f64x2_mul(vy, vz) : v_zero;

    for (std::size_t comp = 0; comp < components; ++comp) {
      const auto& expansion = expansions[comp];
      std::array<v128_t, JetCount> val;
      for (std::size_t j = 0; j < JetCount; ++j) val[j] = v_zero;
      for (unsigned term = 0; term < expansion.term_count; ++term) {
        const auto& decoded = expansion.terms[term];
        const unsigned lx = decoded.angular[0];
        const unsigned ly = decoded.angular[1];
        const unsigned lz = decoded.angular[2];
        const v128_t vw = wasm_f64x2_splat(decoded.weight);
        const v128_t wyz = wasm_f64x2_mul(vw, wasm_f64x2_mul(yp[ly], zp[lz]));
        const v128_t p = wasm_f64x2_mul(xp[lx], wyz);
        val[0] = wasm_f64x2_add(val[0], wasm_f64x2_mul(p, vg0));
        if constexpr (Order >= 1) {
          const v128_t px = wasm_f64x2_mul(dx1[lx], wyz);
          const v128_t wxz = wasm_f64x2_mul(vw, wasm_f64x2_mul(xp[lx], zp[lz]));
          const v128_t py = wasm_f64x2_mul(dy1[ly], wxz);
          const v128_t wxy = wasm_f64x2_mul(vw, wasm_f64x2_mul(xp[lx], yp[ly]));
          const v128_t pz = wasm_f64x2_mul(dz1[lz], wxy);
          const v128_t pg1 = wasm_f64x2_mul(p, vg1);
          val[1] = wasm_f64x2_add(val[1],
                                  wasm_f64x2_add(wasm_f64x2_mul(px, vg0), wasm_f64x2_mul(vx, pg1)));
          val[2] = wasm_f64x2_add(val[2],
                                  wasm_f64x2_add(wasm_f64x2_mul(py, vg0), wasm_f64x2_mul(vy, pg1)));
          val[3] = wasm_f64x2_add(val[3],
                                  wasm_f64x2_add(wasm_f64x2_mul(pz, vg0), wasm_f64x2_mul(vz, pg1)));
          if constexpr (Order == 2) {
            const v128_t pg2 = wasm_f64x2_mul(p, vg2);
            const v128_t pxx = wasm_f64x2_mul(dx2[lx], wyz);
            const v128_t pyy = wasm_f64x2_mul(dy2[ly], wxz);
            const v128_t pzz = wasm_f64x2_mul(dz2[lz], wxy);
            const v128_t pxy =
                wasm_f64x2_mul(vw, wasm_f64x2_mul(wasm_f64x2_mul(dx1[lx], dy1[ly]), zp[lz]));
            const v128_t pxz =
                wasm_f64x2_mul(vw, wasm_f64x2_mul(wasm_f64x2_mul(dx1[lx], yp[ly]), dz1[lz]));
            const v128_t pyz =
                wasm_f64x2_mul(vw, wasm_f64x2_mul(wasm_f64x2_mul(xp[lx], dy1[ly]), dz1[lz]));
            val[4] = wasm_f64x2_add(
                val[4],
                wasm_f64x2_add(wasm_f64x2_mul(pxx, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_splat(2.0 * lx + 1.0), pg1),
                                              wasm_f64x2_mul(vx2, pg2))));
            val[5] = wasm_f64x2_add(
                val[5],
                wasm_f64x2_add(wasm_f64x2_mul(pxy, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_add(wasm_f64x2_mul(vy, px),
                                                                            wasm_f64x2_mul(vx, py)),
                                                             vg1),
                                              wasm_f64x2_mul(vxy, pg2))));
            val[6] = wasm_f64x2_add(
                val[6],
                wasm_f64x2_add(wasm_f64x2_mul(pxz, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_add(wasm_f64x2_mul(vz, px),
                                                                            wasm_f64x2_mul(vx, pz)),
                                                             vg1),
                                              wasm_f64x2_mul(vxz, pg2))));
            val[7] = wasm_f64x2_add(
                val[7],
                wasm_f64x2_add(wasm_f64x2_mul(pyy, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_splat(2.0 * ly + 1.0), pg1),
                                              wasm_f64x2_mul(vy2, pg2))));
            val[8] = wasm_f64x2_add(
                val[8],
                wasm_f64x2_add(wasm_f64x2_mul(pyz, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_add(wasm_f64x2_mul(vz, py),
                                                                            wasm_f64x2_mul(vy, pz)),
                                                             vg1),
                                              wasm_f64x2_mul(vyz, pg2))));
            val[9] = wasm_f64x2_add(
                val[9],
                wasm_f64x2_add(wasm_f64x2_mul(pzz, vg0),
                               wasm_f64x2_add(wasm_f64x2_mul(wasm_f64x2_splat(2.0 * lz + 1.0), pg1),
                                              wasm_f64x2_mul(vz2, pg2))));
          }
        }
      }
      for (std::size_t j = 0; j < JetCount; ++j) {
        store_pair_checked(output + j * jet_stride + off0 + comp,
                           output + j * jet_stride + off1 + comp, val[j]);
      }
    }
  }
#endif
  for (; a < n_active; ++a) {
    const std::size_t t = active_idx[a];
    const std::size_t off = (tile_begin + t) * count + group_begin;
    const double x = rx[t], y = ry[t], z = rz[t];
    const double x2 = x * x, y2 = y * y, z2 = z * z;
    const std::array<double, 4> xp{1.0, x, x2, x2 * x};
    const std::array<double, 4> yp{1.0, y, y2, y2 * y};
    const std::array<double, 4> zp{1.0, z, z2, z2 * z};
    const std::array<double, 4> dx1{0.0, 1.0, 2.0 * x, 3.0 * x2};
    const std::array<double, 4> dy1{0.0, 1.0, 2.0 * y, 3.0 * y2};
    const std::array<double, 4> dz1{0.0, 1.0, 2.0 * z, 3.0 * z2};
    const std::array<double, 4> dx2{0.0, 0.0, 2.0, 6.0 * x};
    const std::array<double, 4> dy2{0.0, 0.0, 2.0, 6.0 * y};
    const std::array<double, 4> dz2{0.0, 0.0, 2.0, 6.0 * z};
    const double rg0 = g0[t];
    const double rg1 = Order >= 1 ? g1[t] : 0.0;
    const double rg2 = Order == 2 ? g2[t] : 0.0;
    for (std::size_t comp = 0; comp < components; ++comp) {
      const auto& expansion = expansions[comp];
      std::array<double, JetCount> val{};
      for (unsigned term = 0; term < expansion.term_count; ++term) {
        const auto& decoded = expansion.terms[term];
        const unsigned lx = decoded.angular[0];
        const unsigned ly = decoded.angular[1];
        const unsigned lz = decoded.angular[2];
        const double w = decoded.weight;
        const double wyz = w * yp[ly] * zp[lz];
        const double p = xp[lx] * wyz;
        val[0] += p * rg0;
        if constexpr (Order >= 1) {
          const double px = dx1[lx] * wyz;
          const double wxz = w * xp[lx] * zp[lz];
          const double py = dy1[ly] * wxz;
          const double wxy = w * xp[lx] * yp[ly];
          const double pz = dz1[lz] * wxy;
          const double pg1 = p * rg1;
          val[1] += px * rg0 + x * pg1;
          val[2] += py * rg0 + y * pg1;
          val[3] += pz * rg0 + z * pg1;
          if constexpr (Order == 2) {
            const double pg2 = p * rg2;
            const double pxx = dx2[lx] * wyz;
            const double pyy = dy2[ly] * wxz;
            const double pzz = dz2[lz] * wxy;
            const double pxy = w * dx1[lx] * dy1[ly] * zp[lz];
            const double pxz = w * dx1[lx] * yp[ly] * dz1[lz];
            const double pyz = w * xp[lx] * dy1[ly] * dz1[lz];
            val[4] += pxx * rg0 + static_cast<double>(2 * lx + 1) * pg1 + x2 * pg2;
            val[5] += pxy * rg0 + (y * px + x * py) * rg1 + (x * y) * pg2;
            val[6] += pxz * rg0 + (z * px + x * pz) * rg1 + (x * z) * pg2;
            val[7] += pyy * rg0 + static_cast<double>(2 * ly + 1) * pg1 + y2 * pg2;
            val[8] += pyz * rg0 + (z * py + y * pz) * rg1 + (y * z) * pg2;
            val[9] += pzz * rg0 + static_cast<double>(2 * lz + 1) * pg1 + z2 * pg2;
          }
        }
      }
      for (std::size_t j = 0; j < JetCount; ++j) {
        store_scalar_checked(output + j * jet_stride + off + comp, val[j]);
      }
    }
  }
}
#else
// Bit-exact IEEE-754 underflow screening on native CPU:
// Native CPU AO evaluation maintains exact bitwise parity with the frozen
// per-primitive operation order (see test_cpu_ao_polynomial_specialization.py).
// Skipping a primitive is bit-exact whenever alpha > 0 and its radial factor at
// a strict lower bound on r^2 across the tile already flushes to exact zero.
inline bool primitive_underflows_at_r2(double alpha, double coeff, double min_r2) {
  if (!(alpha > 0.0)) return false;
  if (coeff == 0.0) return true;
  if (!(min_r2 > 0.0)) return false;
  // Margin of 1e-12 protects against FMA-vs-non-FMA rounding differences on r^2
  // and 1-ULP libm exp() variance near the subnormal underflow boundary.
  const double safe_min_r2 = std::isfinite(min_r2) ? min_r2 * (1.0 - 1e-12) : min_r2;
  return coeff * std::exp(-alpha * safe_min_r2) == 0.0;
}
#endif

}  // namespace

AoBasis::AoBasis(const core::System& system) {
  natom = system.atoms.size();
  nao = molecule::ao_count(system);
  for (const auto& shell : system.shells) {
    if (shell.angular_momentum > 3) throw std::invalid_argument("AO grids support through f");
    nprimitive += shell.primitives.size();
  }
  if (!natom || !nao || natom > INT_MAX || nao > INT_MAX || nprimitive > INT_MAX)
    throw std::invalid_argument("invalid AO grid basis dimensions");
  packed.resize(3 * natom + 2 * nprimitive + 16 * nao, 0);
  for (std::size_t a = 0; a < natom; ++a)
    std::copy(system.atoms[a].position.begin(), system.atoms[a].position.end(),
              packed.begin() + 3 * a);
  auto* primitives = packed.data() + 3 * natom;
  auto* aos = primitives + 2 * nprimitive;
  std::size_t primitive_begin = 0, ao = 0;
  for (const auto& shell : system.shells) {
    for (std::size_t p = 0; p < shell.primitives.size(); ++p) {
      const auto& primitive = shell.primitives[p];
      if (!std::isfinite(primitive.exponent) || !std::isfinite(primitive.coefficient))
        throw std::invalid_argument("nonfinite normalized AO primitive");
      primitives[2 * (primitive_begin + p)] = primitive.exponent;
      primitives[2 * (primitive_begin + p) + 1] = primitive.coefficient;
    }
    for (const auto& expansion :
         molecule::ao_expansions(shell.angular_momentum, system.basis_representation)) {
      auto* record = aos + 16 * ao++;
      record[0] = shell.atom_index;
      record[1] = primitive_begin;
      record[2] = shell.primitives.size();
      record[3] = expansion.size();
      for (std::size_t t = 0; t < expansion.size(); ++t) {
        for (unsigned k = 0; k < 3; ++k) record[4 + 4 * t + k] = expansion[t].component[k];
        record[7 + 4 * t] = expansion[t].coefficient *
                            molecule::cartesian_component_normalization(expansion[t].component);
      }
    }
    primitive_begin += shell.primitives.size();
  }
}

void AoBasis::evaluate(const double* points, std::size_t npoint, unsigned order,
                       std::size_t ao_begin, std::size_t count, double* output,
                       std::size_t elements, const std::size_t* ao_ids) const {
  if (order > 3 || ao_begin > nao || count > nao - ao_begin)
    throw std::invalid_argument("invalid AO jet order or AO slice");
  const std::size_t jets = (order + 1) * (order + 2) * (order + 3) / 6;
  if (elements != multiply(multiply(jets, npoint), count) || (npoint && !points) ||
      (elements && !output))
    throw std::invalid_argument("invalid AO jet buffer");
  // A spatial mask selects records before scientific evaluation. Requiring
  // sorted unique IDs makes local D[I,I] and matrix scatter unambiguous.
  if (ao_ids)
    for (std::size_t i = 0; i < count; ++i)
      if (ao_ids[i] >= nao || (i && ao_ids[i] <= ao_ids[i - 1]))
        throw std::invalid_argument("invalid selected AO map");
  for (std::size_t i = 0; i < multiply(3, npoint); ++i)
    if (!std::isfinite(points[i])) throw std::invalid_argument("nonfinite grid point");
  if (!npoint || !count) return;
  const auto* primitives = packed.data() + 3 * natom;
  const auto* aos = primitives + 2 * nprimitive;

  // Ten components cover a Cartesian f shell. Chunking also bounds scratch
  // for packed records that share a contraction across more than one shell.
  // Form groups from selected records only: a sparse map never evaluates an
  // omitted component just to complete its shell.
  constexpr std::size_t maximum_components = 10;
  constexpr std::size_t kAoTile = 256;

  struct ShellGroup {
    std::size_t group_begin{};
    std::size_t components{};
    std::size_t atom{};
    std::size_t prim_begin{};
    std::size_t prim_end{};
#if defined(__EMSCRIPTEN__)
    double max_weight{};
    bool is_pure_s{};
    bool is_pure_p{};
#endif
    std::array<std::array<bool, 4>, 3> needed{};
    std::array<AoGridComponent, maximum_components> expansions{};
  };

  // Decode selected shell groups once per call rather than repeating across tiles.
  std::vector<ShellGroup> groups;
  groups.reserve((count + 2) / 3 + 1);
  for (std::size_t group_begin = 0; group_begin < count;) {
    ShellGroup group;
    group.group_begin = group_begin;
    const auto* first_record = aos + 16 * (ao_ids ? ao_ids[group_begin] : ao_begin + group_begin);
    std::array<const double*, maximum_components> records{};
    while (group.components < maximum_components && group_begin + group.components < count) {
      const auto selected = group_begin + group.components;
      const auto* record = aos + 16 * (ao_ids ? ao_ids[selected] : ao_begin + selected);
      if (record[0] != first_record[0] || record[1] != first_record[1] ||
          record[2] != first_record[2])
        break;
      records[group.components++] = record;
    }
    for (std::size_t component = 0; component < group.components; ++component) {
      const auto* record = records[component];
      auto& expansion = group.expansions[component];
      expansion.term_count = static_cast<unsigned>(record[3]);
      for (unsigned term = 0; term < expansion.term_count; ++term) {
        auto& decoded = expansion.terms[term];
        decoded.weight = record[7 + 4 * term];
#if defined(__EMSCRIPTEN__)
        group.max_weight = std::max(group.max_weight, std::abs(decoded.weight));
#endif
        for (unsigned axis = 0; axis < 3; ++axis) {
          decoded.angular[axis] = static_cast<unsigned>(record[4 + 4 * term + axis]);
          group.needed[axis][decoded.angular[axis]] = true;
        }
      }
    }
    group.atom = static_cast<std::size_t>(first_record[0]);
    group.prim_begin = static_cast<std::size_t>(first_record[1]);
    group.prim_end = group.prim_begin + static_cast<std::size_t>(first_record[2]);
#if defined(__EMSCRIPTEN__)
    group.is_pure_s = group.components == 1 && group.expansions[0].term_count == 1 &&
                      group.expansions[0].terms[0].angular == std::array<unsigned, 3>{0, 0, 0};
    group.is_pure_p = group.components == 3 && group.expansions[0].term_count == 1 &&
                      group.expansions[1].term_count == 1 && group.expansions[2].term_count == 1 &&
                      group.expansions[0].terms[0].angular == std::array<unsigned, 3>{1, 0, 0} &&
                      group.expansions[1].terms[0].angular == std::array<unsigned, 3>{0, 1, 0} &&
                      group.expansions[2].terms[0].angular == std::array<unsigned, 3>{0, 0, 1};
#endif
    group_begin += group.components;
    groups.push_back(group);
  }

  const auto evaluate_jets = [&]<std::size_t JetCount>() {
    constexpr unsigned Order = JetCount == 1 ? 0 : JetCount == 4 ? 1 : JetCount == 10 ? 2 : 3;

#if defined(__EMSCRIPTEN__)
    // Precompute per-primitive cutoff radii once per call.
    std::vector<double> prim_r2_cuts(nprimitive, std::numeric_limits<double>::infinity());
    std::vector<double> group_max_r2_cut(groups.size(), -1.0);
    for (std::size_t gi = 0; gi < groups.size(); ++gi) {
      const auto& g = groups[gi];
      double g_cut = -1.0;
      for (std::size_t p = g.prim_begin; p < g.prim_end; ++p) {
        const double cut =
            primitive_r2_cutoff(primitives[2 * p], primitives[2 * p + 1], g.max_weight, Order);
        prim_r2_cuts[p] = cut;
        if (cut > g_cut) g_cut = cut;
      }
      group_max_r2_cut[gi] = g_cut;
    }
#endif

    const auto run_tile = [&](std::size_t tile_begin, std::size_t tile_end) {
      const std::size_t n_tile = tile_end - tile_begin;
      // Compute tile axis-aligned bounding box once across all shell groups.
      double min_x = points[3 * tile_begin];
      double max_x = min_x;
      double min_y = points[3 * tile_begin + 1];
      double max_y = min_y;
      double min_z = points[3 * tile_begin + 2];
      double max_z = min_z;
      for (std::size_t t = 1; t < n_tile; ++t) {
        const double px = points[3 * (tile_begin + t)];
        const double py = points[3 * (tile_begin + t) + 1];
        const double pz = points[3 * (tile_begin + t) + 2];
        if (px < min_x) min_x = px;
        if (px > max_x) max_x = px;
        if (py < min_y) min_y = py;
        if (py > max_y) max_y = py;
        if (pz < min_z) min_z = pz;
        if (pz > max_z) max_z = pz;
      }

#if defined(__EMSCRIPTEN__)
      std::array<double, kAoTile> rx, ry, rz, r2;
      std::array<double, kAoTile> g0, g1, g2;
      std::array<std::uint8_t, kAoTile> live;
      std::array<std::size_t, kAoTile> active_idx;
#endif
      std::vector<ActivePrimitive> active_prims;
      active_prims.reserve(16);

      for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& group = groups[gi];
        const double cx = packed[3 * group.atom];
        const double cy = packed[3 * group.atom + 1];
        const double cz = packed[3 * group.atom + 2];
        const double bdx = cx < min_x ? (min_x - cx) : (cx > max_x ? (cx - max_x) : 0.0);
        const double bdy = cy < min_y ? (min_y - cy) : (cy > max_y ? (cy - max_y) : 0.0);
        const double bdz = cz < min_z ? (min_z - cz) : (cz > max_z ? (cz - max_z) : 0.0);
        double bbox_min_r2 = 0.0;
        bbox_min_r2 += bdx * bdx;
        bbox_min_r2 += bdy * bdy;
        bbox_min_r2 += bdz * bdz;

#if defined(__EMSCRIPTEN__)
        if (!(bbox_min_r2 < group_max_r2_cut[gi])) {
          zero_shell_tile<JetCount>(output, npoint, count, group.group_begin, group.components,
                                    tile_begin, tile_end);
          continue;
        }

        // Compute contiguous tile displacements and exact tile min_r2.
        double tile_min_r2 = std::numeric_limits<double>::infinity();
        std::size_t t = 0;
#if defined(__wasm_simd128__)
        const v128_t vcx = wasm_f64x2_splat(cx);
        const v128_t vcy = wasm_f64x2_splat(cy);
        const v128_t vcz = wasm_f64x2_splat(cz);
        for (; t + 1 < n_tile; t += 2) {
          const double* p0 = points + 3 * (tile_begin + t);
          const double* p1 = p0 + 3;
          const v128_t dx = wasm_f64x2_sub(wasm_f64x2_make(p0[0], p1[0]), vcx);
          const v128_t dy = wasm_f64x2_sub(wasm_f64x2_make(p0[1], p1[1]), vcy);
          const v128_t dz = wasm_f64x2_sub(wasm_f64x2_make(p0[2], p1[2]), vcz);
          const v128_t dr2 =
              wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(dx, dx), wasm_f64x2_mul(dy, dy)),
                             wasm_f64x2_mul(dz, dz));
          wasm_v128_store(rx.data() + t, dx);
          wasm_v128_store(ry.data() + t, dy);
          wasm_v128_store(rz.data() + t, dz);
          wasm_v128_store(r2.data() + t, dr2);
          const double d0 = r2[t];
          const double d1 = r2[t + 1];
          if (d0 < tile_min_r2) tile_min_r2 = d0;
          if (d1 < tile_min_r2) tile_min_r2 = d1;
        }
#endif
        for (; t < n_tile; ++t) {
          const double* pt = points + 3 * (tile_begin + t);
          const double dx = pt[0] - cx;
          const double dy = pt[1] - cy;
          const double dz = pt[2] - cz;
          const double dr2 = dx * dx + dy * dy + dz * dz;
          rx[t] = dx;
          ry[t] = dy;
          rz[t] = dz;
          r2[t] = dr2;
          if (dr2 < tile_min_r2) tile_min_r2 = dr2;
        }

        bool extreme_primitives = false;
        active_prims.clear();
        for (std::size_t p = group.prim_begin; p < group.prim_end; ++p) {
          const double cut = prim_r2_cuts[p];
          if (tile_min_r2 < cut) {
            const double alpha = primitives[2 * p];
            const double coeff = primitives[2 * p + 1];
            const double abs_alpha = std::abs(alpha);
            const double abs_coeff = std::abs(coeff);
            // Fall back to the generated axis-power evaluator if alpha/coeff can
            // overflow OR if factored radial derivative prefactors (-2*alpha*c,
            // 4*alpha^2*c) can underflow before multiplying by coordinate powers.
            if (abs_alpha > 1e50 || abs_coeff > 1e100 ||
                (Order >= 1 && abs_alpha > 0.0 && abs_coeff > 0.0 &&
                 (abs_alpha < 1e-50 || abs_coeff < 1e-100 || 2.0 * abs_alpha * abs_coeff < 1e-200 ||
                  (Order == 2 && 4.0 * abs_alpha * abs_alpha * abs_coeff < 1e-200)))) {
              extreme_primitives = true;
            }
            active_prims.push_back({alpha, coeff, cut});
          }
        }
        if (active_prims.empty()) {
          zero_shell_tile<JetCount>(output, npoint, count, group.group_begin, group.components,
                                    tile_begin, tile_end);
          continue;
        }

        bool handled_factored = false;
        if constexpr (Order <= 2) {
          if (!extreme_primitives) {
            handled_factored = true;
            std::fill_n(g0.begin(), n_tile, 0.0);
            if constexpr (Order >= 1) std::fill_n(g1.begin(), n_tile, 0.0);
            if constexpr (Order == 2) std::fill_n(g2.begin(), n_tile, 0.0);
            std::fill_n(live.begin(), n_tile, std::uint8_t{0});
            bool any_live = false;
            for (const auto& prim : active_prims) {
              const double alpha = prim.alpha;
              const double coeff = prim.coeff;
              const double cut = prim.r2_cut;
              const double neg2a = -2.0 * alpha;
              const double pos4a2 = neg2a * neg2a;
              for (std::size_t i = 0; i < n_tile; ++i) {
                const double dr2 = r2[i];
                if (!(dr2 < cut)) continue;
                const double radial = coeff * std::exp(-alpha * dr2);
                if (radial == 0.0) continue;
                if constexpr (Order >= 1) {
                  const double term1 = neg2a * radial;
                  if (alpha != 0.0 && (std::abs(term1) < std::numeric_limits<double>::min() ||
                                       !std::isfinite(term1))) {
                    handled_factored = false;
                    break;
                  }
                  g1[i] += term1;
                }
                if constexpr (Order == 2) {
                  const double term2 = pos4a2 * radial;
                  if (alpha != 0.0 && (std::abs(term2) < std::numeric_limits<double>::min() ||
                                       !std::isfinite(term2))) {
                    handled_factored = false;
                    break;
                  }
                  g2[i] += term2;
                }
                live[i] = 1;
                any_live = true;
                g0[i] += radial;
              }
              if (!handled_factored) break;
            }
            if (handled_factored) {
              if (!any_live) {
                zero_shell_tile<JetCount>(output, npoint, count, group.group_begin,
                                          group.components, tile_begin, tile_end);
                continue;
              }
              std::size_t n_active = 0;
              for (std::size_t i = 0; i < n_tile; ++i) {
                if (live[i]) {
                  active_idx[n_active++] = i;
                } else {
                  zero_shell_point<JetCount>(output, npoint, count, group.group_begin,
                                             group.components, tile_begin + i);
                }
              }
              evaluate_factored_shell_points<JetCount>(
                  npoint, count, group.group_begin, group.components, group.expansions,
                  group.is_pure_s, group.is_pure_p, tile_begin, active_idx.data(), n_active,
                  rx.data(), ry.data(), rz.data(), g0.data(), g1.data(), g2.data(), output);
            }
          }
        }
        if (!handled_factored) {
          // Order == 3 keeps the generated axis_nonzero + accumulate_spatial_jets path
          // while still benefiting from tile bounding-box and per-primitive screening.
          for (std::size_t i = 0; i < n_tile; ++i) {
            const std::size_t point = tile_begin + i;
            const std::array<double, 3> r{rx[i], ry[i], rz[i]};
            const double dr2 = r2[i];
            std::array<std::array<double, JetCount>, maximum_components> values{};
            std::array<std::array<std::array<double, Order + 1>, 4>, 3> powers;
            bool have_point_powers = false;
            for (const auto& prim : active_prims) {
              if (!(dr2 < prim.r2_cut)) continue;
              const double alpha = prim.alpha;
              const double radial = prim.coeff * std::exp(-alpha * dr2);
              if (radial == 0.0) continue;
              if (!have_point_powers) {
                for (unsigned axis = 0; axis < 3; ++axis)
                  for (unsigned angular = 0; angular <= 3; ++angular)
                    if (group.needed[axis][angular])
                      powers[axis][angular][0] = differentiated_power(angular, 0, 0.0, r[axis]);
                have_point_powers = true;
              }
              for (unsigned axis = 0; axis < 3; ++axis)
                for (unsigned angular = 0; angular <= 3; ++angular)
                  if (group.needed[axis][angular])
                    for (unsigned derivative = 1; derivative <= Order; ++derivative)
                      powers[axis][angular][derivative] =
                          differentiated_power(angular, derivative, alpha, r[axis]);
              for (std::size_t component = 0; component < group.components; ++component) {
                const auto& expansion = group.expansions[component];
                auto& jet_values = values[component];
                for (unsigned term = 0; term < expansion.term_count; ++term) {
                  const auto& decoded = expansion.terms[term];
                  const double weighted_radial = radial * decoded.weight;
                  const auto& x_powers = powers[0][decoded.angular[0]];
                  const auto& y_powers = powers[1][decoded.angular[1]];
                  const auto& z_powers = powers[2][decoded.angular[2]];
                  generated_ao::accumulate_spatial_jets(weighted_radial, x_powers, y_powers,
                                                        z_powers, jet_values);
                }
              }
            }
            for (std::size_t component = 0; component < group.components; ++component)
              for (std::size_t jet = 0; jet < JetCount; ++jet) {
                const double value = values[component][jet];
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite AO jet result");
                output[(jet * npoint + point) * count + group.group_begin + component] = value;
              }
          }
        }
#else
        // Native CPU path: keep exact per-primitive IEEE-754 operation order while
        // screening out primitives that provably flush to exact zero across the tile.
        active_prims.clear();
        for (std::size_t p = group.prim_begin; p < group.prim_end; ++p) {
          const double alpha = primitives[2 * p];
          const double coeff = primitives[2 * p + 1];
          if (!primitive_underflows_at_r2(alpha, coeff, bbox_min_r2)) {
            active_prims.push_back({alpha, coeff});
          }
        }
        if (active_prims.empty()) {
          zero_shell_tile<JetCount>(output, npoint, count, group.group_begin, group.components,
                                    tile_begin, tile_end);
          continue;
        }
        for (std::size_t point = tile_begin; point < tile_end; ++point) {
          std::array<double, 3> r{};
          double r2 = 0;
          for (unsigned k = 0; k < 3; ++k) {
            r[k] = points[3 * point + k] - packed[3 * group.atom + k];
            r2 += r[k] * r[k];
          }
          std::array<std::array<double, JetCount>, maximum_components> values{};
          std::array<std::array<std::array<double, Order + 1>, 4>, 3> powers;
          bool have_point_powers = false;
          for (const auto& prim : active_prims) {
            const double alpha = prim.alpha;
            const double radial = prim.coeff * std::exp(-alpha * r2);
            if (radial == 0) continue;
            if (!have_point_powers) {
              for (unsigned axis = 0; axis < 3; ++axis)
                for (unsigned angular = 0; angular <= 3; ++angular)
                  if (group.needed[axis][angular])
                    powers[axis][angular][0] = differentiated_power(angular, 0, 0.0, r[axis]);
              have_point_powers = true;
            }
            for (unsigned axis = 0; axis < 3; ++axis)
              for (unsigned angular = 0; angular <= 3; ++angular)
                if (group.needed[axis][angular])
                  for (unsigned derivative = 1; derivative <= Order; ++derivative)
                    powers[axis][angular][derivative] =
                        differentiated_power(angular, derivative, alpha, r[axis]);
            for (std::size_t component = 0; component < group.components; ++component) {
              const auto& expansion = group.expansions[component];
              auto& jet_values = values[component];
              for (unsigned term = 0; term < expansion.term_count; ++term) {
                const auto& decoded = expansion.terms[term];
                const double weighted_radial = radial * decoded.weight;
                const auto& x_powers = powers[0][decoded.angular[0]];
                const auto& y_powers = powers[1][decoded.angular[1]];
                const auto& z_powers = powers[2][decoded.angular[2]];
                generated_ao::accumulate_spatial_jets(weighted_radial, x_powers, y_powers, z_powers,
                                                      jet_values);
              }
            }
          }
          for (std::size_t component = 0; component < group.components; ++component)
            for (std::size_t jet = 0; jet < JetCount; ++jet) {
              const double value = values[component][jet];
              if (!std::isfinite(value)) throw std::runtime_error("nonfinite AO jet result");
              output[(jet * npoint + point) * count + group.group_begin + component] = value;
            }
        }
#endif
      }
    };

    const std::size_t num_tiles = (npoint + kAoTile - 1) / kAoTile;
#if GENERATIVEQC_HAS_HOST_THREAD_POOL
    const unsigned web_nthreads =
        npoint >= 512 ? runtime::web_threads::worker_count(num_tiles) : 1U;
    if (web_nthreads > 1U) {
      runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
        for (std::size_t tile = tid; tile < num_tiles; tile += active) {
          const std::size_t begin = tile * kAoTile;
          const std::size_t end = std::min(begin + kAoTile, npoint);
          run_tile(begin, end);
        }
      });
      return;
    }
#endif
    for (std::size_t tile = 0; tile < num_tiles; ++tile) {
      const std::size_t begin = tile * kAoTile;
      const std::size_t end = std::min(begin + kAoTile, npoint);
      run_tile(begin, end);
    }
  };
  switch (order) {
    case 0:
      evaluate_jets.template operator()<1>();
      break;
    case 1:
      evaluate_jets.template operator()<4>();
      break;
    case 2:
      evaluate_jets.template operator()<10>();
      break;
    case 3:
      evaluate_jets.template operator()<20>();
      break;
  }
}
}  // namespace generativeqc::dft
