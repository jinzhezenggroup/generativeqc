#ifndef GENERATIVEQC_INTEGRALS_DF_I_MD_KERNELS_CUH
#define GENERATIVEQC_INTEGRALS_DF_I_MD_KERNELS_CUH

// Zero-stack, L-bucketed l <= 6 McMurchie-Davidson CUDA kernels for 2-center and 3-center
// Coulomb and F12 Slater-geminal DF weighted nuclear derivatives.
// Included inside anonymous-namespace scope of `df_i_shell_adapter.cuh` (compiled independently
// into `df_coulomb_i_cuda.cu` and `df_f12_i_cuda.cu` with internal linkage).

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "integrals/f12_geminal.hpp"
#include "integrals/range_moments.hpp"

namespace generativeqc::integrals {
namespace {

constexpr int kMdMaxL = 6;
constexpr int kMdMaxOrder = 19;  // 6 + 6 + 6 + 1 (derivative order for (i, i | i))
constexpr int kMdMaxTet = 1540;  // (20 * 21 * 22) / 6
constexpr int kMdEcStride = 7;   // c <= 6, t' <= 6
constexpr int kMdMaxCart = 28;   // (6 + 1) * (6 + 2) / 2
constexpr int kMdMaxTu = 105;    // (14 * 15) / 2 for t + u <= 13
constexpr int kMdMaxAzBz = 49;   // (6 + 1) * (6 + 1)
constexpr double kMdTwoPi52 = 34.986836655249725694;

// Selective 106-bit Double-Double Boys/STG + Hermite R-table threshold for high-L off-center
// derivative orders where FP64 R_t^(n) accumulates alternating-sign cancellation.
constexpr int kMdDdOrderThreshold = 11;
constexpr double kMdDdTThreshold = 1.5;

// Compile-time constant-memory lookup tables for O(1) tetrahedral, triangular, and CCA indexing.
// Statically initialized in CUDA constant memory (zero runtime upload, immune to context resets).
struct MdConstTables {
  std::uint8_t tuv_t[kMdMaxTet];
  std::uint8_t tuv_u[kMdMaxTet];
  std::uint8_t tuv_v[kMdMaxTet];
  int tet_off[kMdMaxOrder + 3];
  std::uint8_t tu_t[kMdMaxTu];
  std::uint8_t tu_u[kMdMaxTu];
  std::uint8_t cca_x[kMdMaxL + 1][kMdMaxCart];
  std::uint8_t cca_y[kMdMaxL + 1][kMdMaxCart];
  std::uint8_t cca_z[kMdMaxL + 1][kMdMaxCart];
};

constexpr MdConstTables make_md_const_tables() noexcept {
  MdConstTables tab{};
  int pos = 0;
  for (int s = 0; s <= kMdMaxOrder; ++s) {
    tab.tet_off[s] = pos;
    for (int r = 0; r <= s; ++r) {
      const int t = s - r;
      for (int v = 0; v <= r; ++v) {
        tab.tuv_t[pos] = static_cast<std::uint8_t>(t);
        tab.tuv_u[pos] = static_cast<std::uint8_t>(r - v);
        tab.tuv_v[pos] = static_cast<std::uint8_t>(v);
        ++pos;
      }
    }
  }
  tab.tet_off[kMdMaxOrder + 1] = pos;
  tab.tet_off[kMdMaxOrder + 2] = pos;

  int tu_pos = 0;
  for (int s = 0; s <= 13; ++s) {
    for (int u = 0; u <= s; ++u) {
      tab.tu_t[tu_pos] = static_cast<std::uint8_t>(s - u);
      tab.tu_u[tu_pos] = static_cast<std::uint8_t>(u);
      ++tu_pos;
    }
  }

  for (int l = 0; l <= kMdMaxL; ++l) {
    int c = 0;
    for (int dyz = 0; dyz <= l; ++dyz) {
      for (int az = 0; az <= dyz; ++az) {
        tab.cca_x[l][c] = static_cast<std::uint8_t>(l - dyz);
        tab.cca_y[l][c] = static_cast<std::uint8_t>(dyz - az);
        tab.cca_z[l][c] = static_cast<std::uint8_t>(az);
        ++c;
      }
    }
  }
  return tab;
}

__constant__ const MdConstTables kMdTab = make_md_const_tables();

__constant__ const std::uint8_t kMdPairI[21] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                                                2, 2, 2, 2, 3, 3, 3, 4, 4, 5};
__constant__ const std::uint8_t kMdPairJ[21] = {0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5,
                                                2, 3, 4, 5, 3, 4, 5, 4, 5, 5};

struct MdDeviceSlater {
  double exponent[6];
  double coefficient[6];
};

inline MdDeviceSlater make_md_device_slater(const FittedSlater& fit) noexcept {
  MdDeviceSlater d{};
  for (int i = 0; i < 6; ++i) {
    d.exponent[i] = fit.exponent[i];
    d.coefficient[i] = fit.coefficient[i];
  }
  return d;
}

__host__ __device__ __forceinline__ int md_cart_count(int l) noexcept {
  return ((l + 1) * (l + 2)) >> 1;
}
__host__ __device__ __forceinline__ int md_tet_count(int n) noexcept {
  return (n * (n + 1) * (n + 2)) / 6;
}
__device__ __forceinline__ int md_tuv_idx(int t, int u, int v) {
  const int r = u + v;
  const int s = t + r;
  return kMdTab.tet_off[s] + ((r * (r + 1)) >> 1) + v;
}

template <int BlockThreads>
__device__ __forceinline__ void md_block_sync() {
  if constexpr (BlockThreads == 32) {
    __syncwarp(0xFFFFFFFFu);
  } else {
    __syncthreads();
  }
}

__device__ __forceinline__ void md_kahan_add(double val, double& sum, double& corr) {
  const double y = __dsub_rn(val, corr);
  const double t = __dadd_rn(sum, y);
  corr = __dsub_rn(__dsub_rn(t, sum), y);
  sum = t;
}

// ============================================================================
// Self-contained 106-bit Double-Double Arithmetic (explicit IEEE intrinsics)
// ============================================================================

struct MdDD {
  double hi;
  double lo;
};

__device__ __forceinline__ MdDD md_dd_two_sum(double a, double b) {
  const double s = __dadd_rn(a, b);
  const double v = __dsub_rn(s, a);
  const double e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
  return {s, e};
}

__device__ __forceinline__ MdDD md_dd_two_prod(double a, double b) {
  const double p = __dmul_rn(a, b);
  const double e = __fma_rn(a, b, -p);
  return {p, e};
}

__device__ __forceinline__ MdDD md_dd_add(MdDD a, MdDD b) {
  const MdDD s = md_dd_two_sum(a.hi, b.hi);
  const double e = __dadd_rn(s.lo, __dadd_rn(a.lo, b.lo));
  return md_dd_two_sum(s.hi, e);
}

__device__ __forceinline__ MdDD md_dd_sub(MdDD a, MdDD b) { return md_dd_add(a, {-b.hi, -b.lo}); }

__device__ __forceinline__ MdDD md_dd_mul(MdDD a, MdDD b) {
  const MdDD p = md_dd_two_prod(a.hi, b.hi);
  const double e = __dadd_rn(p.lo, __dadd_rn(__dmul_rn(a.hi, b.lo), __dmul_rn(a.lo, b.hi)));
  return md_dd_two_sum(p.hi, e);
}

__device__ __forceinline__ MdDD md_dd_mul_d(MdDD a, double b) {
  const MdDD p = md_dd_two_prod(a.hi, b);
  const double e = __dadd_rn(p.lo, __dmul_rn(a.lo, b));
  return md_dd_two_sum(p.hi, e);
}

__device__ __forceinline__ MdDD md_dd_div(MdDD a, MdDD b) {
  const double q1 = __ddiv_rn(a.hi, b.hi);
  const MdDD r1 = md_dd_sub(a, md_dd_mul_d(b, q1));
  const double q2 = __ddiv_rn(r1.hi, b.hi);
  const MdDD r2 = md_dd_sub(r1, md_dd_mul_d(b, q2));
  const double q3 = __ddiv_rn(r2.hi, b.hi);
  const MdDD s = md_dd_two_sum(q1, q2);
  return md_dd_add(s, {q3, 0.0});
}

__device__ __forceinline__ MdDD md_dd_sqrt(MdDD x) {
  if (x.hi <= 0.0) return {0.0, 0.0};
  const MdDD y{::sqrt(x.hi), 0.0};
  const MdDD sum = md_dd_add(y, md_dd_div(x, y));
  return {__dmul_rn(0.5, sum.hi), __dmul_rn(0.5, sum.lo)};
}

__device__ __forceinline__ MdDD md_dd_exp(MdDD x) {
  if (!::isfinite(x.hi) || !::isfinite(x.lo) || x.hi > 709.0) return {NAN, 0.0};
  if (x.hi < -709.0) return {::exp(x.hi), 0.0};
  constexpr MdDD kLn2{0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
  const int k = static_cast<int>(::llrint(x.hi * 1.44269504088896340736));
  const MdDD r = md_dd_sub(x, md_dd_mul_d(kLn2, static_cast<double>(k)));
  MdDD term{1.0, 0.0};
  MdDD sum{1.0, 0.0};
  for (int m = 1; m <= 21; ++m) {
    term = md_dd_div(md_dd_mul(term, r), {static_cast<double>(m), 0.0});
    sum = md_dd_add(sum, term);
    if (::fabs(term.hi) < 1.0e-34) break;
  }
  return {::ldexp(sum.hi, k), ::ldexp(sum.lo, k)};
}

__device__ __forceinline__ MdDD md_dd_pc2(double px, double py, double pz) {
  return md_dd_add(md_dd_add(md_dd_two_prod(px, px), md_dd_two_prod(py, py)),
                   md_dd_two_prod(pz, pz));
}

// Exact 106-bit Boys F_0..F_order(T) in shared memory (zero local stack).
__device__ __forceinline__ bool md_boys_dd(int order, MdDD T, double* out_hi, double* out_lo) {
  if (!::isfinite(T.hi) || !::isfinite(T.lo) || T.hi < 0.0) return false;
  if (T.hi == 0.0 && T.lo == 0.0) {
    for (int n = 0; n <= order; ++n) {
      const MdDD v = md_dd_div({1.0, 0.0}, {static_cast<double>(2 * n + 1), 0.0});
      out_hi[n] = v.hi;
      out_lo[n] = v.lo;
    }
    return true;
  }
  constexpr MdDD kPi{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
  if (T.hi >= 55.0) {
    const MdDD ex = md_dd_exp({-T.hi, -T.lo});
    const MdDD s = md_dd_sqrt(md_dd_div(kPi, T));
    MdDD f{__dmul_rn(0.5, s.hi), __dmul_rn(0.5, s.lo)};
    out_hi[0] = f.hi;
    out_lo[0] = f.lo;
    const MdDD inv2T = md_dd_div({0.5, 0.0}, T);
    for (int n = 1; n <= order; ++n) {
      f = md_dd_mul(md_dd_sub(md_dd_mul_d(f, static_cast<double>(2 * n - 1)), ex), inv2T);
      out_hi[n] = f.hi;
      out_lo[n] = f.lo;
    }
    return true;
  }
  const MdDD ex = md_dd_exp({-T.hi, -T.lo});
  const MdDD twoT{__dmul_rn(2.0, T.hi), __dmul_rn(2.0, T.lo)};
  const int N = order + static_cast<int>(2.8 * T.hi) + 72;
  MdDD f{0.0, 0.0};
  for (int n = N; n >= 0; --n) {
    if (n <= order) {
      out_hi[n] = f.hi;
      out_lo[n] = f.lo;
    }
    if (n > 0) {
      f = md_dd_div(md_dd_add(md_dd_mul(twoT, f), ex), {static_cast<double>(2 * n - 1), 0.0});
    }
  }
  return true;
}

// Zero-stack warp-shuffle + minimal shared-memory block reduction.
template <int BlockThreads, int N>
__device__ __forceinline__ void md_block_reduce_sum(int lane, const double (&in)[N],
                                                    double (&out)[N]) {
  constexpr int kWarps = BlockThreads / 32;
  __shared__ double s_warp[N][kWarps];
  const int warp_id = lane >> 5;
  const int lane_in_warp = lane & 31;
#pragma unroll
  for (int q = 0; q < N; ++q) {
    double v = in[q];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane_in_warp == 0) {
      if constexpr (kWarps == 1) {
        out[q] = v;
      } else {
        s_warp[q][warp_id] = v;
      }
    }
  }
  if constexpr (kWarps > 1) {
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int q = 0; q < N; ++q) {
        double acc = 0.0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) acc += s_warp[q][w];
        out[q] = acc;
      }
    }
  }
}

// Self-contained FP64 Gaussian geminal seed & moment builders matching `f12_geometry.hpp`
// exactly (zero artificial g*T hard cutoffs; smooth IEEE underflow down to exp(-745)).
struct MdGaussianSeed {
  double g;
  double h;
  double decay;
  double largest;
  double large_fraction;
};

__device__ __forceinline__ bool md_prepare_gaussian_seed(double t, double rho, double z,
                                                         MdGaussianSeed& seed) {
  if (!::isfinite(t) || t < 0.0 || !::isfinite(rho) || rho <= 0.0 || !::isfinite(z) || z < 0.0) {
    return false;
  }
  const bool rho_is_larger = rho >= z;
  const double largest = rho_is_larger ? rho : z;
  const double ratio = (rho_is_larger ? z : rho) / largest;
  const double large_fraction = 1.0 / (1.0 + ratio);
  const double small_fraction = ratio * large_fraction;
  const double g = rho_is_larger ? small_fraction : large_fraction;
  const double h = rho_is_larger ? large_fraction : small_fraction;
  seed = {g, h, ::exp(-g * t), largest, large_fraction};
  return true;
}

__device__ __forceinline__ bool md_gaussian_power_moments(int order, double t,
                                                          const MdGaussianSeed& seed,
                                                          bool distance_squared, double* out) {
  const double g = seed.g, h = seed.h;
  const double inverse = seed.large_fraction / seed.largest;
  const double base = 0.5 * ::sqrt(0x1.921fb54442d18p+1) *
                      (::sqrt(seed.large_fraction) / ::sqrt(seed.largest)) * h * seed.decay;
  double power = 1.0, previous = 0.0;
  for (int n = 0; n <= order; ++n) {
    const double v =
        distance_squared
            ? (base * ((1.5 + h * t) * power - static_cast<double>(n) * h * previous) * inverse)
            : (base * power);
    if (!::isfinite(v)) return false;
    out[n] = v;
    previous = power;
    power *= g;
  }
  return true;
}

__device__ __forceinline__ bool md_gaussian_over_r_shmem(int order, double t,
                                                         const MdGaussianSeed& seed, double* boys,
                                                         double* moments) {
  const double g = seed.g, h = seed.h;
  if (!range_detail::long_moments<double>(static_cast<unsigned>(order), h * t, 1.0, boys)) {
    return false;
  }
  for (int n = 0; n <= order; ++n) {
    moments[n] = h * seed.decay * boys[0];
    const int rem = order - n;
    for (int k = 0; k < rem; ++k) boys[k] = g * boys[k] + h * boys[k + 1];
  }
  return true;
}

// Build 1D McMurchie-Davidson Hermite coefficients E[a][b][t] for derivative contractions
// covering (a <= la + 1, b <= lb) and (a <= la, b <= lb + 1), stride (lb + 2) * (la + lb + 2).
__device__ __forceinline__ void md_build_E_1d(int la, int lb, double pa, double pb, double ip,
                                              double* E) {
  const int a_max = la + 1;
  const int b_stride = lb + 2;
  const int t_stride = la + lb + 2;
  const int total = (a_max + 1) * b_stride * t_stride;
  for (int i = 0; i < total; ++i) E[i] = 0.0;
  E[0] = 1.0;

  for (int i = 0; i < a_max; ++i) {
    const double* src = E + (i * b_stride) * t_stride;
    double* dst = E + ((i + 1) * b_stride) * t_stride;
    for (int t = 0; t <= i + 1; ++t) {
      double v = pa * src[t];
      if (t > 0) v += ip * src[t - 1];
      if (t + 1 <= i) v += static_cast<double>(t + 1) * src[t + 1];
      dst[t] = v;
    }
  }
  for (int i = 0; i <= a_max; ++i) {
    const int j_limit = (i <= la) ? (lb + 1) : lb;
    for (int j = 0; j < j_limit; ++j) {
      const double* src = E + (i * b_stride + j) * t_stride;
      double* dst = E + (i * b_stride + (j + 1)) * t_stride;
      const int max_prev = i + j;
      for (int t = 0; t <= max_prev + 1; ++t) {
        double v = pb * src[t];
        if (t > 0) v += ip * src[t - 1];
        if (t + 1 <= max_prev) v += static_cast<double>(t + 1) * src[t + 1];
        dst[t] = v;
      }
    }
  }
}

// Balanced + log-space primitive prefactor builders eliminating intermediate overflow/underflow
// (e.g., normalized s-primitives at alpha = gamma = 1e132 where inv_pref alone underflows to 0).
__device__ __forceinline__ bool md_compute_prim_scale_2c(double ra, double rc, double alpha,
                                                         double gamma, double sqrt_ag, double ag_hi,
                                                         double ag_lo, double& out_scale) {
  if (ra == 0.0 || rc == 0.0) {
    out_scale = 0.0;
    return true;
  }
  const double s = (ra / alpha) * (rc / gamma) * (kMdTwoPi52 / sqrt_ag);
  if (::isfinite(s) && s != 0.0) {
    out_scale = s;
    return true;
  }
  const double log_abs = ::log(::fabs(ra)) + ::log(::fabs(rc)) + ::log(kMdTwoPi52) - ::log(alpha) -
                         ::log(gamma) - 0.5 * (::log(ag_hi) + ::log1p(ag_lo / ag_hi));
  if (!::isfinite(log_abs) || log_abs > 709.78271289338397) {
    return false;
  }
  const double mag = ::exp(log_abs);
  if (!::isfinite(mag)) return false;
  out_scale = (((ra < 0.0) != (rc < 0.0)) ? -mag : mag);
  return true;
}

__device__ __forceinline__ bool md_compute_prim_scale_3c(double ra, double rb, double rc, double p,
                                                         double q, double sqrt_pq, double pq_hi,
                                                         double pq_lo, double decay,
                                                         double& out_scale) {
  if (ra == 0.0 || rb == 0.0 || rc == 0.0) {
    out_scale = 0.0;
    return true;
  }
  const double exp_ab = ::exp(-decay);
  if (!::isfinite(exp_ab)) return false;
  const double s = (ra / p) * (rc / q) * (rb / sqrt_pq) * (kMdTwoPi52 * exp_ab);
  if (::isfinite(s) && s != 0.0) {
    out_scale = s;
    return true;
  }
  const double log_abs = ::log(::fabs(ra)) + ::log(::fabs(rb)) + ::log(::fabs(rc)) +
                         ::log(kMdTwoPi52) - ::log(p) - ::log(q) -
                         0.5 * (::log(pq_hi) + ::log1p(pq_lo / pq_hi)) - decay;
  if (!::isfinite(log_abs) || log_abs > 709.78271289338397) {
    return false;
  }
  const double mag = ::exp(log_abs);
  if (!::isfinite(mag)) return false;
  const bool neg = ((ra < 0.0) != (rb < 0.0)) != (rc < 0.0);
  out_scale = neg ? -mag : mag;
  return true;
}

// Build 1D zero-shift Hermite table Ec[c][t'] (stride = kMdEcStride = 7, c <= 6).
__device__ __forceinline__ void md_build_Ec_1d(int lc, double iq, double sign_c, double* Ec) {
  for (int i = 0; i < (lc + 1) * kMdEcStride; ++i) Ec[i] = 0.0;
  Ec[0] = 1.0;
  for (int c = 0; c < lc; ++c) {
    const double* src = Ec + c * kMdEcStride;
    double* dst = Ec + (c + 1) * kMdEcStride;
    for (int t = 0; t <= c + 1; ++t) {
      double v = 0.0;
      if (t > 0) v += sign_c * iq * src[t - 1];
      if (t + 1 <= c) v += sign_c * static_cast<double>(t + 1) * src[t + 1];
      dst[t] = v;
    }
  }
}

// Cooperative single-operator FP64 F12 geminal primitive preparation (zero hard g*T cutoff).
// `scratch` has >= 27 * (order + 1) doubles (Phase-1 union has >= 64 * (order + 1) doubles).
template <int BlockThreads>
__device__ __forceinline__ void md_prepare_prim_geminal(
    int lane, int la, int lb, int lc, int order, int op, bool need_E, double pa_x, double pa_y,
    double pa_z, double pb_x, double pb_y, double pb_z, double ip, double iq, double rho, double T,
    const MdDeviceSlater& slater, double* s_E0, double* s_E1, double* s_E2, double* s_Ec,
    double* scratch, double* s_F) {
  const int ord_stride = order + 1;
  const bool linear = (op == 0 || op == 1);
  const bool valid_op = (op >= 0 && op <= 3);
  if (linear) {
    if (lane < 6) {
      double* out_i = scratch + lane * ord_stride;
      double* boys_i = scratch + (6 + lane) * ord_stride;
      const double z = slater.exponent[lane];
      const double w = slater.coefficient[lane];
      MdGaussianSeed seed;
      const bool ok_seed = valid_op && ::isfinite(w) && md_prepare_gaussian_seed(T, rho, z, seed);
      bool ok = false;
      if (ok_seed) {
        ok = (op == 0) ? md_gaussian_power_moments(order, T, seed, false, out_i)
                       : md_gaussian_over_r_shmem(order, T, seed, boys_i, out_i);
      }
      for (int n = 0; n <= order; ++n) out_i[n] = ok ? (out_i[n] * w) : NAN;
    }
  } else {
    if (lane < 21) {
      double* out_p = scratch + lane * ord_stride;
      const int i = kMdPairI[lane];
      const int j = kMdPairJ[lane];
      const double zi = slater.exponent[i];
      const double zj = slater.exponent[j];
      const double z = zi + zj;
      double w = slater.coefficient[i] * slater.coefficient[j];
      if (i != j) w *= 2.0;
      if (op == 3) w *= (4.0 * zi * zj);
      MdGaussianSeed seed;
      const bool ok_seed = valid_op && ::isfinite(zi) && zi >= 0.0 && ::isfinite(zj) && zj >= 0.0 &&
                           ::isfinite(w) && md_prepare_gaussian_seed(T, rho, z, seed);
      const bool ok = ok_seed && md_gaussian_power_moments(order, T, seed, op == 3, out_p);
      for (int n = 0; n <= order; ++n) out_p[n] = ok ? (out_p[n] * w) : NAN;
    }
  }
  if (lane == 27) {
    if (need_E) md_build_E_1d(la, lb, pa_x, pb_x, ip, s_E0);
  } else if (lane == 28) {
    if (need_E) md_build_E_1d(la, lb, pa_y, pb_y, ip, s_E1);
  } else if (lane == 29) {
    if (need_E) md_build_E_1d(la, lb, pa_z, pb_z, ip, s_E2);
  } else if (lane == 30) {
    md_build_Ec_1d(lc, iq, -1.0, s_Ec);
  }
  md_block_sync<BlockThreads>();

  if (lane <= order) {
    const int n = lane;
    const int count = linear ? 6 : 21;
    double s = 0.0, c = 0.0;
    for (int k = 0; k < count; ++k) md_kahan_add(scratch[k * ord_stride + n], s, c);
    s_F[n] = s;
  }
  md_block_sync<BlockThreads>();
}

// Cooperative single-operator 106-bit DD F12 geminal primitive preparation (zero hard g*T cutoff).
// `scratch` has >= 64 * (order + 1) doubles (42 for 21 DD outputs or 24 for 6 DD outputs+Boys).
template <int BlockThreads>
__device__ __forceinline__ void md_prepare_prim_geminal_dd(
    int lane, int la, int lb, int lc, int order, int op, bool need_E, double pa_x, double pa_y,
    double pa_z, double pb_x, double pb_y, double pb_z, double ip, double iq, double rho, MdDD T_dd,
    const MdDeviceSlater& slater, double* s_E0, double* s_E1, double* s_E2, double* s_Ec,
    double* scratch, double* s_F_hi, double* s_F_lo) {
  constexpr MdDD kSqrtPi{0x1.c5bf891b4ef6bp+0, -0x1.618f13eb7ca89p-54};
  const int ord_stride = order + 1;
  const bool linear = (op == 0 || op == 1);
  double* sc_hi = scratch;
  double* sc_lo = scratch + 21 * ord_stride;
  const MdDD rho_dd{rho, 0.0};

  const bool valid_op = (op >= 0 && op <= 3);
  if (linear) {
    if (lane < 6) {
      double* out_hi = sc_hi + lane * ord_stride;
      double* out_lo = sc_lo + lane * ord_stride;
      double* b_hi = scratch + (42 + lane) * ord_stride;
      double* b_lo = scratch + (48 + lane) * ord_stride;
      const double z_val = slater.exponent[lane];
      const double w_val = slater.coefficient[lane];
      const bool seed_ok = valid_op && ::isfinite(w_val) && ::isfinite(z_val) && z_val >= 0.0 &&
                           ::isfinite(rho) && rho > 0.0 && ::isfinite(T_dd.hi) &&
                           ::isfinite(T_dd.lo) && T_dd.hi >= 0.0;
      const MdDD z_dd{z_val, 0.0};
      const MdDD w_dd{w_val, 0.0};
      const MdDD den = md_dd_add(rho_dd, z_dd);
      const MdDD g = md_dd_div(z_dd, den);
      const MdDD h = md_dd_div(rho_dd, den);
      const MdDD gT = md_dd_mul(g, T_dd);
      if (!seed_ok || !::isfinite(den.hi) || den.hi <= 0.0 || !::isfinite(gT.hi) ||
          !::isfinite(gT.lo)) {
        for (int n = 0; n <= order; ++n) {
          out_hi[n] = NAN;
          out_lo[n] = 0.0;
        }
      } else {
        const MdDD dec = md_dd_exp({-gT.hi, -gT.lo});
        if (op == 0) {
          const MdDD inv_s = md_dd_sqrt(md_dd_div({1.0, 0.0}, den));
          const MdDD base =
              md_dd_mul(md_dd_mul(md_dd_mul_d(kSqrtPi, 0.5), inv_s), md_dd_mul(h, dec));
          MdDD pw{1.0, 0.0};
          for (int n = 0; n <= order; ++n) {
            const MdDD v = md_dd_mul(w_dd, md_dd_mul(base, pw));
            out_hi[n] = v.hi;
            out_lo[n] = v.lo;
            pw = md_dd_mul(pw, g);
          }
        } else {
          const bool ok_b = md_boys_dd(order, md_dd_mul(h, T_dd), b_hi, b_lo);
          if (!ok_b) {
            for (int n = 0; n <= order; ++n) {
              out_hi[n] = NAN;
              out_lo[n] = 0.0;
            }
          } else {
            const MdDD h_dec_w = md_dd_mul(w_dd, md_dd_mul(h, dec));
            for (int n = 0; n <= order; ++n) {
              const MdDD v = md_dd_mul(h_dec_w, {b_hi[0], b_lo[0]});
              out_hi[n] = v.hi;
              out_lo[n] = v.lo;
              const int rem = order - n;
              for (int k = 0; k < rem; ++k) {
                const MdDD bk = md_dd_add(md_dd_mul(g, {b_hi[k], b_lo[k]}),
                                          md_dd_mul(h, {b_hi[k + 1], b_lo[k + 1]}));
                b_hi[k] = bk.hi;
                b_lo[k] = bk.lo;
              }
            }
          }
        }
      }
    }
  } else {
    if (lane < 21) {
      double* out_hi = sc_hi + lane * ord_stride;
      double* out_lo = sc_lo + lane * ord_stride;
      const int i = kMdPairI[lane];
      const int j = kMdPairJ[lane];
      const double zi_val = slater.exponent[i];
      const double zj_val = slater.exponent[j];
      const double ci_val = slater.coefficient[i];
      const double cj_val = slater.coefficient[j];
      const bool seed_ok = valid_op && ::isfinite(zi_val) && zi_val >= 0.0 && ::isfinite(zj_val) &&
                           zj_val >= 0.0 && ::isfinite(ci_val) && ::isfinite(cj_val) &&
                           ::isfinite(rho) && rho > 0.0 && ::isfinite(T_dd.hi) &&
                           ::isfinite(T_dd.lo) && T_dd.hi >= 0.0;
      const MdDD zi{zi_val, 0.0};
      const MdDD zj{zj_val, 0.0};
      const MdDD z_dd = md_dd_add(zi, zj);
      MdDD w_dd = md_dd_two_prod(ci_val, cj_val);
      if (i != j) w_dd = {__dmul_rn(2.0, w_dd.hi), __dmul_rn(2.0, w_dd.lo)};
      if (op == 3) w_dd = md_dd_mul(w_dd, md_dd_mul_d(md_dd_mul(zi, zj), 4.0));
      const MdDD den = md_dd_add(rho_dd, z_dd);
      const MdDD g = md_dd_div(z_dd, den);
      const MdDD h = md_dd_div(rho_dd, den);
      const MdDD gT = md_dd_mul(g, T_dd);
      if (!seed_ok || !::isfinite(w_dd.hi) || !::isfinite(z_dd.hi) || z_dd.hi < 0.0 ||
          !::isfinite(den.hi) || den.hi <= 0.0 || !::isfinite(gT.hi) || !::isfinite(gT.lo)) {
        for (int n = 0; n <= order; ++n) {
          out_hi[n] = NAN;
          out_lo[n] = 0.0;
        }
      } else {
        const MdDD dec = md_dd_exp({-gT.hi, -gT.lo});
        const MdDD inv = md_dd_div({1.0, 0.0}, den);
        const MdDD base =
            md_dd_mul(md_dd_mul(md_dd_mul_d(kSqrtPi, 0.5), md_dd_sqrt(inv)), md_dd_mul(h, dec));
        const MdDD c15_hT = md_dd_add({1.5, 0.0}, md_dd_mul(h, T_dd));
        MdDD pw{1.0, 0.0};
        MdDD prev_pw{0.0, 0.0};
        for (int n = 0; n <= order; ++n) {
          MdDD v;
          if (op == 2) {
            v = md_dd_mul(w_dd, md_dd_mul(base, pw));
          } else {
            const MdDD inner = md_dd_sub(
                md_dd_mul(c15_hT, pw), md_dd_mul(md_dd_mul_d(h, static_cast<double>(n)), prev_pw));
            v = md_dd_mul(w_dd, md_dd_mul(md_dd_mul(base, inner), inv));
          }
          out_hi[n] = v.hi;
          out_lo[n] = v.lo;
          prev_pw = pw;
          pw = md_dd_mul(pw, g);
        }
      }
    }
  }
  if (lane == 27) {
    if (need_E) md_build_E_1d(la, lb, pa_x, pb_x, ip, s_E0);
  } else if (lane == 28) {
    if (need_E) md_build_E_1d(la, lb, pa_y, pb_y, ip, s_E1);
  } else if (lane == 29) {
    if (need_E) md_build_E_1d(la, lb, pa_z, pb_z, ip, s_E2);
  } else if (lane == 30) {
    md_build_Ec_1d(lc, iq, -1.0, s_Ec);
  }
  md_block_sync<BlockThreads>();

  if (lane <= order) {
    const int n = lane;
    const int count = linear ? 6 : 21;
    MdDD s{0.0, 0.0};
    for (int k = 0; k < count; ++k) {
      const int idx = k * ord_stride + n;
      s = md_dd_add(s, {sc_hi[idx], sc_lo[idx]});
    }
    s_F_hi[n] = s.hi;
    s_F_lo[n] = s.lo;
  }
  md_block_sync<BlockThreads>();
}

template <int BlockThreads>
__device__ __forceinline__ void md_prepare_prim_coulomb(int lane, int la, int lb, int lc, int order,
                                                        bool need_E, double pa_x, double pa_y,
                                                        double pa_z, double pb_x, double pb_y,
                                                        double pb_z, double ip, double iq, double T,
                                                        double* s_E0, double* s_E1, double* s_E2,
                                                        double* s_Ec, double* s_F) {
  if (lane == 0) {
    if (!range_detail::long_moments<double>(static_cast<unsigned>(order), T, 1.0, s_F)) {
      for (int n = 0; n <= order; ++n) s_F[n] = NAN;
    }
  } else if (lane == 1) {
    if (need_E) md_build_E_1d(la, lb, pa_x, pb_x, ip, s_E0);
  } else if (lane == 2) {
    if (need_E) md_build_E_1d(la, lb, pa_y, pb_y, ip, s_E1);
  } else if (lane == 3) {
    if (need_E) md_build_E_1d(la, lb, pa_z, pb_z, ip, s_E2);
  } else if (lane == 4) {
    md_build_Ec_1d(lc, iq, -1.0, s_Ec);
  }
  md_block_sync<BlockThreads>();
}

template <int BlockThreads>
__device__ __forceinline__ void md_prepare_prim_coulomb_dd(
    int lane, int la, int lb, int lc, int order, bool need_E, double pa_x, double pa_y, double pa_z,
    double pb_x, double pb_y, double pb_z, double ip, double iq, MdDD T_dd, double* s_E0,
    double* s_E1, double* s_E2, double* s_Ec, double* s_F_hi, double* s_F_lo) {
  if (lane == 0) {
    if (!md_boys_dd(order, T_dd, s_F_hi, s_F_lo)) {
      for (int n = 0; n <= order; ++n) {
        s_F_hi[n] = NAN;
        s_F_lo[n] = 0.0;
      }
    }
  } else if (lane == 1) {
    if (need_E) md_build_E_1d(la, lb, pa_x, pb_x, ip, s_E0);
  } else if (lane == 2) {
    if (need_E) md_build_E_1d(la, lb, pa_y, pb_y, ip, s_E1);
  } else if (lane == 3) {
    if (need_E) md_build_E_1d(la, lb, pa_z, pb_z, ip, s_E2);
  } else if (lane == 4) {
    md_build_Ec_1d(lc, iq, -1.0, s_Ec);
  }
  md_block_sync<BlockThreads>();
}

// Parallel FP64 McMurchie-Davidson R_{t,u,v}^{(0)} builder (always lands final R in buf0).
template <int BlockThreads>
__device__ __forceinline__ double* md_build_R_table(int lane, int M, double pc_x, double pc_y,
                                                    double pc_z, double neg2rho, double scale,
                                                    const double* F, double* s_pow_n, double* buf0,
                                                    double* buf1) {
  if (lane == 0) {
    double pw = scale;
    for (int n = 0; n <= M; ++n) {
      s_pow_n[n] = pw;
      pw *= neg2rho;
    }
    buf0[0] = s_pow_n[M] * F[M];
  }
  md_block_sync<BlockThreads>();

  double* prev = buf0;
  double* next = buf1;
  for (int n = M - 1; n >= 0; --n) {
    const int s_max = M - n;
    const int count = kMdTab.tet_off[s_max + 1];
    for (int idx = 1 + lane; idx < count; idx += BlockThreads) {
      const int t = kMdTab.tuv_t[idx];
      const int u = kMdTab.tuv_u[idx];
      const int v = kMdTab.tuv_v[idx];
      double val;
      if (t > 0) {
        val = pc_x * prev[md_tuv_idx(t - 1, u, v)];
        if (t > 1) val += static_cast<double>(t - 1) * prev[md_tuv_idx(t - 2, u, v)];
      } else if (u > 0) {
        val = pc_y * prev[md_tuv_idx(0, u - 1, v)];
        if (u > 1) val += static_cast<double>(u - 1) * prev[md_tuv_idx(0, u - 2, v)];
      } else {
        val = pc_z * prev[md_tuv_idx(0, 0, v - 1)];
        if (v > 1) val += static_cast<double>(v - 1) * prev[md_tuv_idx(0, 0, v - 2)];
      }
      next[idx] = val;
    }
    if (lane == 0) next[0] = s_pow_n[n] * F[n];
    md_block_sync<BlockThreads>();
    double* tmp = prev;
    prev = next;
    next = tmp;
  }
  if (prev != buf0) {
    const int count = kMdTab.tet_off[M + 1];
    for (int idx = lane; idx < count; idx += BlockThreads) buf0[idx] = prev[idx];
    md_block_sync<BlockThreads>();
  }
  return buf0;
}

// Parallel 106-bit DD McMurchie-Davidson R_{t,u,v}^{(0)} builder (always lands FP64 R in
// phase1_buf).
template <int BlockThreads>
__device__ __forceinline__ double* md_build_R_table_dd(int lane, int M, double pc_x, double pc_y,
                                                       double pc_z, double neg2rho, double scale,
                                                       const double* F_hi, const double* F_lo,
                                                       double* s_pow_hi, double* s_pow_lo,
                                                       double* phase1_buf, std::size_t r_stride) {
  double* b0_hi = phase1_buf;
  double* b0_lo = phase1_buf + r_stride;
  double* b1_hi = phase1_buf + 2 * r_stride;
  double* b1_lo = phase1_buf + 3 * r_stride;

  if (lane == 0) {
    MdDD pw{scale, 0.0};
    for (int n = 0; n <= M; ++n) {
      s_pow_hi[n] = pw.hi;
      s_pow_lo[n] = pw.lo;
      pw = md_dd_mul_d(pw, neg2rho);
    }
    const MdDD v0 = md_dd_mul({s_pow_hi[M], s_pow_lo[M]}, {F_hi[M], F_lo[M]});
    b0_hi[0] = v0.hi;
    b0_lo[0] = v0.lo;
  }
  md_block_sync<BlockThreads>();

  double* prev_hi = b0_hi;
  double* prev_lo = b0_lo;
  double* next_hi = b1_hi;
  double* next_lo = b1_lo;
  for (int n = M - 1; n >= 0; --n) {
    const int s_max = M - n;
    const int count = kMdTab.tet_off[s_max + 1];
    for (int idx = 1 + lane; idx < count; idx += BlockThreads) {
      const int t = kMdTab.tuv_t[idx];
      const int u = kMdTab.tuv_u[idx];
      const int v = kMdTab.tuv_v[idx];
      MdDD val;
      if (t > 0) {
        const int i1 = md_tuv_idx(t - 1, u, v);
        val = md_dd_mul_d({prev_hi[i1], prev_lo[i1]}, pc_x);
        if (t > 1) {
          const int i2 = md_tuv_idx(t - 2, u, v);
          val = md_dd_add(val, md_dd_mul_d({prev_hi[i2], prev_lo[i2]}, static_cast<double>(t - 1)));
        }
      } else if (u > 0) {
        const int i1 = md_tuv_idx(0, u - 1, v);
        val = md_dd_mul_d({prev_hi[i1], prev_lo[i1]}, pc_y);
        if (u > 1) {
          const int i2 = md_tuv_idx(0, u - 2, v);
          val = md_dd_add(val, md_dd_mul_d({prev_hi[i2], prev_lo[i2]}, static_cast<double>(u - 1)));
        }
      } else {
        const int i1 = md_tuv_idx(0, 0, v - 1);
        val = md_dd_mul_d({prev_hi[i1], prev_lo[i1]}, pc_z);
        if (v > 1) {
          const int i2 = md_tuv_idx(0, 0, v - 2);
          val = md_dd_add(val, md_dd_mul_d({prev_hi[i2], prev_lo[i2]}, static_cast<double>(v - 1)));
        }
      }
      next_hi[idx] = val.hi;
      next_lo[idx] = val.lo;
    }
    if (lane == 0) {
      const MdDD vn = md_dd_mul({s_pow_hi[n], s_pow_lo[n]}, {F_hi[n], F_lo[n]});
      next_hi[0] = vn.hi;
      next_lo[0] = vn.lo;
    }
    md_block_sync<BlockThreads>();
    double* th = prev_hi;
    prev_hi = next_hi;
    next_hi = th;
    double* tl = prev_lo;
    prev_lo = next_lo;
    next_lo = tl;
  }
  if (prev_hi != b0_hi) {
    const int count = kMdTab.tet_off[M + 1];
    for (int idx = lane; idx < count; idx += BlockThreads) b0_hi[idx] = prev_hi[idx];
    md_block_sync<BlockThreads>();
  }
  return b0_hi;
}

template <int BlockThreads>
__device__ __forceinline__ void md_build_Jc(int lane, int j_order, int cx, int cy, int cz,
                                            const double* s_Ec, const double* R, double* s_Jc) {
  const int j_cnt = kMdTab.tet_off[j_order + 1];
  const double* Ecx = s_Ec + cx * kMdEcStride;
  const double* Ecy = s_Ec + cy * kMdEcStride;
  const double* Ecz = s_Ec + cz * kMdEcStride;
  const int t0 = cx & 1;
  const int u0 = cy & 1;
  const int v0 = cz & 1;

  for (int idx = lane; idx < j_cnt; idx += BlockThreads) {
    const int t = kMdTab.tuv_t[idx];
    const int u = kMdTab.tuv_u[idx];
    const int v = kMdTab.tuv_v[idx];
    double acc = 0.0;
    for (int tp = t0; tp <= cx; tp += 2) {
      const double ex = Ecx[tp];
      const int T = t + tp;
      for (int up = u0; up <= cy; up += 2) {
        const double exy = ex * Ecy[up];
        const int U = u + up;
        for (int vp = v0; vp <= cz; vp += 2) {
          acc += exy * Ecz[vp] * R[md_tuv_idx(T, U, v + vp)];
        }
      }
    }
    s_Jc[idx] = acc;
  }
  md_block_sync<BlockThreads>();
}

// ============================================================================
// Exact Dynamic Shared Memory Planner (derivative buckets for l <= 6)
// ============================================================================

inline int md_vz_fwd_size(int la, int lb) noexcept {
  const int lab = la + lb;
  int sz = 0;
  for (int az = 0; az <= la; ++az) {
    for (int bz = 0; bz <= lb; ++bz) {
      const int smax = lab - (az + bz);
      sz += ((smax + 1) * (smax + 2)) >> 1;
    }
  }
  return sz;
}

inline int md_vz0_deriv_size(int la, int lb) noexcept {
  const int lab = la + lb;
  int sz = 0;
  for (int az = 0; az <= la; ++az) {
    for (int bz = 0; bz <= lb; ++bz) {
      const int smax = lab - (az + bz);
      sz += ((smax + 2) * (smax + 3)) >> 1;
    }
  }
  return sz;
}

struct MdDerivShmemLayout {
  std::size_t off_E0{0}, off_E1{0}, off_E2{0}, off_Ec{0}, off_R0{0}, off_R1{0}, r_stride{0},
      off_Jc{0}, off_Vz0{0}, off_VzA{0}, off_VzB{0}, off_VzC{0}, total_bytes{0};
};

struct MdBucketMetrics {
  int max_r_elems{1};
  int max_e_elems{1};
  int max_j_elems{1};
  int max_vz_elems{1};
  int max_vz0_elems{1};

  void include_deriv(int la, int lb, int lc, bool need_stg) noexcept {
    const int M = la + lb + lc + 1;
    int r_e = md_tet_count(M + 1);
    if (need_stg) r_e = std::max(r_e, 16 * (M + 1));
    max_r_elems = std::max(max_r_elems, r_e);
    max_e_elems = std::max(max_e_elems, (la + 2) * (lb + 2) * (la + lb + 2));
    max_j_elems = std::max(max_j_elems, md_tet_count(la + lb + 2));
    max_vz0_elems = std::max(max_vz0_elems, md_vz0_deriv_size(la, lb));
    max_vz_elems = std::max(max_vz_elems, md_vz_fwd_size(la, lb));
  }
};

// Phase-1 (4 * r_stride for DD R-table / STG moments) overlays Phase-2 (R0 + Jc + Vz0/A/B/C).
inline MdDerivShmemLayout build_md_deriv_shmem(const MdBucketMetrics& m) noexcept {
  MdDerivShmemLayout L{};
  std::size_t cur = 0;
  auto take = [&](std::size_t n) {
    const std::size_t p = cur;
    cur += n;
    return p;
  };
  L.off_E0 = take(static_cast<std::size_t>(m.max_e_elems));
  L.off_E1 = take(static_cast<std::size_t>(m.max_e_elems));
  L.off_E2 = take(static_cast<std::size_t>(m.max_e_elems));
  L.off_Ec = take(kMdEcStride * kMdEcStride);
  L.r_stride = static_cast<std::size_t>(m.max_r_elems);
  L.off_R0 = cur;
  L.off_R1 = cur + L.r_stride;
  L.off_Jc = cur + L.r_stride;
  L.off_Vz0 = L.off_Jc + static_cast<std::size_t>(m.max_j_elems);
  L.off_VzA = L.off_Vz0 + static_cast<std::size_t>(m.max_vz0_elems);
  L.off_VzB = L.off_VzA + static_cast<std::size_t>(m.max_vz_elems);
  L.off_VzC = L.off_VzB + static_cast<std::size_t>(m.max_vz_elems);
  const std::size_t phase1_end = L.off_R0 + 4 * L.r_stride;
  const std::size_t phase2_end = L.off_VzC + static_cast<std::size_t>(m.max_vz_elems);
  L.total_bytes = std::max(phase1_end, phase2_end) * sizeof(double);
  return L;
}

template <class KernelPtr>
inline void ensure_md_dyn_shmem(KernelPtr kernel, std::size_t bytes) {
  if (bytes > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("df_i_md_cuda: requested dynamic shared memory exceeds int range");
  }
  cudaFuncAttributes attr{};
  const cudaError_t qst = cudaFuncGetAttributes(&attr, kernel);
  if (qst != cudaSuccess) {
    throw std::runtime_error(std::string("df_i_md_cuda: cudaFuncGetAttributes: ") +
                             cudaGetErrorString(qst));
  }
  if (bytes <= static_cast<std::size_t>(attr.maxDynamicSharedSizeBytes)) return;
  const cudaError_t st = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(bytes));
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string("df_i_md_cuda: cudaFuncSetAttribute(shmem=") +
                             std::to_string(bytes) + "): " + cudaGetErrorString(st));
  }
}

// ============================================================================
// Weighted 3-Center Derivative Contraction from J_c[t, u, v] (l <= 6)
// ============================================================================

template <int BlockThreads>
__device__ __forceinline__ void md_contract_weighted_from_Jc(
    int lane, int la, int lb, int na, int nb, int nc, int c_idx, int n_azbz, int total_vz0,
    double alpha, double beta, const double* s_E0, const double* s_E1, const double* s_E2,
    const double* Jc_ptr, const int* s_vz0_off, const int* s_vza_off, double* s_Vz0, double* s_VzA,
    double* s_VzB, double* s_VzC, const double* W_base, double (&g_sum)[9], double (&g_corr)[9]) {
  const int lab = la + lb;
  const int z_stride = lb + 1;
  const int e_b_stride = lb + 2;
  const int t_stride = lab + 2;
  const double two_a = 2.0 * alpha;
  const double two_b = 2.0 * beta;

  for (int idx = lane; idx < total_vz0; idx += BlockThreads) {
    int lo = 0, hi = n_azbz;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_vz0_off[mid] <= idx)
        lo = mid;
      else
        hi = mid;
    }
    const int tu = idx - s_vz0_off[lo];
    const int az = lo / z_stride;
    const int bz = lo - az * z_stride;
    const int t = kMdTab.tu_t[tu];
    const int u = kMdTab.tu_u[tu];
    const int zsum = az + bz;
    const double* Ez = s_E2 + (az * e_b_stride + bz) * t_stride;
    double acc0 = 0.0;
    for (int v = 0; v <= zsum; ++v) acc0 += Ez[v] * Jc_ptr[md_tuv_idx(t, u, v)];
    s_Vz0[idx] = acc0;

    if (t + u + zsum <= lab) {
      const int a_idx = s_vza_off[lo] + tu;
      double accC = 0.0;
      for (int v = 0; v <= zsum; ++v) accC -= Ez[v] * Jc_ptr[md_tuv_idx(t, u, v + 1)];
      s_VzC[a_idx] = accC;

      const double* Ez_p = s_E2 + ((az + 1) * e_b_stride + bz) * t_stride;
      const double* Ez_m = (az > 0) ? (s_E2 + ((az - 1) * e_b_stride + bz) * t_stride) : nullptr;
      const double d_az = static_cast<double>(az);
      double accA = 0.0;
      for (int v = 0; v <= zsum + 1; ++v) {
        double e_der = two_a * Ez_p[v];
        if (az > 0 && v < zsum) e_der -= d_az * Ez_m[v];
        accA += e_der * Jc_ptr[md_tuv_idx(t, u, v)];
      }
      s_VzA[a_idx] = accA;

      const double* Ez_bp = s_E2 + (az * e_b_stride + (bz + 1)) * t_stride;
      const double* Ez_bm = (bz > 0) ? (s_E2 + (az * e_b_stride + (bz - 1)) * t_stride) : nullptr;
      const double d_bz = static_cast<double>(bz);
      double accB = 0.0;
      for (int v = 0; v <= zsum + 1; ++v) {
        double e_derB = two_b * Ez_bp[v];
        if (bz > 0 && v < zsum) e_derB -= d_bz * Ez_bm[v];
        accB += e_derB * Jc_ptr[md_tuv_idx(t, u, v)];
      }
      s_VzB[a_idx] = accB;
    }
  }
  md_block_sync<BlockThreads>();

  const int nab = na * nb;
  for (int ab = lane; ab < nab; ab += BlockThreads) {
    const double w = W_base[ab * nc + c_idx];
    if (w == 0.0) continue;
    const int a = ab / nb;
    const int b = ab - a * nb;
    const int ax = kMdTab.cca_x[la][a], ay = kMdTab.cca_y[la][a], az = kMdTab.cca_z[la][a];
    const int bx = kMdTab.cca_x[lb][b], by = kMdTab.cca_y[lb][b], bz = kMdTab.cca_z[lb][b];
    const int tmax = ax + bx;
    const int umax = ay + by;

    const double* Ex = s_E0 + (ax * e_b_stride + bx) * t_stride;
    const double* Ex_p = s_E0 + ((ax + 1) * e_b_stride + bx) * t_stride;
    const double* Ex_m = (ax > 0) ? (s_E0 + ((ax - 1) * e_b_stride + bx) * t_stride) : nullptr;
    const double* Ex_bp = s_E0 + (ax * e_b_stride + (bx + 1)) * t_stride;
    const double* Ex_bm = (bx > 0) ? (s_E0 + (ax * e_b_stride + (bx - 1)) * t_stride) : nullptr;
    const double* Ey = s_E1 + (ay * e_b_stride + by) * t_stride;
    const double* Ey_p = s_E1 + ((ay + 1) * e_b_stride + by) * t_stride;
    const double* Ey_m = (ay > 0) ? (s_E1 + ((ay - 1) * e_b_stride + by) * t_stride) : nullptr;
    const double* Ey_bp = s_E1 + (ay * e_b_stride + (by + 1)) * t_stride;
    const double* Ey_bm = (by > 0) ? (s_E1 + (ay * e_b_stride + (by - 1)) * t_stride) : nullptr;

    const int zkey = az * z_stride + bz;
    const double* vz0 = s_Vz0 + s_vz0_off[zkey];
    const double* vzA = s_VzA + s_vza_off[zkey];
    const double* vzB = s_VzB + s_vza_off[zkey];
    const double* vzC = s_VzC + s_vza_off[zkey];
    const double d_ax = static_cast<double>(ax);
    const double d_ay = static_cast<double>(ay);
    const double d_bx = static_cast<double>(bx);
    const double d_by = static_cast<double>(by);

    double dAx = 0.0, dAy = 0.0, dAz = 0.0;
    double dBx = 0.0, dBy = 0.0, dBz = 0.0;
    double dCx = 0.0, dCy = 0.0, dCz = 0.0;

    for (int t = 0; t <= tmax + 1; ++t) {
      double e_dx = two_a * Ex_p[t];
      if (ax > 0 && t < tmax) e_dx -= d_ax * Ex_m[t];
      double e_dxB = two_b * Ex_bp[t];
      if (bx > 0 && t < tmax) e_dxB -= d_bx * Ex_bm[t];

      int tu0 = (t * (t + 1)) >> 1;
      int step0 = t + 2;
      double yt0 = 0.0;
      for (int u = 0; u <= umax; ++u) {
        yt0 += Ey[u] * vz0[tu0];
        tu0 += step0++;
      }
      dAx += e_dx * yt0;
      dBx += e_dxB * yt0;
      if (t > 0) dCx -= Ex[t - 1] * yt0;

      if (t <= tmax) {
        const double ex = Ex[t];
        int tu2 = (t * (t + 1)) >> 1;
        int step2 = t + 2;
        double ytAy = 0.0, ytBy = 0.0, ytCy = 0.0;
        double ytAz = 0.0, ytBz = 0.0, ytCz = 0.0;
        for (int u = 0; u <= umax; ++u) {
          const double ey = Ey[u];
          double e_dy = two_a * Ey_p[u];
          if (ay > 0 && u < umax) e_dy -= d_ay * Ey_m[u];
          double e_dyB = two_b * Ey_bp[u];
          if (by > 0 && u < umax) e_dyB -= d_by * Ey_bm[u];
          ytAy += e_dy * vz0[tu2];
          ytBy += e_dyB * vz0[tu2];
          ytAz += ey * vzA[tu2];
          ytBz += ey * vzB[tu2];
          ytCz += ey * vzC[tu2];
          const int tu_next = tu2 + step2;
          ytCy -= ey * vz0[tu_next];
          tu2 = tu_next;
          ++step2;
        }
        ytAy += (two_a * Ey_p[umax + 1]) * vz0[tu2];
        ytBy += (two_b * Ey_bp[umax + 1]) * vz0[tu2];
        dAy += ex * ytAy;
        dBy += ex * ytBy;
        dCy += ex * ytCy;
        dAz += ex * ytAz;
        dBz += ex * ytBz;
        dCz += ex * ytCz;
      }
    }
    md_kahan_add(w * dAx, g_sum[0], g_corr[0]);
    md_kahan_add(w * dAy, g_sum[1], g_corr[1]);
    md_kahan_add(w * dAz, g_sum[2], g_corr[2]);
    md_kahan_add(w * dBx, g_sum[3], g_corr[3]);
    md_kahan_add(w * dBy, g_sum[4], g_corr[4]);
    md_kahan_add(w * dBz, g_sum[5], g_corr[5]);
    md_kahan_add(w * dCx, g_sum[6], g_corr[6]);
    md_kahan_add(w * dCy, g_sum[7], g_corr[7]);
    md_kahan_add(w * dCz, g_sum[8], g_corr[8]);
  }
  md_block_sync<BlockThreads>();
}

// ============================================================================
// Kernel 1: L-Bucketed l <= 6 Weighted 3-Center Nuclear Derivative (single-op)
// ============================================================================

template <int BlockThreads, bool IsCoulombOnly>
__global__ void __launch_bounds__(BlockThreads) k_md_3c_deriv_bucket(
    int p0_shell, std::uint64_t n_tasks, std::uint64_t n_pair_cart,
    const std::uint64_t* __restrict__ tasks, const std::int32_t* __restrict__ pair_sa,
    const std::int32_t* __restrict__ pair_sb, const std::int32_t* __restrict__ pair_cart_offsets,
    const std::int32_t* __restrict__ slab_aux_cart_off, const std::int32_t* __restrict__ angular,
    const std::int32_t* __restrict__ atom, const std::int32_t* __restrict__ prim_offsets,
    const double* __restrict__ exponents, const double* __restrict__ radial,
    const double* __restrict__ centers, int op, MdDeviceSlater slater, MdDerivShmemLayout sh,
    const double* __restrict__ w_cart, double* __restrict__ d_grad, int* __restrict__ d_nonfinite) {
  extern __shared__ double dyn_mem[];
  __shared__ double s_F[kMdMaxOrder + 1];
  __shared__ double s_F_lo[kMdMaxOrder + 1];
  __shared__ double s_pow_n[kMdMaxOrder + 1];
  __shared__ double s_pow_lo[kMdMaxOrder + 1];
  __shared__ int s_vz0_off[kMdMaxAzBz + 1];
  __shared__ int s_vza_off[kMdMaxAzBz + 1];
  __shared__ std::uint32_t s_c_nz;

  const std::uint64_t task_id = static_cast<std::uint64_t>(blockIdx.x);
  if (task_id >= n_tasks) return;
  const int lane = static_cast<int>(threadIdx.x);

  const std::uint64_t task = tasks[task_id];
  const std::uint32_t pair_idx = static_cast<std::uint32_t>(task);
  const std::uint32_t sc_local = static_cast<std::uint32_t>(task >> 32);

  const std::int32_t sa = pair_sa[pair_idx];
  const std::int32_t sb = pair_sb[pair_idx];
  const std::int32_t sc = p0_shell + static_cast<std::int32_t>(sc_local);

  const int aa = atom[sa], ab_at = atom[sb], ac = atom[sc];
  const int la = angular[sa], lb = angular[sb], lc = angular[sc];
  const int na = md_cart_count(la), nb = md_cart_count(lb), nc = md_cart_count(lc);
  const int nab = na * nb;
  const int ncart = nab * nc;
  const int lab = la + lb;
  const int M = lab + lc + 1;

  const std::uint64_t block_off =
      static_cast<std::uint64_t>(slab_aux_cart_off[sc_local]) * n_pair_cart +
      static_cast<std::uint64_t>(pair_cart_offsets[pair_idx]) * static_cast<std::uint64_t>(nc);
  const double* wp = w_cart + block_off;

  if (lane == 0) s_c_nz = 0u;
  md_block_sync<BlockThreads>();

  std::uint32_t local_c = 0u;
  for (int idx = lane; idx < ncart; idx += BlockThreads) {
    const double w = wp[idx];
    if (!::isfinite(w)) {
      if (d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      local_c |= (1u << (idx % nc));
    } else if (w != 0.0) {
      local_c |= (1u << (idx % nc));
    }
  }
  if (local_c != 0u) atomicOr(&s_c_nz, local_c);
  md_block_sync<BlockThreads>();

  // Same-atom translational invariance yields zero nuclear gradient, only after scanning
  // Cartesian weights above so any non-finite transformed weight fails closed.
  if (aa == ab_at && aa == ac) return;

  const std::uint32_t c_mask = s_c_nz;
  if (c_mask == 0u) return;

  const int b_stride = lb + 1;
  const int n_azbz = (la + 1) * b_stride;
  if (lane == 0) {
    int o0 = 0, oa = 0;
    for (int az = 0; az <= la; ++az) {
      for (int bz = 0; bz <= lb; ++bz) {
        const int key = az * b_stride + bz;
        s_vz0_off[key] = o0;
        s_vza_off[key] = oa;
        const int smax = lab - (az + bz);
        o0 += ((smax + 2) * (smax + 3)) >> 1;
        oa += ((smax + 1) * (smax + 2)) >> 1;
      }
    }
    s_vz0_off[n_azbz] = o0;
    s_vza_off[n_azbz] = oa;
  }
  md_block_sync<BlockThreads>();
  const int total_vz0 = s_vz0_off[n_azbz];

  double* s_R0 = dyn_mem + sh.off_R0;
  double* s_R1 = dyn_mem + sh.off_R1;
  double* s_E0 = dyn_mem + sh.off_E0;
  double* s_E1 = dyn_mem + sh.off_E1;
  double* s_E2 = dyn_mem + sh.off_E2;
  double* s_Ec = dyn_mem + sh.off_Ec;
  double* s_Jc = dyn_mem + sh.off_Jc;
  double* s_Vz0 = dyn_mem + sh.off_Vz0;
  double* s_VzA = dyn_mem + sh.off_VzA;
  double* s_VzB = dyn_mem + sh.off_VzB;
  double* s_VzC = dyn_mem + sh.off_VzC;

  const double Ax = centers[3 * sa + 0], Ay = centers[3 * sa + 1], Az = centers[3 * sa + 2];
  const double Bx = centers[3 * sb + 0], By = centers[3 * sb + 1], Bz = centers[3 * sb + 2];
  const double Cx = centers[3 * sc + 0], Cy = centers[3 * sc + 1], Cz = centers[3 * sc + 2];
  const double abx = Ax - Bx, aby = Ay - By, abz = Az - Bz;
  const double ab2 = abx * abx + aby * aby + abz * abz;
  if (!::isfinite(ab2) || !::isfinite(Ax) || !::isfinite(Ay) || !::isfinite(Az) ||
      !::isfinite(Bx) || !::isfinite(By) || !::isfinite(Bz) || !::isfinite(Cx) || !::isfinite(Cy) ||
      !::isfinite(Cz)) {
    if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
    return;
  }

  const int fa = prim_offsets[sa], ca = prim_offsets[sa + 1] - fa;
  const int fb = prim_offsets[sb], cb = prim_offsets[sb + 1] - fb;
  const int fc = prim_offsets[sc], cc = prim_offsets[sc + 1] - fc;

  double g_sum[9]{}, g_corr[9]{};

  for (int ia = 0; ia < ca; ++ia) {
    const double alpha = exponents[fa + ia];
    const double ra = radial[fa + ia];
    if (!::isfinite(alpha) || alpha <= 0.0 || !::isfinite(ra)) {
      if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      return;
    }
    if (ra == 0.0) continue;
    for (int ib = 0; ib < cb; ++ib) {
      const double beta = exponents[fb + ib];
      const double rb = radial[fb + ib];
      if (!::isfinite(beta) || beta <= 0.0 || !::isfinite(rb)) {
        if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
        return;
      }
      if (rb == 0.0) continue;
      const double p = alpha + beta;
      const double a_hi = (alpha >= beta) ? alpha : beta;
      const double a_lo = (alpha >= beta) ? beta : alpha;
      const double mu_ab = a_lo / (1.0 + a_lo / a_hi);
      const double decay = mu_ab * ab2;
      if (!::isfinite(p) || p <= 0.0 || !::isfinite(mu_ab) || !::isfinite(decay) || decay < 0.0) {
        if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
        return;
      }
      const double ip = 0.5 / p;
      const double pa_x = -beta / p * abx, pa_y = -beta / p * aby, pa_z = -beta / p * abz;
      const double pb_x = alpha / p * abx, pb_y = alpha / p * aby, pb_z = alpha / p * abz;
      const double pc_x = Ax - Cx + pa_x, pc_y = Ay - Cy + pa_y, pc_z = Az - Cz + pa_z;
      const double pc2 = pc_x * pc_x + pc_y * pc_y + pc_z * pc_z;

      bool e_ready = false;

      for (int ic = 0; ic < cc; ++ic) {
        const double gamma = exponents[fc + ic];
        const double rc = radial[fc + ic];
        if (!::isfinite(gamma) || gamma <= 0.0 || !::isfinite(rc)) {
          if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
          return;
        }
        if (rc == 0.0) continue;
        const double q = gamma;
        const double iq = 0.5 / q;
        const double pq_hi = (p >= q) ? p : q;
        const double pq_lo = (p >= q) ? q : p;
        const double rho = pq_lo / (1.0 + pq_lo / pq_hi);
        const double T = rho * pc2;
        const double sqrt_pq = ::sqrt(pq_hi) * ::sqrt(1.0 + pq_lo / pq_hi);
        double scale = 0.0;
        if (!::isfinite(rho) || rho <= 0.0 || !::isfinite(T) || T < 0.0 ||
            !md_compute_prim_scale_3c(ra, rb, rc, p, q, sqrt_pq, pq_hi, pq_lo, decay, scale)) {
          if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
          return;
        }
        if (scale == 0.0) continue;
        const bool need_E = !e_ready;
        const bool use_dd = (M >= kMdDdOrderThreshold) && (T > kMdDdTThreshold);

        if (use_dd) {
          const MdDD T_dd = md_dd_mul({rho, 0.0}, md_dd_pc2(pc_x, pc_y, pc_z));
          if constexpr (IsCoulombOnly) {
            md_prepare_prim_coulomb_dd<BlockThreads>(lane, la, lb, lc, M, need_E, pa_x, pa_y, pa_z,
                                                     pb_x, pb_y, pb_z, ip, iq, T_dd, s_E0, s_E1,
                                                     s_E2, s_Ec, s_F, s_F_lo);
          } else {
            md_prepare_prim_geminal_dd<BlockThreads>(
                lane, la, lb, lc, M, op, need_E, pa_x, pa_y, pa_z, pb_x, pb_y, pb_z, ip, iq, rho,
                T_dd, slater, s_E0, s_E1, s_E2, s_Ec, s_R0, s_F, s_F_lo);
          }
        } else {
          if constexpr (IsCoulombOnly) {
            md_prepare_prim_coulomb<BlockThreads>(lane, la, lb, lc, M, need_E, pa_x, pa_y, pa_z,
                                                  pb_x, pb_y, pb_z, ip, iq, T, s_E0, s_E1, s_E2,
                                                  s_Ec, s_F);
          } else {
            md_prepare_prim_geminal<BlockThreads>(lane, la, lb, lc, M, op, need_E, pa_x, pa_y, pa_z,
                                                  pb_x, pb_y, pb_z, ip, iq, rho, T, slater, s_E0,
                                                  s_E1, s_E2, s_Ec, s_R0, s_F);
          }
        }
        e_ready = true;

        const double* R =
            use_dd ? md_build_R_table_dd<BlockThreads>(lane, M, pc_x, pc_y, pc_z, -2.0 * rho, scale,
                                                       s_F, s_F_lo, s_pow_n, s_pow_lo, s_R0,
                                                       sh.r_stride)
                   : md_build_R_table<BlockThreads>(lane, M, pc_x, pc_y, pc_z, -2.0 * rho, scale,
                                                    s_F, s_pow_n, s_R0, s_R1);

        for (int c = 0; c < nc; ++c) {
          if ((c_mask & (1u << c)) == 0u) continue;
          const double* Jc_ptr = R;
          if (lc > 0) {
            const int cx = kMdTab.cca_x[lc][c], cy = kMdTab.cca_y[lc][c], cz = kMdTab.cca_z[lc][c];
            md_build_Jc<BlockThreads>(lane, lab + 1, cx, cy, cz, s_Ec, R, s_Jc);
            Jc_ptr = s_Jc;
          }
          md_contract_weighted_from_Jc<BlockThreads>(
              lane, la, lb, na, nb, nc, c, n_azbz, total_vz0, alpha, beta, s_E0, s_E1, s_E2, Jc_ptr,
              s_vz0_off, s_vza_off, s_Vz0, s_VzA, s_VzB, s_VzC, wp, g_sum, g_corr);
        }
      }
    }
  }

  double reduced[9]{};
  md_block_reduce_sum<BlockThreads, 9>(lane, g_sum, reduced);
  if (lane == 0) {
    const double dAx = reduced[0], dAy = reduced[1], dAz = reduced[2];
    const double dBx = reduced[3], dBy = reduced[4], dBz = reduced[5];
    const double dCx = reduced[6], dCy = reduced[7], dCz = reduced[8];
    if (!::isfinite(dAx) || !::isfinite(dAy) || !::isfinite(dAz) || !::isfinite(dBx) ||
        !::isfinite(dBy) || !::isfinite(dBz) || !::isfinite(dCx) || !::isfinite(dCy) ||
        !::isfinite(dCz)) {
      if (d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      return;
    }
    const std::size_t off_a = static_cast<std::size_t>(aa) * 3;
    const std::size_t off_b = static_cast<std::size_t>(ab_at) * 3;
    const std::size_t off_c = static_cast<std::size_t>(ac) * 3;
    atomicAdd(&d_grad[off_a + 0], dAx);
    atomicAdd(&d_grad[off_a + 1], dAy);
    atomicAdd(&d_grad[off_a + 2], dAz);
    atomicAdd(&d_grad[off_b + 0], dBx);
    atomicAdd(&d_grad[off_b + 1], dBy);
    atomicAdd(&d_grad[off_b + 2], dBz);
    atomicAdd(&d_grad[off_c + 0], dCx);
    atomicAdd(&d_grad[off_c + 1], dCy);
    atomicAdd(&d_grad[off_c + 2], dCz);
  }
}

// ============================================================================
// Kernel 2: l <= 6 2-Center Auxiliary Metric Weighted Nuclear Derivative
// ============================================================================

template <bool IsCoulombOnly>
__global__ void __launch_bounds__(64)
    k_md_metric_deriv(std::uint64_t n_pairs, const std::int32_t* __restrict__ pair_sa,
                      const std::int32_t* __restrict__ pair_sc,
                      const std::int32_t* __restrict__ pair_cart_offsets,
                      const std::int32_t* __restrict__ angular,
                      const std::int32_t* __restrict__ atom,
                      const std::int32_t* __restrict__ prim_offsets,
                      const double* __restrict__ exponents, const double* __restrict__ radial,
                      const double* __restrict__ centers, int op, MdDeviceSlater slater,
                      std::size_t r_elems, const double* __restrict__ w_cart,
                      double* __restrict__ d_grad, int* __restrict__ d_nonfinite) {
  extern __shared__ double dyn_mem[];
  __shared__ double s_F[kMdMaxOrder + 1];
  __shared__ double s_F_lo[kMdMaxOrder + 1];
  __shared__ double s_pow_n[kMdMaxOrder + 1];
  __shared__ double s_pow_lo[kMdMaxOrder + 1];
  __shared__ double s_Ea[kMdEcStride * kMdEcStride];
  __shared__ double s_Ec[kMdEcStride * kMdEcStride];
  __shared__ int s_any_nz;

  const std::uint64_t pair_idx = static_cast<std::uint64_t>(blockIdx.x);
  if (pair_idx >= n_pairs) return;
  const int lane = static_cast<int>(threadIdx.x);

  const std::int32_t sa = pair_sa[pair_idx];
  const std::int32_t sc = pair_sc[pair_idx];
  const int aa = atom[sa], ac = atom[sc];

  const int la = angular[sa], lc = angular[sc];
  const int na = md_cart_count(la), nc = md_cart_count(lc);
  const int ncart = na * nc;
  const int M = la + lc + 1;
  const double* wp = w_cart + static_cast<std::uint64_t>(pair_cart_offsets[pair_idx]);

  if (lane == 0) s_any_nz = 0;
  __syncthreads();
  for (int i = lane; i < ncart; i += 64) {
    const double w = wp[i];
    if (!::isfinite(w)) {
      if (d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      atomicExch(&s_any_nz, 1);
    } else if (w != 0.0) {
      atomicExch(&s_any_nz, 1);
    }
  }
  __syncthreads();
  // Same-atom translational invariance yields zero nuclear gradient, only after scanning
  // Cartesian weights above so any non-finite transformed weight fails closed.
  if (aa == ac) return;
  if (!s_any_nz) return;

  double* s_R0 = dyn_mem;
  double* s_R1 = dyn_mem + r_elems;

  const double Ax = centers[3 * sa + 0], Ay = centers[3 * sa + 1], Az = centers[3 * sa + 2];
  const double Cx = centers[3 * sc + 0], Cy = centers[3 * sc + 1], Cz = centers[3 * sc + 2];
  const double pc_x = Ax - Cx, pc_y = Ay - Cy, pc_z = Az - Cz;
  const double pc2 = pc_x * pc_x + pc_y * pc_y + pc_z * pc_z;
  if (!::isfinite(pc2) || !::isfinite(Ax) || !::isfinite(Ay) || !::isfinite(Az) ||
      !::isfinite(Cx) || !::isfinite(Cy) || !::isfinite(Cz)) {
    if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
    return;
  }

  const int fa = prim_offsets[sa], ca = prim_offsets[sa + 1] - fa;
  const int fc = prim_offsets[sc], cc = prim_offsets[sc + 1] - fc;

  double dA_sum[3]{}, dA_corr[3]{};

  for (int ia = 0; ia < ca; ++ia) {
    const double alpha = exponents[fa + ia];
    const double ra = radial[fa + ia];
    if (!::isfinite(alpha) || alpha <= 0.0 || !::isfinite(ra)) {
      if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      return;
    }
    if (ra == 0.0) continue;
    const double ip = 0.5 / alpha;
    if (lane == 0) md_build_Ec_1d(la, ip, +1.0, s_Ea);
    __syncthreads();

    for (int ic = 0; ic < cc; ++ic) {
      const double gamma = exponents[fc + ic];
      const double rc = radial[fc + ic];
      if (!::isfinite(gamma) || gamma <= 0.0 || !::isfinite(rc)) {
        if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
        return;
      }
      if (rc == 0.0) continue;
      const double iq = 0.5 / gamma;
      const double ag_hi = (alpha >= gamma) ? alpha : gamma;
      const double ag_lo = (alpha >= gamma) ? gamma : alpha;
      const double rho = ag_lo / (1.0 + ag_lo / ag_hi);
      const double T = rho * pc2;
      const double sqrt_ag = ::sqrt(ag_hi) * ::sqrt(1.0 + ag_lo / ag_hi);
      double scale = 0.0;
      if (!::isfinite(rho) || rho <= 0.0 || !::isfinite(T) || T < 0.0 ||
          !md_compute_prim_scale_2c(ra, rc, alpha, gamma, sqrt_ag, ag_hi, ag_lo, scale)) {
        if (lane == 0 && d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
        return;
      }
      if (scale == 0.0) continue;
      const bool use_dd = (M >= kMdDdOrderThreshold) && (T > kMdDdTThreshold);

      if (use_dd) {
        const MdDD T_dd = md_dd_mul({rho, 0.0}, md_dd_pc2(pc_x, pc_y, pc_z));
        if constexpr (IsCoulombOnly) {
          if (lane == 0) {
            if (!md_boys_dd(M, T_dd, s_F, s_F_lo)) {
              for (int n = 0; n <= M; ++n) {
                s_F[n] = NAN;
                s_F_lo[n] = 0.0;
              }
            }
          } else if (lane == 1) {
            md_build_Ec_1d(lc, iq, -1.0, s_Ec);
          }
          __syncthreads();
        } else {
          md_prepare_prim_geminal_dd<64>(lane, 0, 0, lc, M, op, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                         ip, iq, rho, T_dd, slater, nullptr, nullptr, nullptr, s_Ec,
                                         s_R0, s_F, s_F_lo);
        }
      } else {
        if constexpr (IsCoulombOnly) {
          if (lane == 0) {
            if (!range_detail::long_moments<double>(static_cast<unsigned>(M), T, 1.0, s_F)) {
              for (int n = 0; n <= M; ++n) s_F[n] = NAN;
            }
          } else if (lane == 1) {
            md_build_Ec_1d(lc, iq, -1.0, s_Ec);
          }
          __syncthreads();
        } else {
          md_prepare_prim_geminal<64>(lane, 0, 0, lc, M, op, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      ip, iq, rho, T, slater, nullptr, nullptr, nullptr, s_Ec, s_R0,
                                      s_F);
        }
      }

      const double* R = use_dd
                            ? md_build_R_table_dd<64>(lane, M, pc_x, pc_y, pc_z, -2.0 * rho, scale,
                                                      s_F, s_F_lo, s_pow_n, s_pow_lo, s_R0, r_elems)
                            : md_build_R_table<64>(lane, M, pc_x, pc_y, pc_z, -2.0 * rho, scale,
                                                   s_F, s_pow_n, s_R0, s_R1);
      for (int idx = lane; idx < ncart; idx += 64) {
        const double w = wp[idx];
        if (w == 0.0) continue;
        const int a = idx / nc;
        const int c = idx - a * nc;
        const int ax = kMdTab.cca_x[la][a], ay = kMdTab.cca_y[la][a], az = kMdTab.cca_z[la][a];
        const int cx = kMdTab.cca_x[lc][c], cy = kMdTab.cca_y[lc][c], cz = kMdTab.cca_z[lc][c];
        double gx = 0.0, gy = 0.0, gz = 0.0;
        for (int t = ax & 1; t <= ax; t += 2) {
          const double eax = s_Ea[ax * kMdEcStride + t];
          for (int tp = cx & 1; tp <= cx; tp += 2) {
            const double ex = eax * s_Ec[cx * kMdEcStride + tp];
            const int Ti = t + tp;
            for (int u = ay & 1; u <= ay; u += 2) {
              const double eay = s_Ea[ay * kMdEcStride + u];
              for (int up = cy & 1; up <= cy; up += 2) {
                const double exy = ex * eay * s_Ec[cy * kMdEcStride + up];
                const int Ui = u + up;
                for (int v = az & 1; v <= az; v += 2) {
                  const double eaz = s_Ea[az * kMdEcStride + v];
                  for (int vp = cz & 1; vp <= cz; vp += 2) {
                    const double e3 = exy * eaz * s_Ec[cz * kMdEcStride + vp];
                    const int Vi = v + vp;
                    gx += e3 * R[md_tuv_idx(Ti + 1, Ui, Vi)];
                    gy += e3 * R[md_tuv_idx(Ti, Ui + 1, Vi)];
                    gz += e3 * R[md_tuv_idx(Ti, Ui, Vi + 1)];
                  }
                }
              }
            }
          }
        }
        md_kahan_add(w * gx, dA_sum[0], dA_corr[0]);
        md_kahan_add(w * gy, dA_sum[1], dA_corr[1]);
        md_kahan_add(w * gz, dA_sum[2], dA_corr[2]);
      }
      __syncthreads();
    }
  }

  double reduced[3]{};
  md_block_reduce_sum<64, 3>(lane, dA_sum, reduced);
  if (lane == 0) {
    if (!::isfinite(reduced[0]) || !::isfinite(reduced[1]) || !::isfinite(reduced[2])) {
      if (d_nonfinite != nullptr) atomicExch(d_nonfinite, 1);
      return;
    }
    const std::size_t off_a = static_cast<std::size_t>(aa) * 3;
    const std::size_t off_c = static_cast<std::size_t>(ac) * 3;
    atomicAdd(&d_grad[off_a + 0], reduced[0]);
    atomicAdd(&d_grad[off_a + 1], reduced[1]);
    atomicAdd(&d_grad[off_a + 2], reduced[2]);
    atomicAdd(&d_grad[off_c + 0], -reduced[0]);
    atomicAdd(&d_grad[off_c + 1], -reduced[1]);
    atomicAdd(&d_grad[off_c + 2], -reduced[2]);
  }
}

}  // namespace
}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_DF_I_MD_KERNELS_CUH
