// Copyright (C) 2017 M.A.L. Marques (Libxc gga_x_wpbeh.mpl)
// Copyright (C) 2026 GenerativeQC contributors
// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <cfloat>
#include <cmath>

#include "dft/xc_point.hpp"

#if defined(__CUDACC__)
#define GENERATIVEQC_HSE_HD __host__ __device__
#else
#define GENERATIVEQC_HSE_HD
#endif

namespace generativeqc::dft::point {

namespace hse06_detail {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kSqrtPi = 1.772453850905516027298167483341145183;
inline constexpr double kEulerGamma = 0.577215664901532860606512090082402431;

// Exact Libxc 7.0.0 gga_x_wpbeh.mpl parameters (Heyd-Scuseria-Ernzerhof 2003/2004/2006).
inline constexpr double kA = 1.0161144;
inline constexpr double kB = -0.37170836;
inline constexpr double kC = -0.077215461;
inline constexpr double kD = 0.57786348;
inline constexpr double kE = -0.051955731;

inline constexpr double kHa1 = 0.00979681;
inline constexpr double kHa2 = 0.0410834;
inline constexpr double kHa3 = 0.187440;
inline constexpr double kHa4 = 0.00120824;
inline constexpr double kHa5 = 0.0347188;

inline constexpr double kFc1 = 6.4753871;
inline constexpr double kFc2 = 0.47965830;

inline constexpr double kEGa1 = -0.02628417880;
inline constexpr double kEGa2 = -0.07117647788;
inline constexpr double kEGa3 = 0.08534541323;

inline constexpr double kEGscut = 0.08;
inline constexpr double kWcutoff = 14.0;
inline constexpr double kEb1Small = 1.455915450052607;
inline constexpr double kEb1Large = 2.0;
inline constexpr double kSmax = 8.572844;

inline constexpr double kEa1 = -1.128223946706117;
inline constexpr double kEa2 = 1.452736265762971;
inline constexpr double kEa3 = -1.243162299390327;
inline constexpr double kEa4 = 0.971824836115601;
inline constexpr double kEa5 = -0.568861079687373;
inline constexpr double kEa6 = 0.246880514820192;
inline constexpr double kEa7 = -0.065032363850763;
inline constexpr double kEa8 = 0.008401793031216;

// X_FACTOR_C = (3/8) * (3/pi)^(1/3) * 4^(2/3)
inline constexpr double kXFactorC = 0.93052573634910002500;
// (6 * pi^2)^(1/3)
inline constexpr double kKfPrefactor = 3.89777707855644057933;
// X2S = 1 / (2 * (6 * pi^2)^(1/3))
inline constexpr double kX2S = 0.12827824385304219430;

/** Compact 2-variable forward-mode AD dual number for (w, s). */
struct Dual2 {
  double v{};
  double dw{};
  double ds{};

  GENERATIVEQC_HSE_HD constexpr Dual2() {}
  GENERATIVEQC_HSE_HD constexpr Dual2(double val) : v(val), dw(0.0), ds(0.0) {}
  GENERATIVEQC_HSE_HD constexpr Dual2(double val, double d_w, double d_s)
      : v(val), dw(d_w), ds(d_s) {}
};

GENERATIVEQC_HSE_HD inline Dual2 operator+(const Dual2& a, const Dual2& b) {
  return {a.v + b.v, a.dw + b.dw, a.ds + b.ds};
}
GENERATIVEQC_HSE_HD inline Dual2 operator-(const Dual2& a, const Dual2& b) {
  return {a.v - b.v, a.dw - b.dw, a.ds - b.ds};
}
GENERATIVEQC_HSE_HD inline Dual2 operator-(const Dual2& a) { return {-a.v, -a.dw, -a.ds}; }
GENERATIVEQC_HSE_HD inline Dual2 operator*(const Dual2& a, const Dual2& b) {
  return {a.v * b.v, a.dw * b.v + a.v * b.dw, a.ds * b.v + a.v * b.ds};
}
GENERATIVEQC_HSE_HD inline Dual2 operator*(double c, const Dual2& a) {
  return {c * a.v, c * a.dw, c * a.ds};
}
GENERATIVEQC_HSE_HD inline Dual2 operator*(const Dual2& a, double c) { return c * a; }
GENERATIVEQC_HSE_HD inline Dual2 operator/(const Dual2& a, const Dual2& b) {
  const double inv = 1.0 / b.v;
  const double q = a.v * inv;
  return {q, (a.dw - q * b.dw) * inv, (a.ds - q * b.ds) * inv};
}
GENERATIVEQC_HSE_HD inline Dual2 operator/(double c, const Dual2& b) {
  const double inv = 1.0 / b.v;
  const double q = c * inv;
  return {q, -q * b.dw * inv, -q * b.ds * inv};
}
GENERATIVEQC_HSE_HD inline Dual2 operator/(const Dual2& a, double c) {
  const double inv = 1.0 / c;
  return {a.v * inv, a.dw * inv, a.ds * inv};
}

GENERATIVEQC_HSE_HD inline Dual2 d_sqrt(const Dual2& a) {
  const double r = ::sqrt(a.v);
  const double inv2r = (r > 0.0) ? (0.5 / r) : 0.0;
  return {r, a.dw * inv2r, a.ds * inv2r};
}

GENERATIVEQC_HSE_HD inline Dual2 d_log(const Dual2& a) {
  const double inv = 1.0 / a.v;
  return {::log(a.v), a.dw * inv, a.ds * inv};
}

GENERATIVEQC_HSE_HD inline Dual2 d_log1p(const Dual2& a) {
  const double inv = 1.0 / (1.0 + a.v);
  return {::log1p(a.v), a.dw * inv, a.ds * inv};
}

/** Overflow-safe scaled complementary error function erfcx(x) = exp(x^2) * erfc(x)
 * and its cancellation-free derivative d/dx erfcx(x) = 2 x erfcx(x) - 2 / sqrt(pi)
 * for x >= 0. */
GENERATIVEQC_HSE_HD inline void erfcx_val_deriv(double x, double& val, double& deriv) {
  if (x <= 25.0) {
#if defined(__CUDA_ARCH__)
    val = ::erfcx(x);
#else
    val = ::exp(x * x) * ::erfc(x);
#endif
    deriv = 2.0 * x * val - 2.0 / kSqrtPi;
    return;
  }
  // Asymptotic expansion / continued fraction for x > 25 (accurate to < 1e-16).
  // erfcx(x) = (1 / (sqrt(pi) * x)) * (1 + sum_{k>=1} (-1)^k (2k-1)!! / (2 x^2)^k).
  const double inv_2x2 = 0.5 / (x * x);
  double sum_tail = 0.0;
  double term = 1.0;
  for (int k = 1; k <= 12; ++k) {
    term *= -static_cast<double>(2 * k - 1) * inv_2x2;
    sum_tail += term;
    if (::fabs(term) <= 1.0e-17 * ::fabs(1.0 + sum_tail)) break;
  }
  const double inv_sqrtpi = 1.0 / kSqrtPi;
  val = (inv_sqrtpi / x) * (1.0 + sum_tail);
  // 2 x erfcx(x) - 2 / sqrt(pi) = (2 / sqrt(pi)) * sum_tail (zero cancellation).
  deriv = 2.0 * inv_sqrtpi * sum_tail;
}

GENERATIVEQC_HSE_HD inline Dual2 d_erfcx(const Dual2& a) {
  double val = 0.0;
  double der = 0.0;
  erfcx_val_deriv(a.v, val, der);
  return {val, der * a.dw, der * a.ds};
}

/** Overflow-safe scaled exponential integral E1_scaled(x) = exp(x) * E1(x)
 * and its cancellation-free derivative d/dx E1_scaled(x) = E1_scaled(x) - 1/x
 * for x > 0. */
GENERATIVEQC_HSE_HD inline void e1_scaled_val_deriv(double x, double& val, double& deriv) {
  if (x <= 1.0) {
    // Power series: E1(x) = -gamma - ln(x) - sum_{k=1..} (-x)^k / (k * k!).
    double series = 0.0;
    double term = 1.0;
    for (int k = 1; k <= 30; ++k) {
      term *= -x / static_cast<double>(k);
      const double add = term / static_cast<double>(k);
      series += add;
      if (::fabs(add) <= 1.0e-17 * (1.0 + ::fabs(series))) break;
    }
    const double e1 = -kEulerGamma - ::log(x) - series;
    val = ::exp(x) * e1;
    deriv = val - 1.0 / x;
    return;
  }
  // Modified Lentz continued fraction for g(x) where exp(x) E1(x) = 1 / (x + g(x)):
  //   g(x) = 1 - 1^2 / (x + 3 - 2^2 / (x + 5 - 3^2 / (x + 7 - ...)))
  // Giving exact cancellation-free derivative:
  //   exp(x) E1(x) - 1/x = -g(x) / (x * (x + g(x))).
  constexpr double kTiny = 1.0e-30;
  double g = 1.0;
  double c = 1.0;
  double d = 0.0;
  for (int m = 1; m <= 200; ++m) {
    const double am = -static_cast<double>(m) * static_cast<double>(m);
    const double bm = x + static_cast<double>(2 * m + 1);
    d = bm + am * d;
    if (::fabs(d) < kTiny) d = kTiny;
    c = bm + am / c;
    if (::fabs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    const double delta = c * d;
    g *= delta;
    if (::fabs(delta - 1.0) < 1.0e-16) break;
  }
  val = 1.0 / (x + g);
  deriv = -g / (x * (x + g));
}

GENERATIVEQC_HSE_HD inline Dual2 d_e1_scaled(const Dual2& a) {
  double val = 0.0;
  double der = 0.0;
  e1_scaled_val_deriv(a.v, val, der);
  return {val, der * a.dw, der * a.ds};
}

/** Exact cancellation-free evaluation of E1_scaled(c * u) + log(u) for small u > 0,
 * used on the w == 0 branch where log(aux4) cancels -log(aux5) identically. */
GENERATIVEQC_HSE_HD inline Dual2 d_e1_scaled_plus_log(const Dual2& aux4, double ratio_c) {
  const Dual2 aux5 = ratio_c * aux4;
  if (aux5.v > 1.0) {
    return d_e1_scaled(aux5) + d_log(aux4);
  }
  // E1_scaled(x) + log(u) = exp(x) * (-gamma - log(c) - S(x)) - expm1(x) * log(u),
  // where x = c * u and S(x) = sum_{k>=1} (-x)^k / (k * k!).
  // Derivative w.r.t. u: c * (E1_scaled(x) - 1/x) + 1/u = c * E1_scaled(x)!!
  // Wait: d/du [E1_scaled(c*u) + log(u)] = c * (E1_scaled(c*u) - 1/(c*u)) + 1/u
  //                                      = c * E1_scaled(c*u)!!
  // The 1/u singularity cancels IDENTICALLY in the derivative too!
  const double x = aux5.v;
  double series = 0.0;
  double term = 1.0;
  for (int k = 1; k <= 30; ++k) {
    term *= -x / static_cast<double>(k);
    const double add = term / static_cast<double>(k);
    series += add;
    if (::fabs(add) <= 1.0e-17 * (1.0 + ::fabs(series))) break;
  }
  const double log_u = ::log(aux4.v);
  const double exp_x = ::exp(x);
  const double expm1_x = ::expm1(x);
  const double val = exp_x * (-kEulerGamma - ::log(ratio_c) - series) - expm1_x * log_u;
  const double e1_s = exp_x * (-kEulerGamma - ::log(x) - series);
  const double du = ratio_c * e1_s;
  return {val, du * aux4.dw, du * aux4.ds};
}

/** Exact Libxc gga_x_wpbeh.mpl enhancement factor f_wpbeh0(w, s) and its
 * derivatives (df/dw, df/ds). When `zero_omega` is true, evaluates the exact
 * w = 0 limit (PBE-hole exchange) cleanly without forming 0 / aux4^3. */
GENERATIVEQC_HSE_HD inline Dual2 eval_f_wpbeh0(const Dual2& w, const Dual2& s, bool zero_omega) {
  const Dual2 s2 = s * s;
  const Dual2 s4 = s2 * s2;
  const Dual2 s5 = s4 * s;
  const Dual2 s6 = s4 * s2;

  const Dual2 h = (kHa1 * s2 + kHa2 * s4) / (Dual2(1.0) + kHa3 * s4 + kHa4 * s5 + kHa5 * s6);
  const Dual2 f_s = kFc1 * h + Dual2(kFc2);

  const Dual2 s2h = s2 * h;
  const Dual2 aux1 = Dual2(kD) + s2h;
  const Dual2 aux1_2 = aux1 * aux1;
  const Dual2 aux1_3 = aux1_2 * aux1;

  // EG(s)
  Dual2 eg;
  if (s.v > kEGscut) {
    const Dual2 aux2 = (9.0 / (4.0 * kA)) * s2h;
    const Dual2 aux1_sqrt = d_sqrt(aux1);
    const Dual2 aux1_72 = aux1_3 * aux1_sqrt;
    const Dual2 ga = kSqrtPi *
                         (Dual2(15.0 * kE) + 6.0 * kC * (Dual2(1.0) + f_s * s2) * aux1 +
                          4.0 * kB * aux1_2 + 8.0 * kA * aux1_3) /
                         (16.0 * aux1_72) -
                     (0.75 * kPi * ::sqrt(kA)) * d_erfcx(d_sqrt(aux2));
    const Dual2 gb = (15.0 * kSqrtPi / 16.0) * s2 / aux1_72;
    eg = -(Dual2(0.75 * kPi) + ga) / gb;
  } else {
    eg = Dual2(kEGa1) + kEGa2 * s2 + kEGa3 * s4;
  }

  const Dual2 term2 =
      (aux1_2 * kB + aux1 * kC + Dual2(2.0 * kE) + aux1 * s2 * kC * f_s + 2.0 * s2 * eg) /
      (2.0 * aux1_3);

  if (zero_omega) {
    // Exact w = 0 limit: term3 = term4 = term5 = t2t9 = 0, np1(0) = 0, np2(0) = -kA.
    // term1(0, s) = 0.5 * kA * (E1_scaled(9*s2h/(4*kA)) + log(s2h / (kD + s2h))).
    const Dual2 term1 = 0.5 * kA * (d_e1_scaled_plus_log(s2h, 9.0 / (4.0 * kA)) - d_log(aux1));
    return (-8.0 / 9.0) * (term1 + term2);
  }

  const Dual2 w2 = w * w;
  const Dual2 w3 = w2 * w;
  const Dual2 w4 = w2 * w2;
  const Dual2 w5 = w4 * w;

  const Dual2 aux3 = aux1 + w2;
  const Dual2 aux3_sqrt = d_sqrt(aux3);
  const Dual2 aux3_52 = aux3 * aux3 * aux3_sqrt;

  const Dual2 term3 = -w *
                      (4.0 * aux3 * aux3 * kB + 6.0 * aux3 * kC + Dual2(15.0 * kE) +
                       6.0 * aux3 * s2 * kC * f_s + 15.0 * s2 * eg) /
                      (8.0 * aux1 * aux3_52);
  const Dual2 term4 = -w3 * (aux3 * kC + Dual2(5.0 * kE) + aux3 * s2 * kC * f_s + 5.0 * s2 * eg) /
                      (2.0 * aux1_2 * aux3_52);
  const Dual2 term5 = -w5 * (Dual2(kE) + s2 * eg) / (aux1_3 * aux3_52);

  Dual2 term1;
  if (w.v > kWcutoff) {
    const Dual2 aux4 = s2h + kEb1Large * w2;
    const Dual2 aux5 = (9.0 / (4.0 * kA)) * aux4;
    // log(aux6) - log(aux4) = log1p(kD / aux4) avoids cancellation for large w.
    term1 = -0.5 * kA * (-d_e1_scaled(aux5) + d_log1p(kD / aux4));
  } else {
    const Dual2 aux4 = s2h + kEb1Small * w2;
    const Dual2 aux5 = (9.0 / (4.0 * kA)) * aux4;
    const Dual2 aux6 = Dual2(kD) + aux4;

    const double sqrtA = ::sqrt(kA);
    const double A2 = kA * kA;
    const double A3 = A2 * kA;
    const Dual2 w6 = w4 * w2;
    const Dual2 w7 = w6 * w;
    const Dual2 w8 = w4 * w4;

    const Dual2 np1 = (-1.5 * kEa1 * sqrtA) * w + (27.0 * kEa3 / (8.0 * sqrtA)) * w3 +
                      (-243.0 * kEa5 / (32.0 * kA * sqrtA)) * w5 +
                      (2187.0 * kEa7 / (128.0 * A2 * sqrtA)) * w7;
    const Dual2 np2 = Dual2(-kA) + (9.0 * kEa2 / 4.0) * w2 + (-81.0 * kEa4 / (16.0 * kA)) * w4 +
                      (729.0 * kEa6 / (64.0 * A2)) * w6 + (-6561.0 * kEa8 / (256.0 * A3)) * w8;

    const Dual2 t1 = 0.5 * (np1 * kPi * d_erfcx(d_sqrt(aux5)) - np2 * d_e1_scaled(aux5));

    const Dual2 aux4_sqrt = d_sqrt(aux4);
    const Dual2 aux4_2 = aux4 * aux4;
    const Dual2 aux4_3 = aux4_2 * aux4;
    const Dual2 aux4_32 = aux4 * aux4_sqrt;
    const Dual2 aux4_52 = aux4_2 * aux4_sqrt;

    const Dual2 aux6_sqrt = d_sqrt(aux6);
    const Dual2 aux6_2 = aux6 * aux6;
    const Dual2 aux6_3 = aux6_2 * aux6;
    const Dual2 aux6_4 = aux6_2 * aux6_2;
    const Dual2 aux6_32 = aux6 * aux6_sqrt;
    const Dual2 aux6_52 = aux6_2 * aux6_sqrt;
    const Dual2 aux6_72 = aux6_3 * aux6_sqrt;

    const Dual2 f2 = (0.5 * kEa1 * kSqrtPi * kA) / aux6_sqrt;
    const Dual2 f3 = (0.5 * kEa2 * kA) / aux6;
    const Dual2 f4 = kEa3 * kSqrtPi * (-9.0 / (8.0 * aux4_sqrt) + (0.25 * kA) / aux6_32);
    const Dual2 f5 = (kEa4 / 128.0) * (-144.0 / aux4 + (64.0 * kA) / aux6_2);
    const Dual2 f6 =
        kEa5 *
        (3.0 * kSqrtPi * (3.0 * aux6_52 * (9.0 * aux4 - Dual2(2.0 * kA)) + (4.0 * A2) * aux4_32)) /
        (32.0 * kA * aux6_52 * aux4_32);
    const Dual2 f7 =
        (kEa6 / 32.0) * ((32.0 * kA) / aux6_3 + (Dual2(-36.0) + (81.0 / kA) * s2h) / aux4_2);
    const Dual2 f8 = kEa7 *
                     (-3.0 * kSqrtPi *
                      ((-40.0 * A3) * aux4_52 +
                       9.0 * aux6_72 * (27.0 * aux4_2 - 6.0 * kA * aux4 + Dual2(4.0 * A2)))) /
                     (128.0 * A2 * aux6_72 * aux4_52);
    const Dual2 f9 =
        ((324.0 * kEa6 * kEb1Small * kA) * aux6_4 * aux4 +
         kEa8 * ((384.0 * A3) * aux4_3 +
                 aux6_4 * (-729.0 * aux4_2 + (324.0 * kA) * aux4 - Dual2(288.0 * A2)))) /
        (128.0 * A2 * aux6_4 * aux4_3);

    const Dual2 t2t9 = f2 * w + f3 * w2 + f4 * w3 + f5 * w4 + f6 * w5 + f7 * w6 + f8 * w7 + f9 * w8;
    const Dual2 t10 = (0.5 * kA) * d_log(aux4 / aux6);
    term1 = t1 + t2t9 + t10;
  }

  return (-8.0 / 9.0) * (term1 + term2 + term3 + term4 + term5);
}

/** Single-spin HSE06 semilocal exchange:
 *   e_x^HSE06(rho_s, grad_s; omega, ax) =
 *     -C_x * rho_s^(4/3) * [f_wpbeh0(0, s) - ax * f_wpbeh0(omega / kF(rho_s), s)],
 * matching Libxc HYB_GGA_XC_HSE06 = GGA_X_WPBEH(0) - ax * GGA_X_WPBEH(omega). */
GENERATIVEQC_HSE_HD inline void eval_hse06_exchange_spin(double rho, const double grad[3],
                                                         double omega, double ax, double& e_out,
                                                         double& vrho_out, double vgrad_out[3]) {
  e_out = 0.0;
  vrho_out = 0.0;
  vgrad_out[0] = vgrad_out[1] = vgrad_out[2] = 0.0;
  // Match Libxc gga_x_wpbeh density threshold (1e-15).
  if (!(rho > 1.0e-15)) return;

  const double rho13 = ::cbrt(rho);
  const double rho43 = rho * rho13;
  const double kf = kKfPrefactor * rho13;
  const double w_val = omega / kf;

  const double g2 = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2];
  const double gnorm = ::sqrt(g2);
  const double s0 = (gnorm > 0.0) ? (kX2S * gnorm / rho43) : 0.0;

  // Libxc s_scaling_2(s0) with lower clamp m_max(1e-15, s_scaling_2(s0)).
  double s_val = 0.0;
  double ds_ds0 = 0.0;
  if (s0 <= 1.0e-15) {
    s_val = 1.0e-15;
    ds_ds0 = 0.0;
  } else if (s0 < 1.0) {
    s_val = s0;
    ds_ds0 = 1.0;
  } else if (s0 > 15.0) {
    s_val = kSmax;
    ds_ds0 = 0.0;
  } else {
    const double t = s0 - kSmax;
    if (t > 0.0) {
      const double emt = ::exp(-t);
      s_val = kSmax - ::log1p(emt);
      ds_ds0 = emt / (1.0 + emt);
    } else {
      const double et = ::exp(t);
      s_val = s0 - ::log1p(et);
      ds_ds0 = 1.0 / (1.0 + et);
    }
  }

  const Dual2 f0 = eval_f_wpbeh0(Dual2(0.0, 0.0, 0.0), Dual2(s_val, 0.0, 1.0), true);
  const Dual2 fw = (ax != 0.0 && omega > 0.0)
                       ? eval_f_wpbeh0(Dual2(w_val, 1.0, 0.0), Dual2(s_val, 0.0, 1.0), false)
                       : Dual2(0.0);

  const double fx = f0.v - ax * fw.v;
  const double df_dw = -ax * fw.dw;
  const double df_ds = f0.ds - ax * fw.ds;

  e_out = -kXFactorC * rho43 * fx;
  vrho_out = -kXFactorC * rho13 *
             ((4.0 / 3.0) * fx - (1.0 / 3.0) * w_val * df_dw - (4.0 / 3.0) * s0 * ds_ds0 * df_ds);
  if (gnorm > 0.0 && ds_ds0 != 0.0) {
    // rho^(4/3) cancels identically between (-C_x * rho^(4/3)) and (X2S / rho^(4/3)).
    const double coeff = (-kXFactorC * kX2S * df_ds * ds_ds0) / gnorm;
    vgrad_out[0] = coeff * grad[0];
    vgrad_out[1] = coeff * grad[1];
    vgrad_out[2] = coeff * grad[2];
  }
}

}  // namespace hse06_detail

/** Evaluate HSE06 semilocal XC energy density and AO-potential coefficients
 * (GGA_X_WPBEH(0) - ax * GGA_X_WPBEH(omega) + GGA_C_PBE) on CPU and CUDA. */
GENERATIVEQC_HSE_HD inline Value evaluate_hse06(const double rho[2], const double gradient[2][3],
                                                double omega, double ax = 0.25) {
  Value out = evaluate(true, rho, gradient, 0.0, 1.0);
  if (!out.valid || !detail::finite(omega) || !(omega > 0.0) || !detail::finite(ax) || ax < 0.0) {
    out.valid = false;
    return out;
  }
  for (unsigned s = 0; s < 2; ++s) {
    double ex = 0.0;
    double vx_rho = 0.0;
    double vx_grad[3]{0.0, 0.0, 0.0};
    hse06_detail::eval_hse06_exchange_spin(rho[s], gradient[s], omega, ax, ex, vx_rho, vx_grad);
    out.energy += ex;
    out.rho[s] += vx_rho;
    out.valid = out.valid && detail::finite(out.rho[s]);
    for (unsigned k = 0; k < 3; ++k) {
      out.gradient[s][k] += vx_grad[k];
      out.valid = out.valid && detail::finite(out.gradient[s][k]);
    }
  }
  out.valid = out.valid && detail::finite(out.energy);
  return out;
}

}  // namespace generativeqc::dft::point

#undef GENERATIVEQC_HSE_HD
