#ifndef GENERATIVEQC_INTEGRALS_RANGE_MOMENTS_HPP
#define GENERATIVEQC_INTEGRALS_RANGE_MOMENTS_HPP

#include <cmath>
#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#define GENERATIVEQC_RANGE_HD __host__ __device__
#else
#define GENERATIVEQC_RANGE_HD
#endif

namespace generativeqc::integrals {

GENERATIVEQC_RANGE_HD inline bool range_isfinite(double value) {
#if defined(__CUDA_ARCH__)
  return ::isfinite(value);
#else
  return std::isfinite(value);
#endif
}
GENERATIVEQC_RANGE_HD inline double range_sqrt(double value) {
#if defined(__CUDA_ARCH__)
  return ::sqrt(value);
#else
  return std::sqrt(value);
#endif
}
GENERATIVEQC_RANGE_HD inline double range_hypot(double a, double b) {
#if defined(__CUDA_ARCH__)
  return ::hypot(a, b);
#else
  return std::hypot(a, b);
#endif
}
GENERATIVEQC_RANGE_HD inline double range_exp(double value) {
#if defined(__CUDA_ARCH__)
  return ::exp(value);
#else
  return std::exp(value);
#endif
}
GENERATIVEQC_RANGE_HD inline double range_erf(double value) {
#if defined(__CUDA_ARCH__)
  return ::erf(value);
#else
  return std::erf(value);
#endif
}
GENERATIVEQC_RANGE_HD inline double range_erfc(double value) {
#if defined(__CUDA_ARCH__)
  return ::erfc(value);
#else
  return std::erfc(value);
#endif
}

GENERATIVEQC_RANGE_HD inline float range_sqrt(float value) { return ::sqrtf(value); }
GENERATIVEQC_RANGE_HD inline float range_exp(float value) { return ::expf(value); }
GENERATIVEQC_RANGE_HD inline float range_erf(float value) { return ::erff(value); }

namespace range_detail {
/** Evaluate the LR interval by M_n(T,a) = a^(2n+1) F_n(T a^2).
 *
 * At small scaled T, sum the positive incomplete-gamma series for the highest
 * order, then recur downwards. Above nmax+1.5, upward recurrence from erf is
 * stable and its multiplier is less than one at every requested order.
 * No alternating series or nearly equal full-minus-long subtraction is used.
 * The caller validates finite nonnegative T, 0 <= a <= 1, and nmax <= 14.
 * A bounded series failure leaves the output untouched for interval fallback.
 * Float consumers use the same positive series, never the cancellation-prone
 * alternating expansion. Each precision retains its own relative tail limit;
 * existing double consumers keep their original arithmetic and convergence.
 */
template <typename Real>
GENERATIVEQC_RANGE_HD inline bool long_moments(unsigned maximum_order, Real argument, Real boundary,
                                               Real* output) {
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
  // Multiplication in this order preserves T*a^2 when a^2 alone underflows.
  const Real scaled = (argument * boundary) * boundary;
  const Real decay = range_exp(-scaled);
  if (scaled <= static_cast<Real>(maximum_order) + Real{1.5}) {
    Real term = Real{1.0} / (Real{2.0} * maximum_order + Real{1.0});
    Real sum = term;
    bool converged = false;
    for (unsigned k = 1; k <= 128; ++k) {
      term *= scaled / (static_cast<Real>(maximum_order + k) + Real{0.5});
      sum += term;
      constexpr Real relative_tail = std::is_same_v<Real, float> ? Real{0x1p-25} : Real{0x1p-54};
      if (term <= relative_tail * sum) {
        converged = true;
        break;
      }
    }
    if (!converged) return false;
    output[maximum_order] = decay * sum;
    for (unsigned n = maximum_order; n > 0; --n)
      output[n - 1] = (Real{2.0} * scaled * output[n] + decay) / (Real{2.0} * n - Real{1.0});
  } else {
    constexpr Real sqrt_pi_over_two = Real{0x1.c5bf891b4ef6bp-1};
    output[0] = sqrt_pi_over_two / range_sqrt(scaled) * range_erf(range_sqrt(scaled));
    // Dividing first avoids overflow in 2*scaled near DBL_MAX.
    const Real inverse_twice_scaled = Real{0.5} / scaled;
    for (unsigned n = 1; n <= maximum_order; ++n)
      output[n] = ((Real{2.0} * n - Real{1.0}) * output[n - 1] - decay) * inverse_twice_scaled;
  }
  Real factor = boundary;
  const Real squared_boundary = boundary * boundary;
  for (unsigned n = 0; n <= maximum_order; ++n) {
    output[n] *= factor;
    factor *= squared_boundary;
  }
  return true;
}
}  // namespace range_detail

/** Radial kernels in atomic units. Omega is finite, nonnegative, inverse Bohr.
 * Nuclear derivatives hold omega fixed. No omega derivatives or screening
 * bounds are provided by this primitive moment evaluator.
 */
enum class CoulombRange : std::uint32_t { Full = 0, Long = 1, Short = 2 };

/** Range moments with an explicit compile-time bound and stable positive SR.
 *
 * LR integrates u^(2n) exp(-T u^2) over [0, omega/hypot(omega,sqrt(rho))];
 * SR integrates over the complementary interval. In particular, SR never
 * subtracts nearly equal full/LR values. Its width uses a rational expression
 * that remains accurate when the lower endpoint rounds to one.
 *
 * LR uses scaled Boys moments with a positive series/downward recurrence or
 * an erf/upward recurrence. SR and standalone Full retain the 64-point
 * Gauss-Legendre rule with positive weights and factored powers/decay. A tail
 * beyond an additional exponent of 90+2*nmax is negligible for these orders;
 * clipping it resolves arbitrarily narrow peaks at large T. The full-range
 * branch is for standalone generated consumers, not a replacement for the
 * established ordinary-Coulomb evaluators.
 *
 * On invalid inputs, returns false without modifying output. The caller owns
 * maximum_order+1 doubles. Geometry derivatives consume the next moment via
 * dF_n/dT = -F_(n+1), rather than differentiating quadrature or clipping branches.
 */
template <unsigned MaximumOrder>
GENERATIVEQC_RANGE_HD inline bool bounded_range_moments(unsigned maximum_order, double argument,
                                                        double rho, CoulombRange range,
                                                        double omega, double* output) {
  static_assert(MaximumOrder <= 14, "the validated quadrature domain ends at order 14");
  if (!output || maximum_order > MaximumOrder || !range_isfinite(argument) || argument < 0 ||
      !range_isfinite(rho) || rho <= 0 || !range_isfinite(omega) || omega < 0 ||
      static_cast<std::uint32_t>(range) > 2 || (range == CoulombRange::Full && omega != 0))
    return false;

  const double root_rho = range_sqrt(rho);
  const double radius = range_hypot(omega, root_rho);
  const double boundary = omega / radius;
  if (range == CoulombRange::Long &&
      range_detail::long_moments(maximum_order, argument, boundary, output))
    return true;
  double lower = 0, width = 1;
  if (range == CoulombRange::Long) width = boundary;
  if (range == CoulombRange::Short) {
    lower = boundary;
    const double ratio = root_rho / radius;
    width = ratio * (ratio / (1 + boundary));
  }
  for (unsigned n = 0; n <= maximum_order; ++n) output[n] = 0;
  if (width == 0) return true;
  const double span = argument * width * (2.0 * lower + width);
  // Fast exact SR upward recurrence when T is well above maximum_order and the
  // interval decay exp(-span) <= exp(-2.5) ~ 0.082 prevents erfc cancellation.
  if (range == CoulombRange::Short && argument >= 2.0 * static_cast<double>(maximum_order) + 16.0 &&
      argument <= 1.0e100 && span >= 2.5) {
    const double scaled_lo = (argument * lower) * lower;
    if (scaled_lo < 650.0) {
      const double rt = range_sqrt(argument);
      const double e_lo = range_exp(-scaled_lo);
      const double e_hi = (argument < 745.0) ? range_exp(-argument) : 0.0;
      const double erfc_hi = (argument < 745.0) ? range_erfc(rt) : 0.0;
      constexpr double sqrt_pi_over_two = 0x1.c5bf891b4ef6bp-1;
      output[0] = (sqrt_pi_over_two / rt) * (range_erfc(lower * rt) - erfc_hi);
      const double inv_2t = 0.5 / argument;
      const double lower2 = lower * lower;
      double tp = lower * e_lo;
      for (unsigned n = 1; n <= maximum_order; ++n) {
        output[n] = ((2.0 * static_cast<double>(n) - 1.0) * output[n - 1] + tp - e_hi) * inv_2t;
        tp *= lower2;
      }
      return true;
    }
  }
  const double cutoff = 90.0 + 2 * maximum_order;
  if (span > cutoff) {
    const double scaled = cutoff / argument;
    width = scaled / (range_hypot(lower, range_sqrt(scaled)) + lower);
  }
  const double decay = range_exp(-(argument * lower) * lower);
  if (decay == 0) return true;
  const double upper = lower + width;
  // Positive roots and weights of P_16, P_24, P_32, and P_64 on [-1,1], stored as
  // exact FP64 hexadecimal literals. Reflecting each node supplies the full rule.
  constexpr double rule_16[8][2] = {
      {0x1.852bd6676a9f9p-4, 0x1.83feae80e4e01p-3}, {0x1.205cae642337cp-2, 0x1.75f8c77e0c011p-3},
      {0x1.d50259a43a772p-2, 0x1.5a6ebbb5a7600p-3}, {0x1.3c5a466d5e8b8p-1, 0x1.325f61bca3cbep-3},
      {0x1.82c45dda4726bp-1, 0x1.fe7af2bad3878p-4}, {0x1.bb3403514e483p-1, 0x1.85c4ee79cc24bp-4},
      {0x1.e39f56616f9b0p-1, 0x1.fdfb1a2c1261ep-5}, {0x1.fa92c264d787ep-1, 0x1.bcddab4b7c228p-6},
  };
  constexpr double rule_24[12][2] = {
      {0x1.0660853eda2e8p-4, 0x1.060475e763731p-3}, {0x1.8769542b94f8dp-3, 0x1.01b7117cf8bd6p-3},
      {0x1.429a8c588e910p-2, 0x1.f25cbce1d1fefp-4}, {0x1.bc345d81e24b5p-2, 0x1.d91c78acb1b27p-4},
      {0x1.17417bac4d72bp-1, 0x1.b8177ba4a68d7p-4}, {0x1.4bd2ee5fa1086p-1, 0x1.8fd8936444b19p-4},
      {0x1.7af18edb9ddd6p-1, 0x1.6108ef5044635p-4}, {0x1.a3d74ce0d3700p-1, 0x1.2c6d5c2eff05ap-4},
      {0x1.c5d841864d0f5p-1, 0x1.e5c6255d25e9dp-5}, {0x1.e06585a70aa4dp-1, 0x1.6ab884f57c940p-5},
      {0x1.f30f9f0cbf876p-1, 0x1.d375514486effp-6}, {0x1.fd892de691982p-1, 0x1.9465bd311255dp-7},
  };
  constexpr double rule_32[16][2] = {
      {0x1.8bbc8488cc49ap-5, 0x1.8b6d9eaec77a3p-4}, {0x1.27e0ea717f237p-3, 0x1.87bc776f8c6ccp-4},
      {0x1.ea0f7e19c094bp-3, 0x1.8062fc0f6fef5p-4}, {0x1.53d55ce57bdf6p-2, 0x1.7572bdb3f6e49p-4},
      {0x1.af76b57c6f8f1p-2, 0x1.6705e18e13ecfp-4}, {0x1.038862866b29dp-1, 0x1.553ee25ebebc3p-4},
      {0x1.2ce9146962ca4p-1, 0x1.40483e126fd0ep-4}, {0x1.537a89c487f8ap-1, 0x1.2854103b35e00p-4},
      {0x1.76e0931d693bap-1, 0x1.0d9b9a62cac04p-4}, {0x1.96c69481c4bc5p-1, 0x1.e0bd76c924984p-5},
      {0x1.b2e04fd686a13p-1, 0x1.a1c6ae961fbeep-5}, {0x1.caea9b4574cb9p-1, 0x1.5ee963a3354abp-5},
      {0x1.deac0259f7f42p-1, 0x1.18c5800a35609p-5}, {0x1.edf5518053baap-1, 0x1.a0060a8531ff0p-6},
      {0x1.f8a212714bcdcp-1, 0x1.0aa3c248696dep-6}, {0x1.fe995e70409b6p-1, 0x1.cbf8bc743ce34p-8},
  };
  constexpr double rule_64[32][2] = {
      {0x1.8ef487a8cbc32p-6, 0x1.8ee0567ee2e5dp-5}, {0x1.2afad5ee95ad0p-4, 0x1.8dee238192cdcp-5},
      {0x1.f182ff48e8a26p-4, 0x1.8c0a5097676c0p-5}, {0x1.5b6e88ad5c00fp-3, 0x1.89360387fe3b9p-5},
      {0x1.bd489b79ec83bp-3, 0x1.8572f41fbb53dp-5}, {0x1.0f0a26c56e49cp-2, 0x1.80c36b24bdd21p-5},
      {0x1.3ecb6c46c76cbp-2, 0x1.7b2a40f3ccde2p-5}, {0x1.6dcb1f0620fffp-2, 0x1.74aadbc614fb9p-5},
      {0x1.9becb55272c9dp-2, 0x1.6d492da0c2510p-5}, {0x1.c9142c5898fc5p-2, 0x1.6509b1efb8dfcp-5},
      {0x1.f52619257c3a1p-2, 0x1.5bf16accdf431p-5}, {0x1.1003dca600f34p-1, 0x1.5205ddf5a36e2p-5},
      {0x1.24cf81925487fp-1, 0x1.474d117092830p-5}, {0x1.38e95ace7b3c3p-1, 0x1.3bcd87e50de1ep-5},
      {0x1.4c4533c68b412p-1, 0x1.2f8e3ca7574e3p-5}, {0x1.5ed74b4532f83p-1, 0x1.22969f7b5c8bdp-5},
      {0x1.70945a96f12c4p-1, 0x1.14ee9010d92e3p-5}, {0x1.81719c62ec68ep-1, 0x1.069e593b92368p-5},
      {0x1.9164d335425e2p-1, 0x1.ef5d57d53b4b8p-6}, {0x1.a0644fb6d8db8p-1, 0x1.d05133c3af946p-6},
      {0x1.ae66f68eedbc6p-1, 0x1.b02b2071c0c76p-6}, {0x1.bb6445eadae2cp-1, 0x1.8efea34684612p-6},
      {0x1.c7545aa8c0dadp-1, 0x1.6cdfe10bba36ep-6}, {0x1.d22ff5221288ap-1, 0x1.49e391bd2143cp-6},
      {0x1.dbf07d935a5afp-1, 0x1.261ef40a7a2d6p-6}, {0x1.e490081f2891bp-1, 0x1.01a7c0a5c98d9p-6},
      {0x1.ec09586b58faap-1, 0x1.b9283b35df8d9p-7}, {0x1.f257e4db5aabcp-1, 0x1.6df524de84deap-7},
      {0x1.f777d976cfadap-1, 0x1.21e400109d33cp-7}, {0x1.fb661ac8c85a9p-1, 0x1.aa46b24145aa3p-8},
      {0x1.fe204ab274eccp-1, 0x1.0fc7ac3ac3b55p-8}, {0x1.ffa4e911f7533p-1, 0x1.d379f1845dadfp-10},
  };
  const double (*rule)[2] = rule_64;
  unsigned half_pts = 32u;
  if (span <= 3.5 && maximum_order <= 10u) {
    rule = rule_16;
    half_pts = 8u;
  } else if (span <= 16.0) {
    rule = rule_24;
    half_pts = 12u;
  } else if (span <= 40.0) {
    rule = rule_32;
    half_pts = 16u;
  }
  const double inv_upper = 1.0 / upper;
  for (unsigned k = 0; k < half_pts; ++k) {
    for (int sign = -1; sign <= 1; sign += 2) {
      const double delta = width * (0.5 + sign * 0.5 * rule[k][0]);
      const double unit = (lower + delta) * inv_upper;
      const double squared = unit * unit;
      double term = 0.5 * rule[k][1] * range_exp(-argument * delta * (2 * lower + delta));
      for (unsigned n = 0; n <= maximum_order; ++n) {
        output[n] += term;
        term *= squared;
      }
    }
  }
  double factor = width * decay;
  for (unsigned n = 0; n <= maximum_order; ++n) {
    output[n] *= factor;
    factor *= upper * upper;
  }
  return true;
}

/** Full Boys moments for explicitly qualified positive-recurrence consumers.
 * At boundary one, the existing LR evaluator is exactly F_n(T), independent
 * of rho or omega. Reuse that numerical owner without changing the generic
 * Full quadrature schedule or differentiating through an evaluation branch:
 * geometry derivatives still consume dF_n/dT = -F_(n+1). A bounded series
 * failure retains the positive quadrature fallback. Its unit rho is only a
 * valid unused Full-operator parameter, not a replacement for physical rho.
 * Invalid arguments fail before touching the caller's maximum_order+1 doubles.
 */
template <unsigned MaximumOrder>
GENERATIVEQC_RANGE_HD inline bool bounded_full_range_moments(unsigned maximum_order,
                                                             double argument, double* output) {
  static_assert(MaximumOrder <= 14, "the validated full-moment domain ends at order 14");
  if (!output || maximum_order > MaximumOrder || !range_isfinite(argument) || argument < 0)
    return false;
  if (range_detail::long_moments(maximum_order, argument, 1.0, output)) return true;
  return bounded_range_moments<MaximumOrder>(maximum_order, argument, 1.0, CoulombRange::Full, 0,
                                             output);
}

/** Preserve the first-derivative moment boundary and caller storage contract.
 * Second-order geometry must opt into bounded_range_moments<14> with fifteen
 * owned doubles. Calling the established API with order fourteen still fails
 * before touching its output, protecting existing fourteen-element buffers.
 */
GENERATIVEQC_RANGE_HD inline bool range_moments(unsigned maximum_order, double argument, double rho,
                                                CoulombRange range, double omega, double* output) {
  return bounded_range_moments<13>(maximum_order, argument, rho, range, omega, output);
}
}  // namespace generativeqc::integrals
#undef GENERATIVEQC_RANGE_HD
#endif
