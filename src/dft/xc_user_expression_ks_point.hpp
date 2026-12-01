#pragma once

#include <cmath>
#include <limits>

#include "semilocal_point_value.hpp"

namespace generativeqc::dft::user_expression {

#ifdef __CUDACC__
#define GQC_USER_XC_POINT __device__
#else
#define GQC_USER_XC_POINT
#endif

/** Adapt canonical rho/sigma/tau derivatives to the existing polarized point ABI.
 * A nonfinite energy sentinel prevents publication in both quadrature consumers. */
template <unsigned Mask, class Scalar>
GQC_USER_XC_POINT SemilocalPointValue ks_point(const double rho[2], const double (&gradient)[2][3],
                                               const double tau[2], Scalar scalar) noexcept {
  static_assert(Mask == 1 || Mask == 7 || Mask == 15);
  constexpr unsigned features = Mask == 1 ? 2 : Mask == 7 ? 5 : 7;
  const double invalid = std::numeric_limits<double>::quiet_NaN();
  if (rho[0] < 0 || rho[1] < 0) return {invalid};
  double input[features]{rho[0], rho[1]};
  if constexpr (Mask != 1) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      input[2] += gradient[0][axis] * gradient[0][axis];
      input[3] += gradient[0][axis] * gradient[1][axis];
      input[4] += gradient[1][axis] * gradient[1][axis];
    }
  }
  if constexpr (Mask == 15) {
    if (tau[0] < 0 || tau[1] < 0) return {invalid};
    input[5] = tau[0];
    input[6] = tau[1];
  }
  for (double value : input)
    if (!std::isfinite(value)) return {invalid};
  double values[features + 1];
  scalar(input, values);
  for (const auto value : values)
    if (!std::isfinite(value)) return {invalid};
  SemilocalPointValue point{values[0], {values[1], values[2]}};
  if constexpr (Mask != 1) {
    for (unsigned axis = 0; axis < 3; ++axis) {
      point.gradient[0][axis] = 2 * values[3] * gradient[0][axis] + values[4] * gradient[1][axis];
      point.gradient[1][axis] = 2 * values[5] * gradient[1][axis] + values[4] * gradient[0][axis];
      if (!std::isfinite(point.gradient[0][axis]) || !std::isfinite(point.gradient[1][axis]))
        return {invalid};
    }
  }
  if constexpr (Mask == 15) {
    point.kinetic[0] = 0.5 * values[6];
    point.kinetic[1] = 0.5 * values[7];
  }
  return point;
}

#undef GQC_USER_XC_POINT

}  // namespace generativeqc::dft::user_expression
