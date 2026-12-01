#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace generativeqc::dft::dispersion::chg {

/** Original ωB97X-D uses the D2 element table, not D3 coordination interpolation.
 * Grimme, J. Comput. Chem. 27, 1787–1799 (2006); radii in Å and C6 in
 * J nm^6/mol. The published parameter domain ends at Xe. */
inline constexpr std::array radii{0.00, 0.91, 0.92, 0.75, 1.28, 1.35, 1.32, 1.27, 1.22, 1.17, 1.13,
                                  1.04, 1.24, 1.49, 1.56, 1.55, 1.53, 1.49, 1.45, 1.35, 1.34, 1.42,
                                  1.42, 1.42, 1.42, 1.42, 1.42, 1.42, 1.42, 1.42, 1.42, 1.50, 1.57,
                                  1.60, 1.61, 1.59, 1.57, 1.48, 1.46, 1.49, 1.49, 1.49, 1.49, 1.49,
                                  1.49, 1.49, 1.49, 1.49, 1.49, 1.52, 1.64, 1.71, 1.72, 1.72, 1.71};
inline constexpr std::array c6{0.00,  0.14,  0.08,  1.61,  1.61,  3.13,  1.75,  1.23,  0.70,  0.75,
                               0.63,  5.71,  5.71,  10.79, 9.23,  7.84,  5.57,  5.07,  4.61,  10.80,
                               10.80, 10.80, 10.80, 10.80, 10.80, 10.80, 10.80, 10.80, 10.80, 10.80,
                               10.80, 16.99, 17.10, 16.37, 12.64, 12.47, 12.01, 24.67, 24.67, 24.67,
                               24.67, 24.67, 24.67, 24.67, 24.67, 24.67, 24.67, 24.67, 24.67, 37.32,
                               38.71, 38.44, 31.74, 31.50, 29.99};
static_assert(radii.size() == c6.size());

inline bool supports(int atomic_number) noexcept {
  return atomic_number > 0 && static_cast<std::size_t>(atomic_number) < radii.size();
}

struct Pair {
  double energy;
  double radial_gradient;
};

/** Evaluate -C6/R^6 / (1 + 6(R0/R)^12) and optionally its radial derivative.
 * The equivalent short-range polynomial avoids multiplying infinity by zero. */
inline Pair pair(int first, int second, double distance, bool gradient) noexcept {
  constexpr double scaled_radius_to_bohr = 1.1 * 1.889725989;
  constexpr double c6_to_atomic_units = 17.3452526988733;
  const double radius = scaled_radius_to_bohr * (radii[first] + radii[second]);
  const double ratio = distance <= radius ? distance / radius : radius / distance;
  const double square = ratio * ratio;
  const double sixth = square * square * square;
  const double twelfth = sixth * sixth;
  const double damp_denominator = distance <= radius ? twelfth + 6 : 1 + 6 * twelfth;
  const double damping = (distance <= radius ? twelfth : 1) / damp_denominator;
  const double inverse_radius2 = 1 / (radius * radius);
  const double energy = -c6_to_atomic_units * std::sqrt(c6[first] * c6[second]) * inverse_radius2 *
                        inverse_radius2 * inverse_radius2 * sixth / damp_denominator;
  return {energy, gradient ? energy / distance * (6 - 12 * damping) : 0.0};
}

}  // namespace generativeqc::dft::dispersion::chg
