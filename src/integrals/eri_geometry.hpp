#ifndef GENERATIVEQC_INTEGRALS_ERI_GEOMETRY_HPP
#define GENERATIVEQC_INTEGRALS_ERI_GEOMETRY_HPP

#include <type_traits>

#include "integrals/range_moments.hpp"

#ifdef __CUDACC__
#define GENERATIVEQC_ERI_HD __host__ __device__
#else
#define GENERATIVEQC_ERI_HD
#endif

namespace generativeqc::integrals {

/** Bind unnormalized primitive Gaussian centers for a shared radial kernel.
 * All radial operators (Coulomb, range-separated, and F12 geminal) share these
 * product centers, pair decay factors, prefactor, and T = rho |P - Q|^2.
 * Unit Gaussian slots describe a three-center integral (slot 3) or a
 * two-center metric (slots 1 and 3).
 */
template <typename Geometry, unsigned MaximumOrder = 13, unsigned UnitGaussianSlots = 0>
GENERATIVEQC_ERI_HD bool bind_eri_centers(const double* exponents, const double* centers,
                                          unsigned maximum_order, Geometry& geometry,
                                          double& argument) {
  // The explicit bound protects both legacy fourteen-moment geometry and
  // second-order / F12 geometry. A smaller caller array cannot silently overflow.
  static_assert(std::extent<decltype(geometry.boys)>::value > MaximumOrder,
                "ERI geometry must own every moment in its declared domain");
  // Internal DF lowering may attach a zero-exponent, zero-angular unit Gaussian
  // in slots one/three. The ordinary four-center binder still rejects ALL zero
  // exponents. A masked slot must be exactly zero; real physical slots stay
  // strictly positive. This is not an extra public primitive-exponent domain.
  static_assert(UnitGaussianSlots == 0 || UnitGaussianSlots == 8 || UnitGaussianSlots == 10,
                "only explicit three-center/metric unit-Gaussian layouts are supported");
  if (maximum_order > MaximumOrder) return false;
  if (!exponents || !centers) return false;
  for (unsigned slot = 0; slot < 4; ++slot) {
    const bool unit_gaussian = (UnitGaussianSlots & (1u << slot)) != 0;
    if (!std::isfinite(exponents[slot]) ||
        (unit_gaussian ? exponents[slot] != 0 : exponents[slot] <= 0))
      return false;
    for (unsigned axis = 0; axis < 3; ++axis)
      if (!std::isfinite(centers[3 * slot + axis])) return false;
  }
  const double p = exponents[0] + exponents[1], q = exponents[2] + exponents[3];
  if (!std::isfinite(p + q)) return false;
  const double mu = (exponents[0] / p) * exponents[1];
  const double nu = (exponents[2] / q) * exponents[3];
  geometry.inverse_two_p = 0.5 / p;
  geometry.inverse_two_q = 0.5 / q;
  geometry.rho = p < q ? p / (1 + p / q) : q / (1 + q / p);
  double distance = 0, decay_argument = 0;
  for (unsigned slot = 0; slot < 4; ++slot)
    geometry.product_scales[slot] = exponents[slot] / (slot < 2 ? p : q);
  for (unsigned axis = 0; axis < 3; ++axis) {
    const double ab = centers[axis] - centers[3 + axis];
    const double cd = centers[6 + axis] - centers[9 + axis];
    const double first = centers[axis] - geometry.product_scales[1] * ab;
    const double second = centers[6 + axis] - geometry.product_scales[3] * cd;
    geometry.difference[axis] = first - second;
    distance += geometry.difference[axis] * geometry.difference[axis];
    decay_argument += mu * ab * ab + nu * cd * cd;
    for (unsigned slot = 0; slot < 4; ++slot) {
      geometry.shifts[slot][axis] = (slot < 2 ? first : second) - centers[3 * slot + axis];
      const double pair_decay = slot < 2 ? mu * ab : nu * cd;
      geometry.decay[slot][axis] = (slot % 2 ? 2.0 : -2.0) * pair_decay;
    }
  }
  constexpr double pi = 0x1.921fb54442d18p+1;
  geometry.prefactor =
      (2 * std::pow(pi, 2.5) / p / q / std::sqrt(p + q)) * std::exp(-decay_argument);
  argument = geometry.rho * distance;
  return std::isfinite(geometry.prefactor) && std::isfinite(argument) &&
         std::isfinite(geometry.rho) && geometry.rho > 0.;
}

/** Bind unnormalized primitive geometry to a generated Hermite/AD callable.
 * The caller supplies four positive exponents and twelve center coordinates.
 * Contraction coefficients, component normalization and external cotangents
 * belong in the callable's weights, exactly once. The Geometry template is
 * the compiler's existing geometry-factored weighted ERI interface.
 *
 * This binder uses the explicit radial operator and never screens. It does
 * not replace the established full-Coulomb native/HF geometry path. Derived
 * overflow is reported to the caller; there is no fallback to another kernel.
 * PositiveFullRangeMoments opts qualified CPU consumers into the shared
 * positive Full-moment evaluator. The default and all LR/SR calls retain their
 * existing schedule, and the opt-in does not widen the geometry input domain.
 */
template <typename Geometry, unsigned MaximumOrder = 13, unsigned UnitGaussianSlots = 0,
          bool PositiveFullRangeMoments = false>
GENERATIVEQC_ERI_HD bool make_eri_geometry(const double* exponents, const double* centers,
                                           unsigned maximum_order, CoulombRange range, double omega,
                                           Geometry& geometry) {
  double argument;
  if (!bind_eri_centers<Geometry, MaximumOrder, UnitGaussianSlots>(exponents, centers,
                                                                   maximum_order, geometry,
                                                                   argument))
    return false;
  if constexpr (PositiveFullRangeMoments) {
    if (range == CoulombRange::Full && omega == 0 &&
        bounded_full_range_moments<MaximumOrder>(maximum_order, argument, geometry.boys))
      return true;
  }
  return bounded_range_moments<MaximumOrder>(maximum_order, argument, geometry.rho, range, omega,
                                             geometry.boys);
}
}  // namespace generativeqc::integrals
#undef GENERATIVEQC_ERI_HD
#endif
