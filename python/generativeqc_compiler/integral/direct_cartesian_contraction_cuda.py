"""Compiler-owned emission of Direct Cartesian and generic contraction support.

These generated headers preserve the qualified Cartesian primitive evaluation and
generic contracted-ERI arithmetic while removing maintained native CUDA formula
owners. Runtime scheduling, screening, selectors and numerical policy remain
outside this module.
"""

from __future__ import annotations

_SOURCES = {
    "generated_direct_cartesian.cuh": r"""#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "scf/cuda/boys_table.cuh"
#include "scf/cuda/cartesian_angular.cuh"
#include "scf/cuda/coulomb_auxiliary.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/hermite_recurrence.cuh"
#include "scf/cuda/integral_limits.hpp"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda/scalar_math.cuh"

// Generated from the compiler-owned Direct Cartesian lowering.
// Do not edit this build artifact: change
// python/generativeqc_compiler/integral/direct_cartesian_contraction_cuda.py instead.
// Arithmetic/workspace order is preserved; host plans and queue policy remain native.
namespace generativeqc::scf::cuda_execution {

template <typename Scalar>
__device__ inline Scalar primitive_eri(double alpha, const Vec3<Scalar>& first, double beta,
                                       const Vec3<Scalar>& second, double gamma,
                                       const Vec3<Scalar>& third, double delta,
                                       const Vec3<Scalar>& fourth) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double inv_p = 1.0 / p;
  const double inv_q = 1.0 / q;
  const double mu = alpha * beta * inv_p;
  const double nu = gamma * delta * inv_q;
  const Vec3<Scalar> center_p = product_center(alpha, first, beta, second);
  const Vec3<Scalar> center_q = product_center(gamma, third, delta, fourth);
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  const double inv_sqrt_sum = rsqrt(p + q);
  const double inv_sum = inv_sqrt_sum * inv_sqrt_sum;
#else
  const double inv_sum = 1.0 / (p + q);
  const double inv_sqrt_sum = sqrt(inv_sum);
#endif
  const double rho = p * q * inv_sum;
  const double prefactor = 34.986836655249725694 * inv_p * inv_q * inv_sqrt_sum;
  return prefactor *
         qexp(-mu * distance_squared(first, second) - nu * distance_squared(third, fourth)) *
         boys0(rho * distance_squared(center_p, center_q));
}

/** Factor the Cartesian pair convolution before consuming Coulomb roots.
 *
 * H_axis[k] = sum_(t+u=k) E_ab[t] (-1)^u E_cd[u]. The Coulomb root depends
 * only on these three sums, so the six independent pair loops become three
 * bounded axis convolutions and one three-axis contraction. This rearranges
 * floating-point sums: callers must explicitly select this experiment.
 * The packed three-axis workspace has at most MaximumAngular+3 scalar entries;
 * it neither changes the Coulomb auxiliary nor stores primitive/AO quartets.
 */
template <unsigned MaximumAngular, typename Scalar, typename FirstCoefficients,
          typename SecondCoefficients, typename CoulombStates>
__device__ inline Scalar convolved_hermite_contraction(
    const Angular& angular_first, const Angular& angular_second,
    const Angular& angular_third, const Angular& angular_fourth,
    const FirstCoefficients* first_coefficients, const SecondCoefficients* second_coefficients,
    const CoulombStates& auxiliary) {
  static_assert(!std::is_same_v<Scalar, MixedPrecisionFloat>,
                "Hermite reassociation requires its own mixed-precision qualification");
  unsigned degree[3];
  for (unsigned axis = 0; axis < 3; ++axis)
    degree[axis] = angular_axis(angular_first, axis) + angular_axis(angular_second, axis) +
                   angular_axis(angular_third, axis) + angular_axis(angular_fourth, axis);
  // Generated shell bounds normally make this equality exact. Fail closed if
  // a malformed caller would exceed the packed workspace or auxiliary order.
  if (degree[0] + degree[1] + degree[2] > MaximumAngular) return scalar<Scalar>(NAN);
  const unsigned offsets[3] = {0, degree[0] + 1, degree[0] + degree[1] + 2};
  Scalar weights[MaximumAngular + 3];
  for (unsigned axis = 0; axis < 3; ++axis) {
    const unsigned first = angular_axis(angular_first, axis);
    const unsigned second = angular_axis(angular_second, axis);
    const unsigned third = angular_axis(angular_third, axis);
    const unsigned fourth = angular_axis(angular_fourth, axis);
    Scalar* row = weights + offsets[axis];
    for (unsigned k = 0; k <= degree[axis]; ++k) row[k] = scalar<Scalar>(0.0);
    for (unsigned t = 0; t <= first + second; ++t) {
      const Scalar left = first_coefficients[axis].at(first, second, t);
      for (unsigned u = 0; u <= third + fourth; ++u) {
        const double sign = (u & 1U) ? -1.0 : 1.0;
        row[t + u] = row[t + u] + sign * left * second_coefficients[axis].at(third, fourth, u);
      }
    }
  }
  Scalar value = scalar<Scalar>(0.0);
  for (unsigned t = 0; t <= degree[0]; ++t)
    for (unsigned u = 0; u <= degree[1]; ++u) {
      const Scalar xy = weights[t] * weights[offsets[1] + u];
      for (unsigned v = 0; v <= degree[2]; ++v)
        value = value + xy * weights[offsets[2] + v] * auxiliary.at(0, t, u, v);
    }
  return value;
}

/** Consume a prepared Coulomb simplex without recomputing Boys/recurrence.
 * Raw component evaluators and materialized shell-quartet consumers share this
 * exact loop and prefactor order; only the preparation lifetime differs. */
template <unsigned MaximumAngular, typename Scalar, typename FirstCoefficients,
          typename SecondCoefficients, typename CoulombStates>
__device__ inline Scalar consume_cartesian_coulomb_states(
    EvaluationReal<Scalar> p, EvaluationReal<Scalar> q, const Angular& angular_first,
    const Angular& angular_second, const Angular& angular_third, const Angular& angular_fourth,
    const FirstCoefficients* first_coefficients, const SecondCoefficients* second_coefficients,
    const CoulombStates& auxiliary) {
  // Factor loop-invariant bra and ket axis coefficients out of the inner loops
  // so the innermost phi loop performs a single Scalar multiply per radial state.
  const unsigned t_max = angular_first.x + angular_second.x;
  const unsigned u_max = angular_first.y + angular_second.y;
  const unsigned v_max = angular_first.z + angular_second.z;
  const unsigned tau_max = angular_third.x + angular_fourth.x;
  const unsigned nu_max = angular_third.y + angular_fourth.y;
  const unsigned phi_max = angular_third.z + angular_fourth.z;
  Scalar value = scalar<Scalar>(0.0);
  for (unsigned t = 0; t <= t_max; ++t) {
    const Scalar first_x = first_coefficients[0].at(angular_first.x, angular_second.x, t);
    for (unsigned u = 0; u <= u_max; ++u) {
      const Scalar first_xy =
          first_x * first_coefficients[1].at(angular_first.y, angular_second.y, u);
      for (unsigned v = 0; v <= v_max; ++v) {
        const Scalar first_value =
            first_xy * first_coefficients[2].at(angular_first.z, angular_second.z, v);
        Scalar ket_sum = scalar<Scalar>(0.0);
        for (unsigned tau = 0; tau <= tau_max; ++tau) {
          const Scalar second_x =
              ((tau & 1U) ? -1.0 : 1.0) *
              second_coefficients[0].at(angular_third.x, angular_fourth.x, tau);
          for (unsigned nu = 0; nu <= nu_max; ++nu) {
            const Scalar second_xy =
                (((nu & 1U) ? -1.0 : 1.0) * second_x) *
                second_coefficients[1].at(angular_third.y, angular_fourth.y, nu);
            Scalar phi_sum = scalar<Scalar>(0.0);
            for (unsigned phi = 0; phi <= phi_max; ++phi) {
              const Scalar term =
                  second_coefficients[2].at(angular_third.z, angular_fourth.z, phi) *
                  auxiliary.at(0, t + tau, u + nu, v + phi);
              phi_sum = (phi & 1U) ? (phi_sum - term) : (phi_sum + term);
            }
            ket_sum = ket_sum + second_xy * phi_sum;
          }
        }
        value = value + first_value * ket_sum;
      }
    }
  }
  EvaluationReal<Scalar> prefactor;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  if constexpr (std::is_same_v<EvaluationReal<Scalar>, double>) {
    prefactor = (34.986836655249725694 * rsqrt(p + q)) / (p * q);
  } else {
    prefactor = EvaluationReal<Scalar>{34.986836655249725694} / (p * q * qsqrt(p + q));
  }
#else
  prefactor = EvaluationReal<Scalar>{34.986836655249725694} / (p * q * qsqrt(p + q));
#endif
  return prefactor * value;
}

/** Typed compatibility entry for the retained scalar and forward-AD simplexes.
 * Spatial-response views use the same contraction body and prefactor order. */
template <unsigned MaximumAngular, typename Scalar, typename FirstCoefficients,
          typename SecondCoefficients>
__device__ inline Scalar consume_cartesian_coulomb(
    EvaluationReal<Scalar> p, EvaluationReal<Scalar> q, const Angular& angular_first,
    const Angular& angular_second, const Angular& angular_third, const Angular& angular_fourth,
    const FirstCoefficients* first_coefficients, const SecondCoefficients* second_coefficients,
    const CoulombAuxiliary<Scalar, MaximumAngular>& auxiliary) {
  return consume_cartesian_coulomb_states<MaximumAngular, Scalar>(p, q, angular_first,
      angular_second, angular_third, angular_fourth, first_coefficients, second_coefficients, auxiliary);
}

/** Read a first geometry jet from scalar spatial states, not four AD simplexes.
 * The shared Coulomb recurrence already defines dR(n,t,u,v)/d(P-Q)_axis as
 * the corresponding raised Cartesian state. All nine geometry seeds are kept:
 * this view also supports non-diagonal forward directions, not only atom seeds.
 * Exponents and range boundaries are fixed, as in the retained Dual3 contract.
 */
template <unsigned MaximumAngular>
struct CartesianCoulombSpatialResponse {
  const CoulombAuxiliary<double, MaximumAngular + 1U>& states;
  Vec3<Dual3> difference;

  __device__ inline Dual3 at(unsigned order, unsigned axis_x, unsigned axis_y,
                            unsigned axis_z) const {
    const double raised_x = states.at(order, axis_x + 1U, axis_y, axis_z);
    const double raised_y = states.at(order, axis_x, axis_y + 1U, axis_z);
    const double raised_z = states.at(order, axis_x, axis_y, axis_z + 1U);
    return {states.at(order, axis_x, axis_y, axis_z),
            difference.x.derivative_x * raised_x + difference.y.derivative_x * raised_y +
                difference.z.derivative_x * raised_z,
            difference.x.derivative_y * raised_x + difference.y.derivative_y * raised_y +
                difference.z.derivative_y * raised_z,
            difference.x.derivative_z * raised_x + difference.y.derivative_z * raised_y +
                difference.z.derivative_z * raised_z};
  }
};

/** Keep the incumbent contraction and optional reassociation independent of
 * whether preparation stores scalar states or complete forward jets. */
template <unsigned MaximumAngular, typename Scalar, typename FirstCoefficients,
          typename SecondCoefficients, typename CoulombStates>
__device__ inline Scalar contract_prepared_cartesian_coulomb(
    EvaluationReal<Scalar> p, EvaluationReal<Scalar> q, const Angular& angular_first,
    const Angular& angular_second, const Angular& angular_third, const Angular& angular_fourth,
    const FirstCoefficients* first_coefficients, const SecondCoefficients* second_coefficients,
    const CoulombStates& auxiliary, bool hermite_convolution) {
  if constexpr (MaximumAngular >= 5 && !std::is_same_v<Scalar, MixedPrecisionFloat>) {
    if (hermite_convolution) {
      const Scalar value = convolved_hermite_contraction<MaximumAngular, Scalar>(
          angular_first, angular_second, angular_third, angular_fourth,
          first_coefficients, second_coefficients, auxiliary);
      EvaluationReal<Scalar> prefactor;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
      if constexpr (std::is_same_v<EvaluationReal<Scalar>, double>) {
        prefactor = (34.986836655249725694 * rsqrt(p + q)) / (p * q);
      } else {
        prefactor = EvaluationReal<Scalar>{34.986836655249725694} / (p * q * qsqrt(p + q));
      }
#else
      prefactor = EvaluationReal<Scalar>{34.986836655249725694} / (p * q * qsqrt(p + q));
#endif
      return prefactor * value;
    }
  }
  return consume_cartesian_coulomb_states<MaximumAngular, Scalar>(
      p, q, angular_first, angular_second, angular_third, angular_fourth,
      first_coefficients, second_coefficients, auxiliary);
}

template <unsigned MaximumAngular, typename Scalar, typename FirstCoefficients,
          typename SecondCoefficients>
__device__ inline __noinline__ Scalar eri_cartesian_value(
    EvaluationReal<Scalar> p, EvaluationReal<Scalar> q, EvaluationReal<Scalar> rho,
    const Vec3<Scalar>& product_p, const Vec3<Scalar>& product_q, const Angular& angular_first,
    const Angular& angular_second, const Angular& angular_third, const Angular& angular_fourth,
    const FirstCoefficients* first_coefficients, const SecondCoefficients* second_coefficients,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0, bool reachable_coulomb = false, bool hermite_convolution = false) {
  static_assert(MaximumAngular <= kMaximumCoulombOrder);
  // The compiler consumer knows the exact AO-component roots. The shared
  // recurrence keeps their dependency closure, including Dual geometry jets;
  // this selection does not change the primitive/AO screening domain.
  CoulombComponentDomain domain{
      angular_first.x + angular_second.x + angular_third.x + angular_fourth.x,
      angular_first.y + angular_second.y + angular_third.y + angular_fourth.y,
      angular_first.z + angular_second.z + angular_third.z + angular_fourth.z,
      reachable_coulomb};
  if constexpr (MaximumAngular >= 7U && std::is_same_v<Scalar, Dual3>) {
    // Only the generic high-order derivative storage changes. Low orders,
    // single-direction AD and mixed precision keep their qualified owners.
    CoulombAuxiliary<double, MaximumAngular + 1U> auxiliary;
    const Vec3<double> scalar_product{product_p.x.value, product_p.y.value, product_p.z.value};
    const Vec3<double> scalar_center{product_q.x.value, product_q.y.value, product_q.z.value};
    domain.first_response = true;
    if (range == generativeqc::integrals::CoulombRange::Full)
      fill_coulomb<MaximumAngular + 1U>(rho, scalar_product, scalar_center, auxiliary, domain);
    else if (!fill_range_coulomb<MaximumAngular + 1U>(
                 rho, scalar_product, scalar_center, range, omega, auxiliary, domain))
      return scalar<Scalar>(NAN);
    const CartesianCoulombSpatialResponse<MaximumAngular> response{
        auxiliary, {product_p.x - product_q.x, product_p.y - product_q.y, product_p.z - product_q.z}};
    return contract_prepared_cartesian_coulomb<MaximumAngular, Scalar>(
        p, q, angular_first, angular_second, angular_third, angular_fourth,
        first_coefficients, second_coefficients, response, hermite_convolution);
  } else {
    CoulombAuxiliary<Scalar, MaximumAngular> auxiliary;
    if (range == generativeqc::integrals::CoulombRange::Full)
      fill_coulomb<MaximumAngular>(rho, product_p, product_q, auxiliary, domain);
    // The radial seed remains FP64; the shared recurrence follows Scalar,
    // including actual FP32 value work and unchanged FP64 geometry jets.
    else if (!fill_range_coulomb<MaximumAngular>(scalar_value(rho), product_p, product_q,
                                                 range, omega, auxiliary, domain))
      return scalar<Scalar>(NAN);
    return contract_prepared_cartesian_coulomb<MaximumAngular, Scalar>(
        p, q, angular_first, angular_second, angular_third, angular_fourth,
        first_coefficients, second_coefficients, auxiliary, hermite_convolution);
  }
}

template <unsigned MaximumAngular, typename Scalar>
__device__ inline Scalar primitive_eri_cartesian(
    double alpha, const Vec3<Scalar>& first, const Angular& angular_first, double beta,
    const Vec3<Scalar>& second, const Angular& angular_second, double gamma,
    const Vec3<Scalar>& third, const Angular& angular_third, double delta,
    const Vec3<Scalar>& fourth, const Angular& angular_fourth,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3<Scalar> product_p = product_center(alpha, first, beta, second);
  const Vec3<Scalar> product_q = product_center(gamma, third, delta, fourth);
  HermiteCoefficients<Scalar> first_coefficients[3];
  HermiteCoefficients<Scalar> second_coefficients[3];
  for (int axis = 0; axis < 3; ++axis) {
    fill_hermite(angular_axis(angular_first, axis), angular_axis(angular_second, axis),
                 vec_axis(product_p, axis), vec_axis(first, axis), vec_axis(second, axis), alpha,
                 beta, first_coefficients[axis]);
    fill_hermite(angular_axis(angular_third, axis), angular_axis(angular_fourth, axis),
                 vec_axis(product_q, axis), vec_axis(third, axis), vec_axis(fourth, axis), gamma,
                 delta, second_coefficients[axis]);
  }
  static_assert(MaximumAngular <= kMaximumCoulombOrder);
  return eri_cartesian_value<MaximumAngular>(p, q, rho, product_p, product_q, angular_first,
                                             angular_second, angular_third, angular_fourth,
                                             first_coefficients, second_coefficients, range, omega);
}

/**
 * Closed first-order Hermite contraction for canonical (p s | s s).
 *
 * The exact order-1 shell class has only one Cartesian component on the first
 * center. Generating its two reachable Hermite terms directly avoids all six
 * coefficient workspaces and the generic six-deep component contraction.
 */
template <typename Scalar>
__device__ inline Scalar primitive_eri_psss(int axis, double alpha, const Vec3<Scalar>& first,
                                            double beta, const Vec3<Scalar>& second, double gamma,
                                            const Vec3<Scalar>& third, double delta,
                                            const Vec3<Scalar>& fourth) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double inv_p = 1.0 / p;
  const double inv_q = 1.0 / q;
  const double mu = alpha * beta * inv_p;
  const double nu = gamma * delta * inv_q;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  const double inv_sqrt_sum = rsqrt(p + q);
  const double inv_sum = inv_sqrt_sum * inv_sqrt_sum;
#else
  const double inv_sum = 1.0 / (p + q);
  const double inv_sqrt_sum = sqrt(inv_sum);
#endif
  const double rho = p * q * inv_sum;
  const Vec3<Scalar> product_p = product_center(alpha, first, beta, second);
  const Vec3<Scalar> product_q = product_center(gamma, third, delta, fourth);
  Scalar boys[2];
  boys_values<1>(rho * distance_squared(product_p, product_q), boys);
  const Scalar pair_decay =
      qexp(-mu * distance_squared(first, second) - nu * distance_squared(third, fourth));
  const Scalar pa = vec_axis(product_p, axis) - vec_axis(first, axis);
  const Scalar pq = vec_axis(product_p, axis) - vec_axis(product_q, axis);
  const Scalar value = pa * boys[0] - (q * inv_sum) * pq * boys[1];
  return (34.986836655249725694 * inv_p * inv_q * inv_sqrt_sum) * pair_decay * value;
}

}  // namespace generativeqc::scf::cuda_execution
""",
    "generated_direct_contraction.cuh": r"""#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "scf/cuda/cartesian_angular.cuh"
#include "generated_direct_cartesian.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/integral_limits.hpp"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda/scalar_math.cuh"

// Generated from the compiler-owned Direct contraction lowering.
// Do not edit this build artifact: change
// python/generativeqc_compiler/integral/direct_cartesian_contraction_cuda.py instead.
// Arithmetic/reduction order is preserved; host plans and queue policy remain native.
namespace generativeqc::scf::cuda_execution {

/** Keep primitive/term order shared when a consumer proves a narrower
 * primitive recurrence domain. The callable changes only that recurrence. */
template <unsigned MaximumAngular, typename Scalar, typename Primitive>
__device__ inline __noinline__ Scalar contracted_eri_cartesian_with(
    const DeviceBatch& batch, std::int64_t ao_i, std::int64_t ao_j, std::int64_t ao_k,
    std::int64_t ao_l, std::int32_t shell_i, std::int32_t shell_j, std::int32_t shell_k,
    std::int32_t shell_l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range,
    double omega, const Primitive& primitive) {
  static_assert(MaximumAngular <= kMaximumCoulombOrder);
  const Vec3<Scalar> first =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_i], derivative_coordinate);
  const Vec3<Scalar> second =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_j], derivative_coordinate);
  const Vec3<Scalar> third =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_k], derivative_coordinate);
  const Vec3<Scalar> fourth =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_l], derivative_coordinate);
  const unsigned first_terms = batch.ao_term_counts[ao_i];
  const unsigned second_terms = batch.ao_term_counts[ao_j];
  const unsigned third_terms = batch.ao_term_counts[ao_k];
  const unsigned fourth_terms = batch.ao_term_counts[ao_l];

  Scalar result = scalar<Scalar>(0.0);
  for (std::int64_t a = batch.shell_primitive_offsets[shell_i];
       a < batch.shell_primitive_offsets[shell_i + 1]; ++a) {
    const double coeff_a = batch.primitive_coefficients[a];
    const double exp_a = batch.primitive_exponents[a];
    for (std::int64_t b = batch.shell_primitive_offsets[shell_j];
         b < batch.shell_primitive_offsets[shell_j + 1]; ++b) {
      const double coeff_ab = coeff_a * batch.primitive_coefficients[b];
      const double exp_b = batch.primitive_exponents[b];
      for (std::int64_t c = batch.shell_primitive_offsets[shell_k];
           c < batch.shell_primitive_offsets[shell_k + 1]; ++c) {
        const double coeff_abc = coeff_ab * batch.primitive_coefficients[c];
        const double exp_c = batch.primitive_exponents[c];
        for (std::int64_t d = batch.shell_primitive_offsets[shell_l];
             d < batch.shell_primitive_offsets[shell_l + 1]; ++d) {
          const double weight = coeff_abc * batch.primitive_coefficients[d];
          const double exp_d = batch.primitive_exponents[d];
          for (unsigned first_term = 0; first_term < first_terms; ++first_term) {
            const Angular first_angular = ao_angular(batch, ao_i, first_term);
            const double w1 = weight * ao_term_coefficient(batch, ao_i, first_term);
            for (unsigned second_term = 0; second_term < second_terms; ++second_term) {
              const Angular second_angular = ao_angular(batch, ao_j, second_term);
              const double w12 = w1 * ao_term_coefficient(batch, ao_j, second_term);
              for (unsigned third_term = 0; third_term < third_terms; ++third_term) {
                const Angular third_angular = ao_angular(batch, ao_k, third_term);
                const double w123 = w12 * ao_term_coefficient(batch, ao_k, third_term);
                for (unsigned fourth_term = 0; fourth_term < fourth_terms; ++fourth_term) {
                  result = result + w123 * ao_term_coefficient(batch, ao_l, fourth_term) *
                                        primitive(
                                            exp_a, first, first_angular,
                                            exp_b, second, second_angular,
                                            exp_c, third, third_angular,
                                            exp_d, fourth,
                                            ao_angular(batch, ao_l, fourth_term), range, omega);
                }
              }
            }
          }
        }
      }
    }
  }
  return result;
}

template <unsigned MaximumAngular, typename Scalar>
__device__ inline Scalar contracted_eri_cartesian(
    const DeviceBatch& batch, std::int64_t ao_i, std::int64_t ao_j, std::int64_t ao_k,
    std::int64_t ao_l, std::int32_t shell_i, std::int32_t shell_j, std::int32_t shell_k,
    std::int32_t shell_l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  const auto primitive = [](double a, const Vec3<Scalar>& first, const Angular& ai,
                            double b, const Vec3<Scalar>& second, const Angular& aj,
                            double c, const Vec3<Scalar>& third, const Angular& ak,
                            double d, const Vec3<Scalar>& fourth, const Angular& al,
                            generativeqc::integrals::CoulombRange op, double w) {
    return primitive_eri_cartesian<MaximumAngular>(a, first, ai, b, second, aj,
                                                   c, third, ak, d, fourth, al, op, w);
  };
  return contracted_eri_cartesian_with<MaximumAngular, Scalar>(
      batch, ao_i, ao_j, ao_k, ao_l, shell_i, shell_j, shell_k, shell_l,
      derivative_coordinate, range, omega, primitive);
}

template <unsigned MaximumAngular, typename Scalar>
__device__ inline Scalar contracted_eri_order(
    const DeviceBatch& batch, std::int32_t system, std::int32_t i, std::int32_t j, std::int32_t k,
    std::int32_t l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  static_assert(MaximumAngular <= kMaximumCoulombOrder);
  const std::int64_t base = static_cast<std::int64_t>(system) * batch.nbf;
  const std::int64_t ao_i = base + i;
  const std::int64_t ao_j = base + j;
  const std::int64_t ao_k = base + k;
  const std::int64_t ao_l = base + l;
  const std::int32_t shell_i = batch.ao_shells[ao_i];
  const std::int32_t shell_j = batch.ao_shells[ao_j];
  const std::int32_t shell_k = batch.ao_shells[ao_k];
  const std::int32_t shell_l = batch.ao_shells[ao_l];
  if (range != generativeqc::integrals::CoulombRange::Full) {
    return contracted_eri_cartesian<MaximumAngular, Scalar>(
        batch, ao_i, ao_j, ao_k, ao_l, shell_i, shell_j, shell_k, shell_l,
        derivative_coordinate, range, omega);
  }
  if constexpr (MaximumAngular == 0) {
    const Vec3<Scalar> first =
        atom_position<Scalar>(batch, batch.shell_atoms[shell_i], derivative_coordinate);
    const Vec3<Scalar> second =
        atom_position<Scalar>(batch, batch.shell_atoms[shell_j], derivative_coordinate);
    const Vec3<Scalar> third =
        atom_position<Scalar>(batch, batch.shell_atoms[shell_k], derivative_coordinate);
    const Vec3<Scalar> fourth =
        atom_position<Scalar>(batch, batch.shell_atoms[shell_l], derivative_coordinate);
    const double ao_weight = ao_term_coefficient(batch, ao_i, 0) *
                             ao_term_coefficient(batch, ao_j, 0) *
                             ao_term_coefficient(batch, ao_k, 0) *
                             ao_term_coefficient(batch, ao_l, 0);
    Scalar result = scalar<Scalar>(0.0);
    for (std::int64_t a = batch.shell_primitive_offsets[shell_i];
         a < batch.shell_primitive_offsets[shell_i + 1]; ++a) {
      const double wa = ao_weight * batch.primitive_coefficients[a];
      const double exp_a = batch.primitive_exponents[a];
      for (std::int64_t b = batch.shell_primitive_offsets[shell_j];
           b < batch.shell_primitive_offsets[shell_j + 1]; ++b) {
        const double wab = wa * batch.primitive_coefficients[b];
        const double exp_b = batch.primitive_exponents[b];
        for (std::int64_t c = batch.shell_primitive_offsets[shell_k];
             c < batch.shell_primitive_offsets[shell_k + 1]; ++c) {
          const double wabc = wab * batch.primitive_coefficients[c];
          const double exp_c = batch.primitive_exponents[c];
          for (std::int64_t d = batch.shell_primitive_offsets[shell_l];
               d < batch.shell_primitive_offsets[shell_l + 1]; ++d) {
            result = result +
                     (wabc * batch.primitive_coefficients[d]) *
                         primitive_eri(exp_a, first, exp_b, second, exp_c, third,
                                       batch.primitive_exponents[d], fourth);
          }
        }
      }
    }
    return result;
  } else {
    return contracted_eri_cartesian<MaximumAngular, Scalar>(batch, ao_i, ao_j, ao_k, ao_l, shell_i,
                                                            shell_j, shell_k, shell_l,
                                                            derivative_coordinate, range, omega);
  }
}

template <typename Scalar>
__device__ inline Scalar contracted_eri(
    const DeviceBatch& batch, std::int32_t system, std::int32_t i, std::int32_t j, std::int32_t k,
    std::int32_t l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  const std::int64_t base = static_cast<std::int64_t>(system) * batch.nbf;
  const std::int32_t shell_i = batch.ao_shells[base + i];
  const std::int32_t shell_j = batch.ao_shells[base + j];
  const std::int32_t shell_k = batch.ao_shells[base + k];
  const std::int32_t shell_l = batch.ao_shells[base + l];
  // Shell angular momentum is invariant across Cartesian expansion terms, so
  // one contracted-quartet dispatch covers every primitive and sparse
  // spherical term below it.
  const unsigned maximum = batch.shell_angular[shell_i] + batch.shell_angular[shell_j] +
                           batch.shell_angular[shell_k] + batch.shell_angular[shell_l];
  switch (maximum) {
    case 0:
      return contracted_eri_order<0, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 1:
      return contracted_eri_order<1, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 2:
      return contracted_eri_order<2, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 3:
      return contracted_eri_order<3, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 4:
      return contracted_eri_order<4, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 5:
      return contracted_eri_order<5, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 6:
      return contracted_eri_order<6, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 7:
      return contracted_eri_order<7, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 8:
      return contracted_eri_order<8, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 9:
      return contracted_eri_order<9, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                             range, omega);
    case 10:
      return contracted_eri_order<10, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                              range, omega);
    case 11:
      return contracted_eri_order<11, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                              range, omega);
    case 12:
      return contracted_eri_order<12, Scalar>(batch, system, i, j, k, l, derivative_coordinate,
                                              range, omega);
  }
  return scalar<Scalar>(0.0);
}

}  // namespace generativeqc::scf::cuda_execution
""",
    "generated_direct_eri_materialization.cuh": r"""#pragma once

#include "generated_direct_contraction.cuh"

// Compiler-owned dense value schedule; native launch and allocation stay with SCF.
namespace generativeqc::scf::cuda_execution {

/** Produce one exact Coulomb orbit in the dense public-AO tensor.
 * The caller's flat grid is retained, but only i>=j, k>=l and (ij)>=(kl)
 * evaluate the shared contracted ERI. Each dense slot belongs to exactly one
 * such thread, including coincident indices; repeated stores within that
 * thread are identical and need no atomic operation. Orbit mates share the
 * representative FP64 evaluation; independently reduced mates may differ by
 * roundoff. No derivative or screened integral inherits this value-only
 * permutation schedule. The selected system uses the original packed batch
 * metadata, while the caller supplies exactly one system's dense output.
 */
__device__ inline void materialize_eri_system_orbit(
    DeviceBatch batch, std::int32_t system, std::size_t element, double* eri) {
  const std::size_t n = static_cast<std::size_t>(batch.nbf);
  const std::size_t count = n * n * n * n;
  if (element >= count) return;
  std::size_t local = element;
  const auto l = static_cast<std::int32_t>(local % n); local /= n;
  const auto k = static_cast<std::int32_t>(local % n); local /= n;
  const auto j = static_cast<std::int32_t>(local % n);
  const auto i = static_cast<std::int32_t>(local / n);
  if (i < j || k < l || static_cast<std::size_t>(i) * n + j < static_cast<std::size_t>(k) * n + l)
    return;
  const double value = contracted_eri<double>(batch, system, i, j, k, l, -1);
  const auto store = [&](std::size_t a, std::size_t b, std::size_t c, std::size_t d) {
    eri[((a * n + b) * n + c) * n + d] = value;
  };
  store(i, j, k, l); store(j, i, k, l); store(i, j, l, k); store(j, i, l, k);
  store(k, l, i, j); store(l, k, i, j); store(k, l, j, i); store(l, k, j, i);
}

/** Apply the same single-system schedule to a batch-major resident tensor. */
__device__ inline void materialize_eri_orbit(DeviceBatch batch, std::size_t element, double* eri) {
  const std::size_t n = static_cast<std::size_t>(batch.nbf);
  const std::size_t count = n * n * n * n;
  if (element >= static_cast<std::size_t>(batch.batch_size) * count) return;
  const auto system = static_cast<std::int32_t>(element / count);
  materialize_eri_system_orbit(batch, system, element % count,
                               eri + static_cast<std::size_t>(system) * count);
}

}  // namespace generativeqc::scf::cuda_execution
""",
}


def emit_direct_cartesian_contraction_headers() -> dict[str, str]:
    """Return generated Direct Cartesian/contraction headers by filename."""

    return dict(_SOURCES)


def emit_direct_cartesian_cpu_header() -> str:
    """Lower the same bounded Cartesian/AD recurrence to native-host FP64.

    Only execution qualifiers change. In particular, CPU range derivatives
    use CUDA's simplex workspace, radial-moment derivative seeds and exact
    Cartesian contraction, rather than enumerating a JIT per component.
    """
    return (
        _SOURCES["generated_direct_cartesian.cuh"]
        .replace(
            "#include <cuda_runtime.h>", '#include "integrals/execution_qualifiers.hpp"'
        )
        .replace("__device__", "GENERATIVEQC_ERI_DEVICE")
        .replace("__noinline__", "__attribute__((noinline))")
    )
