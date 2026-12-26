"""Compiler-owned emission of the retained Direct source-contraction helper.

This is an ownership migration of the qualified contraction arithmetic. Queue,
screening, selector and schedule policy remain native. The emitted CUDA keeps
the existing arithmetic and reduction order while removing a maintained native
scientific source owner.
"""

from __future__ import annotations

from .direct_cooperative_gradient_cuda import emit_cooperative_direct_force_support
from .direct_pair_materialized_cuda import emit_direct_pair_materialized_support
from .direct_pair_materialized_gradient_cuda import (
    emit_direct_pair_materialized_gradient_support,
)

_SOURCE = r"""#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "integrals/range_moments.hpp"
#include "scf/cuda/cartesian_angular.cuh"
#include "generated_direct_cartesian.cuh"
#include "generated_direct_contraction.cuh"
#include "generated_direct_order2_shell.cuh"
#include "generated_direct_shell_class.cuh"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda/scalar_math.cuh"

// Generated from the compiler-owned Direct source-contraction lowering.
// Do not edit this build artifact: change
// python/generativeqc_compiler/integral/direct_source_contraction_cuda.py instead.
// Arithmetic and reduction order are preserved; host plans and queue policy remain native.
namespace generativeqc::scf::cuda_execution {

/** Evaluate a public-AO Schwarz diagonal with proved shell-pair extents.
 * Keep the generic owner's primitive/term summation, including signed spherical
 * coefficients. Only the primitive recurrence workspace is specialized; no
 * AO permutation, diagonal approximation or Cartesian bound is substituted. */
template <unsigned FirstAngular, unsigned SecondAngular>
__device__ inline double contracted_public_schwarz_shell_pair(
    const DeviceBatch& batch, std::int32_t system, std::int32_t i, std::int32_t j) {
  constexpr unsigned Order = 2U * (FirstAngular + SecondAngular);
  const auto base = static_cast<std::int64_t>(system) * batch.nbf;
  const auto shell_i = batch.ao_shells[base + i], shell_j = batch.ao_shells[base + j];
  const auto primitive = [](double a, const Vec3<double>& first, const Angular& ai,
                            double b, const Vec3<double>& second, const Angular& aj,
                            double c, const Vec3<double>& third, const Angular& ak,
                            double d, const Vec3<double>& fourth, const Angular& al,
                            generativeqc::integrals::CoulombRange, double) {
    return primitive_eri_cartesian_shell_class<FirstAngular, SecondAngular,
                                               FirstAngular, SecondAngular>(
        a, first, ai, b, second, aj, c, third, ak, d, fourth, al);
  };
  return contracted_eri_cartesian_with<Order, double>(
      batch, base + i, base + j, base + i, base + j,
      shell_i, shell_j, shell_i, shell_j, -1,
      generativeqc::integrals::CoulombRange::Full, 0.0, primitive);
}

/**
 * Contract one quartet of normalized Cartesian source AOs.
 *
 * Public spherical AOs are handled by transforming their density before this
 * evaluator and their Fock matrix afterwards. Each source AO therefore has
 * exactly one angular component, eliminating the sparse term-product loops
 * from the dominant direct Fock and force recurrences.
 */
template <unsigned FirstShellAngular, unsigned SecondShellAngular, unsigned ThirdShellAngular,
          unsigned FourthShellAngular, typename Scalar, bool PairedRanges = false>
__device__ inline CartesianRangeResult<Scalar, PairedRanges> contracted_eri_cartesian_source_shell_class(
    const DeviceBatch& batch, std::int64_t ao_i, std::int64_t ao_j, std::int64_t ao_k,
    std::int64_t ao_l, std::int32_t shell_i, std::int32_t shell_j, std::int32_t shell_k,
    std::int32_t shell_l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  constexpr unsigned MaximumAngular =
      FirstShellAngular + SecondShellAngular + ThirdShellAngular + FourthShellAngular;
  const Vec3<Scalar> first =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_i], derivative_coordinate);
  const Vec3<Scalar> second =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_j], derivative_coordinate);
  const Vec3<Scalar> third =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_k], derivative_coordinate);
  const Vec3<Scalar> fourth =
      atom_position<Scalar>(batch, batch.shell_atoms[shell_l], derivative_coordinate);
  const Angular angular_first = direct_ao_angular(batch, ao_i);
  const Angular angular_second = direct_ao_angular(batch, ao_j);
  const Angular angular_third = direct_ao_angular(batch, ao_k);
  const Angular angular_fourth = direct_ao_angular(batch, ao_l);
  using CoefficientScalar =
      std::conditional_t<std::is_same_v<Scalar, MixedPrecisionFloat>, Scalar, double>;
  const CoefficientScalar angular_coefficient =
      CoefficientScalar{batch.direct_ao_coefficients[ao_i] * batch.direct_ao_coefficients[ao_j] *
                        batch.direct_ao_coefficients[ao_k] * batch.direct_ao_coefficients[ao_l]};

  // Independent experimental value/derivative bits permit attribution without
  // changing density, primitive admission or the established mixed evaluator.
  constexpr unsigned source_role =
      (std::is_same_v<Scalar, double> || std::is_same_v<Scalar, MixedPrecisionFloat>) ? 1U :
      (std::is_same_v<Scalar, Dual> || std::is_same_v<Scalar, Dual3> ? 2U : 0U);
  const bool reachable_coulomb = (batch.direct_coulomb_reachable & source_role) != 0;
  const bool hermite_convolution = !std::is_same_v<Scalar, MixedPrecisionFloat> &&
      (batch.direct_hermite_convolution & source_role) != 0;
  CartesianRangeResult<Scalar, PairedRanges> result;
  if constexpr (PairedRanges)
    result = {scalar<Scalar>(0.0), scalar<Scalar>(0.0)};
  else
    result = scalar<Scalar>(0.0);
  const std::int64_t a_begin = batch.shell_primitive_offsets[shell_i];
  const std::int64_t a_end = batch.shell_primitive_offsets[shell_i + 1];
  const std::int64_t b_begin = batch.shell_primitive_offsets[shell_j];
  const std::int64_t b_end = batch.shell_primitive_offsets[shell_j + 1];
  const std::int64_t c_begin = batch.shell_primitive_offsets[shell_k];
  const std::int64_t c_end = batch.shell_primitive_offsets[shell_k + 1];
  const std::int64_t d_begin = batch.shell_primitive_offsets[shell_l];
  const std::int64_t d_end = batch.shell_primitive_offsets[shell_l + 1];
  for (std::int64_t a = a_begin; a < a_end; ++a) {
    const double exp_a = batch.primitive_exponents[a];
    const CoefficientScalar weight_a = angular_coefficient * batch.primitive_coefficients[a];
    for (std::int64_t b = b_begin; b < b_end; ++b) {
      const double exp_b = batch.primitive_exponents[b];
      const CoefficientScalar weight_ab = weight_a * batch.primitive_coefficients[b];
      for (std::int64_t c = c_begin; c < c_end; ++c) {
        const double exp_c = batch.primitive_exponents[c];
        const CoefficientScalar weight_abc = weight_ab * batch.primitive_coefficients[c];
        for (std::int64_t d = d_begin; d < d_end; ++d) {
          const CoefficientScalar weight = weight_abc * batch.primitive_coefficients[d];
          const double exp_d = batch.primitive_exponents[d];
          if constexpr (PairedRanges) {
            const auto values = primitive_eri_cartesian_shell_pairs<
                FirstShellAngular, SecondShellAngular, ThirdShellAngular,
                FourthShellAngular, Scalar, true>(
                exp_a, first, angular_first,
                exp_b, second, angular_second,
                exp_c, third, angular_third,
                exp_d, fourth, angular_fourth, range, omega,
                reachable_coulomb, hermite_convolution);
            result.full = result.full + weight * values.full;
            result.selected = result.selected + weight * values.selected;
          } else if (range != generativeqc::integrals::CoulombRange::Full) {
            result =
                result +
                weight * primitive_eri_cartesian_shell_pairs<FirstShellAngular, SecondShellAngular,
                                                          ThirdShellAngular, FourthShellAngular>(
                             exp_a, first, angular_first,
                             exp_b, second, angular_second,
                             exp_c, third, angular_third,
                             exp_d, fourth, angular_fourth, range, omega,
                             reachable_coulomb, hermite_convolution);
          } else if constexpr (MaximumAngular == 0) {
            result = result + weight * primitive_eri(exp_a, first,
                                                     exp_b, second,
                                                     exp_c, third,
                                                     exp_d, fourth);
          } else {
            result =
                result +
                weight * primitive_eri_cartesian_shell_class<FirstShellAngular, SecondShellAngular,
                                                             ThirdShellAngular, FourthShellAngular>(
                             exp_a, first, angular_first,
                             exp_b, second, angular_second,
                             exp_c, third, angular_third,
                             exp_d, fourth, angular_fourth,
                             reachable_coulomb, hermite_convolution);
          }
        }
      }
    }
  }
  return result;
}

/** Canonicalize one Cartesian source quartet to its exact shell class. */
template <unsigned ShellClass, typename Scalar, bool PairedRanges = false>
__device__ inline CartesianRangeResult<Scalar, PairedRanges> contracted_eri_cartesian_source_shell_class(
    const DeviceBatch& batch, std::int32_t system, std::int32_t i, std::int32_t j, std::int32_t k,
    std::int32_t l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  static_assert(ShellClass < detail::kDirectQuartetShellClassCount);
  constexpr unsigned FirstPairClass = direct_triangular_class_high(ShellClass);
  constexpr unsigned SecondPairClass = ShellClass - FirstPairClass * (FirstPairClass + 1) / 2;
  constexpr unsigned FirstShellAngular = direct_triangular_class_high(FirstPairClass);
  constexpr unsigned SecondShellAngular =
      FirstPairClass - FirstShellAngular * (FirstShellAngular + 1) / 2;
  constexpr unsigned ThirdShellAngular = direct_triangular_class_high(SecondPairClass);
  constexpr unsigned FourthShellAngular =
      SecondPairClass - ThirdShellAngular * (ThirdShellAngular + 1) / 2;

  const std::int64_t base = static_cast<std::int64_t>(system) * batch.direct_nbf;
  std::int32_t shell_i = batch.direct_ao_shells[base + i];
  std::int32_t shell_j = batch.direct_ao_shells[base + j];
  std::int32_t shell_k = batch.direct_ao_shells[base + k];
  std::int32_t shell_l = batch.direct_ao_shells[base + l];
  unsigned angular_i = batch.shell_angular[shell_i];
  unsigned angular_j = batch.shell_angular[shell_j];
  unsigned angular_k = batch.shell_angular[shell_k];
  unsigned angular_l = batch.shell_angular[shell_l];

  if (angular_i < angular_j) {
    const std::int32_t ao = i;
    i = j;
    j = ao;
    const std::int32_t shell = shell_i;
    shell_i = shell_j;
    shell_j = shell;
    const unsigned angular = angular_i;
    angular_i = angular_j;
    angular_j = angular;
  }
  if (angular_k < angular_l) {
    const std::int32_t ao = k;
    k = l;
    l = ao;
    const std::int32_t shell = shell_k;
    shell_k = shell_l;
    shell_l = shell;
    const unsigned angular = angular_k;
    angular_k = angular_l;
    angular_l = angular;
  }
  const unsigned first_pair_class = direct_shell_pair_class_cuda(angular_i, angular_j);
  const unsigned second_pair_class = direct_shell_pair_class_cuda(angular_k, angular_l);
  if (first_pair_class < second_pair_class) {
    const std::int32_t first_ao = i;
    const std::int32_t second_ao = j;
    i = k;
    j = l;
    k = first_ao;
    l = second_ao;
    const std::int32_t first_shell = shell_i;
    const std::int32_t second_shell = shell_j;
    shell_i = shell_k;
    shell_j = shell_l;
    shell_k = first_shell;
    shell_l = second_shell;
  }

  // The order-two shell classes have closed-form Cartesian contractions below
  // (the same routines used by the handwritten Fock consumer).  Reuse those
  // routines for Schwarz diagonals as well: the generic source evaluator keeps
  // a much larger recurrence frame alive and can exceed CUDA's per-thread local
  // stack on p/s and d/s quartets even though the order-two result is tiny.
  // The closed-form vector has value-only double components. Derivative
  // scalars must retain the seeded recurrence instead of losing their jets
  // through a value-to-dual cast, including the full-range RSH force term.
  if constexpr ((ShellClass == 2 || ShellClass == 3 || ShellClass == 6) &&
                (std::is_arithmetic_v<Scalar> || std::is_same_v<Scalar, MixedPrecisionFloat>)) {
    if (range == generativeqc::integrals::CoulombRange::Full) {
      const unsigned first_count = (static_cast<unsigned>(FirstShellAngular) + 1U) *
                                   (static_cast<unsigned>(FirstShellAngular) + 2U) / 2U;
      const unsigned second_count = (static_cast<unsigned>(SecondShellAngular) + 1U) *
                                    (static_cast<unsigned>(SecondShellAngular) + 2U) / 2U;
      const unsigned third_count = (static_cast<unsigned>(ThirdShellAngular) + 1U) *
                                   (static_cast<unsigned>(ThirdShellAngular) + 2U) / 2U;
      const unsigned fourth_count = (static_cast<unsigned>(FourthShellAngular) + 1U) *
                                    (static_cast<unsigned>(FourthShellAngular) + 2U) / 2U;
      unsigned first_component = 0U;
      unsigned second_component = 0U;
      unsigned third_component = 0U;
      unsigned fourth_component = 0U;
      if (!direct_shell_component_index(batch, base, shell_i, i, first_component) ||
          !direct_shell_component_index(batch, base, shell_j, j, second_component) ||
          !direct_shell_component_index(batch, base, shell_k, k, third_component) ||
          !direct_shell_component_index(batch, base, shell_l, l, fourth_component)) {
        return scalar<Scalar>(0.0);
      }
      if (first_component >= first_count || second_component >= second_count ||
          third_component >= third_count || fourth_component >= fourth_count) {
        return scalar<Scalar>(0.0);
      }
      const unsigned component =
          (((first_component * second_count + second_component) * third_count + third_component) *
               fourth_count +
           fourth_component);
      const unsigned active_component_mask = 1U << component;
      Order2IntegralVector integral{};
      if constexpr (ShellClass == 2) {
        integral = contracted_eri_cartesian_source_order2_shell<1, 0, 1, 0>(
            batch, shell_i, shell_j, shell_k, shell_l, active_component_mask);
      } else if constexpr (ShellClass == 3) {
        integral = contracted_eri_cartesian_source_order2_shell<1, 1, 0, 0>(
            batch, shell_i, shell_j, shell_k, shell_l, active_component_mask);
      } else {
        integral = contracted_eri_cartesian_source_order2_shell<2, 0, 0, 0>(
            batch, shell_i, shell_j, shell_k, shell_l, active_component_mask);
      }
      return static_cast<Scalar>(integral.component[component]);
    }
  }

  return contracted_eri_cartesian_source_shell_class<FirstShellAngular, SecondShellAngular,
                                                     ThirdShellAngular, FourthShellAngular, Scalar, PairedRanges>(
      batch, base + i, base + j, base + k, base + l, shell_i, shell_j, shell_k, shell_l,
      derivative_coordinate, range, omega);
}

/** Dispatch one angular-order task to its Cartesian source evaluator. */
template <unsigned AngularOrder, typename Scalar, bool PairedRanges = false>
__device__ inline CartesianRangeResult<Scalar, PairedRanges> dispatch_contracted_eri_cartesian_source_shell_class(
    unsigned runtime_shell_class, const DeviceBatch& batch, std::int32_t system, std::int32_t i,
    std::int32_t j, std::int32_t k, std::int32_t l, std::int64_t derivative_coordinate,
    generativeqc::integrals::CoulombRange range = generativeqc::integrals::CoulombRange::Full,
    double omega = 0.0) {
  static_assert(AngularOrder < detail::kDirectQuartetAngularOrderCount);
#define GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(ShellClass)                         \
  case ShellClass:                                                                \
    if constexpr (direct_shell_class_angular_order(ShellClass) == AngularOrder) { \
      return contracted_eri_cartesian_source_shell_class<ShellClass, Scalar, PairedRanges>(     \
          batch, system, i, j, k, l, derivative_coordinate, range, omega);         \
    }                                                                             \
    break
  switch (runtime_shell_class) {
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(0);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(1);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(2);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(3);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(4);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(5);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(6);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(7);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(8);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(9);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(10);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(11);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(12);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(13);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(14);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(15);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(16);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(17);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(18);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(19);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(20);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(21);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(22);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(23);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(24);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(25);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(26);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(27);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(28);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(29);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(30);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(31);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(32);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(33);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(34);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(35);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(36);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(37);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(38);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(39);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(40);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(41);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(42);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(43);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(44);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(45);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(46);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(47);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(48);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(49);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(50);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(51);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(52);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(53);
    GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE(54);
  }
#undef GENERATIVEQC_DIRECT_SOURCE_SHELL_CLASS_CASE
  if constexpr (PairedRanges)
    return {scalar<Scalar>(0.0), scalar<Scalar>(0.0)};
  else
    return scalar<Scalar>(0.0);
}

template <typename Scalar>
__device__ inline Scalar contracted_eri_cartesian_source(const DeviceBatch& batch,
                                                         std::int32_t system, std::int32_t i,
                                                         std::int32_t j, std::int32_t k,
                                                         std::int32_t l,
                                                         std::int64_t derivative_coordinate,
                                                         generativeqc::integrals::CoulombRange range =
                                                             generativeqc::integrals::CoulombRange::Full,
                                                         double omega = 0.0) {
  const std::int64_t base = static_cast<std::int64_t>(system) * batch.direct_nbf;
  const std::int32_t shell_i = batch.direct_ao_shells[base + i];
  const std::int32_t shell_j = batch.direct_ao_shells[base + j];
  const std::int32_t shell_k = batch.direct_ao_shells[base + k];
  const std::int32_t shell_l = batch.direct_ao_shells[base + l];
  const unsigned angular_order = batch.shell_angular[shell_i] + batch.shell_angular[shell_j] +
                                 batch.shell_angular[shell_k] + batch.shell_angular[shell_l];
  const unsigned shell_class =
      direct_quartet_shell_class_device(batch.shell_angular[shell_i], batch.shell_angular[shell_j],
                                        batch.shell_angular[shell_k], batch.shell_angular[shell_l]);
#define GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(Order)                                \
  case Order:                                                                   \
    return dispatch_contracted_eri_cartesian_source_shell_class<Order, Scalar>( \
        shell_class, batch, system, i, j, k, l, derivative_coordinate, range, omega)
  switch (angular_order) {
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(0);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(1);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(2);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(3);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(4);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(5);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(6);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(7);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(8);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(9);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(10);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(11);
    GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE(12);
  }
#undef GENERATIVEQC_DIRECT_SOURCE_ANGULAR_CASE
  return scalar<Scalar>(0.0);
}

}  // namespace generativeqc::scf::cuda_execution
"""


def emit_direct_source_contraction_header() -> str:
    """Emit retained component lowering and shared pair-materialized support."""

    return (
        _SOURCE
        + emit_direct_pair_materialized_support()
        + emit_direct_pair_materialized_gradient_support()
        + emit_cooperative_direct_force_support()
    )
