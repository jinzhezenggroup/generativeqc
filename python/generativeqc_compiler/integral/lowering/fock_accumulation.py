"""Emit the shared Coulomb and RHF/UHF Direct-Fock scatter contractions."""

from __future__ import annotations


def emit_fock_accumulation_cuda(
    *,
    function_name: str,
    parameters: str,
    setup: str,
    permutation_setup: str,
    matrix_index: str,
    density_offset: str,
    spin_offset: str,
    description: str,
    coulomb_scale: str,
    restricted_exchange_scale: str,
    unrestricted_exchange_scale: str,
    unroll_permutations: bool = True,
    polymorphic_output: bool = False,
) -> str:
    """Emit one canonical-ERI scatter with shared J/K spin semantics.

    Direct response and generated Fock workers may supply a runtime-owned
    accumulation sink. The sink does not own the contraction or spin policy.
    """

    unroll_directive = "#pragma unroll\n" if unroll_permutations else ""
    output_template = ""
    if polymorphic_output:
        parameters = parameters.replace("double* fock", "Output fock")
        output_template = ",\n          typename Output = double*"
    contribution_name = f"{function_name}_contribution"
    return f"""/** Scale one density-by-integral product into a Fock contribution.
 *
 * MixedProduct narrows only the density-by-integral product. Scale evaluation,
 * density storage, the returned contribution, and global Fock accumulation
 * remain FP64 so the mixed candidate does not widen its numerical scope.
 */
template <bool MixedProduct, typename Integral>
__device__ __forceinline__ double {contribution_name}(
    double scale, double density_value, Integral integral) {{
  if constexpr (MixedProduct) {{
    return scale * static_cast<double>(
        static_cast<float>(density_value) * static_cast<float>(integral));
  }}
  return scale * density_value * static_cast<double>(integral);
}}

/** {description} */
template <bool Unrestricted, bool MixedProduct = false, typename Integral = double{output_template}>
__device__ __forceinline__ void {function_name}(
{parameters}) {{
{setup}
{unroll_directive}  for (unsigned permutation = 0; permutation < 8U; ++permutation) {{
{permutation_setup}
    const std::size_t ab = {matrix_index}(a, b, n);
    const std::size_t ac = {matrix_index}(a, c, n);
    const std::size_t cd = {matrix_index}(c, d, n);
    const std::size_t bd = {matrix_index}(b, d, n);
    const double j_scale = {coulomb_scale};
    if constexpr (Unrestricted) {{
      const double k_scale = {unrestricted_exchange_scale};
      const double alpha_cd = density[{spin_offset} + cd];
      const double beta_cd = density[{spin_offset} + matrix_size + cd];
      const double total_cd = alpha_cd + beta_cd;
      if (j_scale != 0.0 && total_cd != 0.0) {{
        atomicAdd(fock + {spin_offset} + ab, {contribution_name}<MixedProduct>(j_scale, total_cd, integral));
        atomicAdd(
            fock + {spin_offset} + matrix_size + ab,
            {contribution_name}<MixedProduct>(j_scale, total_cd, integral));
      }}
      if (k_scale != 0.0) {{
        const double alpha_bd = density[{spin_offset} + bd];
        const double beta_bd = density[{spin_offset} + matrix_size + bd];
        if (alpha_bd != 0.0) {{
          atomicAdd(fock + {spin_offset} + ac, {contribution_name}<MixedProduct>(k_scale, alpha_bd, integral));
        }}
        if (beta_bd != 0.0) {{
          atomicAdd(
              fock + {spin_offset} + matrix_size + ac,
              {contribution_name}<MixedProduct>(k_scale, beta_bd, integral));
        }}
      }}
    }} else {{
      const double k_scale = {restricted_exchange_scale};
      const double density_cd = density[{density_offset} + cd];
      if (j_scale != 0.0 && density_cd != 0.0) {{
        atomicAdd(fock + {density_offset} + ab, {contribution_name}<MixedProduct>(j_scale, density_cd, integral));
      }}
      if (k_scale != 0.0) {{
        const double density_bd = density[{density_offset} + bd];
        if (density_bd != 0.0) {{
          atomicAdd(
              fock + {density_offset} + ac,
              {contribution_name}<MixedProduct>(k_scale, density_bd, integral));
        }}
      }}
    }}
  }}
}}
"""


def emit_direct_force_density_coefficient() -> str:
    """Emit the symmetry-reduced Direct force density contraction.

    The scaled form is the method-neutral primitive used by composed mean-field
    methods. An optional seed differentiates the same quadratic products,
    preserving the complete canonical orbit without a second ERI traversal.
    The compatibility wrapper preserves the historical HF convention.
    """

    return """/** Quadratic density product, or its directional derivative along seed.
 * Apply scale before multiplication, preserving finite small-coefficient paths.
 */
__device__ __forceinline__ double direct_force_density_product(
    const double* density, const double* seed, std::size_t offset,
    std::size_t first, std::size_t second, double scale) {
  if (seed != nullptr)
    return scale * density[offset + first] * seed[offset + second] +
           scale * seed[offset + first] * density[offset + second];
  return scale * density[offset + first] * density[offset + second];
}

/** Bound only the reordered arithmetic, never the admitted scientific work.
 * The retained permutation consumer handles subnormal/extreme factors, so
 * regrouping cannot create a new overflow/underflow path for those inputs.
 */
__device__ __forceinline__ bool direct_force_orbit_factor(double value) {
  const double magnitude = ::fabs(value);
  return value == 0.0 || (magnitude >= 0x1p-128 && magnitude <= 0x1p128);
}

/** Collapse a restricted, exactly symmetric density's eight ERI permutations.
 * This is the same orbit identity used by generated exact-class HF workers:
 * one Coulomb product and two exchange products, with canonical stabilizers.
 * Symmetry is checked on every used matrix pair; arbitrary density/response
 * inputs retain the original consumer. Inactive sources never load or test
 * their unused density products. Seeded and unrestricted callers bypass this
 * helper, preserving their existing contraction and accumulation order.
 */
__device__ __forceinline__ bool direct_force_restricted_orbit_coefficient(
    std::size_t n, std::size_t offset, const double* density,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l,
    double coulomb_coefficient, double exchange_coefficient, double& coefficient) {
  if (i < j || k < l || !direct_force_orbit_factor(coulomb_coefficient) ||
      !direct_force_orbit_factor(exchange_coefficient)) return false;
  double orbit_scale = i == j ? 0.5 : 1.0;
  if (k == l) orbit_scale *= 0.5;
  if (i == k && j == l) orbit_scale *= 0.5;
  const double* physical = density + offset;
  double coulomb = 0.0, exchange = 0.0;
  if (coulomb_coefficient != 0.0) {
    const double ij = physical[matrix_index(i, j, n)];
    const double kl = physical[matrix_index(k, l, n)];
    if (ij != physical[matrix_index(j, i, n)] || kl != physical[matrix_index(l, k, n)] ||
        !direct_force_orbit_factor(ij) || !direct_force_orbit_factor(kl)) return false;
    const double scale = (4.0 * orbit_scale) * coulomb_coefficient;
    coulomb = scale * ij * kl;
  }
  if (exchange_coefficient != 0.0) {
    const double ik = physical[matrix_index(i, k, n)];
    const double jl = physical[matrix_index(j, l, n)];
    const double il = physical[matrix_index(i, l, n)];
    const double jk = physical[matrix_index(j, k, n)];
    if (ik != physical[matrix_index(k, i, n)] || jl != physical[matrix_index(l, j, n)] ||
        il != physical[matrix_index(l, i, n)] || jk != physical[matrix_index(k, j, n)] ||
        !direct_force_orbit_factor(ik) || !direct_force_orbit_factor(jl) ||
        !direct_force_orbit_factor(il) || !direct_force_orbit_factor(jk)) return false;
    const double scale = (2.0 * orbit_scale) * exchange_coefficient;
    exchange = scale * ik * jl + scale * il * jk;
  }
  coefficient = coulomb + exchange;
  return true;
}

template <bool Unrestricted>
__device__ __forceinline__ double direct_force_density_coefficient_scaled(
    std::size_t n, std::size_t physical_offset, std::size_t spin_offset,
    const double* density,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l,
    double coulomb_coefficient, double exchange_coefficient,
    const double* seed = nullptr) {
  const std::size_t matrix_size = n * n;
  double coefficient = 0.0;
  if constexpr (!Unrestricted) {
    if (seed == nullptr && direct_force_restricted_orbit_coefficient(
            n, physical_offset, density, i, j, k, l,
            coulomb_coefficient, exchange_coefficient, coefficient)) return coefficient;
  }
  for (unsigned permutation = 0; permutation < 8; ++permutation) {
    if (!unique_eri_symmetry_permutation(permutation, i, j, k, l)) {
      continue;
    }
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t c = 0;
    std::size_t d = 0;
    eri_symmetry_permutation(permutation, i, j, k, l, a, b, c, d);
    const std::size_t ab = matrix_index(a, b, n);
    const std::size_t ac = matrix_index(a, c, n);
    const std::size_t cd = matrix_index(c, d, n);
    const std::size_t bd = matrix_index(b, d, n);
    if (coulomb_coefficient != 0.0) {
      if constexpr (Unrestricted) {
        const double total_ab =
            density[spin_offset + ab] + density[spin_offset + matrix_size + ab];
        const double total_cd =
            density[spin_offset + cd] + density[spin_offset + matrix_size + cd];
        coefficient += 0.5 * coulomb_coefficient * total_ab * total_cd;
      } else {
        coefficient += direct_force_density_product(
            density, seed, physical_offset, ab, cd, 0.5 * coulomb_coefficient);
      }
    }
    if (exchange_coefficient != 0.0) {
      if constexpr (Unrestricted) {
        coefficient +=
            0.5 * exchange_coefficient *
            (density[spin_offset + ac] * density[spin_offset + bd] +
             density[spin_offset + matrix_size + ac] *
                 density[spin_offset + matrix_size + bd]);
      } else {
        coefficient += direct_force_density_product(
            density, seed, physical_offset, ac, bd, 0.5 * exchange_coefficient);
      }
    }
  }
  return coefficient;
}

template <bool Unrestricted>
__device__ __forceinline__ double direct_force_density_coefficient(
    std::size_t n, std::size_t physical_offset, std::size_t spin_offset,
    const double* density,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
  constexpr double exchange_coefficient = Unrestricted ? -1.0 : -0.5;
  return direct_force_density_coefficient_scaled<Unrestricted>(
      n, physical_offset, spin_offset, density, i, j, k, l, 1.0, exchange_coefficient);
}
"""


def emit_direct_force_component_weight() -> str:
    """Emit normalized Direct-force external component weights."""

    return """__device__ __forceinline__ double direct_force_component_weight(
    const double* ao_coefficients, std::size_t system_ao_begin,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l,
    double density_coefficient) {
  return density_coefficient *
         ao_coefficients[system_ao_begin + i] *
         ao_coefficients[system_ao_begin + j] *
         ao_coefficients[system_ao_begin + k] *
         ao_coefficients[system_ao_begin + l];
}
"""


def emit_direct_force_pair_weight() -> str:
    """Share directional pure-J pair policy between scalar and CTA consumers.

    Bounded callers decline extreme regrouping inputs before publishing forces;
    the original component consumer retains their arithmetic. The ordinary CTA
    caller preserves its existing finite-weight admission and operation order.
    """
    return r"""/** One exact ordered-pair weight, not a rank-one density approximation. */
template <bool Unrestricted, bool Bounded = false>
__device__ __forceinline__ bool direct_force_pair_weight(
    std::size_t dimension, std::size_t physical, std::size_t spin,
    const double* density, const double* ao_coefficients, std::size_t ao_begin,
    std::size_t first, std::size_t second, double scale, double& weight) {
  const std::size_t matrix = dimension * dimension;
  const auto direct = matrix_index(first, second, dimension);
  const auto transpose = matrix_index(second, first, dimension);
  if constexpr (Bounded) {
    if (!direct_force_orbit_factor(scale) ||
        !direct_force_orbit_factor(ao_coefficients[ao_begin + first]) ||
        !direct_force_orbit_factor(ao_coefficients[ao_begin + second])) return false;
    const auto offset = Unrestricted ? spin : physical;
    if (!direct_force_orbit_factor(density[offset + direct]) ||
        (first != second && !direct_force_orbit_factor(density[offset + transpose])))
      return false;
    if constexpr (Unrestricted) {
      if (!direct_force_orbit_factor(density[spin + matrix + direct]) ||
          (first != second && !direct_force_orbit_factor(density[spin + matrix + transpose])))
        return false;
    }
  }
  if constexpr (Unrestricted) {
    weight = scale * (density[spin + direct] + density[spin + matrix + direct]);
    if (first != second)
      weight += scale * (density[spin + transpose] + density[spin + matrix + transpose]);
  } else {
    weight = scale * density[physical + direct];
    if (first != second) weight += scale * density[physical + transpose];
  }
  weight *= ao_coefficients[ao_begin + first] * ao_coefficients[ao_begin + second];
  return isfinite(weight);
}
"""


def emit_generated_shell_fock_accumulation() -> str:
    """Emit the scatter helper embedded in compiler-generated shell kernels."""

    exchange_only = (
        "(task.reversed_shell_pair_mask & kGeneratedDpppExchangeConsumerBit) != 0U"
    )
    coulomb_only = (
        "(task.reversed_shell_pair_mask & kGeneratedDpppCoulombConsumerBit) != 0U"
    )
    return emit_fock_accumulation_cuda(
        function_name="generated_dppp_accumulate_fock",
        parameters="""    const GeneratedDpppShellTask& task,
    const double* density,
    double* fock,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l,
    Integral integral""",
        setup="""  const std::size_t n = static_cast<std::size_t>(task.matrix_order);
  const std::size_t matrix_size = n * n;""",
        permutation_setup="""    std::size_t a = 0, b = 0, c = 0, d = 0;
    generated_dppp_eri_permutation(
        permutation, i, j, k, l, a, b, c, d);
    if (!generated_dppp_unique_permutation(
            permutation, i, j, k, l, a, b, c, d)) continue;""",
        matrix_index="generated_dppp_matrix_index",
        density_offset="task.density_offset",
        spin_offset="task.spin_offset",
        coulomb_scale=f"({exchange_only} ? 0.0 : 1.0)",
        restricted_exchange_scale=(
            f"({exchange_only} ? ({coulomb_only} ? -0.5 : 1.0) : ({coulomb_only} ? 0.0 : -0.5))"
        ),
        unrestricted_exchange_scale=(
            f"({exchange_only} ? ({coulomb_only} ? -1.0 : 1.0) : ({coulomb_only} ? 0.0 : -1.0))"
        ),
        description=(
            "Scatter one canonical integral using GENERATIVEQC's shared HF/J-only/K-only convention."
        ),
        polymorphic_output=True,
    ).rstrip("\n")


def emit_direct_bilinear_density_coefficient() -> str:
    """Emit P:G'(D) from the same ordered RHF J - K/2 scatter.

    Each canonical integral contributes through its distinct eightfold orbit.
    Polarize the shared quadratic coefficient, rather than maintaining a second
    Coulomb/exchange formula. The native consumer owns finite audits/traversal.
    """
    return """/** Coefficient of one canonical derivative ERI in P:(J'(D)-K'(D)/2). */
__device__ __forceinline__ double direct_bilinear_density_coefficient(
    std::size_t n, std::size_t offset, const double* density, const double* seed,
    std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
  return direct_force_density_coefficient_scaled<false>(
      n, offset, 0, density, i, j, k, l, 1.0, -0.5, seed);
}
"""


def emit_direct_coulomb_density_admission() -> str:
    """Admit an ERI only if its Coulomb orbit can contribute to a matrix.

    Both pair orientations matter for nonsymmetric response densities. UKS
    admission uses the same FP64 total-spin density as the scatter, including
    exact alpha/beta cancellation; no magnitude screening is introduced.
    """

    return """/** Exact zero-work predicate for the Coulomb eightfold orbit. */
template <bool Unrestricted>
__device__ __forceinline__ bool direct_coulomb_density_active(
    std::size_t dimension, std::size_t physical_offset, std::size_t spin_offset,
    const double* density, std::size_t first, std::size_t second,
    std::size_t third, std::size_t fourth) {
  const std::size_t indices[]{matrix_index(first, second, dimension),
                              matrix_index(second, first, dimension),
                              matrix_index(third, fourth, dimension),
                              matrix_index(fourth, third, dimension)};
  for (const auto index : indices) {
    if constexpr (Unrestricted) {
      if (density[spin_offset + index] +
              density[spin_offset + dimension * dimension + index] != 0.0)
        return true;
    } else if (density[physical_offset + index] != 0.0) {
      return true;
    }
  }
  return false;
}
"""


def emit_direct_force_scatter() -> str:
    """Emit compiler-owned Direct-force center recovery and atom scatter helpers.

    Weighted IntegralIR and Cartesian-source force roots emit independent
    derivatives for centers 0/1/2 (or raw four-center gradients). Translation
    invariance supplies the final unique center so every quartet contribution
    remains exactly translation-balanced.
    """

    return """/** Preserve first-occurrence atom order while collapsing repeated shell centers. */
__device__ __forceinline__ unsigned direct_force_unique_center_atoms(
    const std::int32_t* center_atoms, std::int32_t* unique_center_atoms) {
  unsigned unique_center_count = 0;
  for (unsigned center = 0; center < 4; ++center) {
    bool duplicate_center = false;
    for (unsigned previous = 0; previous < unique_center_count; ++previous) {
      duplicate_center = duplicate_center || center_atoms[center] == unique_center_atoms[previous];
    }
    if (!duplicate_center) {
      unique_center_atoms[unique_center_count++] = center_atoms[center];
    }
  }
  return unique_center_count;
}

/**
 * Recover the omitted fourth shell-center derivative and accumulate atom forces.
 *
 * Generated low-order force roots carry independent centers 0/1/2. Translation
 * invariance supplies center 3. Repeated shell centers are accumulated into one
 * atom contribution, and the final unique atom is recovered from the negative
 * sum so the quartet contribution remains exactly translation-balanced.
 */
template <class Gradient>
__device__ __forceinline__ void scatter_direct_force_independent_gradient(
    const std::int32_t* center_atoms, const std::int32_t* unique_center_atoms,
    unsigned unique_center_count, const Gradient& gradient, double* forces) {
  if (unique_center_count <= 1U) return;

  double derivative_sum[3]{};
  for (unsigned atom = 0; atom + 1 < unique_center_count; ++atom) {
    const std::int64_t coordinate = static_cast<std::int64_t>(unique_center_atoms[atom]) * 3;
    for (unsigned axis = 0; axis < 3; ++axis) {
      double derivative = 0.0;
      double fourth_derivative = 0.0;
      for (unsigned center = 0; center < 3; ++center) {
        const double value = gradient.center[center][axis];
        fourth_derivative -= value;
        if (center_atoms[center] == unique_center_atoms[atom]) {
          derivative += value;
        }
      }
      if (center_atoms[3] == unique_center_atoms[atom]) {
        derivative += fourth_derivative;
      }
      derivative_sum[axis] += derivative;
      if (derivative != 0.0) {
        atomicAdd(forces + coordinate + axis, -derivative);
      }
    }
  }

  const std::int64_t final_coordinate =
      static_cast<std::int64_t>(unique_center_atoms[unique_center_count - 1]) * 3;
  for (unsigned axis = 0; axis < 3; ++axis) {
    if (derivative_sum[axis] != 0.0) {
      atomicAdd(forces + final_coordinate + axis, derivative_sum[axis]);
    }
  }
}

/** Map a three-center canonical gradient back to all four raw shell centers. */
template <class CartesianGradient, class IndependentGradient>
__device__ __forceinline__ CartesianGradient recover_direct_force_cartesian_gradient(
    const unsigned (&canonical_raw_slot)[4], const IndependentGradient& gradient) {
  CartesianGradient result{};
#pragma unroll
  for (unsigned axis = 0; axis < 3U; ++axis) {
    double fourth = 0.0;
#pragma unroll
    for (unsigned canonical = 0; canonical < 3U; ++canonical) {
      const double value = gradient.center[canonical][axis];
      result.center[canonical_raw_slot[canonical]][axis] = value;
      fourth -= value;
    }
    result.center[canonical_raw_slot[3]][axis] = fourth;
  }
  return result;
}

/** Fold a four-center shell gradient onto first-occurrence unique participating atoms. */
template <class CartesianGradient>
__device__ __forceinline__ void accumulate_direct_force_unique_center_gradient(
    const std::int32_t* center_atoms, const std::int32_t* unique_center_atoms,
    const CartesianGradient& explicit_gradient, double (&unique_gradient)[4][3]) {
  for (unsigned shell_center = 0; shell_center < 4U; ++shell_center) {
    unsigned atom = 0U;
    while (unique_center_atoms[atom] != center_atoms[shell_center]) ++atom;
    for (unsigned axis = 0; axis < 3U; ++axis) {
      unique_gradient[atom][axis] += explicit_gradient.center[shell_center][axis];
    }
  }
}

/** Scatter one independent unique-center source contribution and accumulate translational sum. */
template <unsigned SourceCount>
__device__ __forceinline__ void scatter_direct_force_unique_center_step(
    std::int32_t atom, const double (&contributions)[SourceCount][3], std::size_t source_stride,
    double* forces, double (&recovered)[SourceCount][3]) {
  const std::size_t coordinate = static_cast<std::size_t>(atom) * 3U;
#pragma unroll
  for (unsigned source = 0; source < SourceCount; ++source) {
#pragma unroll
    for (unsigned axis = 0; axis < 3U; ++axis) {
      const double contribution = contributions[source][axis];
      recovered[source][axis] += contribution;
      if (contribution != 0.0) {
        atomicAdd(forces + source * source_stride + coordinate + axis, -contribution);
      }
    }
  }
}

/** Scatter the recovered final unique-center contribution from translational invariance. */
template <unsigned SourceCount>
__device__ __forceinline__ void scatter_direct_force_recovered_center(
    const std::int32_t* unique_center_atoms, unsigned unique_center_count,
    const double (&recovered)[SourceCount][3], std::size_t source_stride, double* forces) {
  if (unique_center_count <= 1U) {
    return;
  }
  const std::size_t final_coordinate =
      static_cast<std::size_t>(unique_center_atoms[unique_center_count - 1U]) * 3U;
#pragma unroll
  for (unsigned source = 0; source < SourceCount; ++source) {
#pragma unroll
    for (unsigned axis = 0; axis < 3U; ++axis) {
      if (recovered[source][axis] != 0.0) {
        atomicAdd(forces + source * source_stride + final_coordinate + axis,
                  recovered[source][axis]);
      }
    }
  }
}
"""


def emit_direct_fock_accumulation_header() -> str:
    """Emit the native fallback adapter from the same compiler-owned equations."""

    function = emit_fock_accumulation_cuda(
        function_name="accumulate_direct_fock_integral",
        parameters="""    std::size_t n, std::size_t physical_offset, std::size_t spin_offset,
    const double* density, double* fock, std::size_t i, std::size_t j,
    std::size_t k, std::size_t l, Integral integral, bool coulomb_only = false,
    bool exchange_only = false, bool hf_exchange = false""",
        setup="  const std::size_t matrix_size = n * n;",
        permutation_setup="""    if (!unique_eri_symmetry_permutation(permutation, i, j, k, l)) {
      continue;
    }
    std::size_t a = 0;
    std::size_t b = 0;
    std::size_t c = 0;
    std::size_t d = 0;
    eri_symmetry_permutation(permutation, i, j, k, l, a, b, c, d);""",
        matrix_index="matrix_index",
        density_offset="physical_offset",
        spin_offset="spin_offset",
        coulomb_scale="exchange_only ? 0.0 : 1.0",
        restricted_exchange_scale=(
            "hf_exchange ? -0.5 : (coulomb_only ? 0.0 : (exchange_only ? 1.0 : -0.5))"
        ),
        unrestricted_exchange_scale=(
            "hf_exchange ? -1.0 : (coulomb_only ? 0.0 : (exchange_only ? 1.0 : -1.0))"
        ),
        description=(
            "Scatter one symmetry-canonical ERI into HF, Coulomb-only, or exchange-only matrices."
        ),
        unroll_permutations=False,
        polymorphic_output=True,
    )
    return f"""#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "scf/cuda/direct_eri_symmetry.cuh"
#include "scf/cuda/matrix_index.cuh"

// Generated by the scientific compiler. Native Direct-HF owns only the
// surrounding task/runtime plumbing; the RHF/UHF contraction lives here.

namespace generativeqc::scf::cuda_execution {{

{function}
{emit_direct_coulomb_density_admission()}
{emit_direct_force_density_coefficient()}
{emit_direct_force_component_weight()}
{emit_direct_force_pair_weight()}
{emit_direct_bilinear_density_coefficient()}
{emit_direct_force_scatter()}
}}  // namespace generativeqc::scf::cuda_execution
"""
