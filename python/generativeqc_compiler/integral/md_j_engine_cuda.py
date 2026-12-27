# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compiler-owned compact MD radial lowering and reciprocal J contraction.

Adapted from GPU4PySCF ``gpu4pyscf/lib/gvhf-md/md_contract_j.cu`` at
9af748a71ca8f4881c604332c2f0cc1632e033ac (Apache-2.0).
Modifications: generate dependency-safe descending in-place scalar stages,
retain GenerativeQC's shared Boys implementation and folded-density convention,
and replace upstream tile/half-weight policy with caller-owned direction flags.

This is a storage/schedule lowering of the usual Cartesian Coulomb recurrence,
using the existing scalar Graph and C emitter. It owns no runtime allocation,
screening, density preparation, shell normalization, or launch policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from math import prod
from typing import TYPE_CHECKING

from .expr import Graph, RematerializationPolicy
from .scalar_c import ScalarCEmitter
from .shell_spec import cartesian_components

if TYPE_CHECKING:
    from .expr import Expr

UPSTREAM_COMMIT = "9af748a71ca8f4881c604332c2f0cc1632e033ac"
MAXIMUM_PAIR_ANGULAR = 4
MAXIMUM_RADIAL_ORDER = 2 * MAXIMUM_PAIR_ANGULAR


@cache
def _hermite_states(order: int) -> tuple[tuple[int, int, int], ...]:
    """Reorder the shared Cartesian inventory to resident ascending t/u/v."""
    return tuple(
        sorted(
            (label.count("x"), label.count("y"), label.count("z"))
            for degree in range(order + 1)
            for label in cartesian_components(degree)
        )
    )


@dataclass(frozen=True, slots=True)
class MdRadialStep:
    """One compact Cartesian recurrence with previous-stage source addresses."""

    destination: int
    axis: int
    first: int
    second: int | None
    multiplicity: int


@cache
def build_md_radial_stage(stage: int) -> tuple[MdRadialStep, ...]:
    """Share the established MD dependencies between scalar and CTA lowerings.

    The zero-degree destination is a caller-supplied Boys seed. All other
    destinations read only the previous stage, permitting either descending
    in-place stores or disjoint, collectively published CTA buffers.
    """
    if type(stage) is not int or not 1 <= stage <= 11:
        raise ValueError("MD radial stage must be between one and eleven")
    previous = {state: slot for slot, state in enumerate(_hermite_states(stage - 1))}
    steps = []
    for destination, powers in enumerate(_hermite_states(stage)):
        if destination == 0:
            continue
        axis = next(axis for axis, power in enumerate(powers) if power)
        source = list(powers)
        source[axis] -= 1
        first = previous[(source[0], source[1], source[2])]
        second = None
        if powers[axis] > 1:
            source[axis] -= 1
            second = previous[(source[0], source[1], source[2])]
        if first >= destination or (second is not None and second >= destination):
            raise ValueError("MD radial stage would overwrite a live dependency")
        steps.append(MdRadialStep(destination, axis, first, second, powers[axis] - 1))
    return tuple(steps)


def _radial_step_expression(graph: Graph, multiplicity: int | Expr | None) -> Expr:
    """Use one scientific expression for both in-place and collective stores."""
    expression = graph.variable("coordinate") * graph.variable("first")
    if multiplicity is not None:
        expression = expression + multiplicity * graph.variable("second")
    return expression


def _emit_radial_stage(stage: int) -> list[str]:
    """Lower R(n+1) -> R(n) without retaining the fourth simplex dimension.

    For the ascending t/u/v layout each source has a strictly smaller numeric
    slot than its destination, including the compacted previous-stage layout.
    Descending stores therefore consume every old source before overwriting it.
    This replaces upstream's parallel temporary copy with scalar dependency
    ordering, not a second radial mathematical model.
    """
    lines = [f"  if constexpr (Order >= {stage}) {{"]
    for step in reversed(build_md_radial_stage(stage)):
        graph = Graph()
        variables = {
            "coordinate": "difference." + "xyz"[step.axis],
            "first": f"output[{step.first} * Stride]",
        }
        if step.second is not None:
            variables["second"] = f"output[{step.second} * Stride]"
        expression = _radial_step_expression(
            graph, step.multiplicity if step.second is not None else None
        )
        plan = graph.materialization_plan(
            (expression,), RematerializationPolicy.inline_single_use_values()
        )
        emitter = ScalarCEmitter(graph, variables, plan)
        emitter.emit_assignment(expression, f"output[{step.destination} * Stride]")
        lines.extend("  " + line for line in emitter.lines)
    lines.extend((f"    output[0] = seeds[Order - {stage}];", "  }"))
    return lines


def cooperative_md_radial_workspace(order: int) -> int:
    """Charge both disjoint stage buffers and every unscaled-input Boys seed."""
    if type(order) is not int or not 1 <= order <= MAXIMUM_RADIAL_ORDER:
        raise ValueError("cooperative MD radial order must be between one and eight")
    return 2 * len(_hermite_states(order)) + order + 1


def emit_cooperative_md_radial_support() -> str:
    """Lower the existing compact MD stages to finite, CTA-wide publications.

    Unlike scalar descending stores, simultaneous lanes cannot overwrite live
    prior-stage values. Two bounded buffers retire together at each barrier.
    Callers supply their existing Boys ladder; this adds no moment algorithm,
    precision policy, allocation, screening, or GPU-model dispatch.
    """
    instructions = []
    offsets = [0]
    for stage in range(1, MAXIMUM_RADIAL_ORDER + 1):
        for step in build_md_radial_stage(stage):
            if step.first >= 256 or (step.second is not None and step.second >= 256):
                raise ValueError("cooperative MD radial source exceeds packed address")
            instructions.append(
                step.first
                | ((step.second or 0) << 8)
                | (step.axis << 16)
                | (step.multiplicity << 18)
            )
        offsets.append(len(instructions))
    tables = (
        "static __device__ const unsigned kCooperativeMdRadialSteps[] = {"
        + ", ".join(f"{value}U" for value in instructions)
        + "};\nstatic __device__ __constant__ unsigned kCooperativeMdRadialOffsets[] = {"
        + ", ".join(f"{value}U" for value in offsets)
        + "};\n"
    )
    for degree in (5, 6, 7, 8):
        mappings = (
            axis_x | (axis_y << 4) | (axis_z << 8)
            for axis_x, axis_y, axis_z in _hermite_states(degree)
        )
        tables += (
            f"static __device__ const unsigned kCooperativeMdRadialRoots{degree}[] = {{"
            + ", ".join(f"{mapping}U" for mapping in mappings)
            + "};\n"
        )
    assignments = []
    for include_second in (False, True):
        graph = Graph()
        expression = _radial_step_expression(
            graph, graph.variable("multiplicity") if include_second else None
        )
        variables = {
            "coordinate": "coordinate",
            "first": "previous[first]",
            "second": "previous[second]",
            "multiplicity": "double(multiplicity)",
        }
        plan = graph.materialization_plan(
            (expression,), RematerializationPolicy.inline_single_use_values()
        )
        emitter = ScalarCEmitter(graph, variables, plan)
        emitter.emit_assignment(expression, "current[destination]")
        assignments.append("\n".join("        " + line for line in emitter.lines))
    return tables + _COOPERATIVE_RADIAL.replace("@SINGLE@", assignments[0]).replace(
        "@DOUBLE@", assignments[1]
    )


_COOPERATIVE_RADIAL = r"""
/** Every lane participates, including stages narrower than the CTA. The
 * returned shared prefix remains live until the caller's publication barrier. */
template <unsigned Order, bool Warp = false>
__device__ inline const double* cooperative_md_radial(
    double rho, Vec3<double> difference, const double* boys, double* workspace) {
  static_assert(Order >= 1U && Order <= 8U);
  const unsigned lane = Warp ? threadIdx.x % 32U : threadIdx.x;
  const unsigned lanes = Warp ? 32U : blockDim.x;
  constexpr unsigned Count = (Order + 1U) * (Order + 2U) * (Order + 3U) / 6U;
  double* seeds = workspace + 2U * Count;
  if (lane == 0U) {
    double factor = 1.0;
    for (unsigned order = 0; order <= Order; ++order) {
      seeds[order] = factor * boys[order];
      factor *= -2.0 * rho;
    }
    workspace[0] = seeds[Order];
  }
  if constexpr (Warp) __syncwarp();
  else __syncthreads();
  for (unsigned stage = 1; stage <= Order; ++stage) {
    const double* previous = workspace + ((stage - 1U) & 1U) * Count;
    double* current = workspace + (stage & 1U) * Count;
    const unsigned offset = kCooperativeMdRadialOffsets[stage - 1U];
    const unsigned count = kCooperativeMdRadialOffsets[stage] - offset + 1U;
    if (lane == 0U) current[0] = seeds[Order - stage];
    for (unsigned destination = lane + 1U; destination < count;
         destination += lanes) {
      const unsigned instruction = __ldg(kCooperativeMdRadialSteps + offset + destination - 1U);
      const unsigned first = instruction & 255U, second = (instruction >> 8) & 255U;
      const unsigned axis = (instruction >> 16) & 3U, multiplicity = instruction >> 18;
      const double coordinate = axis == 0U ? difference.x : axis == 1U ? difference.y : difference.z;
      if (multiplicity) {
@DOUBLE@
      } else {
@SINGLE@
      }
    }
    if constexpr (Warp) __syncwarp();
    else __syncthreads();
  }
  return workspace + (Order & 1U) * Count;
}
"""


def _emit_contraction_tables() -> str:
    """Generate exact 8-bit summed-state maps for all ordered s/p/d pairs."""
    mappings = []
    phases = []
    for bra in range(MAXIMUM_PAIR_ANGULAR + 1):
        phases.extend(-1 if sum(state) & 1 else 1 for state in _hermite_states(bra))
        for ket in range(MAXIMUM_PAIR_ANGULAR + 1):
            radial = {
                state: slot for slot, state in enumerate(_hermite_states(bra + ket))
            }
            mappings.extend(
                radial[
                    (
                        first[0] + second[0],
                        first[1] + second[1],
                        first[2] + second[2],
                    )
                ]
                for first in _hermite_states(bra)
                for second in _hermite_states(ket)
            )
    if len(mappings) != 70 * 70 or max(mappings) >= 256:
        raise ValueError("MD contraction map exceeded its bounded 8-bit inventory")
    indices = ",\n".join(
        "    " + ", ".join(str(index) for index in mappings[start : start + 24])
        for start in range(0, len(mappings), 24)
    )
    signs = ", ".join(str(sign) for sign in phases)
    return f"""// Cooperative component lanes read different summed-state addresses; keep the
// index map read-only global rather than serializing those reads in constant memory.
// Internal linkage avoids exported CUDA data and cross-owner device linkage.
static __device__ const unsigned char kMdEngineRadialIndices[4900] = {{
{indices}
}};
static __device__ __constant__ const signed char kMdEngineKetPhases[70] = {{{signs}}};
"""


def emit_md_radial_function(
    maximum_order: int = MAXIMUM_RADIAL_ORDER,
    name: str = "md_engine_radial",
    *,
    range_separated: bool = False,
) -> str:
    """Emit shared compact Coulomb roots through the caller's qualified order.

    Direct retains its order-eight specialization. Three-center f/f/g work
    requires order ten and its first response order eleven; each consumer
    must qualify indexing and
    contractions without changing Direct's source domain. The returned function
    uses caller-provided Vec3, Boys helpers and CUDA qualifiers, owns no storage,
    and includes its exact compile-time order guard.
    """
    if type(maximum_order) is not int or not 0 <= maximum_order <= 11:
        raise ValueError(
            "compact MD radial lowering supports orders zero through eleven"
        )
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("MD radial function name must be a C++ identifier")
    stages = "\n".join(
        line
        for stage in range(1, maximum_order + 1)
        for line in _emit_radial_stage(stage)
    )
    message = (
        "MD s/p/d radial order must not exceed eight"
        if maximum_order == 8
        else "MD radial order exceeds the generated domain"
    )
    prefix = (
        _RADIAL_PREFIX.replace("@NAME@", name)
        .replace("@MAXIMUM_ORDER@", str(maximum_order))
        .replace("@ORDER_MESSAGE@", message)
    )
    if range_separated:
        # The erf substitution changes only the Boys seed scale and exponent;
        # every Cartesian response still uses this same radial recurrence.
        # Keep the direct owner's generated signature and arithmetic unchanged.
        prefix = prefix.replace(
            "double prefactor = 1.0)",
            "double prefactor = 1.0, double omega = 0.0)",
        ).replace(
            "  double seeds[Order + 1];",
            """  // omega=0 denotes Coulomb, matching the physical DF source contract.
  // For erf(omega*r)/r, t=s*u with s=omega/hypot(omega,sqrt(rho)).
  // Thus R_n uses rho*s^2 and its common prefactor acquires s.
  // hypot avoids overflowing omega^2 for the Coulomb-limit parameter.
  if (omega > 0.0) {
    const double scale = omega / hypot(omega, sqrt(rho));
    rho *= scale * scale;
    prefactor *= scale;
  }
  double seeds[Order + 1];""",
        )
    return prefix + stages + "\n}\n\n"


def emit_md_j_engine_header() -> str:
    """Emit deterministic compact FP64 CUDA without runtime imports or probes."""
    return (
        _PREAMBLE
        + emit_md_radial_function()
        + _emit_contraction_tables()
        + _emit_primitive_norms()
        + _CONTRACT
    )


def _emit_primitive_norms(maximum_angular: int = 4) -> str:
    r"""Emit Coulomb norms for the *represented* Hermite Gaussian functions.

    For Lambda_t = d_P^t exp(-p |r-P|^2), evaluating the existing Coulomb
    recurrence at P=Q gives

      (Lambda_t|Lambda_t) = 2*pi**(5/2)/(p*p*sqrt(2*p))
                          * p**|t| * prod((2*t_i-1)!!) / (2*|t|+1).

    Cauchy--Schwarz and the triangle inequality then bound an AO primitive
    pair by sum_t |E_t| ||Lambda_t||, even for signed/general contractions.
    Positive arithmetic rounds outward. Unrepresentable intermediates fail
    open; a zero coefficient is the only structural-zero shortcut.
    Runtime ownership and the cumulative omission allowance stay native.
    """
    if not 0 <= maximum_angular <= 6:
        raise ValueError("Hermite norm table supports angular orders through six")
    states = [state for l in range(maximum_angular + 1) for state in _hermite_states(l)]
    degrees = ", ".join(str(sum(state)) for state in states)
    factors = ", ".join(
        str(prod(prod(range(1, 2 * n, 2)) for n in state)) for state in states
    )
    return (
        r"""
#if defined(__CUDACC__)
static __device__ __constant__ unsigned char kMdPrimitiveDegrees[70] = {@DEGREES@};
static __device__ __constant__ unsigned short kMdPrimitiveFactors[70] = {@FACTORS@};

/** Upper bound on a Hermite Coulomb norm, not a contracted-shell estimate.
 * 35 exceeds 2*pi^(5/2). This deliberately loose exact constant avoids a
 * libm/transcendental rounding assumption in the screening certificate. */
__device__ inline double md_engine_hermite_norm(double p, unsigned angular, unsigned index) {
  const auto prefix = angular * (angular + 1) * (angular + 2) * (angular + 3) / 24;
  const auto degree = kMdPrimitiveDegrees[prefix + index];
  const auto factor = kMdPrimitiveFactors[prefix + index];
  const double denominator = __dmul_rd(__dmul_rd(p, p), __dsqrt_rd(__dmul_rd(2.0, p)));
  if (!(p > 0.0) || !isfinite(p) || !(denominator > 0.0) || !isfinite(denominator)) return INFINITY;
  double square = __ddiv_ru(35.0, denominator);
  for (unsigned i = 0; i < degree; ++i) square = __dmul_ru(square, p);
  square = __ddiv_ru(__dmul_ru(square, double(factor)), double(2 * degree + 1));
  return isfinite(square) ? __dsqrt_ru(square) : INFINITY;
}
#endif
""".replace("@DEGREES@", degrees)
        .replace("@FACTORS@", factors)
        .replace("[70]", f"[{len(states)}]")
    )


_PREAMBLE = r"""/*
 * Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Generated by GenerativeQC's integral compiler. Adapted from GPU4PySCF
 * gpu4pyscf/lib/gvhf-md/md_contract_j.cu at
 * 9af748a71ca8f4881c604332c2f0cc1632e033ac.
 * Modifications: compiler-generated descending in-place radial stages, shared
 * GenerativeQC Boys seeds, resident Hermite indexing, overwrite contraction
 * outputs, and caller-owned directions without the upstream self-pair half.
 */
#pragma once

#include <cmath>

#include "scf/cuda/boys_table.cuh"
#include "scf/cuda/direct_md_j.hpp"

namespace generativeqc::scf::cuda_execution {

"""

_RADIAL_PREFIX = r"""/** Produce choose(Order+3,3) strided R(0,t,u,v) values, t/u/v ascending.
 * At stage s the same compact buffer holds R(Order-s,t,u,v), |tuv|<=s.
 * Descending stores preserve every prior-stage dependency. The only additional
 * radial storage is Order+1 shared-owner Boys seeds; no four-dimensional
 * auxiliary, allocation, lane synchronization, or global scratch is needed. */
// Stride interleaves independent quartets across adjacent source lanes. The
// default preserves the compact scalar layout used by independent math probes.
template <unsigned Order, unsigned Stride = 1>
__device__ inline void @NAME@(double rho, Vec3<double> p, Vec3<double> q,
                                        double* output, double prefactor = 1.0) {
  static_assert(Order <= @MAXIMUM_ORDER@, "@ORDER_MESSAGE@");
  static_assert(Stride > 0);
  const Vec3<double> difference{p.x - q.x, p.y - q.y, p.z - q.z};
  double seeds[Order + 1];
  const double argument = rho * (difference.x * difference.x + difference.y * difference.y +
                                difference.z * difference.z);
  // Replace only the established small-argument series, including low orders.
  // Enlarging this domain adds series work on mixed-argument source warps.
  // A bounded failure retains the shared Boys path; order zero is unchanged.
  constexpr double series_threshold = Order == 1   ? 0.25
                                      : Order == 2 ? 0.75
                                      : Order == 3 ? 1.25
                                      : Order == 4 ? 2.0
                                                   : 6.0;
  bool have_seeds = false;
  if constexpr (Order >= 1)
    if (argument < series_threshold)
      have_seeds = generativeqc::integrals::range_detail::long_moments(
          Order, argument, 1.0, seeds);
  if (!have_seeds) boys_values<Order, double, true>(argument, seeds);
  // Linearity permits one source prefactor in the seeds instead of one
  // multiply for every output dot. A unit prefactor retains the original
  // unscaled oracle/compatibility lowering and its rounding order.
  double factor = prefactor;
  for (unsigned n = 0; n <= Order; ++n) {
    seeds[n] *= factor;
    factor *= -2.0 * rho;
  }
  output[0] = seeds[Order];
"""

_CONTRACT = r"""
/** Count the preceding pair-angular Hermite segments (hockey-stick identity). */
__host__ __device__ constexpr unsigned md_engine_hermite_prefix(unsigned angular) {
  return angular * (angular + 1) * (angular + 2) * (angular + 3) / 24;
}

/** Exact summed-state lookup in the shared compact radial workspace. */
template <unsigned BraAngular, unsigned KetAngular>
__device__ inline unsigned md_engine_radial_address(unsigned bra_component,
                                                    unsigned ket_component) {
  static_assert(BraAngular <= 4 && KetAngular <= 4);
  constexpr unsigned bra_count = md_j_hermite_count(BraAngular);
  constexpr unsigned ket_count = md_j_hermite_count(KetAngular);
  constexpr unsigned offset = 70 * md_engine_hermite_prefix(BraAngular) +
                               bra_count * md_engine_hermite_prefix(KetAngular);
  return kMdEngineRadialIndices[offset + bra_component * ket_count + ket_component];
}

template <unsigned KetAngular>
__device__ inline double md_engine_ket_sign(unsigned ket_component) {
  static_assert(KetAngular <= 4);
  return kMdEngineKetPhases[md_engine_hermite_prefix(KetAngular) + ket_component];
}

/** Unscaled forward dot; the native schedule owns publication and reduction. */
template <unsigned BraAngular, unsigned KetAngular, unsigned Stride = 1>
__device__ inline double md_engine_forward_component(const double* radial,
                                                     const double* ket_density,
                                                     unsigned bra_component) {
  double value = 0.0;
  for (unsigned j = 0; j < md_j_hermite_count(KetAngular); ++j)
    value += md_engine_ket_sign<KetAngular>(j) * ket_density[j] *
             radial[Stride * md_engine_radial_address<BraAngular, KetAngular>(bra_component, j)];
  return value;
}

template <unsigned BraAngular, unsigned KetAngular, unsigned Stride = 1>
__device__ inline double md_engine_reverse_component(const double* radial,
                                                     const double* bra_density,
                                                     unsigned ket_component) {
  double value = 0.0;
  for (unsigned i = 0; i < md_j_hermite_count(BraAngular); ++i)
    value += bra_density[i] *
             radial[Stride * md_engine_radial_address<BraAngular, KetAngular>(i, ket_component)];
  return md_engine_ket_sign<KetAngular>(ket_component) * value;
}

/** Replace independent lane-strided outputs from one already prepared source.
 * The density already includes the resident unordered-AO-pair folding. The
 * forward density sign is (-1)^ket; for the reciprocal consumer reversing
 * R_(bra+ket) gives (-1)^(bra+ket), cancelling its (-1)^bra density phase.
 * Both directions therefore consume the same signed radial source. A self
 * source is represented by reverse=false, with no additional half factor.
 * Cooperative callers provide lane in [0,stride), stride>0; they own barriers
 * around shared radial and output storage. No output element is accumulated
 * from a prior call. Disabled directions overwrite their outputs with zero. */
template <unsigned BraAngular, unsigned KetAngular>
__device__ inline void md_engine_contract_radial(
    const double* radial, const double* bra_density, const double* ket_density,
    bool forward, bool reverse, double* bra_potential, double* ket_potential,
    unsigned lane = 0, unsigned stride = 1, double prefactor = 1.0) {
  static_assert(BraAngular <= 4 && KetAngular <= 4,
                "MD engine accepts s/p/d shell-pair angular orders only");
  constexpr unsigned bra_count = md_j_hermite_count(BraAngular);
  constexpr unsigned ket_count = md_j_hermite_count(KetAngular);
  for (unsigned i = lane; i < bra_count; i += stride)
    bra_potential[i] = forward ? prefactor * md_engine_forward_component<BraAngular, KetAngular>(
                                                radial, ket_density, i) : 0.0;
  for (unsigned j = lane; j < ket_count; j += stride)
    ket_potential[j] = reverse ? prefactor * md_engine_reverse_component<BraAngular, KetAngular>(
                                                radial, bra_density, j) : 0.0;
}

/** Primitive-local entry point sharing the same cooperative contraction math. */
template <unsigned BraAngular, unsigned KetAngular>
__device__ inline void md_engine_contract(const MdJPrimitive& bra, const MdJPrimitive& ket,
                                          MdJView md, bool forward, bool reverse,
                                          double* bra_potential, double* ket_potential) {
  double radial[md_j_hermite_count(BraAngular + KetAngular)];
  const double exponent_product = bra.exponent * ket.exponent;
  const double exponent_sum = bra.exponent + ket.exponent;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  const double inv_sqrt_sum = rsqrt(exponent_sum);
  const double rho = exponent_product * (inv_sqrt_sum * inv_sqrt_sum);
  const double prefactor = (34.986836655249725694 * inv_sqrt_sum) / exponent_product;
#else
  const double rho = exponent_product / exponent_sum;
  const double prefactor = 34.986836655249725694 / (exponent_product * sqrt(exponent_sum));
#endif
  if (forward || reverse)
    md_engine_radial<BraAngular + KetAngular>(rho, bra.product, ket.product, radial);
  md_engine_contract_radial<BraAngular, KetAngular>(
      radial, md.density + bra.hermite_offset, md.density + ket.hermite_offset,
      forward, reverse, bra_potential, ket_potential, 0, 1, prefactor);
}

}  // namespace generativeqc::scf::cuda_execution
"""
