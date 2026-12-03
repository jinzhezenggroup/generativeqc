"""CUDA scalar lowering of bounded external-weight ERI derivative programs.

The callable consumes shared primitive geometry and already normalized external
weights. Runtime contraction loops, native task queues, density adapters, and
resident-pair policies belong to the caller, so replacing a handwritten
primitive expression does not discard its validated scheduling structure.
"""

from __future__ import annotations

import typing
from math import prod

from .cuda import CudaEmitter
from .expr import (
    AlgebraForm,
    AlgebraFusion,
    AlgebraOrdering,
    PowerLowering,
    RematerializationPolicy,
)
from .range_separation import CoulombKernelFamily
from .shell_class import build_packed_force_geometry_algebra
from .shell_spec import AXES
from .weighted_eri import (
    WeightedEriKernel,
    build_weighted_eri_ir,
    build_weighted_eri_kernel,
)


def emit_direct_shell_canonicalization_helper() -> str:
    """Emit stable ERI pair-symmetry ordering without runtime/batch dependencies.

    The result maps canonical shell slots back to the caller's original slots.
    Equal angular momenta and equal pair classes retain their input ordering;
    this is part of the component-weight and recovered-center contract.
    """
    return r"""/** Stable shell-slot ordering under the eight ERI pair symmetries. */
template <class ShellAngular, class ShellIndex>
__device__ __forceinline__ void canonicalize_direct_shell_slots(
    const ShellAngular* shell_angular, const ShellIndex (&raw_shell)[4],
    unsigned (&canonical_raw_slot)[4]) {
  canonical_raw_slot[0] = 0U;
  canonical_raw_slot[1] = 1U;
  canonical_raw_slot[2] = 2U;
  canonical_raw_slot[3] = 3U;
  if (shell_angular[raw_shell[canonical_raw_slot[0]]] <
      shell_angular[raw_shell[canonical_raw_slot[1]]]) {
    const unsigned swap = canonical_raw_slot[0];
    canonical_raw_slot[0] = canonical_raw_slot[1];
    canonical_raw_slot[1] = swap;
  }
  if (shell_angular[raw_shell[canonical_raw_slot[2]]] <
      shell_angular[raw_shell[canonical_raw_slot[3]]]) {
    const unsigned swap = canonical_raw_slot[2];
    canonical_raw_slot[2] = canonical_raw_slot[3];
    canonical_raw_slot[3] = swap;
  }
  const unsigned first_high = shell_angular[raw_shell[canonical_raw_slot[0]]];
  const unsigned first_low = shell_angular[raw_shell[canonical_raw_slot[1]]];
  const unsigned second_high = shell_angular[raw_shell[canonical_raw_slot[2]]];
  const unsigned second_low = shell_angular[raw_shell[canonical_raw_slot[3]]];
  const unsigned first_pair_class = first_high * (first_high + 1U) / 2U + first_low;
  const unsigned second_pair_class = second_high * (second_high + 1U) / 2U + second_low;
  if (first_pair_class < second_pair_class) {
    const unsigned first_swap = canonical_raw_slot[0];
    canonical_raw_slot[0] = canonical_raw_slot[2];
    canonical_raw_slot[2] = first_swap;
    const unsigned second_swap = canonical_raw_slot[1];
    canonical_raw_slot[1] = canonical_raw_slot[3];
    canonical_raw_slot[3] = second_swap;
  }
}
"""


def emit_direct_cached_geometry_helper() -> str:
    """Lower cached Direct primitive-pair geometry from the shared geometry IR."""

    algebra = build_packed_force_geometry_algebra()
    centers = ("first", "second", "third", "fourth")
    variable_code = {
        "p": "first_pair.exponent_sum",
        "q": "second_pair.exponent_sum",
        "first_reduced_exponent": "first_pair.reduced_exponent",
        "second_reduced_exponent": "second_pair.reduced_exponent",
        "first_weighted_coefficient": "first_pair.weighted_coefficient",
        "second_weighted_coefficient": "second_pair.weighted_coefficient",
    }
    for center in centers:
        for axis in AXES:
            variable_code[f"{center}_coordinate_{axis}"] = f"{center}.{axis}"
    for axis in AXES:
        variable_code[f"product_p_{axis}"] = f"first_pair.product_center.{axis}"
        variable_code[f"product_q_{axis}"] = f"second_pair.product_center.{axis}"

    source_roots = (
        algebra.rho,
        algebra.inverse_two_p,
        algebra.inverse_two_q,
        *(item for center in algebra.pair_shifts for item in center),
        *algebra.difference,
        *(item for center in algebra.decay_gradients for item in center),
        algebra.boys_argument,
        algebra.prefactor * algebra.primitive_coefficient,
    )
    field_targets = (
        "geometry.rho",
        "geometry.inverse_two_p",
        "geometry.inverse_two_q",
        *(
            f"geometry.shifts[{center}][{axis}]"
            for center in range(4)
            for axis in range(3)
        ),
        *(f"geometry.difference[{axis}]" for axis in range(3)),
        *(
            f"geometry.decay[{center}][{axis}]"
            for center in range(4)
            for axis in range(3)
        ),
        "boys_argument",
        "geometry.prefactor",
    )
    graph, roots = algebra.graph.apply_algebra_form(
        source_roots,
        AlgebraForm.BINARY,
        PowerLowering.SMALL_INTEGER,
    )
    emitter = CudaEmitter(graph, variable_code)
    emitter.lines.append("  double boys_argument;")
    for root, target in zip(roots, field_targets, strict=True):
        emitter.emit_assignment(root, target)
    body = "\n".join(emitter.lines)
    return f"""/**
 * Compiler-owned Gaussian geometry over the Direct primitive-pair cache.
 *
 * Pair orientation remains caller metadata. Boys evaluation stays in the
 * native numerical-policy owner; this helper returns its generated argument.
 */
template <class PrimitivePair, class Position>
__device__ __forceinline__ double make_direct_cached_geometry(
    const PrimitivePair& first_pair, const PrimitivePair& second_pair,
    bool first_pair_reversed, bool second_pair_reversed,
    const Position& first, const Position& second,
    const Position& third, const Position& fourth, Geometry& geometry) {{
  geometry.product_scales[0] = first_pair_reversed
      ? first_pair.second_product_scale : first_pair.first_product_scale;
  geometry.product_scales[1] = first_pair_reversed
      ? first_pair.first_product_scale : first_pair.second_product_scale;
  geometry.product_scales[2] = second_pair_reversed
      ? second_pair.second_product_scale : second_pair.first_product_scale;
  geometry.product_scales[3] = second_pair_reversed
      ? second_pair.first_product_scale : second_pair.second_product_scale;
{body}
  return boys_argument;
}}
"""


def emit_weighted_eri_function(
    kernel: WeightedEriKernel,
    name: str,
    *,
    inline_single_use: typing.Any = False,
    backend: typing.Any = "cuda",
    packed_weights: typing.Any = False,
    include_value: bool = True,
    gradient_centers: tuple[int, ...] = (0, 1, 2, 3),
    result_type: str = "Gradient",
    ordering: AlgebraOrdering = AlgebraOrdering.TOPOLOGICAL,
    fusion: AlgebraFusion = AlgebraFusion.SEPARATE,
    scalar_type: str = "double",
    cuda_noinline: bool = False,
) -> str:
    """Emit one selected weighted result with shared scalar CSE.

    A component subset yields its additive contribution only. Every required
    geometry field is mapped by meaning rather than a density/task ABI; the
    same helper therefore serves HF adapters and arbitrary external weights.
    Packed weights follow component_indices order, bounding a sparse through-f
    helper's input to its selected subset rather than a full shell weight array.
    ``scalar_type='float'`` narrows every external leaf before arithmetic and
    emits typed literals/temporaries. The caller still owns the output/local
    reduction type, scientific admission and any strict retry policy.
    Exact pair-separable kernels consume ``bra_weights`` and ``ket_weights``
    instead of one component array. This separate FP64 ABI cannot represent a
    partial four-index mask or packed arbitrary component weights.
    ``cuda_noinline`` retains one header-safe CUDA callable for large arithmetic
    bodies shared by spin, radial and output-layout consumers. It changes no
    roots, scalar ordering or component-partition boundaries; CPU emission is
    unaffected.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("weighted scalar emission supports cpu or cuda")
    if scalar_type not in ("double", "float"):
        raise ValueError("weighted scalar type must be double or float")
    if kernel.pair_components is not None:
        if packed_weights:
            raise ValueError("packed component weights cannot describe separable pairs")
        if scalar_type != "double":
            raise ValueError("pair-separable weighted emission requires FP64")
    if not name.isascii() or not name.isidentifier():
        raise ValueError("CUDA helper name must be an ASCII identifier")
    if not result_type.isascii() or not result_type.isidentifier():
        raise ValueError("weighted result type must be an ASCII identifier")
    if len(set(gradient_centers)) != len(gradient_centers) or any(
        type(center) is not int or not 0 <= center < 4 for center in gradient_centers
    ):
        raise ValueError("weighted gradient centers must be unique center indices")
    source_roots = []
    assignments = []
    if include_value:
        source_roots.append(kernel.value)
        assignments.append("value")
    for output_center, center in enumerate(gradient_centers):
        for axis, value in enumerate(kernel.gradients[center]):
            source_roots.append(value)
            assignments.append(f"center[{output_center}][{axis}]")
    if not source_roots:
        raise ValueError("weighted scalar emission requires at least one output root")
    graph, roots = kernel.graph.apply_algebra_form(
        tuple(source_roots), AlgebraForm.FACTORED_NARY
    )
    policy = RematerializationPolicy(
        name="weighted_single_use", inline_single_use=inline_single_use
    )
    plan = graph.materialization_plan(roots, policy, ordering, fusion)
    variables = {
        name: f"geometry.{name}"
        for name in ("inverse_two_p", "inverse_two_q", "rho", "prefactor")
    }
    for axis, label in enumerate("xyz"):
        variables[f"difference_{label}"] = f"geometry.difference[{axis}]"
        for slot, prefix in enumerate(("pa", "pb", "qc", "qd")):
            variables[f"{prefix}_{label}"] = f"geometry.shifts[{slot}][{axis}]"
        for center, prefix in enumerate(("first", "second", "third", "fourth")):
            variables[f"decay_{prefix}_{label}"] = f"geometry.decay[{center}][{axis}]"
    for center, prefix in enumerate(("first", "second", "third", "fourth")):
        variables[f"{prefix}_product_scale"] = f"geometry.product_scales[{center}]"
    for order in range(kernel.integral.maximum_coulomb_order + 1):
        variables[f"boys_{order}"] = f"geometry.boys[{order}]"
    weight_kind = "external-weight"
    weight_arguments = "const double* component_weights"
    if kernel.pair_components is None:
        for packed, index in enumerate(kernel.component_indices):
            offset = packed if packed_weights else index
            variables[f"component_weight_{index}"] = f"component_weights[{offset}]"
    else:
        weight_kind = "pair-separable"
        weight_arguments = "const double* bra_weights, const double* ket_weights"
        for side, pair_name in enumerate(("bra_weights", "ket_weights")):
            for index in range(len(kernel.pair_components[side])):
                variables[f"pair_weight_{side}_{index}"] = f"{pair_name}[{index}]"
    # Cast leaves, not only temporaries: otherwise expressions with FP64
    # geometry/weights would still execute double products before assignment.
    # Geometry preparation and the Boys ladder deliberately stay FP64.
    if scalar_type == "float":
        variables = {
            name: f"static_cast<float>({value})" for name, value in variables.items()
        }
    emitter = CudaEmitter(graph, variables, plan, scalar_type=scalar_type)
    emitter.emit(roots)
    output_kind = "derivatives" if include_value else "gradient-only"
    qualifiers = "inline"
    if backend == "cuda":
        qualifiers = (
            "__device__ inline __noinline__"
            if cuda_noinline
            else "__device__ __forceinline__"
        )
    lines = [
        f"/** Unscreened {kernel.spec.name} {weight_kind} {output_kind}; {len(kernel.component_indices)} components. */",
        f"{qualifiers} {result_type} {name}(const Geometry& geometry, {weight_arguments}) {{",
        *emitter.lines,
        f"  {result_type} result{{}};",
    ]
    if kernel.integral.operator.range_separated:
        radial = kernel.integral.operator.coulomb_kernel
        family = CoulombKernelFamily(radial.family)
        omega = float(radial.omega)
        # The geometry-factored helper consumes modified moments supplied by
        # its caller. Retain exact operator identity even when the arithmetic
        # DAG is shared with full Coulomb; legacy native streams reject this IR.
        lines.insert(
            0,
            f"/** Requires {family.value} moments; omega={omega.hex()} inverse bohr, held fixed. */",
        )
    for assignment, value in zip(assignments, roots, strict=True):
        lines.append(f"  result.{assignment} = {emitter.reference(value)};")
    lines.extend(["  return result;", "}"])
    return "\n".join(lines) + "\n"


def emit_weighted_eri_header(
    functions: tuple[tuple[WeightedEriKernel, str], ...],
    *,
    inline_single_use: typing.Any = False,
    backend: typing.Any = "cuda",
    packed_weights: typing.Any = False,
) -> str:
    """Wrap bounded helpers in one shared geometry/result interface.

    Geometry includes fields through the public f/f/f/f derivative order.
    An inlined helper reads only its reachable fields; callers need initialize
    those fields only. Coefficients and Cartesian normalization are multiplied
    into weights/prefactor once by the existing primitive contraction layer.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("weighted scalar emission supports cpu or cuda")
    names = [name for _, name in functions]
    if len(names) != len(set(names)):
        raise ValueError("generated weighted helper names must be unique")
    prefix = r"""// Generated by tools/generate_weighted_eri_kernels.py; do not edit.
#ifndef GENERATIVEQC_GENERATED_WEIGHTED_ERI_CUH
#define GENERATIVEQC_GENERATED_WEIGHTED_ERI_CUH
#include <cuda_runtime.h>
#include <cmath>
namespace generativeqc::scf::generated_weighted_eri {
/** Primitive pair data; product scales are positive exponent fractions. */
struct Geometry {
  double inverse_two_p, inverse_two_q, rho;
  double difference[3], shifts[4][3], product_scales[4], decay[4][3];
  double prefactor;
  double boys[14];
};
/** Nuclear derivatives in original shell-center order, before atom accumulation. */
struct Gradient { double value; double center[4][3]; };
"""
    if backend == "cpu":
        prefix = prefix.replace("#include <cuda_runtime.h>\n", "")
    body = "\n".join(
        emit_weighted_eri_function(
            kernel,
            name,
            inline_single_use=inline_single_use,
            backend=backend,
            packed_weights=packed_weights,
        )
        for kernel, name in functions
    )
    return (
        prefix
        + body
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n#endif\n"
    )


def emit_psss_weighted_header(*, inline_single_use: typing.Any = False) -> str:
    """Generate the first native migration candidate without replacing queues."""
    return emit_weighted_eri_header(
        ((build_weighted_eri_kernel(build_weighted_eri_ir((1, 0, 0, 0))), "psss"),),
        inline_single_use=inline_single_use,
    )


def _shell_class_id(angular: tuple[int, int, int, int]) -> int:
    """Return the canonical triangular pair-of-pairs shell class identifier."""
    a, b, c, d = angular
    bra = a * (a + 1) // 2 + b
    ket = c * (c + 1) // 2 + d
    return bra * (bra + 1) // 2 + ket


def _emit_source_roots_struct(
    struct_name: str,
    classes: tuple[tuple[int, int, int, int], ...],
    *,
    include_separable: bool = False,
) -> str:
    """Emit compiler-owned shell-class-to-root bindings from authoritative specs."""
    entries = []
    for angular in classes:
        class_id = _shell_class_id(angular)
        name = "".join("spdf"[value] for value in angular)
        shape = tuple((value + 1) * (value + 2) // 2 for value in angular)
        bra = prod(shape[:2])
        ket = prod(shape[2:])
        entries.append((class_id, sum(angular), name, prod(shape), bra, ket))

    valid_predicate = " || ".join(f"ShellClass == {cid}U" for cid, *_ in entries)
    order_expr = " : ".join(
        f"ShellClass == {cid}U ? {order}U" for cid, order, *_ in entries[:-1]
    )
    order_expr = (
        f"{entries[0][1]}U"
        if len({e[1] for e in entries}) == 1
        else f"{order_expr} : {entries[-1][1]}U"
    )
    count_expr = " : ".join(
        f"ShellClass == {cid}U ? {count}U" for cid, _, _, count, _, _ in entries[:-1]
    )
    count_expr = f"{count_expr} : {entries[-1][3]}U"

    def _dispatch(
        method: str,
        suffix: str,
        *,
        subset: list[tuple[typing.Any, ...]] | None = None,
        args: str = "geometry, weights",
    ) -> str:
        items = entries if subset is None else subset
        branches = []
        for idx, (cid, order, name, *_rest) in enumerate(items):
            target = (
                f"{name}_force"
                if (method == "relative" and order == 0)
                else f"{name}_force{suffix}"
            )
            prefix = "if constexpr" if idx == 0 else "else if constexpr"
            if idx + 1 == len(items):
                branches.append(f"    else\n      return {target}({args});")
            else:
                branches.append(
                    f"    {prefix} (ShellClass == {cid}U)\n      return {target}({args});"
                )
        return "\n".join(branches)

    separable_block = ""
    pair_fields = ""
    if include_separable:
        bra_expr = " : ".join(
            f"ShellClass == {cid}U ? {bra}U" for cid, _, _, _, bra, _ in entries[:-1]
        )
        bra_expr = f"{bra_expr} : {entries[-1][4]}U"
        pair_fields = (
            f"  static constexpr unsigned bra_pair_components = {bra_expr};\n"
            "  static constexpr unsigned ket_pair_components = component_count / bra_pair_components;\n"
        )
        separable_entries = [e for e in entries if min(e[4], e[5]) > 1]
        excluded = [e[0] for e in entries if min(e[4], e[5]) <= 1]
        requires_clause = (
            "\n    requires("
            + " && ".join(f"ShellClass != {cid}U" for cid in excluded)
            + ")"
            if excluded
            else ""
        )
        separable_block = f"""
  __device__ static __forceinline__ IndependentGradient evaluate_separable(
      const Geometry& geometry, const double* bra, const double* ket){requires_clause} {{
{_dispatch("separable", "_separable", subset=separable_entries, args="geometry, bra, ket")}
  }}
"""

    return f"""/** Compiler-owned shell-class binding to generated weighted ERI force roots. */
template <unsigned ShellClass>
struct {struct_name} {{
  static_assert({valid_predicate});
  static constexpr unsigned angular_order = {order_expr};
  static constexpr unsigned component_count = {count_expr};
{pair_fields}{separable_block}
  __device__ static __forceinline__ IndependentGradient evaluate(
      const Geometry& geometry, const double* weights) {{
{_dispatch("strict", "")}
  }}

  __device__ static __forceinline__ IndependentGradientF32 evaluate_mixed(
      const Geometry& geometry, const double* weights) {{
{_dispatch("mixed", "_fp32")}
  }}

  __device__ static __forceinline__ IndependentGradient evaluate_relative(
      const Geometry& geometry, const double* weights) {{
{_dispatch("relative", "_relative")}
  }}
}};
"""


def emit_direct_force_weighted_adapters() -> str:
    """Emit compiler-owned component indexing and primitive-pair contraction loops."""
    low_order_classes = (
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (1, 0, 1, 0),
        (1, 1, 0, 0),
        (1, 1, 1, 0),
        (2, 0, 0, 0),
        (2, 0, 1, 0),
        (2, 1, 0, 0),
        (3, 0, 0, 0),
    )
    return (
        "\nnamespace generativeqc::scf::generated_weighted_eri {\n"
        r"""/** Map four raw AO indices into the canonical Cartesian component index. */
template <class ComponentBegin, class ComponentCount, class RawAo>
__device__ __forceinline__ bool canonical_component_index(
    const unsigned (&canonical_raw_slot)[4],
    const ComponentBegin (&component_begin)[4],
    const ComponentCount (&component_count)[4],
    const RawAo (&raw_ao)[4],
    unsigned max_components,
    unsigned& output) {
  unsigned flat = 0U;
#pragma unroll
  for (unsigned center = 0; center < 4U; ++center) {
    const auto canonical_ao = raw_ao[canonical_raw_slot[center]];
    if (canonical_ao < component_begin[center]) return false;
    const auto component = static_cast<unsigned>(canonical_ao - component_begin[center]);
    if (component >= component_count[center]) return false;
    flat = flat * component_count[center] + component;
  }
  if (flat >= max_components) return false;
  output = flat;
  return true;
}

/** Contract cached primitive pairs through generated geometry and weighted force roots.
 *
 * Boys/range radial-moment numerical policy and resident-bra storage loading are
 * supplied by the caller so numerical policy and runtime leases stay decoupled
 * from the generated primitive-pair loop.
 */
template <class LocalGradient, unsigned SourceCount, class FirstLoader,
          class SecondLoader, class Position, class RadialMoments,
          class RootEvaluator>
__device__ __forceinline__ void contract_weighted_primitive_pairs(
    long long first_begin, long long first_end,
    long long second_begin, long long second_end,
    bool reverse_first, bool reverse_second,
    const Position (&position)[4],
    const bool (&source_active)[SourceCount],
    FirstLoader&& load_first, SecondLoader&& load_second,
    RadialMoments&& evaluate_moments, RootEvaluator&& evaluate_root,
    LocalGradient (&result)[SourceCount]) {
  for (long long first_primitive = first_begin; first_primitive < first_end;
       ++first_primitive) {
    const auto first_data = load_first(first_primitive);
    for (long long second_primitive = second_begin; second_primitive < second_end;
         ++second_primitive) {
      const auto second_data = load_second(second_primitive);
      Geometry geometry;
      const double boys_argument = make_direct_cached_geometry(
          first_data, second_data, reverse_first, reverse_second,
          position[0], position[1], position[2], position[3], geometry);
      evaluate_moments(boys_argument, geometry);
#pragma unroll
      for (unsigned source = 0; source < SourceCount; ++source) {
        if (!source_active[source]) continue;
        const auto primitive = evaluate_root(source, geometry);
#pragma unroll
        for (unsigned center = 0; center < 3U; ++center) {
#pragma unroll
          for (unsigned axis = 0; axis < 3U; ++axis) {
            result[source].center[center][axis] += primitive.center[center][axis];
          }
        }
      }
    }
  }
}

"""
        + _emit_source_roots_struct("LowOrderSourceRoots", low_order_classes)
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
    )


def emit_low_order_weighted_header(*, inline_single_use: typing.Any = False) -> str:
    """Generate native low-order helpers with force-only Direct-HF specializations."""
    ssss = build_weighted_eri_kernel(build_weighted_eri_ir((0, 0, 0, 0)))
    psss = build_weighted_eri_kernel(build_weighted_eri_ir((1, 0, 0, 0)))
    psps = build_weighted_eri_kernel(build_weighted_eri_ir((1, 0, 1, 0)))
    ppss = build_weighted_eri_kernel(build_weighted_eri_ir((1, 1, 0, 0)))
    dsss = build_weighted_eri_kernel(build_weighted_eri_ir((2, 0, 0, 0)))
    order3 = (
        (build_weighted_eri_kernel(build_weighted_eri_ir((1, 1, 1, 0))), "ppps_force"),
        (build_weighted_eri_kernel(build_weighted_eri_ir((2, 0, 1, 0))), "dsps_force"),
        (build_weighted_eri_kernel(build_weighted_eri_ir((2, 1, 0, 0))), "dpss_force"),
        (build_weighted_eri_kernel(build_weighted_eri_ir((3, 0, 0, 0))), "fsss_force"),
    )
    full = emit_weighted_eri_header(
        ((psss, "psss"),),
        inline_single_use=inline_single_use,
    )
    marker = "}  // namespace generativeqc::scf::generated_weighted_eri\n#endif\n"
    if not full.endswith(marker):
        raise ValueError("weighted ERI header footer changed unexpectedly")
    specialized_result = (
        "/** Independent-center force result; recovered center is reconstructed by the caller. */\n"
        "struct IndependentGradient { double center[3][3]; };\n"
        "/** FP32 primitive/local reduction; atom scatter remains FP64. */\n"
        "struct IndependentGradientF32 { float center[3][3]; };\n"
    )
    psss_force = emit_weighted_eri_function(
        psss,
        "psss_force",
        inline_single_use=inline_single_use,
        include_value=False,
        gradient_centers=(0, 1, 2),
        result_type="IndependentGradient",
        ordering=AlgebraOrdering.PRESSURE_AWARE,
    )
    ssss_force = emit_weighted_eri_function(
        ssss,
        "ssss_force",
        inline_single_use=inline_single_use,
        include_value=False,
        gradient_centers=(0, 1, 2),
        result_type="IndependentGradient",
    )
    order2_force = "".join(
        emit_weighted_eri_function(
            kernel,
            name,
            inline_single_use=inline_single_use,
            include_value=False,
            gradient_centers=(0, 1, 2),
            result_type="IndependentGradient",
            ordering=AlgebraOrdering.PRESSURE_AWARE,
        )
        for kernel, name in (
            (psps, "psps_force"),
            (ppss, "ppss_force"),
            (dsss, "dsss_force"),
        )
    )
    order3_force = "".join(
        emit_weighted_eri_function(
            kernel,
            name,
            inline_single_use=inline_single_use,
            include_value=False,
            gradient_centers=(0, 1, 2),
            result_type="IndependentGradient",
            ordering=AlgebraOrdering.PRESSURE_AWARE,
        )
        for kernel, name in order3
    )
    mixed_force = "".join(
        emit_weighted_eri_function(
            kernel,
            name + "_fp32",
            inline_single_use=inline_single_use,
            include_value=False,
            gradient_centers=(0, 1, 2),
            result_type="IndependentGradientF32",
            ordering=AlgebraOrdering.PRESSURE_AWARE,
            scalar_type="float",
        )
        for kernel, name in (
            (ssss, "ssss_force"),
            (psss, "psss_force"),
            (psps, "psps_force"),
            (ppss, "ppss_force"),
            (dsss, "dsss_force"),
            *order3,
        )
    )
    relative_force = _emit_weighted_force_class_bodies(
        tuple(
            (
                kernel.integral.signature.angular[0],
                kernel.integral.signature.angular[1],
                kernel.integral.signature.angular[2],
                kernel.integral.signature.angular[3],
            )
            for kernel, _ in (
                (psss, "psss_force"),
                (psps, "psps_force"),
                (ppss, "ppss_force"),
                (dsss, "dsss_force"),
                *order3,
            )
        ),
        "double",
        relative_responses=True,
        inline_single_use=inline_single_use,
    )
    return (
        full[: -len(marker)]
        + specialized_result
        + emit_direct_cached_geometry_helper()
        + emit_direct_shell_canonicalization_helper()
        + psss_force
        + ssss_force
        + order2_force
        + order3_force
        + mixed_force
        + relative_force
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
        + emit_direct_force_weighted_adapters()
        + "#endif\n"
    )


def emit_order4_weighted_header() -> str:
    """Emit the five s/p/d order-four force contractions using the shared DAG.

    Separate inclusion keeps these larger expressions out of low-order CUDA
    owners. Weights are external cotangents; no HF/KS density, screening, source
    coefficient, or queue policy belongs in this compiler boundary. The caller
    supplies Boys moments and recovers the fourth center by translation.
    """
    classes = (
        (1, 1, 1, 1),
        (2, 0, 1, 1),
        (2, 0, 2, 0),
        (2, 1, 1, 0),
        (2, 2, 0, 0),
    )
    return (
        _emit_weighted_force_classes(classes)
        + _emit_pair_separable_force_classes(classes)
        + "\nnamespace generativeqc::scf::generated_weighted_eri {\n"
        + _emit_source_roots_struct(
            "Order4SourceRoots", classes, include_separable=True
        )
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
    )


def emit_order5_weighted_header() -> str:
    """Contract the complete s/p/d order-five cotangent before differentiation.

    All three classes exceed the bounded 64-component scalar lowering domain.
    Additive partitions retain global component weights and the same shared
    scientific IR; no new recurrence or physical screening is introduced.
    Each class additionally exposes a complete pair-separable FP64 helper. Native
    admission owns its pure-J, full-mask, no-seed domain and strict fallback;
    the arbitrary-weight helpers and their differentiation choice remain intact.
    """
    classes = ((2, 1, 1, 1), (2, 1, 2, 0), (2, 2, 1, 0))
    return (
        _emit_weighted_force_classes(classes)
        + _emit_pair_separable_force_classes(classes)
        + "\nnamespace generativeqc::scf::generated_weighted_eri {\n"
        + _emit_source_roots_struct(
            "Order5SourceRoots", classes, include_separable=True
        )
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
    )


def _emit_pair_separable_force_classes(
    classes: tuple[tuple[int, int, int, int], ...],
) -> str:
    """Project complete external pairs before the shared Coulomb contraction.

    A one-component side cannot save contraction work, so it retains only the
    arbitrary-weight roots. Native consumers own mask/symmetry admission; the
    compiler neither assumes density structure nor approximates either pair.
    """
    functions = []
    for angular in classes:
        integral = build_weighted_eri_ir(angular)
        shape = integral.signature.component_shape
        if min(prod(shape[:2]), prod(shape[2:])) <= 1:
            continue
        kernel = build_weighted_eri_kernel(
            integral, derivative_basis="relative", pair_separable=True
        )
        name = "".join("spdf"[value] for value in angular) + "_force_separable"
        functions.append(
            emit_weighted_eri_function(
                kernel,
                name,
                include_value=False,
                gradient_centers=(0, 1, 2),
                result_type="IndependentGradient",
                ordering=AlgebraOrdering.PRESSURE_AWARE,
                cuda_noinline=True,
            )
        )
    return (
        "\nnamespace generativeqc::scf::generated_weighted_eri {\n"
        + "\n".join(functions)
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
    )


def _emit_weighted_force_classes(classes: tuple[tuple[int, int, int, int], ...]) -> str:
    """Share the large order-four/five scalar bodies across native consumers.

    Spin, radial and output-layout adapters borrow identical weighted roots;
    force-inlining those roots duplicates their optimization and register
    allocation. Retain one callable per strict/mixed/relative partition while
    keeping the complete-class additions in their original order. Small
    low-order responses use the default inlined path instead.
    """
    return (
        '#pragma once\n#include "weighted_eri.cuh"\n'
        "namespace generativeqc::scf::generated_weighted_eri {\n"
        + _emit_weighted_force_class_bodies(classes, "double", cuda_noinline=True)
        + _emit_weighted_force_class_bodies(classes, "float", cuda_noinline=True)
        + _emit_weighted_force_class_bodies(
            classes, "double", relative_responses=True, cuda_noinline=True
        )
        + "}  // namespace generativeqc::scf::generated_weighted_eri\n"
    )


def _emit_weighted_force_class_bodies(
    classes: tuple[tuple[int, int, int, int], ...],
    scalar_type: str,
    *,
    relative_responses: bool = False,
    inline_single_use: typing.Any = False,
    cuda_noinline: bool = False,
) -> str:
    """Keep bounded partitions and retain nuclear roots beside relative FP64 AD."""
    if relative_responses and scalar_type != "double":
        raise ValueError("relative weighted responses require FP64")
    result_type = (
        "IndependentGradient" if scalar_type == "double" else "IndependentGradientF32"
    )
    functions = []
    for angular in classes:
        integral = build_weighted_eri_ir(angular)
        count = prod(integral.signature.component_shape)
        name = "".join("spdf"[value] for value in angular) + "_force"
        if scalar_type == "float":
            name += "_fp32"
        elif relative_responses:
            name += "_relative"
        parts = []
        # Keep the existing 64-component lowering bound. Every partition
        # retains global weight indexing; their sum covers the full class.
        for begin in range(0, count, 64):
            kernel = build_weighted_eri_kernel(
                integral,
                tuple(range(begin, min(begin + 64, count))),
                derivative_basis="relative" if relative_responses else "nuclear",
            )
            part_name = name if count <= 64 else f"{name}_part{begin // 64}"
            parts.append(part_name)
            functions.append(
                emit_weighted_eri_function(
                    kernel,
                    part_name,
                    include_value=False,
                    gradient_centers=(0, 1, 2),
                    result_type=result_type,
                    ordering=AlgebraOrdering.PRESSURE_AWARE,
                    scalar_type=scalar_type,
                    inline_single_use=inline_single_use,
                    cuda_noinline=cuda_noinline,
                )
            )
        if len(parts) > 1:
            calls = "\n".join(
                f"  const auto part{index} = {part}(geometry, component_weights);"
                for index, part in enumerate(parts)
            )
            terms = " + ".join(
                f"part{index}.center[center][axis]" for index in range(len(parts))
            )
            functions.append(f"""/** Complete contraction of all bounded component partitions. */
__device__ __forceinline__ {result_type} {name}(
    const Geometry& geometry, const double* component_weights) {{
{calls}
  {result_type} result{{}};
  for (unsigned center = 0; center < 3; ++center)
    for (unsigned axis = 0; axis < 3; ++axis)
      result.center[center][axis] = {terms};
  return result;
}}
""")
    return "\n".join(functions)
