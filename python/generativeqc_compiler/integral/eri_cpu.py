"""Bounded value-only CPU ERIs from the shared four-center scalar DAG.

All ordered Cartesian s/p/d components are covered by 313 representatives
under the eight ERI center symmetries and six simultaneous axis permutations.
This is a lowering-size reduction, not screening or a change to the operator.
Contraction, normalization, spherical transforms and derivative fallback remain
caller-owned. No new recurrence or geometry mathematics is maintained here.
"""

from __future__ import annotations

from functools import cache
from itertools import permutations, product
from typing import Any

from .blocks import RawBlock, TensorLayout
from .eri_cpu_recurrence import build_eri_cpu_recurrence_module
from .expr import AlgebraForm, PowerLowering
from .ir import IntegralIR, build_integral_ir
from .ir_serialization import integral_to_payload
from .one_electron_cuda import _emit_boys_support
from .recurrence_cpp import emit_recurrence_module_cpp
from .scalar_c import ScalarCEmitter
from .shell_class import (
    build_coulomb_derivative_algebra,
    build_shell_class_component_kernel,
)
from .shell_signature import ShellSignature
from .shell_spec import ShellClassSpec, cartesian_components

COMPONENTS = tuple(c for angular in range(3) for c in cartesian_components(angular))
AXIS_PERMUTATIONS = tuple(permutations(range(3)))
CENTER_PERMUTATIONS = (
    (0, 1, 2, 3),
    (1, 0, 2, 3),
    (0, 1, 3, 2),
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 0, 1),
    (2, 3, 1, 0),
    (3, 2, 1, 0),
)


@cache
def eri_cpu_component_map() -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Return representatives and packed function/center/axis lookup records.

    Each permutation maps an output slot to its original input slot. The low
    three record bits select axes, the next three select centers, and remaining
    bits select a representative. Canonical ties use the first fixed permutation.
    """
    indices = {label: index for index, label in enumerate(COMPONENTS)}
    axis_components = tuple(
        tuple(
            indices[
                "".join(
                    "xyz"[axis] * label.count("xyz"[original])
                    for axis, original in enumerate(permutation)
                )
            ]
            for label in COMPONENTS
        )
        for permutation in AXIS_PERMUTATIONS
    )
    canonical = []
    for components in product(range(len(COMPONENTS)), repeat=4):
        representative, centers, axes = min(
            (
                tuple(axis_map[components[slot]] for slot in center_map),
                center_index,
                axis_index,
            )
            for center_index, center_map in enumerate(CENTER_PERMUTATIONS)
            for axis_index, axis_map in enumerate(axis_components)
        )
        canonical.append((representative, centers, axes))
    representatives = tuple(sorted({entry[0] for entry in canonical}))
    representative_index = {entry: index for index, entry in enumerate(representatives)}
    records = tuple(
        (representative_index[representative] << 6) | (centers << 3) | axes
        for representative, centers, axes in canonical
    )
    if len(representatives) != 313 or max(records) >= 2**16:
        raise ValueError("CPU ERI symmetry inventory exceeded its declared bound")
    return representatives, records


@cache
def eri_cpu_coulomb_layout() -> tuple[
    tuple[tuple[int, int, int], ...], tuple[tuple[int, ...], ...]
]:
    """Graded roots and lossless physical-axis indices for each canonical view."""
    orders = tuple(order for order, _ in build_coulomb_derivative_algebra(8).roots)
    indices = {order: index for index, order in enumerate(orders)}
    permutations_ = []
    for axes in AXIS_PERMUTATIONS:
        row = []
        for order in orders:
            physical = [0, 0, 0]
            for axis, original in enumerate(axes):
                physical[original] = order[axis]
            row.append(indices[(physical[0], physical[1], physical[2])])
        permutations_.append(tuple(row))
    return orders, tuple(permutations_)


def _value_integral(angular: tuple[int, ...]) -> IntegralIR:
    if len(angular) != 4:
        raise ValueError("CPU ERI values require four angular momenta")
    spec = ShellClassSpec(
        "".join("spd"[item] for item in angular),
        (angular[0], angular[1], angular[2], angular[3]),
    )
    signature = ShellSignature.from_shell_class(spec)
    return build_integral_ir(
        spec,
        contractions=(
            RawBlock(
                TensorLayout(signature.tensor_indices, signature.component_shape),
                4 * 1024**2,
            ),
        ),
    )


def eri_cpu_inventory() -> dict[str, Any]:
    """Describe the exact unscreened Cartesian FP64 value-only promotion."""
    representatives, _ = eri_cpu_component_map()
    return {
        "schema": "generativeqc.eri_cpu",
        "version": 3,
        "precision": "fp64",
        "maximum_angular": 2,
        "maximum_coulomb_order": 8,
        "derivative_order": 0,
        "ordered_component_count": len(COMPONENTS) ** 4,
        "representative_count": len(representatives),
        "primitive_geometry": {
            "abi_version": 1,
            "reuse_scope": "primitive_quartet",
            "maximum_order": 8,
            "required_order": "sum_shell_angular_momenta",
            "scalar_count": len(_geometry_fields()) + 9,
            "boys_value_count": 9,
        },
        "component_schedule": {
            "kind": "prepared_geometry_coulomb_symmetry_representatives",
            "record_bits": 16,
            "maximum_shell_component_count": len(cartesian_components(2)) ** 4,
            "component_scratch_owner": "native_caller",
        },
        "coulomb_reuse": {
            "abi_version": 1,
            "reuse_scope": "primitive_quartet",
            "maximum_order": 8,
            "scalar_count": 165,
            "readiness": "matching_maximum_order",
            "order_prefix_counts": [
                (order + 1) * (order + 2) * (order + 3) // 6 for order in range(9)
            ],
            "scratch_owner": "native_caller",
            "initialization": "requested_graded_prefix_only",
            "compatibility_schedule": "component_local_factored_dag",
        },
        "components": list(COMPONENTS),
        "values": [
            integral_to_payload(_value_integral(angular))
            for angular in product(range(3), repeat=4)
        ],
    }


def _geometry_fields() -> dict[str, str]:
    """Storage for exact common roots exported by the shared component DAG."""
    return {
        "inverse_two_p": "inverse_two[0]",
        "inverse_two_q": "inverse_two[1]",
        "rho": "rho",
        **{
            f"{pair}_{axis}": f"pair_shifts[{slot}][{coordinate}]"
            for slot, pair in enumerate(("pa", "pb", "qc", "qd"))
            for coordinate, axis in enumerate("xyz")
        },
        **{
            f"difference_{axis}": f"difference[{coordinate}]"
            for coordinate, axis in enumerate("xyz")
        },
        "boys_argument": "boys_argument",
        "prefactor": "prefactor",
    }


def _emit_geometry() -> str:
    integral = _value_integral((0, 0, 0, 0))
    kernel = build_shell_class_component_kernel(
        integral.spec, ("", "", "", ""), integral=integral
    )
    graph, roots = kernel.graph.apply_algebra_form(
        tuple(expression for _, expression in kernel.geometry_roots),
        AlgebraForm.FACTORED_NARY,
        PowerLowering.SMALL_INTEGER,
    )
    variables = {
        name: f"exponents[{slot}]"
        for slot, name in enumerate(("alpha", "beta", "gamma", "delta"))
    }
    variables.update(
        {
            f"{center}_{axis}": f"centers[{slot}][{coordinate}]"
            for slot, center in enumerate(("first", "second", "third", "fourth"))
            for coordinate, axis in enumerate("xyz")
        }
    )
    variables["kPi"] = "3.141592653589793238462643383279502884"
    emitter = ScalarCEmitter(graph, variables)
    fields = _geometry_fields()
    for (name, _), root in zip(kernel.geometry_roots, roots, strict=True):
        emitter.emit_assignment(root, f"geometry.{fields[name]}")
    lines = [
        "/** Component-independent primitive quartet; evaluate Boys only once. */",
        "struct Geometry {",
        "  double inverse_two[2], rho, pair_shifts[4][3], difference[3];",
        "  double boys_argument, prefactor;",
        "  double boys[9];",
        "  unsigned maximum_order;",
        "};",
        "/** Positive finite inputs are caller-validated; maximum_order must be in [0,8]. */",
        "inline Geometry make_geometry(const double (&exponents)[4], const double (&centers)[4][3],",
        "                              unsigned maximum_order) {",
        "  Geometry geometry{};",
        "  geometry.maximum_order = maximum_order;",
        "  if (maximum_order > 8U) return geometry;",
        *emitter.lines,
        "  switch (maximum_order) {",
    ]
    lines.extend(
        f"    case {order}: boys_values<{order}>(geometry.boys_argument, geometry.boys); break;"
        for order in range(9)
    )
    lines.extend(("  }", "  return geometry;", "}"))
    return "\n".join(lines)


def emit_eri_cpu() -> str:
    """Emit one compact Recurrence IR header; native callers own contraction policy."""
    representatives, records = eri_cpu_component_map()
    orders, permutations_ = eri_cpu_coulomb_layout()
    module = build_eri_cpu_recurrence_module(
        COMPONENTS, representatives, orders, max_angular=2
    )
    ir_body = emit_recurrence_module_cpp(module, device_qualifier="inline")
    boys = _emit_boys_support(8).replace("__device__ __forceinline__", "inline")
    lines = [
        "// Generated by tools/generate_eri_cpu.py; do not edit.",
        "#ifndef GENERATIVEQC_GENERATED_ERI_CPU_HPP",
        "#define GENERATIVEQC_GENERATED_ERI_CPU_HPP",
        "#include <cmath>",
        "#include <cstdint>",
        "namespace generativeqc::integrals::generated_eri_cpu {",
        boys,
        _emit_geometry(),
        ir_body,
        "/** Caller-owned scratch; only the requested graded prefix is initialized. */",
        "struct CoulombValues { double values[165]; unsigned maximum_order = 9U; };",
        "/** Fill once per geometry, before any shared-component consumers. */",
        "inline void prepare_coulomb(const Geometry& geometry, CoulombValues& coulomb) {",
        "  coulomb.maximum_order = geometry.maximum_order;",
        "  if (geometry.maximum_order > 8U) return;",
        "  detail::fill_coulomb_prefix(geometry.maximum_order, geometry.rho,",
        "      geometry.difference[0], geometry.difference[1], geometry.difference[2],",
        "      geometry.boys, coulomb.values);",
        "}",
        "inline constexpr std::uint8_t coulomb_axis_permutations[6][165] = {",
        *("  {" + ", ".join(map(str, row)) + "}," for row in permutations_),
        "};",
        "/** CCA-ordered Cartesian s/p/d index; 10 denotes unsupported angular momentum. */",
        "constexpr unsigned component_index(unsigned x, unsigned y, unsigned z) {",
    ]
    for index, component in enumerate(COMPONENTS):
        x, y, z = (component.count(axis) for axis in "xyz")
        lines.append(f"  if (x == {x} && y == {y} && z == {z}) return {index};")
    lines.extend(("  return 10;", "}"))
    for name, perm_table in (
        ("center_permutations", CENTER_PERMUTATIONS),
        ("axis_permutations", AXIS_PERMUTATIONS),
    ):
        lines.append(
            f"inline constexpr unsigned {name}[{len(perm_table)}][{len(perm_table[0])}] = {{"
        )
        lines.extend("  {" + ", ".join(map(str, item)) + "}," for item in perm_table)
        lines.append("};")
    lines.append("inline constexpr std::uint16_t component_map[10000] = {")
    lines.extend(
        "  " + ", ".join(map(str, records[start : start + 20])) + ","
        for start in range(0, len(records), 20)
    )
    lines.extend(
        (
            "};",
            "inline constexpr unsigned representative_orders[313] = {",
            "  "
            + ", ".join(
                str(sum(len(COMPONENTS[item]) for item in component))
                for component in representatives
            ),
            "};",
            "/** Hoist this lossless lookup outside the primitive-quartet contraction loop. */",
            "inline unsigned component_record(const unsigned (&components)[4]) {",
            "  for (unsigned slot = 0; slot < 4; ++slot)",
            "    if (components[slot] >= 10) return 0xffffffffU;",
            "  const unsigned key = ((components[0] * 10 + components[1]) * 10 + components[2]) * 10 + components[3];",
            "  return component_map[key];",
            "}",
            "/** Unnormalized, unscreened component using previously prepared geometry. */",
            "template <bool SharedCoulomb>",
            "inline double primitive_dispatch(const Geometry& geometry, const CoulombValues* coulomb, unsigned record) {",
            "  const unsigned rep = record >> 6;",
            "  if (rep >= 313U || (record & 7U) >= 6U ||",
            "      geometry.maximum_order > 8U ||",
            "      representative_orders[rep] > geometry.maximum_order) return NAN;",
            "  if constexpr (SharedCoulomb)",
            "    if (coulomb == nullptr || coulomb->maximum_order != geometry.maximum_order) return NAN;",
            "  if (rep == 0U) {",
            "    if constexpr (SharedCoulomb) return geometry.prefactor * coulomb->values[0];",
            "    else return geometry.prefactor * geometry.boys[0];",
            "  }",
            "  const auto& center_order = center_permutations[(record >> 3) & 7U];",
            "  const auto& axis_order = axis_permutations[record & 7U];",
            "  const double difference_sign = center_order[0] < 2U ? 1.0 : -1.0;",
            "  const double inv_2p = geometry.inverse_two[center_order[0] / 2U];",
            "  const double inv_2q = geometry.inverse_two[center_order[2] / 2U];",
            "  if constexpr (SharedCoulomb) {",
            "    const auto& coulomb_order = coulomb_axis_permutations[record & 7U];",
            "    const double* pa_p = geometry.pair_shifts[center_order[0]];",
            "    const double* pb_p = geometry.pair_shifts[center_order[1]];",
            "    const double* qc_p = geometry.pair_shifts[center_order[2]];",
            "    const double* qd_p = geometry.pair_shifts[center_order[3]];",
            "    const unsigned ord = representative_orders[rep];",
            "    if (ord <= 4U)",
            "      return detail::eval_eri_shared_low(rep, geometry.prefactor, inv_2p, inv_2q,",
            "          pa_p, pb_p, qc_p, qd_p, axis_order, coulomb->values, coulomb_order, difference_sign);",
            "    switch (ord) {",
            *(
                f"      case {ord_}U: return detail::eval_eri_shared_order_{ord_}("
                "rep, geometry.prefactor, inv_2p, inv_2q, pa_p, pb_p, qc_p, qd_p, "
                "axis_order, coulomb->values, coulomb_order, difference_sign);"
                for ord_ in range(5, 9)
            ),
            "      default: return NAN;",
            "    }",
            "  } else {",
            "    double pa[3], pb[3], qc[3], qd[3];",
            "    for (unsigned ax = 0U; ax < 3U; ++ax) {",
            "      const unsigned phys = axis_order[ax];",
            "      pa[ax] = geometry.pair_shifts[center_order[0]][phys];",
            "      pb[ax] = geometry.pair_shifts[center_order[1]][phys];",
            "      qc[ax] = geometry.pair_shifts[center_order[2]][phys];",
            "      qd[ax] = geometry.pair_shifts[center_order[3]][phys];",
            "    }",
            "    return detail::eval_eri_local(rep, geometry.prefactor, inv_2p, inv_2q,",
            "        pa, pb, qc, qd, geometry.rho,",
            "        difference_sign * geometry.difference[axis_order[0]],",
            "        difference_sign * geometry.difference[axis_order[1]],",
            "        difference_sign * geometry.difference[axis_order[2]],",
            "        geometry.boys);",
            "  }",
            "}",
            "/** The scratch must have been prepared from this exact geometry. */",
            "inline double prepared_primitive(const Geometry& geometry, const CoulombValues& coulomb, unsigned record) {",
            "  return primitive_dispatch<true>(geometry, &coulomb, record);",
            "}",
            "/** Single-component compatibility preserves its component-local schedule. */",
            "inline double prepared_primitive(const Geometry& geometry, unsigned record) {",
            "  return primitive_dispatch<false>(geometry, nullptr, record);",
            "}",
            "/** Compatibility wrapper for callers without a shell-quartet reuse schedule. */",
            "inline double primitive(const double (&exponents)[4], const double (&centers)[4][3],",
            "                        const unsigned (&components)[4]) {",
            "  const unsigned record = component_record(components);",
            "  if (record == 0xffffffffU) return NAN;",
            "  return prepared_primitive(make_geometry(exponents, centers, representative_orders[record >> 6]), record);",
            "}",
            "}  // namespace generativeqc::integrals::generated_eri_cpu",
            "#endif",
            "",
        )
    )
    return "\n".join(lines)
