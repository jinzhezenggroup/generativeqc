"""CUDA lowering of pruned, shared one-electron S/T/V scalar DAGs.

The native contraction layer owns normalized coefficients and output layouts.
Standalone generation defaults to s/p/d/f; full-DF CUDA builds request g.
Pair geometry remains hoisted out of the nuclear loop and S/T share scalar
subexpressions. G-bearing scalars share joint-axis and Gaussian-center orbits,
then reuse exact ancestors without evaluating inactive components.
"""

import re
import typing
from functools import cache
from itertools import product

from .cuda import CudaEmitter
from .expr import Graph, Node
from .ir_serialization import integral_to_payload
from .one_electron_cuda_recurrence import build_one_electron_values_cuda_module
from .one_electron_values import (
    build_one_electron_component_kernel,
    build_one_electron_value_ir,
)
from .recurrence_cpp import emit_recurrence_module_cpp
from .recurrence_ir import tetrahedral_count
from .shell_spec import cartesian_components

_MAXIMUM_GENERATED_ANGULAR_MOMENTUM = 4


def _validate_maximum_angular_momentum(value: typing.Any) -> int:
    """Validate the bounded generated one-electron shell family."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= _MAXIMUM_GENERATED_ANGULAR_MOMENTUM
    ):
        raise ValueError(
            "generated one-electron shells require maximum angular momentum in [0,4]"
        )
    return value


def _component_layout(
    maximum_angular_momentum: typing.Any,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
    """Return per-shell counts, offsets, upper bounds and flattened AO count."""

    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    counts = tuple(len(cartesian_components(l)) for l in range(maximum + 1))
    offsets = []
    total = 0
    limits = []
    for count in counts:
        offsets.append(total)
        total += count
        limits.append(total)
    return counts, tuple(offsets), tuple(limits), total


def _shell_index_expression(component: str, limits: tuple[int, ...]) -> str:
    """Emit a branch-only shell lookup for one flattened Cartesian component."""

    expression = str(len(limits) - 1)
    for angular in range(len(limits) - 2, -1, -1):
        expression = f"{component} < {limits[angular]} ? {angular} : {expression}"
    return expression


def one_electron_program_inventory(
    maximum_angular_momentum: int = 3,
) -> typing.Any:
    """Record scientific signatures separately from runtime/promotion evidence."""
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    return {
        "schema": "generativeqc.one_electron_values",
        "version": 1,
        "precision": "fp64",
        "schedules": ["thread", "shell_warp", "nucleus_8", "nucleus_32"],
        "programs": [
            integral_to_payload(build_one_electron_value_ir(family, angular))
            for family in ("overlap", "kinetic", "nuclear_attraction")
            for angular in product(range(maximum + 1), repeat=2)
        ],
    }


def _geometry_boundary(
    kernel: typing.Any, roots: typing.Any, *, target: Graph | None = None
) -> typing.Any:
    """Cut hoisted geometry roots out of a copy of the executable DAG.

    Substitution before topological scheduling also removes their ancestors;
    renaming emitted temporaries alone would leave redundant exponentials and
    divisions inside every nuclear-center invocation.
    """
    target = Graph() if target is None else target
    replacements = {expr.identifier: name for name, expr in kernel.pair_geometry}

    @cache
    def visit(identifier: typing.Any) -> typing.Any:
        if identifier in replacements:
            return target.variable("pair." + replacements[identifier])
        node = kernel.graph.nodes[identifier]
        if node.operation == "variable":
            name = str(node.payload)
            if name.startswith("boys_"):
                return target.variable(f"boys[{name[5:]}]")
            return target.variable(name if name.startswith("c_") else "pair." + name)
        if node.operation == "constant":
            return target.clone_constant(node)
        # Preserve the already simplified algebra, interning shared ancestors
        # in the target graph just as the scientific builder does.
        return target._intern(
            Node(
                node.operation,
                tuple(visit(i).identifier for i in node.arguments),
                node.payload,
            )
        )

    return target, tuple(visit(root.identifier) for root in roots)


def _pair_geometry_inventory() -> typing.Any:
    """Return the kernel and complete field order shared by value/response emitters."""
    kernel = build_one_electron_component_kernel(
        build_one_electron_value_ir("overlap", (0, 0)), ("", "")
    )
    fields = ["alpha", "beta"] + [
        f"{center}_{axis}" for center in "ab" for axis in "xyz"
    ]
    fields += [name for name, _ in kernel.pair_geometry]
    return kernel, fields


def _emit_pair_geometry() -> typing.Any:
    kernel, fields = _pair_geometry_inventory()
    lines = ["struct PairGeometry {", "  double " + ", ".join(fields) + ";", "};"]
    lines += [
        "__device__ __forceinline__ PairGeometry make_pair(",
        "    double alpha, double beta, double a_x, double a_y, double a_z,",
        "    double b_x, double b_y, double b_z) {",
        "  PairGeometry pair{};",
    ]
    for field in fields[:8]:
        lines.append(f"  pair.{field} = {field};")
    pair_roots = tuple(expr for _, expr in kernel.pair_geometry)
    graph, lowered_roots = kernel.graph.lower_rational_powers(pair_roots)
    emitter = CudaEmitter(graph, {})
    for (name, _), expr in zip(kernel.pair_geometry, lowered_roots, strict=True):
        emitter.emit_assignment(expr, f"pair.{name}")
    return "\n".join(lines + emitter.lines + ["  return pair;", "}"])


def _emit_operator_helpers(
    attraction: typing.Any, maximum_angular_momentum: int = 3
) -> typing.Any:
    """Emit compact per-shell-pair S/T or V entrypoints backed by Recurrence IR.

    Each ``overlap_kinetic_{a}{b}`` / ``attraction_{a}{b}`` helper has internal
    linkage (``static __device__ __noinline__``) so multiple CUDA translation
    units can include the header without ODR collisions, while sizing the Boys
    order and tetrahedral Coulomb buffer exactly to ``a + b``.
    """
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    counts, offsets, limits, total_components = _component_layout(maximum)
    shell_count = maximum + 1
    name = "attraction" if attraction else "overlap_kinetic"
    return_type = "double" if attraction else "ST"
    invalid = "NAN" if attraction else "ST{NAN, NAN}"
    arguments = "const PairGeometry& pair, unsigned component"
    if attraction:
        arguments += ", double c_x, double c_y, double c_z"
    lines: list[str] = []
    for a, b in product(range(maximum + 1), repeat=2):
        suffix = f"{a}{b}"
        count_a, count_b = counts[a], counts[b]
        off_a, off_b = offsets[a], offsets[b]
        lines += [
            f"static __device__ __noinline__ {return_type} {name}_{suffix}({arguments}) {{",
            f"  if (component >= {count_a * count_b}U) return {invalid};",
            f"  const unsigned c_a = {off_a}U + component / {count_b}U;",
            f"  const unsigned c_b = {off_b}U + component % {count_b}U;",
            "  const double pa[3]{pair.pa_x, pair.pa_y, pair.pa_z};",
            "  const double pb[3]{pair.pb_x, pair.pb_y, pair.pb_z};",
        ]
        if attraction:
            order = a + b
            tet_slots = tetrahedral_count(order)
            lines += [
                "  // Subtract absolute centers before adding the relative product shift",
                "  // to preserve precision under a large common origin.",
                "  const double pc_x = (pair.a_x - c_x) + pair.pa_x;",
                "  const double pc_y = (pair.a_y - c_y) + pair.pa_y;",
                "  const double pc_z = (pair.a_z - c_z) + pair.pa_z;",
                "  const double arg = pair.p * (pc_x * pc_x + pc_y * pc_y + pc_z * pc_z);",
                f"  double boys[{order + 1}];",
                f"  boys_values<{order}>(arg, boys);",
                f"  double r0[{tet_slots}];",
                "  const double v_scale = -detail::kTwoPi * pair.inverse_p * pair.decay;",
                "  return detail::eval_v_pair(c_a, c_b, pair.p, 0.5 * pair.inverse_p,",
                "      v_scale, pc_x, pc_y, pc_z, pa, pb, boys, r0);",
            ]
        else:
            lines += [
                "  double st[2];",
                "  detail::eval_st_pair(c_a, c_b, pair.alpha, pair.beta,",
                "      0.5 * pair.inverse_p, pair.overlap_scale, pa, pb, st);",
                "  return ST{st[0], st[1]};",
            ]
        lines.append("}")
    lines += [
        f"__device__ __forceinline__ {return_type} {name}(",
        "    const PairGeometry& pair, unsigned first, unsigned second"
        + (", double c_x, double c_y, double c_z) {" if attraction else ") {"),
        "  const unsigned a = " + _shell_index_expression("first", limits) + ";",
        "  const unsigned b = " + _shell_index_expression("second", limits) + ";",
        "  const unsigned offsets[] = {" + ", ".join(map(str, offsets)) + "};",
        "  const unsigned counts[] = {" + ", ".join(map(str, counts)) + "};",
        "  const unsigned component = (first - offsets[a]) * counts[b] + second - offsets[b];",
        f"  if (first >= {total_components} || second >= {total_components}) return "
        + invalid
        + ";",
        f"  switch (a * {shell_count}U + b) {{",
    ]
    for a, b in product(range(maximum + 1), repeat=2):
        args = "pair, component" + (", c_x, c_y, c_z" if attraction else "")
        lines.append(f"    case {a * shell_count + b}U: return {name}_{a}{b}({args});")
    lines += ["  }", f"  return {invalid};", "}"]
    return "\n".join(lines)


def _emit_boys_support(
    maximum_boys_order: int = 6, *, device: bool = True
) -> typing.Any:
    """Emit the shared Boys evaluator body without backend/header wrappers."""
    if (
        isinstance(maximum_boys_order, bool)
        or not isinstance(maximum_boys_order, int)
        or not 0 <= maximum_boys_order <= 18
    ):
        raise ValueError("generated Boys support requires maximum order in [0,18]")
    if not device:
        return f"""template<unsigned Order>
inline void boys_values(double argument, double* values) {{
  static_assert(Order <= {maximum_boys_order});
  const double decay = exp(-argument);
  if (argument < 20.0) {{
    const double two_argument = 2.0 * argument;
    double term = 1.0 / (2 * Order + 1);
    double sum = term;
    for (unsigned k = 1; k < 160; ++k) {{
      term *= two_argument / (2 * Order + 2 * k + 1);
      sum += term;
      if (term < 1.0e-17 * sum) break;
    }}
    values[Order] = decay * sum;
    for (unsigned n = Order; n > 0; --n)
      values[n - 1] = (two_argument * values[n] + decay) / (2 * n - 1);
  }} else {{
    const double root = sqrt(argument);
    values[0] = (0.88622692545275801365 / root) * erf(root);
    if constexpr (Order > 0) {{
      const double inv_two_argument = 0.5 / argument;
      for (unsigned n = 1; n <= Order; ++n)
        values[n] = ((2 * n - 1) * values[n - 1] - decay) * inv_two_argument;
    }}
  }}
}}
"""
    table_len = maximum_boys_order + 160
    inv_odd_rows = ",\n".join(
        "  "
        + ",".join(
            repr(1.0 / (2 * i + 1)) for i in range(start, min(start + 6, table_len))
        )
        for start in range(0, table_len, 6)
    )
    table_decl = (
        f"\n#if defined(__CUDACC__)\n"
        f"static __device__ const double kBoysInvOdd[{table_len}] =\n"
        f"#else\n"
        f"static const double kBoysInvOdd[{table_len}] =\n"
        f"#endif\n"
    )
    fn_qual = "__device__ __forceinline__"
    source = f"""{table_decl}{{
{inv_odd_rows}
}};
template<unsigned Order>
{fn_qual} void boys_values(double argument, double* values) {{
  static_assert(Order <= {maximum_boys_order});
  const double decay = exp(-argument);
  if (argument < 20.0) {{
    const double two_argument = 2.0 * argument;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    double term = __ldg(kBoysInvOdd + Order);
#else
    double term = kBoysInvOdd[Order];
#endif
    double sum = term;
    for (unsigned k = 1; k < 160; ++k) {{
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
      term *= two_argument * __ldg(kBoysInvOdd + Order + k);
#else
      term *= two_argument * kBoysInvOdd[Order + k];
#endif
      sum += term;
      if (term < 1.0e-17 * sum) break;
    }}
    values[Order] = decay * sum;
    for (unsigned n = Order; n > 0; --n)
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
      values[n - 1] = (two_argument * values[n] + decay) * __ldg(kBoysInvOdd + n - 1);
#else
      values[n - 1] = (two_argument * values[n] + decay) * kBoysInvOdd[n - 1];
#endif
  }} else {{
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    const double inv_sqrt = rsqrt(argument);
    values[0] = 0.88622692545275801365 * inv_sqrt *
                (isfinite(argument) ? erf(argument * inv_sqrt) : 1.0);
    if constexpr (Order > 0) {{
      const double inv_two_argument = 0.5 * (inv_sqrt * inv_sqrt);
      for (unsigned n = 1; n <= Order; ++n)
        values[n] = ((2 * n - 1) * values[n - 1] - decay) * inv_two_argument;
    }}
#else
    const double root = sqrt(argument);
    values[0] = (0.88622692545275801365 / root) * erf(root);
    if constexpr (Order > 0) {{
      const double inv_two_argument = 0.5 / argument;
      for (unsigned n = 1; n <= Order; ++n)
        values[n] = ((2 * n - 1) * values[n - 1] - decay) * inv_two_argument;
    }}
#endif
  }}
}}
"""
    return source


def _emission_symbols(
    owner: str | None, *, derivatives: bool = False
) -> tuple[str, str]:
    """Isolate consumer-specific specializations to avoid cross-TU ODR collisions.

    Ownership changes C++ symbols and include guards, not mathematical IR. The
    default preserves the full-DF artifact's existing public generated names.
    """
    if owner is not None and (
        not isinstance(owner, str)
        or re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", owner) is None
    ):
        raise ValueError(
            "one-electron emission owner must be a lower snake-case identifier"
        )
    qualifier = f"_{owner}" if owner is not None else ""
    suffix = "_derivatives" if derivatives else ""
    namespace = f"generativeqc::scf::generated{qualifier}_one_electron{suffix}"
    kind = "DERIVATIVES" if derivatives else "VALUES"
    guard = f"GENERATIVEQC_GENERATED{qualifier.upper()}_ONE_ELECTRON_{kind}_CUH"
    return namespace, guard


def _emit_support_cuda(
    maximum_boys_order: int = 6,
    *,
    owner: str | None = None,
    derivatives: bool = False,
) -> typing.Any:
    """Wrap the shared Boys evaluator in a consumer-owned primitive preamble."""
    namespace, guard = _emission_symbols(owner, derivatives=derivatives)
    return "\n".join(
        (
            "// Generated by tools/generate_one_electron_kernels.py; do not edit.",
            f"#ifndef {guard}",
            f"#define {guard}",
            "#include <cuda_runtime.h>",
            "#include <cmath>",
            f"namespace {namespace} {{",
            "struct ST { double overlap, kinetic; };",
            "",
            "/** Positive-term series plus downward recurrence avoids cancellation at small T.",
            " * F_m(T) = exp(-T) sum_k (2T)^k / [(2m+1)(2m+3)...(2m+2k+1)].",
            " * The generated bound is explicit in the shared evaluator. */",
            _emit_boys_support(maximum_boys_order),
        )
    )


def _emit_component_index(maximum_angular_momentum: int = 3) -> typing.Any:
    """Map normalized basis expansion powers to the common public AO order."""
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    _, _, _, total_components = _component_layout(maximum)
    radix = maximum + 1
    index = [
        "/** Public Cartesian order, shared by all native basis expansion terms. */",
        "__device__ __forceinline__ unsigned component_index(unsigned x, unsigned y, unsigned z) {",
        f"  if (x > {maximum}U || y > {maximum}U || z > {maximum}U ||",
        f"      x + y + z > {maximum}U) return {total_components}U;",
        f"  switch (x * {radix * radix}U + y * {radix}U + z) {{",
    ]
    for i, component in enumerate(
        c for l in range(maximum + 1) for c in cartesian_components(l)
    ):
        x, y, z = (component.count(axis) for axis in "xyz")
        key = x * radix * radix + y * radix + z
        index.append(f"    case {key}U: return {i}U;")
    index += ["  }", f"  return {total_components}U;", "}"]
    return "\n".join(index)


def emit_one_electron_values_cuda(
    maximum_angular_momentum: int = 3,
    *,
    owner: str | None = None,
) -> typing.Any:
    """Emit S/T and unit-charge V from Recurrence IR in an optional consumer namespace.

    The caller chooses its supported shell bound and applies nuclear charges.
    Distinct owners can link different bounds without sharing inline definitions.
    """
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    namespace, _ = _emission_symbols(owner)
    module = build_one_electron_values_cuda_module(maximum)
    ir_body = emit_recurrence_module_cpp(
        module, device_qualifier="static __device__ __forceinline__"
    )
    return "\n".join(
        [
            _emit_support_cuda(2 * maximum, owner=owner),
            _emit_pair_geometry(),
            _emit_component_index(maximum),
            ir_body,
            _emit_operator_helpers(False, maximum),
            _emit_operator_helpers(True, maximum),
            f"}}  // namespace {namespace}",
            "#endif",
            "",
        ]
    )
