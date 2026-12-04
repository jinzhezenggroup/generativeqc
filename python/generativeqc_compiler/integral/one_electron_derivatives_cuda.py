"""CUDA scalar lowering of shared S/T/V first-derivative DAG roots."""

import typing
from itertools import product

from .ir_serialization import integral_to_payload
from .one_electron_cuda import (
    _component_layout,
    _emission_symbols,
    _emit_component_index,
    _emit_pair_geometry,
    _emit_support_cuda,
    _pair_geometry_inventory,
    _shell_index_expression,
    _validate_maximum_angular_momentum,
)
from .one_electron_cuda_recurrence import build_one_electron_derivatives_cuda_module
from .one_electron_derivatives import build_one_electron_derivative_ir
from .recurrence_cpp import emit_recurrence_module_cpp
from .recurrence_ir import tetrahedral_count
from .shell_spec import cartesian_components


def one_electron_derivative_inventory(
    maximum_angular_momentum: int = 3,
) -> typing.Any:
    """Record mathematical center/sign/layout contracts before runtime scheduling."""
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    return {
        "schema": "generativeqc.one_electron_derivatives",
        "version": 1,
        "precision": "fp64",
        "programs": [
            integral_to_payload(
                build_one_electron_derivative_ir(family, angular, weighted=weighted)
            )
            for family in ("overlap", "kinetic", "nuclear_attraction")
            for angular in product(range(maximum + 1), repeat=2)
            for weighted in (False, True)
        ],
    }


def _emit_axis_permutations(maximum_angular_momentum: int = 3) -> typing.Any:
    """Exploit Cartesian-axis covariance without widening the public AO family.

    Every primitive operator is a scalar under an x/y or x/z coordinate swap.
    Swapping both Gaussian powers and all A/B/C positions turns its requested
    derivative into the emitted x derivative. Radial/component normalization is
    invariant under these permutations.
    """
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    _, _, _, total_components = _component_layout(maximum)
    components = tuple(c for l in range(maximum + 1) for c in cartesian_components(l))
    lines = [
        "__device__ __forceinline__ unsigned permute_component(unsigned index, unsigned axis) {",
        "  if (axis == 0) return index;",
        "  switch (index) {",
    ]
    for index, component in enumerate(components):
        choices = []
        for axis in (1, 2):
            powers = [component.count(a) for a in "xyz"]
            powers[0], powers[axis] = powers[axis], powers[0]
            transformed = "".join(a * n for a, n in zip("xyz", powers, strict=True))
            choices.append(components.index(transformed))
        lines.append(
            f"    case {index}U: return axis == 1 ? {choices[0]}U : {choices[1]}U;"
        )
    lines += [
        "  }",
        f"  return {total_components}U;",
        "}",
        "__device__ __forceinline__ PairGeometry permute_pair(const PairGeometry& pair, unsigned axis) {",
        "  PairGeometry result = pair;",
    ]
    _, fields = _pair_geometry_inventory()
    axis_fields = {field[:-2] for field in fields if field.endswith(("_x", "_y", "_z"))}
    for prefix in axis_fields:
        if not all(f"{prefix}_{axis}" in fields for axis in "xyz"):
            raise ValueError(f"incomplete Cartesian geometry field: {prefix}")
    for axis, name in ((1, "y"), (2, "z")):
        lines.append(f"  if (axis == {axis}) {{")
        for center in sorted(axis_fields):
            lines += [
                f"    result.{center}_x = pair.{center}_{name};",
                f"    result.{center}_{name} = pair.{center}_x;",
            ]
        lines.append("  }")
    lines += ["  return result;", "}"]
    return "\n".join(lines)


def _emit_gradient_shell_helper(attraction: bool, angular: tuple[int, int]) -> str:
    """Emit one compact x-axis derivative helper backed by Recurrence IR."""
    a, b = angular
    counts, offsets, _, _ = _component_layout(max(a, b))
    count_a, count_b = counts[a], counts[b]
    off_a, off_b = offsets[a], offsets[b]
    name = "attraction_gradient" if attraction else "overlap_kinetic_gradient"
    name += f"_x_{a}{b}"
    arguments = "const PairGeometry& pair, unsigned component"
    if attraction:
        arguments += ", double c_x, double c_y, double c_z, const double* boys"
    lines = [
        f"static __device__ __noinline__ GradientAxis {name}({arguments}) {{",
        f"  if (component >= {count_a * count_b}U) return {{NAN, NAN}};",
        f"  const unsigned c_a = {off_a}U + component / {count_b}U;",
        f"  const unsigned c_b = {off_b}U + component % {count_b}U;",
        "  const double pa[3]{pair.pa_x, pair.pa_y, pair.pa_z};",
        "  const double pb[3]{pair.pb_x, pair.pb_y, pair.pb_z};",
        "  double grad[2];",
    ]
    if attraction:
        tet_slots = tetrahedral_count(a + b + 1)
        lines += [
            "  // Subtract absolute centers before adding the relative product shift",
            "  // to preserve precision under a large common origin.",
            "  const double pc_x = (pair.a_x - c_x) + pair.pa_x;",
            "  const double pc_y = (pair.a_y - c_y) + pair.pa_y;",
            "  const double pc_z = (pair.a_z - c_z) + pair.pa_z;",
            f"  double r0[{tet_slots}];",
            "  const double v_scale = -detail::kTwoPi * pair.inverse_p * pair.decay;",
            "  detail::eval_v_grad_x_pair(c_a, c_b, pair.alpha, pair.beta, pair.p,",
            "      0.5 * pair.inverse_p, v_scale, pc_x, pc_y, pc_z, pa, pb, boys, r0, grad);",
        ]
    else:
        lines += [
            "  detail::eval_st_grad_x_pair(c_a, c_b, pair.alpha, pair.beta,",
            "      0.5 * pair.inverse_p, pair.overlap_scale, pa, pb, grad);",
        ]
    lines += ["  return {grad[0], grad[1]};", "}"]
    return "\n".join(lines)


def _emit_gradient_helpers(
    attraction: typing.Any, maximum_angular_momentum: int = 3
) -> typing.Any:
    """Emit x-axis Recurrence IR helpers and reuse them for y/z via permutations."""
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    counts, offsets, limits, total_components = _component_layout(maximum)
    shell_count = maximum + 1
    maximum_boys_order = 2 * maximum + 1
    name = "attraction_gradient" if attraction else "overlap_kinetic_gradient"
    lines = [
        _emit_gradient_shell_helper(bool(attraction), (first, second))
        for first, second in product(range(maximum + 1), repeat=2)
    ]
    external = (
        ", double c_x, double c_y, double c_z, const double* boys" if attraction else ""
    )
    lines += [
        f"__device__ __forceinline__ GradientAxis {name}_x(",
        "    const PairGeometry& pair, unsigned first, unsigned second"
        + external
        + ") {",
        f"  if (first >= {total_components} || second >= {total_components}) return {{NAN,NAN}};",
        "  const unsigned a = " + _shell_index_expression("first", limits) + ";",
        "  const unsigned b = " + _shell_index_expression("second", limits) + ";",
        "  const unsigned offsets[] = {" + ",".join(map(str, offsets)) + "};",
        "  const unsigned counts[] = {" + ",".join(map(str, counts)) + "};",
        "  const unsigned component = (first-offsets[a])*counts[b]+second-offsets[b];",
        f"  switch (a*{shell_count}U+b) {{",
    ]
    for a, b in product(range(maximum + 1), repeat=2):
        args = "pair, component" + (", c_x, c_y, c_z, boys" if attraction else "")
        lines.append(
            f"    case {a * shell_count + b}U: return {name}_x_{a}{b}({args});"
        )
    lines += [
        "  }",
        "  return {NAN,NAN};",
        "}",
        f"__device__ __forceinline__ GradientPair {name}(",
        "    const PairGeometry& pair, unsigned first, unsigned second"
        + (", double c_x, double c_y, double c_z" if attraction else "")
        + ") {",
        f"  if (first >= {total_components} || second >= {total_components}) return invalid_gradient();",
        "  GradientPair result{};",
    ]
    if attraction:
        lines += [
            "  const unsigned a_ord = "
            + _shell_index_expression("first", limits)
            + ";",
            "  const unsigned b_ord = "
            + _shell_index_expression("second", limits)
            + ";",
            "  // Subtract absolute centers before adding the relative product shift",
            "  // to preserve precision under a large common origin.",
            "  const double pc_x = (pair.a_x - c_x) + pair.pa_x;",
            "  const double pc_y = (pair.a_y - c_y) + pair.pa_y;",
            "  const double pc_z = (pair.a_z - c_z) + pair.pa_z;",
            "  const double boys_arg = pair.p * (pc_x * pc_x + pc_y * pc_y + pc_z * pc_z);",
            f"  double boys[{maximum_boys_order + 1}];",
            "  switch (a_ord + b_ord + 1U) {",
        ]
        for order in range(1, maximum_boys_order + 1):
            lines.append(
                f"    case {order}U: boys_values<{order}>(boys_arg, boys); break;"
            )
        lines += ["  }"]
    lines += [
        "  for (unsigned axis=0; axis<3; ++axis) {",
        "    const auto rotated = permute_pair(pair,axis);",
        "    const auto a = permute_component(first,axis), b = permute_component(second,axis);",
    ]
    args = "rotated, a, b"
    if attraction:
        args += ", axis==0 ? c_x : axis==1 ? c_y : c_z, axis==1 ? c_x : c_y, axis==2 ? c_x : c_z, boys"
    lines += [
        f"    const auto value = {name}_x({args});",
        "    result.first[axis]=value.first; result.second[axis]=value.second;",
        "  }",
        "  return result;",
        "}",
    ]
    return "\n".join(lines)


def _emit_native_derivative_binding(maximum: int, namespace: str) -> str:
    """Bind native traversal to typed scalar helpers owned by the compiler."""
    owner = "::" + namespace
    return f"""struct Program {{
  static constexpr unsigned maximum_angular_momentum = {maximum};
  using Geometry = PairGeometry;
  __device__ __forceinline__ static Geometry make_pair(double a, double b,
      double ax, double ay, double az, double bx, double by, double bz) {{
    return {owner}::make_pair(a, b, ax, ay, az, bx, by, bz);
  }}
  __device__ __forceinline__ static unsigned component_index(unsigned x, unsigned y, unsigned z) {{
    return {owner}::component_index(x, y, z);
  }}
  __device__ __forceinline__ static auto overlap_kinetic_gradient(const Geometry& pair,
      unsigned first, unsigned second) {{
    return {owner}::overlap_kinetic_gradient(pair, first, second);
  }}
  __device__ __forceinline__ static auto attraction_gradient(const Geometry& pair,
      unsigned first, unsigned second, double x, double y, double z) {{
    return {owner}::attraction_gradient(pair, first, second, x, y, z);
  }}
}};
"""


def emit_one_electron_derivatives_cuda(
    maximum_angular_momentum: int = 3,
    *,
    owner: str | None = None,
) -> typing.Any:
    """Emit gradients from Recurrence IR in an optional consumer namespace.

    Use distinct owners when linking specializations with different shell bounds.
    The bound and owner are emission choices, not changes to mathematical IR.
    """
    maximum = _validate_maximum_angular_momentum(maximum_angular_momentum)
    namespace, _ = _emission_symbols(owner, derivatives=True)
    prefix = _emit_support_cuda(2 * maximum + 1, owner=owner, derivatives=True)
    module = build_one_electron_derivatives_cuda_module(maximum)
    ir_body = emit_recurrence_module_cpp(
        module, device_qualifier="static __device__ __forceinline__"
    )
    # NVCC 12.9 cicc on sm_120 (Blackwell) miscompiles local-memory aliasing
    # when both fill_hermite_row and fill_coulomb_r0_tet force-inline into
    # eval_v_grad_x_pair (reproducible at -O2/-O3 even with -Xptxas=-O0, while
    # -O0 and -arch=sm_89 match reference). Keeping fill_coulomb_r0_tet
    # __noinline__ prevents the miscompilation and shrinks sm_120 PTX by ~3x.
    ir_body = ir_body.replace(
        "static __device__ __forceinline__ void fill_coulomb_r0_tet(",
        "static __device__ __noinline__ void fill_coulomb_r0_tet(",
    )
    return "\n".join(
        [
            prefix,
            "struct GradientPair { double first[3], second[3]; };",
            "struct GradientAxis { double first, second; };",
            "__device__ __forceinline__ GradientPair invalid_gradient() { const double n = NAN; return {{n,n,n},{n,n,n}}; }",
            _emit_pair_geometry(),
            _emit_component_index(maximum),
            _emit_axis_permutations(maximum),
            ir_body,
            _emit_gradient_helpers(False, maximum),
            _emit_gradient_helpers(True, maximum),
            _emit_native_derivative_binding(maximum, namespace),
            f"}}  // namespace {namespace}",
            "#endif",
            "",
        ]
    )
