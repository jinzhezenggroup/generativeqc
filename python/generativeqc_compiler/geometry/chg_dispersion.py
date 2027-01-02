"""Compiler-owned Chai--Head-Gordon (CHG / ωB97X-D) dispersion math, AD, and CUDA kernels.

Original ωB97X-D (Chai & Head-Gordon, Phys. Chem. Chem. Phys. 10, 6615 (2008))
uses Grimme's D2 element radii and C6 table (J. Comput. Chem. 27, 1787 (2006),
H--Xe) with the damped two-body potential

    E_ij(r) = -C6_ij / r^6 / (1 + 6 * (R0_ij / r)^12)

where R0_ij = 1.1 * (R_i + R_j) in Bohr and C6_ij = sqrt(C6_i * C6_j) in atomic
units. The compiler owns the scalar equation, automatic differentiation for the
Cartesian scatter factor (dE/dr)/r, parameter tables, and CUDA pair/reduction
kernels; native runtime code retains only bounded stream/buffer management.
"""

from __future__ import annotations

from functools import cache

from generativeqc_compiler.integral.expr import Expr, Graph
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

# Pinned Grimme D2 radii in Angstrom (slot 0 unused; H=1 .. Xe=54).
CHG_RADII_ANGSTROM: tuple[float, ...] = (
    0.00,
    0.91,
    0.92,
    0.75,
    1.28,
    1.35,
    1.32,
    1.27,
    1.22,
    1.17,
    1.13,
    1.04,
    1.24,
    1.49,
    1.56,
    1.55,
    1.53,
    1.49,
    1.45,
    1.35,
    1.34,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.42,
    1.50,
    1.57,
    1.60,
    1.61,
    1.59,
    1.57,
    1.48,
    1.46,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.49,
    1.52,
    1.64,
    1.71,
    1.72,
    1.72,
    1.71,
)

# Pinned Grimme D2 C6 parameters in J nm^6 / mol (slot 0 unused; H=1 .. Xe=54).
CHG_C6_SI: tuple[float, ...] = (
    0.00,
    0.14,
    0.08,
    1.61,
    1.61,
    3.13,
    1.75,
    1.23,
    0.70,
    0.75,
    0.63,
    5.71,
    5.71,
    10.79,
    9.23,
    7.84,
    5.57,
    5.07,
    4.61,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    10.80,
    16.99,
    17.10,
    16.37,
    12.64,
    12.47,
    12.01,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    24.67,
    37.32,
    38.71,
    38.44,
    31.74,
    31.50,
    29.99,
)

# Exact unit conversion factors matching the historical ωB97X-D CHG contract.
CHG_SCALED_RADIUS_TO_BOHR: float = 1.1 * 1.889725989
CHG_C6_TO_ATOMIC_UNITS: float = 17.3452526988733


@cache
def chg_pair_branch_program(
    short_range: bool,
) -> tuple[Graph, tuple[str, ...], tuple[Expr, Expr]]:
    """Return Graph, variable names, and (energy, (dE/dr)/r) for one distance regime.

    Both branches parameterize the potential in a dimensionless ratio ``u`` in
    ``(0, 1]`` and ``inv_radius2 = 1 / radius^2`` so no high power of ``r`` or
    ``1/r`` can overflow or underflow:

    - Short range (``distance <= radius``, ``u = distance / radius``):
      ``E(u) = -c6_au * inv_radius2^3 * u^6 / (u^12 + 6)``,
      ``(dE/dr)/r = (dE/du) * inv_radius2 / u``.
    - Long range (``distance > radius``, ``u = radius / distance``):
      ``E(u) = -c6_au * inv_radius2^3 * u^6 / (1 + 6 * u^12)``,
      ``(dE/dr)/r = -(dE/du) * inv_radius2 * u^3``.

    ``Graph.differentiate`` owns the radial differentiation in both regimes.
    """
    graph = Graph()
    names = ("ratio", "inv_radius2", "c6_au")
    ratio, inv_radius2, c6_au = (graph.variable(name) for name in names)
    sixth = ratio.pow(6)
    denom = (sixth * sixth + 6) if short_range else (1 + 6 * sixth * sixth)
    energy = -c6_au * inv_radius2.pow(3) * sixth / denom
    d_energy_d_ratio = graph.differentiate(energy, ratio)
    if short_range:
        radial_scatter = d_energy_d_ratio * inv_radius2 / ratio
    else:
        radial_scatter = -d_energy_d_ratio * inv_radius2 * ratio.pow(3)
    return graph, names, (energy, radial_scatter)


@cache
def chg_pair_branch_second_program(
    short_range: bool,
) -> tuple[Graph, tuple[str, ...], tuple[Expr, Expr, Expr]]:
    """Return Graph, variable names, and (energy, g(r), h(r)) for one distance regime.

    For a central potential ``E(r)`` with ``g(r) = (dE/dr)/r`` and Cartesian
    Hessian-vector product ``H_vv d = g(r) d + h(r) (v . d) v``, the radial
    curvature scatter factor ``h(r) = (dg/dr)/r`` is obtained by a second
    symbolic ``Graph.differentiate`` call in the bounded ratio ``u`` in ``(0, 1]``:

    - Short range (``u = r / R0``): ``h(r) = (dg/du) * inv_radius2 / u``.
    - Long range (``u = R0 / r``): ``h(r) = -(dg/du) * inv_radius2 * u^3``.
    """
    graph = Graph()
    names = ("ratio", "inv_radius2", "c6_au")
    ratio, inv_radius2, c6_au = (graph.variable(name) for name in names)
    sixth = ratio.pow(6)
    denom = (sixth * sixth + 6) if short_range else (1 + 6 * sixth * sixth)
    energy = -c6_au * inv_radius2.pow(3) * sixth / denom
    d_energy_d_ratio = graph.differentiate(energy, ratio)
    if short_range:
        radial_scatter = d_energy_d_ratio * inv_radius2 / ratio
        d_scatter_d_ratio = graph.differentiate(radial_scatter, ratio)
        radial_curvature = d_scatter_d_ratio * inv_radius2 / ratio
    else:
        radial_scatter = -d_energy_d_ratio * inv_radius2 * ratio.pow(3)
        d_scatter_d_ratio = graph.differentiate(radial_scatter, ratio)
        radial_curvature = -d_scatter_d_ratio * inv_radius2 * ratio.pow(3)
    return graph, names, (energy, radial_scatter, radial_curvature)


def _lower_and_emit_scalar(
    graph: Graph, names: tuple[str, ...], selected: tuple[Expr, ...]
) -> list[str]:
    negative_power_replacements = {}
    for identifier in graph.topological_order(selected):
        node = graph.nodes[identifier]
        payload = node.payload
        if (
            node.operation == "power"
            and isinstance(payload, (int, float))
            and not isinstance(payload, bool)
            and payload in (-1, -2, -3, -4, -5, -6, -7, -8)
        ):
            negative_power_replacements[Expr(graph, identifier)] = (
                1 / Expr(graph, node.arguments[0])
            ).pow(-float(payload))
    selected = graph.replace_subexpressions(
        selected,
        negative_power_replacements,
    )
    emission_graph, selected = graph.lower_rational_powers(
        selected, maximum_absolute_power=12
    )
    emitter = ScalarCEmitter(
        emission_graph,
        dict(zip(names, names, strict=True)),
    )
    emitter.emit(selected)
    return [
        *emitter.lines,
        *(
            f"    output[{index}] = {emitter.reference(root)};"
            for index, root in enumerate(selected)
        ),
    ]


def _emit_branch_function(fn_name: str, short_range: bool) -> list[str]:
    graph, names, roots = chg_pair_branch_program(short_range)
    lines = [
        "template <bool NeedDerivative = true>",
        f"GENERATIVEQC_CHG_HD inline void {fn_name}("
        + ", ".join(f"double {name}" for name in names)
        + ", double* output) noexcept {",
    ]
    for derivative in (False, True):
        selected = roots if derivative else roots[:1]
        lines.extend(
            [
                "  if constexpr (NeedDerivative) {"
                if derivative
                else "  if constexpr (!NeedDerivative) {",
                *_lower_and_emit_scalar(graph, names, selected),
                "  }",
            ]
        )
    lines.append("}")
    return lines


def _emit_second_branch_function(fn_name: str, short_range: bool) -> list[str]:
    graph, names, roots = chg_pair_branch_second_program(short_range)
    lines = [
        f"GENERATIVEQC_CHG_HD inline void {fn_name}("
        + ", ".join(f"double {name}" for name in names)
        + ", double* output) noexcept {",
        *_lower_and_emit_scalar(graph, names, roots),
        "}",
    ]
    return lines


def _format_table(values: tuple[float, ...]) -> str:
    return ", ".join(repr(float(v)) for v in values)


def emit_chg_dispersion_header() -> str:
    """Emit shared CPU/CUDA CHG dispersion tables, compiler-AD pair evaluator, and CUDA kernels."""
    assert len(CHG_RADII_ANGSTROM) == len(CHG_C6_SI)
    table_len = len(CHG_RADII_ANGSTROM)
    lines = [
        "// Generated by tools/codegen.py chg_dispersion; do not edit.",
        "#pragma once",
        "#include <array>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#if defined(__CUDACC__)",
        "#define GENERATIVEQC_CHG_HD __host__ __device__",
        "#else",
        "#define GENERATIVEQC_CHG_HD",
        "#endif",
        "namespace generativeqc::generated::dispersion::chg {",
        f"inline constexpr std::size_t kElementTableSize = {table_len};",
        f"inline constexpr double kScaledRadiusToBohr = {CHG_SCALED_RADIUS_TO_BOHR!r};",
        f"inline constexpr double kC6ToAtomicUnits = {CHG_C6_TO_ATOMIC_UNITS!r};",
        f"inline constexpr std::array<double, {table_len}> kRadii{{{_format_table(CHG_RADII_ANGSTROM)}}};",
        f"inline constexpr std::array<double, {table_len}> kC6{{{_format_table(CHG_C6_SI)}}};",
        "GENERATIVEQC_CHG_HD inline bool supports(int atomic_number) noexcept {",
        f"  return atomic_number > 0 && static_cast<std::size_t>(atomic_number) < {table_len};",
        "}",
        *_emit_branch_function("pair_short_range", True),
        *_emit_branch_function("pair_long_range", False),
        *_emit_second_branch_function("pair_second_short_range", True),
        *_emit_second_branch_function("pair_second_long_range", False),
        "template <bool NeedDerivative = true>",
        "GENERATIVEQC_CHG_HD inline void pair_from_tables(",
        "    int first, int second, double distance, const double* radii, const double* c6,",
        "    double* output) noexcept {",
        "  const double radius = kScaledRadiusToBohr * (radii[first] + radii[second]);",
        "  const double inv_radius2 = 1.0 / (radius * radius);",
        "  const double c6_au = kC6ToAtomicUnits * sqrt(c6[first] * c6[second]);",
        "  if (distance <= radius) {",
        "    pair_short_range<NeedDerivative>(distance / radius, inv_radius2, c6_au, output);",
        "  } else {",
        "    pair_long_range<NeedDerivative>(radius / distance, inv_radius2, c6_au, output);",
        "  }",
        "}",
        "template <bool NeedDerivative = true>",
        "inline void pair(int first, int second, double distance, double* output) noexcept {",
        "  pair_from_tables<NeedDerivative>(first, second, distance, kRadii.data(), kC6.data(), output);",
        "}",
        "GENERATIVEQC_CHG_HD inline void pair_second_from_tables(",
        "    int first, int second, double distance, const double* radii, const double* c6,",
        "    double* output) noexcept {",
        "  const double radius = kScaledRadiusToBohr * (radii[first] + radii[second]);",
        "  const double inv_radius2 = 1.0 / (radius * radius);",
        "  const double c6_au = kC6ToAtomicUnits * sqrt(c6[first] * c6[second]);",
        "  if (distance <= radius) {",
        "    pair_second_short_range(distance / radius, inv_radius2, c6_au, output);",
        "  } else {",
        "    pair_second_long_range(radius / distance, inv_radius2, c6_au, output);",
        "  }",
        "}",
        "inline void pair_second(int first, int second, double distance, double* output) noexcept {",
        "  pair_second_from_tables(first, second, distance, kRadii.data(), kC6.data(), output);",
        "}",
        "GENERATIVEQC_CHG_HD inline void pair_hvp_from_tables(",
        "    int first, int second, double distance, const double* separation,",
        "    const double* motion, const double* radii, const double* c6,",
        "    double* action) noexcept {",
        "  double out[3];",
        "  pair_second_from_tables(first, second, distance, radii, c6, out);",
        "  const double vdotd = separation[0] * motion[0] + separation[1] * motion[1] +",
        "                       separation[2] * motion[2];",
        "  action[0] = out[1] * motion[0] + out[2] * vdotd * separation[0];",
        "  action[1] = out[1] * motion[1] + out[2] * vdotd * separation[1];",
        "  action[2] = out[1] * motion[2] + out[2] * vdotd * separation[2];",
        "}",
        "inline void pair_hvp(int first, int second, double distance, const double* separation,",
        "                     const double* motion, double* action) noexcept {",
        "  pair_hvp_from_tables(first, second, distance, separation, motion, kRadii.data(),",
        "                       kC6.data(), action);",
        "}",
        "#if defined(__CUDACC__)",
        "// Compiler-generated CUDA kernels for CHG two-body dispersion.",
        "// Each thread owns one atom and visits every neighbor with canonical pair",
        "// orientation so both directed legs agree without floating-point atomics.",
        "static __global__ void chg_pairs_kernel(",
        "    int n, const std::int32_t* z, const double* xyz,",
        "    const double* radii, const double* c6, bool derivative,",
        "    double* energies, double* gradients, int* statuses) {",
        "  const int i = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (i >= n) return;",
        "  double energy = 0.0;",
        "  double grad[3] = {0.0, 0.0, 0.0};",
        "  int status = 0;",
        "  const int zi = z[i];",
        "  if (!supports(zi)) {",
        "    energies[i] = 0.0;",
        "    if (derivative) {",
        "      gradients[3 * i + 0] = 0.0;",
        "      gradients[3 * i + 1] = 0.0;",
        "      gradients[3 * i + 2] = 0.0;",
        "    }",
        "    statuses[i] = 2;",
        "    return;",
        "  }",
        "  for (int j = 0; j < n; ++j) {",
        "    if (i == j) continue;",
        "    const int zj = z[j];",
        "    if (!supports(zj)) {",
        "      status = 2;",
        "      break;",
        "    }",
        "    const int high = i > j ? i : j;",
        "    const int low = i > j ? j : i;",
        "    const double dx = xyz[3 * high + 0] - xyz[3 * low + 0];",
        "    const double dy = xyz[3 * high + 1] - xyz[3 * low + 1];",
        "    const double dz = xyz[3 * high + 2] - xyz[3 * low + 2];",
        "    const double r2 = dx * dx + dy * dy + dz * dz;",
        "    if (!(r2 > 0.0) || !isfinite(r2)) {",
        "      status = 1;",
        "      break;",
        "    }",
        "    const double r = sqrt(r2);",
        "    if (!isfinite(r) || r <= 0.0) {",
        "      status = 1;",
        "      break;",
        "    }",
        "    if (derivative) {",
        "      double out[2];",
        "      pair_from_tables<true>(z[high], z[low], r, radii, c6, out);",
        "      energy += 0.5 * out[0];",
        "      const double sign = i == high ? 1.0 : -1.0;",
        "      const double scatter = sign * out[1];",
        "      grad[0] += scatter * dx;",
        "      grad[1] += scatter * dy;",
        "      grad[2] += scatter * dz;",
        "    } else {",
        "      double out[1];",
        "      pair_from_tables<false>(z[high], z[low], r, radii, c6, out);",
        "      energy += 0.5 * out[0];",
        "    }",
        "  }",
        "  if (!isfinite(energy)) status = 3;",
        "  energies[i] = energy;",
        "  if (derivative) {",
        "    if (!isfinite(grad[0]) || !isfinite(grad[1]) || !isfinite(grad[2])) status = 3;",
        "    gradients[3 * i + 0] = grad[0];",
        "    gradients[3 * i + 1] = grad[1];",
        "    gradients[3 * i + 2] = grad[2];",
        "  }",
        "  statuses[i] = status;",
        "}",
        "static __global__ void chg_hessian_action_kernel(",
        "    int n, const std::int32_t* z, const double* xyz, const double* direction,",
        "    const double* radii, const double* c6, double* output, int* statuses) {",
        "  const int i = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (i >= n) return;",
        "  double action[3] = {0.0, 0.0, 0.0};",
        "  int status = 0;",
        "  const int zi = z[i];",
        "  if (!supports(zi)) {",
        "    output[3 * i + 0] = 0.0;",
        "    output[3 * i + 1] = 0.0;",
        "    output[3 * i + 2] = 0.0;",
        "    statuses[i] = 2;",
        "    return;",
        "  }",
        "  for (int j = 0; j < n; ++j) {",
        "    if (i == j) continue;",
        "    const int zj = z[j];",
        "    if (!supports(zj)) {",
        "      status = 2;",
        "      break;",
        "    }",
        "    const int high = i > j ? i : j;",
        "    const int low = i > j ? j : i;",
        "    const double separation[3] = {",
        "        xyz[3 * high + 0] - xyz[3 * low + 0],",
        "        xyz[3 * high + 1] - xyz[3 * low + 1],",
        "        xyz[3 * high + 2] - xyz[3 * low + 2],",
        "    };",
        "    const double motion[3] = {",
        "        direction[3 * high + 0] - direction[3 * low + 0],",
        "        direction[3 * high + 1] - direction[3 * low + 1],",
        "        direction[3 * high + 2] - direction[3 * low + 2],",
        "    };",
        "    const double r2 = separation[0] * separation[0] +",
        "                      separation[1] * separation[1] +",
        "                      separation[2] * separation[2];",
        "    if (!(r2 > 0.0) || !isfinite(r2)) {",
        "      status = 1;",
        "      break;",
        "    }",
        "    const double r = sqrt(r2);",
        "    if (!isfinite(r) || r <= 0.0) {",
        "      status = 1;",
        "      break;",
        "    }",
        "    double pair_action[3];",
        "    pair_hvp_from_tables(z[high], z[low], r, separation, motion, radii, c6, pair_action);",
        "    const double sign = i == high ? 1.0 : -1.0;",
        "    action[0] += sign * pair_action[0];",
        "    action[1] += sign * pair_action[1];",
        "    action[2] += sign * pair_action[2];",
        "  }",
        "  if (!isfinite(action[0]) || !isfinite(action[1]) || !isfinite(action[2])) status = 3;",
        "  output[3 * i + 0] = action[0];",
        "  output[3 * i + 1] = action[1];",
        "  output[3 * i + 2] = action[2];",
        "  statuses[i] = status;",
        "}",
        "static __global__ void chg_reduce_kernel(int n, double* energies, int* statuses) {",
        "  double total = 0.0;",
        "  int status = 0;",
        "  for (int i = 0; i < n; ++i) {",
        "    if (energies) total += energies[i];",
        "    if (statuses[i] != 0 && status == 0) status = statuses[i];",
        "  }",
        "  if (energies && !isfinite(total)) status = 3;",
        "  if (n > 0) {",
        "    if (energies) energies[0] = total;",
        "    statuses[0] = status;",
        "  }",
        "}",
        "#endif",
        "}  // namespace generativeqc::generated::dispersion::chg",
        "#undef GENERATIVEQC_CHG_HD",
        "",
    ]
    return "\n".join(lines)
