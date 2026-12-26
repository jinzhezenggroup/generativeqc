"""Compiler-owned bounded ECP host quadrature and real s/p/d/f harmonics.

The root iteration and grid traversal are finite compiler schedules. Scalar
recurrences, coordinate transforms and normalization use the common DAG.
The independent CPU ECP oracle deliberately retains its own implementation.
"""

import math
import typing

from .ecp_policy import MAX_CPU_POLAR_POINTS, MAX_CPU_RADIAL_POINTS
from .expr import Graph
from .ir import ECP_MAX_ORBITAL_ANGULAR, ECP_MAX_PROJECTOR_ANGULAR
from .quadrature import legendre_step_roots
from .scalar_c import ScalarCEmitter
from .shell_spec import cartesian_components


def harmonic_roots() -> typing.Any:
    """Real orthonormal harmonics in the existing projector slot order."""
    graph = Graph()
    x, y, z = (graph.variable(a) for a in "xyz")
    return graph, (
        graph.constant(1 / math.sqrt(4 * math.pi)),
        math.sqrt(3 / (4 * math.pi)) * x,
        math.sqrt(3 / (4 * math.pi)) * y,
        math.sqrt(3 / (4 * math.pi)) * z,
        math.sqrt(15 / (4 * math.pi)) * x * y,
        math.sqrt(15 / (4 * math.pi)) * y * z,
        math.sqrt(5 / (16 * math.pi)) * (3 * z * z - 1),
        math.sqrt(15 / (4 * math.pi)) * x * z,
        math.sqrt(15 / (16 * math.pi)) * (x * x - y * y),
        math.sqrt(35 / (32 * math.pi)) * y * (3 * x * x - y * y),
        math.sqrt(105 / (4 * math.pi)) * x * y * z,
        math.sqrt(21 / (32 * math.pi)) * y * (5 * z * z - 1),
        math.sqrt(7 / (16 * math.pi)) * z * (5 * z * z - 3),
        math.sqrt(21 / (32 * math.pi)) * x * (5 * z * z - 1),
        math.sqrt(105 / (16 * math.pi)) * z * (x * x - y * y),
        math.sqrt(35 / (32 * math.pi)) * x * (x * x - 3 * y * y),
    )


def radial_map_roots() -> typing.Any:
    """Map a Legendre abscissa to r=t/(1-t), including dr/dz."""
    graph = Graph()
    z, weight = (graph.variable(a) for a in ("z", "weight"))
    t = (z + 1) / 2
    radius = t / (1 - t)
    return graph, (radius, weight * graph.differentiate(radius, z))


def _assign(graph: typing.Any, roots: typing.Any, targets: typing.Any) -> typing.Any:
    emitter = ScalarCEmitter(graph, {})
    emitter.emit(roots)
    return emitter.lines + [
        f"  {target} = {emitter.reference(root)};"
        for target, root in zip(targets, roots, strict=True)
    ]


def _scalar(
    name: typing.Any, arguments: typing.Any, expression: typing.Any
) -> typing.Any:
    graph = Graph()
    root = expression(*(graph.variable(a) for a in arguments))
    emitter = ScalarCEmitter(graph, {})
    emitter.emit((root,))
    return [
        f"inline double {name}(" + ", ".join(f"double {a}" for a in arguments) + ") {",
        *emitter.lines,
        f"  return {emitter.reference(root)};",
        "}",
    ]


def emit_ecp_grid_cpp(
    max_orbital_angular: int = ECP_MAX_ORBITAL_ANGULAR,
) -> typing.Any:
    """Host-only helpers with bounded raw diagnostics and unchanged root policy."""
    if isinstance(max_orbital_angular, bool) or not isinstance(
        max_orbital_angular, int
    ):
        raise TypeError("ECP grid maximum orbital angular momentum must be an integer")
    if not 0 <= max_orbital_angular <= 6:
        raise ValueError("ECP grid component coefficients support s through i")
    lines = [
        "inline std::array<double, 2> ecp_legendre_step(double k, double z,",
        "    double p, double previous, double dp, double dprevious) {",
        "  std::array<double, 2> out{};",
    ]
    graph, roots = legendre_step_roots()
    lines += _assign(graph, roots, ("out[0]", "out[1]")) + ["  return out;", "}"]
    lines += _scalar(
        "ecp_legendre_weight",
        ("z", "derivative"),
        lambda z, d: 2 / ((1 - z * z) * d * d),
    )
    lines += _scalar(
        "ecp_root_angle",
        ("i", "n"),
        lambda i, n: math.pi * (i + 0.75) / (n + 0.5),
    )
    lines += _scalar("ecp_root_delta", ("p", "derivative"), lambda p, d: p / d)
    lines += _scalar("ecp_root_update", ("z", "delta"), lambda z, d: z - d)
    lines += [
        "inline std::vector<std::array<double, 2>> ecp_legendre(unsigned n) {",
        f'  if (n < 8 || n > {MAX_CPU_RADIAL_POINTS}) throw std::invalid_argument("invalid ECP Legendre order");',
        "  std::vector<std::array<double, 2>> result(n);",
        "  for (unsigned i=0; i<(n+1)/2; ++i) {",
        "    double z = std::cos(ecp_root_angle(i, n)), derivative = 0;",
        "    for (unsigned iteration=0; iteration<64; ++iteration) {",
        "      double p=1, previous=0, dp=0, dprevious=0;",
        "      for (unsigned k=1; k<=n; ++k) {",
        "        const auto next = ecp_legendre_step(k, z, p, previous, dp, dprevious);",
        "        previous=p; p=next[0]; dprevious=dp; dp=next[1];",
        "      }",
        "      derivative=dp;",
        "      const double delta=ecp_root_delta(p, derivative);",
        "      z=ecp_root_update(z, delta);",
        "      if (std::abs(delta)<2e-15) break;",
        '      if (iteration==63) throw std::runtime_error("ECP quadrature root did not converge");',
        "    }",
        "    const double weight=ecp_legendre_weight(z, derivative);",
        "    result[i]={-z, weight}; result[n-i-1]={z, weight};",
        "  }",
        "  return result;",
        "}",
        "inline void ecp_harmonics(double x, double y, double z, double* out) {",
    ]
    graph, roots = harmonic_roots()
    lines += _assign(
        graph, roots, [f"out[{i}]" for i in range((ECP_MAX_PROJECTOR_ANGULAR + 1) ** 2)]
    ) + ["}"]
    lines += [
        "template<class Radial>",
        "inline Radial ecp_radial_node(double z, double weight) {",
        "  Radial out{};",
    ]
    graph, roots = radial_map_roots()
    lines += _assign(graph, roots, ("out.r", "out.weight")) + ["  return out;", "}"]
    # Trigonometric calls lower directly to the host standard library. The DAG
    # consumes their values; no second symbolic trigonometric algebra is added.
    lines += _scalar(
        "ecp_azimuth",
        ("k", "nphi"),
        lambda k, n: 2 * math.pi * k / n,
    )
    lines += [
        "template<class Point>",
        "inline Point ecp_sphere_node(double z, double weight, unsigned k, unsigned nphi) {",
        "  const double phi=ecp_azimuth(k, nphi);",
        "  const double cosine=std::cos(phi), sine=std::sin(phi);",
        "  Point out{};",
    ]
    graph = Graph()
    z, weight, nphi, cosine, sine = (
        graph.variable(a) for a in ("z", "weight", "nphi", "cosine", "sine")
    )
    s = graph.power(1 - z * z, 0.5)
    lines += _assign(
        graph,
        (s * cosine, s * sine, z, weight * 2 * math.pi / nphi),
        ("out.x", "out.y", "out.z", "out.weight"),
    )
    lines += [
        "  ecp_harmonics(out.x, out.y, out.z, out.harmonics);",
        "  return out;",
        "}",
        "template<class Radial, class Point>",
        "inline void ecp_make_grid(unsigned radial, unsigned angular,",
        "    std::vector<Radial>& radii, std::vector<Point>& sphere) {",
        f"  if (radial<16 || radial>{MAX_CPU_RADIAL_POINTS} || angular<8 || angular>{MAX_CPU_POLAR_POINTS})",
        '    throw std::invalid_argument("invalid ECP quadrature grid");',
        "  const auto radial_nodes = ecp_legendre(radial);",
        "  radii.reserve(radii.size() + radial_nodes.size());",
        "  for (const auto& tw: radial_nodes)",
        "    radii.push_back(ecp_radial_node<Radial>(tw[0], tw[1]));",
        "  const unsigned nphi=2*angular;",
        "  const auto polar_nodes = ecp_legendre(angular);",
        "  sphere.reserve(sphere.size() + polar_nodes.size() * nphi);",
        "  const double inv_nphi = 1.0 / static_cast<double>(nphi);",
        f"  const double dphi = {float(2 * math.pi).hex()} * inv_nphi;",
        "  for (const auto& zw: polar_nodes) {",
        "    // Hoist ring-invariant sin(theta) and azimuthal weight out of the k loop.",
        "    const double z_val = zw[0];",
        "    const double sin_theta = std::sqrt(1.0 - z_val * z_val);",
        "    const double point_weight = zw[1] * dphi;",
        "    for (unsigned k=0; k<nphi; ++k) {",
        "      const double phi = dphi * static_cast<double>(k);",
        "      Point out{};",
        "      out.x = sin_theta * std::cos(phi);",
        "      out.y = sin_theta * std::sin(phi);",
        "      out.z = z_val;",
        "      out.weight = point_weight;",
        "      ecp_harmonics(out.x, out.y, out.z, out.harmonics);",
        "      sphere.push_back(out);",
        "    }",
        "  }",
        "}",
        "inline double ecp_component_coefficient(unsigned x, unsigned y, unsigned z, double coefficient) {",
        f"  if (x <= {max_orbital_angular}U && y <= {max_orbital_angular}U && z <= {max_orbital_angular}U) {{",
        "    switch ((x << 6) | (y << 3) | z) {",
    ]
    for angular in range(max_orbital_angular + 1):
        for component in cartesian_components(angular):
            powers = tuple(component.count(a) for a in "xyz")
            denominator = math.prod(math.prod(range(1, 2 * p, 2)) for p in powers)
            graph = Graph()
            coefficient = graph.variable("coefficient")
            root = coefficient * (1 / math.sqrt(denominator))
            emitter = ScalarCEmitter(graph, {})
            emitter.emit((root,))
            x, y, z = powers
            key = (x << 6) | (y << 3) | z
            lines += [
                f"      case {key}U: {{",
                *("    " + line for line in emitter.lines),
                f"        return {emitter.reference(root)};",
                "      }",
            ]
    labels = "/".join("spdfghi"[: max_orbital_angular + 1])
    lines += [
        "      default: break;",
        "    }",
        "  }",
        f'  throw std::invalid_argument("ECP component exceeds validated {labels} domain");',
        "}",
    ]
    return lines
