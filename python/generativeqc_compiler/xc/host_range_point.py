"""Lower host range variational points from their semilocal functional."""

from __future__ import annotations

from typing import TYPE_CHECKING

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .expression_dispatch import build_energy_expression
from .libxc_bulk import build_named_direct_program
from .stationary_continuation import smooth_activation, smooth_floor

if TYPE_CHECKING:
    from .spec import FunctionalSpec

DOMAIN = "libxc-7.0/range-host-variational-v1"
DOMAIN_VERSION = 0x49545901


def emit_point(spec: FunctionalSpec, code: int, *, direct_libxc: bool) -> str:
    """Differentiate the continued energy in original Cartesian spin coordinates."""
    if direct_libxc:
        ((component, weight),) = spec.components
        if weight != 1:
            raise ValueError("direct Libxc point requires one unit-weight component")
        program = build_named_direct_program(component)
        if program.features != spec.features[: len(program.features)]:
            raise ValueError("direct Libxc point has incompatible feature coordinates")
        graph, raw_energy = program.graph, program.energy
        variables = tuple(graph.variable(name) for name in spec.features)
        source_identity = program.identity
    else:
        graph, raw_energy, variables = build_energy_expression(spec)
        source_identity = spec.identity
    names = ("ra", "rb", "ax", "ay", "az", "bx", "by", "bz")
    ra, rb, ax, ay, az, bx, by, bz = physical = tuple(
        graph.variable(f"host_{name}") for name in names
    )
    total = ra + rb
    cutoff = 1.0e-18
    density_limit = graph.approximate_constant(cutoff) + total / (1 << 45)
    wa, wb = (smooth_floor(rho, density_limit) for rho in (ra, rb))
    sa = graph.sum(axis.pow(2) for axis in (ax, ay, az))
    sb = graph.sum(axis.pow(2) for axis in (bx, by, bz))
    cross = graph.sum(
        first * second for first, second in ((ax, bx), (ay, by), (az, bz))
    )
    # B88's sqrt(sigma)*asinh(sqrt(sigma)) is analytic at zero. This small
    # smooth inner coordinate avoids singular intermediate derivative factors.
    grad_limit = graph.approximate_constant(1.0e-35)
    transport = (
        wa,
        wb,
        smooth_floor(sa, grad_limit),
        cross,
        smooth_floor(sb, grad_limit),
        graph.constant(0),
        graph.constant(0),
    )
    (energy,) = graph.replace_subexpressions(
        (raw_energy,), dict(zip(variables, transport, strict=True))
    )
    energy = smooth_activation(total, cutoff, energy * total / (wa + wb))
    roots = (energy, *(graph.differentiate(energy, value) for value in physical))
    graph, roots = graph.lower_small_integer_powers(roots)
    bindings = dict(
        zip(
            (f"host_{name}" for name in names),
            (
                "rho[0]",
                "rho[1]",
                *(f"grad[{spin}][{axis}]" for spin in range(2) for axis in range(3)),
            ),
            strict=True,
        )
    )
    emitter = ScalarCEmitter(graph, bindings, coalesce_branches=True)
    emitter.emit(roots)
    energy_ref, va, vb, gax, gay, gaz, gbx, gby, gbz = map(emitter.reference, roots)
    body = "\n".join(emitter.lines)
    digest = canonical_hash(
        {"point": body, "source": source_identity, "domain": DOMAIN}
    )
    symbol = f"host_range_{code:x}"
    return f"""inline SemilocalPointValue {symbol}(const double rho[2],
    const double (&grad)[2][3], const double[2]) {{
{body}
  return {{{energy_ref}, {{{va}, {vb}}}, {{{{{gax}, {gay}, {gaz}}}, {{{gbx}, {gby}, {gbz}}}}}, {{}}}};
}}
inline constexpr SemilocalPointProgram kPoint_{code:x}{{
    "{spec.identifier}", "{digest}", 7U, {DOMAIN_VERSION}U, {symbol}}};
"""
