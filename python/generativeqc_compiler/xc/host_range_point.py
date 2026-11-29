"""Host variational points for compiler-owned range and VV10 compositions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter
from generativeqc_compiler.method.ks_execution import (
    KsExecutionPlan,
    compile_ks_execution_plan,
)
from generativeqc_compiler.method.spec import resolve_method

from .expression_dispatch import build_energy_expression
from .libxc_bulk import build_named_direct_program
from .stationary_continuation import smooth_activation, smooth_floor

DOMAIN = "libxc-7.0/range-host-variational-v1"
DOMAIN_VERSION = 0x49545901
_METHODS = (
    "CAM-B3LYP",
    "CAM-QTP-00",
    "CAM-QTP-01",
    "CAM-QTP-02",
    "CAMH-B3LYP",
    "LC-QTP",
    "MCAM-B3LYP",
    "RCAM-B3LYP",
    "TUNED-CAM-B3LYP",
    "WB97",
    "WB97X",
    "WB97X-V",
    "B97M-V",
    "GAS22",
    "WB97X-D3",
    "WB97X-D",
)
_DIRECT_METHODS = frozenset(
    ("WB97", "WB97X", "WB97X-V", "B97M-V", "GAS22", "WB97X-D", "WB97X-D3")
)


@dataclass(frozen=True)
class RangePoint:
    """An immutable executable electronic graph and its exact Fock recipe."""

    plan: KsExecutionPlan
    code: int


@cache
def points() -> tuple[RangePoint, ...]:
    """Resolve aliases and dispersion independently of the electronic recipe."""
    return tuple(
        RangePoint(
            compile_ks_execution_plan(resolve_method(method, spin="polarized")), code
        )
        for code, method in enumerate(_METHODS, start=0x40000)
    )


def matches(point: RangePoint, plan: KsExecutionPlan) -> bool:
    """Match a complete range graph; never select a point by display name."""
    canonical = point.plan
    a, b = plan.semilocal.functional, canonical.semilocal.functional
    return (
        a.components == b.components
        and a.range_omega == b.range_omega
        and tuple((t.operator, t.coefficient, t.omega) for t in plan.exchange)
        == tuple((t.operator, t.coefficient, t.omega) for t in canonical.exchange)
        and plan.nonlocal_correlation == canonical.nonlocal_correlation
    )


def find_point(plan: KsExecutionPlan) -> RangePoint | None:
    """Share exact recipe matching between the native catalog and Python SDK."""
    if (
        not (plan.semilocal.functional.range_omega or plan.nonlocal_correlation)
        or plan.post_scf
    ):
        return None
    return next((point for point in points() if matches(point, plan)), None)


def emit_point(point: RangePoint) -> str:
    """Differentiate the continued energy in original Cartesian spin coordinates."""
    spec = point.plan.semilocal.functional
    if point.plan.method.identifier in _DIRECT_METHODS:
        ((component, weight),) = spec.components
        if weight != 1:
            raise ValueError("direct Libxc point requires one unit-weight component")
        program = build_named_direct_program(component)
        projected = tuple(
            name for name in program.features if not name.startswith("lapl_")
        )
        laplacians = tuple(
            var
            for name, var in zip(program.features, program.variables, strict=True)
            if name.startswith("lapl_")
        )
        if projected != spec.features[: len(projected)] or any(
            var.identifier in program.graph.topological_order((program.energy,))
            for var in laplacians
        ):
            raise ValueError("direct Libxc point has incompatible feature coordinates")
        graph, raw_energy = program.graph, program.energy
        variables = tuple(graph.variable(name) for name in spec.features)
        source_identity = program.identity
    else:
        graph, raw_energy, variables = build_energy_expression(spec)
        source_identity = spec.identity
    names = ("ra", "rb", "ax", "ay", "az", "bx", "by", "bz", "ta", "tb")
    ra, rb, ax, ay, az, bx, by, bz, tau_a, tau_b = physical = tuple(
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
        tau_a,
        tau_b,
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
                "tau[0]",
                "tau[1]",
            ),
            strict=True,
        )
    )
    emitter = ScalarCEmitter(graph, bindings, coalesce_branches=True)
    emitter.emit(roots)
    energy_ref, va, vb, gax, gay, gaz, gbx, gby, gbz, vta, vtb = map(
        emitter.reference, roots
    )
    body = "\n".join(emitter.lines)
    digest = canonical_hash(
        {"point": body, "source": source_identity, "domain": DOMAIN}
    )
    symbol = f"host_range_{point.code:x}"
    ingredient_mask = 15 if "tau" in spec.ingredients else 7
    tau_arg = "tau" if ingredient_mask == 15 else ""
    return f"""inline SemilocalPointValue {symbol}(const double rho[2],
    const double (&grad)[2][3], const double {tau_arg}[2]) {{
{body}
  return {{{energy_ref}, {{{va}, {vb}}}, {{{{{gax}, {gay}, {gaz}}}, {{{gbx}, {gby}, {gbz}}}}}, {{0.5 * {vta}, 0.5 * {vtb}}}}};
}}
inline constexpr SemilocalPointProgram kPoint_{point.code:x}{{
    "{spec.identifier}", "{digest}", {ingredient_mask}U, {DOMAIN_VERSION}U, {symbol}}};
"""
