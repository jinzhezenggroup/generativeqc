"""Lower variational range/VV10 points from a selected semilocal functional."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .expression_dispatch import build_energy_expression
from .libxc_bulk import build_named_direct_program
from .stationary_continuation import smooth_activation, smooth_floor

if TYPE_CHECKING:
    from generativeqc_compiler.integral.expr import Expr, Graph

    from .spec import FunctionalSpec

DOMAIN = "libxc-7.0/range-host-variational-v1"
DOMAIN_VERSION = 0x49545901
_PHYSICAL_NAMES = ("ra", "rb", "ax", "ay", "az", "bx", "by", "bz", "ta", "tb")


def _has_singular_sigma_power(
    graph: Graph, raw_energy: Expr, variables: tuple[Expr, ...]
) -> bool:
    """Detect non-integer or negative powers of sigma_aa/sigma_bb (e.g. B88 sqrt(sigma))."""
    sigma_ids = {variables[2].identifier, variables[4].identifier}
    dependent = set(sigma_ids)
    for identifier in graph.topological_order((raw_energy,)):
        node = graph.nodes[identifier]
        if any(arg in dependent for arg in node.arguments):
            dependent.add(identifier)
            if node.operation == "power":
                exponent = node.payload
                if (
                    not isinstance(exponent, (int, float))
                    or float(exponent) != int(exponent)
                    or float(exponent) < 0
                ):
                    return True
    return False


def _continued_energy(
    spec: FunctionalSpec, *, direct_libxc: bool
) -> tuple[Graph, Expr, tuple[Expr, ...], str]:
    """Build the smoothly continued energy in physical Cartesian spin coordinates."""
    if direct_libxc:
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
    ra, rb, ax, ay, az, bx, by, bz, tau_a, tau_b = physical = tuple(
        graph.variable(f"host_{name}") for name in _PHYSICAL_NAMES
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
    # Only floor sigma when the functional contains singular powers such as
    # B88's sqrt(sigma). Pure-polynomial sigma functionals (e.g. wB97X) stay
    # unfloored so flat-gradient second derivatives (f_xc at grad=0) remain exact.
    if _has_singular_sigma_power(graph, raw_energy, variables):
        grad_limit = graph.approximate_constant(1.0e-35)
        work_sa, work_sb = smooth_floor(sa, grad_limit), smooth_floor(sb, grad_limit)
    else:
        work_sa, work_sb = sa, sb
    # Match Libxc's 1e-20 positive tau work domain. Continue the energy before
    # AD so a vacant spin (tau=0) does not create a spurious kinetic potential.
    tau_limit = graph.approximate_constant(1.0e-20)
    transport = (
        wa,
        wb,
        work_sa,
        cross,
        work_sb,
        smooth_floor(tau_a, tau_limit),
        smooth_floor(tau_b, tau_limit),
    )
    (energy,) = graph.replace_subexpressions(
        (raw_energy,), dict(zip(variables, transport, strict=True))
    )
    energy = smooth_activation(total, cutoff, energy * total / (wa + wb))
    return graph, energy, physical, source_identity


def emit_point(
    spec: FunctionalSpec,
    code: int,
    *,
    direct_libxc: bool,
    cuda: bool = False,
    stationary: bool = False,
) -> str:
    """Differentiate the continued energy in original Cartesian spin coordinates."""
    graph, energy, physical, source_identity = _continued_energy(
        spec, direct_libxc=direct_libxc
    )
    roots = (energy, *(graph.differentiate(energy, value) for value in physical))
    graph, roots = graph.lower_small_integer_powers(roots)
    bindings = dict(
        zip(
            (f"host_{name}" for name in _PHYSICAL_NAMES),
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
    symbol = f"host_range_{code:x}"
    ingredient_mask = 15 if "tau" in spec.ingredients else 7
    tau_arg = "tau" if ingredient_mask == 15 else ""
    qualifier = "__device__ inline" if cuda else "inline"
    value_type = "DevicePointValue" if cuda else "SemilocalPointValue"
    function = f"""{qualifier} {value_type} {symbol}(const double rho[2],
    const double (&grad)[2][3], const double {tau_arg}[2]) {{
{body}
  return {{{energy_ref}, {{{va}, {vb}}}, {{{{{gax}, {gay}, {gaz}}}, {{{gbx}, {gby}, {gbz}}}}}, {{0.5 * {vta}, 0.5 * {vtb}}}}};
}}
"""
    if cuda:
        from .automatic_cuda import emit_range_cuda_provider

        return emit_range_cuda_provider(
            spec.identifier,
            code,
            ingredient_mask,
            DOMAIN_VERSION,
            digest,
            function,
            stationary=stationary,
        )
    return (
        function
        + f"""inline constexpr SemilocalPointProgram kPoint_{code:x}{{
    "{spec.identifier}", "{digest}", {ingredient_mask}U, {DOMAIN_VERSION}U, {symbol}}};
"""
    )


@cache
def build_wb97x_stationary_graph() -> tuple[Graph, tuple[Expr, ...], str]:
    """Differentiate the shared WB97X continued energy through second order.

    Returns ``(graph, roots, identity)`` where ``roots`` holds the energy
    density, the 8 GGA physical potential components (``ra, rb, ax..bz``), and
    the 8 directional second-derivative (f_xc) action components for inputs
    ``host_ra..host_bz`` and ``dir_ra..dir_bz``.
    """
    from fractions import Fraction

    from .spec import FunctionalSpec

    spec = FunctionalSpec(
        "method-ir-semilocal",
        (("HYB_GGA_XC_WB97X", Fraction(1)),),
        spin="polarized",
        range_omega=Fraction(3, 10),
    )
    graph, energy, physical, source_identity = _continued_energy(
        spec, direct_libxc=True
    )
    gga_features = physical[:8]
    potential = tuple(graph.differentiate(energy, feature) for feature in gga_features)
    leaf_directions = {
        f"host_{name}": graph.variable(f"dir_{name}") for name in _PHYSICAL_NAMES[:8]
    }
    action = tuple(
        graph.differentiate(root, gga_features[0], leaf_derivatives=leaf_directions)
        for root in potential
    )
    roots = (energy, *potential, *action)
    graph, roots = graph.lower_small_integer_powers(roots)
    identity = canonical_hash(
        {
            "schema": "generativeqc.wb97x-stationary-point/v1",
            "source": source_identity,
            "domain": DOMAIN,
        }
    )
    return graph, roots, identity


def emit_wb97x_stationary_point(
    *, with_action: bool, qualifier: str = "inline"
) -> str:
    """Emit FP64 WB97X energy/potential and optional directional f_xc action.

    Uses the 10-element physical feature layout shared with r2SCAN and
    split-hybrid stationary consumers (with zero tau potential/action entries
    since WB97X is a range-separated GGA).
    """
    graph, all_roots, _ = build_wb97x_stationary_graph()
    roots = all_roots if with_action else all_roots[:9]
    mode = "action" if with_action else "value"
    value_type = f"Wb97xStationary{mode.title()}"
    count = len(_PHYSICAL_NAMES)
    parameters = "const double* point"
    fields = f"double energy; double potential[{count}];"
    bindings = {
        f"host_{name}": f"point[{index}]"
        for index, name in enumerate(_PHYSICAL_NAMES[:8])
    }
    if with_action:
        parameters += ", const double* direction"
        fields += f" double action[{count}];"
        bindings.update(
            {
                f"dir_{name}": f"direction[{index}]"
                for index, name in enumerate(_PHYSICAL_NAMES[:8])
            }
        )
    emitter = ScalarCEmitter(graph, bindings, coalesce_branches=True)
    emitter.emit(roots)
    refs = tuple(map(emitter.reference, roots))
    energy_ref = refs[0]
    pot_refs = (*refs[1:9], "0.0", "0.0")
    initializers = [energy_ref, "{" + ", ".join(pot_refs) + "}"]
    if with_action:
        act_refs = (*refs[9:17], "0.0", "0.0")
        initializers.append("{" + ", ".join(act_refs) + "}")
    return "\n".join(
        (
            f"struct {value_type} {{ {fields} }};",
            f"{qualifier} {value_type} wb97x_stationary_{mode}({parameters}) {{",
            *emitter.lines,
            "  return {" + ", ".join(initializers) + "};",
            "}",
            "",
        )
    )
