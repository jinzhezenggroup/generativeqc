"""Raw two-/three-center Coulomb value programs for density fitting.

The tensors are M[P,Q]=(P|Q) and A[mu,nu,P]=(mu nu|P), before any metric
factorization. Every output is one ordinary dense element: neither orbital
pair multiplicities nor inverse-metric factors belong in these kernels.
Primitive Gaussians are unnormalized; contraction and Cartesian normalization
coefficients are supplied by the existing basis layer.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from functools import cache
from itertools import product

from .blocks import RawBlock, TensorLayout
from .expr import Expr, Graph
from .ir import (
    IntegralIR,
    OperatorFamily,
    OperatorSpec,
    TranslationInvariant,
    build_integral_ir,
)
from .shell_class import _component_quantums, _coulomb_derivative, _pair_expansion
from .shell_signature import (
    BasisConvention,
    BasisShell,
    CenterBinding,
    ShellRole,
    ShellSignature,
)
from .shell_spec import AXES, cartesian_components


def build_df_value_ir(
    family: OperatorFamily | str,
    angular: tuple[int, ...],
    *,
    recurrence: typing.Any = "subset_wick",
) -> IntegralIR:
    """Declare raw DF blocks through orbital g and auxiliary h.

    Auxiliary basis roles and two-/three-center permutation groups are explicit.
    The pruned Hermite component route supports g/h without enlarging production
    Rys tables. Higher shells are rejected, never silently truncated.
    """
    family = OperatorFamily(family)
    if family == OperatorFamily.COULOMB_METRIC:
        roles = (ShellRole.AUXILIARY,) * 2
    elif family == OperatorFamily.THREE_CENTER_ERI:
        roles = (ShellRole.ORBITAL, ShellRole.ORBITAL, ShellRole.AUXILIARY)
    else:
        raise ValueError("DF values require Coulomb metric or three-center ERI")
    angular = tuple(angular)
    if len(angular) != len(roles):
        raise ValueError("DF angular signature does not match its basis roles")
    for l, role in zip(angular, roles, strict=True):
        maximum = 5 if role == ShellRole.AUXILIARY else 4
        if type(l) is not int or not 0 <= l <= maximum:
            raise ValueError(
                "generated DF values support orbital s/p/d/f/g and auxiliary s/p/d/f/g/h shells"
            )
    if any(l > 3 for l in angular) and recurrence != "subset_wick":
        raise ValueError("g DF components require the subset_wick recurrence")
    centers = tuple(range(len(roles)))
    signature = ShellSignature(
        tuple(
            BasisShell(i, i, l, role)
            for i, (l, role) in enumerate(zip(angular, roles, strict=True))
        ),
        tuple(CenterBinding(i) for i in centers),
    )
    operator = OperatorSpec(
        family,
        centers,
        invariants=(TranslationInvariant(),),
        permutations=(centers, (1, 0, *centers[2:])),
    )
    layout = TensorLayout(signature.tensor_indices, signature.component_shape)
    return build_integral_ir(
        signature,
        operator=operator,
        contractions=(RawBlock(layout, layout.storage_bytes),),
        recurrence=recurrence,
    )


@dataclass(frozen=True)
class DFComponentKernel:
    """One pruned Hermite/Coulomb DAG, independent of a device schedule.

    ``value`` excludes the radial Coulomb prefactor and Gaussian pair decay.
    Shared geometry inputs have the same meaning for M and A; a metric's first
    Gaussian is a single auxiliary charge, while A has an orbital product.
    """

    integral: IntegralIR
    components: tuple[str, ...]
    graph: Graph
    value: Expr
    coulomb_states: tuple[tuple[int, int, int], ...]


def build_df_component_kernel(
    integral: IntegralIR, components: tuple[str, ...]
) -> DFComponentKernel:
    """Prune raw DF value algebra to the requested Cartesian component.

    A lone auxiliary Gaussian has its product center at its own center. Its
    Hermite expansion therefore has zero center shifts, with a strictly
    positive auxiliary exponent. No fictitious normalized zero-exponent basis
    function enters either the mathematics or the normalization contract.
    """
    signature = integral.signature
    family = integral.operator.family
    if family not in (OperatorFamily.COULOMB_METRIC, OperatorFamily.THREE_CENTER_ERI):
        raise ValueError("not a DF Coulomb value operator")
    if integral.recurrence != "subset_wick":
        raise ValueError("the Hermite component interpreter requires subset_wick IR")
    if integral.derivative is not None or any(
        not isinstance(c, RawBlock) for c in integral.contractions
    ):
        raise ValueError(
            "DF value lowering requires raw values without derivative weights"
        )
    if any(
        s.convention != BasisConvention.CARTESIAN
        or s.angular > (5 if s.role == ShellRole.AUXILIARY else 4)
        for s in signature.shells
    ):
        raise ValueError(
            "DF component lowering requires Cartesian orbital-through-g/auxiliary-through-h shells"
        )
    components = tuple(components)
    if len(components) != len(signature.shells) or any(
        c not in cartesian_components(l)
        for c, l in zip(components, signature.angular, strict=True)
    ):
        raise ValueError("DF component does not match its shell signature")
    graph = Graph()
    zero = {axis: graph.constant(0) for axis in AXES}
    inverse_p = graph.variable("inverse_two_p")
    inverse_q = graph.variable("inverse_two_q")
    if family == OperatorFamily.COULOMB_METRIC:
        first = _component_quantums(components[0], "", zero, zero)
    else:
        shifts = [
            {axis: graph.variable(f"p{slot}_{axis}") for axis in AXES}
            for slot in range(2)
        ]
        first = _component_quantums(components[0], components[1], *shifts)
    second = _component_quantums(components[-1], "", zero, zero)
    left = _pair_expansion(graph, first, inverse_p)
    right = _pair_expansion(graph, second, inverse_q)
    rho = graph.variable("rho")
    difference = {axis: graph.variable(f"difference_{axis}") for axis in AXES}
    boys = tuple(
        graph.variable(f"boys_{n}") for n in range(integral.maximum_coulomb_order + 1)
    )
    states = {}
    terms = []
    for (left_orders, left_coefficient), (right_orders, right_coefficient) in product(
        left, right
    ):
        coefficient = left_coefficient * right_coefficient
        # A zero auxiliary center shift prunes odd/unpaired terms before any
        # Coulomb states or Boys dependencies are constructed.
        if (
            graph.node(coefficient).operation == "constant"
            and graph.node(coefficient).payload == 0
        ):
            continue
        orders = typing.cast(
            "tuple[int, int, int]",
            tuple(a + b for a, b in zip(left_orders, right_orders, strict=True)),
        )
        if orders not in states:
            states[orders] = _coulomb_derivative(graph, orders, rho, difference, boys)
        terms.append(
            (-1 if sum(right_orders) % 2 else 1) * coefficient * states[orders]
        )
    return DFComponentKernel(
        integral, components, graph, graph.sum(terms), tuple(sorted(states))
    )


def _reference_boys(argument: float, count: int) -> tuple[float, ...]:
    """Evaluate test/interpreter Boys moments without high-order cancellation."""
    if argument < 24:
        values = []
        for n in range(count):
            term = 1 / (2 * n + 1)
            terms = [term]
            for k in range(256):
                term *= argument / (n + k + 1.5)
                terms.append(term)
                if term <= 2e-17 * math.fsum(terms):
                    break
            values.append(math.exp(-argument) * math.fsum(terms))
        return tuple(values)
    values = [0.5 * math.sqrt(math.pi / argument) * math.erf(math.sqrt(argument))]
    decay = math.exp(-argument)
    for n in range(count - 1):
        values.append(((2 * n + 1) * values[-1] - decay) / (2 * argument))
    return tuple(values)


def evaluate_df_primitive(
    kernel: DFComponentKernel, exponents: typing.Any, centers: typing.Any
) -> float:
    """Interpret one unnormalized primitive integral in Bohr (test/reference use)."""
    exponents = tuple(float(a) for a in exponents)
    centers = tuple(tuple(float(x) for x in r) for r in centers)
    count = len(kernel.components)
    if (
        len(exponents) != count
        or len(centers) != count
        or any(len(r) != 3 for r in centers)
    ):
        raise ValueError("primitive exponents/centers do not match the DF signature")
    if any(not math.isfinite(a) or a <= 0 for a in exponents) or any(
        not math.isfinite(x) for r in centers for x in r
    ):
        raise ValueError(
            "DF primitive exponents must be positive and all inputs finite"
        )
    if count == 2:
        p, q = exponents
        P, Q = centers
        pair_decay = 1.0
    else:
        alpha, beta, q = exponents
        p = alpha + beta
        P = tuple(
            (alpha * a + beta * b) / p
            for a, b in zip(centers[0], centers[1], strict=True)
        )
        Q = centers[2]
        pair_decay = math.exp(
            -alpha
            * beta
            / p
            * math.fsum(
                (a - b) ** 2 for a, b in zip(centers[0], centers[1], strict=True)
            )
        )
    rho = p * q / (p + q)
    difference = tuple(a - b for a, b in zip(P, Q, strict=True))
    variables = {"inverse_two_p": 0.5 / p, "inverse_two_q": 0.5 / q, "rho": rho}
    variables.update(
        {f"difference_{axis}": x for axis, x in zip(AXES, difference, strict=True)}
    )
    if count == 3:
        for slot in range(2):
            variables.update(
                {
                    f"p{slot}_{axis}": x - a
                    for axis, x, a in zip(AXES, P, centers[slot], strict=True)
                }
            )
    variables.update(
        {
            f"boys_{n}": value
            for n, value in enumerate(
                _reference_boys(
                    rho * math.fsum(x * x for x in difference),
                    kernel.integral.maximum_coulomb_order + 1,
                )
            )
        }
    )
    prefactor = 2 * math.pi**2.5 / (p * q * math.sqrt(p + q)) * pair_decay
    return prefactor * kernel.graph.evaluate(kernel.value, variables)


def build_df_axis_moment(
    a: int,
    b: int,
    c: int,
    *,
    internal_derivative: bool = False,
    auxiliary_g: bool = False,
    auxiliary_g_derivative: bool = False,
    auxiliary_h: bool = False,
    auxiliary_h_derivative: bool = False,
    auxiliary_i_derivative: bool = False,
    maximum_orbital: int = 3,
    states: set[tuple[int, int, int]] | None = None,
) -> tuple[Graph, Expr]:
    """Build one-axis Gaussian moments used by a bounded Rys value schedule.

    The first two powers refer to the same electronic coordinate relative to
    the two orbital centers. The last power refers to the auxiliary electronic
    coordinate. For M, b=0. Means and the two-coordinate covariance are external
    root-dependent inputs; recurrence pruning visits only ancestors of (a,b,c).
    Internal first derivatives may raise one orbital power to four. This is
    recurrence scratch, not an extension of public orbital/auxiliary families.
    ``auxiliary_g`` selects a separate value domain: f/f/g three-center or
    g/g metric moments (the metric has b=0). The separate
    ``auxiliary_g_derivative`` domain permits one internally raised orbital
    power in f/f/g, or a raised first g power in g/g metric (b=0). It does not
    admit public orbital g or raising the auxiliary power by a second route.
    The h flags select the corresponding auxiliary-through-h domains: values
    need F11 and a single independent derivative raise needs F12. Metric-only
    first-center powers may reach five/six; orbital centers remain f/f.
    ``maximum_orbital=4`` explicitly extends only that h domain to g/g/h:
    values end at F13 and responses at F14. At most one orbital center can
    carry the internally raised h power; a metric's first center may reach i.
    For the combined OBS/OptRI F12 space, ``maximum_orbital=5`` opts the axis
    polynomial into h/h/h (F15 for values, F16 for one raised center). The
    separate molecular i domain (``auxiliary_i_derivative=True``,
    ``maximum_orbital=6``) reaches i/i/i and one internal raise, without
    admitting an external k shell. Other consumers retain their own shell
    admission and storage bounds.
    An optional diagnostic set collects the nonconstant recurrence states visited
    by this same builder, before expression simplification or backend CSE.
    """
    powers = (a, b, c)
    if maximum_orbital not in (3, 4, 5, 6):
        raise ValueError("maximum orbital angular momentum must lie between f and i")
    if (maximum_orbital == 6) != auxiliary_i_derivative:
        raise ValueError("combined orbital i requires the explicit molecular i domain")
    if maximum_orbital in (4, 5) and not (auxiliary_h or auxiliary_h_derivative):
        shell = "g" if maximum_orbital == 4 else "h"
        raise ValueError(
            f"orbital {shell} requires the explicit auxiliary-through-h moment domain"
        )
    maximum = (
        7
        if auxiliary_i_derivative
        else 6
        if auxiliary_h_derivative
        else 5
        if auxiliary_h or auxiliary_g_derivative
        else 4
        if internal_derivative or auxiliary_g
        else 3
    )
    invalid = any(type(n) is not int or not 0 <= n <= maximum for n in powers)
    if auxiliary_i_derivative:
        invalid = (
            invalid
            or internal_derivative
            or auxiliary_g
            or auxiliary_g_derivative
            or auxiliary_h
            or auxiliary_h_derivative
            or c > 6
            or a == b == 7
        )
    elif auxiliary_h or auxiliary_h_derivative:
        invalid = (
            invalid
            or internal_derivative
            or auxiliary_g
            or auxiliary_g_derivative
            or (auxiliary_h and auxiliary_h_derivative)
            or c > 5
            or (b > maximum_orbital + int(auxiliary_h_derivative))
            or (a > maximum_orbital + int(auxiliary_h_derivative) and b != 0)
            or (auxiliary_h_derivative and a == b == maximum_orbital + 1)
        )
    elif auxiliary_g_derivative:
        invalid = (
            invalid
            or internal_derivative
            or auxiliary_g
            or c > 4
            or b > 4
            or (a == 5 and b != 0)
            or (a == 4 and b == 4)
        )
    elif auxiliary_g:
        invalid = invalid or internal_derivative or b > 3 or (a == 4 and b != 0)
    else:
        invalid = invalid or c > 3 or sum(n == 4 for n in powers) > 1
    if invalid:
        if auxiliary_i_derivative:
            raise ValueError("DF axis powers exceed the molecular i domain")
        if auxiliary_h or auxiliary_h_derivative:
            raise ValueError("DF axis powers exceed the auxiliary-h domain")
        if auxiliary_g_derivative:
            raise ValueError("DF axis powers exceed the auxiliary-g derivative domain")
        raise ValueError("DF axis powers must lie within s/p/d/f")
    graph = Graph()
    means = tuple(graph.variable(f"mean_{i}") for i in range(3))
    xx, xy, yy = (
        graph.variable(name) for name in ("variance_x", "covariance_xy", "variance_y")
    )

    @cache
    def moment(i: typing.Any, j: typing.Any, k: typing.Any) -> typing.Any:
        if i + j + k == 0:
            return graph.constant(1)
        if states is not None:
            states.add((i, j, k))
        powers = [i, j, k]
        slot = next(s for s, n in enumerate(powers) if n)
        powers[slot] -= 1
        value = means[slot] * moment(*powers)
        for partner, n in enumerate(powers):
            if n:
                covariance = (
                    yy
                    if slot == partner == 2
                    else xy
                    if (slot == 2) != (partner == 2)
                    else xx
                )
                lower = list(powers)
                lower[partner] -= 1
                value += n * covariance * moment(*lower)
        return value

    return graph, moment(a, b, c)
