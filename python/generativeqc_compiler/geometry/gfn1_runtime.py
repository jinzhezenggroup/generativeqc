"""Compiler-owned runtime-bound scalar GFN1 pair and halogen triplet science (#837).

The full GeometryIR / TripletIR graphs in ``geometry.gfn1`` own molecular
topology and gather/scatter semantics. This module factors the exact same
GFN1 coordination, repulsion, and halogen equations into scalar TensorIR so
native CPU/CUDA runtimes consume compiler-generated math and AD derivatives
without specializing one Program per molecule or hand-writing duplicate
formulas.
"""

from __future__ import annotations

from generativeqc_compiler.geometry._gfn1_data import (
    GFN1_COORDINATION_STEEPNESS,
    GFN1_HALOGEN_DAMPING,
    GFN1_PARAMETER_JSON_SHA256,
)
from generativeqc_compiler.tensor.ad_program import linearize, transpose_program
from generativeqc_compiler.tensor.ir import (
    Node,
    add,
    constant,
    divide,
    exp,
    input_tensor,
    multiply,
    power,
    sqrt,
)
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.types import TensorSpec

GFN1_RUNTIME_PAIR_VERSION = "gfn1-runtime-pair-ir-v1"
GFN1_RUNTIME_HALOGEN_VERSION = "gfn1-runtime-halogen-ir-v1"


def gfn1_pair_equations(
    *,
    distance: Node,
    inverse_distance: Node,
    radius: Node,
    one: Node,
    minus_one: Node,
    steepness: Node,
    pair_alpha: Node,
    pair_charge: Node,
) -> tuple[Node, Node]:
    """Return GFN1 pair CN contribution and screened nuclear repulsion energy."""

    ratio = multiply(radius, inverse_distance)
    delta = add(ratio, one, coefficients=(1, -1))
    argument = multiply(steepness, delta)
    pair_coordination = divide(one, add(one, exp(multiply(minus_one, argument))))

    distance_power = multiply(distance, sqrt(distance))
    decay_argument = multiply(minus_one, multiply(pair_alpha, distance_power))
    pair_repulsion = multiply(
        multiply(pair_charge, exp(decay_argument)),
        inverse_distance,
    )
    return pair_coordination, pair_repulsion


def build_gfn1_runtime_pair_primal() -> Program:
    """Build runtime-bound scalar GFN1 CN and repulsion pair equations."""

    differentiable = TensorSpec((), role="input", differentiable=True)
    parameter = TensorSpec((), role="input", differentiable=False)
    distance = input_tensor("distance", differentiable)
    radius = input_tensor("radius", parameter)
    pair_alpha = input_tensor("pair_alpha", parameter)
    pair_charge = input_tensor("pair_charge", parameter)

    one = constant(1)
    minus_one = constant(-1)
    inverse_distance = divide(one, distance)
    coordination, repulsion = gfn1_pair_equations(
        distance=distance,
        inverse_distance=inverse_distance,
        radius=radius,
        one=one,
        minus_one=minus_one,
        steepness=constant(repr(float(GFN1_COORDINATION_STEEPNESS))),
        pair_alpha=pair_alpha,
        pair_charge=pair_charge,
    )
    return Program(
        {
            "coordination": coordination,
            "repulsion_energy": repulsion,
        },
        provenance={
            "kind": "gfn1-runtime-pair-primal",
            "version": GFN1_RUNTIME_PAIR_VERSION,
            "source": "#837",
            "gfn1_parameter_json_sha256": GFN1_PARAMETER_JSON_SHA256,
        },
    )


def build_gfn1_runtime_pair_kernel() -> Program:
    """Attach compiler-generated d/dr derivatives to the GFN1 pair primal."""

    primal = build_gfn1_runtime_pair_primal()
    jvp = linearize(
        primal,
        ("distance",),
        outputs=("coordination", "repulsion_energy"),
    )
    definitions = tuple(dict.fromkeys([*primal.nodes, *jvp.program.nodes]))
    return Program(
        {
            "coordination": primal.outputs["coordination"],
            "repulsion_energy": primal.outputs["repulsion_energy"],
            "coordination_distance_derivative": jvp.program.outputs["d_coordination"],
            "repulsion_distance_derivative": jvp.program.outputs["d_repulsion_energy"],
        },
        definitions,
        provenance={
            "kind": "gfn1-runtime-pair-kernel",
            "version": GFN1_RUNTIME_PAIR_VERSION,
            "primal_logical_hash": primal.logical_hash,
            "distance_jvp_hash": jvp.derivative_hash,
            "generation": "TensorIR forward AD",
        },
    )


def build_gfn1_runtime_halogen_primal() -> Program:
    """Build scalar GFN1 halogen triplet energy for (neighbor A, donor B, acceptor C)."""

    differentiable = TensorSpec((), role="input", differentiable=True)
    parameter = TensorSpec((), role="input", differentiable=False)

    ax = input_tensor("ax", differentiable)
    ay = input_tensor("ay", differentiable)
    az = input_tensor("az", differentiable)
    bx = input_tensor("bx", differentiable)
    by = input_tensor("by", differentiable)
    bz = input_tensor("bz", differentiable)
    cx = input_tensor("cx", differentiable)
    cy = input_tensor("cy", differentiable)
    cz = input_tensor("cz", differentiable)
    strength = input_tensor("strength", parameter)
    scaled_radius = input_tensor("scaled_radius", parameter)

    one = constant(1)
    half = constant("1/2")
    damping = constant(repr(float(GFN1_HALOGEN_DAMPING)))

    abx = add(ax, bx, coefficients=(1, -1))
    aby = add(ay, by, coefficients=(1, -1))
    abz = add(az, bz, coefficients=(1, -1))
    cbx = add(cx, bx, coefficients=(1, -1))
    cby = add(cy, by, coefficients=(1, -1))
    cbz = add(cz, bz, coefficients=(1, -1))

    ab_norm = sqrt(add(multiply(abx, abx), multiply(aby, aby), multiply(abz, abz)))
    bc_norm = sqrt(add(multiply(cbx, cbx), multiply(cby, cby), multiply(cbz, cbz)))
    dot = add(multiply(abx, cbx), multiply(aby, cby), multiply(abz, cbz))
    cosine = divide(dot, multiply(ab_norm, bc_norm))

    angular_base = add(half, multiply(half, cosine), coefficients=(1, -1))
    angular_squared = multiply(angular_base, angular_base)
    angular = multiply(angular_squared, multiply(angular_squared, angular_squared))

    radius_ratio = divide(scaled_radius, bc_norm)
    ratio_six = power(radius_ratio, 6)
    ratio_twelve = multiply(ratio_six, ratio_six)
    radial = divide(
        add(ratio_twelve, multiply(damping, ratio_six), coefficients=(1, -1)),
        add(one, ratio_twelve),
    )
    energy = multiply(multiply(angular, strength), radial)

    return Program(
        {"energy": energy},
        provenance={
            "kind": "gfn1-runtime-halogen-primal",
            "version": GFN1_RUNTIME_HALOGEN_VERSION,
            "source": "#837",
            "gfn1_parameter_json_sha256": GFN1_PARAMETER_JSON_SHA256,
        },
    )


def build_gfn1_runtime_halogen_vjp() -> Program:
    """Generate the exact 9-component Cartesian VJP of the GFN1 halogen triplet."""

    primal = build_gfn1_runtime_halogen_primal()
    return transpose_program(
        primal,
        ("energy",),
        inputs=("ax", "ay", "az", "bx", "by", "bz", "cx", "cy", "cz"),
    ).program
