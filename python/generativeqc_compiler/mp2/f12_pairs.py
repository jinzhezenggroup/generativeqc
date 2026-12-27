"""Restricted 3C(FIX) Hylleraas correction and runtime-shape AOT (#3200)."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import Node, add, input_tensor, multiply, reduce_sum
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if TYPE_CHECKING:
    from collections.abc import Mapping


def restricted_pair_functional(terms: Mapping[str, Node], *, diagonal: bool) -> Node:
    """Spin-adapted 3C(FIX) energy for a pair or pair batch with two trailing virtual axes."""
    c = terms["c_direct"]
    virtual_axes = (len(c.spec.indices) - 2, len(c.spec.indices) - 1)
    d = terms["inverse_gap"]
    gd = multiply(terms["g"], d)
    cd = multiply(c, d)
    f = terms["occupied_fock_sum"]

    def dressed(suffix: str, coupling: Node) -> tuple[Node, Node]:
        linear = add(
            terms["v_" + suffix],
            reduce_sum(multiply(coupling, gd), virtual_axes),
            coefficients=(1, -1),
        )
        quadratic = add(
            terms["b_" + suffix],
            multiply(f, terms["x_" + suffix]),
            reduce_sum(multiply(coupling, cd), virtual_axes),
            coefficients=(1, -1, -1),
        )
        return linear, quadratic

    vd, bd = dressed("direct", c)
    if diagonal:
        return add(vd, bd, coefficients=(1, Fraction(1, 4)))
    vx, bx = dressed("exchange", terms["c_exchange"])
    # Spin singlet plus three triplet components for a spatial i < j pair.
    return add(
        vd,
        vx,
        bd,
        bx,
        coefficients=(
            Fraction(5, 2),
            Fraction(-1, 2),
            Fraction(7, 16),
            Fraction(1, 16),
        ),
    )


def restricted_f12_pairs(pairs: int, virtuals: int, *, diagonal: bool) -> Program:
    """Evaluate the diagonal or off-diagonal subset of i <= j in real spatial MOs."""
    if type(diagonal) is not bool or any(
        type(n) is not int or n < 1 for n in (pairs, virtuals)
    ):
        raise ValueError(
            "F12 pair tiles require positive integer dimensions and a boolean diagonal flag"
        )
    p = Index("p", IndexSpace("occupied_pair_tile", "pair", pairs))
    vir = IndexSpace("orbital_virtual", "virtual", virtuals)
    pab = (p, Index("a", vir), Index("b", vir))

    def feed(name: str, indices: tuple[Index, ...]) -> Node:
        return input_tensor(
            name,
            TensorSpec(
                indices,
                role="input",
                representation="restricted_spatial",
                differentiable=True,
            ),
        )

    terms = {name: feed(name, pab) for name in ("c_direct", "inverse_gap", "g")}
    terms["occupied_fock_sum"] = feed("occupied_fock_sum", (p,))
    for prefix in ("v", "x", "b"):
        terms[prefix + "_direct"] = feed(prefix + "_direct", (p,))
    if not diagonal:
        terms["c_exchange"] = feed("c_exchange", pab)
        for prefix in ("v", "x", "b"):
            terms[prefix + "_exchange"] = feed(prefix + "_exchange", (p,))

    pair_energies = restricted_pair_functional(terms, diagonal=diagonal)
    total_energy = reduce_sum(pair_energies, (0,))
    return Program(
        {"pair_energies": pair_energies, "energy": total_energy},
        provenance={
            "method": "MP2-F12/3C(FIX) restricted pair functional",
            "diagonal": diagonal,
        },
    )


def _pair_tile_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("pairs", "vir"),
        simple_spaces={
            "occupied_pair_tile": "pairs",
            "orbital_virtual": "vir",
        },
    )


def _pair_tile_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    diag = restricted_f12_pairs(2, 3, diagonal=True)
    diag_vjp = transpose_program(diag, ("energy",)).program
    off = restricted_f12_pairs(2, 3, diagonal=False)
    off_vjp = transpose_program(off, ("energy",)).program
    return (
        RuntimeAotFunction(
            "f12_pairs_diag", prepare_runtime_program(diag, backend=backend)
        ),
        RuntimeAotFunction(
            "f12_pairs_diag_vjp", prepare_runtime_program(diag_vjp, backend=backend)
        ),
        RuntimeAotFunction(
            "f12_pairs_offdiag", prepare_runtime_program(off, backend=backend)
        ),
        RuntimeAotFunction(
            "f12_pairs_offdiag_vjp", prepare_runtime_program(off_vjp, backend=backend)
        ),
    )


def emit_restricted_f12_pairs_aot_cpu(
    *, namespace: str = "generativeqc::f12::pairs_generated"
) -> str:
    """Emit dynamic-dimension C++ AOT kernels for RHF 3C(FIX) pair tiles + VJP."""
    return emit_runtime_aot_cpu(
        _pair_tile_functions("cpu"),
        _pair_tile_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_pairs (#3200); do not edit.",
    )


def emit_restricted_f12_pairs_aot_cuda(
    *, namespace: str = "generativeqc::f12::pairs_cuda_generated"
) -> str:
    """Emit dynamic-dimension CUDA AOT kernels for RHF 3C(FIX) pair tiles + VJP."""
    return emit_runtime_aot_cuda(
        _pair_tile_functions("cuda"),
        _pair_tile_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.mp2.f12_pairs (#3200); do not edit.",
    )
