"""Memory-bounded DF-UCCSD core residual and reverse-mode response AOT lowering.

Derives the complete Stanton-Gauss UCCSD core equations (omitting only the bare
four-virtual ``gvvvv`` ladder, which is supplied by ``uccsd_df_virtual_ladder``)
directly via :class:`uccsd_equations._SpinLowering`, eliminating all O(V^4)
intermediates by folding the ``1/4 tau * goovv`` piece of ``Wvvvv`` into
``Woooo`` and reassociating ``1/2 tau * (t1 * govvv)`` through ``Xooov``.
Canonical 17-block antisymmetry relations bind all mixed-spin integral
permutations so ``transpose_program`` automatically folds every cotangent back
into the canonical spin blocks.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

from generativeqc_compiler.tensor import (
    Program,
    add,
    input_tensor,
    transpose,
    transpose_program,
)
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    prepare_runtime_program,
)

if TYPE_CHECKING:
    from generativeqc_compiler.tensor.ir import Node

from .uccsd_equations import VERSION, Term, _permutations, _SpinLowering
from .uccsd_layout import BLOCK_NAMES, UCCSDLayout

_REP_OA = 2
_REP_OB = 3
_REP_VA = 5
_REP_VB = 4

CANONICAL_CORE_PARAMETERS: tuple[str, ...] = (
    "foo_a",
    "foo_b",
    "fov_a",
    "fov_b",
    "fvv_a",
    "fvv_b",
    "goooo_aa",
    "goooo_bb",
    "goooo_ab",
    "gooov_aa",
    "gooov_bb",
    "gooov_ab",
    "gooov_ba",
    "goovv_aa",
    "goovv_bb",
    "goovv_ab",
    "govov_aa",
    "govov_bb",
    "govov_ab",
    "govov_ba",
    "govvv_aa",
    "govvv_bb",
    "govvv_ab",
    "govvv_ba",
)


def _bind_canonical_integrals(lowering: _SpinLowering) -> None:
    """Bind the 17 canonical antisymmetrized spin-orbital integral blocks and their symmetries."""

    def inp(name: str, domains: str, spins: tuple[str, ...]) -> Node:
        return input_tensor(name, lowering.spec(domains, spins))

    def neg_t(node: Node, perm: tuple[int, ...]) -> Node:
        return add(transpose(node, perm), coefficients=(-1,))

    lowering.tensors["foo"] = {
        ("a", "a"): inp("foo_a", "oo", ("a", "a")),
        ("b", "b"): inp("foo_b", "oo", ("b", "b")),
    }
    lowering.tensors["fov"] = {
        ("a", "a"): inp("fov_a", "ov", ("a", "a")),
        ("b", "b"): inp("fov_b", "ov", ("b", "b")),
    }
    lowering.tensors["fvv"] = {
        ("a", "a"): inp("fvv_a", "vv", ("a", "a")),
        ("b", "b"): inp("fvv_b", "vv", ("b", "b")),
    }

    goooo_ab = inp("goooo_ab", "oooo", ("a", "b", "a", "b"))
    lowering.tensors["goooo"] = {
        ("a", "a", "a", "a"): inp("goooo_aa", "oooo", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("goooo_bb", "oooo", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): goooo_ab,
        ("b", "a", "a", "b"): neg_t(goooo_ab, (1, 0, 2, 3)),
        ("a", "b", "b", "a"): neg_t(goooo_ab, (0, 1, 3, 2)),
        ("b", "a", "b", "a"): transpose(goooo_ab, (1, 0, 3, 2)),
    }

    gooov_ab = inp("gooov_ab", "ooov", ("a", "b", "a", "b"))
    gooov_ba = inp("gooov_ba", "ooov", ("b", "a", "b", "a"))
    lowering.tensors["gooov"] = {
        ("a", "a", "a", "a"): inp("gooov_aa", "ooov", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("gooov_bb", "ooov", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): gooov_ab,
        ("b", "a", "a", "b"): neg_t(gooov_ab, (1, 0, 2, 3)),
        ("b", "a", "b", "a"): gooov_ba,
        ("a", "b", "b", "a"): neg_t(gooov_ba, (1, 0, 2, 3)),
    }

    goovv_ab = inp("goovv_ab", "oovv", ("a", "b", "a", "b"))
    lowering.tensors["goovv"] = {
        ("a", "a", "a", "a"): inp("goovv_aa", "oovv", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("goovv_bb", "oovv", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): goovv_ab,
        ("b", "a", "a", "b"): neg_t(goovv_ab, (1, 0, 2, 3)),
        ("a", "b", "b", "a"): neg_t(goovv_ab, (0, 1, 3, 2)),
        ("b", "a", "b", "a"): transpose(goovv_ab, (1, 0, 3, 2)),
    }

    lowering.tensors["govov"] = {
        ("a", "a", "a", "a"): inp("govov_aa", "ovov", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("govov_bb", "ovov", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): inp("govov_ab", "ovov", ("a", "b", "a", "b")),
        ("b", "a", "b", "a"): inp("govov_ba", "ovov", ("b", "a", "b", "a")),
        # <m_a b_b || j_b e_a> = -(m_a e_a | j_b b_b) = -goovv_ab[m_a, j_b, e_a, b_b]
        ("a", "b", "b", "a"): neg_t(goovv_ab, (0, 3, 1, 2)),
        # <m_b b_a || j_a e_b> = -(j_a b_a | m_b e_b) = -goovv_ab[j_a, m_b, b_a, e_b]
        ("b", "a", "a", "b"): neg_t(goovv_ab, (1, 2, 0, 3)),
    }

    govvv_ab = inp("govvv_ab", "ovvv", ("a", "b", "a", "b"))
    govvv_ba = inp("govvv_ba", "ovvv", ("b", "a", "b", "a"))
    lowering.tensors["govvv"] = {
        ("a", "a", "a", "a"): inp("govvv_aa", "ovvv", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("govvv_bb", "ovvv", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): govvv_ab,
        ("a", "b", "b", "a"): neg_t(govvv_ab, (0, 1, 3, 2)),
        ("b", "a", "b", "a"): govvv_ba,
        ("b", "a", "a", "b"): neg_t(govvv_ba, (0, 1, 3, 2)),
    }


def build_df_uccsd_core_program(oa: int, ob: int, va: int, vb: int) -> Program:
    """Build memory-bounded DF-UCCSD core energy and residuals (omitting bare gvvvv ladder)."""
    layout = UCCSDLayout(oa, ob, va, vb)
    lowering = _SpinLowering(layout)
    lowering.amplitudes(layout)
    _bind_canonical_integrals(lowering)

    half, quarter = Fraction(1, 2), Fraction(1, 4)
    disconnected: tuple[Term, ...] = (
        (1, "ia,jb->ijab", ("t1", "t1")),
        (-1, "ib,ja->ijab", ("t1", "t1")),
    )
    for name, factor in (("tau", 1), ("tau_half", half)):
        lowering.define(
            name,
            "oovv",
            ((1, "ijab->ijab", ("t2",)),)
            + tuple(
                (coefficient * factor, equation, operands)
                for coefficient, equation, operands in disconnected
            ),
        )
    lowering.define(
        "Fvv",
        "vv",
        (
            (1, "ae->ae", ("fvv",)),
            (-half, "me,ma->ae", ("fov", "t1")),
            (1, "mf,mafe->ae", ("t1", "govvv")),
            (-half, "mnaf,mnef->ae", ("tau_half", "goovv")),
        ),
    )
    lowering.define(
        "Foo",
        "oo",
        (
            (1, "mi->mi", ("foo",)),
            (half, "me,ie->mi", ("fov", "t1")),
            (1, "ne,mnie->mi", ("t1", "gooov")),
            (half, "inef,mnef->mi", ("tau_half", "goovv")),
        ),
    )
    lowering.define(
        "Fov",
        "ov",
        (
            (1, "me->me", ("fov",)),
            (1, "nf,mnef->me", ("t1", "goovv")),
        ),
    )
    # Fold the (1/4 tau * goovv) piece of Wvvvv into Woooo (exact: 1/4 + 1/4 = 1/2)
    # so no four-virtual Wvvvv intermediate is ever constructed.
    lowering.define(
        "Woooo",
        "oooo",
        (
            (1, "mnij->mnij", ("goooo",)),
            (1, "je,mnie->mnij", ("t1", "gooov")),
            (-1, "ie,mnje->mnij", ("t1", "gooov")),
            (half, "ijef,mnef->mnij", ("tau", "goovv")),
        ),
    )
    # Reassociate 1/2 tau_{ijef} * (-P(ab) t1_{ma} govvv_{mbef}) via Xooov_{ijmb}
    # so virtual rank never exceeds 3 (govvv input).
    lowering.define(
        "Xooov",
        "ooov",
        ((half, "ijef,mbef->ijmb", ("tau", "govvv")),),
    )
    lowering.define(
        "Wovvo",
        "ovvo",
        (
            (-1, "mbje->mbej", ("govov",)),
            (1, "jf,mbef->mbej", ("t1", "govvv")),
            (1, "nb,mnje->mbej", ("t1", "gooov")),
            (-half, "jnfb,mnef->mbej", ("t2", "goovv")),
            (-1, "jf,nb,mnef->mbej", ("t1", "t1", "goovv")),
        ),
    )
    lowering.define(
        "Fvv_doubles",
        "vv",
        (
            (1, "be->be", ("Fvv",)),
            (-half, "mb,me->be", ("t1", "Fov")),
        ),
    )
    lowering.define(
        "Foo_doubles",
        "oo",
        (
            (1, "mj->mj", ("Foo",)),
            (half, "je,me->mj", ("t1", "Fov")),
        ),
    )
    lowering.define(
        "r1",
        "ov",
        (
            (1, "ia->ia", ("fov",)),
            (1, "ie,ae->ia", ("t1", "Fvv")),
            (-1, "ma,mi->ia", ("t1", "Foo")),
            (1, "imae,me->ia", ("t2", "Fov")),
            (-1, "nf,naif->ia", ("t1", "govov")),
            (-half, "imef,maef->ia", ("t2", "govvv")),
            (-half, "mnae,mnie->ia", ("t2", "gooov")),
        ),
    )
    doubles: tuple[Term, ...] = (
        (1, "ijab->ijab", ("goovv",)),
        (half, "mnab,mnij->ijab", ("tau", "Woooo")),
    )
    for term, occupied, virtual in (
        ((-1, "ma,ijmb->ijab", ("t1", "Xooov")), False, True),
        ((1, "ijae,be->ijab", ("t2", "Fvv_doubles")), False, True),
        ((-1, "imab,mj->ijab", ("t2", "Foo_doubles")), True, False),
        ((1, "imae,mbej->ijab", ("t2", "Wovvo")), True, True),
        ((1, "ie,ma,mbje->ijab", ("t1", "t1", "govov")), True, True),
        ((1, "ie,jeba->ijab", ("t1", "govvv")), True, False),
        ((-1, "ma,ijmb->ijab", ("t1", "gooov")), False, True),
    ):
        doubles += _permutations(term, occupied=occupied, virtual=virtual)
    lowering.define("r2", "oovv", doubles)
    lowering.define(
        "energy",
        "",
        (
            (1, "ia,ia->", ("fov", "t1")),
            (quarter, "ijab,ijab->", ("goovv", "t2")),
            (half, "ijab,ia,jb->", ("goovv", "t1", "t1")),
        ),
    )
    outputs = {"correlation_energy": lowering.tensors["energy"][()]}
    for block in layout.blocks:
        spins = tuple(
            "a" if index.space.spin == "alpha" else "b" for index in block.spec.indices
        )
        outputs[block.name.replace("t", "r", 1)] = lowering.tensors[
            block.name[:2].replace("t", "r", 1)
        ][spins]
    program = Program(
        outputs,
        provenance={
            "method": "DF-UCCSD core (bare gvvvv ladder externalized)",
            "version": VERSION,
        },
    )
    for node in program.live_nodes:
        if sum(i.space.kind == "virtual" for i in node.spec.indices) > 3:
            raise ValueError("DF-UCCSD core materialized a 4-virtual tensor")
    return program


def emit_df_uccsd_core_aot_cpu(
    *, namespace: str = "generativeqc::cc::df_uccsd_core_aot"
) -> str:
    """Emit dynamic-dimension BLAS-backed CPU AOT kernels for DF-UCCSD core + Lambda/param VJPs."""
    primal = build_df_uccsd_core_program(_REP_OA, _REP_OB, _REP_VA, _REP_VB)
    outputs = ("correlation_energy", "r1a", "r1b", "r2aa", "r2ab", "r2bb")
    amp_vjp = transpose_program(primal, outputs, inputs=BLOCK_NAMES).program
    param_vjp = transpose_program(
        primal, outputs, inputs=CANONICAL_CORE_PARAMETERS
    ).program
    shape_spec = RuntimeShapeSpec.from_spaces(
        dimensions=("oa", "ob", "va", "vb"),
        simple_spaces={"oa": "oa", "ob": "ob", "va": "va", "vb": "vb"},
    )
    functions = (
        RuntimeAotFunction(
            "df_uccsd_core_primal",
            prepare_runtime_program(primal, backend="cpu"),
        ),
        RuntimeAotFunction(
            "df_uccsd_core_amp_vjp",
            prepare_runtime_program(amp_vjp, backend="cpu"),
        ),
        RuntimeAotFunction(
            "df_uccsd_core_param_vjp",
            prepare_runtime_program(param_vjp, backend="cpu"),
        ),
    )
    return emit_runtime_aot_cpu(
        functions,
        shape_spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_core; do not edit.",
    )
