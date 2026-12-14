"""Executable tests for TensorIR demand-driven contraction canonicalization.

Covers:
1. Declared symmetry-identity transpose elimination (+1) and antisymmetric
   preservation (-1).
2. Demand-driven transpose folding into einsum (multi-consumer & contraction
   sharing) while preserving single-consumer non-symmetric transposes.
3. Declared-symmetry + binary-commutative + rational-scale-lifting contraction
   sharing across add, einsum, and linear-view consumers.
4. Explicit precision_execution contract preservation.
5. Exact numerical parity and strict contraction reduction across production
   CCSD, Lambda primal/VJP/JVP, DF-Lambda, and UCCSD TensorIR graphs.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from generativeqc_compiler.cc import (
    df_lambda,
    lambda_equations,
    uccsd_equations,
)
from generativeqc_compiler.cc import equations as rccsd_equations
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    Symmetry,
    TensorSpec,
    add,
    einsum,
    execute,
    input_tensor,
    optimize,
    rewrite,
    transpose,
)
from generativeqc_compiler.tensor.precision import PrecisionDirective, lower_precision


def _random_symmetric_feeds(
    program: Program, *, seed: int = 107
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feeds: dict[str, np.ndarray] = {}
    for node in program.live_nodes:
        if node.op != "input":
            continue
        arr = rng.normal(0.0, 0.2, size=node.spec.shape).astype(node.spec.dtype)
        for _ in range(6):
            for sym in node.spec.symmetries:
                arr = 0.5 * (arr + sym.sign * np.transpose(arr, sym.permutation))
        feeds[node.attrs["name"]] = arr
    return feeds


def _count_op(program: Program, op: str) -> int:
    return sum(1 for node in program.live_nodes if node.op == op)


def test_symmetry_identity_transpose_eliminated_and_antisymmetric_preserved() -> None:
    o = IndexSpace("o", "occupied", 3)
    i, j = Index("i", o), Index("j", o)
    sym_mat = input_tensor(
        "s", TensorSpec((i, j), symmetries=(Symmetry((1, 0), 1),), role="input")
    )
    anti_mat = input_tensor(
        "a", TensorSpec((i, j), symmetries=(Symmetry((1, 0), -1),), role="input")
    )
    prog = Program(
        {
            "sym_t": transpose(sym_mat, (1, 0)),
            "anti_t": transpose(anti_mat, (1, 0)),
        }
    )
    rewritten = rewrite(prog, "contraction_canonicalization")
    assert rewritten.outputs["sym_t"] is sym_mat
    assert rewritten.outputs["anti_t"].op == "transpose"

    feeds = _random_symmetric_feeds(prog, seed=11)
    ref = execute(prog, feeds).outputs
    got = execute(rewritten, feeds).outputs
    np.testing.assert_allclose(got["sym_t"], ref["sym_t"], atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(got["anti_t"], ref["anti_t"], atol=1e-14, rtol=0.0)


def test_symmetry_commutativity_and_scale_lifting_merge_duplicate_contractions() -> (
    None
):
    o = IndexSpace("o", "occupied", 3)
    i, j = Index("i", o), Index("j", o)
    d = input_tensor(
        "d", TensorSpec((i, j), symmetries=(Symmetry((1, 0), 1),), role="input")
    )
    a = input_tensor(
        "a", TensorSpec((i, j), symmetries=(Symmetry((1, 0), -1),), role="input")
    )
    x = input_tensor("x", TensorSpec((i, j), role="input"))

    # Same core contraction under symmetric axis swap + binary commutativity + scale.
    e1 = einsum("ij,jk->ik", d, x, coefficient=Fraction(2, 1))
    e2 = einsum("jk,ji->ik", x, d, coefficient=Fraction(-1, 2))
    # Same core contraction under antisymmetric axis swap (sign flip absorbed into scale).
    e3 = einsum("ij,jk->ik", a, x, coefficient=Fraction(1, 1))
    e4 = einsum("ji,jk->ik", a, x, coefficient=Fraction(3, 1))
    out_sym = add(e1, e2, coefficients=(1, 1))
    out_anti = add(e3, e4, coefficients=(1, 1))
    prog = Program({"sym": out_sym, "anti": out_anti})

    optimized = optimize(prog)
    assert _count_op(prog, "einsum") == 4
    assert _count_op(optimized, "einsum") == 2

    feeds = _random_symmetric_feeds(prog, seed=29)
    ref = execute(prog, feeds).outputs
    got = execute(optimized, feeds).outputs
    np.testing.assert_allclose(got["sym"], ref["sym"], atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(got["anti"], ref["anti"], atol=1e-14, rtol=0.0)


def test_transpose_folding_eliminates_multi_use_and_duplicate_transposes_only() -> None:
    o = IndexSpace("o", "occupied", 3)
    v = IndexSpace("v", "virtual", 4)
    i, j = Index("i", o), Index("j", o)
    a, b = Index("a", v), Index("b", v)
    t = input_tensor("t", TensorSpec((i, a), role="input"))
    u = input_tensor("u", TensorSpec((i, b), role="input"))
    w = input_tensor("w", TensorSpec((j, a), role="input"))

    # Multi-consumer transpose feeding two distinct einsums -> folded & eliminated.
    t_trans = transpose(t, (1, 0))
    multi_prog = Program(
        {
            "p1": einsum("ai,ib->ab", t_trans, u),
            "p2": einsum("ai,ja->ij", t_trans, w),
        }
    )
    multi_opt = optimize(multi_prog)
    assert _count_op(multi_opt, "transpose") == 0
    feeds = _random_symmetric_feeds(multi_prog, seed=37)
    for key, ref in execute(multi_prog, feeds).outputs.items():
        np.testing.assert_allclose(
            execute(multi_opt, feeds).outputs[key], ref, atol=1e-14, rtol=0.0
        )

    # Single-consumer non-symmetric transpose without a duplicate peer stays intact
    # so downstream layout-propagation passes keep their producer contract.
    single_prog = Program({"p1": einsum("ai,ib->ab", t_trans, u)})
    single_opt = optimize(single_prog)
    assert _count_op(single_opt, "transpose") == 1


def test_contraction_canonicalization_respects_precision_execution_contracts() -> None:
    o = IndexSpace("o", "occupied", 3)
    i, j = Index("i", o), Index("j", o)
    d = input_tensor(
        "d", TensorSpec((i, j), symmetries=(Symmetry((1, 0), 1),), role="input")
    )
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    e1 = einsum("ij,jk->ik", d, x, coefficient=Fraction(2, 1))
    e2 = einsum("ji,jk->ik", d, x, coefficient=Fraction(-1, 1))
    prog = Program({"out": add(e1, e2, coefficients=(1, 1))})
    mixed = lower_precision(
        prog,
        {
            prog.debug_names[e1]: PrecisionDirective(
                "float32",
                "float32",
                "float64",
                qualification="test-precision-contract",
            ),
        },
    )
    rewritten = optimize(mixed)
    feeds = _random_symmetric_feeds(prog, seed=53)
    ref = execute(mixed, feeds).outputs["out"]
    got = execute(rewritten, feeds).outputs["out"]
    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("name", "min_saved"),
    [
        ("rccsd", 2),
        ("lambda_primal", 10),
        ("lambda_residual_vjp", 8),
        ("lambda_residual_jvp", 15),
        ("df_lambda_transpose", 10),
        ("uccsd", 6),
    ],
)
def test_production_cc_graphs_reduce_contractions_with_exact_parity(
    name: str, min_saved: int
) -> None:
    if name == "rccsd":
        prog = rccsd_equations.build_program(2, 3)
    elif name == "lambda_primal":
        prog = lambda_equations.build_lambda_programs(2, 3).primal
    elif name == "lambda_residual_vjp":
        prog = lambda_equations.build_lambda_programs(2, 3).residual_vjp.program
    elif name == "lambda_residual_jvp":
        prog = lambda_equations.build_lambda_programs(2, 3).residual_jvp.program
    elif name == "df_lambda_transpose":
        entry = df_lambda.retained_response_programs(2, 3)["transpose"]
        prog = entry.program if hasattr(entry, "program") else entry
    elif name == "uccsd":
        prog = uccsd_equations.build_program(2, 1, 3, 4)
    else:
        raise AssertionError(name)

    # Compare against the pre-pass pipeline with reassociation + post-CSE
    # (exact_cse still runs; only contraction_canonicalization is disabled).
    without_canon = optimize(
        prog,
        reassociate_contractions=True,
        disabled_passes=("contraction_canonicalization",),
    )
    # Run post-reassociation exact_cse cleanly on the baseline for an apples-to-apples count.
    baseline_einsums = _count_op(rewrite(without_canon, "exact_cse"), "einsum")
    optimized = optimize(prog, reassociate_contractions=True)
    optimized_einsums = _count_op(optimized, "einsum")
    assert baseline_einsums - optimized_einsums >= min_saved

    feeds = _random_symmetric_feeds(prog, seed=71)
    ref = execute(prog, feeds).outputs
    got = execute(optimized, feeds).outputs
    for key in ref:
        np.testing.assert_allclose(got[key], ref[key], atol=1e-12, rtol=1e-11)


def test_contraction_canonicalization_preserves_packed_gemm_layout() -> None:
    """Never degrade packed-GEMM einsums into non-GEMM scalar loops."""
    from generativeqc_compiler.tensor.native_dynamic import packed_matrix_gemm

    o = IndexSpace("o", "occupied", 2)
    v = IndexSpace("v", "virtual", 3)
    i, j = Index("i", o), Index("j", o)
    a, b, c = Index("a", v), Index("b", v), Index("c", v)
    t4 = input_tensor("t4", TensorSpec((i, a, j, b), role="input"))
    x = input_tensor("x", TensorSpec((i, j, c), role="input"))
    y = input_tensor("y", TensorSpec((i, j, c), role="input"))

    # Intentional packing transpose bringing (i, j) contiguous for GEMM.
    packed_t4 = transpose(t4, (1, 3, 0, 2))
    g1 = einsum("abij,ijc->abc", packed_t4, x)
    g2 = einsum("abij,ijc->abc", packed_t4, y)
    prog = Program({"g1": g1, "g2": g2})

    assert all(
        packed_matrix_gemm(n) is not None for n in prog.live_nodes if n.op == "einsum"
    )
    optimized = optimize(prog)
    opt_einsums = [n for n in optimized.live_nodes if n.op == "einsum"]
    assert len(opt_einsums) == 2
    assert all(packed_matrix_gemm(n) is not None for n in opt_einsums)

    feeds = _random_symmetric_feeds(prog, seed=99)
    ref = execute(prog, feeds).outputs
    got = execute(optimized, feeds).outputs
    for key in ref:
        np.testing.assert_allclose(got[key], ref[key], atol=1e-12, rtol=1e-11)
