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
    # Default exact pipeline must NOT rewrite based on tolerance-checked symmetry.
    exact_default = optimize(prog)
    assert exact_default.outputs["sym_t"].op == "transpose"
    assert exact_default.outputs["anti_t"].op == "transpose"

    # Explicit algebraic opt-in eliminates symmetry-identity transposes while
    # preserving antisymmetric transposes.
    rewritten = optimize(prog, allow_algebraic_contraction_rewrites=True)
    assert rewritten.outputs["sym_t"] is sym_mat
    assert rewritten.outputs["anti_t"].op == "transpose"

    feeds = _random_symmetric_feeds(prog, seed=11)
    ref = execute(prog, feeds).outputs
    got = execute(rewritten, feeds).outputs
    np.testing.assert_allclose(got["sym_t"], ref["sym_t"], atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(got["anti_t"], ref["anti_t"], atol=1e-14, rtol=0.0)

    # Tolerance-checked asymmetric input (within interpreter 1e-11 gate) remains
    # bit-exact under the default exact pipeline.
    slightly_asym = np.zeros((3, 3), dtype=np.float64)
    slightly_asym[0, 1] = 5e-12
    asym_feeds = {"s": slightly_asym, "a": np.zeros((3, 3), dtype=np.float64)}
    ref_asym = execute(prog, asym_feeds).outputs
    got_exact = execute(exact_default, asym_feeds).outputs
    np.testing.assert_array_equal(got_exact["sym_t"], ref_asym["sym_t"])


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

    # Default exact pipeline keeps symmetry/scale-lifted contractions distinct.
    assert _count_op(optimize(prog), "einsum") == 4

    optimized = optimize(prog, reassociate_contractions=True)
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
        from generativeqc_compiler.tensor import transpose_program
        from generativeqc_compiler.tensor.complexity import reassociate_einsums

        primal = df_lambda.build_ccsd_program(
            2, 3, form="shared", diagnostics=False, external_virtual_correction=True
        )
        raw_transpose = transpose_program(
            primal,
            ("singles_residual", "doubles_residual"),
            inputs=("t1", "t2"),
        ).program
        prog = reassociate_einsums(raw_transpose, max_intermediate_axes={"virtual": 2})
        # Also verify the production retained_response_programs entry is already
        # fully optimized (no redundant contractions left for a second pass).
        prod_entry = df_lambda.retained_response_programs(2, 3)["transpose"]
        assert _count_op(
            optimize(prod_entry, allow_algebraic_contraction_rewrites=True), "einsum"
        ) == _count_op(prod_entry, "einsum")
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


def test_default_pipeline_does_not_reassociate_rational_coefficients() -> None:
    """Scale lifting is gated behind reassociation opt-in so default optimize stays bit-exact."""
    s = IndexSpace("s", "occupied", 1)
    i = Index("i", s)
    a = input_tensor("a", TensorSpec((i,), role="input"))
    b = input_tensor("b", TensorSpec((i,), role="input"))
    e1 = einsum("i,i->i", a, b, coefficient=Fraction(1, 10))
    e2 = einsum("i,i->i", a, b, coefficient=Fraction(3, 10))
    diff = add(e1, e2, coefficients=(Fraction(3, 1), Fraction(-1, 1)))
    scaled = add(diff, coefficients=(Fraction(1 << 54, 1),))
    prog = Program({"out": scaled})

    feeds = {"a": np.array([1.0]), "b": np.array([1.0])}
    ref = execute(prog, feeds).outputs["out"]
    opt_exact = optimize(prog)
    assert _count_op(opt_exact, "einsum") == 2
    np.testing.assert_array_equal(execute(opt_exact, feeds).outputs["out"], ref)

    opt_reassoc = optimize(prog, reassociate_contractions=True)
    assert _count_op(opt_reassoc, "einsum") == 1


def test_scale_lifting_skips_overflowing_consumer_coefficients() -> None:
    """Keep separate producer scales when combined consumer coefficient overflows float64."""
    s = IndexSpace("s", "occupied", 1)
    i = Index("i", s)
    a = input_tensor("a", TensorSpec((i,), role="input"))
    b = input_tensor("b", TensorSpec((i,), role="input"))
    e1 = einsum("i,i->i", a, b, coefficient=Fraction(10**200, 1))
    e2 = einsum("i,i->i", a, b, coefficient=Fraction(1, 1))
    out = add(e1, e2, coefficients=(Fraction(10**200, 1), Fraction(1, 1)))
    prog = Program({"out": out})

    opt = optimize(prog, reassociate_contractions=True)
    assert _count_op(opt, "einsum") == 2
    feeds = {"a": np.array([1e-100]), "b": np.array([1e-100])}
    ref = execute(prog, feeds).outputs["out"]
    got = execute(opt, feeds).outputs["out"]
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0.0)


def test_deep_view_chain_liftability_does_not_hit_recursion_limit() -> None:
    """Iterative liftability handles >1000 alternating view nodes without RecursionError."""
    from generativeqc_compiler.tensor.ir import gather

    o = IndexSpace("o", "occupied", 2)
    i, j = Index("i", o), Index("j", o)
    a = input_tensor("a", TensorSpec((i, j), role="input"))
    b = input_tensor("b", TensorSpec((i, j), role="input"))
    e1 = einsum("ij,jk->ik", a, b, coefficient=Fraction(2, 1))
    e2 = einsum("ij,jk->ik", a, b, coefficient=Fraction(3, 1))
    cur1 = e1
    cur2 = e2
    for _ in range(550):
        cur1 = transpose(cur1, (1, 0))
        cur1 = gather(cur1, 0, (1, 0))
        cur2 = transpose(cur2, (1, 0))
        cur2 = gather(cur2, 0, (1, 0))
    prog = Program({"out": add(cur1, cur2, coefficients=(1, 1))})
    opt = optimize(prog, reassociate_contractions=True)
    assert _count_op(opt, "einsum") == 1


def test_multi_use_transpose_folding_preserves_direct_swap_gemm_layout() -> None:
    """Do not fold a packing transpose that enables direct-swap CUDA GEMM."""
    from types import SimpleNamespace

    from generativeqc_compiler.tensor.cuda_gemm import direct_gemm_kind, gemm_contract

    o = IndexSpace("o", "occupied", 2)
    v = IndexSpace("v", "virtual", 3)
    i, j, k, m = Index("i", o), Index("j", o), Index("k", v), Index("m", v)
    src = input_tensor("src", TensorSpec((i, k, m), role="input"))
    b1 = input_tensor("b1", TensorSpec((k, j), role="input"))
    b2 = input_tensor("b2", TensorSpec((k, j), role="input"))
    packed = transpose(src, (0, 2, 1))  # (i, m, k)
    g1 = einsum("imk,kj->jim", packed, b1)
    g2 = einsum("imk,kj->jim", packed, b2)
    prog = Program({"g1": g1, "g2": g2})

    def _is_direct(node: object) -> bool:
        g = gemm_contract(node)
        assert g is not None
        layouts = tuple(
            SimpleNamespace(order=tuple(range(len(lbl))))
            for lbl in (g.a_labels, g.b_labels, g.output_labels)
        )
        return direct_gemm_kind(g, layouts) is not None

    assert all(_is_direct(n) for n in prog.live_nodes if n.op == "einsum")
    opt = optimize(prog)
    assert _count_op(opt, "transpose") == 1
    assert all(_is_direct(n) for n in opt.live_nodes if n.op == "einsum")


def test_scale_lifting_screens_underflow_fp32_and_exponential_rational_growth() -> None:
    """Scale lifting rejects underflow-to-zero, FP32 overflow, and bit-budget blowup."""
    s = IndexSpace("s", "occupied", 1)
    i = Index("i", s)
    a64 = input_tensor("a64", TensorSpec((i,), dtype="float64", role="input"))
    b64 = input_tensor("b64", TensorSpec((i,), dtype="float64", role="input"))

    # Underflow-to-zero in FP64: 1e-200 * 1e-200 = 1e-400 -> 0.0.
    u1 = einsum("i,i->i", a64, b64, coefficient=Fraction(1, 10**200))
    u2 = einsum("i,i->i", a64, b64, coefficient=Fraction(1, 1))
    underflow_prog = Program(
        {"out": add(u1, u2, coefficients=(Fraction(1, 10**200), Fraction(0, 1)))}
    )
    opt_underflow = optimize(underflow_prog, reassociate_contractions=True)
    assert _count_op(opt_underflow, "einsum") == 2
    feeds64 = {"a64": np.array([1e150]), "b64": np.array([1e150])}
    np.testing.assert_allclose(
        execute(opt_underflow, feeds64).outputs["out"],
        execute(underflow_prog, feeds64).outputs["out"],
        rtol=1e-12,
        atol=0.0,
    )

    # Overflow in FP32: 1e20 * 1e20 = 1e40 > FLT_MAX (fits FP64, overflows FP32).
    a32 = input_tensor("a32", TensorSpec((i,), dtype="float32", role="input"))
    b32 = input_tensor("b32", TensorSpec((i,), dtype="float32", role="input"))
    f1 = einsum("i,i->i", a32, b32, coefficient=Fraction(10**20, 1))
    f2 = einsum("i,i->i", a32, b32, coefficient=Fraction(1, 1))
    fp32_prog = Program(
        {"out": add(f1, f2, coefficients=(Fraction(10**20, 1), Fraction(1, 1)))}
    )
    opt_fp32 = optimize(fp32_prog, reassociate_contractions=True)
    assert _count_op(opt_fp32, "einsum") == 2
    feeds32 = {
        "a32": np.array([1e-15], dtype=np.float32),
        "b32": np.array([1e-15], dtype=np.float32),
    }
    got32 = execute(opt_fp32, feeds32).outputs["out"]
    assert np.isfinite(got32).all()

    # Downstream einsum consumer must NOT absorb producer scale past a product.
    c64 = input_tensor("c64", TensorSpec((i,), dtype="float64", role="input"))
    p_scaled = einsum("i,i->i", a64, b64, coefficient=Fraction(1, 10**200))
    p_unit = einsum("i,i->i", a64, b64, coefficient=Fraction(1, 1))
    downstream = einsum("i,i->i", p_scaled, c64)
    prod_prog = Program({"u": p_unit, "d": downstream})
    opt_prod = optimize(prod_prog, reassociate_contractions=True)
    assert _count_op(opt_prod, "einsum") == 3
    prod_feeds = {
        "a64": np.array([1e100]),
        "b64": np.array([1e100]),
        "c64": np.array([1e200]),
    }
    got_d = execute(opt_prod, prod_feeds).outputs["d"]
    assert np.isfinite(got_d).all()
    np.testing.assert_allclose(got_d, np.array([1e200]), rtol=1e-12, atol=0.0)

    # Empty-n direct-NN GEMM (mij,ij->m) must keep its packing transpose.
    o_mv = IndexSpace("o", "occupied", 2)
    v_mv = IndexSpace("v", "virtual", 3)
    i_mv, j_mv, m_mv = Index("im", o_mv), Index("jm", o_mv), Index("m", v_mv)
    mv_src = input_tensor("mv_src", TensorSpec((i_mv, m_mv, j_mv), role="input"))
    mv_b1 = input_tensor("mv_b1", TensorSpec((i_mv, j_mv), role="input"))
    mv_b2 = input_tensor("mv_b2", TensorSpec((i_mv, j_mv), role="input"))
    mv_packed = transpose(mv_src, (1, 0, 2))  # (m, i, j)
    mv_prog = Program(
        {
            "m1": einsum("mij,ij->m", mv_packed, mv_b1),
            "m2": einsum("mij,ij->m", mv_packed, mv_b2),
        }
    )
    assert _count_op(optimize(mv_prog), "transpose") == 1


def test_exact_mode_preserves_multi_axis_reduction_order_and_singleton_direct_gemm() -> (
    None
):
    """Exact mode must not reorder multi-axis reductions or break singleton direct-swap GEMM."""
    o = IndexSpace("o", "occupied", 2)
    i, j = Index("i", o), Index("j", o)
    a = input_tensor("a", TensorSpec((i, j), role="input"))
    b = input_tensor("b", TensorSpec((i, j), role="input"))
    c = input_tensor("c", TensorSpec((i, j), role="input"))

    # Multi-axis transpose folding changes reduction order on A=[[1e16,-1e16],[1,0]].
    at = transpose(a, (1, 0))
    t_prog = Program({"r1": einsum("ij,ij->", at, b), "r2": einsum("ij,ij->", at, c)})
    opt_t = optimize(t_prog)
    assert _count_op(opt_t, "transpose") == 1
    feeds_t = {
        "a": np.array([[1e16, -1e16], [1.0, 0.0]]),
        "b": np.ones((2, 2)),
        "c": np.ones((2, 2)),
    }
    np.testing.assert_array_equal(
        execute(opt_t, feeds_t).outputs["r1"], execute(t_prog, feeds_t).outputs["r1"]
    )

    # Operand swap on ij,ji-> vs ji,ij-> also changes reduction traversal order.
    s_prog = Program({"r1": einsum("ij,ji->", a, b), "r2": einsum("ji,ij->", b, a)})
    opt_s = optimize(s_prog)
    assert _count_op(opt_s, "einsum") == 2

    # Singleton axis i (extent 1) in abki,kj->jabi still qualifies for direct-swap GEMM.
    one = IndexSpace("one", "occupied", 1)
    v = IndexSpace("v", "virtual", 3)
    s1 = Index("s1", one)
    a_idx, b_idx, k_idx, j_idx = (
        Index("a", v),
        Index("b", v),
        Index("k", v),
        Index("j", o),
    )
    src = input_tensor("src", TensorSpec((a_idx, k_idx, b_idx, s1), role="input"))
    x1 = input_tensor("x1", TensorSpec((k_idx, j_idx), role="input"))
    x2 = input_tensor("x2", TensorSpec((k_idx, j_idx), role="input"))
    packed = transpose(src, (0, 2, 1, 3))  # (a, b, k, s1)
    sg_prog = Program(
        {
            "g1": einsum("abki,kj->jabi", packed, x1),
            "g2": einsum("abki,kj->jabi", packed, x2),
        }
    )
    assert _count_op(optimize(sg_prog), "transpose") == 1


def test_distributive_factoring_exact_commutativity_and_transpose_alignment() -> None:
    """Factor shared operands across binary commutativity, symmetries, and axis alignment."""
    o = IndexSpace("o", "occupied", 3)
    v = IndexSpace("v", "virtual", 4)
    i, j, k = Index("i", o), Index("j", o), Index("k", o)
    a, b = Index("a", v), Index("b", v)

    l_int = input_tensor("l_int", TensorSpec((i, a, j, b), role="input"))
    t2 = input_tensor("t2", TensorSpec((k, j, a, b), role="input"))
    f_ov = input_tensor("f_ov", TensorSpec((i, a), role="input"))
    u1 = input_tensor("u1", TensorSpec((k, a), role="input"))
    u2 = input_tensor("u2", TensorSpec((k, a), role="input"))
    sym_m = input_tensor(
        "sym_m", TensorSpec((i, j), symmetries=(Symmetry((1, 0), 1),), role="input")
    )

    # 1. Spin-adapted Coulomb-Exchange pair: 2*einsum(L, T) - einsum(L, T_swap).
    #    Transpose-aligned factoring reduces 2 O(O^3 V^2) contractions to 1.
    e_coul = einsum("iajb,kjab->ik", l_int, t2, coefficient=Fraction(2, 1))
    e_exch = einsum("iajb,kjba->ik", l_int, t2, coefficient=Fraction(-1, 1))
    # 2. Binary-commutative exact factoring inside a nested AD-style add chain.
    e_f1 = einsum("ia,ka->ik", f_ov, u1, coefficient=Fraction(3, 2))
    e_f2 = einsum("ka,ia->ik", u2, f_ov, coefficient=Fraction(-1, 2))
    # 3. Symmetry-aware shared factor: einsum(sym_m, u1) + einsum(sym_m^T, u2).
    e_s1 = einsum("ij,ja->ia", sym_m, u1)
    e_s2 = einsum("ji,ja->ia", sym_m, u2)

    nested_sum = add(add(add(e_coul, e_exch), e_f1), e_f2)
    prog = Program({"ik": nested_sum, "ia": add(e_s1, e_s2)})

    # Default exact mode must NOT reassociate or factor.
    exact = optimize(prog)
    assert _count_op(exact, "einsum") == 6

    # Algebraic opt-in factors all three pairs (6 -> 3 contractions) with parity.
    opt = optimize(prog, reassociate_contractions=True)
    assert _count_op(opt, "einsum") == 3

    # Idempotence under repeated optimization.
    opt2 = optimize(opt, reassociate_contractions=True)
    assert opt2.logical_hash == opt.logical_hash

    feeds = _random_symmetric_feeds(prog, seed=131)
    ref = execute(prog, feeds).outputs
    got = execute(opt, feeds).outputs
    for key in ref:
        np.testing.assert_allclose(got[key], ref[key], atol=1e-13, rtol=1e-13)


def test_distributive_factoring_preserves_gemm_layout_and_precision_contracts() -> None:
    """Factoring preserves packed GEMM layouts, precision contracts, and rejects unprofitable splits."""
    from generativeqc_compiler.tensor.native_dynamic import packed_matrix_gemm

    o = IndexSpace("o", "occupied", 3)
    v = IndexSpace("v", "virtual", 4)
    i = Index("i", o)
    a, b = Index("a", v), Index("b", v)

    m_a = input_tensor("m_a", TensorSpec((i, a), role="input"))
    m_b1 = input_tensor("m_b1", TensorSpec((a, b), role="input"))
    m_b2 = input_tensor("m_b2", TensorSpec((a, b), role="input"))
    m_b3 = input_tensor("m_b3", TensorSpec((b, a), role="input"))

    # Packed GEMM pair + transpose-aligned peer -> single packed GEMM.
    g1 = einsum("ia,ab->ib", m_a, m_b1)
    g2 = einsum("ia,ab->ib", m_a, m_b2)
    g3 = einsum("ia,ba->ib", m_a, m_b3)
    prog = Program({"out": add(g1, g2, g3)})

    opt = optimize(prog, reassociate_contractions=True)
    opt_einsums = [n for n in opt.live_nodes if n.op == "einsum"]
    assert len(opt_einsums) == 1
    assert packed_matrix_gemm(opt_einsums[0]) is not None
    feeds = _random_symmetric_feeds(prog, seed=149)
    np.testing.assert_allclose(
        execute(opt, feeds).outputs["out"],
        execute(prog, feeds).outputs["out"],
        atol=1e-13,
        rtol=1e-13,
    )

    # Explicit precision contract on one term blocks factoring it with an uncontracted term.
    mixed = lower_precision(
        Program({"out": add(g1, g2)}),
        {
            Program({"out": add(g1, g2)}).debug_names[g1]: PrecisionDirective(
                "float32",
                "float32",
                "float64",
                qualification="test-distributive-precision-contract",
            )
        },
    )
    mixed_opt = optimize(mixed, allow_algebraic_contraction_rewrites=True)
    assert _count_op(mixed_opt, "einsum") == 2

    # Unprofitable 2-term elementwise dot product (work_deg == other_deg, m == 2)
    # must NOT materialize a full-size sum buffer.
    d1 = input_tensor("d1", TensorSpec((i, a, b), role="input"))
    d2 = input_tensor("d2", TensorSpec((i, a, b), role="input"))
    w = input_tensor("w", TensorSpec((i, a, b), role="input"))
    dot_prog = Program(
        {"s": add(einsum("iab,iab->", w, d1), einsum("iab,iab->", w, d2))}
    )
    assert _count_op(optimize(dot_prog, reassociate_contractions=True), "einsum") == 2

    # 3+ term zero-transpose dot product (as in CCSD(T) triples) IS profitable.
    d3 = input_tensor("d3", TensorSpec((i, a, b), role="input"))
    dot3_prog = Program(
        {
            "s": add(
                einsum("iab,iab->", w, d1),
                einsum("iab,iab->", w, d2),
                einsum("iab,iab->", w, d3),
            )
        }
    )
    dot3_opt = optimize(dot3_prog, reassociate_contractions=True)
    assert _count_op(dot3_opt, "einsum") == 1
    feeds_d3 = _random_symmetric_feeds(dot3_prog, seed=163)
    np.testing.assert_allclose(
        execute(dot3_opt, feeds_d3).outputs["s"],
        execute(dot3_prog, feeds_d3).outputs["s"],
        atol=1e-13,
        rtol=1e-13,
    )


def test_algebraic_add_normalization_guards_overflow_cancellation_and_liveness() -> (
    None
):
    """Nested add flattening guards rational overflow, preserves zero-weight inputs, and bounds wide sums."""
    o = IndexSpace("o", "occupied", 2)
    v = IndexSpace("v", "virtual", 3)
    i, j = Index("i", o), Index("j", o)
    a, b = Index("a", v), Index("b", v)

    # Overflowing nested product (1e200 * 1e200) must NOT flatten.
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    y = input_tensor("y", TensorSpec((j, a), role="input"))
    e1 = einsum("ij,ja->ia", x, y)
    e2 = einsum("ij,ja->ia", x, y, coefficient=Fraction(2, 1))
    inner = add(e1, e2, coefficients=(Fraction(10**200, 1), Fraction(1, 1)))
    outer = add(inner, e2, coefficients=(Fraction(10**200, 1), Fraction(1, 1)))
    ovf_prog = Program({"out": outer})
    ovf_opt = optimize(ovf_prog, reassociate_contractions=True)
    feeds_ovf = {"x": np.full((2, 2), 1e-150), "y": np.full((2, 3), 1e-150)}
    assert np.isfinite(execute(ovf_opt, feeds_ovf).outputs["out"]).all()

    # Wide AD-style accumulation tree of 10 distinct contractions gets re-chained
    # into bounded live-window steps (each add has <= 4 operands) with exact parity.
    ws = [input_tensor(f"w{k}", TensorSpec((i, a), role="input")) for k in range(10)]
    vs = [input_tensor(f"v{k}", TensorSpec((a, b), role="input")) for k in range(10)]
    terms = [einsum("ia,ab->ib", ws[k], vs[k]) for k in range(10)]
    acc = terms[0]
    for term in terms[1:]:
        acc = add(acc, term)
    wide_prog = Program({"out": acc})
    wide_opt = optimize(wide_prog, reassociate_contractions=True)
    assert all(len(n.inputs) <= 4 for n in wide_opt.live_nodes if n.op == "add")
    feeds_w = _random_symmetric_feeds(wide_prog, seed=179)
    np.testing.assert_allclose(
        execute(wide_opt, feeds_w).outputs["out"],
        execute(wide_prog, feeds_w).outputs["out"],
        atol=1e-13,
        rtol=1e-13,
    )
    # Re-chaining is idempotent under repeated algebraic optimization.
    wide_opt2 = optimize(wide_opt, reassociate_contractions=True)
    assert wide_opt2.logical_hash == wide_opt.logical_hash


def test_multi_method_df_and_triples_distributive_factoring_parity() -> None:
    """Verify substantial contraction reductions and exact parity across DF-CCSD, DF-UCCSD, and (T) triples."""
    from generativeqc_compiler.cc import (
        df_equations,
        df_hoist,
        triples_response,
        uccsd_df_core,
    )

    cases = [
        (
            "df_hoist_core",
            df_hoist.build_df_auxiliary_reduction_programs(2, 3).core,
            10,
        ),
        (
            "df_virtual_factor_vjp",
            df_equations.build_df_virtual_response_programs(2, 3).factor_vjp.program,
            15,
        ),
        (
            "uccsd_df_ovvv",
            uccsd_df_core.build_df_uccsd_ovvv_tile_program(2, 1, 3, 3, 4),
            5,
        ),
        ("triples_response", triples_response.build_triples_program(2, 3), 20),
    ]
    for label, prog, min_saved in cases:
        without_canon = optimize(
            prog,
            reassociate_contractions=True,
            disabled_passes=("contraction_canonicalization",),
        )
        baseline_einsums = _count_op(rewrite(without_canon, "exact_cse"), "einsum")
        optimized = optimize(prog, reassociate_contractions=True)
        optimized_einsums = _count_op(optimized, "einsum")
        assert baseline_einsums - optimized_einsums >= min_saved, (
            f"{label}: expected >={min_saved} saved, got {baseline_einsums}->{optimized_einsums}"
        )
        feeds = _random_symmetric_feeds(prog, seed=197)
        ref = execute(prog, feeds).outputs
        got = execute(optimized, feeds).outputs
        for key in ref:
            np.testing.assert_allclose(got[key], ref[key], atol=1e-12, rtol=1e-11)


def test_algebraic_passes_preserve_precision_domain_symmetry_definitions_and_packed_gemm() -> (
    None
):
    """Regression suite covering adversarial precision, domain, symmetry, definition, overflow, and GEMM cases."""
    from generativeqc_compiler.tensor import divide, exp, multiply
    from generativeqc_compiler.tensor.native_dynamic import packed_matrix_gemm

    o = IndexSpace("o", "occupied", 2)
    v = IndexSpace("v", "virtual", 3)
    i, j, k = Index("i", o), Index("j", o), Index("k", o)
    a, b, c = Index("a", v), Index("b", v), Index("c", v)

    m1 = input_tensor("m1", TensorSpec((i, j), role="input"))
    m2 = input_tensor("m2", TensorSpec((j, k), role="input"))
    m3 = input_tensor("m3", TensorSpec((j, k), role="input"))
    sym_m = input_tensor(
        "sym_m", TensorSpec((i, k), symmetries=(Symmetry((1, 0), 1),), role="input")
    )

    # 1. Exact cancellation must retain precision-bound and domain-erroring subgraphs.
    e_bound = einsum("ij,jk->ik", m1, m2)
    e_other = einsum("ij,jk->ik", m1, m3)
    prec_prog = Program(
        {"out": add(e_bound, e_bound, e_other, coefficients=(1, -1, 1))}
    )
    mixed = lower_precision(
        prec_prog,
        {
            prec_prog.debug_names[e_bound]: PrecisionDirective(
                "float32", "float32", "float64", qualification="test-cancel-prec"
            )
        },
    )
    mixed_opt = optimize(mixed, allow_algebraic_contraction_rewrites=True)
    feeds_m = _random_symmetric_feeds(prec_prog, seed=211)
    np.testing.assert_allclose(
        execute(mixed_opt, feeds_m).outputs["out"],
        execute(mixed, feeds_m).outputs["out"],
        atol=1e-6,
        rtol=1e-6,
    )

    # Cancellation with indirect precision-bound ancestor via transpose & factoring.
    t_bound = transpose(e_bound, (1, 0))
    prec_t_prog = Program(
        {"out": add(t_bound, t_bound, e_other, coefficients=(1, -1, 1))}
    )
    mixed_t = lower_precision(
        prec_t_prog,
        {
            prec_t_prog.debug_names[e_bound]: PrecisionDirective(
                "float32", "float32", "float64", qualification="test-cancel-prec-t"
            )
        },
    )
    optimize(mixed_t, allow_algebraic_contraction_rewrites=True)

    # Domain error (divide by zero) must NOT be silently dropped by cancellation.
    zero = input_tensor("zero", TensorSpec((i, k), role="input"))
    bad = divide(e_bound, zero)
    div_prog = Program({"out": add(bad, bad, e_other, coefficients=(1, -1, 1))})
    div_opt = optimize(div_prog, reassociate_contractions=True)
    with pytest.raises(ValueError, match="zero"):
        execute(
            div_opt,
            {**feeds_m, "zero": np.zeros((2, 2), dtype=np.float64)},
        )

    # 2. Cancellation alongside symmetric operand must satisfy Node spec validation.
    sym_cancel_prog = Program(
        {"out": add(e_bound, e_bound, sym_m, coefficients=(1, -1, 1))}
    )
    sym_cancel_opt = optimize(sym_cancel_prog, reassociate_contractions=True)
    feeds_sc = _random_symmetric_feeds(sym_cancel_prog, seed=223)
    np.testing.assert_allclose(
        execute(sym_cancel_opt, feeds_sc).outputs["out"],
        execute(sym_cancel_prog, feeds_sc).outputs["out"],
        atol=1e-13,
        rtol=1e-13,
    )

    # 3. Retained definitions & dead consumers must keep exact scaled values under bisection.
    e_scaled = einsum("ij,jk->ik", m1, m2, coefficient=Fraction(2, 1))
    e_unit = einsum("ij,jk->ik", m1, m2, coefficient=Fraction(1, 1))
    dead_mul = multiply(e_scaled, m3)
    def_prog = Program(
        {"out": add(e_scaled, e_unit)},
        definitions=(e_scaled, dead_mul),
    )
    bisected = optimize(
        def_prog,
        reassociate_contractions=True,
        disabled_passes=("dead_nodes",),
        stop_after="contraction_canonicalization",
    )
    feeds_def = {**_random_symmetric_feeds(def_prog, seed=227), "m3": feeds_m["m3"]}
    np.testing.assert_allclose(
        execute(Program({"d": bisected.definitions[0]}), feeds_def).outputs["d"],
        execute(Program({"d": e_scaled}), feeds_def).outputs["d"],
        atol=1e-13,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        execute(Program({"d": bisected.definitions[1]}), feeds_def).outputs["d"],
        execute(Program({"d": dead_mul}), feeds_def).outputs["d"],
        atol=1e-13,
        rtol=1e-13,
    )

    # 4. Non-combinable overflowing duplicates must stay in original order without overflow.
    d1 = einsum("ij,jk->ik", m1, m2)
    d2 = einsum("ij,jk->ik", m1, m3)
    sub_ovf = add(d1, d2, coefficients=(Fraction(10**308, 1), Fraction(-(10**308), 1)))
    outer_ovf = add(sub_ovf, d1, coefficients=(Fraction(1, 1), Fraction(10**308, 1)))
    ovf_order_prog = Program({"out": outer_ovf})
    ovf_order_opt = optimize(ovf_order_prog, reassociate_contractions=True)
    ones_feeds = {
        "m1": np.array([[0.5, 0.5], [0.5, 0.5]]),
        "m2": np.array([[1.0, 1.0], [1.0, 1.0]]),
        "m3": np.array([[1.0, 1.0], [1.0, 1.0]]),
    }
    got_ovf = execute(ovf_order_opt, ones_feeds).outputs["out"]
    assert np.isfinite(got_ovf).all()
    np.testing.assert_allclose(
        got_ovf, execute(ovf_order_prog, ones_feeds).outputs["out"], rtol=1e-12
    )

    # 5. Identical distinct einsums merge before factoring; disabled exact_cse preserves exp(m1).
    e_dup_a = einsum("ij,jk->ik", m1, m2)
    e_dup_b = einsum("ij,jk->ik", m1, m2)
    exp_a = exp(m1)
    exp_b = exp(m1)
    dedup_prog = Program({"sum": add(e_dup_a, e_dup_b), "exps": add(exp_a, exp_b)})
    dedup_opt = optimize(
        dedup_prog,
        reassociate_contractions=True,
        disabled_passes=("exact_cse", "post_fold_exact_cse"),
    )
    assert _count_op(dedup_opt, "einsum") == 1
    assert _count_op(dedup_opt, "exp") == 2

    # 6. Materialized packed-GEMM transpose shared operand factors cleanly at tier 0
    #    (both homogeneous packed and mixed packed+unpacked groups).
    t4 = input_tensor("t4", TensorSpec((i, a, j, b), role="input"))
    x3 = input_tensor("x3", TensorSpec((i, j, c), role="input"))
    y3 = input_tensor("y3", TensorSpec((i, j, c), role="input"))
    packed_t4 = transpose(t4, (1, 3, 0, 2))
    hom_packed = Program(
        {
            "out": add(
                einsum("abij,ijc->abc", packed_t4, x3),
                einsum("abij,ijc->abc", packed_t4, y3),
            )
        }
    )
    hom_opt = optimize(hom_packed, reassociate_contractions=True)
    hom_eins = [n for n in hom_opt.live_nodes if n.op == "einsum"]
    assert len(hom_eins) == 1
    assert packed_matrix_gemm(hom_eins[0]) is not None

    mix_packed = Program(
        {
            "out": add(
                einsum("abij,ijc->abc", packed_t4, x3),
                einsum("iajb,ijc->abc", t4, y3),
            )
        }
    )
    mix_opt = optimize(mix_packed, reassociate_contractions=True)
    mix_eins = [n for n in mix_opt.live_nodes if n.op == "einsum"]
    assert len(mix_eins) == 1
    assert packed_matrix_gemm(mix_eins[0]) is not None
    feeds_p4 = _random_symmetric_feeds(mix_packed, seed=233)
    np.testing.assert_allclose(
        execute(mix_opt, feeds_p4).outputs["out"],
        execute(mix_packed, feeds_p4).outputs["out"],
        atol=1e-13,
        rtol=1e-13,
    )
