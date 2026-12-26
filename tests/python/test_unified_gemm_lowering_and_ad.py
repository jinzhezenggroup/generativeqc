"""Tests for unified backend-neutral tensor/gemm_lowering.py and AD elision."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc_compiler.tensor.ad_program import (
    linearize,
    transpose_program,
)
from generativeqc_compiler.tensor.cpu import _classify_binary_einsum, emit_cpu
from generativeqc_compiler.tensor.cuda_gemm import direct_gemm_kind, gemm_contract
from generativeqc_compiler.tensor.gemm_lowering import match_direct_gemm
from generativeqc_compiler.tensor.interpreter import execute
from generativeqc_compiler.tensor.ir import (
    Node,
    add,
    einsum,
    input_tensor,
    reshape,
    transpose,
)
from generativeqc_compiler.tensor.native_dynamic_common import (
    packed_batched_matrix_gemm,
    packed_direct_gemm,
    packed_matrix_gemm,
)
from generativeqc_compiler.tensor.native_dynamic_cpu import _classify_cpu_gemm
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeShapeSpec,
    _packed_gemm_recipe,
    pack_gemm_contractions,
)
from generativeqc_compiler.tensor.types import Index, IndexSpace, TensorSpec


def _space(name: str, size: int, kind: str = "virtual") -> IndexSpace:
    return IndexSpace(name, kind, size)


def _idx(name: str, space: IndexSpace) -> Index:
    return Index(name, space)


def _in(name: str, indices: tuple[Index, ...], *, diff: bool = False) -> Node:
    return input_tensor(name, TensorSpec(indices, role="input", differentiable=diff))


def test_match_direct_gemm_permuted_groups_swapped_and_singletons() -> None:
    """Verify intra-group permutations, swapped output, k-order, and singleton flags."""
    o_sp = _space("o", 2, "occupied")
    v_sp = _space("v", 3, "virtual")
    q_sp = _space("q", 2, "batch")
    s1_sp = _space("s1", 1, "virtual")

    o1, o2 = _idx("o1", o_sp), _idx("o2", o_sp)
    v1, v2, v3 = _idx("v1", v_sp), _idx("v2", v_sp), _idx("v3", v_sp)
    q = _idx("q", q_sp)
    s1 = _idx("s1", s1_sp)

    # Consistent intra-group permuted K=(k,l) and M=(b,a) -> direct-NN
    a = _in("a", (v1, v2, o1, o2))
    b = _in("b", (o1, o2, v1, v2))
    node = einsum("bakl,klcd->bacd", a, b)
    c = gemm_contract(node)
    assert c is not None
    m = match_direct_gemm(c, ignore_singletons=False, allow_swap=True)
    assert m is not None
    assert not m.swapped and m.kind == "direct-NN"

    # Mismatched intra-group K order (kl vs lk) must NOT match
    bad = einsum("bakl,lkcd->bacd", a, b)
    c_bad = gemm_contract(bad)
    assert c_bad is not None
    assert match_direct_gemm(c_bad, ignore_singletons=False, allow_swap=True) is None

    # Swapped output with permuted M and N groups -> direct-swap-NT
    a2 = _in("a2", (q, o1, o2, v1))
    b2 = _in("b2", (q, v1, v2, v3))
    swapped_node = einsum("qijc,qdec->qdeij", a2, b2)
    c_sw = gemm_contract(swapped_node)
    assert c_sw is not None
    m_sw = match_direct_gemm(c_sw, ignore_singletons=False, allow_swap=True)
    assert m_sw is not None
    assert m_sw.swapped and m_sw.kind == "direct-swap-NT"
    assert match_direct_gemm(c_sw, ignore_singletons=False, allow_swap=False) is None

    # Singleton batch axis sitting between M and K: ignored only when ignore_singletons=True
    a_s = _in("a_s", (v1, s1, o1))
    b_s = _in("b_s", (s1, o1, v2))
    n_s = einsum("asd,sdf->saf", a_s, b_s)
    c_s = gemm_contract(n_s)
    assert c_s is not None
    assert match_direct_gemm(c_s, ignore_singletons=False) is None
    m_s = match_direct_gemm(c_s, ignore_singletons=True)
    assert m_s is not None and m_s.kind == "direct-NN"
    assert (
        direct_gemm_kind(
            c_s,
            (
                SimpleNamespace(order=(0, 1, 2)),
                SimpleNamespace(order=(0, 1, 2)),
                SimpleNamespace(order=(0, 1, 2)),
            ),
        )
        == "direct-NN"
    )

    # preserve_k_order rejects consistently reversed physical K order (3, 2)
    # while preserve_k_order=False accepts it as direct-NN.
    n_rk = einsum(
        "abij,ij->ab",
        _in("x", (v1, v2, o1, o2)),
        _in("y", (o1, o2)),
    )
    c_rk = gemm_contract(n_rk)
    assert c_rk is not None
    m_rk_relaxed = match_direct_gemm(
        c_rk,
        a_labels=(0, 1, 3, 2),
        b_labels=(3, 2),
        output_labels=(0, 1),
        preserve_k_order=False,
    )
    assert m_rk_relaxed is not None and m_rk_relaxed.kind == "direct-NN"
    assert (
        match_direct_gemm(
            c_rk,
            a_labels=(0, 1, 3, 2),
            b_labels=(3, 2),
            output_labels=(0, 1),
            preserve_k_order=True,
        )
        is None
    )


def test_backends_share_zero_pack_permuted_and_swapped_gemms() -> None:
    """Verify cpu, native_dynamic_cpu, native_dynamic_common, and runtime_aot agree."""
    o_sp = _space("o", 2, "occupied")
    v_sp = _space("v", 3, "virtual")
    q_sp = _space("q", 2, "batch")

    o1, o2 = _idx("o1", o_sp), _idx("o2", o_sp)
    v1 = _idx("v1", v_sp)
    q = _idx("q", q_sp)

    a = _in("a", (v1, o1, o2))
    b = _in("b", (v1, o1, o2))
    # Normal output C[n, m] = A[n, k] @ B[m, k]^T vs swapped output C[m, n]
    normal_nt = einsum("nij,mij->nm", a, b)
    swapped_out = einsum("nij,mij->mn", a, b)

    # 1. native_dynamic_common
    pm = packed_matrix_gemm(normal_nt)
    assert pm is not None and pm[:2] == ("N", "T")
    assert packed_matrix_gemm(swapped_out) is None
    direct_sw = packed_direct_gemm(swapped_out, allow_swap=True)
    assert (
        direct_sw is not None
        and direct_sw.swapped
        and (direct_sw.ta, direct_sw.tb) == ("N", "T")
    )

    # Batched swapped output
    ba = _in("ba", (q, v1, o1))
    bb = _in("bb", (q, o1, v1))
    bsw = einsum("qik,qkj->qji", ba, bb)
    assert packed_batched_matrix_gemm(bsw) is None
    bdirect = packed_direct_gemm(bsw, allow_swap=True)
    assert (
        bdirect is not None
        and bdirect.batched
        and bdirect.swapped
        and (bdirect.ta, bdirect.tb) == ("T", "T")
    )

    # 2. native_dynamic_cpu zero-pack classification
    cls_sw = _classify_cpu_gemm(swapped_out)
    assert cls_sw is not None
    _, _, _, pack_a, pack_b, swap_out, unpack_c = cls_sw
    assert (pack_a, pack_b, swap_out, unpack_c) == (False, False, True, False)

    # 3. runtime_aot pack_gemm_contractions inserts ZERO transposes
    prog = Program({"out": swapped_out})
    packed = pack_gemm_contractions(prog)
    assert not any(n.op == "transpose" for n in packed.live_nodes)
    shape_spec = RuntimeShapeSpec(
        dimensions=("o", "v"),
        dimension_for_index=lambda idx: "o" if idx.space.kind == "occupied" else "v",
    )
    recipe = _packed_gemm_recipe(packed.outputs["out"], shape_spec)
    assert recipe is not None and not recipe.a_trans and recipe.b_trans

    # 4. cpu.py classification + emission + interpreter parity against numpy
    rng = np.random.default_rng(42)
    arr_a = rng.normal(size=(3, 2, 2))
    arr_b = rng.normal(size=(3, 2, 2))
    cls_cpu = _classify_binary_einsum(swapped_out, preserve_reduction_order=False)
    assert cls_cpu is not None and cls_cpu[0] == "gemm" and cls_cpu[1] is True
    cpu_src, _ = emit_cpu(prog)
    assert "tensor_cpu_gemm_f64" in cpu_src
    actual = execute(prog, {"a": arr_a, "b": arr_b}).outputs["out"]
    expected = np.einsum("nij,mij->mn", arr_a, arr_b)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)


def test_ad_program_elides_unit_scales_identity_views_and_flattens_sums() -> None:
    """Verify AD JVP/VJP elision reduces graph size while keeping exact numerical parity."""
    v_sp = _space("v", 3, "virtual")
    v1, v2 = _idx("v1", v_sp), _idx("v2", v_sp)
    x = _in("x", (v1, v2), diff=True)
    y = _in("y", (v1, v2), diff=True)
    # Build expression with identity transpose/reshape and multi-consumer x
    t0 = transpose(x, (0, 1))
    r0 = reshape(x, (v1, v2))
    p1 = einsum("ik,kj->ij", t0, y)
    p2 = einsum("ik,kj->ij", y, r0)
    p3 = add(x, p1, p2, coefficients=(1, 1, 2))
    prog = Program({"out": p3})

    vjp = transpose_program(prog, inputs=("x", "y"), cotangent_outputs=("out",))
    jvp = linearize(prog, tangent_inputs=("x", "y"), outputs=("out",))

    # No AD-generated single-operand unit-scale add or identity transpose should remain.
    # Only the original primal identity transpose `t0` (used by `p1`) may appear once.
    for ad_prog in (vjp.program, jvp.program):
        id_transposes = [
            n
            for n in ad_prog.live_nodes
            if n.op == "transpose"
            and n.attrs["axes"] == tuple(range(len(n.attrs["axes"])))
        ]
        assert len(id_transposes) <= 1
        for n in ad_prog.live_nodes:
            if n.op == "add" and len(n.inputs) == 1:
                assert n.attrs["coefficients"][0] != (1, 1)

    rng = np.random.default_rng(7)
    vx = rng.normal(size=(3, 3))
    vy = rng.normal(size=(3, 3))
    dx = rng.normal(size=(3, 3))
    dy = rng.normal(size=(3, 3))
    bar = rng.normal(size=(3, 3))

    jvp_out = execute(jvp.program, {"x": vx, "y": vy, "d_x": dx, "d_y": dy}).outputs[
        "d_out"
    ]
    vjp_out = execute(vjp.program, {"x": vx, "y": vy, "bar_out": bar}).outputs
    lhs = float(np.sum(bar * jvp_out))
    rhs = float(np.sum(vjp_out["bar_x"] * dx) + np.sum(vjp_out["bar_y"] * dy))
    assert lhs == pytest.approx(rhs, rel=1e-13, abs=1e-13)

    # Folded single-operand scaled adds must not leak into vjp.program.nodes
    primal_set = set(prog.nodes)
    for n in vjp.program.nodes:
        if n in primal_set:
            continue
        if n.op == "add" and len(n.inputs) == 1:
            assert n in vjp.program.live_nodes


def test_runtime_aot_still_folds_transposes_and_generators_match_cuda_bindings() -> (
    None
):
    """Verify pack_gemm_contractions folds transpose inputs and CUDA generators reserve exact counts."""
    v_sp = _space("v", 3, "virtual")
    v1, v2 = _idx("v1", v_sp), _idx("v2", v_sp)
    x = _in("x", (v1, v2))
    y = _in("y", (v1, v2))
    # Foldable transpose input into a direct-layout contraction must still be folded
    node = einsum("mk,kn->mn", transpose(x, (1, 0)), y)
    packed = pack_gemm_contractions(Program({"out": node}))
    assert not any(n.op == "transpose" for n in packed.live_nodes)
    shape_spec = RuntimeShapeSpec(
        dimensions=("v",),
        dimension_for_index=lambda _idx: "v",
    )
    recipe = _packed_gemm_recipe(packed.outputs["out"], shape_spec)
    assert recipe is not None and recipe.a_trans and not recipe.b_trans

    # RHF frame response host storage reservation must match emitted CUDA bindings exactly
    from tools import generate_rhf_frame_response as rhf_gen

    hdr = rhf_gen.cuda_header()
    src = rhf_gen.cuda_source()
    total_reserved = sum(
        len(rhf_gen.prepared_recipes(p)) for p in rhf_gen.programs().values()
    )
    assert src.count(".execute(") == total_reserved == 28
    assert (
        f"storage_bytes({len(rhf_gen.prepared_recipes(rhf_gen.programs()['weights']))})"
        in hdr
    )
