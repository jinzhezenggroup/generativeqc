"""Tests for virtual-aware alias-safe in-place donation and tail-block arena reuse."""

from __future__ import annotations

import ctypes
import os
import typing
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.common.paths import asset_path as compiler_asset_path
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    execute,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    slice_tensor,
    sqrt,
    transpose,
)
from generative_compiler.tensor.cpu_resident_emit import pack_cpu_resident_bundle
from generative_compiler.tensor.cuda_plan import (
    TensorSchedule,
    aligned,
    plan_cuda,
)
from generative_compiler.tensor.ir import concat
from generativeqc_compiler.cc.lambda_equations import build_lambda_programs

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _run_cpu_resident(
    program: Program,
    feeds: dict[str, np.ndarray],
    schedule: TensorSchedule,
    tmp_path: Path,
    native_cxx: typing.Any,
) -> tuple[typing.Any, dict[str, np.ndarray]]:
    plan = plan_cuda(program, TARGET, schedule=schedule)
    sa = plan.storage_analysis()
    assert sa.peak_by_space["device"] <= plan.arena_bytes
    bundle = pack_cpu_resident_bundle(plan)
    src = tmp_path / "model.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    so = native_cxx.build_shared(
        [src],
        tmp_path / "model.so",
        compile_args=[
            "-std=c++17",
            "-O2",
            "-I",
            str(compiler_asset_path("src/tensor/cpu_resident_runtime.hpp").parent),
        ],
    )
    lib = ctypes.CDLL(str(so))
    lib.gqc_model_create.restype = ctypes.c_void_p
    lib.gqc_model_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_model_arena_ptr.argtypes = [ctypes.c_void_p]
    lib.gqc_model_arena_ptr.restype = ctypes.c_void_p
    lib.gqc_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.gqc_model_load_weights.restype = ctypes.c_int
    lib.gqc_model_run.argtypes = [ctypes.c_void_p]
    lib.gqc_model_run.restype = ctypes.c_int

    handle = lib.gqc_model_create()
    assert handle
    try:
        weights = bundle.weights_blob
        if weights:
            wbuf = (ctypes.c_ubyte * len(weights)).from_buffer_copy(weights)
            assert lib.gqc_model_load_weights(handle, wbuf, len(weights)) == 0
        arena_addr = lib.gqc_model_arena_ptr(handle)
        for name, entry in bundle.manifest["dynamic_inputs"].items():
            raw = np.ascontiguousarray(
                feeds[name], dtype=np.dtype(entry["dtype"])
            ).tobytes()
            assert len(raw) == entry["nbytes"]
            ctypes.memmove(arena_addr + entry["arena_offset"], raw, len(raw))
        assert lib.gqc_model_run(handle) == 0
        outputs: dict[str, np.ndarray] = {}
        for name, entry in bundle.manifest["outputs"].items():
            buf = (ctypes.c_ubyte * entry["nbytes"])()
            ctypes.memmove(buf, arena_addr + entry["arena_offset"], entry["nbytes"])
            outputs[name] = (
                np.frombuffer(buf, dtype=np.dtype(entry["dtype"]))
                .reshape(entry["shape"])
                .copy()
            )
        return plan, outputs
    finally:
        lib.gqc_model_destroy(handle)


def _assert_live_buffers_disjoint(plan: typing.Any) -> None:
    """Verify no two simultaneously live materialized buffers overlap in the arena."""
    live: dict[int, tuple[int, int]] = {}
    for i, step in enumerate(plan.steps):
        for prev in tuple(live):
            if plan.steps[prev].last_use < i:
                live.pop(prev)
        if step.virtual:
            continue
        size = aligned(step.node.spec.size * step.node.spec.itemsize)
        if step.donated_from is not None:
            donor_start, donor_size = live.pop(step.donated_from)
            assert donor_start == step.offset
            assert donor_size == size
        if size:
            end = step.offset + size
            assert end <= plan.arena_bytes
            for other_start, other_size in live.values():
                assert end <= other_start or other_start + other_size <= step.offset
            live[i] = (step.offset, size)


def test_virtual_broadcast_and_deep_fused_chain_donation(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """In-place donation works alongside views=True and fuse=True."""
    m, n = _idx("m", 64), _idx("n", 64)
    x = input_tensor("x", TensorSpec((m, n), role="input"))
    b = input_tensor("b", TensorSpec((n,), role="input"))
    w = input_tensor("w", TensorSpec((m,), role="input"))
    h = add(x, broadcast(b, (m, n), (1,)))
    for k in range(20):
        bcast = broadcast(
            b if k % 2 == 0 else w,
            (m, n),
            (1 if k % 2 == 0 else 0,),
        )
        h = add(multiply(h, h), bcast)
        h = sqrt(add(multiply(h, h), broadcast(w, (m, n), (0,))))
    prog = Program({"out": h})

    vf = TensorSchedule(views=True, fuse=True, inplace_donation=False)
    vf_donate = TensorSchedule(views=True, fuse=True, inplace_donation=True)
    plan_vf = plan_cuda(prog, TARGET, schedule=vf)
    rng = np.random.default_rng(7)
    feeds = {
        "x": rng.uniform(0.05, 0.2, size=(64, 64)),
        "b": rng.uniform(0.01, 0.05, size=(64,)),
        "w": rng.uniform(0.01, 0.05, size=(64,)),
    }
    plan_don, actual = _run_cpu_resident(prog, feeds, vf_donate, tmp_path, native_cxx)
    expected = execute(prog, feeds).outputs

    _assert_live_buffers_disjoint(plan_don)
    assert any(step.virtual for step in plan_don.steps)
    assert sum(step.donated_from is not None for step in plan_don.steps) >= 2
    assert plan_don.arena_bytes < plan_vf.arena_bytes
    assert plan_vf.arena_bytes - plan_don.arena_bytes >= aligned(64 * 64 * 8)
    np.testing.assert_allclose(actual["out"], expected["out"], rtol=1e-12, atol=1e-12)


def test_alias_hazard_rejects_nonflat_donor_but_allows_flat_sibling(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """add(t, transpose(t)) must never donate t; flat sibling c may still donate."""
    i, j = _idx("i", 32), _idx("j", 32)
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    y = input_tensor("y", TensorSpec((i, j), role="input"))
    # Force t and c to materialize (each has a side reduction consumer) before
    # mixed, while making mixed depend on both side reductions via broadcast so
    # t and c both have last_use == mixed.
    t = exp(add(x, x))
    c = exp(add(y, y))
    side_t = reduce_sum(t, (0, 1))
    side_c = reduce_sum(c, (0, 1))
    side_bias = broadcast(add(side_t, side_c), (i, j), ())
    mixed = add(add(t, multiply(transpose(t, (1, 0)), c)), side_bias)
    prog = Program({"mixed": mixed, "side_t": side_t, "side_c": side_c})

    sched = TensorSchedule(views=True, fuse=True, inplace_donation=True)
    rng = np.random.default_rng(13)
    feeds = {
        "x": rng.normal(scale=0.3, size=(32, 32)),
        "y": rng.normal(scale=0.3, size=(32, 32)),
    }
    plan, actual = _run_cpu_resident(prog, feeds, sched, tmp_path, native_cxx)
    expected = execute(prog, feeds).outputs

    _assert_live_buffers_disjoint(plan)
    out_idx = dict(plan.outputs)["mixed"]
    out_step = plan.steps[out_idx]
    # t is read through a virtual transpose (non-flat) so it must never be
    # donated; c is materialized and read only flatly so it IS donated!
    transpose_sources = {
        step.inputs[0]
        for step in plan.steps
        if step.virtual and step.node.op == "transpose"
    }
    assert transpose_sources, "expected virtual transpose in test program"
    assert out_step.donated_from is not None
    assert out_step.donated_from not in transpose_sources
    np.testing.assert_allclose(
        actual["mixed"], expected["mixed"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        actual["side_t"], expected["side_t"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        actual["side_c"], expected["side_c"], rtol=1e-13, atol=1e-13
    )


def test_alias_hazard_rejects_slice_and_reshape_self_reads(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Self-reads through virtual slice or reshape must never donate the donor."""
    n = _idx("n", 16)
    m = _idx("m", 32)
    x = input_tensor("x", TensorSpec((m,), role="input"))
    a = exp(x)
    # Force a to materialize via two consumers, then consume a both flatly and
    # through reshape + transpose (cross-element view).
    a2d = reshape(a, (n, _idx("k", 2)))
    a2d_t = transpose(a2d, (1, 0))
    a_flat_perm = reshape(a2d_t, (m,))
    out_perm = add(a, a_flat_perm)
    # Also test same-shape self-read through virtual slice + concat (swapped halves):
    # b and out_slice share identical shape (32,), so only nonflat_reads prevents
    # donating b into out_slice.
    b = exp(add(x, x))
    s_lo = slice_tensor(b, ((0, 16),))
    s_hi = slice_tensor(b, ((16, 32),))
    b_swapped = concat((s_hi, s_lo), 0, m)
    out_slice = add(b, b_swapped)
    prog = Program({"out_perm": out_perm, "out_slice": out_slice})

    sched = TensorSchedule(views=True, fuse=True, inplace_donation=True)
    rng = np.random.default_rng(19)
    feeds = {"x": rng.normal(scale=0.3, size=(32,))}
    plan, actual = _run_cpu_resident(prog, feeds, sched, tmp_path, native_cxx)
    expected = execute(prog, feeds).outputs

    _assert_live_buffers_disjoint(plan)
    out_perm_idx = dict(plan.outputs)["out_perm"]
    out_slice_idx = dict(plan.outputs)["out_slice"]
    assert plan.steps[out_perm_idx].donated_from is None
    assert plan.steps[out_slice_idx].donated_from is None
    np.testing.assert_allclose(
        actual["out_perm"], expected["out_perm"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        actual["out_slice"], expected["out_slice"], rtol=1e-13, atol=1e-13
    )


def test_earlier_dead_view_alias_still_permits_later_flat_donation(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """A view alias whose last use precedes step i does not block donating at step i."""
    i, j = _idx("i", 32), _idx("j", 32)
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    b = input_tensor("b", TensorSpec((j,), role="input"))
    t = exp(x)
    # Earlier consumer uses virtual transpose(t).
    earlier = reduce_sum(multiply(transpose(t, (1, 0)), x), (0, 1))
    # Final consumer depends on earlier (via broadcast) so earlier strictly
    # precedes final, while reading t flatly only.
    final = add(
        t,
        add(broadcast(b, (i, j), (1,)), broadcast(earlier, (i, j), ())),
    )
    prog = Program({"earlier": earlier, "final": final})

    sched = TensorSchedule(views=True, fuse=True, inplace_donation=True)
    rng = np.random.default_rng(23)
    feeds = {
        "x": rng.normal(scale=0.25, size=(32, 32)),
        "b": rng.normal(scale=0.25, size=(32,)),
    }
    plan, actual = _run_cpu_resident(prog, feeds, sched, tmp_path, native_cxx)
    expected = execute(prog, feeds).outputs

    _assert_live_buffers_disjoint(plan)
    final_idx = dict(plan.outputs)["final"]
    assert plan.steps[final_idx].donated_from is not None
    np.testing.assert_allclose(
        actual["earlier"], expected["earlier"], rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        actual["final"], expected["final"], rtol=1e-13, atol=1e-13
    )


def test_tail_block_extension_avoids_hole_below_capacity(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Extending a coalesced tail free block avoids abandoning holes below capacity."""
    n1, n2, n2b, n3 = _idx("n1", 32), _idx("n2", 64), _idx("n2b", 64), _idx("n3", 128)
    x = input_tensor("x", TensorSpec((n1,), role="input"))
    # Step 1: allocate 32*64*8=16 KiB (offset after input).
    s1 = broadcast(exp(x), (n1, n2), (0,))
    # Force materialization via views=False so s1 (16 KiB) sits at the tail,
    # then dies when s2 (32 KiB) is allocated, and then s2 dies when s3 (64 KiB)
    # is allocated.
    s2 = broadcast(reduce_sum(s1, (0,)), (n2, n2b), (0,))
    s3 = broadcast(reduce_sum(s2, (0,)), (n2b, n3), (0,))
    prog = Program({"out": reduce_sum(s3, (0, 1))})

    sched = TensorSchedule(views=False, fuse=False)
    feeds = {"x": np.linspace(0.1, 0.5, 32)}
    plan, actual = _run_cpu_resident(prog, feeds, sched, tmp_path, native_cxx)
    expected = execute(prog, feeds).outputs

    _assert_live_buffers_disjoint(plan)
    # Without tail extension, s1 (16 KiB) and s2 (32 KiB) leave abandoned holes
    # below capacity (~115,712 B). With tail extension, s2 is already dead when
    # s3 (64 KiB) is allocated, so arena_bytes stays tightly bounded near
    # input(256) + s3(65536) + small 1D reductions (~66,304 B).
    input_bytes = aligned(32 * 8)
    s3_bytes = aligned(64 * 128 * 8)
    assert plan.arena_bytes <= input_bytes + s3_bytes + aligned(64 * 8) * 2
    np.testing.assert_allclose(actual["out"], expected["out"], rtol=1e-12, atol=1e-12)


def test_lambda_programs_reduce_arena_with_views_fuse_and_donation() -> None:
    """Real CC Lambda VJP/JVP/primal plans strictly reduce arena with vf+donation."""
    lams = build_lambda_programs(4, 8)
    vf = TensorSchedule(views=True, fuse=True, inplace_donation=False)
    vf_don = TensorSchedule(views=True, fuse=True, inplace_donation=True)
    for prog in (lams.primal, lams.residual_vjp.program, lams.residual_jvp.program):
        p_vf = plan_cuda(prog, TARGET, schedule=vf)
        p_don = plan_cuda(prog, TARGET, schedule=vf_don)
        _assert_live_buffers_disjoint(p_don)
        peak_don = p_don.storage_analysis().peak_by_space["device"]
        peak_vf = p_vf.storage_analysis().peak_by_space["device"]
        assert peak_don <= p_don.arena_bytes
        assert sum(s.donated_from is not None for s in p_don.steps) > 0
        assert p_don.arena_bytes <= p_vf.arena_bytes
        if peak_don < peak_vf:
            assert p_don.arena_bytes < p_vf.arena_bytes


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") != "1",
    reason="requires explicit allocated-GPU opt-in",
)
def test_virtual_inplace_donation_executes_on_cuda(tmp_path: Path) -> None:
    """Real-GPU CUDA execution parity for virtual-aware donation & alias rejection."""
    from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generative_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda
    from generativeqc.profiles import find_nvcc

    nvcc = find_nvcc()
    assert nvcc is not None
    arch = os.environ.get("GENERATIVEQC_TENSOR_ARCH", "sm_120")
    compiler = CudaCompilerAdapter(nvcc, cuda_target_info(arch))
    sched = TensorSchedule(
        views=True, fuse=True, inplace_donation=True, elements_per_thread=4
    )

    i, j = _idx("i", 64), _idx("j", 64)
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    b = input_tensor("b", TensorSpec((j,), role="input"))
    # Deep fused + broadcast chain + alias-hazard transpose branch in one program.
    h = add(x, broadcast(b, (i, j), (1,)))
    for _ in range(18):
        h = add(multiply(h, h), broadcast(b, (i, j), (1,)))
    t = exp(add(x, x))
    mixed = add(t, transpose(t, (1, 0)))
    prog = Program({"deep": h, "mixed": mixed})

    plan = plan_cuda(prog, compiler.target, schedule=sched)
    _assert_live_buffers_disjoint(plan)
    assert plan.storage_analysis().peak_by_space["device"] <= plan.arena_bytes
    assert sum(step.donated_from is not None for step in plan.steps) >= 1

    compiled = compile_cuda(plan, compiler, tmp_path / "cuda_cache")
    rng = np.random.default_rng(31)
    feeds = {
        "x": rng.uniform(-0.2, 0.2, size=(64, 64)),
        "b": rng.uniform(0.01, 0.05, size=(64,)),
    }
    expected = execute(prog, feeds).outputs
    with PreparedCuda(plan, compiled) as prepared:
        actual = prepared.execute(feeds).outputs
    np.testing.assert_allclose(actual["deep"], expected["deep"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        actual["mixed"], expected["mixed"], rtol=1e-13, atol=1e-13
    )
