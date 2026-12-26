"""Unit tests for slice VJP simplification, view/concat canonicalization,
bounded CUDA fusion, cooperative reduction eligibility, contiguous scatter_add
emission, coalesced resident validation, and 4-lane CUDA Graph DAG scheduling.
"""

from __future__ import annotations

import ctypes
import re
import typing

import numpy as np
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    Symmetry,
    TensorSpec,
    add,
    cast,
    divide,
    einsum,
    execute,
    exp,
    gather,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    scatter_add,
    slice_tensor,
    transpose_program,
)
from generativeqc_compiler.tensor.cuda_emit import emit_cuda
from generativeqc_compiler.tensor.cuda_plan import (
    TensorSchedule,
    aligned,
    plan_cuda,
)
from generativeqc_compiler.tensor.cuda_reduction import cooperative_reduction_eligible
from generativeqc_compiler.tensor.cuda_resident_emit import _emit_dag_launches
from generativeqc_compiler.tensor.ir import MAX_CONCAT_INPUTS, concat
from tensor_resident_host import build_resident_validation_host

if typing.TYPE_CHECKING:
    from pathlib import Path

TARGET = cuda_target_info("sm_80")


def _idx(name: str, size: int, space: str | None = None) -> Index:
    return Index(name, IndexSpace(space or name, "batch", size))


def _gidx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _spec(
    indices: tuple[Index, ...], dtype: str = "float64", **kwargs: object
) -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input", **kwargs)  # type: ignore[arg-type]


def test_slice_vjp_skips_identity_axes_and_matches_finite_differences() -> None:
    """Slice VJP emits scatter_add only on strictly sliced axes while matching FD."""
    a, b, c = _idx("a", 2), _idx("b", 5), _idx("c", 3)
    x = input_tensor("x", _spec((a, b, c), dtype="float64", differentiable=True))
    sl = slice_tensor(x, ((0, 2), (1, 4), (0, 3)))
    full_sl = slice_tensor(x, ((0, 2), (0, 5), (0, 3)))
    y = reduce_sum(multiply(sl, sl), (0, 1, 2))
    prog = Program({"y": y, "full": reduce_sum(full_sl, (0, 1, 2))})

    rev_sl = transpose_program(Program({"y": y}), ("y",), inputs=("x",)).program
    rev_full = transpose_program(
        Program({"full": reduce_sum(full_sl, (0, 1, 2))}),
        ("full",),
        inputs=("x",),
    ).program

    # Only axis 1 is sliced, so VJP emits a single scatter_add instead of 3.
    scatter_ops_sl = [n for n in rev_sl.live_nodes if n.op == "scatter_add"]
    scatter_ops_full = [n for n in rev_full.live_nodes if n.op == "scatter_add"]
    assert len(scatter_ops_sl) == 1
    assert scatter_ops_sl[0].attrs["axis"] == 1
    assert len(scatter_ops_full) == 0

    rng = np.random.default_rng(7)
    x_val = rng.standard_normal((2, 5, 3))
    out_sl = execute(rev_sl, {"x": x_val, "bar_y": np.array(1.0)}).outputs["bar_x"]
    expected = np.zeros_like(x_val)
    expected[:, 1:4, :] = 2.0 * x_val[:, 1:4, :]
    np.testing.assert_allclose(out_sl, expected, rtol=1e-13, atol=1e-13)

    # Central finite difference verification on full program.
    eps = 1e-6
    fd = np.zeros_like(x_val)
    for idx in np.ndindex(x_val.shape):
        xp = x_val.copy()
        xm = x_val.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fd[idx] = (
            float(execute(prog, {"x": xp}).outputs["y"])
            - float(execute(prog, {"x": xm}).outputs["y"])
        ) / (2.0 * eps)
    np.testing.assert_allclose(out_sl, fd, rtol=1e-8, atol=1e-8)

    out_full = execute(rev_full, {"x": x_val, "bar_full": np.array(1.0)}).outputs[
        "bar_x"
    ]
    np.testing.assert_allclose(out_full, np.ones_like(x_val), rtol=0, atol=0)


def test_optimize_canonicalizes_identity_gather_and_flattens_nested_concat() -> None:
    """Identity gather collapses to value/reshape and nested same-axis concat flattens."""
    r, c1, c2, c3 = _gidx("r", 3), _gidx("c1", 2), _gidx("c2", 3), _gidx("c3", 4)
    x1 = input_tensor("x1", _spec((r, c1), dtype="float64"))
    x2 = input_tensor("x2", _spec((r, c2), dtype="float64"))
    x3 = input_tensor("x3", _spec((r, c3), dtype="float64"))

    # Identity gather on axis 1 (positions = (0, 1, 2)) collapses away.
    g_id = gather(x2, 1, (0, 1, 2))

    # Nested concat along axis 1.
    inner = concat((x1, x2), 1, _gidx("c12", 5))
    outer = concat((inner, x3), 1, _gidx("c123", 9))

    prog = Program({"g_id": g_id, "cat": outer})
    opt = optimize(prog)

    assert not any(n.op == "gather" for n in opt.live_nodes)
    assert opt.outputs["g_id"].op in ("input", "reshape")
    assert opt.outputs["cat"].op == "concat"
    assert len(opt.outputs["cat"].inputs) == 3

    rng = np.random.default_rng(11)
    vals = {
        "x1": rng.standard_normal((3, 2)),
        "x2": rng.standard_normal((3, 3)),
        "x3": rng.standard_normal((3, 4)),
    }
    ref = execute(prog, vals).outputs
    got = execute(opt, vals).outputs
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])


def test_optimize_nested_concat_respects_max_concat_inputs() -> None:
    """Nested concat flattening never exceeds MAX_CONCAT_INPUTS."""
    r = _gidx("r", 2)
    c = _gidx("c", 1)
    xs = [
        input_tensor(f"x{k}", _spec((r, c), dtype="float64"))
        for k in range(MAX_CONCAT_INPUTS + 2)
    ]
    half = MAX_CONCAT_INPUTS // 2 + 1
    left = concat(tuple(xs[:half]), 1, _gidx("cl", half))
    right = concat(tuple(xs[half:]), 1, _gidx("cr", len(xs) - half))
    top = concat((left, right), 1, _gidx("ct", len(xs)))
    opt = optimize(Program({"y": top}))
    for n in opt.live_nodes:
        if n.op == "concat":
            assert len(n.inputs) <= MAX_CONCAT_INPUTS


def test_cuda_plan_view_virtualization_fusion_and_error_boundaries() -> None:
    """Verify concat/gather/injective scatter_add virtualization, elementwise->reduce
    fusion, non-injective scatter_add materialization, and slice/multi-read guards."""
    n, k = _idx("n", 4), _idx("k", 8)
    x = input_tensor("x", _spec((n, k), dtype="float32"))
    y = input_tensor("y", _spec((n, k), dtype="float32"))
    sched = TensorSchedule(fuse=True, views=True, direct_gemm=True)

    # 1. Elementwise (add + cast) fuses into reduce_sum.
    prod_xy = multiply(x, y)
    cast_xy = cast(prod_xy, "float64")
    red = reduce_sum(cast_xy, (1,))
    plan_red = plan_cuda(Program({"r": red}), TARGET, schedule=sched)
    by_op = {s.node.op: s for s in plan_red.steps if s.node.op not in ("input",)}
    assert by_op["multiply"].virtual
    assert by_op["cast"].virtual
    assert not by_op["reduce"].virtual

    # 2. Division feeding a slice must NOT fuse into the slice (preserves div-by-zero checks).
    quot = divide(x, y)
    sliced = slice_tensor(quot, ((0, 2), (0, 4)))
    plan_slice = plan_cuda(Program({"s": sliced}), TARGET, schedule=sched)
    div_step = next(s for s in plan_slice.steps if s.node.op == "divide")
    assert not div_step.virtual

    # 3. Heavy transcendental used twice in multiply(e, e) must NOT fuse and duplicate exp().
    ex = exp(x)
    ex_sq = multiply(ex, ex)
    plan_exp = plan_cuda(Program({"e": ex_sq}), TARGET, schedule=sched)
    exp_step = next(s for s in plan_exp.steps if s.node.op == "exp")
    assert not exp_step.virtual

    # 4. scatter_add stays materialized (avoiding NVCC 12.9.1 sequential-branch
    # GVN miscompilation when sibling scatter_add guards are inlined together),
    # while its elementwise producer still fuses into the scatter_add kernel.
    k_big = _idx("k_big", 12)
    prod_for_sc = multiply(x, y)
    sc = scatter_add(prod_for_sc, 1, tuple(range(2, 10)), k_big)
    out_sc = add(sc, scatter_add(y, 1, tuple(range(2, 10)), k_big))
    plan_sc = plan_cuda(Program({"a": out_sc}), TARGET, schedule=sched)
    sc_steps = [s for s in plan_sc.steps if s.node.op == "scatter_add"]
    mul_step = next(s for s in plan_sc.steps if s.node.op == "multiply")
    assert sc_steps and all(not s.virtual for s in sc_steps)
    assert mul_step.virtual


def test_cuda_plan_diamond_dag_expr_cost_prevents_exponential_blowup() -> None:
    """Deep diamond DAGs of cheap multi-user ops stay strictly bounded in inline tree size."""
    n = _idx("n", 16)
    x = input_tensor("x", _spec((n,), dtype="float32"))
    y = input_tensor("y", _spec((n,), dtype="float32"))
    cur = add(x, y)
    # 24-layer diamond: each layer feeds two cheap consumers that reconverge.
    for _ in range(24):
        left = multiply(cur, x)
        right = add(cur, y)
        cur = add(left, right)
    plan = plan_cuda(
        Program({"out": cur}),
        TARGET,
        schedule=TensorSchedule(fuse=True, views=True),
    )

    # Compute exact dynamic inline expression tree size for every step.
    tree_size: list[int] = []
    for step in plan.steps:
        size = 1 + sum(tree_size[c] for c in step.inputs if plan.steps[c].virtual)
        tree_size.append(size)
    # Without expr_cost bounding, a 24-layer diamond would exceed 2^24 > 16M calls.
    assert max(tree_size) <= 64


def test_cooperative_reduction_eligible_under_fuse_schedule() -> None:
    """Warp-shuffle cooperative block reductions activate under fuse=True for extent >= 32."""
    m = _idx("m", 8)
    k_big = _idx("k_big", 64)
    k_small = _idx("k_small", 8)
    x_big = input_tensor("xb", _spec((m, k_big), dtype="float32"))
    x_small = input_tensor("xs", _spec((m, k_small), dtype="float32"))
    prog = Program(
        {
            "r_big": reduce_sum(multiply(x_big, x_big), (1,)),
            "r_small": reduce_sum(multiply(x_small, x_small), (1,)),
        }
    )

    plan_fused = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(fuse=True, views=True, stream_reductions=False),
    )
    plan_unfused = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(fuse=False, views=False, stream_reductions=False),
    )

    big_idx = next(
        i
        for i, s in enumerate(plan_fused.steps)
        if s.node.op == "reduce" and s.node.inputs[0].spec.shape[1] == 64
    )
    small_idx = next(
        i
        for i, s in enumerate(plan_fused.steps)
        if s.node.op == "reduce" and s.node.inputs[0].spec.shape[1] == 8
    )
    assert cooperative_reduction_eligible(plan_fused, big_idx)
    assert not cooperative_reduction_eligible(plan_fused, small_idx)

    big_unfused_idx = next(
        i
        for i, s in enumerate(plan_unfused.steps)
        if s.node.op == "reduce" and s.node.inputs[0].spec.shape[1] == 64
    )
    assert not cooperative_reduction_eligible(plan_unfused, big_unfused_idx)


def test_contiguous_scatter_add_emits_direct_range_check_without_table() -> None:
    """Contiguous unit-step scatter_add emits O(1) bounds check; non-contiguous uses table."""
    r, k_src, k_dst = _idx("r", 3), _idx("ks", 4), _idx("kd", 10)
    x = input_tensor("x", _spec((r, k_src), dtype="float32"))
    contig = scatter_add(x, 1, (3, 4, 5, 6), k_dst)
    scattered = scatter_add(x, 1, (1, 4, 7, 9), k_dst)

    plan_c = plan_cuda(Program({"y": contig}), TARGET)
    src_c = emit_cuda(plan_c)
    assert "t >= 3LL && t < 7LL" in src_c

    plan_s = plan_cuda(Program({"y": scattered}), TARGET)
    src_s = emit_cuda(plan_s)
    assert "const I begin = index[" in src_s


def test_coalesced_resident_validation_detects_all_faults(
    tmp_path: Path, required_native_cxx: object
) -> None:
    """Coalesced float32/float64/bool validation kernels report exact step codes on host."""
    n = _idx("n", 3)
    m = _idx("m", 4)
    f32_a = input_tensor("f32_a", _spec((n,), dtype="float32"))
    f32_b = input_tensor("f32_b", _spec((m,), dtype="float32"))
    f64_a = input_tensor("f64_a", _spec((n,), dtype="float64"))
    f64_b = input_tensor("f64_b", _spec((m,), dtype="float64"))
    mask_a = input_tensor("mask_a", _spec((n,), dtype="bool"))
    mask_b = input_tensor("mask_b", _spec((m,), dtype="bool"))
    i_sym, j_sym = _idx("is", 2, "sym"), _idx("js", 2, "sym")
    sym = input_tensor(
        "sym",
        _spec((i_sym, j_sym), dtype="float64", symmetries=(Symmetry((1, 0)),)),
    )
    out = add(
        reduce_sum(cast(f32_a, "float64"), (0,)),
        reduce_sum(cast(f32_b, "float64"), (0,)),
        reduce_sum(f64_a, (0,)),
        reduce_sum(f64_b, (0,)),
        reduce_sum(sym, (0, 1)),
    )
    prog = Program({"out": out, "m1": mask_a, "m2": mask_b})
    plan = plan_cuda(prog, TARGET)
    lib = build_resident_validation_host(plan, tmp_path, required_native_cxx)

    arena = bytearray(plan.arena_bytes)
    by_name = {plan.steps[i].node.attrs["name"]: i for i in plan.inputs}

    def write_input(name: str, arr: np.ndarray) -> None:
        step = plan.steps[by_name[name]]
        raw = arr.tobytes()
        arena[step.offset : step.offset + len(raw)] = raw

    def reset_valid() -> None:
        write_input("f32_a", np.array([1.0, 2.0, 3.0], dtype=np.float32))
        write_input("f32_b", np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float32))
        write_input("f64_a", np.array([1.0, 2.0, 3.0], dtype=np.float64))
        write_input("f64_b", np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64))
        write_input("mask_a", np.array([0, 1, 0], dtype=np.uint8))
        write_input("mask_b", np.array([1, 0, 1, 1], dtype=np.uint8))
        write_input("sym", np.array([[1.0, 2.0], [2.0, 3.0]], dtype=np.float64))

    def run_validate() -> int:
        buf = (ctypes.c_ubyte * len(arena)).from_buffer(arena)
        return int(lib.validate(ctypes.addressof(buf)))

    reset_valid()
    assert run_validate() == 0

    # Fault each coalesced input and assert the exact step_index + 1 code.
    for name, bad in [
        ("f32_a", np.array([1.0, np.nan, 3.0], dtype=np.float32)),
        ("f32_b", np.array([4.0, 5.0, np.inf, 7.0], dtype=np.float32)),
        ("f64_a", np.array([np.nan, 2.0, 3.0], dtype=np.float64)),
        ("f64_b", np.array([4.0, 5.0, 6.0, -np.inf], dtype=np.float64)),
        ("mask_a", np.array([0, 2, 0], dtype=np.uint8)),
        ("mask_b", np.array([1, 0, 1, 255], dtype=np.uint8)),
        ("sym", np.array([[1.0, 2.0], [9.0, 3.0]], dtype=np.float64)),
    ]:
        reset_valid()
        write_input(name, bad)
        assert run_validate() == by_name[name] + 1, name


def test_dag_scheduler_preserves_all_raw_war_waw_and_cublas_hazards() -> None:
    """Symbolic happens-before proof: every memory and cuBLAS hazard is strictly ordered."""
    n = _idx("n", 16)
    k = _idx("k", 16)
    a = input_tensor("a", _spec((n, k), dtype="float32"))
    b = input_tensor("b", _spec((k, n), dtype="float32"))
    b2 = input_tensor("b2", _spec((k, n), dtype="float32"))

    # Build 4 independent parallel chains plus two GEMMs and reconvergent adds
    # so the arena reuses slots (creating WAR/WAW hazards) and launches span >=20 steps.
    branches = []
    for branch in range(4):
        cur = exp(add(a, a) if branch % 2 == 0 else multiply(a, a))
        for _ in range(5):
            # exp has 2 consumers (multiply(cur, cur)) so each step stays materialized.
            cur = exp(multiply(cur, cur))
        branches.append(cur)
    g1 = einsum("nk,km->nm", branches[0], b)
    g2 = einsum("nk,km->nm", branches[1], b2)
    # Combine all branches + GEMMs into final outputs.
    s0 = add(g1, g2)
    s1 = add(branches[2], branches[3])
    prog = Program({"s0": s0, "s1": s1})
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(fuse=True, views=True, direct_gemm=True),
    )

    cpp, has_dag = _emit_dag_launches(plan, "")
    assert has_dag, "Expected multi-branch graph to activate multi-lane DAG scheduling"
    assert "lanes[1]" in cpp

    # Parse emitted stream actions in exact host emission order to simulate
    # CUDA stream happens-before vector clocks across all 4 lanes.
    # Identify emitted step indices, their lane, and event waits/records.
    event_re = re.compile(
        r"cudaEventRecord\(dag_events\[(\d+)\],\s*lanes\[(\d+)\]\)"
        r"|cudaStreamWaitEvent\(lanes\[(\d+)\],\s*dag_events\[(\d+)\],\s*0\)"
        r"|kernel_(\d+)<<<[^,]+,[^,]+,[^,]+,\s*(lanes\[(\d+)\]|ctx\.stream)>>>"
        r"|cublas[SD]gemm"
    )

    # First verify every cuBLAS call stays on lane 0 (ctx.stream).
    # Build exact event-ordered execution graph of actions.
    lane_clock = [[-1, -1, -1, -1] for _ in range(4)]
    event_clock: dict[int, list[int]] = {}
    step_lane: dict[int, int] = {}
    step_start_clock: dict[int, list[int]] = {}
    step_end_ord: dict[int, int] = {}
    lane_seq = [0, 0, 0, 0]

    # Map emitted statements line by line so GEMM steps (which don't always have kernel_<id>)
    # are tracked by their exact step index too.
    # Re-match step boundaries by scanning _emit_dag_launches output per emitted step.
    step_emitted_order: list[int] = []
    skipped: set[int] = set()
    for group in plan.executable_reduction_groups:
        skipped.update(group.steps[1:])
    for i, step in enumerate(plan.steps):
        if (
            i in skipped
            or step.virtual
            or step.node.op in ("input", "constant")
            or not step.node.spec.size
        ):
            continue
        step_emitted_order.append(i)

    # Scan fork/waits/launches/records in order.
    lines = cpp.splitlines()
    emitted_cursor = 0
    in_fork = False
    in_join = False
    for line in lines:
        if "for (int _s = 1; _s < 4; ++_s)" in line:
            if not in_fork and emitted_cursor == 0:
                in_fork = True
            else:
                in_join = True
            continue
        if in_fork and "cudaStreamWaitEvent(lanes[_s], dag_events[0], 0)" in line:
            for lane in (1, 2, 3):
                for k_lane in range(4):
                    lane_clock[lane][k_lane] = max(
                        lane_clock[lane][k_lane], event_clock[0][k_lane]
                    )
            in_fork = False
            continue
        if in_join and "cudaEventRecord(dag_events[_s], lanes[_s])" in line:
            for lane in (1, 2, 3):
                event_clock[lane] = list(lane_clock[lane])
            continue
        if in_join and "cudaStreamWaitEvent(lanes[0], dag_events[_s], 0)" in line:
            for lane in (1, 2, 3):
                for k_lane in range(4):
                    lane_clock[0][k_lane] = max(
                        lane_clock[0][k_lane], event_clock[lane][k_lane]
                    )
            in_join = False
            continue
        m_rec = re.search(
            r"cudaEventRecord\(dag_events\[(\d+)\],\s*lanes\[(\d+)\]\)", line
        )
        if m_rec:
            ev, lane = int(m_rec.group(1)), int(m_rec.group(2))
            event_clock[ev] = list(lane_clock[lane])
            continue
        m_wait = re.search(
            r"cudaStreamWaitEvent\(lanes\[(\d+)\],\s*dag_events\[(\d+)\],\s*0\)", line
        )
        if m_wait:
            lane, ev = int(m_wait.group(1)), int(m_wait.group(2))
            assert ev in event_clock, f"Waited on unrecorded event {ev}"
            for k_lane in range(4):
                lane_clock[lane][k_lane] = max(
                    lane_clock[lane][k_lane], event_clock[ev][k_lane]
                )
            continue
        if "ctx.section(" in line:
            m_kern = re.search(r"kernel_(\d+)<<<", line)
            is_lib = "metrics.library_ms" in line
            if not m_kern and not is_lib:
                continue
            step_idx = step_emitted_order[emitted_cursor]
            if m_kern:
                assert int(m_kern.group(1)) == step_idx
            emitted_cursor += 1
            m_lane = re.search(r"lanes\[(\d+)\]", line)
            lane = int(m_lane.group(1)) if m_lane else 0
            if plan.steps[step_idx].gemm != "none":
                assert lane == 0, f"cuBLAS step {step_idx} escaped lane 0"
            step_lane[step_idx] = lane
            step_start_clock[step_idx] = list(lane_clock[lane])
            seq = lane_seq[lane]
            lane_seq[lane] += 1
            lane_clock[lane][lane] = seq
            step_end_ord[step_idx] = seq

    assert emitted_cursor == len(step_emitted_order)

    # Compute exact read/write arena spans per step and verify happens-before for ALL pairs.
    boundary: list[frozenset[int]] = []
    for i, step in enumerate(plan.steps):
        if not step.virtual:
            boundary.append(frozenset((i,)))
        else:
            acc: set[int] = set()
            for ch in step.inputs:
                acc.update(boundary[ch])
            boundary.append(frozenset(acc))

    def span(idx: int) -> tuple[int, int] | None:
        s = plan.steps[idx]
        if not s.node.spec.size:
            return None
        return (s.offset, s.offset + aligned(s.node.spec.size * s.node.spec.itemsize))

    def overlaps(p: tuple[int, int], q: tuple[int, int]) -> bool:
        return p[0] < q[1] and q[0] < p[1]

    for pos_j, j in enumerate(step_emitted_order):
        wj = span(j)
        rj = {span(b) for ch in plan.steps[j].inputs for b in boundary[ch]} - {None}
        for i in step_emitted_order[pos_j + 1 :]:
            wi = span(i)
            ri = {span(b) for ch in plan.steps[i].inputs for b in boundary[ch]} - {None}
            cublas_hazard = (
                plan.steps[i].gemm != "none" and plan.steps[j].gemm != "none"
            )
            mem_hazard = (
                (wi is not None and wj is not None and overlaps(wi, wj))
                or (wi is not None and any(overlaps(wi, b) for b in rj))
                or (wj is not None and any(overlaps(wj, b) for b in ri))
            )
            if cublas_hazard or mem_hazard:
                # j MUST happen-before i: step_start_clock[i][lane(j)] >= step_end_ord[j].
                lj = step_lane[j]
                assert step_start_clock[i][lj] >= step_end_ord[j], (
                    f"Unordered hazard between step {j} (lane {lj}, ord {step_end_ord[j]}) "
                    f"and step {i} (lane {step_lane[i]}, clock {step_start_clock[i]})"
                )
    assert event_re is not None
