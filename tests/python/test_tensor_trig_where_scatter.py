"""Executable tests for trig/atan2, boolean logic, CUDA bool/where, stop_gradient, and runtime scatter ops."""

from __future__ import annotations

import typing
from typing import Any

import numpy as np
import pytest
from generativeqc.experimental import array_api as xp
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    atan2,
    cos,
    input_tensor,
    logical_and,
    logical_not,
    logical_or,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    sin,
    stop_gradient,
    tanh,
    transpose_program,
)
from generativeqc_compiler.tensor.cuda_emit import emit_cuda
from generativeqc_compiler.tensor.cuda_execute import tensor_static_data
from generativeqc_compiler.tensor.cuda_plan import (
    TensorSchedule,
    estimated_cuda_launches,
    plan_cuda,
)
from generativeqc_compiler.tensor.cuda_resident_emit import resident_source
from generativeqc_compiler.tensor.scalar_cpp import emit_scalar_cpp

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("backend", ("reference", "cpu"))
def test_trig_and_atan2_forward_and_derivatives(backend: str, tmp_path: Path) -> None:
    def objective(x: Any, y: Any) -> Any:
        return xp.sum(xp.sin(x) * xp.cos(y) + xp.tanh(x - y) + xp.atan2(y, x))

    x = np.array([0.4, -1.1, 0.7, 1.3], dtype=np.float64)
    y = np.array([-0.6, 0.9, -0.3, 0.5], dtype=np.float64)

    def oracle(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(np.sin(a) * np.cos(b) + np.tanh(a - b) + np.arctan2(b, a)))

    vg = xp.value_and_grad(objective, argnums=(0, 1), backend=backend, cache=tmp_path)
    try:
        val, (gx, gy) = vg(x, y)
        np.testing.assert_allclose(val, oracle(x, y), rtol=1e-13, atol=1e-13)
        r2 = x * x + y * y
        sech2 = 1.0 - np.tanh(x - y) ** 2
        expected_gx = np.cos(x) * np.cos(y) + sech2 - y / r2
        expected_gy = -np.sin(x) * np.sin(y) - sech2 + x / r2
        np.testing.assert_allclose(gx, expected_gx, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(gy, expected_gy, rtol=1e-13, atol=1e-13)
        # Central finite-difference check
        eps = 1e-6
        dx = np.array([0.2, -0.3, 0.5, -0.1])
        dy = np.array([-0.4, 0.1, 0.2, 0.3])
        fd = (
            oracle(x + eps * dx, y + eps * dy) - oracle(x - eps * dx, y - eps * dy)
        ) / (2 * eps)
        np.testing.assert_allclose(
            np.sum(gx * dx) + np.sum(gy * dy), fd, rtol=1e-8, atol=1e-8
        )
    finally:
        vg.close()


def test_atan2_origin_forward_finite_and_derivative_singular() -> None:
    fn = xp.compile(lambda y, x: xp.atan2(y, x), backend="reference")
    vg = xp.value_and_grad(
        lambda y, x: xp.sum(xp.atan2(y, x)), argnums=(0, 1), backend="reference"
    )
    try:
        out = fn(np.array([0.0]), np.array([0.0]))
        np.testing.assert_array_equal(out, np.array([0.0]))
        with pytest.raises(ValueError, match="zero"):
            vg(np.array([0.0]), np.array([0.0]))
    finally:
        fn.close()
        vg.close()


def test_trig_atan2_and_stop_gradient_scalar_cpp_and_cuda_emit() -> None:
    x = input_tensor("x", TensorSpec(role="parameter", differentiable=True))
    y = input_tensor("y", TensorSpec(role="parameter", differentiable=True))
    expr = sin(x)
    expr2 = cos(y)
    expr3 = tanh(x)
    expr4 = atan2(y, x)
    sg = stop_gradient(x)
    program = Program({"s": expr, "c": expr2, "t": expr3, "a": expr4, "sg": sg})
    cpp = emit_scalar_cpp(program, function_name="trig_kernel")
    for token in ("std::sin(", "std::cos(", "std::tanh(", "std::atan2("):
        assert token in cpp
    plan = plan_cuda(
        program,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(views=True, fuse=True),
    )
    cu = emit_cuda(plan)
    for token in ("::sin(", "::cos(", "::tanh(", "::atan2("):
        assert token in cu


@pytest.mark.parametrize("backend", ("reference", "cpu"))
def test_logical_ops_and_masked_where_derivatives(backend: str, tmp_path: Path) -> None:
    def objective(x: Any, y: Any, ext_mask: Any) -> Any:
        cond = (x > 0.0) & (~ext_mask | (y > 0.5))
        return xp.sum(xp.where(cond, xp.sin(x) + y * y, 0.5 * x - y))

    x = np.array([-0.5, 0.4, 1.2, 0.8], dtype=np.float64)
    y = np.array([0.2, 0.9, 0.1, 0.7], dtype=np.float64)
    ext_mask = np.array([False, True, True, False], dtype=np.bool_)

    def oracle(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        cond = (a > 0.0) & ((~m) | (b > 0.5))
        return float(np.sum(np.where(cond, np.sin(a) + b * b, 0.5 * a - b)))

    vg = xp.value_and_grad(
        objective,
        argnums=(0, 1),
        backend=backend,
        cache=tmp_path,
        allow_comparison_where=True,
    )
    try:
        val, (gx, gy) = vg(x, y, ext_mask)
        np.testing.assert_allclose(val, oracle(x, y, ext_mask), rtol=1e-13, atol=1e-13)
        cond = (x > 0.0) & ((~ext_mask) | (y > 0.5))
        np.testing.assert_allclose(
            gx, np.where(cond, np.cos(x), 0.5), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            gy, np.where(cond, 2.0 * y, -1.0), rtol=1e-13, atol=1e-13
        )
    finally:
        vg.close()


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_cuda_bool_logical_where_and_fp32_fp64_derivative_lowering(dtype: Any) -> None:
    def objective(x: Any, y: Any, mask: Any) -> Any:
        active = (x > 0.0) & (~mask)
        return xp.sum(xp.where(active, xp.tanh(x) * y, x * x))

    x = np.array([-0.5, 0.4, 1.2, -0.1], dtype=dtype)
    y = np.array([0.3, -0.7, 0.5, 0.2], dtype=dtype)
    mask = np.array([False, False, True, False], dtype=np.bool_)

    vg = xp.value_and_grad(
        objective, argnums=(0, 1), backend="cuda", allow_comparison_where=True
    )
    try:
        program = vg.lower(x, y, mask)
        plan = plan_cuda(
            program,
            cuda_target_info("sm_80"),
            schedule=TensorSchedule(views=True, fuse=True),
        )
        assert plan.precision == ("fp32" if dtype is np.float32 else "fp64")
        source = emit_cuda(plan, embed_static_data=False)
        assert "unsigned char" in source
        static_bytes = tensor_static_data(plan)
        assert len(static_bytes) == plan.static_data_bytes
        res_src = resident_source(plan, embed_static_data=False)
        assert "resident_validate_" in res_src
    finally:
        vg.close()


def test_pure_bool_cuda_plan_and_emit() -> None:
    i = Index("i", IndexSpace("_array_extent_4", "matrix", 4))
    a = input_tensor("a", TensorSpec((i,), dtype="bool", role="input"))
    b = input_tensor("b", TensorSpec((i,), dtype="bool", role="input"))
    program = Program({"out": logical_or(logical_and(a, b), logical_not(a))})
    plan = plan_cuda(program, cuda_target_info("sm_80"))
    assert plan.precision == "bool"
    cu = emit_cuda(plan)
    assert "&&" in cu and "||" in cu


@pytest.mark.parametrize("backend", ("reference", "cpu"))
def test_runtime_take_scatter_add_scatter_max_and_stop_gradient(
    backend: str, tmp_path: Path
) -> None:
    def segmented_softmax_energy(
        node_feat: Any, logits: Any, src: Any, dst: Any
    ) -> Any:
        # Gather node features along edges, run segmented softmax with stop_gradient
        # around scatter_max, and scatter-add weighted messages back to nodes.
        gathered = node_feat[src]  # (E, C)
        init = xp.full((3, 2), -100.0, dtype=xp.float64)
        group_max = xp.stop_gradient(xp.scatter_max(init, dst, logits, axis=0))
        shifted = logits - xp.take(group_max, dst, axis=0)
        weights = xp.exp(shifted)
        zeros_n = xp.zeros((3, 2), dtype=xp.float64)
        denom = xp.scatter_add(zeros_n, dst, weights, axis=0) + xp.exp(-group_max)
        alpha = weights / xp.take(denom, dst, axis=0)
        msg = gathered * alpha
        agg = xp.scatter_add(zeros_n, dst, msg, axis=0)
        return xp.sum(agg * agg)

    node_feat = np.array([[0.5, -0.3], [1.2, 0.4], [-0.7, 0.8]], dtype=np.float64)
    logits = np.array(
        [[0.2, -0.1], [0.5, 0.3], [-0.4, 0.9], [0.1, -0.2], [0.7, 0.4]],
        dtype=np.float64,
    )
    src = np.array([0, 1, 2, 0, 2], dtype=np.int64)
    dst = np.array([1, 0, 1, 2, 1], dtype=np.int64)

    def oracle(nf: np.ndarray, lg: np.ndarray) -> float:
        gmax = np.full((3, 2), -100.0, dtype=np.float64)
        np.maximum.at(gmax, dst, lg)
        w = np.exp(lg - gmax[dst])
        denom = np.zeros((3, 2), dtype=np.float64)
        np.add.at(denom, dst, w)
        denom += np.exp(-gmax)
        alpha = w / denom[dst]
        agg = np.zeros((3, 2), dtype=np.float64)
        np.add.at(agg, dst, nf[src] * alpha)
        return float(np.sum(agg * agg))

    vg = xp.value_and_grad(
        segmented_softmax_energy,
        argnums=(0, 1),
        backend=backend,
        cache=tmp_path,
    )
    try:
        val, (gnf, glg) = vg(node_feat, logits, src, dst)
        np.testing.assert_allclose(
            val, oracle(node_feat, logits), rtol=1e-13, atol=1e-13
        )
        # Verify both gradients against central finite differences
        eps = 1e-6
        dnf = np.array([[0.1, -0.2], [0.3, 0.1], [-0.1, 0.4]])
        dlg = np.array([[0.2, 0.1], [-0.3, 0.2], [0.1, -0.1], [0.3, 0.2], [-0.2, 0.1]])
        fd = (
            oracle(node_feat + eps * dnf, logits + eps * dlg)
            - oracle(node_feat - eps * dnf, logits - eps * dlg)
        ) / (2 * eps)
        np.testing.assert_allclose(
            np.sum(gnf * dnf) + np.sum(glg * dlg), fd, rtol=1e-8, atol=1e-8
        )
        # OOB index must fail closed
        bad_dst = np.array([1, 0, 3, 2, 1], dtype=np.int64)
        with pytest.raises(ValueError):
            vg(node_feat, logits, src, bad_dst)
    finally:
        vg.close()


def test_runtime_scatter_add_and_max_cuda_plan_and_emit() -> None:
    node_idx = Index("n", IndexSpace("_array_extent_4", "matrix", 4))
    edge_idx = Index("e", IndexSpace("_array_extent_6", "matrix", 6))
    chan_idx = Index("c", IndexSpace("_array_extent_3", "matrix", 3))
    x = input_tensor(
        "x",
        TensorSpec(
            (node_idx, chan_idx), dtype="float32", role="parameter", differentiable=True
        ),
    )
    src = input_tensor("src", TensorSpec((edge_idx,), dtype="int64", role="input"))
    dst = input_tensor("dst", TensorSpec((edge_idx,), dtype="int64", role="input"))
    init = input_tensor(
        "init", TensorSpec((node_idx, chan_idx), dtype="float32", role="input")
    )
    gathered = runtime_indexed_select(x, ((0, src),), edge_idx)
    scattered = runtime_indexed_scatter_add(gathered, ((0, dst),), (node_idx, chan_idx))
    smax = stop_gradient(runtime_indexed_max(init, gathered, ((0, dst),)))
    program = Program({"out": scattered, "smax": smax})
    rev = transpose_program(program, ("out",), inputs=("x",))
    for graph in (program, rev.program):
        plan = plan_cuda(
            graph,
            cuda_target_info("sm_80"),
            schedule=TensorSchedule(views=True, fuse=True),
        )
        assert estimated_cuda_launches(plan) >= 3
        source = emit_cuda(plan)
        assert "atomic_add_real" in source
        if graph is program:
            assert "atomic_max_real" in source
            assert "init_kernel_" in source


def test_arange_and_eye_symbolic_capture() -> None:
    fn = xp.compile(
        lambda x: (
            xp.matmul(x, xp.eye(3, dtype=xp.float64))
            + xp.arange(1, 4, dtype=xp.float64)
        ),
        backend="reference",
    )
    try:
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        np.testing.assert_allclose(fn(x), x + np.array([1.0, 2.0, 3.0]))
    finally:
        fn.close()


def test_runtime_take_and_scatter_add_nonzero_axis_vjp() -> None:
    def obj(x: Any, idx: Any) -> Any:
        gathered = xp.take(x, idx, axis=1)
        zeros = xp.zeros((2, 3), dtype=xp.float64)
        scattered = xp.scatter_add(zeros, idx, gathered * gathered, axis=1)
        return xp.sum(scattered)

    x = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], dtype=np.float64)
    idx = np.array([2, 0, 2, 1], dtype=np.int64)
    vg = xp.value_and_grad(obj, argnums=0, backend="reference")
    try:
        val, gx = vg(x, idx)
        counts = np.array([1.0, 1.0, 2.0])
        np.testing.assert_allclose(val, np.sum((x * x) * counts[None, :]))
        np.testing.assert_allclose(gx, 2.0 * x * counts[None, :])
    finally:
        vg.close()


def test_review_edge_cases() -> None:
    from generativeqc_compiler.array_api import namespace as ns
    from generativeqc_compiler.tensor import add, reduce_sum
    from generativeqc_compiler.tensor.ad_program import linearize
    from generativeqc_compiler.tensor.autodiff import jvp, vjp
    from generativeqc_compiler.tensor.interpreter import execute

    # 1. Empty eye with huge row dimension must not iterate rows.
    empty_eye = ns.eye(10**9, 0, dtype="float64")
    assert empty_eye.shape == (10**9, 0)

    # 2. Scale-safe atan2 derivatives in runtime AD (FP32 1e20 / 1e-30) and
    #    generated ad_program (FP64 1e200) without intermediate overflow/underflow.
    idx = Index("n", IndexSpace("n", "batch", 2))
    y32 = input_tensor(
        "y", TensorSpec((idx,), dtype="float32", role="parameter", differentiable=True)
    )
    x32 = input_tensor(
        "x", TensorSpec((idx,), dtype="float32", role="parameter", differentiable=True)
    )
    prog32 = Program({"out": atan2(y32, x32)})
    vals32 = {
        "y": np.array([1e20, 0.0], dtype=np.float32),
        "x": np.array([1e20, 1e-30], dtype=np.float32),
    }
    tang32 = {
        "y": np.array([1.0, 1.0], dtype=np.float32),
        "x": np.array([0.0, 0.0], dtype=np.float32),
    }
    jvp32 = jvp(prog32, vals32, tang32)
    np.testing.assert_allclose(jvp32.output_tangents["out"], [5e-21, 1e30], rtol=1e-5)
    vjp32 = vjp(prog32, vals32, {"out": np.ones(2, dtype=np.float32)})
    np.testing.assert_allclose(vjp32.input_cotangents["y"], [5e-21, 1e30], rtol=1e-5)
    np.testing.assert_allclose(vjp32.input_cotangents["x"], [-5e-21, 0.0], rtol=1e-5)

    y64 = input_tensor(
        "y", TensorSpec((idx,), dtype="float64", role="parameter", differentiable=True)
    )
    x64 = input_tensor(
        "x", TensorSpec((idx,), dtype="float64", role="parameter", differentiable=True)
    )
    prog64 = Program({"out": atan2(y64, x64)})
    lin64 = linearize(prog64, ("y", "x"))
    rev64 = transpose_program(prog64, ("out",), inputs=("y", "x"))
    big_vals = {
        "y": np.array([1e200, 1.0], dtype=np.float64),
        "x": np.array([1e200, 1.0], dtype=np.float64),
    }
    lin_out = execute(
        lin64.program,
        {
            **big_vals,
            "d_y": np.array([1.0, 1.0], dtype=np.float64),
            "d_x": np.array([0.0, 0.0], dtype=np.float64),
        },
    )
    np.testing.assert_allclose(lin_out.outputs["d_out"], [5e-201, 0.5], rtol=1e-12)
    rev_out = execute(
        rev64.program, {**big_vals, "bar_out": np.ones(2, dtype=np.float64)}
    )
    np.testing.assert_allclose(rev_out.outputs["bar_y"], [5e-201, 0.5], rtol=1e-12)
    np.testing.assert_allclose(rev_out.outputs["bar_x"], [-5e-201, -0.5], rtol=1e-12)

    # 3. Ordinary linearize must stop at stop_gradient wrapping non-differentiable ops.
    n_idx = Index("n", IndexSpace("n", "batch", 3))
    c_idx = Index("c", IndexSpace("c", "batch", 2))
    x_node = input_tensor(
        "x", TensorSpec((n_idx, c_idx), role="parameter", differentiable=True)
    )
    map_node = input_tensor("idx", TensorSpec((n_idx,), dtype="int64", role="input"))
    stopped_prog = Program(
        {
            "out": add(
                x_node,
                stop_gradient(runtime_indexed_max(x_node, x_node, ((0, map_node),))),
            )
        }
    )
    stopped_lin = linearize(stopped_prog, ("x",))
    res_lin = execute(
        stopped_lin.program,
        {
            "x": np.ones((3, 2)),
            "idx": np.array([0, 1, 2], dtype=np.int64),
            "d_x": np.full((3, 2), 2.5),
        },
    )
    np.testing.assert_allclose(res_lin.outputs["d_out"], np.full((3, 2), 2.5))

    # 4. Streaming reduction must keep runtime scatter materialized on CUDA.
    s_out = runtime_indexed_scatter_add(x_node, ((0, map_node),), (n_idx, c_idx))
    red_prog = Program({"out": reduce_sum(s_out, (1,))})
    plan = plan_cuda(
        red_prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(stream_reductions=True, views=True, fuse=True),
    )
    assert not next(
        step for step in plan.steps if step.node.op == "runtime_indexed_scatter_add"
    ).virtual
    assert "atomic_add_real" in emit_cuda(plan)

    # 5. Eager scatter_add/scatter_max must reject broadcast-only update shapes.
    target = np.zeros((3, 2), dtype=np.float64)
    indices = np.array([0, 2], dtype=np.int64)
    bad_updates = np.ones((2, 1), dtype=np.float64)
    with pytest.raises(ValueError, match="updates shape"):
        xp.scatter_add(target, indices, bad_updates)
    with pytest.raises(ValueError, match="updates shape"):
        xp.scatter_max(target, indices, bad_updates)
