"""Native C++17 execution tests for the TensorIR Resident CPU/WASM AOT emitter."""

from __future__ import annotations

import ctypes
import hashlib
import json
import typing
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    atan2,
    cast,
    compare,
    cos,
    divide,
    einsum,
    execute,
    gather,
    input_tensor,
    logical_and,
    logical_not,
    multiply,
    optimize,
    reduce_sum,
    reshape,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    scaled_bilinear,
    scatter_add,
    sin,
    slice_tensor,
    sqrt,
    stop_gradient,
    tanh,
    transpose_program,
    where,
)
from generativeqc_compiler.tensor.cpu_resident_emit import (
    emit_cpu_resident_source,
    pack_cpu_resident_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.ir import concat

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _spec(
    indices: tuple[Index, ...], dtype: str = "float32", **kwargs: object
) -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input", **kwargs)  # type: ignore[arg-type]


def _compile_resident_so(
    bundle: typing.Any, tmp_path: Path, native_cxx: typing.Any, *, prefix: str = "gqc_"
) -> ctypes.CDLL:
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "model.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    so = native_cxx.build_shared(
        [src],
        tmp_path / "model.so",
        compile_args=["-std=c++17", "-O2", "-I", str(ROOT / "src" / "tensor")],
    )
    lib = ctypes.CDLL(str(so))
    getattr(lib, f"{prefix}model_create").restype = ctypes.c_void_p
    getattr(lib, f"{prefix}model_destroy").argtypes = [ctypes.c_void_p]
    getattr(lib, f"{prefix}model_arena_bytes").restype = ctypes.c_size_t
    getattr(lib, f"{prefix}model_weights_bytes").restype = ctypes.c_size_t
    getattr(lib, f"{prefix}model_arena_ptr").argtypes = [ctypes.c_void_p]
    getattr(lib, f"{prefix}model_arena_ptr").restype = ctypes.c_void_p
    getattr(lib, f"{prefix}model_load_weights").argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    getattr(lib, f"{prefix}model_load_weights").restype = ctypes.c_int
    getattr(lib, f"{prefix}model_run").argtypes = [ctypes.c_void_p]
    getattr(lib, f"{prefix}model_run").restype = ctypes.c_int
    return lib


def _write_arena(
    arena_addr: int, entry: Mapping[str, typing.Any], arr: np.ndarray
) -> None:
    raw = np.ascontiguousarray(arr, dtype=np.dtype(entry["dtype"])).tobytes()
    assert len(raw) == entry["nbytes"]
    ctypes.memmove(arena_addr + entry["arena_offset"], raw, len(raw))


def _read_arena(arena_addr: int, entry: Mapping[str, typing.Any]) -> np.ndarray:
    buf = (ctypes.c_ubyte * entry["nbytes"])()
    ctypes.memmove(buf, arena_addr + entry["arena_offset"], entry["nbytes"])
    return (
        np.frombuffer(buf, dtype=np.dtype(entry["dtype"]))
        .reshape(entry["shape"])
        .copy()
    )


def test_cpu_resident_mixed_fp32_fp64_ops_and_external_weights(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Verify trig, where, concat, gather, scatter_add, runtime scatter/max, and resident weights."""
    n, e, c, d, c2 = (
        _idx("n", 5),
        _idx("e", 8),
        _idx("c", 4),
        _idx("d", 4),
        _idx("c2", 8),
    )
    x = input_tensor("x", _spec((e, c), dtype="float32"))
    w = input_tensor("w", _spec((c, d), dtype="float32"))
    b = input_tensor("b", _spec((d,), dtype="float32"))
    big = input_tensor("big", _spec((d,), dtype="float64"))
    src = input_tensor("src", _spec((e,), dtype="int64"))
    mask = input_tensor("mask", _spec((e, d), dtype="bool"))

    # Mix direct GEMM, trig, atan2, where, cast, concat, gather, scatter_add, runtime scatter/max.
    x_d = reshape(x, (e, d))
    proj = einsum("ec,cd->ed", x, w)
    trig = add(sin(proj), cos(x_d), tanh(proj))
    ang = atan2(trig, add(x_d, proj))
    cond = logical_and(compare("greater", x_d, proj), logical_not(mask))
    sel = where(cond, ang, stop_gradient(trig))
    # Contiguous scatter_add + non-contiguous gather + concat
    g = gather(sel, 1, (3, 1, 0, 2))
    joined = concat((sel, g), 1, c2)
    sc = scatter_add(slice_tensor(joined, ((0, 8), (0, 4))), 1, (2, 3, 4, 5), c2)
    # Runtime indexed select + scatter_add + max
    node_sum = runtime_indexed_scatter_add(sel, ((0, src),), (n, d))
    picked = runtime_indexed_select(node_sum, ((0, src),), e)
    init_max = reduce_sum(multiply(picked, sel), (0,))
    node_max = runtime_indexed_max(node_sum, multiply(sel, picked), ((0, src),))
    # Cast FP32 -> FP64 energy + range-safe FP64 scaled_bilinear on 1e160-scale operands
    energy = add(
        reduce_sum(cast(add(node_sum, node_max), "float64"), (0, 1)),
        reduce_sum(cast(multiply(b, init_max), "float64"), (0,)),
    )
    sb = scaled_bilinear(
        big,
        add(big, big),
        big,
        add(big, big),
        big,
        add(big, big),
    )

    prog = optimize(Program({"energy": energy, "sc": sc, "sb": sb}))
    plan = plan_cuda(prog, TARGET, schedule=SCHED)

    rng = np.random.default_rng(101)
    weights = {
        "w": (rng.standard_normal((4, 4)) * 0.4).astype(np.float32),
        "b": (rng.uniform(0.5, 1.5, size=(4,))).astype(np.float32),
    }
    bundle = pack_cpu_resident_bundle(
        plan, weight_feeds=weights, out_dir=tmp_path / "exported"
    )
    assert (tmp_path / "exported" / "weights.bin").read_bytes() == bundle.weights_blob
    assert (
        hashlib.sha256(bundle.weights_blob).hexdigest()
        == bundle.manifest["weights_bin"]["sha256"]
    )
    assert (
        json.loads((tmp_path / "exported" / "manifest.json").read_text())["format"]
        == "gqc-cpu-resident-v1"
    )
    assert bundle.manifest["gemm_steps"] >= 1

    lib = _compile_resident_so(bundle, tmp_path, required_native_cxx)
    ctx = lib.gqc_model_create()
    try:
        # Must refuse run before weights.bin is loaded.
        assert lib.gqc_model_run(ctx) == -2
        # Must reject wrong blob length.
        blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert (
            lib.gqc_model_load_weights(ctx, blob_buf, len(bundle.weights_blob) - 1)
            == -1
        )
        # Load weights ONCE.
        assert lib.gqc_model_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0
        arena_addr = lib.gqc_model_arena_ptr(ctx)

        # Evaluate twice with different dynamic inputs while weights remain resident.
        for trial in range(2):
            dyn = {
                "x": (rng.standard_normal((8, 4)) * 0.5).astype(np.float32),
                "big": (rng.uniform(0.5, 2.0, size=(4,)) * 1e160).astype(np.float64),
                "src": rng.integers(0, 5, size=(8,), dtype=np.int64),
                "mask": (rng.random((8, 4)) > 0.5),
            }
            for name, arr in dyn.items():
                _write_arena(arena_addr, bundle.manifest["dynamic_inputs"][name], arr)
            assert lib.gqc_model_run(ctx) == 0, f"failed on trial {trial}"

            ref = execute(prog, {**weights, **dyn}).outputs
            for out_name, tol in (("energy", 1e-5), ("sc", 1e-5), ("sb", 1e-12)):
                got = _read_arena(arena_addr, bundle.manifest["outputs"][out_name])
                np.testing.assert_allclose(got, ref[out_name], rtol=tol, atol=tol)
    finally:
        lib.gqc_model_destroy(ctx)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_cpu_resident_direct_and_swapped_gemm_variants_and_ad(
    tmp_path: Path, required_native_cxx: typing.Any, dtype: str
) -> None:
    """Verify batched direct/direct-swap GEMM variants and reverse-mode AD vs finite differences."""
    b, m, k, n = _idx("b", 3), _idx("m", 5), _idx("k", 4), _idx("n", 6)
    a = input_tensor("a", _spec((b, m, k), dtype=dtype, differentiable=True))
    w = input_tensor("w", _spec((b, k, n), dtype=dtype, differentiable=False))
    # Forward: batched NN GEMM followed by tanh and sum -> reverse AD exercises direct-swap GEMM.
    y = tanh(einsum("bmk,bkn->bmn", a, w))
    loss = reduce_sum(multiply(y, y), (0, 1, 2))
    primal = Program({"loss": loss})
    rev = transpose_program(primal, ("loss",), inputs=("a",)).program
    rev_inputs = {node.attrs["name"]: node for node in rev.nodes if node.op == "input"}
    from generativeqc_compiler.tensor import ad_program

    rebuilt = ad_program._rebuild(
        primal,
        {
            node: rev_inputs[node.attrs["name"]]
            for node in primal.nodes
            if node.op == "input"
        },
    )
    combined = optimize(
        Program(
            {"loss": rebuilt.outputs["loss"], "grad_a": rev.outputs["bar_a"]},
            tuple(dict.fromkeys([*rebuilt.nodes, *rev.nodes])),
        )
    )
    plan = plan_cuda(combined, TARGET, schedule=SCHED)
    rng = np.random.default_rng(202)
    dt = np.dtype(dtype)
    w_val = (rng.standard_normal((3, 4, 6)) * 0.3).astype(dt)
    a_val = (rng.standard_normal((3, 5, 4)) * 0.3).astype(dt)

    bundle = pack_cpu_resident_bundle(plan, weight_feeds={"w": w_val})
    assert bundle.manifest["gemm_steps"] >= 2
    lib = _compile_resident_so(bundle, tmp_path / dtype, required_native_cxx)
    ctx = lib.gqc_model_create()
    try:
        blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert lib.gqc_model_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0
        arena_addr = lib.gqc_model_arena_ptr(ctx)
        _write_arena(arena_addr, bundle.manifest["dynamic_inputs"]["a"], a_val)
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["bar_loss"],
            np.array(1.0, dtype=dt),
        )
        assert lib.gqc_model_run(ctx) == 0

        got_loss = _read_arena(arena_addr, bundle.manifest["outputs"]["loss"])
        got_grad = _read_arena(arena_addr, bundle.manifest["outputs"]["grad_a"])
        ref = execute(
            combined, {"a": a_val, "w": w_val, "bar_loss": np.array(1.0, dtype=dt)}
        ).outputs
        tol = 1e-5 if dtype == "float32" else 1e-12
        np.testing.assert_allclose(got_loss, ref["loss"], rtol=tol, atol=tol)
        np.testing.assert_allclose(got_grad, ref["grad_a"], rtol=tol, atol=tol)

        # Independent central finite difference check in FP64.
        if dtype == "float64":
            eps = 1e-6
            fd = np.zeros_like(a_val)
            for idx in np.ndindex(a_val.shape):
                ap, am = a_val.copy(), a_val.copy()
                ap[idx] += eps
                am[idx] -= eps
                lp = float(execute(primal, {"a": ap, "w": w_val}).outputs["loss"])
                lm = float(execute(primal, {"a": am, "w": w_val}).outputs["loss"])
                fd[idx] = (lp - lm) / (2.0 * eps)
            np.testing.assert_allclose(got_grad, fd, rtol=1e-8, atol=1e-8)
    finally:
        lib.gqc_model_destroy(ctx)


def test_cpu_resident_error_diagnostics_and_guards(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Verify NaN/bool input validation, div-by-zero, domain, and OOB index diagnostics."""
    n = _idx("n", 4)
    x = input_tensor("x", _spec((n,), dtype="float32"))
    y = input_tensor("y", _spec((n,), dtype="float32"))
    idx = input_tensor("idx", _spec((n,), dtype="int64"))
    flag = input_tensor("flag", _spec((n,), dtype="bool"))

    q = divide(sqrt(x), y)
    picked = runtime_indexed_select(q, ((0, idx),), n)
    out = where(flag, picked, y)
    plan = plan_cuda(Program({"out": out}), TARGET, schedule=SCHED)
    bundle = pack_cpu_resident_bundle(plan, prefix="diag_")
    lib = _compile_resident_so(bundle, tmp_path, required_native_cxx, prefix="diag_")
    ctx = lib.diag_model_create()
    try:
        arena_addr = lib.diag_model_arena_ptr(ctx)

        def set_inputs(
            xv: list[float], yv: list[float], iv: list[int], fv: list[int]
        ) -> int:
            _write_arena(
                arena_addr,
                bundle.manifest["dynamic_inputs"]["x"],
                np.array(xv, dtype=np.float32),
            )
            _write_arena(
                arena_addr,
                bundle.manifest["dynamic_inputs"]["y"],
                np.array(yv, dtype=np.float32),
            )
            _write_arena(
                arena_addr,
                bundle.manifest["dynamic_inputs"]["idx"],
                np.array(iv, dtype=np.int64),
            )
            # Write raw uint8 bytes so non-canonical bool values (e.g. 2) can be injected.
            flag_entry = bundle.manifest["dynamic_inputs"]["flag"]
            raw = bytes(fv)
            ctypes.memmove(arena_addr + flag_entry["arena_offset"], raw, len(raw))
            return int(lib.diag_model_run(ctx))

        assert (
            set_inputs(
                [1.0, 4.0, 9.0, 16.0], [1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], [1, 0, 1, 0]
            )
            == 0
        )
        # Non-finite input -> positive step error code
        assert (
            set_inputs(
                [np.nan, 4.0, 9.0, 16.0],
                [1.0, 2.0, 3.0, 4.0],
                [0, 1, 2, 3],
                [1, 0, 1, 0],
            )
            > 0
        )
        # Non-canonical bool byte -> positive step error code
        assert (
            set_inputs(
                [1.0, 4.0, 9.0, 16.0], [1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], [1, 2, 1, 0]
            )
            > 0
        )
        # Division by zero -> negative error code in [-n, -1]
        div_err = set_inputs(
            [1.0, 4.0, 9.0, 16.0], [1.0, 0.0, 3.0, 4.0], [0, 1, 2, 3], [1, 0, 1, 0]
        )
        assert -len(plan.steps) <= div_err < 0
        # Transcendental domain error (sqrt(-1)) -> negative code below -n
        dom_err = set_inputs(
            [-1.0, 4.0, 9.0, 16.0], [1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], [1, 0, 1, 0]
        )
        assert -2 * len(plan.steps) <= dom_err < -len(plan.steps)
        # Runtime index out of bounds -> negative code below -2n
        oob_err = set_inputs(
            [1.0, 4.0, 9.0, 16.0], [1.0, 2.0, 3.0, 4.0], [0, 9, 2, 3], [1, 0, 1, 0]
        )
        assert oob_err < -2 * len(plan.steps)
    finally:
        lib.diag_model_destroy(ctx)


def test_cpu_resident_rejects_invalid_prefix_unknown_and_nonfinite_weights() -> None:
    """Validate emitter input/prefix guards and pack-time finite weight checks."""
    n = _idx("n", 3)
    x = input_tensor("x", _spec((n,), dtype="float32"))
    plan = plan_cuda(Program({"y": add(x, x)}), TARGET, schedule=SCHED)

    with pytest.raises(ValueError, match="prefix"):
        emit_cpu_resident_source(plan, prefix="bad-prefix!")
    with pytest.raises(ValueError, match="prefix"):
        emit_cpu_resident_source(plan, prefix="gqc_\n")
    with pytest.raises(ValueError, match="unknown static input"):
        emit_cpu_resident_source(plan, static_input_names=("missing",))
    with pytest.raises(ValueError, match="non-finite"):
        pack_cpu_resident_bundle(
            plan, weight_feeds={"x": np.array([1.0, np.inf, 2.0], dtype=np.float32)}
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        pack_cpu_resident_bundle(
            plan, weight_feeds={"x": np.array([1.0, 2.0], dtype=np.float32)}
        )
    # Reject non-int64 feeds for int64 weights and accept rank-0 scalar weights.
    idx_in = input_tensor("idx", _spec((n,), dtype="int64"))
    scalar_in = input_tensor("scale", _spec((), dtype="float32"))
    picked_p = plan_cuda(
        Program(
            {
                "y": runtime_indexed_select(x, ((0, idx_in),), n),
                "s": add(scalar_in, scalar_in),
            }
        ),
        TARGET,
        schedule=SCHED,
    )
    with pytest.raises(ValueError, match="int64"):
        pack_cpu_resident_bundle(
            picked_p, weight_feeds={"idx": np.array([0.9, 1.0, 2.0], dtype=np.float64)}
        )
    rank0_bundle = pack_cpu_resident_bundle(
        picked_p, weight_feeds={"scale": np.array(2.5, dtype=np.float32)}
    )
    assert rank0_bundle.manifest["weights_bin"]["weights"][0]["shape"] == []

    # Reject plans whose arena_bytes exceed 32-bit std::size_t on the default target.
    from dataclasses import replace

    oversized = replace(plan, arena_bytes=1 << 32)
    with pytest.raises(ValueError, match="32-bit std::size_t"):
        emit_cpu_resident_source(oversized)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_cpu_resident_multi_input_einsum_and_fp64_accumulation(
    tmp_path: Path, required_native_cxx: typing.Any, dtype: str
) -> None:
    """Verify host-C++17 multi-input einsum and FP64 accumulation on FP32 storage."""
    from generativeqc_compiler.common.precision import PrecisionDirective
    from generativeqc_compiler.tensor.precision import lower_precision

    m, k = _idx("m", 2), _idx("k", 3)
    in_dtype = "float64" if dtype == "float32" else dtype
    a = input_tensor("a", _spec((m, k), dtype=in_dtype))
    b = input_tensor("b", _spec((m, k), dtype=in_dtype))
    c = input_tensor("c", _spec((m, k), dtype=in_dtype))
    # 3-input einsum bypasses direct GEMM and exercises host-C++17 multiplication.
    tri = einsum("mk,mk,mk->m", a, b, c)
    red = reduce_sum(a, (1,))
    prog = Program({"tri": tri, "red": red})
    if dtype == "float32":
        directive = PrecisionDirective(
            "float32", "float32", "float64", qualification="unit/cpu-res-fp64-accum"
        )
        prog = lower_precision(
            prog,
            {
                prog.debug_names[tri]: directive,
                prog.debug_names[red]: directive,
            },
        )
    plan = plan_cuda(prog, TARGET, schedule=SCHED)
    bundle = pack_cpu_resident_bundle(plan, prefix="acc_")
    lib = _compile_resident_so(
        bundle, tmp_path / dtype, required_native_cxx, prefix="acc_"
    )
    ctx = lib.acc_model_create()
    try:
        arena_addr = lib.acc_model_arena_ptr(ctx)
        dt = np.dtype(in_dtype)
        av = np.array([[16777216.0, 1.0, -16777216.0], [1.0, 2.0, 3.0]], dtype=dt)
        bv = np.ones((2, 3), dtype=dt)
        cv = np.ones((2, 3), dtype=dt)
        for name, arr in (("a", av), ("b", bv), ("c", cv)):
            _write_arena(arena_addr, bundle.manifest["dynamic_inputs"][name], arr)
        assert lib.acc_model_run(ctx) == 0
        got_red = _read_arena(arena_addr, bundle.manifest["outputs"]["red"])
        got_tri = _read_arena(arena_addr, bundle.manifest["outputs"]["tri"])
        # FP64 accumulation preserves 16777216 + 1 - 16777216 == 1.0 even with FP32 storage.
        np.testing.assert_allclose(
            got_red, np.array([1.0, 6.0], dtype=dt), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            got_tri, np.array([1.0, 6.0], dtype=dt), rtol=0, atol=0
        )
    finally:
        lib.acc_model_destroy(ctx)


def test_cpu_resident_int64_narrowing_and_empty_select_validation(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Reject 2**32 wrapping on int32-indexed plans and validate maps on empty select outputs."""
    n, zero, one = _idx("n", 4), _idx("zero", 0), _idx("one", 1)
    x = input_tensor("x", _spec((n,), dtype="float32"))
    empty_src = input_tensor("empty_src", _spec((n, zero), dtype="float32"))
    idx_wrap = input_tensor("idx_wrap", _spec((one,), dtype="int64"))
    idx_empty = input_tensor("idx_empty", _spec((one,), dtype="int64"))

    out_wrap = runtime_indexed_select(x, ((0, idx_wrap),), one)
    out_empty = runtime_indexed_select(empty_src, ((0, idx_empty),), one)
    plan = plan_cuda(
        Program({"out_wrap": out_wrap, "out_empty": out_empty}),
        TARGET,
        schedule=SCHED,
    )
    bundle = pack_cpu_resident_bundle(plan, prefix="idx_")
    assert bundle.manifest["index_type"] == "int32"
    lib = _compile_resident_so(bundle, tmp_path, required_native_cxx, prefix="idx_")
    ctx = lib.idx_model_create()
    try:
        arena_addr = lib.idx_model_arena_ptr(ctx)
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["x"],
            np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        )
        # Valid maps succeed (including empty output).
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["idx_wrap"],
            np.array([0], dtype=np.int64),
        )
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["idx_empty"],
            np.array([0], dtype=np.int64),
        )
        assert lib.idx_model_run(ctx) == 0
        # 2**32 must fail bounds validation rather than narrowing to 0.
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["idx_wrap"],
            np.array([1 << 32], dtype=np.int64),
        )
        assert lib.idx_model_run(ctx) < -2 * len(plan.steps)
        # Out-of-bounds map on empty (1, 0) output must still fail bounds validation.
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["idx_wrap"],
            np.array([0], dtype=np.int64),
        )
        _write_arena(
            arena_addr,
            bundle.manifest["dynamic_inputs"]["idx_empty"],
            np.array([9], dtype=np.int64),
        )
        assert lib.idx_model_run(ctx) < -2 * len(plan.steps)
    finally:
        lib.idx_model_destroy(ctx)


def test_cpu_resident_rejects_non_c_contiguous_layout() -> None:
    """Reject plans with non-C-contiguous materialized producer layouts before emission."""
    b, m, k, n = _idx("b", 2), _idx("m", 3), _idx("k", 4), _idx("n", 5)
    a = input_tensor("a", _spec((m, b, k), dtype="float64"))
    w = input_tensor("w", _spec((b, k, n), dtype="float64"))
    prod_t = multiply(a, a)
    out = einsum("mbk,bkn->bmn", prod_t, w)
    plan = plan_cuda(
        Program({"out": out}),
        TARGET,
        schedule=TensorSchedule(views=True, fuse=False, direct_gemm=True, layouts=True),
    )
    assert any(
        not s.virtual and s.layout is not None and not s.layout.is_c_contiguous
        for s in plan.steps
    ), "expected planner to materialize at least one non-C-contiguous layout"
    with pytest.raises(ValueError, match="C-contiguous"):
        emit_cpu_resident_source(plan)
