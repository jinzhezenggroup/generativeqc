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
    transpose,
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


def test_cpu_resident_fp16_weights_roundtrip(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Verify FP16 wire compression halves float32 weights.bin and unpacks bit-exact IEEE-754."""
    m, k, n = _idx("m", 4), _idx("k", 8), _idx("n", 6)
    x = input_tensor("x", _spec((m, k), dtype="float32"))
    w = input_tensor("w", _spec((k, n), dtype="float32"))
    out = einsum("mk,kn->mn", x, w)
    prog = optimize(Program({"out": out}))
    plan = plan_cuda(prog, TARGET, schedule=SCHED)

    # Exercise normal, negative, zero, and subnormal binary16 weights.
    rng = np.random.default_rng(77)
    w_f32 = rng.standard_normal((8, 6)).astype(np.float32)
    w_f32[0, 0] = 0.0
    w_f32[0, 1] = -0.0
    w_f32[0, 2] = np.float32(5.9604645e-8)  # binary16 smallest subnormal
    w_f32[0, 3] = np.float32(-1.5e-5)  # negative binary16 subnormal
    w_f16_ref = w_f32.astype(np.float16).astype(np.float32)

    bundle_f32 = pack_cpu_resident_bundle(
        plan, weight_feeds={"w": w_f32}, weight_storage_dtype="float32"
    )
    bundle_f16 = pack_cpu_resident_bundle(
        plan, weight_feeds={"w": w_f32}, weight_storage_dtype="float16"
    )
    assert len(bundle_f16.weights_blob) * 2 == len(bundle_f32.weights_blob)
    assert (
        bundle_f16.manifest["weights_bin"]["weights"][0]["storage_dtype"] == "float16"
    )

    lib = _compile_resident_so(bundle_f16, tmp_path, required_native_cxx)
    ctx = lib.gqc_model_create()
    try:
        blob_buf = (ctypes.c_ubyte * len(bundle_f16.weights_blob)).from_buffer_copy(
            bundle_f16.weights_blob
        )
        assert (
            lib.gqc_model_load_weights(ctx, blob_buf, len(bundle_f16.weights_blob)) == 0
        )
        arena_addr = lib.gqc_model_arena_ptr(ctx)
        x_val = rng.standard_normal((4, 8)).astype(np.float32)
        _write_arena(arena_addr, bundle_f16.manifest["dynamic_inputs"]["x"], x_val)
        assert lib.gqc_model_run(ctx) == 0
        got = _read_arena(arena_addr, bundle_f16.manifest["outputs"]["out"])
        np.testing.assert_allclose(got, x_val @ w_f16_ref, rtol=1e-6, atol=1e-6)
    finally:
        lib.gqc_model_destroy(ctx)


@pytest.mark.parametrize("weight_storage_dtype", ("float32", "float16"))
def test_cpu_resident_dynamic_graph_energy_and_forces_ad(
    tmp_path: Path, required_native_cxx: typing.Any, weight_storage_dtype: str
) -> None:
    """Compile one symbolic-(N, E) reverse-AD GNN and verify arbitrary sizes (including E=0)."""
    from generativeqc_compiler.tensor import ad_program
    from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
        pack_cpu_resident_dynamic_bundle,
    )

    def build_gnn_program(n_atoms: int, n_edges: int) -> Program:
        n_idx = Index("n", IndexSpace("node_space", "matrix", n_atoms))
        e_idx = Index("e", IndexSpace("edge_space", "matrix", n_edges))
        d3 = _idx("d3", 3)
        h_idx = _idx("h", 8)
        k_idx = _idx("k", 8)
        t_idx = _idx("t", 4)

        coords = input_tensor(
            "coords", _spec((n_idx, d3), dtype="float32", differentiable=True)
        )
        src = input_tensor("src", _spec((e_idx,), dtype="int64"))
        dst = input_tensor("dst", _spec((e_idx,), dtype="int64"))
        atype = input_tensor("atype", _spec((n_idx,), dtype="int64"))
        emb_w = input_tensor("emb_w", _spec((t_idx, h_idx), dtype="float32"))
        w1 = input_tensor("w1", _spec((d3, h_idx), dtype="float32"))
        w2 = input_tensor("w2", _spec((h_idx, k_idx), dtype="float32"))
        w_out = input_tensor("w_out", _spec((k_idx,), dtype="float32"))

        c_src = runtime_indexed_select(coords, ((0, src),), e_idx)
        c_dst = runtime_indexed_select(coords, ((0, dst),), e_idx)
        edge_vec = add(c_src, c_dst, coefficients=(1, -1))
        edge_feat = tanh(einsum("ed,dh->eh", edge_vec, w1))
        node_emb = runtime_indexed_select(emb_w, ((0, atype),), n_idx)
        # Exercise runtime_indexed_max (stopped gradient) + runtime_indexed_scatter_add
        node_max = stop_gradient(runtime_indexed_max(node_emb, edge_feat, ((0, dst),)))
        msg = runtime_indexed_scatter_add(edge_feat, ((0, dst),), (n_idx, h_idx))
        h = sin(einsum("nh,hk->nk", add(node_emb, msg, node_max), w2))
        atom_e = einsum("nh,h->n", h, w_out)
        energy = reduce_sum(cast(atom_e, "float64"), (0,))
        primal = Program({"energy": energy})
        rev = transpose_program(primal, ("energy",), inputs=("coords",)).program
        rev_inputs = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
        rebuilt = ad_program._rebuild(
            primal,
            {
                nd: rev_inputs[nd.attrs["name"]]
                for nd in primal.nodes
                if nd.op == "input"
            },
        )
        grad_node = rev.outputs[next(iter(rev.outputs))]
        seed_name = next(
            nd.attrs["name"]
            for nd in rev.nodes
            if nd.op == "input"
            and nd.attrs["name"]
            not in {n.attrs["name"] for n in primal.nodes if n.op == "input"}
        )
        return optimize(
            Program(
                {"energy": rebuilt.outputs["energy"], "grad_coords": grad_node},
                tuple(dict.fromkeys((*rebuilt.nodes, *rev.nodes))),
                provenance={"seed": seed_name},
            )
        )

    # Trace ONCE at prime sentinel extents (N=7, E=13).
    prog_trace = build_gnn_program(7, 13)
    seed_name = prog_trace.provenance["seed"]
    plan = plan_cuda(prog_trace, TARGET, schedule=SCHED)

    rng = np.random.default_rng(2026)
    weights = {
        "emb_w": (rng.standard_normal((4, 8)) * 0.4).astype(np.float32),
        "w1": (rng.standard_normal((3, 8)) * 0.4).astype(np.float32),
        "w2": (rng.standard_normal((8, 8)) * 0.3).astype(np.float32),
        "w_out": (rng.standard_normal((8,)) * 0.5).astype(np.float32),
        seed_name: np.array(1.0, dtype=np.float64),
    }

    bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src": {0: "E"},
            "dst": {0: "E"},
        },
        symbol_order=("N", "E"),
        weight_feeds=weights,
        weight_storage_dtype=weight_storage_dtype,
        prefix="dyn_",
    )
    assert bundle.manifest["format"] == "gqc-cpu-resident-v2-dynamic"
    assert bundle.manifest["gemm_steps"] >= 2

    src_path = tmp_path / f"dyn_{weight_storage_dtype}.cpp"
    src_path.write_text(bundle.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [src_path],
        tmp_path / f"dyn_{weight_storage_dtype}.so",
        compile_args=["-std=c++17", "-O2", "-I", str(ROOT / "src" / "tensor")],
    )
    lib = ctypes.CDLL(str(so))
    lib.dyn_model_create.restype = ctypes.c_void_p
    lib.dyn_model_destroy.argtypes = [ctypes.c_void_p]
    lib.dyn_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.dyn_model_load_weights.restype = ctypes.c_int
    lib.dyn_model_prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.dyn_model_prepare.restype = ctypes.c_int
    lib.dyn_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dyn_model_slot_ptr.restype = ctypes.c_void_p
    lib.dyn_model_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dyn_model_slot_bytes.restype = ctypes.c_size_t
    lib.dyn_model_run.argtypes = [ctypes.c_void_p]
    lib.dyn_model_run.restype = ctypes.c_int

    # Effective reference weights after FP16 quantization if enabled.
    ref_weights = {
        k: (
            v.astype(np.float16).astype(np.float32)
            if (weight_storage_dtype == "float16" and v.dtype == np.float32)
            else v
        )
        for k, v in weights.items()
    }

    ctx = lib.dyn_model_create()
    try:
        blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert lib.dyn_model_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0
        # Must fail before prepare().
        assert lib.dyn_model_run(ctx) == -3

        dyn_inputs = bundle.manifest["dynamic_inputs"]
        out_meta = bundle.manifest["outputs"]

        for n_atoms, n_edges in ((1, 0), (3, 6), (19, 76), (4, 10)):
            syms = (ctypes.c_int32 * 2)(n_atoms, n_edges)
            assert lib.dyn_model_prepare(ctx, syms, 2) == 0

            coords_v = (rng.standard_normal((n_atoms, 3)) * 1.2).astype(np.float32)
            atype_v = rng.integers(0, 4, size=(n_atoms,), dtype=np.int64)
            src_v = rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64)
            dst_v = rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64)

            feeds = {"coords": coords_v, "atype": atype_v, "src": src_v, "dst": dst_v}
            for name, arr in feeds.items():
                slot = dyn_inputs[name]["slot"]
                raw = np.ascontiguousarray(arr).tobytes()
                assert lib.dyn_model_slot_bytes(ctx, slot) == len(raw)
                if len(raw):
                    ptr = lib.dyn_model_slot_ptr(ctx, slot)
                    assert ptr
                    ctypes.memmove(ptr, raw, len(raw))

            assert lib.dyn_model_run(ctx) == 0

            def read_slot(name: str, shape: tuple[int, ...]) -> np.ndarray:
                slot = out_meta[name]["slot"]
                nbytes = lib.dyn_model_slot_bytes(ctx, slot)
                buf = (ctypes.c_ubyte * nbytes)()
                if nbytes:
                    ctypes.memmove(buf, lib.dyn_model_slot_ptr(ctx, slot), nbytes)
                return (
                    np.frombuffer(buf, dtype=np.dtype(out_meta[name]["dtype"]))
                    .reshape(shape)
                    .copy()
                )

            got_e = read_slot("energy", ())
            got_g = read_slot("grad_coords", (n_atoms, 3))

            if n_edges > 0:
                ref_prog = build_gnn_program(n_atoms, n_edges)
                ref = execute(ref_prog, {**ref_weights, **feeds}).outputs
                np.testing.assert_allclose(got_e, ref["energy"], rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(
                    got_g, ref["grad_coords"], rtol=1e-4, atol=1e-4
                )
            else:
                # Zero edges: isolated atom energy must be finite and force identically zero.
                assert np.isfinite(got_e)
                np.testing.assert_array_equal(
                    got_g, np.zeros((n_atoms, 3), dtype=np.float32)
                )
    finally:
        lib.dyn_model_destroy(ctx)


def test_dynamic_emit_fixed_axis_preservation_map_domain_validation_and_uniform_gemm(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Verify no extent-only axis guessing, symbolic map domain checks, and uniform-constant GEMMs."""
    from fractions import Fraction

    from generativeqc_compiler.tensor import (
        broadcast,
        constant,
        runtime_cartesian_scatter_add,
    )
    from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
        emit_cpu_resident_dynamic_source,
        pack_cpu_resident_dynamic_bundle,
    )

    # 1) Independent fixed-length broadcast (length 7) must NOT inherit dynamic symbol N (traced at 7).
    n7 = _idx("n", 7)
    f7 = _idx("f7", 7)
    x = input_tensor("x", _spec((n7,), dtype="float32"))
    s = input_tensor("s", _spec((), dtype="float32"))
    fixed_bcast = broadcast(s, (f7,), ())
    prog_bcast = Program({"y": add(x, x), "fixed": fixed_bcast})
    plan_bcast = plan_cuda(prog_bcast, TARGET, schedule=SCHED)
    bundle_bcast = pack_cpu_resident_dynamic_bundle(
        plan_bcast,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        prefix="fx_",
    )
    assert bundle_bcast.manifest["outputs"]["fixed"]["sym_shape"] == [7]
    assert bundle_bcast.manifest["outputs"]["fixed"]["dynamic"] is False
    assert bundle_bcast.manifest["outputs"]["y"]["sym_shape"] == ["N"]

    # 2) Validate symbolic map domains on runtime_indexed_scatter_add, runtime_indexed_max,
    #    and runtime_cartesian_scatter_add (E vs M both traced at generic length 7).
    e7 = _idx("e", 7)
    t_sp = _idx("t", 5)
    d4 = _idx("d", 4)

    upd = input_tensor("upd", _spec((e7,), dtype="float32"))
    idx_m = input_tensor("idx_m", _spec((e7,), dtype="int64"))
    p_sc = plan_cuda(
        Program({"out": runtime_indexed_scatter_add(upd, ((0, idx_m),), (t_sp,))}),
        TARGET,
        schedule=SCHED,
    )
    with pytest.raises(ValueError, match="does not match source domain"):
        emit_cpu_resident_dynamic_source(
            p_sc,
            dynamic_axes={"upd": {0: "E"}, "idx_m": {0: "M"}},
            symbol_order=("E", "M"),
        )

    init_t = input_tensor("init_t", _spec((t_sp,), dtype="float32"))
    p_max_dom = plan_cuda(
        Program({"out": runtime_indexed_max(init_t, upd, ((0, idx_m),))}),
        TARGET,
        schedule=SCHED,
    )
    with pytest.raises(ValueError, match="does not match source domain"):
        emit_cpu_resident_dynamic_source(
            p_max_dom,
            dynamic_axes={"upd": {0: "E"}, "idx_m": {0: "M"}},
            symbol_order=("E", "M"),
        )

    # Unselected source axis mismatch in runtime_indexed_max (init static 4 vs src dynamic K=4).
    init_2d = input_tensor("init_2d", _spec((t_sp, d4), dtype="float32"))
    upd_2d = input_tensor("upd_2d", _spec((e7, d4), dtype="float32"))
    idx_e = input_tensor("idx_e", _spec((e7,), dtype="int64"))
    p_max_unsel = plan_cuda(
        Program({"out": runtime_indexed_max(init_2d, upd_2d, ((0, idx_e),))}),
        TARGET,
        schedule=SCHED,
    )
    with pytest.raises(ValueError, match="unselected axis"):
        emit_cpu_resident_dynamic_source(
            p_max_unsel,
            dynamic_axes={"upd_2d": {1: "K"}},
            symbol_order=("K",),
        )

    p_cart = plan_cuda(
        Program({"out": runtime_cartesian_scatter_add(upd, ((0, idx_m),), (t_sp,))}),
        TARGET,
        schedule=SCHED,
    )
    with pytest.raises(ValueError, match="does not match source axis"):
        emit_cpu_resident_dynamic_source(
            p_cart,
            dynamic_axes={"upd": {0: "E"}, "idx_m": {0: "M"}},
            symbol_order=("E", "M"),
        )

    # 3) Direct GEMM with a uniform-constant operand must not KeyError on static_offsets.
    m_i = Index("m", IndexSpace("m_sp", "matrix", 5))
    k_i = _idx("k", 4)
    n_i = _idx("n", 3)
    a_in = input_tensor("a", _spec((m_i, k_i), dtype="float32"))
    u_const = constant(
        tuple(Fraction(2) for _ in range(4 * 3)),
        TensorSpec((k_i, n_i), dtype="float32", role="constant"),
    )
    prog_ugemm = Program({"out": einsum("mk,kn->mn", a_in, u_const)})
    plan_ugemm = plan_cuda(prog_ugemm, TARGET, schedule=SCHED)
    bundle_ugemm = pack_cpu_resident_dynamic_bundle(
        plan_ugemm,
        dynamic_axes={"a": {0: "M"}},
        symbol_order=("M",),
        prefix="ug_",
    )
    src_path = tmp_path / "ugemm.cpp"
    src_path.write_text(bundle_ugemm.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [src_path],
        tmp_path / "ugemm.so",
        compile_args=["-std=c++17", "-O2", "-I", str(ROOT / "src" / "tensor")],
    )
    lib = ctypes.CDLL(str(so))
    lib.ug_model_create.restype = ctypes.c_void_p
    lib.ug_model_destroy.argtypes = [ctypes.c_void_p]
    lib.ug_model_prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.ug_model_prepare.restype = ctypes.c_int
    lib.ug_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ug_model_slot_ptr.restype = ctypes.c_void_p
    lib.ug_model_run.argtypes = [ctypes.c_void_p]
    lib.ug_model_run.restype = ctypes.c_int

    ctx = lib.ug_model_create()
    try:
        a_slot = bundle_ugemm.manifest["dynamic_inputs"]["a"]["slot"]
        o_slot = bundle_ugemm.manifest["outputs"]["out"]["slot"]
        for m_val in (3, 9):
            syms = (ctypes.c_int32 * 1)(m_val)
            assert lib.ug_model_prepare(ctx, syms, 1) == 0
            a_np = np.arange(m_val * 4, dtype=np.float32).reshape(m_val, 4)
            raw = a_np.tobytes()
            ctypes.memmove(lib.ug_model_slot_ptr(ctx, a_slot), raw, len(raw))
            assert lib.ug_model_run(ctx) == 0
            out_buf = (ctypes.c_ubyte * (m_val * 3 * 4))()
            ctypes.memmove(out_buf, lib.ug_model_slot_ptr(ctx, o_slot), len(out_buf))
            got = np.frombuffer(out_buf, dtype=np.float32).reshape(m_val, 3)
            ref = a_np @ np.full((4, 3), 2.0, dtype=np.float32)
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)
    finally:
        lib.ug_model_destroy(ctx)


@pytest.mark.parametrize("threaded", (False, True))
def test_cpu_resident_tiled_gemm_permuted_einsum_transpose_and_strict_warnings(
    tmp_path: Path, required_native_cxx: typing.Any, threaded: bool
) -> None:
    """Verify >32 tiled GEMM (NN/NT/TN/TT/swap/batched/K=0), tiled permuted 4D,
    mixed-precision FP32->FP64 contraction, tiled 2D/3D transposes, overflow errors,
    and strict -Wall -Wextra -Werror -Wshadow compilation (serial and threaded)."""
    from generativeqc_compiler.common.precision import PrecisionDirective
    from generativeqc_compiler.tensor import transpose
    from generativeqc_compiler.tensor.precision import lower_precision

    m, k, n = _idx("m", 37), _idx("k", 41), _idx("n", 35)
    b2 = _idx("b2", 2)
    z0 = _idx("z0", 0)
    a = input_tensor("a", _spec((m, k), dtype="float64"))
    b = input_tensor("b", _spec((k, n), dtype="float64"))
    at = input_tensor("at", _spec((k, m), dtype="float64"))
    bt = input_tensor("bt", _spec((n, k), dtype="float64"))
    ba = input_tensor("ba", _spec((b2, m, k), dtype="float64"))
    bb = input_tensor("bb", _spec((b2, k, n), dtype="float64"))
    az = input_tensor("az", _spec((m, z0), dtype="float64"))
    bz = input_tensor("bz", _spec((z0, n), dtype="float64"))
    oi, oj, ok = _idx("oi", 5), _idx("oj", 5), _idx("ok", 5)
    va, vb, vc = _idx("va", 7), _idx("vb", 7), _idx("vc", 7)
    t1 = input_tensor("t1", _spec((oi, va, oj, vb), dtype="float64"))
    t2 = input_tensor("t2", _spec((oj, vb, ok, vc), dtype="float64"))
    # Mixed-precision FP32 storage with FP64 accumulation (bypasses direct GEMM -> tiled_perm_contraction<float, double>)
    m32, k32, n32 = _idx("m32", 35), _idx("k32", 35), _idx("n32", 35)
    fa = input_tensor("fa", _spec((m32, k32), dtype="float64"))
    fb = input_tensor("fb", _spec((k32, n32), dtype="float64"))
    mixed_ein = einsum("mk,kn->mn", fa, fb)

    prog = Program(
        {
            "nn": einsum("mk,kn->mn", a, b, coefficient="3/2"),
            "nt": einsum("mk,nk->mn", a, bt, coefficient="-1/4"),
            "tn": einsum("km,kn->mn", at, b),
            "tt": einsum("km,nk->mn", at, bt),
            "sw": einsum("mk,kn->nm", a, b, coefficient="-1/2"),
            "bgemm": einsum("bmk,bkn->bmn", ba, bb),
            "k0": einsum("mk,kn->mn", az, bz, coefficient="-1/2"),
            "perm4": einsum("iajb,jbkc->ikac", t1, t2, coefficient="-3/4"),
            "mixed": mixed_ein,
            "tr2": transpose(a, (1, 0)),
            "tr3": transpose(ba, (0, 2, 1)),
            "cat": concat((a, a), 0, _idx("m2", 74)),
            "trace": einsum("ii->", einsum("mk,nk->mn", a, a)),
            "red": reduce_sum(a, (1,)),
        }
    )
    prog = lower_precision(
        prog,
        {
            prog.debug_names[mixed_ein]: PrecisionDirective(
                "float32", "float32", "float64", qualification="unit/res-tiled-mixed"
            )
        },
    )
    # Disable view fusion on transpose/concat inputs so materialized fast paths are exercised.
    plan = plan_cuda(
        optimize(prog),
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=True),
    )
    bundle = pack_cpu_resident_bundle(plan, prefix="opt_")
    assert bundle.manifest["gemm_steps"] >= 6

    sub_dir = tmp_path / ("mt" if threaded else "st")
    sub_dir.mkdir(parents=True, exist_ok=True)
    src = sub_dir / "model.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    flags = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-ffp-contract=off",
        "-I",
        str(ROOT / "src" / "tensor"),
    ]
    if threaded:
        flags += ["-DGENERATIVEQC_CPU_RESIDENT_THREADS", "-pthread"]
    so = required_native_cxx.build_shared(
        [src], sub_dir / "model.so", compile_args=flags
    )
    lib = ctypes.CDLL(str(so))
    lib.opt_model_create.restype = ctypes.c_void_p
    lib.opt_model_destroy.argtypes = [ctypes.c_void_p]
    lib.opt_model_arena_ptr.argtypes = [ctypes.c_void_p]
    lib.opt_model_arena_ptr.restype = ctypes.c_void_p
    lib.opt_model_run.argtypes = [ctypes.c_void_p]
    lib.opt_model_run.restype = ctypes.c_int

    rng = np.random.default_rng(9123)
    feeds = {
        "a": rng.normal(size=(37, 41)),
        "b": rng.normal(size=(41, 35)),
        "at": rng.normal(size=(41, 37)),
        "bt": rng.normal(size=(35, 41)),
        "ba": rng.normal(size=(2, 37, 41)),
        "bb": rng.normal(size=(2, 41, 35)),
        "az": np.empty((37, 0), dtype=np.float64),
        "bz": np.empty((0, 35), dtype=np.float64),
        "t1": rng.normal(size=(5, 7, 5, 7)),
        "t2": rng.normal(size=(5, 7, 5, 7)),
        "fa": rng.normal(size=(35, 35)),
        "fb": rng.normal(size=(35, 35)),
    }
    ctx = lib.opt_model_create()
    try:
        arena = lib.opt_model_arena_ptr(ctx)
        for name, arr in feeds.items():
            if name in bundle.manifest["dynamic_inputs"]:
                _write_arena(arena, bundle.manifest["dynamic_inputs"][name], arr)
        assert lib.opt_model_run(ctx) == 0
        ref = execute(prog, feeds).outputs
        for name, exp_val in ref.items():
            got = _read_arena(arena, bundle.manifest["outputs"][name])
            tol = 1e-4 if name == "mixed" else 1e-12
            np.testing.assert_allclose(got, exp_val, rtol=tol, atol=tol)
        # K=0 signed zero with negative alpha must preserve -0.0.
        got_k0 = _read_arena(arena, bundle.manifest["outputs"]["k0"])
        assert np.all(got_k0 == 0.0)
        assert np.all(np.signbit(got_k0))
        # Overflow in tiled_perm_contraction must report positive step error code.
        _write_arena(
            arena, bundle.manifest["dynamic_inputs"]["t1"], np.full((5, 7, 5, 7), 1e200)
        )
        _write_arena(
            arena, bundle.manifest["dynamic_inputs"]["t2"], np.full((5, 7, 5, 7), 1e200)
        )
        assert lib.opt_model_run(ctx) > 0
    finally:
        lib.opt_model_destroy(ctx)


def test_virtual_zero_sized_reductions_and_add_signed_zero_parity(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Cover virtual zero-sized einsum/reduce (-Werror=div-by-zero) and add signed-zero parity."""
    from generativeqc_compiler.tensor.ir import atan2, constant

    i4, j0, k3, l5 = _idx("i", 4), _idx("j", 0), _idx("k", 3), _idx("l", 5)
    a = input_tensor("a", _spec((i4, j0, k3), dtype="float64"))
    b = input_tensor("b", _spec((k3, l5), dtype="float64"))
    v = input_tensor("v", _spec((i4,), dtype="float64"))
    neg1 = constant((-1,) * 4, TensorSpec((i4,), role="constant", dtype="float64"))
    ein0 = einsum("ijk,kl->ijl", a, b)
    red0 = reduce_sum(a, (2,))
    prog = Program(
        {
            "ein0_out": reduce_sum(ein0, (0,)),
            "red0_out": reduce_sum(red0, (0,)),
            "add_neg0": atan2(add(v, v), neg1),
            "neg_pos0": atan2(add(v, coefficients=(-1,)), neg1),
            "neg_pair": atan2(add(v, v, coefficients=(-1, -1)), neg1),
        }
    )
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(stream_reductions=True, direct_gemm=False),
    )
    assert any(s.virtual and s.node.op == "einsum" for s in plan.steps)
    assert any(s.virtual and s.node.op == "reduce" for s in plan.steps)
    bundle = pack_cpu_resident_bundle(plan, prefix="edge_")
    src = tmp_path / "edge.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [src],
        tmp_path / "edge.so",
        compile_args=[
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wshadow",
            "-ffp-contract=off",
            "-I",
            str(ROOT / "src" / "tensor"),
        ],
    )
    lib = ctypes.CDLL(str(so))
    lib.edge_model_create.restype = ctypes.c_void_p
    lib.edge_model_destroy.argtypes = [ctypes.c_void_p]
    lib.edge_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.edge_model_load_weights.restype = ctypes.c_int
    lib.edge_model_arena_ptr.argtypes = [ctypes.c_void_p]
    lib.edge_model_arena_ptr.restype = ctypes.c_void_p
    lib.edge_model_run.argtypes = [ctypes.c_void_p]
    lib.edge_model_run.restype = ctypes.c_int

    feeds = {
        "a": np.empty((4, 0, 3), dtype=np.float64),
        "b": np.ones((3, 5), dtype=np.float64),
        "v": np.array([-0.0, +0.0, -0.0, +0.0], dtype=np.float64),
    }
    ctx = lib.edge_model_create()
    try:
        if bundle.weights_blob:
            blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
                bundle.weights_blob
            )
            assert (
                lib.edge_model_load_weights(ctx, blob_buf, len(bundle.weights_blob))
                == 0
            )
        arena = lib.edge_model_arena_ptr(ctx)
        for name, arr in feeds.items():
            if name in bundle.manifest["dynamic_inputs"]:
                _write_arena(arena, bundle.manifest["dynamic_inputs"][name], arr)
        assert lib.edge_model_run(ctx) == 0
        ref = execute(prog, feeds).outputs
        for name, exp_val in ref.items():
            got = _read_arena(arena, bundle.manifest["outputs"][name])
            np.testing.assert_array_equal(got, exp_val)
            np.testing.assert_array_equal(np.signbit(got), np.signbit(exp_val))
    finally:
        lib.edge_model_destroy(ctx)


def test_cpu_resident_inner_slab_transpose_and_hoisted_indexed_scatter_parity(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Verify innermost-contiguous slab transpose and hoisted indexed scatter/max."""
    o0 = _idx("o0", 4)
    o1 = _idx("o1", 5)
    v0 = _idx("v0", 6)
    v1 = _idx("v1", 7)
    q0 = _idx("q0", 8)
    dst_n = _idx("dst_n", 6)

    t4 = input_tensor("t4", _spec((o0, o1, v0, v1), dtype="float64"))
    src_lead = input_tensor("src_lead", _spec((q0, v0, v1), dtype="float64"))
    src_mid = input_tensor("src_mid", _spec((q0, o0, v0), dtype="float64"))
    src_1d = input_tensor("src_1d", _spec((q0,), dtype="float64"))
    init_max = input_tensor("init_max", _spec((dst_n, v0, v1), dtype="float64"))
    init_max_1d = input_tensor("init_max_1d", _spec((dst_n,), dtype="float64"))
    idx = input_tensor("idx", _spec((q0,), dtype="int64"))

    prog = Program(
        {
            "tr_inner": transpose(t4, (1, 0, 2, 3)),
            "scat_lead": runtime_indexed_scatter_add(
                src_lead, ((0, idx),), (dst_n, v0, v1)
            ),
            "scat_mid": runtime_indexed_scatter_add(
                src_mid, ((1, idx),), (o0, dst_n, v0)
            ),
            "scat_1d": runtime_indexed_scatter_add(src_1d, ((0, idx),), (dst_n,)),
            "max_lead": runtime_indexed_max(init_max, src_lead, ((0, idx),)),
            "max_1d": runtime_indexed_max(init_max_1d, src_1d, ((0, idx),)),
        }
    )
    plan = plan_cuda(
        prog,
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False),
    )
    bundle = pack_cpu_resident_bundle(plan, prefix="slab_")
    src = tmp_path / "slab_strict.cpp"
    src.write_text(bundle.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [src],
        tmp_path / "slab_strict.so",
        compile_args=[
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "src" / "tensor"),
        ],
    )
    lib = ctypes.CDLL(str(so))
    lib.slab_model_create.restype = ctypes.c_void_p
    lib.slab_model_destroy.argtypes = [ctypes.c_void_p]
    lib.slab_model_arena_ptr.argtypes = [ctypes.c_void_p]
    lib.slab_model_arena_ptr.restype = ctypes.c_void_p
    lib.slab_model_run.argtypes = [ctypes.c_void_p]
    lib.slab_model_run.restype = ctypes.c_int
    rng = np.random.default_rng(777)
    feeds = {
        "t4": rng.normal(size=(4, 5, 6, 7)).astype(np.float64),
        "src_lead": rng.normal(size=(8, 6, 7)).astype(np.float64),
        "src_mid": rng.normal(size=(8, 4, 6)).astype(np.float64),
        "src_1d": rng.normal(size=(8,)).astype(np.float64),
        "init_max": rng.normal(size=(6, 6, 7)).astype(np.float64),
        "init_max_1d": rng.normal(size=(6,)).astype(np.float64),
        "idx": np.array([2, 0, 2, 5, 1, 5, 3, 2], dtype=np.int64),
    }
    ctx = lib.slab_model_create()
    try:
        arena = lib.slab_model_arena_ptr(ctx)
        for name, arr in feeds.items():
            _write_arena(arena, bundle.manifest["dynamic_inputs"][name], arr)
        assert lib.slab_model_run(ctx) == 0
        ref = execute(prog, feeds).outputs
        for name, exp_val in ref.items():
            got = _read_arena(arena, bundle.manifest["outputs"][name])
            np.testing.assert_allclose(got, exp_val, rtol=1e-13, atol=1e-13)
        # Verify out-of-bounds index fails cleanly with runtime-index error code.
        _write_arena(
            arena,
            bundle.manifest["dynamic_inputs"]["idx"],
            np.array([0, 1, 9, 0, 0, 0, 0, 0], dtype=np.int64),
        )
        assert lib.slab_model_run(ctx) < -2 * len(plan.steps)
    finally:
        lib.slab_model_destroy(ctx)
