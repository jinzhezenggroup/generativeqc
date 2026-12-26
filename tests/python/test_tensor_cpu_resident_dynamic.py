"""Executable tests for optimized dynamic-extent CPU/WASM resident lowering."""

from __future__ import annotations

import ctypes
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
    constant,
    einsum,
    execute,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    transpose,
)
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.ir import atan2, concat

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")


def _idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _spec(indices: tuple[Index, ...], dtype: str = "float64") -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input")


def _build_dynamic_program(n_atoms: int, n_edges: int) -> Program:
    n = _idx("N", n_atoms)
    e = _idx("E", n_edges)
    f = _idx("F", 12)
    f2 = _idx("F2", 24)
    h = _idx("H", 4)
    d = _idx("D", 5)
    k = _idx("K", 3)

    node_x = input_tensor("node_x", _spec((n, f)))
    src_idx = input_tensor("src_idx", _spec((e,), dtype="int64"))
    dst_idx = input_tensor("dst_idx", _spec((e,), dtype="int64"))
    edge_w = input_tensor("edge_w", _spec((e, f)))
    t4 = input_tensor("t4", _spec((e, h, d, k)))
    u3 = input_tensor("u3", _spec((h, d, k)))
    v_sz = input_tensor("v_sz", _spec((n,)))
    neg1 = constant((-1,) * n_atoms, TensorSpec((n,), role="constant", dtype="float64"))

    h_src = runtime_indexed_select(node_x, ((0, src_idx),), e)
    h_dst = runtime_indexed_select(node_x, ((0, dst_idx),), e)
    msg = multiply(add(h_src, h_dst, coefficients=(1, -1)), edge_w)
    cat_e = concat((h_src, msg), 1, f2)
    agg_sum = runtime_indexed_scatter_add(msg, ((0, dst_idx),), (n, f))
    agg_max = runtime_indexed_max(node_x, msg, ((0, dst_idx),))
    tr_2d = transpose(cat_e, (1, 0))
    tr_3d = transpose(t4, (0, 1, 3, 2))
    ein_e = einsum("ehdk,hdk->eh", t4, u3, coefficient=-1)
    red_e = reduce_sum(cat_e, (1,))
    red_rev = reduce_sum(t4, (3, 2))
    sz_add = atan2(add(v_sz, v_sz), neg1)
    sz_neg = atan2(add(v_sz, coefficients=(-1,)), neg1)
    return Program(
        {
            "agg_sum": agg_sum,
            "agg_max": agg_max,
            "tr_2d": tr_2d,
            "tr_3d": tr_3d,
            "ein_e": ein_e,
            "red_e": red_e,
            "red_rev": red_rev,
            "sz_add": sz_add,
            "sz_neg": sz_neg,
        }
    )


@pytest.mark.parametrize("threaded", [False, True])
def test_dynamic_resident_optimized_fast_paths_parity_and_errors(
    tmp_path: Path, required_native_cxx: object, threaded: bool
) -> None:
    """Verify scatter/gather/concat/transpose/hoisted einsum/reduce and OOB/empty handling."""
    prog_trace = _build_dynamic_program(7, 13)
    plan = plan_cuda(
        optimize(prog_trace),
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=True),
    )
    bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "node_x": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_w": {0: "E"},
            "t4": {0: "E"},
            "v_sz": {0: "N"},
        },
        symbol_order=("N", "E"),
        prefix="dopt_",
    )
    assert "dyn_tiled_transpose_2d" in bundle.cpp_source
    assert "std::memmove" in bundle.cpp_source

    sub = tmp_path / ("mt" if threaded else "st")
    sub.mkdir(parents=True, exist_ok=True)
    src = sub / "dyn.cpp"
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
    so = required_native_cxx.build_shared([src], sub / "dyn.so", compile_args=flags)  # type: ignore[attr-defined]
    lib = ctypes.CDLL(str(so))
    lib.dopt_model_create.restype = ctypes.c_void_p
    lib.dopt_model_destroy.argtypes = [ctypes.c_void_p]
    lib.dopt_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.dopt_model_load_weights.restype = ctypes.c_int
    lib.dopt_model_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.dopt_model_prepare.restype = ctypes.c_int
    lib.dopt_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dopt_model_slot_ptr.restype = ctypes.c_void_p
    lib.dopt_model_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dopt_model_slot_bytes.restype = ctypes.c_size_t
    lib.dopt_model_run.argtypes = [ctypes.c_void_p]
    lib.dopt_model_run.restype = ctypes.c_int

    rng = np.random.default_rng(1201)
    ctx = lib.dopt_model_create()
    try:
        if bundle.weights_blob:
            blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
                bundle.weights_blob
            )
            assert (
                lib.dopt_model_load_weights(ctx, blob_buf, len(bundle.weights_blob))
                == 0
            )
        dyn_in = bundle.manifest["dynamic_inputs"]
        out_meta = bundle.manifest["outputs"]

        for n_atoms, n_edges in ((1, 0), (5, 11), (37, 69)):
            syms = (ctypes.c_int32 * 2)(n_atoms, n_edges)
            assert lib.dopt_model_prepare(ctx, syms, 2) == 0
            feeds = {
                "node_x": rng.normal(size=(n_atoms, 12)),
                "src_idx": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
                "dst_idx": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
                "edge_w": rng.normal(size=(n_edges, 12)),
                "t4": rng.normal(size=(n_edges, 4, 5, 3)),
                "u3": rng.normal(size=(4, 5, 3)),
                "v_sz": np.resize(np.array([-0.0, +0.0]), (n_atoms,)),
            }
            for name, arr in feeds.items():
                slot = dyn_in[name]["slot"]
                raw = np.ascontiguousarray(arr).tobytes()
                assert lib.dopt_model_slot_bytes(ctx, slot) == len(raw)
                if raw:
                    ctypes.memmove(lib.dopt_model_slot_ptr(ctx, slot), raw, len(raw))
            assert lib.dopt_model_run(ctx) == 0
            ref_prog = _build_dynamic_program(n_atoms, n_edges)
            ref = execute(ref_prog, feeds).outputs
            for name, exp_val in ref.items():
                slot = out_meta[name]["slot"]
                nb = lib.dopt_model_slot_bytes(ctx, slot)
                buf = (ctypes.c_ubyte * nb)()
                if nb:
                    ctypes.memmove(buf, lib.dopt_model_slot_ptr(ctx, slot), nb)
                got = np.frombuffer(buf, dtype=np.float64).reshape(exp_val.shape)
                if name.startswith("sz_") or exp_val.size == 0:
                    np.testing.assert_array_equal(got, exp_val)
                    np.testing.assert_array_equal(np.signbit(got), np.signbit(exp_val))
                else:
                    np.testing.assert_allclose(got, exp_val, rtol=1e-12, atol=1e-12)

        # Out-of-bounds runtime index must fail closed with negative error code.
        syms_oob = (ctypes.c_int32 * 2)(4, 3)
        assert lib.dopt_model_prepare(ctx, syms_oob, 2) == 0
        oob_feeds = {
            "node_x": np.ones((4, 12)),
            "src_idx": np.array([0, 4, 1], dtype=np.int64),
            "dst_idx": np.array([0, 1, 2], dtype=np.int64),
            "edge_w": np.ones((3, 12)),
            "t4": np.ones((3, 4, 5, 3)),
            "u3": np.ones((4, 5, 3)),
            "v_sz": np.zeros(4),
        }
        for name, arr in oob_feeds.items():
            slot = dyn_in[name]["slot"]
            raw = np.ascontiguousarray(arr).tobytes()
            ctypes.memmove(lib.dopt_model_slot_ptr(ctx, slot), raw, len(raw))
        assert lib.dopt_model_run(ctx) < 0
    finally:
        lib.dopt_model_destroy(ctx)
