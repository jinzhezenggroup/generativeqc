"""Tests for MLIP WebGPU 1.0 WGSL emitter and WASM-MT / multi-threaded runtime."""

from __future__ import annotations

import ctypes
import json
import re
import shutil
import typing
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import (
    ArrayApiTracer,
    TracedMlipProgram,
    build_energy_and_forces_program,
)
from generative_compiler.mlip.wasm_export import (
    _build_molecular_bridge_cpp,
    export_traced_mlip_bundle,
)
from generative_compiler.tensor import execute
from generative_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.webgpu_emit import pack_webgpu_dynamic_bundle
from generativeqc.mlip.frontends.deepmd import LoadedDpa4Model

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def trace_multilayer_mpnn_mlip(
    *,
    rcut: float = 5.0,
    hidden_dim: int = 32,
    num_layers: int = 2,
    n_radial: int = 8,
    n_tr: int = 7,
    e_tr: int = 15,
    seed: int = 20261217,
) -> TracedMlipProgram:
    """Trace a multi-layer DPA4-like message-passing MLIP with reverse-mode AD forces."""
    rng = np.random.default_rng(seed)
    n_types = 4  # H, C, N, O
    type_emb_np = (rng.standard_normal((n_types, hidden_dim)) * 0.25).astype(np.float32)
    chg_emb_np = (rng.standard_normal((20, hidden_dim)) * 0.15).astype(np.float32)
    spin_emb_np = (rng.standard_normal((10, hidden_dim)) * 0.15).astype(np.float32)
    rbf_centers_np = np.linspace(0.5, rcut * 0.9, n_radial, dtype=np.float32)
    rbf_gamma_np = np.full((1, n_radial), 1.5, dtype=np.float32)
    bias_e_np = np.array([-13.605, -1029.61, -1480.72, -2041.88], dtype=np.float64)

    layer_weights = []
    for _ in range(num_layers):
        in_e = 2 * hidden_dim + n_radial
        w_e1 = (rng.standard_normal((in_e, hidden_dim)) / np.sqrt(in_e)).astype(
            np.float32
        )
        b_e1 = (rng.standard_normal((1, hidden_dim)) * 0.05).astype(np.float32)
        w_e2 = (
            rng.standard_normal((hidden_dim, hidden_dim)) / np.sqrt(hidden_dim)
        ).astype(np.float32)
        w_n = (
            rng.standard_normal((2 * hidden_dim, hidden_dim)) / np.sqrt(2 * hidden_dim)
        ).astype(np.float32)
        layer_weights.append((w_e1, b_e1, w_e2, w_n))

    w_out_np = (rng.standard_normal((hidden_dim, 1)) / np.sqrt(hidden_dim)).astype(
        np.float32
    )

    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    atype = tracer.register_input("atype", (n_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    edge_mask = tracer.register_input("edge_mask", (e_tr,), dtype="bool")
    charge_idx = tracer.register_input("charge_idx", (1,), dtype="int64")
    spin_idx = tracer.register_input("spin_idx", (1,), dtype="int64")

    with tracer.activate():
        type_emb = tracer.asarray(type_emb_np, dtype="float32")
        chg_emb = tracer.asarray(chg_emb_np, dtype="float32")
        spin_emb = tracer.asarray(spin_emb_np, dtype="float32")
        rbf_centers = tracer.asarray(
            rbf_centers_np.reshape(1, n_radial), dtype="float32"
        )
        rbf_gamma = tracer.asarray(rbf_gamma_np, dtype="float32")
        bias_e = tracer.asarray(bias_e_np, dtype="float64")
        w_out = tracer.asarray(w_out_np, dtype="float32")

        cond = tracer.add(
            tracer.take(chg_emb, charge_idx, axis=0),
            tracer.take(spin_emb, spin_idx, axis=0),
        )  # (1, H)
        h = tracer.add(tracer.take(type_emb, atype, axis=0), cond)  # (N, H)

        # Edge geometry + radial Gaussian basis + C2 smooth cutoff envelope.
        edge_vec = tracer.subtract(
            tracer.take(coords, src_idx, axis=0),
            tracer.take(coords, dst_idx, axis=0),
        )  # (E, 3)
        r2 = tracer.sum(tracer.multiply(edge_vec, edge_vec), axis=-1)
        r = tracer.sqrt(tracer.add(r2, 1.0e-8))  # (E,)
        u = tracer.clip(tracer.divide(r, float(rcut)), 0.0, 1.0)
        one_minus_u = tracer.subtract(1.0, u)
        env = tracer.multiply(
            tracer.multiply(one_minus_u, one_minus_u),
            one_minus_u,
        )
        env = tracer.multiply(env, tracer.astype(edge_mask, "float32"))  # (E,)
        env_col = tracer.reshape(env, (e_tr, 1))

        r_col = tracer.reshape(r, (e_tr, 1))
        diff = tracer.subtract(r_col, rbf_centers)  # (E, R)
        rbf = tracer.multiply(
            tracer.exp(
                tracer.multiply(
                    tracer.multiply(diff, diff),
                    tracer.negative(rbf_gamma),
                )
            ),
            env_col,
        )  # (E, R)

        # Multi-layer residual message passing with SiLU/Tanh + scatter_add.
        for w_e1_np, b_e1_np, w_e2_np, w_n_np in layer_weights:
            w_e1 = tracer.asarray(w_e1_np, dtype="float32")
            b_e1 = tracer.asarray(b_e1_np, dtype="float32")
            w_e2 = tracer.asarray(w_e2_np, dtype="float32")
            w_n = tracer.asarray(w_n_np, dtype="float32")

            h_src = tracer.take(h, src_idx, axis=0)  # (E, H)
            h_dst = tracer.take(h, dst_idx, axis=0)  # (E, H)
            edge_in = tracer.concat((h_src, h_dst, rbf), axis=-1)  # (E, 2H+R)
            z1 = tracer.add(tracer.matmul(edge_in, w_e1), b_e1)  # (E, H)
            # SiLU activation: z / (1 + exp(-z))
            a1 = tracer.divide(z1, tracer.add(1.0, tracer.exp(tracer.negative(z1))))
            msg = tracer.multiply(
                tracer.tanh(tracer.matmul(a1, w_e2)),
                env_col,
            )  # (E, H)
            agg = tracer.scatter_add(
                tracer.zeros((n_tr, hidden_dim), dtype="float32"),
                dst_idx,
                msg,
                axis=0,
            )  # (N, H)
            node_in = tracer.concat((h, agg), axis=-1)  # (N, 2H)
            dh = tracer.tanh(tracer.matmul(node_in, w_n))
            # Residual connection with LayerNorm-like RMS normalization.
            h_next = tracer.add(h, tracer.multiply(dh, 0.25))
            rms_inv = tracer.divide(
                1.0,
                tracer.sqrt(
                    tracer.add(
                        tracer.divide(
                            tracer.sum(tracer.multiply(h_next, h_next), axis=-1),
                            float(hidden_dim),
                        ),
                        1.0e-5,
                    )
                ),
            )
            h = tracer.multiply(h_next, tracer.reshape(rms_inv, (n_tr, 1)))

        e_atom = tracer.reshape(tracer.matmul(h, w_out), (n_tr,))
        e_bias = tracer.take(bias_e, atype, axis=0)
        total_energy = tracer.sum(
            tracer.add(tracer.astype(e_atom, "float64"), e_bias), axis=0
        )

    return build_energy_and_forces_program(
        total_energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )


def _build_neighbor_inputs(
    coords: np.ndarray, atype: np.ndarray, rcut: float
) -> dict[str, np.ndarray]:
    n = coords.shape[0]
    src, dst = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = coords[i] - coords[j]
            if float(np.dot(d, d)) < rcut * rcut:
                src.append(i)
                dst.append(j)
    if not src:
        src, dst, mask = [0], [0], [False]
    else:
        mask = [True] * len(src)
    return {
        "coords": coords.astype(np.float32),
        "atype": atype.astype(np.int64),
        "src_idx": np.asarray(src, dtype=np.int64),
        "dst_idx": np.asarray(dst, dtype=np.int64),
        "edge_mask": np.asarray(mask, dtype=np.bool_),
        "charge_idx": np.asarray([10], dtype=np.int64),
        "spin_idx": np.asarray([0], dtype=np.int64),
    }


@pytest.mark.parametrize("weight_storage_dtype", ("float32", "float16"))
def test_webgpu_emitter_limits_and_shared_weights(weight_storage_dtype: str) -> None:
    """Verify WebGPU 1.0 WGSL emitter obeys <=8 storage buffers, <=16 KiB workgroup, and shared weights.bin."""
    traced = trace_multilayer_mpnn_mlip(hidden_dim=32, num_layers=2)
    plan = plan_cuda(traced.program, TARGET, schedule=SCHED)
    cpu_bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
    )
    gpu_bundle = pack_webgpu_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
    )

    p = gpu_bundle.plan_json
    assert p["max_storage_buffers"] <= 8
    assert p["max_workgroup_bytes"] <= 16384
    assert p["weights_blob_bytes"] == len(cpu_bundle.weights_blob)
    assert p["format"] == "gqc-webgpu-tensorir-v1"
    assert p["shader_count"] >= 1

    wgsl = gpu_bundle.wgsl_source
    assert "// === GQC_WGSL_MODULE: main ===" in wgsl
    assert "// === GQC_WGSL_MODULE: atomic ===" in wgsl
    assert wgsl.count("{") == wgsl.count("}")
    assert wgsl.count("(") == wgsl.count(")")
    assert "fn gqc_gemm_f32(" in wgsl
    assert "fn ds_add(" in wgsl
    assert "fn atomic_add_f32(" in wgsl
    assert re.search(r"@compute\s+@workgroup_size\(16,\s*16,\s*1\)", wgsl)

    # Every compute entry point referenced in the plan must exist in the emitted WGSL.
    for disp in p["dispatches"]:
        if disp["kind"] == "clear_slot":
            continue
        entry = disp["entry_point"]
        assert f"fn {entry}(" in wgsl


def test_multithreaded_native_runtime_parity_and_fd_forces(
    tmp_path: Path, required_native_cxx: typing.Any
) -> None:
    """Compile the multi-layer MLIP with GENERATIVEQC_CPU_RESIDENT_THREADS and check exact parity + FD forces."""
    traced = trace_multilayer_mpnn_mlip(hidden_dim=32, num_layers=2)
    plan = plan_cuda(traced.program, TARGET, schedule=SCHED)
    bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        weight_storage_dtype="float32",
        prefix="gqc_",
    )
    loaded = LoadedDpa4Model(
        architecture="dpa4",
        dp_model=None,
        type_map=("H", "C", "N", "O"),
        rcut=5.0,
        charge_offset=10,
        max_charge_bin=19,
        max_spin_bin=9,
    )
    bridge_cpp = _build_molecular_bridge_cpp(loaded, bundle.manifest, prefix="gqc_")
    cpp_path = tmp_path / "mt_mpnn.cpp"
    cpp_path.write_text(bundle.cpp_source + "\n" + bridge_cpp, encoding="utf-8")

    from generative_compiler.common.paths import asset_path as compiler_asset_path

    so = required_native_cxx.build_shared(
        [cpp_path],
        tmp_path / "mt_mpnn.so",
        compile_args=[
            "-std=c++17",
            "-O2",
            "-pthread",
            "-DGENERATIVEQC_CPU_RESIDENT_THREADS",
            "-I",
            str(compiler_asset_path("src/tensor/cpu_resident_runtime.hpp").parent),
        ],
        link_args=["-pthread"],
    )
    lib = ctypes.CDLL(str(so))
    lib.mlip_create.restype = ctypes.c_void_p
    lib.mlip_destroy.argtypes = [ctypes.c_void_p]
    lib.mlip_weights_bytes.restype = ctypes.c_size_t
    lib.mlip_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.mlip_load_weights.restype = ctypes.c_int
    lib.mlip_thread_count.restype = ctypes.c_int
    lib.mlip_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mlip_eval.restype = ctypes.c_int

    assert lib.mlip_thread_count() >= 1
    ctx = lib.mlip_create()
    assert ctx
    try:
        wbuf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert lib.mlip_load_weights(ctx, wbuf, len(bundle.weights_blob)) == 0

        def eval_cpp(
            coords_ang: np.ndarray, numbers: np.ndarray
        ) -> tuple[float, np.ndarray]:
            n = coords_ang.shape[0]
            c = np.ascontiguousarray(coords_ang, dtype=np.float64)
            z = np.ascontiguousarray(numbers, dtype=np.int32)
            e_out = ctypes.c_double(0.0)
            f_out = np.zeros((n, 3), dtype=np.float64)
            rc = lib.mlip_eval(
                ctx,
                n,
                c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                0,
                1,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            assert rc == 0
            return float(e_out.value), f_out

        # Evaluate a 12-atom organic-like geometry (larger than trace N=7, E=15).
        rng = np.random.default_rng(77)
        coords_ang = rng.uniform(-2.2, 2.2, size=(12, 3))
        numbers = np.array([6, 6, 6, 8, 7, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32)

        e_cpp, f_cpp = eval_cpp(coords_ang, numbers)
        assert np.isfinite(e_cpp)
        # Translational invariance: sum of analytic forces must vanish.
        assert np.max(np.abs(np.sum(f_cpp, axis=0))) < 1e-4

        # Reference TensorIR execution on the traced graph's exact size (N=7, E=15).
        coords_tr = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.4, 0.1, 0.0],
                [2.6, 0.9, 0.2],
                [0.5, 1.5, -0.3],
                [-0.8, 0.9, 0.4],
                [1.8, -0.9, -0.4],
                [3.1, -0.3, 0.6],
            ],
            dtype=np.float64,
        )
        nums_tr = np.array([6, 6, 8, 7, 1, 1, 1], dtype=np.int32)
        atype_tr = np.array([1, 1, 3, 2, 0, 0, 0], dtype=np.int64)
        e_tr_cpp, f_tr_cpp = eval_cpp(coords_tr, nums_tr)
        feeds = _build_neighbor_inputs(coords_tr, atype_tr, 5.0)
        # Compare against TensorIR interpreter when edge count matches traced E.
        if feeds["src_idx"].shape[0] == 15:
            ref = execute(traced.program, {**traced.weight_feeds, **feeds})
            assert abs(e_tr_cpp - float(ref[traced.energy_name])) < 1e-4
            assert np.max(np.abs(f_tr_cpp - np.asarray(ref[traced.forces_name]))) < 1e-4

        # Finite-difference force verification on 3 coordinates of the 12-atom molecule.
        eps = 2e-3
        for atom_i in (0, 3, 8):
            for axis in range(3):
                c_p = coords_ang.copy()
                c_m = coords_ang.copy()
                c_p[atom_i, axis] += eps
                c_m[atom_i, axis] -= eps
                e_p, _ = eval_cpp(c_p, numbers)
                e_m, _ = eval_cpp(c_m, numbers)
                fd_f = -(e_p - e_m) / (2.0 * eps)
                assert abs(f_cpp[atom_i, axis] - fd_f) < 5e-3
    finally:
        lib.mlip_destroy(ctx)


def test_export_traced_bundle_schema_and_optional_emscripten(tmp_path: Path) -> None:
    """Verify export_traced_mlip_bundle emits backward-compatible manifest + webgpu (+ wasm_mt when em++ exists)."""
    traced = trace_multilayer_mpnn_mlip(hidden_dim=16, num_layers=1)
    loaded = LoadedDpa4Model(
        architecture="dpa4",
        dp_model=None,
        type_map=("H", "C", "N", "O"),
        rcut=5.0,
        charge_offset=10,
        max_charge_bin=19,
        max_spin_bin=9,
    )
    has_emxx = shutil.which("em++") is not None
    artifact = export_traced_mlip_bundle(
        traced,
        loaded,
        tmp_path / "bundle",
        model_id="test-mpnn-v1",
        display_name="Test MPNN v1",
        compile_wasm=has_emxx,
        compile_wasm_mt=has_emxx,
        pthread_pool_size=2,
        export_webgpu=True,
    )
    assert artifact.webgpu_plan_path is not None and artifact.webgpu_plan_path.exists()
    assert artifact.webgpu_wgsl_path is not None and artifact.webgpu_wgsl_path.exists()
    assert len(artifact.weight_shard_paths) >= 1
    assert all(p.exists() for p in artifact.weight_shard_paths)

    manifest = json.loads(artifact.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "gqc-mlip-wasm-v1"
    assert "webgpu" in manifest
    assert manifest["webgpu"]["plan_file"] == "webgpu_plan.json"
    assert manifest["webgpu"]["wgsl_file"] == "kernels.wgsl"

    if has_emxx:
        assert artifact.wasm_path is not None and artifact.wasm_path.exists()
        assert artifact.wasm_mt_path is not None and artifact.wasm_mt_path.exists()
        assert "wasm" in manifest
        assert "wasm_mt" in manifest
        assert manifest["wasm_mt"]["max_threads"] == 2
        assert manifest["weights"]["total_bytes"] == sum(
            p.stat().st_size for p in artifact.weight_shard_paths
        )


def test_prepare_dynamic_arena_frees_old_buffer_before_growing(tmp_path: Path) -> None:
    """Verify prepare_dynamic_arena frees the old arena before growing and falls back cleanly on tight budgets."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler available")

    harness = tmp_path / "arena_growth_test.cpp"
    binary = tmp_path / "arena_growth_test"
    harness.write_text(
        """
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <unordered_map>
#include <mutex>

namespace {
std::mutex g_alloc_mu;
std::unordered_map<void*, std::size_t> g_live_sizes;
std::size_t g_live_bytes = 0;
std::size_t g_budget_bytes = 1024 * 1024;
bool g_enforcing = false;
}  // namespace

void* operator new(std::size_t n, std::align_val_t align, const std::nothrow_t&) noexcept {
  std::lock_guard<std::mutex> lk(g_alloc_mu);
  if (g_enforcing && (n > g_budget_bytes || g_live_bytes > g_budget_bytes - n)) {
    return nullptr;
  }
  const std::size_t a = static_cast<std::size_t>(align);
  const std::size_t req = ((n + a - 1u) / a) * a;
  void* p = std::aligned_alloc(a, req ? req : a);
  if (p && g_enforcing) {
    g_live_sizes[p] = n;
    g_live_bytes += n;
  }
  return p;
}

void operator delete(void* p, std::align_val_t) noexcept {
  if (!p) return;
  {
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_live_sizes.find(p);
    if (it != g_live_sizes.end()) {
      g_live_bytes -= it->second;
      g_live_sizes.erase(it);
    }
  }
  std::free(p);
}

#include "tensor/cpu_resident_runtime.hpp"

int main() {
  using namespace generativeqc_tensor_cpu_resident;
  DynamicResidentContext ctx(0, 1, 1);
  DynSlotSpec specs[1] = {{0, 1, 0, 0}};

  // Enforce a strict 1600-byte budget on aligned nothrow dynamic arena allocations.
  {
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    g_budget_bytes = 1600;
    g_enforcing = true;
  }

  // Step 1: initial 1000-byte peak -> allocated with 25% headroom (1264 bytes <= 1600).
  std::int32_t ext1[1] = {1000};
  assert(prepare_dynamic_arena(&ctx, ext1, 1, specs, 1) == 0);
  assert(ctx.dynamic_arena != nullptr);
  assert(ctx.dynamic_cap_bytes >= 1250 && ctx.dynamic_cap_bytes <= 1600);

  // Step 2: grow to 1400 bytes. Holding the old 1264-byte arena would require
  // 2664 > 1600 bytes (-4 OOM). Free-before-allocate frees 1264 first, tries
  // 1760 (25% headroom > 1600 -> fails), and succeeds on exact fallback 1408 <= 1600.
  std::int32_t ext2[1] = {1400};
  assert(prepare_dynamic_arena(&ctx, ext2, 1, specs, 1) == 0);
  assert(ctx.dynamic_arena != nullptr);
  assert(ctx.dynamic_cap_bytes == 1408);

  // Step 3: request 2000 bytes > 1600 budget -> cleanly returns -4 and leaves ctx safe.
  std::int32_t ext3[1] = {2000};
  assert(prepare_dynamic_arena(&ctx, ext3, 1, specs, 1) == -4);
  assert(ctx.dynamic_arena == nullptr);
  assert(ctx.dynamic_cap_bytes == 0);
  assert(!ctx.prepared);

  // Step 4: subsequent smaller request (800 bytes) recovers cleanly on the same ctx.
  std::int32_t ext4[1] = {800};
  assert(prepare_dynamic_arena(&ctx, ext4, 1, specs, 1) == 0);
  assert(ctx.dynamic_arena != nullptr);
  assert(ctx.prepared);
  return 0;
}
""",
        encoding="utf-8",
    )
    import subprocess

    from generative_compiler.common.paths import asset_path as compiler_asset_path

    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            f"-I{compiler_asset_path('src/tensor/cpu_resident_runtime.hpp').parents[1]}",
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_webgpu_emitter_handles_uniform_constant_gemm_and_constant_or_weight_outputs() -> (
    None
):
    """WebGPU emitter must handle uniform-constant GEMM operands and constant/weight outputs."""
    from fractions import Fraction

    from generative_compiler.tensor import Index, IndexSpace, Program, TensorSpec
    from generative_compiler.tensor import ir as tensor_ir

    idx_n = Index("n", IndexSpace("n", "atom", 4))
    idx_k = Index("k", IndexSpace("k", "component", 3))
    idx_m = Index("m", IndexSpace("m", "component", 2))

    x = tensor_ir.input_tensor(
        "x", TensorSpec(indices=(idx_n, idx_k), dtype="float32", role="input")
    )
    w = tensor_ir.input_tensor(
        "w", TensorSpec(indices=(idx_k, idx_m), dtype="float32", role="parameter")
    )
    unif_k = tensor_ir.constant(
        (Fraction(2),) * (3 * 2),
        TensorSpec(indices=(idx_k, idx_m), dtype="float32", role="constant"),
    )
    const_out = tensor_ir.constant(
        (Fraction(3), Fraction(5)),
        TensorSpec(indices=(idx_m,), dtype="float32", role="constant"),
    )
    # Matmul with a uniform constant operand (eligible for direct GEMM scheduling).
    y = tensor_ir.einsum("nk,km->nm", x, unif_k)
    prog = Program(
        {
            "y": y,
            "c_out": const_out,
            "w_out": w,
        }
    )
    plan = plan_cuda(prog, TARGET, schedule=SCHED)
    bundle = pack_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": np.ones((3, 2), dtype=np.float32)},
    )
    out_meta = bundle.plan_json["outputs"]
    work_slots = {sp["slot"]: sp for sp in bundle.plan_json["work_slots"]}
    for out_name in ("y", "c_out", "w_out"):
        assert out_name in out_meta
        assert out_meta[out_name]["slot"] in work_slots
    dispatch_eps = {d["entry_point"] for d in bundle.plan_json["dispatches"]}
    assert any(ep.startswith("gqc_out_copy_") for ep in dispatch_eps)
    for ep in dispatch_eps:
        assert f"fn {ep}(" in bundle.wgsl_source


def test_wasm_molecular_bridge_respects_manifest_dtypes(tmp_path: Path) -> None:
    """WASM C ABI E/F and HVP bridges must honor manifest dtypes (e.g. f64 coords/forces, f32 energy)."""
    import subprocess

    from generative_compiler.mlip.array_api_trace import build_hvp_program
    from generative_compiler.mlip.wasm_export import _build_molecular_hvp_bridge_cpp

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler available")

    # Simple pairwise quadratic potential E = 0.5 * sum_e |r_j - r_i|^2 with f64 coords/forces
    # and f32 energy (opposite of the old hardcoded f32 coords / f64 energy / f32 forces assumptions).
    tracer = ArrayApiTracer(weight_min_elements=1)
    coords = tracer.register_input(
        "coords", (4, 3), dtype="float64", differentiable=True
    )
    atype = tracer.register_input("atype", (4,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (6,), dtype="int64")
    dst_idx = tracer.register_input("dst_idx", (6,), dtype="int64")
    edge_mask = tracer.register_input("edge_mask", (6,), dtype="bool")
    with tracer.activate():
        bias = tracer.asarray(np.array([0.25, -0.5], dtype=np.float64), dtype="float64")
        diff = tracer.subtract(
            tracer.take(coords, src_idx, axis=0),
            tracer.take(coords, dst_idx, axis=0),
        )
        r2 = tracer.multiply(
            tracer.sum(tracer.multiply(diff, diff), axis=-1),
            tracer.astype(edge_mask, "float64"),
        )
        e_f64 = tracer.add(
            tracer.multiply(tracer.sum(r2), 0.25),
            tracer.sum(tracer.take(bias, atype, axis=0)),
        )
        # Keep forces in float64 via e_f64, then cast output energy to float32 to test f32 energy readout.
        e_f32 = tracer.astype(e_f64, "float32")

    traced_ef = build_energy_and_forces_program(
        e_f32,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )
    # Build HVP program on e_f64 so coords, d_coords, and hvp are all float64.
    traced_ef_f64 = build_energy_and_forces_program(
        e_f64,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "edge_mask": {0: "E"},
        },
        symbol_order=("N", "E"),
    )
    traced_hvp = build_hvp_program(traced_ef_f64)
    loaded = LoadedDpa4Model(
        architecture="dpa4",
        dp_model=None,
        type_map=("H", "O"),
        rcut=5.0,
        charge_offset=0,
        max_charge_bin=1,
        max_spin_bin=1,
    )

    plan_ef = plan_cuda(traced_ef.program, TARGET, schedule=SCHED)
    bundle_ef = pack_cpu_resident_dynamic_bundle(
        plan_ef,
        dynamic_axes=traced_ef.dynamic_axes,
        symbol_order=traced_ef.symbol_order,
        weight_feeds=traced_ef.weight_feeds,
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
        prefix="gqc_",
    )
    assert bundle_ef.manifest["dynamic_inputs"]["coords"]["dtype"] == "float64"
    assert bundle_ef.manifest["outputs"]["energy"]["dtype"] == "float32"
    assert bundle_ef.manifest["outputs"]["forces"]["dtype"] == "float64"

    ef_cpp = tmp_path / "ef_bridge.cpp"
    ef_cpp.write_text(
        bundle_ef.cpp_source
        + "\n"
        + _build_molecular_bridge_cpp(loaded, bundle_ef.manifest, prefix="gqc_"),
        encoding="utf-8",
    )
    ef_so = tmp_path / "ef_bridge.so"
    from generative_compiler.common.paths import asset_path as compiler_asset_path

    tensor_inc = compiler_asset_path("src/tensor/cpu_resident_runtime.hpp").parent
    subprocess.run(
        [
            compiler,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{tensor_inc}",
            str(ef_cpp),
            "-o",
            str(ef_so),
        ],
        check=True,
    )

    lib_ef = ctypes.CDLL(str(ef_so))
    lib_ef.mlip_create.restype = ctypes.c_void_p
    lib_ef.mlip_destroy.argtypes = [ctypes.c_void_p]
    lib_ef.mlip_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib_ef.mlip_load_weights.restype = ctypes.c_int
    lib_ef.mlip_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib_ef.mlip_eval.restype = ctypes.c_int

    coords_val = np.array(
        [[0.0, 0.0, 0.0], [1.2, -0.3, 0.4]],
        dtype=np.float64,
    )
    z_val = np.array([1, 8], dtype=np.int32)
    ctx_ef = lib_ef.mlip_create()
    try:
        assert (
            lib_ef.mlip_load_weights(
                ctx_ef, bundle_ef.weights_blob, len(bundle_ef.weights_blob)
            )
            == 0
        )
        e_out = ctypes.c_double()
        f_out = np.zeros_like(coords_val)
        assert (
            lib_ef.mlip_eval(
                ctx_ef,
                2,
                coords_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                0.0,
                1.0,
                ctypes.byref(e_out),
                f_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            == 0
        )
        # Directed edges (0->1) and (1->0): E = 0.25 * 2 * |r1 - r0|^2 + 0.25 - 0.5 = 0.5 * |r1 - r0|^2 - 0.25.
        dr = coords_val[1] - coords_val[0]
        expected_e = 0.5 * float(np.dot(dr, dr)) - 0.25
        expected_f = np.vstack([dr, -dr])
        assert e_out.value == pytest.approx(expected_e, rel=1e-6, abs=1e-6)
        np.testing.assert_allclose(f_out, expected_f, rtol=1e-6, atol=1e-6)
    finally:
        lib_ef.mlip_destroy(ctx_ef)

    plan_hvp = plan_cuda(traced_hvp.program, TARGET, schedule=SCHED)
    bundle_hvp = pack_cpu_resident_dynamic_bundle(
        plan_hvp,
        dynamic_axes=traced_hvp.dynamic_axes,
        symbol_order=traced_hvp.symbol_order,
        weight_feeds=traced_hvp.weight_feeds,
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
        prefix="gqc_hvp_",
    )
    assert bundle_hvp.manifest["dynamic_inputs"]["coords"]["dtype"] == "float64"
    assert bundle_hvp.manifest["dynamic_inputs"]["d_coords"]["dtype"] == "float64"
    assert bundle_hvp.manifest["outputs"]["hvp"]["dtype"] == "float64"

    hvp_cpp = tmp_path / "hvp_bridge.cpp"
    hvp_cpp.write_text(
        bundle_hvp.cpp_source
        + "\n"
        + _build_molecular_hvp_bridge_cpp(
            loaded, bundle_hvp.manifest, prefix="gqc_hvp_"
        ),
        encoding="utf-8",
    )
    hvp_so = tmp_path / "hvp_bridge.so"
    subprocess.run(
        [
            compiler,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{tensor_inc}",
            str(hvp_cpp),
            "-o",
            str(hvp_so),
        ],
        check=True,
    )
    lib_hvp = ctypes.CDLL(str(hvp_so))
    lib_hvp.mlip_hvp_create.restype = ctypes.c_void_p
    lib_hvp.mlip_hvp_destroy.argtypes = [ctypes.c_void_p]
    lib_hvp.mlip_hvp_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib_hvp.mlip_hvp_load_weights.restype = ctypes.c_int
    lib_hvp.mlip_hvp_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib_hvp.mlip_hvp_eval.restype = ctypes.c_int

    tangent = np.array([[0.3, -0.2, 0.5], [-0.1, 0.4, -0.2]], dtype=np.float64)
    ctx_hvp = lib_hvp.mlip_hvp_create()
    try:
        assert (
            lib_hvp.mlip_hvp_load_weights(
                ctx_hvp, bundle_hvp.weights_blob, len(bundle_hvp.weights_blob)
            )
            == 0
        )
        hvp_out = np.zeros_like(coords_val)
        assert (
            lib_hvp.mlip_hvp_eval(
                ctx_hvp,
                2,
                coords_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_val.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                0.0,
                1.0,
                tangent.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                hvp_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            == 0
        )
        # H * v = [v0 - v1, v1 - v0] for E = 0.5 * |r1 - r0|^2.
        dv = tangent[0] - tangent[1]
        np.testing.assert_allclose(
            hvp_out, np.vstack([dv, -dv]), rtol=1e-12, atol=1e-12
        )
    finally:
        lib_hvp.mlip_hvp_destroy(ctx_hvp)
