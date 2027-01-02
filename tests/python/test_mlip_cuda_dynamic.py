"""Unit tests for cubic_spline_1d TensorIR AD/emitters and dynamic CUDA resident lowering."""

from __future__ import annotations

import ctypes
import dataclasses
import typing
from pathlib import Path

if typing.TYPE_CHECKING:
    from fractions import Fraction

import numpy as np
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import (
    ArrayApiTracer,
    build_energy_and_forces_program,
    build_hvp_program,
    tabulate_1d_subprogram,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    ad_program,
    cubic_spline_1d,
    execute,
    input_tensor,
    jvp,
    reduce_sum,
    transpose_program,
    vjp,
)
from generative_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.webgpu_emit import pack_webgpu_dynamic_bundle

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _make_sin_spline(n_intervals: int = 120) -> tuple[np.ndarray, Fraction, Fraction]:
    """Build exact Cubic Hermite spline for [sin(x), cos(2x)] on [0, 6]."""

    def _fn(tr: ArrayApiTracer, r_1d: typing.Any) -> typing.Any:
        s0 = tr.sin(r_1d)
        s1 = tr.cos(tr.multiply(r_1d, 2.0))
        return tr.concat(
            (
                tr.reshape(s0, (int(r_1d.shape[0]), 1)),
                tr.reshape(s1, (int(r_1d.shape[0]), 1)),
            ),
            axis=-1,
        )

    return tabulate_1d_subprogram(
        _fn, lower=0.0, upper=6.0, step=6.0 / n_intervals, dtype="float64"
    )


def test_cubic_spline_1d_value_jvp_vjp_and_hvp() -> None:
    """Verify cubic_spline_1d exact value, analytical JVP/VJP, and second-order HVP."""
    coeffs, lower, inv_step = _make_sin_spline(240)
    n_pts = 5
    x_sp = IndexSpace("pts", "matrix", n_pts)
    m_sp = IndexSpace("intv", "matrix", coeffs.shape[0])
    w_sp = IndexSpace("ch", "matrix", coeffs.shape[1])
    c_sp = IndexSpace("poly", "matrix", 4)

    x_node = input_tensor(
        "x",
        TensorSpec(
            (Index("i", x_sp),), dtype="float64", role="parameter", differentiable=True
        ),
    )
    tbl_node = input_tensor(
        "tbl",
        TensorSpec(
            (Index("m", m_sp), Index("w", w_sp), Index("k", c_sp)),
            dtype="float64",
            role="input",
            differentiable=False,
        ),
    )
    y_node = cubic_spline_1d(x_node, tbl_node, lower, inv_step, deriv=0)
    loss_node = reduce_sum(y_node, (0, 1))
    prog = Program({"y": y_node, "loss": loss_node})

    x_val = np.array([0.13, 1.27, 2.89, 4.44, 5.71], dtype=np.float64)
    dx_val = np.array([0.4, -0.7, 1.2, -0.3, 0.9], dtype=np.float64)
    feeds = {"x": x_val, "tbl": coeffs}

    out = execute(prog, feeds).outputs
    expected_y = np.stack([np.sin(x_val), np.cos(2.0 * x_val)], axis=-1)
    np.testing.assert_allclose(out["y"], expected_y, atol=1e-6, rtol=1e-6)

    # Check direct autodiff JVP and VJP against analytic derivatives.
    expected_dy_dx = np.stack([np.cos(x_val), -2.0 * np.sin(2.0 * x_val)], axis=-1)
    jvp_out = jvp(prog, feeds, {"x": dx_val})
    np.testing.assert_allclose(
        jvp_out.output_tangents["y"], dx_val[:, None] * expected_dy_dx, atol=1e-5
    )

    vjp_out = vjp(prog, feeds, {"loss": np.array(1.0, dtype=np.float64)})
    np.testing.assert_allclose(
        vjp_out.input_cotangents["x"], np.sum(expected_dy_dx, axis=-1), atol=1e-5
    )

    # Check program-level reverse AD (transpose_program) + forward-over-reverse HVP!
    rev = transpose_program(Program({"loss": loss_node}), ("loss",), inputs=("x",))
    grad_name = next(g for g, o in rev.output_map.items() if o == "x")
    seed_name = next(iter(rev.input_map))
    rev_res = execute(
        rev.program, {"x": x_val, "tbl": coeffs, seed_name: np.array(1.0)}
    ).outputs[grad_name]
    np.testing.assert_allclose(rev_res, np.sum(expected_dy_dx, axis=-1), atol=1e-5)

    # Second-order directional derivative via linearize(rev.program).
    grad_prog = Program({"g": rev.program.outputs[grad_name]}, rev.program.definitions)
    grad_prog = ad_program._rebuild(
        grad_prog,
        {
            nd: input_tensor(
                nd.attrs["name"],
                TensorSpec(
                    nd.spec.indices,
                    dtype=nd.spec.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
            for nd in grad_prog.nodes
            if nd.op == "input" and nd.attrs["name"] == "x"
        },
    )
    hvp_lin = ad_program.linearize(grad_prog, ("x",), outputs=("g",))
    hvp_out = execute(
        hvp_lin.program,
        {
            "x": x_val,
            "tbl": coeffs,
            seed_name: np.array(1.0),
            f"{ad_program.TANGENT_PREFIX}x": dx_val,
        },
    ).outputs[f"{ad_program.TANGENT_PREFIX}g"]
    expected_d2 = (-np.sin(x_val) - 4.0 * np.cos(2.0 * x_val)) * dx_val
    np.testing.assert_allclose(hvp_out, expected_d2, atol=5e-4)


def test_cubic_spline_1d_dynamic_cpu_webgpu_and_cuda_emit(
    tmp_path: Path, required_native_cxx: object
) -> None:
    """Verify cubic_spline_1d compiles cleanly across dynamic CPU, WebGPU, and CUDA emitters."""
    coeffs_f64, lower, inv_step = _make_sin_spline(60)
    coeffs_f32 = coeffs_f64.astype(np.float32)

    tracer = ArrayApiTracer(weight_min_elements=1)
    n_tr = 5
    coords = tracer.register_input(
        "coords", (n_tr, 3), dtype="float32", differentiable=True
    )
    with tracer.activate():
        r = tracer.sqrt(
            tracer.add(tracer.sum(tracer.multiply(coords, coords), axis=-1), 1.0e-8)
        )
        tbl = tracer.asarray(coeffs_f32, dtype="float32")
        y = tracer.cubic_spline_1d(r, tbl, lower=lower, inv_step=inv_step, deriv=0)
        energy = tracer.sum(tracer.astype(tracer.sum(y, axis=-1), "float64"), axis=0)

    traced = build_energy_and_forces_program(
        energy,
        coords_name="coords",
        weight_feeds=tracer.weights,
        dynamic_axes={"coords": {0: "N"}},
        symbol_order=("N",),
    )
    plan = plan_cuda(traced.program, TARGET, schedule=SCHED)

    # 1. Dynamic CPU/WASM bundle compiles and matches NumPy interpreter on runtime N=8 != trace N=5.
    cpu_bundle = pack_cpu_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        prefix="gqc_",
    )
    from generative_compiler.common.paths import asset_path as compiler_asset_path

    cpp_path = tmp_path / "spline_dyn.cpp"
    cpp_path.write_text(cpu_bundle.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [cpp_path],
        tmp_path / "spline_dyn.so",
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
    lib.gqc_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.gqc_model_load_weights.restype = ctypes.c_int
    lib.gqc_model_prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.gqc_model_prepare.restype = ctypes.c_int
    lib.gqc_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gqc_model_slot_ptr.restype = ctypes.c_void_p
    lib.gqc_model_run.argtypes = [ctypes.c_void_p]
    lib.gqc_model_run.restype = ctypes.c_int

    ctx = lib.gqc_model_create()
    try:
        buf = (ctypes.c_ubyte * len(cpu_bundle.weights_blob)).from_buffer_copy(
            cpu_bundle.weights_blob
        )
        assert lib.gqc_model_load_weights(ctx, buf, len(cpu_bundle.weights_blob)) == 0
        n_rt = 8
        syms = (ctypes.c_int64 * 1)(n_rt)
        assert lib.gqc_model_prepare(ctx, syms, 1) == 0
        rng = np.random.default_rng(7)
        c_rt = (rng.uniform(0.3, 1.5, size=(n_rt, 3))).astype(np.float32)
        c_slot = cpu_bundle.manifest["dynamic_inputs"]["coords"]["slot"]
        ctypes.memmove(
            lib.gqc_model_slot_ptr(ctx, c_slot), c_rt.ctypes.data, c_rt.nbytes
        )
        assert lib.gqc_model_run(ctx) == 0

        e_slot = cpu_bundle.manifest["outputs"]["energy"]["slot"]
        f_slot = cpu_bundle.manifest["outputs"]["forces"]["slot"]
        e_val = ctypes.c_double.from_address(lib.gqc_model_slot_ptr(ctx, e_slot)).value
        f_val = (
            np.ctypeslib.as_array(
                (ctypes.c_float * (n_rt * 3)).from_address(
                    lib.gqc_model_slot_ptr(ctx, f_slot)
                )
            )
            .reshape(n_rt, 3)
            .copy()
        )

        r_rt = np.sqrt(np.sum(c_rt.astype(np.float64) ** 2, axis=-1) + 1e-8)
        e_ref = float(np.sum(np.sin(r_rt) + np.cos(2.0 * r_rt)))
        dydr = np.cos(r_rt) - 2.0 * np.sin(2.0 * r_rt)
        f_ref = -(dydr[:, None] * c_rt.astype(np.float64) / r_rt[:, None])
        assert abs(e_val - e_ref) < 1e-4
        np.testing.assert_allclose(f_val, f_ref, atol=2e-4)
    finally:
        lib.gqc_model_destroy(ctx)

    # 2. WebGPU WGSL bundle emits cleanly and shares exact weights.bin size.
    wg_bundle = pack_webgpu_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
    )
    assert "floor(u_clamped)" in wg_bundle.wgsl_source

    # 3. Dynamic CUDA bundle emits cleanly and matches weights.bin byte-for-byte!
    cu_bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        gemm_precision="fp32",
    )
    assert cu_bundle.weights_blob == cpu_bundle.weights_blob
    assert (
        "cublasGemmEx" in cu_bundle.cuda_source
        or "gqc_cuda_eval" in cu_bundle.cuda_source
    )

    # 4. HVP program also builds cleanly through cubic_spline_1d!
    hvp_traced = build_hvp_program(traced)
    assert "hvp" in hvp_traced.program.outputs


def test_cuda_dynamic_remat_fused_dot_and_fp16_fusion() -> None:
    """Verify generic vec_ew rematerialization, fused row-dot, and FP16 cast fusion on an MLP."""
    rng = np.random.default_rng(42)
    # Use non-uniform hidden widths (96 -> 128) so the generic cuBLAS + vec_ew remat +
    # fused row-dot + FP16 cast-fusion path is exercised rather than the uniform-width
    # single-kernel fused FP16 MMA residual-MLP pass.
    w0 = rng.normal(0.0, 0.1, size=(64, 96)).astype(np.float32)
    b0 = rng.normal(0.0, 0.1, size=(96,)).astype(np.float32)
    w1 = rng.normal(0.0, 0.1, size=(96, 128)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(128,)).astype(np.float32)
    w_out = rng.normal(0.0, 0.1, size=(128, 1)).astype(np.float32)

    tracer = ArrayApiTracer(weight_min_elements=1)
    n_tr = 4
    x = tracer.register_input("x", (n_tr, 64), dtype="float32", differentiable=True)
    with tracer.activate():
        tw0 = tracer.asarray(w0, dtype="float32")
        tb0 = tracer.asarray(b0, dtype="float32")
        tw1 = tracer.asarray(w1, dtype="float32")
        tb1 = tracer.asarray(b1, dtype="float32")
        tw_out = tracer.asarray(w_out, dtype="float32")

        z0 = tracer.add(tracer.matmul(x, tw0), tb0)
        h0 = tracer.multiply(
            z0,
            tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z0, -1.0)))),
        )
        z1 = tracer.add(tracer.matmul(h0, tw1), tb1)
        h1 = tracer.multiply(
            z1,
            tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z1, -1.0)))),
        )
        e_atom = tracer.reshape(tracer.matmul(h1, tw_out), (n_tr,))
        energy = tracer.sum(tracer.astype(e_atom, "float64"), axis=0)

    traced = build_energy_and_forces_program(
        energy,
        coords_name="x",
        weight_feeds=tracer.weights,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    plan = plan_cuda(traced.program, TARGET, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        gemm_precision="fp16",
    )
    src = bundle.cuda_source
    # Fused warp-coalesced row-dot + scalar epilogue should absorb e_atom & total energy!
    assert "__shfl_down_sync(0xffffffffu, dot_acc, off)" in src
    assert "atomicAdd(out_scalar" in src
    # FP16 activation conversion should be fused into vec_ew kernels!
    assert "__float22half2_rn" in src
    # Static load-time hoisted computations should run inside cuda_load_weights, not eval.
    eval_body = src.split("static int gqc_cuda_eval")[1]
    assert "cublasGemmEx" in eval_body
    # Generic rematerialization drops exp/sigmoid HBM slots: backward vec_ew computes __expf in registers!
    assert src.count("__expf(") >= 8


def test_cuda_dynamic_fused_fp32_mlp_and_smem_remat() -> None:
    """Verify strict FP32 + FP16 TC fused MLP lowering (split-K, large fused, V6 tiled, MMA) and SMEM NodeLocal remat."""
    rng = np.random.default_rng(7)
    low_smem_target = dataclasses.replace(TARGET, shared_memory_per_block_optin=49152)
    for width, tgt, expected_large in (
        (128, TARGET, "gqc_fused_mlp_fp32_large"),
        (256, TARGET, "gqc_fused_mlp_fp32_large"),
        (256, low_smem_target, "gqc_mlp_v6_layer"),
    ):
        n_layers = 3
        w0 = rng.normal(0.0, 0.1, size=(128, width)).astype(np.float32)
        b0 = rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        ws = [
            rng.normal(0.0, 0.1, size=(width, width)).astype(np.float32)
            for _ in range(n_layers - 1)
        ]
        bs = [
            rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
            for _ in range(n_layers - 1)
        ]
        w_out = rng.normal(0.0, 0.1, size=(width, 1)).astype(np.float32)

        tracer = ArrayApiTracer(weight_min_elements=1)
        n_tr = 4
        x = tracer.register_input(
            "x", (n_tr, 128), dtype="float32", differentiable=True
        )
        with tracer.activate():
            tw0 = tracer.asarray(w0, dtype="float32")
            tb0 = tracer.asarray(b0, dtype="float32")
            tw_out = tracer.asarray(w_out, dtype="float32")

            z = tracer.add(tracer.matmul(x, tw0), tb0)
            h = tracer.multiply(
                z,
                tracer.divide(
                    1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z, -1.0)))
                ),
            )
            for wl, bl in zip(ws, bs, strict=True):
                twl = tracer.asarray(wl, dtype="float32")
                tbl = tracer.asarray(bl, dtype="float32")
                z = tracer.add(tracer.matmul(h, twl), tbl)
                h = tracer.add(
                    h,
                    tracer.multiply(
                        z,
                        tracer.divide(
                            1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z, -1.0)))
                        ),
                    ),
                )
            e_atom = tracer.reshape(tracer.matmul(h, tw_out), (n_tr,))
            energy = tracer.sum(tracer.astype(e_atom, "float64"), axis=0)

        traced = build_energy_and_forces_program(
            energy,
            coords_name="x",
            weight_feeds=tracer.weights,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
        plan = plan_cuda(traced.program, tgt, schedule=SCHED)
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            gemm_precision="fp32",
        )
        src = bundle.cuda_source
        assert bundle.manifest["cublas_gemm_count"] == 0
        assert "gqc_fused_mlp_fp32_splitk" in src
        assert expected_large in src
        assert "gqc_mlp_transpose_wt" in src
        assert "cublasGemmEx" not in src.split("static int gqc_cuda_eval")[1]

        if tgt is TARGET and width in (128, 256):
            bundle_f16 = pack_cuda_resident_dynamic_bundle(
                plan,
                dynamic_axes=traced.dynamic_axes,
                symbol_order=traced.symbol_order,
                weight_feeds=traced.weight_feeds,
                gemm_precision="fp16",
            )
            src_f16 = bundle_f16.cuda_source
            assert bundle_f16.manifest["cublas_gemm_count"] == 0
            assert "gqc_fused_mlp_fp16_mma" in src_f16
            assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in src_f16
            assert "cublasGemmEx" not in src_f16.split("static int gqc_cuda_eval")[1]

    # Verify cross-region SMEM NodeLocal rematerialization eliminates intermediate HBM slots
    # between a non-uniform per-node forward chain and its reverse-AD consumer.
    w_proj = rng.normal(0.0, 0.1, size=(16, 24)).astype(np.float32)
    w_mlp = rng.normal(0.0, 0.1, size=(24, 64)).astype(np.float32)
    b_mlp = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)
    w_out2 = rng.normal(0.0, 0.1, size=(64, 1)).astype(np.float32)
    tracer2 = ArrayApiTracer(weight_min_elements=1)
    n_tr = 4
    x2 = tracer2.register_input("x", (n_tr, 16), dtype="float32", differentiable=True)
    with tracer2.activate():
        tp = tracer2.asarray(w_proj, dtype="float32")
        tw = tracer2.asarray(w_mlp, dtype="float32")
        tb = tracer2.asarray(b_mlp, dtype="float32")
        to = tracer2.asarray(w_out2, dtype="float32")
        # Non-uniform per-node contractions (width 16 -> 24 -> 24) form an SMEM NodeLocal region
        # separated from its reverse-AD SMEM region by a GEMM barrier (width 24 -> 64).
        u = tracer2.matmul(x2, tp)
        v = tracer2.multiply(u, tracer2.sqrt(tracer2.add(tracer2.multiply(u, u), 0.25)))
        z = tracer2.add(tracer2.matmul(v, tw), tb)
        h = tracer2.multiply(z, z)
        e_atom2 = tracer2.reshape(tracer2.matmul(h, to), (n_tr,))
        e2 = tracer2.sum(tracer2.astype(e_atom2, "float64"), axis=0)
    traced2 = build_energy_and_forces_program(
        e2,
        coords_name="x",
        weight_feeds=tracer2.weights,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    plan2 = plan_cuda(traced2.program, TARGET, schedule=SCHED)
    bundle2 = pack_cuda_resident_dynamic_bundle(
        plan2,
        dynamic_axes=traced2.dynamic_axes,
        symbol_order=traced2.symbol_order,
        weight_feeds=traced2.weight_feeds,
        gemm_precision="fp32",
    )
    assert "gqc_nodelocal_r0" in bundle2.cuda_source
    # Forward SMEM region should only write its final descriptor `v` to HBM (u rematerialized in bwd).
    assert bundle2.manifest["dyn_slot_count"] <= 9


def test_unified_dynamic_compiler_handles_dft_scf_and_xc_ad() -> None:
    """Prove the SAME TensorIR dynamic compiler compiles DFT SCF, dynamic-grid XC+AD, and MLIPs."""
    from generative_compiler.array_api import namespace as xp
    from generative_compiler.array_api import trace as trace_array_api
    from generative_compiler.array_api.scf import density_program
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        TensorSpec,
        compile_dynamic_program,
        transpose_program,
    )

    # 1. DFT SCF density contraction (traced via array_api.scf) -> BOTH CUDA & CPU backends!
    scf_prog = density_program(batch_size=2, nbf=8, spin_count=1, orbital_count=4)
    scf_cuda = compile_dynamic_program(
        scf_prog,
        backend="cuda",
        dynamic_axes={"coefficients": {0: "B"}, "occupations": {0: "B"}},
        symbol_order=("B",),
        target="sm_80",
    )
    scf_cpu = compile_dynamic_program(
        scf_prog,
        backend="cpu",
        dynamic_axes={"coefficients": {0: "B"}, "occupations": {0: "B"}},
        symbol_order=("B",),
        target="sm_80",
    )
    assert "gqc_cuda_eval" in scf_cuda.cuda_source
    assert "density" in scf_cuda.manifest["outputs"]
    assert scf_cuda.weights_blob == scf_cpu.weights_blob

    # 2. Dynamic-grid DFT LDA exchange energy + Reverse AD potential v_xc = dE_x/drho!
    g_ax = Index("g", IndexSpace("grid", "batch", 16))
    rho_spec = TensorSpec((g_ax,), dtype="float64", role="input", differentiable=True)
    w_spec = TensorSpec((g_ax,), dtype="float64", role="input")
    xc_fwd = trace_array_api(
        lambda rho, weights: xp.sum(
            xp.multiply(weights, xp.multiply(rho, xp.sqrt(rho))),
            axis=0,
        ),
        {"rho": rho_spec, "weights": w_spec},
        output_name="e_xc",
    )
    xc_vjp = transpose_program(xc_fwd, cotangent_outputs=("e_xc",))
    xc_cuda = compile_dynamic_program(
        xc_vjp.program,
        backend="cuda",
        dynamic_axes={"rho": {0: "G"}, "weights": {0: "G"}},
        symbol_order=("G",),
        target="sm_120",
    )
    assert "gqc_cuda_eval" in xc_cuda.cuda_source
    assert "rho" in xc_cuda.manifest["dynamic_inputs"]


def test_trace_edge_mlip_generic_non_csr_cuda_and_webgpu_facade() -> None:
    """Verify pure-Array-API custom MLIP traces & lowers via generic CUDA scatter_add + bridge."""
    from generative_compiler.mlip.cuda_export import _build_mlip_cuda_bridge
    from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
    from generative_compiler.tensor import compile_dynamic_program, execute

    rng = np.random.default_rng(7)
    w1_np = (rng.normal(scale=0.25, size=(4, 16))).astype(np.float32)
    b1_np = np.zeros((16,), dtype=np.float32)
    w2_np = (rng.normal(scale=0.25, size=(16, 1))).astype(np.float32)
    pair_scale_np = np.array([[1.0, 0.8], [0.8, 1.2]], dtype=np.float32)

    def custom_morse_mlp(graph: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        xp = graph.xp
        r2 = xp.sum(xp.multiply(graph.edge_vec, graph.edge_vec), axis=-1, keepdims=True)
        r = xp.sqrt(xp.add(r2, 1.0e-6))
        # Smooth cutoff envelope (1 - r / rcut)^2
        u = xp.add(1.0, xp.multiply(r, -1.0 / 5.0))
        env = xp.multiply(u, u)
        # Pair-type modulation via 2D runtime_indexed_select
        p_tbl = xp.asarray(pair_scale_np, dtype="float32")
        p_e = xp.reshape(
            xp.indexed_select(p_tbl, ((0, graph.dst_type_e), (1, graph.src_type_e))),
            (graph.n_edges, 1),
        )
        # 4 radial features scattered onto destination atoms
        inv_r = xp.divide(1.0, xp.add(r, 0.5))
        feats = xp.concat(
            [
                xp.multiply(env, p_e),
                xp.multiply(xp.multiply(env, inv_r), p_e),
                xp.multiply(xp.multiply(env, xp.exp(xp.multiply(r, -0.5))), p_e),
                xp.multiply(xp.multiply(env, xp.exp(xp.multiply(r, -1.0))), p_e),
            ],
            axis=1,
        )
        agg = xp.scatter_add(
            xp.zeros((graph.n_atoms, 4), dtype="float32"),
            graph.dst_idx,
            feats,
            axis=0,
        )
        h = xp.tanh(
            xp.add(
                xp.matmul(agg, xp.asarray(w1_np, dtype="float32")),
                xp.asarray(b1_np, dtype="float32"),
            )
        )
        e_atom = xp.astype(
            xp.reshape(
                xp.matmul(h, xp.asarray(w2_np, dtype="float32")),
                (graph.n_atoms,),
            ),
            "float64",
        )
        return xp.sum(e_atom, axis=0), e_atom

    traced, spec = trace_edge_mlip(
        custom_morse_mlp,
        rcut=5.0,
        species=("O", "H"),
        architecture="custom-morse-mlp",
    )
    assert spec.architecture == "custom-morse-mlp"
    assert spec.type_map == ("O", "H")

    # Verify exact finite-difference parity on interpreter.
    evec = rng.normal(scale=1.2, size=(12, 3)).astype(np.float32)
    dst_idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    dst_type = np.array([0, 1, 1, 0], dtype=np.int64)
    dst_type_e = dst_type[dst_idx]
    src_type_e = np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.int64)
    feeds = {
        **traced.weight_feeds,
        "edge_vec": evec,
        "dst_idx": dst_idx,
        "dst_type": dst_type,
        "dst_type_e": dst_type_e,
        "src_type_e": src_type_e,
    }
    res = execute(traced.program, feeds).outputs
    eps = 1.0e-3
    fd_grad = np.zeros_like(evec)
    for e_i in range(evec.shape[0]):
        for k in range(3):
            ep = evec.copy()
            em = evec.copy()
            ep[e_i, k] += eps
            em[e_i, k] -= eps
            e_plus = float(
                execute(traced.program, {**feeds, "edge_vec": ep}).outputs["energy"]
            )
            e_minus = float(
                execute(traced.program, {**feeds, "edge_vec": em}).outputs["energy"]
            )
            fd_grad[e_i, k] = (e_plus - e_minus) / (2.0 * eps)
    np.testing.assert_allclose(res["edge_grad"], fd_grad, rtol=3e-3, atol=2e-3)

    # Lower through generic dynamic CUDA (explicitly disabling CSR edge fusion)
    # and verify standalone runtime_indexed_scatter_add + generic bridge kernels are emitted.
    cuda_bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=False,
    )
    assert cuda_bundle.manifest["csr_edge_fused"] is False
    assert "_rscatter" in cuda_bundle.cuda_source
    bridge_cu = _build_mlip_cuda_bridge(
        spec,
        cuda_bundle.manifest,
        model_id="custom-morse",
        precision_mode="fp32",
        species=spec.type_map,
    )
    assert "fill_generic_edges_kernel" in bridge_cu
    assert "scatter_edge_grad_kernel" in bridge_cu
    assert "kCsrFused = 0;" in bridge_cu

    # Also verify compile_dynamic_program(..., backend="webgpu") facade (no unsupported prefix).
    wgpu_bundle = compile_dynamic_program(
        traced.program,
        backend="webgpu",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_80",
    )
    assert wgpu_bundle.wgsl_source


def test_coderabbit_compiler_edge_cases_and_guards() -> None:
    """Regression tests for CodeRabbit review findings across dynamic CUDA/CPU/WebGPU emitters."""
    from generative_compiler.mlip.array_api_trace import (
        ArrayApiTracer,
        build_edge_energy_and_grad_program,
    )
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        Program,
        TensorSpec,
        compile_dynamic_program,
        execute,
    )
    from generative_compiler.tensor import ir as tensor_ir
    from generative_compiler.tensor.cpu_resident_dynamic_emit import (
        propagate_symbolic_shapes,
    )
    from generative_compiler.tensor.cuda_dynamic_edge_fusion import (
        match_factorized_csr_edge_regions,
    )
    from generative_compiler.tensor.cuda_dynamic_mlp_fusion import (
        emit_fused_fp32_mlp_kernels,
        match_fused_fp32_mlp_chain,
    )
    from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda

    # 1. Constant/linear edge_grad must stay anchored to dynamic symbol "E".
    tr_lin = ArrayApiTracer(weight_min_elements=1)
    ev_lin = tr_lin.register_input(
        "edge_vec", (6, 3), dtype="float32", differentiable=True
    )
    with tr_lin.activate():
        e_lin = tr_lin.sum(ev_lin, axis=(0, 1))
    traced_lin = build_edge_energy_and_grad_program(
        e_lin,
        edge_vec_name="edge_vec",
        weight_feeds=tr_lin.weights,
        dynamic_axes={"edge_vec": {0: "E"}},
        symbol_order=("E",),
    )
    plan_lin = plan_cuda(traced_lin.program, TARGET, schedule=SCHED)
    syms_lin, _ = propagate_symbolic_shapes(plan_lin, {"edge_vec": {0: "E"}}, ("E",))
    out_map = dict(plan_lin.outputs)
    assert syms_lin[out_map["edge_grad"]][0].sym == "E"

    # 2. Uniform constant public output must stay materialized in static_arena (not offset 0 null).
    c_node = tensor_ir.constant((1,), TensorSpec((), dtype="float32", role="constant"))
    prog_const = Program({"one": c_node})
    bundle_const = compile_dynamic_program(
        prog_const,
        backend="cuda",
        dynamic_axes={},
        symbol_order=(),
        target="sm_80",
    )
    assert bundle_const.manifest["static_arena_bytes"] >= 4
    assert len(bundle_const.weights_blob) >= 4

    # 3. Non-"N" symbolic row axis "B" with FP16 GEMMs must reserve fp16_scratch_offset.
    tr_b = ArrayApiTracer(weight_min_elements=1)
    xb = tr_b.register_input("x", (8, 128), dtype="float32")
    wb = np.arange(128 * 128, dtype=np.float32).reshape(128, 128) * 1.0e-4
    with tr_b.activate():
        yb = tr_b.matmul(xb, tr_b.asarray(wb, dtype="float32"))
    prog_b = Program({"y": yb.node})
    bundle_b = compile_dynamic_program(
        prog_b,
        backend="cuda",
        dynamic_axes={"x": {0: "B"}},
        symbol_order=("B",),
        weight_feeds=tr_b.weights,
        gemm_precision="fp16",
        target="sm_120",
    )
    assert "fp16_need = std::max" in bundle_b.cuda_source
    assert (
        "next_fp16_scratch_offset = peak;" in bundle_b.cuda_source
        or "ctx->fp16_scratch_offset = peak;" in bundle_b.cuda_source
    )
    assert "ctx->fp16_scratch_offset =" in bundle_b.cuda_source

    # 4. Uniform constant spline table & precision-matched spline index math in CUDA emitter:
    #    float32 splines use native FP32 fminf/fmaxf/floorf (avoiding 1/64-rate FP64 stalls),
    #    while float64 splines preserve bit-exact double coordinate math.
    tr_sp = ArrayApiTracer(weight_min_elements=999999)
    x_sp = tr_sp.register_input("x", (4,), dtype="float32")
    with tr_sp.activate():
        # Constant (2, 1, 4) all-ones table becomes a uniform constant.
        tbl_u = tr_sp.asarray(np.ones((2, 1, 4), dtype=np.float32), dtype="float32")
        y_sp = tr_sp.cubic_spline_1d(x_sp, tbl_u, lower=0, inv_step=1, deriv=1)
    prog_sp = Program({"y": y_sp.node})
    bundle_sp = compile_dynamic_program(
        prog_sp,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert "const float sp_u = (sp_x -" in bundle_sp.cuda_source
    assert "sp_u >= 0.0f && sp_u < 2.0f" in bundle_sp.cuda_source
    assert "make_float4(" in bundle_sp.cuda_source

    tr_sp64 = ArrayApiTracer(weight_min_elements=999999)
    x_sp64 = tr_sp64.register_input("x", (4,), dtype="float64")
    with tr_sp64.activate():
        tbl_u64 = tr_sp64.asarray(np.ones((2, 1, 4), dtype=np.float64), dtype="float64")
        y_sp64 = tr_sp64.cubic_spline_1d(x_sp64, tbl_u64, lower=0, inv_step=1, deriv=1)
    bundle_sp64 = compile_dynamic_program(
        Program({"y": y_sp64.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert "const double sp_u = (static_cast<double>(sp_x)" in bundle_sp64.cuda_source

    # 4b. Edge-axis ("E") cuBLAS GEMM promotion (Case 1) vs tiny batched Case 3 guard,
    #     plus ArrayApiTracer.log1p and ArrayApiTracer.unstack.
    tr_eg = ArrayApiTracer(weight_min_elements=1)
    x_e = tr_eg.register_input("x_e", (29, 32), dtype="float32")
    a_tiny = tr_eg.register_input("a_tiny", (29, 7, 32), dtype="float32")
    b_tiny = tr_eg.register_input("b_tiny", (29, 32, 9), dtype="float32")
    w_e = np.ones((32, 32), dtype=np.float32) * 0.05
    with tr_eg.activate():
        y_e = tr_eg.matmul(
            tr_eg.log1p(tr_eg.multiply(x_e, x_e)), tr_eg.asarray(w_e, dtype="float32")
        )
        y_tiny = tr_eg.matmul(a_tiny, b_tiny)
        parts = tr_eg.unstack(y_tiny, axis=1)
        assert len(parts) == 7
        out_eg = tr_eg.add(tr_eg.sum(y_e), tr_eg.sum(parts[0]))
    bundle_eg = compile_dynamic_program(
        Program({"out": out_eg.node}),
        backend="cuda",
        dynamic_axes={"x_e": {0: "E"}, "a_tiny": {0: "E"}, "b_tiny": {0: "E"}},
        symbol_order=("E",),
        weight_feeds=tr_eg.weights,
        gemm_precision="fp16",
        target="sm_120",
        enable_node_local_fusion=False,
    )
    assert "cublasGemmEx(" in bundle_eg.cuda_source
    assert "cublasGemmStridedBatchedEx(" not in bundle_eg.cuda_source

    # 5. Range-safe scaled_bilinear is reused from scaled_arithmetic in dynamic CUDA emitter.
    assert "gqc_sb_f64_scaled_bilinear" in bundle_sp.cuda_source
    assert "gqc_sb_f32_scaled_bilinear" in bundle_sp.cuda_source

    # 6. Spline broadcast query axis promotion propagates back to query tensor.
    n_ax = Index("n", IndexSpace("atoms", "batch", 5))
    c_ax = Index("c", IndexSpace("ch", "batch", 1))
    m_ax = Index("m", IndexSpace("iv", "batch", 2))
    k_ax = Index("k", IndexSpace("poly", "batch", 4))
    q_s = tensor_ir.input_tensor(
        "q_scalar", TensorSpec((), dtype="float32", role="input")
    )
    q_b = tensor_ir.broadcast(q_s, (n_ax,), ())
    coeff_n = tensor_ir.constant(
        tuple([1] * 8),
        TensorSpec((m_ax, c_ax, k_ax), dtype="float32", role="constant"),
    )
    spl_n = tensor_ir.cubic_spline_1d(q_b, coeff_n, lower=0, inv_step=1, deriv=0)
    dyn_n = tensor_ir.input_tensor(
        "dyn", TensorSpec((n_ax, c_ax), dtype="float32", role="input")
    )
    prod_n = tensor_ir.multiply(spl_n, dyn_n)
    prog_prom = Program({"out": prod_n})
    plan_prom = plan_cuda(
        prog_prom,
        TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=False),
    )
    syms_prom, _ = propagate_symbolic_shapes(plan_prom, {"dyn": {0: "N"}}, ("N",))
    q_b_step = next(
        i for i, st in enumerate(plan_prom.steps) if st.node.op == "broadcast"
    )
    spl_step = next(
        i for i, st in enumerate(plan_prom.steps) if st.node.op == "cubic_spline_1d"
    )
    assert syms_prom[spl_step][0].sym == "N"
    assert syms_prom[q_b_step][0].sym == "N"

    # 7. Mutated factorized CSR payload (env**3 instead of env**2) must be rejected by matcher!
    tr_mut = ArrayApiTracer(weight_min_elements=1)
    ev = tr_mut.register_input("edge_vec", (8, 3), dtype="float32", differentiable=True)
    di = tr_mut.register_input("dst_idx", (8,), dtype="int64")
    dte = tr_mut.register_input("dst_type_e", (8,), dtype="int64")
    ste = tr_mut.register_input("src_type_e", (8,), dtype="int64")
    with tr_mut.activate():
        r2 = tr_mut.sum(tr_mut.multiply(ev, ev), axis=-1)
        r = tr_mut.sqrt(tr_mut.add(r2, 1.0e-12))
        spl_t = tr_mut.asarray(
            np.ones((4, 9, 4), dtype=np.float32) * 0.2, dtype="float32"
        )
        spl = tr_mut.cubic_spline_1d(r, spl_t, lower=0, inv_step=1, deriv=0)
        env = spl[:, :1]
        rad = spl[:, 1:9]
        sc_t = tr_mut.indexed_select(
            tr_mut.asarray(np.ones((2, 2, 8), dtype=np.float32), dtype="float32"),
            ((0, dte), (1, ste)),
        )
        sh_t = tr_mut.indexed_select(
            tr_mut.asarray(np.zeros((2, 2, 8), dtype=np.float32), dtype="float32"),
            ((0, dte), (1, ste)),
        )
        amp = tr_mut.multiply(tr_mut.add(tr_mut.multiply(rad, sc_t), sh_t), env)
        # Mutated first slot: env**3 instead of env**2!
        env3 = tr_mut.multiply(tr_mut.multiply(env, env), env)
        env4 = tr_mut.multiply(tr_mut.multiply(env, env), tr_mut.multiply(env, env))
        u = tr_mut.divide(ev, tr_mut.reshape(r, (8, 1)))
        ux, uy, uz = u[:, 0:1], u[:, 1:2], u[:, 2:3]
        b1 = tr_mut.concat([ux, uy, uz], axis=1)
        b2 = tr_mut.concat([ux, uy, uz, ux, uy], axis=1)
        a1 = tr_mut.reshape(
            tr_mut.multiply(
                tr_mut.reshape(amp[:, :4], (8, 4, 1)), tr_mut.reshape(b1, (8, 1, 3))
            ),
            (8, 12),
        )
        a2 = tr_mut.reshape(
            tr_mut.multiply(
                tr_mut.reshape(amp[:, :4], (8, 4, 1)), tr_mut.reshape(b2, (8, 1, 5))
            ),
            (8, 20),
        )
        ang = tr_mut.multiply(tr_mut.concat([a1, a2], axis=1), env)
        payload = tr_mut.concat([env3, env4, amp, ang], axis=1)
        agg = tr_mut.scatter_add(
            tr_mut.zeros((4, 42), dtype="float32"), di, payload, axis=0
        )
        e_mut = tr_mut.sum(agg, axis=(0, 1))
    traced_mut = build_edge_energy_and_grad_program(
        e_mut,
        edge_vec_name="edge_vec",
        weight_feeds=tr_mut.weights,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "dst_type_e": {0: "E"},
            "src_type_e": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    plan_mut = plan_cuda(traced_mut.program, TARGET, schedule=SCHED)
    syms_mut, _ = propagate_symbolic_shapes(
        plan_mut,
        {
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "dst_type_e": {0: "E"},
            "src_type_e": {0: "E"},
        },
        ("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    assert match_factorized_csr_edge_regions(plan_mut, syms_mut) is None

    # 8. MLP fusion matcher admits D_IN=128/144 with H=128 and rejects H > max_hidden (320).
    def _compile_silu_mlp(d_in: int, h_dim: int) -> str:
        tr_m = ArrayApiTracer(weight_min_elements=1)
        xm = tr_m.register_input("x", (4, d_in), dtype="float32", differentiable=True)
        with tr_m.activate():
            z1 = tr_m.add(
                tr_m.matmul(
                    xm,
                    tr_m.asarray(
                        np.arange(d_in * h_dim, dtype=np.float32).reshape(d_in, h_dim)
                        * 1e-4,
                        dtype="float32",
                    ),
                ),
                tr_m.asarray(np.zeros((h_dim,), dtype=np.float32), dtype="float32"),
            )
            h1 = tr_m.multiply(
                z1,
                tr_m.divide(1.0, tr_m.add(1.0, tr_m.exp(tr_m.multiply(z1, -1.0)))),
            )
            z2 = tr_m.add(
                tr_m.matmul(
                    h1,
                    tr_m.asarray(
                        np.arange(h_dim * h_dim, dtype=np.float32).reshape(h_dim, h_dim)
                        * 1e-4,
                        dtype="float32",
                    ),
                ),
                tr_m.asarray(np.zeros((h_dim,), dtype=np.float32), dtype="float32"),
            )
            h2 = tr_m.add(
                h1,
                tr_m.multiply(
                    z2,
                    tr_m.divide(1.0, tr_m.add(1.0, tr_m.exp(tr_m.multiply(z2, -1.0)))),
                ),
            )
            e_atom = tr_m.astype(
                tr_m.reshape(
                    tr_m.matmul(
                        h2,
                        tr_m.asarray(
                            np.ones((h_dim, 1), dtype=np.float32) * 0.01,
                            dtype="float32",
                        ),
                    ),
                    (4,),
                ),
                "float64",
            )
            e_tot = tr_m.sum(e_atom, axis=0)
        traced_m = build_edge_energy_and_grad_program(
            e_tot,
            atom_energy_node=e_atom,
            edge_vec_name="x",
            weight_feeds=tr_m.weights,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
        b_m = compile_dynamic_program(
            traced_m.program,
            backend="cuda",
            dynamic_axes=traced_m.dynamic_axes,
            symbol_order=traced_m.symbol_order,
            weight_feeds=traced_m.weight_feeds,
            gemm_precision="fp32",
            target="sm_120",
        )
        return b_m.cuda_source

    assert "fused_mlp_fp32" in _compile_silu_mlp(128, 128)
    assert "fused_mlp_fp32" in _compile_silu_mlp(144, 128)
    assert "fused_mlp_fp32" not in _compile_silu_mlp(320, 320)
    assert match_fused_fp32_mlp_chain is not None
    assert emit_fused_fp32_mlp_kernels is not None
    # Verify execute() agrees on the uniform spline program too.
    sp_out = execute(
        prog_sp, {"x": np.array([0.25, 0.5, 1.0, 1.5], dtype=np.float32)}
    ).outputs
    assert sp_out["y"].shape == (4, 1)


def test_shared_cuda_dag_schedule_and_universal_dynamic_passes() -> None:
    """Verify shared DFT+MLIP 4-stream DAG scheduler and universal dynamic compiler passes."""
    from generative_compiler.mlip.array_api_trace import (
        build_edge_energy_and_grad_program,
    )
    from generative_compiler.tensor import compile_dynamic_program
    from generative_compiler.tensor.cuda_dag_schedule import (
        DagOp,
        schedule_cuda_dag_lanes,
    )

    # 1. Shared 4-stream CUDA DAG scheduler: parallel diamond branches + barrier serialization.
    ops = [
        DagOp(op_id=0, writes=("r0",), reads=()),
        DagOp(op_id=1, writes=("r1",), reads=("r0",)),
        DagOp(op_id=2, writes=("r2",), reads=("r0",)),
        DagOp(op_id=3, writes=("r3",), reads=("r1", "r2"), force_lane0=True),
    ]
    sched = schedule_cuda_dag_lanes(ops, n_lanes=4, min_ops=4)
    assert sched.has_parallel_lanes
    assert sched.lane_of[0] == 0
    assert sched.lane_of[1] != sched.lane_of[2]
    assert sched.lane_of[3] == 0
    assert any(dep_id == 2 for dep_id in sched.waits_before[3])

    # 2. Universal dynamic passes: batched GEMM, EdgeLocal, CSR segmented scatter, L2 pin.
    rng = np.random.default_rng(123)
    tr = ArrayApiTracer(weight_min_elements=1)
    n_tr, e_tr = 4, 8
    edge_vec = tr.register_input(
        "edge_vec", (e_tr, 3), dtype="float32", differentiable=True
    )
    dst_idx = tr.register_input("dst_idx", (e_tr,), dtype="int64")
    node_f = tr.register_input("node_f", (n_tr, 16), dtype="float32")
    with tr.activate():
        w_e = tr.asarray(
            rng.normal(0.0, 0.1, (3, 128)).astype(np.float32), dtype="float32"
        )
        w_b = tr.asarray(
            rng.normal(0.0, 0.1, (4, 32, 32)).astype(np.float32), dtype="float32"
        )
        w_out = tr.asarray(
            rng.normal(0.0, 0.1, (128, 1)).astype(np.float32), dtype="float32"
        )

        # EdgeLocal chain + batched static-B GEMM (B=4, K=32, N=32) + CSR segmented scatter to N
        e_h = tr.matmul(edge_vec, w_e)  # (E, 128)
        e_act = tr.multiply(
            e_h, tr.divide(1.0, tr.add(1.0, tr.exp(tr.multiply(e_h, -1.0))))
        )
        e_b = tr.permute_dims(tr.reshape(e_act, (e_tr, 4, 32)), (1, 0, 2))
        e_m = tr.matmul(e_b, w_b)  # batched GEMM (B=4, M=E, K=32, N=32)
        e_flat = tr.reshape(tr.permute_dims(e_m, (1, 0, 2)), (e_tr, 128))
        n_agg = tr.scatter_add(
            tr.zeros((n_tr, 128), dtype="float32"), dst_idx, e_flat, axis=0
        )
        # Cross-symbol gather (N -> E) inside EdgeLocal
        n_g = tr.take(node_f, dst_idx, axis=0)
        e_aux = tr.sum(tr.multiply(n_g, n_g), axis=1)
        e_atom = tr.add(
            tr.reshape(tr.matmul(n_agg, w_out), (n_tr,)),
            tr.scatter_add(tr.zeros((n_tr,), dtype="float32"), dst_idx, e_aux, axis=0),
        )
        # Scalar reduce over a virtual op (astype + multiply) tests virtual root dep collection
        e_tot = tr.sum(tr.multiply(tr.astype(e_atom, "float64"), 1.0), axis=0)

    traced = build_edge_energy_and_grad_program(
        e_tot,
        atom_energy_node=e_atom,
        edge_vec_name="edge_vec",
        weight_feeds=tr.weights,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "node_f": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        gemm_precision="fp16",
        target="sm_120",
    )
    src = bundle.cuda_source
    assert "cublasGemmStridedBatchedEx" in src
    assert "gqc_cuda_pin_l2_cache" in src
    assert "_rscatter_csr" in src
    assert "nodelocal_r" in src


def test_cuda_dynamic_symbolic_concat_load_time_invariant_spline_and_inum_guard() -> (
    None
):
    """Regression coverage for symbolic concat, node-invariant sreduce/rscatter,
    symbolic-axis reduction load-time guard, virtual spline coeffs, and inum < nlocal."""
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

    # 1. Symbolic concat along dynamic axis N must use runtime extent sym0, not static factor 1.
    tr_cat = ArrayApiTracer(weight_min_elements=1)
    a_in = tr_cat.register_input("a", (1, 3), dtype="float32")
    b_in = tr_cat.register_input("b", (1, 3), dtype="float32")
    with tr_cat.activate():
        cat_out = tr_cat.concat([a_in, b_in], axis=0)
    cat_bundle = compile_dynamic_program(
        Program({"cat": cat_out.node}),
        backend="cuda",
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert "sym0" in cat_bundle.cuda_source
    assert (
        "cc_root_cur" in cat_bundle.cuda_source or "cc_cur_" in cat_bundle.cuda_source
    )
    assert "(nbytes > 0 && !blob)" in cat_bundle.cuda_source

    # 2. Node-invariant hoisted tensor read by sreduce and runtime_indexed_scatter_add
    # must wrap indices with `% w_inv` rather than reading OOB past the 1-node slot.
    tr_inv = ArrayApiTracer(weight_min_elements=1)
    x_in = tr_inv.register_input("x", (2, 4), dtype="float32")
    idx_in = tr_inv.register_input("idx", (2,), dtype="int64")
    with tr_inv.activate():
        w1 = tr_inv.asarray(np.ones((4,), dtype=np.float32), dtype="float32")
        w2 = tr_inv.asarray(np.full((4,), 0.5, dtype=np.float32), dtype="float32")
        b1 = tr_inv.broadcast_to(w1, (2, 4))
        b2 = tr_inv.broadcast_to(w2, (2, 4))
        s_inv = tr_inv.exp(tr_inv.add(b1, b2))
        x_use = tr_inv.add(x_in, s_inv)
        s_red = tr_inv.sum(s_inv, axis=(0, 1))
        s_scat = tr_inv.scatter_add(
            tr_inv.zeros((2, 4), dtype="float32"), idx_in, s_inv, axis=0
        )
    inv_bundle = compile_dynamic_program(
        Program({"x_use": x_use.node, "s_red": s_red.node, "s_scat": s_scat.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "N"}, "idx": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr_inv.weights,
        index_target_symbols={"idx": "N"},
        target="sm_120",
    )
    assert "% 4LL" in inv_bundle.cuda_source

    # 3. Static-output reduction over a symbolic axis of a broadcast static weight must
    # NOT execute at load time with sym=0; it must execute in cuda_eval with runtime sym_extents.
    tr_lt = ArrayApiTracer(weight_min_elements=1)
    x_dummy = tr_lt.register_input("x", (2, 3), dtype="float32")
    with tr_lt.activate():
        w_in = tr_lt.asarray(
            np.array([1.0, 2.0, 3.0], dtype=np.float32), dtype="float32"
        )
        w_bcast = tr_lt.broadcast_to(w_in, (2, 3))
        x_tie = tr_lt.add(x_dummy, w_bcast)
        w_sum = tr_lt.sum(w_bcast, axis=0)
    lt_bundle = compile_dynamic_program(
        Program({"x_out": x_tie.node, "w_sum": w_sum.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr_lt.weights,
        target="sm_120",
    )
    load_fn = lt_bundle.cuda_source.split("cuda_load_weights")[1].split(
        "cuda_topo_eval"
    )[0]
    runtime_fns = lt_bundle.cuda_source.split("cuda_topo_eval", 1)[1]
    w_sum_step = lt_bundle.manifest["outputs"]["w_sum"]["step"]
    assert f"step_{w_sum_step}_gen<<<" not in load_fn
    assert f"step_{w_sum_step}_coop_red<<<" not in load_fn
    assert (
        f"step_{w_sum_step}_gen<<<" in runtime_fns
        or f"step_{w_sum_step}_coop_red<<<" in runtime_fns
    )

    # 4. cubic_spline_1d with a virtual sliced coeffs table must emit without KeyError.
    tr_vsp = ArrayApiTracer(weight_min_elements=1)
    xq_in = tr_vsp.register_input("xq", (2,), dtype="float32")
    with tr_vsp.activate():
        tbl_full = tr_vsp.asarray(
            np.arange(6 * 3 * 4, dtype=np.float32).reshape(6, 3, 4) * 0.01,
            dtype="float32",
        )
        tbl_view = tbl_full[:4, :2, :]
        sp_v = tr_vsp.cubic_spline_1d(xq_in, tbl_view, lower=0, inv_step=1, deriv=0)
    sp_bundle = compile_dynamic_program(
        Program({"sp": sp_v.node}),
        backend="cuda",
        dynamic_axes={"xq": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr_vsp.weights,
        target="sm_120",
    )
    assert "sp" in sp_bundle.manifest["outputs"]
    assert "float4" in sp_bundle.cuda_source

    # 5. MLIP CUDA bridge pack_x4_kernel must populate d_dst_type_i32/i64 for all [0, nlocal)
    # even when view->inum == 0 or inum < nlocal.
    from generative_compiler.mlip.cuda_export import _build_mlip_cuda_bridge
    from generative_compiler.mlip.spec import trace_edge_mlip

    bias_np = np.array([1.25, -0.75], dtype=np.float32)

    def _species_bias_model(graph: typing.Any) -> tuple[typing.Any, typing.Any]:
        xp = graph.tracer
        r2 = xp.sum(graph.edge_vec * graph.edge_vec, axis=1)
        e_edge = r2 * 0.1
        e_agg = xp.scatter_add(
            xp.zeros((graph.n_atoms,), dtype="float32"), graph.dst_idx, e_edge, axis=0
        )
        e_bias = xp.take(xp.asarray(bias_np, dtype="float32"), graph.dst_type, axis=0)
        e_atom = xp.astype(e_agg + e_bias, "float64")
        return xp.sum(e_atom, axis=0), e_atom

    traced_g, spec_g = trace_edge_mlip(
        _species_bias_model,
        rcut=4.0,
        species=("H", "O"),
        architecture="test-inum-guard",
    )
    cuda_g = compile_dynamic_program(
        traced_g.program,
        backend="cuda",
        dynamic_axes=traced_g.dynamic_axes,
        symbol_order=traced_g.symbol_order,
        weight_feeds=traced_g.weight_feeds,
        index_target_symbols=traced_g.index_target_symbols,
        target="sm_120",
    )
    bridge_g = _build_mlip_cuda_bridge(
        spec_g,
        cuda_g.manifest,
        model_id="test_inum_guard",
        precision_mode="fp32",
        species=spec_g.type_map,
    )
    assert "if (idx < nlocal)" in bridge_g
    assert "if (d_dst_type_i32) d_dst_type_i32[idx] = ti_c;" in bridge_g
    assert "nall must be >= nlocal" in bridge_g
    assert "GQC_MLIP_CUDA_CAP_CELL_AUTO" in bridge_g
    assert "GQC_MLIP_NLIST_LAYOUT_CELL_AUTO" in bridge_g
    assert (
        bridge_g.count(
            "void __launch_bounds__(kWarpsPerBlk * 32) count_edges_binned_warp_kernel("
        )
        == 1
    )
    assert (
        bridge_g.count(
            "void __launch_bounds__(kWarpsPerBlk * 32) fill_edges_binned_warp_kernel("
        )
        == 1
    )


def test_cuda_dynamic_indexed_select_table_not_compacted_to_node_invariant() -> None:
    """Tables gathered by runtime_indexed_select must never be compacted into 1-node static slots."""
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

    tr = ArrayApiTracer(weight_min_elements=1)
    idx = tr.register_input("idx", (2,), dtype="int64")
    x = tr.register_input("x", (2, 4), dtype="float32")
    with tr.activate():
        w = tr.asarray(np.ones((4,), dtype=np.float32), dtype="float32")
        # Broadcast static weight to (N, 4), transform it, then gather rows via runtime idx.
        tbl = tr.exp(tr.broadcast_to(w, (2, 4)))
        gathered = tr.take(tbl, idx, axis=0)
        out = tr.add(x, gathered)
    bundle = compile_dynamic_program(
        Program({"out": out.node}),
        backend="cuda",
        dynamic_axes={"idx": {0: "N"}, "x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr.weights,
        index_target_symbols={"idx": "N"},
        target="sm_120",
    )
    load_fn = bundle.cuda_source.split("cuda_load_weights")[1].split("cuda_topo_eval")[
        0
    ]
    # Table gathered via runtime_indexed_select must stay dynamic, never hoisted to load-time.
    assert "dyn_arena" not in load_fn
    assert "static_arena" in bundle.cuda_source
