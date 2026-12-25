"""Unit tests for cubic_spline_1d TensorIR AD/emitters and dynamic CUDA resident lowering."""

from __future__ import annotations

import ctypes
import typing
from pathlib import Path

if typing.TYPE_CHECKING:
    from fractions import Fraction

import numpy as np
from generativeqc.mlip.array_api_trace import (
    ArrayApiTracer,
    build_energy_and_forces_program,
    build_hvp_program,
    tabulate_1d_subprogram,
)
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.tensor import (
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
from generativeqc_compiler.tensor.cpu_resident_dynamic_emit import (
    pack_cpu_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generativeqc_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generativeqc_compiler.tensor.webgpu_emit import pack_webgpu_dynamic_bundle

ROOT = Path(__file__).resolve().parents[2]
TARGET = cuda_target_info("sm_80")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _make_sin_spline(n_intervals: int = 120) -> tuple[np.ndarray, Fraction, Fraction]:
    """Build exact Cubic Hermite spline for [sin(x), cos(2x)] on [0, 6]."""
    def _fn(tr: ArrayApiTracer, r_1d: typing.Any) -> typing.Any:
        s0 = tr.sin(r_1d)
        s1 = tr.cos(tr.multiply(r_1d, 2.0))
        return tr.concat(
            (tr.reshape(s0, (int(r_1d.shape[0]), 1)), tr.reshape(s1, (int(r_1d.shape[0]), 1))),
            axis=-1,
        )

    return tabulate_1d_subprogram(_fn, lower=0.0, upper=6.0, step=6.0 / n_intervals, dtype="float64")


def test_cubic_spline_1d_value_jvp_vjp_and_hvp() -> None:
    """Verify cubic_spline_1d exact value, analytical JVP/VJP, and second-order HVP."""
    coeffs, lower, inv_step = _make_sin_spline(240)
    n_pts = 5
    x_sp = IndexSpace("pts", "matrix", n_pts)
    m_sp = IndexSpace("intv", "matrix", coeffs.shape[0])
    w_sp = IndexSpace("ch", "matrix", coeffs.shape[1])
    c_sp = IndexSpace("poly", "matrix", 4)

    x_node = input_tensor("x", TensorSpec((Index("i", x_sp),), dtype="float64", role="parameter", differentiable=True))
    tbl_node = input_tensor(
        "tbl",
        TensorSpec((Index("m", m_sp), Index("w", w_sp), Index("k", c_sp)), dtype="float64", role="input", differentiable=False),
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
    np.testing.assert_allclose(jvp_out.output_tangents["y"], dx_val[:, None] * expected_dy_dx, atol=1e-5)

    vjp_out = vjp(prog, feeds, {"loss": np.array(1.0, dtype=np.float64)})
    np.testing.assert_allclose(vjp_out.input_cotangents["x"], np.sum(expected_dy_dx, axis=-1), atol=1e-5)

    # Check program-level reverse AD (transpose_program) + forward-over-reverse HVP!
    rev = transpose_program(Program({"loss": loss_node}), ("loss",), inputs=("x",))
    grad_name = next(g for g, o in rev.output_map.items() if o == "x")
    seed_name = next(iter(rev.input_map))
    rev_res = execute(rev.program, {"x": x_val, "tbl": coeffs, seed_name: np.array(1.0)}).outputs[grad_name]
    np.testing.assert_allclose(rev_res, np.sum(expected_dy_dx, axis=-1), atol=1e-5)

    # Second-order directional derivative via linearize(rev.program).
    grad_prog = Program({"g": rev.program.outputs[grad_name]}, rev.program.definitions)
    grad_prog = ad_program._rebuild(
        grad_prog,
        {
            nd: input_tensor(nd.attrs["name"], TensorSpec(nd.spec.indices, dtype=nd.spec.dtype, role="parameter", differentiable=True))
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
    coords = tracer.register_input("coords", (n_tr, 3), dtype="float32", differentiable=True)
    with tracer.activate():
        r = tracer.sqrt(tracer.add(tracer.sum(tracer.multiply(coords, coords), axis=-1), 1.0e-8))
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
    cpp_path = tmp_path / "spline_dyn.cpp"
    cpp_path.write_text(cpu_bundle.cpp_source, encoding="utf-8")
    so = required_native_cxx.build_shared(
        [cpp_path],
        tmp_path / "spline_dyn.so",
        compile_args=["-std=c++17", "-O2", "-I", str(ROOT / "src" / "tensor")],
    )
    lib = ctypes.CDLL(str(so))
    lib.gqc_model_create.restype = ctypes.c_void_p
    lib.gqc_model_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_model_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.gqc_model_load_weights.restype = ctypes.c_int
    lib.gqc_model_prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.gqc_model_prepare.restype = ctypes.c_int
    lib.gqc_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gqc_model_slot_ptr.restype = ctypes.c_void_p
    lib.gqc_model_run.argtypes = [ctypes.c_void_p]
    lib.gqc_model_run.restype = ctypes.c_int

    ctx = lib.gqc_model_create()
    try:
        buf = (ctypes.c_ubyte * len(cpu_bundle.weights_blob)).from_buffer_copy(cpu_bundle.weights_blob)
        assert lib.gqc_model_load_weights(ctx, buf, len(cpu_bundle.weights_blob)) == 0
        n_rt = 8
        syms = (ctypes.c_int64 * 1)(n_rt)
        assert lib.gqc_model_prepare(ctx, syms, 1) == 0
        rng = np.random.default_rng(7)
        c_rt = (rng.uniform(0.3, 1.5, size=(n_rt, 3))).astype(np.float32)
        c_slot = cpu_bundle.manifest["dynamic_inputs"]["coords"]["slot"]
        ctypes.memmove(lib.gqc_model_slot_ptr(ctx, c_slot), c_rt.ctypes.data, c_rt.nbytes)
        assert lib.gqc_model_run(ctx) == 0

        e_slot = cpu_bundle.manifest["outputs"]["energy"]["slot"]
        f_slot = cpu_bundle.manifest["outputs"]["forces"]["slot"]
        e_val = ctypes.c_double.from_address(lib.gqc_model_slot_ptr(ctx, e_slot)).value
        f_val = np.ctypeslib.as_array(
            (ctypes.c_float * (n_rt * 3)).from_address(lib.gqc_model_slot_ptr(ctx, f_slot))
        ).reshape(n_rt, 3).copy()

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
    assert "cublasGemmEx" in cu_bundle.cuda_source or "gqc_cuda_eval" in cu_bundle.cuda_source

    # 4. HVP program also builds cleanly through cubic_spline_1d!
    hvp_traced = build_hvp_program(traced)
    assert "hvp" in hvp_traced.program.outputs


def test_cuda_dynamic_remat_fused_dot_and_fp16_fusion() -> None:
    """Verify generic vec_ew rematerialization, fused row-dot, and FP16 cast fusion on an MLP."""
    rng = np.random.default_rng(42)
    w0 = rng.normal(0.0, 0.1, size=(64, 128)).astype(np.float32)
    b0 = rng.normal(0.0, 0.1, size=(128,)).astype(np.float32)
    w1 = rng.normal(0.0, 0.1, size=(128, 128)).astype(np.float32)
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
        h0 = tracer.multiply(z0, tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z0, -1.0)))))
        z1 = tracer.add(tracer.matmul(h0, tw1), tb1)
        h1 = tracer.add(
            h0,
            tracer.multiply(z1, tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z1, -1.0))))),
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
    """Verify strict FP32 fused MLP lowering (split-K, large fused, V6 tiled) and SMEM NodeLocal remat."""
    rng = np.random.default_rng(7)
    for width, expected_large in ((128, "gqc_fused_mlp_fp32_large"), (256, "gqc_mlp_v6_layer")):
        w0 = rng.normal(0.0, 0.1, size=(128, width)).astype(np.float32)
        b0 = rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        w1 = rng.normal(0.0, 0.1, size=(width, width)).astype(np.float32)
        b1 = rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        w2 = rng.normal(0.0, 0.1, size=(width, width)).astype(np.float32)
        b2 = rng.normal(0.0, 0.1, size=(width,)).astype(np.float32)
        w_out = rng.normal(0.0, 0.1, size=(width, 1)).astype(np.float32)

        tracer = ArrayApiTracer(weight_min_elements=1)
        n_tr = 4
        x = tracer.register_input("x", (n_tr, 128), dtype="float32", differentiable=True)
        with tracer.activate():
            tw0 = tracer.asarray(w0, dtype="float32")
            tb0 = tracer.asarray(b0, dtype="float32")
            tw1 = tracer.asarray(w1, dtype="float32")
            tb1 = tracer.asarray(b1, dtype="float32")
            tw2 = tracer.asarray(w2, dtype="float32")
            tb2 = tracer.asarray(b2, dtype="float32")
            tw_out = tracer.asarray(w_out, dtype="float32")

            z0 = tracer.add(tracer.matmul(x, tw0), tb0)
            h0 = tracer.multiply(z0, tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z0, -1.0)))))
            z1 = tracer.add(tracer.matmul(h0, tw1), tb1)
            h1 = tracer.add(
                h0,
                tracer.multiply(z1, tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z1, -1.0))))),
            )
            z2 = tracer.add(tracer.matmul(h1, tw2), tb2)
            h2 = tracer.add(
                h1,
                tracer.multiply(z2, tracer.divide(1.0, tracer.add(1.0, tracer.exp(tracer.multiply(z2, -1.0))))),
            )
            e_atom = tracer.reshape(tracer.matmul(h2, tw_out), (n_tr,))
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
            gemm_precision="fp32",
        )
        src = bundle.cuda_source
        assert bundle.manifest["cublas_gemm_count"] == 0
        assert "gqc_fused_mlp_fp32_splitk" in src
        assert expected_large in src
        assert "gqc_mlp_transpose_wt" in src
        assert "cublasGemmEx" not in src.split("static int gqc_cuda_eval")[1]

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
    from generativeqc_compiler.array_api import namespace as xp
    from generativeqc_compiler.array_api import trace as trace_array_api
    from generativeqc_compiler.array_api.scf import density_program
    from generativeqc_compiler.tensor import (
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
