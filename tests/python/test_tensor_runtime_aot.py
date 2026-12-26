"""Compiled CPU execution and CUDA compile tests for generalized runtime-shape TensorIR AOT."""

from __future__ import annotations

import ctypes
import os
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    divide,
    einsum,
    execute,
    input_tensor,
    multiply,
    power,
    reduce_sum,
    scaled_bilinear,
    slice_tensor,
    transpose_program,
)
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    SpacePartition,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)


def _build_demo_program(occ: int, vir: int, cabs: int, aux: int) -> Program:
    """Exercise slice, trace, GEMM, batched GEMM, power, divide, scaled_bilinear, and VJP."""
    obs = occ + vir
    ri = obs + cabs
    ri_space = IndexSpace("ri_frame", "orbital", ri)
    aux_space = IndexSpace("fit_aux", "auxiliary", aux)
    p = Index("p", ri_space)
    q = Index("q", ri_space)
    a = Index("a", aux_space)
    i = Index("i", ri_space, 0, occ)

    h = input_tensor("h", TensorSpec((p, q), role="input", differentiable=True))
    fit = input_tensor("fit", TensorSpec((a, i, q), role="input", differentiable=True))
    raw = input_tensor("raw", TensorSpec((a, p, q), role="input", differentiable=True))
    scale = input_tensor("scale", TensorSpec((i,), role="input", differentiable=True))

    # Trace on occupied block -> produces identity constant in VJP!
    fit_occ = slice_tensor(fit, ((0, aux), (0, occ), (0, occ)))
    tr = einsum("aii->a", fit_occ)
    coul = einsum("apq,a->pq", raw, tr, coefficient=2)

    # Slice virtual and CABS blocks out of RI frame -> produces scatter_add in VJP!
    h_vc = slice_tensor(h, ((occ, obs), (obs, ri)))
    coul_vc = slice_tensor(coul, ((occ, obs), (obs, ri)))
    f_vc = add(h_vc, coul_vc)

    # GEMM contraction + batched GEMM contraction
    raw_oc = slice_tensor(raw, ((0, aux), (0, occ), (obs, ri)))
    fit_ov = slice_tensor(fit, ((0, aux), (0, occ), (occ, obs)))
    m_vc = einsum("aiv,aic->vc", fit_ov, raw_oc, coefficient=Fraction(1, 2))
    # Batched GEMM over auxiliary axis: (a, i, v) x (a, v, c) -> (a, i, c)
    b_ic = einsum("aiv,vc->aic", fit_ov, f_vc)
    b_norm = reduce_sum(multiply(b_ic, raw_oc), (0, 2))

    # Nonlinear positive power + divide + scaled_bilinear
    pos = add(power(scale, 2), broadcast(constant(1), (i,), ()))
    one = broadcast(constant(1), (i,), ())
    ratio = scaled_bilinear(pos, one, b_norm, one, pos, one)
    energy = add(
        einsum("vc,vc->", f_vc, m_vc),
        reduce_sum(divide(ratio, pos), (0,)),
    )
    return Program({"energy": energy})


def _shape_spec(rep_occ: int, rep_vir: int, rep_cabs: int) -> RuntimeShapeSpec:
    rep_obs = rep_occ + rep_vir
    rep_ri = rep_obs + rep_cabs
    return RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "vir", "cabs", "aux"),
        derived=(
            ("obs", "checked_add(occ, vir)"),
            ("ri", "checked_add(obs, cabs)"),
        ),
        simple_spaces={
            "fit_aux": "aux",
            "occ_space": "occ",
        },
        partitions={
            "ri_frame": SpacePartition(
                boundaries={0: "0", rep_occ: "occ", rep_obs: "obs", rep_ri: "ri"},
                extents={
                    (0, rep_occ): "occ",
                    (rep_occ, rep_obs): "vir",
                    (0, rep_obs): "obs",
                    (rep_obs, rep_ri): "cabs",
                    (0, rep_ri): "ri",
                },
            )
        },
    )


def _compile_shared(
    source_path: Path, lib_path: Path, *, cuda: bool = False, link_cuda: bool = False
) -> None:
    compiler = shutil.which("nvcc" if cuda else "c++")
    if compiler is None and cuda:
        candidate = Path("/usr/local/cuda-12.4/bin/nvcc")
        if candidate.is_file():
            compiler = str(candidate)
    if compiler is None:
        pytest.skip("required compiler unavailable")
    launcher = resolve_compiler_cache()
    obj_path = source_path.with_suffix(".o")
    flags = ["-arch=sm_89", "-Xcompiler=-fPIC"] if cuda else ["-fPIC"]
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        *flags,
        "-c",
        str(source_path),
        "-o",
        str(obj_path),
    ]
    res = run_cached_compiler(cmd, 300.0, label="runtime_aot test", launcher=launcher)
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "compile failed")
    if not cuda:
        link = run_cached_compiler(
            [compiler, "-shared", str(obj_path), "-o", str(lib_path)],
            300.0,
            label="runtime_aot link",
            launcher=launcher,
        )
        if link.returncode or link.timed_out:
            raise RuntimeError(link.stderr or link.stdout or "link failed")
    elif link_cuda:
        link = run_cached_compiler(
            [
                compiler,
                "-shared",
                "-arch=sm_89",
                str(obj_path),
                "-lcudart",
                "-lcublas",
                "-o",
                str(lib_path),
            ],
            300.0,
            label="runtime_aot cuda link",
            launcher=launcher,
        )
        if link.returncode or link.timed_out:
            raise RuntimeError(link.stderr or link.stdout or "cuda link failed")


def test_runtime_aot_cpu_dynamic_shapes_gemm_and_vjp(tmp_path: Path) -> None:
    rep = (2, 3, 4, 5)
    primal_rep = _build_demo_program(*rep)
    vjp_rep = transpose_program(primal_rep, ("energy",)).program
    spec = _shape_spec(rep[0], rep[1], rep[2])

    primal_prep = prepare_runtime_program(primal_rep, backend="cpu")
    vjp_prep = prepare_runtime_program(vjp_rep, backend="cpu")

    header = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction("demo_primal", primal_prep),
            RuntimeAotFunction("demo_vjp", vjp_prep),
        ),
        spec,
        namespace="demo_aot",
    )
    (tmp_path / "demo_aot.hpp").write_text(header)
    harness = r"""
#include "demo_aot.hpp"
#include <cstring>
#include <vector>

static int g_gemm_calls = 0;

static void counting_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda,
                          const double* b, std::size_t ldb, double beta,
                          double* c, std::size_t ldc) {
  ++g_gemm_calls;
  demo_aot::default_row_major_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

extern "C" int run_demo(
    std::size_t occ, std::size_t vir, std::size_t cabs, std::size_t aux,
    const double* h, const double* fit, const double* raw, const double* scale,
    double* energy_out, double* bar_h, double* bar_fit, double* bar_raw, double* bar_scale,
    int* gemm_calls_out, int* short_arena_rejected) {
  try {
    g_gemm_calls = 0;
    const std::size_t obs = occ + vir;
    const std::size_t ri = obs + cabs;
    demo_aot::demo_primal_Inputs pin{fit, h, raw, scale};
    const std::size_t p_req = demo_aot::demo_primal_arena_elements(occ, vir, cabs, aux);
    std::vector<double> p_arena(p_req);
    *short_arena_rejected = 0;
    if (p_req > 0) {
      try {
        (void)demo_aot::run_demo_primal_cpu(occ, vir, cabs, aux, pin, p_arena.data(), p_req - 1, &counting_gemm);
      } catch (const std::length_error&) {
        *short_arena_rejected = 1;
      }
    }
    auto pout = demo_aot::run_demo_primal_cpu(occ, vir, cabs, aux, pin, p_arena.data(), p_arena.size(), &counting_gemm);
    *energy_out = pout.energy[0];

    const double seed = 1.0;
    demo_aot::demo_vjp_Inputs vin{&seed, fit, h, raw, scale};
    const std::size_t v_req = demo_aot::demo_vjp_arena_elements(occ, vir, cabs, aux);
    std::vector<double> v_arena(v_req);
    auto vout = demo_aot::run_demo_vjp_cpu(occ, vir, cabs, aux, vin, v_arena.data(), v_arena.size(), &counting_gemm);
    std::memcpy(bar_h, vout.bar_h, ri * ri * sizeof(double));
    std::memcpy(bar_fit, vout.bar_fit, aux * occ * ri * sizeof(double));
    std::memcpy(bar_raw, vout.bar_raw, aux * ri * ri * sizeof(double));
    std::memcpy(bar_scale, vout.bar_scale, occ * sizeof(double));
    *gemm_calls_out = g_gemm_calls;
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    src_path = tmp_path / "harness.cpp"
    lib_path = tmp_path / "harness.so"
    src_path.write_text(harness)
    _compile_shared(src_path, lib_path, cuda=False)

    lib = ctypes.CDLL(str(lib_path))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)
    lib.run_demo.argtypes = (
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        int_p,
        int_p,
    )
    lib.run_demo.restype = ctypes.c_int

    rng = np.random.default_rng(20261203)
    # Test multiple runtime dimensions completely distinct from representative (2, 3, 4, 5)!
    for occ, vir, cabs, aux in ((1, 2, 1, 3), (3, 5, 2, 6), (4, 2, 5, 4)):
        ri = occ + vir + cabs
        h = rng.standard_normal((ri, ri))
        fit = rng.standard_normal((aux, occ, ri))
        raw = rng.standard_normal((aux, ri, ri))
        scale = rng.uniform(0.5, 2.0, size=(occ,))

        energy = ctypes.c_double(0.0)
        bar_h = np.zeros_like(h)
        bar_fit = np.zeros_like(fit)
        bar_raw = np.zeros_like(raw)
        bar_scale = np.zeros_like(scale)
        gemm_calls = ctypes.c_int(0)
        short_rejected = ctypes.c_int(0)

        rc = lib.run_demo(
            occ,
            vir,
            cabs,
            aux,
            h.ctypes.data_as(dbl_p),
            fit.ctypes.data_as(dbl_p),
            raw.ctypes.data_as(dbl_p),
            scale.ctypes.data_as(dbl_p),
            ctypes.byref(energy),
            bar_h.ctypes.data_as(dbl_p),
            bar_fit.ctypes.data_as(dbl_p),
            bar_raw.ctypes.data_as(dbl_p),
            bar_scale.ctypes.data_as(dbl_p),
            ctypes.byref(gemm_calls),
            ctypes.byref(short_rejected),
        )
        assert rc == 0
        assert short_rejected.value == 1
        assert gemm_calls.value >= 2  # Packed contractions hit HostGemmFn callback!

        # Compare against independent TensorIR interpreter rebuilt at the exact target shape.
        ref_primal = _build_demo_program(occ, vir, cabs, aux)
        ref_vjp = transpose_program(ref_primal, ("energy",)).program
        feed = {"h": h, "fit": fit, "raw": raw, "scale": scale}
        ref_e = float(execute(ref_primal, feed).outputs["energy"])
        ref_bars = execute(ref_vjp, {**feed, "bar_energy": np.array(1.0)}).outputs

        np.testing.assert_allclose(energy.value, ref_e, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bar_h, ref_bars["bar_h"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bar_fit, ref_bars["bar_fit"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bar_raw, ref_bars["bar_raw"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            bar_scale, ref_bars["bar_scale"], rtol=1e-12, atol=1e-12
        )


def test_runtime_aot_cuda_emission_compiles_with_nvcc(tmp_path: Path) -> None:
    rep = (2, 3, 4, 5)
    primal_rep = _build_demo_program(*rep)
    vjp_rep = transpose_program(primal_rep, ("energy",)).program
    spec = _shape_spec(rep[0], rep[1], rep[2])

    header = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "demo_primal", prepare_runtime_program(primal_rep, backend="cuda")
            ),
            RuntimeAotFunction(
                "demo_vjp", prepare_runtime_program(vjp_rep, backend="cuda")
            ),
        ),
        spec,
        namespace="demo_aot_cuda",
    )
    assert "cublasDgemm" in header
    assert "identity_matrix_kernel" in header
    assert "cublasGetPointerMode" in header
    assert "CUBLAS_POINTER_MODE_HOST" in header
    assert "cublas_handle_mutex" in header
    (tmp_path / "demo_aot.cuh").write_text(header)
    src = tmp_path / "smoke.cu"
    src.write_text(
        '#include "demo_aot.cuh"\n'
        "void smoke(cublasHandle_t h, double* arena, std::size_t n) {\n"
        "  demo_aot_cuda::demo_primal_Inputs pin{};\n"
        "  (void)demo_aot_cuda::run_demo_primal_cuda(2, 3, 4, 5, pin, arena, n, h);\n"
        "  demo_aot_cuda::demo_vjp_Inputs vin{};\n"
        "  (void)demo_aot_cuda::run_demo_vjp_cuda(2, 3, 4, 5, vin, arena, n, h);\n"
        "}\n"
    )
    _compile_shared(src, tmp_path / "smoke.so", cuda=True)


def test_runtime_aot_1x1_identity_selection_and_transposed_slice(
    tmp_path: Path,
) -> None:
    """Verify 1x1 identity vs uniform classification, selected-axis rejection, compact slice offsets, and thread-local scaled_bilinear."""
    from generativeqc_compiler.tensor.ir import constant, scaled_bilinear, transpose

    # 1. Selected axes must be rejected by from_spaces dim_of.
    sp = IndexSpace("s", "orbital", 3)
    spec_sel = RuntimeShapeSpec.from_spaces(("n",), simple_spaces={"s": "n"})
    with pytest.raises(ValueError, match="selected axis"):
        spec_sel.dimension_for_index(Index("i", sp, selection=(0, 2)))

    # 2. 1x1 trace VJP identity vs genuine 1x1 uniform constant at runtime n=3.
    sp1 = IndexSpace("m", "orbital", 1)
    i1, j1 = Index("i", sp1), Index("j", sp1)
    x1 = input_tensor("x", TensorSpec((i1, j1), role="input", differentiable=True))
    tr_prog = Program({"tr": einsum("ii->", x1)})
    tr_vjp = transpose_program(tr_prog, ("tr",)).program
    unif_prog = Program({"ones": constant((1,), TensorSpec((i1, j1), role="constant"))})
    sp_n = RuntimeShapeSpec.from_spaces(("n",), simple_spaces={"m": "n"})
    (tmp_path / "id_unif.hpp").write_text(
        emit_runtime_aot_cpu(
            (
                RuntimeAotFunction(
                    "tr_vjp", prepare_runtime_program(tr_vjp, backend="cpu")
                ),
                RuntimeAotFunction(
                    "unif_ones", prepare_runtime_program(unif_prog, backend="cpu")
                ),
            ),
            sp_n,
            namespace="id_unif_aot",
        )
    )

    # 3. Slice of a 2D transposed compact partition: y=x[2:9, :], t=transpose(y,(1,0)), z=t[:, 3:7].
    # The non-identity 2D transpose prevents slice-fusion from eliminating the compact parent y.
    ext_sp = IndexSpace("ext", "orbital", 9)
    col_sp = IndexSpace("col", "orbital", 2)
    e0, c0 = Index("e0", ext_sp), Index("c0", col_sp)
    xin = input_tensor("x", TensorSpec((e0, c0), role="input"))
    y = slice_tensor(xin, ((2, 9), (0, 2)))
    t = transpose(y, (1, 0))
    z = slice_tensor(t, ((0, 2), (3, 7)))
    sl_prog = prepare_runtime_program(Program({"z": z}), backend="cpu")
    assert any(n.op == "transpose" for n in sl_prog.live_nodes)
    assert sum(1 for n in sl_prog.live_nodes if n.op == "slice") == 2
    sl_spec = RuntimeShapeSpec.from_spaces(
        ("occ", "vir", "cabs", "cols"),
        derived=(
            ("obs", "checked_add(occ, vir)"),
            ("ri", "checked_add(obs, cabs)"),
            ("ext_v", "checked_add(vir, cabs)"),
        ),
        simple_spaces={"col": "cols"},
        partitions={
            "ext": SpacePartition(
                boundaries={0: "0", 2: "occ", 5: "obs", 9: "ri"},
                extents={
                    (0, 9): "ri",
                    (2, 9): "ext_v",
                    (5, 9): "cabs",
                },
            )
        },
        runtime_checks=(("occ > 0", "invalid shape\ncheck occupied counts"),),
    )
    (tmp_path / "compact_slice.hpp").write_text(
        emit_runtime_aot_cpu(
            (RuntimeAotFunction("compact_slice", sl_prog),),
            sl_spec,
            namespace="compact_slice_aot",
        )
    )

    # 3b. Verify bundle symbol collision and specialization shape mismatch rejection.
    from generativeqc_compiler.tensor.runtime_aot import RuntimeAotSpecialization

    with pytest.raises(ValueError, match="duplicate|collides"):
        emit_runtime_aot_cpu(
            (
                RuntimeAotFunction(
                    "foo",
                    unif_prog,
                    specializations=(
                        RuntimeAotSpecialization("bar", "n == 1", unif_prog),
                    ),
                ),
                RuntimeAotFunction("foo_bar", unif_prog),
            ),
            sp_n,
            namespace="collide_aot",
        )
    sp_k = IndexSpace("k", "orbital", 2)
    k_idx = Index("k", sp_k)
    mismatched_spec_prog = Program(
        {"y": input_tensor("x", TensorSpec((k_idx,), role="input"))}
    )
    primary_1d_prog = Program({"y": input_tensor("x", TensorSpec((i1,), role="input"))})
    with pytest.raises(ValueError, match="differs from primary shape"):
        emit_runtime_aot_cpu(
            (
                RuntimeAotFunction(
                    "mismatch",
                    primary_1d_prog,
                    specializations=(
                        RuntimeAotSpecialization("alt", "n == 1", mismatched_spec_prog),
                    ),
                ),
            ),
            RuntimeShapeSpec.from_spaces(
                ("n", "k"), simple_spaces={"m": "n", "k": "k"}
            ),
            namespace="mismatch_aot",
        )

    # 4. CUDA scaled_bilinear helper uses ordinary thread-local store (no atomicCAS on local memory).
    sb_sp = IndexSpace("k", "orbital", 2)
    k0 = Index("k", sb_sp)
    s_in = [input_tensor(f"x{i}", TensorSpec((k0,), role="input")) for i in range(6)]
    sb_prog = Program({"y": scaled_bilinear(*s_in)})
    sb_cuda = emit_runtime_aot_cuda(
        (RuntimeAotFunction("sb", prepare_runtime_program(sb_prog, backend="cuda")),),
        RuntimeShapeSpec.from_spaces(("n",), simple_spaces={"k": "n"}),
        namespace="sb_cuda",
    )
    assert "atomicCAS" not in sb_cuda

    driver = tmp_path / "regression_driver.cpp"
    driver.write_text(
        r"""
#include "id_unif.hpp"
#include "compact_slice.hpp"
#include <cstring>
#include <vector>

extern "C" int run_checks(
    std::size_t n, double* id_out, double* unif_out,
    const double* x_in, double* z_out) {
  try {
    const double seed = 2.5;
    id_unif_aot::tr_vjp_Inputs tin{};
    tin.bar_tr = &seed;
    std::vector<double> ta(id_unif_aot::tr_vjp_arena_elements(n));
    auto tout = id_unif_aot::run_tr_vjp_cpu(n, tin, ta.data(), ta.size());
    std::memcpy(id_out, tout.bar_x, n * n * sizeof(double));

    id_unif_aot::unif_ones_Inputs uin{};
    std::vector<double> ua(id_unif_aot::unif_ones_arena_elements(n));
    auto uout = id_unif_aot::run_unif_ones_cpu(n, uin, ua.data(), ua.size());
    std::memcpy(unif_out, uout.ones, n * n * sizeof(double));

    compact_slice_aot::compact_slice_Inputs sin{};
    sin.x = x_in;
    std::vector<double> sa(compact_slice_aot::compact_slice_arena_elements(3, 5, 2, 2));
    auto sout = compact_slice_aot::run_compact_slice_cpu(3, 5, 2, 2, sin, sa.data(), sa.size());
    std::memcpy(z_out, sout.z, 2 * 2 * sizeof(double));
    return 0;
  } catch (...) { return 1; }
}
"""
    )
    so = tmp_path / "regression_driver.so"
    _compile_shared(driver, so, cuda=False)
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_checks.argtypes = [ctypes.c_size_t, dp, dp, dp, dp]
    lib.run_checks.restype = ctypes.c_int

    id_out = np.zeros((3, 3))
    unif_out = np.zeros((3, 3))
    x_in = np.arange(20, dtype=np.float64).reshape(10, 2)
    z_out = np.zeros((2, 2))
    assert (
        lib.run_checks(
            3,
            id_out.ctypes.data_as(dp),
            unif_out.ctypes.data_as(dp),
            x_in.ctypes.data_as(dp),
            z_out.ctypes.data_as(dp),
        )
        == 0
    )
    assert np.allclose(id_out, 2.5 * np.eye(3))
    assert np.allclose(unif_out, np.ones((3, 3)))
    assert np.allclose(z_out, x_in[8:10, :].T)


def test_runtime_aot_gemv_blas_lowering_division_free_and_domain_guards(
    tmp_path: Path,
) -> None:
    """Verify GEMV (m=1/n=1) BLAS lowering, division-free nested CPU loops, and fail-closed guards."""
    from generativeqc_compiler.tensor import exp, log, sqrt

    m_sp = IndexSpace("m_sp", "orbital", 3)
    k_sp = IndexSpace("k_sp", "auxiliary", 4)
    n_sp = IndexSpace("n_sp", "orbital", 5)
    mi = Index("i", m_sp)
    ki = Index("k", k_sp)
    nj = Index("j", n_sp)

    a = input_tensor("a", TensorSpec((mi, ki), role="input", differentiable=True))
    x = input_tensor("x", TensorSpec((ki,), role="input", differentiable=True))
    b = input_tensor("b", TensorSpec((ki, nj), role="input", differentiable=True))
    v = input_tensor("v", TensorSpec((mi,), role="input", differentiable=True))
    d = input_tensor("d", TensorSpec((mi,), role="input", differentiable=True))

    # n=1 GEMV (ik,k->i) and m=1 GEMV (k,kj->j), plus elementwise divide/sqrt/log/exp.
    y_col = einsum("ik,k->i", a, x)
    y_row = einsum("k,kj->j", x, b)
    q = add(divide(y_col, d), add(sqrt(v), add(log(v), exp(y_col))))
    prog = Program({"y_col": y_col, "y_row": y_row, "q": q})
    vjp = transpose_program(prog, ("y_col", "y_row")).program

    spec = RuntimeShapeSpec.from_spaces(
        ("m", "k", "n"),
        simple_spaces={"m_sp": "m", "k_sp": "k", "n_sp": "n"},
    )
    cpu_hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction(
                "gemv_primal", prepare_runtime_program(prog, backend="cpu")
            ),
            RuntimeAotFunction("gemv_vjp", prepare_runtime_program(vjp, backend="cpu")),
        ),
        spec,
        namespace="gemv_aot",
    )
    # Must lower GEMV to BLAS callback and emit zero integer-modulo flat-index loops.
    assert "run_row_major_gemm(" in cpu_hdr
    assert "flat %" not in cpu_hdr
    assert "rem % " not in cpu_hdr

    cuda_hdr = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "gemv_primal", prepare_runtime_program(prog, backend="cuda")
            ),
            RuntimeAotFunction(
                "gemv_vjp", prepare_runtime_program(vjp, backend="cuda")
            ),
        ),
        spec,
        namespace="gemv_aot_cuda",
    )
    assert "cublasDgemm" in cuda_hdr

    (tmp_path / "gemv_aot.hpp").write_text(cpu_hdr)
    driver = tmp_path / "gemv_driver.cpp"
    driver.write_text(
        r"""
#include "gemv_aot.hpp"
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static int g_gemm_calls = 0;

static void counting_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda,
                          const double* b, std::size_t ldb, double beta,
                          double* c, std::size_t ldc) {
  ++g_gemm_calls;
  gemv_aot::default_row_major_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

extern "C" int run_gemv_test(
    std::size_t m, std::size_t k, std::size_t n,
    const double* a, const double* b, const double* d, const double* v, const double* x,
    double* y_col_out, double* y_row_out, double* q_out,
    const double* bar_y_col, const double* bar_y_row,
    double* bar_a_out, double* bar_b_out, double* bar_x_out,
    int* gemm_calls_out) {
  try {
    g_gemm_calls = 0;
    gemv_aot::gemv_primal_Inputs pin{a, b, d, v, x};
    std::vector<double> pa(gemv_aot::gemv_primal_arena_elements(m, k, n));
    auto pout = gemv_aot::run_gemv_primal_cpu(m, k, n, pin, pa.data(), pa.size(), &counting_gemm);
    std::memcpy(y_col_out, pout.y_col, m * sizeof(double));
    std::memcpy(y_row_out, pout.y_row, n * sizeof(double));
    std::memcpy(q_out, pout.q, m * sizeof(double));

    gemv_aot::gemv_vjp_Inputs vin{a, b, bar_y_col, bar_y_row, d, v, x};
    std::vector<double> va(gemv_aot::gemv_vjp_arena_elements(m, k, n));
    auto vout = gemv_aot::run_gemv_vjp_cpu(m, k, n, vin, va.data(), va.size(), &counting_gemm);
    std::memcpy(bar_a_out, vout.bar_a, m * k * sizeof(double));
    std::memcpy(bar_b_out, vout.bar_b, k * n * sizeof(double));
    std::memcpy(bar_x_out, vout.bar_x, k * sizeof(double));
    *gemm_calls_out = g_gemm_calls;
    return 0;
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find("zero AOT denominator") != std::string::npos) return 2;
    if (msg.find("negative AOT sqrt") != std::string::npos) return 3;
    return 4;
  } catch (...) {
    return 1;
  }
}
"""
    )
    so = tmp_path / "gemv_driver.so"
    _compile_shared(driver, so, cuda=False)
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.run_gemv_test.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        ip,
    ]
    lib.run_gemv_test.restype = ctypes.c_int

    rng = np.random.default_rng(20261208)
    for m_dim, k_dim, n_dim in ((1, 1, 1), (4, 7, 3), (6, 2, 5)):
        a_arr = rng.normal(size=(m_dim, k_dim)) * 0.2
        b_arr = rng.normal(size=(k_dim, n_dim)) * 0.2
        x_arr = rng.normal(size=(k_dim,)) * 0.2
        d_arr = rng.uniform(0.5, 2.0, size=(m_dim,))
        v_arr = rng.uniform(0.5, 2.0, size=(m_dim,))
        bar_yc = rng.normal(size=(m_dim,))
        bar_yr = rng.normal(size=(n_dim,))

        y_col_out = np.zeros(m_dim)
        y_row_out = np.zeros(n_dim)
        q_out = np.zeros(m_dim)
        bar_a_out = np.zeros((m_dim, k_dim))
        bar_b_out = np.zeros((k_dim, n_dim))
        bar_x_out = np.zeros(k_dim)
        gemm_calls = ctypes.c_int(0)
        rc = lib.run_gemv_test(
            m_dim,
            k_dim,
            n_dim,
            a_arr.ctypes.data_as(dp),
            b_arr.ctypes.data_as(dp),
            d_arr.ctypes.data_as(dp),
            v_arr.ctypes.data_as(dp),
            x_arr.ctypes.data_as(dp),
            y_col_out.ctypes.data_as(dp),
            y_row_out.ctypes.data_as(dp),
            q_out.ctypes.data_as(dp),
            bar_yc.ctypes.data_as(dp),
            bar_yr.ctypes.data_as(dp),
            bar_a_out.ctypes.data_as(dp),
            bar_b_out.ctypes.data_as(dp),
            bar_x_out.ctypes.data_as(dp),
            ctypes.byref(gemm_calls),
        )
        assert rc == 0
        # 2 primal GEMVs + 2 VJP GEMVs (a^T bar_yc and b bar_yr) must all hit BLAS callback!
        assert gemm_calls.value >= 4
        ref_yc = a_arr @ x_arr
        ref_yr = x_arr @ b_arr
        ref_q = ref_yc / d_arr + np.sqrt(v_arr) + np.log(v_arr) + np.exp(ref_yc)
        np.testing.assert_allclose(y_col_out, ref_yc, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(y_row_out, ref_yr, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(q_out, ref_q, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            bar_a_out, np.outer(bar_yc, x_arr), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            bar_b_out, np.outer(x_arr, bar_yr), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            bar_x_out, a_arr.T @ bar_yc + b_arr @ bar_yr, rtol=1e-13, atol=1e-13
        )

    # Fail-closed domain guards: zero denominator (rc==2) and negative sqrt input (rc==3).
    bad_d = np.array([1.0, 0.0, 1.0])
    good_v = np.array([1.0, 1.0, 1.0])
    rc_zero = lib.run_gemv_test(
        3,
        2,
        2,
        np.zeros((3, 2)).ctypes.data_as(dp),
        np.zeros((2, 2)).ctypes.data_as(dp),
        bad_d.ctypes.data_as(dp),
        good_v.ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros((3, 2)).ctypes.data_as(dp),
        np.zeros((2, 2)).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        ctypes.byref(gemm_calls),
    )
    assert rc_zero == 2

    bad_v = np.array([1.0, -0.5, 1.0])
    rc_neg = lib.run_gemv_test(
        3,
        2,
        2,
        np.zeros((3, 2)).ctypes.data_as(dp),
        np.zeros((2, 2)).ctypes.data_as(dp),
        good_v.ctypes.data_as(dp),
        bad_v.ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(3).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        np.zeros((3, 2)).ctypes.data_as(dp),
        np.zeros((2, 2)).ctypes.data_as(dp),
        np.zeros(2).ctypes.data_as(dp),
        ctypes.byref(gemm_calls),
    )
    assert rc_neg == 3


def test_runtime_aot_direct_swap_post_pack_cse_cross_size_and_openmp(
    tmp_path: Path,
) -> None:
    """Verify direct-swap GEMM packing, post-pack transpose CSE, cross-size arena reuse, and OpenMP unfused CPU loops."""
    from generativeqc_compiler.tensor import exp, log, sqrt, transpose
    from generativeqc_compiler.tensor.runtime_aot import (
        _plan_runtime_program,
        emit_runtime_aot_cuda_split,
        pack_gemm_contractions,
    )

    s_b = IndexSpace("batch_sp", "batch", 2)
    s_m = IndexSpace("m_sp", "orbital", 3)
    s_n = IndexSpace("n_sp", "orbital", 4)
    s_k = IndexSpace("k_sp", "auxiliary", 5)
    b, m, n, k = Index("b", s_b), Index("m", s_m), Index("n", s_n), Index("k", s_k)

    # 1. Direct-swap GEMM: output is (b, n, m) instead of (b, m, n).
    #    Also share an operand that requires identical packing transpose across
    #    two distinct GEMMs so post-pack CSE must deduplicate the transpose.
    a_mkb = input_tensor("a_mkb", TensorSpec((m, k, b), role="input"))
    b_bnk = input_tensor("b_bnk", TensorSpec((b, n, k), role="input"))
    c_bnk = input_tensor("c_bnk", TensorSpec((b, n, k), role="input"))
    vec_k = input_tensor("vec_k", TensorSpec((k,), role="input"))

    # Both contractions need a_mkb packed as (b, k, m) or (b, m, k) — identical
    # transpose! Both output (b, n, m) directly via direct-swap without any
    # post-GEMM output transpose.
    g1 = einsum("mkb,bnk->bnm", a_mkb, b_bnk)
    g2 = einsum("mkb,bnk->bnm", a_mkb, c_bnk)
    # Also test 2D direct-swap: (m, k) x (n, k) -> (n, m)
    a2 = input_tensor("a2", TensorSpec((m, k), role="input"))
    b2 = input_tensor("b2", TensorSpec((n, k), role="input"))
    g2d = einsum("mk,nk->nm", a2, b2)
    # Multi-space dead intermediate (k-sized) before a disjoint (n, m)-sized output
    # to exercise cross-size symbolic arena slot merging.
    k_tmp = exp(vec_k)
    k_scalar = reduce_sum(k_tmp, (0,))
    comb = add(g1, g2)
    # Multi-use intermediate so unfused CPU OpenMP paths run on add/multiply/transpose/log/sqrt.
    t_comb = transpose(comb, (0, 2, 1))
    sq = multiply(t_comb, t_comb)
    pos = add(sq, broadcast(constant(1), t_comb.spec.indices, ()))
    out_log = log(sqrt(pos))
    out_2d = add(g2d, broadcast(k_scalar, g2d.spec.indices, ()))

    prog = Program({"t_comb": t_comb, "out_log": out_log, "out_2d": out_2d, "g2d": g2d})

    packed_only = pack_gemm_contractions(prog, allow_batch=True)
    # Direct-swap must not insert any output transpose after g1, g2, or g2d.
    assert packed_only.outputs["g2d"].op == "einsum"
    # Post-pack CSE must deduplicate the shared packing transpose of a_mkb.
    prepped = prepare_runtime_program(prog, backend="cpu")
    packed_transposes = sum(
        1 for node in packed_only.live_nodes if node.op == "transpose"
    )
    prepped_transposes = sum(1 for node in prepped.live_nodes if node.op == "transpose")
    assert prepped_transposes < packed_transposes

    spec = RuntimeShapeSpec.from_spaces(
        ("nb", "nm", "nn", "nk"),
        simple_spaces={
            "batch_sp": "nb",
            "m_sp": "nm",
            "n_sp": "nn",
            "k_sp": "nk",
        },
    )
    plan_no_reuse = _plan_runtime_program(prepped, spec, cross_size_reuse=False)
    plan_reuse = _plan_runtime_program(prepped, spec, cross_size_reuse=True)
    assert len(plan_reuse.arena.slots) < len(plan_no_reuse.arena.slots)

    # Emit CPU (with OpenMP pragmas) and CUDA (single + split) headers.
    cpu_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("opt_fn", prepped),),
        spec,
        namespace="opt_aot_cpu",
        fuse_elementwise=False,
    )
    assert "#pragma omp parallel for" in cpu_hdr
    assert "std::max(" in cpu_hdr

    cuda_hdr = emit_runtime_aot_cuda(
        (RuntimeAotFunction("opt_fn", prepped),),
        spec,
        namespace="opt_aot_cuda",
    )
    assert "CublasExecutionScope" in cuda_hdr
    assert "cublas_scope.acquire(handle, stream);" in cuda_hdr
    assert "std::max(" in cuda_hdr

    split_hdr, split_shards = emit_runtime_aot_cuda_split(
        (RuntimeAotFunction("opt_fn", prepped),),
        spec,
        namespace="opt_aot_cuda_split",
        header_include="opt_split.cuh",
        shard_count=1,
    )
    assert "CublasExecutionScope" in split_hdr
    assert len(split_shards) == 1

    # Compile CPU header with -fopenmp and execute at a size > 16384 to exercise
    # the parallel OpenMP unfused paths as well as direct-swap GEMM and cross-size arena.
    (tmp_path / "opt_aot.hpp").write_text(cpu_hdr)
    driver = tmp_path / "opt_driver.cpp"
    driver.write_text(
        r"""
#include "opt_aot.hpp"
#include <cstring>
#include <vector>

extern "C" int run_opt(
    std::size_t nb, std::size_t nm, std::size_t nn, std::size_t nk,
    const double* a_mkb, const double* b_bnk, const double* c_bnk,
    const double* a2, const double* b2, const double* vec_k,
    double* t_comb_out, double* out_log_out, double* out_2d_out, double* g2d_out) {
  try {
    opt_aot_cpu::opt_fn_Inputs inp{};
    inp.a2 = a2;
    inp.a_mkb = a_mkb;
    inp.b2 = b2;
    inp.b_bnk = b_bnk;
    inp.c_bnk = c_bnk;
    inp.vec_k = vec_k;
    const std::size_t req = opt_aot_cpu::opt_fn_arena_elements(nb, nm, nn, nk);
    std::vector<double> arena(req);
    auto out = opt_aot_cpu::run_opt_fn_cpu(nb, nm, nn, nk, inp, arena.data(), arena.size());
    std::memcpy(t_comb_out, out.t_comb, nb * nm * nn * sizeof(double));
    std::memcpy(out_log_out, out.out_log, nb * nm * nn * sizeof(double));
    std::memcpy(out_2d_out, out.out_2d, nn * nm * sizeof(double));
    std::memcpy(g2d_out, out.g2d, nn * nm * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    )
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    launcher = resolve_compiler_cache()
    obj_path = tmp_path / "opt_driver.o"
    so_path = tmp_path / "opt_driver.so"
    res = run_cached_compiler(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fopenmp",
            "-fPIC",
            "-c",
            str(driver),
            "-o",
            str(obj_path),
        ],
        300.0,
        label="runtime_aot omp test",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "omp compile failed")
    link = run_cached_compiler(
        [compiler, "-shared", "-fopenmp", str(obj_path), "-o", str(so_path)],
        300.0,
        label="runtime_aot omp link",
        launcher=launcher,
    )
    if link.returncode or link.timed_out:
        raise RuntimeError(link.stderr or link.stdout or "omp link failed")

    lib = ctypes.CDLL(str(so_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_opt.argtypes = [ctypes.c_size_t] * 4 + [dp] * 10
    lib.run_opt.restype = ctypes.c_int

    rng = np.random.default_rng(20261225)
    # Test both a small shape and a large (>16384 elements) OpenMP-active shape.
    for nb, nm, nn, nk in ((3, 5, 4, 6), (4, 64, 72, 16)):
        a_mkb_arr = rng.normal(scale=0.1, size=(nm, nk, nb))
        b_bnk_arr = rng.normal(scale=0.1, size=(nb, nn, nk))
        c_bnk_arr = rng.normal(scale=0.1, size=(nb, nn, nk))
        a2_arr = rng.normal(scale=0.1, size=(nm, nk))
        b2_arr = rng.normal(scale=0.1, size=(nn, nk))
        vec_k_arr = rng.uniform(-0.5, 0.5, size=(nk,))

        t_comb_out = np.zeros((nb, nm, nn))
        out_log_out = np.zeros((nb, nm, nn))
        out_2d_out = np.zeros((nn, nm))
        g2d_out = np.zeros((nn, nm))
        rc = lib.run_opt(
            nb,
            nm,
            nn,
            nk,
            a_mkb_arr.ctypes.data_as(dp),
            b_bnk_arr.ctypes.data_as(dp),
            c_bnk_arr.ctypes.data_as(dp),
            a2_arr.ctypes.data_as(dp),
            b2_arr.ctypes.data_as(dp),
            vec_k_arr.ctypes.data_as(dp),
            t_comb_out.ctypes.data_as(dp),
            out_log_out.ctypes.data_as(dp),
            out_2d_out.ctypes.data_as(dp),
            g2d_out.ctypes.data_as(dp),
        )
        assert rc == 0

        ref_g1 = np.einsum("mkb,bnk->bnm", a_mkb_arr, b_bnk_arr)
        ref_g2 = np.einsum("mkb,bnk->bnm", a_mkb_arr, c_bnk_arr)
        ref_t_comb = np.transpose(ref_g1 + ref_g2, (0, 2, 1))
        ref_out_log = np.log(np.sqrt(ref_t_comb * ref_t_comb + 1.0))
        ref_g2d = np.einsum("mk,nk->nm", a2_arr, b2_arr)
        ref_out_2d = ref_g2d + float(np.sum(np.exp(vec_k_arr)))

        np.testing.assert_allclose(t_comb_out, ref_t_comb, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_log_out, ref_out_log, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g2d_out, ref_g2d, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_2d_out, ref_out_2d, rtol=1e-12, atol=1e-12)


def test_runtime_aot_review_edge_cases_warnings_zero_extent_precision_and_fusion(
    tmp_path: Path,
) -> None:
    """Verify -Wall -Wextra -Wpedantic -Werror without OpenMP, zero-extent inner-stride safety,
    OpenMP fail-closed error paths at >=16384, peak-safe CSE guards (absorbed fusion + precision
    contracts), multi-axis k_labels direct-swap, and CUDA split stage0/stage1 scope."""
    from generativeqc_compiler.common.precision import PrecisionDirective
    from generativeqc_compiler.tensor import exp, log, sqrt, transpose
    from generativeqc_compiler.tensor.precision import lower_precision
    from generativeqc_compiler.tensor.runtime_aot import (
        _peak_safe_post_pack_cse,
        _plan_runtime_program,
        emit_runtime_aot_cuda_split,
        pack_gemm_contractions,
    )

    # 1. Direct-swap with multi-axis k_labels and non-unit rational coefficient.
    sm = IndexSpace("m_sp", "orbital", 3)
    sn = IndexSpace("n_sp", "orbital", 4)
    sk1 = IndexSpace("k1_sp", "auxiliary", 2)
    sk2 = IndexSpace("k2_sp", "auxiliary", 5)
    im, in_, ik1, ik2 = (
        Index("m", sm),
        Index("n", sn),
        Index("k1", sk1),
        Index("k2", sk2),
    )
    a3 = input_tensor("a3", TensorSpec((im, ik1, ik2), role="input"))
    b3 = input_tensor("b3", TensorSpec((in_, ik1, ik2), role="input"))
    ds = einsum("mij,nij->nm", a3, b3, coefficient=Fraction(3, 4))
    ds_prog = Program({"out": ds})
    ds_packed = pack_gemm_contractions(ds_prog)
    assert ds_packed.outputs["out"].op == "einsum"
    rng = np.random.default_rng(123)
    a3_val = rng.normal(size=(3, 2, 5))
    b3_val = rng.normal(size=(4, 2, 5))
    np.testing.assert_allclose(
        execute(ds_packed, {"a3": a3_val, "b3": b3_val}).outputs["out"],
        execute(ds_prog, {"a3": a3_val, "b3": b3_val}).outputs["out"],
        rtol=1e-14,
        atol=1e-14,
    )

    # 2. _peak_safe_post_pack_cse preserves precision_execution contracts.
    p_a = input_tensor("a", TensorSpec((im, ik1), dtype="float64", role="input"))
    p_b = input_tensor("b", TensorSpec((ik1, in_), dtype="float64", role="input"))
    c1 = einsum("mk,kn->mn", p_a, p_b)
    c2 = einsum("mk,kn->mn", p_a, p_b)
    p_base = Program({"o1": c1, "o2": c2})
    p_prec = lower_precision(
        p_base,
        {
            p_base.debug_names[c1]: PrecisionDirective(
                storage_dtype="float32",
                compute_dtype="float32",
                accumulation_dtype="float64",
                qualification="test_mixed",
            ),
            p_base.debug_names[c2]: PrecisionDirective(
                storage_dtype="float32",
                compute_dtype="float32",
                accumulation_dtype="float32",
                qualification="test_fp32",
            ),
        },
    )
    p_cse = _peak_safe_post_pack_cse(p_prec)
    assert p_cse.outputs["o1"] is not p_cse.outputs["o2"]

    # 3. _peak_safe_post_pack_cse must not merge absorbed single-use elementwise
    #    producers (which would break fusion and increase peak 3D arena slots).
    s0 = IndexSpace("d0", "orbital", 2)
    s1 = IndexSpace("d1", "orbital", 3)
    s2 = IndexSpace("d2", "orbital", 4)
    i0, i1, i2 = Index("i0", s0), Index("i1", s1), Index("i2", s2)
    x3 = input_tensor("x3", TensorSpec((i0, i1, i2), role="input"))
    y3 = input_tensor("y3", TensorSpec((i1, i0, i2), role="input"))
    z3 = input_tensor("z3", TensorSpec((i1, i0, i2), role="input"))
    t1 = transpose(x3, (1, 0, 2))
    t2 = transpose(x3, (1, 0, 2))
    e1 = add(t1, y3)
    e2 = add(t2, y3)
    o1 = multiply(e1, z3)
    o2 = add(e2, z3)
    fus_prog = Program(
        {"o1": o1, "o2": o2}, provenance={"native_execution_order": "dependencies"}
    )
    fus_spec = RuntimeShapeSpec.from_spaces(
        ("d0", "d1", "d2"), simple_spaces={"d0": "d0", "d1": "d1", "d2": "d2"}
    )
    before_plan = _plan_runtime_program(fus_prog, fus_spec, cross_size_reuse=True)
    after_prog = Program(
        _peak_safe_post_pack_cse(fus_prog).outputs,
        provenance={"native_execution_order": "dependencies"},
    )
    after_plan = _plan_runtime_program(after_prog, fus_spec, cross_size_reuse=True)
    assert len(after_plan.arena.slots) <= len(before_plan.arena.slots)
    assert after_plan.fusion is not None and before_plan.fusion is not None
    assert after_plan.fusion.absorbed_count >= before_plan.fusion.absorbed_count

    # 4. Strict -Wall -Wextra -Wpedantic -Werror compile WITHOUT -fopenmp, plus
    #    zero-extent outer dim with huge inner dims (must not throw overflow) and
    #    OpenMP fail-closed domain guards at n >= 16384.
    t_in = input_tensor("t_in", TensorSpec((i0, i1, i2), role="input"))
    v_in = input_tensor("v_in", TensorSpec((i0,), role="input"))
    d_in = input_tensor("d_in", TensorSpec((i0,), role="input"))
    t_out = transpose(t_in, (2, 1, 0))
    err_prog = Program(
        {
            "t_out": t_out,
            "q_div": divide(v_in, d_in),
            "q_pow": power(v_in, Fraction(3, 2)),
            "q_sqrt": sqrt(v_in),
            "q_log": log(v_in),
            "q_exp": exp(v_in),
        }
    )
    err_prep = prepare_runtime_program(err_prog, backend="cpu")
    err_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("edge_fn", err_prep),),
        fus_spec,
        namespace="edge_aot",
        fuse_elementwise=False,
    )
    (tmp_path / "edge_aot.hpp").write_text(err_hdr)
    driver = tmp_path / "edge_driver.cpp"
    driver.write_text(
        r"""
#include "edge_aot.hpp"
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int run_zero_outer_huge_inner() {
  try {
    // d0 = 0, d1 = d2 = 5e9: total size is 0 so arena_elements == 0 and
    // transpose must skip cleanly without overflowing d1 * d2 or aot_stride.
    const std::size_t huge = 5000000000ULL;
    edge_aot::edge_fn_Inputs inp{};
    const std::size_t req = edge_aot::edge_fn_arena_elements(0, huge, huge);
    if (req != 0) return 10;
    (void)edge_aot::run_edge_fn_cpu(0, huge, huge, inp, nullptr, 0);
    return 0;
  } catch (...) {
    return 1;
  }
}

extern "C" int run_domain_case(int mode) {
  const std::size_t n = 20000;
  std::vector<double> t(n, 1.0);
  std::vector<double> v(n, 1.0);
  std::vector<double> d(n, 2.0);
  if (mode == 1) d[n - 1] = 0.0;       // zero AOT denominator
  if (mode == 2) v[n - 1] = -1.0;      // negative power/sqrt/log base
  if (mode == 3) v[n - 1] = 0.0;       // nonpositive power/log base
  edge_aot::edge_fn_Inputs inp{d.data(), t.data(), v.data()};
  std::vector<double> arena(edge_aot::edge_fn_arena_elements(n, 1, 1));
  try {
    (void)edge_aot::run_edge_fn_cpu(n, 1, 1, inp, arena.data(), arena.size());
    return 0;
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find("zero AOT denominator") != std::string::npos) return 11;
    if (msg.find("nonpositive AOT power base") != std::string::npos) return 12;
    if (msg.find("negative AOT sqrt") != std::string::npos) return 13;
    if (msg.find("nonpositive AOT log") != std::string::npos) return 14;
    return 99;
  } catch (...) {
    return 98;
  }
}
"""
    )
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    launcher = resolve_compiler_cache()
    # Compile WITHOUT -fopenmp under -Wall -Wextra -Wpedantic -Werror.
    strict_obj = tmp_path / "edge_strict.o"
    strict_res = run_cached_compiler(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-fPIC",
            "-c",
            str(driver),
            "-o",
            str(strict_obj),
        ],
        300.0,
        label="runtime_aot strict no-omp compile",
        launcher=launcher,
    )
    if strict_res.returncode or strict_res.timed_out:
        raise RuntimeError(
            strict_res.stderr or strict_res.stdout or "strict compile failed"
        )

    # Compile WITH -fopenmp and execute zero-extent + domain-guard cases at n=20000.
    omp_obj = tmp_path / "edge_omp.o"
    omp_so = tmp_path / "edge_omp.so"
    omp_res = run_cached_compiler(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-c",
            str(driver),
            "-o",
            str(omp_obj),
        ],
        300.0,
        label="runtime_aot strict omp compile",
        launcher=launcher,
    )
    if omp_res.returncode or omp_res.timed_out:
        raise RuntimeError(omp_res.stderr or omp_res.stdout or "omp compile failed")
    link_res = run_cached_compiler(
        [compiler, "-shared", "-fopenmp", str(omp_obj), "-o", str(omp_so)],
        300.0,
        label="runtime_aot strict omp link",
        launcher=launcher,
    )
    if link_res.returncode or link_res.timed_out:
        raise RuntimeError(link_res.stderr or link_res.stdout or "omp link failed")
    lib = ctypes.CDLL(str(omp_so))
    lib.run_zero_outer_huge_inner.restype = ctypes.c_int
    lib.run_domain_case.argtypes = [ctypes.c_int]
    lib.run_domain_case.restype = ctypes.c_int
    assert lib.run_zero_outer_huge_inner() == 0
    assert lib.run_domain_case(0) == 0
    assert lib.run_domain_case(1) == 11
    assert lib.run_domain_case(2) in (12, 13, 14)
    assert lib.run_domain_case(3) in (12, 14)

    # 5. CUDA split stage0/stage1 with >600 compute nodes and shard_count=2.
    s_n = IndexSpace("n_sp", "orbital", 3)
    ix = Index("ix", s_n)
    iy = Index("iy", s_n)
    mat_a = input_tensor("mat_a", TensorSpec((ix, iy), role="input"))
    cur_node = mat_a
    for _ in range(320):
        cur_node = add(einsum("ij,jk->ik", cur_node, mat_a), mat_a)
    big_prog = prepare_runtime_program(Program({"out": cur_node}), backend="cuda")
    big_spec = RuntimeShapeSpec.from_spaces(("n",), simple_spaces={"n_sp": "n"})
    big_hdr, big_shards = emit_runtime_aot_cuda_split(
        (RuntimeAotFunction("big_fn", big_prog),),
        big_spec,
        namespace="big_split_cuda",
        header_include="big_split.cuh",
        shard_count=2,
        fuse_elementwise=False,
    )
    assert len(big_shards) == 2
    assert "CublasExecutionScope" in big_hdr
    assert any("void _run_big_fn_stage0_cuda(" in s for s in big_shards)
    assert any(
        "_run_big_fn_stage0_cuda(n, inputs, arena, handle, stream, cublas_scope);" in s
        for s in big_shards
    )


def test_runtime_aot_coalesced_transpose_reduce_and_broadcast_parity(
    tmp_path: Path,
) -> None:
    """Verify CPU and CUDA emission parity across coalesced transposes, reductions, and broadcasts."""
    from generativeqc_compiler.tensor import broadcast, reduce_sum, transpose

    sa = IndexSpace("sa", "orbital", 3)
    sb = IndexSpace("sb", "orbital", 4)
    sc = IndexSpace("sc", "orbital", 5)
    sd = IndexSpace("sd", "orbital", 6)
    se = IndexSpace("se", "orbital", 2)
    ia, ib, ic, id_, ie = (
        Index("a", sa),
        Index("b", sb),
        Index("c", sc),
        Index("d", sd),
        Index("e", se),
    )
    spec = RuntimeShapeSpec.from_spaces(
        ("a", "b", "c", "d", "e"),
        simple_spaces={"sa": "a", "sb": "b", "sc": "c", "sd": "d", "se": "e"},
    )

    x5 = input_tensor("x5", TensorSpec((ia, ib, ic, id_, ie), role="input"))
    x4 = input_tensor("x4", TensorSpec((ia, ib, ic, id_), role="input"))
    x2 = input_tensor("x2", TensorSpec((ic, id_), role="input"))
    x3 = input_tensor("x3", TensorSpec((ia, ib, ic), role="input"))
    s0 = input_tensor("s0", TensorSpec((), role="input"))
    v_lead = input_tensor("v_lead", TensorSpec((ia,), role="input"))
    v_trail = input_tensor("v_trail", TensorSpec((ib, ic), role="input"))
    v_mid = input_tensor("v_mid", TensorSpec((ib,), role="input"))

    prog = Program(
        {
            "tr2d": transpose(x2, (1, 0)),
            "tr_batched": transpose(x4, (0, 2, 3, 1)),
            "tr_gen_tiled": transpose(x4, (1, 0, 3, 2)),
            "tr_contig_in": transpose(x4, (0, 2, 1, 3)),
            "tr5_contig": transpose(x5, (2, 3, 0, 1, 4)),
            "tr5_gen": transpose(x5, (2, 3, 1, 4, 0)),
            "red_trail": reduce_sum(x3, (1, 2)),
            "red_lead": reduce_sum(x3, (0, 1)),
            "red_mid": reduce_sum(x3, (1,)),
            "bcast_scalar": broadcast(s0, (ia, ib, ic), ()),
            "bcast_lead": broadcast(v_lead, (ia, ib, ic), (0,)),
            "bcast_trail": broadcast(v_trail, (ia, ib, ic), (1, 2)),
            "bcast_mid": broadcast(v_mid, (ia, ib, ic), (1,)),
        }
    )

    cpu_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("ops", prepare_runtime_program(prog, backend="cpu")),),
        spec,
        namespace="ops_cpu",
        fuse_elementwise=False,
    )
    cuda_hdr = emit_runtime_aot_cuda(
        (RuntimeAotFunction("ops", prepare_runtime_program(prog, backend="cuda")),),
        spec,
        namespace="ops_cuda",
        fuse_elementwise=False,
    )

    (tmp_path / "ops_cpu.hpp").write_text(cpu_hdr)
    driver = tmp_path / "ops_driver.cpp"
    driver.write_text(
        r"""
#include "ops_cpu.hpp"
#include <cstring>
#include <vector>

extern "C" int run_ops(
    std::size_t a, std::size_t b, std::size_t c, std::size_t d, std::size_t e,
    const double* s0, const double* v_lead, const double* v_mid, const double* v_trail,
    const double* x2, const double* x3, const double* x4, const double* x5,
    double* tr2d, double* tr_batched, double* tr_gen_tiled, double* tr_contig_in,
    double* tr5_contig, double* tr5_gen,
    double* red_trail, double* red_lead, double* red_mid,
    double* bcast_scalar, double* bcast_lead, double* bcast_trail, double* bcast_mid) {
  try {
    ops_cpu::ops_Inputs inp{s0, v_lead, v_mid, v_trail, x2, x3, x4, x5};
    const std::size_t req = ops_cpu::ops_arena_elements(a, b, c, d, e);
    std::vector<double> arena(req);
    auto out = ops_cpu::run_ops_cpu(a, b, c, d, e, inp, arena.data(), arena.size());
    const std::size_t n2 = c * d, n3 = a * b * c, n4 = a * b * c * d, n5 = n4 * e;
    if (n2) std::memcpy(tr2d, out.tr2d, n2 * sizeof(double));
    if (n4) {
      std::memcpy(tr_batched, out.tr_batched, n4 * sizeof(double));
      std::memcpy(tr_gen_tiled, out.tr_gen_tiled, n4 * sizeof(double));
      std::memcpy(tr_contig_in, out.tr_contig_in, n4 * sizeof(double));
    }
    if (n5) {
      std::memcpy(tr5_contig, out.tr5_contig, n5 * sizeof(double));
      std::memcpy(tr5_gen, out.tr5_gen, n5 * sizeof(double));
    }
    if (a) std::memcpy(red_trail, out.red_trail, a * sizeof(double));
    if (c) std::memcpy(red_lead, out.red_lead, c * sizeof(double));
    if (a * c) std::memcpy(red_mid, out.red_mid, a * c * sizeof(double));
    if (n3) {
      std::memcpy(bcast_scalar, out.bcast_scalar, n3 * sizeof(double));
      std::memcpy(bcast_lead, out.bcast_lead, n3 * sizeof(double));
      std::memcpy(bcast_trail, out.bcast_trail, n3 * sizeof(double));
      std::memcpy(bcast_mid, out.bcast_mid, n3 * sizeof(double));
    }
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    )
    so_path = tmp_path / "ops_driver.so"
    _compile_shared(driver, so_path, cuda=False)
    lib = ctypes.CDLL(str(so_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_ops.argtypes = (ctypes.c_size_t,) * 5 + (dp,) * 21
    lib.run_ops.restype = ctypes.c_int

    rng = np.random.default_rng(20261226)
    # Non-multiple-of-16/32 dimensions plus 5D coalesced and zero-extent reduction cases.
    for a, b, c, d, e in ((3, 19, 23, 17, 2), (1, 1, 1, 1, 1), (4, 0, 5, 3, 2)):
        x2_v = np.ascontiguousarray(rng.standard_normal((c, d)))
        x3_v = np.ascontiguousarray(rng.standard_normal((a, b, c)))
        x4_v = np.ascontiguousarray(rng.standard_normal((a, b, c, d)))
        x5_v = np.ascontiguousarray(rng.standard_normal((a, b, c, d, e)))
        s0_v = np.array(1.75, dtype=np.float64)
        vl_v = np.ascontiguousarray(rng.standard_normal((a,)))
        vt_v = np.ascontiguousarray(rng.standard_normal((b, c)))
        vm_v = np.ascontiguousarray(rng.standard_normal((b,)))

        out_tr2d = np.empty((d, c), dtype=np.float64)
        out_tb = np.empty((a, c, d, b), dtype=np.float64)
        out_tg = np.empty((b, a, d, c), dtype=np.float64)
        out_tc = np.empty((a, c, b, d), dtype=np.float64)
        out_t5c = np.empty((c, d, a, b, e), dtype=np.float64)
        out_t5g = np.empty((c, d, b, e, a), dtype=np.float64)
        out_rt = np.empty((a,), dtype=np.float64)
        out_rl = np.empty((c,), dtype=np.float64)
        out_rm = np.empty((a, c), dtype=np.float64)
        out_bs = np.empty((a, b, c), dtype=np.float64)
        out_bl = np.empty((a, b, c), dtype=np.float64)
        out_bt = np.empty((a, b, c), dtype=np.float64)
        out_bm = np.empty((a, b, c), dtype=np.float64)

        rc = lib.run_ops(
            a,
            b,
            c,
            d,
            e,
            s0_v.ctypes.data_as(dp),
            vl_v.ctypes.data_as(dp),
            vm_v.ctypes.data_as(dp),
            vt_v.ctypes.data_as(dp),
            x2_v.ctypes.data_as(dp),
            x3_v.ctypes.data_as(dp),
            x4_v.ctypes.data_as(dp),
            x5_v.ctypes.data_as(dp),
            out_tr2d.ctypes.data_as(dp),
            out_tb.ctypes.data_as(dp),
            out_tg.ctypes.data_as(dp),
            out_tc.ctypes.data_as(dp),
            out_t5c.ctypes.data_as(dp),
            out_t5g.ctypes.data_as(dp),
            out_rt.ctypes.data_as(dp),
            out_rl.ctypes.data_as(dp),
            out_rm.ctypes.data_as(dp),
            out_bs.ctypes.data_as(dp),
            out_bl.ctypes.data_as(dp),
            out_bt.ctypes.data_as(dp),
            out_bm.ctypes.data_as(dp),
        )
        assert rc == 0
        np.testing.assert_array_equal(out_tr2d, x2_v.T)
        np.testing.assert_array_equal(out_tb, np.transpose(x4_v, (0, 2, 3, 1)))
        np.testing.assert_array_equal(out_tg, np.transpose(x4_v, (1, 0, 3, 2)))
        np.testing.assert_array_equal(out_tc, np.transpose(x4_v, (0, 2, 1, 3)))
        np.testing.assert_array_equal(out_t5c, np.transpose(x5_v, (2, 3, 0, 1, 4)))
        np.testing.assert_array_equal(out_t5g, np.transpose(x5_v, (2, 3, 1, 4, 0)))
        np.testing.assert_allclose(
            out_rt, np.sum(x3_v, axis=(1, 2)), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            out_rl, np.sum(x3_v, axis=(0, 1)), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(out_rm, np.sum(x3_v, axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(out_bs, np.broadcast_to(s0_v, (a, b, c)))
        np.testing.assert_array_equal(
            out_bl, np.broadcast_to(vl_v[:, None, None], (a, b, c))
        )
        np.testing.assert_array_equal(
            out_bt, np.broadcast_to(vt_v[None, :, :], (a, b, c))
        )
        np.testing.assert_array_equal(
            out_bm, np.broadcast_to(vm_v[None, :, None], (a, b, c))
        )

    # Compile CUDA driver cleanly with nvcc; when GENERATIVEQC_TEST_CUDA=1, execute
    # every CUDA kernel regime on real GPU hardware (including block-reduce grid-stride
    # outer > 65535, warp-reduce, split-K leading, 1D leading, and 5D transposes).
    (tmp_path / "ops_cuda.cuh").write_text(cuda_hdr)
    cu_driver = tmp_path / "ops_cuda_driver.cu"
    cu_driver.write_text(
        r"""
#include "ops_cuda.cuh"
#include <cuda_runtime.h>

extern "C" int run_ops_gpu(
    std::size_t a, std::size_t b, std::size_t c, std::size_t d, std::size_t e,
    const double* s0, const double* v_lead, const double* v_mid, const double* v_trail,
    const double* x2, const double* x3, const double* x4, const double* x5,
    double* tr2d, double* tr_batched, double* tr_gen_tiled, double* tr_contig_in,
    double* tr5_contig, double* tr5_gen,
    double* red_trail, double* red_lead, double* red_mid,
    double* bcast_scalar, double* bcast_lead, double* bcast_trail, double* bcast_mid) {
  auto alloc_copy = [](const double* h, std::size_t n) -> double* {
    double* dev = nullptr;
    if (n == 0) return nullptr;
    if (cudaMalloc(&dev, n * sizeof(double)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(dev, h, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(dev);
      return nullptr;
    }
    return dev;
  };
  const std::size_t n2 = c * d, n3 = a * b * c, n4 = a * b * c * d, n5 = n4 * e;
  double *ds0 = alloc_copy(s0, 1), *dvl = alloc_copy(v_lead, a), *dvm = alloc_copy(v_mid, b),
         *dvt = alloc_copy(v_trail, b * c), *dx2 = alloc_copy(x2, n2), *dx3 = alloc_copy(x3, n3),
         *dx4 = alloc_copy(x4, n4), *dx5 = alloc_copy(x5, n5);
  double* darena = nullptr;
  cublasHandle_t handle = nullptr;
  int rc = 0;
  try {
    const std::size_t req = ops_cuda::ops_arena_elements(a, b, c, d, e);
    if (req && cudaMalloc(&darena, req * sizeof(double)) != cudaSuccess) rc = 2;
    if (!rc && cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) rc = 3;
    if (!rc) {
      ops_cuda::ops_Inputs inp{ds0, dvl, dvm, dvt, dx2, dx3, dx4, dx5};
      auto out = ops_cuda::run_ops_cuda(a, b, c, d, e, inp, darena, req, handle);
      if (cudaDeviceSynchronize() != cudaSuccess) rc = 4;
      auto d2h = [&](double* dst, const double* src, std::size_t n) {
        if (!rc && n && cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) rc = 5;
      };
      d2h(tr2d, out.tr2d, n2);
      d2h(tr_batched, out.tr_batched, n4);
      d2h(tr_gen_tiled, out.tr_gen_tiled, n4);
      d2h(tr_contig_in, out.tr_contig_in, n4);
      d2h(tr5_contig, out.tr5_contig, n5);
      d2h(tr5_gen, out.tr5_gen, n5);
      d2h(red_trail, out.red_trail, a);
      d2h(red_lead, out.red_lead, c);
      d2h(red_mid, out.red_mid, a * c);
      d2h(bcast_scalar, out.bcast_scalar, n3);
      d2h(bcast_lead, out.bcast_lead, n3);
      d2h(bcast_trail, out.bcast_trail, n3);
      d2h(bcast_mid, out.bcast_mid, n3);
    }
  } catch (...) {
    rc = 6;
  }
  if (handle) cublasDestroy(handle);
  cudaFree(darena);
  cudaFree(ds0); cudaFree(dvl); cudaFree(dvm); cudaFree(dvt);
  cudaFree(dx2); cudaFree(dx3); cudaFree(dx4); cudaFree(dx5);
  return rc;
}
"""
    )
    run_gpu = os.environ.get("GENERATIVEQC_TEST_CUDA") == "1"
    cu_so = tmp_path / "ops_cuda_driver.so"
    _compile_shared(cu_driver, cu_so, cuda=True, link_cuda=run_gpu)
    if run_gpu:
        cu_lib = ctypes.CDLL(str(cu_so))
        cu_lib.run_ops_gpu.argtypes = (ctypes.c_size_t,) * 5 + (dp,) * 21
        cu_lib.run_ops_gpu.restype = ctypes.c_int
        gpu_cases = (
            (17, 41, 37, 35, 2),  # block-reduce + split-K leading + 32x32 tiles + 5D
            (2100, 3, 5, 2, 1),  # warp-reduce trailing
            (3, 5, 4200, 2, 1),  # 1D leading reduce
            (66000, 13, 10, 1, 1),  # outer > 65535 grid-stride block-reduce
            (4, 0, 5, 3, 2),  # zero-extent reduction
            (1, 1, 1, 1, 1),  # degenerate unit dims
        )
        for a, b, c, d, e in gpu_cases:
            x2_v = np.ascontiguousarray(rng.standard_normal((c, d)))
            x3_v = np.ascontiguousarray(rng.standard_normal((a, b, c)))
            x4_v = np.ascontiguousarray(rng.standard_normal((a, b, c, d)))
            x5_v = np.ascontiguousarray(rng.standard_normal((a, b, c, d, e)))
            s0_v = np.array(1.75, dtype=np.float64)
            vl_v = np.ascontiguousarray(rng.standard_normal((a,)))
            vt_v = np.ascontiguousarray(rng.standard_normal((b, c)))
            vm_v = np.ascontiguousarray(rng.standard_normal((b,)))

            out_tr2d = np.empty((d, c), dtype=np.float64)
            out_tb = np.empty((a, c, d, b), dtype=np.float64)
            out_tg = np.empty((b, a, d, c), dtype=np.float64)
            out_tc = np.empty((a, c, b, d), dtype=np.float64)
            out_t5c = np.empty((c, d, a, b, e), dtype=np.float64)
            out_t5g = np.empty((c, d, b, e, a), dtype=np.float64)
            out_rt = np.empty((a,), dtype=np.float64)
            out_rl = np.empty((c,), dtype=np.float64)
            out_rm = np.empty((a, c), dtype=np.float64)
            out_bs = np.empty((a, b, c), dtype=np.float64)
            out_bl = np.empty((a, b, c), dtype=np.float64)
            out_bt = np.empty((a, b, c), dtype=np.float64)
            out_bm = np.empty((a, b, c), dtype=np.float64)

            rc = cu_lib.run_ops_gpu(
                a,
                b,
                c,
                d,
                e,
                s0_v.ctypes.data_as(dp),
                vl_v.ctypes.data_as(dp),
                vm_v.ctypes.data_as(dp),
                vt_v.ctypes.data_as(dp),
                x2_v.ctypes.data_as(dp),
                x3_v.ctypes.data_as(dp),
                x4_v.ctypes.data_as(dp),
                x5_v.ctypes.data_as(dp),
                out_tr2d.ctypes.data_as(dp),
                out_tb.ctypes.data_as(dp),
                out_tg.ctypes.data_as(dp),
                out_tc.ctypes.data_as(dp),
                out_t5c.ctypes.data_as(dp),
                out_t5g.ctypes.data_as(dp),
                out_rt.ctypes.data_as(dp),
                out_rl.ctypes.data_as(dp),
                out_rm.ctypes.data_as(dp),
                out_bs.ctypes.data_as(dp),
                out_bl.ctypes.data_as(dp),
                out_bt.ctypes.data_as(dp),
                out_bm.ctypes.data_as(dp),
            )
            assert rc == 0
            np.testing.assert_array_equal(out_tr2d, x2_v.T)
            np.testing.assert_array_equal(out_tb, np.transpose(x4_v, (0, 2, 3, 1)))
            np.testing.assert_array_equal(out_tg, np.transpose(x4_v, (1, 0, 3, 2)))
            np.testing.assert_array_equal(out_tc, np.transpose(x4_v, (0, 2, 1, 3)))
            np.testing.assert_array_equal(out_t5c, np.transpose(x5_v, (2, 3, 0, 1, 4)))
            np.testing.assert_array_equal(out_t5g, np.transpose(x5_v, (2, 3, 1, 4, 0)))
            np.testing.assert_allclose(
                out_rt, np.sum(x3_v, axis=(1, 2)), rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                out_rl, np.sum(x3_v, axis=(0, 1)), rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                out_rm, np.sum(x3_v, axis=1), rtol=1e-12, atol=1e-12
            )
            np.testing.assert_array_equal(out_bs, np.broadcast_to(s0_v, (a, b, c)))
            np.testing.assert_array_equal(
                out_bl, np.broadcast_to(vl_v[:, None, None], (a, b, c))
            )
            np.testing.assert_array_equal(
                out_bt, np.broadcast_to(vt_v[None, :, :], (a, b, c))
            )
            np.testing.assert_array_equal(
                out_bm, np.broadcast_to(vm_v[None, :, None], (a, b, c))
            )


def test_runtime_aot_rational_power_standalone_and_fused_parity(
    tmp_path: Path,
) -> None:
    """Verify runtime_aot rational-power lowering parity and domain guards on CPU and CUDA."""
    from fractions import Fraction

    from generativeqc_compiler.tensor.ir import add, power

    sp = IndexSpace("n", "orbital", 3)
    i = Index("i", sp)
    x = input_tensor("x", TensorSpec((i,), role="input"))
    y = input_tensor("y", TensorSpec((i,), role="input"))

    exponents = (
        ("p53", Fraction(5, 3)),
        ("pm32", Fraction(-3, 2)),
        ("p74", Fraction(7, 4)),
        ("pm56", Fraction(-5, 6)),
        ("p25", Fraction(2, 5)),
    )
    outs = {}
    for name, exp in exponents:
        # Standalone power output plus fused elementwise (x**exp + y) output.
        outs[f"s_{name}"] = power(x, exp)
        outs[f"f_{name}"] = add(power(x, exp), y)

    prog_cpu = prepare_runtime_program(Program(outs), backend="cpu")
    prog_cuda = prepare_runtime_program(Program(outs), backend="cuda")
    shape_spec = RuntimeShapeSpec.from_spaces(("n",), simple_spaces={"n": "n"})

    cpu_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("rpow", prog_cpu),),
        shape_spec,
        namespace="rpow_cpu",
    )
    cuda_hdr = emit_runtime_aot_cuda(
        (RuntimeAotFunction("rpow", prog_cuda),),
        shape_spec,
        namespace="rpow_cuda",
    )
    (tmp_path / "rpow_cpu.hpp").write_text(cpu_hdr)
    (tmp_path / "rpow_cuda.cuh").write_text(cuda_hdr)

    driver = tmp_path / "rpow_driver.cpp"
    driver.write_text(
        r"""
#include "rpow_cpu.hpp"
#include <cstring>
#include <vector>

extern "C" int run_rpow(
    std::size_t n, const double* x, const double* y,
    double* s_p53, double* f_p53,
    double* s_pm32, double* f_pm32,
    double* s_p74, double* f_p74,
    double* s_pm56, double* f_pm56,
    double* s_p25, double* f_p25) {
  try {
    const std::size_t arena_n = rpow_cpu::rpow_arena_elements(n);
    std::vector<double> arena(arena_n, 0.0);
    rpow_cpu::rpow_Inputs inp{x, y};
    auto out = rpow_cpu::run_rpow_cpu(n, inp, arena.data(), arena.size(), nullptr);
    if (n) {
      std::memcpy(s_p53, out.s_p53, n * sizeof(double));
      std::memcpy(f_p53, out.f_p53, n * sizeof(double));
      std::memcpy(s_pm32, out.s_pm32, n * sizeof(double));
      std::memcpy(f_pm32, out.f_pm32, n * sizeof(double));
      std::memcpy(s_p74, out.s_p74, n * sizeof(double));
      std::memcpy(f_p74, out.f_p74, n * sizeof(double));
      std::memcpy(s_pm56, out.s_pm56, n * sizeof(double));
      std::memcpy(f_pm56, out.f_pm56, n * sizeof(double));
      std::memcpy(s_p25, out.s_p25, n * sizeof(double));
      std::memcpy(f_p25, out.f_p25, n * sizeof(double));
    }
    return 0;
  } catch (const std::runtime_error&) {
    return 2;
  } catch (...) {
    return 1;
  }
}
"""
    )
    so_path = tmp_path / "rpow_driver.so"
    _compile_shared(driver, so_path, cuda=False)
    lib = ctypes.CDLL(str(so_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_rpow.argtypes = (ctypes.c_size_t,) + (dp,) * 12
    lib.run_rpow.restype = ctypes.c_int

    n = 19
    x_v = np.linspace(0.05, 7.5, n, dtype=np.float64)
    y_v = np.linspace(-2.0, 3.0, n, dtype=np.float64)
    bufs = [np.empty(n, dtype=np.float64) for _ in range(10)]
    rc = lib.run_rpow(
        n,
        x_v.ctypes.data_as(dp),
        y_v.ctypes.data_as(dp),
        *(b.ctypes.data_as(dp) for b in bufs),
    )
    assert rc == 0
    for idx, (_, exp) in enumerate(exponents):
        ref = np.power(x_v, float(exp))
        np.testing.assert_allclose(bufs[2 * idx], ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(bufs[2 * idx + 1], ref + y_v, rtol=1e-13, atol=1e-13)

    # Non-positive base must still raise std::runtime_error cleanly.
    x_bad = x_v.copy()
    x_bad[7] = 0.0
    rc_bad = lib.run_rpow(
        n,
        x_bad.ctypes.data_as(dp),
        y_v.ctypes.data_as(dp),
        *(b.ctypes.data_as(dp) for b in bufs),
    )
    assert rc_bad == 2

    cu_smoke = tmp_path / "rpow_smoke.cu"
    cu_smoke.write_text(
        '#include "rpow_cuda.cuh"\n'
        "void smoke_rpow(cublasHandle_t h, double* arena, std::size_t n) {\n"
        "  rpow_cuda::rpow_Inputs inp{};\n"
        "  (void)rpow_cuda::run_rpow_cuda(19, inp, arena, n, h);\n"
        "}\n"
    )
    _compile_shared(cu_smoke, tmp_path / "rpow_smoke.so", cuda=True)


def test_runtime_aot_gemm_beta_accum_swap_and_view_alias_parity(
    tmp_path: Path,
) -> None:
    """Verify beta!=0 GEMM-add accumulation (all cases), swapped GEMM, and zero-copy views on CPU and CUDA."""
    from generativeqc_compiler.tensor import reshape, stop_gradient

    sb = IndexSpace("sb", "orbital", 2)
    sm = IndexSpace("sm", "orbital", 3)
    sn = IndexSpace("sn", "orbital", 4)
    sk = IndexSpace("sk", "orbital", 5)
    ib, im, in_, ik = (
        Index("b", sb),
        Index("m", sm),
        Index("n", sn),
        Index("k", sk),
    )
    im2, in2 = Index("m2", sm), Index("n2", sn)
    spec = RuntimeShapeSpec.from_spaces(
        ("db", "dm", "dn", "dk"),
        simple_spaces={"sb": "db", "sm": "dm", "sn": "dn", "sk": "dk"},
    )

    a0 = input_tensor("a0", TensorSpec((im, ik), role="input"))
    b0 = input_tensor("b0", TensorSpec((ik, in_), role="input"))
    a1 = input_tensor("a1", TensorSpec((im, ik), role="input"))
    b1 = input_tensor("b1", TensorSpec((ik, in_), role="input"))
    ba = input_tensor("ba", TensorSpec((ib, im, ik), role="input"))
    bb = input_tensor("bb", TensorSpec((ib, ik, in_), role="input"))
    x = input_tensor("x", TensorSpec((im, in_), role="input"))
    y = input_tensor("y", TensorSpec((im, in_), role="input"))

    # Case A: pure all-GEMM add (beta=0, beta=1)
    all_gemm = add(
        einsum("mk,kn->mn", a0, b0, coefficient=Fraction(1, 2)),
        einsum("mk,kn->mn", a1, b1, coefficient=Fraction(-3, 4)),
    )
    # Case B: mutable computed seed with non-unit coefficient (-3/2) + chained GEMMs
    seed = multiply(x, y)
    stage1 = add(
        seed,
        einsum("mk,kn->mn", a0, b0, coefficient=Fraction(2, 3)),
        coefficients=(Fraction(-3, 2), Fraction(1, 1)),
    )
    chain_out = add(
        stage1,
        einsum("mk,kn->mn", a1, b1, coefficient=Fraction(5, 4)),
    )
    # Case C: non-mutable caller input + GEMMs (plus fused elementwise root + GEMMs)
    res_add = add(
        x,
        einsum("mk,kn->mn", a0, b0),
        einsum("mk,kn->mn", a1, b1),
        coefficients=(Fraction(1, 3), Fraction(1, 1), Fraction(-1, 2)),
    )
    fused_add = add(
        multiply(x, x),
        einsum("mk,kn->mn", a0, b0),
        einsum("mk,kn->mn", a1, b1),
    )
    # Swapped-output 2D and batched 3D direct GEMMs
    swap2 = einsum("mk,kn->nm", a0, b0, coefficient=Fraction(3, 5))
    swap3 = einsum("bmk,bkn->bnm", ba, bb, coefficient=Fraction(-1, 2))
    # Zero-copy views (reshape onto input, stop_gradient onto computed tensor)
    v_in = reshape(x, (im2, in2))
    v_sg = stop_gradient(swap2)

    prog_cpu = prepare_runtime_program(
        Program(
            {
                "all_gemm": all_gemm,
                "chain_out": chain_out,
                "res_add": res_add,
                "fused_add": fused_add,
                "swap2": swap2,
                "swap3": swap3,
                "v_in": v_in,
                "v_sg": v_sg,
            }
        ),
        backend="cpu",
    )
    prog_cuda = prepare_runtime_program(
        Program(
            {
                "all_gemm": all_gemm,
                "chain_out": chain_out,
                "res_add": res_add,
                "fused_add": fused_add,
                "swap2": swap2,
                "swap3": swap3,
                "v_in": v_in,
                "v_sg": v_sg,
            }
        ),
        backend="cuda",
    )

    cpu_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("gacc", prog_cpu),), spec, namespace="gacc_cpu"
    )
    cuda_hdr = emit_runtime_aot_cuda(
        (RuntimeAotFunction("gacc", prog_cuda),), spec, namespace="gacc_cuda"
    )
    (tmp_path / "gacc_cpu.hpp").write_text(cpu_hdr)
    (tmp_path / "gacc_cuda.cuh").write_text(cuda_hdr)

    driver = tmp_path / "gacc_driver.cpp"
    driver.write_text(
        r"""
#include "gacc_cpu.hpp"
#include <cstring>
#include <vector>

extern "C" int run_gacc(
    std::size_t db, std::size_t dm, std::size_t dn, std::size_t dk,
    const double* a0, const double* a1, const double* b0, const double* b1,
    const double* ba, const double* bb, const double* x, const double* y,
    double* all_gemm, double* chain_out, double* res_add, double* fused_add,
    double* swap2, double* swap3, double* v_in, double* v_sg) {
  try {
    gacc_cpu::gacc_Inputs inp{a0, a1, b0, b1, ba, bb, x, y};
    const std::size_t req = gacc_cpu::gacc_arena_elements(db, dm, dn, dk);
    std::vector<double> arena(req);
    auto out = gacc_cpu::run_gacc_cpu(db, dm, dn, dk, inp, arena.data(), arena.size());
    const std::size_t mn = dm * dn, bmn = db * mn;
    if (mn) {
      std::memcpy(all_gemm, out.all_gemm, mn * sizeof(double));
      std::memcpy(chain_out, out.chain_out, mn * sizeof(double));
      std::memcpy(res_add, out.res_add, mn * sizeof(double));
      std::memcpy(fused_add, out.fused_add, mn * sizeof(double));
      std::memcpy(swap2, out.swap2, mn * sizeof(double));
      std::memcpy(v_in, out.v_in, mn * sizeof(double));
      std::memcpy(v_sg, out.v_sg, mn * sizeof(double));
    }
    if (bmn) std::memcpy(swap3, out.swap3, bmn * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
"""
    )
    so_path = tmp_path / "gacc_driver.so"
    _compile_shared(driver, so_path, cuda=False)
    lib = ctypes.CDLL(str(so_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_gacc.argtypes = (ctypes.c_size_t,) * 4 + (dp,) * 16
    lib.run_gacc.restype = ctypes.c_int

    rng = np.random.default_rng(20261227)
    # Includes k == 0 zero-extent GEMM accumulation (beta = 0, beta = -1.5, beta = 1)!
    cases = ((3, 7, 11, 5), (2, 5, 6, 0), (1, 1, 1, 1))
    for db, dm, dn, dk in cases:
        a0_v = np.ascontiguousarray(rng.standard_normal((dm, dk)))
        b0_v = np.ascontiguousarray(rng.standard_normal((dk, dn)))
        a1_v = np.ascontiguousarray(rng.standard_normal((dm, dk)))
        b1_v = np.ascontiguousarray(rng.standard_normal((dk, dn)))
        ba_v = np.ascontiguousarray(rng.standard_normal((db, dm, dk)))
        bb_v = np.ascontiguousarray(rng.standard_normal((db, dk, dn)))
        x_v = np.ascontiguousarray(rng.standard_normal((dm, dn)))
        y_v = np.ascontiguousarray(rng.standard_normal((dm, dn)))

        outs = [
            np.empty((dm, dn), dtype=np.float64),
            np.empty((dm, dn), dtype=np.float64),
            np.empty((dm, dn), dtype=np.float64),
            np.empty((dm, dn), dtype=np.float64),
            np.empty((dn, dm), dtype=np.float64),
            np.empty((db, dn, dm), dtype=np.float64),
            np.empty((dm, dn), dtype=np.float64),
            np.empty((dn, dm), dtype=np.float64),
        ]
        rc = lib.run_gacc(
            db,
            dm,
            dn,
            dk,
            a0_v.ctypes.data_as(dp),
            a1_v.ctypes.data_as(dp),
            b0_v.ctypes.data_as(dp),
            b1_v.ctypes.data_as(dp),
            ba_v.ctypes.data_as(dp),
            bb_v.ctypes.data_as(dp),
            x_v.ctypes.data_as(dp),
            y_v.ctypes.data_as(dp),
            *(o.ctypes.data_as(dp) for o in outs),
        )
        assert rc == 0
        g0 = a0_v @ b0_v
        g1 = a1_v @ b1_v
        np.testing.assert_allclose(
            outs[0], 0.5 * g0 - 0.75 * g1, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            outs[1],
            -1.5 * (x_v * y_v) + (2.0 / 3.0) * g0 + 1.25 * g1,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            outs[2], (1.0 / 3.0) * x_v + g0 - 0.5 * g1, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(outs[3], x_v * x_v + g0 + g1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(outs[4], 0.6 * g0.T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            outs[5],
            -0.5 * np.einsum("bmk,bkn->bnm", ba_v, bb_v),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_array_equal(outs[6], x_v)
        np.testing.assert_array_equal(outs[7], outs[4])

    cu_driver = tmp_path / "gacc_cuda_driver.cu"
    cu_driver.write_text(
        r"""
#include "gacc_cuda.cuh"
#include <cuda_runtime.h>

extern "C" int run_gacc_gpu(
    std::size_t db, std::size_t dm, std::size_t dn, std::size_t dk,
    const double* a0, const double* a1, const double* b0, const double* b1,
    const double* ba, const double* bb, const double* x, const double* y,
    double* all_gemm, double* chain_out, double* res_add, double* fused_add,
    double* swap2, double* swap3, double* v_in, double* v_sg) {
  auto alloc_copy = [](const double* h, std::size_t n) -> double* {
    double* dev = nullptr;
    if (n == 0) return nullptr;
    if (cudaMalloc(&dev, n * sizeof(double)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(dev, h, n * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(dev);
      return nullptr;
    }
    return dev;
  };
  const std::size_t mn = dm * dn, mk = dm * dk, kn = dk * dn, bmn = db * mn;
  double *da0 = alloc_copy(a0, mk), *da1 = alloc_copy(a1, mk),
         *db0 = alloc_copy(b0, kn), *db1 = alloc_copy(b1, kn),
         *dba = alloc_copy(ba, db * mk), *dbb = alloc_copy(bb, db * kn),
         *dx = alloc_copy(x, mn), *dy = alloc_copy(y, mn);
  double* darena = nullptr;
  cublasHandle_t handle = nullptr;
  int rc = 0;
  try {
    const std::size_t req = gacc_cuda::gacc_arena_elements(db, dm, dn, dk);
    if (req && cudaMalloc(&darena, req * sizeof(double)) != cudaSuccess) rc = 2;
    if (!rc && cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) rc = 3;
    if (!rc) {
      gacc_cuda::gacc_Inputs inp{da0, da1, db0, db1, dba, dbb, dx, dy};
      auto out = gacc_cuda::run_gacc_cuda(db, dm, dn, dk, inp, darena, req, handle);
      if (cudaDeviceSynchronize() != cudaSuccess) rc = 4;
      auto d2h = [&](double* dst, const double* src, std::size_t n) {
        if (!rc && n && cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) rc = 5;
      };
      d2h(all_gemm, out.all_gemm, mn);
      d2h(chain_out, out.chain_out, mn);
      d2h(res_add, out.res_add, mn);
      d2h(fused_add, out.fused_add, mn);
      d2h(swap2, out.swap2, mn);
      d2h(swap3, out.swap3, bmn);
      d2h(v_in, out.v_in, mn);
      d2h(v_sg, out.v_sg, mn);
    }
  } catch (...) {
    rc = 6;
  }
  if (handle) cublasDestroy(handle);
  cudaFree(darena);
  cudaFree(da0); cudaFree(da1); cudaFree(db0); cudaFree(db1);
  cudaFree(dba); cudaFree(dbb); cudaFree(dx); cudaFree(dy);
  return rc;
}
"""
    )
    run_gpu = os.environ.get("GENERATIVEQC_TEST_CUDA") == "1"
    cu_so = tmp_path / "gacc_cuda_driver.so"
    _compile_shared(cu_driver, cu_so, cuda=True, link_cuda=run_gpu)
    if run_gpu:
        cu_lib = ctypes.CDLL(str(cu_so))
        cu_lib.run_gacc_gpu.argtypes = (ctypes.c_size_t,) * 4 + (dp,) * 16
        cu_lib.run_gacc_gpu.restype = ctypes.c_int
        for db, dm, dn, dk in cases:
            a0_v = np.ascontiguousarray(rng.standard_normal((dm, dk)))
            b0_v = np.ascontiguousarray(rng.standard_normal((dk, dn)))
            a1_v = np.ascontiguousarray(rng.standard_normal((dm, dk)))
            b1_v = np.ascontiguousarray(rng.standard_normal((dk, dn)))
            ba_v = np.ascontiguousarray(rng.standard_normal((db, dm, dk)))
            bb_v = np.ascontiguousarray(rng.standard_normal((db, dk, dn)))
            x_v = np.ascontiguousarray(rng.standard_normal((dm, dn)))
            y_v = np.ascontiguousarray(rng.standard_normal((dm, dn)))
            outs = [
                np.empty((dm, dn), dtype=np.float64),
                np.empty((dm, dn), dtype=np.float64),
                np.empty((dm, dn), dtype=np.float64),
                np.empty((dm, dn), dtype=np.float64),
                np.empty((dn, dm), dtype=np.float64),
                np.empty((db, dn, dm), dtype=np.float64),
                np.empty((dm, dn), dtype=np.float64),
                np.empty((dn, dm), dtype=np.float64),
            ]
            rc = cu_lib.run_gacc_gpu(
                db,
                dm,
                dn,
                dk,
                a0_v.ctypes.data_as(dp),
                a1_v.ctypes.data_as(dp),
                b0_v.ctypes.data_as(dp),
                b1_v.ctypes.data_as(dp),
                ba_v.ctypes.data_as(dp),
                bb_v.ctypes.data_as(dp),
                x_v.ctypes.data_as(dp),
                y_v.ctypes.data_as(dp),
                *(o.ctypes.data_as(dp) for o in outs),
            )
            assert rc == 0
            g0 = a0_v @ b0_v
            g1 = a1_v @ b1_v
            np.testing.assert_allclose(
                outs[0], 0.5 * g0 - 0.75 * g1, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                outs[1],
                -1.5 * (x_v * y_v) + (2.0 / 3.0) * g0 + 1.25 * g1,
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                outs[2], (1.0 / 3.0) * x_v + g0 - 0.5 * g1, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                outs[3], x_v * x_v + g0 + g1, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(outs[4], 0.6 * g0.T, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                outs[5],
                -0.5 * np.einsum("bmk,bkn->bnm", ba_v, bb_v),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_array_equal(outs[6], x_v)
            np.testing.assert_array_equal(outs[7], outs[4])
