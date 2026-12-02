"""Compiled CPU execution and CUDA compile tests for generalized runtime-shape TensorIR AOT."""

from __future__ import annotations

import ctypes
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


def _compile_shared(source_path: Path, lib_path: Path, *, cuda: bool = False) -> None:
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
