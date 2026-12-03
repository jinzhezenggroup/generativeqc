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
