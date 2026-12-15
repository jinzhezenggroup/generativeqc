"""Executable tests for ragged/block-sparse domain IR, runtime segments, and grouped_einsum."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.dft.indexed_layout import AoGridBlockLayout
from generativeqc_compiler.tensor import (
    BlockSparseSpec,
    Index,
    IndexSpace,
    Program,
    RaggedAxisSpec,
    TensorSpec,
    add,
    analyze_complexity,
    block_sparse_from_ao_grid_layout,
    block_sparse_from_screened_pairs,
    csr_offsets_from_sorted_groups,
    dot_test,
    einsum,
    execute,
    grouped_einsum,
    input_tensor,
    linearize,
    ragged_axis_from_segment_sizes,
    runtime_segment_broadcast,
    runtime_segment_sum,
    transpose_program,
)
from generativeqc_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    for candidate in (
        Path("/usr/local/cuda/bin/nvcc"),
        Path("/usr/local/cuda-12.4/bin/nvcc"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _compile_cpp_shared(source_path: Path, lib_path: Path) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    launcher = resolve_compiler_cache()
    obj_path = source_path.with_suffix(".o")
    res = run_cached_compiler(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-c",
            str(source_path),
            "-o",
            str(obj_path),
        ],
        300.0,
        label="domain ir cpu compile",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "C++ compile failed")
    link = run_cached_compiler(
        [compiler, "-shared", str(obj_path), "-o", str(lib_path)],
        300.0,
        label="domain ir cpu link",
        launcher=launcher,
    )
    if link.returncode or link.timed_out:
        raise RuntimeError(link.stderr or link.stdout or "C++ link failed")


def _build_ragged_program(
    n_elems: int, n_groups: int, m: int, k: int, n: int
) -> Program:
    """Exercise grouped_einsum, runtime_segment_sum, and runtime_segment_broadcast together."""
    elem_sp = IndexSpace("elems", "orbital", n_elems)
    grp_sp = IndexSpace("groups", "orbital", n_groups)
    off_sp = IndexSpace("offsets_sp", "auxiliary", n_groups + 1)
    m_sp = IndexSpace("m_sp", "orbital", m)
    k_sp = IndexSpace("k_sp", "orbital", k)
    n_sp = IndexSpace("n_sp", "orbital", n)

    e = Index("e", elem_sp)
    g = Index("g", grp_sp)
    o = Index("o", off_sp)
    im = Index("m", m_sp)
    ik = Index("k", k_sp)
    in_ = Index("n", n_sp)

    lhs = input_tensor(
        "lhs", TensorSpec((e, im, ik), role="input", differentiable=True)
    )
    rhs = input_tensor(
        "rhs", TensorSpec((e, ik, in_), role="input", differentiable=True)
    )
    weights = input_tensor(
        "weights", TensorSpec((g, im), role="input", differentiable=True)
    )
    offsets = input_tensor(
        "offsets", TensorSpec((o,), dtype="int64", role="input", differentiable=False)
    )

    # Broadcast per-group weights to ragged elements, modulate lhs, contract per group,
    # and add a direct runtime_segment_sum residual!
    w_elem = runtime_segment_broadcast(weights, offsets, 0, e)
    mod_lhs = einsum("emk,em->emk", lhs, w_elem)
    contracted = grouped_einsum(
        "mk,kn->mn", mod_lhs, rhs, offsets, g, coefficient=Fraction(1, 2)
    )
    seg_lhs = runtime_segment_sum(lhs, offsets, 0, g)
    # Combine contracted (g, m, n) and seg_lhs (g, m, k) into a scalar energy
    e_main = einsum("gmn,gmn->", contracted, contracted)
    e_seg = einsum("gmk,gmk->", seg_lhs, seg_lhs)
    energy = add(e_main, e_seg)
    return Program({"contracted": contracted, "seg_lhs": seg_lhs, "energy": energy})


def _ragged_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("n_elems", "n_groups", "dm", "dk", "dn"),
        derived=(("n_groups_p1", "checked_add(n_groups, 1)"),),
        simple_spaces={
            "elems": "n_elems",
            "groups": "n_groups",
            "offsets_sp": "n_groups_p1",
            "m_sp": "dm",
            "k_sp": "dk",
            "n_sp": "dn",
        },
    )


def test_domain_ir_specs_and_canonical_adapters() -> None:
    # 1) DLPNO-style ragged pair domains
    ragged, offsets = ragged_axis_from_segment_sizes("pno_pairs", (3, 0, 5, 2))
    assert isinstance(ragged, RaggedAxisSpec)
    assert ragged.segment_count == 4
    assert ragged.total_elements == 10
    assert ragged.min_segment_extent == 0
    assert ragged.max_segment_extent == 5
    assert ragged.offsets_length == 5
    assert offsets == (0, 3, 3, 8, 10)
    assert ragged.average_segment_extent == pytest.approx(2.5)
    assert csr_offsets_from_sorted_groups((0, 0, 0, 2, 2, 2, 2, 2, 3, 3), 4) == offsets
    with pytest.raises(ValueError, match="non-decreasing"):
        csr_offsets_from_sorted_groups((1, 0), 2)

    # 2) DFT AoGridBlockLayout adapter
    layout = AoGridBlockLayout(
        nao=64,
        nactive=16,
        npoint=128,
        derivative_order=1,
        basis_identity="def2-svp",
        indexed=True,
        map_derivative_order=1,
    )
    bs_dft = block_sparse_from_ao_grid_layout(layout)
    assert isinstance(bs_dft, BlockSparseSpec)
    assert bs_dft.active_blocks == 128 * 16
    assert bs_dft.density == pytest.approx(16 / 64)

    # 3) Screened shell-pair adapter
    bs_pairs = block_sparse_from_screened_pairs(
        "schwarz_df",
        8,
        [(0, 0), (0, 1), (2, 5), (7, 7)],
        block_extent=3,
        symmetric=True,
    )
    assert bs_pairs.active_blocks == 4
    assert bs_pairs.active_elements == 4 * 9
    assert bs_pairs.dense_elements == (8 * 9 // 2) * 9
    with pytest.raises(ValueError, match="duplicate"):
        block_sparse_from_screened_pairs("dup", 4, [(1, 2), (2, 1)], symmetric=True)


def test_ragged_primitives_interpreter_ad_dot_test_and_complexity() -> None:
    # Include an empty segment [2, 2) and an unused tail element [7, 8)!
    prog = _build_ragged_program(n_elems=8, n_groups=4, m=3, k=2, n=4)
    rng = np.random.default_rng(77)
    inputs = {
        "lhs": rng.normal(size=(8, 3, 2)),
        "rhs": rng.normal(size=(8, 2, 4)),
        "weights": rng.normal(size=(4, 3)),
        "offsets": np.array([0, 2, 2, 5, 7], dtype=np.int64),
    }
    res = execute(prog, inputs).outputs

    # Independent manual reference check
    ref_contracted = np.zeros((4, 3, 4), dtype=np.float64)
    ref_seg = np.zeros((4, 3, 2), dtype=np.float64)
    for g, (s0, s1) in enumerate([(0, 2), (2, 2), (2, 5), (5, 7)]):
        for e in range(s0, s1):
            mod = inputs["lhs"][e] * inputs["weights"][g][:, None]
            ref_contracted[g] += 0.5 * (mod @ inputs["rhs"][e])
            ref_seg[g] += inputs["lhs"][e]
    np.testing.assert_allclose(
        res["contracted"], ref_contracted, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(res["seg_lhs"], ref_seg, rtol=1e-13, atol=1e-13)

    # Exact JVP/VJP dot_test + symbolic linearize & transpose_program parity!
    tangents = {
        "lhs": rng.normal(size=(8, 3, 2)),
        "rhs": rng.normal(size=(8, 2, 4)),
        "weights": rng.normal(size=(4, 3)),
    }
    cotangents = {"energy": np.array(1.0)}
    dt = dot_test(prog, inputs, tangents, cotangents)
    assert dt.passed, f"dot_test failed: {dt}"

    jvp_prog = linearize(prog, ("lhs", "rhs", "weights")).program
    vjp_prog = transpose_program(prog, ("energy",)).program
    jvp_out = execute(
        jvp_prog,
        {
            **inputs,
            "d_lhs": tangents["lhs"],
            "d_rhs": tangents["rhs"],
            "d_weights": tangents["weights"],
        },
    ).outputs
    vjp_out = execute(vjp_prog, {**inputs, "bar_energy": np.array(1.0)}).outputs

    # Verify symbolic JVP inner product == symbolic VJP inner product to machine precision!
    lhs_ip = float(jvp_out["d_energy"])
    rhs_ip = float(
        np.sum(vjp_out["bar_lhs"] * tangents["lhs"])
        + np.sum(vjp_out["bar_rhs"] * tangents["rhs"])
        + np.sum(vjp_out["bar_weights"] * tangents["weights"])
    )
    assert abs(lhs_ip - rhs_ip) < 1e-12

    # Complexity report must succeed and include concrete work for grouped_einsum
    report = analyze_complexity(prog)
    assert report.max_work_degree >= 1

    # Fail-closed on non-monotonic or out-of-bounds offsets
    for bad in ([0, 3, 2, 5, 7], [-1, 2, 2, 5, 7], [0, 2, 2, 5, 9]):
        with pytest.raises(ValueError, match="invalid offset"):
            execute(prog, {**inputs, "offsets": np.array(bad, dtype=np.int64)})


def test_ragged_primitives_compiled_cpu_aot_and_vjp_dynamic_shapes(
    tmp_path: Path,
) -> None:
    rep = (4, 2, 2, 2, 2)
    primal = _build_ragged_program(*rep)
    vjp = transpose_program(primal, ("energy",)).program
    spec = _ragged_shape_spec()

    hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction(
                "rag_primal", prepare_runtime_program(primal, backend="cpu")
            ),
            RuntimeAotFunction("rag_vjp", prepare_runtime_program(vjp, backend="cpu")),
        ),
        spec,
        namespace="rag_cpu",
    )
    assert "const std::int64_t* offsets" in hdr
    (tmp_path / "rag_cpu.hpp").write_text(hdr, encoding="utf-8")
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        r"""
#include "rag_cpu.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int run_rag(
    std::size_t n_elems, std::size_t n_groups, std::size_t dm, std::size_t dk, std::size_t dn,
    const double* lhs, const double* rhs, const double* weights, const std::int64_t* offsets,
    double* contracted_out, double* seg_out, double* energy_out,
    double* bar_lhs, double* bar_rhs, double* bar_weights) {
  try {
    const std::size_t p_req = rag_cpu::rag_primal_arena_elements(n_elems, n_groups, dm, dk, dn);
    std::vector<double> p_arena(p_req);
    rag_cpu::rag_primal_Inputs pin{lhs, offsets, rhs, weights};
    auto pout = rag_cpu::run_rag_primal_cpu(n_elems, n_groups, dm, dk, dn, pin, p_arena.data(), p_arena.size());
    std::memcpy(contracted_out, pout.contracted, n_groups * dm * dn * sizeof(double));
    std::memcpy(seg_out, pout.seg_lhs, n_groups * dm * dk * sizeof(double));
    *energy_out = pout.energy[0];

    const double seed = 1.0;
    const std::size_t v_req = rag_cpu::rag_vjp_arena_elements(n_elems, n_groups, dm, dk, dn);
    std::vector<double> v_arena(v_req);
    rag_cpu::rag_vjp_Inputs vin{&seed, lhs, offsets, rhs, weights};
    auto vout = rag_cpu::run_rag_vjp_cpu(n_elems, n_groups, dm, dk, dn, vin, v_arena.data(), v_arena.size());
    std::memcpy(bar_lhs, vout.bar_lhs, n_elems * dm * dk * sizeof(double));
    std::memcpy(bar_rhs, vout.bar_rhs, n_elems * dk * dn * sizeof(double));
    std::memcpy(bar_weights, vout.bar_weights, n_groups * dm * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
""",
        encoding="utf-8",
    )
    lib_path = tmp_path / "librag.so"
    _compile_cpp_shared(harness, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int64)
    lib.run_rag.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        dp,
        dp,
        ip,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
    ]
    lib.run_rag.restype = ctypes.c_int

    # Run at DIFFERENT runtime dimensions (10 elems, 5 groups including empty + unused tail)!
    rng = np.random.default_rng(999)
    n_elems, n_groups, dm, dk, dn = 10, 5, 3, 4, 2
    lhs = np.ascontiguousarray(rng.normal(size=(n_elems, dm, dk)), dtype=np.float64)
    rhs = np.ascontiguousarray(rng.normal(size=(n_elems, dk, dn)), dtype=np.float64)
    weights = np.ascontiguousarray(rng.normal(size=(n_groups, dm)), dtype=np.float64)
    offsets = np.ascontiguousarray(np.array([0, 3, 3, 6, 8, 9], dtype=np.int64))

    c_out = np.zeros((n_groups, dm, dn), dtype=np.float64)
    s_out = np.zeros((n_groups, dm, dk), dtype=np.float64)
    e_out = np.zeros((1,), dtype=np.float64)
    bl = np.zeros_like(lhs)
    br = np.zeros_like(rhs)
    bw = np.zeros_like(weights)

    rc = lib.run_rag(
        n_elems,
        n_groups,
        dm,
        dk,
        dn,
        lhs.ctypes.data_as(dp),
        rhs.ctypes.data_as(dp),
        weights.ctypes.data_as(dp),
        offsets.ctypes.data_as(ip),
        c_out.ctypes.data_as(dp),
        s_out.ctypes.data_as(dp),
        e_out.ctypes.data_as(dp),
        bl.ctypes.data_as(dp),
        br.ctypes.data_as(dp),
        bw.ctypes.data_as(dp),
    )
    assert rc == 0

    ref_primal = _build_ragged_program(n_elems, n_groups, dm, dk, dn)
    ref_vjp = transpose_program(ref_primal, ("energy",)).program
    feed = {"lhs": lhs, "rhs": rhs, "weights": weights, "offsets": offsets}
    rp = execute(ref_primal, feed).outputs
    rv = execute(ref_vjp, {**feed, "bar_energy": np.array(1.0)}).outputs

    np.testing.assert_allclose(c_out, rp["contracted"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_out, rp["seg_lhs"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e_out[0], float(rp["energy"]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bl, rv["bar_lhs"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(br, rv["bar_rhs"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bw, rv["bar_weights"], rtol=1e-12, atol=1e-12)

    # Invalid offsets fail closed at runtime in compiled C++!
    bad_offsets = np.ascontiguousarray(np.array([0, 4, 2, 6, 8, 9], dtype=np.int64))
    assert (
        lib.run_rag(
            n_elems,
            n_groups,
            dm,
            dk,
            dn,
            lhs.ctypes.data_as(dp),
            rhs.ctypes.data_as(dp),
            weights.ctypes.data_as(dp),
            bad_offsets.ctypes.data_as(ip),
            c_out.ctypes.data_as(dp),
            s_out.ctypes.data_as(dp),
            e_out.ctypes.data_as(dp),
            bl.ctypes.data_as(dp),
            br.ctypes.data_as(dp),
            bw.ctypes.data_as(dp),
        )
        == 1
    )


def test_ragged_primitives_cuda_aot_compiles_and_runs_on_gpu(tmp_path: Path) -> None:
    rep = (4, 2, 2, 2, 2)
    primal = _build_ragged_program(*rep)
    vjp = transpose_program(primal, ("energy",)).program
    spec = _ragged_shape_spec()

    cu_hdr = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "rag_primal", prepare_runtime_program(primal, backend="cuda")
            ),
            RuntimeAotFunction("rag_vjp", prepare_runtime_program(vjp, backend="cuda")),
        ),
        spec,
        namespace="rag_cuda",
    )
    assert "AOT CUDA grouped_einsum" in cu_hdr
    assert "AOT CUDA runtime_segment_sum" in cu_hdr
    assert "AOT CUDA runtime_segment_broadcast" in cu_hdr

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc unavailable")
    assert nvcc is not None
    launcher = resolve_compiler_cache()

    (tmp_path / "rag_cuda.cuh").write_text(cu_hdr, encoding="utf-8")
    runner = tmp_path / "rag_gpu_runner.cu"
    runner.write_text(
        r"""
#include "rag_cuda.cuh"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

int main() {
  const std::size_t n_elems = 7, n_groups = 3, dm = 2, dk = 3, dn = 2;
  std::vector<double> hlhs(n_elems * dm * dk), hrhs(n_elems * dk * dn), hw(n_groups * dm);
  for (std::size_t i = 0; i < hlhs.size(); ++i) hlhs[i] = 0.1 * static_cast<double>(i + 1);
  for (std::size_t i = 0; i < hrhs.size(); ++i) hrhs[i] = 0.05 * static_cast<double>(i + 2);
  for (std::size_t i = 0; i < hw.size(); ++i) hw[i] = 0.2 * static_cast<double>(i + 1);
  std::vector<std::int64_t> hoff{0, 2, 2, 6};
  double hseed = 1.0;

  double *dlhs = nullptr, *drhs = nullptr, *dw = nullptr, *dseed = nullptr;
  std::int64_t *doff = nullptr;
  cudaMalloc(&dlhs, hlhs.size() * sizeof(double));
  cudaMalloc(&drhs, hrhs.size() * sizeof(double));
  cudaMalloc(&dw, hw.size() * sizeof(double));
  cudaMalloc(&doff, hoff.size() * sizeof(std::int64_t));
  cudaMalloc(&dseed, sizeof(double));
  cudaMemcpy(dlhs, hlhs.data(), hlhs.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(drhs, hrhs.data(), hrhs.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dw, hw.data(), hw.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(doff, hoff.data(), hoff.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice);
  cudaMemcpy(dseed, &hseed, sizeof(double), cudaMemcpyHostToDevice);

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);

  const std::size_t p_req = rag_cuda::rag_primal_arena_elements(n_elems, n_groups, dm, dk, dn);
  const std::size_t v_req = rag_cuda::rag_vjp_arena_elements(n_elems, n_groups, dm, dk, dn);
  double *dp_arena = nullptr, *dv_arena = nullptr;
  cudaMalloc(&dp_arena, p_req * sizeof(double));
  cudaMalloc(&dv_arena, v_req * sizeof(double));

  rag_cuda::rag_primal_Inputs pin{dlhs, doff, drhs, dw};
  auto pout = rag_cuda::run_rag_primal_cuda(n_elems, n_groups, dm, dk, dn, pin, dp_arena, p_req, handle, nullptr);
  rag_cuda::rag_vjp_Inputs vin{dseed, dlhs, doff, drhs, dw};
  auto vout = rag_cuda::run_rag_vjp_cuda(n_elems, n_groups, dm, dk, dn, vin, dv_arena, v_req, handle, nullptr);
  cudaDeviceSynchronize();

  double he = 0.0;
  cudaMemcpy(&he, pout.energy, sizeof(double), cudaMemcpyDeviceToHost);
  std::vector<double> hbw(hw.size());
  cudaMemcpy(hbw.data(), vout.bar_weights, hw.size() * sizeof(double), cudaMemcpyDeviceToHost);
  std::printf("energy=%.12f bar_w0=%.12f\n", he, hbw[0]);

  cublasDestroy(handle);
  cudaFree(dlhs); cudaFree(drhs); cudaFree(dw); cudaFree(doff); cudaFree(dseed);
  cudaFree(dp_arena); cudaFree(dv_arena);
  return std::isfinite(he) ? 0 : 1;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "rag_gpu_runner"
    res = run_cached_compiler(
        [
            nvcc,
            "-std=c++17",
            "-O2",
            "-arch=sm_89",
            str(runner),
            "-lcublas",
            "-o",
            str(exe),
        ],
        300.0,
        label="domain ir cuda compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout

    if os.environ.get("GENERATIVEQC_CUDA_TEST") == "1" or os.environ.get(
        "SLURM_JOB_ID"
    ):
        run_res = subprocess.run(
            [str(exe)], check=False, capture_output=True, text=True, timeout=60
        )
        assert run_res.returncode == 0, run_res.stderr or run_res.stdout
        assert "energy=" in run_res.stdout


def _build_all_transposes_and_segment_program() -> tuple[Program, RuntimeShapeSpec]:
    """Program exercising all 4 GEMM grouped_einsum transposes plus 1D and wide segment ops."""
    s_e = IndexSpace("elems", "pair", 4)
    s_g = IndexSpace("groups", "atom", 2)
    s_m = IndexSpace("m_dim", "orbital", 3)
    s_k = IndexSpace("k_dim", "orbital", 3)
    s_n = IndexSpace("n_dim", "orbital", 3)
    s_o = IndexSpace("outer_dim", "atom", 2)
    s_w = IndexSpace("wide_dim", "orbital", 4)

    e = Index("e", s_e)
    g = Index("g", s_g)
    m = Index("m", s_m)
    k = Index("k", s_k)
    n = Index("n", s_n)
    o = Index("o", s_o)
    w = Index("w", s_w)

    offsets = input_tensor(
        "offsets",
        TensorSpec(
            (Index("gp", IndexSpace("groups_p1", "auxiliary", 3)),),
            dtype="int64",
            role="input",
        ),
    )
    a_mk = input_tensor("a_mk", TensorSpec((e, m, k), role="input"))
    a_km = input_tensor("a_km", TensorSpec((e, k, m), role="input"))
    b_kn = input_tensor("b_kn", TensorSpec((e, k, n), role="input"))
    b_nk = input_tensor("b_nk", TensorSpec((e, n, k), role="input"))
    vec_oe = input_tensor("vec_oe", TensorSpec((o, e), role="input"))
    wide_ew = input_tensor("wide_ew", TensorSpec((e, w), role="input"))
    wide_gw = input_tensor("wide_gw", TensorSpec((g, w), role="input"))

    c_nn = grouped_einsum(
        "mk,kn->mn", a_mk, b_kn, offsets, g, coefficient=Fraction(3, 2)
    )
    c_nt = grouped_einsum(
        "mk,nk->mn", a_mk, b_nk, offsets, g, coefficient=Fraction(-1, 2)
    )
    c_tn = grouped_einsum(
        "km,kn->mn", a_km, b_kn, offsets, g, coefficient=Fraction(1, 4)
    )
    c_tt = grouped_einsum(
        "km,nk->mn", a_km, b_nk, offsets, g, coefficient=Fraction(2, 1)
    )
    seg_1d = runtime_segment_sum(vec_oe, offsets, 1, g)
    seg_wide = runtime_segment_sum(wide_ew, offsets, 0, g)
    bcast_wide = runtime_segment_broadcast(wide_gw, offsets, 0, e)

    prog = Program(
        {
            "c_nn": c_nn,
            "c_nt": c_nt,
            "c_tn": c_tn,
            "c_tt": c_tt,
            "seg_1d": seg_1d,
            "seg_wide": seg_wide,
            "bcast_wide": bcast_wide,
        }
    )
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("n_elems", "n_groups", "dm", "dk", "dn", "d_outer", "d_wide"),
        simple_spaces={
            "elems": "n_elems",
            "groups": "n_groups",
            "groups_p1": "n_groups_p1",
            "m_dim": "dm",
            "k_dim": "dk",
            "n_dim": "dn",
            "outer_dim": "d_outer",
            "wide_dim": "d_wide",
        },
        derived=(("n_groups_p1", "n_groups + 1"),),
    )
    return prog, spec


def test_tiled_grouped_einsum_all_transposes_and_segment_ops_cpu_and_gpu(
    tmp_path: Path,
) -> None:
    """Verify non-tile-multiple shapes (19x23x17), all 4 GEMM transposes, warp 1D and 2D block segment ops."""
    prog, spec = _build_all_transposes_and_segment_program()
    cpu_hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction(
                "tiled_ops", prepare_runtime_program(prog, backend="cpu")
            ),
        ),
        spec,
        namespace="tiled_cpu",
    )
    cuda_hdr = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "tiled_ops", prepare_runtime_program(prog, backend="cuda")
            ),
        ),
        spec,
        namespace="tiled_gpu",
    )
    assert "aot_gemm(" in cpu_hdr
    assert "AOT CUDA grouped_einsum tiled" in cuda_hdr
    assert "__shfl_down_sync" in cuda_hdr
    assert "_blk<<<aot_grid" in cuda_hdr

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    launcher = resolve_compiler_cache()

    # 1. CPU executable test with non-tile-multiple shapes + HostGemmFn call-count verification
    (tmp_path / "tiled_cpu.hpp").write_text(cpu_hdr, encoding="utf-8")
    cpu_harness = tmp_path / "tiled_cpu_test.cpp"
    cpu_harness.write_text(
        r"""
#include "tiled_cpu.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static std::size_t g_gemm_calls = 0;
static void counting_gemm(bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda,
                          const double* b, std::size_t ldb, double beta,
                          double* c, std::size_t ldc) {
  ++g_gemm_calls;
  tiled_cpu::default_row_major_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

int main() {
  const std::size_t ne = 10, ng = 5, dm = 19, dk = 23, dn = 17, d_o = 3, d_w = 96;
  std::vector<double> a_mk(ne * dm * dk), a_km(ne * dk * dm), b_kn(ne * dk * dn), b_nk(ne * dn * dk);
  std::vector<double> vec_oe(d_o * ne), wide_ew(ne * d_w), wide_gw(ng * d_w);
  for (std::size_t i = 0; i < a_mk.size(); ++i) a_mk[i] = std::sin(0.03 * static_cast<double>(i + 1));
  for (std::size_t i = 0; i < a_km.size(); ++i) a_km[i] = std::cos(0.02 * static_cast<double>(i + 2));
  for (std::size_t i = 0; i < b_kn.size(); ++i) b_kn[i] = std::sin(0.05 * static_cast<double>(i + 3));
  for (std::size_t i = 0; i < b_nk.size(); ++i) b_nk[i] = std::cos(0.07 * static_cast<double>(i + 4));
  for (std::size_t i = 0; i < vec_oe.size(); ++i) vec_oe[i] = 0.25 * static_cast<double>(i + 1);
  for (std::size_t i = 0; i < wide_ew.size(); ++i) wide_ew[i] = std::sin(0.01 * static_cast<double>(i));
  for (std::size_t i = 0; i < wide_gw.size(); ++i) wide_gw[i] = std::cos(0.02 * static_cast<double>(i));
  // Includes an empty segment [3, 3) and an unused tail element [9, 10).
  std::vector<std::int64_t> off{0, 3, 3, 6, 7, 9};

  const std::size_t req = tiled_cpu::tiled_ops_arena_elements(ne, ng, dm, dk, dn, d_o, d_w);
  std::vector<double> arena(req);
  tiled_cpu::tiled_ops_Inputs in{
      a_km.data(), a_mk.data(), b_kn.data(), b_nk.data(),
      off.data(), vec_oe.data(), wide_ew.data(), wide_gw.data()};
  auto out = tiled_cpu::run_tiled_ops_cpu(ne, ng, dm, dk, dn, d_o, d_w, in, arena.data(), arena.size(), &counting_gemm);
  if (g_gemm_calls != 4 * 9) {
    std::fprintf(stderr, "Expected 36 GEMM calls, got %zu\n", g_gemm_calls);
    return 2;
  }

  // Verify against independent direct reference loops.
  double max_err = 0.0;
  for (std::size_t g = 0; g < ng; ++g) {
    for (std::size_t r = 0; r < dm; ++r) {
      for (std::size_t c = 0; c < dn; ++c) {
        double s_nn = 0.0, s_nt = 0.0, s_tn = 0.0, s_tt = 0.0;
        for (std::size_t e = static_cast<std::size_t>(off[g]); e < static_cast<std::size_t>(off[g + 1]); ++e) {
          for (std::size_t p = 0; p < dk; ++p) {
            s_nn += a_mk[(e * dm + r) * dk + p] * b_kn[(e * dk + p) * dn + c];
            s_nt += a_mk[(e * dm + r) * dk + p] * b_nk[(e * dn + c) * dk + p];
            s_tn += a_km[(e * dk + p) * dm + r] * b_kn[(e * dk + p) * dn + c];
            s_tt += a_km[(e * dk + p) * dm + r] * b_nk[(e * dn + c) * dk + p];
          }
        }
        const std::size_t idx = (g * dm + r) * dn + c;
        max_err = std::fmax(max_err, std::fabs(out.c_nn[idx] - 1.5 * s_nn));
        max_err = std::fmax(max_err, std::fabs(out.c_nt[idx] - (-0.5) * s_nt));
        max_err = std::fmax(max_err, std::fabs(out.c_tn[idx] - 0.25 * s_tn));
        max_err = std::fmax(max_err, std::fabs(out.c_tt[idx] - 2.0 * s_tt));
      }
    }
  }
  std::printf("cpu_max_err=%.3e gemm_calls=%zu\n", max_err, g_gemm_calls);
  return max_err < 1e-12 ? 0 : 3;
}
""",
        encoding="utf-8",
    )
    cpu_exe = tmp_path / "tiled_cpu_test"
    c_res = run_cached_compiler(
        [compiler, "-std=c++17", "-O2", str(cpu_harness), "-o", str(cpu_exe)],
        300.0,
        label="tiled grouped_einsum cpu test",
        launcher=launcher,
    )
    assert c_res.returncode == 0 and not c_res.timed_out, c_res.stderr or c_res.stdout
    cpu_run = subprocess.run(
        [str(cpu_exe)], check=False, capture_output=True, text=True, timeout=60
    )
    assert cpu_run.returncode == 0, cpu_run.stderr or cpu_run.stdout
    assert "gemm_calls=36" in cpu_run.stdout

    # 2. CUDA compilation + real GPU execution parity (non-tile-multiple 19x23x17 + long 1D segments + wide inner=96)
    nvcc = _find_nvcc()
    if nvcc is None:
        return
    (tmp_path / "tiled_gpu.cuh").write_text(cuda_hdr, encoding="utf-8")
    gpu_harness = tmp_path / "tiled_gpu_test.cu"
    gpu_harness.write_text(
        r"""
#include "tiled_gpu.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
  const std::size_t ne = 140, ng = 5, dm = 19, dk = 23, dn = 17, d_o = 3, d_w = 96;
  std::vector<double> a_mk(ne * dm * dk), a_km(ne * dk * dm), b_kn(ne * dk * dn), b_nk(ne * dn * dk);
  std::vector<double> vec_oe(d_o * ne), wide_ew(ne * d_w), wide_gw(ng * d_w);
  for (std::size_t i = 0; i < a_mk.size(); ++i) a_mk[i] = std::sin(0.03 * static_cast<double>(i + 1));
  for (std::size_t i = 0; i < a_km.size(); ++i) a_km[i] = std::cos(0.02 * static_cast<double>(i + 2));
  for (std::size_t i = 0; i < b_kn.size(); ++i) b_kn[i] = std::sin(0.05 * static_cast<double>(i + 3));
  for (std::size_t i = 0; i < b_nk.size(); ++i) b_nk[i] = std::cos(0.07 * static_cast<double>(i + 4));
  for (std::size_t i = 0; i < vec_oe.size(); ++i) vec_oe[i] = std::sin(0.11 * static_cast<double>(i + 1));
  for (std::size_t i = 0; i < wide_ew.size(); ++i) wide_ew[i] = std::sin(0.01 * static_cast<double>(i));
  for (std::size_t i = 0; i < wide_gw.size(); ++i) wide_gw[i] = std::cos(0.02 * static_cast<double>(i));
  // Segment lengths: 70 (>32 warp stride!), 0 (empty!), 35, 33, 1 (tail element 139 unused!).
  std::vector<std::int64_t> off{0, 70, 70, 105, 138, 139};

  double *da_mk, *da_km, *db_kn, *db_nk, *dvec, *dwew, *dwgw;
  std::int64_t *doff;
  int *dflag;
  cudaMalloc(&da_mk, a_mk.size() * sizeof(double));
  cudaMalloc(&da_km, a_km.size() * sizeof(double));
  cudaMalloc(&db_kn, b_kn.size() * sizeof(double));
  cudaMalloc(&db_nk, b_nk.size() * sizeof(double));
  cudaMalloc(&dvec, vec_oe.size() * sizeof(double));
  cudaMalloc(&dwew, wide_ew.size() * sizeof(double));
  cudaMalloc(&dwgw, wide_gw.size() * sizeof(double));
  cudaMalloc(&doff, off.size() * sizeof(std::int64_t));
  cudaMalloc(&dflag, sizeof(int));
  cudaMemcpy(da_mk, a_mk.data(), a_mk.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(da_km, a_km.data(), a_km.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(db_kn, b_kn.data(), b_kn.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(db_nk, b_nk.data(), b_nk.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dvec, vec_oe.data(), vec_oe.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dwew, wide_ew.data(), wide_ew.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dwgw, wide_gw.data(), wide_gw.size() * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(doff, off.data(), off.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice);
  cudaMemset(dflag, 0, sizeof(int));

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  const std::size_t req = tiled_gpu::tiled_ops_arena_elements(ne, ng, dm, dk, dn, d_o, d_w);
  double* darena = nullptr;
  cudaMalloc(&darena, req * sizeof(double));
  tiled_gpu::tiled_ops_Inputs in{da_km, da_mk, db_kn, db_nk, doff, dvec, dwew, dwgw};
  auto out = tiled_gpu::run_tiled_ops_cuda(ne, ng, dm, dk, dn, d_o, d_w, in, darena, req, handle, nullptr, dflag);
  cudaDeviceSynchronize();

  std::vector<double> h_nn(ng * dm * dn), h_nt(ng * dm * dn), h_tn(ng * dm * dn), h_tt(ng * dm * dn);
  std::vector<double> h_s1d(d_o * ng), h_sw(ng * d_w), h_bw(ne * d_w);
  int hflag = -1;
  cudaMemcpy(h_nn.data(), out.c_nn, h_nn.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_nt.data(), out.c_nt, h_nt.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_tn.data(), out.c_tn, h_tn.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_tt.data(), out.c_tt, h_tt.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_s1d.data(), out.seg_1d, h_s1d.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sw.data(), out.seg_wide, h_sw.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_bw.data(), out.bcast_wide, h_bw.size() * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost);

  double max_err = 0.0;
  for (std::size_t g = 0; g < ng; ++g) {
    for (std::size_t r = 0; r < dm; ++r) {
      for (std::size_t c = 0; c < dn; ++c) {
        double s_nn = 0.0, s_nt = 0.0, s_tn = 0.0, s_tt = 0.0;
        for (std::size_t e = static_cast<std::size_t>(off[g]); e < static_cast<std::size_t>(off[g + 1]); ++e) {
          for (std::size_t p = 0; p < dk; ++p) {
            s_nn += a_mk[(e * dm + r) * dk + p] * b_kn[(e * dk + p) * dn + c];
            s_nt += a_mk[(e * dm + r) * dk + p] * b_nk[(e * dn + c) * dk + p];
            s_tn += a_km[(e * dk + p) * dm + r] * b_kn[(e * dk + p) * dn + c];
            s_tt += a_km[(e * dk + p) * dm + r] * b_nk[(e * dn + c) * dk + p];
          }
        }
        const std::size_t idx = (g * dm + r) * dn + c;
        max_err = std::fmax(max_err, std::fabs(h_nn[idx] - 1.5 * s_nn));
        max_err = std::fmax(max_err, std::fabs(h_nt[idx] - (-0.5) * s_nt));
        max_err = std::fmax(max_err, std::fabs(h_tn[idx] - 0.25 * s_tn));
        max_err = std::fmax(max_err, std::fabs(h_tt[idx] - 2.0 * s_tt));
      }
    }
    for (std::size_t o = 0; o < d_o; ++o) {
      double s = 0.0;
      for (std::size_t e = static_cast<std::size_t>(off[g]); e < static_cast<std::size_t>(off[g + 1]); ++e) {
        s += vec_oe[o * ne + e];
      }
      max_err = std::fmax(max_err, std::fabs(h_s1d[o * ng + g] - s));
    }
    for (std::size_t w = 0; w < d_w; ++w) {
      double s = 0.0;
      for (std::size_t e = static_cast<std::size_t>(off[g]); e < static_cast<std::size_t>(off[g + 1]); ++e) {
        s += wide_ew[e * d_w + w];
        max_err = std::fmax(max_err, std::fabs(h_bw[e * d_w + w] - wide_gw[g * d_w + w]));
      }
      max_err = std::fmax(max_err, std::fabs(h_sw[g * d_w + w] - s));
    }
  }
  // Tail element 139 must be zeroed by runtime_segment_broadcast!
  for (std::size_t w = 0; w < d_w; ++w) {
    max_err = std::fmax(max_err, std::fabs(h_bw[139 * d_w + w]));
  }
  std::printf("gpu_max_err=%.3e flag=%d\n", max_err, hflag);
  if (hflag != 0 || max_err > 1e-11) return 3;

  // Fail-closed on invalid offset (s1 > ne)
  std::vector<std::int64_t> bad_off{0, 70, 70, 105, 138, 145};
  cudaMemcpy(doff, bad_off.data(), bad_off.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice);
  cudaMemset(dflag, 0, sizeof(int));
  tiled_gpu::run_tiled_ops_cuda(ne, ng, dm, dk, dn, d_o, d_w, in, darena, req, handle, nullptr, dflag);
  cudaDeviceSynchronize();
  cudaMemcpy(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost);
  if (hflag != 1) {
    std::fprintf(stderr, "Expected fail-closed flag=1 on invalid offset, got %d\n", hflag);
    return 4;
  }

  cublasDestroy(handle);
  cudaFree(da_mk); cudaFree(da_km); cudaFree(db_kn); cudaFree(db_nk);
  cudaFree(dvec); cudaFree(dwew); cudaFree(dwgw); cudaFree(doff);
  cudaFree(darena); cudaFree(dflag);
  return 0;
}
""",
        encoding="utf-8",
    )
    gpu_exe = tmp_path / "tiled_gpu_test"
    g_res = run_cached_compiler(
        [
            nvcc,
            "-std=c++17",
            "-O2",
            "-arch=sm_89",
            str(gpu_harness),
            "-lcublas",
            "-o",
            str(gpu_exe),
        ],
        300.0,
        label="tiled grouped_einsum gpu compile",
        launcher=launcher,
    )
    assert g_res.returncode == 0 and not g_res.timed_out, g_res.stderr or g_res.stdout
    if os.environ.get("GENERATIVEQC_CUDA_TEST") == "1" or os.environ.get(
        "SLURM_JOB_ID"
    ):
        gpu_run = subprocess.run(
            [str(gpu_exe)], check=False, capture_output=True, text=True, timeout=60
        )
        assert gpu_run.returncode == 0, gpu_run.stderr or gpu_run.stdout
        assert "flag=0" in gpu_run.stdout
