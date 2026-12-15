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
