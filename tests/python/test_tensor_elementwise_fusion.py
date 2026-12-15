"""Executable tests for general TensorIR elementwise fusion across CPU and CUDA AOT."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.tensor import (
    FUSIBLE_ELEMENTWISE_OPS,
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    divide,
    execute,
    exp,
    input_tensor,
    log,
    multiply,
    plan_elementwise_fusion,
    power,
    reduce_sum,
    scaled_bilinear,
    sqrt,
    stop_gradient,
    transpose_program,
)
from generativeqc_compiler.tensor.native_arena import plan_symbolic_arena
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


def _build_chain_program(m: int, n: int) -> Program:
    """Deep single-consumer elementwise DAG exercising all fusible ops + uniform constants."""
    s_m = IndexSpace("rows", "orbital", m)
    s_n = IndexSpace("cols", "orbital", n)
    i = Index("i", s_m)
    j = Index("j", s_n)

    a = input_tensor("a", TensorSpec((i, j), role="input", differentiable=True))
    b = input_tensor("b", TensorSpec((i, j), role="input", differentiable=True))
    c = input_tensor("c", TensorSpec((i, j), role="input", differentiable=True))

    one = broadcast(constant(1), (i, j), ())
    two = broadcast(constant(2), (i, j), ())
    a_pos = add(power(a, 2), one)
    b_pos = add(power(b, 2), two)
    term1 = sqrt(add(a_pos, b_pos))
    term2 = exp(divide(c, term1))
    term3 = log(add(term2, one))
    term4 = multiply(term3, stop_gradient(b_pos))
    # scaled_bilinear: (x * y) * c1 + (z * w) * c2
    fused_out = scaled_bilinear(term4, a_pos, term1, b_pos, a_pos, b_pos)
    energy = reduce_sum(fused_out, (0, 1))
    return Program({"out": fused_out, "energy": energy})


def _shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("rows_dim", "cols_dim"),
        simple_spaces={"rows": "rows_dim", "cols": "cols_dim"},
    )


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
        label="fusion cpu test compile",
        launcher=launcher,
    )
    if res.returncode or res.timed_out:
        raise RuntimeError(res.stderr or res.stdout or "C++ compile failed")
    link = run_cached_compiler(
        [compiler, "-shared", str(obj_path), "-o", str(lib_path)],
        300.0,
        label="fusion cpu test link",
        launcher=launcher,
    )
    if link.returncode or link.timed_out:
        raise RuntimeError(link.stderr or link.stdout or "C++ link failed")


def test_plan_elementwise_fusion_merges_single_consumer_chains_and_respects_guards() -> (
    None
):
    program = _build_chain_program(4, 5)
    plan = plan_elementwise_fusion(program)

    assert "add" in FUSIBLE_ELEMENTWISE_OPS
    assert "scaled_bilinear" in FUSIBLE_ELEMENTWISE_OPS
    assert len(plan.groups) >= 1
    assert plan.absorbed_count >= 5
    # Program outputs must never be absorbed into another node.
    for out_node in program.outputs.values():
        assert out_node not in plan.absorbed

    # Deterministic identity for identical programs.
    plan2 = plan_elementwise_fusion(program)
    assert plan.identity == plan2.identity

    # Arena planning with absorbed_nodes must strictly shrink slot count while
    # preserving every external input.
    spec = _shape_spec()
    baseline_arena = plan_symbolic_arena(
        program, dimension_symbol=spec.dimension_for_index
    )
    fused_arena = plan_symbolic_arena(
        program,
        dimension_symbol=spec.dimension_for_index,
        absorbed_nodes=plan.absorbed,
    )
    assert len(fused_arena.slots) < len(baseline_arena.slots)
    nodes = list(program.nodes)
    for idx, node in enumerate(nodes):
        if node in plan.absorbed:
            assert idx not in fused_arena.node_slots


def test_plan_elementwise_fusion_does_not_absorb_multi_consumer_intermediate() -> None:
    s = IndexSpace("n", "orbital", 4)
    i = Index("i", s)
    x = input_tensor("x", TensorSpec((i,), role="input"))
    y = input_tensor("y", TensorSpec((i,), role="input"))
    shared = add(x, y)
    # Consumed twice: must remain materialized instead of duplicated.
    p = multiply(shared, shared)
    q = add(shared, p)
    prog = Program({"q": q})

    plan = plan_elementwise_fusion(prog)
    assert shared not in plan.absorbed
    # p -> q is still single-consumer and fuses!
    assert p in plan.absorbed


def test_plan_elementwise_fusion_honors_depth_and_input_limits() -> None:
    s = IndexSpace("n", "orbital", 4)
    i = Index("i", s)
    x = input_tensor("x", TensorSpec((i,), role="input"))
    cur = x
    for _ in range(10):
        cur = exp(cur)
    prog = Program({"y": cur})

    shallow = plan_elementwise_fusion(prog, max_depth=3)
    deep = plan_elementwise_fusion(prog, max_depth=10)
    assert all(group.depth <= 3 for group in shallow.groups.values())
    assert deep.absorbed_count > shallow.absorbed_count


def test_fused_cpu_aot_matches_unfused_and_interpreter_including_vjp(
    tmp_path: Path,
) -> None:
    rep = (3, 4)
    primal = _build_chain_program(*rep)
    vjp = transpose_program(primal, ("energy",)).program
    spec = _shape_spec()

    primal_prep = prepare_runtime_program(primal, backend="cpu")
    vjp_prep = prepare_runtime_program(vjp, backend="cpu")

    fused_hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction("chain_primal", primal_prep),
            RuntimeAotFunction("chain_vjp", vjp_prep),
        ),
        spec,
        namespace="test_fused",
        fuse_elementwise=True,
    )
    unfused_hdr = emit_runtime_aot_cpu(
        (
            RuntimeAotFunction("chain_primal", primal_prep),
            RuntimeAotFunction("chain_vjp", vjp_prep),
        ),
        spec,
        namespace="test_unfused",
        fuse_elementwise=False,
    )

    assert "nonfinite AOT fused elementwise" in fused_hdr
    assert "nonfinite AOT fused elementwise" not in unfused_hdr

    (tmp_path / "fused.hpp").write_text(fused_hdr, encoding="utf-8")
    (tmp_path / "unfused.hpp").write_text(unfused_hdr, encoding="utf-8")
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        r"""
#include "fused.hpp"
#include "unfused.hpp"
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

int run_both(
    std::size_t m, std::size_t n,
    const double* a, const double* b, const double* c,
    double* f_out, double* f_energy, double* f_da, double* f_db, double* f_dc,
    double* u_out, double* u_energy, double* u_da, double* u_db, double* u_dc,
    std::size_t* fused_arena_out, std::size_t* unfused_arena_out) {
  try {
    const std::size_t total = m * n;
    const double seed = 1.0;

    // Fused primal + VJP
    const std::size_t fp_req = test_fused::chain_primal_arena_elements(m, n);
    *fused_arena_out = fp_req;
    std::vector<double> fp_arena(fp_req);
    test_fused::chain_primal_Inputs fpin{a, b, c};
    auto fpout = test_fused::run_chain_primal_cpu(m, n, fpin, fp_arena.data(), fp_arena.size());
    std::memcpy(f_out, fpout.out, total * sizeof(double));
    *f_energy = fpout.energy[0];

    const std::size_t fv_req = test_fused::chain_vjp_arena_elements(m, n);
    std::vector<double> fv_arena(fv_req);
    test_fused::chain_vjp_Inputs fvin{a, b, &seed, c};
    auto fvout = test_fused::run_chain_vjp_cpu(m, n, fvin, fv_arena.data(), fv_arena.size());
    std::memcpy(f_da, fvout.bar_a, total * sizeof(double));
    std::memcpy(f_db, fvout.bar_b, total * sizeof(double));
    std::memcpy(f_dc, fvout.bar_c, total * sizeof(double));

    // Unfused primal + VJP
    const std::size_t up_req = test_unfused::chain_primal_arena_elements(m, n);
    *unfused_arena_out = up_req;
    std::vector<double> up_arena(up_req);
    test_unfused::chain_primal_Inputs upin{a, b, c};
    auto upout = test_unfused::run_chain_primal_cpu(m, n, upin, up_arena.data(), up_arena.size());
    std::memcpy(u_out, upout.out, total * sizeof(double));
    *u_energy = upout.energy[0];

    const std::size_t uv_req = test_unfused::chain_vjp_arena_elements(m, n);
    std::vector<double> uv_arena(uv_req);
    test_unfused::chain_vjp_Inputs uvin{a, b, &seed, c};
    auto uvout = test_unfused::run_chain_vjp_cpu(m, n, uvin, uv_arena.data(), uv_arena.size());
    std::memcpy(u_da, uvout.bar_a, total * sizeof(double));
    std::memcpy(u_db, uvout.bar_b, total * sizeof(double));
    std::memcpy(u_dc, uvout.bar_c, total * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}

}
""",
        encoding="utf-8",
    )
    lib_path = tmp_path / "libfusion_test.so"
    _compile_cpp_shared(harness, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    ptr = ctypes.POINTER(ctypes.c_double)
    sz_ptr = ctypes.POINTER(ctypes.c_size_t)
    lib.run_both.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        sz_ptr,
        sz_ptr,
    ]
    lib.run_both.restype = ctypes.c_int

    # Test on a DIFFERENT runtime shape (7, 9) than representative (3, 4)!
    rng = np.random.default_rng(2026)
    m, n = 7, 9
    # Positive bases for TensorIR power domain semantics.
    a = np.ascontiguousarray(
        0.5 + np.abs(rng.normal(0.0, 0.4, size=(m, n))), dtype=np.float64
    )
    b = np.ascontiguousarray(
        0.5 + np.abs(rng.normal(0.0, 0.4, size=(m, n))), dtype=np.float64
    )
    c = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(m, n)), dtype=np.float64)

    f_out = np.zeros((m, n), dtype=np.float64)
    f_e = np.zeros((1,), dtype=np.float64)
    f_da, f_db, f_dc = (np.zeros((m, n), dtype=np.float64) for _ in range(3))

    u_out = np.zeros((m, n), dtype=np.float64)
    u_e = np.zeros((1,), dtype=np.float64)
    u_da, u_db, u_dc = (np.zeros((m, n), dtype=np.float64) for _ in range(3))

    fused_arena_elems = ctypes.c_size_t(0)
    unfused_arena_elems = ctypes.c_size_t(0)

    assert (
        lib.run_both(
            m,
            n,
            a.ctypes.data_as(ptr),
            b.ctypes.data_as(ptr),
            c.ctypes.data_as(ptr),
            f_out.ctypes.data_as(ptr),
            f_e.ctypes.data_as(ptr),
            f_da.ctypes.data_as(ptr),
            f_db.ctypes.data_as(ptr),
            f_dc.ctypes.data_as(ptr),
            u_out.ctypes.data_as(ptr),
            u_e.ctypes.data_as(ptr),
            u_da.ctypes.data_as(ptr),
            u_db.ctypes.data_as(ptr),
            u_dc.ctypes.data_as(ptr),
            ctypes.byref(fused_arena_elems),
            ctypes.byref(unfused_arena_elems),
        )
        == 0
    )

    # Fused arena must require strictly fewer elements than unfused arena!
    assert fused_arena_elems.value < unfused_arena_elems.value

    # Compare against interpreter on runtime shape (7, 9)
    runtime_primal = _build_chain_program(m, n)
    runtime_vjp = transpose_program(runtime_primal, ("energy",)).program
    ref_p = execute(runtime_primal, {"a": a, "b": b, "c": c}).outputs
    ref_v = execute(
        runtime_vjp, {"a": a, "b": b, "c": c, "bar_energy": np.array(1.0)}
    ).outputs

    np.testing.assert_allclose(f_out, u_out, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f_e, u_e, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f_out, ref_p["out"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f_e[0], float(ref_p["energy"]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f_da, u_da, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_db, u_db, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_dc, u_dc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_da, ref_v["bar_a"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_db, ref_v["bar_b"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_dc, ref_v["bar_c"], rtol=1e-12, atol=1e-12)


def test_fused_cpu_aot_preserves_fail_closed_domain_checks(tmp_path: Path) -> None:
    """Division by zero, negative sqrt, and nonpositive log inside a fused chain must fail closed."""
    s = IndexSpace("n", "orbital", 4)
    i = Index("i", s)
    x = input_tensor("x", TensorSpec((i,), role="input"))
    y = input_tensor("y", TensorSpec((i,), role="input"))
    # Chain: log(sqrt(divide(x, y))) -> fused into one group.
    out = log(sqrt(divide(x, y)))
    prog = Program({"out": out})
    spec = RuntimeShapeSpec.from_spaces(dimensions=("n",), simple_spaces={"n": "n"})

    hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("dom_fn", prepare_runtime_program(prog, backend="cpu")),),
        spec,
        namespace="dom_test",
        fuse_elementwise=True,
    )
    assert "nonfinite AOT fused elementwise" in hdr
    (tmp_path / "dom.hpp").write_text(hdr, encoding="utf-8")
    harness = tmp_path / "dom_harness.cpp"
    harness.write_text(
        r"""
#include "dom.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" int run_dom(std::size_t n, const double* x, const double* y, double* out) {
  try {
    const std::size_t req = dom_test::dom_fn_arena_elements(n);
    std::vector<double> arena(req);
    dom_test::dom_fn_Inputs in{x, y};
    auto res = dom_test::run_dom_fn_cpu(n, in, arena.data(), arena.size());
    std::memcpy(out, res.out, n * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
""",
        encoding="utf-8",
    )
    lib_path = tmp_path / "libdom.so"
    _compile_cpp_shared(harness, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    ptr = ctypes.POINTER(ctypes.c_double)
    lib.run_dom.argtypes = [ctypes.c_size_t, ptr, ptr, ptr]
    lib.run_dom.restype = ctypes.c_int

    out_buf = np.zeros(4, dtype=np.float64)
    # Valid positive inputs succeed
    x_ok = np.array([4.0, 9.0, 16.0, 25.0], dtype=np.float64)
    y_ok = np.array([1.0, 1.0, 4.0, 5.0], dtype=np.float64)
    assert (
        lib.run_dom(
            4,
            x_ok.ctypes.data_as(ptr),
            y_ok.ctypes.data_as(ptr),
            out_buf.ctypes.data_as(ptr),
        )
        == 0
    )
    np.testing.assert_allclose(
        out_buf, np.log(np.sqrt(x_ok / y_ok)), rtol=1e-13, atol=1e-13
    )

    # Zero denominator fails closed
    y_zero = np.array([1.0, 0.0, 4.0, 5.0], dtype=np.float64)
    assert (
        lib.run_dom(
            4,
            x_ok.ctypes.data_as(ptr),
            y_zero.ctypes.data_as(ptr),
            out_buf.ctypes.data_as(ptr),
        )
        == 1
    )

    # Negative ratio -> sqrt domain failure fails closed
    x_neg = np.array([4.0, -1.0, 16.0, 25.0], dtype=np.float64)
    assert (
        lib.run_dom(
            4,
            x_neg.ctypes.data_as(ptr),
            y_ok.ctypes.data_as(ptr),
            out_buf.ctypes.data_as(ptr),
        )
        == 1
    )

    # Zero ratio -> log(0) domain failure fails closed
    x_zero = np.array([4.0, 0.0, 16.0, 25.0], dtype=np.float64)
    assert (
        lib.run_dom(
            4,
            x_zero.ctypes.data_as(ptr),
            y_ok.ctypes.data_as(ptr),
            out_buf.ctypes.data_as(ptr),
        )
        == 1
    )


def test_fused_cuda_aot_reduces_kernel_launches_and_compiles(tmp_path: Path) -> None:
    rep = (3, 4)
    primal = _build_chain_program(*rep)
    spec = _shape_spec()
    prep = prepare_runtime_program(primal, backend="cuda")

    fused_cu = emit_runtime_aot_cuda(
        (RuntimeAotFunction("chain_primal", prep),),
        spec,
        namespace="cuda_fused",
        fuse_elementwise=True,
    )
    unfused_cu = emit_runtime_aot_cuda(
        (RuntimeAotFunction("chain_primal", prep),),
        spec,
        namespace="cuda_unfused",
        fuse_elementwise=False,
    )

    fused_launches = fused_cu.count("<<<")
    unfused_launches = unfused_cu.count("<<<")
    assert fused_launches < unfused_launches
    assert "AOT CUDA fused" in fused_cu

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc unavailable")
    assert nvcc is not None

    launcher = resolve_compiler_cache()
    cu_file = tmp_path / "fused_cuda_compile.cu"
    cu_file.write_text(fused_cu, encoding="utf-8")
    obj_file = tmp_path / "fused_cuda_compile.o"
    res = run_cached_compiler(
        [
            nvcc,
            "-std=c++17",
            "-O2",
            "-arch=sm_89",
            "-Xcompiler=-fPIC",
            "-c",
            str(cu_file),
            "-o",
            str(obj_file),
        ],
        300.0,
        label="fusion cuda compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout


def test_fused_cuda_aot_real_gpu_execution_parity(tmp_path: Path) -> None:
    """Compile and execute fused vs unfused CUDA AOT kernels on a real GPU (Slurm/explicit opt-in)."""
    if not (
        os.environ.get("GENERATIVEQC_CUDA_TEST") == "1"
        or os.environ.get("SLURM_JOB_ID")
    ):
        pytest.skip("real GPU execution runs under Slurm or GENERATIVEQC_CUDA_TEST=1")
    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc unavailable")
    assert nvcc is not None

    rep = (3, 4)
    primal = _build_chain_program(*rep)
    vjp = transpose_program(primal, ("energy",)).program
    spec = _shape_spec()
    primal_prep = prepare_runtime_program(primal, backend="cuda")
    vjp_prep = prepare_runtime_program(vjp, backend="cuda")

    fused_cu = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction("chain_primal", primal_prep),
            RuntimeAotFunction("chain_vjp", vjp_prep),
        ),
        spec,
        namespace="gpu_fused",
        fuse_elementwise=True,
    )
    unfused_cu = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction("chain_primal", primal_prep),
            RuntimeAotFunction("chain_vjp", vjp_prep),
        ),
        spec,
        namespace="gpu_unfused",
        fuse_elementwise=False,
    )

    (tmp_path / "gpu_fused.cuh").write_text(fused_cu, encoding="utf-8")
    (tmp_path / "gpu_unfused.cuh").write_text(unfused_cu, encoding="utf-8")
    runner = tmp_path / "gpu_runner.cu"
    runner.write_text(
        r"""
#include "gpu_fused.cuh"
#include "gpu_unfused.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

static int check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
    return 1;
  }
  return 0;
}

int main() {
  const std::size_t m = 11, n = 13;
  const std::size_t total = m * n;
  std::vector<double> ha(total), hb(total), hc(total);
  for (std::size_t i = 0; i < total; ++i) {
    ha[i] = 0.5 + 0.1 * std::fabs(std::sin(static_cast<double>(i) * 0.37));
    hb[i] = 0.5 + 0.2 * std::fabs(std::cos(static_cast<double>(i) * 0.29));
    hc[i] = 0.15 * std::sin(static_cast<double>(i) * 0.53);
  }
  double hseed = 1.0;
  double *da = nullptr, *db = nullptr, *dc = nullptr, *dseed = nullptr;
  if (check_cuda(cudaMalloc(&da, total * sizeof(double)), "malloc da")) return 1;
  if (check_cuda(cudaMalloc(&db, total * sizeof(double)), "malloc db")) return 1;
  if (check_cuda(cudaMalloc(&dc, total * sizeof(double)), "malloc dc")) return 1;
  if (check_cuda(cudaMalloc(&dseed, sizeof(double)), "malloc dseed")) return 1;

  cudaMemcpy(da, ha.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dc, hc.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dseed, &hseed, sizeof(double), cudaMemcpyHostToDevice);

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);

  const std::size_t fp_req = gpu_fused::chain_primal_arena_elements(m, n);
  const std::size_t up_req = gpu_unfused::chain_primal_arena_elements(m, n);
  const std::size_t fv_req = gpu_fused::chain_vjp_arena_elements(m, n);
  const std::size_t uv_req = gpu_unfused::chain_vjp_arena_elements(m, n);
  if (!(fp_req < up_req)) {
    std::fprintf(stderr, "Expected fused arena (%zu) < unfused arena (%zu)\n", fp_req, up_req);
    return 10;
  }

  double *dfp_arena = nullptr, *dup_arena = nullptr, *dfv_arena = nullptr, *duv_arena = nullptr;
  cudaMalloc(&dfp_arena, fp_req * sizeof(double));
  cudaMalloc(&dup_arena, up_req * sizeof(double));
  cudaMalloc(&dfv_arena, fv_req * sizeof(double));
  cudaMalloc(&duv_arena, uv_req * sizeof(double));

  gpu_fused::chain_primal_Inputs fpin{da, db, dc};
  auto fpout = gpu_fused::run_chain_primal_cuda(m, n, fpin, dfp_arena, fp_req, handle, nullptr);
  gpu_unfused::chain_primal_Inputs upin{da, db, dc};
  auto upout = gpu_unfused::run_chain_primal_cuda(m, n, upin, dup_arena, up_req, handle, nullptr);

  gpu_fused::chain_vjp_Inputs fvin{da, db, dseed, dc};
  auto fvout = gpu_fused::run_chain_vjp_cuda(m, n, fvin, dfv_arena, fv_req, handle, nullptr);
  gpu_unfused::chain_vjp_Inputs uvin{da, db, dseed, dc};
  auto uvout = gpu_unfused::run_chain_vjp_cuda(m, n, uvin, duv_arena, uv_req, handle, nullptr);

  if (check_cuda(cudaDeviceSynchronize(), "sync")) return 4;

  std::vector<double> hf_out(total), hu_out(total);
  std::vector<double> hf_da(total), hu_da(total), hf_db(total), hu_db(total), hf_dc(total), hu_dc(total);
  double hf_e = 0.0, hu_e = 0.0;
  cudaMemcpy(hf_out.data(), fpout.out, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu_out.data(), upout.out, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hf_e, fpout.energy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hu_e, upout.energy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hf_da.data(), fvout.bar_a, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu_da.data(), uvout.bar_a, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hf_db.data(), fvout.bar_b, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu_db.data(), uvout.bar_b, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hf_dc.data(), fvout.bar_c, total * sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu_dc.data(), uvout.bar_c, total * sizeof(double), cudaMemcpyDeviceToHost);

  double max_diff = std::fabs(hf_e - hu_e);
  for (std::size_t i = 0; i < total; ++i) {
    max_diff = std::fmax(max_diff, std::fabs(hf_out[i] - hu_out[i]));
    max_diff = std::fmax(max_diff, std::fabs(hf_da[i] - hu_da[i]));
    max_diff = std::fmax(max_diff, std::fabs(hf_db[i] - hu_db[i]));
    max_diff = std::fmax(max_diff, std::fabs(hf_dc[i] - hu_dc[i]));
  }
  std::printf("fused_arena=%zu unfused_arena=%zu max_diff=%.3e energy=%.12f\n",
              fp_req, up_req, max_diff, hf_e);

  cublasDestroy(handle);
  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dseed);
  cudaFree(dfp_arena); cudaFree(dup_arena); cudaFree(dfv_arena); cudaFree(duv_arena);
  return (std::isfinite(hf_e) && max_diff < 1e-12) ? 0 : 5;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "gpu_runner"
    launcher = resolve_compiler_cache()
    compile_res = run_cached_compiler(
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
        label="fusion gpu runner compile",
        launcher=launcher,
    )
    assert compile_res.returncode == 0 and not compile_res.timed_out, (
        compile_res.stderr or compile_res.stdout
    )
    run_res = subprocess.run(
        [str(exe)], check=False, capture_output=True, text=True, timeout=60
    )
    assert run_res.returncode == 0, run_res.stderr or run_res.stdout
    assert "max_diff=" in run_res.stdout
