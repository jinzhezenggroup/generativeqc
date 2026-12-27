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


def _build_broadcast_and_fused_reduce_program(m: int, n: int) -> Program:
    """Exercise scalar broadcast, 1D->2D row/col broadcast, uniform constant, and fused reduce."""
    s_m = IndexSpace("rows", "orbital", m)
    s_n = IndexSpace("cols", "orbital", n)
    i = Index("i", s_m)
    j = Index("j", s_n)

    a = input_tensor("a", TensorSpec((i, j), role="input", differentiable=True))
    row_v = input_tensor("row_v", TensorSpec((i,), role="input", differentiable=True))
    col_v = input_tensor("col_v", TensorSpec((j,), role="input", differentiable=True))
    scale = input_tensor("scale", TensorSpec((), role="input", differentiable=True))

    row_b = broadcast(row_v, (i, j), (0,))
    col_b = broadcast(col_v, (i, j), (1,))
    scale_b = broadcast(scale, (i, j), ())
    shift_b = broadcast(constant(2), (i, j), ())

    denom = add(add(power(row_b, 2), power(col_b, 2)), shift_b)
    ratio = divide(multiply(a, scale_b), denom)
    energy = reduce_sum(
        log(add(exp(ratio), broadcast(constant(1), (i, j), ()))), (0, 1)
    )
    return Program({"energy": energy})


def test_fusion_v2_absorbs_broadcasts_and_fuses_full_reduce_cpu_and_openmp(
    tmp_path: Path,
) -> None:
    """Verify broadcast absorption, fused full-tensor reduce (1-element arena!), and OpenMP parity."""
    prog = _build_broadcast_and_fused_reduce_program(5, 7)
    plan = plan_elementwise_fusion(prog)

    assert len(plan.groups) == 1
    group = next(iter(plan.groups.values()))
    assert group.is_full_reduce is True
    assert group.has_nonscalar_broadcast is True
    # Every intermediate (broadcasts, constants, elementwise ops) is absorbed into the single reduce root!
    spec = _shape_spec()
    arena = plan_symbolic_arena(
        prog, dimension_symbol=spec.dimension_for_index, absorbed_nodes=plan.absorbed
    )
    assert len(arena.slots) == 1
    assert arena.sizes == ("1",)

    prep = prepare_runtime_program(prog, backend="cpu")
    hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("br_reduce", prep),),
        spec,
        namespace="br_cpu",
        fuse_elementwise=True,
    )
    assert "#pragma omp parallel for" in hdr
    (tmp_path / "br.hpp").write_text(hdr, encoding="utf-8")
    harness = tmp_path / "br_harness.cpp"
    harness.write_text(
        r"""
#include "br.hpp"
#include <vector>
extern "C" int run_br(
    std::size_t m, std::size_t n,
    const double* a, const double* row_v, const double* col_v, const double* scale,
    double* energy_out, std::size_t* arena_out) {
  try {
    const std::size_t req = br_cpu::br_reduce_arena_elements(m, n);
    *arena_out = req;
    std::vector<double> arena(req);
    br_cpu::br_reduce_Inputs in{a, col_v, row_v, scale};
    auto out = br_cpu::run_br_reduce_cpu(m, n, in, arena.data(), arena.size());
    *energy_out = out.energy[0];
    return 0;
  } catch (...) {
    return 1;
  }
}
""",
        encoding="utf-8",
    )

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    launcher = resolve_compiler_cache()

    # Compile both serial and OpenMP builds (if -fopenmp is supported by host compiler).
    variants = [("serial", [])]
    omp_probe = tmp_path / "omp_probe.o"
    omp_test = run_cached_compiler(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fopenmp",
            "-fPIC",
            "-c",
            str(harness),
            "-o",
            str(omp_probe),
        ],
        120.0,
        label="fusion openmp probe",
        launcher=launcher,
    )
    if omp_test.returncode == 0 and not omp_test.timed_out:
        variants.append(("openmp", ["-fopenmp"]))

    rng = np.random.default_rng(1234)
    # Test both small shape (5x7) and large shape (256x128 = 32768 >= 16384 OpenMP threshold)
    # plus empty shape (0x7 -> energy == 0.0).
    for tag, extra_flags in variants:
        obj = tmp_path / f"br_{tag}.o"
        lib_path = tmp_path / f"libbr_{tag}.so"
        c_res = run_cached_compiler(
            [
                compiler,
                "-std=c++17",
                "-O2",
                *extra_flags,
                "-fPIC",
                "-c",
                str(harness),
                "-o",
                str(obj),
            ],
            300.0,
            label=f"fusion br {tag} compile",
            launcher=launcher,
        )
        assert c_res.returncode == 0 and not c_res.timed_out, c_res.stderr
        l_res = run_cached_compiler(
            [compiler, "-shared", *extra_flags, str(obj), "-o", str(lib_path)],
            300.0,
            label=f"fusion br {tag} link",
            launcher=launcher,
        )
        assert l_res.returncode == 0 and not l_res.timed_out, l_res.stderr
        lib = ctypes.CDLL(str(lib_path))
        ptr = ctypes.POINTER(ctypes.c_double)
        lib.run_br.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.run_br.restype = ctypes.c_int

        for m, n in ((5, 7), (256, 128), (0, 7)):
            a_arr = np.ascontiguousarray(rng.uniform(-0.3, 0.3, size=(m, n)))
            row_arr = np.ascontiguousarray(rng.uniform(0.2, 1.2, size=(m,)))
            col_arr = np.ascontiguousarray(rng.uniform(0.2, 1.2, size=(n,)))
            scale_arr = np.array([1.25], dtype=np.float64)
            energy_out = ctypes.c_double(0.0)
            arena_out = ctypes.c_size_t(0)
            rc = lib.run_br(
                m,
                n,
                a_arr.ctypes.data_as(ptr),
                row_arr.ctypes.data_as(ptr),
                col_arr.ctypes.data_as(ptr),
                scale_arr.ctypes.data_as(ptr),
                ctypes.byref(energy_out),
                ctypes.byref(arena_out),
            )
            assert rc == 0
            assert arena_out.value == 1
            if m == 0:
                assert energy_out.value == 0.0
            else:
                denom = row_arr[:, None] ** 2 + col_arr[None, :] ** 2 + 2.0
                expected = float(
                    np.sum(np.log(np.exp((a_arr * scale_arr[0]) / denom) + 1.0))
                )
                np.testing.assert_allclose(
                    energy_out.value, expected, rtol=1e-12, atol=1e-12
                )
                if (m, n) == (5, 7):
                    interp = execute(
                        prog,
                        {
                            "a": a_arr,
                            "row_v": row_arr,
                            "col_v": col_arr,
                            "scale": scale_arr[0],
                        },
                    )
                    np.testing.assert_allclose(
                        energy_out.value,
                        float(interp.outputs["energy"]),
                        rtol=1e-12,
                        atol=1e-12,
                    )

        # Fail-closed domain error inside fused reduce (nonpositive power base in row_v).
        a_bad = np.ones((256, 128), dtype=np.float64)
        row_bad = np.ones(256, dtype=np.float64)
        row_bad[200] = -1.0  # power(row_b, 2) rejects non-positive base fail-closed
        col_ok = np.ones(128, dtype=np.float64)
        scale_ok = np.array([1.0], dtype=np.float64)
        energy_out = ctypes.c_double(0.0)
        arena_out = ctypes.c_size_t(0)
        rc_bad = lib.run_br(
            256,
            128,
            a_bad.ctypes.data_as(ptr),
            row_bad.ctypes.data_as(ptr),
            col_ok.ctypes.data_as(ptr),
            scale_ok.ctypes.data_as(ptr),
            ctypes.byref(energy_out),
            ctypes.byref(arena_out),
        )
        assert rc_bad == 1


def test_fusion_v2_and_multiblock_reduce_real_gpu_parity_and_fail_closed(
    tmp_path: Path,
) -> None:
    """Verify fused broadcast+reduce, multi-block scalar reduce & einsum, and fail-closed on real GPU."""
    if not (
        os.environ.get("GENERATIVEQC_CUDA_TEST") == "1"
        or os.environ.get("SLURM_JOB_ID")
    ):
        pytest.skip("real GPU execution runs under Slurm or GENERATIVEQC_CUDA_TEST=1")
    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc unavailable")
    assert nvcc is not None

    from fractions import Fraction

    from generativeqc_compiler.tensor import einsum

    br_prog = _build_broadcast_and_fused_reduce_program(4, 5)
    # Also test standalone multi-block scalar einsums (flat-matching + transposed) and standalone reduce.
    s_m = IndexSpace("rows", "orbital", 4)
    s_n = IndexSpace("cols", "orbital", 5)
    i = Index("i", s_m)
    j = Index("j", s_n)
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    y = input_tensor("y", TensorSpec((i, j), role="input"))
    z = input_tensor("z", TensorSpec((j, i), role="input"))
    scalar_prog = Program(
        {
            "sum_x": reduce_sum(x, (0, 1)),
            "dot_xy": einsum("ij,ij->", x, y, coefficient=Fraction(3, 2)),
            "tr_xz": einsum("ij,ji->", x, z, coefficient=Fraction(-1, 2)),
        }
    )
    spec = _shape_spec()
    cu_hdr = emit_runtime_aot_cuda(
        (
            RuntimeAotFunction(
                "br_reduce", prepare_runtime_program(br_prog, backend="cuda")
            ),
            RuntimeAotFunction(
                "scalars", prepare_runtime_program(scalar_prog, backend="cuda")
            ),
        ),
        spec,
        namespace="v2_gpu",
        fuse_elementwise=True,
    )
    assert "cuda_reduce_grid" in cu_hdr
    assert "block_reduce_sum_256" in cu_hdr
    assert "AOT CUDA fused reduce" in cu_hdr

    (tmp_path / "v2_gpu.cuh").write_text(cu_hdr, encoding="utf-8")
    runner = tmp_path / "v2_runner.cu"
    runner.write_text(
        r"""
#include "v2_gpu.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  const std::size_t m = 512, n = 512;
  const std::size_t total = m * n;
  std::vector<double> ha(total), hrow(m), hcol(n), hx(total), hy(total), hz(total);
  for (std::size_t r = 0; r < m; ++r) hrow[r] = 0.3 + 0.001 * static_cast<double>(r);
  for (std::size_t c = 0; c < n; ++c) hcol[c] = 0.4 + 0.001 * static_cast<double>(c);
  for (std::size_t idx = 0; idx < total; ++idx) {
    ha[idx] = 0.2 * std::sin(static_cast<double>(idx) * 0.013);
    hx[idx] = 0.5 * std::cos(static_cast<double>(idx) * 0.007);
    hy[idx] = 0.3 * std::sin(static_cast<double>(idx) * 0.011);
    hz[idx] = 0.4 * std::cos(static_cast<double>(idx) * 0.019);
  }
  double hscale = 1.25;
  double ref_energy = 0.0, ref_sum = 0.0, ref_dot = 0.0, ref_tr = 0.0;
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const std::size_t idx = r * n + c;
      const double denom = hrow[r] * hrow[r] + hcol[c] * hcol[c] + 2.0;
      ref_energy += std::log(std::exp((ha[idx] * hscale) / denom) + 1.0);
      ref_sum += hx[idx];
      ref_dot += 1.5 * hx[idx] * hy[idx];
      ref_tr += -0.5 * hx[idx] * hz[c * m + r];
    }
  }

  double *da = nullptr, *drow = nullptr, *dcol = nullptr, *dscale = nullptr;
  double *dx = nullptr, *dy = nullptr, *dz = nullptr;
  cudaMalloc(&da, total * sizeof(double));
  cudaMalloc(&drow, m * sizeof(double));
  cudaMalloc(&dcol, n * sizeof(double));
  cudaMalloc(&dscale, sizeof(double));
  cudaMalloc(&dx, total * sizeof(double));
  cudaMalloc(&dy, total * sizeof(double));
  cudaMalloc(&dz, total * sizeof(double));
  cudaMemcpy(da, ha.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(drow, hrow.data(), m * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dcol, hcol.data(), n * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dscale, &hscale, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dx, hx.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy.data(), total * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(dz, hz.data(), total * sizeof(double), cudaMemcpyHostToDevice);

  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);

  const std::size_t br_req = v2_gpu::br_reduce_arena_elements(m, n);
  const std::size_t sc_req = v2_gpu::scalars_arena_elements(m, n);
  if (br_req != 1) { std::fprintf(stderr, "Expected br_req==1 got %zu\n", br_req); return 2; }
  double *dbr_arena = nullptr, *dsc_arena = nullptr;
  int *dflag = nullptr;
  cudaMalloc(&dbr_arena, br_req * sizeof(double));
  cudaMalloc(&dsc_arena, sc_req * sizeof(double));
  cudaMalloc(&dflag, sizeof(int));
  cudaMemset(dflag, 0, sizeof(int));

  v2_gpu::br_reduce_Inputs br_in{da, dcol, drow, dscale};
  auto br_out = v2_gpu::run_br_reduce_cuda(m, n, br_in, dbr_arena, br_req, handle, nullptr, dflag);
  v2_gpu::scalars_Inputs sc_in{dx, dy, dz};
  auto sc_out = v2_gpu::run_scalars_cuda(m, n, sc_in, dsc_arena, sc_req, handle, nullptr, dflag);
  cudaDeviceSynchronize();

  double he = 0.0, hsum = 0.0, hdot = 0.0, htr = 0.0;
  int hflag = -1;
  cudaMemcpy(&he, br_out.energy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hsum, sc_out.sum_x, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hdot, sc_out.dot_xy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&htr, sc_out.tr_xz, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost);

  const double e_err = std::fabs(he - ref_energy) / std::fmax(1.0, std::fabs(ref_energy));
  const double s_err = std::fabs(hsum - ref_sum) / std::fmax(1.0, std::fabs(ref_sum));
  const double d_err = std::fabs(hdot - ref_dot) / std::fmax(1.0, std::fabs(ref_dot));
  const double t_err = std::fabs(htr - ref_tr) / std::fmax(1.0, std::fabs(ref_tr));
  std::printf("e_err=%.3e s_err=%.3e d_err=%.3e t_err=%.3e flag=%d\n", e_err, s_err, d_err, t_err, hflag);
  if (hflag != 0 || e_err > 1e-12 || s_err > 1e-12 || d_err > 1e-12 || t_err > 1e-12) return 3;

  // Test empty dimension (0 x n) produces exact 0.0 without fault.
  auto empty_out = v2_gpu::run_br_reduce_cuda(0, n, br_in, dbr_arena, br_req, handle, nullptr, dflag);
  auto empty_sc = v2_gpu::run_scalars_cuda(0, n, sc_in, dsc_arena, sc_req, handle, nullptr, dflag);
  cudaDeviceSynchronize();
  double he0 = -1.0, hsum0 = -1.0, hdot0 = -1.0, htr0 = -1.0;
  cudaMemcpy(&he0, empty_out.energy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hsum0, empty_sc.sum_x, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hdot0, empty_sc.dot_xy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&htr0, empty_sc.tr_xz, sizeof(double), cudaMemcpyDeviceToHost);
  if (he0 != 0.0 || hsum0 != 0.0 || hdot0 != 0.0 || htr0 != 0.0) return 4;

  // Test fail-closed domain error inside multi-block fused reduce (negative power base).
  hrow[300] = -1.0;
  cudaMemcpy(drow, hrow.data(), m * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemset(dflag, 0, sizeof(int));
  auto bad_out = v2_gpu::run_br_reduce_cuda(m, n, br_in, dbr_arena, br_req, handle, nullptr, dflag);
  cudaDeviceSynchronize();
  double hbad = 0.0;
  cudaMemcpy(&hbad, bad_out.energy, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost);
  if (!std::isnan(hbad) || hflag != 1) {
    std::fprintf(stderr, "Expected NaN and flag=1, got %f flag=%d\n", hbad, hflag);
    return 5;
  }

  cublasDestroy(handle);
  cudaFree(da); cudaFree(drow); cudaFree(dcol); cudaFree(dscale);
  cudaFree(dx); cudaFree(dy); cudaFree(dz);
  cudaFree(dbr_arena); cudaFree(dsc_arena); cudaFree(dflag);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "v2_runner"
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
        label="fusion v2 gpu runner compile",
        launcher=launcher,
    )
    assert compile_res.returncode == 0 and not compile_res.timed_out, (
        compile_res.stderr or compile_res.stdout
    )
    run_res = subprocess.run(
        [str(exe)], check=False, capture_output=True, text=True, timeout=60
    )
    assert run_res.returncode == 0, run_res.stderr or run_res.stdout
    assert "flag=0" in run_res.stdout


def test_innermost_contiguous_transpose_fusion_cpu_and_runtime_aot(
    tmp_path: Path,
) -> None:
    """Verify innermost-contiguous transpose fusion (and non-contiguous guard) across fusion, cpu.py, and runtime_aot."""
    from fractions import Fraction

    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
    from generativeqc_compiler.tensor import einsum, transpose
    from generativeqc_compiler.tensor.cpu import NativeTensorProgram
    from generativeqc_compiler.tensor.runtime_aot import _plan_runtime_program

    so = IndexSpace("occ", "occupied", 3)
    sv = IndexSpace("vir", "virtual", 4)
    sk = IndexSpace("aux", "auxiliary", 5)
    i, j, a, b, k = (
        Index("i", so),
        Index("j", so),
        Index("a", sv),
        Index("b", sv),
        Index("k", sk),
    )
    t = input_tensor("t", TensorSpec((i, j, a, b), role="input"))
    t_alt = input_tensor("t_alt", TensorSpec((i, j, a, b), role="input"))
    u = input_tensor("u", TensorSpec((i, j, k), role="input"))
    v = input_tensor("v", TensorSpec((k, a, b), role="input"))

    # Innermost-contiguous (1, 0, 2, 3) antisymmetrization MUST be absorbed even
    # though transpose swaps Index names ('j', 'i') on the same domain `so`.
    tr_contig = transpose(t, (1, 0, 2, 3))
    anti = add(t, tr_contig, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
    # Combined beta!=0 GEMM + absorbed innermost-contiguous transpose in one add!
    gemm_term = einsum("ijk,kab->ijab", u, v, coefficient=Fraction(3, 4))
    combo = add(
        gemm_term,
        transpose(t_alt, (1, 0, 2, 3)),
        coefficients=(Fraction(1, 1), Fraction(-1, 2)),
    )
    # Non-contiguous innermost axis (0, 1, 3, 2) MUST NOT be absorbed so 32x32 SMEM
    # / 16x16 cache-tiled transpose kernels continue to handle it.
    tr_noncontig = transpose(t, (0, 1, 3, 2))
    noncontig_add = add(t, tr_noncontig)

    prog = Program({"anti": anti, "combo": combo, "noncontig": noncontig_add})
    fplan = plan_elementwise_fusion(prog)
    assert tr_contig in fplan.absorbed
    assert tr_noncontig not in fplan.absorbed
    assert anti in fplan.groups and combo in fplan.groups

    # 1. Verify tensor/cpu.py NativeTensorProgram bit-exact parity.
    rng = np.random.default_rng(20261228)
    t_v = np.ascontiguousarray(rng.standard_normal((3, 3, 4, 4)))
    t_alt_v = np.ascontiguousarray(rng.standard_normal((3, 3, 4, 4)))
    u_v = np.ascontiguousarray(rng.standard_normal((3, 3, 5)))
    v_v = np.ascontiguousarray(rng.standard_normal((5, 4, 4)))
    cpu_exec = NativeTensorProgram(
        prog, compiler=CppCompilerAdapter(Path("c++")), cache=tmp_path
    )
    got_cpu = cpu_exec.execute({"t": t_v, "t_alt": t_alt_v, "u": u_v, "v": v_v})
    ref_anti = t_v - np.transpose(t_v, (1, 0, 2, 3))
    ref_combo = 0.75 * np.einsum("ijk,kab->ijab", u_v, v_v) - 0.5 * np.transpose(
        t_alt_v, (1, 0, 2, 3)
    )
    ref_noncontig = t_v + np.transpose(t_v, (0, 1, 3, 2))
    np.testing.assert_array_equal(got_cpu["anti"], ref_anti)
    np.testing.assert_allclose(got_cpu["combo"], ref_combo, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(got_cpu["noncontig"], ref_noncontig)

    # 2. Verify runtime_aot CPU execution + CUDA compilation at runtime shapes (5, 6, 7).
    spec = RuntimeShapeSpec.from_spaces(
        ("o", "v", "k"), simple_spaces={"occ": "o", "vir": "v", "aux": "k"}
    )
    prep_cpu = prepare_runtime_program(prog, backend="cpu")
    prep_cuda = prepare_runtime_program(prog, backend="cuda")
    rplan = _plan_runtime_program(prep_cpu, spec)
    assert rplan.fusion is not None and rplan.fusion.absorbed_count >= 2
    assert len(rplan.gemm_overrides) >= 1

    cpu_hdr = emit_runtime_aot_cpu(
        (RuntimeAotFunction("tfus", prep_cpu),), spec, namespace="tfus_cpu"
    )
    cuda_hdr = emit_runtime_aot_cuda(
        (RuntimeAotFunction("tfus", prep_cuda),), spec, namespace="tfus_cuda"
    )
    (tmp_path / "tfus_cpu.hpp").write_text(cpu_hdr, encoding="utf-8")
    (tmp_path / "tfus_cuda.cuh").write_text(cuda_hdr, encoding="utf-8")
    drv = tmp_path / "tfus_drv.cpp"
    drv.write_text(
        r"""
#include "tfus_cpu.hpp"
#include <cstring>
#include <vector>
extern "C" int run_tfus(
    std::size_t o, std::size_t v, std::size_t k,
    const double* t, const double* t_alt, const double* u, const double* vv,
    double* anti, double* combo, double* noncontig) {
  try {
    tfus_cpu::tfus_Inputs inp{t, t_alt, u, vv};
    std::vector<double> arena(tfus_cpu::tfus_arena_elements(o, v, k));
    auto out = tfus_cpu::run_tfus_cpu(o, v, k, inp, arena.data(), arena.size());
    const std::size_t n = o * o * v * v;
    std::memcpy(anti, out.anti, n * sizeof(double));
    std::memcpy(combo, out.combo, n * sizeof(double));
    std::memcpy(noncontig, out.noncontig, n * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "tfus_drv.so"
    launcher = resolve_compiler_cache()
    cxx = shutil.which("c++") or "c++"
    res = run_cached_compiler(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-fPIC",
            "-shared",
            str(drv),
            "-o",
            str(so_path),
        ],
        180.0,
        label="tfus cpu compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout
    lib = ctypes.CDLL(str(so_path))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.run_tfus.argtypes = (ctypes.c_size_t,) * 3 + (dp,) * 7
    lib.run_tfus.restype = ctypes.c_int

    o, v_dim, k_dim = 5, 6, 7
    t2 = np.ascontiguousarray(rng.standard_normal((o, o, v_dim, v_dim)))
    t2_alt = np.ascontiguousarray(rng.standard_normal((o, o, v_dim, v_dim)))
    u2 = np.ascontiguousarray(rng.standard_normal((o, o, k_dim)))
    v2 = np.ascontiguousarray(rng.standard_normal((k_dim, v_dim, v_dim)))
    o_anti = np.empty_like(t2)
    o_combo = np.empty_like(t2)
    o_nc = np.empty_like(t2)
    rc = lib.run_tfus(
        o,
        v_dim,
        k_dim,
        t2.ctypes.data_as(dp),
        t2_alt.ctypes.data_as(dp),
        u2.ctypes.data_as(dp),
        v2.ctypes.data_as(dp),
        o_anti.ctypes.data_as(dp),
        o_combo.ctypes.data_as(dp),
        o_nc.ctypes.data_as(dp),
    )
    assert rc == 0
    np.testing.assert_array_equal(o_anti, t2 - np.transpose(t2, (1, 0, 2, 3)))
    np.testing.assert_allclose(
        o_combo,
        0.75 * np.einsum("ijk,kab->ijab", u2, v2)
        - 0.5 * np.transpose(t2_alt, (1, 0, 2, 3)),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(o_nc, t2 + np.transpose(t2, (0, 1, 3, 2)))

    nvcc = shutil.which("nvcc")
    if nvcc:
        cu_smoke = tmp_path / "tfus_smoke.cu"
        cu_smoke.write_text(
            '#include "tfus_cuda.cuh"\n'
            "void smoke_tfus(cublasHandle_t h, double* arena, std::size_t n) {\n"
            "  tfus_cuda::tfus_Inputs inp{};\n"
            "  (void)tfus_cuda::run_tfus_cuda(5, 6, 7, inp, arena, n, h);\n"
            "}\n",
            encoding="utf-8",
        )
        cu_res = run_cached_compiler(
            [
                nvcc,
                "-std=c++17",
                "-O2",
                "-arch=sm_89",
                "-c",
                str(cu_smoke),
                "-o",
                str(tmp_path / "tfus_smoke.o"),
            ],
            180.0,
            label="tfus cuda compile",
            launcher=launcher,
        )
        assert cu_res.returncode == 0 and not cu_res.timed_out, (
            cu_res.stderr or cu_res.stdout
        )
