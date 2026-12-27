"""Executable compiler tests for universal native_dynamic_cpu GEMM/OpenMP lowering."""

from __future__ import annotations

import os
import subprocess
import typing
from fractions import Fraction

import numpy as np
import pytest
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    divide,
    einsum,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
    transpose,
)
from generativeqc_compiler.tensor.native_dynamic import (
    cpu_linalg_include_guard,
    emit_cpu_function,
    emit_required_function,
)

if typing.TYPE_CHECKING:
    from pathlib import Path


def _build_contract_program(o: int = 3, v: int = 5, q: int = 2) -> Program:
    """Exercise direct, direct-swap, batched (NN/NT/TN/TT), packed, GEMV, dot, and elementwise."""
    occ = IndexSpace("occupied", "occupied", o)
    virt = IndexSpace("virtual", "virtual", v)
    aux = IndexSpace("batch", "batch", q)
    oi, oj = Index("i", occ), Index("j", occ)
    va, vb = Index("a", virt), Index("b", virt)
    qa = Index("q", aux)

    a_ov = input_tensor("a_ov", TensorSpec((oi, va), role="input"))
    b_vv = input_tensor("b_vv", TensorSpec((va, vb), role="input"))
    c_vo = input_tensor("c_vo", TensorSpec((va, oi), role="input"))
    t_qov = input_tensor("t_qov", TensorSpec((qa, oi, va), role="input"))
    t_qvo = input_tensor("t_qvo", TensorSpec((qa, va, oi), role="input"))
    u_qvv = input_tensor("u_qvv", TensorSpec((qa, va, vb), role="input"))
    w_ovov = input_tensor("w_ovov", TensorSpec((oi, va, oj, vb), role="input"))
    vec_v = input_tensor("vec_v", TensorSpec((va,), role="input"))
    denom = input_tensor("denom", TensorSpec((oi, va), role="input"))

    # 1. Direct GEMM (NN, TN, NT, TT) and Direct-Swap GEMM (NN, NT, TN, TT)
    gemm_nn = einsum("ia,ab->ib", a_ov, b_vv, coefficient=Fraction(-3, 2))
    gemm_tn = einsum("ai,ab->ib", c_vo, b_vv, coefficient=Fraction(1, 2))
    gemm_nt = einsum("ia,ba->ib", a_ov, b_vv, coefficient=Fraction(3, 4))
    gemm_tt = einsum("ai,ba->ib", c_vo, b_vv, coefficient=Fraction(-1, 3))
    gemm_swap_nn = einsum("ia,ab->bi", a_ov, b_vv, coefficient=Fraction(5, 4))
    gemm_swap_nt = einsum("ia,ba->bi", a_ov, b_vv, coefficient=Fraction(-1, 5))
    gemm_swap_tn = einsum("ai,ab->bi", c_vo, b_vv, coefficient=Fraction(2, 5))
    gemm_swap_tt = einsum("ai,ba->bi", c_vo, b_vv, coefficient=Fraction(-3, 7))
    # Large square GEMM (v x v @ v x v) with tb='N' and tb='T' to exceed kTile=64 & OpenMP threshold
    big_nn = einsum("ab,bc->ac", b_vv, b_vv, coefficient=Fraction(1, 2))
    big_nt = einsum("ab,cb->ac", b_vv, b_vv, coefficient=Fraction(-1, 2))
    # 2. Batched GEMM (direct & swap, NN/NT/TN/TT so tb=='T' runs inside dynamic_dgemm_seq)
    bat_nn = einsum("qia,qab->qib", t_qov, u_qvv, coefficient=Fraction(2, 3))
    bat_nt = einsum("qia,qba->qib", t_qov, u_qvv, coefficient=Fraction(-1, 4))
    bat_tn = einsum("qai,qab->qib", t_qvo, u_qvv, coefficient=Fraction(3, 5))
    bat_tt = einsum("qai,qba->qib", t_qvo, u_qvv, coefficient=Fraction(-2, 7))
    bat_swap_nt = einsum("qia,qba->qbi", t_qov, u_qvv, coefficient=Fraction(-1, 2))
    # 3. Pack-on-the-fly 4D GEMM (non-contiguous A, B, and C permutations)
    packed_4d = einsum("iajb,bc->jcia", w_ovov, b_vv, coefficient=Fraction(7, 8))
    # 4. GEMV (n=1 and m=1) & flat scalar dot product
    gemv_r = einsum("ia,a->i", a_ov, vec_v, coefficient=Fraction(3, 5))
    gemv_l = einsum("a,ab->b", vec_v, b_vv, coefficient=Fraction(-2, 7))
    dot_s = einsum("ia,ia->", a_ov, gemm_nn, coefficient=Fraction(1, 2))
    # 5. Elementwise (add, multiply, divide), broadcast, transpose, reduce
    sum_ov = add(
        gemm_nn,
        gemm_tn,
        gemm_nt,
        gemm_tt,
        coefficients=(1, -1, Fraction(1, 2), 1),
    )
    sum_swap = add(
        gemm_swap_nn,
        gemm_swap_nt,
        gemm_swap_tn,
        gemm_swap_tt,
        coefficients=(1, 1, 1, 1),
    )
    sum_bat = add(bat_nn, bat_nt, bat_tn, bat_tt, coefficients=(1, 1, 1, 1))
    quot = divide(multiply(sum_ov, a_ov), denom)
    bcast = broadcast(vec_v, (oi, va), (1,))
    tr_vo = transpose(add(quot, bcast, coefficients=(1, Fraction(1, 4))), (1, 0))
    red_o = reduce_sum(quot, (1,))

    return Program(
        {
            "gemm_nn": gemm_nn,
            "sum_swap": sum_swap,
            "big_nn": big_nn,
            "big_nt": big_nt,
            "sum_bat": sum_bat,
            "bat_swap_nt": bat_swap_nt,
            "packed_4d": packed_4d,
            "gemv_r": gemv_r,
            "gemv_l": gemv_l,
            "dot_s": dot_s,
            "tr_vo": tr_vo,
            "red_o": red_o,
        }
    )


def _format_array(name: str, arr: np.ndarray) -> str:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    return f"const double {name}[]={{" + ",".join(float(x).hex() for x in flat) + "};"


@pytest.mark.parametrize("with_openmp", (False, True))
def test_native_dynamic_cpu_gemm_parity_zero_extents_exceptions_and_library_hook(
    tmp_path: Path, native_cxx: typing.Any, with_openmp: bool
) -> None:
    """Verify numerical parity, OpenMP execution, zero extents, exceptions, and cpu_gemm hook."""
    program = _build_contract_program(o=3, v=5, q=2)
    input_names = (
        "a_ov",
        "b_vv",
        "c_vo",
        "t_qov",
        "t_qvo",
        "u_qvv",
        "w_ovov",
        "vec_v",
        "denom",
    )
    output_names = tuple(program.outputs)
    required_fn = emit_required_function(
        program, "probe_arena_elements", batch_dim=True
    )
    cpu_fn = emit_cpu_function(
        program,
        "run_probe_cpu",
        "ProbeOutputs",
        input_overrides={name: f"inputs.{name}" for name in input_names},
        batch_dim=True,
        output_fields=output_names,
    )
    assert "dynamic_dgemm" in cpu_fn
    assert "new double" not in cpu_fn

    # Evaluate independent TensorIR reference at o=4, v=7, q=3 (exact fast reference)
    # and ALSO execute a large OpenMP-triggering shape (o=20, v=70, q=4 -> v>kTile=64,
    # v^3=343,000>262,144, q*o*v*v=392,000>65,536, o*o*v*v=1,960,000>32,768) checked
    # against an exact closed-form analytical matrix in C++.
    o_eval, v_eval, q_eval = 4, 7, 3
    ref_program = _build_contract_program(o=o_eval, v=v_eval, q=q_eval)
    rng = np.random.default_rng(20261226)
    feeds = {
        "a_ov": rng.normal(size=(o_eval, v_eval)),
        "b_vv": rng.normal(size=(v_eval, v_eval)),
        "c_vo": rng.normal(size=(v_eval, o_eval)),
        "t_qov": rng.normal(size=(q_eval, o_eval, v_eval)),
        "t_qvo": rng.normal(size=(q_eval, v_eval, o_eval)),
        "u_qvv": rng.normal(size=(q_eval, v_eval, v_eval)),
        "w_ovov": rng.normal(size=(o_eval, v_eval, o_eval, v_eval)),
        "vec_v": rng.normal(size=(v_eval,)),
        "denom": rng.uniform(0.5, 2.0, size=(o_eval, v_eval)),
    }
    expected = execute(ref_program, feeds).outputs

    header_code = "\n".join(
        [
            "#include <algorithm>",
            "#include <atomic>",
            "#include <cassert>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cstdlib>",
            "#include <initializer_list>",
            "#include <limits>",
            "#include <new>",
            "#include <stdexcept>",
            "#include <string>",
            "#include <vector>",
            "static std::atomic<bool> g_track_heap{false};",
            "static std::atomic<std::size_t> g_heap_allocs{0};",
            "void* operator new(std::size_t bytes) {",
            "  if (g_track_heap.load(std::memory_order_relaxed))",
            "    g_heap_allocs.fetch_add(1, std::memory_order_relaxed);",
            "  if (void* p = std::malloc(bytes ? bytes : 1)) return p;",
            "  throw std::bad_alloc();",
            "}",
            "void operator delete(void* p) noexcept { std::free(p); }",
            "void operator delete(void* p, std::size_t) noexcept { std::free(p); }",
            "void* operator new[](std::size_t n) { return ::operator new(n); }",
            "void operator delete[](void* p) noexcept { ::operator delete(p); }",
            "void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }",
            "#ifdef _OPENMP",
            "#include <omp.h>",
            "#endif",
            "#ifdef TEST_MOCK_CPU_LINALG",
            "#define GENERATIVEQC_BUILDING_LIBRARY 1",
            "#define GENERATIVEQC_TENSOR_CPU_LINALG_HPP 1",
            "namespace generativeqc::tensor {",
            "inline std::atomic<int> g_mock_gemm_calls{0};",
            "inline std::atomic<bool> g_mock_throw_in_batched_omp{false};",
            "inline void cpu_gemm(char ta, char tb, std::size_t m, std::size_t n, std::size_t k,",
            "                     const double* a, const double* b, double* c, double alpha, double beta) {",
            "  g_mock_gemm_calls.fetch_add(1, std::memory_order_relaxed);",
            "  if (g_mock_throw_in_batched_omp.load(std::memory_order_relaxed) && std::abs(alpha - (2.0 / 3.0)) < 1e-12)",
            '    throw std::length_error("mock cpu_gemm batched length error");',
            "  for (std::size_t i = 0; i < m; ++i) {",
            "    for (std::size_t j = 0; j < n; ++j) {",
            "      double acc = 0.0;",
            "      for (std::size_t p = 0; p < k; ++p) {",
            "        const double av = (ta == 'N') ? a[i * k + p] : a[p * m + i];",
            "        const double bv = (tb == 'N') ? b[p * n + j] : b[j * k + p];",
            "        acc += av * bv;",
            "      }",
            "      c[i * n + j] = (beta == 0.0 ? 0.0 : beta * c[i * n + j]) + alpha * acc;",
            "    }",
            "  }",
            "}",
            "}  // namespace generativeqc::tensor",
            "#endif",
            "#ifndef TEST_STANDALONE_LOCAL_HELPERS",
            cpu_linalg_include_guard().replace(
                '#include "tensor/cpu_linalg.hpp"', "// header already mocked in test"
            ),
            "#endif",
            "namespace probe {",
            "inline std::size_t checked_add(std::size_t a, std::size_t b) {",
            '  if (a > std::numeric_limits<std::size_t>::max() - b) throw std::length_error("ovf");',
            "  return a + b;",
            "}",
            "inline std::size_t checked_product(std::initializer_list<std::size_t> xs) {",
            "  for (auto x : xs) if (x == 0) return 0;",
            "  std::size_t r = 1;",
            "  for (auto x : xs) {",
            '    if (x > std::numeric_limits<std::size_t>::max() / r) throw std::length_error("ovf");',
            "    r *= x;",
            "  }",
            "  return r;",
            "}",
            "struct Inputs {",
            *(f"  const double* {name}{{}};" for name in input_names),
            "};",
            "struct ProbeOutputs {",
            *(f"  const double* {name}{{}};" for name in output_names),
            "};",
            required_fn,
            cpu_fn,
            "}  // namespace probe",
            "int main() {",
            "  using namespace probe;",
            f"  const std::size_t o = {o_eval}, v = {v_eval}, q = {q_eval};",
            *(_format_array(name, feeds[name]) for name in input_names),
            *(_format_array(f"ref_{name}", expected[name]) for name in output_names),
            "  Inputs inputs{" + ",".join(input_names) + "};",
            "  const std::size_t arena_n = probe_arena_elements(o, v, q);",
            "  std::vector<double> arena(arena_n + 2, 42.0);",
            "  auto out = run_probe_cpu(o, v, q, inputs, arena.data() + 1, arena_n);",
            "  assert(arena.front() == 42.0 && arena.back() == 42.0);",
            "  auto check = [](const double* got, const double* ref, std::size_t n) {",
            "    for (std::size_t i = 0; i < n; ++i) {",
            "      const double tol = 1e-12 * std::fmax(1.0, std::abs(ref[i]));",
            "      assert(std::abs(got[i] - ref[i]) <= tol);",
            "    }",
            "  };",
            *(
                f"  check(out.{name}, ref_{name}, {int(np.asarray(expected[name]).size)});"
                for name in output_names
            ),
            "  // Large multi-tile / OpenMP-triggering analytical test (v=68 > kTile=64,",
            "  // v^3=314432 > 262144, q*o*v*v=147968 > 65536, o*o*v*v > 32768).",
            "  {",
            "    const std::size_t bo = 8, bv = 68, bq = 4;",
            "    std::vector<double> ba(bo * bv, 0.25);",
            "    std::vector<double> bb(bv * bv, 0.5);",
            "    std::vector<double> bc(bv * bo, 0.25);",
            "    std::vector<double> bt1(bq * bo * bv, 0.25);",
            "    std::vector<double> bt2(bq * bv * bo, 0.25);",
            "    std::vector<double> bu(bq * bv * bv, 0.5);",
            "    std::vector<double> bw(bo * bv * bo * bv, 0.125);",
            "    std::vector<double> bvec(bv, 0.5);",
            "    std::vector<double> bden(bo * bv, 2.0);",
            "    Inputs big_in{ba.data(), bb.data(), bc.data(), bt1.data(), bt2.data(), bu.data(), bw.data(), bvec.data(), bden.data()};",
            "    const std::size_t big_n = probe_arena_elements(bo, bv, bq);",
            "    std::vector<double> big_arena(big_n, std::numeric_limits<double>::quiet_NaN());",
            "    g_heap_allocs.store(0, std::memory_order_relaxed);",
            "    g_track_heap.store(true, std::memory_order_relaxed);",
            "    auto big_out = run_probe_cpu(bo, bv, bq, big_in, big_arena.data(), big_n);",
            "    g_track_heap.store(false, std::memory_order_relaxed);",
            "    assert(g_heap_allocs.load(std::memory_order_relaxed) == 0);",
            "    const double exp_big_nn = 0.5 * static_cast<double>(bv) * 0.25;",
            "    const double exp_big_nt = -0.5 * static_cast<double>(bv) * 0.25;",
            "    const double exp_bat_swap = -0.5 * static_cast<double>(bv) * 0.125;",
            "    for (std::size_t i = 0; i < bv * bv; ++i) {",
            "      assert(std::abs(big_out.big_nn[i] - exp_big_nn) <= 1e-12);",
            "      assert(std::abs(big_out.big_nt[i] - exp_big_nt) <= 1e-12);",
            "    }",
            "    for (std::size_t i = 0; i < bq * bo * bv; ++i) {",
            "      assert(std::abs(big_out.bat_swap_nt[i] - exp_bat_swap) <= 1e-12);",
            "    }",
            "  }",
            "  // Zero-extent safety including k=0 over NaN-filled arena (must zero-fill).",
            "  {",
            "    const double nan = std::numeric_limits<double>::quiet_NaN();",
            "    std::vector<double> z_arena(probe_arena_elements(0, v, q) + 1, nan);",
            "    (void)run_probe_cpu(0, v, q, inputs, z_arena.data(), z_arena.size());",
            "    const std::size_t z2_n = probe_arena_elements(o, 0, q);",
            "    std::vector<double> z_arena2(z2_n + 1, nan);",
            "    auto z2_out = run_probe_cpu(o, 0, q, inputs, z_arena2.data(), z_arena2.size());",
            "    for (std::size_t i = 0; i < o; ++i) assert(z2_out.gemv_r[i] == 0.0);",
            "    std::vector<double> z_arena3(probe_arena_elements(o, v, 0) + 1, nan);",
            "    (void)run_probe_cpu(o, v, 0, inputs, z_arena3.data(), z_arena3.size());",
            "  }",
            "  // Zero-denominator exception precedence even when quot[0] overflows to inf.",
            "  {",
            f"    std::vector<double> bad_denom({o_eval * v_eval}, 1.0);",
            "    bad_denom[0] = 1.0e-320;",
            "    bad_denom[3] = 0.0;",
            "    Inputs bad = inputs; bad.denom = bad_denom.data();",
            "    bool caught = false;",
            "    try { (void)run_probe_cpu(o, v, q, bad, arena.data() + 1, arena_n); }",
            '    catch (const std::runtime_error& e) { caught = std::string(e.what()).find("zero") != std::string::npos; }',
            "    assert(caught);",
            "  }",
            "  // Nonfinite input detection inside GEMM output.",
            "  {",
            f"    std::vector<double> nan_a({o_eval * v_eval}, 1.0);",
            "    nan_a[2] = std::numeric_limits<double>::quiet_NaN();",
            "    Inputs bad = inputs; bad.a_ov = nan_a.data();",
            "    bool caught = false;",
            "    try { (void)run_probe_cpu(o, v, q, bad, arena.data() + 1, arena_n); }",
            '    catch (const std::runtime_error& e) { caught = std::string(e.what()).find("nonfinite") != std::string::npos; }',
            "    assert(caught);",
            "  }",
            "#ifdef TEST_MOCK_CPU_LINALG",
            "  assert(::generativeqc::tensor::g_mock_gemm_calls.load() >= 15);",
            "  // Verify exception thrown inside OpenMP batched GEMM is caught and rethrown cleanly.",
            "  {",
            "    const std::size_t bo = 8, bv = 68, bq = 4;",
            "    std::vector<double> ba(bo * bv, 0.25), bb(bv * bv, 0.5), bc(bv * bo, 0.25);",
            "    std::vector<double> bt1(bq * bo * bv, 0.25), bt2(bq * bv * bo, 0.25), bu(bq * bv * bv, 0.5);",
            "    std::vector<double> bw(bo * bv * bo * bv, 0.125), bvec(bv, 0.5), bden(bo * bv, 2.0);",
            "    Inputs big_in{ba.data(), bb.data(), bc.data(), bt1.data(), bt2.data(), bu.data(), bw.data(), bvec.data(), bden.data()};",
            "    const std::size_t big_n = probe_arena_elements(bo, bv, bq);",
            "    std::vector<double> big_arena(big_n, 0.0);",
            "    ::generativeqc::tensor::g_mock_throw_in_batched_omp.store(true);",
            "    bool caught_len = false;",
            "    std::string caught_msg;",
            "    try { (void)run_probe_cpu(bo, bv, bq, big_in, big_arena.data(), big_n); }",
            "    catch (const std::length_error& e) { caught_len = true; caught_msg = e.what(); }",
            "    ::generativeqc::tensor::g_mock_throw_in_batched_omp.store(false);",
            "    assert(caught_len);",
            "#ifdef _OPENMP",
            '    assert(caught_msg.find("CPU batched GEMM") != std::string::npos);',
            "#else",
            '    assert(caught_msg.find("mock cpu_gemm batched") != std::string::npos);',
            "#endif",
            "  }",
            "#endif",
            "  return 0;",
            "}",
        ]
    )
    tag = "omp" if with_openmp else "seq"
    cpp_path = tmp_path / f"probe_{tag}.cpp"
    cpp_path.write_text(header_code, encoding="utf-8")
    base_args = [
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wshadow",
        "-Werror",
    ]
    if with_openmp:
        base_args.append("-fopenmp")
    link_args = ("-fopenmp",) if with_openmp else ()
    # 1. Shared header helpers + built-in blocked DGEMM
    exe_shared = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"probe_shared_{tag}",
        compile_args=tuple(base_args),
        link_args=link_args,
    )
    run_env = (
        {**os.environ, "OMP_NUM_THREADS": "2"} if with_openmp else dict(os.environ)
    )
    subprocess.run([str(exe_shared)], check=True, timeout=30, env=run_env)
    # 2. Standalone local helpers (no cpu_linalg_include_guard) under -Wshadow -Werror
    exe_local = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"probe_local_{tag}",
        compile_args=(*base_args, "-DTEST_STANDALONE_LOCAL_HELPERS"),
        link_args=link_args,
    )
    subprocess.run([str(exe_local)], check=True, timeout=30, env=run_env)
    # 3. Library-build cpu_gemm dispatch + OpenMP batched exception propagation
    # Test under both multi-thread OpenMP and OMP_NUM_THREADS=1 (CI default).
    exe_lib = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"probe_lib_{tag}",
        compile_args=(*base_args, "-DTEST_MOCK_CPU_LINALG"),
        link_args=link_args,
    )
    subprocess.run([str(exe_lib)], check=True, timeout=30, env=run_env)
    if with_openmp:
        subprocess.run(
            [str(exe_lib)],
            check=True,
            timeout=30,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )


@pytest.mark.parametrize("with_openmp", [False, True])
def test_native_dynamic_cpu_coalesced_ops_and_gemm_beta_accum_parity(
    tmp_path: Path, native_cxx: typing.Any, with_openmp: bool
) -> None:
    """Verify coalesced transpose, vectorized reduce/broadcast/slice/scatter,
    hoisted indexed ops, and beta!=0 GEMM-add accumulation on executable C++."""
    from generativeqc_compiler.tensor import (
        runtime_indexed_scatter_add,
        runtime_indexed_select,
        scatter_add,
        slice_tensor,
    )

    def build_ops_program(o_sz: int, v_sz: int, q_sz: int) -> Program:
        o_sp = IndexSpace("occ", "occupied", o_sz)
        v_sp = IndexSpace("virt", "virtual", v_sz)
        q_sp = IndexSpace("batch", "batch", q_sz)
        orb_sp = IndexSpace("orb", "orbital", o_sz + v_sz)
        o0, o1 = Index("o0", o_sp), Index("o1", o_sp)
        v0, v1 = Index("v0", v_sp), Index("v1", v_sp)
        q0 = Index("q0", q_sp)
        f0 = Index("f0", orb_sp)

        sc = input_tensor("sc", TensorSpec((), role="input"))
        vec_v = input_tensor("vec_v", TensorSpec((v0,), role="input"))
        vec_o = input_tensor("vec_o", TensorSpec((o0,), role="input"))
        mat_ov = input_tensor("mat_ov", TensorSpec((o0, v0), role="input"))
        mat_vv = input_tensor("mat_vv", TensorSpec((v0, v1), role="input"))
        mat_vo = input_tensor("mat_vo", TensorSpec((v0, o0), role="input"))
        seed_ov = input_tensor("seed_ov", TensorSpec((o0, v0), role="input"))
        t3 = input_tensor("t3", TensorSpec((q0, o0, v0), role="input"))
        t4 = input_tensor("t4", TensorSpec((o0, o1, v0, v1), role="input"))
        full_fv = input_tensor("full_fv", TensorSpec((f0, v0), role="input"))
        idx_map = input_tensor(
            "idx_map", TensorSpec((q0,), dtype="int64", role="input")
        )

        # 1. Transposes: 2D (1,0), batched 3D (0,2,1), innermost-contiguous 4D (1,0,2,3),
        #    and general 4D (2,0,3,1).
        tr_2d = transpose(mat_ov, (1, 0))
        tr_3d = transpose(t3, (0, 2, 1))
        tr_4d_inner = transpose(t4, (1, 0, 2, 3))
        tr_4d_gen = transpose(t4, (2, 0, 3, 1))

        # 2. Reductions: full, trailing, leading, and middle-axis.
        red_full = reduce_sum(mat_ov, (0, 1))
        red_trail = reduce_sum(mat_ov, (1,))
        red_lead = reduce_sum(t3, (0,))
        red_mid = reduce_sum(t3, (1,))

        # 3. Broadcasts: scalar, trailing-contiguous, leading-contiguous, general.
        bc_scalar = broadcast(sc, (o0, v0), ())
        bc_trail = broadcast(vec_v, (o0, v0), (1,))
        bc_lead = broadcast(vec_o, (o0, v0), (0,))
        bc_gen = broadcast(vec_o, (q0, o0, v0), (1,))

        # 4. Slice (full trailing axis) + scatter_add (contiguous positions).
        sl_occ = slice_tensor(full_fv, ((0, o_sz), (0, v_sz)))
        sc_add = scatter_add(mat_ov, 0, tuple(range(o_sz)), f0)

        # 5. Runtime indexed select & scatter_add (1D, leading contiguous & middle axis).
        sel_1d = runtime_indexed_select(vec_o, ((0, idx_map),), q0)
        sel_lead = runtime_indexed_select(mat_ov, ((0, idx_map),), q0)
        sel_mid = runtime_indexed_select(t3, ((1, idx_map),), q0)
        scat_1d = runtime_indexed_scatter_add(sel_1d, ((0, idx_map),), (o0,))
        scat_lead = runtime_indexed_scatter_add(t3, ((0, idx_map),), (o0, o1, v0))

        # 6. beta != 0 direct-GEMM accumulation into add (all-GEMM, seeded,
        #    direct-swap, and batched).
        g1 = einsum("ik,kj->ij", mat_ov, mat_vv, coefficient=Fraction(3, 2))
        g2 = einsum("ik,jk->ij", mat_ov, mat_vv, coefficient=Fraction(-1, 2))
        add_all_gemm = add(g1, g2, coefficients=(2, 1))

        g3 = einsum("ik,kj->ij", mat_ov, mat_vv, coefficient=1)
        g4 = einsum("ik,jk->ij", mat_ov, mat_vv, coefficient=Fraction(1, 4))
        add_seeded_gemm = add(seed_ov, g3, g4, coefficients=(1, -1, 2))

        g_swap1 = einsum("ik,jk->ji", mat_ov, mat_vv, coefficient=Fraction(1, 2))
        g_swap2 = einsum("ik,kj->ji", mat_ov, mat_vv, coefficient=Fraction(-3, 4))
        add_swap_gemm = add(mat_vo, g_swap1, g_swap2, coefficients=(1, 2, -1))

        g_bat1 = einsum("qik,qjk->qij", t3, t3, coefficient=1)
        g_bat2 = einsum("qik,qjk->qij", t3, t3, coefficient=Fraction(-1, 4))
        add_batched_gemm = add(g_bat1, g_bat2, coefficients=(1, 2))

        # 7. Seeded GEMM-add where k = o_sz (tests dk == 0 preserving seed when o=0).
        g_k_occ = einsum("ik,kj->ij", mat_vo, mat_ov, coefficient=1)
        add_k_occ = add(mat_vv, g_k_occ, coefficients=(1, 1))

        return Program(
            {
                "tr_2d": tr_2d,
                "tr_3d": tr_3d,
                "tr_4d_inner": tr_4d_inner,
                "tr_4d_gen": tr_4d_gen,
                "red_full": red_full,
                "red_trail": red_trail,
                "red_lead": red_lead,
                "red_mid": red_mid,
                "bc_scalar": bc_scalar,
                "bc_trail": bc_trail,
                "bc_lead": bc_lead,
                "bc_gen": bc_gen,
                "sl_occ": sl_occ,
                "sc_add": sc_add,
                "sel_1d": sel_1d,
                "sel_lead": sel_lead,
                "sel_mid": sel_mid,
                "scat_1d": scat_1d,
                "scat_lead": scat_lead,
                "add_all_gemm": add_all_gemm,
                "add_seeded_gemm": add_seeded_gemm,
                "add_swap_gemm": add_swap_gemm,
                "add_batched_gemm": add_batched_gemm,
                "add_k_occ": add_k_occ,
            }
        )

    rep_program = build_ops_program(2, 3, 2)
    input_names = (
        "sc",
        "vec_v",
        "vec_o",
        "mat_ov",
        "mat_vv",
        "mat_vo",
        "seed_ov",
        "t3",
        "t4",
        "full_fv",
        "idx_map",
    )
    output_names = tuple(rep_program.outputs.keys())
    input_overrides = {name: f"inputs.{name}" for name in input_names}
    required_fn = emit_required_function(
        rep_program, "ops_arena_elements", batch_dim=True
    )
    cpu_fn = emit_cpu_function(
        rep_program,
        "run_ops_cpu",
        "OpsOutputs",
        input_overrides=input_overrides,
        batch_dim=True,
        output_fields=output_names,
    )

    # Evaluate at non-tile-multiple extents (v=19 > 16, o*v > 256 on large check).
    o_eval, v_eval, q_eval = 5, 19, 4
    ref_program = build_ops_program(o_eval, v_eval, q_eval)
    rng = np.random.default_rng(20261227)
    feeds: dict[str, np.ndarray] = {
        "sc": np.array(2.75, dtype=np.float64),
        "vec_v": rng.normal(size=(v_eval,)),
        "vec_o": rng.normal(size=(o_eval,)),
        "mat_ov": rng.normal(size=(o_eval, v_eval)),
        "mat_vv": rng.normal(size=(v_eval, v_eval)),
        "mat_vo": rng.normal(size=(v_eval, o_eval)),
        "seed_ov": rng.normal(size=(o_eval, v_eval)),
        "t3": rng.normal(size=(q_eval, o_eval, v_eval)),
        "t4": rng.normal(size=(o_eval, o_eval, v_eval, v_eval)),
        "full_fv": rng.normal(size=(o_eval + v_eval, v_eval)),
        "idx_map": np.array([3, 1, 3, 0], dtype=np.int64),
    }
    expected = execute(ref_program, feeds).outputs

    def _fmt_i64(name: str, arr: np.ndarray) -> str:
        vals = ", ".join(f"{int(x)}LL" for x in arr.ravel())
        return f"  const std::int64_t {name}[] = {{{vals}}};"

    cpp_code = "\n".join(
        [
            "#include <algorithm>",
            "#include <cassert>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <initializer_list>",
            "#include <limits>",
            "#include <stdexcept>",
            "#include <vector>",
            "#ifdef _OPENMP",
            "#include <omp.h>",
            "#endif",
            cpu_linalg_include_guard().replace(
                '#include "tensor/cpu_linalg.hpp"', "// standalone test"
            ),
            "namespace ops_probe {",
            "inline std::size_t checked_add(std::size_t a, std::size_t b) {",
            '  if (a > std::numeric_limits<std::size_t>::max() - b) throw std::length_error("ovf");',
            "  return a + b;",
            "}",
            "inline std::size_t checked_product(std::initializer_list<std::size_t> xs) {",
            "  for (auto x : xs) if (x == 0) return 0;",
            "  std::size_t r = 1;",
            "  for (auto x : xs) {",
            '    if (x > std::numeric_limits<std::size_t>::max() / r) throw std::length_error("ovf");',
            "    r *= x;",
            "  }",
            "  return r;",
            "}",
            "struct Inputs {",
            *(
                f"  const {'std::int64_t' if name == 'idx_map' else 'double'}* {name}{{}};"
                for name in input_names
            ),
            "};",
            "struct OpsOutputs {",
            *(f"  const double* {name}{{}};" for name in output_names),
            "};",
            required_fn,
            cpu_fn,
            "}  // namespace ops_probe",
            "int main() {",
            "  using namespace ops_probe;",
            f"  const std::size_t o = {o_eval}, v = {v_eval}, q = {q_eval};",
            *(
                _fmt_i64(name, feeds[name])
                if name == "idx_map"
                else _format_array(name, feeds[name])
                for name in input_names
            ),
            *(_format_array(f"ref_{name}", expected[name]) for name in output_names),
            "  Inputs inputs{" + ",".join(input_names) + "};",
            "  const std::size_t arena_n = ops_arena_elements(o, v, q);",
            "  std::vector<double> arena(arena_n + 2, 13.0);",
            "  auto out = run_ops_cpu(o, v, q, inputs, arena.data() + 1, arena_n);",
            "  assert(arena.front() == 13.0 && arena.back() == 13.0);",
            "  auto check = [](const double* got, const double* ref, std::size_t n) {",
            "    for (std::size_t i = 0; i < n; ++i) {",
            "      const double tol = 1e-12 * std::fmax(1.0, std::abs(ref[i]));",
            "      assert(std::abs(got[i] - ref[i]) <= tol);",
            "    }",
            "  };",
            *(
                f"  check(out.{name}, ref_{name}, {int(np.asarray(expected[name]).size)});"
                for name in output_names
            ),
            "  // Empty occupied extent (o=0, q=0): verifies dk==0 with beta==1.0 preserves mat_vv.",
            "  {",
            "    const std::size_t z_o = 0, z_v = 4, z_q = 0;",
            "    std::vector<double> z_sc{1.5}, z_vv(z_v * z_v, 3.25), z_vecv(z_v, 1.0);",
            "    std::vector<double> z_full(z_v * z_v, 2.0);",
            "    Inputs zin{z_sc.data(), z_vecv.data(), nullptr, nullptr, z_vv.data(), nullptr, nullptr, nullptr, nullptr, z_full.data(), nullptr};",
            "    const std::size_t zan = ops_arena_elements(z_o, z_v, z_q);",
            "    std::vector<double> z_arena(zan, 0.0);",
            "    auto zout = run_ops_cpu(z_o, z_v, z_q, zin, z_arena.data(), zan);",
            "    for (std::size_t i = 0; i < z_v * z_v; ++i) assert(zout.add_k_occ[i] == 3.25);",
            "    assert(zout.red_full[0] == 0.0);",
            "  }",
            "  // Leading reduce width > 256 (kColTile=256 + tail) + OpenMP thresholds.",
            "  {",
            "    const std::size_t bo = 16, bv = 20, bq = 6;",
            "    std::vector<double> b_sc{2.0}, b_vecv(bv, 0.5), b_veco(bo, 0.25);",
            "    std::vector<double> b_ov(bo * bv, 1.0), b_vv(bv * bv, 0.25), b_vo(bv * bo, 0.5);",
            "    std::vector<double> b_seed(bo * bv, 3.0), b_t3(bq * bo * bv, 1.5);",
            "    std::vector<double> b_t4(bo * bo * bv * bv, 0.125), b_full((bo + bv) * bv, 2.0);",
            "    std::vector<std::int64_t> b_idx(bq, 2);",
            "    Inputs bin{b_sc.data(), b_vecv.data(), b_veco.data(), b_ov.data(), b_vv.data(), b_vo.data(), b_seed.data(), b_t3.data(), b_t4.data(), b_full.data(), b_idx.data()};",
            "    const std::size_t ban = ops_arena_elements(bo, bv, bq);",
            "    std::vector<double> b_arena(ban, 0.0);",
            "    auto bout = run_ops_cpu(bo, bv, bq, bin, b_arena.data(), ban);",
            "    // red_lead sums bq=6 copies of 1.5 over bo*bv = 320 (> 256) columns.",
            "    for (std::size_t i = 0; i < bo * bv; ++i) assert(std::abs(bout.red_lead[i] - 9.0) <= 1e-12);",
            "  }",
            "  // Out-of-bounds runtime index rejects cleanly.",
            "  {",
            "    std::vector<std::int64_t> bad_idx{0, 99, 0, 0};",
            "    Inputs bad_in = inputs;",
            "    bad_in.idx_map = bad_idx.data();",
            "    bool caught = false;",
            "    try {",
            "      (void)run_ops_cpu(o, v, q, bad_in, arena.data() + 1, arena_n);",
            "    } catch (const std::runtime_error&) { caught = true; }",
            "    assert(caught);",
            "  }",
            "  return 0;",
            "}",
        ]
    )
    tag = "omp" if with_openmp else "seq"
    cpp_path = tmp_path / f"ops_probe_{tag}.cpp"
    cpp_path.write_text(cpp_code, encoding="utf-8")
    compile_args = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Wshadow",
        "-Werror",
    ]
    if with_openmp:
        compile_args.append("-fopenmp")
    link_args = ("-fopenmp",) if with_openmp else ()
    exe = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"ops_probe_{tag}",
        compile_args=tuple(compile_args),
        link_args=link_args,
    )
    run_env = (
        {**os.environ, "OMP_NUM_THREADS": "2"} if with_openmp else dict(os.environ)
    )
    subprocess.run([str(exe)], check=True, timeout=30, env=run_env)


def test_native_dynamic_cpu_gemm_beta_validation() -> None:
    """Fail closed on unsupported beta literals or packed GEMM with beta != 0."""
    from generativeqc_compiler.tensor.native_dynamic_cpu import (
        _classify_cpu_gemm,
        _emit_cpu_einsum_gemm,
    )

    o_sp = IndexSpace("occ", "occupied", 2)
    v_sp = IndexSpace("virt", "virtual", 3)
    o0, o1 = Index("o0", o_sp), Index("o1", o_sp)
    v0, v1 = Index("v0", v_sp), Index("v1", v_sp)
    a = input_tensor("a", TensorSpec((o0, v0), role="input"))
    b = input_tensor("b", TensorSpec((v0, v1), role="input"))
    c_direct = einsum("ik,kj->ij", a, b)
    a4 = input_tensor("a4", TensorSpec((o0, v0, o1), role="input"))
    b4 = input_tensor("b4", TensorSpec((v0, v1), role="input"))
    c_packed = einsum("ikj,kl->ijl", a4, b4)

    for node in (c_direct, c_packed):
        for idx, n in enumerate(Program({"out": node}).nodes):
            object.__setattr__(n, "_emit_index", idx)
    cls_direct = _classify_cpu_gemm(c_direct)
    cls_packed = _classify_cpu_gemm(c_packed)
    assert cls_direct is not None
    assert cls_packed is not None and (cls_packed[3] or cls_packed[4] or cls_packed[6])
    names = {0: "a", 1: "b"}
    with pytest.raises(ValueError, match="unsupported CPU einsum GEMM beta"):
        _emit_cpu_einsum_gemm(c_direct, "out", "sz", names, cls_direct, beta="2.0")
    with pytest.raises(ValueError, match="stack-tiled CPU einsum GEMM"):
        _emit_cpu_einsum_gemm(c_packed, "out", "sz", names, cls_packed, beta="1.0")
