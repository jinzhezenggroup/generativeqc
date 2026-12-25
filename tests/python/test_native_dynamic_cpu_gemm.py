"""Executable compiler tests for universal native_dynamic_cpu GEMM/OpenMP lowering."""

from __future__ import annotations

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
    """Exercise direct, direct-swap, batched, packed, GEMV, dot, divide, broadcast, transpose."""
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
    u_qvv = input_tensor("u_qvv", TensorSpec((qa, va, vb), role="input"))
    w_ovov = input_tensor("w_ovov", TensorSpec((oi, va, oj, vb), role="input"))
    vec_v = input_tensor("vec_v", TensorSpec((va,), role="input"))
    denom = input_tensor("denom", TensorSpec((oi, va), role="input"))

    # 1. Direct GEMM (NN, alpha = -3/2)
    gemm_nn = einsum("ia,ab->ib", a_ov, b_vv, coefficient=Fraction(-3, 2))
    # 2. Direct-swap GEMM (output is n+m instead of m+n, NT/TN/TT coverage)
    gemm_swap = einsum("ia,ab->bi", a_ov, b_vv, coefficient=Fraction(5, 4))
    gemm_tn = einsum("ai,ab->ib", c_vo, b_vv, coefficient=Fraction(1, 2))
    gemm_nt = einsum("ia,ba->ib", a_ov, b_vv, coefficient=Fraction(3, 4))
    gemm_tt = einsum("ai,ba->ib", c_vo, b_vv, coefficient=Fraction(-1, 3))
    # 3. Direct & direct-swap batched GEMM
    bat_dir = einsum("qia,qab->qib", t_qov, u_qvv, coefficient=Fraction(2, 3))
    bat_swap = einsum("qia,qab->qbi", t_qov, u_qvv, coefficient=Fraction(-1, 2))
    # 4. Pack-on-the-fly 4D GEMM (non-contiguous A, B, and C permutations)
    packed_4d = einsum("iajb,bc->jcia", w_ovov, b_vv, coefficient=Fraction(7, 8))
    # 5. GEMV (n=1 and m=1) & flat scalar dot product
    gemv_r = einsum("ia,a->i", a_ov, vec_v, coefficient=Fraction(3, 5))
    gemv_l = einsum("a,ab->b", vec_v, b_vv, coefficient=Fraction(-2, 7))
    dot_s = einsum("ia,ia->", a_ov, gemm_nn, coefficient=Fraction(1, 2))
    # 6. Elementwise (add, multiply, divide), broadcast, transpose, reduce
    sum_ov = add(
        gemm_nn,
        gemm_tn,
        gemm_nt,
        gemm_tt,
        coefficients=(1, -1, Fraction(1, 2), 1),
    )
    quot = divide(multiply(sum_ov, a_ov), denom)
    bcast = broadcast(vec_v, (oi, va), (1,))
    tr_vo = transpose(add(quot, bcast, coefficients=(1, Fraction(1, 4))), (1, 0))
    red_o = reduce_sum(quot, (1,))

    return Program(
        {
            "gemm_nn": gemm_nn,
            "gemm_swap": gemm_swap,
            "bat_dir": bat_dir,
            "bat_swap": bat_swap,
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
    """Verify numerical parity, zero extents, divide/NaN guards, and cpu_gemm hook."""
    program = _build_contract_program(o=3, v=5, q=2)
    input_names = (
        "a_ov",
        "b_vv",
        "c_vo",
        "t_qov",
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
    assert "DynScratch" in cpu_fn

    # Evaluate independent TensorIR reference at larger non-representative shape
    # (o=9, v=11, q=3 -> o*v=99 > kTile=64 and > OpenMP threshold) to exercise
    # multi-tile cache blocking and OpenMP parallelism.
    o_eval, v_eval, q_eval = 9, 11, 3
    ref_program = _build_contract_program(o=o_eval, v=v_eval, q=q_eval)
    rng = np.random.default_rng(20261226)
    feeds = {
        "a_ov": rng.normal(size=(o_eval, v_eval)),
        "b_vv": rng.normal(size=(v_eval, v_eval)),
        "c_vo": rng.normal(size=(v_eval, o_eval)),
        "t_qov": rng.normal(size=(q_eval, o_eval, v_eval)),
        "u_qvv": rng.normal(size=(q_eval, v_eval, v_eval)),
        "w_ovov": rng.normal(size=(o_eval, v_eval, o_eval, v_eval)),
        "vec_v": rng.normal(size=(v_eval,)),
        "denom": rng.uniform(0.5, 2.0, size=(o_eval, v_eval)),
    }
    expected = execute(ref_program, feeds).outputs

    # Compile and execute standalone (built-in blocked DGEMM) AND library-hook spy mode.
    header_code = "\n".join(
        [
            "#include <algorithm>",
            "#include <cassert>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <initializer_list>",
            "#include <limits>",
            "#include <stdexcept>",
            "#include <string>",
            "#include <vector>",
            "#ifdef TEST_MOCK_CPU_LINALG",
            "#define GENERATIVEQC_BUILDING_LIBRARY 1",
            "#define GENERATIVEQC_TENSOR_CPU_LINALG_HPP 1",
            "namespace generativeqc::tensor {",
            "inline int g_mock_gemm_calls = 0;",
            "inline void cpu_gemm(char ta, char tb, std::size_t m, std::size_t n, std::size_t k,",
            "                     const double* a, const double* b, double* c, double alpha, double beta) {",
            "  ++g_mock_gemm_calls;",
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
            cpu_linalg_include_guard().replace(
                '#include "tensor/cpu_linalg.hpp"', "// header already mocked in test"
            ),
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
            "  // Zero-extent safety (o=0, v=0, q=0).",
            "  {",
            "    std::vector<double> z_arena(probe_arena_elements(0, v, q) + 1, 0.0);",
            "    (void)run_probe_cpu(0, v, q, inputs, z_arena.data(), z_arena.size());",
            "    std::vector<double> z_arena2(probe_arena_elements(o, 0, q) + 1, 0.0);",
            "    (void)run_probe_cpu(o, 0, q, inputs, z_arena2.data(), z_arena2.size());",
            "    std::vector<double> z_arena3(probe_arena_elements(o, v, 0) + 1, 0.0);",
            "    (void)run_probe_cpu(o, v, 0, inputs, z_arena3.data(), z_arena3.size());",
            "  }",
            "  // Zero-denominator exception precedence over nonfinite.",
            "  {",
            f"    std::vector<double> bad_denom({o_eval * v_eval}, 1.0);",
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
            "  assert(::generativeqc::tensor::g_mock_gemm_calls >= 10);",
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
        "-Werror",
    ]
    if with_openmp:
        base_args.append("-fopenmp")
    link_args = ("-fopenmp",) if with_openmp else ()
    # 1. Standalone built-in blocked DGEMM mode
    exe_standalone = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"probe_standalone_{tag}",
        compile_args=tuple(base_args),
        link_args=link_args,
    )
    subprocess.run([str(exe_standalone)], check=True, timeout=30)
    # 2. Library-build cpu_gemm dispatch mode
    exe_lib = native_cxx.build_executable(
        [cpp_path],
        tmp_path / f"probe_lib_{tag}",
        compile_args=(*base_args, "-DTEST_MOCK_CPU_LINALG"),
        link_args=link_args,
    )
    subprocess.run([str(exe_lib)], check=True, timeout=30)
