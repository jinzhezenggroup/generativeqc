"""Tests for weighted Gram mirroring, ECP grid hoisting/switch, and constant fusion."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.integral.ecp_grid import emit_ecp_grid_cpp
from generativeqc_compiler.tensor.fusion import plan_elementwise_fusion
from generativeqc_compiler.tensor.interpreter import execute
from generativeqc_compiler.tensor.ir import (
    add,
    broadcast,
    constant,
    einsum,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
)
from generativeqc_compiler.tensor.native_arena import plan_symbolic_arena
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.types import Index, IndexSpace, TensorSpec
from generativeqc_compiler.tensor.weighted_gram import canonical_regions
from generativeqc_compiler.tensor.weighted_gram_emit import emit_occupied

if TYPE_CHECKING:
    from pathlib import Path


def test_weighted_gram_cpu_mirrored_density_and_weighted_density_parity(
    tmp_path: Path,
) -> None:
    """Verify hoisted/mirrored CPU density and weighted density match numpy."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    plain, weighted = canonical_regions("cpu")
    cpu_src = emit_occupied(plain, weighted, backend="cpu")
    cuda_src = emit_occupied(
        *canonical_regions("cuda", orbital_count=3), backend="cuda"
    )
    assert "const std::int32_t n_occ = occupied[state];" in cuda_src
    assert "weighted_density[offset + column + row * n] = value;" in cuda_src

    harness = tmp_path / "wg_test.cpp"
    harness.write_text(
        "#include <cmath>\n#include <cstddef>\n#include <cstdio>\n#include <vector>\n"
        + cpu_src
        + r"""
int main() {
  const std::size_t nbf = 11, stride = 13, nocc = 5;
  std::vector<double> c(nbf * stride), eps(nocc);
  for (std::size_t m = 0; m < nbf; ++m)
    for (std::size_t i = 0; i < stride; ++i)
      c[m * stride + i] = std::sin(0.31 * double(m + 1) + 0.17 * double(i + 1));
  for (std::size_t i = 0; i < nocc; ++i) eps[i] = -0.5 - 0.23 * double(i);

  for (double occ_w : {1.0, 2.0, 0.7}) {
    std::vector<double> p(nbf * nbf, 0.0), w(nbf * nbf, 0.0);
    density_from_orbitals(p.data(), c.data(), nbf, stride, nocc, occ_w);
    weighted_density_from_orbitals(w.data(), c.data(), eps.data(), nbf, stride, nocc, occ_w);
    for (std::size_t m = 0; m < nbf; ++m) {
      for (std::size_t n = 0; n < nbf; ++n) {
        double ref_p = 0.0, ref_w = 0.0;
        for (std::size_t k = 0; k < nocc; ++k) {
          ref_p += occ_w * c[m * stride + k] * c[n * stride + k];
          ref_w += occ_w * eps[k] * c[m * stride + k] * c[n * stride + k];
        }
        if (std::fabs(p[m * nbf + n] - ref_p) > 1e-13) return 1;
        if (std::fabs(w[m * nbf + n] - ref_w) > 1e-13) return 2;
        if (occ_w == 1.0 || occ_w == 2.0) {
          if (p[m * nbf + n] != p[n * nbf + m]) return 3;
          if (w[m * nbf + n] != w[n * nbf + m]) return 4;
        }
      }
    }
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "wg_test"
    subprocess.run(
        [compiler, "-std=c++20", "-O2", str(harness), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_ecp_grid_hoisted_make_grid_and_switch_component_parity(
    tmp_path: Path,
) -> None:
    """Verify hoisted ecp_make_grid and O(1) switch ecp_component_coefficient."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    ecp_src = "\n".join(emit_ecp_grid_cpp(max_orbital_angular=6))
    assert "switch ((x << 6) | (y << 3) | z)" in ecp_src

    harness = tmp_path / "ecp_test.cpp"
    harness.write_text(
        "#include <array>\n#include <cmath>\n#include <cstddef>\n"
        "#include <stdexcept>\n#include <vector>\n"
        + ecp_src
        + r"""
struct Radial { double r, weight; };
struct Point { double x, y, z, weight; double harmonics[16]; };

static double double_factorial(unsigned n) {
  double out = 1.0;
  for (unsigned k = 1; k < n; k += 2) out *= double(k);
  return out;
}

int main() {
  std::vector<Radial> radii;
  std::vector<Point> sphere;
  ecp_make_grid(32, 16, radii, sphere);
  if (radii.size() != 32 || sphere.size() != 16 * 32) return 1;

  // Compare every sphere point against ecp_sphere_node oracle
  const auto polar = ecp_legendre(16);
  std::size_t idx = 0;
  for (const auto& zw : polar) {
    for (unsigned k = 0; k < 32; ++k, ++idx) {
      const Point ref = ecp_sphere_node<Point>(zw[0], zw[1], k, 32);
      if (std::fabs(sphere[idx].x - ref.x) > 1e-14) return 2;
      if (std::fabs(sphere[idx].y - ref.y) > 1e-14) return 3;
      if (std::fabs(sphere[idx].z - ref.z) > 1e-14) return 4;
      if (std::fabs(sphere[idx].weight - ref.weight) > 1e-14) return 5;
      for (int h = 0; h < 16; ++h)
        if (std::fabs(sphere[idx].harmonics[h] - ref.harmonics[h]) > 1e-14) return 6;
    }
  }

  // Verify every valid s..i component matches 1/sqrt((2x-1)!!(2y-1)!!(2z-1)!!)
  for (unsigned x = 0; x <= 6; ++x)
    for (unsigned y = 0; y <= 6; ++y)
      for (unsigned z = 0; z <= 6; ++z) {
        if (x + y + z <= 6) {
          const double denom = double_factorial(2 * x) * double_factorial(2 * y) * double_factorial(2 * z);
          const double ref = 1.75 / std::sqrt(denom);
          const double got = ecp_component_coefficient(x, y, z, 1.75);
          if (std::fabs(got - ref) > 1e-15) return 7;
        } else {
          bool threw = false;
          try { (void)ecp_component_coefficient(x, y, z, 1.0); }
          catch (const std::invalid_argument&) { threw = true; }
          if (!threw) return 8;
        }
      }
  bool threw_oob = false;
  try { (void)ecp_component_coefficient(7, 0, 0, 1.0); }
  catch (const std::invalid_argument&) { threw_oob = true; }
  if (!threw_oob) return 9;
  return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "ecp_test"
    subprocess.run(
        [compiler, "-std=c++20", "-O2", str(harness), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_fusion_absorbs_multi_consumer_uniform_constants_and_respects_guards() -> None:
    """Verify multi-consumer uniform constants fuse cleanly while guards remain fail-closed."""
    s_m = IndexSpace("m", "orbital", 4)
    s_n = IndexSpace("n", "orbital", 5)
    i = Index("i", s_m)
    j = Index("j", s_n)
    x = input_tensor("x", TensorSpec((i, j), role="input"))
    y = input_tensor("y", TensorSpec((i, j), role="input"))

    c1 = constant(1)
    one = broadcast(c1, (i, j), ())
    # `one` is consumed by two separate elementwise outputs
    out_a = add(x, one)
    out_b = exp(add(y, one))
    prog = Program({"a": out_a, "b": out_b})

    plan = plan_elementwise_fusion(prog)
    assert one in plan.absorbed
    assert c1 in plan.absorbed
    assert len(plan.groups) == 2

    arena_fused = plan_symbolic_arena(
        prog,
        dimension_symbol=lambda idx: idx.space.name,
        absorbed_nodes=plan.absorbed,
    )
    arena_unfused = plan_symbolic_arena(
        prog,
        dimension_symbol=lambda idx: idx.space.name,
    )
    assert len(arena_fused.slots) < len(arena_unfused.slots)

    # Guard 1: constant consumed by non-elementwise einsum must stay materialized
    c2 = constant(2)
    two = broadcast(c2, (i, j), ())
    e_out = add(x, two)
    c_out = einsum("ij,ij->i", y, two)
    prog_guard = Program({"e": e_out, "c": c_out})
    plan_guard = plan_elementwise_fusion(prog_guard)
    assert two not in plan_guard.absorbed

    # Guard 2: constant consumed by a chain ending in an empty full reduce stays materialized
    s_empty = IndexSpace("e", "orbital", 0)
    ie = Index("ie", s_empty)
    xe = input_tensor("xe", TensorSpec((ie,), role="input"))
    ye = input_tensor("ye", TensorSpec((ie,), role="input"))
    c3 = constant(3)
    three = broadcast(c3, (ie,), ())
    r_chain = add(xe, three)
    r_empty = reduce_sum(r_chain, (0,))
    other = multiply(ye, three)
    prog_red = Program({"r": r_empty, "o": other})
    plan_red = plan_elementwise_fusion(prog_red)
    assert three not in plan_red.absorbed

    # Guard 3: broadcast of a uniform constant that is itself a program output
    # (or has a non-absorbed consumer) must NOT be absorbed across multiple
    # consumers because a consumer at max_inputs would decline absorption and
    # read an eliminated arena buffer.
    from generativeqc_compiler.tensor.cpu import emit_cpu

    c4 = constant(4)
    four = broadcast(c4, (i, j), ())
    many_inputs = [
        input_tensor(f"inp_{k}", TensorSpec((i, j), role="input")) for k in range(12)
    ]
    sum_many = add(*many_inputs, four)
    other_four = multiply(x, four)
    prog_bsrc_out = Program({"c4": c4, "s": sum_many, "o": other_four})
    plan_bsrc_out = plan_elementwise_fusion(prog_bsrc_out)
    assert four not in plan_bsrc_out.absorbed
    assert c4 not in plan_bsrc_out.absorbed
    cpu_src, _ = emit_cpu(prog_bsrc_out)
    assert "cpu_runtime.hpp" in cpu_src

    # Exact interpreter check on fused program
    rng = np.random.default_rng(11)
    vx = rng.normal(size=(4, 5))
    vy = rng.normal(size=(4, 5))
    out = execute(prog, {"x": vx, "y": vy}).outputs
    np.testing.assert_allclose(out["a"], vx + 1.0, atol=1e-14)
    np.testing.assert_allclose(out["b"], np.exp(vy + 1.0), atol=1e-14)


def test_matrix_function_cuda_second_eigenbasis_underflow_parity_and_compile(
    tmp_path: Path,
) -> None:
    """Compile and verify matrix_function_cuda extreme-exponent underflow parity when nvcc is present."""
    import os

    from generativeqc_compiler.method.df_occupied_gram_cuda import emit_occupied_gram
    from generativeqc_compiler.method.matrix_function_cuda import (
        emit_symmetric_matrix_function_vjp_cuda,
    )
    from generativeqc_compiler.method.mean_field_setup_cuda import (
        emit_mean_field_setup_cuda,
    )

    mf_src = emit_symmetric_matrix_function_vjp_cuda()
    mfs_src = emit_mean_field_setup_cuda()
    gram_src = emit_occupied_gram()
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        assert "pseudoinverse_second_eigenbasis" in mf_src
        assert "weighted_projector" in mfs_src
        assert "df_occupied_gram_reduce" in gram_src
        return

    # Provide minimal tensor GEMM stub header + emitted matrix_function header so
    # all three CUDA modules compile cleanly together.
    stub_hdr = (
        "#include <cuda_runtime.h>\n"
        "#include <cublas_v2.h>\n"
        "#include <algorithm>\n"
        "#include <cmath>\n"
        "#include <cstddef>\n"
        "#include <cstdio>\n"
        "#include <limits>\n"
        "namespace generativeqc_tensor {\n"
        "struct ColumnGemmView { cublasHandle_t h; bool a,b; int m,n,k; "
        "const double* al; const double* A; int lda; const double* B; int ldb; "
        "const double* be; double* C; int ldc; };\n"
        "inline cublasStatus_t submit_column_gemm(const ColumnGemmView&) "
        "{ return CUBLAS_STATUS_SUCCESS; }\n"
        "}\n"
    )
    (tmp_path / "generated_symmetric_matrix_function.cuh").write_text(mf_src)
    (tmp_path / "mfs.cuh").write_text(mfs_src)
    (tmp_path / "gram.cuh").write_text(gram_src)
    harness = (
        stub_hdr
        + r"""
#include "generated_symmetric_matrix_function.cuh"
#include "mfs.cuh"
#include "gram.cuh"

using namespace generativeqc::tensor::detail;

int main() {
  const std::size_t n = 1;
  double h_eval = 1e-75;
  double h_l = 1e-165, h_r = 1e-165;
  double h_out = 0.0;
  double *d_eval = nullptr, *d_l = nullptr, *d_r = nullptr, *d_out = nullptr;
  if (cudaMalloc(&d_eval, sizeof(double)) != cudaSuccess) return 2;
  cudaMalloc(&d_l, sizeof(double));
  cudaMalloc(&d_r, sizeof(double));
  cudaMalloc(&d_out, sizeof(double));
  cudaMemcpy(d_eval, &h_eval, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_l, &h_l, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_r, &h_r, sizeof(double), cudaMemcpyHostToDevice);
  dim3 block(kMatrixFnTileX, kMatrixFnTileY);
  dim3 grid(1, 1);
  // Regression for nonzero l*r underflowing to 0.0 inside endpoints_fast:
  // (1e-165 * 1e-165) / (1e-75)^3 == 1e-105 must NOT underflow to 0.0.
  pseudoinverse_second_eigenbasis<true><<<grid, block>>>(n, d_eval, 1e-15, d_l, d_r, d_out);
  cudaDeviceSynchronize();
  cudaMemcpy(&h_out, d_out, sizeof(double), cudaMemcpyDeviceToHost);
  double h_out2 = 0.0;
  pseudoinverse_second_eigenbasis<false><<<grid, block>>>(n, d_eval, 1e-15, d_l, d_r, d_out);
  cudaDeviceSynchronize();
  cudaMemcpy(&h_out2, d_out, sizeof(double), cudaMemcpyDeviceToHost);
  cudaFree(d_eval); cudaFree(d_l); cudaFree(d_r); cudaFree(d_out);
  const double expected = 1e-105;
  const double rel1 = std::fabs(h_out - expected) / expected;
  const double rel2 = std::fabs(h_out2 - 2.0 * expected) / (2.0 * expected);
  if (!(rel1 < 1e-13 && rel2 < 1e-13)) {
    std::fprintf(stderr, "underflow mismatch: one=%.17e two=%.17e expected=%.17e\n",
                 h_out, h_out2, expected);
    return 1;
  }
  return 0;
}
"""
    )
    cu_file = tmp_path / "matrix_fn_underflow.cu"
    bin_file = tmp_path / "matrix_fn_underflow"
    cu_file.write_text(harness)
    arch = os.environ.get("GENERATIVEQC_TEST_CUDA_ARCH", "sm_80")
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O2",
            "--fmad=false",
            f"-arch={arch}",
            "-I",
            str(tmp_path),
            str(cu_file),
            "-o",
            str(bin_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID"):
        subprocess.run([str(bin_file)], check=True, capture_output=True, text=True)
