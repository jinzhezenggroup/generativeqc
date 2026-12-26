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

    # Exact interpreter check on fused program
    rng = np.random.default_rng(11)
    vx = rng.normal(size=(4, 5))
    vy = rng.normal(size=(4, 5))
    out = execute(prog, {"x": vx, "y": vy}).outputs
    np.testing.assert_allclose(out["a"], vx + 1.0, atol=1e-14)
    np.testing.assert_allclose(out["b"], np.exp(vy + 1.0), atol=1e-14)


def test_matrix_function_cuda_emits_stage_templates_and_guards() -> None:
    """Verify matrix_function_cuda emits specialized stages, safe-band guards, and n==0 guard."""
    from generativeqc_compiler.method.matrix_function_cuda import (
        emit_symmetric_matrix_function_vjp_cuda,
    )

    src = emit_symmetric_matrix_function_vjp_cuda()
    assert "template <unsigned Stage>" in src
    assert "if (n == 0) return;" in src
    assert "in_safe_reciprocal_band(" in src
    assert "__shfl_down_sync(0xffffffffu" in src
    assert "frexp(" in src and "scalbn(" in src


def test_mean_field_setup_and_occupied_gram_symmetric_lowering_contracts() -> None:
    """Verify mean_field_setup_cuda and df_occupied_gram_cuda emission contracts."""
    from generativeqc_compiler.method.df_occupied_gram_cuda import emit_occupied_gram
    from generativeqc_compiler.method.mean_field_setup_cuda import (
        emit_mean_field_setup_cuda,
    )

    mfs_src = emit_mean_field_setup_cuda()
    assert "__restrict__" in mfs_src
    assert "n * (n + 1) / 2" in mfs_src

    gram_src = emit_occupied_gram()
    assert "__restrict__" in gram_src
    assert "gridDim.x" in gram_src
