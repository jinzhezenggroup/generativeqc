"""Verify compiler-owned CHG dispersion AD, isolated codegen, and CUDA wB97X-D parity."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx
from generativeqc_compiler.geometry.chg_dispersion import (
    CHG_C6_SI,
    CHG_C6_TO_ATOMIC_UNITS,
    CHG_RADII_ANGSTROM,
    CHG_SCALED_RADIUS_TO_BOHR,
    chg_pair_branch_program,
    chg_pair_branch_second_program,
    emit_chg_dispersion_header,
)


def _eval_graph(
    graph: object, roots: tuple[object, ...], values: dict[str, float]
) -> tuple[float, ...]:
    """Evaluate a scalar compiler Graph directly in Python for independent AD validation."""
    cache: dict[int, float] = {}
    for identifier in graph.topological_order(roots):
        node = graph.nodes[identifier]
        op = node.operation
        if op == "variable":
            cache[identifier] = float(values[node.payload])
        elif op == "constant":
            cache[identifier] = float(node.payload)
        elif op == "add":
            cache[identifier] = sum(cache[arg] for arg in node.arguments)
        elif op == "multiply":
            product = 1.0
            for arg in node.arguments:
                product *= cache[arg]
            cache[identifier] = product
        elif op == "reciprocal":
            cache[identifier] = 1.0 / cache[node.arguments[0]]
        elif op == "power":
            cache[identifier] = cache[node.arguments[0]] ** float(node.payload)
        else:
            raise AssertionError(f"unexpected graph op: {op}")
    return tuple(cache[root.identifier] for root in roots)


def test_chg_compiler_ad_matches_analytical_formula_across_regimes() -> None:
    """Verify both short-range and long-range compiler AD branches match analytical derivatives."""
    # Li (Z=3) and H (Z=1) pair covers short-range, boundary (r == R0), and long-range regimes.
    r0 = CHG_SCALED_RADIUS_TO_BOHR * (CHG_RADII_ANGSTROM[3] + CHG_RADII_ANGSTROM[1])
    c6_au = CHG_C6_TO_ATOMIC_UNITS * math.sqrt(CHG_C6_SI[3] * CHG_C6_SI[1])
    inv_r2 = 1.0 / (r0 * r0)

    sr_graph, _, sr_roots = chg_pair_branch_program(short_range=True)
    lr_graph, _, lr_roots = chg_pair_branch_program(short_range=False)

    for distance in (0.35 * r0, 0.75 * r0, r0, 1.35 * r0, 2.5 * r0):
        # Independent analytical reference: E = -C6/r^6 / (1 + 6*(R0/r)^12)
        base = 6.0 * (r0 / distance) ** 12
        ref_energy = -c6_au / (distance**6) / (1.0 + base)
        ref_scatter = 6.0 * c6_au / (distance**8) * (1.0 - base) / ((1.0 + base) ** 2)
        if distance <= r0:
            energy, scatter = _eval_graph(
                sr_graph,
                sr_roots,
                {"ratio": distance / r0, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            assert energy == pytest.approx(ref_energy, rel=1e-13, abs=1e-15)
            assert scatter == pytest.approx(ref_scatter, rel=1e-13, abs=1e-15)
        if distance >= r0:
            energy, scatter = _eval_graph(
                lr_graph,
                lr_roots,
                {"ratio": r0 / distance, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            assert energy == pytest.approx(ref_energy, rel=1e-13, abs=1e-15)
            assert scatter == pytest.approx(ref_scatter, rel=1e-13, abs=1e-15)


def test_chg_dispersion_codegen_runs_isolated_and_deterministically(
    tmp_path: Path,
) -> None:
    """Isolated `python -I -S tools/codegen.py chg_dispersion` matches in-process output."""
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "generated_chg_dispersion.hpp"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(root / "tools" / "codegen.py"),
            "chg_dispersion",
            "--output",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    rendered = out.read_text(encoding="utf-8")
    assert rendered == emit_chg_dispersion_header()
    assert "__global__ void chg_pairs_kernel(" in rendered
    assert "__global__ void chg_hessian_action_kernel(" in rendered
    assert "__global__ void chg_reduce_kernel(" in rendered


def test_chg_compiler_second_derivative_ad_matches_analytical_and_fd(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Verify second-order compiler AD h(r) = (dg/dr)/r matches analytical formula and FD."""
    r0 = CHG_SCALED_RADIUS_TO_BOHR * (CHG_RADII_ANGSTROM[3] + CHG_RADII_ANGSTROM[1])
    c6_au = CHG_C6_TO_ATOMIC_UNITS * math.sqrt(CHG_C6_SI[3] * CHG_C6_SI[1])
    inv_r2 = 1.0 / (r0 * r0)

    sr_graph, _, sr_roots = chg_pair_branch_second_program(short_range=True)
    lr_graph, _, lr_roots = chg_pair_branch_second_program(short_range=False)

    def ref_g(r: float) -> float:
        base = 6.0 * (r0 / r) ** 12
        return 6.0 * c6_au / (r**8) * (1.0 - base) / ((1.0 + base) ** 2)

    for distance in (0.35 * r0, 0.75 * r0, r0, 1.35 * r0, 2.5 * r0):
        # Analytical second radial scatter h(r) = (dg/dr)/r and central FD check.
        base = 6.0 * (r0 / distance) ** 12
        ref_energy = -c6_au / (distance**6) / (1.0 + base)
        ref_scatter = ref_g(distance)
        eps = 1e-6 * distance
        fd_h = (ref_g(distance + eps) - ref_g(distance - eps)) / (2.0 * eps * distance)
        if distance <= r0:
            energy, scatter, curvature = _eval_graph(
                sr_graph,
                sr_roots,
                {"ratio": distance / r0, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            assert energy == pytest.approx(ref_energy, rel=1e-13, abs=1e-15)
            assert scatter == pytest.approx(ref_scatter, rel=1e-13, abs=1e-15)
            assert curvature == pytest.approx(fd_h, rel=1e-8, abs=1e-12)
        if distance >= r0:
            energy, scatter, curvature = _eval_graph(
                lr_graph,
                lr_roots,
                {"ratio": r0 / distance, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            assert energy == pytest.approx(ref_energy, rel=1e-13, abs=1e-15)
            assert scatter == pytest.approx(ref_scatter, rel=1e-13, abs=1e-15)
            assert curvature == pytest.approx(fd_h, rel=1e-8, abs=1e-12)
        if distance == r0:
            # Continuity of value, first, and second radial scatter across r == R0.
            sr_vals = _eval_graph(
                sr_graph,
                sr_roots,
                {"ratio": 1.0, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            lr_vals = _eval_graph(
                lr_graph,
                lr_roots,
                {"ratio": 1.0, "inv_radius2": inv_r2, "c6_au": c6_au},
            )
            np.testing.assert_allclose(sr_vals, lr_vals, rtol=1e-13, atol=1e-15)

    # Verify generated C++ pair_hvp matches central FD of pair gradient across regimes.
    header = tmp_path / "generated_chg_dispersion.hpp"
    header.write_text(emit_chg_dispersion_header(), encoding="utf-8")
    driver = tmp_path / "chg_hvp_driver.cpp"
    driver.write_text(
        r"""
#include <cmath>
#include <iomanip>
#include <iostream>
#include "generated_chg_dispersion.hpp"
int main() {
  namespace chg = generativeqc::generated::dispersion::chg;
  const int z[3] = {8, 3, 1};
  // Geometry spans both short-range (r < R0) and long-range (r > R0) pairs.
  const double xyz[9] = {0.0, 0.0, 0.0,  1.2, -0.5, 0.8,  -0.4, 2.7, 3.1};
  const double dir[9] = {0.3, -0.2, 0.5, -0.4, 0.7, -0.1,  0.1, -0.5, -0.4};
  auto eval_grad = [&](const double* pos, double* g) {
    for (int k = 0; k < 9; ++k) g[k] = 0.0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < i; ++j) {
        double v[3], r2 = 0.0;
        for (int a = 0; a < 3; ++a) { v[a] = pos[3*i+a] - pos[3*j+a]; r2 += v[a]*v[a]; }
        double out[2]{};
        chg::pair<true>(z[i], z[j], std::sqrt(r2), out);
        for (int a = 0; a < 3; ++a) {
          g[3*i+a] += out[1] * v[a];
          g[3*j+a] -= out[1] * v[a];
        }
      }
  };
  double hvp[9]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < i; ++j) {
      double v[3], m[3], r2 = 0.0;
      for (int a = 0; a < 3; ++a) {
        v[a] = xyz[3*i+a] - xyz[3*j+a];
        m[a] = dir[3*i+a] - dir[3*j+a];
        r2 += v[a]*v[a];
      }
      double pa[3]{};
      chg::pair_hvp(z[i], z[j], std::sqrt(r2), v, m, pa);
      for (int a = 0; a < 3; ++a) { hvp[3*i+a] += pa[a]; hvp[3*j+a] -= pa[a]; }
    }
  const double eps = 1e-6;
  double xp[9], xm[9], gp[9], gm[9];
  for (int k = 0; k < 9; ++k) { xp[k] = xyz[k] + eps * dir[k]; xm[k] = xyz[k] - eps * dir[k]; }
  eval_grad(xp, gp);
  eval_grad(xm, gm);
  double max_err = 0.0;
  for (int k = 0; k < 9; ++k) {
    const double fd = (gp[k] - gm[k]) / (2.0 * eps);
    max_err = std::max(max_err, std::abs(hvp[k] - fd));
  }
  std::cout << std::setprecision(16) << max_err << "\n";
  return max_err < 1e-9 ? 0 : 1;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "chg_hvp_driver"
    required_native_cxx.build_executable(
        [driver],
        exe,
        compile_args=("-std=c++20", f"-I{tmp_path}"),
    )
    run = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert float(run.stdout.strip()) < 1e-9


def test_cuda_chg_plan_hessian_action_matches_cpu_and_fd(tmp_path: Path) -> None:
    """Compile and execute ChgCudaPlan::apply_hessian on CUDA against CPU HVP and FD."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    import shutil

    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is required to compile the standalone ChgCudaPlan driver")
    root = Path(__file__).resolve().parents[2]
    header = tmp_path / "generated_chg_dispersion.hpp"
    header.write_text(emit_chg_dispersion_header(), encoding="utf-8")
    driver = tmp_path / "chg_cuda_hvp_driver.cu"
    driver.write_text(
        r"""
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include "dft/dispersion/chg_cuda.hpp"
#include "generated_chg_dispersion.hpp"

int main() {
  namespace chg = generativeqc::generated::dispersion::chg;
  using generativeqc::dft::dispersion::ChgCudaPlan;
  const std::vector<std::int32_t> numbers{8, 3, 1, 6};
  const std::vector<double> xyz{
      0.0, 0.0, 0.0,
      1.2, -0.5, 0.8,
     -0.4, 2.7, 3.1,
      2.4, 1.8, -1.3,
  };
  const std::vector<double> dir_u{
      0.3, -0.2, 0.5,
     -0.4,  0.7, -0.1,
      0.1, -0.5, -0.4,
      0.2,  0.1,  0.3,
  };
  const std::vector<double> dir_v{
     -0.2,  0.6, -0.3,
      0.5, -0.1,  0.4,
     -0.3,  0.2,  0.1,
      0.4, -0.3, -0.2,
  };
  const std::size_t budget = ChgCudaPlan::numeric_bytes(numbers.size(), true);
  ChgCudaPlan plan(0, numbers, budget, true);

  std::vector<double> gpu_hu(xyz.size(), 0.0), gpu_hv(xyz.size(), 0.0);
  plan.apply_hessian(xyz, dir_u, gpu_hu);
  plan.apply_hessian(xyz, dir_v, gpu_hv);

  // 1) Parity with CPU pair_hvp.
  std::vector<double> cpu_hu(xyz.size(), 0.0);
  for (std::size_t i = 0; i < numbers.size(); ++i)
    for (std::size_t j = 0; j < i; ++j) {
      double v[3], m[3], r2 = 0.0;
      for (int a = 0; a < 3; ++a) {
        v[a] = xyz[3 * i + a] - xyz[3 * j + a];
        m[a] = dir_u[3 * i + a] - dir_u[3 * j + a];
        r2 += v[a] * v[a];
      }
      double pa[3]{};
      chg::pair_hvp(numbers[i], numbers[j], std::sqrt(r2), v, m, pa);
      for (int a = 0; a < 3; ++a) {
        cpu_hu[3 * i + a] += pa[a];
        cpu_hu[3 * j + a] -= pa[a];
      }
    }
  double max_cpu_err = 0.0;
  for (std::size_t k = 0; k < xyz.size(); ++k)
    max_cpu_err = std::max(max_cpu_err, std::abs(gpu_hu[k] - cpu_hu[k]));

  // 2) Central FD of CUDA execute() gradient.
  const double eps = 1e-6;
  std::vector<double> xp(xyz.size()), xm(xyz.size()), gp(xyz.size()), gm(xyz.size());
  for (std::size_t k = 0; k < xyz.size(); ++k) {
    xp[k] = xyz[k] + eps * dir_u[k];
    xm[k] = xyz[k] - eps * dir_u[k];
  }
  double ep = 0.0, em = 0.0;
  plan.execute(xp, ep, gp);
  plan.execute(xm, em, gm);
  double max_fd_err = 0.0;
  for (std::size_t k = 0; k < xyz.size(); ++k)
    max_fd_err = std::max(max_fd_err, std::abs(gpu_hu[k] - (gp[k] - gm[k]) / (2.0 * eps)));

  // 3) Symmetry u^T H v == v^T H u and translational invariance H * t == 0.
  double ut_hv = 0.0, vt_hu = 0.0;
  for (std::size_t k = 0; k < xyz.size(); ++k) {
    ut_hv += dir_u[k] * gpu_hv[k];
    vt_hu += dir_v[k] * gpu_hu[k];
  }
  std::vector<double> shift(xyz.size());
  for (std::size_t i = 0; i < numbers.size(); ++i) {
    shift[3 * i + 0] = 0.7;
    shift[3 * i + 1] = -1.1;
    shift[3 * i + 2] = 0.4;
  }
  std::vector<double> h_shift(xyz.size(), 0.0);
  plan.apply_hessian(xyz, shift, h_shift);
  double max_trans = 0.0;
  for (double val : h_shift) max_trans = std::max(max_trans, std::abs(val));

  std::cout << max_cpu_err << " " << max_fd_err << " " << std::abs(ut_hv - vt_hu) << " "
            << max_trans << "\n";
  return (max_cpu_err < 1e-13 && max_fd_err < 1e-9 && std::abs(ut_hv - vt_hu) < 1e-13 &&
          max_trans < 1e-13)
             ? 0
             : 1;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "chg_cuda_hvp_driver"
    subprocess.run(
        [
            nvcc,
            "-std=c++20",
            "-arch=native",
            f"-I{tmp_path}",
            f"-I{root / 'src'}",
            f"-I{root / 'include'}",
            str(driver),
            str(root / "src/dft/dispersion/chg_cuda.cu"),
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    run = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    cpu_err, fd_err, sym_err, trans_err = map(float, run.stdout.strip().split())
    assert cpu_err < 1e-13
    assert fd_err < 1e-9
    assert sym_err < 1e-13
    assert trans_err < 1e-13


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    (("wb97x-d-rks", 0, 1), ("wb97x-d-uks", 1, 2)),
)
def test_cuda_wb97x_d_direct_energy_forces_and_df_energy_match_cpu_and_fd(
    method: str, charge: int, multiplicity: int
) -> None:
    """CUDA wB97X-D executes compiler-generated CHG on GPU with CPU/FD parity."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    from generativeqc import Calculator, GridSpec, KsOptions

    # Non-trivial geometry spanning both short-range and long-range CHG regimes.
    atoms = [
        ("Li", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 3.05)),
    ]
    grid = KsOptions(grid=GridSpec.treutler(3))
    common = {
        "method": method,
        "basis": "sto-3g",
        "precision": "fp64",
        "ks_options": grid,
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
        "screening_tolerance": 1e-14,
        "max_iterations": 150,
    }
    cpu_res = Calculator(device="cpu", **common).singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    )
    cuda_calc = Calculator(device="cuda", **common)
    assert "forces" in cuda_calc.capabilities.supported_properties
    cuda_res = cuda_calc.singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    )
    assert cpu_res.converged and cuda_res.converged
    assert cuda_res.executed_backend == "cuda"
    assert cuda_res.dispersion is not None and cpu_res.dispersion is not None
    assert cuda_res.dispersion.backend == "cuda"
    assert cuda_res.dispersion.variant_identity == "chg-wb97x-d-v1"
    assert cuda_res.dispersion.two_body_energy == pytest.approx(
        cpu_res.dispersion.two_body_energy, abs=1e-13, rel=0
    )
    np.testing.assert_allclose(
        cuda_res.dispersion.gradient, cpu_res.dispersion.gradient, atol=1e-13, rtol=0
    )
    assert cuda_res.energy == pytest.approx(cpu_res.energy, abs=1e-9, rel=0)
    np.testing.assert_allclose(cuda_res.forces, cpu_res.forces, atol=1e-7, rtol=0)

    # Independent central finite difference on the CUDA endpoint.
    step = 1e-4
    plus = cuda_calc.singlepoint(
        [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05 + step))],
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    minus = cuda_calc.singlepoint(
        [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05 - step))],
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    fd_fz = -(plus.energy - minus.energy) / (2.0 * step)
    assert float(cuda_res.forces[1, 2]) == pytest.approx(fd_fz, abs=2e-6, rel=0)

    # Complete RI-J/K CUDA DF SCF with CHG dispersion.
    df_calc = Calculator(
        device="cuda",
        density_fitting="cuda",
        auxiliary_basis="def2-svp",
        **common,
    )
    df_res = df_calc.singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy",)
    )
    assert df_res.converged and df_res.executed_backend == "cuda"
    assert df_res.ks_diagnostic.range_exchange_route == "fitted"
    assert (
        df_res.ks_diagnostic.to_payload()["execution_selection"]["exact_erf_actions"]
        == 0
    )
    assert df_res.dispersion is not None and df_res.dispersion.backend == "cuda"
    assert df_res.dispersion.two_body_energy == pytest.approx(
        cpu_res.dispersion.two_body_energy, abs=1e-13, rel=0
    )
