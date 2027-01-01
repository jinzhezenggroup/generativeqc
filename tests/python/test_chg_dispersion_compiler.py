"""Verify compiler-owned CHG dispersion AD, isolated codegen, and CUDA wB97X-D parity."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.geometry.chg_dispersion import (
    CHG_C6_SI,
    CHG_C6_TO_ATOMIC_UNITS,
    CHG_RADII_ANGSTROM,
    CHG_SCALED_RADIUS_TO_BOHR,
    chg_pair_branch_program,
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
    assert "__global__ void chg_reduce_kernel(" in rendered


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
