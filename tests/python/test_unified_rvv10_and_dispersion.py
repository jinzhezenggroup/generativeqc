"""Standalone CUDA r2SCAN+rVV10 forces and orthogonal D3 CUDA Hessian tests."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc.ks import cuda_mixed_density_fitted_force_eligible
from generativeqc_compiler.method import resolve_method

if TYPE_CHECKING:
    from typing import Any

GRID = GridSpec(16, 6, 12)
NLC_GRID = GridSpec(12, 4, 8)


def _geometry(
    multiplicity: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    if multiplicity == 1:
        coordinates = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 1.45)], dtype=np.float64)
        direction = np.array([(0.0, 0.0, -0.5), (0.0, 0.0, 0.5)], dtype=np.float64)
        atoms = [("H", tuple(float(v) for v in row)) for row in coordinates]
    else:
        coordinates = np.array(
            [(0.0, 0.0, -1.2), (0.15, 0.05, 0.05), (-0.1, 0.12, 1.35)],
            dtype=np.float64,
        )
        direction = np.array(
            [(-0.08, 0.05, -0.15), (0.04, -0.09, 0.07), (0.04, 0.04, 0.08)],
            dtype=np.float64,
        )
        atoms = [("H", tuple(float(v) for v in row)) for row in coordinates]
    return coordinates, direction, atoms


def _central_difference_directional_force(
    batch: Any,
    coordinates: np.ndarray,
    direction: np.ndarray,
    *,
    step: float = 2e-4,
) -> float:
    high, low = (
        batch.execute(
            [coordinates + sign * step * direction],
            properties=("energy",),
            strict=True,
        )
        .items[0]
        .energy
        for sign in (1.0, -1.0)
    )
    return float(-(high - low) / (2.0 * step))


@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_r2scan_rvv10_cuda_df_force_graph_admitted(spin: str) -> None:
    """Canonical r2SCAN+rVV10 admits CUDA DF force capability orthogonally."""
    method = resolve_method("R2SCAN+RVV10", spin=spin)
    assert cuda_mixed_density_fitted_force_eligible(method)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)
@pytest.mark.parametrize(
    ("method", "multiplicity"),
    (("r2scan+rvv10-rks", 1), ("r2scan+rvv10-uks", 2)),
)
@pytest.mark.parametrize("density_fitting", ("none", "cuda"))
@pytest.mark.parametrize("separate_nlc_grid", (False, True))
def test_standalone_r2scan_rvv10_cuda_forces_match_finite_difference(
    method: str,
    multiplicity: int,
    density_fitting: str,
    separate_nlc_grid: bool,
) -> None:
    """Standalone r2SCAN+rVV10 Direct and DF forces match central finite differences."""
    coordinates, direction, atoms = _geometry(multiplicity)
    ks_opts = KsOptions(
        grid=GRID,
        nonlocal_grid=NLC_GRID if separate_nlc_grid else None,
    )
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g" if density_fitting == "cuda" else None,
        device="cuda",
        precision="fp64",
        density_fitting=density_fitting,
        ks_options=ks_opts,
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms], charges=[0], multiplicities=[multiplicity], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert result.converged
        assert result.executed_backend == "cuda"
        assert result.forces is not None
        analytic = float(np.sum(result.forces * direction))
        numeric = _central_difference_directional_force(batch, coordinates, direction)
        assert analytic == pytest.approx(numeric, abs=3e-6, rel=1e-5)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)
@pytest.mark.parametrize(
    ("method", "multiplicity"),
    (("b3lyp-d3(bj)-rks", 1), ("b3lyp-d3(bj)-uks", 2)),
)
def test_b3lyp_d3_cuda_hvp_matches_force_finite_difference(
    method: str, multiplicity: int
) -> None:
    """B3LYP-D3(BJ) CUDA analytic HVP matches central differences of analytic forces."""
    coordinates, direction, atoms = _geometry(multiplicity)
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert "hvp" in calculator.second_order_capabilities
    hvp = calculator.hessian_vector_product(
        atoms, direction, charge=0, multiplicity=multiplicity
    )
    step = 1e-4
    plus = calculator.singlepoint(
        [
            (sym, tuple(float(v) for v in coordinates[i] + step * direction[i]))
            for i, (sym, _) in enumerate(atoms)
        ],
        charge=0,
        multiplicity=multiplicity,
        properties=("energy", "forces"),
    )
    minus = calculator.singlepoint(
        [
            (sym, tuple(float(v) for v in coordinates[i] - step * direction[i]))
            for i, (sym, _) in enumerate(atoms)
        ],
        charge=0,
        multiplicity=multiplicity,
        properties=("energy", "forces"),
    )
    assert plus.forces is not None and minus.forces is not None
    numeric_hvp = -(plus.forces - minus.forces) / (2.0 * step)
    np.testing.assert_allclose(hvp.value, numeric_hvp, atol=5e-5, rtol=1e-4)
