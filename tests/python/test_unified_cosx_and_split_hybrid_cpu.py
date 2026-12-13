"""Unified COSX-v1 global-hybrid and CPU split-hybrid energy/force verification."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions

if TYPE_CHECKING:
    from typing import Any

GRID = GridSpec(12, 6, 12)


def _geometry(
    multiplicity: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    if multiplicity == 1:
        coordinates = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 1.45)], dtype=np.float64)
        direction = np.array([(0.0, 0.0, -0.5), (0.0, 0.0, 0.5)], dtype=np.float64)
        atoms = [("H", tuple(float(v) for v in row)) for row in coordinates]
    else:
        # Three hydrogens (2 alpha, 1 beta) keep both UKS spin channels occupied.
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


@pytest.mark.parametrize(
    ("method", "multiplicity"),
    (
        ("m06-2x-rks", 1),
        ("m06-2x-uks", 2),
        ("mn15-rks", 1),
        ("mn15-uks", 2),
    ),
)
@pytest.mark.parametrize("density_fitting", ("none", "cpu", "auto"))
def test_split_hybrid_cpu_direct_and_df_forces_match_finite_difference(
    method: str, multiplicity: int, density_fitting: str
) -> None:
    """Split global hybrids (M06-2X, MN15) run strict-FP64 CPU Direct, DF, and AUTO energy/forces."""
    coordinates, direction, atoms = _geometry(multiplicity)
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g" if density_fitting != "none" else None,
        device="cpu",
        precision="fp64",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=GRID),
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
        assert result.executed_backend == "cpu_reference"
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
    (
        ("m06-2x-rks", 1),
        ("m06-2x-uks", 2),
        ("mn15-rks", 1),
        ("mn15-uks", 2),
        ("libxc-rks:R2SCAN0", 1),
        ("libxc-uks:R2SCAN0", 2),
        ("libxc-rks:B3PW91", 1),
    ),
)
def test_unified_cosx_global_hybrid_energy_and_forces_match_finite_difference(
    method: str, multiplicity: int
) -> None:
    """COSX-v1 works orthogonally across split hybrids and automatic Libxc global hybrids."""
    coordinates, direction, atoms = _geometry(multiplicity)
    calculator = Calculator(
        method=method,
        device="cuda",
        precision="fp64",
        basis="sto-3g",
        density_fitting="cuda",
        auxiliary_basis="sto-3g",
        ks_options=KsOptions(grid=GRID, exchange_provider="cosx-v1"),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms], charges=[0], multiplicities=[multiplicity], warm_start=True
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        first = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert first.converged and first.executed_backend == "cuda"
        assert first.exchange_provider == "cosx-v1"
        assert first.forces is not None
        np.testing.assert_allclose(first.forces.sum(axis=0), 0.0, atol=2e-7)
        analytic = float(np.sum(first.forces * direction))
        numeric = _central_difference_directional_force(
            batch, coordinates, direction, step=1e-3
        )
        assert analytic == pytest.approx(numeric, abs=5e-6, rel=1e-4)
        # Warm replay preserves identical energy and forces.
        warm = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert warm.warm_start_used
        assert warm.energy == pytest.approx(first.energy, abs=5e-10)
        np.testing.assert_allclose(warm.forces, first.forces, atol=5e-9)
