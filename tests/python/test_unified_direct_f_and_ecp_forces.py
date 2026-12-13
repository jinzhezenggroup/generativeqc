"""Orthogonal Direct spherical f-shell and ECP/DF analytic force tests across functionals."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import (
    BasisProvenance,
    BasisSet,
    Calculator,
    ElementBasis,
    GridSpec,
    KsOptions,
)
from generativeqc.basis import BasisShell
from generativeqc_compiler.common.provenance import canonical_hash

if TYPE_CHECKING:
    from typing import Any

GRID = GridSpec(16, 6, 12)


def _inline_hydrogen_basis(
    name: str, exponents: tuple[str, ...], *, representation: str = "spherical"
) -> BasisSet:
    shells = (
        BasisShell(
            0,
            ("3.425250914", "0.6239137298", "0.168855404"),
            (("0.1543289673", "0.5353281423", "0.4446345422"),),
        ),
        *(
            BasisShell(angular, (exponent,), (("1.0",),))
            for angular, exponent in enumerate(exponents[1:], start=1)
        ),
    )
    return BasisSet(
        name,
        (ElementBasis(1, shells),),
        BasisProvenance(
            f"inline all-electron {name} fixture",
            "1",
            "CC0-1.0",
            canonical_hash((name, exponents, representation)),
        ),
        representation=representation,
    )


def _h_geometry(
    multiplicity: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, tuple[float, float, float]]]]:
    if multiplicity == 1:
        coordinates = np.array(
            [(0.1, -0.2, -0.68), (0.4, 0.15, 0.78)], dtype=np.float64
        )
        direction = np.array(
            [(-0.05, 0.11, -0.20), (0.10, -0.24, 0.31)], dtype=np.float64
        )
    else:
        coordinates = np.array(
            [(0.1, -0.2, -1.2), (0.3, 0.15, 0.1), (-0.2, 0.35, 1.45)],
            dtype=np.float64,
        )
        direction = np.array(
            [(-0.05, 0.11, -0.15), (0.08, -0.18, 0.12), (-0.03, 0.07, 0.09)],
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
    ("method", "spin"),
    (
        ("r2scan-rks", 0),
        ("r2scan-uks", 1),
        ("b3lyp-rks", 0),
        ("b3lyp-uks", 1),
        ("pbe0-rks", 0),
        ("pbe-d4-rks", 0),
        ("m06-2x-rks", 0),
        ("mn15-rks", 0),
        ("libxc-rks:GGA_X_APBE", 0),
        ("libxc-rks:R2SCAN0", 0),
    ),
)
@pytest.mark.parametrize("density_fitting", ("none", "cpu"))
def test_unified_cpu_ecp_direct_and_df_forces_match_finite_difference(
    method: str, spin: int, density_fitting: str
) -> None:
    """CPU ECP Direct and DF forces work orthogonally across curated and automatic Libxc functionals."""
    from test_ecp import fixture
    from test_ecp_stationary_cpu import ecp_auxiliary_basis

    atoms, orbital, _ = fixture(spin=spin, representation="spherical")
    _, auxiliary = ecp_auxiliary_basis("spherical")
    coordinates = np.array([pos for _, pos in atoms], dtype=np.float64)
    direction = np.array([(0.12, -0.07, 0.21), (-0.12, 0.07, -0.21)], dtype=np.float64)

    calculator = Calculator(
        method=method,
        basis=orbital,
        auxiliary_basis=auxiliary if density_fitting != "none" else None,
        device="cpu",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    if not (method == "pbe-d4-rks" and density_fitting != "none"):
        assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms], charges=[spin], multiplicities=[spin + 1], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert result.converged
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
    ("method", "charge", "multiplicity"),
    (
        ("lda-rks", 0, 1),
        ("lda-uks", 0, 2),
        ("pbe-uks", 0, 2),
        ("pbe0-rks", 0, 1),
        ("pbe0-uks", 0, 2),
        ("b3lyp-rks", 0, 1),
        ("b3lyp-uks", 0, 2),
        ("m06-2x-rks", 0, 1),
        ("mn15-rks", 0, 1),
        ("pbe-d3(bj)-rks", 0, 1),
    ),
)
def test_unified_cuda_direct_spherical_f_forces_match_finite_difference(
    method: str, charge: int, multiplicity: int
) -> None:
    """Every linked CUDA Direct functional shares the spherical f-shell force path."""
    basis = _inline_hydrogen_basis(
        "unified-direct-sph-spdf",
        ("1.3", "0.8", "0.55", "0.4"),
        representation="spherical",
    )
    coordinates, direction, atoms = _h_geometry(multiplicity)
    calculator = Calculator(
        method=method,
        basis=basis,
        basis_representation="spherical",
        device="cuda",
        density_fitting="none",
        precision="fp64",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms],
        charges=[charge],
        multiplicities=[multiplicity],
        warm_start=False,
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
    ("method", "charge", "multiplicity"),
    (
        ("lda-rks", 0, 1),
        ("pbe-rks", 0, 1),
        ("pbe0-rks", 0, 1),
        ("b3lyp-rks", 0, 1),
        ("m06-2x-rks", 0, 1),
        ("mn15-rks", 0, 1),
        ("libxc-rks:GGA_X_APBE", 0, 1),
    ),
)
def test_unified_cuda_direct_cartesian_f_forces_match_finite_difference(
    method: str, charge: int, multiplicity: int
) -> None:
    """Every linked CUDA Direct functional also supports Cartesian f-shell analytic forces."""
    basis = _inline_hydrogen_basis(
        "unified-direct-cart-spdf",
        ("1.3", "0.8", "0.55", "0.4"),
        representation="cartesian",
    )
    coordinates, direction, atoms = _h_geometry(multiplicity)
    calculator = Calculator(
        method=method,
        basis=basis,
        basis_representation="cartesian",
        device="cuda",
        density_fitting="none",
        precision="fp64",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms],
        charges=[charge],
        multiplicities=[multiplicity],
        warm_start=False,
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
    ("method", "spin"),
    (
        ("r2scan-rks", 0),
        ("r2scan-uks", 1),
        ("pbe0-rks", 0),
        ("b3lyp-rks", 0),
        ("pbe-d4-rks", 0),
        ("m06-2x-rks", 0),
        ("mn15-rks", 0),
        ("libxc-rks:GGA_X_APBE", 0),
        ("libxc-rks:R2SCAN0", 0),
    ),
)
@pytest.mark.parametrize("density_fitting", ("none", "cuda"))
def test_unified_cuda_ecp_direct_and_df_forces_match_finite_difference(
    method: str, spin: int, density_fitting: str
) -> None:
    """CUDA ECP Direct and DF forces work orthogonally across curated, split-hybrid, and automatic Libxc."""
    from test_ecp import fixture
    from test_ecp_stationary_cpu import ecp_auxiliary_basis

    atoms, orbital, _ = fixture(spin=spin, representation="spherical")
    _, auxiliary = ecp_auxiliary_basis("spherical")
    coordinates = np.array([pos for _, pos in atoms], dtype=np.float64)
    direction = np.array([(0.12, -0.07, 0.21), (-0.12, 0.07, -0.21)], dtype=np.float64)

    calculator = Calculator(
        method=method,
        basis=orbital,
        auxiliary_basis=auxiliary if density_fitting != "none" else None,
        device="cuda",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-9,
        max_iterations=240,
    )
    if not (method == "pbe-d4-rks" and density_fitting != "none"):
        assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch(
        [atoms], charges=[spin], multiplicities=[spin + 1], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert result.converged
        assert result.executed_backend == "cuda"
        assert result.forces is not None
        analytic = float(np.sum(result.forces * direction))
        numeric = _central_difference_directional_force(batch, coordinates, direction)
        assert analytic == pytest.approx(numeric, abs=3e-6, rel=1e-5)
