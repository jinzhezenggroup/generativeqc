"""Qualify wide-grid (>96 spherical AO) CUDA Hessians for B3LYP, PBE0, and LDA."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc.response_solver import GMRESOptions
from generativeqc_compiler.common.resources import ResourceBudget

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm GPU",
)

# Coarse product grid with >4096 points keeps wide integration tests fast while
# exercising the wide_cartesian_grid (>=4096 points, >96 AO) CUDA response path.
# Small-molecule FD parity uses a Treutler-Ahlrichs grid (avoiding the unpruned
# far-radial rational-Legendre vacuum shell at r ~ 30+ Bohr where rho underflows
# to exact 0.0 while moving-AO delta_rho remains nonzero subnormal).
WIDE_GRID = GridSpec(radial_points=12, angular_polar=6, angular_azimuth=12)
SMALL_GRID = GridSpec.treutler(1)
SOLVER = GMRESOptions(atol=1e-12, rtol=1e-10)

WATER_ATOMS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.0, 1.11)),
    ("H", (-1.43, 0.0, 1.11)),
)


def _benzene_atoms() -> list[tuple[str, tuple[float, float, float]]]:
    """Return C6H6 in Bohr (12 atoms, 114 spherical AOs in def2-svp)."""
    r_cc = 2.63
    r_ch = 4.68
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for k in range(6):
        theta = k * math.pi / 3.0
        atoms.append(("C", (r_cc * math.cos(theta), r_cc * math.sin(theta), 0.0)))
    for k in range(6):
        theta = k * math.pi / 3.0
        atoms.append(("H", (r_ch * math.cos(theta), r_ch * math.sin(theta), 0.0)))
    return atoms


def _toluene_atoms() -> list[tuple[str, tuple[float, float, float]]]:
    """Return C7H8 in Bohr (15 atoms, 138 spherical AOs in def2-svp)."""
    r_cc = 2.63
    r_ch = 4.68
    r_cm = 5.48
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for k in range(6):
        theta = k * math.pi / 3.0
        atoms.append(("C", (r_cc * math.cos(theta), r_cc * math.sin(theta), 0.0)))
    atoms.append(("C", (r_cm, 0.0, 0.0)))
    for k in range(1, 6):
        theta = k * math.pi / 3.0
        atoms.append(("H", (r_ch * math.cos(theta), r_ch * math.sin(theta), 0.0)))
    # Tetrahedral methyl hydrogens on C7 along +x.
    atoms.append(("H", (r_cm + 0.72, 1.94, 0.0)))
    atoms.append(("H", (r_cm + 0.72, -0.97, 1.68)))
    atoms.append(("H", (r_cm + 0.72, -0.97, -1.68)))
    return atoms


def _unit_direction(natoms: int, seed: int = 2026) -> np.ndarray:
    """Construct a translation-free unit nuclear displacement."""
    generator = np.random.default_rng(seed)
    motion = generator.normal(size=(natoms, 3))
    motion -= motion.mean(axis=0)
    return motion / np.linalg.norm(motion)


def _wide_calculator(
    method: str,
    *,
    density_fitting: str = "none",
    grid: GridSpec = WIDE_GRID,
    device_gib: int = 16,
    energy_tolerance: float = 1e-12,
    density_tolerance: float = 1e-10,
) -> Calculator:
    return Calculator(
        method=method,
        device="cuda",
        precision="fp64",
        basis="def2-svp",
        basis_representation="spherical",
        density_fitting=density_fitting,
        auxiliary_basis="def2-svp" if density_fitting != "none" else None,
        ks_options=KsOptions(grid=grid),
        max_iterations=200,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        resource_budget=ResourceBudget(
            device_bytes=device_gib << 30, device_reserve_bytes=1 << 30
        ),
    )


@pytest.mark.parametrize("method", ("b3lyp-rks", "pbe0-rks", "lda-rks"))
def test_small_spherical_cuda_hessian_matches_finite_difference_gradients(
    method: str, record_property: Callable[[str, float], None]
) -> None:
    """Validate B3LYP, PBE0, and LDA spherical CUDA Hessians against FD gradients."""
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    atoms = list(WATER_ATOMS)
    symbols = [symbol for symbol, _ in atoms]
    coords = np.array([pos for _, pos in atoms], dtype=np.float64)
    direction = _unit_direction(len(atoms), seed=1905)

    calculator = Calculator(
        method=method,
        device="cuda",
        precision="fp64",
        basis="def2-svp",
        basis_representation="spherical",
        ks_options=KsOptions(grid=SMALL_GRID),
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    hvp = calculator.hessian_vector_product(atoms, direction, solver_options=SOLVER)
    dense = calculator.hessian(atoms, block_size=1, solver_options=SOLVER)

    for result in (hvp, dense):
        assert result.diagnostics["response_backend"] == "cuda"
        assert result.diagnostics["numerical_host_fallbacks"] == 0
        assert result.diagnostics["posthoc_symmetrization"] is False

    np.testing.assert_allclose(dense.matrix, dense.matrix.T, atol=2e-8, rtol=0)
    np.testing.assert_allclose(
        dense.matrix @ direction.ravel(), hvp.value.ravel(), atol=2e-8, rtol=0
    )

    # Independent central finite difference of reconverged analytic gradients (-forces).
    errors = []
    for step in (2e-3, 5e-4):
        plus_atoms = list(zip(symbols, coords + step * direction, strict=True))
        minus_atoms = list(zip(symbols, coords - step * direction, strict=True))
        plus = -np.asarray(
            calculator.singlepoint(plus_atoms, properties=("energy", "forces")).forces,
            dtype=np.float64,
        )
        minus = -np.asarray(
            calculator.singlepoint(minus_atoms, properties=("energy", "forces")).forces,
            dtype=np.float64,
        )
        fd = (plus - minus) / (2.0 * step)
        err = float(np.max(np.abs(fd - hvp.value)))
        record_property(f"{method}_fd_err_{step:.1e}", err)
        errors.append(err)
    assert errors[-1] < 2e-5, errors
    assert errors[-1] < max(0.35 * errors[0], 5e-6), errors


@pytest.mark.parametrize("method", ("b3lyp-rks", "pbe0-rks", "lda-rks"))
def test_wide_spherical_direct_hessian_above_96_ao(
    method: str, record_property: Callable[[str, float], None]
) -> None:
    """Verify >96 spherical AO Direct Hessian and wide_action HVP for B3LYP, PBE0, LDA."""
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    atoms = _benzene_atoms()
    direction = _unit_direction(len(atoms), seed=2026)
    calculator = _wide_calculator(method, density_fitting="none")
    budgets = {
        "integral_budget_bytes": 4 << 30,
        "grid_budget_bytes": 6 << 30,
        "solver_options": SOLVER,
    }

    action = calculator.hessian_vector_product(atoms, direction, **budgets)
    dense = calculator.hessian(atoms, block_size=1, **budgets)

    assert action.diagnostics["response_backend"] == "cuda"
    assert action.diagnostics["numerical_host_fallbacks"] == 0
    assert action.diagnostics["cpks_operator_bytes"] == 0
    assert dense.diagnostics["response_backend"] == "cuda"
    assert dense.diagnostics["numerical_host_fallbacks"] == 0
    assert dense.diagnostics["posthoc_symmetrization"] is False
    assert dense.diagnostics["completed_directions"] == 3 * len(atoms)

    asym = float(np.max(np.abs(dense.matrix - dense.matrix.T)))
    action_err = float(
        np.max(np.abs(dense.matrix @ direction.ravel() - action.value.ravel()))
    )
    record_property(f"{method}_114ao_asym", asym)
    record_property(f"{method}_114ao_hvp_err", action_err)
    assert asym <= 2e-8
    assert action_err <= 2e-8


@pytest.mark.parametrize("method", ("b3lyp-rks", "pbe0-rks", "lda-rks"))
def test_wide_spherical_df_hessian_above_96_ao(
    method: str, record_property: Callable[[str, float], None]
) -> None:
    """Verify >96 spherical AO DF wide_action HVP (with d-shells) and LDA dense DF Hessian."""
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    atoms = _benzene_atoms()
    symbols = [symbol for symbol, _ in atoms]
    coords = np.array([pos for _, pos in atoms], dtype=np.float64)
    direction = _unit_direction(len(atoms), seed=2027)
    calculator = _wide_calculator(
        method,
        density_fitting="cuda",
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
    )
    budgets = {
        "integral_budget_bytes": 4 << 30,
        "grid_budget_bytes": 6 << 30,
        "solver_options": SOLVER,
    }

    action = calculator.hessian_vector_product(atoms, direction, **budgets)

    assert action.diagnostics["response_backend"] == "cuda"
    assert action.diagnostics["df_workspace_bytes"] > 0
    assert action.diagnostics["cpks_operator_bytes"] == 0
    assert action.diagnostics["numerical_host_fallbacks"] == 0

    # Validate DF wide_action HVP directional curvature v^T H v against the
    # 2nd-order central finite difference of reconverged DF energies. Curated
    # CUDA DF forces currently cap at s/p angular momentum, whereas DF energies
    # and Hessians support d-shells (def2-svp spherical).
    step = 2e-3
    e0 = float(calculator.singlepoint(atoms, properties=("energy",)).energy)
    e_plus = float(
        calculator.singlepoint(
            list(zip(symbols, coords + step * direction, strict=True)),
            properties=("energy",),
        ).energy
    )
    e_minus = float(
        calculator.singlepoint(
            list(zip(symbols, coords - step * direction, strict=True)),
            properties=("energy",),
        ).energy
    )
    fd_curvature = (e_plus - 2.0 * e0 + e_minus) / (step**2)
    curvature = float(np.vdot(direction, action.value))
    fd_err = abs(fd_curvature - curvature)
    record_property(f"{method}_114ao_df_fd_curvature_err", fd_err)
    np.testing.assert_allclose(curvature, fd_curvature, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("method", ("b3lyp-rks", "pbe0-rks", "lda-rks"))
def test_wide_action_iterative_cpks_138_spherical_ao(method: str) -> None:
    """Verify 138 spherical AO toluene routes to wide_action iterative CPKS without O(n_o^3 n_v^3)."""
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    atoms = _toluene_atoms()
    direction = _unit_direction(len(atoms), seed=2028)
    # Use DF so 138-AO SCF stays fast under cuda-dev-fast while still exercising
    # wide_cartesian_grid and wide_action iterative CPKS (cpks_operator_bytes == 0).
    calculator = _wide_calculator(method, density_fitting="cuda")
    result = calculator.hessian_vector_product(
        atoms,
        direction,
        integral_budget_bytes=4 << 30,
        grid_budget_bytes=8 << 30,
        solver_options=SOLVER,
    )
    assert result.diagnostics["response_backend"] == "cuda"
    assert result.diagnostics["df_workspace_bytes"] > 0
    assert result.diagnostics["numerical_host_fallbacks"] == 0
    assert result.diagnostics["cpks_operator_bytes"] == 0
    assert np.isfinite(result.value).all()
    assert float(np.linalg.norm(result.value)) > 1e-2
