"""Qualify wide-grid (>96 spherical AO) CUDA Hessians/HVPs for M06-2X and MN15."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc._native_hessian import canonical_cuda_split_hybrid_domain
from generativeqc.response_solver import GMRESOptions
from generativeqc_compiler.common.resources import ResourceBudget
from generativeqc_compiler.method import resolve_method

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm GPU",
)

WIDE_GRID = GridSpec(radial_points=12, angular_polar=6, angular_azimuth=12)
SOLVER = GMRESOptions(atol=1e-12, rtol=1e-10)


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


def _unit_direction(natoms: int, seed: int = 2027) -> np.ndarray:
    """Construct a translation-free unit nuclear displacement."""
    generator = np.random.default_rng(seed)
    motion = generator.normal(size=(natoms, 3))
    motion -= motion.mean(axis=0)
    return motion / np.linalg.norm(motion)


@pytest.mark.parametrize(
    ("method", "identifier"), (("m06-2x-rks", "M06-2X"), ("mn15-rks", "MN15"))
)
@pytest.mark.parametrize("density_fitting", ("none", "cuda"))
def test_wide_benzene_split_hybrid_cuda_hvp_matches_force_fd(
    method: str, identifier: str, density_fitting: str
) -> None:
    """114-AO benzene M06-2X/MN15 wide-grid CUDA HVP matches central force FD."""
    calc = Calculator(
        method=method,
        basis="def2-svp",
        auxiliary_basis="def2-svp" if density_fitting == "cuda" else None,
        basis_representation="spherical",
        device="cuda",
        precision="fp64",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=WIDE_GRID),
        resource_budget=ResourceBudget(device_bytes=16 << 30),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    if (
        canonical_cuda_split_hybrid_domain(
            calc._library, resolve_method(identifier, spin="unpolarized")
        )
        is None
    ):
        pytest.skip(
            f"{identifier} stationary variational point is not enabled in this build"
        )
    assert "hvp" in calc.second_order_capabilities

    atoms = _benzene_atoms()
    direction = _unit_direction(len(atoms))
    hvp = calc.hessian_vector_product(
        atoms,
        direction,
        grid_budget_bytes=4 << 30,
        integral_budget_bytes=3 << 30,
        solver_options=SOLVER,
    )
    assert hvp.value.shape == (len(atoms), 3)
    assert np.all(np.isfinite(hvp.value))
    np.testing.assert_allclose(hvp.value.sum(axis=0), 0.0, atol=5e-5)

    step = 1e-4
    coords = np.array([pos for _, pos in atoms], dtype=np.float64)
    force_calc = Calculator(
        method=method,
        basis="def2-svp",
        auxiliary_basis="def2-svp" if density_fitting == "cuda" else None,
        basis_representation="spherical",
        device="cuda",
        precision="fp64",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=WIDE_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    plus = force_calc.singlepoint(
        [
            (sym, tuple(float(v) for v in coords[i] + step * direction[i]))
            for i, (sym, _) in enumerate(atoms)
        ],
        properties=("energy", "forces"),
    )
    minus = force_calc.singlepoint(
        [
            (sym, tuple(float(v) for v in coords[i] - step * direction[i]))
            for i, (sym, _) in enumerate(atoms)
        ],
        properties=("energy", "forces"),
    )
    assert plus.forces is not None and minus.forces is not None
    numeric_hvp = -(plus.forces - minus.forces) / (2.0 * step)
    np.testing.assert_allclose(hvp.value, numeric_hvp, atol=5e-5, rtol=1e-3)
