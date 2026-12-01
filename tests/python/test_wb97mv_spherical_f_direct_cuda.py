"""Native exact-Direct WB97M-V force coverage for spherical f-shell bases.

Run with ``GENERATIVEQC_TEST_WB97MV_CUDA=1`` in a finite Slurm GPU allocation.
The test requires the complete independent GPU4PySCF oracle and forbids the
Python compatibility force consumer for the newly admitted native rows.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

CASES = (
    pytest.param(
        "wb97m-v",
        0,
        (
            ("O", (0.02, -0.03, 0.04)),
            ("H", (0.1, 1.43, 1.1)),
            ("H", (-0.15, -1.45, 1.12)),
        ),
        id="rks-water-def2-tzvp-spherical-f",
    ),
    pytest.param(
        "wb97m-v-uks",
        1,
        (
            ("N", (0.02, -0.03, 0.04)),
            ("H", (0.1, 1.51, 1.12)),
            ("H", (-0.15, -1.55, 1.13)),
        ),
        id="uks-nh2-def2-tzvp-spherical-f",
    ),
)


@pytest.mark.parametrize(("method", "spin", "atoms"), CASES)
def test_spherical_f_shell_uses_native_force_and_matches_independent_endpoint(
    method: str,
    spin: int,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.environ.get("GENERATIVEQC_TEST_WB97MV_CUDA") != "1":
        pytest.skip("set GENERATIVEQC_TEST_WB97MV_CUDA=1 inside Slurm")
    assert os.environ.get("SLURM_JOB_ID"), "real CUDA force tests require Slurm"
    pytest.importorskip("pyscf")
    import cupy as cp
    from generativeqc import Calculator, GridSpec, KsOptions
    from generativeqc_compiler.dft.nonlocal_policy import (
        MOLECULAR_VV10_DENSITY_THRESHOLD,
    )
    from pyscf import gto

    from benchmarks.readme_wb97mv import (
        reference_engine,
        reference_sample,
        reference_vv10_domain,
    )

    assert any(int(shell[0]) == 3 for shell in gto.basis.load("def2-tzvp", atoms[0][0]))
    grid = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
    coordinates = np.asarray([position for _, position in atoms])
    moved_coordinates = coordinates.copy()
    moved_coordinates[-1] += (0.02, -0.01, 0.03)
    moved_atoms = tuple(
        (symbol, tuple(position))
        for (symbol, _), position in zip(atoms, moved_coordinates, strict=True)
    )
    density_threshold = float(MOLECULAR_VV10_DENSITY_THRESHOLD)
    with reference_vv10_domain(density_threshold):
        oracle = reference_sample(
            reference_engine(atoms, "def2-tzvp", grid, spin=spin), cp
        )
        moved_oracle = reference_sample(
            reference_engine(moved_atoms, "def2-tzvp", grid, spin=spin), cp
        )

    calculator = Calculator(
        method=method,
        basis="def2-tzvp",
        basis_representation="spherical",
        device="cuda",
        density_fitting="none",
        ks_options=KsOptions(grid=grid),
        initial_guess=None,
        max_iterations=200,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    assert calculator.capabilities.supported_properties == frozenset(
        {"energy", "forces"}
    )

    def forbid_python_force(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail(
            "qualified f-shell force invoked the Python CUDA compatibility consumer"
        )

    closed_batch = None
    try:
        with calculator.prepare_batch(
            [atoms], multiplicities=[spin + 1], warm_start=True
        ) as batch:
            assert batch._native_dft_force_eligible(0)
            assert batch.capabilities == calculator.capabilities
            monkeypatch.setattr(batch, "_public_dft_cuda_force", forbid_python_force)

            cold = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            warm = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            assert cold.converged and warm.converged
            assert cold.executed_backend == warm.executed_backend == "cuda"
            assert abs(cold.energy - oracle["energies_hartree"][0]) < 1e-8
            np.testing.assert_allclose(
                cold.forces, oracle["forces_hartree_per_bohr"][0], atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(warm.forces, cold.forces, atol=2e-8, rtol=0)
            np.testing.assert_allclose(cold.forces.sum(axis=0), 0, atol=2e-8, rtol=0)

            direction = np.random.default_rng(13421389).normal(size=coordinates.shape)
            direction -= direction.mean(axis=0)
            direction /= np.linalg.norm(direction)
            analytic = -float(np.vdot(cold.forces, direction))
            step = 1e-3
            displaced_energies = {}
            for multiple in (-2, -1, 1, 2):
                displaced = coordinates + multiple * step * direction
                energy = batch.execute(
                    [displaced], strict=True, properties=("energy",)
                ).items[0]
                assert energy.converged
                displaced_energies[multiple] = energy.energy
            finite_difference = (
                displaced_energies[-2]
                - 8 * displaced_energies[-1]
                + 8 * displaced_energies[1]
                - displaced_energies[2]
            ) / (12 * step)
            assert abs(finite_difference - analytic) < 2e-6

            moved = batch.execute(
                [moved_coordinates], strict=True, properties=("energy", "forces")
            ).items[0]
            assert moved.converged and moved.executed_backend == "cuda"
            assert abs(moved.energy - moved_oracle["energies_hartree"][0]) < 1e-8
            np.testing.assert_allclose(
                moved.forces,
                moved_oracle["forces_hartree_per_bohr"][0],
                atol=1e-7,
                rtol=0,
            )
            closed_batch = batch
        assert closed_batch is not None
        with pytest.raises(RuntimeError, match="prepared batch is closed"):
            closed_batch.execute(strict=True, properties=("energy", "forces"))
    finally:
        calculator.clear_cache()
