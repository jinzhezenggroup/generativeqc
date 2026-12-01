"""Qualify the explicit public RI-J/COSX-K model, not RI-K force parity."""

from __future__ import annotations

import os
from contextlib import closing

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, Result
from generativeqc._ks_snapshot import NativeKsSnapshot

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)


def _calculator(method: str, **overrides: object) -> Calculator:
    options = {
        "method": method,
        "device": "cuda",
        "precision": "fp64",
        "basis": "sto-3g",
        "density_fitting": "cuda",
        "auxiliary_basis": "sto-3g",
        "ks_options": KsOptions(grid=GridSpec(12, 6, 12), exchange_provider="cosx-v1"),
        "energy_tolerance": 1e-11,
        "density_tolerance": 1e-9,
    }
    options.update(overrides)
    return Calculator(**options)


def _h2(distance: float) -> list[tuple[str, tuple[float, float, float]]]:
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance))]


@pytest.mark.parametrize(
    "method,charge,multiplicity",
    [("pbe0-rks", 0, 1), ("pbe0-uks", 1, 2), ("b3lyp-rks", 0, 1), ("b3lyp-uks", 1, 2)],
)
def test_cosx_public_energy_force_and_replay(
    method: str, charge: int, multiplicity: int
) -> None:
    calculator = _calculator(method)
    properties = ("energy", "forces")
    distance = 1.80 if method.startswith("b3lyp") else 1.45

    def geometry(separation: float) -> list[tuple[str, tuple[float, float, float]]]:
        if method.startswith("b3lyp"):
            # Asymmetric water also exercises orbital-p response; its cation
            # has distinct, nonempty alpha and beta densities.
            return [
                ("O", (0.0, 0.0, 0.0)),
                ("H", (1.75, 0.0, -0.45)),
                ("H", (0.05, 0.1, separation)),
            ]
        return _h2(separation)

    def cold(separation: float, requested: tuple[str, ...] = properties) -> Result:
        return calculator.singlepoint(
            geometry(separation),
            charge=charge,
            multiplicity=multiplicity,
            properties=requested,
        )

    try:
        initial = cold(distance)
        assert initial.converged and initial.executed_backend == "cuda"
        assert initial.exchange_provider == "cosx-v1"
        assert initial.forces is not None
        np.testing.assert_allclose(initial.forces.sum(axis=0), 0.0, atol=2e-8)
        # Rebuild the entire SCF/RI-J/COSX grid model on both sides of the
        # displacement. No analytic source or reference density enters the oracle.
        for step in (2e-3, 1e-3):
            plus = cold(distance + step, ("energy",))
            minus = cold(distance - step, ("energy",))
            assert plus.converged and minus.converged
            assert plus.forces is None and minus.forces is None
            assert initial.forces[-1, 2] == pytest.approx(
                -(plus.energy - minus.energy) / (2 * step), abs=4e-6
            )
        with calculator.prepare_batch(
            [geometry(distance)],
            charges=[charge],
            multiplicities=[multiplicity],
            warm_start=True,
        ) as owner:
            first = owner.execute(properties=properties, strict=True).items[0]
            assert first.succeeded and not first.warm_start_used
            assert first.exchange_provider == "cosx-v1"
            assert first.energy == pytest.approx(initial.energy, abs=5e-10)
            np.testing.assert_allclose(first.forces, initial.forces, atol=5e-9)
            with closing(
                NativeKsSnapshot(owner, 0, allow_reference_domain=True)
            ) as snapshot:
                assert snapshot.fock_provider_proof() == (
                    "density-fitted",
                    "seminumerical-cosx",
                    1e-10,
                )
                warm = owner.execute(properties=properties, strict=True).items[0]
                assert warm.warm_start_used
                with pytest.raises(ValueError, match="stale"):
                    snapshot.check_current()
            moved_distance = distance + 0.07
            moved_coordinates = np.array(
                [coordinates for _, coordinates in geometry(moved_distance)]
            )
            moved = owner.execute(
                [moved_coordinates],
                properties=properties,
                strict=True,
            ).items[0]
            fresh = cold(moved_distance)
            assert moved.succeeded and moved.warm_start_used
            assert moved.energy == pytest.approx(fresh.energy, abs=5e-10)
            np.testing.assert_allclose(moved.forces, fresh.forces, atol=5e-9)
            failed = owner.execute(
                [np.zeros_like(moved_coordinates)], properties=properties, strict=False
            ).items[0]
            assert not failed.succeeded and failed.forces is None
            recovered = owner.execute(
                [moved_coordinates],
                properties=properties,
                strict=True,
            ).items[0]
            assert recovered.warm_start_used
            assert recovered.energy == pytest.approx(moved.energy, abs=5e-10)
            np.testing.assert_allclose(recovered.forces, moved.forces, atol=5e-9)
    finally:
        calculator.clear_cache()


def test_cosx_refuses_unqualified_requests() -> None:
    with pytest.raises(NotImplementedError, match="COSX-v1"):
        _calculator("pbe0-rks", device="cpu", density_fitting="cpu")
    with pytest.raises(NotImplementedError, match="COSX-v1"):
        _calculator("pbe0-rks", density_fitting="auto")
    for method, options in (
        ("pbe-rks", {}),
        ("wb97m-v-rks", {}),
        ("pbe0-rks", {"density_fitting_memory_budget_bytes": 1}),
    ):
        calculator = _calculator(method, **options)
        try:
            with pytest.raises(RuntimeError):
                calculator.singlepoint(_h2(1.45), properties=("energy",))
        finally:
            calculator.clear_cache()
