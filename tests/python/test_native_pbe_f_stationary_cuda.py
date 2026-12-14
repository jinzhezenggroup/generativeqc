"""Narrow CUDA admission for spherical Direct PBE-RKS f-shell forces."""

from __future__ import annotations

import json
import os
from time import perf_counter
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    BasisProvenance,
    BasisSet,
    BasisShell,
    Calculator,
    ElementBasis,
    GridSpec,
    KsOptions,
)
from generativeqc._dft_gradient import StationaryKsState
from generativeqc.profiles import canonical_hash
from generativeqc_compiler.dft import NativeAO
from test_dft_complete_cpu import independent_global_hybrid_gradient

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm CUDA job",
)

ATOMS = [("H", (0.0, 0.0, -0.72)), ("H", (0.06, -0.03, 0.73))]
CHARGE = 0
MULTIPLICITY = 1
GRID = GridSpec(radial_points=24, angular_polar=12, angular_azimuth=24)
BASIS_PAYLOAD = (
    (
        0,
        ("3.425250914", "0.6239137298", "0.168855404"),
        (("0.1543289673", "0.5353281423", "0.4446345422"),),
    ),
    (1, ("0.9",), (("1.0",),)),
    (2, ("0.7",), (("1.0",),)),
    (3, ("0.55",), (("1.0",),)),
)


def basis_set(representation: str) -> BasisSet:
    """Return the same all-electron s/p/d/f H basis in either AO layout."""
    return BasisSet(
        "native-direct-pbe-spdf-boundary",
        (ElementBasis(1, tuple(BasisShell(*shell) for shell in BASIS_PAYLOAD)),),
        BasisProvenance(
            "inline all-electron Direct PBE f-shell qualification fixture",
            "1",
            "CC0-1.0",
            canonical_hash(BASIS_PAYLOAD),
        ),
        representation=representation,
    )


def calculator(method: str, representation: str) -> Calculator:
    """Build an exact FP64 CUDA Direct context with an explicit test grid."""
    return Calculator(
        method=method,
        basis=basis_set(representation),
        basis_representation=representation,
        device="cuda",
        density_fitting="none",
        precision="fp64",
        initial_guess=None,
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-12,
        max_iterations=200,
    )


def _forbid_python_force(batch: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail(
            "qualified Direct PBE f-shell force entered Python force orchestration"
        )

    for name in (
        "_public_dft_cuda_force",
        "_public_dft_cpu_force",
        "_stationary_cuda_compiler",
    ):
        monkeypatch.setattr(batch, name, forbidden)
    monkeypatch.setattr(StationaryKsState, "from_native", forbidden)


def test_public_direct_pbe_rks_spherical_f_force_matches_independent_pyscf(
    monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    """Replay cold, warm and moved f-shell forces through the native owner."""
    import pyscf

    calc = calculator("pbe-rks", "spherical")
    basis = basis_set("spherical")
    original_coordinates = np.asarray([position for _, position in ATOMS])
    moved_coordinates = original_coordinates.copy()
    moved_coordinates[1] += np.asarray((0.035, -0.025, 0.02))
    moved_atoms = [
        (symbol, tuple(position))
        for (symbol, _), position in zip(ATOMS, moved_coordinates, strict=True)
    ]
    assert not np.array_equal(original_coordinates, moved_coordinates)

    receipts: dict[str, dict[str, Any]] = {}
    with calc.prepare_batch(
        [ATOMS], charges=[CHARGE], multiplicities=[MULTIPLICITY], warm_start=True
    ) as batch:
        assert batch._native_dft_force_eligible()

        def execute_force(
            phase: str,
            coordinates: list[np.ndarray] | None = None,
            *,
            strict: bool = True,
        ) -> Any:
            assert batch._native_dft_force_eligible()
            started = perf_counter()
            with monkeypatch.context() as patch:
                _forbid_python_force(batch, patch)
                item = batch.execute(
                    coordinates,
                    strict=strict,
                    properties=("energy", "forces"),
                ).items[0]
            endpoint_seconds = perf_counter() - started
            diagnostic = item.ks_diagnostic
            transport = batch.ks_transport_diagnostics[0]
            receipts[phase] = {
                "endpoint_seconds": endpoint_seconds,
                "status": item.status,
                "status_message": item.status_message,
                "backend": item.executed_backend,
                "converged": item.converged,
                "warm_start_used": item.warm_start_used,
                "iterations": item.iterations,
                "fock_builds": item.fock_builds,
                "ks_diagnostic": (
                    None
                    if diagnostic is None
                    else {
                        "grid_points": diagnostic.grid_points,
                        "tile_points": diagnostic.tile_points,
                        "fock_builds": diagnostic.fock_builds,
                        "coulomb_exchange_work": diagnostic.coulomb_exchange_work,
                    }
                ),
                "cuda_transport": (
                    None if transport is None else transport.to_payload()
                ),
            }
            return item

        cold = execute_force("cold-original")
        assert cold.succeeded and cold.converged and cold.executed_backend == "cuda"
        assert not cold.warm_start_used
        with NativeAO(
            ATOMS,
            basis=basis,
            representation="spherical",
            charge=CHARGE,
            multiplicity=MULTIPLICITY,
        ) as native_basis:
            state = StationaryKsState.from_native(batch, native_basis)
            try:
                assert state.identity.method == "pbe-rks"
                assert state._source.backend == "cuda"
                assert state._source.metadata[0] == 3
                original_grid_points = len(state.grid.points)
                original_basis_receipt = {
                    "identity": native_basis.identity,
                    "representation": native_basis.representation,
                    "maximum_angular": max(
                        shell.angular_momentum for shell in native_basis.shells
                    ),
                    "nao": native_basis.nao,
                    "atoms": native_basis.natom,
                }
                reference_energy, reference_gradient = (
                    independent_global_hybrid_gradient(
                        native_basis, state, "pbe-rks", xc="PBE"
                    )
                )
            finally:
                state._source.close()
        assert cold.energy == pytest.approx(reference_energy, abs=2e-9)
        np.testing.assert_allclose(cold.forces, -reference_gradient, atol=3e-7, rtol=0)
        np.testing.assert_allclose(cold.forces.sum(axis=0), 0, atol=3e-10, rtol=0)

        warm = execute_force("warm-original")
        assert warm.succeeded and warm.converged and warm.executed_backend == "cuda"
        assert warm.warm_start_used
        assert warm.energy == pytest.approx(cold.energy, abs=2e-9)
        np.testing.assert_allclose(warm.forces, cold.forces, atol=3e-7, rtol=0)

        # Passing new coordinates through the already prepared owner forces a
        # native geometry rebuild; it is not a replay of the original snapshot.
        moved = execute_force("moved", [moved_coordinates])
        assert moved.succeeded and moved.converged and moved.executed_backend == "cuda"
        assert moved.warm_start_used

        failed = execute_force(
            "invalid-coordinate-rollback", [np.zeros((1, 3))], strict=False
        )
        assert not failed.succeeded and failed.forces is None
        restored = execute_force("moved-after-failure", [moved_coordinates])
        assert restored.succeeded and restored.converged
        assert restored.executed_backend == "cuda" and restored.warm_start_used
        assert restored.energy == pytest.approx(moved.energy, abs=2e-9)
        np.testing.assert_allclose(restored.forces, moved.forces, atol=3e-7, rtol=0)

        with NativeAO(
            moved_atoms,
            basis=basis,
            representation="spherical",
            charge=CHARGE,
            multiplicity=MULTIPLICITY,
        ) as moved_basis:
            moved_state = StationaryKsState.from_native(batch, moved_basis)
            try:
                assert moved_state.identity.method == "pbe-rks"
                assert moved_state._source.backend == "cuda"
                assert moved_state._source.metadata[0] == 3
                moved_grid_points = len(moved_state.grid.points)
                moved_basis_identity = moved_basis.identity
                moved_reference_energy, moved_reference_gradient = (
                    independent_global_hybrid_gradient(
                        moved_basis, moved_state, "pbe-rks", xc="PBE"
                    )
                )
            finally:
                moved_state._source.close()
        assert moved.energy == pytest.approx(moved_reference_energy, abs=2e-9)
        np.testing.assert_allclose(
            moved.forces, -moved_reference_gradient, atol=3e-7, rtol=0
        )
        np.testing.assert_allclose(moved.forces.sum(axis=0), 0, atol=3e-10, rtol=0)
        record_property(
            "native_pbe_f_stationary_receipt",
            json.dumps(
                {
                    "pyscf_version": pyscf.__version__,
                    "method": "pbe-rks",
                    "backend": cold.executed_backend,
                    "original_basis": original_basis_receipt,
                    "moved_basis_identity": moved_basis_identity,
                    "grid_points": moved_grid_points,
                    "original_grid_points": original_grid_points,
                    "cold_energy": cold.energy,
                    "cold_forces": np.asarray(cold.forces).tolist(),
                    "moved_coordinates": moved_coordinates.tolist(),
                    "moved_energy": moved.energy,
                    "moved_forces": np.asarray(moved.forces).tolist(),
                    "independent_moved_energy": moved_reference_energy,
                    "independent_moved_gradient": moved_reference_gradient.tolist(),
                    "endpoint_native_transport_receipts": receipts,
                    "native_stationary_force_work": (
                        "not exposed by the public batch result"
                    ),
                },
                allow_nan=False,
                sort_keys=True,
            ),
        )


@pytest.mark.parametrize(
    "method,representation,multiplicity",
    (
        ("pbe-rks", "cartesian", 1),
        ("pbe-uks", "spherical", 3),
        ("lda-rks", "spherical", 1),
    ),
)
def test_direct_f_shell_native_force_admission_is_orthogonal(
    method: str, representation: str, multiplicity: int
) -> None:
    """Cartesian/spherical, restricted/unrestricted, and non-PBE f-shell Direct models share native forces."""
    calc = calculator(method, representation)
    with calc.prepare_batch(
        [ATOMS], charges=[CHARGE], multiplicities=[multiplicity]
    ) as batch:
        assert batch._native_dft_force_eligible()
