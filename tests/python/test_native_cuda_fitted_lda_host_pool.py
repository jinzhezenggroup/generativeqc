"""Fitted CUDA LDA/PBE energy and force fleets lease their native host envelope."""

import os
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator
from generativeqc.host_resources import HostResources
from test_dft_df_public import pyscf_energy

H2 = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
HEH = [("He", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm GPU job",
)


@pytest.mark.parametrize(
    ("method", "functional"),
    [
        ("lda-rks", "LDA_X,LDA_C_PW"),
        ("pbe-rks", "PBE"),
        ("pbe0-rks", "PBE0"),
        ("b3lyp-rks", "B3LYP"),
        ("r2scan-rks", "R2SCAN"),
        ("lda-uks", "LDA_X,LDA_C_PW"),
        ("pbe-uks", "PBE"),
        ("pbe0-uks", "PBE0"),
        ("b3lyp-uks", "B3LYP"),
        ("r2scan-uks", "R2SCAN"),
    ],
)
def test_fitted_rks_energy_fleet_host_lease(method: str, functional: str) -> None:
    """Admission is exact, transactional, and stable across moved warm replay."""
    assert os.environ.get("SLURM_JOB_ID")
    # Exercise the shared auxiliary basis on all methods, not per-item bases.
    uks = method.endswith("-uks")
    multiplicity = 2 if uks else 1
    systems = [HEH if uks else H2]
    inputs = {"multiplicities": [multiplicity]}
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cuda",
        density_fitting="cuda",
        initial_guess=None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    properties = ("energy",)
    plan = calculator.estimate_resources(
        systems, properties=properties, **inputs
    ).require_feasible()
    assert tuple(plan.requests[0].identity.observables) == properties
    moved_atoms = (
        [("He", (0.0, 0.0, -0.8)), ("H", (0.0, 0.0, 0.8))]
        if uks
        else [("H", (0.0, 0.0, -0.8)), ("H", (0.0, 0.0, 0.8))]
    )
    moved = [[position for _, position in moved_atoms]]
    coordinates = (None, None, moved, moved)
    cold_reference = [
        pyscf_energy(calculator, atoms, multiplicity, functional) for atoms in systems
    ]
    moved_reference = [pyscf_energy(calculator, moved_atoms, multiplicity, functional)]
    references = (cold_reference, cold_reference, moved_reference, moved_reference)

    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as plain:
        expected = [
            [
                item.energy
                for item in plain.execute(
                    coords, strict=True, properties=properties
                ).items
            ]
            for coords in coordinates
        ]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=probe, **inputs
        ):
            quoted = probe.snapshot()
            assert quoted.owner_count == 1
            assert quoted.retained_bytes > 0 and quoted.workspace_bytes > 0
        assert probe.snapshot().owner_count == 0
    exact = quoted.retained_bytes + quoted.workspace_bytes

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError) as refused:
            calculator.prepare_batch(
                systems, resource_plan=plan, host_resources=short, **inputs
            )
        device = refused.value.resource_diagnostics["preparation"]["device_ledger"]
        assert (
            device["allocations"]
            == device["rejected_allocations"]
            == device["live_bytes"]
            == 0
        )
        assert short.snapshot() == before

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            with pytest.raises(NotImplementedError):
                batch.execute(properties=("energy", "forces"))
            for replay, (geometry, plain_target, independent_target) in enumerate(
                zip(coordinates, expected, references, strict=True)
            ):
                result = batch.execute(geometry, strict=True, properties=properties)
                assert all(
                    item.converged and item.executed_backend == "cuda"
                    for item in result.items
                )
                if replay in (1, 3):
                    assert all(item.warm_start_used for item in result.items)
                actual = [item.energy for item in result.items]
                np.testing.assert_allclose(actual, plain_target, rtol=0, atol=1e-10)
                np.testing.assert_allclose(
                    actual, independent_target, rtol=0, atol=1e-8
                )
                assert pool.snapshot() == live
        cleared = pool.snapshot()
        assert (
            cleared.owner_count
            == cleared.retained_bytes
            == cleared.workspace_bytes
            == 0
        )

    aggregate = 2 * quoted.retained_bytes + quoted.workspace_bytes
    with HostResources(aggregate - 1) as pool:
        empty = pool.snapshot()
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ):
            first = pool.snapshot()
            assert first.owner_count == 1
            with pytest.raises(MemoryError, match="shared host capacity exceeded"):
                calculator.prepare_batch(
                    systems, resource_plan=plan, host_resources=pool, **inputs
                )
            assert pool.snapshot() == first
        assert pool.snapshot() == empty
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ):
            assert pool.snapshot() == first
        assert pool.snapshot() == empty

    with HostResources(aggregate) as pool:
        empty = pool.snapshot()
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ) as survivor:
            first = pool.snapshot()
            assert first.owner_count == 1
            with calculator.prepare_batch(
                systems, resource_plan=plan, host_resources=pool, **inputs
            ):
                both = pool.snapshot()
                assert both.owner_count == 2
                assert both.retained_bytes == 2 * quoted.retained_bytes
                assert both.workspace_bytes == quoted.workspace_bytes
            assert pool.snapshot() == first
            item = survivor.execute(strict=True, properties=properties).items[0]
            assert item.converged and item.executed_backend == "cuda"
            assert item.energy == pytest.approx(cold_reference[0], abs=1e-8)
            assert pool.snapshot() == first
        assert pool.snapshot() == empty


@pytest.mark.parametrize(
    ("method", "functional"),
    [
        ("lda-rks", "LDA_X,LDA_C_PW"),
        ("pbe-rks", "PBE"),
        ("pbe0-rks", "PBE0"),
        ("b3lyp-rks", "B3LYP"),
        ("r2scan-rks", "R2SCAN"),
        ("lda-uks", "LDA_X,LDA_C_PW"),
        ("pbe-uks", "PBE"),
        ("pbe0-uks", "PBE0"),
        ("b3lyp-uks", "B3LYP"),
        ("r2scan-uks", "R2SCAN"),
    ],
)
def test_fitted_rks_force_fleet_host_lease(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    functional: str,
) -> None:
    """Force admission accounts for its native owners and rolls back atomically."""
    assert os.environ.get("SLURM_JOB_ID")
    uks = method.endswith("-uks")
    multiplicity = 2 if uks else 1
    initial_atoms = HEH if uks else H2
    moved_atoms = (
        [("He", (0.0, 0.0, -0.8)), ("H", (0.0, 0.0, 0.8))]
        if uks
        else [("H", (0.0, 0.0, -0.8)), ("H", (0.0, 0.0, 0.8))]
    )
    inputs = {"multiplicities": [multiplicity]}
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cuda",
        density_fitting="cuda",
        initial_guess=None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    systems = [initial_atoms]
    properties = ("energy", "forces")
    plan = calculator.estimate_resources(
        systems, properties=properties, **inputs
    ).require_feasible()

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=probe, **inputs
        ):
            quote = probe.snapshot()
            assert quote.owner_count == 1
            assert quote.retained_bytes > 0 and quote.workspace_bytes > 0
        assert probe.snapshot().owner_count == 0
    exact = quote.retained_bytes + quote.workspace_bytes

    energy_plan = calculator.estimate_resources(
        systems, properties=("energy",), **inputs
    ).require_feasible()
    with (
        HostResources(1 << 62) as energy_probe,
        calculator.prepare_batch(
            systems, resource_plan=energy_plan, host_resources=energy_probe, **inputs
        ),
    ):
        energy_quote = energy_probe.snapshot()
    energy_exact = energy_quote.retained_bytes + energy_quote.workspace_bytes
    assert exact > energy_exact

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError) as refused:
            calculator.prepare_batch(
                systems, resource_plan=plan, host_resources=short, **inputs
            )
        device = refused.value.resource_diagnostics["preparation"]["device_ledger"]
        assert (
            device["allocations"]
            == device["rejected_allocations"]
            == device["live_bytes"]
            == 0
        )
        assert short.snapshot() == before

    def reference(
        atoms: list[tuple[str, tuple[float, float, float]]],
    ) -> tuple[float, np.ndarray]:
        """Rebuild the moving grid for every independent PySCF energy."""
        step = 5e-4
        forces = np.zeros((len(atoms), 3))
        for atom, axis in np.ndindex(forces.shape):
            energies = []
            for offset in (-2, -1, 1, 2):
                displaced = list(atoms)
                symbol, origin = displaced[atom]
                point = list(origin)
                point[axis] += offset * step
                displaced[atom] = (symbol, (point[0], point[1], point[2]))
                energies.append(
                    pyscf_energy(calculator, displaced, multiplicity, functional)
                )
            forces[atom, axis] = -(
                energies[0] - 8 * energies[1] + 8 * energies[2] - energies[3]
            ) / (12 * step)
        return pyscf_energy(calculator, atoms, multiplicity, functional), forces

    energy, reference_forces = reference(initial_atoms)
    moved_energy, moved_reference_forces = reference(moved_atoms)
    from generativeqc.batch import PreparedBatch

    def forbidden_force(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("lease-qualified fitted force entered a Python controller")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden_force)
    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden_force)

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            cold = batch.execute(strict=True, properties=properties).items[0]
            assert cold.converged and cold.executed_backend == "cuda"
            assert cold.energy == pytest.approx(energy, abs=1e-8)
            np.testing.assert_allclose(cold.forces, reference_forces, atol=3e-7, rtol=0)

            replay = batch.execute(strict=True, properties=properties).items[0]
            assert replay.warm_start_used
            np.testing.assert_allclose(replay.forces, cold.forces, atol=2e-8, rtol=0)

            moved_coordinates = [position for _, position in moved_atoms]
            moved = batch.execute(
                coordinates=(moved_coordinates,), strict=True, properties=properties
            ).items[0]
            assert moved.warm_start_used and moved.converged
            assert moved.energy == pytest.approx(moved_energy, abs=1e-8)
            np.testing.assert_allclose(
                moved.forces, moved_reference_forces, atol=3e-7, rtol=0
            )
            moved_warm = batch.execute(
                coordinates=(moved_coordinates,), strict=True, properties=properties
            ).items[0]
            assert moved_warm.warm_start_used and moved_warm.converged
            assert moved_warm.energy == pytest.approx(moved_energy, abs=1e-8)
            np.testing.assert_allclose(
                moved_warm.forces, moved.forces, atol=2e-8, rtol=0
            )
            assert pool.snapshot() == live
        cleared = pool.snapshot()
        assert (
            cleared.owner_count
            == cleared.retained_bytes
            == cleared.workspace_bytes
            == 0
        )


@pytest.mark.parametrize(
    ("method", "uks", "initial_guess"),
    [
        ("r2scan-rks", False, None),
        ("r2scan-uks", True, None),
        ("r2scan+rvv10-rks", False, None),
        ("wb97m-v", False, None),
        ("wb97m-v-uks", True, None),
        ("pbe-rks", False, "huckel"),
    ],
)
def test_fitted_cuda_nonlocal_and_huckel_force_host_lease(
    method: str, uks: bool, initial_guess: str | None
) -> None:
    """Fitted CUDA nonlocal/radial models and Huckel cold guesses lease host memory."""
    from generativeqc import InitialGuessSpec

    assert os.environ.get("SLURM_JOB_ID")
    systems = [HEH if uks else H2]
    inputs = {"multiplicities": [2 if uks else 1]}
    guess_spec = InitialGuessSpec(initial_guess) if initial_guess is not None else None
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cuda",
        density_fitting="cuda",
        initial_guess=guess_spec,
    )
    properties = ("energy", "forces")
    plan = calculator.estimate_resources(
        systems, properties=properties, **inputs
    ).require_feasible()
    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as plain:
        target = plain.execute(properties=properties, strict=True).items[0]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=probe, **inputs
        ):
            quote = probe.snapshot()
            assert quote.owner_count == 1
            assert quote.retained_bytes > 0 and quote.workspace_bytes > 0
        assert probe.snapshot().owner_count == 0
    exact = quote.retained_bytes + quote.workspace_bytes

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError, match="shared host capacity exceeded"):
            calculator.prepare_batch(
                systems, resource_plan=plan, host_resources=short, **inputs
            )
        assert short.snapshot() == before

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            item = batch.execute(properties=properties, strict=True).items[0]
            assert item.converged and item.executed_backend == "cuda"
            assert item.energy == pytest.approx(target.energy, abs=1e-10)
            np.testing.assert_allclose(item.forces, target.forces, atol=1e-9, rtol=0)
            assert pool.snapshot() == live
        assert pool.snapshot().owner_count == 0


def test_fitted_cuda_ecp_energy_host_lease() -> None:
    """Fitted scalar-ECP CUDA KS admits an explicit ECP-free auxiliary and leases host memory."""
    from generativeqc import GridSpec, KsOptions
    from test_native_direct_cuda_ks_host_pool import _frozen_nah_ecp_basis

    assert os.environ.get("SLURM_JOB_ID")
    nah = [("Na", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.6))]
    calculator = Calculator(
        method="pbe-rks",
        basis=_frozen_nah_ecp_basis(),
        auxiliary_basis="def2-svp",
        device="cuda",
        density_fitting="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    properties = ("energy",)
    plan = calculator.estimate_resources(
        [nah], properties=properties
    ).require_feasible()
    with calculator.prepare_batch([nah], resource_plan=plan) as plain:
        target = plain.execute(properties=properties, strict=True).items[0]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch([nah], resource_plan=plan, host_resources=probe):
            quote = probe.snapshot()
            assert quote.owner_count == 1
        assert probe.snapshot().owner_count == 0
    exact = quote.retained_bytes + quote.workspace_bytes

    with (
        HostResources(exact - 1) as short,
        pytest.raises(MemoryError, match="shared host capacity exceeded"),
    ):
        calculator.prepare_batch([nah], resource_plan=plan, host_resources=short)

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [nah], resource_plan=plan, host_resources=pool
        ) as batch:
            item = batch.execute(properties=properties, strict=True).items[0]
            assert item.converged and item.executed_backend == "cuda"
            assert item.energy == pytest.approx(target.energy, abs=1e-10)
        assert pool.snapshot().owner_count == 0
