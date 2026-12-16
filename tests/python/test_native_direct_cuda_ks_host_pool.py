"""Direct CUDA energy/force owners admit and retain native host capacity."""

import os

import numpy as np
import pytest
from generativeqc import Calculator
from generativeqc.host_resources import HostResources
from generativeqc_compiler.common.resources import ResourceBudget

H2 = [(1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7))]
HE = [(2, (0.0, 0.0, 0.0))]
H = [(1, (0.0, 0.0, 0.0))]

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm GPU job",
)


@pytest.mark.parametrize(
    "method",
    (
        "lda-rks",
        "pbe-rks",
        "pbe0-rks",
        "b3lyp-rks",
        "r2scan-rks",
        "r2scan+rvv10-rks",
        "wb97m-v",
        "lda-uks",
        "pbe-uks",
        "pbe0-uks",
        "b3lyp-uks",
        "r2scan-uks",
        "r2scan+rvv10-uks",
        "wb97m-v-uks",
    ),
)
def test_direct_cuda_energy_fleet_host_lease(method: str) -> None:
    """Exact admission survives cold, warm and displaced execution."""
    uks = method.endswith("uks")
    systems = [H2, H if uks else HE]
    inputs = {
        "charges": [1, 0] if uks else [0, 0],
        "multiplicities": [2, 2] if uks else [1, 1],
    }
    calculator = Calculator(method=method, device="cuda", initial_guess=None)
    plan = calculator.estimate_resources(
        systems, properties=("energy",), **inputs
    ).require_feasible()
    assert tuple(plan.requests[0].identity.observables) == ("energy",)
    moved = [[(0.0, 0.0, -0.8), (0.0, 0.0, 0.8)], None]
    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as plain:
        expected = [
            [
                item.energy
                for item in plain.execute(
                    coords, properties=("energy",), strict=True
                ).items
            ]
            for coords in (None, None, moved)
        ]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=probe, **inputs
        ):
            quoted = probe.snapshot()
            assert quoted.owner_count == 1 and quoted.retained_bytes > 0
            assert quoted.workspace_bytes > 0
        assert probe.snapshot().owner_count == 0
    exact = quoted.retained_bytes + quoted.workspace_bytes

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(
            MemoryError, match="shared host capacity exceeded"
        ) as refused:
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
            with pytest.raises(
                NotImplementedError, match="outside the admitted CUDA KS host"
            ):
                batch.execute(properties=("energy", "forces"))
            for replay, (coords, target) in enumerate(
                zip((None, None, moved), expected, strict=True)
            ):
                outcome = batch.execute(coords, strict=True)
                assert all(item.executed_backend == "cuda" for item in outcome.items)
                if replay == 1:
                    assert all(item.warm_start_used for item in outcome.items)
                np.testing.assert_allclose(
                    [item.energy for item in outcome.items], target, rtol=0, atol=1e-10
                )
                assert pool.snapshot() == live
        cleared = pool.snapshot()
        assert (
            cleared.owner_count
            == cleared.retained_bytes
            == cleared.workspace_bytes
            == 0
        )


def test_direct_cuda_energy_fleets_compose_retained_capacity() -> None:
    """Multiple contexts sum their retained bytes, but share one workspace."""
    water = [(8, (0.0, 0.0, 0.0)), (1, (0.0, 1.43, 1.1)), (1, (0.0, -1.43, 1.1))]
    calculator = Calculator(
        method="pbe-rks", device="cuda", basis="def2-svp", initial_guess=None
    )
    systems = [water]
    plan = calculator.estimate_resources(systems, properties=("energy",))
    plan.require_feasible()
    host_peak = plan.peak_bytes["host"]
    fock_bytes = [
        estimate.bytes
        for candidate in plan.requests[0].candidates
        for estimate in candidate.estimates
        if estimate.name == "all KS Direct Fock host envelopes"
    ]
    assert fock_bytes and len(set(fock_bytes)) == 1
    with (
        HostResources(host_peak) as probe,
        calculator.prepare_batch(systems, resource_plan=plan, host_resources=probe),
    ):
        single = probe.snapshot()
        assert single.retained_bytes > fock_bytes[0] > 0
        assert single.retained_bytes + single.workspace_bytes <= host_peak

    with HostResources(2 * single.retained_bytes + single.workspace_bytes) as pool:
        with calculator.prepare_batch(systems, resource_plan=plan, host_resources=pool):
            with calculator.prepare_batch(
                systems, resource_plan=plan, host_resources=pool
            ):
                both = pool.snapshot()
                assert both.owner_count == 2
                assert both.retained_bytes == 2 * single.retained_bytes
                assert both.workspace_bytes == single.workspace_bytes
                with pytest.raises(MemoryError, match="shared host capacity exceeded"):
                    calculator.prepare_batch(
                        systems, resource_plan=plan, host_resources=pool
                    )
                assert pool.snapshot() == both
            remaining = pool.snapshot()
            assert remaining.owner_count == 1
            assert remaining.retained_bytes == single.retained_bytes
            assert remaining.workspace_bytes == single.workspace_bytes
        assert pool.snapshot().owner_count == 0


@pytest.mark.parametrize(
    ("method", "systems", "charges", "multiplicities", "through_f"),
    (
        ("pbe-rks", [H2, HE], [0, 0], [1, 1], False),
        ("pbe0-rks", [H2, HE], [0, 0], [1, 1], False),
        ("b3lyp-rks", [H2, HE], [0, 0], [1, 1], False),
        ("r2scan-rks", [H2, HE], [0, 0], [1, 1], False),
        ("r2scan+rvv10-rks", [H2, HE], [0, 0], [1, 1], False),
        ("wb97m-v", [H2, HE], [0, 0], [1, 1], False),
        ("lda-uks", [H2, H], [1, 0], [2, 2], False),
        ("pbe0-uks", [H2, H], [1, 0], [2, 2], False),
        ("b3lyp-uks", [H2, H], [1, 0], [2, 2], False),
        ("r2scan-uks", [H2, H], [1, 0], [2, 2], False),
        pytest.param("pbe-rks", [H2], [0], [1], True, id="pbe-rks-spherical-f"),
    ),
)
def test_direct_cuda_force_fleet_host_lease(
    method: str,
    systems: list,
    charges: list[int],
    multiplicities: list[int],
    through_f: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Force leases match the native endpoint and cannot use Python fallback."""
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    if through_f:
        from test_native_pbe_f_stationary_cuda import (
            calculator as spherical_f_calculator,
        )

        calculator = spherical_f_calculator(method, "spherical")
    else:
        calculator = Calculator(method=method, device="cuda", initial_guess=None)
    inputs = {"charges": charges, "multiplicities": multiplicities}
    plan = calculator.estimate_resources(
        systems, properties=("energy", "forces"), **inputs
    ).require_feasible()
    if through_f:
        # Use the quoted outer device cap, not free device memory. The Direct
        # provider still needs a sufficient independent local allowance.
        plan = calculator.estimate_resources(
            systems,
            properties=("energy", "forces"),
            budget=ResourceBudget(device_bytes=plan.peak_bytes["device"]),
            **inputs,
        ).require_feasible()
    assert tuple(plan.requests[0].identity.observables) == ("energy", "forces")
    moved = [[(0.0, 0.0, -0.8), (0.0, 0.0, 0.8)], *([None] * (len(systems) - 1))]
    replays = (None, None, moved)
    expected = []
    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as native:
        for coordinates in replays:
            outcome = native.execute(
                coordinates, properties=("energy", "forces"), strict=True
            )
            assert all(item.executed_backend == "cuda" for item in outcome.items)
            expected.append(
                [(item.energy, np.asarray(item.forces)) for item in outcome.items]
            )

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
        with pytest.raises(
            MemoryError, match="shared host capacity exceeded"
        ) as refused:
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

    def reject_python_force(*_args: object, **_kwargs: object) -> None:
        pytest.fail("admitted Direct CUDA forces used the Python compatibility path")

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            systems, resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            assert batch._native_dft_force_eligible()
            monkeypatch.setattr(batch, "_public_dft_cuda_force", reject_python_force)
            for replay, (coordinates, target) in enumerate(
                zip(replays, expected, strict=True)
            ):
                properties = None if replay == 0 else ("energy", "forces")
                outcome = batch.execute(coordinates, properties=properties, strict=True)
                assert all(item.executed_backend == "cuda" for item in outcome.items)
                if replay == 1:
                    assert all(item.warm_start_used for item in outcome.items)
                for item, (energy, force) in zip(outcome.items, target, strict=True):
                    assert item.forces is not None
                    assert np.all(np.isfinite(item.forces))
                    assert item.energy == pytest.approx(energy, abs=1e-10)
                    np.testing.assert_allclose(item.forces, force, rtol=0, atol=1e-9)
                assert pool.snapshot() == live
        cleared = pool.snapshot()
        assert (
            cleared.owner_count
            == cleared.retained_bytes
            == cleared.workspace_bytes
            == 0
        )


def _frozen_nah_ecp_basis() -> object:
    """Authentic LANL2DZ-Na/STO-3G-H scalar-ECP basis without importing PySCF."""
    from _ecp_raw_matrix_reference import load_reference
    from test_ecp import _record_from_resolved_basis

    _atoms, resolved_basis, resolved_ecp, _expected = load_reference(
        representation="spherical", d_shell=False
    )
    return _record_from_resolved_basis(
        resolved_basis, resolved_ecp, "spherical", frozen=True
    )


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    [("pbe-rks", 0, 1), ("pbe-uks", 1, 2)],
)
def test_direct_cuda_ecp_force_fleet_host_lease(
    method: str, charge: int, multiplicity: int
) -> None:
    """Direct scalar-ECP CUDA KS fleets admit exact host leases and roll back below cap."""
    from generativeqc import GridSpec, KsOptions

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    nah = [(11, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 3.6))]
    moved = [[(0.0, 0.0, 0.0), (0.0, 0.0, 3.8)]]
    basis = _frozen_nah_ecp_basis()
    calculator = Calculator(
        method=method,
        basis=basis,
        device="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    plan = calculator.estimate_resources(
        [nah], properties=("energy", "forces"), **inputs
    ).require_feasible()
    with calculator.prepare_batch([nah], resource_plan=plan, **inputs) as plain:
        plain_cold = plain.execute(properties=("energy", "forces"), strict=True).items[
            0
        ]
        plain_moved = plain.execute(
            moved, properties=("energy", "forces"), strict=True
        ).items[0]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch(
            [nah], resource_plan=plan, host_resources=probe, **inputs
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
                [nah], resource_plan=plan, host_resources=short, **inputs
            )
        assert short.snapshot() == before

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [nah], resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            cold = batch.execute(properties=("energy", "forces"), strict=True).items[0]
            assert cold.converged and cold.executed_backend == "cuda"
            assert cold.energy == pytest.approx(plain_cold.energy, abs=1e-10)
            np.testing.assert_allclose(
                cold.forces, plain_cold.forces, atol=1e-9, rtol=0
            )
            displaced = batch.execute(
                moved, properties=("energy", "forces"), strict=True
            ).items[0]
            assert displaced.converged and displaced.executed_backend == "cuda"
            assert displaced.energy == pytest.approx(plain_moved.energy, abs=1e-10)
            np.testing.assert_allclose(
                displaced.forces, plain_moved.forces, atol=1e-9, rtol=0
            )
            assert pool.snapshot() == live
        assert pool.snapshot().owner_count == 0


@pytest.mark.parametrize(
    ("method", "guess"),
    [("pbe-rks", "huckel"), ("r2scan-rks", "minao")],
)
def test_direct_cuda_preliminary_guess_host_lease(method: str, guess: str) -> None:
    """Explicit Huckel/MINAO cold guesses compose with Direct CUDA KS host leases."""
    from generativeqc import InitialGuessSpec

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    spec = InitialGuessSpec(guess)
    calculator = Calculator(method=method, device="cuda", initial_guess=spec)
    plan = calculator.estimate_resources(
        [H2], properties=("energy", "forces")
    ).require_feasible()
    with calculator.prepare_batch([H2], resource_plan=plan) as plain:
        target = plain.execute(properties=("energy", "forces"), strict=True).items[0]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch([H2], resource_plan=plan, host_resources=probe):
            quote = probe.snapshot()
            assert quote.owner_count == 1
        assert probe.snapshot().owner_count == 0
    exact = quote.retained_bytes + quote.workspace_bytes

    with (
        HostResources(exact - 1) as short,
        pytest.raises(MemoryError, match="shared host capacity exceeded"),
    ):
        calculator.prepare_batch([H2], resource_plan=plan, host_resources=short)

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [H2], resource_plan=plan, host_resources=pool
        ) as batch:
            item = batch.execute(properties=("energy", "forces"), strict=True).items[0]
            assert item.converged and item.executed_backend == "cuda"
            assert item.energy == pytest.approx(target.energy, abs=1e-10)
            np.testing.assert_allclose(item.forces, target.forces, atol=1e-9, rtol=0)
        assert pool.snapshot().owner_count == 0


def test_direct_cuda_nonlocal_separate_grid_host_lease() -> None:
    """Separate nonlocal grids charge their retained grid and VV10 host workspace."""
    from generativeqc import GridSpec, KsOptions

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"
    calculator = Calculator(
        method="r2scan+rvv10-rks",
        device="cuda",
        initial_guess=None,
        ks_options=KsOptions(
            grid=GridSpec(12, 6, 12),
            nonlocal_grid=GridSpec(8, 4, 8),
        ),
    )
    plan = calculator.estimate_resources(
        [H2], properties=("energy", "forces")
    ).require_feasible()
    with calculator.prepare_batch([H2], resource_plan=plan) as plain:
        target = plain.execute(properties=("energy", "forces"), strict=True).items[0]

    with HostResources(plan.peak_bytes["host"]) as probe:
        with calculator.prepare_batch([H2], resource_plan=plan, host_resources=probe):
            quote = probe.snapshot()
        assert probe.snapshot().owner_count == 0
    exact = quote.retained_bytes + quote.workspace_bytes

    with (
        HostResources(exact - 1) as short,
        pytest.raises(MemoryError, match="shared host capacity exceeded"),
    ):
        calculator.prepare_batch([H2], resource_plan=plan, host_resources=short)

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [H2], resource_plan=plan, host_resources=pool
        ) as batch:
            item = batch.execute(properties=("energy", "forces"), strict=True).items[0]
            assert item.converged and item.executed_backend == "cuda"
            assert item.energy == pytest.approx(target.energy, abs=1e-10)
            np.testing.assert_allclose(item.forces, target.forces, atol=1e-9, rtol=0)
        assert pool.snapshot().owner_count == 0
