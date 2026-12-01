"""The Direct CPU KS owner leases its admitted native host inventory."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    HostResources,
    KsOptions,
    _named_ks,
    _native,
)
from generativeqc_compiler.common.resources import ResourceBudget

H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))


@pytest.mark.parametrize(
    "method,charge,multiplicity",
    (
        ("lda-rks", 0, 1),
        ("pbe-rks", 0, 1),
        ("pbe0-rks", 0, 1),
        ("pbe0-uks", 1, 2),
        ("b3lyp-rks", 0, 1),
        ("b3lyp-uks", 1, 2),
        ("lda-uks", 1, 2),
        ("pbe-uks", 1, 2),
    ),
)
@pytest.mark.parametrize(
    "properties", (("energy",), ("energy", "forces")), ids=("energy", "force")
)
def test_direct_cpu_ks_host_lease_exact_admission_and_cleanup(
    method: str,
    charge: int,
    multiplicity: int,
    properties: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact local/shared bounds admit the native endpoint and release on close."""
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    plan = calculator.estimate_resources(
        [H2], properties=properties, **inputs
    ).require_feasible()
    exact = plan.peak_bytes["host"]
    assert exact > 0
    exact_plan = calculator.estimate_resources(
        [H2],
        properties=properties,
        budget=ResourceBudget(host_bytes=exact),
        **inputs,
    ).require_feasible()
    assert exact_plan.peak_bytes["host"] == exact
    assert set(exact_plan.requests[0].identity.observables) == set(properties)
    below = calculator.estimate_resources(
        [H2],
        properties=properties,
        budget=ResourceBudget(host_bytes=exact - 1),
        **inputs,
    )
    if len(plan.requests[0].candidates) > 1:
        assert dict(below.require_feasible().selections)["ks"] == "cpu-ks-streamed-ao"
    else:
        assert below.status == "infeasible"

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [H2], resource_plan=exact_plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            if "forces" in properties:
                assert batch._native_dft_force_eligible()

                def forbidden(*_args: Any, **_kwargs: Any) -> None:
                    pytest.fail("Direct CPU KS force escaped the native prepared owner")

                monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
            else:
                with pytest.raises(
                    NotImplementedError,
                    match="outside the admitted Direct CPU KS host budget",
                ):
                    batch.execute(properties=("energy", "forces"))

            first = batch.execute(properties=properties, strict=True).items[0]
            second = (
                batch.execute(strict=True)
                if properties == ("energy",)
                else batch.execute(properties=properties, strict=True)
            ).items[0]
            assert first.executed_backend == second.executed_backend == "cpu_reference"
            assert second.warm_start_used
            assert second.energy == pytest.approx(first.energy, abs=1e-11)
            if "forces" in properties:
                assert first.forces is not None and second.forces is not None
                np.testing.assert_allclose(
                    second.forces, first.forces, atol=1e-9, rtol=0
                )
                assert np.all(np.isfinite(first.forces))
            else:
                assert first.forces is None and second.forces is None
            assert pool.snapshot() == live
        assert pool.snapshot().owner_count == 0
        assert pool.snapshot().retained_bytes == pool.snapshot().workspace_bytes == 0

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError, match="shared host capacity exceeded"):
            calculator.prepare_batch(
                [H2], resource_plan=exact_plan, host_resources=short, **inputs
            )
        assert short.snapshot() == before

    if "forces" in properties:
        step = 2e-4
        coordinates = np.asarray([position for _, position in H2], dtype=np.float64)
        displaced_energies = []
        for offset in (step, -step):
            displaced = coordinates.copy()
            displaced[1, 2] += offset
            atoms = tuple((1, tuple(position)) for position in displaced)
            displaced_energies.append(
                calculator.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
            )
        finite_difference_force = -(displaced_energies[0] - displaced_energies[1]) / (
            2 * step
        )
        assert first.forces[1, 2] == pytest.approx(finite_difference_force, abs=2e-6)


def test_direct_cpu_ks_host_leases_compose_and_release() -> None:
    """Separate prepared owners sum retained capacity and share one workspace."""
    calculator = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    plan = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    exact = plan.peak_bytes["host"]
    with (
        HostResources(exact) as probe,
        calculator.prepare_batch([H2], resource_plan=plan, host_resources=probe),
    ):
        single = probe.snapshot()
    assert single.owner_count == 1
    maximum = 2 * single.retained_bytes + single.workspace_bytes

    with HostResources(maximum) as pool:
        with calculator.prepare_batch([H2], resource_plan=plan, host_resources=pool):
            one = pool.snapshot()
            with calculator.prepare_batch(
                [H2], resource_plan=plan, host_resources=pool
            ):
                two = pool.snapshot()
                assert two.owner_count == 2
                assert two.retained_bytes == 2 * one.retained_bytes
                assert two.workspace_bytes == one.workspace_bytes
                with pytest.raises(MemoryError, match="shared host capacity exceeded"):
                    calculator.prepare_batch(
                        [H2], resource_plan=plan, host_resources=pool
                    )
                assert pool.snapshot() == two
            assert pool.snapshot().owner_count == 1
        empty = pool.snapshot()
        assert empty.owner_count == empty.retained_bytes == empty.workspace_bytes == 0


@pytest.mark.parametrize(
    ("method", "automatic_seed"),
    (
        ("pbe0-rks", False),
        ("pbe0-rks", True),
        ("pbe0-uks", False),
        ("b3lyp-rks", False),
        ("b3lyp-rks", True),
        ("b3lyp-uks", False),
    ),
)
def test_direct_cpu_hybrid_explicit_unshared_energy_keeps_default_replay(
    method: str,
    automatic_seed: bool,
) -> None:
    """An explicit quote binds replay without changing the legacy default quote."""
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        **({} if automatic_seed else {"initial_guess": None}),
    )
    assert (calculator.initial_guess is not None) == automatic_seed
    default = calculator.estimate_resources([H2]).require_feasible()
    assert set(default.requests[0].identity.observables) == {"energy", "forces"}
    energy = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    assert set(energy.requests[0].identity.observables) == {"energy"}
    assert energy.peak_bytes["host"] < default.peak_bytes["host"]
    exact = energy.peak_bytes["host"]
    energy = calculator.estimate_resources(
        [H2], properties=("energy",), budget=ResourceBudget(host_bytes=exact)
    ).require_feasible()
    with calculator.prepare_batch([H2], resource_plan=energy) as batch:
        assert batch.execute(strict=True).items[0].forces is None
        with pytest.raises(NotImplementedError, match="energy-only resource plans"):
            batch.execute(properties=("energy", "forces"))
    if automatic_seed:
        with HostResources(exact) as pool:
            with pytest.raises(NotImplementedError, match="shared host lease requires"):
                calculator.prepare_batch(
                    [H2], resource_plan=energy, host_resources=pool
                )
            assert pool.snapshot().owner_count == 0


def test_direct_cpu_ks_host_admission_rejects_unlisted_method() -> None:
    """A named, quotable graph outside the qualified set has no shared lease."""
    calculator = Calculator(
        method="libxc:gga_x_pbe",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    plan = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    with HostResources(plan.peak_bytes["host"]) as pool:
        with pytest.raises(
            NotImplementedError, match="named all-electron Direct CPU LDA/PBE"
        ):
            calculator.prepare_batch([H2], resource_plan=plan, host_resources=pool)
        assert pool.snapshot().owner_count == 0


def test_missing_direct_cpu_host_symbol_does_not_fall_back() -> None:
    with pytest.raises(
        NotImplementedError,
        match="native Direct CPU KS shared host preparation is unavailable",
    ):
        _named_ks.prepare_named_batch(
            SimpleNamespace(),
            None,
            None,
            0,
            None,
            0,
            None,
            b"pbe-rks",
            None,
            0,
            host_resources=object(),
            cpu_direct_host_budget=(1, _native.PROPERTY_ENERGY),
        )
