"""Explicit CPU 3c plans bind one catalog and correction lease."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    InitialGuessSpec,
    KsOptions,
    Primitive,
    ResourceAllocationError,
    ResourceBudget,
    Shell,
    _native,
)
from generativeqc.host_resources import HostResources
from generativeqc.r2scan3c import load_r2scan3c_basis
from generativeqc.resources_d4 import _r2scan3c_inventory

_H2 = (("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7)))


class _WithoutStandaloneD4Query:
    """Ensure composite planning uses its unified native correction quote."""

    def __init__(self, library: Any) -> None:
        self._library = library

    def __getattr__(self, name: str) -> Any:
        if name == "generativeqc_ks_d4_resource_query_v1":
            raise AttributeError(name)
        return getattr(self._library, name)


def _calculator(
    *,
    provider: str,
    dispersion_memory_budget_bytes: int = 256 << 20,
    resource_budget: ResourceBudget | None = None,
) -> Calculator:
    """Build a qualified explicit Hcore 3c endpoint."""
    return Calculator(
        method="r2scan-3c",
        device="cpu",
        density_fitting=provider,
        initial_guess=None,
        dispersion_memory_budget_bytes=dispersion_memory_budget_bytes,
        resource_budget=resource_budget,
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
    )


@pytest.fixture(scope="module")
def library() -> Any:
    """Use the frozen native catalog and CPU lease ABI selected by the test env."""
    return _native.load_library(device="cpu")


@pytest.mark.parametrize(
    "provider", ("cpu", "none", "auto"), ids=("fitted", "direct", "auto-fitted")
)
def test_cpu_3c_uses_one_bound_catalog_and_exact_host_lease(
    library: Any, provider: str
) -> None:
    """Bind KS and D4/gCP to one manifest and reject capacity shortfalls."""
    correction_quote = _r2scan3c_inventory((2,), "cpu", library)
    correction_cap = correction_quote["minimum_maximum_bytes"]
    calculator = _calculator(
        provider=provider, dispersion_memory_budget_bytes=correction_cap
    )
    calculator._library = _WithoutStandaloneD4Query(library)
    binding = calculator._cpu_r2scan3c_catalog_binding()
    assert binding is not None
    native_name, manifest = binding

    probe = calculator.estimate_resources([_H2], properties=("energy", "forces"))
    assert probe.status == "feasible"
    requests = {request.name: request for request in probe.requests}
    electronic = requests["ks"]
    correction = requests["d4"]
    electronic_controls = json.loads(electronic.identity.schedule)
    correction_controls = json.loads(correction.identity.schedule)
    electronic_owner = "cpu_direct_3c" if provider == "none" else "cpu_df"
    assert electronic_controls[
        f"{electronic_owner}_named_program"
    ] == native_name.decode("ascii")
    assert (
        electronic_controls[f"{electronic_owner}_catalog_manifest_identity"] == manifest
    )
    assert electronic_controls["ao_grid_cache_cap"] == 0
    assert electronic_controls["ao_grid_cache_policy"] == (
        "disabled-native-cpu-r2scan3c-v1"
    )
    assert correction_controls["inventory_owner"] == "native-ks-r2scan3c-layout-v1"
    assert correction_controls["bound_catalog_manifest_identity"] == manifest
    assert correction_controls["maximum_bytes"] == correction_cap
    assert (
        dict(correction.candidates[0].decisions)["bound_catalog_manifest_identity"]
        == manifest
    )

    host_quote = probe.peak_bytes["host"]
    exact = calculator.estimate_resources(
        [_H2],
        properties=("energy", "forces"),
        budget=ResourceBudget(host_bytes=host_quote),
    )
    short = calculator.estimate_resources(
        [_H2],
        properties=("energy", "forces"),
        budget=ResourceBudget(host_bytes=host_quote - 1),
    )
    assert exact.status == "feasible"
    assert short.status == "infeasible"

    with HostResources(host_quote) as pool:
        with calculator.prepare_batch(
            [_H2], resource_plan=exact, host_resources=pool, warm_start=False
        ) as batch:
            result = batch.execute(strict=True, properties=("energy", "forces"))
            item = result.items[0]
            assert item.succeeded and item.converged
            assert np.isfinite(item.energy)
            assert item.forces is not None and np.isfinite(item.forces).all()
            lease = pool.snapshot()
            assert lease.owner_count == 1
            assert lease.retained_bytes + lease.workspace_bytes == host_quote
        assert pool.snapshot().owner_count == 0

    with HostResources(host_quote - 1) as pool:
        with pytest.raises(ResourceAllocationError):
            calculator.prepare_batch(
                [_H2], resource_plan=exact, host_resources=pool, warm_start=False
            )
        assert pool.snapshot().owner_count == 0
        assert pool.snapshot().retained_bytes == 0

    short_cap = _calculator(
        provider=provider, dispersion_memory_budget_bytes=correction_cap - 1
    )
    short_cap._library = _WithoutStandaloneD4Query(library)
    rejected = short_cap.estimate_resources([_H2], properties=("energy", "forces"))
    assert rejected.status == "infeasible"
    rejected_correction = next(
        request for request in rejected.requests if request.name == "d4"
    )
    assert "exceeding dispersion maximum_bytes" in rejected_correction.infeasible_reason


def test_cpu_auto_fitted_3c_accepts_a_global_host_budget() -> None:
    """The constructor's bound correction gate also admits backend-following DF."""
    properties = ("energy", "forces")
    explicit = _calculator(provider="cpu")
    quote = explicit.estimate_resources([_H2], properties=properties).require_feasible()
    automatic = _calculator(
        provider="auto",
        resource_budget=ResourceBudget(host_bytes=quote.peak_bytes["host"]),
    )
    plan = automatic.estimate_resources([_H2], properties=properties).require_feasible()
    assert plan.peak_bytes["host"] == quote.peak_bytes["host"]
    with (
        automatic.prepare_batch([_H2], resource_plan=plan) as leased,
        explicit.prepare_batch([_H2]) as reference,
    ):
        actual = leased.execute(strict=True, properties=properties).items[0]
        expected = reference.execute(strict=True, properties=properties).items[0]
    assert actual.iterations == expected.iterations
    assert actual.energy == expected.energy
    assert actual.forces is not None and expected.forces is not None
    np.testing.assert_array_equal(actual.forces, expected.forces)


@pytest.mark.parametrize("provider", ("cpu", "none"))
def test_cpu_3c_budget_accepts_an_explicit_canonical_graph(provider: str) -> None:
    """A separately constructed canonical graph has the same lease as its selector."""
    reference = _calculator(provider=provider)
    properties = ("energy", "forces")
    quote = reference.estimate_resources(
        [_H2], properties=properties
    ).require_feasible()
    cap = ResourceBudget(host_bytes=quote.peak_bytes["host"])
    graph = replace(reference.method_ir)
    options = {
        "device": "cpu",
        "density_fitting": provider,
        "initial_guess": None,
        "basis": load_r2scan3c_basis(),
        "resource_budget": cap,
        "ks_options": KsOptions(grid=GridSpec(8, 4, 8)),
    }
    explicit = Calculator(method=graph, **options)
    plan = explicit.estimate_resources([_H2], properties=properties).require_feasible()
    assert plan.peak_bytes["host"] == quote.peak_bytes["host"]
    with pytest.raises(NotImplementedError, match="canonical composite MethodIR"):
        Calculator(method=replace(graph, identifier="custom-3c"), **options)


def test_cpu_fitted_3c_accepts_auxiliary_shells() -> None:
    """Explicit shell records have no element-level ECP metadata to inspect."""
    calculator = Calculator(
        method="r2scan-3c",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        auxiliary_basis=(
            Shell(0, 0, (Primitive(0.8, 1.0),)),
            Shell(1, 0, (Primitive(0.65, 1.0),)),
        ),
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
    )
    properties = ("energy", "forces")
    plan = calculator.estimate_resources(
        [_H2], properties=properties
    ).require_feasible()
    with calculator.prepare_batch([_H2], resource_plan=plan) as batch:
        result = batch.execute(strict=True, properties=properties).items[0]
    assert result.converged and np.isfinite(result.energy)
    assert result.forces is not None and np.isfinite(result.forces).all()


def test_cpu_direct_3c_singlepoint_uses_the_requested_capacity() -> None:
    """A budget for energy cannot be consumed by unrequested force scratch."""
    reference = _calculator(provider="none")
    energy = ("energy",)
    forces = ("energy", "forces")
    energy_quote = reference.estimate_resources(
        [_H2], properties=energy
    ).require_feasible()
    force_quote = reference.estimate_resources(
        [_H2], properties=forces
    ).require_feasible()
    assert energy_quote.peak_bytes["host"] < force_quote.peak_bytes["host"]
    limited = _calculator(
        provider="none",
        resource_budget=ResourceBudget(host_bytes=energy_quote.peak_bytes["host"]),
    )
    result = limited.singlepoint(_H2, properties=energy)
    assert result.converged and result.forces is None
    with pytest.raises(MemoryError, match="no supported plan fits"):
        limited.singlepoint(_H2, properties=forces)

    force_limited = _calculator(
        provider="none",
        resource_budget=ResourceBudget(host_bytes=force_quote.peak_bytes["host"]),
    )
    with_forces = force_limited.singlepoint(_H2, properties=forces)
    assert with_forces.converged
    assert with_forces.energy == pytest.approx(result.energy, abs=1e-12)
    assert with_forces.forces is not None and np.isfinite(with_forces.forces).all()


def test_cpu_direct_3c_local_lease_preserves_moved_ragged_replay() -> None:
    """A plan without an explicit pool still holds a lease across replay."""
    helium = (("He", (0.0, 0.0, 0.0)),)
    moved_coordinates = ((0.0, 0.0, -0.74), (0.0, 0.0, 0.78))
    moved = tuple(("H", coordinate) for coordinate in moved_coordinates)
    properties = ("energy", "forces")
    calculator = _calculator(provider="none")
    quote = calculator.estimate_resources([_H2, helium], properties=properties)
    plan = calculator.estimate_resources(
        [_H2, helium],
        properties=properties,
        budget=ResourceBudget(host_bytes=quote.peak_bytes["host"]),
    ).require_feasible()
    with calculator.prepare_batch([_H2, helium], resource_plan=plan) as batch:
        cold = batch.execute(strict=True, properties=properties)
        warm = batch.execute(strict=True, properties=properties)
        updated = batch.execute(
            [moved_coordinates, None], strict=True, properties=properties
        )
    with calculator.prepare_batch([moved, helium], warm_start=False) as reference:
        fresh = reference.execute(strict=True, properties=properties)

    assert abs(updated.items[0].energy - cold.items[0].energy) > 1e-5
    for actual, expected in ((warm, cold), (updated, fresh)):
        for item, reference_item in zip(actual.items, expected.items, strict=True):
            assert item.energy == pytest.approx(reference_item.energy, abs=1e-9)
            assert item.forces is not None and reference_item.forces is not None
            np.testing.assert_allclose(
                item.forces, reference_item.forces, atol=2e-6, rtol=0
            )


@pytest.mark.parametrize(
    "options",
    (
        {"density_fitting": "auto", "initial_guess": "auto"},
        {"density_fitting": "cpu", "initial_guess": "auto"},
        {"density_fitting": "none", "initial_guess": "auto"},
    ),
)
def test_preliminary_guesses_remain_outside_hcore_cpu_3c_lease(
    options: dict[str, Any],
) -> None:
    """Only explicit Hcore 3c enters this correction/resource owner."""
    calculator = Calculator(
        method="r2scan-3c",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
        **options,
    )
    with pytest.raises(NotImplementedError):
        calculator.estimate_resources([_H2], properties=("energy", "forces"))

    with pytest.raises(NotImplementedError, match="preliminary SCF"):
        Calculator(
            method="r2scan-3c",
            device="cpu",
            density_fitting="cpu",
            initial_guess=InitialGuessSpec("hf"),
            ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
        )
