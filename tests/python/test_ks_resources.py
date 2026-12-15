"""Method-level KS capacity gates include preparation and retained replay state."""

import json
import os
import typing
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Calculator, ResourceBudget
from generativeqc.resources_ks import estimate_ks_resources

H2 = [(1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7))]
HE = [(2, (0.0, 0.0, 0.0))]
H = [(1, (0.0, 0.0, 0.0))]
WATER = [(8, (0.0, 0.0, 0.0)), (1, (1.43, 0.0, 1.11)), (1, (-1.43, 0.0, 1.11))]
CUDA = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly allocated Slurm GPU job",
)


@pytest.mark.parametrize(
    "method", ["pbe-rks", "pbe-uks", "wb97m-v", "r2scan+rvv10-rks"]
)
def test_cuda_fitted_provider_catalog_miss_does_not_resolve_offline(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Match exact graph and spin, but keep offline estimates available."""
    from generativeqc import _native, resources_ks
    from generativeqc.ks import resolve_ks_method

    graph, _ = resolve_ks_method(method)
    library = _native.load_library(device="cpu")

    def miss(*_args: typing.Any) -> int:
        return _native.STATUS_SUCCESS

    absent = SimpleNamespace(generativeqc_ks_catalog_lookup_v3=miss)
    opposite_spin = "polarized" if graph.spin == "unpolarized" else "unpolarized"
    wrong_spin = SimpleNamespace(identity=graph.identity, spin=opposite_spin)
    wrong_graph = SimpleNamespace(identity="0" * 64, spin=graph.spin)
    matches = resources_ks._matches_cuda_fitted_provider_catalog
    assert matches(None, graph, method)

    def forbidden(*_args: typing.Any, **_kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("advertised CUDA catalog fell back to offline provider resolution")

    monkeypatch.setattr(resources_ks, "resolve_ks_method", forbidden)
    assert matches(library, graph, method)
    assert not matches(library, wrong_graph, method)
    assert not matches(library, wrong_spin, method)
    assert not matches(absent, graph, method)


@CUDA
@pytest.mark.parametrize("include_forces", [False, True], ids=["energy", "forces"])
def test_fitted_cuda_quote_reuses_selected_provider_graph(
    monkeypatch: pytest.MonkeyPatch, include_forces: bool
) -> None:
    """A resolved request must not rebuild the canonical provider MethodIR."""
    from generativeqc import _native, resources_ks
    from generativeqc.ks import resolve_ks_options

    assert os.environ.get("SLURM_JOB_ID")
    method = "pbe-rks"
    options = resolve_ks_options(method)
    library = _native.load_library(device="cuda")

    def forbidden(*_args: typing.Any, **_kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("CUDA fitted quote rebuilt a canonical provider in Python")

    monkeypatch.setattr(resources_ks, "resolve_ks_method", forbidden)
    request = resources_ks.ks_resource_request(
        [H2],
        method=method,
        backend="cuda",
        library=library,
        ks_options=options,
        include_forces=include_forces,
        _fitted=("def2-svp", 0, 1e-10),
    )
    assert request.unsupported_reason is None
    assert request.identity.backend == "cuda"
    assert request.identity.observables == (
        ("energy", "forces") if include_forces else ("energy",)
    )


def test_dry_run_uses_only_metadata_and_tracks_all_retained_items(
    monkeypatch: typing.Any,
) -> None:
    from generativeqc import _native

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("KS dry run attempted native execution or a numerical allocation")

    monkeypatch.setattr(_native, "load_library", forbidden)
    monkeypatch.setattr(np, "empty", forbidden)
    monkeypatch.setattr(np, "zeros", forbidden)
    one = estimate_ks_resources([H2])
    many = estimate_ks_resources([H2] * 4)
    assert many.resident_bytes["host"] == 4 * one.resident_bytes["host"]
    assert (
        many.peak_bytes["host"] - many.resident_bytes["host"]
        == one.peak_bytes["host"] - one.resident_bytes["host"]
    )
    large = [(1, (0.0, 0.0, 2.0 * i)) for i in range(500)]
    plan = estimate_ks_resources([large], budget=ResourceBudget(host_bytes=1024))
    assert plan.status == "infeasible"
    assert plan.peak_bytes["host"] > 10**12


def test_topology_controls_and_spin_bind_the_resource_identity() -> None:
    base = estimate_ks_resources([H2])
    moved = [(1, (0.0, 0.0, -0.8)), (1, (0.0, 0.0, 0.8))]
    assert estimate_ks_resources([moved]).identity == base.identity
    for options in (
        {"basis": "def2-svp"},
        {"method": "lda-rks"},
        {"method": "pbe-uks", "charges": [1], "multiplicities": [2]},
        {"max_iterations": 200},
        {"diis_history": 16},
        {"energy_tolerance": 1e-12},
    ):
        assert estimate_ks_resources([H2], **options).identity != base.identity


def test_cuda_ks_convergence_policy_binds_resources_without_changing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prepared CUDA plan cannot be reused across default/strict policies."""
    from generativeqc import _native

    library = _native.load_library(device="cpu")
    cpu = estimate_ks_resources([H2]).identity
    identities = []
    for value in (None, "strict", "invalid"):
        if value is None:
            monkeypatch.delenv("GENERATIVEQC_CUDA_KS_CONVERGENCE", raising=False)
        else:
            monkeypatch.setenv("GENERATIVEQC_CUDA_KS_CONVERGENCE", value)
        plan = estimate_ks_resources([H2], backend="cuda", library=library)
        identity = plan.requests[0].identity
        assert json.loads(identity.schedule)["convergence_policy"] == value
        assert estimate_ks_resources([H2]).identity == cpu
        identities.append(identity)
    assert len(set(identities)) == 3


@pytest.mark.parametrize("method", ("lda-rks", "pbe-rks", "pbe0-rks", "pbe-uks"))
def test_resolved_cuda_options_preserve_metadata_and_revalidate_replacements(
    method: str,
) -> None:
    """A resolution snapshot is reusable only for its original immutable inputs."""
    from generativeqc import GridSpec, _native
    from generativeqc.ks import KsOptions, resolve_ks_options
    from generativeqc.resources_ks import ks_resource_request

    library = _native.load_library(device="cpu")
    options = KsOptions(grid=GridSpec(12, 6, 12))
    resolved = resolve_ks_options(method, options)

    def request(value: typing.Any, selector: str = method) -> typing.Any:
        return ks_resource_request(
            [H2], method=selector, ks_options=value, backend="cuda", library=library
        )

    assert request(resolved) == request(options)
    changed = replace(resolved, tile_points=128)
    assert request(changed) != request(resolved)
    # Even an already-resolved option must reject an incompatible spin selector.
    other_spin = method.replace("rks", "uks") if method.endswith("rks") else "pbe-rks"
    with pytest.raises(NotImplementedError, match="compiler-resolved"):
        request(resolved, other_spin)


@pytest.mark.parametrize(
    "method", ("libxc:LDA_C_CHACHIYO", "libxc:GGA_X_APBE", "libxc:MGGA_X_LTA")
)
def test_automatic_cpu_planning_keeps_exact_source_and_optional_force_work(
    method: str,
) -> None:
    energy = estimate_ks_resources([H2], method=method)
    force = estimate_ks_resources([H2], method=method, include_forces=True)
    assert energy.status == force.status == "feasible"
    assert energy.identity != force.identity
    assert energy.requests[0].identity.observables == ("energy",)
    assert force.requests[0].identity.observables == ("energy", "forces")
    assert force.peak_bytes["host"] >= 256 << 20


@pytest.mark.parametrize("method", ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks"))
def test_cpu_budget_covers_prepare_replay_rebuild_and_singlepoint(
    method: typing.Any,
) -> None:
    uks = method.endswith("uks")
    systems = [H2, H if uks else HE]
    charges, multiplicities = ([1, 0], [2, 2]) if uks else ([0, 0], [1, 1])
    reference = Calculator(method=method)
    probe = reference.estimate_resources(
        systems, charges=charges, multiplicities=multiplicities
    ).require_feasible()
    calculator = Calculator(
        method=method,
        resource_budget=ResourceBudget(host_bytes=probe.peak_bytes["host"]),
    )
    with calculator.prepare_batch(
        systems, charges=charges, multiplicities=multiplicities
    ) as batch:
        preparation = batch.resource_diagnostics["preparation"]
        assert preparation["status"] == "observed"
        assert (
            0
            < preparation["sampled_item_peak_host_bytes"]
            <= probe.resident_bytes["host"]
        )
        cold = batch.execute(strict=True)
        replay = batch.execute(strict=True)
        assert all(item.warm_start_used for item in replay.items)
        assert replay.energies == pytest.approx(cold.energies, abs=1e-9)
        assert batch.resource_diagnostics["preparation"] == preparation
        moved = batch.execute([[(0.0, 0.0, -0.8), (0.0, 0.0, 0.8)], None], strict=True)
        assert moved.items[0].succeeded
        observed = batch.resource_diagnostics["observation"]
        assert observed["samples"] > 0
        assert 0 < observed["sampled_item_peak_host_bytes"] <= probe.peak_bytes["host"]
        assert not observed["complete_plan_peak"]
    actual = calculator.singlepoint(
        H2, charge=charges[0], multiplicity=multiplicities[0]
    )
    expected = reference.singlepoint(
        H2, charge=charges[0], multiplicity=multiplicities[0]
    )
    assert actual.energy == expected.energy
    assert actual.resource_diagnostics["preparation"]["status"] == "observed"


@pytest.mark.parametrize("batch", (False, True))
def test_one_byte_short_rejects_before_context_or_preparation(
    monkeypatch: typing.Any, batch: typing.Any
) -> None:
    probe = estimate_ks_resources([H2])
    calculator = Calculator(
        method="pbe-rks",
        resource_budget=ResourceBudget(host_bytes=probe.peak_bytes["host"] - 1),
    )

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("an infeasible KS plan attempted native preparation")

    for name in (
        "generativeqc_context_create",
        "generativeqc_calculation_prepare",
        "generativeqc_batch_prepare",
    ):
        monkeypatch.setattr(calculator._library, name, forbidden)
    with pytest.raises(MemoryError, match="no supported plan fits"):
        calculator.prepare_batch([H2]) if batch else calculator.singlepoint(H2)


def test_failed_preparation_keeps_evidence_and_failed_scf_keeps_samples(
    monkeypatch: typing.Any,
) -> None:
    from generativeqc import _native
    from generativeqc_compiler.common.resources import ResourceAllocationError

    calculator = Calculator(method="pbe-uks", resource_budget=ResourceBudget())
    # CPU allocations have no limiter. Inject the native status at the prepare
    # boundary to verify that an OOM retains its phase and host attribution.
    with monkeypatch.context() as patch:
        patch.setattr(
            calculator._library,
            "generativeqc_batch_prepare",
            lambda *args: _native.STATUS_OUT_OF_MEMORY,
        )
        with pytest.raises(ResourceAllocationError) as failed:
            calculator.prepare_batch([H2])
    assert failed.value.space == "host"
    assert failed.value.resource_diagnostics["phase"] == "preparation"
    assert failed.value.resource_diagnostics["owner"] == "ks"
    limited = Calculator(
        method="pbe-uks", max_iterations=1, resource_budget=ResourceBudget()
    )
    with pytest.raises(RuntimeError) as exhausted:
        limited.singlepoint(H2, charge=1, multiplicity=2)
    diagnostics = exhausted.value.resource_diagnostics
    assert diagnostics["phase"] == "observation"
    assert diagnostics["preparation"]["status"] == "observed"
    assert diagnostics["observation"]["sampled_item_peak_host_bytes"] > 0


@pytest.mark.parametrize(
    ("schema_version", "diagnostic"),
    (
        (None, "semantic KS execution-plan ABI"),
        (0, "semantic KS execution-plan ABI"),
        (1, "allocation inventory"),
    ),
)
def test_missing_inventory_and_foreign_plan_reject_before_preparation(
    monkeypatch: typing.Any, schema_version: int | None, diagnostic: str
) -> None:
    from types import SimpleNamespace

    calculator = Calculator(method="pbe-rks", resource_budget=ResourceBudget())
    foreign = estimate_ks_resources([H2], method="lda-rks")
    with pytest.raises(ValueError, match="KS inputs differ"):
        calculator.prepare_batch([H2], resource_plan=foreign)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("unsupported KS library attempted native preparation")

    library = SimpleNamespace(
        generativeqc_resource_ks_cpu_fleet_v1=(
            calculator._library.generativeqc_resource_ks_cpu_fleet_v1
        ),
        generativeqc_context_create=forbidden,
        generativeqc_calculation_prepare=forbidden,
        generativeqc_batch_prepare=forbidden,
    )
    if schema_version is not None:
        library.generativeqc_ks_options_version = lambda: schema_version
    monkeypatch.setattr(calculator, "_library", library)
    # Missing, incompatible and inventory-less ABIs all produce an unsupported
    # estimate; execution must still reject before native preparation.
    assert calculator.estimate_resources([H2]).status == "unsupported"
    with pytest.raises(NotImplementedError, match=diagnostic):
        calculator.prepare_batch([H2])


@CUDA
@pytest.mark.parametrize("method", ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks"))
def test_cuda_ledger_owns_prepare_replay_rebuild_and_release(
    method: typing.Any,
) -> None:
    uks = method.endswith("uks")
    systems = [H2, H if uks else HE, H2]
    charges, multiplicities = ([1, 0, 1], [2, 2, 2]) if uks else ([0] * 3, [1] * 3)
    reference = Calculator(method=method, device="cuda")
    probe = reference.estimate_resources(
        systems, charges=charges, multiplicities=multiplicities
    ).require_feasible()
    calculator = Calculator(
        method=method,
        device="cuda",
        resource_budget=ResourceBudget(
            host_bytes=probe.peak_bytes["host"], device_bytes=probe.peak_bytes["device"]
        ),
    )
    ledger = None
    try:
        with calculator.prepare_batch(
            systems, charges=charges, multiplicities=multiplicities
        ) as batch:
            ledger = batch._resource_ledger
            prep = batch.resource_diagnostics["preparation"]["device_ledger"]
            assert prep["allocations"] > 0 and prep["rejected_allocations"] == 0
            # Provider workspace queries may use less than the shape-only bound.
            assert 0 < prep["live_bytes"] <= probe.resident_bytes["device"]
            for replay in range(2):
                result = batch.execute(properties=("energy",), strict=True)
                observed = batch.resource_diagnostics["observation"]["device_ledger"]
                assert observed["allocations"] == 0
                assert observed["live_bytes"] == prep["live_bytes"]
                assert all(item.executed_backend == "cuda" for item in result.items)
                assert all(
                    item.warm_start_used == bool(replay) for item in result.items
                )
            batch.execute(
                [[(0, 0, -0.8), (0, 0, 0.8)], None, None],
                properties=("energy",),
                strict=True,
            )
            rebuilt = batch.resource_diagnostics["observation"]["device_ledger"]
            assert rebuilt["allocations"] > 0
            assert rebuilt["rejected_allocations"] == 0
            assert rebuilt["live_bytes"] == prep["live_bytes"]
            assert rebuilt["peak_bytes"] <= rebuilt["limit_bytes"]
            # Keep the metadata handle until the actual native owner is closed.
            batch._resource_ledger = None
        assert ledger.to_dict()["live_bytes"] == 0
    finally:
        if ledger is not None:
            ledger.close()


@CUDA
def test_cuda_shape_queries_need_no_execution_context_and_cover_large_solver(
    monkeypatch: typing.Any,
) -> None:
    from generativeqc import _native, profiles

    library = _native.load_library(device="cpu")

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("KS shape query attempted scientific execution")

    with monkeypatch.context() as patch:
        patch.setattr(profiles, "select_library", forbidden)
        patch.setattr(library, "generativeqc_context_create", forbidden)
        patch.setattr(np, "empty", forbidden)
        probe = estimate_ks_resources(
            [WATER], basis="def2-svp", backend="cuda", library=library
        ).require_feasible()
    calculator = Calculator(
        method="pbe-rks",
        basis="def2-svp",
        device="cuda",
        # The probe intentionally inventories KS alone. Automatic-guess budget
        # composition is covered by the ledger prepare/replay/rebuild test above.
        initial_guess=None,
        resource_budget=ResourceBudget(
            host_bytes=probe.peak_bytes["host"], device_bytes=probe.peak_bytes["device"]
        ),
    )
    result = calculator.singlepoint(WATER, properties=("energy",))
    assert result.converged and result.executed_backend == "cuda"
    diagnostics = result.resource_diagnostics
    assert (
        diagnostics["preparation"]["device_ledger"]["live_bytes"]
        <= probe.resident_bytes["device"]
    )
    assert diagnostics["observation"]["device_ledger"]["allocations"] == 0


@CUDA
@pytest.mark.parametrize("partial", (False, True))
@pytest.mark.parametrize("admission", ("public_native", "native_inventory", "legacy"))
def test_cuda_failed_preparation_retains_ledger_rejection_and_releases_buffers(
    monkeypatch: typing.Any,
    partial: typing.Any,
    admission: str,
) -> None:
    """Fault the active admission owner, including old-library compatibility."""
    from _resource_admission_test_support import limit_device_admission
    from generativeqc_compiler.common.resources import ResourceAllocationError

    calculator = Calculator(
        method="pbe-rks", device="cuda", resource_budget=ResourceBudget()
    )
    if admission != "public_native":
        monkeypatch.setattr(
            calculator._library,
            "generativeqc_batch_prepare_with_device_resources",
            None,
        )
    capacity = 1
    if partial:
        # The capacity estimate includes optional provider allowances and can
        # exceed two actual owners. Fault the measured single-owner setup peak
        # instead, allowing one complete owner before rejecting its neighbor.
        # Constructor unwinding must release retained state and partial uploads.
        with calculator.prepare_batch([H2]) as probe:
            observed = probe.resource_diagnostics["preparation"]["device_ledger"]
            capacity = observed["admission"]["combined_peak_bytes"]
            assert 0 < observed["live_bytes"] <= capacity
    limit_device_admission(monkeypatch, calculator._library, capacity, admission)
    with pytest.raises(ResourceAllocationError) as failed:
        calculator.prepare_batch([H2, H2])
    assert failed.value.space == "device:0"
    ledger = failed.value.resource_diagnostics["preparation"]["device_ledger"]
    # Legacy injection changes the handle, not the Python requested limit.
    # The native v3 admission receipt reports the actual enforcement capacity.
    assert ledger["admission"]["limit_bytes"] == capacity
    assert ledger["rejected_allocations"] > 0
    assert ledger["live_bytes"] == 0
    assert bool(ledger["allocations"]) == partial
