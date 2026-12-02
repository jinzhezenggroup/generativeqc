"""Metadata-only native force planning; no fake GPU arithmetic qualification."""

from __future__ import annotations

import ctypes
import json
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    ResourceBudget,
    _native,
    resources_ks,
)
from generativeqc.ks import native_ks_options
from generativeqc.resources_native import NativeDeviceLedger
from generativeqc_compiler.common.resources import plan_resources

H2 = [(1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7))]
HE = [(2, (0.0, 0.0, 0.0))]


@pytest.fixture
def planning_library(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Inject CUDA leaf quotes; compose fleets with the real no-device ABI."""
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})
    native = _native.load_library(device="cpu")

    def state(*args: Any) -> int:
        args[-2][:] = (256, 512, 1024)
        return _native.STATUS_SUCCESS

    def rebuild_state(*args: Any) -> int:
        output, count = args[-2:]
        assert len(args) == 12 and count == 2
        output[:] = (256, 512)
        return _native.STATUS_SUCCESS

    def nonlocal_state(*args: Any) -> int:
        output, count = args[-2:]
        assert len(args) == 13 and count == 4
        output[:] = (256, 512, 128, 256)
        return _native.STATUS_SUCCESS

    def quadrature(atoms: int, points: int, output: Any) -> int:
        output._obj.value = 128
        return _native.STATUS_SUCCESS

    def matrix(aos: int, output: Any) -> int:
        output._obj.value = 2048
        return _native.STATUS_SUCCESS

    receipts: list[tuple[int, ...]] = []
    descriptors: list[Any] = []
    limits: list[tuple[int, int]] = []
    ragged_elements: list[tuple[int, ...]] = []

    def stationary(
        descriptor: Any, shape: Any, count: int, output: Any, size: int
    ) -> int:
        assert count == 7 and size == 9
        descriptors.append(descriptor._obj)
        atoms, aos = shape[0], shape[1]
        grid, provider, minimum, cached = 8192 * atoms, 4096, 64 * aos, 64 * aos + 4096
        receipt = (
            grid,
            provider,
            minimum,
            cached,
            grid + provider + minimum,
            grid + provider + cached,
            64,
            64,
            32,
        )
        receipts.append(receipt)
        output[:] = receipt
        return _native.STATUS_SUCCESS

    def prepared(batch: Any, index: int, output: Any, count: int) -> int:
        output[:] = receipts[index]
        return _native.STATUS_SUCCESS

    def ragged_stationary(
        descriptor: Any,
        shape: Any,
        shape_count: int,
        elements: Any,
        element_count: int,
        output: Any,
        output_count: int,
    ) -> int:
        assert shape_count == 7 and element_count == shape[0] and output_count == 9
        ragged_elements.append(tuple(elements))
        return stationary(descriptor, shape, shape_count, output, output_count)

    def limit(batch: Any, index: int, maximum: int) -> int:
        limits.append((index, maximum))
        return _native.STATUS_SUCCESS

    def fitted_fock(
        shape: Any, shape_count: int, output: Any, output_count: int
    ) -> int:
        assert shape_count == 14 and output_count == 3
        output[:] = (4096, 8192, 2048)
        return _native.STATUS_SUCCESS

    return SimpleNamespace(
        generativeqc_resource_ks_cuda_force_limits_v1=native.generativeqc_resource_ks_cuda_force_limits_v1,
        generativeqc_resource_ks_cuda_host_fleet_v1=native.generativeqc_resource_ks_cuda_host_fleet_v1,
        generativeqc_resource_ks_cuda_fleet_v1=native.generativeqc_resource_ks_cuda_fleet_v1,
        generativeqc_resource_ks_cuda_fleet_v2=native.generativeqc_resource_ks_cuda_fleet_v2,
        generativeqc_method_from_name=native.generativeqc_method_from_name,
        generativeqc_ks_catalog_plan_v1=native.generativeqc_ks_catalog_plan_v1,
        generativeqc_ks_resource_inventory_version_v1=lambda: 1,
        generativeqc_ks_options_version=lambda: 1,
        generativeqc_resource_ks_cuda_v1=state,
        generativeqc_resource_ks_cuda_v2=state,
        generativeqc_resource_ks_cuda_rebuild_v1=rebuild_state,
        generativeqc_resource_ks_cuda_nonlocal_v1=nonlocal_state,
        generativeqc_resource_quadrature_cuda_v1=quadrature,
        generativeqc_resource_ks_matrix_provider_cuda_v1=matrix,
        generativeqc_resource_ks_stationary_cuda_v1=stationary,
        generativeqc_resource_ks_stationary_cuda_v2=ragged_stationary,
        generativeqc_resource_prepared_df_fock_cuda_v1=fitted_fock,
        generativeqc_ks_batch_stationary_cuda_capacity_v1=prepared,
        generativeqc_ks_batch_stationary_cuda_limit_v1=limit,
        receipts=receipts,
        ragged_elements=ragged_elements,
        descriptors=descriptors,
        limits=limits,
    )


@pytest.mark.parametrize(
    "method",
    tuple(
        f"{functional}-{spin}"
        for functional in ("lda", "pbe", "pbe0", "r2scan", "b3lyp")
        for spin in ("rks", "uks")
    ),
)
def test_native_fleet_candidates_reserve_all_consumers(
    planning_library: SimpleNamespace, method: str
) -> None:
    request = resources_ks.ks_resource_request(
        [H2, HE, H2],
        method=method,
        backend="cuda",
        library=planning_library,
        ks_options=KsOptions(grid=GridSpec()),
    )
    assert not request.unsupported_reason
    cached = plan_resources([request], ResourceBudget()).require_feasible()
    assert dict(cached.selections)["ks"].endswith("-cached")
    minimum_candidate = next(
        item for item in request.candidates if item.name.endswith("-minimum")
    )
    cached_bytes = cached.peak_bytes["device"]
    saved = sum(receipt[5] - receipt[4] for receipt in planning_library.receipts)
    minimum = plan_resources(
        [request], ResourceBudget(device_bytes=cached_bytes - saved)
    ).require_feasible()
    assert dict(minimum.selections)["ks"] == minimum_candidate.name
    assert minimum.peak_bytes["device"] == cached_bytes - saved
    assert (
        plan_resources(
            [request], ResourceBudget(device_bytes=cached_bytes - saved - 1)
        ).status
        == "infeasible"
    )
    assert all(
        "staging cap" not in item.name
        for item in cached.estimates
        if item.space.startswith("device:")
    )
    inventory = json.loads(dict(minimum_candidate.decisions)["item_device_inventory"])
    assert len(inventory) == 3 and all(item["stationary"] for item in inventory)
    resources_ks.configure_native_cuda_stationary_batch(planning_library, None, minimum)
    assert planning_library.limits == [
        (index, receipt[4]) for index, receipt in enumerate(planning_library.receipts)
    ]
    for descriptor in planning_library.descriptors:
        options = descriptor.ks_options.contents
        assert options.spin_channels == (2 if method.endswith("uks") else 1)
        assert descriptor.precision_mode == _native.PRECISION_FP64


def test_tau_planning_refuses_legacy_boolean_inventory(
    planning_library: SimpleNamespace,
) -> None:
    """A GGA-sized legacy panel must never admit a larger tau-dependent owner."""
    del planning_library.generativeqc_resource_ks_cuda_v2
    request = resources_ks.ks_resource_request(
        [H2], method="r2scan-rks", backend="cuda", library=planning_library
    )
    assert not request.candidates
    assert "point-program allocation inventory v2" in request.unsupported_reason


def test_mixed_admission_preserves_entire_legacy_fleet(
    planning_library: SimpleNamespace,
) -> None:
    admitted = planning_library.generativeqc_resource_ks_stationary_cuda_v1

    def query(descriptor: Any, shape: Any, count: int, output: Any, size: int) -> int:
        if shape[0] == 1:
            return _native.STATUS_NOT_IMPLEMENTED
        return admitted(descriptor, shape, count, output, size)

    planning_library.generativeqc_resource_ks_stationary_cuda_v1 = query
    request = resources_ks.ks_resource_request(
        [H2, HE], backend="cuda", library=planning_library
    )
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    assert len(request.candidates) == 1
    assert any(item.bytes == 512 << 20 for item in plan.estimates)
    resources_ks.configure_native_cuda_stationary_batch(planning_library, None, plan)
    assert not planning_library.limits


def test_missing_query_preserves_legacy_semilocal_and_rejects_hybrid(
    planning_library: SimpleNamespace,
) -> None:
    del planning_library.generativeqc_resource_ks_stationary_cuda_v1
    assert not resources_ks.ks_resource_request(
        [H2], backend="cuda", library=planning_library
    ).unsupported_reason
    assert resources_ks.ks_resource_request(
        [H2],
        method="pbe0-rks",
        backend="cuda",
        library=planning_library,
        ks_options=KsOptions(grid=GridSpec()),
    ).unsupported_reason


def test_prepared_capacity_mismatch_is_transactional(
    planning_library: SimpleNamespace,
) -> None:
    request = resources_ks.ks_resource_request(
        [H2, HE], backend="cuda", library=planning_library
    )
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    planning_library.receipts[1] = tuple(
        value + 1 for value in planning_library.receipts[1]
    )
    with pytest.raises(ValueError, match="differs from the plan"):
        resources_ks.configure_native_cuda_stationary_batch(
            planning_library, None, plan
        )
    assert not planning_library.limits


def test_ragged_stationary_inventory_passes_ordered_atomic_numbers(
    planning_library: SimpleNamespace,
) -> None:
    """A metadata-only quote for independent grids retains their element order."""
    scalar_query = planning_library.generativeqc_resource_ks_stationary_cuda_v1

    def reject_scalar(*args: Any) -> None:
        pytest.fail("ragged grid quote dropped ordered atomic numbers")

    def ragged_query(
        descriptor: Any,
        shape: Any,
        shape_count: int,
        elements: Any,
        element_count: int,
        output: Any,
        output_count: int,
    ) -> int:
        assert tuple(elements) == (8, 1, 1) and element_count == 3
        assert shape[3] == 600
        return scalar_query(descriptor, shape, shape_count, output, output_count)

    planning_library.generativeqc_resource_ks_stationary_cuda_v1 = reject_scalar
    planning_library.generativeqc_resource_ks_stationary_cuda_v2 = ragged_query
    receipt = resources_ks._native_cuda_stationary_inventory(
        planning_library,
        {
            "atoms": 3,
            "grid_points": 600,
            "nonlocal_grid_points": 300,
            "orbital": {"nbf": 7, "primitives": 21, "maximum_angular": 1},
            "electrons": {"atomic_numbers": (8, 1, 1)},
        },
        _native.MethodDescriptor(),
    )
    assert receipt is not None and receipt["minimum"] == planning_library.receipts[0][4]


@pytest.mark.parametrize("density_fitted", (False, True), ids=("direct", "df-j"))
def test_rvv10_force_budget_uses_ragged_native_receipts(
    planning_library: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    density_fitted: bool,
) -> None:
    """Budget canonical rVV10 force owners from their ordered native receipts."""
    fleet_calls: list[tuple[list[Any], Any]] = []
    compose_fleet = resources_ks._native_cuda_fleet_inventory

    def fleet(
        library: Any,
        items: Any,
        stationary: list[Any],
        *,
        fock: Any = None,
        **options: Any,
    ) -> tuple[list[dict[str, int]], dict[str, int]] | None:
        assert all(item is not None for item in stationary)
        fleet_calls.append((stationary, fock))
        return compose_fleet(library, items, stationary, fock=fock, **options)

    monkeypatch.setattr(resources_ks, "_native_cuda_fleet_inventory", fleet)
    radial_calls: list[tuple[int, str]] = []

    def radial_fock(
        library: Any, item: Any, *, memory_budget: int, radial_model: int
    ) -> tuple[Any, str]:
        radial_calls.append((radial_model, "direct"))
        return resources_ks._CudaFockCapacity(4096, 8192, 0, 2048), "direct"

    monkeypatch.setattr(resources_ks, "_native_radial_fock_inventory", radial_fock)
    systems = [H2, HE]
    ragged_grid = GridSpec.treutler(1)
    options = KsOptions(grid=ragged_grid, nonlocal_grid=ragged_grid)
    request = resources_ks.ks_resource_request(
        systems,
        method="r2scan+rvv10-rks",
        backend="cuda",
        library=planning_library,
        ks_options=options,
        include_forces=True,
        _fitted=(None, 0, 1e-10) if density_fitted else None,
    )
    assert not request.unsupported_reason
    assert "forces" in request.identity.observables
    assert planning_library.ragged_elements == [(1, 1), (2,)]
    assert len(fleet_calls) == 1
    assert fleet_calls[0][1] is not None
    assert radial_calls == ([] if density_fitted else [(0, "direct")] * len(systems))
    if density_fitted:
        assert all(owner.retained > 0 for owner in fleet_calls[0][1])

    cached = plan_resources([request], ResourceBudget()).require_feasible()
    stationary_bytes = {
        dict(candidate.decisions)["cuda_stationary_cache"]: next(
            estimate.bytes
            for estimate in candidate.estimates
            if estimate.name == "all native KS stationary CUDA consumers"
        )
        for candidate in request.candidates
        if "cuda_stationary_cache" in dict(candidate.decisions)
    }
    exact = (
        cached.peak_bytes["device"]
        - stationary_bytes["cached"]
        + stationary_bytes["minimum"]
    )
    assert (
        plan_resources([request], ResourceBudget(device_bytes=exact - 1)).status
        == "infeasible"
    )
    plan = plan_resources(
        [request], ResourceBudget(device_bytes=exact)
    ).require_feasible()
    assert plan.peak_bytes["device"] == exact
    selected = next(
        candidate
        for candidate in request.candidates
        if candidate.name == dict(plan.selections)["ks"]
    )
    assert dict(selected.decisions)["cuda_stationary_cache"] == "minimum"
    assert all(
        "force device staging cap" not in estimate.name
        for estimate in selected.estimates
    )


@pytest.mark.parametrize("native_binding", [True, False], ids=["linked", "unavailable"])
@pytest.mark.parametrize("method", ["pbe-rks", "lda-rks", "r2scan-rks"])
def test_ordinary_fitted_force_receipts_compose_for_the_entire_fleet(
    planning_library: SimpleNamespace, native_binding: bool, method: str
) -> None:
    """A missing stationary item preserves the whole fitted compatibility plan."""
    cpu = _native.load_library(device="cpu")
    planning_library.generativeqc_resource_ks_cuda_fleet_v2 = (
        cpu.generativeqc_resource_ks_cuda_fleet_v2
    )

    def rebuild(*args: Any) -> int:
        args[-2][:] = (256, 512)
        return _native.STATUS_SUCCESS

    planning_library.generativeqc_resource_ks_cuda_rebuild_v1 = rebuild
    query = planning_library.generativeqc_resource_ks_stationary_cuda_v1

    def stationary(
        descriptor: Any, shape: Any, count: int, output: Any, size: int
    ) -> int:
        assert descriptor._obj.density_fitting_mode == _native.DENSITY_FITTING_CUDA
        if not native_binding and shape[0] == 1:
            return _native.STATUS_NOT_IMPLEMENTED
        return query(descriptor, shape, count, output, size)

    planning_library.generativeqc_resource_ks_stationary_cuda_v1 = stationary
    request = resources_ks.ks_resource_request(
        [H2, HE],
        backend="cuda",
        method=method,
        include_forces=True,
        library=planning_library,
        ks_options=KsOptions(grid=GridSpec()),
        _fitted=(None, 0, 1e-10),
    )
    if not native_binding and method != "pbe-rks":
        assert not request.candidates
        assert request.unsupported_reason == (
            "budgeted fitted CUDA LDA and r2SCAN forces require a native stationary inventory"
        )
        return
    assert not request.unsupported_reason
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    assert any(
        entry.name == "all KS fitted Fock host envelopes" for entry in plan.estimates
    )
    candidate = next(
        item for item in request.candidates if item.name == dict(plan.selections)["ks"]
    )
    decisions = dict(candidate.decisions)
    if native_binding:
        assert decisions["cuda_stationary_cache"] == "cached"
        assert not any(
            "force device staging cap" in entry.name for entry in plan.estimates
        )
    else:
        assert "cuda_stationary_cache" not in decisions
        assert any("force device staging cap" in entry.name for entry in plan.estimates)


def test_rvv10_force_budget_requires_native_stationary_receipt(
    planning_library: SimpleNamespace,
) -> None:
    """An available fitted Fock quote alone cannot admit nonlocal forces."""
    del planning_library.generativeqc_resource_ks_stationary_cuda_v1
    del planning_library.generativeqc_resource_ks_stationary_cuda_v2
    request = resources_ks.ks_resource_request(
        [H2],
        backend="cuda",
        method="r2scan+rvv10-rks",
        include_forces=True,
        library=planning_library,
        _fitted=(None, 0, 1e-10),
    )
    assert not request.candidates
    assert request.unsupported_reason == (
        "budgeted CUDA nonlocal forces require a native stationary inventory"
    )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ORDINARY_FITTED_FORCE_CUDA_TEST") != "1",
    reason="explicit Slurm gate with linked ordinary stationary profiles",
)
@pytest.mark.parametrize(
    "functional,reference_functional",
    [
        ("LDA", "LDA_X,LDA_C_PW"),
        ("PBE", "PBE"),
        ("PBE0", "PBE0"),
        ("B3LYP", "B3LYP"),
        ("R2SCAN", "R2SCAN"),
    ],
    ids=["LDA", "PBE", "PBE0", "B3LYP", "R2SCAN"],
)
@pytest.mark.parametrize("spin", [0, 1], ids=["rks", "uks"])
def test_ordinary_fitted_cuda_force_replays_at_minimum_native_budget(
    functional: str,
    reference_functional: str,
    spin: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise a ragged fitted fleet against independent moving-grid forces."""
    from generativeqc.batch import PreparedBatch
    from test_treutler_endpoints import WATER, reference

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"

    def forbidden_fallback(*args: Any, **kwargs: Any) -> None:
        pytest.fail("budgeted fitted force escaped to staged Python execution")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden_fallback)
    method = f"{functional.lower()}-{'uks' if spin else 'rks'}"
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec.treutler(1)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        max_iterations=200,
    )
    systems = [[("H", xyz) for _, xyz in H2], WATER]
    inputs = {"charges": [spin, spin], "multiplicities": [spin + 1, spin + 1]}
    properties = ("energy", "forces")
    cached = calculator.estimate_resources(
        systems, properties=properties, **inputs
    ).require_feasible()
    stationary_bytes = {
        dict(candidate.decisions)["cuda_stationary_cache"]: next(
            entry.bytes
            for entry in candidate.estimates
            if entry.name == "all native KS stationary CUDA consumers"
        )
        for candidate in cached.requests[0].candidates
    }
    assert 0 < stationary_bytes["minimum"] < stationary_bytes["cached"]
    exact = (
        cached.peak_bytes["device"]
        - stationary_bytes["cached"]
        + stationary_bytes["minimum"]
    )
    short = calculator.estimate_resources(
        systems,
        properties=properties,
        budget=ResourceBudget(device_bytes=exact - 1),
        **inputs,
    )
    assert short.status == "infeasible"
    plan = calculator.estimate_resources(
        systems,
        properties=properties,
        budget=ResourceBudget(device_bytes=exact),
        **inputs,
    ).require_feasible()
    assert plan.peak_bytes["device"] == exact
    moved_positions = np.array([xyz for _, xyz in systems[1]])
    moved_positions[1, 0] += 0.025
    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as batch:
        assert batch._native_dft_force_eligible()
        cold = batch.execute(properties=properties, strict=True).items
        warm = batch.execute(properties=properties, strict=True).items
        moved = batch.execute(
            [None, moved_positions], properties=properties, strict=True
        ).items
        assert all(item.warm_start_used for item in warm)
        assert all(item.executed_backend == "cuda" for item in (*cold, *warm, *moved))
        receipt = batch.resource_diagnostics["observation"]["device_ledger"]
        assert receipt["admission"]["combined_peak_bytes"] <= exact
    for first, second in zip(cold, warm, strict=True):
        np.testing.assert_allclose(first.forces, second.forces, atol=1e-9, rtol=0)
    np.testing.assert_allclose(cold[0].forces, moved[0].forces, atol=1e-9, rtol=0)
    moved_atoms = [
        (symbol, xyz)
        for (symbol, _), xyz in zip(systems[1], moved_positions, strict=True)
    ]
    for actual, atoms in zip((*cold, moved[1]), (*systems, moved_atoms), strict=True):
        energy, forces = reference(
            calculator,
            fitted=True,
            functional=reference_functional,
            spin=spin,
            atom_values=atoms,
            grid_level=1,
        )
        np.testing.assert_allclose(actual.energy, energy, atol=2e-8, rtol=0)
        np.testing.assert_allclose(actual.forces, forces, atol=3e-7, rtol=0)


def test_stationary_reservations_remain_inside_native_ledger_limit(
    planning_library: SimpleNamespace,
) -> None:
    request = resources_ks.ks_resource_request(
        [H2, HE], backend="cuda", library=planning_library
    )
    plan = plan_resources([request], ResourceBudget()).require_feasible()
    actual = Calculator()._library
    ledger = NativeDeviceLedger(actual, plan, owner="ks")
    try:
        assert ledger.limit == plan.peak_bytes["device"] - 2 * 2048
        receipt = ledger.to_dict()
        assert receipt["allocations"] == 0 and receipt["requested_bytes"] == 0
        assert receipt["admission"]["limit_bytes"] == ledger.limit
        assert receipt["admission"]["provider_reserved_bytes"] == 0
        assert receipt["admission"]["combined_peak_bytes"] == 0
    finally:
        ledger.close()


def test_layout_bound_direct_pbe_f_quote_does_not_retry_shape_only() -> None:
    """Transport layout and ragged elements together; keep old quotes distinct."""
    from generativeqc import _generated_methods

    descriptor = _native.MethodDescriptor(
        method=_generated_methods.METHOD_NAME_TO_ID["pbe-rks"],
        density_fitting_mode=_native.DENSITY_FITTING_NONE,
    )
    item = {
        "atoms": 2,
        "orbital": {
            "nbf": 32,
            "primitives": 12,
            "representation": "spherical",
            "maximum_angular": 3,
        },
        "grid_points": 4096,
        "electrons": {"atomic_numbers": (1, 8)},
    }

    def shape_only(*args: Any) -> None:
        pytest.fail("a shape-only quote cannot authenticate f-shell layout")

    def quote(
        actual: Any,
        shape: Any,
        shape_count: int,
        elements: Any,
        element_count: int,
        representation: int,
        output: Any,
        output_count: int,
    ) -> int:
        assert actual._obj is descriptor
        assert tuple(shape) == (2, 32, 12, 4096, 3, 0, 0) and shape_count == 7
        assert tuple(elements) == (1, 8) and element_count == 2
        assert output_count == 9
        if representation == _native.BASIS_CARTESIAN:
            return _native.STATUS_NOT_IMPLEMENTED
        assert representation == _native.BASIS_SPHERICAL
        output[:] = (16, 4, 8, 12, 28, 32, 4, 2, 2)
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(generativeqc_resource_ks_stationary_cuda_v1=shape_only)
    inventory = resources_ks._native_cuda_stationary_inventory
    assert inventory(library, item, descriptor) is None
    library.generativeqc_resource_ks_stationary_cuda_v3 = quote
    result = inventory(library, item, descriptor)
    assert result is not None and (result["minimum"], result["cached"]) == (28, 32)
    item["orbital"]["representation"] = "cartesian"
    assert inventory(library, item, descriptor) is None


def test_descriptor_capacity_matches_build_and_validates_abi() -> None:
    """Check the same supported shape with either linked or unbuilt PBE AOT."""
    grid = GridSpec(24, 12, 24)
    calculator = Calculator(method="pbe-rks", ks_options=KsOptions(grid=grid))
    library = calculator._library
    model_available = library.generativeqc_ks_stationary_cuda_model_available_v1
    model_available.argtypes = [
        ctypes.POINTER(_native.MethodDescriptor),
        ctypes.POINTER(ctypes.c_int),
    ]
    model_available.restype = ctypes.c_int
    query = library.generativeqc_resource_ks_stationary_cuda_v1
    query.argtypes = [
        ctypes.POINTER(_native.MethodDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    descriptor = calculator._method_descriptor(systems=[H2])
    # The host-only query interprets options as CUDA; the CPU calculator's
    # serialized AO-cache extension is not valid for that backend.
    descriptor.ks_options = ctypes.pointer(
        native_ks_options(
            calculator._ks_options, library=library, backend=_native.BACKEND_CUDA
        )
    )
    shape = (ctypes.c_uint64 * 7)(2, 2, 6, 2 * 24 * 12 * 24, 0, 0, 0)
    sentinel = [991] * 9
    output = (ctypes.c_uint64 * 9)(*sentinel)
    linked = ctypes.c_int(-1)
    assert model_available(ctypes.byref(descriptor), ctypes.byref(linked)) == (
        _native.STATUS_SUCCESS
    )
    assert linked.value in (0, 1)
    status = query(ctypes.byref(descriptor), shape, 7, output, 9)
    if linked.value:
        assert status == _native.STATUS_SUCCESS
        grid_bytes, provider, minimum, cached, total, retained, *launch = output
        assert 0 < minimum <= cached
        assert 0 < total == grid_bytes + provider + minimum
        assert retained == grid_bytes + provider + cached
        assert all(launch)
    else:
        assert status == _native.STATUS_NOT_IMPLEMENTED
        assert list(output) == sentinel

    output[:] = sentinel
    descriptor.abi_version += 1
    assert (
        query(ctypes.byref(descriptor), shape, 7, output, 9)
        == _native.STATUS_ABI_MISMATCH
    )
    assert list(output) == sentinel
    descriptor.abi_version -= 1
    shape[0] = 0
    assert (
        query(ctypes.byref(descriptor), shape, 7, output, 9)
        == _native.STATUS_INVALID_ARGUMENT
    )
    assert list(output) == sentinel


def test_layout_capacity_abi_refuses_unproven_f_shell_without_publication() -> None:
    """Check actual binding admission on the host, without probing CUDA."""
    grid = GridSpec(24, 12, 24)
    calculator = Calculator(method="pbe-rks", ks_options=KsOptions(grid=grid))
    library = calculator._library
    descriptor = calculator._method_descriptor(systems=[H2])
    descriptor.precision_mode = _native.PRECISION_FP64
    descriptor.ks_options = ctypes.pointer(
        native_ks_options(
            calculator._ks_options, library=library, backend=_native.BACKEND_CUDA
        )
    )
    shape = (ctypes.c_uint64 * 7)(2, 32, 12, 2 * 24 * 12 * 24, 3, 0, 0)
    elements = (ctypes.c_uint32 * 2)(1, 1)
    sentinel = [991] * 9
    output = (ctypes.c_uint64 * 9)(*sentinel)
    query = library.generativeqc_resource_ks_stationary_cuda_v3
    query.argtypes = [
        ctypes.POINTER(_native.MethodDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int

    def invoke(layout: int) -> int:
        return query(ctypes.byref(descriptor), shape, 7, elements, 2, layout, output, 9)

    assert invoke(-1) == _native.STATUS_INVALID_ARGUMENT
    assert list(output) == sentinel
    assert invoke(_native.BASIS_CARTESIAN) == _native.STATUS_NOT_IMPLEMENTED
    assert list(output) == sentinel

    # Through-d and spherical through-f use the same linked PBE force arena.
    # A CPU-only build intentionally exposes the query but not that binding.
    shape[4] = 2
    through_d = invoke(_native.BASIS_SPHERICAL)
    assert through_d in (_native.STATUS_SUCCESS, _native.STATUS_NOT_IMPLEMENTED)
    expected = list(output)
    output[:] = sentinel
    shape[4] = 3
    assert invoke(_native.BASIS_SPHERICAL) == through_d
    assert list(output) == expected


def test_cpu_prepared_capacity_is_unqualified_and_transactional() -> None:
    calculator = Calculator(method="pbe-rks")
    library = calculator._library
    query = library.generativeqc_ks_batch_stationary_cuda_capacity_v1
    query.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    limit = library.generativeqc_ks_batch_stationary_cuda_limit_v1
    limit.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
    limit.restype = ctypes.c_int
    with calculator.prepare_batch([H2]) as batch:
        output = (ctypes.c_uint64 * 9)(*[992] * 9)
        assert query(batch._batch, 0, output, 9) == _native.STATUS_NOT_IMPLEMENTED
        assert limit(batch._batch, 0, 1 << 20) == _native.STATUS_NOT_IMPLEMENTED
        assert query(batch._batch, 1, output, 9) == _native.STATUS_INVALID_ARGUMENT
        assert query(batch._batch, 0, output, 8) == _native.STATUS_INVALID_ARGUMENT
        assert list(output) == [992] * 9
        assert batch.execute(properties=("energy",), strict=True).items[0].succeeded
