"""Compiled CUDA host inventories, retained consumers and authoritative failure."""

import ctypes
import json
import typing
from types import SimpleNamespace

import pytest
from generativeqc import KsOptions, ResourceBudget, _native, resources_ks
from generativeqc.resources_ks import estimate_ks_resources


@pytest.fixture(scope="module")
def library() -> typing.Any:
    """Require the compiled shape bridge even when the product has no CUDA."""
    loaded = _native.load_library(device="cpu")
    assert hasattr(loaded, "generativeqc_resource_ks_cuda_host_fleet_v1")
    return loaded


def topology(
    nao: int, cartesian_nao: int, angular: int, spins: int, points: int
) -> dict:
    """Describe storage without constructing a molecule or scientific arrays."""
    return {
        "atoms": 3,
        "spins": spins,
        "grid_points": points,
        "orbital": {
            "nbf": nao,
            "cartesian_nbf": cartesian_nao,
            "shells": 1,
            "primitives": 3,
            "maximum_angular": angular,
            "ecp_terms": 2,
        },
    }


def options(schedule: str = "device_fused", nonlocal_correlation: bool = False) -> dict:
    """Keep XC schedule and its independent nonlocal sub-budget explicit."""
    return {
        "diis_history": 8,
        "max_iterations": 204,
        "requires_first_ao_derivatives": True,
        "model": SimpleNamespace(
            grid=SimpleNamespace(radial_points=24, angular_polar=8),
            tile_points=256,
            xc_schedule=schedule,
            has_nonlocal_correlation=nonlocal_correlation,
            nonlocal_memory_budget_bytes=1 << 30,
        ),
    }


class LibraryView:
    """Keep the real compiled authority while selectively hiding an additive ABI."""

    def __init__(self, loaded: typing.Any, hidden: str = "") -> None:
        self.loaded, self.hidden = loaded, hidden

    def __getattr__(self, name: str) -> typing.Any:
        if name == self.hidden:
            raise AttributeError(name)
        return getattr(self.loaded, name)


@pytest.mark.parametrize("schedule", ("device_fused", "host_unfused"))
@pytest.mark.parametrize("nonlocal_correlation", (False, True))
@pytest.mark.parametrize("spins", (1, 2))
@pytest.mark.parametrize("allowance,floor", ((0, 0), (384 << 20, 256 << 20)))
@pytest.mark.parametrize(
    "nao,cartesian_nao,angular,points",
    ((2, 2, 0, 6144), (17, 21, 5, 1234), (100000, 100000, 0, 2)),
)
def test_native_ragged_host_fleet_matches_portable_lifetimes(
    library: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    schedule: str,
    nonlocal_correlation: bool,
    spins: int,
    allowance: int,
    floor: int,
    nao: int,
    cartesian_nao: int,
    angular: int,
    points: int,
) -> None:
    """Cover ECP, solver threshold, high angular momentum and non-CPU powers."""
    items = [
        topology(nao, cartesian_nao, angular, spins, points),
        topology(1, 1, 0, 1, 12),
    ]
    settings = options(schedule, nonlocal_correlation)
    expected = [
        resources_ks._item_host_inventory(item, backend="cuda", **settings)
        for item in items
    ]
    totals = {
        key: sum(row[key] for row in expected)
        for key in resources_ks._CPU_HOST_PERSISTENT_KEYS
    }
    workspace = max(
        floor, *(max(row["setup_workspace"], row["scf_workspace"]) for row in expected)
    )

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail(
            "compiled host authority retried portable sizing or loaded a provider"
        )

    monkeypatch.setattr(resources_ks, "_item_host_inventory", forbidden)
    monkeypatch.setattr(resources_ks, "byte_product", forbidden)
    monkeypatch.setattr(_native, "load_library", forbidden)
    assert resources_ks._native_host_fleet_inventory(
        library,
        items,
        backend="cuda",
        retained_allowance=allowance,
        workspace_floor=floor,
        **settings,
    ) == (expected, totals, workspace)


@pytest.mark.parametrize("method", ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks"))
@pytest.mark.parametrize("schedule", ("device_fused", "host_unfused"))
def test_public_bounds_native_composition_and_exact_budgets(
    library: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    schedule: str,
) -> None:
    """Native host ownership and device/provider totals remain independently budgeted."""
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})
    monkeypatch.setattr(
        resources_ks,
        "_cuda_leaf_inventory",
        lambda *args, **kwargs: {
            "state": 8,
            "xc": 8,
            "coulomb": 8,
            "quadrature_setup": 0,
            "matrix_provider": 8,
            "ecp_workspace": 0,
        },
    )
    systems = [
        [(1, (0, 0, -0.7)), (1, (0, 0, 0.7))],
        [(2, (0, 0, 0))],
    ]
    settings = {
        "backend": "cuda",
        "method": method,
        "ks_options": KsOptions(xc_schedule=schedule),
    }
    native = estimate_ks_resources(
        systems, library=library, **settings
    ).require_feasible()
    controls = json.loads(native.requests[0].identity.schedule)
    assert controls["cuda_host_fleet_composition"] == "native-declared-capacity"
    estimates = {
        item.name: item.bytes for item in native.requests[0].candidates[0].estimates
    }
    assert estimates["all KS device state"] > 0
    assert estimates["all KS device coulomb"] > 0
    rows = json.loads(
        dict(native.requests[0].candidates[0].decisions)["item_host_inventory"]
    )
    device_rows = json.loads(
        dict(native.requests[0].candidates[0].decisions)["item_device_inventory"]
    )
    assert estimates["all KS matrix-provider retention allowance"] == sum(
        row["matrix_provider"] for row in device_rows
    )
    retained = sum(row["retained"] for row in rows)
    assert native.resident_bytes[
        "host"
    ] == retained + resources_ks.SNAPSHOT_GRID_CACHE_BYTES + (256 << 20)
    budget = ResourceBudget(
        host_bytes=native.peak_bytes["host"], device_bytes=native.peak_bytes["device"]
    )
    estimate_ks_resources(
        systems, library=library, budget=budget, **settings
    ).require_feasible()
    short = ResourceBudget(
        host_bytes=budget.host_bytes - 1, device_bytes=budget.device_bytes
    )
    assert (
        estimate_ks_resources(systems, library=library, budget=short, **settings).status
        == "infeasible"
    )


@pytest.mark.parametrize(
    ("hidden_symbol", "diagnostic"),
    (
        (
            "generativeqc_resource_ks_cuda_host_fleet_v1",
            "CUDA KS host fleet inventory",
        ),
        ("generativeqc_resource_ks_cuda_fleet_v1", "CUDA KS fleet inventory"),
    ),
)
def test_selected_cuda_runtime_without_fleet_composition_is_unsupported(
    library: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
    hidden_symbol: str,
    diagnostic: str,
) -> None:
    """Selected native absence cannot retry Python fleet-capacity arithmetic."""
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("selected CUDA fleet absence retried Python capacity arithmetic")

    monkeypatch.setattr(resources_ks, "_item_host_inventory", forbidden)
    monkeypatch.setattr(resources_ks, "_cuda_item_inventory", forbidden)
    plan = estimate_ks_resources(
        [[(1, (0, 0, -0.7)), (1, (0, 0, 0.7))]],
        backend="cuda",
        library=LibraryView(library, hidden_symbol),
    )
    assert plan.status == "unsupported"
    assert diagnostic in plan.requests[0].unsupported_reason


def test_public_fitted_quote_keeps_host_device_and_provider_reservations(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fitted host capacity cannot replace its Fock or matrix-provider quotes."""
    fock_retained, fock_setup, fock_host = 1 << 20, 2 << 20, 4 << 20
    matrix_provider = 8 << 20

    def fitted_fock(
        shapes: typing.Any, shape_count: int, values: typing.Any, value_count: int
    ) -> int:
        """Supply the CUDA-only Fock leaves to the real host and device fleets."""
        assert shape_count == 14 and value_count == 3
        assert shapes[0] == 3 and shapes[13] == 1
        values[:] = (fock_retained, fock_setup, fock_host)
        return 0

    monkeypatch.setattr(
        library, "generativeqc_resource_prepared_df_fock_cuda_v1", fitted_fock
    )
    monkeypatch.setattr(resources_ks, "_cuda_library_identity", lambda _: {})
    monkeypatch.setattr(
        resources_ks,
        "_cuda_leaf_inventory",
        lambda *args, **kwargs: {
            "state": 4096,
            "xc": 2048,
            "coulomb": 0,
            "quadrature_setup": 0,
            "matrix_provider": matrix_provider,
            "ecp_workspace": 0,
        },
    )
    systems = [
        [
            (8, (0.0, 0.0, 0.0)),
            (1, (0.0, -1.43, 1.1)),
            (1, (0.0, 1.43, 1.1)),
        ]
    ]
    options = {
        "backend": "cuda",
        "method": "pbe-rks",
        "basis": "def2-SVP",
        "library": library,
        "_fitted": (None, 0, 1e-10),
    }
    plan = estimate_ks_resources(systems, **options).require_feasible()
    candidate = plan.requests[0].candidates[0]
    estimates = {item.name: item.bytes for item in candidate.estimates}
    assert estimates["all KS fitted Fock host envelopes"] == fock_host
    assert estimates["all KS device coulomb"] == fock_retained
    assert estimates["all KS matrix-provider retention allowance"] == matrix_provider
    rows = json.loads(dict(candidate.decisions)["item_host_inventory"])
    host_fock = estimates["all KS fitted Fock host envelopes"]
    assert plan.resident_bytes["host"] == (
        sum(row["retained"] for row in rows)
        + host_fock
        + resources_ks.SNAPSHOT_GRID_CACHE_BYTES
    )
    exact = ResourceBudget(
        host_bytes=plan.peak_bytes["host"], device_bytes=plan.peak_bytes["device"]
    )
    estimate_ks_resources(systems, budget=exact, **options).require_feasible()
    for short in (
        ResourceBudget(
            host_bytes=exact.host_bytes - 1, device_bytes=exact.device_bytes
        ),
        ResourceBudget(
            host_bytes=exact.host_bytes, device_bytes=exact.device_bytes - 1
        ),
    ):
        assert estimate_ks_resources(systems, budget=short, **options).status == (
            "infeasible"
        )


@pytest.mark.parametrize(
    "corruption",
    ("refusal", "peak", "components", "item", "workspace", "phase", "overflow"),
)
def test_native_refusal_or_coherently_corrupt_publication_never_falls_back(
    library: typing.Any, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    """Validate wire invariants, including corruption that preserves peak sums."""
    actual = library.generativeqc_resource_ks_cuda_host_fleet_v1
    actual.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    actual.restype = ctypes.c_int

    def corrupt(
        shapes: typing.Any,
        count: int,
        allowance: int,
        floor: int,
        values: typing.Any,
        output_count: int,
    ) -> int:
        if corruption == "refusal":
            return -1
        assert actual(shapes, count, allowance, floor, values, output_count) == 0
        if corruption == "peak":
            values[12] += 1
        elif corruption == "components":
            values[0] += 1
            values[12] += 1
            values[14] += 1
        elif corruption == "item":
            values[28] += 1
        elif corruption == "workspace":
            values[13] += 1
            values[14] += 1
        elif corruption == "phase":
            values[29] += values[13]
        else:
            values[0] = 1 << 63
        return 0

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
        pytest.fail("authoritative native rejection retried portable host composition")

    view = LibraryView(library)
    monkeypatch.setattr(view, "generativeqc_resource_ks_cuda_host_fleet_v1", corrupt)
    monkeypatch.setattr(resources_ks, "_item_host_inventory", forbidden)
    with pytest.raises(ValueError, match="native|signed|capacity"):
        resources_ks._native_host_fleet_inventory(
            view,
            [topology(2, 2, 0, 1, 64)],
            backend="cuda",
            retained_allowance=384 << 20,
            **options(),
        )


def test_host_fleet_does_not_interpret_cuda_nonlocal_subbudget(
    library: typing.Any,
) -> None:
    """CPU owns its cap here; CUDA checks against its actual pair arena instead."""
    settings = options(nonlocal_correlation=True)
    settings["model"].nonlocal_memory_budget_bytes = 1
    items = [topology(2, 2, 0, 1, 64)]
    with pytest.raises(ValueError, match="nonlocal_memory_budget_bytes"):
        resources_ks._native_host_fleet_inventory(
            library, items, backend="cpu", **settings
        )
    cuda_host = resources_ks._native_host_fleet_inventory(
        library, items, backend="cuda", **settings
    )
    assert cuda_host is not None and cuda_host[0][0]["nonlocal_provider"] > 1
    with pytest.raises(NotImplementedError, match="CUDA KS host fleet inventory"):
        resources_ks._native_host_fleet_inventory(
            LibraryView(library, "generativeqc_resource_ks_cuda_host_fleet_v1"),
            items,
            backend="cuda",
            **settings,
        )
    assert (
        resources_ks._native_host_fleet_inventory(
            None, items, backend="cuda", **settings
        )
        is None
    )


@pytest.mark.parametrize("memory_budget", [0, 4 << 20], ids=["automatic", "explicit"])
def test_fitted_host_quote_uses_real_auxiliary_shape_and_selected_cap(
    library: typing.Any,
    memory_budget: int,
) -> None:
    """Calibrate the Python quote against the linked native owner capacity."""
    assert hasattr(library, "generativeqc_resource_prepared_df_fock_cuda_v1")

    def basis(nbf: int) -> dict:
        return {
            "nbf": nbf,
            "cartesian_nbf": nbf,
            "shells": nbf,
            "primitives": nbf,
            "maximum_angular": 0,
        }

    item = {
        "atoms": 2,
        "spins": 1,
        "electrons": {"nalpha": 1},
        "orbital": basis(2),
        "auxiliary": basis(3),
    }
    # The fitted shape symbol also exists in CPU-only packages. Check the
    # linked CUDA matrix inventory independently, without opening a device.
    matrix_query = library.generativeqc_resource_ks_matrix_provider_cuda_v1
    matrix_query.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
    matrix_query.restype = ctypes.c_int
    matrix_capacity = ctypes.c_uint64()
    status = matrix_query(item["orbital"]["nbf"], ctypes.byref(matrix_capacity))
    if status == 2:
        with pytest.raises(NotImplementedError, match="rejected the source"):
            resources_ks._native_fitted_fock_inventory(
                library, item, memory_budget=memory_budget, exchange=False
            )
        return
    assert status == 0

    small_auxiliary = resources_ks._native_fitted_fock_inventory(
        library, item, memory_budget=memory_budget, exchange=False
    )
    larger_auxiliary = dict(item, auxiliary=basis(6))
    large = resources_ks._native_fitted_fock_inventory(
        library, larger_auxiliary, memory_budget=memory_budget, exchange=False
    )
    if memory_budget:
        assert small_auxiliary.retained == large.retained == memory_budget
        assert small_auxiliary.initial_setup == large.initial_setup == memory_budget
    else:
        assert large.initial_setup > small_auxiliary.initial_setup > 0
    assert large.host > small_auxiliary.host > 0
