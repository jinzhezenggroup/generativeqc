"""Bounded native-grid wire identity and compatibility fallback contracts."""

import ctypes as ct
import hashlib
from contextlib import closing
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc._dft_gradient import (
    StationaryKsState,
    xc_geometry_topology_identity,
    xc_geometry_topology_identity_from_owner_chunks,
)
from generativeqc._ks_snapshot import NativeKsSnapshot
from generativeqc._snapshot_grid_wire import NativeSnapshotGrid, NativeSnapshotVector
from generativeqc.batch import PreparedBatch
from generativeqc_compiler.dft import ExplicitGrid, NativeAO


class _FakeWireSource:
    def __init__(self, regions: tuple[np.ndarray, ...]) -> None:
        self.regions = regions
        self.ranges: list[tuple[int, int, int]] = []

    def _copy_snapshot_range(self, region: int, offset: int, count: int) -> np.ndarray:
        self.ranges.append((region, offset, count))
        return self.regions[region][offset : offset + count].copy()


def _grid_source() -> tuple[_FakeWireSource, np.ndarray, np.ndarray, np.ndarray]:
    points = np.array(
        [[0.25, -0.5, 1.0], [-0.0, 0.75, 0.125], [1.5, 2.0, -3.0]],
        dtype=np.float64,
    )
    weights = np.array([0.5, -0.25, 1.25], dtype=np.float64)
    owners = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    primary = np.concatenate((points.ravel(), weights, owners))
    return (
        _FakeWireSource((primary, np.empty(0))),
        points,
        weights,
        owners.astype(np.int32),
    )


def test_native_vector_empty_slice_does_not_read_wire() -> None:
    source, _, weights, _ = _grid_source()
    vector = NativeSnapshotVector(source, region=0, offset=9, count=len(weights))
    for selection in (slice(2, 1), slice(None, 0), slice(8, 10), slice(1, 2, -1)):
        np.testing.assert_array_equal(vector[selection], weights[selection])
    assert not source.ranges
    np.testing.assert_array_equal(vector[1:3], weights[1:3])
    assert source.ranges == [(0, 10, 2)]


@pytest.mark.parametrize("index", [1.5, 1.0, "1"])
def test_native_vector_rejects_non_integer_indices(index: object) -> None:
    source, _, weights, _ = _grid_source()
    vector = NativeSnapshotVector(source, region=0, offset=9, count=len(weights))
    with pytest.raises(TypeError):
        _ = vector[index]
    assert not source.ranges
    assert vector[np.int64(-1)] == weights[-1]


def test_native_vector_refuses_no_copy_before_reading_wire() -> None:
    source, _, weights, _ = _grid_source()
    vector = NativeSnapshotVector(source, region=0, offset=9, count=len(weights))
    with pytest.raises(ValueError, match="copy"):
        np.asarray(vector, copy=False)
    assert not source.ranges
    np.testing.assert_array_equal(np.asarray(vector), weights)
    copied = np.asarray(vector, dtype=np.float32, copy=True)
    assert copied.dtype == np.float32 and copied.flags.writeable
    np.testing.assert_array_equal(copied, weights)


def test_native_grid_digest_is_exact_and_full_arrays_stay_lazy() -> None:
    source, points, weights, owners = _grid_source()
    provenance = {"source": "native-ks-snapshot-v1", "owner": 17}
    grid = NativeSnapshotGrid(
        source,
        region=0,
        point_offset=0,
        weight_offset=9,
        owner_offset=12,
        point_count=3,
        atom_count=2,
        provenance=provenance,
        owner=17,
    )
    expected = ExplicitGrid(
        points, weights, tuple(map(int, owners)), provenance, identity_version=2
    )
    expected_content = hashlib.sha256(
        points.astype("<f8").tobytes()
        + weights.astype("<f8").tobytes()
        + owners.astype("<i4").tobytes()
    ).hexdigest()
    assert grid.identity == expected.identity
    assert grid.content_digest == expected_content
    assert not grid.materialized
    assert grid.transfer_receipt["digest_transfer_bytes"] == 3 * 5 * 8
    source.ranges.clear()

    materialized = grid.materialize()
    assert isinstance(materialized, ExplicitGrid)
    assert grid.materialized and grid.transfer_receipt["materialized"]
    assert grid.transfer_receipt["materialization_transfer_bytes"] == 3 * 5 * 8
    np.testing.assert_array_equal(materialized.points, points)
    np.testing.assert_array_equal(materialized.weights, weights)
    assert materialized.owners == tuple(map(int, owners))
    assert len(source.ranges) == 3


def test_streamed_topology_identity_matches_existing_explicit_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import _dft_gradient

    class Basis:
        natom = 2
        nao = 3

    monkeypatch.setattr(_dft_gradient, "NativeAO", Basis)
    monkeypatch.setattr(
        _dft_gradient, "_native_ao_atoms", lambda _: np.array([0, 0, 1])
    )
    basis = Basis()
    owners = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    grid = ExplicitGrid(
        np.arange(15, dtype=np.float64).reshape(5, 3),
        np.arange(1, 6, dtype=np.float64),
        tuple(map(int, owners)),
        {"source": "test"},
    )
    expected = xc_geometry_topology_identity(basis, grid)
    actual = xc_geometry_topology_identity_from_owner_chunks(
        basis, len(owners), (owners[:2], owners[2:])
    )
    assert actual == expected


@pytest.mark.parametrize("change", [None, "point", "weight", "owner", "count"])
def test_explicit_reference_grid_is_checked_without_materializing(
    change: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import _snapshot_grid_wire

    monkeypatch.setattr(_snapshot_grid_wire, "_CHUNK_VALUES", 4)
    source, points, weights, owners = _grid_source()
    # Prior value comparison treated signed zeros as equal and accepted an
    # otherwise-identical caller grid regardless of presentation provenance.
    points[1, 0] = 0.0
    if change == "point":
        points[-1, -1] += 1
    elif change == "weight":
        weights[-1] += 1
    elif change == "owner":
        owners[-1] = 0
    elif change == "count":
        points, weights, owners = points[:-1], weights[:-1], owners[:-1]
    expected = ExplicitGrid(
        points, weights, tuple(map(int, owners)), {"source": "caller"}
    )

    def read() -> NativeSnapshotGrid:
        return NativeSnapshotGrid(
            source,
            region=0,
            point_offset=0,
            weight_offset=9,
            owner_offset=12,
            point_count=3,
            atom_count=2,
            provenance={"source": "native"},
            owner=0,
            reference=expected,
        )

    if change is not None:
        with pytest.raises(ValueError, match="stationary grid source mismatch"):
            read()
    else:
        wire = read()
        assert not wire.materialized
        assert wire.transfer_receipt["materialization_transfer_bytes"] == 0
        assert sum(count for _, _, count in source.ranges) == 15


def test_live_cpu_snapshot_rebinds_exact_explicit_grid_without_copy() -> None:
    """Use a detached caller grid with a fresh authenticated KS snapshot."""
    atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
    calculator = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
    )
    try:
        with (
            calculator.prepare_batch([atoms]) as batch,
            NativeAO(atoms, basis="sto-3g", representation="cartesian") as basis,
        ):
            batch.execute(strict=True, properties=("energy",))
            initial = StationaryKsState.from_native(
                batch, basis, defer_cpu_grid_wire=True
            )
            with closing(initial._source):
                reference = initial.grid.materialize()
                topology = initial._source.grid_topology_identity
                wire_digest = initial.grid.content_digest
                model_identity = initial.identity.model_identity
            reference = ExplicitGrid(
                reference.points,
                reference.weights,
                reference.owners,
                {"source": "detached caller grid"},
            )
            replay = StationaryKsState.from_native(batch, basis, reference)
            deferred = StationaryKsState.from_native(
                batch, basis, defer_cpu_grid_wire=True
            )
            with closing(replay._source), closing(deferred._source):
                assert replay.grid is reference
                assert replay.identity.grid_identity == reference.identity
                assert replay.identity.model_identity != model_identity
                assert replay._source.grid_topology_identity == topology
                assert not replay._source.grid_cache_work["full_grid_materialized"]
                assert (
                    replay._source.grid_wire_receipts["primary"]["content_digest"]
                    == wire_digest
                )
                assert (
                    replay._source.grid_wire_receipts["primary"][
                        "materialization_transfer_bytes"
                    ]
                    == 0
                )
                source = replay._source
                copy_range = source._library.generativeqc_ks_snapshot_copy_range_v1
                output = np.full(2, 173.0)
                pointer = output.ctypes.data_as(ct.POINTER(ct.c_double))

                def read(region: int, offset: int) -> int:
                    return copy_range(
                        batch._batch,
                        source._handle,
                        region,
                        offset,
                        pointer,
                        output.size,
                    )

                assert read(0, 0) == _native.STATUS_SUCCESS
                np.testing.assert_array_equal(output, [replay.physical_residual, 0.0])
                output.fill(173.0)
                assert (
                    read(0, source.metadata[15] - 1) == _native.STATUS_INVALID_ARGUMENT
                )
                assert read(2, 0) == _native.STATUS_INVALID_ARGUMENT
                np.testing.assert_array_equal(output, 173.0)

                moved = [(0.0, 0.0, -0.7), (0.0, 0.0, 0.72)]
                batch.execute(coordinates=[moved], strict=True, properties=("energy",))
                assert read(0, 0) == _native.STATUS_INVALID_ARGUMENT
                np.testing.assert_array_equal(output, 173.0)
                with pytest.raises(ValueError, match="stale"):
                    _ = deferred.grid.points
                assert replay.grid.points is reference.points
                np.testing.assert_array_equal(initial.grid.points, reference.points)
    finally:
        calculator.clear_cache()


def test_native_grid_rejects_nonintegral_or_out_of_topology_owners() -> None:
    source, _, _, _ = _grid_source()
    source.regions[0][-1] = 2.0
    with pytest.raises(ValueError, match="invalid atom owners"):
        NativeSnapshotGrid(
            source,
            region=0,
            point_offset=0,
            weight_offset=9,
            owner_offset=12,
            point_count=3,
            atom_count=2,
            provenance={"source": "test"},
            owner=17,
        )


class _CFunction:
    def __init__(self, function: object) -> None:
        self.function = function

    def __call__(self, *args: object) -> int:
        return self.function(*args)


def _old_library_batch(
    monkeypatch: pytest.MonkeyPatch, *, with_range: bool = False
) -> tuple[PreparedBatch, dict[str, int]]:
    from generativeqc import _ks_snapshot

    monkeypatch.setattr(_ks_snapshot, "_native_semilocal_code", lambda _: 0)
    domain, domain_version = next(
        iter(_ks_snapshot._SCF_DOMAIN_VERSION_BY_DOMAIN.items())
    )
    options = SimpleNamespace(
        method_ir=SimpleNamespace(spin="unpolarized"),
        coefficients=(1.0, 1.0, 0.0),
        scf_domain=domain,
    )
    calls = {"whole": 0, "range": 0}

    def create(
        _batch: Any, _index: int, output: Any, metadata: Any, _metadata_count: int
    ) -> int:
        ct.cast(output, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(123)
        values = [
            2,
            1,
            1,
            1,
            1,
            1,
            0,
            domain_version,
            7,
            1,
            1,
            1,
            (1 << 64) - 1,
            1,
            1,
            2,
        ]
        output_metadata = ct.cast(metadata, ct.POINTER(ct.c_uint64))
        for index, value in enumerate(values):
            output_metadata[index] = value
        return 0

    def copy(_batch: Any, _snapshot: Any, values: Any, count: int) -> int:
        calls["whole"] += 1
        np.ctypeslib.as_array(ct.cast(values, ct.POINTER(ct.c_double)), shape=(count,))[
            :
        ] = 0
        return 0

    def copy_range(
        _batch: Any, _snapshot: Any, _region: int, _offset: int, values: Any, count: int
    ) -> int:
        calls["range"] += 1
        np.ctypeslib.as_array(ct.cast(values, ct.POINTER(ct.c_double)), shape=(count,))[
            :
        ] = 0
        return 0

    def tolerance(_batch: Any, _snapshot: Any, value: Any) -> int:
        ct.cast(value, ct.POINTER(ct.c_double))[0] = 1e-8
        return 0

    library = SimpleNamespace(
        generativeqc_ks_snapshot_create_v1=_CFunction(create),
        generativeqc_ks_snapshot_check_v1=_CFunction(lambda *_: 0),
        generativeqc_ks_snapshot_copy_v1=_CFunction(copy),
        generativeqc_ks_snapshot_destroy_v1=_CFunction(lambda *_: None),
        generativeqc_ks_snapshot_stationarity_tolerance_v1=_CFunction(tolerance),
        generativeqc_batch_get_system_count=_CFunction(lambda *_: 1),
    )
    if with_range:
        library.generativeqc_ks_snapshot_copy_range_v1 = _CFunction(copy_range)
    batch = object.__new__(PreparedBatch)
    batch._batch = ct.c_void_p(1)
    batch._context = None
    batch._library = library
    batch._calculator = SimpleNamespace(
        ks_options=options, _density_fitting_mode=_native.DENSITY_FITTING_NONE
    )
    batch._ensure_open = lambda: None
    return batch, calls


def test_old_library_without_range_symbol_keeps_whole_wire_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch, calls = _old_library_batch(monkeypatch)
    source = NativeKsSnapshot(batch, 0, defer_cpu_grid_wire=True)
    try:
        assert not source._wire_ranged
        assert isinstance(source.values, np.ndarray)
        assert calls == {"whole": 1, "range": 0}
    finally:
        source.close()


def test_range_capable_cpu_snapshot_defers_the_whole_wire_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch, calls = _old_library_batch(monkeypatch, with_range=True)
    source = NativeKsSnapshot(batch, 0, defer_cpu_grid_wire=True)
    try:
        assert source._wire_ranged
        assert source.values is None
        assert calls == {"whole": 0, "range": 0}
    finally:
        source.close()
