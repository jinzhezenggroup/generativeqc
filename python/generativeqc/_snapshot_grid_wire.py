"""Bounded, token-checked access to native stationary quadrature wires."""

from __future__ import annotations

import hashlib
import operator
import typing
import weakref

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft.grid import ExplicitGrid

_CHUNK_VALUES = 1 << 17


class NativeSnapshotVector:
    """Expose one snapshot wire vector with lazy contiguous range reads."""

    __slots__ = ("_count", "_offset", "_region", "_source_ref")

    def __init__(
        self, source: typing.Any, *, region: int, offset: int, count: int
    ) -> None:
        self._source_ref = weakref.ref(source)
        self._region, self._offset, self._count = region, offset, count

    def __len__(self) -> int:
        return self._count

    def _read(self, begin: int, end: int) -> np.ndarray:
        source = self._source_ref()
        if source is None:
            raise RuntimeError("native grid snapshot owner has been released")
        return immutable(
            source._copy_snapshot_range(self._region, self._offset + begin, end - begin)
        )

    def __getitem__(self, selection: typing.Any) -> typing.Any:
        if isinstance(selection, slice):
            begin, end, step = selection.indices(self._count)
            if not range(begin, end, step):
                return immutable(np.empty(0, dtype=np.float64))
            if step == 1:
                return self._read(begin, end)
            return self._read(0, self._count)[selection]
        index = operator.index(selection)
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError("native snapshot vector index out of range")
        return float(self._read(index, index + 1)[0])

    def __array__(
        self, dtype: typing.Any = None, copy: bool | None = None
    ) -> np.ndarray:
        if copy is False:
            raise ValueError(
                "native snapshot vector cannot be converted without a copy"
            )
        values = self._read(0, self._count)
        if dtype is not None and np.dtype(dtype) != values.dtype:
            values = values.astype(dtype)
        if copy:
            values = values.copy()
        return values


class NativeSnapshotGrid:
    """Authenticate one native grid without retaining its point-sized arrays.

    Construction streams exact FP64 point/weight and int32 owner bytes through
    the v2 ExplicitGrid content hash. Full arrays are fetched only if a Python
    compatibility leaf actually asks for them. The source remains an owning
    native snapshot and every range read rechecks its live token.
    """

    __slots__ = (
        "_cache",
        "_cache_work",
        "_explicit",
        "_natom",
        "_owner",
        "_owner_offset",
        "_point_offset",
        "_region",
        "_source_ref",
        "_weight_offset",
        "content_digest",
        "identity",
        "identity_version",
        "point_count",
        "provenance",
        "transfer_receipt",
    )

    def __init__(
        self,
        source: typing.Any,
        *,
        region: int,
        point_offset: int,
        weight_offset: int,
        owner_offset: int,
        point_count: int,
        atom_count: int,
        provenance: dict[str, object],
        owner: int,
        cache: typing.Any = None,
        cache_work: dict[str, typing.Any] | None = None,
        reference: ExplicitGrid | None = None,
    ) -> None:
        if type(point_count) is not int or point_count < 0:
            raise ValueError("native snapshot grid point count must be nonnegative")
        if type(atom_count) is not int or atom_count < 1:
            raise ValueError("native snapshot grid atom count must be positive")
        self._source_ref = weakref.ref(source)
        self._region = region
        self._point_offset = point_offset
        self._weight_offset = weight_offset
        self._owner_offset = owner_offset
        self.point_count = point_count
        self._natom = atom_count
        self.provenance = dict(provenance)
        self.identity_version = 2
        self._owner = owner
        self._cache = cache
        self._cache_work = cache_work
        self._explicit = None
        typed_metadata = {
            "schema": "generativeqc.explicit-grid",
            "version": self.identity_version,
            "points": {"shape": (point_count, 3), "dtype": "<f8", "unit": "bohr"},
            "weights": {
                "shape": (point_count,),
                "dtype": "<f8",
                "unit": "bohr^3",
            },
            "owners": {"shape": (point_count,), "dtype": "<i4"},
            "order": "C",
            "provenance": self.provenance,
        }
        identity = hashlib.sha256(canonical_hash(typed_metadata).encode("ascii"))
        content = hashlib.sha256()

        def ingest(
            chunks: typing.Iterable[np.ndarray], dtype: str, expected: typing.Any
        ) -> None:
            offset = 0
            for chunk in chunks:
                end = offset + len(chunk)
                if expected is not None and not np.array_equal(
                    chunk, expected[offset:end]
                ):
                    raise ValueError("native stationary grid source mismatch")
                encoded = memoryview(chunk.astype(dtype, copy=False)).cast("B")
                identity.update(encoded)
                content.update(encoded)
                offset = end

        if reference is not None and (
            reference.points.shape != (point_count, 3)
            or reference.weights.shape != (point_count,)
            or len(reference.owners) != point_count
        ):
            raise ValueError("native stationary grid source mismatch")
        # The immutable caller grid can be validated during the mandatory wire
        # sweep. Compare values (including signed-zero equivalence) without a
        # second scan, parceling, or constructing another full ExplicitGrid.
        ingest(
            self._point_chunks(),
            "<f8",
            None if reference is None else reference.points.ravel(),
        )
        ingest(
            self._weight_chunks(),
            "<f8",
            None if reference is None else reference.weights,
        )
        ingest(
            self.iter_owner_chunks(),
            "<i4",
            None if reference is None else reference.owners,
        )
        self.identity = identity.hexdigest()
        self.content_digest = content.hexdigest()
        self.transfer_receipt = {
            "digest_transfer_bytes": point_count * 5 * 8,
            "materialization_transfer_bytes": 0,
            "materialized": False,
            "content_digest": self.content_digest,
        }

    def __len__(self) -> int:
        return self.point_count

    @property
    def materialized(self) -> bool:
        """Whether a Python ExplicitGrid has been created for this wire."""
        return self._explicit is not None

    def _read(self, offset: int, count: int) -> np.ndarray:
        source = self._source_ref()
        if source is None:
            raise RuntimeError("native grid snapshot owner has been released")
        return source._copy_snapshot_range(self._region, offset, count)

    def _point_chunks(self) -> typing.Iterator[np.ndarray]:
        total = 3 * self.point_count
        for begin in range(0, total, _CHUNK_VALUES):
            end = min(begin + _CHUNK_VALUES, total)
            values = self._read(self._point_offset + begin, end - begin)
            points = (
                values.reshape(-1, 3) if begin % 3 == 0 and end % 3 == 0 else values
            )
            if not np.isfinite(points).all():
                raise ValueError("native snapshot grid has nonfinite points")
            yield values

    def _weight_chunks(self) -> typing.Iterator[np.ndarray]:
        for begin in range(0, self.point_count, _CHUNK_VALUES):
            end = min(begin + _CHUNK_VALUES, self.point_count)
            values = self._read(self._weight_offset + begin, end - begin)
            if not np.isfinite(values).all():
                raise ValueError("native snapshot grid has nonfinite weights")
            yield values

    def iter_owner_chunks(self) -> typing.Iterator[np.ndarray]:
        """Yield validated int32 owners without retaining a complete owner list."""
        for begin in range(0, self.point_count, _CHUNK_VALUES):
            end = min(begin + _CHUNK_VALUES, self.point_count)
            values = self._read(self._owner_offset + begin, end - begin)
            if (
                not np.isfinite(values).all()
                or np.any(values != np.floor(values))
                or np.any(values < 0)
                or np.any(values >= self._natom)
            ):
                raise ValueError("native snapshot grid has invalid atom owners")
            yield values.astype(np.int32)

    def _read_all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = self._read(self._point_offset, 3 * self.point_count).reshape(
            self.point_count, 3
        )
        weights = self._read(self._weight_offset, self.point_count)
        owners = self._read(self._owner_offset, self.point_count)
        if (
            not np.isfinite(points).all()
            or not np.isfinite(weights).all()
            or not np.isfinite(owners).all()
            or np.any(owners != np.floor(owners))
            or np.any(owners < 0)
            or np.any(owners >= self._natom)
        ):
            raise ValueError("native snapshot grid contents changed after digest")
        return points, weights, owners.astype(np.int32)

    def materialize(self) -> ExplicitGrid:
        """Build and verify the compatibility grid on the first real fallback."""
        if self._explicit is not None:
            return self._explicit
        points, weights, owners = self._read_all()
        candidate = ExplicitGrid(
            points,
            weights,
            tuple(map(int, owners)),
            self.provenance,
            identity_version=self.identity_version,
        )
        if candidate.identity != self.identity:
            raise ValueError(
                "native snapshot grid digest changed before materialization"
            )
        if self._cache is None:
            resolved, reused = candidate, False
        else:
            resolved, reused = self._cache.resolve(
                points, weights, owners, owner=self._owner
            )
        if resolved.identity != self.identity:
            raise ValueError(
                "snapshot grid cache returned a different content identity"
            )
        self._explicit = resolved
        self.transfer_receipt["materialized"] = True
        self.transfer_receipt["materialization_transfer_bytes"] = (
            self.point_count * 5 * 8
        )
        if self._cache_work is not None:
            self._cache_work["full_grid_materialized"] = True
            self._cache_work["exact_grid_reused"] = reused
            self._cache_work["retained_bytes"] = (
                0 if self._cache is None else self._cache.retained_bytes
            )
        return resolved

    @property
    def points(self) -> np.ndarray:
        return self.materialize().points

    @property
    def weights(self) -> np.ndarray:
        return self.materialize().weights

    @property
    def owners(self) -> tuple[int, ...]:
        return self.materialize().owners


def native_grid_atomic_weights(
    source: typing.Any, *, region: int, offset: int, count: int
) -> NativeSnapshotVector:
    """Create a lazy measure vector corresponding to one native grid wire."""
    return NativeSnapshotVector(source, region=region, offset=offset, count=count)


def snapshot_grid_point_count(grid: typing.Any) -> int:
    """Query grid cardinality without materializing the ranged quadrature."""
    count = getattr(grid, "point_count", None)
    return count if isinstance(count, int) else len(grid.points)
