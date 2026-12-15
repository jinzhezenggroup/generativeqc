"""First-class ragged and block-sparse domain descriptors for TensorIR.

Quantum chemistry workloads frequently operate over runtime-determined
irregular domains:

- **Ragged CSR domains** (:class:`RaggedAxisSpec`): variable-size DLPNO /
  Smooth-PNO pair domains, variable-length grid-block batches, and
  variable-degree sparse neighbor lists.
- **Block-sparse / screened pair domains** (:class:`BlockSparseSpec`):
  AO-grid active basis blocks, Schwarz-screened DF shell-pair domains, and
  block-sparse density/Fock/amplitude tiles.

This module owns purely data-only, content-addressed domain descriptors and
canonical adapters from existing compiler layouts without importing runtime
libraries or probing hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.common.resources import checked_bytes

if TYPE_CHECKING:
    from collections.abc import Sequence


class _AoGridBlockLike(Protocol):
    """Structural protocol matching ``dft.indexed_layout.AoGridBlockLayout`` without upward imports."""

    @property
    def nao(self) -> int: ...

    @property
    def nactive(self) -> int: ...

    @property
    def npoint(self) -> int: ...

    @property
    def basis_identity(self) -> str: ...


def _nonempty_str(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True)
class RaggedAxisSpec:
    """Immutable descriptor of a CSR-partitioned ragged TensorIR axis.

    A ragged axis packs ``total_elements`` active elements across
    ``segment_count`` contiguous half-open segments specified at runtime by a
    monotonic ``int64`` offsets tensor of length ``segment_count + 1``.
    """

    name: str
    segment_count: int
    total_elements: int
    max_segment_extent: int
    min_segment_extent: int = 0
    element_space_kind: str = "orbital"
    segment_space_kind: str = "orbital"
    provenance: str = "generic_ragged"

    def __post_init__(self) -> None:
        _nonempty_str(self.name, "ragged axis name")
        _nonempty_str(self.element_space_kind, "element_space_kind")
        _nonempty_str(self.segment_space_kind, "segment_space_kind")
        _nonempty_str(self.provenance, "provenance")
        for field_name in (
            "segment_count",
            "total_elements",
            "max_segment_extent",
            "min_segment_extent",
        ):
            checked_bytes(getattr(self, field_name), field_name)
        if self.min_segment_extent > self.max_segment_extent:
            raise ValueError("min_segment_extent cannot exceed max_segment_extent")
        if self.segment_count == 0 and self.total_elements != 0:
            raise ValueError("zero-segment ragged axis cannot hold positive elements")
        if self.segment_count > 0:
            if self.total_elements > self.segment_count * self.max_segment_extent:
                raise ValueError(
                    "total_elements exceeds segment_count * max_segment_extent"
                )
            if self.total_elements < self.segment_count * self.min_segment_extent:
                raise ValueError(
                    "total_elements is below segment_count * min_segment_extent"
                )

    @property
    def offsets_length(self) -> int:
        """Length of the runtime CSR ``int64`` offsets control tensor."""
        return self.segment_count + 1

    @property
    def average_segment_extent(self) -> float:
        return (
            float(self.total_elements) / float(self.segment_count)
            if self.segment_count > 0
            else 0.0
        )

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "schema": "generativeqc.tensor.ragged-axis-spec.v1",
                **asdict(self),
            }
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": "generativeqc.tensor.ragged-axis-spec.v1",
            "identity": self.identity,
            "offsets_length": self.offsets_length,
            **asdict(self),
        }


@dataclass(frozen=True)
class BlockSparseSpec:
    """Immutable descriptor of a 2D block-sparse or screened pair domain."""

    name: str
    row_blocks: int
    col_blocks: int
    active_blocks: int
    block_row_extent: int = 1
    block_col_extent: int = 1
    symmetric: bool = False
    provenance: str = "generic_block_sparse"

    def __post_init__(self) -> None:
        _nonempty_str(self.name, "block-sparse name")
        _nonempty_str(self.provenance, "provenance")
        for field_name in (
            "row_blocks",
            "col_blocks",
            "active_blocks",
            "block_row_extent",
            "block_col_extent",
        ):
            checked_bytes(getattr(self, field_name), field_name)
        if type(self.symmetric) is not bool:
            raise TypeError("symmetric must be a bool")
        if self.block_row_extent == 0 or self.block_col_extent == 0:
            raise ValueError("block extents must be positive")
        if self.symmetric and (
            self.row_blocks != self.col_blocks
            or self.block_row_extent != self.block_col_extent
        ):
            raise ValueError("symmetric block-sparse domain requires square blocks")
        max_blocks = (
            (self.row_blocks * (self.row_blocks + 1)) // 2
            if self.symmetric
            else self.row_blocks * self.col_blocks
        )
        if self.active_blocks > max_blocks:
            raise ValueError(
                f"active_blocks ({self.active_blocks}) exceeds domain capacity ({max_blocks})"
            )

    @property
    def active_elements(self) -> int:
        return checked_bytes(
            self.active_blocks * self.block_row_extent * self.block_col_extent,
            "active elements",
        )

    @property
    def dense_elements(self) -> int:
        total_blocks = (
            (self.row_blocks * (self.row_blocks + 1)) // 2
            if self.symmetric
            else self.row_blocks * self.col_blocks
        )
        return checked_bytes(
            total_blocks * self.block_row_extent * self.block_col_extent,
            "dense elements",
        )

    @property
    def density(self) -> float:
        dense = self.dense_elements
        return float(self.active_elements) / float(dense) if dense > 0 else 0.0

    @property
    def identity(self) -> str:
        return canonical_hash(
            {
                "schema": "generativeqc.tensor.block-sparse-spec.v1",
                **asdict(self),
            }
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": "generativeqc.tensor.block-sparse-spec.v1",
            "identity": self.identity,
            "active_elements": self.active_elements,
            "dense_elements": self.dense_elements,
            "density": self.density,
            **asdict(self),
        }


def csr_offsets_from_sorted_groups(
    group_ids: Sequence[int], num_groups: int
) -> tuple[int, ...]:
    """Build validated CSR offsets of length ``num_groups + 1`` from non-decreasing group IDs."""
    checked_bytes(num_groups, "num_groups")
    offsets = [0] * (num_groups + 1)
    prev = -1
    for gid in group_ids:
        if type(gid) is not int or not (0 <= gid < num_groups):
            raise ValueError(f"group id {gid!r} out of range [0, {num_groups})")
        if gid < prev:
            raise ValueError("group_ids must be sorted in non-decreasing order")
        offsets[gid + 1] += 1
        prev = gid
    running = 0
    for idx in range(num_groups + 1):
        running += offsets[idx]
        offsets[idx] = running
    return tuple(offsets)


def ragged_axis_from_segment_sizes(
    name: str,
    sizes: Sequence[int],
    *,
    element_space_kind: str = "orbital",
    segment_space_kind: str = "orbital",
    provenance: str = "dlpno_pair_domain",
) -> tuple[RaggedAxisSpec, tuple[int, ...]]:
    """Construct a :class:`RaggedAxisSpec` and CSR offsets tuple from per-segment lengths.

    Directly bridges variable-size DLPNO / Smooth-PNO pair domains and ragged
    grid batches into TensorIR runtime-segment primitives.
    """
    checked = [checked_bytes(sz, "segment size") for sz in sizes]
    offsets = [0]
    running = 0
    for sz in checked:
        running += sz
        offsets.append(running)
    spec = RaggedAxisSpec(
        name=name,
        segment_count=len(checked),
        total_elements=running,
        max_segment_extent=max(checked, default=0),
        min_segment_extent=min(checked, default=0),
        element_space_kind=element_space_kind,
        segment_space_kind=segment_space_kind,
        provenance=provenance,
    )
    return spec, tuple(offsets)


def block_sparse_from_ao_grid_layout(
    layout: _AoGridBlockLike, *, name: str = "ao_grid_block"
) -> BlockSparseSpec:
    """Adapt an existing DFT :class:`AoGridBlockLayout` into a canonical :class:`BlockSparseSpec`."""
    return BlockSparseSpec(
        name=name,
        row_blocks=layout.npoint,
        col_blocks=layout.nao,
        active_blocks=layout.npoint * layout.nactive,
        block_row_extent=1,
        block_col_extent=1,
        symmetric=False,
        provenance=f"dft_ao_grid:{layout.basis_identity}",
    )


def block_sparse_from_screened_pairs(
    name: str,
    n_shells: int,
    active_pairs: Sequence[tuple[int, int]],
    *,
    block_extent: int = 1,
    symmetric: bool = True,
    provenance: str = "screened_shell_pairs",
) -> BlockSparseSpec:
    """Adapt Schwarz/distance-screened shell pairs into a canonical :class:`BlockSparseSpec`."""
    checked_bytes(n_shells, "n_shells")
    seen: set[tuple[int, int]] = set()
    for p, q in active_pairs:
        if type(p) is not int or type(q) is not int:
            raise TypeError("screened pair indices must be integers")
        if not (0 <= p < n_shells and 0 <= q < n_shells):
            raise ValueError(f"screened pair ({p}, {q}) out of range [0, {n_shells})")
        pair = (min(p, q), max(p, q)) if symmetric else (p, q)
        if pair in seen:
            raise ValueError(f"duplicate screened pair {pair}")
        seen.add(pair)
    return BlockSparseSpec(
        name=name,
        row_blocks=n_shells,
        col_blocks=n_shells,
        active_blocks=len(seen),
        block_row_extent=block_extent,
        block_col_extent=block_extent,
        symmetric=symmetric,
        provenance=provenance,
    )
