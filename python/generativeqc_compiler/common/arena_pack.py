"""Shared deterministic offline multi-strategy byte-offset arena packer.

Provides a single backend-neutral interval strip packer shared across all
compile-time interval allocators in the compiler:
:mod:`generativeqc_compiler.common.program_arena` (cross-call ProgramIR arenas),
:mod:`generativeqc_compiler.tensor.cuda_plan` (TensorIR GPU/CPU/WASM/WebGPU
arenas), :mod:`generativeqc_compiler.tensor.cpu` (CPU JIT arenas),
:mod:`generativeqc_compiler.tensor.cpu_resident_dynamic_emit` (static arenas),
and :mod:`generativeqc_compiler.tensor.cuda_resident_dynamic_emit` (per-node
shared-memory slot arenas).

Given immutable buffer live intervals ``[first_phase, last_phase]`` and aligned
byte sizes, :func:`pack_arena_intervals` evaluates both chronological best-fit
free-list packing and offline 2D strip-packing orderings (largest-first,
longest-lived-first, and size-then-birth), selecting the deterministic layout
with the strictly smallest peak arena footprint. Ties always break in favor of
chronological best-fit so already-optimal layouts remain unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

from .resources import checked_bytes

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping, Sequence

K = TypeVar("K", bound="Hashable")

# Cap extra O(N^2) offline orderings on very large graphs so compile time stays
# bounded while still running both chronological best-fit and largest-first.
_FULL_STRATEGY_LIMIT = 1500


@dataclass(frozen=True)
class ArenaInterval(Generic[K]):
    """One contiguous aligned byte requirement over inclusive phase range."""

    key: K
    aligned_bytes: int
    first_phase: int
    last_phase: int


@dataclass(frozen=True)
class ArenaPackResult(Generic[K]):
    """Deterministic packed byte offsets and total arena high-water mark."""

    offsets: dict[K, int]
    total_bytes: int
    strategy: str


def _align_up(size: int, alignment: int) -> int:
    if size == 0:
        return 0
    return checked_bytes(
        ((size + alignment - 1) // alignment) * alignment, "aligned bytes"
    )


def _pack_chronological_best_fit(
    intervals: Sequence[ArenaInterval[K]],
    *,
    alignment: int,
    base_offset: int,
) -> tuple[dict[K, int], int]:
    """Pack intervals chronologically using best-fit coalesced free blocks."""
    indexed = sorted(
        enumerate(intervals),
        key=lambda pair: (
            pair[1].first_phase,
            -pair[1].aligned_bytes,
            -pair[1].last_phase,
            pair[0],
        ),
    )
    placed_active: list[tuple[int, int, int]] = []
    free_blocks: list[list[int]] = []
    high_water = base_offset
    offsets: dict[K, int] = {}

    def _release_expired(current_phase: int) -> None:
        nonlocal placed_active, free_blocks
        still_live: list[tuple[int, int, int]] = []
        for off, sz, last in placed_active:
            if last < current_phase:
                free_blocks.append([off, sz])
            else:
                still_live.append((off, sz, last))
        placed_active = still_live
        if len(free_blocks) > 1:
            free_blocks.sort(key=lambda b: b[0])
            merged: list[list[int]] = [free_blocks[0]]
            for start, length in free_blocks[1:]:
                prev = merged[-1]
                if prev[0] + prev[1] == start:
                    prev[1] += length
                else:
                    merged.append([start, length])
            free_blocks = merged

    for _, item in indexed:
        need = item.aligned_bytes
        _release_expired(item.first_phase)
        if need == 0:
            offsets[item.key] = base_offset
            continue
        best_idx: int | None = None
        best_len: int | None = None
        for idx, (_start, length) in enumerate(free_blocks):
            if length >= need and (best_len is None or length < best_len):
                best_idx = idx
                best_len = length
        if best_idx is not None:
            start, length = free_blocks[best_idx]
            chosen = start
            if length > need:
                free_blocks[best_idx] = [start + need, length - need]
            else:
                free_blocks.pop(best_idx)
        elif (
            free_blocks
            and free_blocks[-1][0] + free_blocks[-1][1] == high_water
            and free_blocks[-1][0] % alignment == 0
        ):
            tail_start, _ = free_blocks.pop()
            chosen = tail_start
            high_water = checked_bytes(chosen + need, "arena high-water mark")
        else:
            chosen = _align_up(high_water, alignment)
            high_water = checked_bytes(chosen + need, "arena high-water mark")
        placed_active.append((chosen, need, item.last_phase))
        offsets[item.key] = chosen

    return offsets, high_water


def _pack_offline_ordered(
    ordered: Sequence[ArenaInterval[K]],
    *,
    alignment: int,
    base_offset: int,
    best_limit: int,
) -> tuple[dict[K, int], int] | None:
    """Place intervals in a fixed offline order at the lowest legal byte offset.

    Aborts early (returning ``None``) as soon as the partial high-water mark
    reaches or exceeds ``best_limit`` so hopeless orderings incur minimal work.
    """
    placed: list[tuple[int, int, int, int]] = []
    high_water = base_offset
    offsets: dict[K, int] = {}

    for item in ordered:
        need = item.aligned_bytes
        if need == 0:
            offsets[item.key] = base_offset
            continue
        first = item.first_phase
        last = item.last_phase
        occupied = [
            (off, off + sz)
            for off, sz, p_first, p_last in placed
            if not (p_last < first or last < p_first)
        ]
        if len(occupied) > 1:
            occupied.sort()
        candidate = base_offset
        for occ_start, occ_end in occupied:
            if candidate + need <= occ_start:
                break
            if candidate < occ_end:
                candidate = _align_up(occ_end, alignment)
        end_byte = checked_bytes(candidate + need, "arena high-water mark")
        if end_byte >= best_limit:
            return None
        placed.append((candidate, need, first, last))
        offsets[item.key] = candidate
        high_water = max(high_water, end_byte)

    return offsets, high_water


def pack_arena_intervals(
    intervals: Sequence[ArenaInterval[K]],
    *,
    alignment: int,
    base_offset: int = 0,
) -> ArenaPackResult[K]:
    """Pack lifetime intervals into aligned byte offsets minimizing peak bytes.

    Guarantees monotonic non-regression relative to chronological best-fit:
    chronological best-fit is always evaluated first and wins all ties.
    """
    if type(alignment) is not int or alignment <= 0 or (alignment & (alignment - 1)):
        raise ValueError(
            f"arena alignment must be a positive power of two, got {alignment!r}"
        )
    if type(base_offset) is not int or base_offset < 0 or base_offset % alignment != 0:
        raise ValueError(
            f"arena base_offset must be non-negative and aligned to {alignment}, "
            f"got {base_offset!r}"
        )
    checked_bytes(base_offset, "arena base offset")
    seen_keys: set[K] = set()
    for item in intervals:
        if item.key in seen_keys:
            raise ValueError(f"duplicate arena interval key: {item.key!r}")
        seen_keys.add(item.key)
        if item.aligned_bytes < 0 or (
            item.aligned_bytes > 0 and item.aligned_bytes % alignment != 0
        ):
            raise ValueError(
                f"interval {item.key!r} size {item.aligned_bytes} must be a "
                f"non-negative multiple of alignment {alignment}"
            )
        if item.last_phase < item.first_phase:
            raise ValueError(
                f"interval {item.key!r} has inverted phase range "
                f"[{item.first_phase}, {item.last_phase}]"
            )

    best_offsets, best_high = _pack_chronological_best_fit(
        intervals, alignment=alignment, base_offset=base_offset
    )
    best_strategy = "chronological_best_fit"

    nonempty = [item for item in intervals if item.aligned_bytes > 0]
    if len(nonempty) < 2:
        return ArenaPackResult(best_offsets, best_high, best_strategy)

    # Compute exact theoretical peak live bytes across all phase start points.
    # If chronological best-fit already achieves zero fragmentation, skip extra
    # offline passes immediately.
    phase_points = sorted({item.first_phase for item in nonempty})
    peak_phase = phase_points[0]
    peak_live = -1
    for phase in phase_points:
        live = sum(
            item.aligned_bytes
            for item in nonempty
            if item.first_phase <= phase <= item.last_phase
        )
        if live > peak_live:
            peak_live = live
            peak_phase = phase
    if best_high <= base_offset + peak_live:
        return ArenaPackResult(best_offsets, best_high, best_strategy)

    indexed = list(enumerate(intervals))
    strategies: list[tuple[str, list[ArenaInterval[K]]]] = [
        (
            "greedy_by_size",
            [
                item
                for _, item in sorted(
                    indexed,
                    key=lambda p: (
                        -p[1].aligned_bytes,
                        -(p[1].last_phase - p[1].first_phase),
                        p[1].first_phase,
                        p[0],
                    ),
                )
            ],
        ),
    ]
    if len(nonempty) <= _FULL_STRATEGY_LIMIT:
        strategies.extend(
            [
                (
                    "greedy_by_lifespan",
                    [
                        item
                        for _, item in sorted(
                            indexed,
                            key=lambda p: (
                                -(p[1].last_phase - p[1].first_phase),
                                -p[1].aligned_bytes,
                                p[1].first_phase,
                                p[0],
                            ),
                        )
                    ],
                ),
                (
                    "greedy_by_size_birth",
                    [
                        item
                        for _, item in sorted(
                            indexed,
                            key=lambda p: (
                                -p[1].aligned_bytes,
                                p[1].first_phase,
                                -(p[1].last_phase - p[1].first_phase),
                                p[0],
                            ),
                        )
                    ],
                ),
                (
                    "greedy_by_size_death",
                    [
                        item
                        for _, item in sorted(
                            indexed,
                            key=lambda p: (
                                -p[1].aligned_bytes,
                                -p[1].last_phase,
                                p[1].first_phase,
                                p[0],
                            ),
                        )
                    ],
                ),
                (
                    "greedy_by_peak_first",
                    [
                        item
                        for _, item in sorted(
                            indexed,
                            key=lambda p: (
                                0
                                if p[1].first_phase <= peak_phase <= p[1].last_phase
                                else 1,
                                -p[1].aligned_bytes,
                                -(p[1].last_phase - p[1].first_phase),
                                p[1].first_phase,
                                p[0],
                            ),
                        )
                    ],
                ),
            ]
        )

    for strategy_name, ordered in strategies:
        candidate = _pack_offline_ordered(
            ordered,
            alignment=alignment,
            base_offset=base_offset,
            best_limit=best_high,
        )
        if candidate is not None:
            cand_offsets, cand_high = candidate
            if cand_high < best_high:
                best_offsets = cand_offsets
                best_high = cand_high
                best_strategy = strategy_name
                if best_high <= base_offset + peak_live:
                    break

    return ArenaPackResult(best_offsets, best_high, best_strategy)


def verify_arena_pack(
    intervals: Sequence[ArenaInterval[K]],
    offsets: Mapping[K, int],
    *,
    alignment: int,
    base_offset: int = 0,
    total_bytes: int,
) -> None:
    """Independently verify alignment, bounds, and zero live-range overlap."""
    if total_bytes < base_offset:
        raise AssertionError(
            f"arena total_bytes {total_bytes} precedes base_offset {base_offset}"
        )
    live_regions: list[tuple[K, int, int, int, int]] = []
    for item in intervals:
        if item.key not in offsets:
            raise AssertionError(f"missing packed offset for interval {item.key!r}")
        off = offsets[item.key]
        if off < base_offset:
            raise AssertionError(
                f"interval {item.key!r} offset {off} precedes base_offset {base_offset}"
            )
        if off % alignment != 0:
            raise AssertionError(
                f"interval {item.key!r} offset {off} is not aligned to {alignment}"
            )
        end = off + item.aligned_bytes
        if end > total_bytes:
            raise AssertionError(
                f"interval {item.key!r} [{off}, {end}) exceeds total_bytes {total_bytes}"
            )
        if item.aligned_bytes == 0:
            continue
        live_regions.append((item.key, off, end, item.first_phase, item.last_phase))

    for i, (k1, s1, e1, f1, l1) in enumerate(live_regions):
        for k2, s2, e2, f2, l2 in live_regions[i + 1 :]:
            phases_overlap = not (l1 < f2 or l2 < f1)
            bytes_overlap = not (e1 <= s2 or e2 <= s1)
            if phases_overlap and bytes_overlap:
                raise AssertionError(
                    f"live intervals {k1!r} [{s1},{e1})@{f1}..{l1} and "
                    f"{k2!r} [{s2},{e2})@{f2}..{l2} overlap in arena"
                )
