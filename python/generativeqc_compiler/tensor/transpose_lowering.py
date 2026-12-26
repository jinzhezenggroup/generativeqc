"""Shared backend-neutral transpose axis normalization and coalescing.

Provides both static-shape (:func:`coalesce_transpose`) and symbolic-extent
(:func:`coalesce_symbolic_transpose`) axis coalescing. Adjacent output axes
whose source axes remain contiguous in row-major C-order storage are merged
into a single block so backends can recognize identity copies, unlock 2D/3D
batched shared-memory or cache-tiled transposes, and cut integer divisions in
fallback index decoders.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

D = TypeVar("D")


def coalesce_transpose(
    shape: tuple[int, ...], axes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Drop size-1 axes and coalesce adjacent contiguous source-axis runs.

    Parameters
    ----------
    shape:
        Output tensor shape (``shape[k]`` is the extent of source axis
        ``axes[k]``).
    axes:
        Permutation mapping each output axis position to its source axis index.

    Returns
    -------
    tuple[tuple[int, ...], tuple[int, ...]]
        ``(coalesced_output_shape, coalesced_axes)`` preserving the exact
        row-major flat element permutation for C-contiguous source and target
        buffers. Empty shapes return ``((), ())``; tensors with any zero-extent
        axis return ``(shape, axes)`` unchanged; all-unit non-empty shapes
        collapse to ``((1,), (0,))``.
    """
    if not shape:
        return (), ()
    if 0 in shape:
        return tuple(shape), tuple(axes)

    # Filter out size-1 output axes: they have constant coordinate 0 and never
    # alter row-major offsets in either the source or the destination buffer.
    non_unit = [(dim, axis) for dim, axis in zip(shape, axes, strict=True) if dim != 1]
    if not non_unit:
        return (1,), (0,)

    # Re-rank surviving source axes densely in ascending source order so axes
    # separated only by dropped size-1 source dimensions become adjacent and
    # coalesce into a single contiguous block.
    sorted_src = sorted(axis for _, axis in non_unit)
    src_rank = {axis: rank for rank, axis in enumerate(sorted_src)}
    ranked = [(dim, src_rank[axis]) for dim, axis in non_unit]

    groups: list[list[tuple[int, int]]] = [[ranked[0]]]
    for item in ranked[1:]:
        if item[1] == groups[-1][-1][1] + 1:
            groups[-1].append(item)
        else:
            groups.append([item])

    src_order = sorted(range(len(groups)), key=lambda idx: groups[idx][0][1])
    rank_of = {g_idx: src_pos for src_pos, g_idx in enumerate(src_order)}
    out_dims = tuple(prod(dim for dim, _ in group) for group in groups)
    out_axes = tuple(rank_of[g_idx] for g_idx in range(len(groups)))
    return out_dims, out_axes


def coalesce_symbolic_transpose(
    out_dims: Sequence[D],
    axes: Sequence[int],
    *,
    combine: Callable[[Sequence[D]], D] | None = None,
    try_merge: Callable[[D, D], D | None] | None = None,
) -> tuple[list[D], list[int]]:
    """Coalesce maximal contiguous source-axis runs for symbolic dimensions.

    Adjacent output axes ``(k, k + 1)`` with ``axes[k + 1] == axes[k] + 1``
    stay contiguous in both source and destination row-major storage. Unlike
    :func:`coalesce_transpose`, symbolic dimensions are never dropped because
    an extent expression may vary at runtime.

    Provide exactly one of:

    - ``combine(run_dims)``: combines a maximal contiguous run of dimensions
      into a single symbolic product (used by string-expression emitters such
      as ``runtime_aot`` and ``native_dynamic_cuda``).
    - ``try_merge(acc_dim, next_dim)``: pairwise merger that returns ``None``
      when two adjacent dimensions cannot form a valid single symbolic extent
      (for example, merging two linear ``SymDim`` symbols in
      ``cpu_resident_dynamic_emit``).
    """
    if (combine is None) == (try_merge is None):
        raise ValueError("provide exactly one of 'combine' or 'try_merge'")
    if len(out_dims) != len(axes):
        raise ValueError(
            f"out_dims length ({len(out_dims)}) must match axes length ({len(axes)})"
        )
    rank = len(axes)
    if rank == 0:
        return [], []

    if try_merge is not None:
        merged_runs: list[tuple[int, int, D]] = [(axes[0], axes[0], out_dims[0])]
        for out_axis in range(1, rank):
            src_axis = axes[out_axis]
            start_axis, last_axis, acc_dim = merged_runs[-1]
            merged = (
                try_merge(acc_dim, out_dims[out_axis])
                if src_axis == last_axis + 1
                else None
            )
            if merged is not None:
                merged_runs[-1] = (start_axis, src_axis, merged)
            else:
                merged_runs.append((src_axis, src_axis, out_dims[out_axis]))
        sorted_starts = sorted(start for start, _, _ in merged_runs)
        src_rank_of = {start: idx for idx, start in enumerate(sorted_starts)}
        group_dims = [dim for _, _, dim in merged_runs]
        perm = [src_rank_of[start] for start, _, _ in merged_runs]
        return group_dims, perm

    assert combine is not None
    runs: list[tuple[int, list[D]]] = []
    cur_src_start = axes[0]
    cur_src_last = axes[0]
    cur_dims: list[D] = [out_dims[0]]
    for out_axis in range(1, rank):
        src_axis = axes[out_axis]
        if src_axis == cur_src_last + 1:
            cur_src_last = src_axis
            cur_dims.append(out_dims[out_axis])
        else:
            runs.append((cur_src_start, cur_dims))
            cur_src_start = src_axis
            cur_src_last = src_axis
            cur_dims = [out_dims[out_axis]]
    runs.append((cur_src_start, cur_dims))
    sorted_starts = sorted(start for start, _ in runs)
    src_rank_of = {start: idx for idx, start in enumerate(sorted_starts)}
    group_dims = [combine(dims) for _, dims in runs]
    perm = [src_rank_of[start] for start, _ in runs]
    return group_dims, perm
