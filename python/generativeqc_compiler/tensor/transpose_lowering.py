"""Shared backend-neutral transpose axis normalization and coalescing.

Drops degenerate size-1 axes and merges adjacent output axes whose surviving
source axes remain contiguous in row-major C-order storage. Backends reuse this
canonical form to detect identity copies (rank <= 1 or ascending permutation)
and 2D/3D batched shared-memory or cache-tiled transposes even when tensor
shapes contain unit dimensions (for example single-spin, single-auxiliary, or
broadcast-inserted rank-1 axes).
"""

from __future__ import annotations

from math import prod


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
