"""Executable cross-call static byte-offset Arena allocator for ProgramIR.

``ProgramStoragePlan`` (:mod:`generativeqc_compiler.common.program_storage`)
validates physical alias, memory-effect, and same-call donation facts over an
immutable :class:`~generativeqc_compiler.common.program.ProgramIR`.  This
module lifts those facts into a concrete, verified static byte-offset Arena
layout per memory space so native CPU/CUDA runtimes can issue ONE static arena
allocation per space instead of per-buffer allocations.

Design invariants:
- Fail-closed on ``blocked_spaces`` (spaces containing ``MemoryEffect.OPAQUE``
  calls or ``AliasKind.UNKNOWN`` borrowed aliases cannot be safely packed into
  a shared compiler-owned arena).
- Inputs are always external.  Outputs are external by default
  (``include_outputs=False``) so disjoint public output ownership is preserved;
  internal sub-programs may opt into ``include_outputs=True``.
- Legal ``CallDonationBinding`` edges share the exact donor byte offset when
  ``recipient.bytes <= donor.bytes`` and the donor's lifetime ends at the
  donating call.
- Every allocation offset is aligned to a power-of-two per-space alignment
  (default: 256 B on CUDA ``device`` / ``pinned``, 64 B on ``host``).
- :func:`verify_program_arena` independently checks alignment, bounds, zero
  live-range overlap, alias consistency, and donation validity.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .program_storage import ProgramStoragePlan
from .provenance import canonical_hash
from .resources import checked_bytes
from .storage import AliasKind, StorageAnalysis

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_SPACE_ALIGNMENTS: Mapping[str, int] = MappingProxyType(
    {
        "device": 256,
        "pinned": 256,
        "pageable": 64,
        "host": 64,
    }
)


def _default_alignment_for_space(space: str, align_map: Mapping[str, int]) -> int:
    if space in align_map:
        return align_map[space]
    if space.startswith("device:"):
        return align_map.get("device", 256)
    return 64


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


def _check_alignment(value: int, space: str) -> int:
    if type(value) is not int or value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(
            f"arena alignment for space {space!r} must be a positive power of two, got {value!r}"
        )
    return value


def _align_up(size: int, alignment: int) -> int:
    if size == 0:
        return 0
    return checked_bytes(
        ((size + alignment - 1) // alignment) * alignment, "aligned bytes"
    )


@dataclass(frozen=True)
class ArenaAllocation:
    """One buffer's concrete byte placement inside a per-space static arena."""

    buffer: str
    space: str
    offset_bytes: int
    size_bytes: int
    aligned_bytes: int
    alignment_bytes: int
    first_phase: int
    last_phase: int
    alias_of: str | None = None
    donated_from: str | None = None


@dataclass(frozen=True)
class SpaceArenaLayout:
    """Concrete static byte arena for one memory space (e.g. ``host`` or ``device``)."""

    space: str
    total_bytes: int
    naive_bytes: int
    alignment_bytes: int
    allocations: tuple[ArenaAllocation, ...]

    @property
    def saved_bytes(self) -> int:
        return self.naive_bytes - self.total_bytes

    def offset_of(self, buffer: str) -> int:
        for item in self.allocations:
            if item.buffer == buffer:
                return item.offset_bytes
        raise KeyError(f"buffer {buffer!r} not allocated in space {self.space!r}")


@dataclass(frozen=True)
class ProgramArenaPlan:
    """Complete verified cross-call static arena plan for one ProgramStoragePlan."""

    program_identity: str
    storage_plan_identity: str
    include_outputs: bool
    spaces: tuple[SpaceArenaLayout, ...]
    external_buffers: tuple[str, ...]
    identity: str

    def space_layout(self, space: str) -> SpaceArenaLayout:
        for item in self.spaces:
            if item.space == space:
                return item
        raise KeyError(f"unknown arena space {space!r}")

    def total_bytes_by_space(self) -> dict[str, int]:
        return {item.space: item.total_bytes for item in self.spaces}

    def naive_bytes_by_space(self) -> dict[str, int]:
        return {item.space: item.naive_bytes for item in self.spaces}

    def allocation_of(self, buffer: str) -> ArenaAllocation:
        for layout in self.spaces:
            for item in layout.allocations:
                if item.buffer == buffer:
                    return item
        raise KeyError(f"buffer {buffer!r} is not arena-allocated")

    def to_payload(self) -> dict[str, Any]:
        return json.loads(
            json.dumps(
                {
                    "schema": "generativeqc.compiler.program-arena.v1",
                    "program_identity": self.program_identity,
                    "storage_plan_identity": self.storage_plan_identity,
                    "include_outputs": self.include_outputs,
                    "identity": self.identity,
                    "external_buffers": list(self.external_buffers),
                    "spaces": [
                        {
                            "space": layout.space,
                            "total_bytes": layout.total_bytes,
                            "naive_bytes": layout.naive_bytes,
                            "saved_bytes": layout.saved_bytes,
                            "alignment_bytes": layout.alignment_bytes,
                            "allocations": [
                                asdict(alloc) for alloc in layout.allocations
                            ],
                        }
                        for layout in self.spaces
                    ],
                }
            )
        )


def _pack_space_arena(
    space: str,
    owned_buffers: list[tuple[str, int, int, int]],
    views: list[tuple[str, str, int, int, int]],
    donation_chain: Mapping[str, str],
    alignment: int,
) -> SpaceArenaLayout:
    """Pack disjoint buffer live intervals into a single aligned byte arena.

    Uses deterministic first-fit free-interval coalescing ordered by
    ``(first_phase, -aligned_size, name)`` and chains legal same-call donations
    onto their donor's exact byte offset when capacity permits.
    """
    # Map each buffer to its live interval [first_phase, last_phase] and size.
    by_name = {
        name: (size, _align_up(size, alignment), first, last)
        for name, size, first, last in owned_buffers
    }
    # Build connected donation chains: root_donor -> [root, r1, r2, ...].
    donated_to: dict[str, str] = {}
    for recipient, donor in donation_chain.items():
        if recipient in by_name and donor in by_name:
            rec_sz, _, rec_first, _ = by_name[recipient]
            don_sz, _, _, don_last = by_name[donor]
            # Donation is legal when donor dies at the donating call (don_last <= rec_first)
            # and recipient fits within donor's allocated region.
            if rec_sz <= don_sz and don_last <= rec_first:
                donated_to[donor] = recipient

    chain_members: dict[str, list[str]] = {}
    non_roots: set[str] = set(donated_to.values())
    for name, _, _, _ in owned_buffers:
        if name in non_roots:
            continue
        chain = [name]
        cur = name
        while cur in donated_to:
            nxt = donated_to[cur]
            chain.append(nxt)
            cur = nxt
        chain_members[name] = chain

    # Each chain occupies one contiguous byte region spanning
    # [min(first_phase), max(last_phase)] with size max(aligned_bytes).
    # Order ties at the same birth phase by descending size and descending
    # last_phase so longer-lived buffers settle near offset 0 while shorter-
    # lived buffers sit near the tail and can coalesce/extend cleanly on death.
    chain_specs: list[tuple[int, int, int, str, list[str]]] = []
    for root, members in chain_members.items():
        c_first = min(by_name[m][2] for m in members)
        c_last = max(by_name[m][3] for m in members)
        c_aligned = max(by_name[m][1] for m in members)
        chain_specs.append((c_first, -c_aligned, -c_last, root, members))
    chain_specs.sort()

    # Active placed regions: list of (offset, aligned_size, last_phase)
    placed_active: list[tuple[int, int, int]] = []
    # Free byte intervals: sorted list of [start, length]
    free_blocks: list[list[int]] = []
    high_water = 0
    offsets: dict[str, int] = {}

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

    for c_first, neg_aligned, neg_last, _root, members in chain_specs:
        need = -neg_aligned
        c_last = -neg_last
        _release_expired(c_first)
        chosen: int | None = None
        if need == 0:
            chosen = 0
        else:
            # Best-fit among coalesced free intervals to minimize fragmentation.
            best_idx: int | None = None
            best_len: int | None = None
            for idx, (start, length) in enumerate(free_blocks):
                if length >= need and (best_len is None or length < best_len):
                    best_idx = idx
                    best_len = length
            if best_idx is not None:
                start, length = free_blocks[best_idx]
                chosen = start
                if length > need:
                    # Update the split remainder in-place to keep free_blocks
                    # sorted and coalesced without re-sorting.
                    free_blocks[best_idx] = [start + need, length - need]
                else:
                    free_blocks.pop(best_idx)
            elif (
                free_blocks
                and free_blocks[-1][0] + free_blocks[-1][1] == high_water
                and free_blocks[-1][0] % alignment == 0
            ):
                # Extend the coalesced trailing free block at the end of the
                # arena rather than bumping high_water by the full `need`.
                tail_start, _ = free_blocks.pop()
                chosen = tail_start
                high_water = checked_bytes(chosen + need, "arena high-water mark")
            else:
                chosen = _align_up(high_water, alignment)
                high_water = checked_bytes(chosen + need, "arena high-water mark")
        assert chosen is not None
        if need > 0:
            placed_active.append((chosen, need, c_last))
        for m in members:
            offsets[m] = chosen

    allocations: list[ArenaAllocation] = []
    reverse_donated = {rec: don for don, rec in donated_to.items()}
    for name, size, first, last in sorted(owned_buffers, key=lambda r: (r[2], r[0])):
        allocations.append(
            ArenaAllocation(
                buffer=name,
                space=space,
                offset_bytes=offsets[name],
                size_bytes=size,
                aligned_bytes=_align_up(size, alignment),
                alignment_bytes=alignment,
                first_phase=first,
                last_phase=last,
                alias_of=None,
                donated_from=reverse_donated.get(name),
            )
        )
    for name, root_owner, size, first, last in sorted(
        views, key=lambda r: (r[3], r[0])
    ):
        if root_owner not in offsets:
            continue
        allocations.append(
            ArenaAllocation(
                buffer=name,
                space=space,
                offset_bytes=offsets[root_owner],
                size_bytes=size,
                aligned_bytes=_align_up(size, alignment),
                alignment_bytes=alignment,
                first_phase=first,
                last_phase=last,
                alias_of=root_owner,
                donated_from=None,
            )
        )

    naive_bytes = checked_bytes(
        sum(_align_up(size, alignment) for _, size, _, _ in owned_buffers),
        "naive aligned arena bytes",
    )
    return SpaceArenaLayout(
        space=space,
        total_bytes=_align_up(high_water, alignment),
        naive_bytes=naive_bytes,
        alignment_bytes=alignment,
        allocations=tuple(allocations),
    )


def plan_program_arena(
    storage_plan: ProgramStoragePlan,
    *,
    alignments: Mapping[str, int] | None = None,
    include_outputs: bool = False,
) -> ProgramArenaPlan:
    """Plan a verified, executable cross-call static byte arena for a ProgramStoragePlan."""
    if not isinstance(storage_plan, ProgramStoragePlan):
        raise TypeError("plan_program_arena requires a ProgramStoragePlan")
    if type(include_outputs) is not bool:
        raise TypeError("include_outputs must be bool")

    align_map = dict(DEFAULT_SPACE_ALIGNMENTS)
    if alignments is not None:
        for space, value in alignments.items():
            align_map[space] = _check_alignment(value, space)

    analysis: StorageAnalysis = storage_plan.storage_analysis()
    if analysis.blocked_spaces:
        blocked = ", ".join(analysis.blocked_spaces)
        raise ValueError(
            f"cannot plan static arena for blocked memory space(s) with opaque effects or unknown aliases: {blocked}"
        )

    program = storage_plan.program
    alias_map = {item.buffer: item for item in storage_plan.aliases}
    inputs = set(program.inputs)
    outputs = set(program.outputs)

    def _root_owner(name: str) -> str:
        cur = name
        while cur in alias_map and alias_map[cur].alias is AliasKind.VIEW:
            owner = alias_map[cur].alias_of
            assert owner is not None
            cur = owner
        return cur

    range_by_owner = {item.owner: item for item in analysis.ranges}
    # Map legal same-call donations recipient -> donor
    donation_by_recipient: dict[str, str] = {
        str(rec): str(donor) for _call, donor, rec in analysis.donations
    }

    owned_by_space: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
    views_by_space: dict[str, list[tuple[str, str, int, int, int]]] = defaultdict(list)
    external_buffers: list[str] = []

    for buf in program.buffers:
        name = buf.name
        is_view = name in alias_map and alias_map[name].alias is AliasKind.VIEW
        root = _root_owner(name)
        is_external = (root in inputs) or (not include_outputs and root in outputs)
        if is_external:
            external_buffers.append(name)
            continue
        live_range = range_by_owner.get(root)
        if live_range is None:
            external_buffers.append(name)
            continue
        if is_view:
            views_by_space[buf.space].append(
                (name, root, buf.bytes, live_range.first_phase, live_range.last_phase)
            )
        else:
            owned_by_space[buf.space].append(
                (name, buf.bytes, live_range.first_phase, live_range.last_phase)
            )

    layouts: list[SpaceArenaLayout] = []
    for space in sorted(owned_by_space):
        alignment = _check_alignment(
            _default_alignment_for_space(space, align_map), space
        )
        layouts.append(
            _pack_space_arena(
                space,
                owned_by_space[space],
                views_by_space.get(space, []),
                donation_by_recipient,
                alignment,
            )
        )

    plan_payload = {
        "schema": "generativeqc.compiler.program-arena.v1",
        "program_identity": program.identity,
        "storage_plan_identity": storage_plan.identity,
        "include_outputs": include_outputs,
        "external_buffers": sorted(external_buffers),
        "spaces": [
            {
                "space": layout.space,
                "total_bytes": layout.total_bytes,
                "alignment_bytes": layout.alignment_bytes,
                "allocations": [
                    (
                        a.buffer,
                        a.offset_bytes,
                        a.size_bytes,
                        a.alias_of,
                        a.donated_from,
                    )
                    for a in layout.allocations
                ],
            }
            for layout in layouts
        ],
    }
    plan = ProgramArenaPlan(
        program_identity=program.identity,
        storage_plan_identity=storage_plan.identity,
        include_outputs=include_outputs,
        spaces=tuple(layouts),
        external_buffers=tuple(sorted(external_buffers)),
        identity=canonical_hash(plan_payload),
    )
    verify_program_arena(storage_plan, plan)
    return plan


def verify_program_arena(
    storage_plan: ProgramStoragePlan, arena_plan: ProgramArenaPlan
) -> None:
    """Independently verify alignment, bounds, and non-overlapping live intervals."""
    if arena_plan.program_identity != storage_plan.program.identity:
        raise ValueError("arena plan program_identity mismatch")
    if arena_plan.storage_plan_identity != storage_plan.identity:
        raise ValueError("arena plan storage_plan_identity mismatch")

    for layout in arena_plan.spaces:
        if layout.total_bytes > layout.naive_bytes:
            raise ValueError(
                f"arena total_bytes ({layout.total_bytes}) exceeds naive_bytes ({layout.naive_bytes}) in space {layout.space!r}"
            )
        owned_allocs = [a for a in layout.allocations if a.alias_of is None]
        by_name = {a.buffer: a for a in owned_allocs}
        for alloc in layout.allocations:
            if (
                alloc.offset_bytes < 0
                or alloc.offset_bytes % layout.alignment_bytes != 0
            ):
                raise ValueError(
                    f"misaligned offset {alloc.offset_bytes} for buffer {alloc.buffer!r}"
                )
            if alloc.offset_bytes + alloc.size_bytes > layout.total_bytes:
                raise ValueError(
                    f"buffer {alloc.buffer!r} overflows arena total_bytes ({layout.total_bytes})"
                )
            if alloc.alias_of is not None:
                owner = by_name.get(alloc.alias_of)
                if owner is None or alloc.offset_bytes != owner.offset_bytes:
                    raise ValueError(
                        f"view alias {alloc.buffer!r} does not match root owner {alloc.alias_of!r}"
                    )
                if alloc.size_bytes > owner.size_bytes:
                    raise ValueError(
                        f"view alias {alloc.buffer!r} exceeds owner {alloc.alias_of!r} size"
                    )

        # Pairwise check: any two non-donated owned buffers with overlapping
        # live phases MUST occupy disjoint byte intervals.
        for i, left in enumerate(owned_allocs):
            l_start, l_end = left.offset_bytes, left.offset_bytes + left.aligned_bytes
            for right in owned_allocs[i + 1 :]:
                r_start, r_end = (
                    right.offset_bytes,
                    right.offset_bytes + right.aligned_bytes,
                )
                if l_end <= r_start or r_end <= l_start:
                    continue
                # Byte overlap is only legal if live intervals are strictly
                # disjoint OR one was legally donated directly to the other at
                # a single boundary phase (donor.last_phase == recipient.first_phase).
                if (
                    left.last_phase < right.first_phase
                    or right.last_phase < left.first_phase
                ):
                    continue
                is_direct_donation = (
                    right.donated_from == left.buffer
                    and left.last_phase <= right.first_phase
                ) or (
                    left.donated_from == right.buffer
                    and right.last_phase <= left.first_phase
                )
                if not is_direct_donation:
                    raise ValueError(
                        f"live-range byte overlap in space {layout.space!r}: "
                        f"{left.buffer!r} [{left.first_phase}..{left.last_phase}] @{l_start}..{l_end} vs "
                        f"{right.buffer!r} [{right.first_phase}..{right.last_phase}] @{r_start}..{r_end}"
                    )


def emit_program_arena_cpp(
    arena_plan: ProgramArenaPlan,
    *,
    namespace: str,
    prefix: str,
) -> str:
    """Emit a dependency-free C++17 static arena offset table header."""
    for val, label in ((namespace, "namespace"), (prefix, "prefix")):
        if not _IDENT_RE.fullmatch(val):
            raise ValueError(f"{label} must be a valid C++ identifier, got {val!r}")
    lines = [
        "// Generated by generativeqc_compiler.common.program_arena; do not edit.",
        "#pragma once",
        "#include <cstddef>",
        f"namespace {namespace} {{",
        f'inline constexpr char k_{prefix}_arena_identity[] = "{arena_plan.identity}";',
    ]
    for layout in arena_plan.spaces:
        space_id = re.sub(r"[^A-Za-z0-9_]", "_", layout.space)
        lines.append(
            f"inline constexpr std::size_t k_{prefix}_{space_id}_arena_bytes = {layout.total_bytes}ULL;"
        )
        lines.append(
            f"inline constexpr std::size_t k_{prefix}_{space_id}_alignment_bytes = {layout.alignment_bytes}ULL;"
        )
        for alloc in layout.allocations:
            buf_id = re.sub(r"[^A-Za-z0-9_]", "_", alloc.buffer)
            lines.append(
                f"inline constexpr std::size_t k_{prefix}_{space_id}_offset_{buf_id} = {alloc.offset_bytes}ULL;"
            )
            lines.append(
                f"inline constexpr std::size_t k_{prefix}_{space_id}_bytes_{buf_id} = {alloc.size_bytes}ULL;"
            )
    lines.append(f"}}  // namespace {namespace}")
    return "\n".join(lines) + "\n"
