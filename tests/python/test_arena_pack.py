"""Tests for the shared offline multi-strategy arena packer."""

from __future__ import annotations

import pytest
from generativeqc_compiler.cc.df_equations import build_df_virtual_correction_program
from generativeqc_compiler.cc.df_gemm import pack_df_contractions
from generativeqc_compiler.cc.uccsd_equations import build_program as build_uccsd
from generativeqc_compiler.common.arena_pack import (
    ArenaInterval,
    _pack_chronological_best_fit,
    pack_arena_intervals,
    verify_arena_pack,
)
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.common.program import PlanCall, ProgramBuffer, ProgramIR
from generativeqc_compiler.common.program_arena import (
    plan_program_arena,
    verify_program_arena,
)
from generativeqc_compiler.common.program_storage import ProgramStoragePlan
from generativeqc_compiler.tensor.cuda_plan import (
    ALIGNMENT,
    TensorSchedule,
    aligned,
    plan_cuda,
)


def test_offline_pack_eliminates_chronological_fragmentation() -> None:
    """Verify offline 2D strip packing eliminates Swiss-cheese fragmentation."""
    # Classic chronological fragmentation pattern with staggered births:
    # A (256B, 0..2), B (256B, 1..5), C (256B, 2..2) -> chronological places
    # A@0, B@256, C@512. When A and C expire before D (512B, 3..5), two split
    # 256B holes remain, so D extends the tail [512, 1024) (total 1024B).
    # Largest-first places D@0 and B@512 (total 768B == theoretical peak!).
    intervals = [
        ArenaInterval("A", 256, 0, 2),
        ArenaInterval("B", 256, 1, 5),
        ArenaInterval("C", 256, 2, 2),
        ArenaInterval("D", 512, 3, 5),
    ]
    _, chrono_total = _pack_chronological_best_fit(
        intervals, alignment=256, base_offset=0
    )
    packed = pack_arena_intervals(intervals, alignment=256, base_offset=0)
    verify_arena_pack(
        intervals,
        packed.offsets,
        alignment=256,
        base_offset=0,
        total_bytes=packed.total_bytes,
    )
    assert chrono_total == 1024
    assert packed.total_bytes == 768
    assert packed.total_bytes < chrono_total


def test_pack_handles_zero_size_base_offset_and_validation() -> None:
    """Verify zero-size intervals, base_offset alignment, and verifier rejections."""
    intervals = [
        ArenaInterval("empty", 0, 0, 2),
        ArenaInterval("x", 512, 0, 1),
        ArenaInterval("y", 512, 2, 3),
    ]
    packed = pack_arena_intervals(intervals, alignment=256, base_offset=512)
    verify_arena_pack(
        intervals,
        packed.offsets,
        alignment=256,
        base_offset=512,
        total_bytes=packed.total_bytes,
    )
    assert packed.offsets["empty"] == 512
    assert packed.offsets["x"] == 512
    assert packed.offsets["y"] == 512
    assert packed.total_bytes == 1024

    with pytest.raises(ValueError, match="power of two"):
        pack_arena_intervals(intervals, alignment=100)
    with pytest.raises(ValueError, match="aligned"):
        pack_arena_intervals(intervals, alignment=256, base_offset=128)
    with pytest.raises(ValueError, match="inverted"):
        pack_arena_intervals([ArenaInterval("bad", 256, 3, 1)], alignment=256)

    # Verifier must catch overlapping live byte ranges.
    bad_intervals = [
        ArenaInterval("p", 256, 0, 2),
        ArenaInterval("q", 256, 1, 3),
    ]
    with pytest.raises(AssertionError, match="overlap"):
        verify_arena_pack(
            bad_intervals,
            {"p": 0, "q": 0},
            alignment=256,
            base_offset=0,
            total_bytes=512,
        )


def test_program_arena_benefits_from_offline_strip_packing() -> None:
    """Verify ProgramIR cross-call arena uses offline packing and passes verifier."""
    prog = ProgramIR(
        "fragmented_program",
        (
            ProgramBuffer("inp", 256, "device:0"),
            ProgramBuffer("a", 256, "device:0"),
            ProgramBuffer("b", 256, "device:0"),
            ProgramBuffer("c", 256, "device:0"),
            ProgramBuffer("d", 512, "device:0"),
            ProgramBuffer("out1", 256, "device:0"),
            ProgramBuffer("out2", 256, "device:0"),
        ),
        ("inp",),
        (
            PlanCall("c0", "p", "id0", ("inp",), ("a",)),
            PlanCall("c1", "p", "id1", ("inp",), ("b",)),
            PlanCall("c2", "p", "id2", ("a", "inp"), ("c",)),
            PlanCall("c3", "p", "id3", ("c",), ("out1",)),
            PlanCall("c4", "p", "id4", ("inp",), ("d",)),
            PlanCall("c5", "p", "id5", ("b", "d"), ("out2",)),
        ),
        ("out1", "out2"),
    )
    storage = ProgramStoragePlan(prog)
    arena = plan_program_arena(storage)
    verify_program_arena(storage, arena)
    layout = arena.space_layout("device:0")
    # Peak live internal buffers: {a,b,c} = 768B at phase 3, {b,d} = 768B at
    # phases 5..6. Chronological best-fit fragments to 1024B; offline packing
    # achieves the exact 768B theoretical lower bound.
    assert layout.total_bytes == 768


@pytest.mark.parametrize("inplace_donation", [False, True])
def test_plan_cuda_qm_programs_pack_without_overlap_and_reduce_arena(
    inplace_donation: bool,
) -> None:
    """Verify plan_cuda lowers DF-CCSD and UCCSD with verified zero-overlap arenas."""
    target = cuda_target_info("sm_120")
    sched = TensorSchedule(fuse=True, views=True, inplace_donation=inplace_donation)
    for prog in (
        pack_df_contractions(build_df_virtual_correction_program(4, 12)),
        build_uccsd(3, 2, 6, 7),
    ):
        plan = plan_cuda(prog, target, schedule=sched)
        donated_to = {
            s.donated_from: idx
            for idx, s in enumerate(plan.steps)
            if s.donated_from is not None
        }
        non_roots = set(donated_to.values())
        intervals: list[ArenaInterval[int]] = []
        offsets: dict[int, int] = {}
        for idx, s in enumerate(plan.steps):
            if s.virtual or idx in non_roots:
                continue
            sz = aligned(s.node.spec.size * s.node.spec.itemsize)
            if sz == 0:
                continue
            cur = idx
            chain_last = s.last_use
            while cur in donated_to:
                nxt = donated_to[cur]
                assert plan.steps[nxt].offset == s.offset
                cur = nxt
                chain_last = max(chain_last, plan.steps[cur].last_use)
            intervals.append(ArenaInterval(idx, sz, idx, chain_last))
            offsets[idx] = s.offset
        verify_arena_pack(
            intervals,
            offsets,
            alignment=ALIGNMENT,
            base_offset=0,
            total_bytes=plan.arena_bytes,
        )
        _, chrono_total = _pack_chronological_best_fit(
            intervals, alignment=ALIGNMENT, base_offset=0
        )
        assert plan.arena_bytes <= chrono_total


def test_pack_and_verify_reject_duplicate_keys_and_invalid_zero_byte_bounds() -> None:
    """Verify duplicate keys and malformed zero-byte / total_bytes bounds are rejected."""
    dup = [ArenaInterval("a", 256, 0, 1), ArenaInterval("a", 256, 2, 3)]
    with pytest.raises(ValueError, match="duplicate arena interval key"):
        pack_arena_intervals(dup, alignment=256)

    zero_iv = [ArenaInterval("z", 0, 0, 1)]
    with pytest.raises(AssertionError, match="precedes base_offset"):
        verify_arena_pack(
            zero_iv, {"z": 256}, alignment=256, base_offset=256, total_bytes=128
        )
    with pytest.raises(AssertionError, match="not aligned"):
        verify_arena_pack(
            zero_iv, {"z": 260}, alignment=256, base_offset=256, total_bytes=512
        )
    with pytest.raises(AssertionError, match="exceeds total_bytes"):
        verify_arena_pack(
            zero_iv, {"z": 512}, alignment=256, base_offset=256, total_bytes=256
        )
