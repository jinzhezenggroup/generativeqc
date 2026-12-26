"""Tests for executable cross-call ProgramIR static byte-offset Arena allocation."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.common.compiler_cache import (
    resolve_compiler_cache,
    run_cached_compiler,
)
from generativeqc_compiler.common.program import PlanCall, ProgramBuffer, ProgramIR
from generativeqc_compiler.common.program_arena import (
    DEFAULT_SPACE_ALIGNMENTS,
    emit_program_arena_cpp,
    plan_program_arena,
    verify_program_arena,
)
from generativeqc_compiler.common.program_storage import (
    BufferAliasBinding,
    CallDonationBinding,
    CallEffectBinding,
    ProgramStoragePlan,
)
from generativeqc_compiler.common.storage import AliasKind, MemoryEffect

if TYPE_CHECKING:
    from pathlib import Path


def _multi_space_program() -> ProgramIR:
    """Multi-call host + device ProgramIR with disjoint lifetimes for reuse."""
    return ProgramIR(
        "arena-multi-space",
        (
            ProgramBuffer("x_dev", 1024, space="device:0"),
            ProgramBuffer("t1_dev", 2048, space="device:0"),
            ProgramBuffer("t2_dev", 1000, space="device:0"),
            ProgramBuffer("t3_dev", 1500, space="device:0"),
            ProgramBuffer("t_host_1", 512, space="pageable"),
            ProgramBuffer("t_host_2", 512, space="pageable"),
            ProgramBuffer("out_dev", 512, space="device:0"),
        ),
        ("x_dev",),
        (
            PlanCall("stage1", "prov.k1", "v1", ("x_dev",), ("t1_dev",)),
            PlanCall("stage2", "prov.k2", "v1", ("t1_dev",), ("t2_dev", "t_host_1")),
            PlanCall(
                "stage3",
                "prov.k3",
                "v1",
                ("t2_dev", "t_host_1"),
                ("t3_dev", "t_host_2"),
            ),
            PlanCall("stage4", "prov.k4", "v1", ("t3_dev", "t_host_2"), ("out_dev",)),
        ),
        ("out_dev",),
    )


def test_plan_program_arena_reuses_disjoint_lifetimes_and_respects_alignment() -> None:
    prog = _multi_space_program()
    storage = ProgramStoragePlan(prog)
    arena = plan_program_arena(storage)
    verify_program_arena(storage, arena)

    assert "x_dev" in arena.external_buffers
    assert "out_dev" in arena.external_buffers

    dev = arena.space_layout("device:0")
    # Naive sum of device intermediates: 2048 + 1000 + 1500 = 4548 bytes.
    # Peak live device intermediates: max(2048+1024, 1024+1536) = 3072 bytes!
    assert dev.alignment_bytes == DEFAULT_SPACE_ALIGNMENTS["device"] == 256
    assert dev.total_bytes < dev.naive_bytes
    assert dev.saved_bytes > 0
    for alloc in dev.allocations:
        assert alloc.offset_bytes % 256 == 0
        assert alloc.offset_bytes + alloc.aligned_bytes <= dev.total_bytes

    host = arena.space_layout("pageable")
    assert host.alignment_bytes == 64
    assert host.total_bytes >= 1024  # t_host_1 and t_host_2 overlap at stage3

    # Deterministic identity
    arena2 = plan_program_arena(storage)
    assert arena.identity == arena2.identity


def test_plan_program_arena_shares_offset_for_view_aliases() -> None:
    prog = ProgramIR(
        "arena-view",
        (
            ProgramBuffer("x", 128, space="device:0"),
            ProgramBuffer("a", 512, space="device:0"),
            ProgramBuffer("a_view", 512, space="device:0"),
            ProgramBuffer("b", 256, space="device:0"),
            ProgramBuffer("out", 64, space="device:0"),
        ),
        ("x",),
        (
            PlanCall("make_a", "prov.a", "v1", ("x",), ("a",)),
            PlanCall("make_view", "prov.view", "v1", ("a",), ("a_view",)),
            PlanCall("make_b", "prov.b", "v1", ("a_view",), ("b",)),
            PlanCall("finish", "prov.out", "v1", ("b",), ("out",)),
        ),
        ("out",),
    )
    storage = ProgramStoragePlan(
        prog,
        aliases=(BufferAliasBinding("a_view", AliasKind.VIEW, "a"),),
    )
    arena = plan_program_arena(storage)
    verify_program_arena(storage, arena)

    a_alloc = arena.allocation_of("a")
    view_alloc = arena.allocation_of("a_view")
    assert view_alloc.alias_of == "a"
    assert view_alloc.offset_bytes == a_alloc.offset_bytes
    assert arena.space_layout("device:0").total_bytes == 768  # 512 + 256


def test_plan_program_arena_reuses_exact_offset_on_legal_donation() -> None:
    prog = ProgramIR(
        "arena-donation",
        (
            ProgramBuffer("x", 256, space="device:0"),
            ProgramBuffer("a", 1024, space="device:0"),
            ProgramBuffer("b", 1024, space="device:0"),
            ProgramBuffer("out", 256, space="device:0"),
        ),
        ("x",),
        (
            PlanCall("make_a", "prov.a", "v1", ("x",), ("a",)),
            PlanCall("inplace_b", "prov.upd", "v1", ("a",), ("b",)),
            PlanCall("finish", "prov.out", "v1", ("b",), ("out",)),
        ),
        ("out",),
    )
    baseline = plan_program_arena(ProgramStoragePlan(prog))
    donated_storage = ProgramStoragePlan(
        prog,
        donations=(CallDonationBinding("inplace_b", "a", "b"),),
    )
    donated = plan_program_arena(donated_storage)
    verify_program_arena(donated_storage, donated)

    a_alloc = donated.allocation_of("a")
    b_alloc = donated.allocation_of("b")
    assert b_alloc.donated_from == "a"
    assert b_alloc.offset_bytes == a_alloc.offset_bytes
    assert donated.space_layout("device:0").total_bytes == 1024
    assert baseline.space_layout("device:0").total_bytes == 2048


def test_plan_program_arena_fails_closed_on_unknown_alias_and_pins_opaque_effect() -> (
    None
):
    prog = ProgramIR(
        "arena-opaque",
        (
            ProgramBuffer("x", 64, space="device:0"),
            ProgramBuffer("a", 512, space="device:0"),
            ProgramBuffer("b", 512, space="device:0"),
            ProgramBuffer("out", 64, space="device:0"),
        ),
        ("x",),
        (
            PlanCall("opaque_call", "prov.op", "v1", ("x",), ("a",)),
            PlanCall("next_call", "prov.next", "v1", ("a",), ("b",)),
            PlanCall("finish", "prov.out", "v1", ("b",), ("out",)),
        ),
        ("out",),
    )
    # 1) Unknown alias on borrowed input blocks the entire memory space fail-closed.
    unknown_storage = ProgramStoragePlan(
        prog,
        aliases=(BufferAliasBinding("x", AliasKind.UNKNOWN),),
    )
    with pytest.raises(ValueError, match="blocked memory space"):
        plan_program_arena(unknown_storage)

    # 2) Opaque effect pins touched buffers to end-of-program so they are never reused.
    opaque_storage = ProgramStoragePlan(
        prog,
        effects=(CallEffectBinding("opaque_call", MemoryEffect.OPAQUE),),
    )
    arena = plan_program_arena(opaque_storage)
    verify_program_arena(opaque_storage, arena)
    a_alloc = arena.allocation_of("a")
    b_alloc = arena.allocation_of("b")
    assert a_alloc.offset_bytes != b_alloc.offset_bytes
    assert arena.space_layout("device:0").total_bytes == 1024


def test_plan_program_arena_include_outputs_and_cpp17_emission(tmp_path: Path) -> None:
    prog = _multi_space_program()
    storage = ProgramStoragePlan(prog)
    arena = plan_program_arena(storage, include_outputs=True)
    verify_program_arena(storage, arena)
    assert arena.allocation_of("out_dev").size_bytes == 512

    cpp_header = emit_program_arena_cpp(arena, namespace="arena_test", prefix="demo")
    assert "k_demo_device_0_arena_bytes" in cpp_header
    assert "k_demo_pageable_arena_bytes" in cpp_header

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    (tmp_path / "arena.hpp").write_text(cpp_header, encoding="utf-8")
    src = tmp_path / "check_arena.cpp"
    src.write_text(
        """
#include "arena.hpp"
#include <cstddef>
static_assert(arena_test::k_demo_device_0_arena_bytes > 0);
static_assert(arena_test::k_demo_device_0_alignment_bytes == 256);
static_assert(arena_test::k_demo_pageable_alignment_bytes == 64);
int main() {
  alignas(256) unsigned char buf[arena_test::k_demo_device_0_arena_bytes]{};
  auto* p = buf + arena_test::k_demo_device_0_offset_t1_dev;
  return p != nullptr ? 0 : 1;
}
""",
        encoding="utf-8",
    )
    launcher = resolve_compiler_cache()
    obj = tmp_path / "check_arena.o"
    res = run_cached_compiler(
        [compiler, "-std=c++17", "-O2", "-c", str(src), "-o", str(obj)],
        120.0,
        label="program_arena cpp compile",
        launcher=launcher,
    )
    assert res.returncode == 0 and not res.timed_out, res.stderr or res.stdout


def test_plan_program_arena_extends_trailing_free_block_for_growing_buffers() -> None:
    """When a trailing buffer expires before a larger buffer starts, extend in-place."""
    prog = ProgramIR(
        "arena-tail-extend",
        (
            ProgramBuffer("x", 256, space="device:0"),
            ProgramBuffer("anchor", 512, space="device:0"),
            ProgramBuffer("tail_small", 512, space="device:0"),
            ProgramBuffer("tail_large", 1024, space="device:0"),
            ProgramBuffer("tail_larger", 1536, space="device:0"),
            ProgramBuffer("host_s1", 64, space="pageable"),
            ProgramBuffer("host_s3", 64, space="pageable"),
            ProgramBuffer("out", 256, space="device:0"),
        ),
        ("x",),
        (
            PlanCall("s0", "prov.s0", "v1", ("x",), ("anchor", "tail_small")),
            # tail_small dies here at phase 1; tail_large starts at phase 2.
            PlanCall("s1", "prov.s1", "v1", ("tail_small",), ("host_s1",)),
            PlanCall("s2", "prov.s2", "v1", ("anchor", "host_s1"), ("tail_large",)),
            PlanCall("s3", "prov.s3", "v1", ("tail_large",), ("host_s3",)),
            PlanCall("s4", "prov.s4", "v1", ("anchor", "host_s3"), ("tail_larger",)),
            PlanCall("s5", "prov.s5", "v1", ("anchor", "tail_larger"), ("out",)),
        ),
        ("out",),
    )
    storage = ProgramStoragePlan(prog)
    arena = plan_program_arena(storage)
    verify_program_arena(storage, arena)

    dev = arena.space_layout("device:0")
    # Peak live device intermediates = anchor (512) + tail_larger (1536) = 2048 B.
    # Without tail-block extension, high_water grows to 512 + 512 + 1024 + 1536 = 3584 B.
    assert dev.total_bytes == 2048
    assert arena.allocation_of("tail_small").offset_bytes == 512
    assert arena.allocation_of("tail_large").offset_bytes == 512
    assert arena.allocation_of("tail_larger").offset_bytes == 512
