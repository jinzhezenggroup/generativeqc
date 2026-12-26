"""Verify Rys lowering emitters avoid inner-loop FP64 divisions across all 5 CUDA families."""

from __future__ import annotations

import re
from pathlib import Path

from generativeqc_compiler.integral.cuda_schedule import ScheduleIR, ScheduleKind
from generativeqc_compiler.integral.fused_schedule import build_fused_shell_plan
from generativeqc_compiler.integral.ir import KernelConsumer, build_integral_ir
from generativeqc_compiler.integral.lowering.dispatch import emit_shell_class_fused_cuda
from generativeqc_compiler.integral.lowering.legacy import (
    emit_ppps_resident_bra_rys3_cuda,
)
from generativeqc_compiler.integral.production_profile import resolve_production_profile
from generativeqc_compiler.integral.shell_spec import FUSED_SHELL_SPEC_BY_NAME

MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "python/generativeqc_compiler/integral/production_shell_classes.json"
)
TARGET = resolve_production_profile(MANIFEST, "sm_120", "auto").target

_ROOT_LOOP_HEADER = re.compile(r"for\s*\(\s*unsigned\s+root_index\s*=")
_CONST_UINT_DIV = re.compile(r"\(\d+U\s*-\s*\d+U\)\s*/\s*\d+U")
_FP_DIV_OP = re.compile(r"(?<!/)/(?![/*])")


def _extract_root_loop_bodies(source: str) -> list[str]:
    """Extract every Rys root-loop body from emitted CUDA source."""
    bodies: list[str] = []
    for match in _ROOT_LOOP_HEADER.finditer(source):
        brace = source.find("{", match.end())
        assert brace >= 0
        depth = 0
        end = brace
        for idx in range(brace, len(source)):
            ch = source[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        assert depth == 0
        bodies.append(source[brace + 1 : end])
    return bodies


def _assert_division_free_root_loops(source: str) -> None:
    """Assert every emitted Rys root loop is free of runtime FP64 divisions."""
    bodies = _extract_root_loop_bodies(source)
    assert bodies, "expected at least one Rys root loop in emitted CUDA"
    for body in bodies:
        # Strip line comments and compile-time constant unsigned index folds.
        code_only = "\n".join(line.split("//", 1)[0] for line in body.splitlines())
        code_only = _CONST_UINT_DIV.sub("0U", code_only)
        assert _FP_DIV_OP.search(code_only) is None, (
            f"unexpected division inside Rys root loop:\n{body}"
        )


def test_fock_component_ordinary_shared_xy_and_weighted_z_root_loops_are_division_free() -> (
    None
):
    spec = FUSED_SHELL_SPEC_BY_NAME["dppp"]
    integral = build_integral_ir(
        spec, recurrence="rys3", consumers=(KernelConsumer.FOCK,)
    )
    for shared_xy, weighted_z in ((False, False), (True, False), (True, True)):
        schedule = ScheduleIR(
            kind=ScheduleKind.COMPONENT_LANES,
            block_threads=192,
            component_tile=162,
            tasks_per_warp=1,
            shared_coulomb=True,
            fock_shared_rys_xy=shared_xy,
            fock_shared_rys_weighted_z=weighted_z,
        )
        plan = build_fused_shell_plan(
            spec, integral=integral, schedule=schedule, target=TARGET
        )
        _assert_division_free_root_loops(emit_shell_class_fused_cuda(spec, plan))


def test_force_rys_component_root_loop_is_division_free() -> None:
    spec = FUSED_SHELL_SPEC_BY_NAME["ddds"]
    integral = build_integral_ir(spec, recurrence="rys4")
    schedule = ScheduleIR(
        kind=ScheduleKind.COMPONENT_LANES,
        block_threads=224,
        component_tile=216,
        tasks_per_warp=1,
        shared_coulomb=True,
    )
    plan = build_fused_shell_plan(
        spec, integral=integral, schedule=schedule, target=TARGET
    )
    _assert_division_free_root_loops(emit_shell_class_fused_cuda(spec, plan))


def test_force_rys_uniform_root_loop_is_division_free() -> None:
    spec = FUSED_SHELL_SPEC_BY_NAME["dppp"]
    integral = build_integral_ir(spec, recurrence="rys4")
    schedule = ScheduleIR(
        kind=ScheduleKind.SUBGROUP_TASKS,
        block_threads=128,
        component_tile=162,
        tasks_per_warp=8,
        shared_coulomb=True,
    )
    plan = build_fused_shell_plan(
        spec, integral=integral, schedule=schedule, target=TARGET
    )
    _assert_division_free_root_loops(emit_shell_class_fused_cuda(spec, plan))


def test_force_rys_thread_and_resident_root_loops_are_division_free() -> None:
    spec = FUSED_SHELL_SPEC_BY_NAME["dpss"]
    integral = build_integral_ir(spec, recurrence="rys3")
    schedule = ScheduleIR(
        kind=ScheduleKind.THREAD_TASKS,
        block_threads=32,
        component_tile=18,
        tasks_per_warp=32,
        shared_coulomb=False,
    )
    plan = build_fused_shell_plan(
        spec, integral=integral, schedule=schedule, target=TARGET
    )
    _assert_division_free_root_loops(emit_shell_class_fused_cuda(spec, plan))
    _assert_division_free_root_loops(emit_ppps_resident_bra_rys3_cuda(target=TARGET))
