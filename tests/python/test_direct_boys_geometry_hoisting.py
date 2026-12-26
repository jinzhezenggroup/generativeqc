"""Verify hoisted reciprocals in production Boys prelude and direct primitive geometry helpers."""

from __future__ import annotations

from pathlib import Path

from generativeqc_compiler.integral.cuda_schedule import ScheduleIR, ScheduleKind
from generativeqc_compiler.integral.fused_schedule import build_fused_shell_plan
from generativeqc_compiler.integral.ir import KernelConsumer, build_integral_ir
from generativeqc_compiler.integral.lowering.common import (
    emit_uncached_primitive_geometry_cuda,
)
from generativeqc_compiler.integral.lowering.dispatch import emit_shell_class_fused_cuda
from generativeqc_compiler.integral.production_emission import _PRODUCTION_PRELUDE
from generativeqc_compiler.integral.production_profile import resolve_production_profile
from generativeqc_compiler.integral.shell_spec import FUSED_SHELL_SPEC_BY_NAME

MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "python/generativeqc_compiler/integral/production_shell_classes.json"
)
TARGET = resolve_production_profile(MANIFEST, "sm_120", "auto").target


def test_production_boys_prelude_hoists_inverse_two_argument_and_uses_rsqrt() -> None:
    assert "rsqrt(argument)" in _PRODUCTION_PRELUDE
    assert "0.5 / argument" in _PRODUCTION_PRELUDE
    assert "/ (2.0 * argument)" not in _PRODUCTION_PRELUDE
    assert "sqrt(3.14159265358979323846 / argument)" not in _PRODUCTION_PRELUDE


def test_direct_primitive_geometry_helpers_avoid_repeated_divisions() -> None:
    spec = FUSED_SHELL_SPEC_BY_NAME["pppp"]
    integral = build_integral_ir(
        spec, recurrence="subset_wick", consumers=(KernelConsumer.FOCK,)
    )
    schedule = ScheduleIR(
        kind=ScheduleKind.COMPONENT_LANES,
        block_threads=96,
        component_tile=81,
        tasks_per_warp=1,
        shared_coulomb=True,
    )
    plan = build_fused_shell_plan(
        spec, integral=integral, schedule=schedule, target=TARGET
    )
    fused = emit_shell_class_fused_cuda(spec, plan)
    assert "/ (p * q * sqrt(p + q))" not in fused
    assert "p * q / (p + q)" not in fused

    uncached = emit_uncached_primitive_geometry_cuda(spec)
    assert "/ (p * q * sqrt(p + q))" not in uncached
    assert "alpha * beta / p" not in uncached
    assert "gamma * delta / q" not in uncached
    assert ") / p;" not in uncached
    assert ") / q;" not in uncached
