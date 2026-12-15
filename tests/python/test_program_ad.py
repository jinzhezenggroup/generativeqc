"""Tests for 2nd-order SolverRegion derivatives and ProgramIR-level reverse-mode AD."""

from __future__ import annotations

from dataclasses import replace

import pytest
from generativeqc_compiler.common.program import PlanCall, ProgramBuffer, ProgramIR
from generativeqc_compiler.common.program_ad import (
    CallAdjointRule,
    SolverRegionAdjointBinding,
    differentiate_program_ir,
)
from generativeqc_compiler.common.program_optimize import cleanup_program_ir
from generativeqc_compiler.common.program_storage import ProgramStoragePlan
from generativeqc_compiler.common.solver_region import (
    RegionCarry,
    RegionDerivative,
    RegionPredicate,
    SolverRegion,
)


def _sample_solver_region(*, with_hvp: bool = True) -> SolverRegion:
    body = ProgramIR(
        "scf_step",
        (
            ProgramBuffer("h_core", 64, space="device:0"),
            ProgramBuffer("dens", 64, space="device:0"),
            ProgramBuffer("next_dens", 64, space="device:0"),
            ProgramBuffer("conv", 4, space="device:0"),
        ),
        ("h_core", "dens"),
        (
            PlanCall(
                "fock_diag", "scf.step", "v1", ("h_core", "dens"), ("next_dens", "conv")
            ),
        ),
        ("next_dens", "conv"),
    )
    derivs = [RegionDerivative("implicit_vjp", "cphf-vjp-v1", order=1)]
    if with_hvp:
        derivs.append(RegionDerivative("implicit_hvp", "cphf-hvp-v1", order=2))
    return SolverRegion(
        name="scf_solver",
        body=body,
        invariants=("h_core",),
        carries=(RegionCarry("dens", "next_dens"),),
        results=("next_dens",),
        max_steps=40,
        converged=RegionPredicate("conv", "grad-norm<1e-10"),
        derivatives=tuple(derivs),
        derivative_policy="custom",
    )


def _multi_stage_program() -> ProgramIR:
    """Diamond ProgramIR: h_core -> (scf_solve -> dens, direct_energy) -> total_energy."""
    return ProgramIR(
        "scf_plus_corr",
        (
            ProgramBuffer("geom", 24, space="device:0"),
            ProgramBuffer("h_core", 64, space="device:0"),
            ProgramBuffer("dens", 64, space="device:0"),
            ProgramBuffer("e_scf", 8, space="device:0"),
            ProgramBuffer("e_corr", 8, space="device:0"),
            ProgramBuffer("e_tot", 8, space="device:0"),
        ),
        ("geom",),
        (
            PlanCall("build_h", "int1e.hcore", "v1", ("geom",), ("h_core",)),
            PlanCall("scf_solve", "scf.driver", "v1", ("h_core",), ("dens", "e_scf")),
            PlanCall("corr_eval", "mp2.energy", "v1", ("h_core", "dens"), ("e_corr",)),
            PlanCall("sum_energy", "energy.add", "v1", ("e_scf", "e_corr"), ("e_tot",)),
        ),
        ("e_tot",),
    )


def test_solver_region_supports_second_order_hvp_rules_and_rejects_mismatched_order() -> (
    None
):
    region = _sample_solver_region(with_hvp=True)
    assert region.derivative_rule("implicit_vjp", order=1).identity == "cphf-vjp-v1"
    assert region.derivative_rule("implicit_hvp", order=2).identity == "cphf-hvp-v1"
    assert SolverRegion.from_payload(region.to_payload()) == region

    with pytest.raises(ValueError, match="order is not registered"):
        RegionDerivative("implicit_hvp", "bad", order=1)
    with pytest.raises(ValueError, match="order is not registered"):
        RegionDerivative("implicit_vjp", "bad", order=2)
    with pytest.raises(ValueError, match="order is not registered"):
        RegionDerivative("stationary_hvp", "bad", order=3)


def test_differentiate_program_ir_dispatches_solver_region_accumulates_and_composes() -> (
    None
):
    prog = _multi_stage_program()
    region = _sample_solver_region(with_hvp=True)

    result = differentiate_program_ir(
        prog,
        wrt_inputs=("geom",),
        seed_outputs=("e_tot",),
        call_rules={
            "build_h": CallAdjointRule("build_h", "int1e.hcore_vjp", "v1"),
            "corr_eval": CallAdjointRule("corr_eval", "mp2.energy_vjp", "v1"),
            "sum_energy": CallAdjointRule("sum_energy", "energy.add_vjp", "v1"),
        },
        solver_regions={
            "scf_solve": SolverRegionAdjointBinding(
                "scf_solve", region, mode="implicit_vjp", order=1
            ),
        },
    )

    rev = result.reverse_program
    assert result.cotangent_inputs == ("bar_e_tot",)
    assert len(result.cotangent_outputs) == 1
    assert result.dispatched_solver_regions == ("scf_solve",)

    # SolverRegion must be dispatched as one implicit adjoint call (never unrolled!).
    call_providers = {c.name: c.provider for c in rev.calls}
    assert call_providers["vjp_scf_solve"] == "ad.solver_region.implicit_vjp"
    # h_core is consumed by BOTH scf_solve and corr_eval -> explicit SSA ad.accumulate!
    assert any(c.provider == "ad.accumulate" for c in rev.calls)

    # Resulting ProgramIR must be valid SSA and compose with cleanup_program_ir + ProgramStoragePlan!
    assert ProgramIR.from_payload(rev.to_payload()) == rev
    cleaned = cleanup_program_ir(rev, effects={})
    storage = ProgramStoragePlan(cleaned.program)
    analysis = storage.storage_analysis()
    assert analysis.peak_by_space["device:0"] > 0


def test_differentiate_program_ir_fails_closed_on_missing_rule_or_unsupported_region() -> (
    None
):
    prog = _multi_stage_program()
    region = _sample_solver_region(with_hvp=False)

    # Missing rule for active call fails closed
    with pytest.raises(ValueError, match="has no CallAdjointRule"):
        differentiate_program_ir(
            prog,
            wrt_inputs=("geom",),
            seed_outputs=("e_tot",),
            call_rules={
                "sum_energy": CallAdjointRule("sum_energy", "energy.add_vjp", "v1"),
            },
        )

    # Unsupported SolverRegion policy fails closed
    unsupported_region = replace(
        region, derivatives=(), derivative_policy="unsupported"
    )
    with pytest.raises(NotImplementedError, match="not registered"):
        SolverRegionAdjointBinding("scf_solve", unsupported_region)

    # Requesting order=2 HVP when region only registered order=1 VJP fails closed
    with pytest.raises(NotImplementedError, match="order 2"):
        SolverRegionAdjointBinding("scf_solve", region, mode="implicit_hvp", order=2)
