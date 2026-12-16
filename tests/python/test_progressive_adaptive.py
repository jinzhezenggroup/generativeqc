"""Native bounded adaptive HF stage/source controller tests for #192 [PROG04]."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator
from generativeqc.accuracy import (
    ErrorEvidence,
    EvidenceKind,
    ObservableTarget,
    TargetAccuracy,
)
from generativeqc.progressive_controller import (
    AdaptiveHFPlan,
    AdaptiveHFPolicy,
    ProgressiveBudget,
    TargetProblem,
    make_adaptive_hf_plan,
    make_deterministic_hf_plan,
    run_adaptive_progressive_hf,
    run_progressive_hf,
)
from generativeqc.progressive_ledger import audit_runtime_ledger
from generativeqc.projection import ProjectionPolicy

H2_ATOMS = (("H", (0.0, 0.0, -0.7)), ("H", (0.1, 0.0, 0.7)))
H2O_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
)
ENERGY_FORCE_ACCURACY = TargetAccuracy(
    (
        ObservableTarget("energy", "absolute", "Eh", absolute=1.0e-8),
        ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1.0e-7),
    )
)
ENERGY_ACCURACY = TargetAccuracy(
    (ObservableTarget("energy", "absolute", "Eh", absolute=1.0e-8),)
)


def _calc(
    basis: str,
    *,
    method: str = "rhf",
    fitted: bool = True,
    max_iterations: int = 25,
    energy_tolerance: float = 1.0e-7,
    density_tolerance: float = 1.0e-6,
    target_accuracy: TargetAccuracy | None = None,
) -> Calculator:
    return Calculator(
        basis=basis,
        method=method,
        density_fitting="cpu" if fitted else "none",
        initial_guess=None,
        max_iterations=max_iterations,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        screening_tolerance=1.0e-14,
        target_accuracy=target_accuracy,
    )


def _evidence(
    problem: TargetProblem,
    source_calc: Calculator,
    atoms: tuple,
    value: float,
    *,
    kind: EvidenceKind = EvidenceKind.OBSERVED,
    condition_estimate: float | None = None,
) -> ErrorEvidence:
    source_model = source_calc.resolved_model(atoms)
    estimated = kind is not EvidenceKind.OBSERVED
    return ErrorEvidence(
        kind,
        problem.model.identity,
        source_model.identity,
        problem.model.identity,
        "energy",
        "absolute",
        "Eh",
        value,
        1.0,
        "basis",
        "relaxed_target",
        (("reference", "independent-comparison"),),
        assumptions=("validated estimator domain",) if estimated else (),
        calibration_id="basis-estimator-v1" if estimated else None,
        condition_estimate=condition_estimate,
        actual_reference_error=None if estimated else value,
    )


def test_adaptive_policy_and_plan_validation() -> None:
    with pytest.raises(ValueError, match="enter_ratio"):
        AdaptiveHFPolicy(enter_ratio=1.0)
    with pytest.raises(ValueError, match="release_ratio"):
        AdaptiveHFPolicy(release_ratio=1.0)
    with pytest.raises(ValueError, match="maximum_overlap_condition"):
        AdaptiveHFPolicy(maximum_overlap_condition=1.0)
    with pytest.raises(ValueError, match="maximum_source_cost_fraction"):
        AdaptiveHFPolicy(maximum_source_cost_fraction=1.2)
    with pytest.raises(ValueError, match="minimum_target_ao"):
        AdaptiveHFPolicy(minimum_target_ao=-1)
    with pytest.raises(TypeError, match="start_active"):
        AdaptiveHFPolicy(start_active=1)  # type: ignore[arg-type]

    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(target, H2O_ATOMS)
    sources = [_calc("sto-3g") for _ in range(5)]
    with pytest.raises(ValueError, match="at most 4"):
        make_adaptive_hf_plan(problem, sources, target, H2O_ATOMS)

    stricter = _calc("sto-3g", energy_tolerance=1.0e-13, density_tolerance=1.0e-11)
    with pytest.raises(ValueError, match="stricter than the target"):
        make_adaptive_hf_plan(problem, [stricter], target, H2O_ATOMS)

    good_source = _calc("sto-3g")
    plan = make_adaptive_hf_plan(problem, [good_source], target, H2O_ATOMS)
    assert isinstance(plan, AdaptiveHFPlan)
    assert len(plan.identity) == 64

    good_source._max_iterations = 15
    with pytest.raises(ValueError, match="calculator state changed"):
        run_adaptive_progressive_hf(plan, [good_source], target, H2O_ATOMS)


def test_adaptive_skips_tiny_target_and_target_only_executes_natively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import progressive_controller as controller
    from generativeqc.batch import PreparedBatch

    source = _calc("sto-3g", fitted=False)
    target = _calc(
        "def2-svp",
        fitted=False,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_FORCE_ACCURACY,
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("adaptive native path invoked Python stage orchestration")

    monkeypatch.setattr(source, "prepare_batch", forbidden)
    monkeypatch.setattr(target, "prepare_batch", forbidden)
    monkeypatch.setattr(PreparedBatch, "execute", forbidden)
    monkeypatch.setattr(controller, "initialize_from", forbidden)
    monkeypatch.setattr(controller, "_retained_density", forbidden)
    monkeypatch.setattr(controller, "_audit_target_physical_residual_python", forbidden)
    monkeypatch.setattr(controller, "_finalize_hf_verification_python", forbidden)

    problem = TargetProblem.from_calculator(target, H2_ATOMS)
    # 1. Tiny target (nao=10 < default minimum_target_ao=16) skips source cleanly.
    plan_tiny = make_adaptive_hf_plan(problem, [source], target, H2_ATOMS)
    run_tiny = run_adaptive_progressive_hf(plan_tiny, [source], target, H2_ATOMS)
    assert run_tiny.diagnostics["execution_owner"] == "native-adaptive-v1-cpu"
    assert run_tiny.decision == "target_only"
    assert run_tiny.reason == "tiny_target"
    assert run_tiny.selected_source_index is None
    assert run_tiny.sources == (None,)
    assert len(run_tiny.executions) == 1
    assert run_tiny.target.converged and run_tiny.target.restart_origin == "cold"
    assert run_tiny.verification.target_established
    assert audit_runtime_ledger(
        problem, plan_tiny.target_stage, plan_tiny.budget, run_tiny.executions
    ).within_budget

    # 2. Zero candidate sources -> explicit target_only.
    plan_zero = make_adaptive_hf_plan(problem, [], target, H2_ATOMS)
    run_zero = run_adaptive_progressive_hf(plan_zero, [], target, H2_ATOMS)
    assert run_zero.decision == "target_only"
    assert run_zero.reason == "no_sources"
    assert run_zero.selected_source_index is None
    assert run_zero.verification.target_established
    assert run_zero.target.energy == pytest.approx(run_tiny.target.energy, abs=1.0e-12)


def test_adaptive_skips_same_cost_source() -> None:
    same_source = _calc("def2-svp", fitted=True, max_iterations=25)
    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2O_ATOMS, physical_residual_tolerance=1.0e-8
    )
    plan = make_adaptive_hf_plan(problem, [same_source], target, H2O_ATOMS)
    run = run_adaptive_progressive_hf(plan, [same_source], target, H2O_ATOMS)
    assert run.decision == "target_only"
    assert run.reason == "cost_ratio"
    assert run.selected_source_index is None
    assert run.sources == (None,)
    assert run.diagnostics["sources"][0]["disposition"] == "skipped_cost"
    assert run.verification.target_established


def test_adaptive_tight_budget_skips_source_and_missing_protocol_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s0 = _calc("sto-3g", fitted=True, max_iterations=25)
    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2O_ATOMS, physical_residual_tolerance=1.0e-8
    )
    # Budget has 30 total iterations, s0 needs up to 25 + 10 reserved target = 35 > 30,
    # so adaptive skips s0 and gives the full budget directly to exact target-only.
    tight_budget = ProgressiveBudget(
        maximum_stages=2,
        maximum_source_iterations=25,
        maximum_total_iterations=30,
    )
    plan = make_adaptive_hf_plan(problem, [s0], target, H2O_ATOMS, budget=tight_budget)
    run = run_adaptive_progressive_hf(plan, [s0], target, H2O_ATOMS)
    assert run.decision == "fallback_target_only"
    assert run.reason == "budget_exceeded"
    assert run.selected_source_index is None
    assert run.sources == (None,)
    assert run.target.converged and run.target.restart_origin == "cold"
    assert run.verification.target_established

    # Missing native adaptive protocol must fail closed without a Python fallback.
    selected = target._library

    class OlderLibrary:
        def __getattr__(self, name: str) -> object:
            if name == "generativeqc_progressive_hf_execute_adaptive_v1":
                raise AttributeError(name)
            return getattr(selected, name)

    monkeypatch.setattr(target, "_library", OlderLibrary())
    monkeypatch.setattr(s0, "_library", OlderLibrary())
    with pytest.raises(
        RuntimeError, match="generativeqc_progressive_hf_execute_adaptive_v1"
    ):
        run_adaptive_progressive_hf(plan, [s0], target, H2O_ATOMS)


def test_adaptive_hysteresis_stop_versus_promote_and_budget_guard() -> None:
    s0 = _calc("sto-3g", fitted=True, max_iterations=25)
    s1 = _calc("6-31g", fitted=True, max_iterations=30)
    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2O_ATOMS, physical_residual_tolerance=1.0e-8
    )

    # Error ratio = 1.0 sits strictly inside hysteresis band (release=0.8, enter=1.2).
    band_ev = (_evidence(problem, s0, H2O_ATOMS, 1.0e-8),)
    plan_stop = make_adaptive_hf_plan(
        problem,
        [s0, s1],
        target,
        H2O_ATOMS,
        policy=AdaptiveHFPolicy(maximum_source_cost_fraction=0.5, start_active=False),
        source_error_evidence=(band_ev, ()),
    )
    run_stop = run_adaptive_progressive_hf(plan_stop, [s0, s1], target, H2O_ATOMS)
    assert run_stop.decision == "single_source"
    assert run_stop.reason == "stopped_within_hysteresis"
    assert run_stop.selected_source_index == 0
    assert run_stop.sources[0] is not None and run_stop.sources[1] is None
    assert run_stop.diagnostics["hysteresis_active_final"] is False
    assert run_stop.verification.target_established

    plan_promote = make_adaptive_hf_plan(
        problem,
        [s0, s1],
        target,
        H2O_ATOMS,
        policy=AdaptiveHFPolicy(maximum_source_cost_fraction=0.5, start_active=True),
        source_error_evidence=(band_ev, ()),
    )
    run_promote = run_adaptive_progressive_hf(plan_promote, [s0, s1], target, H2O_ATOMS)
    assert run_promote.decision == "promoted_source"
    assert run_promote.selected_source_index == 1
    assert run_promote.sources[0] is not None and run_promote.sources[1] is not None
    assert run_promote.diagnostics["sources"][0]["disposition"] == "executed_promoted"
    assert (
        run_promote.diagnostics["sources"][1]["disposition"] == "executed_seeded_target"
    )
    assert run_promote.verification.target_established
    assert run_promote.target.energy == pytest.approx(
        run_stop.target.energy, abs=1.0e-10
    )

    # Cost budget allows s0 + target (1 + 4 = 5 <= 6) but blocks promoting to s1 (1 + 2 + 4 = 7 > 6).
    high_ev = (_evidence(problem, s0, H2O_ATOMS, 2.0e-8),)
    plan_budget_stop = make_adaptive_hf_plan(
        problem,
        [s0, s1],
        target,
        H2O_ATOMS,
        budget=ProgressiveBudget(
            maximum_stages=3,
            maximum_estimated_cost_units=6.0,
        ),
        policy=AdaptiveHFPolicy(maximum_source_cost_fraction=0.6),
        source_estimated_cost_units=(1.0, 2.0),
        target_estimated_cost_units=4.0,
        source_error_evidence=(high_ev, ()),
    )
    run_bstop = run_adaptive_progressive_hf(
        plan_budget_stop, [s0, s1], target, H2O_ATOMS
    )
    assert run_bstop.decision == "single_source"
    assert run_bstop.reason == "promotion_stopped_by_budget"
    assert run_bstop.selected_source_index == 0
    assert run_bstop.sources[1] is None
    assert run_bstop.verification.target_established


@pytest.mark.parametrize("condition", [None, 12.5])
def test_adaptive_untrusted_estimator_conditioning_falls_back_to_target(
    condition: float | None,
) -> None:
    s0 = _calc("sto-3g", fitted=True)
    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2O_ATOMS, physical_residual_tolerance=1.0e-8
    )
    ev = (
        _evidence(
            problem,
            s0,
            H2O_ATOMS,
            2.0e-8,
            kind=EvidenceKind.EMPIRICAL,
            condition_estimate=condition,
        ),
    )
    plan = make_adaptive_hf_plan(
        problem,
        [s0],
        target,
        H2O_ATOMS,
        policy=AdaptiveHFPolicy(maximum_condition_estimate=10.0),
        source_error_evidence=(ev,),
    )
    run = run_adaptive_progressive_hf(plan, [s0], target, H2O_ATOMS)
    assert run.decision == "fallback_target_only"
    assert run.reason == "estimator_conditioning"
    assert run.selected_source_index is None
    assert run.sources == (None,)
    assert run.target.converged and run.target.restart_origin == "cold"
    assert run.verification.target_established


def test_adaptive_overlap_conditioning_failed_source_and_projection_rejection_fallbacks() -> (
    None
):
    s0 = _calc("sto-3g", fitted=True, max_iterations=25)
    target = _calc(
        "def2-svp",
        fitted=True,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2O_ATOMS, physical_residual_tolerance=1.0e-8
    )

    # 1. Overlap conditioning refusal -> cold fallback without spending source Fock builds.
    plan_cond = make_adaptive_hf_plan(
        problem,
        [s0],
        target,
        H2O_ATOMS,
        policy=AdaptiveHFPolicy(maximum_overlap_condition=50.0),
    )
    run_cond = run_adaptive_progressive_hf(plan_cond, [s0], target, H2O_ATOMS)
    assert run_cond.decision == "fallback_target_only"
    assert run_cond.reason == "overlap_conditioning"
    assert run_cond.sources == (None,)
    assert run_cond.diagnostics["target_overlap_condition_number"] > 50.0
    assert run_cond.verification.target_established

    # 2. Failed source -> strict cold target fallback, source work stays accounted.
    s_fail = _calc("sto-3g", fitted=True, max_iterations=1)
    plan_fail = make_adaptive_hf_plan(problem, [s_fail], target, H2O_ATOMS)
    run_fail = run_adaptive_progressive_hf(plan_fail, [s_fail], target, H2O_ATOMS)
    assert run_fail.decision == "fallback_target_only"
    assert run_fail.reason == "source_failed"
    assert run_fail.selected_source_index is None
    assert run_fail.sources[0] is not None and not run_fail.sources[0].converged
    assert run_fail.target.converged and run_fail.target.restart_origin == "cold"
    assert run_fail.verification.target_established
    assert run_fail.diagnostics["total_fock_builds"] == (
        run_fail.sources[0].fock_builds + run_fail.target.fock_builds + 1
    )

    # 3. Projection rejection -> strict cold target fallback.
    plan_ok = make_adaptive_hf_plan(problem, [s0], target, H2O_ATOMS)
    run_rej = run_adaptive_progressive_hf(
        plan_ok,
        [s0],
        target,
        H2O_ATOMS,
        projection_policy=ProjectionPolicy(maximum_residual=1.0e-6),
    )
    assert run_rej.decision == "fallback_target_only"
    assert run_rej.reason == "projection_rejected"
    assert run_rej.selected_source_index is None
    assert run_rej.target.converged and run_rej.target.restart_origin == "cold"
    assert run_rej.verification.target_established
    assert run_rej.target.energy == pytest.approx(run_cond.target.energy, abs=1.0e-10)


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
def test_adaptive_matches_fixed_and_pyscf_energy_and_forces(
    fitted: bool, method: str, charge: int, multiplicity: int
) -> None:
    pyscf = pytest.importorskip("pyscf")
    s0 = _calc("sto-3g", method=method, fitted=fitted, max_iterations=25)
    target = _calc(
        "def2-svp",
        method=method,
        fitted=fitted,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        target_accuracy=ENERGY_FORCE_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target,
        H2_ATOMS,
        charge=charge,
        multiplicity=multiplicity,
        physical_residual_tolerance=1.0e-8,
    )
    fixed_plan = make_deterministic_hf_plan(
        problem, s0, target, H2_ATOMS, charge=charge, multiplicity=multiplicity
    )
    fixed = run_progressive_hf(
        fixed_plan, s0, target, H2_ATOMS, charge=charge, multiplicity=multiplicity
    )

    adaptive_plan = make_adaptive_hf_plan(
        problem,
        [s0],
        target,
        H2_ATOMS,
        charge=charge,
        multiplicity=multiplicity,
        policy=AdaptiveHFPolicy(minimum_target_ao=0),
    )
    adaptive = run_adaptive_progressive_hf(
        adaptive_plan,
        [s0],
        target,
        H2_ATOMS,
        charge=charge,
        multiplicity=multiplicity,
    )
    assert adaptive.decision == "single_source"
    assert adaptive.verification.target_established
    assert adaptive.target.energy == pytest.approx(fixed.target.energy, abs=1.0e-10)
    np.testing.assert_allclose(
        adaptive.target.forces, fixed.target.forces, atol=1.0e-8, rtol=0.0
    )

    mol = pyscf.gto.M(
        atom=H2_ATOMS,
        basis="def2-svp",
        unit="Bohr",
        cart=True,
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )
    ref = pyscf.scf.RHF(mol) if method == "rhf" else pyscf.scf.UHF(mol)
    if fitted:
        ref = ref.density_fit(auxbasis="def2-svp")
    ref.conv_tol = 1.0e-12
    ref.conv_tol_grad = 1.0e-10
    ref.max_cycle = 100
    ref.kernel()
    assert ref.converged
    assert adaptive.target.energy == pytest.approx(ref.e_tot, abs=1.0e-10)
    np.testing.assert_allclose(
        adaptive.target.forces, -ref.nuc_grad_method().kernel(), atol=1.0e-8, rtol=0.0
    )
