"""Shared Fock arithmetic composes with each native XC ingredient family."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pytest
from generativeqc import GridSpec, KsOptions, PrecisionCalculator, PrecisionPolicy
from generativeqc.force_aware_numerics import TargetErrorBudget

from benchmarks._cases import benchmark_cases
from benchmarks.pbe0_precision import reference

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires an explicitly Slurm-allocated GPU",
)

CASE = "water-def2-svp-spherical"
GRID = GridSpec(48, 16, 32)


@cache
def _oracle(functional: str, case_name: str = CASE) -> dict[str, Any]:
    """Evaluate identical moving quadrature with an independent SCF/force owner."""
    pytest.importorskip("pyscf")
    pytest.importorskip("gpu4pyscf")
    return reference(case_name, GRID, 4, functional=functional, backend="gpu4pyscf")


@pytest.mark.parametrize("policy", ("standard", "fast"))
@pytest.mark.parametrize("relaxed", (False, True))
def test_target_budget_selects_same_endpoint_across_profiles(
    policy: str, relaxed: bool
) -> None:
    """Both presets admit the same qualified work for the same actual target.

    Independent E/F gates follow the requested allowance, not the profile name.
    A strict Fast target must not inherit its preset's loose allowance; an
    equally loose Standard target can execute the qualified mixed Direct path.
    """
    budget = (
        TargetErrorBudget(1e-5, 1e-4, 3e-5)
        if relaxed
        else TargetErrorBudget(1e-9, 1e-7, 3e-8)
    )
    oracle = _oracle("PBE0")
    case = benchmark_cases()[CASE]
    calculator = PrecisionCalculator(
        method="pbe0-rks",
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        policy=PrecisionPolicy(policy, budget=budget),
        max_iterations=180,
    )
    try:
        with calculator.prepare_batch([case.atoms], warm_start=True) as owner:
            for replay in range(2):
                result = owner.execute(
                    strict=True, properties=("energy", "forces")
                ).items[0]
                assert result.succeeded and result.converged
                assert result.executed_backend == "cuda"
                assert abs(result.energy - oracle["energy"]) < (
                    1e-5 if relaxed else 1e-8
                )
                difference = np.asarray(result.forces) - oracle["forces"]
                assert np.max(np.abs(difference)) < budget.force_max_abs
                assert np.sqrt(np.mean(difference * difference)) < budget.force_rms
                assert result.precision["complete"]
                if not relaxed:
                    assert result.precision["mixed_stage_fock_builds"] == 0
                elif replay == 0:
                    assert result.precision["mixed_stage_fock_builds"] > 0
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize("policy", ("standard", "fast"))
@pytest.mark.parametrize(
    "case_name",
    ("water-tetramer-def2-svp-spherical", "water-octamer-s4-def2-svp-spherical"),
)
def test_fixed_fp64_anchor_selection_is_profile_independent(
    monkeypatch: pytest.MonkeyPatch, policy: str, case_name: str
) -> None:
    """Default/off and explicit reuse preserve complete cold and warm observables.

    Exercise both sides of the shared automatic floor against an independent
    oracle. Timing qualification remains separate from these scientific gates.
    """
    case = benchmark_cases()[case_name]
    oracle = _oracle("WB97M-V", case_name)
    energy_gate = 1e-7 if policy == "standard" else 1e-5
    force_gate = 1e-6 if policy == "standard" else 1e-4
    rms_gate = 3e-7 if policy == "standard" else 3e-5
    endpoints = []
    for selection in (None, "0", "1"):
        if selection is None:
            monkeypatch.delenv("GENERATIVEQC_KS_FIXED_ANCHOR_DELTA", raising=False)
        else:
            monkeypatch.setenv("GENERATIVEQC_KS_FIXED_ANCHOR_DELTA", selection)
        calculator = PrecisionCalculator(
            method="wb97m-v-rks",
            basis=case.generativeqc_basis,
            basis_representation=case.basis_representation,
            device="cuda",
            ks_options=KsOptions(grid=GRID),
            initial_guess=None,
            max_iterations=180,
            policy=policy,
            **(
                {
                    "energy_tolerance": 1e-10,
                    "density_tolerance": 1e-8,
                    "screening_tolerance": 1e-12,
                }
                if policy == "standard"
                else {}
            ),
        )
        try:
            with calculator.prepare_batch([case.atoms], warm_start=True) as owner:
                observed = []
                for _ in range(2):
                    result = owner.execute(
                        strict=True, properties=("energy", "forces")
                    ).items[0]
                    assert result.succeeded and result.converged
                    assert result.executed_backend == "cuda"
                    assert abs(result.energy - oracle["energy"]) < energy_gate
                    np.testing.assert_allclose(
                        result.forces, oracle["forces"], atol=force_gate, rtol=0
                    )
                    difference = np.asarray(result.forces) - oracle["forces"]
                    assert np.sqrt(np.mean(difference * difference)) < rms_gate
                    observed.append(result)
                endpoints.append(observed)
        finally:
            calculator.clear_cache()
    for selected in endpoints[1:]:
        for baseline, candidate in zip(endpoints[0], selected, strict=True):
            assert abs(baseline.energy - candidate.energy) < (
                1e-9 if policy == "standard" else 1e-5
            )
            np.testing.assert_allclose(
                baseline.forces,
                candidate.forces,
                atol=1e-7 if policy == "standard" else 1e-4,
                rtol=0,
            )


@pytest.mark.parametrize("policy", ("standard", "fast"))
def test_fixed_fp64_anchor_moved_owner_matches_fresh(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """A geometry move cannot reuse a previous density's linear-operator anchor.

    Supply moved coordinates on both replays: omitting them requests the
    originally prepared geometry, not the preceding execution's coordinates.
    """
    case_name = "water-octamer-s4-def2-svp-spherical"
    case = benchmark_cases()[case_name]
    coordinates = np.asarray([position for _, position in case.atoms])
    coordinates[0, 0] += 0.01
    moved_atoms = tuple(
        (element, tuple(position))
        for (element, _), position in zip(case.atoms, coordinates, strict=True)
    )
    oracle = reference(
        case_name, GRID, 4, functional="WB97M-V", atoms=moved_atoms, backend="gpu4pyscf"
    )
    monkeypatch.delenv("GENERATIVEQC_KS_FIXED_ANCHOR_DELTA", raising=False)
    calculator = PrecisionCalculator(
        method="wb97m-v-rks",
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=180,
        policy=policy,
    )
    try:
        with calculator.prepare_batch([case.atoms], warm_start=True) as owner:
            owner.execute(strict=True, properties=("energy", "forces"))
            moved = owner.execute(
                [coordinates], strict=True, properties=("energy", "forces")
            ).items[0]
            warm = owner.execute(
                [coordinates], strict=True, properties=("energy", "forces")
            ).items[0]
            assert warm.warm_start_used
        with calculator.prepare_batch([moved_atoms], warm_start=True) as fresh:
            cold = fresh.execute(strict=True, properties=("energy", "forces")).items[0]
        for result in (moved, warm, cold):
            assert result.succeeded and result.converged
            assert abs(result.energy - oracle["energy"]) < (
                1e-7 if policy == "standard" else 1e-5
            )
            difference = np.asarray(result.forces) - oracle["forces"]
            assert np.max(np.abs(difference)) < (1e-6 if policy == "standard" else 1e-4)
            assert np.sqrt(np.mean(difference * difference)) < (
                3e-7 if policy == "standard" else 3e-5
            )
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize("selection", ("auto", "full", "partial", "refused"))
def test_fast_range_source_composes_with_strict_refinement(
    monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    """Reuse, partial coverage and capacity fallback retain independent gates.

    The range operator is selected by the execution plan, not the functional's
    name. FP32 cache applications must not masquerade as new recurrences or
    authorize strict refinement to consume the approximate source.
    """
    case = benchmark_cases()[CASE]
    monkeypatch.setenv(
        "GENERATIVEQC_KS_RANGE_RESIDENT_VALUES", "auto" if selection == "auto" else "1"
    )
    monkeypatch.setenv(
        "GENERATIVEQC_KS_RESIDENT_BUCKET_MASK",
        "0x1555" if selection == "partial" else "0xfffffff",
    )
    monkeypatch.setenv(
        "GENERATIVEQC_KS_RESIDENT_MAX_BYTES",
        "1" if selection == "refused" else str(1 << 30),
    )
    calculator = PrecisionCalculator(
        method="wb97m-v-rks",
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        initial_guess=None,
        max_iterations=180,
        policy="fast",
    )
    try:
        result = calculator.singlepoint(case.atoms, properties=("energy", "forces"))
    finally:
        calculator.clear_cache()

    assert (
        result.converged
        and result.precision_validation.status == "qualified_budget_fock"
    )
    assert result.precision_validation.solve_count == 1
    work = result.precision
    assert work["execution_retries"] == 0 and work["strict_stage_fock_builds"] >= 2
    assert any(
        row["name"] == "exchange_k"
        and row["compute"] == "fp32"
        and row["storage"] == "fp32"
        and row["count"] > 0
        for row in work["operators"]
    ) == (selection != "refused")
    assert any(
        row["name"] == "exchange_k"
        and row["compute"] == "fp64"
        and row["storage"] == "fp64"
        and row["count"] > 0
        for row in work["operators"]
    )
    oracle = _oracle("WB97M-V")
    delta = np.asarray(result.forces) - np.asarray(oracle["forces"])
    assert abs(result.energy - oracle["energy"]) <= 1e-5
    assert np.max(np.abs(delta)) <= 1e-4
    assert np.sqrt(np.mean(delta * delta)) <= 3e-5


@pytest.mark.parametrize("case_name", (CASE, "water-tetramer-def2-svp-spherical"))
@pytest.mark.parametrize("strict_tolerances", (False, True))
def test_fast_nonlocal_refinement_refreshes_then_reuses_strict_anchor(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    strict_tolerances: bool,
    record_property: Any,
) -> None:
    """Reuse a fresh strict anchor without publishing a provisional inner state.

    The production mixed budget must retain the shared outer solver for both
    molecular sizes. Budget proposals finish their frozen inner stage in FP32;
    explicitly strict tolerances retain the strict inner solver. The first
    strict Fock always replaces the mixed anchor. Independent moving-grid
    energy/force gates still apply to the complete returned endpoint.
    """
    monkeypatch.setenv("GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED", "1")
    case = benchmark_cases()[case_name]
    calculator = PrecisionCalculator(
        method="wb97m-v-rks",
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        initial_guess=None,
        max_iterations=180,
        policy="fast",
        **(
            {
                "energy_tolerance": 1e-10,
                "density_tolerance": 1e-8,
                "screening_tolerance": 1e-12,
            }
            if strict_tolerances
            else {}
        ),
    )
    try:
        result = calculator.singlepoint(case.atoms, properties=("energy", "forces"))
    finally:
        calculator.clear_cache()
    assert result.converged
    validation = result.precision_validation
    assert validation.status == "qualified_budget_fock" and validation.solve_count == 1
    assert result.precision["execution_retries"] == 0
    assert result.precision["fallback_count"] == 0
    history = result.ks_diagnostic.to_payload()["history"]
    scopes = {row["iteration"]: row["operator_scope"] for row in history}
    strict_iterations = [
        event["iteration"]
        for event in result.precision["scf_fock_timeline"]
        if event["kind"] == "strict_fock"
    ]
    assert strict_iterations and scopes[strict_iterations[0]] == "full-target"
    if strict_tolerances:
        assert any(
            scopes[iteration] == "provisional-frozen-vv10"
            for iteration in strict_iterations
        )
    else:
        assert any(
            event["kind"] == "mixed_fock"
            and scopes[event["iteration"]] == "provisional-frozen-vv10"
            for event in result.precision["scf_fock_timeline"]
        )
    assert all(row["operator_scope"] == "full-target" for row in history[-2:])
    for name, count in result.ks_diagnostic.nonlocal_work.items():
        record_property(name, count)
    oracle = _oracle("WB97M-V", case_name)
    difference = np.asarray(result.forces) - np.asarray(oracle["forces"])
    assert abs(result.energy - oracle["energy"]) <= validation.budget.energy_abs
    assert np.max(np.abs(difference)) <= validation.budget.force_max_abs
    assert np.sqrt(np.mean(difference * difference)) <= validation.budget.force_rms


@pytest.mark.parametrize(
    ("method", "functional"),
    (
        ("lda-rks", "LDA_X,LDA_C_PW"),
        ("pbe-rks", "PBE"),
        ("pbe0-rks", "PBE0"),
        ("b3lyp-rks", "B3LYP"),
        ("r2scan-rks", "R2SCAN"),
        ("m06-2x-rks", "M06-2X"),
        ("mn15-rks", "MN15"),
        ("wb97m-v-rks", "WB97M-V"),
    ),
)
def test_shared_fast_fock_complete_endpoint(
    method: str, functional: str, record_property: Any
) -> None:
    """Changing XC composition must not select another J/K precision policy."""
    case = benchmark_cases()[CASE]
    calculator = PrecisionCalculator(
        method=method,
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        initial_guess=None,
        max_iterations=180,
        policy="fast",
    )
    try:
        observed = calculator.singlepoint(case.atoms, properties=("energy", "forces"))
        report = observed.precision_validation
        assert observed.converged and observed.executed_backend == "cuda"
        assert report.status == "qualified_budget_fock"
        assert report.solve_count == 1 and report.errors == ()
        assert report.reference == "direct-fock-budget-v2/shared-module-qualification"
        assert calculator._candidate._density_tolerance == 1e-4
        work = observed.precision
        assert work["mixed_stage_fock_builds"] > 0
        assert work["strict_stage_fock_builds"] >= 2
        assert work["execution_retries"] == 0
        record_property("mixed_fock_builds", work["mixed_stage_fock_builds"])
        record_property("strict_fock_builds", work["strict_stage_fock_builds"])
        record_property("solve_seconds", report.solves[0].seconds)
        exchange = calculator._candidate.ks_options.execution_plan.exchange
        expected_k = bool(exchange)
        assert (
            any(
                row["name"] == "exchange_k"
                and row["compute"] == "fp32"
                and row["count"] > 0
                for row in work["operators"]
            )
            == expected_k
        )
        if any(term.operator != "full-range" for term in exchange):
            mixed_k = sum(
                row["count"]
                for row in work["operators"]
                if row["name"] == "exchange_k" and row["compute"] == "fp32"
            )
            record_property("mixed_k_applications", mixed_k)
            assert mixed_k > work["mixed_stage_fock_builds"]
            assert any(
                row["name"] == "exchange_k"
                and row["compute"] == "fp64"
                and row["count"] > 0
                for row in work["operators"]
            )
        if (
            calculator._candidate.ks_options.execution_plan.nonlocal_correlation
            is not None
        ):
            assert any(
                row["name"] == "nonlocal_correlation"
                and row["compute"] == "fp32"
                and row["accumulation"] == "fp64"
                and row["count"] > 0
                for row in work["operators"]
            )
        oracle = _oracle(functional)
        energy_error = abs(observed.energy - oracle["energy"])
        difference = np.asarray(observed.forces) - oracle["forces"]
        force_error = float(np.max(np.abs(difference)))
        force_rms = float(np.sqrt(np.mean(difference**2)))
        record_property("energy_error_Eh", energy_error)
        record_property("maximum_force_error_Eh_per_bohr", force_error)
        record_property("force_rms_Eh_per_bohr", force_rms)
        assert energy_error <= report.budget.energy_abs
        assert force_error <= report.budget.force_max_abs
        assert force_rms <= report.budget.force_rms
    finally:
        calculator.clear_cache()


def _strict_returned_work(result: Any, *, state_bound: bool) -> None:
    """Verify strict publication work instead of requiring an approximate proposal."""
    work = result.precision
    assert work["operator_work_counters_valid"] is True
    assert work["effective_bits"] == 64
    assert work["mixed_stage_fock_builds"] == 0
    assert work["strict_stage_fock_builds"] >= 1
    assert work["final_residual_audits"] >= 1
    if state_bound:
        assert result.warm_start_used and not result.warm_start_fallback
        identity = work["returned_state_identity"]
        assert identity
        bound = {
            event["kind"]
            for event in work["scf_fock_timeline"]
            if event["state"] == identity and event["count"] > 0
        }
        assert {"strict_fock", "final_audit"} <= bound


def _strict_recovery(result: Any) -> None:
    """A failed proposal may retain its completed native Standard fallback."""
    validation = result.precision_validation
    assert "budget_fock_failed_fp64_fallback" in validation.fallback_reasons
    assert validation.solves[0].role == "candidate"
    assert validation.solves[0].error is not None
    assert validation.solves[0].fock_builds is None
    assert all(
        solve.requested_precision == "fp64" and solve.error is None
        for solve in validation.solves[1:]
    )
    if validation.status == "observed_met":
        assert validation.solve_count <= 3
        assert any(solve.role == "fp64_audit" for solve in validation.solves)
    else:
        assert validation.status == "strict_standard_fallback"
        assert validation.solve_count == 2
        assert validation.solves[-1].role == "fp64_fallback"
        assert result.precision["requested_mode"] == "fp64"
        _strict_returned_work(result, state_bound=False)
    assert result.precision["mixed_stage_fock_builds"] == 0


@pytest.mark.parametrize("case_name", (CASE, "water-tetramer-def2-svp-spherical"))
@pytest.mark.parametrize(
    ("method", "functional"),
    (
        ("pbe-rks", "PBE"),
        ("pbe0-rks", "PBE0"),
        ("b3lyp-rks", "B3LYP"),
        ("r2scan-rks", "R2SCAN"),
        ("m06-2x-rks", "M06-2X"),
    ),
)
def test_budget_fock_keeps_native_fp64_force_owner(
    case_name: str,
    method: str,
    functional: str,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Any,
) -> None:
    """Relaxed Focks must not lose an already qualified native FP64 force body.

    The native prepared capability remains the authority. Forbid compatibility
    orchestration only for these independently gated, admitted complete graphs;
    unsupported graphs must retain their bounded compatibility consumer.
    A moved proposal may fail its final-state proof, just as with the strict
    compatibility consumer. Its recorded strict recovery is not FP32 success.
    """
    from generativeqc.batch import PreparedBatch

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("budget Fock lost the prepared native FP64 force consumer")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden)
    case = benchmark_cases()[case_name]
    calculator = PrecisionCalculator(
        method=method,
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        initial_guess=None,
        max_iterations=180,
        policy="fast",
    )
    try:
        moved = replace(
            case,
            atoms=tuple(
                (element, (position[0] + (0.01 if index == 1 else 0.0), *position[1:]))
                for index, (element, position) in enumerate(case.atoms)
            ),
        )
        for phase, current in (
            ("cold", case),
            ("artifact_replay", case),
            ("moved", moved),
        ):
            result = calculator.singlepoint(
                current.atoms, properties=("energy", "forces")
            )
            validation = result.precision_validation
            work = result.precision
            record_property(f"{phase}_precision_status", validation.status)
            if phase == "moved" and validation.status in (
                "observed_met",
                "strict_standard_fallback",
            ):
                _strict_recovery(result)
            else:
                assert validation.status == "qualified_budget_fock", (phase, validation)
                assert validation.solve_count == 1
                assert work["mixed_stage_fock_builds"] > 0
                assert work["strict_stage_fock_builds"] >= 2
                assert work["execution_retries"] == 0
            gradient = work.get("gradient") or {}
            assert not gradient.get("attempted_fp32_geometry_points", 0)
            assert not gradient.get("attempted_fp32_primitive_sources", 0)
            oracle = (
                reference(
                    case_name,
                    GRID,
                    4,
                    functional=functional,
                    backend="gpu4pyscf",
                    case_snapshot=current,
                )
                if phase == "moved"
                else _oracle(functional, case_name)
            )
            delta = np.asarray(result.forces) - np.asarray(oracle["forces"])
            assert abs(result.energy - oracle["energy"]) <= 1e-5
            assert np.max(np.abs(delta)) <= 1e-4
            assert np.sqrt(np.mean(delta * delta)) <= 3e-5
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize("case_name", (CASE, "water-tetramer-def2-svp-spherical"))
def test_budget_fock_prepared_force_lifetime(
    case_name: str, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    """Prepared warm/moved execution must keep native force ownership and identity."""
    from generativeqc.batch import PreparedBatch

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("prepared budget Fock lost its native FP64 force consumer")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden)
    case = benchmark_cases()[case_name]
    moved = replace(
        case,
        atoms=tuple(
            (element, (position[0] + (0.01 if index == 1 else 0.0), *position[1:]))
            for index, (element, position) in enumerate(case.atoms)
        ),
    )
    calculator = PrecisionCalculator(
        method="pbe0-rks",
        basis=case.generativeqc_basis,
        basis_representation=case.basis_representation,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        initial_guess=None,
        max_iterations=180,
        policy="fast",
    )
    try:
        with calculator.prepare_batch([case.atoms], warm_start=True) as batch:
            for phase, current in (("cold", case), ("warm", case), ("moved", moved)):
                coordinates = (
                    [[position for _, position in current.atoms]]
                    if phase == "moved"
                    else None
                )
                result = batch.execute(
                    coordinates, strict=True, properties=("energy", "forces")
                ).items[0]
                validation = result.precision_validation
                record_property(f"{phase}_precision_status", validation.status)
                assert validation.status in (
                    "qualified_budget_fock",
                    "qualified_budget_fock_strict_warm",
                    "observed_met",
                    "strict_standard_fallback",
                )
                assert validation.solve_count <= 3
                if validation.status == "qualified_budget_fock_strict_warm":
                    assert phase != "cold" and validation.solve_count == 1
                    _strict_returned_work(result, state_bound=True)
                elif validation.status in ("observed_met", "strict_standard_fallback"):
                    assert phase == "moved"
                    _strict_recovery(result)
                if phase == "cold":
                    assert validation.status == "qualified_budget_fock"
                    assert result.precision["mixed_stage_fock_builds"] > 0
                gradient = result.precision.get("gradient") or {}
                assert not gradient.get("attempted_fp32_geometry_points", 0)
                assert not gradient.get("attempted_fp32_primitive_sources", 0)
                oracle = (
                    reference(
                        case_name,
                        GRID,
                        4,
                        functional="PBE0",
                        backend="gpu4pyscf",
                        case_snapshot=current,
                    )
                    if phase == "moved"
                    else _oracle("PBE0", case_name)
                )
                delta = np.asarray(result.forces) - np.asarray(oracle["forces"])
                assert abs(result.energy - oracle["energy"]) <= 1e-5
                assert np.max(np.abs(delta)) <= 1e-4
                assert np.sqrt(np.mean(delta * delta)) <= 3e-5
    finally:
        calculator.clear_cache()
