"""Real prepared Fast cold/frozen/moved fleets with independent observables."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from generativeqc import Calculator, PrecisionCalculator, PrecisionPolicy
from generativeqc._warm_seed_native import capture_snapshot, seed_capacity
from generativeqc.accuracy import ObservableTarget, TargetAccuracy
from generativeqc.force_aware_numerics import TargetErrorBudget
from test_df_fast_public_cuda import auxiliary_bases
from test_df_fast_public_cuda import options as fitted_options
from test_hf_fast_cuda import oracle as hf_oracle
from test_hf_fast_cuda import settings as hf_settings
from test_r2scan3c_fast_cuda import oracle as composite_oracle
from test_r2scan3c_fast_cuda import settings as composite_settings
from test_readme_fast_cuda import GRID, options

from benchmarks._cases import benchmark_cases
from benchmarks.pbe0_precision import reference

requires_cuda = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)
CASE = "water-def2-svp-spherical"
METHODS = [
    (name, fitted)
    for name in ("PBE", "PBE0", "B3LYP", "R2SCAN", "M06-2X")
    for fitted in (False, True)
] + [("HF", False), ("R2SCAN-3C", False)]


def observe_seed_arrays(
    prepared: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
    """Keep the initial captures separate from actual restores in each replay."""
    history = prepared._history
    captured: dict[int, list[np.ndarray]] = {}
    restored: dict[int, list[np.ndarray]] = {}
    capture, suspend = history.capture, history.suspend
    suspend_audit, restore = history.suspend_audit, history.restore
    restore_candidate = history.restore_candidate_and_consume

    def read_arrays(batch: Any) -> list[np.ndarray]:
        snapshot = capture_snapshot(batch, seed_capacity(batch)[0])
        try:
            return snapshot.diagnostic_arrays()
        finally:
            snapshot.close()

    def observed_capture(slot: int, batch: Any, **kwargs: Any) -> None:
        capture(slot, batch, **kwargs)
        if slot not in captured:
            captured[slot] = read_arrays(batch)

    def observed_auditor_restore(slot: int, batch: Any, **kwargs: Any) -> None:
        restore(slot, batch, **kwargs)
        if slot != 0:
            restored[slot] = read_arrays(batch)

    def observed_candidate_restore(batch: Any, **kwargs: Any) -> None:
        """A successful cold resume does not restore a seed."""
        present = history.snapshots.query(0).present
        restore_candidate(batch, **kwargs)
        if present:
            restored[0] = read_arrays(batch)

    def observed_suspend(batch: Any, replay_bytes: int = 0) -> Any:
        initial = read_arrays(batch) if 0 not in captured else None
        transport = suspend(batch, replay_bytes=replay_bytes)
        if initial is not None:
            captured[0] = initial
        return transport

    def observed_audit_suspend(slot: int, batch: Any, **kwargs: Any) -> None:
        initial = read_arrays(batch) if slot not in captured else None
        suspend_audit(slot, batch, **kwargs)
        if initial is not None:
            captured[slot] = initial

    monkeypatch.setattr(history, "capture", observed_capture)
    monkeypatch.setattr(history, "suspend", observed_suspend)
    monkeypatch.setattr(history, "suspend_audit", observed_audit_suspend)
    monkeypatch.setattr(history, "restore", observed_auditor_restore)
    monkeypatch.setattr(
        history, "restore_candidate_and_consume", observed_candidate_restore
    )
    return captured, restored


def assert_frozen_seed_restored(
    captured: dict[int, list[np.ndarray]],
    restored: dict[int, list[np.ndarray]],
    slot: int,
) -> None:
    role = "candidate" if slot == 0 else "auditor"
    assert restored.get(slot), f"{role} seed was not restored in this replay"
    for initial, actual in zip(captured[slot], restored[slot], strict=True):
        np.testing.assert_array_equal(actual, initial)


@pytest.mark.parametrize("missing_slot", (0, 1), ids=("candidate", "auditor"))
def test_seed_observer_requires_fresh_role_restores(
    monkeypatch: pytest.MonkeyPatch, missing_slot: int
) -> None:
    """A suspend, a cold resume, and a preceding replay cannot prove restoration."""
    seed = SimpleNamespace(present=True)
    suspend = Mock(return_value=object())
    history = SimpleNamespace(
        snapshots=SimpleNamespace(query=lambda slot: seed),
        capture=Mock(),
        suspend=suspend,
        suspend_audit=Mock(),
        restore=Mock(),
        restore_candidate_and_consume=Mock(),
    )
    monkeypatch.setitem(globals(), "seed_capacity", lambda batch: (1, 0))
    monkeypatch.setitem(
        globals(),
        "capture_snapshot",
        lambda batch, capacity: SimpleNamespace(
            diagnostic_arrays=lambda: [np.array([batch])], close=Mock()
        ),
    )
    captured, restored = observe_seed_arrays(
        SimpleNamespace(_history=history), monkeypatch
    )
    assert history.suspend(10, replay_bytes=64) is suspend.return_value
    suspend.assert_called_with(10, replay_bytes=64)
    history.suspend_audit(1, 20)
    assert not restored

    for omitted in (None, missing_slot):
        restored.clear()
        seed.present = omitted != 0
        history.restore_candidate_and_consume(10, updates=False)
        if omitted != 1:
            history.restore(1, 20, updates=False)
        history.suspend(11)
        history.suspend_audit(1, 21)
        for slot in (0, 1):
            if slot == omitted:
                with pytest.raises(AssertionError, match="was not restored"):
                    assert_frozen_seed_restored(captured, restored, slot)
            else:
                assert_frozen_seed_restored(captured, restored, slot)


@requires_cuda
def test_hf_audit_replay_preserves_independent_frozen_history(monkeypatch: Any) -> None:
    """Warm both solvers separately and still execute a measured audit each time."""
    case_name = "water-tetramer-def2-svp-spherical"
    atoms = benchmark_cases()[case_name].atoms
    energy, forces = hf_oracle(case_name, atoms)
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    calculator = PrecisionCalculator(
        policy=PrecisionPolicy("fp64", target=target), **hf_settings(case_name)
    )
    try:
        with calculator.prepare_batch([atoms]) as prepared:
            captured, restored = observe_seed_arrays(prepared, monkeypatch)
            for replay in range(3):
                restored.clear()
                result = prepared.execute(strict=True, properties=("energy", "forces"))
                observed = result.items[0]
                assert observed.energy == pytest.approx(energy, abs=1e-7)
                np.testing.assert_allclose(observed.forces, forces, atol=1e-6, rtol=0)
                assert observed.precision_validation.solve_count == 2
                attempt = result.precision_validation["audit_calls"][0]
                assert attempt["completed"] and attempt["iterations"] > 0
                # Some HF owners expose no Fock census; keep it unknown.
                assert attempt["fock_builds"] is None or attempt["fock_builds"] > 0
                assert attempt["warm_start_used"] == bool(replay)
                assert result.precision_validation["audit_seed_bytes_retained"] > 0
                if replay == 0:
                    prepared.set_warm_start_updates(False)
                    assert captured.get(0) and captured.get(1)
                else:
                    assert_frozen_seed_restored(captured, restored, 0)
                    assert_frozen_seed_restored(captured, restored, 1)
    finally:
        calculator.clear_cache()


@requires_cuda
def test_hf_audit_seed_lease_respects_exact_native_capacity() -> None:
    """Budget cutoffs may retire audit history, not skip the independent audit."""
    atoms = benchmark_cases()[CASE].atoms
    energy, _ = hf_oracle(CASE, atoms)
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    calculator = PrecisionCalculator(
        policy=PrecisionPolicy("fp64", target=target), **hf_settings(CASE)
    )
    try:
        with calculator.prepare_batch([atoms]) as prepared:
            capacity, _ = seed_capacity(prepared._owner)
        assert capacity > 1
        with (
            calculator.prepare_batch(
                [atoms], maximum_seed_bytes=capacity - 1
            ) as prepared,
            pytest.raises(RuntimeError, match="maximum_seed_bytes"),
        ):
            prepared.execute(strict=True, properties=("energy",))
        with calculator.prepare_batch([atoms], maximum_seed_bytes=capacity) as prepared:
            for _ in range(2):
                result = prepared.execute(strict=True, properties=("energy",))
                assert result.items[0].energy == pytest.approx(energy, abs=1e-7)
                assert result.precision_validation["seed_bytes_retained"] > 0
                assert result.precision_validation["audit_seed_bytes_retained"] == 0
                audit = result.precision_validation["audit_calls"][0]
                assert audit["completed"] and not audit["warm_start_used"]
    finally:
        calculator.clear_cache()


def inputs(functional: str, fitted: bool) -> dict:
    """Keep model, grid and strict stopping controls identical between modes."""
    if functional == "HF":
        return hf_settings(CASE)
    if functional == "R2SCAN-3C":
        return composite_settings()
    return fitted_options(CASE, functional) if fitted else options(CASE, functional)


def oracle(functional: str, fitted: bool, atoms: Any) -> dict:
    """Use separately owned integrals, grid response and composite corrections."""
    if functional == "HF":
        energy, forces = hf_oracle(CASE, atoms)
        return {"energy": energy, "forces": forces}
    if functional == "R2SCAN-3C":
        return composite_oracle(CASE, atoms)
    auxiliary = auxiliary_bases(benchmark_cases()[CASE])[1] if fitted else None
    return reference(
        CASE, GRID, 4, functional=functional, auxiliary_basis=auxiliary, atoms=atoms
    )


def geometries() -> tuple:
    """Move a bond, not the whole molecule or just an invariant frame."""
    atoms = benchmark_cases()[CASE].atoms
    moved = tuple(
        (
            element,
            tuple(
                np.asarray(position)
                + ([0.003, -0.002, 0.001] if index == 1 else [0, 0, 0])
            ),
        )
        for index, (element, position) in enumerate(atoms)
    )
    return atoms, moved


def check(observed: Any, expected: dict, *, fast: bool) -> None:
    """Qualify complete forces more tightly than the default Fast allowances."""
    assert observed.succeeded and observed.converged
    assert observed.executed_backend == "cuda"
    assert abs(observed.energy - expected["energy"]) < 1e-7
    difference = observed.forces - np.asarray(expected["forces"])
    assert np.max(np.abs(difference)) < (1e-5 if fast else 1e-6)
    assert np.sqrt(np.mean(difference**2)) < 3e-6
    # Older HF owners expose only the precision census, not the KS per-item
    # total. Unknown counts must stay unknown, never estimated from iterations.
    if observed.ks_diagnostic is not None:
        assert observed.fock_builds is not None
    if observed.fock_builds is not None:
        assert observed.fock_builds > 0
    if fast:
        validation = observed.precision_validation
        assert validation.status in (
            "qualified_mixed_gradient",
            "qualified_budget_fock",
            "qualified_budget_fock_strict_warm",
            "strict_standard_fallback",
        )
        assert validation.solve_count == 1
        assert validation.solves[0].seconds is None
        if validation.status == "qualified_mixed_gradient":
            gradient = observed.precision["gradient"]
            assert gradient["returned_mode"] == "mixed"
            assert (
                gradient.get("attempted_fp32_geometry_points", 0) > 0
                or gradient.get("attempted_fp32_weighted_tasks", 0) > 0
            )
        elif validation.status == "qualified_budget_fock":
            assert observed.precision["mixed_stage_fock_builds"] > 0
            assert observed.precision["strict_stage_fock_builds"] >= 2
            assert observed.precision["final_residual_audits"] > 0
        else:
            assert observed.precision["mixed_stage_fock_builds"] == 0
            assert observed.precision["effective_bits"] == 64
        gradient = observed.precision.get("gradient") or {}
        if gradient.get("returned_mode") == "mixed":
            # Strict warm Focks may accompany a separately qualified mixed
            # derivative; preserve both scientific proofs in the public report.
            assert gradient["complete"]
            assert (
                validation.gradient_admission
                != "no-application-qualified-fp32-gradient-route"
            )
            assert (
                gradient.get("attempted_fp32_geometry_points", 0) > 0
                or (gradient.get("attempted_fp32_weighted_tasks") or 0) > 0
            )


@requires_cuda
@pytest.mark.parametrize("functional,fitted", METHODS)
def test_prepared_fast_frozen_and_moved_independent_endpoints(
    functional: str, fitted: bool, monkeypatch: Any
) -> None:
    """One fleet per mode; every replay retains its own post-cold/move density."""
    atoms, moved = geometries()
    expected = [oracle(functional, fitted, geometry) for geometry in (atoms, moved)]

    def no_scalar_replay(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            "prepared Fast must execute a native fleet, not scalar replay"
        )

    monkeypatch.setattr(Calculator, "singlepoint", no_scalar_replay)
    settings = inputs(functional, fitted)
    for fast in (False, True):
        calculator = (
            PrecisionCalculator(policy="fast", **settings)
            if fast
            else Calculator(precision="fp64", **settings)
        )
        try:
            with calculator.prepare_batch([atoms]) as prepared:
                native_owner = prepared._owner if fast else prepared
                for geometry_index, geometry in enumerate((atoms, moved)):
                    prepared.set_warm_start_updates(True)
                    coordinates = (
                        None
                        if geometry_index == 0
                        else [np.asarray([position for _, position in geometry])]
                    )
                    for replay in range(3):
                        result = prepared.execute(
                            coordinates, strict=True, properties=("energy", "forces")
                        )
                        observed = result.items[0]
                        check(observed, expected[geometry_index], fast=fast)
                        if replay:
                            assert observed.warm_start_used
                        if fast:
                            assert prepared._owner is native_owner
                            assert result.precision_validation["audit_calls"] == []
                            assert (
                                result.precision_validation["seed_bytes_retained"] == 0
                            )
                        if replay == 0:
                            prepared.set_warm_start_updates(False)
        finally:
            calculator.clear_cache()


@requires_cuda
def test_fitted_energy_audit_restores_only_candidate_frozen_density(
    monkeypatch: Any,
) -> None:
    """The historical HF seed ABI really restores KS, including source geometry."""
    atoms, moved = geometries()
    expected = oracle("PBE0", True, moved)
    # Explicit targets continue to exercise independent audit ownership even
    # when the default Fast request can retain a completed Standard endpoint.
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    calculator = PrecisionCalculator(
        policy=PrecisionPolicy("fast", target=target), **inputs("PBE0", True)
    )
    try:
        with calculator.prepare_batch([atoms]) as prepared:
            captured, restored = observe_seed_arrays(prepared, monkeypatch)
            prepared.execute(strict=True)
            prepared.set_warm_start_updates(False)
            assert captured.get(0)
            restored.clear()
            energy = prepared.execute(properties=("energy",), strict=True)
            assert energy.items[0].forces is None
            assert (energy.items[0].precision or {}).get("gradient") is None
            assert energy.items[0].precision_validation.status == "observed_met"
            assert len(energy.precision_validation["audit_calls"]) == 1
            assert prepared._owner is None
            assert energy.precision_validation["seed_bytes_retained"] > 0
            assert_frozen_seed_restored(captured, restored, 0)
            restored.clear()
            result = prepared.execute(
                [np.asarray([position for _, position in moved])],
                strict=True,
                properties=("energy", "forces"),
            )
            check(result.items[0], expected, fast=False)
            assert result.items[0].precision_validation.status == "observed_met"
            assert result.items[0].warm_start_used
            assert_frozen_seed_restored(captured, restored, 0)
    finally:
        calculator.clear_cache()


@requires_cuda
def test_tight_budget_audits_survive_real_failed_neighbor() -> None:
    atoms, moved = geometries()
    policy = PrecisionPolicy("fast", budget=TargetErrorBudget(1e-8, 1e-7, 3e-8))
    calculator = PrecisionCalculator(policy=policy, **inputs("PBE0", True))
    try:
        with calculator.prepare_batch([atoms, atoms]) as prepared:
            result = prepared.execute(
                [np.zeros(1), np.asarray([position for _, position in moved])]
            )
            assert result.failure_indices == (0,)
            assert result.items[0].precision_validation is None
            assert result.items[0].forces is None
            assert result.items[1].precision_validation.status == "observed_met"
            assert result.items[1].precision_validation.solve_count == 2
            assert result.precision_validation["audit_calls"][0]["index"] == 1
            assert prepared._owner is None
            prepared.clear_warm_starts()
            with pytest.raises(RuntimeError, match="batched item failures: 0"):
                prepared.execute([np.zeros(1), None], strict=True)
    finally:
        calculator.clear_cache()


@requires_cuda
@pytest.mark.parametrize("functional", ("PBE", "PBE0"))
@pytest.mark.parametrize("case_name", (CASE, "water-tetramer-def2-svp-spherical"))
def test_application_fast_does_not_perturb_converged_frozen_seeds(
    functional: str, case_name: str
) -> None:
    """Retain cold FP32 work without manufacturing a new warm SCF trajectory."""
    case = benchmark_cases()[case_name]
    settings = options(case_name, functional)
    settings.update(energy_tolerance=1e-12, density_tolerance=1e-10)
    expected = reference(case_name, GRID, 4, functional=functional)
    calculator = PrecisionCalculator(policy="fast", **settings)
    try:
        with calculator.prepare_batch([case.atoms]) as prepared:
            cold = prepared.execute(strict=True).items[0]
            check(cold, expected, fast=True)
            assert cold.precision["mixed_stage_fock_builds"] > 0
            prepared.set_warm_start_updates(False)
            for _ in range(2):
                result = prepared.execute(strict=True).items[0]
                check(result, expected, fast=True)
                assert result.warm_start_used and not result.warm_start_fallback
                assert result.precision["mixed_stage_fock_builds"] == 0
                assert result.precision["strict_stage_fock_builds"] > 0
                assert not result.precision["strict_refinement_applied"]
                assert result.fock_builds <= 2
                assert result.physical_residual_rms < 1e-9
    finally:
        calculator.clear_cache()
