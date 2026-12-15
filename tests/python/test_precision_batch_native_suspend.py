"""Real CPU candidate leases retire in the native precision transaction."""

from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, PrecisionCalculator, PrecisionPolicy
from generativeqc._precision_batch import _seed_identity
from generativeqc.accuracy import ObservableTarget, TargetAccuracy

H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))
PBE_H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))


def calculator() -> PrecisionCalculator:
    """Require independent audits so the candidate actually suspends."""
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    return PrecisionCalculator(
        method="rhf", basis="sto-3g", policy=PrecisionPolicy("fp64", target=target)
    )


def pbe_calculator() -> PrecisionCalculator:
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
    )
    return PrecisionCalculator(
        method="pbe-rks",
        basis="sto-3g",
        policy=PrecisionPolicy("fp64", target=target),
    )


def test_native_cpu_d3_receipt_follows_candidate_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport-only receipt can survive retirement of its native batch."""
    from generativeqc import GridSpec, KsOptions
    from generativeqc._named_ks import NativeKsDispersion
    from generativeqc._precision_batch import _native_suspend_admitted

    facade = PrecisionCalculator(
        method="pbe-d3(bj)-rks",
        device="cpu",
        basis="sto-3g",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        policy=PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
            ),
        ),
    )
    moved = np.asarray(((0.0, 0.0, -0.66), (0.08, 0.0, 0.79)))
    with facade.prepare_batch([H2]) as prepared:
        owner = prepared._owner
        receipt = owner._native_dispersion
        assert isinstance(receipt, NativeKsDispersion)
        with monkeypatch.context() as patch:
            patch.setattr(owner, "_dispersion_batch", object())
            assert not _native_suspend_admitted(owner)

        def forbidden(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail(
                "qualified native D3 unexpectedly created a compatibility owner"
            )

        monkeypatch.setattr(NativeKsDispersion, "compatibility_owner", forbidden)
        results = []
        for coordinates in (None, None, [moved], [moved]):
            outcome = prepared.execute(
                coordinates, properties=("energy", "forces"), strict=True
            )
            item = outcome.items[0]
            assert outcome.precision_validation["audit_calls"][0]["completed"]
            assert prepared._replay_owner is owner and not owner._batch.value
            assert prepared._history.replay_bytes > 0
            assert (
                owner._native_dispersion is receipt and owner._dispersion_batch is None
            )
            assert item.dispersion.ok
            assert item.forces is not None and np.isfinite(item.forces).all()
            results.append(item)
        assert results[0].energy != results[2].energy
        assert results[0].dispersion.energy != results[2].dispersion.energy
        for first, warm in ((results[0], results[1]), (results[2], results[3])):
            assert first.energy == pytest.approx(warm.energy, abs=1e-10)
            np.testing.assert_allclose(first.forces, warm.forces, atol=1e-9, rtol=0)


@pytest.mark.parametrize("force_verification", (False, True))
def test_native_cpu_d3_independent_auditor_uses_frozen_recipe(
    monkeypatch: pytest.MonkeyPatch, force_verification: bool
) -> None:
    """Rebuild D3 inside the strict auditor without Python-side model setup."""
    from dataclasses import replace

    from generativeqc import GridSpec, KsOptions, _precision_batch
    from generativeqc._named_ks import NativeKsDispersion
    from generativeqc.batch import PreparedBatch

    facade = PrecisionCalculator(
        method="pbe-d3(bj)-rks",
        device="cpu",
        basis="sto-3g",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        policy=PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
            ),
        ),
    )
    moved = np.asarray(((0.0, 0.0, -0.66), (0.08, 0.0, 0.79)))
    requested = frozenset(("energy", "forces"))
    with facade.prepare_batch([H2]) as prepared:
        candidate_owner = prepared._owner
        candidate_receipt = candidate_owner._native_dispersion
        assert isinstance(candidate_receipt, NativeKsDispersion)
        prepared_auditors = []
        result_owners = []
        prepared_controls = []
        original_prepare = prepared._history.snapshots.prepare_auditor
        original_native_prepare = prepared._prepare_native_auditor
        original_result = NativeKsDispersion.result
        original_identity = _precision_batch._model_identity
        original_validate = prepared._validate_item
        identity_calls = 0

        def observe_prepare(
            source: Any, identity: bytes, index: int, role: Any, coordinates: Any
        ) -> Any:
            prepared_auditors.append((index, role, tuple(coordinates)))
            return original_prepare(source, identity, index, role, coordinates)

        def observe_native_prepare(
            index: int,
            atoms: Any,
            properties: frozenset[str],
            *,
            tighter: bool,
        ) -> Any:
            reference = original_native_prepare(
                index, atoms, properties, tighter=tighter
            )
            assert reference is not None
            assert reference.owner._calculator is candidate_owner._calculator
            prepared_controls.append((tighter, *reference.tolerances))
            return reference

        def observe_result(receipt: Any, index: int, gradients: bool) -> Any:
            result_owners.append((receipt.batch, receipt.batch._batch.value))
            return original_result(receipt, index, gradients)

        def candidate_identity(*args: Any, **kwargs: Any) -> str:
            nonlocal identity_calls
            identity_calls += 1
            if identity_calls > 1:
                pytest.fail("auditor rebuilt the scientific model identity in Python")
            return original_identity(*args, **kwargs)

        def forbidden_prepare(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("native D3 auditor called Calculator.prepare_batch")

        def forbidden_reference(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("native D3 auditor reconstructed an independent Calculator")

        def forbidden_force(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("native D3 auditor escaped to Python force planning")

        def inaccurate_candidate(item: Any, *args: Any, **kwargs: Any) -> Any:
            """Request the verification role without changing the auditor's physics."""
            return original_validate(
                replace(item, energy=item.energy + 1e-4), *args, **kwargs
            )

        with monkeypatch.context() as patch:
            patch.setattr(
                prepared._history.snapshots, "prepare_auditor", observe_prepare
            )
            patch.setattr(prepared, "_prepare_native_auditor", observe_native_prepare)
            patch.setattr(facade, "_reference", forbidden_reference)
            patch.setattr(NativeKsDispersion, "result", observe_result)
            patch.setattr(Calculator, "prepare_batch", forbidden_prepare)
            patch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden_force)
            patch.setattr(_precision_batch, "_model_identity", candidate_identity)
            if force_verification:
                patch.setattr(prepared, "_validate_item", inaccurate_candidate)
            result = prepared.execute([moved], properties=requested, strict=True)

            assert identity_calls == 1
            assert [int(role) for _, role, _ in prepared_auditors] == (
                [0, 1] if force_verification else [0]
            )
            assert all(index == 0 for index, _, _ in prepared_auditors)
            for _, _, coordinates in prepared_auditors:
                np.testing.assert_array_equal(
                    np.asarray(coordinates).reshape(-1, 3), moved
                )
            assert [role for role, *_ in prepared_controls] == (
                [False, True] if force_verification else [False]
            )
            if force_verification:
                assert prepared_controls[1][1] < prepared_controls[0][1]
                assert prepared_controls[1][2] < prepared_controls[0][2]
                assert prepared_controls[1][3] < prepared_controls[0][3]
            assert [
                call["role"] for call in result.precision_validation["audit_calls"]
            ] == (
                ["fp64_audit", "fp64_fallback_verification"]
                if force_verification
                else ["fp64_audit"]
            )
            assert all(
                call["completed"] for call in result.precision_validation["audit_calls"]
            )
            assert all(
                not call["warm_start_used"]
                for call in result.precision_validation["audit_calls"]
            )
            assert prepared._history.snapshots.query(1).present
            assert candidate_owner._native_dispersion is candidate_receipt
            assert prepared._replay_owner is candidate_owner
            auditor_owners = [
                owner
                for owner, handle in result_owners
                if owner is not candidate_owner and handle
            ]
            assert auditor_owners
            assert all(
                not owner._batch.value and owner._native_dispersion is None
                for owner in auditor_owners
            )
            item = result.items[0]
            assert item.dispersion is not None and item.dispersion.ok
            assert item.dispersion.gradient is not None
            assert item.forces is not None and np.isfinite(item.forces).all()

    oracle = Calculator(
        method="pbe-d3(bj)-rks",
        device="cpu",
        basis="sto-3g",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    reference = oracle.singlepoint(
        [(1, tuple(position)) for position in moved], properties=("energy",)
    )
    assert item.energy == pytest.approx(reference.energy, abs=1e-8, rel=0)
    step = 2e-4
    energies = []
    for displacement in (-step, step):
        positions = moved.copy()
        positions[1, 2] += displacement
        displaced = [(1, tuple(position)) for position in positions]
        energies.append(oracle.singlepoint(displaced, properties=("energy",)).energy)
    finite_difference_force = -(energies[1] - energies[0]) / (2 * step)
    assert item.forces[1, 2] == pytest.approx(finite_difference_force, abs=3e-6)


def test_candidate_suspend_consumes_batch_and_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native transaction consumes the handle; Python closes its context only."""
    with calculator().prepare_batch([H2]) as prepared:
        owner = prepared._owner
        address = owner._batch.value
        destroy = owner._library.generativeqc_batch_destroy

        def reject_python_candidate_destroy(handle: Any) -> None:
            if owner._batch.value:
                assert handle.value != address, (
                    "candidate released by the Python destructor"
                )
            destroy(handle)

        with monkeypatch.context() as patch:
            patch.setattr(
                owner._library,
                "generativeqc_batch_destroy",
                reject_python_candidate_destroy,
            )
            cold = prepared.execute(properties=("energy",), strict=True)
        assert not owner._batch.value
        assert prepared._owner is None and prepared._history.metadata[0] is not None
        assert prepared._replay_owner is owner and prepared._history.replay_bytes > 0
        assert cold.items[0].energy == pytest.approx(-1.11671432517577, abs=2e-10)
        assert not cold.precision_validation["audit_calls"][0]["warm_start_used"]

        warm = prepared.execute(properties=("energy",), strict=True)
        assert warm.items[0].energy == pytest.approx(cold.items[0].energy, abs=1e-12)
        assert warm.precision_validation["audit_calls"][0]["warm_start_used"]
    assert not owner._context.value


def test_candidate_suspend_capacity_refusal_preserves_live_batch() -> None:
    """A rejected native capture keeps the source and facade metadata unchanged."""
    with calculator().prepare_batch([H2], maximum_seed_bytes=0) as prepared:
        owner = prepared._owner
        address = owner._batch.value
        result = prepared.execute(properties=("energy",))
        assert not result.succeeded and result.failure_indices == (0,)
        assert "maximum_seed_bytes" in result.items[0].status_message
        assert prepared._owner is owner and owner._batch.value == address
        assert prepared._history.metadata[0] is None
        assert not prepared._history.snapshots.query(0).present
        assert owner.execute(properties=("energy",), strict=True).succeeded


def test_auditor_suspend_consumes_only_its_batch_and_retains_own_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native auditor capture owns batch destruction without merging history slots."""
    with calculator().prepare_batch([H2]) as prepared:
        history = prepared._history
        candidate_identity = _seed_identity(prepared._owner)
        observed_audits = []
        python_captures = []
        python_batch_destroys = []
        original_suspend = history.suspend_audit
        original_capture = history.capture
        destroy = prepared._calculator._library.generativeqc_batch_destroy

        def observe_suspend(slot: int, owner: Any, **kwargs: Any) -> None:
            identity = _seed_identity(owner)
            handle = owner._batch.value
            original_suspend(slot, owner, **kwargs)
            observed_audits.append((slot, owner, identity, handle))

        def observe_capture(slot: int, owner: Any, **kwargs: Any) -> None:
            python_captures.append(slot)
            original_capture(slot, owner, **kwargs)

        def observe_python_destroy(handle: Any) -> None:
            python_batch_destroys.append(handle.value)
            destroy(handle)

        monkeypatch.setattr(history, "suspend_audit", observe_suspend)
        monkeypatch.setattr(history, "capture", observe_capture)
        monkeypatch.setattr(
            prepared._calculator._library,
            "generativeqc_batch_destroy",
            observe_python_destroy,
        )

        first = prepared.execute(properties=("energy",), strict=True)
        assert first.succeeded
        assert len(observed_audits) == 1
        assert not python_captures
        slot, auditor, audit_identity, address = observed_audits[0]
        assert slot == 1 and address
        assert not auditor._batch.value and not auditor._context.value
        assert address not in python_batch_destroys
        assert history.snapshots.query(0, candidate_identity).identity_matches
        assert history.snapshots.query(slot, audit_identity).identity_matches

        second = prepared.execute(properties=("energy",), strict=True)
        assert second.succeeded
        assert second.precision_validation["audit_calls"][0]["warm_start_used"]
        assert len(observed_audits) == 2
        assert len({entry[2] for entry in observed_audits}) == 1
        assert not python_batch_destroys


def test_missing_suspension_protocol_refuses_before_candidate_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A selected runtime cannot silently choose facade-managed suspension."""
    with calculator().prepare_batch([H2]) as prepared:
        owner = prepared._owner
        monkeypatch.setattr(
            owner._library,
            "generativeqc_internal_precision_seed_history_suspend_v1",
            None,
        )

        def forbidden(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("candidate executed without selected suspension protocol")

        monkeypatch.setattr(owner, "execute", forbidden)
        with pytest.raises(RuntimeError, match="lacks precision candidate suspension"):
            prepared.execute(properties=("energy",), strict=True)
        assert owner._batch.value and prepared._history.metadata[0] is None


def test_missing_auditor_suspend_abi_refuses_before_candidate_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The active pre-release ABI has no legacy Python-managed fallback."""
    with calculator().prepare_batch([H2]) as prepared:
        owner = prepared._owner
        monkeypatch.setattr(
            owner._library,
            "generativeqc_internal_precision_seed_history_suspend_audit_v1",
            None,
        )

        def forbidden(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("candidate executed without the auditor suspension ABI")

        monkeypatch.setattr(owner, "execute", forbidden)
        with pytest.raises(RuntimeError, match="lacks precision auditor suspension"):
            prepared.execute(properties=("energy",), strict=True)
        assert owner._batch.value and prepared._owner is owner
        assert prepared._history.metadata == [None, None]
        assert not prepared._history.snapshots.query(0).present
        assert not prepared._history.snapshots.query(1).present


@pytest.mark.parametrize("method", ["pbe-rks", "lda-uks", "pbe-uks"])
def test_native_ks_auditor_uses_frozen_recipe_for_moved_force(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """The admitted audit executes its detached native plan, not Python prep."""
    from generativeqc import _precision_batch
    from generativeqc.batch import PreparedBatch

    multiplicity = 2 if method.endswith("uks") else 1
    atoms = PBE_H2
    coordinates = ((0.0, 0.0, -0.66), (0.08, 0.0, 0.79))
    if multiplicity == 2:
        atoms += ((1, (1.7, 0.2, 0.15)),)
        coordinates += ((1.71, 0.2, 0.151),)
    moved = np.asarray(coordinates)
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
    )
    facade = PrecisionCalculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        policy=PrecisionPolicy("fp64", target=target),
    )
    with facade.prepare_batch([atoms], multiplicities=[multiplicity]) as prepared:
        native_preparations = []
        original_prepare = prepared._history.snapshots.prepare_auditor

        def observe_prepare(
            source: Any, identity: bytes, index: int, role: Any, xyz: Any
        ) -> Any:
            native_preparations.append((index, role, tuple(xyz)))
            return original_prepare(source, identity, index, role, xyz)

        original_identity = _precision_batch._model_identity
        identity_calls = 0

        def candidate_identity(*args: Any, **kwargs: Any) -> str:
            nonlocal identity_calls
            identity_calls += 1
            if identity_calls > 1:
                pytest.fail("auditor rebuilt its Python scientific model identity")
            return original_identity(*args, **kwargs)

        def forbidden_prepare(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("admitted native auditor called Calculator.prepare_batch")

        def forbidden_force(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("admitted native auditor escaped to Python force planning")

        monkeypatch.setattr(
            prepared._history.snapshots, "prepare_auditor", observe_prepare
        )
        monkeypatch.setattr(_precision_batch, "_model_identity", candidate_identity)
        monkeypatch.setattr(Calculator, "prepare_batch", forbidden_prepare)
        monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden_force)
        result = prepared.execute([moved], properties=("energy", "forces"), strict=True)

        assert identity_calls == 1
        assert len(native_preparations) == 1
        index, role, coordinates = native_preparations[0]
        assert index == 0 and int(role) == 0
        np.testing.assert_array_equal(np.asarray(coordinates).reshape(-1, 3), moved)
        assert result.precision_validation["audit_calls"][0]["completed"]
        assert result.items[0].forces is not None
        assert np.isfinite(result.items[0].forces).all()

    monkeypatch.undo()
    oracle = Calculator(
        method=method, basis="sto-3g", device="cpu", density_fitting="none"
    )
    step = 2e-4
    energies = []
    for displacement in (-step, step):
        positions = moved.copy()
        positions[1, 2] += displacement
        displaced = [
            (atom[0], tuple(point))
            for atom, point in zip(atoms, positions, strict=True)
        ]
        energies.append(
            oracle.singlepoint(
                displaced, multiplicity=multiplicity, properties=("energy",)
            ).energy
        )
    finite_difference_force = -(energies[1] - energies[0]) / (2 * step)
    np.testing.assert_allclose(
        result.items[0].forces[1, 2], finite_difference_force, atol=3e-6, rtol=0
    )


def test_native_auditor_roles_have_distinct_controls_and_failure_atomicity() -> None:
    """Role-specific controls and stale-recipe rejection preserve seed history."""
    import ctypes as ct

    from generativeqc import Atom, _native
    from generativeqc._metadata_native import bind
    from generativeqc._precision_seed_history import _PREPARE_AUDITOR, _AuditControls
    from generativeqc._precision_seed_lease import AuditSeedAction, AuditSeedRole
    from generativeqc.batch import PreparedBatch

    facade = pbe_calculator()
    moved = ((0.0, 0.0, -0.66), (0.08, 0.0, 0.79))
    moved_atoms = tuple(Atom(1, position) for position in moved)
    coordinates = tuple(value for atom in moved for value in atom)
    with facade.prepare_batch([PBE_H2]) as prepared:
        candidate = prepared._owner
        assert candidate.execute(strict=True, properties=("energy", "forces")).succeeded
        prepared._suspend_candidate()
        source = prepared._replay_owner
        assert source is not None
        candidate_identity = _seed_identity(source)
        snapshots = prepared._history.snapshots
        prepare = bind(
            source._library,
            "generativeqc_internal_precision_seed_history_prepare_auditor_v1",
            _PREPARE_AUDITOR,
        )
        assert prepare is not None
        values = (ct.c_double * len(coordinates))(*coordinates)
        controls = _AuditControls(
            ct.sizeof(_AuditControls), _native.ABI_VERSION, 0, 0, 7.0, 8.0, 9.0
        )
        before = bytes(controls)
        failed_batch = ct.c_void_p()
        status = prepare(
            snapshots._handle,
            source._context,
            b"stale-candidate-identity",
            0,
            int(AuditSeedRole.AUDIT),
            values,
            len(coordinates),
            ct.byref(controls),
            ct.byref(failed_batch),
        )
        assert status == _native.STATUS_INVALID_ARGUMENT
        assert not failed_batch.value and bytes(controls) == before
        assert snapshots.query(0, candidate_identity).identity_matches

        results = {}
        identities = {}
        controls_by_role = {}
        for role in (AuditSeedRole.AUDIT, AuditSeedRole.FALLBACK_VERIFICATION):
            native_batch, native_controls = snapshots.prepare_auditor(
                source, candidate_identity, 0, role, coordinates
            )
            owner = PreparedBatch._from_native_precision_auditor(
                source,
                native_batch,
                0,
                moved_atoms,
                audit_role=int(role),
                audit_tolerances=(
                    native_controls.energy_tolerance,
                    native_controls.density_tolerance,
                    native_controls.screening_tolerance,
                ),
            )
            controls_by_role[role] = native_controls
            seed_identity = _seed_identity(owner)
            identities[role] = seed_identity
            action = snapshots.audit_action(1, role, seed_identity)
            if role == AuditSeedRole.AUDIT:
                assert action == AuditSeedAction.COLD
            else:
                assert action == AuditSeedAction.DROP_STALE
                assert snapshots.query(
                    1, identities[AuditSeedRole.AUDIT]
                ).identity_matches
            results[role] = owner.execute(
                strict=True, properties=("energy", "forces")
            ).items[0]
            if role == AuditSeedRole.AUDIT:
                prepared._history.suspend_audit(1, owner)
                assert snapshots.query(1, seed_identity).identity_matches
            else:
                owner.close()

        assert (
            identities[AuditSeedRole.AUDIT]
            != identities[AuditSeedRole.FALLBACK_VERIFICATION]
        )
        strict = controls_by_role[AuditSeedRole.AUDIT]
        tighter = controls_by_role[AuditSeedRole.FALLBACK_VERIFICATION]
        assert tighter.energy_tolerance == pytest.approx(strict.energy_tolerance * 0.1)
        assert tighter.density_tolerance == pytest.approx(
            strict.density_tolerance * 0.1
        )
        assert tighter.screening_tolerance == pytest.approx(
            strict.screening_tolerance * 0.1
        )
        assert results[AuditSeedRole.AUDIT].succeeded
        assert results[AuditSeedRole.FALLBACK_VERIFICATION].succeeded
        np.testing.assert_allclose(
            results[AuditSeedRole.AUDIT].forces,
            results[AuditSeedRole.FALLBACK_VERIFICATION].forces,
            atol=2e-9,
            rtol=0,
        )
        assert snapshots.query(0, candidate_identity).identity_matches
        assert snapshots.query(1, identities[AuditSeedRole.AUDIT]).identity_matches


@pytest.mark.parametrize(
    "method,fitted,aux_basis,properties",
    [
        ("rhf", False, None, ("energy", "forces")),
        ("rhf", True, "def2-svp", ("energy", "forces")),
        ("uhf", False, None, ("energy", "forces")),
        ("pbe-rks", True, "def2-svp", ("energy", "forces")),
        ("pbe0-rks", False, None, ("energy", "forces")),
        ("b3lyp-d3(bj)-rks", False, None, ("energy", "forces")),
        ("pbe-d4-rks", False, None, ("energy",)),
        ("r2scan-3c", False, None, ("energy", "forces")),
        ("pbe-rks", False, None, ("energy",)),
    ],
)
def test_native_auditor_covers_cpu_hf_fitted_hybrid_corrected_and_energy_only(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    fitted: bool,
    aux_basis: str | None,
    properties: tuple[str, ...],
) -> None:
    """CPU HF, fitted KS, hybrids, D4/r2SCAN-3c, and energy-only use native auditors."""
    from generativeqc import GridSpec, KsOptions

    unrestricted = method == "uhf"
    multiplicity = 2 if unrestricted else 1
    atoms = (
        ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)), (1, (1.7, 0.2, 0.15)))
        if unrestricted
        else PBE_H2
    )
    moved = np.asarray(
        ((0.0, 0.0, -0.66), (0.08, 0.0, 0.79), (1.71, 0.2, 0.151))
        if unrestricted
        else ((0.0, 0.0, -0.66), (0.08, 0.0, 0.79))
    )
    kwargs: dict[str, Any] = {
        "method": method,
        "device": "cpu",
        "density_fitting": "cpu" if fitted else "none",
        "initial_guess": None,
        "policy": PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
            ),
        ),
    }
    if method != "r2scan-3c":
        kwargs["basis"] = "sto-3g"
    if aux_basis is not None:
        kwargs["auxiliary_basis"] = aux_basis
    if method not in ("rhf", "uhf"):
        kwargs["ks_options"] = KsOptions(grid=GridSpec(12, 6, 12))

    facade = PrecisionCalculator(**kwargs)
    with facade.prepare_batch([atoms], multiplicities=[multiplicity]) as prepared:
        auditor_calls = []
        original_prepare = prepared._history.snapshots.prepare_auditor

        def observe_prepare(*args: Any, **kw: Any) -> Any:
            auditor_calls.append(args[2])
            return original_prepare(*args, **kw)

        def forbidden_prepare(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail(
                f"native auditor for {method} (fitted={fitted}) called Python prepare_batch"
            )

        monkeypatch.setattr(
            prepared._history.snapshots, "prepare_auditor", observe_prepare
        )
        monkeypatch.setattr(Calculator, "prepare_batch", forbidden_prepare)

        first = prepared.execute([moved], properties=properties, strict=True)
        assert first.succeeded
        assert len(auditor_calls) == 1
        assert first.precision_validation["audit_calls"][0]["completed"]
        if "forces" in properties:
            assert first.items[0].forces is not None
            assert np.isfinite(first.items[0].forces).all()
        else:
            assert first.items[0].forces is None
        if method == "r2scan-3c":
            assert first.items[0].dispersion is not None
            assert first.items[0].dispersion.ok

        # Warm replay reuses both native candidate recipe and native auditor seed.
        second = prepared.execute([moved], properties=properties, strict=True)
        assert second.succeeded
        assert len(auditor_calls) == 2
        assert second.precision_validation["audit_calls"][0]["warm_start_used"]
        assert second.items[0].energy == pytest.approx(first.items[0].energy, abs=1e-10)
        if "forces" in properties:
            np.testing.assert_allclose(
                second.items[0].forces, first.items[0].forces, atol=1e-9, rtol=0
            )


def test_native_auditor_covers_cpu_scalar_ecp_ks() -> None:
    """PreparedPrecisionBatch keeps its explicit ECP model-identity boundary,
    while the native KS recipe/auditor transaction handles scalar ECP directly."""
    from generativeqc import Atom, GridSpec, KsOptions
    from generativeqc._precision_seed_history import PairedSeedSnapshots
    from generativeqc._precision_seed_lease import AuditSeedRole
    from generativeqc.batch import PreparedBatch
    from test_ecp import fixture as ecp_fixture

    atoms, basis, _ = ecp_fixture()
    moved = np.asarray([atom[1] for atom in atoms], dtype=np.float64)
    moved[1, 2] += 0.05
    moved_atoms = tuple(
        Atom.from_value((atom[0], tuple(pos)))
        for atom, pos in zip(atoms, moved, strict=True)
    )
    facade = PrecisionCalculator(
        method="pbe-rks",
        basis=basis,
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        policy=PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
            ),
        ),
    )
    with pytest.raises(NotImplementedError, match="ECP model identity"):
        facade.prepare_batch([atoms])

    candidate = Calculator(
        method="pbe-rks",
        basis=basis,
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    snapshots = PairedSeedSnapshots(candidate._library, 1, 256 << 20)
    try:
        with candidate.prepare_batch([atoms]) as batch:
            assert batch.execute(strict=True, properties=("energy", "forces")).succeeded
            replay_bytes = snapshots.replay_bytes(batch)
            assert replay_bytes > 0
            identity = _seed_identity(batch)
            snapshots.suspend(batch, identity, 256 << 20, replay_bytes=replay_bytes)
            coordinates = tuple(float(v) for v in moved.reshape(-1))
            prepared = snapshots.prepare_auditor(
                batch, identity, 0, AuditSeedRole.AUDIT, coordinates
            )
            assert prepared is not None
            native_batch, controls = prepared
            auditor = PreparedBatch._from_native_precision_auditor(
                batch,
                native_batch,
                0,
                moved_atoms,
                audit_role=int(AuditSeedRole.AUDIT),
                audit_tolerances=(
                    controls.energy_tolerance,
                    controls.density_tolerance,
                    controls.screening_tolerance,
                ),
            )
            try:
                observed = auditor.execute(
                    strict=True, properties=("energy", "forces")
                ).items[0]
            finally:
                auditor.close()
    finally:
        snapshots.close()

    oracle = Calculator(
        method="pbe-rks",
        basis=basis,
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=controls.energy_tolerance,
        density_tolerance=controls.density_tolerance,
        screening_tolerance=controls.screening_tolerance,
    )
    ref = oracle.singlepoint(moved_atoms, properties=("energy", "forces"))
    assert observed.energy == pytest.approx(ref.energy, abs=1e-8)
    np.testing.assert_allclose(observed.forces, ref.forces, atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "method,fitted,mode,properties",
    [
        ("pbe-rks", False, "fp64", ("energy", "forces")),
        ("pbe-rks", True, "fp64", ("energy", "forces")),
        ("pbe-rks", False, "audit_auto", ("energy",)),
        ("pbe0-rks", False, "audit_auto", ("energy",)),
        ("pbe0-rks", False, "fp64", ("energy", "forces")),
        ("r2scan-3c", False, "fp64", ("energy", "forces")),
        ("rhf", False, "audit_auto", ("energy", "forces")),
    ],
)
def test_native_auditor_covers_cuda_ks_and_hf(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    fitted: bool,
    mode: str,
    properties: tuple[str, ...],
) -> None:
    """When CUDA is available, CUDA Direct/DF/hybrid/3c/HF/auto audit natively."""
    from generativeqc import GridSpec, KsOptions

    probe = Calculator(method="rhf", basis="sto-3g", device="cuda")
    try:
        probe.singlepoint(H2)
    except (NotImplementedError, RuntimeError):
        pytest.skip("CUDA runtime unavailable")

    moved = np.asarray(((0.0, 0.0, -0.66), (0.08, 0.0, 0.79)))
    kwargs: dict[str, Any] = {
        "method": method,
        "device": "cuda",
        "density_fitting": "cuda" if fitted else "none",
        "initial_guess": None,
        "policy": PrecisionPolicy(
            mode,
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
            ),
        ),
    }
    if method != "r2scan-3c":
        kwargs["basis"] = "sto-3g"
    if method != "rhf":
        kwargs["ks_options"] = KsOptions(grid=GridSpec(12, 6, 12))

    facade = PrecisionCalculator(**kwargs)
    with facade.prepare_batch([H2]) as prepared:
        auditor_calls = []
        original_prepare = prepared._history.snapshots.prepare_auditor

        def observe_prepare(*args: Any, **kw: Any) -> Any:
            auditor_calls.append(args[2])
            return original_prepare(*args, **kw)

        def forbidden_prepare(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail(
                f"CUDA native auditor for {method} ({mode}) called Python prepare_batch"
            )

        monkeypatch.setattr(
            prepared._history.snapshots, "prepare_auditor", observe_prepare
        )
        monkeypatch.setattr(Calculator, "prepare_batch", forbidden_prepare)

        first = prepared.execute([moved], properties=properties, strict=True)
        assert first.succeeded
        assert len(auditor_calls) == 1
        assert first.precision_validation["audit_calls"][0]["completed"]
        if "forces" in properties:
            assert first.items[0].forces is not None
            assert np.isfinite(first.items[0].forces).all()
        else:
            assert first.items[0].forces is None

        second = prepared.execute([moved], properties=properties, strict=True)
        assert second.succeeded
        assert len(auditor_calls) == 2
        assert second.precision_validation["audit_calls"][0]["warm_start_used"]
        assert second.items[0].energy == pytest.approx(first.items[0].energy, abs=1e-8)
        if "forces" in properties:
            np.testing.assert_allclose(
                second.items[0].forces, first.items[0].forces, atol=1e-7, rtol=0
            )


def test_resumed_native_candidate_reports_item_failure_details() -> None:
    """Resumed native candidate batches initialize per-item failure detail slots."""
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
    )
    facade = PrecisionCalculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        policy=PrecisionPolicy("fp64", target=target),
    )
    moved = np.asarray(((0.0, 0.0, -0.66), (0.08, 0.0, 0.79)))
    with facade.prepare_batch([PBE_H2, PBE_H2]) as prepared:
        first = prepared.execute([np.zeros(1), moved], strict=False)
        assert first.failure_indices == (0,)
        assert first.items[1].succeeded
        assert prepared._owner is None
        assert prepared._replay_owner is not None
        prepared.clear_warm_starts()
        second = prepared.execute([np.zeros(1), None], strict=False)
        assert second.failure_indices == (0,)
        assert second.items[1].succeeded


@pytest.mark.parametrize(
    ("method", "properties"),
    [
        ("pbe-rks", ("energy", "forces")),
        ("pbe-d3(bj)-rks", ("energy", "forces")),
        ("r2scan-3c", ("energy", "forces")),
        ("rhf", ("energy", "forces")),
        ("uhf", ("energy",)),
    ],
)
def test_cold_prepared_precision_batch_uses_native_recipe_without_seeds(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    properties: tuple[str, ...],
) -> None:
    """warm_start=False batches freeze the native recipe and audit/resume without Python fallback."""
    from generativeqc import GridSpec, KsOptions

    moved = np.asarray(((0.0, 0.0, -0.66), (0.08, 0.0, 0.79)))
    kwargs: dict[str, Any] = {
        "method": method,
        "device": "cpu",
        "density_fitting": "none",
        "initial_guess": None,
        "policy": PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
            ),
        ),
    }
    if method != "r2scan-3c":
        kwargs["basis"] = "sto-3g"
    if method not in ("rhf", "uhf"):
        kwargs["ks_options"] = KsOptions(grid=GridSpec(12, 6, 12))

    facade = PrecisionCalculator(**kwargs)
    with facade.prepare_batch([H2], warm_start=False, maximum_seed_bytes=0) as prepared:
        auditor_calls: list[int] = []
        original_prepare = prepared._history.snapshots.prepare_auditor

        def observe_prepare(*args: Any, **kw: Any) -> Any:
            auditor_calls.append(args[2])
            return original_prepare(*args, **kw)

        def forbidden(*_args: Any, **_kwargs: Any) -> Any:
            pytest.fail(
                f"cold prepared precision batch for {method} fell back to Python reconstruction"
            )

        monkeypatch.setattr(
            prepared._history.snapshots, "prepare_auditor", observe_prepare
        )
        monkeypatch.setattr(Calculator, "prepare_batch", forbidden)
        monkeypatch.setattr(PrecisionCalculator, "_reference", forbidden)

        first = prepared.execute([moved], properties=properties, strict=True)
        assert first.succeeded
        assert len(auditor_calls) == 1
        assert first.precision_validation["seed_bytes_retained"] == 0
        assert first.precision_validation["audit_calls"][0]["completed"]
        assert not first.precision_validation["audit_calls"][0]["warm_start_used"]
        assert prepared._owner is None
        assert prepared._replay_owner is not None

        # Second execute resumes the cold native candidate via replay.prepare()
        # and runs another cold native auditor without touching Python Calculator.
        second = prepared.execute([moved], properties=properties, strict=True)
        assert second.succeeded
        assert len(auditor_calls) == 2
        assert second.precision_validation["seed_bytes_retained"] == 0
        assert not second.items[0].warm_start_used
        assert second.items[0].energy == pytest.approx(first.items[0].energy, abs=1e-12)
        if "forces" in properties:
            np.testing.assert_allclose(
                second.items[0].forces, first.items[0].forces, atol=1e-10, rtol=0
            )


@pytest.mark.parametrize(
    ("method", "profile"),
    [
        ("pbe-rks", "fp64"),
        ("pbe-d3(bj)-rks", "fp64"),
        ("r2scan-3c", "fp64"),
        ("rhf", "audit_auto"),
        ("uhf", "fp64"),
    ],
)
def test_singlepoint_audited_policy_uses_native_frozen_recipe_auditor(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    profile: str,
) -> None:
    """PrecisionCalculator.singlepoint audits via the native frozen recipe, never _reference."""
    from generativeqc import GridSpec, KsOptions
    from generativeqc._precision_seed_history import PairedSeedSnapshots

    kwargs: dict[str, Any] = {
        "method": method,
        "device": "cpu",
        "density_fitting": "none",
        "initial_guess": None,
        "policy": (
            PrecisionPolicy(profile)
            if profile == "audit_auto"
            else PrecisionPolicy(
                profile,
                target=TargetAccuracy(
                    (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
                ),
            )
        ),
    }
    if method != "r2scan-3c":
        kwargs["basis"] = "sto-3g"
    if method not in ("rhf", "uhf"):
        kwargs["ks_options"] = KsOptions(grid=GridSpec(12, 6, 12))

    facade = PrecisionCalculator(**kwargs)
    auditor_roles: list[int] = []
    original_prepare = PairedSeedSnapshots.prepare_auditor

    def observe_prepare(self: Any, *args: Any, **kw: Any) -> Any:
        auditor_roles.append(int(args[3]))
        return original_prepare(self, *args, **kw)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail(
            f"PrecisionCalculator.singlepoint({method}) reconstructed a Python Calculator"
        )

    monkeypatch.setattr(PairedSeedSnapshots, "prepare_auditor", observe_prepare)
    monkeypatch.setattr(PrecisionCalculator, "_reference", forbidden)
    monkeypatch.setattr(Calculator, "__init__", forbidden)

    result = facade.singlepoint(H2, properties=("energy", "forces"))
    assert result.converged
    assert result.forces is not None and np.isfinite(result.forces).all()
    assert auditor_roles == [0]
    report = result.precision_validation
    assert report is not None
    assert report.status == "observed_met"
    assert report.solve_count == 2
    assert report.solves[1].role == "fp64_audit"
    expected_audit = facade._reference_tolerances(tighter=False)
    assert report.solves[1].energy_tolerance == expected_audit["energy_tolerance"]
    assert report.solves[1].density_tolerance == expected_audit["density_tolerance"]


def test_singlepoint_tight_fallback_verification_uses_distinct_native_auditor_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When audit rejects a loose candidate, both audit and tighter verify run natively."""
    from dataclasses import replace

    from generativeqc import GridSpec, KsOptions
    from generativeqc._precision_seed_history import PairedSeedSnapshots
    from generativeqc.batch import PreparedBatch

    facade = PrecisionCalculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        energy_tolerance=1e-4,
        density_tolerance=1e-3,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        policy=PrecisionPolicy(
            "fp64",
            target=TargetAccuracy(
                (ObservableTarget("energy", "absolute", "Eh", absolute=1e-11),)
            ),
        ),
    )
    auditor_roles: list[int] = []
    original_prepare = PairedSeedSnapshots.prepare_auditor
    original_execute = PreparedBatch.execute
    candidate_perturbed = False

    def observe_prepare(self: Any, *args: Any, **kw: Any) -> Any:
        auditor_roles.append(int(args[3]))
        return original_prepare(self, *args, **kw)

    def perturb_candidate_once(self: Any, *args: Any, **kw: Any) -> Any:
        nonlocal candidate_perturbed
        result = original_execute(self, *args, **kw)
        if not candidate_perturbed:
            candidate_perturbed = True
            return replace(
                result,
                items=(
                    replace(result.items[0], energy=result.items[0].energy + 1e-4),
                    *result.items[1:],
                ),
            )
        return result

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("fallback verification fell back to Python Calculator")

    monkeypatch.setattr(PairedSeedSnapshots, "prepare_auditor", observe_prepare)
    monkeypatch.setattr(PreparedBatch, "execute", perturb_candidate_once)
    monkeypatch.setattr(PrecisionCalculator, "_reference", forbidden)
    monkeypatch.setattr(Calculator, "__init__", forbidden)

    result = facade.singlepoint(H2, properties=("energy",))
    assert result.converged
    report = result.precision_validation
    assert report is not None
    assert report.status == "observed_met"
    assert auditor_roles == [0, 1]
    assert [solve.role for solve in report.solves] == [
        "candidate",
        "fp64_audit",
        "fp64_fallback_verification",
    ]
    tighter = facade._reference_tolerances(tighter=True)
    assert report.solves[2].energy_tolerance == tighter["energy_tolerance"]
    assert report.solves[2].density_tolerance == tighter["density_tolerance"]
    assert report.solves[2].energy_tolerance < report.solves[1].energy_tolerance


@pytest.mark.parametrize(
    ("method", "policy_mode", "properties"),
    [
        ("pbe-rks", "audit_auto", ("energy",)),
        ("pbe-rks", "fp64", ("energy", "forces")),
        ("pbe0-rks", "audit_auto", ("energy",)),
        ("pbe0-rks", "fp64", ("energy", "forces")),
        ("rhf", "audit_auto", ("energy", "forces")),
    ],
)
def test_singlepoint_and_cold_batch_native_auditor_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    policy_mode: str,
    properties: tuple[str, ...],
) -> None:
    """When CUDA is available, singlepoint and cold batches audit natively without _reference."""
    import ctypes

    from generativeqc import GridSpec, KsOptions, _native
    from generativeqc._precision_seed_history import PairedSeedSnapshots

    probe = Calculator(method="rhf", basis="sto-3g", device="cuda")
    ctx = ctypes.c_void_p()
    status = probe._library.generativeqc_context_create(
        ctypes.byref(probe._context_descriptor()), ctypes.byref(ctx)
    )
    if status != _native.STATUS_SUCCESS:
        pytest.skip("CUDA runtime unavailable")
    probe._library.generativeqc_context_destroy(ctx)

    want_forces = "forces" in properties
    targets = (
        (
            ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),
            ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1e-6),
        )
        if want_forces
        else (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    kwargs: dict[str, Any] = {
        "method": method,
        "basis": "sto-3g",
        "device": "cuda",
        "density_fitting": "none",
        "initial_guess": None,
        "policy": PrecisionPolicy(
            policy_mode,
            target=TargetAccuracy(targets),
        ),
    }
    if method != "rhf":
        kwargs["ks_options"] = KsOptions(grid=GridSpec(12, 6, 12))

    facade = PrecisionCalculator(**kwargs)
    auditor_roles: list[int] = []
    original_prepare = PairedSeedSnapshots.prepare_auditor

    def observe_prepare(self: Any, *args: Any, **kw: Any) -> Any:
        auditor_roles.append(int(args[3]))
        return original_prepare(self, *args, **kw)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail(f"CUDA {method} precision audit reconstructed Python Calculator")

    monkeypatch.setattr(PairedSeedSnapshots, "prepare_auditor", observe_prepare)
    monkeypatch.setattr(PrecisionCalculator, "_reference", forbidden)

    sp = facade.singlepoint(H2, properties=properties)
    assert sp.converged
    if want_forces:
        assert sp.forces is not None
    assert sp.precision_validation.status == "observed_met"
    assert auditor_roles == [0]

    with facade.prepare_batch([H2], warm_start=False, maximum_seed_bytes=0) as batch:
        batch_result = batch.execute(properties=properties, strict=True)
        assert batch_result.succeeded
        assert batch_result.precision_validation["seed_bytes_retained"] == 0
        assert batch_result.items[0].energy == pytest.approx(sp.energy, abs=1e-8)
        if want_forces:
            np.testing.assert_allclose(
                batch_result.items[0].forces, sp.forces, atol=1e-7, rtol=0
            )
        assert auditor_roles == [0, 0]
