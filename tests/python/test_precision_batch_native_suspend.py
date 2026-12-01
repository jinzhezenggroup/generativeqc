"""Real CPU candidate leases retire in the native precision transaction."""

from typing import Any

import pytest
from generativeqc import (
    ObservableTarget,
    PrecisionCalculator,
    PrecisionPolicy,
    TargetAccuracy,
)
from generativeqc._precision_batch import _seed_identity

H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))


def calculator() -> PrecisionCalculator:
    """Require independent audits so the candidate actually suspends."""
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),)
    )
    return PrecisionCalculator(
        method="rhf", basis="sto-3g", policy=PrecisionPolicy("fp64", target=target)
    )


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
        assert not owner._batch.value and not owner._context.value
        assert prepared._owner is None and prepared._history.metadata[0] is not None
        assert cold.items[0].energy == pytest.approx(-1.11671432517577, abs=2e-10)
        assert not cold.precision_validation["audit_calls"][0]["warm_start_used"]

        warm = prepared.execute(properties=("energy",), strict=True)
        assert warm.items[0].energy == pytest.approx(cold.items[0].energy, abs=1e-12)
        assert warm.precision_validation["audit_calls"][0]["warm_start_used"]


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
