"""Real native precision stage order, bounded retries and exception isolation."""

from __future__ import annotations

import ctypes
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from generativeqc import _native
from generativeqc._precision_execution import (
    CandidateAction,
    CandidateRetryPolicy,
    PrecisionEvent,
    PrecisionFleetEvent,
    PrecisionFleetOutcome,
    PrecisionOutcome,
    _Callback,
    _Context,
    _Receipt,
    decide_candidate_action,
    require_candidate_action,
    run_precision_fleet,
    run_precision_schedule,
)
from generativeqc._precision_seed_lease import (
    AuditSeedAction,
    AuditSeedCapture,
    AuditSeedRole,
    decide_precision_audit_seed_action,
    decide_precision_audit_seed_capture,
    precision_seed_lease_bytes_fit,
    require_precision_audit_seed_action,
    require_precision_audit_seed_capture,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def library(required_native_cxx: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Compile the production C adapter/core without any electronic stand-in."""
    directory = tmp_path_factory.mktemp("precision-execution")
    path = required_native_cxx.build_shared(
        [ROOT / "src/api/c_api_precision_admission.cpp"],
        directory / "execution.so",
        compile_args=(
            "-std=c++20",
            "-I",
            str(ROOT / "include"),
            "-I",
            str(ROOT / "src"),
        ),
    )
    selected = ctypes.CDLL(str(path))
    selected.generativeqc_status_message = lambda status: b"precision execution failed"
    return selected


def test_public_sdk_exception_and_execution_contract(
    required_native_cxx: Any, tmp_path: Path
) -> None:
    executable = required_native_cxx.build_executable(
        [
            ROOT / "tests/native/test_precision_execution.cpp",
            ROOT / "src/api/c_api_precision_admission.cpp",
        ],
        tmp_path / "precision-execution",
        compile_args=(
            "-std=c++20",
            "-I",
            str(ROOT / "include"),
            "-I",
            str(ROOT / "src"),
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=30)


def test_native_fleet_owns_retry_audit_and_result_selection(library: Any) -> None:
    statuses = (
        _native.STATUS_SUCCESS,
        _native.STATUS_NUMERICAL_FAILURE,
        _native.STATUS_OUT_OF_MEMORY,
    )
    events = []

    def operate(
        index: int | None,
        event: PrecisionEvent | PrecisionFleetEvent,
        candidate_statuses: Any,
    ) -> int:
        events.append((index, event))
        if event == PrecisionFleetEvent.CANDIDATE_BATCH:
            for item_index, status in enumerate(statuses):
                candidate_statuses[item_index] = status
            return 0
        if event == PrecisionEvent.CLASSIFY:
            return int(index == 1)
        if event == PrecisionEvent.AUDIT:
            return 0
        if event == PrecisionEvent.VERIFY:
            return 1
        return 0

    execution = run_precision_fleet(
        library,
        len(statuses),
        CandidateRetryPolicy.BUDGET_FOCK,
        operate,
        item_failure_types=(RuntimeError, ValueError),
    )
    assert execution.candidate_statuses == statuses
    assert [(item.action, item.outcome) for item in execution.items] == [
        (CandidateAction.VALIDATE, PrecisionFleetOutcome.QUALIFIED),
        (CandidateAction.RETRY_FP64, PrecisionFleetOutcome.VERIFIED),
        (CandidateAction.PRESERVE_FAILURE, PrecisionFleetOutcome.PRESERVED_FAILURE),
    ]
    assert events == [
        (None, PrecisionFleetEvent.CANDIDATE_BATCH),
        (0, PrecisionEvent.CANDIDATE),
        (0, PrecisionEvent.CLASSIFY),
        (1, PrecisionFleetEvent.SUSPEND_CANDIDATE),
        (1, PrecisionEvent.FP64_FALLBACK),
        (1, PrecisionEvent.CLASSIFY),
        (1, PrecisionEvent.RELEASE),
        (1, PrecisionEvent.AUDIT),
        (1, PrecisionEvent.VERIFY),
    ]


def test_native_fleet_isolates_recoverable_item_failure(library: Any) -> None:
    events = []

    statuses = (_native.STATUS_SUCCESS, _native.STATUS_SUCCESS)

    def operate(
        index: int | None,
        event: PrecisionEvent | PrecisionFleetEvent,
        candidate_statuses: Any,
    ) -> int:
        events.append((index, event))
        if event == PrecisionFleetEvent.CANDIDATE_BATCH:
            for item_index, status in enumerate(statuses):
                candidate_statuses[item_index] = status
            return 0
        if event == PrecisionEvent.CLASSIFY:
            return int(index == 0)
        if index == 0 and event == PrecisionEvent.AUDIT:
            raise ValueError("auditor preparation failed")
        return 0

    execution = run_precision_fleet(
        library,
        len(statuses),
        CandidateRetryPolicy.DISABLED,
        operate,
        item_failure_types=(ValueError,),
    )
    assert execution.items[0].outcome == PrecisionFleetOutcome.ITEM_FAILED
    assert isinstance(execution.items[0].error, ValueError)
    assert execution.items[1].outcome == PrecisionFleetOutcome.QUALIFIED
    assert events[-2:] == [
        (1, PrecisionEvent.CANDIDATE),
        (1, PrecisionEvent.CLASSIFY),
    ]


def test_native_fleet_owns_one_suspension_and_sticky_failure(library: Any) -> None:
    events = []

    def operate(
        index: int | None,
        event: PrecisionEvent | PrecisionFleetEvent,
        statuses: Any,
    ) -> int:
        events.append((index, event))
        if event == PrecisionFleetEvent.CANDIDATE_BATCH:
            for item in range(3):
                statuses[item] = _native.STATUS_SUCCESS
        elif event == PrecisionEvent.CLASSIFY:
            return int(index != 2)
        elif event == PrecisionFleetEvent.SUSPEND_CANDIDATE:
            raise MemoryError("shared suspension")
        elif event == PrecisionFleetEvent.SUSPENSION_FAILURE:
            raise MemoryError("shared suspension")
        return 0

    result = run_precision_fleet(
        library,
        3,
        CandidateRetryPolicy.DISABLED,
        operate,
        item_failure_types=(MemoryError,),
    )
    assert [item.outcome for item in result.items] == [
        PrecisionFleetOutcome.ITEM_FAILED,
        PrecisionFleetOutcome.ITEM_FAILED,
        PrecisionFleetOutcome.QUALIFIED,
    ]
    assert events.count((0, PrecisionFleetEvent.SUSPEND_CANDIDATE)) == 1
    assert (1, PrecisionFleetEvent.SUSPENSION_FAILURE) in events
    assert not any(event == PrecisionEvent.AUDIT for _, event in events)


def test_native_fleet_propagates_fatal_callback_without_running_peers(
    library: Any,
) -> None:
    events = []
    statuses = (_native.STATUS_SUCCESS, _native.STATUS_SUCCESS)

    def operate(
        index: int | None,
        event: PrecisionEvent | PrecisionFleetEvent,
        candidate_statuses: Any,
    ) -> int:
        events.append((index, event))
        if event == PrecisionFleetEvent.CANDIDATE_BATCH:
            for item_index, status in enumerate(statuses):
                candidate_statuses[item_index] = status
            return 0
        if index == 0 and event == PrecisionEvent.CLASSIFY:
            raise KeyboardInterrupt("cancelled")
        return 0

    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        run_precision_fleet(
            library,
            len(statuses),
            CandidateRetryPolicy.DISABLED,
            operate,
            item_failure_types=(ValueError,),
        )
    assert events == [
        (None, PrecisionFleetEvent.CANDIDATE_BATCH),
        (0, PrecisionEvent.CANDIDATE),
        (0, PrecisionEvent.CLASSIFY),
    ]


def test_native_fleet_rejects_missing_candidate_status(library: Any) -> None:
    events = []

    def operate(
        index: int | None,
        event: PrecisionEvent | PrecisionFleetEvent,
        candidate_statuses: Any,
    ) -> int:
        events.append((index, event))
        return 0

    with pytest.raises(RuntimeError, match="GENERATIVEQC error"):
        run_precision_fleet(
            library,
            1,
            CandidateRetryPolicy.DISABLED,
            operate,
            item_failure_types=(ValueError,),
        )
    assert events == [(None, PrecisionFleetEvent.CANDIDATE_BATCH)]


@pytest.mark.parametrize(
    ("required", "optional", "maximum", "expected"),
    (
        (80, 20, 100, True),
        (80, 21, 100, False),
        (100, 0, 100, True),
        (1, 0, 0, False),
        ((1 << 64) - 1, 0, (1 << 64) - 1, True),
        ((1 << 64) - 1, 1, (1 << 64) - 1, False),
    ),
)
def test_native_seed_lease_policy_enforces_inclusive_overflow_safe_caps(
    library: Any, required: int, optional: int, maximum: int, expected: bool
) -> None:
    assert (
        precision_seed_lease_bytes_fit(library, required, optional, maximum) is expected
    )


@pytest.mark.parametrize("value", (-1, 1 << 64, True, 1.5))
def test_seed_lease_policy_rejects_invalid_byte_counts(
    library: Any, value: Any
) -> None:
    with pytest.raises(ValueError, match="nonnegative uint64"):
        precision_seed_lease_bytes_fit(library, value, 0, 1)


@pytest.mark.parametrize(
    ("role", "seed_present", "identity_matches", "expected"),
    (
        (AuditSeedRole.AUDIT, False, False, AuditSeedAction.COLD),
        (AuditSeedRole.AUDIT, True, True, AuditSeedAction.RESTORE),
        (AuditSeedRole.AUDIT, True, False, AuditSeedAction.DROP_STALE),
        (
            AuditSeedRole.FALLBACK_VERIFICATION,
            False,
            False,
            AuditSeedAction.COLD,
        ),
        (
            AuditSeedRole.FALLBACK_VERIFICATION,
            True,
            True,
            AuditSeedAction.KEEP_COLD,
        ),
        (
            AuditSeedRole.FALLBACK_VERIFICATION,
            True,
            False,
            AuditSeedAction.DROP_STALE,
        ),
    ),
)
def test_native_audit_seed_action_preserves_role_and_identity_policy(
    library: Any,
    role: AuditSeedRole,
    seed_present: bool,
    identity_matches: bool,
    expected: AuditSeedAction,
) -> None:
    assert (
        decide_precision_audit_seed_action(
            library,
            role,
            seed_present=seed_present,
            identity_matches=identity_matches,
        )
        == expected
    )


def test_audit_seed_action_requires_native_symbol() -> None:
    with pytest.raises(NotImplementedError, match="required precision audit-seed"):
        require_precision_audit_seed_action(SimpleNamespace())


def test_audit_seed_action_rejects_inconsistent_identity_facts(library: Any) -> None:
    with pytest.raises(ValueError, match="cannot match when no seed"):
        decide_precision_audit_seed_action(
            library,
            AuditSeedRole.AUDIT,
            seed_present=False,
            identity_matches=True,
        )


@pytest.mark.parametrize(
    ("role", "succeeded", "updates", "expected"),
    (
        (AuditSeedRole.AUDIT, True, True, AuditSeedCapture.RETAIN),
        (AuditSeedRole.AUDIT, True, False, AuditSeedCapture.SKIP),
        (AuditSeedRole.AUDIT, False, True, AuditSeedCapture.SKIP),
        (AuditSeedRole.AUDIT, False, False, AuditSeedCapture.SKIP),
        (AuditSeedRole.FALLBACK_VERIFICATION, True, True, AuditSeedCapture.SKIP),
        (AuditSeedRole.FALLBACK_VERIFICATION, True, False, AuditSeedCapture.SKIP),
        (AuditSeedRole.FALLBACK_VERIFICATION, False, True, AuditSeedCapture.SKIP),
        (AuditSeedRole.FALLBACK_VERIFICATION, False, False, AuditSeedCapture.SKIP),
    ),
)
def test_native_audit_seed_capture_requires_regular_success_and_updates(
    library: Any,
    role: AuditSeedRole,
    succeeded: bool,
    updates: bool,
    expected: AuditSeedCapture,
) -> None:
    assert (
        decide_precision_audit_seed_capture(
            library,
            role,
            audit_succeeded=succeeded,
            warm_start_updates=updates,
        )
        == expected
    )


def test_audit_seed_capture_requires_native_symbol() -> None:
    with pytest.raises(
        NotImplementedError, match="required precision audit-seed capture"
    ):
        require_precision_audit_seed_capture(SimpleNamespace())


def test_audit_seed_capture_rejects_non_boolean_facts(library: Any) -> None:
    with pytest.raises(TypeError, match="must be bools"):
        decide_precision_audit_seed_capture(
            library,
            AuditSeedRole.AUDIT,
            audit_succeeded=1,
            warm_start_updates=True,
        )


def test_audit_seed_capture_rejects_inconsistent_native_receipt(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc._precision_seed_lease import _AuditSeedCaptureReceipt

    query = library.generativeqc_precision_audit_seed_capture_query_v1

    def inconsistent(context: Any, output: Any) -> int:
        status = query(context, output)
        receipt = ctypes.cast(output, ctypes.POINTER(_AuditSeedCaptureReceipt)).contents
        receipt.decision = AuditSeedCapture.SKIP
        return status

    monkeypatch.setattr(
        library, "generativeqc_precision_audit_seed_capture_query_v1", inconsistent
    )
    with pytest.raises(RuntimeError, match="inconsistent receipt"):
        decide_precision_audit_seed_capture(
            library,
            AuditSeedRole.AUDIT,
            audit_succeeded=True,
            warm_start_updates=True,
        )


@pytest.mark.parametrize(
    ("policy", "status", "expected"),
    (
        (
            CandidateRetryPolicy.DISABLED,
            _native.STATUS_SUCCESS,
            CandidateAction.VALIDATE,
        ),
        (
            CandidateRetryPolicy.DISABLED,
            _native.STATUS_NUMERICAL_FAILURE,
            CandidateAction.PRESERVE_FAILURE,
        ),
        (
            CandidateRetryPolicy.BUDGET_FOCK,
            _native.STATUS_NUMERICAL_FAILURE,
            CandidateAction.RETRY_FP64,
        ),
        (
            CandidateRetryPolicy.BUDGET_FOCK,
            _native.STATUS_OUT_OF_MEMORY,
            CandidateAction.PRESERVE_FAILURE,
        ),
        (
            CandidateRetryPolicy.BUDGET_FOCK,
            _native.STATUS_INVALID_ARGUMENT,
            CandidateAction.PRESERVE_FAILURE,
        ),
        (
            CandidateRetryPolicy.BUDGET_FOCK,
            _native.STATUS_NOT_CONVERGED,
            CandidateAction.PRESERVE_FAILURE,
        ),
    ),
)
def test_native_candidate_action_is_typed_and_fail_closed(
    library: Any,
    policy: CandidateRetryPolicy,
    status: int,
    expected: CandidateAction,
) -> None:
    assert decide_candidate_action(library, status, policy) == expected


def test_candidate_action_requires_the_selected_native_symbol() -> None:
    with pytest.raises(
        NotImplementedError, match="required precision candidate-action"
    ):
        require_candidate_action(SimpleNamespace())


def test_candidate_action_rejects_unknown_native_status(library: Any) -> None:
    with pytest.raises(RuntimeError, match="error 1"):
        decide_candidate_action(library, 11, CandidateRetryPolicy.BUDGET_FOCK)


@pytest.mark.parametrize("retry", (False, True))
@pytest.mark.parametrize(
    "qualified,audit,verification",
    (
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (False, False, False),
    ),
)
def test_native_bounded_disposition_and_release_order(
    library: Any, retry: bool, qualified: bool, audit: bool, verification: bool
) -> None:
    seen = []

    def operation(event: PrecisionEvent) -> int:
        seen.append(event)
        if event == PrecisionEvent.CANDIDATE and retry:
            raise RuntimeError("eligible candidate failure")
        return int(
            {
                PrecisionEvent.CLASSIFY: qualified,
                PrecisionEvent.AUDIT: audit,
                PrecisionEvent.VERIFY: verification,
            }.get(event, False)
        )

    outcome = run_precision_schedule(library, operation, retry_candidate=retry)
    expected = [PrecisionEvent.CANDIDATE]
    if retry:
        expected.append(PrecisionEvent.FP64_FALLBACK)
    expected.append(PrecisionEvent.CLASSIFY)
    if not qualified:
        expected.extend((PrecisionEvent.RELEASE, PrecisionEvent.AUDIT))
        if not audit:
            expected.append(PrecisionEvent.VERIFY)
    assert seen == expected
    assert outcome == (
        PrecisionOutcome.QUALIFIED
        if qualified
        else PrecisionOutcome.AUDITED
        if audit
        else PrecisionOutcome.VERIFIED
        if verification
        else PrecisionOutcome.REJECTED
    )


@pytest.mark.parametrize("failure", list(PrecisionEvent))
@pytest.mark.parametrize(
    "error_type", (ValueError, MemoryError, KeyboardInterrupt, SystemExit)
)
def test_every_callback_failure_stops_work_and_preserves_exception(
    library: Any, failure: PrecisionEvent, error_type: type[BaseException]
) -> None:
    original = error_type("original callback failure")
    seen = []

    def operation(event: PrecisionEvent) -> int:
        seen.append(event)
        if event == failure:
            raise original
        if (
            event == PrecisionEvent.CANDIDATE
            and failure == PrecisionEvent.FP64_FALLBACK
        ):
            raise RuntimeError("recoverable first attempt")
        return 0

    with pytest.raises(error_type) as raised:
        run_precision_schedule(library, operation, retry_candidate=True)
    assert raised.value is original
    assert seen[-1] == failure
    assert len(seen) == len(set(seen))


@pytest.mark.parametrize(
    "failure",
    (
        PrecisionEvent.CANDIDATE,
        PrecisionEvent.FP64_FALLBACK,
        PrecisionEvent.CLASSIFY,
        PrecisionEvent.RELEASE,
        PrecisionEvent.AUDIT,
        PrecisionEvent.VERIFY,
    ),
)
def test_numerical_failure_is_retried_only_for_the_initial_candidate(
    library: Any, failure: PrecisionEvent
) -> None:
    original = RuntimeError("scientific failure")
    seen = []

    def operation(event: PrecisionEvent) -> int:
        seen.append(event)
        if event == failure:
            raise original
        if (
            event == PrecisionEvent.CANDIDATE
            and failure == PrecisionEvent.FP64_FALLBACK
        ):
            raise NotImplementedError("eligible first attempt")
        return 0

    with pytest.raises(RuntimeError) as raised:
        run_precision_schedule(
            library, operation, retry_candidate=failure != PrecisionEvent.CANDIDATE
        )
    assert raised.value is original
    assert seen[-1] == failure


def test_missing_refused_or_forged_native_controller_never_runs_portable_work() -> None:
    seen = []

    def operation(event: PrecisionEvent) -> int:
        seen.append(event)
        return 1

    for selected in (
        SimpleNamespace(),
        SimpleNamespace(
            generativeqc_precision_execution_run_v1=lambda *args: (
                _native.STATUS_INVALID_ARGUMENT
            ),
            generativeqc_status_message=lambda status: b"native refusal",
        ),
        SimpleNamespace(
            generativeqc_precision_execution_run_v1=lambda *args: _native.STATUS_SUCCESS
        ),
    ):
        with pytest.raises((RuntimeError, NotImplementedError)):
            run_precision_schedule(selected, operation, retry_candidate=True)
    assert seen == []


def test_inconsistent_receipt_cannot_publish_a_failed_audit(library: Any) -> None:
    real_query = library.generativeqc_precision_execution_run_v1

    def forged(context: Any, callback: Any, state: Any, output: Any) -> int:
        status = real_query(context, callback, state, output)
        ctypes.cast(
            output, ctypes.POINTER(_Receipt)
        ).contents.outcome = PrecisionOutcome.VERIFIED
        return status

    selected = SimpleNamespace(generativeqc_precision_execution_run_v1=forged)
    with pytest.raises(RuntimeError, match="inconsistent receipt"):
        run_precision_schedule(selected, lambda event: 0, retry_candidate=False)


def test_duplicate_native_operation_is_refused_before_duplicate_work() -> None:
    seen = []

    def repeated(context: Any, callback: Any, state: Any, output: Any) -> int:
        decision = ctypes.c_uint32()
        callback(None, PrecisionEvent.CANDIDATE, ctypes.byref(decision))
        callback(None, PrecisionEvent.CANDIDATE, ctypes.byref(decision))
        return _native.STATUS_SUCCESS

    def operation(event: PrecisionEvent) -> int:
        seen.append(event)
        return 0

    with pytest.raises(RuntimeError, match="repeated an operation"):
        run_precision_schedule(
            SimpleNamespace(generativeqc_precision_execution_run_v1=repeated),
            operation,
            retry_candidate=False,
        )
    assert seen == [PrecisionEvent.CANDIDATE]


def raw_query(library: Any) -> Any:
    query = library.generativeqc_precision_execution_run_v1
    query.argtypes = [
        ctypes.POINTER(_Context),
        _Callback,
        ctypes.c_void_p,
        ctypes.POINTER(_Receipt),
    ]
    query.restype = ctypes.c_int
    return query


@pytest.mark.parametrize(
    "field,value,status",
    (
        ("struct_size", 0, _native.STATUS_ABI_MISMATCH),
        ("abi_version", _native.ABI_VERSION + 1, _native.STATUS_ABI_MISMATCH),
        ("retry_candidate", 2, _native.STATUS_INVALID_ARGUMENT),
        ("reserved", 1, _native.STATUS_INVALID_ARGUMENT),
    ),
)
def test_malformed_descriptor_is_atomic_and_invokes_no_callback(
    library: Any, field: str, value: int, status: int
) -> None:
    context = _Context(ctypes.sizeof(_Context), _native.ABI_VERSION, 0, 0)
    setattr(context, field, value)
    receipt = _Receipt.from_buffer_copy(b"\xa5" * ctypes.sizeof(_Receipt))
    receipt.struct_size = ctypes.sizeof(_Receipt)
    receipt.abi_version = _native.ABI_VERSION
    original = bytes(receipt)
    seen = []

    @_Callback
    def operation(state: Any, event: int, output: Any) -> int:
        seen.append(event)
        return 0

    assert (
        raw_query(library)(
            ctypes.byref(context), operation, None, ctypes.byref(receipt)
        )
        == status
    )
    assert bytes(receipt) == original
    assert seen == []


def test_overlapping_buffers_copy_inputs_and_bound_outputs(library: Any) -> None:
    storage = (ctypes.c_uint64 * 4)()
    context = _Context.from_buffer(storage)
    receipt = _Receipt.from_buffer(storage)
    context.struct_size = ctypes.sizeof(_Receipt)
    context.abi_version = _native.ABI_VERSION
    context.retry_candidate = 1
    context.reserved = 0
    storage[-1] = 97
    seen = []

    @_Callback
    def operation(state: Any, event: int, output: Any) -> int:
        seen.append(event)
        output[0] = int(event == PrecisionEvent.CLASSIFY)
        if event == PrecisionEvent.CANDIDATE:
            context.retry_candidate = 0
            context.reserved = 9
            return 1
        return 0

    assert (
        raw_query(library)(
            ctypes.byref(context), operation, None, ctypes.byref(receipt)
        )
        == _native.STATUS_SUCCESS
    )
    assert seen == [
        PrecisionEvent.CANDIDATE,
        PrecisionEvent.FP64_FALLBACK,
        PrecisionEvent.CLASSIFY,
    ]
    assert receipt.outcome == PrecisionOutcome.QUALIFIED
    assert storage[-1] == 97


def test_null_inputs_and_invalid_output_headers_do_not_start_work(library: Any) -> None:
    query = raw_query(library)
    context = _Context(ctypes.sizeof(_Context), _native.ABI_VERSION, 0, 0)
    receipt = _Receipt(ctypes.sizeof(_Receipt), _native.ABI_VERSION)
    seen = []

    @_Callback
    def operation(state: Any, event: int, output: Any) -> int:
        seen.append(event)
        return 0

    original = bytes(receipt)
    assert (
        query(None, operation, None, ctypes.byref(receipt))
        == _native.STATUS_INVALID_ARGUMENT
    )
    assert (
        query(ctypes.byref(context), _Callback(), None, ctypes.byref(receipt))
        == _native.STATUS_INVALID_ARGUMENT
    )
    assert (
        query(ctypes.byref(context), operation, None, None)
        == _native.STATUS_INVALID_ARGUMENT
    )
    assert bytes(receipt) == original
    for field, value in (("struct_size", 0), ("abi_version", _native.ABI_VERSION + 1)):
        malformed = _Receipt.from_buffer_copy(original)
        setattr(malformed, field, value)
        before = bytes(malformed)
        assert (
            query(ctypes.byref(context), operation, None, ctypes.byref(malformed))
            == _native.STATUS_ABI_MISMATCH
        )
        assert bytes(malformed) == before
    assert seen == []


@pytest.mark.parametrize(
    "failure",
    (
        PrecisionEvent.CANDIDATE,
        PrecisionEvent.CLASSIFY,
        PrecisionEvent.RELEASE,
        PrecisionEvent.AUDIT,
        PrecisionEvent.VERIFY,
    ),
)
def test_invalid_callback_decisions_fail_without_later_work(
    library: Any, failure: PrecisionEvent
) -> None:
    context = _Context(ctypes.sizeof(_Context), _native.ABI_VERSION, 1, 0)
    receipt = _Receipt(ctypes.sizeof(_Receipt), _native.ABI_VERSION)
    seen = []

    @_Callback
    def operation(state: Any, event: int, output: Any) -> int:
        seen.append(event)
        output[0] = 2 if event == failure else 0
        return 0

    assert (
        raw_query(library)(
            ctypes.byref(context), operation, None, ctypes.byref(receipt)
        )
        == _native.STATUS_INVALID_ARGUMENT
    )
    assert seen[-1] == failure
    assert receipt.outcome == PrecisionOutcome.FAILED
    assert receipt.attempted_events & (1 << failure)
    assert not receipt.completed_events & (1 << failure)


def test_reentrant_parallel_calls_have_no_shared_schedule_state(library: Any) -> None:
    def run(index: int) -> PrecisionOutcome:
        return run_precision_schedule(
            library,
            lambda event: int(event == PrecisionEvent.AUDIT),
            retry_candidate=bool(index % 2),
        )

    with ThreadPoolExecutor(max_workers=8) as workers:
        assert set(workers.map(run, range(64))) == {PrecisionOutcome.AUDITED}
