"""Selected-library transport for bounded native precision execution order.

Callbacks adapt existing endpoint owners and preserve original exceptions. They
do not choose stage order or retry a missing/refused native execution protocol.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from . import _native

if TYPE_CHECKING:
    from collections.abc import Callable


class PrecisionEvent(IntEnum):
    """Synchronous operation identifiers shared with the public native ABI."""

    CANDIDATE = 0
    FP64_FALLBACK = 1
    CLASSIFY = 2
    RELEASE = 3
    AUDIT = 4
    VERIFY = 5


class PrecisionFleetEvent(IntEnum):
    """Fleet-wide launch and native-selected independent-owner transitions."""

    CANDIDATE_BATCH = 6
    SUSPEND_CANDIDATE = 7
    SUSPENSION_FAILURE = 8


class PrecisionOutcome(IntEnum):
    """Completed execution disposition; REJECTED is not a successful audit."""

    QUALIFIED = 0
    AUDITED = 1
    VERIFIED = 2
    REJECTED = 3
    FAILED = 4


class CandidateRetryPolicy(IntEnum):
    """Native retry permission for an already-executed candidate-fleet item."""

    DISABLED = 0
    BUDGET_FOCK = 1


class CandidateAction(IntEnum):
    """Native disposition for candidate validation and failure handling."""

    VALIDATE = 0
    RETRY_FP64 = 1
    PRESERVE_FAILURE = 2


class PrecisionFleetOutcome(IntEnum):
    """Native result-source selection for one completed precision-fleet item."""

    QUALIFIED = 0
    AUDITED = 1
    VERIFIED = 2
    REJECTED = 3
    PRESERVED_FAILURE = 4
    ITEM_FAILED = 5


@dataclass(frozen=True)
class PrecisionFleetItem:
    """Checked native action/outcome and an isolated recoverable item exception."""

    action: CandidateAction
    outcome: PrecisionFleetOutcome
    error: BaseException | None = None


@dataclass(frozen=True)
class PrecisionFleetExecution:
    """Candidate fleet statuses and per-item selections returned by native control."""

    candidate_statuses: tuple[int, ...]
    items: tuple[PrecisionFleetItem, ...]


class _Context(ctypes.Structure):
    """Only numerical retry eligibility is supplied by the existing caller."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("struct_size", "abi_version", "retry_candidate", "reserved")
    ]


class _Receipt(ctypes.Structure):
    """Progress masks distinguish failed attempts from completed operations."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in (
            "struct_size",
            "abi_version",
            "policy_version",
            "attempted_events",
            "completed_events",
            "outcome",
        )
    ]


class _CandidateActionContext(ctypes.Structure):
    """Versioned candidate status and retry policy supplied to native code."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("struct_size", "abi_version", "retry_policy", "candidate_status")
    ]


class _CandidateActionReceipt(ctypes.Structure):
    """Typed native result for a prepared candidate-fleet item."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("struct_size", "abi_version", "policy_version", "action")
    ]


class _FleetContext(ctypes.Structure):
    """Fleet-wide retry policy, supplied before any per-item transition."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in ("struct_size", "abi_version", "item_count", "retry_policy")
    ]


class _FleetItemReceipt(ctypes.Structure):
    """Native item action, selected result source, and event progress."""

    _fields_ = [
        (name, ctypes.c_uint32)
        for name in (
            "struct_size",
            "abi_version",
            "policy_version",
            "action",
            "outcome",
            "attempted_events",
            "completed_events",
            "reserved",
        )
    ]


_Callback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)
)
_FleetCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
)


class PrecisionProtocolError(RuntimeError):
    """Distinguish a broken native callback contract from a recoverable item."""


def require_precision_schedule(library: Any) -> Any:
    """Reject an incompatible selected owner before any fleet or endpoint work."""
    query = getattr(library, "generativeqc_precision_execution_run_v1", None)
    if query is None:
        raise NotImplementedError(
            "native library lacks required precision execution controller; "
            "rebuild or install a current library"
        )
    return query


def require_candidate_action(library: Any) -> Any:
    """Require native candidate-failure policy before prepared-fleet work."""
    query = getattr(library, "generativeqc_precision_candidate_action_query_v1", None)
    if query is None:
        raise NotImplementedError(
            "native library lacks required precision candidate-action query; "
            "rebuild or install a current library"
        )
    return query


def require_precision_fleet(library: Any) -> Any:
    """Require full native per-item transitions before any candidate execution."""
    controller = getattr(
        library, "generativeqc_internal_precision_fleet_execute_v2", None
    )
    if controller is None:
        raise NotImplementedError(
            "native library lacks the required precision-fleet execution controller; "
            "rebuild or install a current library"
        )
    return controller


def run_precision_fleet(
    library: Any,
    item_count: int,
    retry_policy: CandidateRetryPolicy,
    operation: Callable[[int | None, PrecisionEvent | PrecisionFleetEvent, Any], int],
    *,
    item_failure_types: tuple[type[BaseException], ...],
    publish_item: Callable[[int, PrecisionFleetItem], None] | None = None,
) -> PrecisionFleetExecution:
    """Run the native item state machine and invoke only its selected operations.

    The callback executes one backend operation and returns a classification or
    comparison fact. Native code owns candidate retry, audit/verification order,
    item failure isolation, and final result-source selection.

    If supplied, publish_item consumes each checked terminal receipt, including
    its exception, before the next item's first operation. The returned receipts
    then omit consumed exceptions so their tracebacks cannot retain solver state.
    """
    if type(retry_policy) is not CandidateRetryPolicy:
        raise TypeError("retry policy must be a CandidateRetryPolicy")
    if type(item_count) is not int or not 0 <= item_count <= 2**32 - 1:
        raise ValueError("precision-fleet item count must be a uint32")
    if not callable(operation):
        raise TypeError("precision-fleet operation must be callable")
    if not isinstance(item_failure_types, tuple) or any(
        not isinstance(error_type, type) or not issubclass(error_type, BaseException)
        for error_type in item_failure_types
    ):
        raise TypeError("item failure types must be exception classes")

    controller = require_precision_fleet(library)
    controller.argtypes = [
        ctypes.POINTER(_FleetContext),
        ctypes.POINTER(ctypes.c_uint32),
        _FleetCallback,
        ctypes.c_void_p,
        ctypes.POINTER(_FleetItemReceipt),
    ]
    controller.restype = ctypes.c_int
    status_array = (ctypes.c_uint32 * item_count)() if item_count else None
    output = (_FleetItemReceipt * item_count)() if item_count else None
    context = _FleetContext(
        ctypes.sizeof(_FleetContext),
        _native.ABI_VERSION,
        item_count,
        int(retry_policy),
    )
    item_errors: list[BaseException | None] = [None] * item_count
    attempted_callbacks = [0] * item_count
    completed_callbacks = [0] * item_count
    pending = None
    candidate_started = False
    suspension_attempted = False
    suspension_succeeded = False
    items: list[PrecisionFleetItem] = []

    @_FleetCallback
    def callback(
        state: Any,
        index: int,
        event_value: int,
        decision: Any,
        returned_statuses: Any,
    ) -> int:
        nonlocal pending, candidate_started, suspension_attempted, suspension_succeeded
        if pending is not None:
            return 2
        if event_value == PrecisionFleetEvent.CANDIDATE_BATCH:
            try:
                if (
                    candidate_started
                    or index != 2**32 - 1
                    or not decision
                    or (item_count and not returned_statuses)
                ):
                    raise PrecisionProtocolError(
                        "native precision-fleet candidate event has invalid state or output storage"
                    )
                candidate_started = True
                value = operation(
                    None, PrecisionFleetEvent.CANDIDATE_BATCH, returned_statuses
                )
                if type(value) is not int or value != 0:
                    raise PrecisionProtocolError(
                        "candidate-fleet operation returned an invalid decision"
                    )
                decision[0] = 0
                return 0
            except BaseException:  # noqa: BLE001 - Never unwind through libffi.
                pending = sys.exc_info()
                return 2
        try:
            if not candidate_started or not len(items) <= index < item_count:
                raise PrecisionProtocolError(
                    "native precision-fleet index is outside the active item range"
                )
            if not decision or returned_statuses:
                raise PrecisionProtocolError(
                    "native precision-fleet item event has invalid output storage"
                )
            if publish_item is not None:
                publish_before(index)
        except BaseException:  # noqa: BLE001 - Receipt/publication failure is fleet-fatal.
            pending = sys.exc_info()
            return 2
        try:
            if event_value in (
                PrecisionFleetEvent.SUSPEND_CANDIDATE,
                PrecisionFleetEvent.SUSPENSION_FAILURE,
            ):
                event = PrecisionFleetEvent(event_value)
                if event == PrecisionFleetEvent.SUSPEND_CANDIDATE:
                    if suspension_attempted:
                        raise PrecisionProtocolError(
                            "native precision fleet repeated candidate suspension"
                        )
                    suspension_attempted = True
                elif not suspension_attempted or suspension_succeeded:
                    raise PrecisionProtocolError(
                        "native precision fleet reported a nonexistent suspension failure"
                    )
            elif event_value in tuple(int(event) for event in PrecisionEvent):
                event = PrecisionEvent(event_value)
                if (
                    event
                    in (
                        PrecisionEvent.FP64_FALLBACK,
                        PrecisionEvent.AUDIT,
                        PrecisionEvent.VERIFY,
                    )
                    and not suspension_succeeded
                ):
                    raise PrecisionProtocolError(
                        "native precision fleet launched an independent owner before suspension"
                    )
            else:
                raise PrecisionProtocolError(
                    "native precision-fleet controller returned an unknown event"
                )
            event_bit = 1 << event
            attempted_callbacks[index] |= event_bit
            value = operation(index, event, None)
            if type(value) is not int or value not in (0, 1):
                raise PrecisionProtocolError(
                    "precision-fleet operation returned an invalid decision"
                )
            if event == PrecisionFleetEvent.SUSPENSION_FAILURE:
                raise PrecisionProtocolError(
                    "native precision fleet did not receive the shared suspension error"
                )
            if event == PrecisionFleetEvent.SUSPEND_CANDIDATE:
                if value:
                    raise PrecisionProtocolError(
                        "candidate suspension returned an invalid decision"
                    )
                suspension_succeeded = True
            decision[0] = value
            completed_callbacks[index] |= event_bit
            return 0
        except BaseException as error:  # noqa: BLE001 - Never unwind through libffi.
            if isinstance(error, PrecisionProtocolError) or not isinstance(
                error, item_failure_types
            ):
                if pending is None:
                    pending = sys.exc_info()
                return 2
            item_errors[index] = error
            return 1

    suspension_bit = 1 << PrecisionFleetEvent.SUSPEND_CANDIDATE
    allowed_events = (
        ((1 << (int(PrecisionEvent.VERIFY) + 1)) - 1)
        | suspension_bit
        | (1 << PrecisionFleetEvent.SUSPENSION_FAILURE)
    )

    def read_item(index: int) -> PrecisionFleetItem:
        receipt = output[index]
        candidate_status = status_array[index]
        if candidate_status > _native.STATUS_RESOURCE_LIMIT:
            raise PrecisionProtocolError(
                "native precision-fleet candidate returned an unknown status"
            )
        try:
            action = CandidateAction(receipt.action)
            outcome = PrecisionFleetOutcome(receipt.outcome)
        except ValueError as error:
            raise PrecisionProtocolError(
                "native precision-fleet controller returned an unknown code"
            ) from error
        expected_action = (
            CandidateAction.VALIDATE
            if candidate_status == _native.STATUS_SUCCESS
            else CandidateAction.RETRY_FP64
            if retry_policy == CandidateRetryPolicy.BUDGET_FOCK
            and candidate_status == _native.STATUS_NUMERICAL_FAILURE
            else CandidateAction.PRESERVE_FAILURE
        )
        attempted = receipt.attempted_events
        completed = receipt.completed_events
        expected_start = (
            PrecisionEvent.FP64_FALLBACK
            if action == CandidateAction.RETRY_FP64
            else PrecisionEvent.CANDIDATE
        )
        base = (1 << expected_start) | (1 << PrecisionEvent.CLASSIFY)
        expected_events = {
            PrecisionFleetOutcome.QUALIFIED: base,
            PrecisionFleetOutcome.AUDITED: base
            | (1 << PrecisionEvent.RELEASE)
            | (1 << PrecisionEvent.AUDIT),
            PrecisionFleetOutcome.VERIFIED: (
                base
                | (1 << PrecisionEvent.RELEASE)
                | (1 << PrecisionEvent.AUDIT)
                | (1 << PrecisionEvent.VERIFY)
            ),
            PrecisionFleetOutcome.REJECTED: (
                base
                | (1 << PrecisionEvent.RELEASE)
                | (1 << PrecisionEvent.AUDIT)
                | (1 << PrecisionEvent.VERIFY)
            ),
            PrecisionFleetOutcome.PRESERVED_FAILURE: 0,
        }.get(outcome)
        failed_item = outcome == PrecisionFleetOutcome.ITEM_FAILED
        if expected_events is not None and expected_events:
            expected_events |= attempted_callbacks[index] & suspension_bit
        if (
            receipt.struct_size != ctypes.sizeof(_FleetItemReceipt)
            or receipt.abi_version != _native.ABI_VERSION
            or receipt.policy_version != 1
            or receipt.reserved
            or action != expected_action
            or attempted & ~allowed_events
            or completed & ~attempted
            or attempted != attempted_callbacks[index]
            or completed != completed_callbacks[index]
            or (failed_item != (item_errors[index] is not None))
            or (not failed_item and expected_events != attempted)
            or (not failed_item and expected_events != completed)
            or (failed_item and action == CandidateAction.PRESERVE_FAILURE)
        ):
            raise PrecisionProtocolError(
                "native precision-fleet controller returned an inconsistent receipt"
            )
        return PrecisionFleetItem(action, outcome, item_errors[index])

    def publish_before(end: int) -> None:
        """Read only the native-completed prefix, never the active item."""
        for index in range(len(items), end):
            item = read_item(index)
            if publish_item is not None:
                publish_item(index, item)
                item_errors[index] = None
                item = PrecisionFleetItem(item.action, item.outcome)
            items.append(item)

    status = controller(
        ctypes.byref(context),
        status_array,
        callback,
        None,
        output,
    )
    if pending is not None:
        raise pending[1].with_traceback(pending[2])
    _native.check(library, status)

    if item_count and not candidate_started:
        raise PrecisionProtocolError(
            "native precision fleet omitted the candidate batch operation"
        )
    publish_before(item_count)
    return PrecisionFleetExecution(tuple(status_array or ()), tuple(items))


def decide_candidate_action(
    library: Any, candidate_status: int, retry_policy: CandidateRetryPolicy
) -> CandidateAction:
    """Ask native policy whether to validate, retry, or preserve a fleet item.

    The query owns the status/policy matrix. Python only transports the selected
    native action and rejects malformed or internally inconsistent receipts.
    """
    if type(candidate_status) is not int or not 0 <= candidate_status < 2**32:
        raise ValueError("candidate status must be a uint32")
    if type(retry_policy) is not CandidateRetryPolicy:
        raise TypeError("retry policy must be a CandidateRetryPolicy")
    query = require_candidate_action(library)
    query.argtypes = [
        ctypes.POINTER(_CandidateActionContext),
        ctypes.POINTER(_CandidateActionReceipt),
    ]
    query.restype = ctypes.c_int
    context = _CandidateActionContext(
        ctypes.sizeof(_CandidateActionContext),
        _native.ABI_VERSION,
        int(retry_policy),
        candidate_status,
    )
    receipt = _CandidateActionReceipt(
        ctypes.sizeof(_CandidateActionReceipt), _native.ABI_VERSION
    )
    _native.check(library, query(ctypes.byref(context), ctypes.byref(receipt)))
    try:
        action = CandidateAction(receipt.action)
    except ValueError as error:
        raise RuntimeError(
            "native precision candidate-action query returned an invalid action"
        ) from error
    if (
        receipt.struct_size != ctypes.sizeof(_CandidateActionReceipt)
        or receipt.abi_version != _native.ABI_VERSION
        or receipt.policy_version != 1
        or (candidate_status == _native.STATUS_SUCCESS)
        != (action == CandidateAction.VALIDATE)
        or (
            action == CandidateAction.RETRY_FP64
            and (
                retry_policy != CandidateRetryPolicy.BUDGET_FOCK
                or candidate_status != _native.STATUS_NUMERICAL_FAILURE
            )
        )
    ):
        raise RuntimeError(
            "native precision candidate-action query returned an inconsistent receipt"
        )
    return action


def run_precision_schedule(
    library: Any,
    operation: Callable[[PrecisionEvent], int],
    *,
    retry_candidate: bool,
) -> PrecisionOutcome:
    """Require native control before work, retaining bounded exception semantics.

    Only RuntimeError/NotImplementedError from the first candidate may request
    its incumbent FP64 retry. A selected retry consumes that original exception;
    later failures keep their own traceback. Cancellation, allocation, input and
    audit errors are never translated into numerical retry eligibility.
    """
    query = require_precision_schedule(library)
    pending = None
    retry_error = None
    attempted = 0
    completed = 0
    decisions = {}

    @_Callback
    def callback(state: Any, event_value: int, output: Any) -> int:
        nonlocal pending, retry_error, attempted, completed
        event = None
        try:
            event = PrecisionEvent(event_value)
            if attempted & (1 << event):
                raise RuntimeError("native precision controller repeated an operation")
            attempted |= 1 << event
            if event == PrecisionEvent.FP64_FALLBACK:
                retry_error = None
            decision = operation(event)
            if not isinstance(decision, int) or decision < 0 or decision > 2**32 - 1:
                raise ValueError("precision callback returned an invalid decision")
            output[0] = decision
            decisions[event] = decision
            completed |= 1 << event
            return 0
        except BaseException as error:  # noqa: BLE001 - Never unwind through libffi.
            if (
                event == PrecisionEvent.CANDIDATE
                and retry_candidate
                and isinstance(error, (RuntimeError, NotImplementedError))
            ):
                retry_error = sys.exc_info()
                return 1
            if pending is None:
                pending = sys.exc_info()
            return 2

    query.argtypes = [
        ctypes.POINTER(_Context),
        _Callback,
        ctypes.c_void_p,
        ctypes.POINTER(_Receipt),
    ]
    query.restype = ctypes.c_int
    context = _Context(
        ctypes.sizeof(_Context), _native.ABI_VERSION, int(retry_candidate), 0
    )
    receipt = _Receipt(ctypes.sizeof(_Receipt), _native.ABI_VERSION)
    status = query(ctypes.byref(context), callback, None, ctypes.byref(receipt))
    failure = pending or retry_error
    if failure is not None:
        raise failure[1].with_traceback(failure[2])
    _native.check(library, status)
    candidate = 1 << PrecisionEvent.CANDIDATE
    fallback = 1 << PrecisionEvent.FP64_FALLBACK
    base = candidate | (1 << PrecisionEvent.CLASSIFY)
    audit = base | (1 << PrecisionEvent.RELEASE) | (1 << PrecisionEvent.AUDIT)
    verification = audit | (1 << PrecisionEvent.VERIFY)
    try:
        outcome = PrecisionOutcome(receipt.outcome)
    except ValueError as error:
        raise RuntimeError(
            "native precision execution returned an invalid receipt"
        ) from error
    required = {
        PrecisionOutcome.QUALIFIED: base,
        PrecisionOutcome.AUDITED: audit,
        PrecisionOutcome.VERIFIED: verification,
        PrecisionOutcome.REJECTED: verification,
    }.get(outcome)
    retried = bool(receipt.attempted_events & fallback)
    expected_attempts = (
        (required | fallback) if required is not None and retried else required
    )
    expected_completed = (
        (expected_attempts & ~candidate) if retried else expected_attempts
    )
    if (
        receipt.struct_size != ctypes.sizeof(_Receipt)
        or receipt.abi_version != _native.ABI_VERSION
        or receipt.policy_version != 1
        or required is None
        or (retried and not retry_candidate)
        or receipt.attempted_events != attempted
        or receipt.completed_events != completed
        or attempted != expected_attempts
        or completed != expected_completed
        or decisions.get(PrecisionEvent.CLASSIFY)
        != int(outcome == PrecisionOutcome.QUALIFIED)
        or (
            outcome != PrecisionOutcome.QUALIFIED
            and decisions.get(PrecisionEvent.AUDIT)
            != int(outcome == PrecisionOutcome.AUDITED)
        )
        or (
            outcome in (PrecisionOutcome.VERIFIED, PrecisionOutcome.REJECTED)
            and decisions.get(PrecisionEvent.VERIFY)
            != int(outcome == PrecisionOutcome.VERIFIED)
        )
    ):
        raise RuntimeError(
            "native precision execution returned an inconsistent receipt"
        )
    return outcome
