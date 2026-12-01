"""Execution, exception and lifetime contracts of the selected HF controller."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from generativeqc import _native
from generativeqc._progressive_native import (
    HFEvent,
    HFOperationResult,
    _HFOperationOutputV2,
    run_hf_schedule,
)


@pytest.fixture
def library() -> Any:
    selected = _native.load_library()
    assert hasattr(selected, "generativeqc_progressive_hf_run_v1")
    return selected


def operation_log(
    source: int = 1,
    target: int = 3,
    retained: int = 1,
    failures: dict[HFEvent, BaseException] | None = None,
) -> tuple[Any, list[tuple[HFEvent, BaseException | None]], set[str]]:
    """Independent observable owner model; never execute scientific work."""
    events = []
    owners = set()
    failures = failures or {}

    def operation(event: HFEvent, exception_info: tuple) -> int:
        events.append((event, exception_info[1]))
        if event in (HFEvent.CLOSE_TARGET, HFEvent.CLOSE_SOURCE):
            owner = "target" if event == HFEvent.CLOSE_TARGET else "source"
            assert owner in owners
            owners.remove(owner)
        if event in failures:
            raise failures[event]
        if event == HFEvent.PREPARE_SOURCE:
            owners.add("source")
        elif event == HFEvent.PREPARE_TARGET:
            assert "source" in owners
            owners.add("target")
        elif event == HFEvent.PROJECT:
            assert owners == {"source", "target"}
        elif event == HFEvent.AUDIT_TARGET:
            assert not owners
        return {
            HFEvent.EXECUTE_SOURCE: source,
            HFEvent.EXECUTE_TARGET: target,
            HFEvent.RETAIN_TARGET: retained,
        }.get(event, 0)

    return operation, events, owners


@pytest.mark.parametrize("source", [0, 1])
@pytest.mark.parametrize("target", [0, 1, 3])
@pytest.mark.parametrize("retained", [0, 1])
def test_success_does_not_substitute_source_or_skip_cleanup(
    library: Any, source: int, target: int, retained: int
) -> None:
    operation, events, owners = operation_log(source, target, retained)
    expected_owner = (
        "native-v2-0"
        if hasattr(library, "generativeqc_progressive_hf_run_v2")
        else "native-v1"
    )
    assert run_hf_schedule(library, operation) == expected_owner
    seen = [event for event, _ in events]
    assert HFEvent.EXECUTE_TARGET in seen
    assert (HFEvent.PROJECT in seen) == bool(source)
    assert (HFEvent.RETAIN_TARGET in seen) == (target == 3)
    assert (HFEvent.AUDIT_TARGET in seen) == (target == 3 and bool(retained))
    assert not owners


@pytest.mark.parametrize("failure", list(HFEvent))
def test_each_callback_exception_cleans_prepared_owners_and_recovers(
    library: Any, failure: HFEvent
) -> None:
    original = MemoryError(f"injected {failure.name}")
    operation, events, owners = operation_log(failures={failure: original})
    with pytest.raises(MemoryError) as raised:
        run_hf_schedule(library, operation)
    assert raised.value is original
    assert not owners
    failed = False
    for event, prior in events:
        if failed and event in (HFEvent.CLOSE_TARGET, HFEvent.CLOSE_SOURCE):
            assert prior is original
        failed |= event == failure
    fresh, _, owners = operation_log()
    run_hf_schedule(library, fresh)
    assert not owners


def test_cleanup_failure_does_not_hide_first_exception(library: Any) -> None:
    original = KeyboardInterrupt("original cancellation")
    operation, _, owners = operation_log(
        failures={
            HFEvent.EXECUTE_TARGET: original,
            HFEvent.CLOSE_TARGET: RuntimeError("cleanup failure"),
        }
    )
    with pytest.raises(KeyboardInterrupt) as raised:
        run_hf_schedule(library, operation)
    assert raised.value is original
    assert not owners


def test_missing_protocol_never_runs_callbacks() -> None:
    operation, events, owners = operation_log()
    with pytest.raises(
        RuntimeError, match="lacks the progressive HF execution protocol"
    ):
        run_hf_schedule(SimpleNamespace(), operation)
    assert not events and not owners


def test_native_refusal_never_runs_callbacks() -> None:
    class Refusal:
        def __call__(self, *_args: Any) -> int:
            return _native.STATUS_INVALID_ARGUMENT

    library = SimpleNamespace(
        generativeqc_progressive_hf_run_v1=Refusal(),
        generativeqc_status_message=lambda _status: b"injected refusal",
    )
    operation, events, owners = operation_log()
    with pytest.raises(RuntimeError, match="injected refusal"):
        run_hf_schedule(library, operation)
    assert events == [] and not owners


def test_native_empty_receipt_is_not_success() -> None:
    class InvalidReceipt:
        def __call__(self, *_args: Any) -> int:
            return 0

    operation, events, _ = operation_log()
    with pytest.raises(RuntimeError, match="inconsistent receipt"):
        run_hf_schedule(
            SimpleNamespace(generativeqc_progressive_hf_run_v1=InvalidReceipt()),
            operation,
        )
    assert not events


def test_v2_callback_transfers_both_prepared_owners_explicitly() -> None:
    class Transfer:
        def __init__(self, batch: int, context: int) -> None:
            self.batch = batch
            self.context = context
            self.committed = False

        def commit(self) -> None:
            self.committed = True

    source = Transfer(0x101, 0x102)
    target = Transfer(0x201, 0x202)
    events = []

    class NativeV2:
        def __call__(self, callback: Any, _state: Any, receipt: Any, count: int) -> int:
            assert count == 2
            decisions = {
                HFEvent.PREPARE_SOURCE: HFOperationResult(native_owner=source),
                HFEvent.EXECUTE_SOURCE: 1,
                HFEvent.PREPARE_TARGET: HFOperationResult(native_owner=target),
                HFEvent.EXECUTE_TARGET: 3,
                HFEvent.RETAIN_TARGET: 1,
            }
            for event in HFEvent:
                output = _HFOperationOutputV2()
                status = callback(None, event, ctypes.byref(output))
                assert status == 0
                events.append(event)
                if event == HFEvent.PREPARE_SOURCE:
                    assert (output.batch, output.context) == (
                        source.batch,
                        source.context,
                    )
                elif event == HFEvent.PREPARE_TARGET:
                    assert (output.batch, output.context) == (
                        target.batch,
                        target.context,
                    )
                elif event in decisions:
                    assert output.flags == decisions[event]
            receipt[0] = (1 << len(HFEvent)) - 1
            receipt[1] = 15
            return 0

    library = SimpleNamespace(
        generativeqc_progressive_hf_run_v2=NativeV2(),
        generativeqc_status_message=lambda _status: b"injected failure",
    )

    def operation(event: HFEvent, _failure: tuple) -> int | HFOperationResult:
        return {
            HFEvent.PREPARE_SOURCE: HFOperationResult(native_owner=source),
            HFEvent.PREPARE_TARGET: HFOperationResult(native_owner=target),
            HFEvent.EXECUTE_SOURCE: 1,
            HFEvent.EXECUTE_TARGET: 3,
            HFEvent.RETAIN_TARGET: 1,
        }.get(event, 0)

    assert run_hf_schedule(library, operation) == "native-v2-paired"
    assert source.committed and target.committed
    assert events == list(HFEvent)


def test_reentrant_and_parallel_calls_have_independent_lifetimes(library: Any) -> None:
    def run(_index: int) -> None:
        operation, _, owners = operation_log()

        def reentrant(event: HFEvent, failure_info: tuple) -> int:
            if event == HFEvent.EXECUTE_TARGET:
                nested, _, nested_owners = operation_log(source=0)
                run_hf_schedule(library, nested)
                assert not nested_owners
            return operation(event, failure_info)

        run_hf_schedule(library, reentrant)
        assert not owners

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(40)))


@pytest.mark.parametrize("failed_owner", ["source", "target"])
@pytest.mark.parametrize("error_type", [MemoryError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("cleanup_raises", [False, True])
@pytest.mark.parametrize("failed_at", ["enter", "bookkeeping"])
def test_preparation_callback_failure_closes_acquired_owner(
    library: Any,
    monkeypatch: pytest.MonkeyPatch,
    failed_owner: str,
    error_type: type[BaseException],
    cleanup_raises: bool,
    failed_at: str,
) -> None:
    """A PREPARE callback may fail after prepare_batch returns an owned batch."""
    from generativeqc import progressive_controller as controller

    live: set[str] = set()
    entered: list[str] = []
    closed: list[tuple[str, tuple]] = []
    original = error_type("after successful preparation")
    injected = False

    class Owner:
        def __init__(self, name: str) -> None:
            self.name = name
            # PreparedBatch owns its resources before __enter__ checks openness.
            live.add(self.name)
            entered.append(self.name)

        def __enter__(self) -> Any:
            if failed_at == "enter" and self.name == failed_owner:
                raise original
            return self

        def __exit__(self, *failure_info: object) -> None:
            assert self.name in live
            live.remove(self.name)
            closed.append((self.name, failure_info))
            if cleanup_raises:
                raise RuntimeError("secondary cleanup failure")

        def execute(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                items=[SimpleNamespace(succeeded=False, status_message="cold source")]
            )

    def perf_counter() -> float:
        nonlocal injected
        if failed_at == "bookkeeping" and failed_owner in live and not injected:
            injected = True
            raise original
        return 0.0

    stage = SimpleNamespace(estimated_cost_units=1, error_evidence=None)
    plan = SimpleNamespace(problem=None, budget=None, stages=(stage, stage))
    source = SimpleNamespace(
        prepare_batch=lambda *_args, **_kwargs: Owner("source"), _library=library
    )
    target = SimpleNamespace(
        prepare_batch=lambda *_args, **_kwargs: Owner("target"), _library=library
    )
    monkeypatch.setattr(controller, "DeterministicHFPlan", SimpleNamespace)
    monkeypatch.setattr(controller, "make_deterministic_hf_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(controller, "time", SimpleNamespace(perf_counter=perf_counter))

    with pytest.raises(error_type) as raised:
        controller.run_progressive_hf(plan, source, target, [])
    assert raised.value is original
    assert not live
    assert [name for name, _ in closed] == list(reversed(entered))
    for _, failure_info in closed:
        assert failure_info[0] is error_type
        assert failure_info[1] is original
        traceback = failure_info[2]
        frames = []
        while traceback is not None:
            frames.append(traceback.tb_frame.f_code.co_name)
            traceback = traceback.tb_next
        assert ("perf_counter" if failed_at == "bookkeeping" else "__enter__") in frames

    # The failed call and its cleanup cannot poison the next native invocation.
    fresh, _, owners = operation_log()
    run_hf_schedule(library, fresh)
    assert not owners
