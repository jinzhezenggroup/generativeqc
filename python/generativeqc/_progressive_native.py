"""Synchronous transport for the native bounded progressive-HF schedule.

Only an already selected target library is consulted. Operations retain their
own scientific owners; callback exceptions are caught before the C boundary,
then re-raised with their original traceback after native-directed cleanup.
"""

from __future__ import annotations

import ctypes
import sys
import typing
from dataclasses import dataclass
from enum import IntEnum

from . import _native


class HFEvent(IntEnum):
    """Version-one operations; callback results are operation-specific flags."""

    PREPARE_SOURCE = 0
    EXECUTE_SOURCE = 1
    PREPARE_TARGET = 2
    PROJECT = 3
    EXECUTE_TARGET = 4
    RETAIN_TARGET = 5
    CLOSE_TARGET = 6
    CLOSE_SOURCE = 7
    AUDIT_TARGET = 8


@dataclass(frozen=True)
class HFOperationResult:
    """Callback flags and an optional explicit prepared-handle transfer."""

    flags: int = 0
    native_owner: typing.Any = None


class _HFOperationOutputV2(ctypes.Structure):
    """Version-two callback output; non-null handles transfer ownership."""

    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("batch", ctypes.c_void_p),
        ("context", ctypes.c_void_p),
    ]


def run_hf_schedule(library: typing.Any, operation: typing.Callable) -> str:
    """Run the required native stage and prepared-owner lifetime controller.

    ``operation(event, exception_info)`` returns flags and must close its owner
    when asked, including when an earlier operation failed. Cleanup receives the
    first exception's type, value and traceback, as a context manager would.
    """
    pending = None

    def invoke(event: HFEvent) -> int | HFOperationResult:
        nonlocal pending
        try:
            return operation(event, pending or (None, None, None))
        except BaseException:
            if pending is None:
                pending = sys.exc_info()
            raise

    query_v2 = getattr(library, "generativeqc_progressive_hf_run_v2", None)
    query_v1 = getattr(library, "generativeqc_progressive_hf_run_v1", None)
    if query_v2 is None and query_v1 is None:
        raise RuntimeError(
            "selected native library lacks the progressive HF execution protocol; "
            "install a matching native library"
        )
    transfer_count = 0
    if query_v2 is not None:
        callback_type_v2 = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_HFOperationOutputV2),
        )

        @callback_type_v2
        def callback(_state: int | None, event: int, output: typing.Any) -> int:
            nonlocal transfer_count
            try:
                response = invoke(HFEvent(event))
                if isinstance(response, HFOperationResult):
                    flags = response.flags
                    transfer = response.native_owner
                else:
                    flags = response
                    transfer = None
                output.contents.flags = flags
                if transfer is not None:
                    if event not in (HFEvent.PREPARE_SOURCE, HFEvent.PREPARE_TARGET):
                        raise ValueError(
                            "prepared handles may transfer only during prepare"
                        )
                    output.contents.batch = transfer.batch
                    output.contents.context = transfer.context
                    transfer.commit()
                    transfer_count += 1
                return 0
            except BaseException:  # noqa: BLE001 - Never unwind through libffi.
                return 1

        query_v2.argtypes = [
            callback_type_v2,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query_v2.restype = ctypes.c_int
        query = query_v2
        callback_handle = callback
    else:
        callback_type_v1 = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        )

        @callback_type_v1
        def callback(_state: int | None, event: int, output: typing.Any) -> int:
            try:
                response = invoke(HFEvent(event))
                output[0] = (
                    response.flags
                    if isinstance(response, HFOperationResult)
                    else response
                )
                return 0
            except BaseException:  # noqa: BLE001 - Never unwind through libffi.
                return 1

        query_v1.argtypes = [
            callback_type_v1,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query_v1.restype = ctypes.c_int
        query = query_v1
        callback_handle = callback
    receipt = (ctypes.c_uint64 * 2)()
    status = query(callback_handle, None, receipt, len(receipt))
    if pending is not None:
        raise pending[1].with_traceback(pending[2])
    _native.check(library, status)
    mandatory = sum(
        1 << event
        for event in (
            HFEvent.PREPARE_SOURCE,
            HFEvent.EXECUTE_SOURCE,
            HFEvent.PREPARE_TARGET,
            HFEvent.EXECUTE_TARGET,
            HFEvent.CLOSE_TARGET,
            HFEvent.CLOSE_SOURCE,
        )
    )
    completed, flags = receipt
    if (
        completed & mandatory != mandatory
        or completed >> len(HFEvent)
        or flags & ~15
        or bool(completed & (1 << HFEvent.PROJECT)) != bool(flags & 1)
        or (bool(flags & 4) and not flags & 2)
        or bool(completed & (1 << HFEvent.RETAIN_TARGET)) != bool(flags & 4)
        or (bool(flags & 8) and not flags & 4)
        or bool(completed & (1 << HFEvent.AUDIT_TARGET)) != bool(flags & 8)
    ):
        raise RuntimeError(
            "native progressive HF controller returned an inconsistent receipt"
        )
    if query_v2 is None:
        return "native-v1"
    return "native-v2-paired" if transfer_count == 2 else f"native-v2-{transfer_count}"
