"""Optional runtime adapters for CUDA Array API interoperability."""

from __future__ import annotations

import typing

from generativeqc_compiler.array_api.interop import (
    DLPackDevice,
    DLPackInteropError,
    dlpack_device,
    import_dlpack,
)

if typing.TYPE_CHECKING:
    from generativeqc_compiler.tensor.cuda_resident import PreparedResident


def upload_cuda_dlpack(resident: PreparedResident, name: str, source: object) -> None:
    """Copy one DLPack CUDA input into a named slot of a prepared resident plan.

    Requires CuPy, an open resident owner, and a same-device C-contiguous real
    FP32/FP64 view of the slot's exact shape and dtype. Import on the current
    CuPy stream for that device with ``copy=False``; the resident stream waits
    for its readiness event before copying into the plan's pinned arena. No
    host staging or device relocation is allowed. The import and event remain
    alive through synchronous completion; the resident retains only its copy.
    Invalid device/layout/type raises ``DLPackInteropError``; unknown slots or
    an unavailable resident owner fail without falling back to host execution.
    """
    from generativeqc_compiler.tensor.cuda_resident import PreparedResident

    if not isinstance(resident, PreparedResident):
        raise TypeError("CUDA DLPack upload requires a PreparedResident owner")
    with resident._lock:
        if not resident._pointer:
            raise RuntimeError("resident plan is closed")
        slot = resident._names.get(name)
        if slot is None:
            raise ValueError(f"unknown resident input {name!r}")
        spec = resident.plan.steps[resident.plan.inputs[slot]].node.spec
    if spec.dtype not in ("float32", "float64"):
        raise DLPackInteropError("resident DLPack inputs must be float32 or float64")
    ordinal = resident._device_ordinal
    expected = DLPackDevice(2, ordinal)  # kDLCUDA, not CUDA-host or CUDA-managed.
    if dlpack_device(source) != expected:
        raise DLPackInteropError("DLPack source must be on the resident CUDA device")
    try:
        import cupy
    except ImportError as error:
        raise DLPackInteropError("CUDA DLPack upload requires CuPy") from error

    # The producer runs outside the resident mutex. A concurrent close is
    # rechecked by the native upload owner before a pointer can be borrowed.
    with cupy.cuda.Device(ordinal):
        stream = cupy.cuda.get_current_stream()
        imported = import_dlpack(source, cupy, expected_device=expected)
        view = imported.array
        if imported.copy_control != "explicit-copy-false" or not isinstance(
            view, cupy.ndarray
        ):
            raise DLPackInteropError(
                "resident DLPack import requires explicit no-copy control"
            )
        if view.shape != spec.shape or view.dtype != cupy.dtype(spec.dtype):
            raise DLPackInteropError(
                f"DLPack input {name!r} must be {spec.dtype} with shape {spec.shape}"
            )
        if not view.flags.c_contiguous or (
            view.size
            and (
                any(stride < 0 for stride in view.strides)
                or view.data.ptr % spec.itemsize
            )
        ):
            raise DLPackInteropError(
                "resident DLPack input requires aligned C-contiguous storage"
            )
        ready = cupy.cuda.Event(disable_timing=True)
        ready.record(stream)
        resident._upload_device_span(name, view.data.ptr, view.nbytes, ready.ptr)
