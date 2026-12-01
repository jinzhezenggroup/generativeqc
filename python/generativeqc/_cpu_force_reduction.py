"""Bind ordered FP64 stationary sources to the selected CPU native package."""

import ctypes as ct
from collections.abc import Mapping
from typing import Any

import numpy as np
from generativeqc_compiler.method.stationary_gradient import StationaryGradientPlan

_DOUBLE_POINTER = ct.POINTER(ct.c_double)
_SIZE_MAX = ct.c_size_t(-1).value


def packaged_force_reduction(
    plan: StationaryGradientPlan,
    components: Mapping[str, np.ndarray],
    atoms: int,
    library: Any,
    *,
    budget_bytes: int,
) -> np.ndarray | None:
    """Reduce components natively, or return None if this package lacks the ABI."""
    quote = getattr(library, "generativeqc_cpu_force_reduction_capacity_v1", None)
    reduce = getattr(library, "generativeqc_cpu_force_reduce_v1", None)
    if quote is None or reduce is None:
        return None
    if type(atoms) is not int or not 1 <= atoms <= _SIZE_MAX // 3:
        raise ValueError("native CPU force reduction requires a positive atom count")
    sources = plan.validate_source_coverage(sources=components)
    quote.argtypes = [ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    quote.restype = ct.c_int
    native_bytes = ct.c_size_t()
    if quote(atoms, len(sources), ct.byref(native_bytes)):
        raise ValueError("native CPU force reduction capacity is not representable")
    caller_bytes = 3 * atoms * ct.sizeof(ct.c_double) + len(sources) * ct.sizeof(
        _DOUBLE_POINTER
    )
    if budget_bytes < native_bytes.value + caller_bytes:
        raise MemoryError("native CPU force reduction exceeds its host reservation")

    # Borrow aligned, contiguous component buffers
    # rather than retaining a second full source panel beside the native candidate.
    values = [components[source] for source in sources]
    for source, value in zip(sources, values, strict=True):
        if (
            value.shape != (atoms, 3)
            or value.dtype != np.float64
            or not value.flags.c_contiguous
            or not value.flags.aligned
        ):
            raise ValueError(
                f"expected an aligned, contiguous float64 component: {source}"
            )
    pointers = (_DOUBLE_POINTER * len(sources))(
        *(value.ctypes.data_as(_DOUBLE_POINTER) for value in values)
    )
    output = np.empty((atoms, 3), dtype=np.float64)
    reduce.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_DOUBLE_POINTER),
        _DOUBLE_POINTER,
        ct.c_size_t,
        ct.c_size_t,
    ]
    reduce.restype = ct.c_int
    status = reduce(
        atoms,
        len(sources),
        pointers,
        output.ctypes.data_as(_DOUBLE_POINTER),
        output.size,
        native_bytes.value,
    )
    if status == -3:
        raise MemoryError("native CPU force reduction could not allocate its candidate")
    if status:
        raise ValueError(f"native CPU force reduction failed ({status})")
    return output
