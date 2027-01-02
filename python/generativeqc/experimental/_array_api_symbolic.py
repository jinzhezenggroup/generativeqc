"""Bounded TensorIR capture and exact scientific extension implementations.

This private adapter is not a standard Array API namespace. Its eager helpers
validate the same scientific subset used by capture and extension operations.
"""

from __future__ import annotations

import builtins
import inspect
import typing
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

import numpy as np
from generative_compiler.array_api import (
    ExactScalar,
    SymbolicArray,
    input_array,
)
from generative_compiler.array_api import namespace as _namespace
from generative_compiler.array_api import validation as _validation
from generative_compiler.array_api.trace import active_capture as _active_capture
from generative_compiler.tensor import (
    Index,
    TensorSpec,
)
from generative_compiler.tensor import (
    cast as _cast,
)

API_VERSION = 1

float32 = np.dtype("float32")
float64 = np.dtype("float64")
_HOST_CONTAINER_MAX_DEPTH = 64
_HOST_CONTAINER_MAX_ITEMS = 1_000_000
_CAPTURE_BACKEND: ContextVar[str | None] = ContextVar(
    "prod_capture_backend", default=None
)


@contextmanager
def _capture_backend(backend: str) -> typing.Iterator[None]:
    """Scope frontend-specific qualification without changing TensorIR identity."""
    token = _CAPTURE_BACKEND.set(backend)
    try:
        yield
    finally:
        _CAPTURE_BACKEND.reset(token)


def _symbolic(*values: object) -> builtins.bool:
    return builtins.any(isinstance(value, SymbolicArray) for value in values)


def _check_host_values(value: object) -> frozenset[str]:
    """Reject hidden devices and classify bounded host leaves before coercion."""
    pending = [(value, 0)]
    seen: set[int] = set()
    kinds: set[str] = set()
    inspected = 0
    while pending:
        item, depth = pending.pop()
        inspected += 1
        if inspected > _HOST_CONTAINER_MAX_ITEMS:
            raise ValueError("host container inspection exceeds 1000000 items")
        if isinstance(item, np.ndarray):
            if not item.dtype.hasobject:
                kinds.add("bool" if item.dtype == np.dtype("bool") else "real")
                continue
            children = item.flat
            child_count = item.size
        elif type(item) is builtins.bool or isinstance(item, np.bool_):
            # NumPy >= 2.6 scalars expose __dlpack_device__(); classify host
            # NumPy scalars before rejecting external DLPack device objects.
            kinds.add("bool")
            continue
        elif type(item) in (int, float, complex, str, Fraction) or isinstance(
            item, np.generic
        ):
            kinds.add("real")
            continue
        elif isinstance(item, type) and issubclass(item, np.generic):
            # NumPy >= 2.6 scalar classes also carry the __dlpack_device__
            # descriptor; classify them as unknown host types so dtype helpers
            # (_dtype_of) stay unblocked without accepting scalar types in asarray.
            kinds.add("unknown" if depth == 0 else "unknown-nested")
            continue
        else:
            if callable(getattr(item, "__dlpack_device__", None)) or (
                inspect.getattr_static(item, "__cuda_array_interface__", None)
                is not None
            ):
                raise TypeError(
                    "asarray does not perform implicit external-device transfer; "
                    "use import_dlpack for an explicit handoff"
                )
            if not isinstance(item, (list, tuple)):
                kinds.add("unknown" if depth == 0 else "unknown-nested")
                continue
            children = item
            child_count = len(item)
        identity = id(item)
        if identity not in seen:
            if child_count and depth >= _HOST_CONTAINER_MAX_DEPTH:
                raise ValueError("host container nesting exceeds 64 levels")
            if inspected + len(pending) + child_count > _HOST_CONTAINER_MAX_ITEMS:
                raise ValueError("host container inspection exceeds 1000000 items")
            seen.add(identity)
            pending.extend((child, depth + 1) for child in children)
    return frozenset(kinds)


def _probe_array_like_without_copy(value: object) -> np.ndarray:
    """Inspect one host array-like while preserving a strict no-copy request."""
    protocol = getattr(value, "__array__", None)
    if not callable(protocol):
        return np.array(value, copy=False)
    try:
        array = protocol(None, copy=False)
    except TypeError as error:
        raise TypeError(
            "copy=False array-like inputs require __array__ support for copy=False"
        ) from error
    if not isinstance(array, np.ndarray):
        raise TypeError("__array__ must return a NumPy array")
    return array


def _eager_data_array(value: object) -> np.ndarray:
    # Reuse the public host boundary before NumPy can invoke foreign array hooks.
    array = asarray(value)
    assert isinstance(array, np.ndarray)
    return _finite_eager(array)


def _eager_array(value: object) -> np.ndarray:
    array = _eager_data_array(value)
    if array.dtype not in (float32, float64):
        raise TypeError("floating arithmetic requires real float32 or float64 arrays")
    return array


def _finite_eager(value: typing.Any) -> typing.Any:
    if not np.all(np.isfinite(value)):
        raise ValueError("eager TensorIR reference values must be finite")
    return value


def _eager_compute(
    operation: typing.Callable[..., typing.Any],
    *operands: object,
    **kwargs: typing.Any,
) -> typing.Any:
    with np.errstate(all="ignore"):
        result = operation(*operands, **kwargs)
    return _finite_eager(result)


def _eager_scalar(value: object, dtype: np.dtype, name: str) -> np.ndarray:
    factor = _validation.validate_generic_scalar(value, name)
    with np.errstate(all="ignore"):
        return _finite_eager(np.asarray(float(factor), dtype=dtype))


def _eager_operands(
    *values: object, scalars: builtins.bool = False
) -> tuple[np.ndarray, ...]:
    arrays = tuple(
        None
        if scalars and type(value) in (int, float, str, Fraction)
        else _eager_array(value)
        for value in values
    )
    dtype = (
        float64
        if builtins.any(
            array is not None and array.dtype == float64 for array in arrays
        )
        else float32
        if builtins.any(array is not None for array in arrays)
        else float64
    )
    return tuple(
        _eager_scalar(value, dtype, "arithmetic scalar")
        if array is None
        else np.asarray(array, dtype=dtype)
        for value, array in zip(values, arrays, strict=True)
    )


def add(x1: object, x2: object) -> typing.Any:
    """Add two arrays elementwise, with eager NumPy or symbolic TensorIR dispatch.

    Host scalar operands must be exact arithmetic values; array dtypes must agree.
    """
    if _symbolic(x1, x2):
        return _namespace.add(x1, x2)
    return _eager_compute(np.add, *_eager_operands(x1, x2, scalars=True))


def subtract(x1: object, x2: object) -> typing.Any:
    """Subtract the second array from the first elementwise.

    Use symbolic values to build TensorIR; concrete inputs execute on the host.
    """
    if _symbolic(x1, x2):
        return _namespace.subtract(x1, x2)
    return _eager_compute(np.subtract, *_eager_operands(x1, x2, scalars=True))


def multiply(x1: object, x2: object) -> typing.Any:
    """Multiply two arrays elementwise without implicit dtype promotion."""
    if _symbolic(x1, x2):
        return _namespace.multiply(x1, x2)
    return _eager_compute(np.multiply, *_eager_operands(x1, x2, scalars=True))


def divide(x1: object, x2: object) -> typing.Any:
    """Divide the first array by the second elementwise.

    Non-finite eager results raise ValueError instead of being returned silently.
    """
    if _symbolic(x1, x2):
        return _namespace.divide(x1, x2)
    return _eager_compute(np.divide, *_eager_operands(x1, x2, scalars=True))


def _compare(op: str, x1: object, x2: object) -> typing.Any:
    """Keep the finite-only reference boundary before forming bool results."""
    if _symbolic(x1, x2):
        return getattr(_namespace, op)(x1, x2)
    if builtins.all(type(value) in (int, float, str, Fraction) for value in (x1, x2)):
        raise TypeError(f"{op} requires at least one array operand")
    return _eager_compute(getattr(np, op), *_eager_operands(x1, x2, scalars=True))


def equal(x1: object, x2: object) -> typing.Any:
    """Compare finite real operands elementwise for equality."""
    return _compare("equal", x1, x2)


def where(condition: object, x1: object, x2: object) -> typing.Any:
    """Select finite real branches on the bounded captured/reference path."""
    if _symbolic(condition, x1, x2) or _active_capture():
        return _namespace.where(condition, x1, x2)
    predicate = _eager_data_array(condition)
    if predicate.dtype != np.dtype("bool"):
        raise TypeError("where condition must be bool data")
    return _eager_compute(np.where, predicate, *_eager_operands(x1, x2, scalars=True))


def minimum(x1: object, x2: object) -> SymbolicArray:
    """Capture finite generic real minimum, including named compiler inputs."""
    return _namespace.minimum(x1, x2)


def maximum(x1: object, x2: object) -> SymbolicArray:
    """Capture finite generic real maximum, including named compiler inputs."""
    return _namespace.maximum(x1, x2)


def clip(x: object, min: object = None, max: object = None) -> SymbolicArray:
    """Capture bounded finite generic real clamping without changing eager clip."""
    return _namespace.clip(x, min, max)


def not_equal(x1: object, x2: object) -> typing.Any:
    """Compare finite real operands elementwise for inequality."""
    return _compare("not_equal", x1, x2)


def greater(x1: object, x2: object) -> typing.Any:
    """Compare whether each finite real element is greater than its peer."""
    return _compare("greater", x1, x2)


def greater_equal(x1: object, x2: object) -> typing.Any:
    """Compare whether each finite real element is at least its peer."""
    return _compare("greater_equal", x1, x2)


def less(x1: object, x2: object) -> typing.Any:
    """Compare whether each finite real element is less than its peer."""
    return _compare("less", x1, x2)


def less_equal(x1: object, x2: object) -> typing.Any:
    """Compare whether each finite real element is at most its peer."""
    return _compare("less_equal", x1, x2)


def logical_and(x1: object, x2: object) -> typing.Any:
    """Compute elementwise Boolean conjunction on eager or symbolic bool arrays."""
    if _symbolic(x1, x2) or _active_capture():
        return _namespace.logical_and(x1, x2)
    left = _eager_data_array(x1)
    right = _eager_data_array(x2)
    if left.dtype != np.dtype("bool") or right.dtype != np.dtype("bool"):
        raise TypeError("logical_and requires bool operands")
    return np.logical_and(left, right)


def logical_or(x1: object, x2: object) -> typing.Any:
    """Compute elementwise Boolean disjunction on eager or symbolic bool arrays."""
    if _symbolic(x1, x2) or _active_capture():
        return _namespace.logical_or(x1, x2)
    left = _eager_data_array(x1)
    right = _eager_data_array(x2)
    if left.dtype != np.dtype("bool") or right.dtype != np.dtype("bool"):
        raise TypeError("logical_or requires bool operands")
    return np.logical_or(left, right)


def logical_not(x: object) -> typing.Any:
    """Compute elementwise Boolean negation on an eager or symbolic bool array."""
    if _symbolic(x) or _active_capture():
        return _namespace.logical_not(x)
    array = _eager_data_array(x)
    if array.dtype != np.dtype("bool"):
        raise TypeError("logical_not requires bool data")
    return np.logical_not(array)


def positive(x: object) -> typing.Any:
    """Preserve a real array under eager or symbolic unary plus."""
    if isinstance(x, SymbolicArray):
        return _namespace.positive(x)
    return _eager_compute(np.positive, _eager_array(x))


def negative(x: object) -> typing.Any:
    """Negate each element of a host or symbolic array."""
    if isinstance(x, SymbolicArray):
        return _namespace.negative(x)
    return _eager_compute(np.negative, _eager_array(x))


def pow(x: object, exponent: object) -> typing.Any:
    """Raise an array to an exact scalar exponent.

    Inputs must be strictly positive; unrepresentable exponents are rejected.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.pow(x, exponent)
    array = _eager_array(x)
    if np.any(array <= 0):
        raise ValueError("tensor power domain requires strictly positive input")
    factor = _validation.validate_generic_scalar(exponent, "exponent")
    rounded = _eager_scalar(factor, array.dtype, "exponent")
    if factor and rounded == 0:
        raise ValueError("power exponent is not representable")
    return _eager_compute(np.power, array, rounded)


def exp(x: object) -> typing.Any:
    """Apply the exponential function elementwise to host or symbolic input."""
    if isinstance(x, SymbolicArray):
        return _namespace.exp(x)
    return _eager_compute(np.exp, _eager_array(x))


def log(x: object) -> typing.Any:
    """Take the elementwise natural logarithm of strictly positive values."""
    if isinstance(x, SymbolicArray):
        return _namespace.log(x)
    array = _eager_array(x)
    if np.any(array <= 0):
        raise ValueError("tensor log domain requires strictly positive input")
    return _eager_compute(np.log, array)


def sqrt(x: object) -> typing.Any:
    """Take the elementwise square root of nonnegative values."""
    if isinstance(x, SymbolicArray):
        return _namespace.sqrt(x)
    array = _eager_array(x)
    if np.any(array < 0):
        raise ValueError("tensor sqrt domain requires nonnegative input")
    return _eager_compute(np.sqrt, array)


def sin(x: object) -> typing.Any:
    """Apply the elementwise sine function to host or symbolic input."""
    if isinstance(x, SymbolicArray):
        return _namespace.sin(x)
    return _eager_compute(np.sin, _eager_array(x))


def cos(x: object) -> typing.Any:
    """Apply the elementwise cosine function to host or symbolic input."""
    if isinstance(x, SymbolicArray):
        return _namespace.cos(x)
    return _eager_compute(np.cos, _eager_array(x))


def tanh(x: object) -> typing.Any:
    """Apply the elementwise hyperbolic tangent to host or symbolic input."""
    if isinstance(x, SymbolicArray):
        return _namespace.tanh(x)
    return _eager_compute(np.tanh, _eager_array(x))


def atan2(x1: object, x2: object) -> typing.Any:
    """Apply the elementwise two-argument arctangent to host or symbolic inputs."""
    if _symbolic(x1, x2):
        return _namespace.atan2(x1, x2)
    return _eager_compute(np.arctan2, *_eager_operands(x1, x2, scalars=True))


def square(x: object) -> typing.Any:
    """Return elementwise squares for an eager or symbolic array."""
    if isinstance(x, SymbolicArray):
        return _namespace.square(x)
    return _eager_compute(np.square, _eager_array(x))


def reciprocal(x: object) -> typing.Any:
    """Return elementwise reciprocals for an eager or symbolic array."""
    if isinstance(x, SymbolicArray):
        return _namespace.reciprocal(x)
    return _eager_compute(np.reciprocal, _eager_array(x))


def reshape(
    x: object,
    shape: tuple[int, ...],
    *,
    indices: tuple[Index, ...] | None = None,
) -> typing.Any:
    """Reshape an array, preserving its element count.

    Explicit TensorIR indices are only supported for symbolic arrays.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.reshape(x, shape, indices=indices)
    if indices is not None:
        raise ValueError("explicit TensorIR indices require a symbolic array")
    array = _eager_data_array(x)
    return np.reshape(array, _validation.validate_reshape_shape(shape, array.size))


def broadcast_to(
    x: object,
    shape: tuple[int, ...],
    *,
    indices: tuple[Index, ...] | None = None,
    axes: tuple[int, ...] | None = None,
) -> typing.Any:
    """Broadcast an array to a requested shape.

    Explicit indices and axes are reserved for symbolic TensorIR values.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.broadcast_to(x, shape, indices=indices, axes=axes)
    if indices is not None or axes is not None:
        raise ValueError(
            "explicit TensorIR broadcast metadata requires a symbolic array"
        )
    return np.broadcast_to(
        _eager_data_array(x), _validation.validate_shape(shape, "broadcast_to")
    )


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """Return the common broadcast shape without creating arrays."""
    return _namespace.broadcast_shapes(*shapes)


def broadcast_arrays(*arrays: object) -> tuple[typing.Any, ...]:
    """Broadcast eager arrays or generic symbolic arrays to one common shape.

    Preserve each input dtype. Symbolic inputs must all be SymbolicArray values
    with generic index spaces; an empty argument list returns an empty tuple.
    """
    if not arrays:
        return ()
    if builtins.any(isinstance(value, SymbolicArray) for value in arrays):
        return _namespace.broadcast_arrays(*arrays)
    values = tuple(_eager_data_array(value) for value in arrays)
    return tuple(np.broadcast_arrays(*values))


def concat(arrays: object, /, *, axis: int | None = 0) -> SymbolicArray:
    """Capture a static sequence as one positional TensorIR join."""
    return _namespace.concat(arrays, axis=axis)


def stack(arrays: object, /, *, axis: int = 0) -> SymbolicArray:
    """Capture a static sequence joined on a newly inserted axis."""
    return _namespace.stack(arrays, axis=axis)


def expand_dims(x: object, axis: int | tuple[int, ...]) -> typing.Any:
    """Insert singleton dimensions at unique signed axes in eager or generic symbolic arrays."""
    if isinstance(x, SymbolicArray):
        return _namespace.expand_dims(x, axis)
    array = _eager_data_array(x)
    _validation.validate_expand_shape(array.shape, axis)
    return np.expand_dims(array, axis)


def squeeze(x: object, axis: int | tuple[int, ...]) -> typing.Any:
    """Remove the specified singleton axes from an eager or generic symbolic array."""
    if isinstance(x, SymbolicArray):
        return _namespace.squeeze(x, axis)
    array = _eager_data_array(x)
    _validation.validate_squeezed_shape(array.shape, axis)
    return np.squeeze(array, axis=axis)


def moveaxis(
    x: object, source: int | tuple[int, ...], destination: int | tuple[int, ...]
) -> typing.Any:
    """Move selected axes to matching destinations, preserving the order of the others."""
    if isinstance(x, SymbolicArray):
        return _namespace.moveaxis(x, source, destination)
    array = _eager_data_array(x)
    order = _validation.validate_moveaxis_order(array.ndim, source, destination)
    return np.transpose(array, order)


def flip(x: object, *, axis: int | tuple[int, ...] | None = None) -> typing.Any:
    """Reverse the selected axes, or all axes when axis is None.

    Symbolic inputs require generic index spaces and at most 65,536 elements
    along each flipped axis to bound the static gather maps.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.flip(x, axis=axis)
    array = _eager_data_array(x)
    axes = (
        tuple(range(array.ndim))
        if axis is None
        else _validation.normalize_axes(axis, array.ndim, "flip")
    )
    return np.flip(array, axis=axes)


def roll(
    x: object,
    shift: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
) -> typing.Any:
    """Roll generic arrays along static axes using bounded gather maps."""
    if isinstance(x, SymbolicArray):
        return _namespace.roll(x, shift, axis=axis)
    return np.roll(_eager_data_array(x), shift, axis=axis)


def repeat(x: object, repeats: int, *, axis: int | None = None) -> typing.Any:
    """Repeat elements using a static integer count during capture."""
    if isinstance(x, SymbolicArray):
        return _namespace.repeat(x, repeats, axis=axis)
    return np.repeat(_eager_data_array(x), repeats, axis=axis)


def tile(x: object, repetitions: tuple[int, ...]) -> typing.Any:
    """Tile whole blocks using static repetition metadata during capture."""
    if isinstance(x, SymbolicArray):
        return _namespace.tile(x, repetitions)
    return np.tile(_eager_data_array(x), repetitions)


def slice(x: object, ranges: tuple[tuple[int, int], ...]) -> typing.Any:
    """Select a half-open (start, stop) range along every input axis.

    Ranges must lie inside the input shape; slicing never changes the axis rank.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.slice(x, ranges)
    array = _eager_data_array(x)
    if not isinstance(ranges, tuple) or builtins.any(
        not isinstance(bounds, tuple)
        or len(bounds) != 2
        or builtins.any(type(bound) is not int for bound in bounds)
        for bounds in ranges
    ):
        raise TypeError("slice ranges must be a static tuple of (start, stop) pairs")
    if len(ranges) != array.ndim:
        raise ValueError("slice requires one half-open range per axis")
    if builtins.any(
        not 0 <= start <= stop <= extent
        for (start, stop), extent in zip(ranges, array.shape, strict=True)
    ):
        raise ValueError("slice range is outside its input axis")
    return array[tuple(builtins.slice(start, stop) for start, stop in ranges)]


def take(x: object, indices: object, *, axis: int | None = None) -> typing.Any:
    """Gather static integer tuples or runtime int64 arrays along one axis."""
    if _symbolic(x, indices):
        return _namespace.take(x, indices, axis=axis)
    array = _eager_data_array(x)
    normalized_axis = _validation.validate_take_axis(axis, array.ndim)
    if isinstance(indices, np.ndarray) and indices.dtype == np.dtype("int64"):
        if indices.ndim != 1:
            raise TypeError("runtime take indices must be one-dimensional int64")
        if np.any(indices < 0) or np.any(indices >= array.shape[normalized_axis]):
            raise ValueError("gather position is outside its input axis")
        return np.take(array, indices, axis=normalized_axis)
    positions = _validation.validate_take_indices(indices, array.shape[normalized_axis])
    return np.take(array, positions, axis=normalized_axis)


def scatter_add(
    target: object,
    indices: object,
    updates: object,
    *,
    axis: int = 0,
) -> typing.Any:
    """Accumulate updates into target at runtime int64 indices along axis."""
    if _symbolic(target, indices, updates) or _active_capture():
        return _namespace.scatter_add(target, indices, updates, axis=axis)
    dst = _eager_array(target)
    idx = np.asarray(indices)
    src = _eager_array(updates)
    if idx.dtype != np.dtype("int64") or idx.ndim != 1:
        raise TypeError("scatter_add indices must be a one-dimensional int64 array")
    pos = _validation.validate_axis(axis, dst.ndim, "scatter_add")
    expected_shape = (*dst.shape[:pos], idx.shape[0], *dst.shape[pos + 1 :])
    if src.shape != expected_shape:
        raise ValueError(
            f"scatter_add updates shape {src.shape} must match {expected_shape}"
        )
    if np.any(idx < 0) or np.any(idx >= dst.shape[pos]):
        raise ValueError("scatter_add coordinate is outside its target axis")
    dtype = np.result_type(dst.dtype, src.dtype)
    out = np.array(dst, dtype=dtype, copy=True)
    moved_out = np.moveaxis(out, pos, 0)
    moved_src = np.moveaxis(np.asarray(src, dtype=dtype), pos, 0)
    np.add.at(moved_out, idx, moved_src)
    return _finite_eager(out)


def scatter_max(
    target: object,
    indices: object,
    updates: object,
    *,
    axis: int = 0,
) -> typing.Any:
    """Scatter-max updates into target at runtime int64 indices along axis."""
    if _symbolic(target, indices, updates) or _active_capture():
        return _namespace.scatter_max(target, indices, updates, axis=axis)
    dst = _eager_array(target)
    idx = np.asarray(indices)
    src = _eager_array(updates)
    if idx.dtype != np.dtype("int64") or idx.ndim != 1:
        raise TypeError("scatter_max indices must be a one-dimensional int64 array")
    pos = _validation.validate_axis(axis, dst.ndim, "scatter_max")
    expected_shape = (*dst.shape[:pos], idx.shape[0], *dst.shape[pos + 1 :])
    if src.shape != expected_shape:
        raise ValueError(
            f"scatter_max updates shape {src.shape} must match {expected_shape}"
        )
    if np.any(idx < 0) or np.any(idx >= dst.shape[pos]):
        raise ValueError("scatter_max coordinate is outside its target axis")
    dtype = np.result_type(dst.dtype, src.dtype)
    out = np.array(dst, dtype=dtype, copy=True)
    moved_out = np.moveaxis(out, pos, 0)
    moved_src = np.moveaxis(np.asarray(src, dtype=dtype), pos, 0)
    np.maximum.at(moved_out, idx, moved_src)
    return _finite_eager(out)


def stop_gradient(x: object) -> typing.Any:
    """Return x unchanged while stopping gradient flow during AD."""
    if isinstance(x, SymbolicArray):
        return _namespace.stop_gradient(x)
    return _eager_array(x)


def sum(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    dtype: object = None,
    keepdims: builtins.bool = False,
) -> typing.Any:
    """Capture finite reductions with an optional explicit real input cast."""
    if isinstance(x, SymbolicArray):
        if dtype is not None and _CAPTURE_BACKEND.get() == "cuda":
            raise ValueError(
                "sum explicit dtype capture is not qualified for backend='cuda'"
            )
        target = None if dtype is None else _dtype_name(dtype)
        return _namespace.sum(x, axis=axis, dtype=target, keepdims=keepdims)
    array = _eager_array(x)
    if dtype is not None:
        raise ValueError("frontend sum does not insert dtype conversions")
    if type(keepdims) is not builtins.bool:
        raise TypeError("keepdims must be a bool")
    axes = _validation.validate_reduction_axes(axis, array.ndim, "sum")
    return _eager_compute(np.sum, array, axis=axes, keepdims=keepdims)


def prod(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    dtype: object = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Capture finite generic products with an optional explicit input cast."""
    if _CAPTURE_BACKEND.get() == "cuda":
        raise ValueError("prod capture is not qualified for backend='cuda'")
    target = None if dtype is None else _dtype_name(dtype)
    return _namespace.prod(x, axis=axis, dtype=target, keepdims=keepdims)


def var(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    correction: float = 0.0,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Capture finite centered variance without broadening backend admission."""
    if _CAPTURE_BACKEND.get() == "cuda":
        raise ValueError("var capture is not qualified for backend='cuda'")
    return _namespace.var(x, axis=axis, correction=correction, keepdims=keepdims)


def max(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Capture bounded finite generic maximum reductions."""
    return _namespace.max(x, axis=axis, keepdims=keepdims)


def min(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Capture bounded finite generic minimum reductions."""
    return _namespace.min(x, axis=axis, keepdims=keepdims)


def mean(
    x: object,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> typing.Any:
    """Average selected axes, optionally retaining singleton reduced dimensions.

    Support eager and symbolic arrays; reject reductions over zero elements.
    """
    if isinstance(x, SymbolicArray):
        return _namespace.mean(x, axis=axis, keepdims=keepdims)
    array = _eager_array(x)
    if type(keepdims) is not builtins.bool:
        raise TypeError("keepdims must be a bool")
    axes = _validation.validate_reduction_axes(axis, array.ndim, "mean")
    count = 1
    for position in axes:
        count *= array.shape[position]
    if count == 0:
        raise ValueError("mean of an empty reduction is unsupported")
    return _eager_compute(np.mean, array, axis=axes, keepdims=keepdims)


def permute_dims(x: object, axes: tuple[int, ...]) -> typing.Any:
    """Reorder the axes of a host or symbolic array."""
    if isinstance(x, SymbolicArray):
        return _namespace.permute_dims(x, axes)
    array = _eager_data_array(x)
    return np.transpose(array, _validation.validate_permutation(axes, array.ndim))


def matrix_transpose(x: object) -> typing.Any:
    """Swap the last two axes of a host or symbolic matrix-like array."""
    if isinstance(x, SymbolicArray):
        return _namespace.matrix_transpose(x)
    array = _eager_data_array(x)
    if array.ndim < 2:
        raise ValueError(
            "matrix_transpose requires an array with at least two dimensions"
        )
    return np.swapaxes(array, -1, -2)


def matmul(x1: object, x2: object) -> typing.Any:
    """Multiply matrices using the preview's eager or symbolic dispatch."""
    if _symbolic(x1, x2):
        return _namespace.matmul(x1, x2)
    return _eager_compute(np.matmul, *_eager_operands(x1, x2))


def tensordot(x1: object, x2: object, *, axes: object = 2) -> typing.Any:
    """Contract generic arrays along static axis pairs."""
    if _symbolic(x1, x2):
        return _namespace.tensordot(x1, x2, axes=axes)
    return _eager_compute(np.tensordot, *_eager_operands(x1, x2), axes=axes)


def vecdot(x1: object, x2: object, *, axis: object = -1) -> typing.Any:
    """Compute real vector dot products with broadcast batch dimensions."""
    if _symbolic(x1, x2):
        return _namespace.vecdot(x1, x2, axis=axis)
    return _eager_compute(np.vecdot, *_eager_operands(x1, x2), axis=axis)


def linalg_trace(x: object, *, offset: int = 0, dtype: object = None) -> SymbolicArray:
    """Capture a diagonal reduction with the existing explicit dtype policy."""
    return _namespace.matrix_trace(
        x, offset=offset, dtype=None if dtype is None else _dtype_name(dtype)
    )


def einsum(
    equation: str,
    *operands: object,
    coefficient: ExactScalar = 1,
) -> typing.Any:
    """Evaluate an Einstein-summation expression with an exact coefficient.

    Concrete operands follow the NumPy eager reference implementation.
    """
    if _symbolic(*operands):
        return _namespace.einsum(equation, *operands, coefficient=coefficient)
    arrays = _eager_operands(*operands)
    # Validate notation and repeated-label extents through the canonical frontend.
    # These inputs carry metadata only; eager numerical work still runs in NumPy.
    _namespace.einsum(
        equation,
        *(
            input_array(
                f"operand_{position}", _generic_spec(array, differentiable=False)
            )
            for position, array in enumerate(arrays)
        ),
        coefficient=coefficient,
    )
    factor = _validation.validate_exact_scalar(coefficient, "einsum coefficient")
    result = _eager_compute(np.einsum, equation, *arrays, optimize=False)
    return _eager_compute(
        np.multiply, result, _eager_scalar(factor, result.dtype, "einsum coefficient")
    )


def _dtype_name(dtype: object) -> str:
    try:
        name = np.dtype(dtype).name
    except TypeError as exc:
        raise TypeError("dtype must describe float32 or float64") from exc
    if name not in ("float32", "float64"):
        raise TypeError("experimental Array API currently supports float32/float64")
    return name


def _data_dtype_name(dtype: object) -> str:
    """Admit Boolean data without widening the existing real arithmetic helpers."""
    try:
        name = np.dtype(dtype).name
    except TypeError as exc:
        raise TypeError("dtype must describe bool, float32 or float64") from exc
    if name not in ("bool", "float32", "float64"):
        raise TypeError(
            "experimental Array API supports bool and real float32/float64 data"
        )
    return name


def _dtype_of(value: object) -> np.dtype:
    """Read an admitted data dtype without converting external array objects."""
    if isinstance(value, SymbolicArray):
        return np.dtype(_data_dtype_name(value.dtype))
    if isinstance(value, np.ndarray):
        _check_host_values(value)
        return np.dtype(_data_dtype_name(value.dtype))
    _check_host_values(value)
    return np.dtype(_data_dtype_name(value))


def astype(
    x: object,
    dtype: object,
    /,
    *,
    copy: builtins.bool = True,
    device: object = None,
) -> typing.Any:
    """Explicit float32/float64 conversion with no implicit device transfer."""
    if type(copy) is not builtins.bool:
        raise TypeError("astype copy must be a bool")
    if device is not None:
        raise ValueError("astype currently supports device=None only")
    target = _dtype_name(dtype)
    if isinstance(x, SymbolicArray):
        return _namespace.astype(x, target, copy=copy)
    array = _eager_array(x)
    if not copy and array.dtype.name == target:
        return array
    return _eager_compute(np.array, array, dtype=np.dtype(target), copy=True)


def can_cast(from_: object, to: object, /) -> builtins.bool:
    """Check Boolean identity or safe promotion in the real-float dtype lattice."""
    source, target = _dtype_of(from_), _dtype_of(to)
    return source == target or (source == float32 and target == float64)


def finfo(type: object, /) -> np.finfo:
    """Describe IEEE machine limits for the admitted real floating-point dtypes."""
    return np.finfo(np.dtype(_dtype_name(_dtype_of(type))))


def isdtype(dtype: object, kind: object) -> builtins.bool:
    """Inspect admitted dtypes using the standard dtype category vocabulary."""
    source = _dtype_of(dtype)
    categories = {
        "bool",
        "signed integer",
        "unsigned integer",
        "integral",
        "real floating",
        "complex floating",
        "numeric",
    }

    def matches(value: object) -> builtins.bool:
        if isinstance(value, str):
            if value not in categories:
                raise ValueError(f"unsupported dtype kind {value!r}")
            if source == np.dtype("bool"):
                return value == "bool"
            return value in ("real floating", "numeric")
        return source == _dtype_of(value)

    if isinstance(kind, tuple):
        return builtins.any(matches(item) for item in kind)
    return matches(kind)


def result_type(*arrays_and_dtypes: object) -> np.dtype:
    """Infer Boolean identity or a real-float common dtype with weak scalars."""
    dtypes: list[np.dtype] = []
    weak_numeric = False
    for value in arrays_and_dtypes:
        if type(value) in (int, float):
            weak_numeric = True
            continue
        dtypes.append(_dtype_of(value))
    if not dtypes:
        raise TypeError("result_type requires at least one array or dtype")
    if np.dtype("bool") in dtypes:
        if weak_numeric or builtins.any(dtype != np.dtype("bool") for dtype in dtypes):
            raise TypeError("bool and real dtype promotion is unsupported")
        return np.dtype("bool")
    return float64 if float64 in dtypes else float32


def asarray(
    value: object,
    *,
    dtype: object = None,
    copy: builtins.bool | None = None,
) -> typing.Any:
    """Convert a host value or preserve/cast one symbolic array.

    Concrete conversion is intentionally CPU/NumPy-only in this preview. Objects
    advertising DLPack are never silently copied from another array runtime; use
    ``import_dlpack`` for that explicit handoff.
    """
    if copy not in (None, True, False):
        raise TypeError("copy must be True, False, or None")
    if isinstance(value, SymbolicArray):
        if dtype is None:
            return value
        if value.dtype == "int64":
            if np.dtype(dtype) == np.dtype("int64"):
                return value
            raise TypeError("int64 TensorIR controls cannot be cast")
        name = _data_dtype_name(dtype)
        if name == value.dtype:
            return value
        if name == "bool" or value.dtype == "bool":
            raise TypeError("cross-kind bool/real TensorIR casts are unsupported")
        if copy is False:
            raise ValueError("asarray dtype conversion requires a copy")
        return SymbolicArray(_cast(value.node, name))
    source_kinds = _check_host_values(value)
    if "unknown-nested" in source_kinds:
        raise TypeError("nested host containers require scalar or NumPy array leaves")
    if "bool" in source_kinds and source_kinds != frozenset(("bool",)):
        raise TypeError("mixed bool/real host values are unsupported")
    source_array = (
        (_probe_array_like_without_copy(value) if copy is False else np.asarray(value))
        if source_kinds == frozenset(("unknown",))
        else None
    )
    if source_array is not None and source_array.dtype.hasobject:
        source_kinds = _check_host_values(source_array)
        if "unknown-nested" in source_kinds:
            raise TypeError(
                "host array-like object data require scalar or NumPy array leaves"
            )
        if "bool" in source_kinds and source_kinds != frozenset(("bool",)):
            raise TypeError("mixed bool/real host values are unsupported")
    target = None if dtype is None else _data_dtype_name(dtype)
    if not source_kinds:
        source_is_bool = target == "bool" if target is not None else False
    elif source_array is not None:
        source_is_bool = (
            source_kinds == frozenset(("bool",))
            if source_array.dtype.hasobject
            else source_array.dtype.name == "bool"
        )
    else:
        source_is_bool = source_kinds == frozenset(("bool",))
    if target is not None and (target == "bool") != source_is_bool:
        raise TypeError("cross-kind bool/real input conversion is unsupported")
    source = value if source_array is None else source_array
    if copy is True:
        array = np.array(source, dtype=target, copy=True)
    elif copy is False:
        array = np.array(source, dtype=target, copy=False)
    else:
        array = np.asarray(source, dtype=target)
    if array.dtype.name not in ("bool", "int64", "float32", "float64"):
        raise TypeError(
            "experimental Array API runtime inputs must have bool, int64, float32 or float64 dtype"
        )
    if (
        array.dtype.name == "int64"
        and dtype is None
        and not isinstance(value, np.ndarray)
    ):
        raise TypeError(
            "experimental Array API runtime inputs must have bool, float32 or float64 dtype"
        )
    return array


def arange(
    start: object,
    stop: object = None,
    step: object = 1,
    *,
    dtype: object = None,
    device: object = None,
) -> typing.Any:
    """Capture bounded floating arange constants on device=None."""
    _creation_device(device)
    if dtype is None:
        raise TypeError("symbolic arange requires an explicit float32 or float64 dtype")
    name = _dtype_name(dtype)
    return _namespace.arange(start, stop, step, dtype=name)


def eye(
    n_rows: int,
    n_cols: int | None = None,
    *,
    k: int = 0,
    dtype: object = None,
    device: object = None,
) -> typing.Any:
    """Capture bounded 2-D identity-like constants on device=None."""
    _creation_device(device)
    name = _creation_dtype(dtype)
    return _namespace.eye(n_rows, n_cols, k=k, dtype=name)


def _creation_dtype(dtype: object) -> str:
    return "float64" if dtype is None else _data_dtype_name(dtype)


def _creation_device(device: object) -> None:
    if device is not None:
        raise ValueError(
            "experimental creation only admits device=None (CPU reference); "
            "device selection requires a qualified backend"
        )


def full(
    shape: int | tuple[int, ...],
    fill_value: object,
    *,
    dtype: object = None,
    device: object = None,
) -> typing.Any:
    """Create a uniform Boolean or finite real array with an exact constant."""
    _creation_device(device)
    target = _validation.validate_creation_shape(shape)
    name = (
        "bool"
        if dtype is None and type(fill_value) is builtins.bool
        else _creation_dtype(dtype)
    )
    if dtype is None and type(fill_value) is int:
        raise TypeError(
            "full with an integer fill_value requires an integer dtype "
            "not supported by this preview; specify a floating dtype explicitly"
        )
    if name == "bool":
        if type(fill_value) is not builtins.bool:
            raise TypeError("bool full requires a bool fill value")
        factor = fill_value
    else:
        factor = _validation.validate_generic_scalar(fill_value, "full fill value")
    if _active_capture():
        return _namespace.full(target, factor, dtype=name)
    return _eager_compute(
        np.full,
        target,
        factor if name == "bool" else float(factor),
        dtype=np.dtype(name),
    )


def zeros(
    shape: int | tuple[int, ...], *, dtype: object = None, device: object = None
) -> typing.Any:
    """Create real or Boolean zeros on the CPU reference path."""
    name = _creation_dtype(dtype)
    return full(shape, False if name == "bool" else 0, dtype=name, device=device)


def ones(
    shape: int | tuple[int, ...], *, dtype: object = None, device: object = None
) -> typing.Any:
    """Create real or Boolean ones on the CPU reference path."""
    name = _creation_dtype(dtype)
    return full(shape, True if name == "bool" else 1, dtype=name, device=device)


def full_like(
    x: object,
    fill_value: object,
    *,
    dtype: object = None,
    device: object = None,
) -> typing.Any:
    """Create a uniform generic array inheriting the input's shape/dtype."""
    _creation_device(device)
    if isinstance(x, SymbolicArray):
        name = x.dtype if dtype is None else _data_dtype_name(dtype)
        if name == "bool":
            if type(fill_value) is not builtins.bool:
                raise TypeError("bool full_like requires a bool fill value")
            factor = fill_value
        else:
            factor = _validation.validate_generic_scalar(
                fill_value, "full_like fill value"
            )
        return _namespace.full_like(x, factor, dtype=name)
    array = _finite_eager(asarray(x))
    assert isinstance(array, np.ndarray)
    name = array.dtype.name if dtype is None else _data_dtype_name(dtype)
    if name == "bool":
        if type(fill_value) is not builtins.bool:
            raise TypeError("bool full_like requires a bool fill value")
        factor = fill_value
    else:
        factor = _validation.validate_generic_scalar(fill_value, "full_like fill value")
    return _eager_compute(
        np.full_like,
        array,
        factor if name == "bool" else float(factor),
        dtype=np.dtype(name),
    )


def _like_dtype(x: object, dtype: object) -> str:
    if dtype is not None:
        return _data_dtype_name(dtype)
    if isinstance(x, SymbolicArray):
        return x.dtype
    return _data_dtype_name(asarray(x).dtype)


def zeros_like(x: object, *, dtype: object = None, device: object = None) -> typing.Any:
    """Create zeros with the input shape and dtype unless dtype is specified."""
    _creation_device(device)
    name = _like_dtype(x, dtype)
    return full_like(x, False if name == "bool" else 0, dtype=name, device=device)


def ones_like(x: object, *, dtype: object = None, device: object = None) -> typing.Any:
    """Create ones with the input shape and dtype unless dtype is specified."""
    _creation_device(device)
    name = _like_dtype(x, dtype)
    return full_like(x, True if name == "bool" else 1, dtype=name, device=device)


bool = np.dtype("bool")


def _generic_spec(array: np.ndarray, *, differentiable: builtins.bool) -> TensorSpec:
    """Represent generic dimensions without erasing scientific index domains."""
    return TensorSpec(
        _validation.generic_indices(tuple(int(extent) for extent in array.shape)),
        dtype=array.dtype.name,
        role="parameter" if differentiable else "input",
        differentiable=differentiable,
    )
