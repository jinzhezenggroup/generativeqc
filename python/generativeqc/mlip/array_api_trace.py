"""Generic Array API 2025.12 symbolic tracer lowering third-party MLIPs to TensorIR.

Third-party pure Array API models (such as ``deepmd.dpmodel`` DPA4 and DPA4C)
dispatch array operations through ``array_api_compat.array_namespace(...)``.
Binding :class:`ArrayApiTracer` via
:func:`generativeqc_compiler.array_api.array.array_namespace_context` routes
those operations straight into GenerativeQC's ``TensorIR`` graph, automatically
externalizing large model parameter arrays as named static inputs for
``weights.bin`` and applying reverse-mode AD (``transpose_program``) to derive
exact conservative forces ``F = -dE/dR`` with zero hand-written gradients.
"""

from __future__ import annotations

import builtins
import math
import threading
import typing
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
from generativeqc_compiler.array_api import namespace as ns
from generativeqc_compiler.array_api.array import SymbolicArray
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    ad_program,
    execute,
    optimize,
    transpose_program,
)
from generativeqc_compiler.tensor import ir as tensor_ir

# Finite sentinel replacing ``-inf`` masks inside softmax/log-sum-exp so
# TensorIR's strict IEEE finite checks stay green while ``exp(-1e30) == 0``.
_FINITE_NEG_INF_F32 = -1.0e30
_FINITE_NEG_INF_F64 = -1.0e300

# Shared reentrant lock serializing global SymbolicArray / DeePMD helper
# monkey-patches across threads while allowing nested same-thread activation.
_TRACE_PATCH_LOCK = threading.RLock()
_MISSING = object()


def _norm_dtype(dtype: object, default: str = "float32") -> str:
    if dtype is None:
        return default
    if isinstance(dtype, str):
        if dtype in ("float32", "float64", "int64", "bool"):
            return dtype
        return np.dtype(dtype).name
    name = np.dtype(typing.cast("typing.Any", dtype)).name
    if name in ("int32", "int16", "int8", "uint8", "uint16", "uint32"):
        return "int64"
    return name


def _to_exact_scalar(value: object, dtype: str) -> Fraction | bool:
    if dtype == "bool":
        return builtins.bool(value)
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if not math.isfinite(fval):
            if fval < 0:
                fval = (
                    _FINITE_NEG_INF_F32 if dtype == "float32" else _FINITE_NEG_INF_F64
                )
            else:
                raise ValueError("positive infinity cannot enter finite TensorIR")
        return Fraction(fval)
    if isinstance(value, np.integer):
        return Fraction(int(value))
    return Fraction(str(value))


@dataclass(frozen=True)
class _SymbolicIntStack:
    """Array-API-compatible axis-0 stack of symbolic ``int64`` control arrays.

    Because TensorIR restricts ``int64`` tensors to immutable inputs, stacking
    symbolic index vectors (such as ``edge_index = xp.stack((src, dst), axis=0)``)
    keeps each constituent array intact and returns it zero-copy on integer
    indexing (``edge_index[0]``, ``edge_index[1]``).
    """

    items: tuple[SymbolicArray | _DeferredIntGather, ...]
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.items[0]).__array_namespace__(
            api_version=api_version
        )

    def __getitem__(self, key: object) -> SymbolicArray | _DeferredIntGather:
        if isinstance(key, tuple):
            row, rest = key[0], key[1:]
            if isinstance(row, int) and all(
                s is Ellipsis or (isinstance(s, slice) and s == slice(None))
                for s in rest
            ):
                return self.items[row]
        elif isinstance(key, int):
            return self.items[key]
        raise IndexError(f"unsupported symbolic int64 stack selector: {key!r}")


@dataclass(frozen=True)
class _DeferredIntGather:
    """Lazy composition ``source[index]`` or shape view for int64 control arrays.

    Because TensorIR restricts ``int64`` tensors to immutable inputs, gathering
    a floating table by ``atype[src_idx]`` is lowered identically as
    ``take(take(table, atype), src_idx)`` without materializing an ``int64``
    intermediate. When ``index is None``, this represents a pure shape view
    (for example ``reshape(atype, (1, N))``).
    """

    source: SymbolicArray | _DeferredIntGather
    index: SymbolicArray | None
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        base = self.index if self.index is not None else self.source
        return typing.cast("typing.Any", base).__array_namespace__(
            api_version=api_version
        )

    def __mul__(self, other: object) -> _DeferredPairIndex:
        if isinstance(other, (int, np.integer)):
            return _DeferredPairIndex(
                i_idx=self, j_idx=None, stride=int(other), shape=self.shape
            )
        return NotImplemented

    def __rmul__(self, other: object) -> _DeferredPairIndex:
        return self.__mul__(other)


@dataclass(frozen=True)
class _DeferredPairIndex:
    """Lazy flattened 2D int64 index ``i_idx * stride + j_idx`` for pair-table lookup.

    Lowers ``take(table_2d_flat, i * S + j, axis=0)`` directly to O(E)
    ``indexed_select(reshape(table, (S, S, ...)), ((0, i), (1, j)))`` without
    materializing int64 arithmetic intermediates in TensorIR.
    """

    i_idx: SymbolicArray | _DeferredIntGather
    j_idx: SymbolicArray | _DeferredIntGather | None
    stride: int
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.i_idx).__array_namespace__(
            api_version=api_version
        )

    def __add__(self, other: object) -> _DeferredPairIndex:
        if (
            self.j_idx is None
            and isinstance(other, (SymbolicArray, _DeferredIntGather))
            and other.dtype == "int64"
        ):
            return _DeferredPairIndex(
                i_idx=self.i_idx,
                j_idx=other,
                stride=self.stride,
                shape=self.shape,
            )
        return NotImplemented

    def __radd__(self, other: object) -> _DeferredPairIndex:
        return self.__add__(other)


@dataclass(frozen=True)
class TracedMlipProgram:
    """Traced TensorIR energy + conservative force program and externalized weights."""

    program: Program
    weight_feeds: dict[str, np.ndarray]
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]]
    symbol_order: tuple[str, ...]
    seed_input_name: str
    index_target_symbols: dict[str, str] = field(default_factory=dict)


class _TracerLinalg:
    """Minimal Array API ``linalg`` namespace backed by :class:`ArrayApiTracer`."""

    def __init__(self, tracer: ArrayApiTracer) -> None:
        self._tracer = tracer

    def vector_norm(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
        ord: float = 2,
    ) -> SymbolicArray:
        if ord != 2:
            raise NotImplementedError(
                f"ArrayApiTracer.linalg.vector_norm only supports ord=2, got {ord!r}"
            )
        v = self._tracer._as_vibe(x)
        return self._tracer.sqrt(
            self._tracer.sum(self._tracer.square(v), axis=axis, keepdims=keepdims)
        )


class ArrayApiTracer:
    """Array API 2025.12 symbolic namespace capturing TensorIR + external weights.

    Parameters
    ----------
    weight_min_elements
        NumPy floating arrays with at least this many elements passed to
        :meth:`asarray` are externalized into ``self.weights`` as static
        TensorIR inputs rather than inlined as IR constant payloads.
    """

    __array_api_version__ = "2025.12"
    __name__ = "generativeqc.mlip.array_api_trace"

    bool = "bool"
    int64 = "int64"
    int32 = "int64"
    float32 = "float32"
    float64 = "float64"
    newaxis = None
    pi: float = math.pi
    e: float = math.e
    inf: float = math.inf
    nan: float = math.nan

    def __init__(self, *, weight_min_elements: int = 1) -> None:
        self.weight_min_elements = int(weight_min_elements)
        self.weights: dict[str, np.ndarray] = {}
        self._weight_cache: dict[tuple[int, str], SymbolicArray] = {}
        self._kept_refs: list[np.ndarray] = []
        self._const_int_arrays: dict[int, np.ndarray] = {}
        self._gather_aliases: dict[tuple[int, int], SymbolicArray] = {}
        self._weight_counter = 0
        self.linalg = _TracerLinalg(self)

    def register_gather_alias(
        self,
        source: SymbolicArray,
        index: SymbolicArray,
        materialized: SymbolicArray,
    ) -> None:
        """Register an exact algebraic identity ``take(source, index, axis=0) == materialized``.

        Used for edge-graph inputs where ``atype[dst_idx] == dst_type_e`` and
        ``atype[src_idx] == src_type_e``, avoiding redundant indirect gathers
        and enabling O(E) 2D ``indexed_select`` on pair-type tables.
        """
        self._gather_aliases[(id(source.node), id(index.node))] = materialized

    def register_input(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        dtype: str,
        differentiable: builtins.bool = False,
        axis_spaces: typing.Sequence[IndexSpace | None] | None = None,
    ) -> SymbolicArray:
        """Create a named symbolic input tensor (optionally carrying named IndexSpaces)."""
        indices: list[Index] = []
        for ax, ext in enumerate(shape):
            sp = axis_spaces[ax] if axis_spaces is not None else None
            if sp is None:
                sp = ns._generic_space(ext)
            indices.append(Index(f"axis_{ax}", sp))
        spec = TensorSpec(
            tuple(indices),
            dtype=_norm_dtype(dtype),
            role="parameter" if differentiable else "input",
            differentiable=differentiable,
        )
        return SymbolicArray(tensor_ir.input_tensor(name, spec))

    def _externalize_weight(self, arr: np.ndarray, dtype: str) -> SymbolicArray:
        key = (id(arr), dtype)
        cached = self._weight_cache.get(key)
        if cached is not None:
            return cached
        concrete = (
            np.asarray(arr, dtype=np.dtype(dtype))
            if arr.ndim == 0
            else np.ascontiguousarray(arr, dtype=np.dtype(dtype))
        )
        name = f"w_{self._weight_counter}"
        self._weight_counter += 1
        self.weights[name] = concrete
        # Keep the original array alive for the trace lifetime so Python cannot
        # recycle ``id(arr)`` onto a different temporary array and alias weights.
        self._kept_refs.append(arr)
        spec = TensorSpec(
            ns._generic_indices(tuple(int(d) for d in concrete.shape)),
            dtype=dtype,
            role="input",
            differentiable=False,
        )
        va = SymbolicArray(tensor_ir.input_tensor(name, spec))
        self._weight_cache[key] = va
        return va

    def _as_vibe(self, x: object, *, dtype: str | None = None) -> SymbolicArray:
        if isinstance(x, SymbolicArray):
            if dtype is not None and x.dtype != _norm_dtype(dtype):
                return ns.astype(x, _norm_dtype(dtype))
            return x
        return self.asarray(x, dtype=dtype)

    # --- Creation & conversion ---

    def asarray(
        self,
        obj: object,
        /,
        *,
        dtype: object = None,
        device: object = None,
        copy: builtins.bool | None = None,
    ) -> SymbolicArray | _DeferredIntGather | _DeferredPairIndex:
        del device, copy
        if isinstance(obj, (_DeferredIntGather, _DeferredPairIndex)):
            if dtype is None or _norm_dtype(dtype) == "int64":
                return obj
            return self.astype(obj, dtype)
        if isinstance(obj, SymbolicArray):
            if dtype is not None:
                target = _norm_dtype(dtype)
                if target != obj.dtype:
                    return ns.astype(obj, target)
            return obj
        if isinstance(obj, (builtins.bool, np.bool_)):
            target = _norm_dtype(dtype, "bool")
            if target == "bool":
                return SymbolicArray(
                    tensor_ir.constant(
                        builtins.bool(obj), TensorSpec(dtype="bool", role="constant")
                    )
                )
            return SymbolicArray(
                tensor_ir.constant(
                    Fraction(1 if obj else 0), TensorSpec(dtype=target, role="constant")
                )
            )
        if isinstance(obj, (int, float, Fraction, np.integer, np.floating)):
            default_dt = (
                "int64"
                if isinstance(obj, (int, np.integer))
                else ("float32" if isinstance(obj, np.float32) else "float64")
            )
            target = _norm_dtype(dtype, default_dt)
            if target == "int64":
                arr = np.asarray(int(obj), dtype=np.int64)
                va = self._externalize_weight(arr, "int64")
                self._const_int_arrays[id(va.node)] = arr
                return va
            val = _to_exact_scalar(obj, target)
            return SymbolicArray(
                tensor_ir.constant(val, TensorSpec(dtype=target, role="constant"))
            )
        arr = np.asarray(obj)
        if dtype is not None:
            target = _norm_dtype(dtype)
        else:
            if arr.dtype == np.bool_:
                target = "bool"
            elif np.issubdtype(arr.dtype, np.integer):
                target = "int64"
            elif arr.dtype == np.float32:
                target = "float32"
            else:
                target = "float64"
        concrete = (
            np.asarray(arr, dtype=np.dtype(target))
            if arr.ndim == 0
            else np.ascontiguousarray(arr, dtype=np.dtype(target))
        )
        if target == "int64":
            va = self._externalize_weight(concrete, "int64")
            self._const_int_arrays[id(va.node)] = concrete
            return va
        if concrete.ndim == 0:
            val = _to_exact_scalar(concrete.item(), target)
            return SymbolicArray(
                tensor_ir.constant(val, TensorSpec(dtype=target, role="constant"))
            )
        if (
            target in ("float32", "float64")
            and concrete.size >= self.weight_min_elements
        ):
            return self._externalize_weight(concrete, target)
        vals = tuple(_to_exact_scalar(v, target) for v in concrete.ravel().tolist())
        spec = TensorSpec(
            ns._generic_indices(tuple(int(d) for d in concrete.shape)),
            dtype=target,
            role="constant",
        )
        return SymbolicArray(tensor_ir.constant(vals, spec))

    def astype(
        self,
        x: object,
        dtype: object,
        /,
        *,
        copy: builtins.bool = True,
        device: object = None,
    ) -> SymbolicArray | _DeferredIntGather | _DeferredPairIndex:
        del device
        if isinstance(x, _DeferredPairIndex):
            if _norm_dtype(dtype) == "int64":
                return x
            raise TypeError("cannot cast deferred int64 pair index to non-int64")
        if isinstance(x, _DeferredIntGather):
            target = _norm_dtype(dtype)
            if target == "int64":
                return x
            if (
                isinstance(x.source, SymbolicArray)
                and id(x.source.node) in self._const_int_arrays
            ):
                tbl = self._const_int_arrays[id(x.source.node)]
                if target == "bool":
                    if not np.any(tbl):
                        return self.zeros(x.shape, dtype="bool")
                    if np.all(tbl):
                        return self.ones(x.shape, dtype="bool")
                    f_tbl = self.asarray(tbl.astype(np.float32), dtype="float32")
                    gathered = self.take(f_tbl, x.index, axis=0)
                    return self.not_equal(gathered, 0.0)
                if target in ("float32", "float64"):
                    f_tbl = self.asarray(tbl.astype(np.dtype(target)), dtype=target)
                    return self.take(f_tbl, x.index, axis=0)
            raise TypeError("cannot cast deferred int64 gather to non-int64")
        val = self._as_vibe(x)
        target = _norm_dtype(dtype)
        if val.dtype == target:
            return val
        if val.dtype == "bool" and target in ("float32", "float64"):
            one = ns.full(val.shape, Fraction(1), dtype=target)
            zero = ns.full(val.shape, Fraction(0), dtype=target)
            return ns.where(val, one, zero)
        if val.dtype in ("float32", "float64") and target == "bool":
            zero = ns.full(val.shape, Fraction(0), dtype=val.dtype)
            return ns.not_equal(val, zero)
        if val.dtype == "int64" and target == "int64":
            return val
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(self._const_int_arrays[id(val.node)], dtype=target)
        return ns.astype(val, target, copy=copy)

    def full(
        self,
        shape: int | tuple[int, ...],
        fill_value: object,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        del device
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        if dtype is None:
            if isinstance(fill_value, (builtins.bool, np.bool_)):
                target = "bool"
            elif isinstance(fill_value, (int, np.integer)):
                target = "int64"
            else:
                target = "float32"
        else:
            target = _norm_dtype(dtype)
        if target == "int64":
            arr = np.full(
                shp, int(typing.cast("typing.Any", fill_value)), dtype=np.int64
            )
            va = self._externalize_weight(arr, "int64")
            self._const_int_arrays[id(va.node)] = arr
            return va
        scalar = _to_exact_scalar(fill_value, target)
        return ns.full(shp, scalar, dtype=target)

    def zeros(
        self,
        shape: int | tuple[int, ...],
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        target = _norm_dtype(dtype, "float32")
        return self.full(
            shape, False if target == "bool" else 0, dtype=target, device=device
        )

    def ones(
        self,
        shape: int | tuple[int, ...],
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        target = _norm_dtype(dtype, "float32")
        return self.full(
            shape, True if target == "bool" else 1, dtype=target, device=device
        )

    def full_like(
        self,
        x: object,
        /,
        fill_value: object,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.full(val.shape, fill_value, dtype=target, device=device)

    def zeros_like(
        self, x: object, /, *, dtype: object = None, device: object = None
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.zeros(val.shape, dtype=target, device=device)

    def ones_like(
        self, x: object, /, *, dtype: object = None, device: object = None
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.ones(val.shape, dtype=target, device=device)

    def arange(
        self,
        start: object,
        /,
        stop: object = None,
        step: object = 1,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        del device
        if stop is None:
            start, stop = 0, start
        arr = np.arange(
            typing.cast("typing.Any", start),
            typing.cast("typing.Any", stop),
            typing.cast("typing.Any", step),
        )
        target = _norm_dtype(
            dtype, "int64" if np.issubdtype(arr.dtype, np.integer) else "float32"
        )
        return self.asarray(arr, dtype=target)

    def finfo(self, type_: object, /) -> np.finfo:
        return np.finfo(np.dtype(_norm_dtype(type_)))

    def isdtype(self, dtype: object, kind: object) -> builtins.bool:
        name = _norm_dtype(dtype)
        if isinstance(kind, tuple):
            return any(self.isdtype(name, k) for k in kind)
        if kind == "real floating":
            return name in ("float32", "float64")
        if kind == "integral":
            return name == "int64"
        if kind == "bool":
            return name == "bool"
        if kind == "numeric":
            return name in ("float32", "float64", "int64")
        return name == _norm_dtype(kind)

    def result_type(self, *arrays_and_dtypes: object) -> str:
        names = [
            _norm_dtype(v.dtype if isinstance(v, SymbolicArray) else v)
            for v in arrays_and_dtypes
            if not isinstance(v, (int, float))
        ]
        if "float64" in names:
            return "float64"
        if "float32" in names:
            return "float32"
        if "int64" in names:
            return "int64"
        return "bool"

    # --- Elementwise arithmetic & math ---

    def _binary(
        self, fn: typing.Callable[..., SymbolicArray], x1: object, x2: object
    ) -> SymbolicArray:
        # Handle constant int64 arithmetic on CPU (e.g. static index math) cleanly.
        if (
            isinstance(x1, SymbolicArray)
            and x1.dtype == "int64"
            and id(x1.node) in self._const_int_arrays
            and not isinstance(x2, SymbolicArray)
        ):
            pass
        if isinstance(x1, SymbolicArray) and isinstance(
            x2, (int, float, np.floating, np.integer)
        ):
            return fn(x1, _to_exact_scalar(x2, x1.dtype))
        if isinstance(x2, SymbolicArray) and isinstance(
            x1, (int, float, np.floating, np.integer)
        ):
            return fn(_to_exact_scalar(x1, x2.dtype), x2)
        return fn(self._as_vibe(x1), self._as_vibe(x2))

    def add(self, x1: object, x2: object, /) -> SymbolicArray | _DeferredPairIndex:
        if (
            isinstance(x1, _DeferredPairIndex)
            and x1.j_idx is None
            and isinstance(x2, (SymbolicArray, _DeferredIntGather))
            and x2.dtype == "int64"
        ):
            return _DeferredPairIndex(
                i_idx=x1.i_idx, j_idx=x2, stride=x1.stride, shape=x1.shape
            )
        if (
            isinstance(x2, _DeferredPairIndex)
            and x2.j_idx is None
            and isinstance(x1, (SymbolicArray, _DeferredIntGather))
            and x1.dtype == "int64"
        ):
            return _DeferredPairIndex(
                i_idx=x2.i_idx, j_idx=x1, stride=x2.stride, shape=x2.shape
            )
        return self._binary(ns.add, x1, x2)

    def subtract(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.subtract, x1, x2)

    def multiply(self, x1: object, x2: object, /) -> SymbolicArray | _DeferredPairIndex:
        if (
            isinstance(x1, (SymbolicArray, _DeferredIntGather))
            and x1.dtype == "int64"
            and isinstance(x2, (int, np.integer))
        ):
            return _DeferredPairIndex(
                i_idx=x1, j_idx=None, stride=int(x2), shape=x1.shape
            )
        if (
            isinstance(x2, (SymbolicArray, _DeferredIntGather))
            and x2.dtype == "int64"
            and isinstance(x1, (int, np.integer))
        ):
            return _DeferredPairIndex(
                i_idx=x2, j_idx=None, stride=int(x1), shape=x2.shape
            )
        return self._binary(ns.multiply, x1, x2)

    def divide(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.divide, x1, x2)

    def negative(self, x: object, /) -> SymbolicArray:
        return ns.negative(self._as_vibe(x))

    def positive(self, x: object, /) -> SymbolicArray:
        return ns.positive(self._as_vibe(x))

    def abs(self, x: object, /) -> SymbolicArray:
        v = self._as_vibe(x)
        return ns.where(ns.greater_equal(v, Fraction(0)), v, ns.negative(v))

    def square(self, x: object, /) -> SymbolicArray:
        v = self._as_vibe(x)
        return ns.multiply(v, v)

    def pow(self, x1: object, x2: object, /) -> SymbolicArray:
        v = self._as_vibe(x1)
        if isinstance(x2, (int, np.integer)) and 0 <= int(x2) <= 16:
            n = int(x2)
            if n == 0:
                # Preserve dynamic shape dependency (and any named axis_spaces)
                # on v with exact zero derivative; integer/boolean inputs have no
                # real gradient and cannot use stop_gradient or int64 constants.
                if v.dtype not in ("float32", "float64", "complex64", "complex128"):
                    return self.ones(v.shape, dtype=v.dtype)
                zero_c = tensor_ir.broadcast(
                    tensor_ir.constant(
                        Fraction(0), TensorSpec(dtype=v.dtype, role="constant")
                    ),
                    v.node.spec.indices,
                    (),
                )
                one_c = tensor_ir.broadcast(
                    tensor_ir.constant(
                        Fraction(1), TensorSpec(dtype=v.dtype, role="constant")
                    ),
                    v.node.spec.indices,
                    (),
                )
                return SymbolicArray(
                    tensor_ir.add(
                        tensor_ir.multiply(tensor_ir.stop_gradient(v.node), zero_c),
                        one_c,
                    )
                )
            if n == 1:
                return v
            acc: SymbolicArray | None = None
            base = v
            while n > 0:
                if n & 1:
                    acc = base if acc is None else ns.multiply(acc, base)
                n >>= 1
                if n > 0:
                    base = ns.multiply(base, base)
            assert acc is not None
            return acc
        return ns.pow(v, _to_exact_scalar(x2, v.dtype))

    def exp(self, x: object, /) -> SymbolicArray:
        return ns.exp(self._as_vibe(x))

    def log(self, x: object, /) -> SymbolicArray:
        return ns.log(self._as_vibe(x))

    def log1p(self, x: object, /) -> SymbolicArray:
        return self.log(self.add(1.0, x))

    def sqrt(self, x: object, /) -> SymbolicArray:
        return ns.sqrt(self._as_vibe(x))

    def sin(self, x: object, /) -> SymbolicArray:
        return ns.sin(self._as_vibe(x))

    def cos(self, x: object, /) -> SymbolicArray:
        return ns.cos(self._as_vibe(x))

    def tanh(self, x: object, /) -> SymbolicArray:
        return ns.tanh(self._as_vibe(x))

    def atan2(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.atan2(self._as_vibe(x1), self._as_vibe(x2))

    def equal(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.equal, x1, x2)

    def not_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.not_equal, x1, x2)

    def greater(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.greater, x1, x2)

    def greater_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.greater_equal, x1, x2)

    def less(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.less, x1, x2)

    def less_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.less_equal, x1, x2)

    def logical_and(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.logical_and(self._as_vibe(x1), self._as_vibe(x2))

    def logical_or(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.logical_or(self._as_vibe(x1), self._as_vibe(x2))

    def logical_not(self, x: object, /) -> SymbolicArray:
        return ns.logical_not(self._as_vibe(x))

    def isinf(self, x: object, /) -> SymbolicArray:
        """Detect finite sentinel infinities (``±1e30`` in FP32 / ``±1e300`` in FP64)."""
        v = self._as_vibe(x)
        thresh = (
            Fraction(5, 10) * Fraction(10**30)
            if v.dtype == "float32"
            else Fraction(5, 10) * Fraction(10**300)
        )
        return ns.greater_equal(self.abs(v), thresh)

    def isfinite(self, x: object, /) -> SymbolicArray:
        return self.logical_not(self.isinf(x))

    def where(self, condition: object, x1: object, x2: object, /) -> SymbolicArray:
        cond = self._as_vibe(condition)
        if isinstance(x1, SymbolicArray) and isinstance(
            x2, (int, float, np.floating, np.integer)
        ):
            x2 = _to_exact_scalar(x2, x1.dtype)
        elif isinstance(x2, SymbolicArray) and isinstance(
            x1, (int, float, np.floating, np.integer)
        ):
            x1 = _to_exact_scalar(x1, x2.dtype)
        elif (
            isinstance(x1, (int, float, np.floating, np.integer))
            and isinstance(x2, (int, float, np.floating, np.integer))
            and cond.node.op == "compare"
            and cond.node.inputs
            and cond.node.inputs[0].spec.dtype == "float32"
        ):
            # Preserve FP32 graphs when masking with scalar float literals
            # (e.g. `tr.where(r < rcut, 1.0, 0.0)`) instead of promoting to FP64.
            x1 = _to_exact_scalar(x1, "float32")
            x2 = _to_exact_scalar(x2, "float32")
        else:
            x1 = self._as_vibe(x1)
            x2 = self._as_vibe(x2)
        return ns.where(cond, x1, x2)

    def minimum(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.minimum, x1, x2)

    def maximum(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.maximum, x1, x2)

    def clip(
        self, x: object, /, min: object = None, max: object = None
    ) -> SymbolicArray:
        v = self._as_vibe(x)
        lo = (
            None
            if min is None
            else (
                min
                if isinstance(min, SymbolicArray)
                else _to_exact_scalar(min, v.dtype)
            )
        )
        hi = (
            None
            if max is None
            else (
                max
                if isinstance(max, SymbolicArray)
                else _to_exact_scalar(max, v.dtype)
            )
        )
        return ns.clip(v, lo, hi)

    # --- Shape, manipulation, linear algebra, reductions ---

    def reshape(
        self, x: object, /, shape: tuple[int, ...], *, copy: builtins.bool | None = None
    ) -> SymbolicArray | _DeferredIntGather:
        del copy
        if isinstance(x, _DeferredIntGather):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntGather(source=x.source, index=x.index, shape=target)
        val = self._as_vibe(x)
        target = ns._reshape_shape(tuple(int(d) for d in shape), val.size)
        if val.shape == target:
            return val
        if val.dtype == "int64":
            if id(val.node) in self._const_int_arrays:
                return self.asarray(
                    self._const_int_arrays[id(val.node)].reshape(target), dtype="int64"
                )
            return _DeferredIntGather(source=val, index=None, shape=target)
        return ns.reshape(val, target)

    def permute_dims(self, x: object, /, axes: typing.Sequence[int]) -> SymbolicArray:
        perm = tuple(int(a) for a in axes)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.transpose(self._const_int_arrays[id(val.node)], perm),
                dtype="int64",
            )
        return ns.permute_dims(val, perm)

    def matrix_transpose(self, x: object, /) -> SymbolicArray:
        return ns.matrix_transpose(self._as_vibe(x))

    def broadcast_to(self, x: object, /, shape: tuple[int, ...]) -> SymbolicArray:
        target = tuple(int(d) for d in shape)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.broadcast_to(self._const_int_arrays[id(val.node)], target),
                dtype="int64",
            )
        return ns.broadcast_to(val, target)

    def tile(self, x: object, reps: int | typing.Sequence[int], /) -> SymbolicArray:
        rep_tuple = (
            (int(reps),) if isinstance(reps, int) else tuple(int(r) for r in reps)
        )
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.tile(self._const_int_arrays[id(val.node)], rep_tuple),
                dtype="int64",
            )
        # Align ranks per Array API specification.
        if len(rep_tuple) > val.ndim:
            pad = (1,) * (len(rep_tuple) - val.ndim)
            val = self._as_vibe(
                self.reshape(val, pad + tuple(int(d) for d in val.shape))
            )
        elif len(rep_tuple) < val.ndim:
            rep_tuple = (1,) * (val.ndim - len(rep_tuple)) + rep_tuple
        cur: SymbolicArray = val
        # Broadcast unit-extent axes directly so dynamic symbolic axes upgrade cleanly.
        bcast_shape = [int(d) for d in cur.shape]
        concat_axes: list[tuple[int, int]] = []
        for ax, (d, r) in enumerate(zip(cur.shape, rep_tuple, strict=True)):
            if r == 1:
                continue
            if int(d) == 1:
                bcast_shape[ax] = r
            else:
                concat_axes.append((ax, r))
        if tuple(bcast_shape) != tuple(int(d) for d in cur.shape):
            cur = ns.broadcast_to(cur, tuple(bcast_shape))
        for ax, r in concat_axes:
            cur = ns.concat(tuple(cur for _ in range(r)), axis=ax)
        return cur

    def expand_dims(self, x: object, /, *, axis: int = 0) -> SymbolicArray:
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.expand_dims(self._const_int_arrays[id(val.node)], axis=axis),
                dtype="int64",
            )
        return ns.expand_dims(val, axis=axis)

    def squeeze(self, x: object, /, axis: int | tuple[int, ...]) -> SymbolicArray:
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.squeeze(self._const_int_arrays[id(val.node)], axis=axis),
                dtype="int64",
            )
        return ns.squeeze(val, axis=axis)

    def concat(
        self, arrays: typing.Sequence[object], /, *, axis: int | None = 0
    ) -> SymbolicArray:
        return ns.concat(tuple(self._as_vibe(a) for a in arrays), axis=axis)

    def stack(
        self, arrays: typing.Sequence[object], /, *, axis: int = 0
    ) -> SymbolicArray | _SymbolicIntStack:
        if (
            axis == 0
            and arrays
            and all(
                isinstance(a, (SymbolicArray, _DeferredIntGather))
                and a.dtype == "int64"
                for a in arrays
            )
        ):
            items = tuple(
                typing.cast("SymbolicArray | _DeferredIntGather", a) for a in arrays
            )
            first_shape = items[0].shape
            if all(a.shape == first_shape for a in items):
                return _SymbolicIntStack(items=items, shape=(len(items), *first_shape))
        return ns.stack(tuple(self._as_vibe(a) for a in arrays), axis=axis)

    def unstack(self, x: object, /, *, axis: int = 0) -> tuple[SymbolicArray, ...]:
        v = self._as_vibe(x)
        ndim = len(v.shape)
        ax = axis if axis >= 0 else ndim + axis
        if ax < 0 or ax >= ndim:
            raise ValueError(f"unstack axis {axis} out of range for ndim={ndim}")
        n = int(v.shape[ax])
        out: list[SymbolicArray] = []
        for idx in range(n):
            sl = [slice(None)] * ndim
            sl[ax] = idx
            out.append(v[tuple(sl)])
        return tuple(out)

    def matmul(self, x1: object, x2: object, /) -> SymbolicArray:
        a = self._as_vibe(x1)
        b = self._as_vibe(x2)
        # Flatten batched linear projections (..., K) @ (K, N) into a single 2D GEMM
        # so TensorIR never broadcasts a 2D weight matrix across batch/neighbor axes.
        if a.ndim > 2 and b.ndim == 2:
            m = math.prod(int(d) for d in a.shape[:-1])
            k = int(a.shape[-1])
            n = int(b.shape[-1])
            out_2d = ns.matmul(ns.reshape(a, (m, k)), b)
            return ns.reshape(out_2d, (*a.shape[:-1], n))
        return ns.matmul(a, b)

    def tensordot(
        self, x1: object, x2: object, /, *, axes: object = 2
    ) -> SymbolicArray:
        return ns.tensordot(self._as_vibe(x1), self._as_vibe(x2), axes=axes)

    def sum(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        dtype: object = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        target = None if dtype is None else _norm_dtype(dtype)
        return ns.sum(self._as_vibe(x), axis=axis, dtype=target, keepdims=keepdims)

    def mean(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        axes = ns._reduction_axes(axis, val.ndim, "mean")
        count_static = math.prod(val.shape[pos] for pos in axes)
        if count_static == 0:
            raise ValueError("mean of an empty reduction is unsupported")
        if (
            val.node.op == "constant"
            or not axes
            or val.dtype not in ("float32", "float64")
        ):
            return ns.mean(val, axis=axes, keepdims=keepdims)
        total = ns.sum(val, axis=axes, keepdims=keepdims)
        # Derive the reduction divisor from val's runtime shape rather than
        # baking in trace-time extents so dynamic symbolic axes (and reverse-mode
        # AD through divide) use the true runtime reduction count.
        zero_c = tensor_ir.broadcast(
            tensor_ir.constant(
                Fraction(0), TensorSpec(dtype=val.dtype, role="constant")
            ),
            val.node.spec.indices,
            (),
        )
        one_c = tensor_ir.broadcast(
            tensor_ir.constant(
                Fraction(1), TensorSpec(dtype=val.dtype, role="constant")
            ),
            val.node.spec.indices,
            (),
        )
        ones = SymbolicArray(
            tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(val.node), zero_c),
                one_c,
            )
        )
        runtime_count = ns.stop_gradient(ns.sum(ones, axis=axes, keepdims=keepdims))
        return ns.divide(total, runtime_count)

    def var(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        v = self._as_vibe(x)
        mu = self.mean(v, axis=axis, keepdims=True)
        diff = self.subtract(v, mu)
        sq = self.multiply(diff, diff)
        if float(correction) == 0.0:
            return self.mean(sq, axis=axis, keepdims=keepdims)
        axes = ns._reduction_axes(axis, v.ndim, "var")
        count = max(
            1.0, float(math.prod(v.shape[ax] for ax in axes)) - float(correction)
        )
        return ns.divide(
            self.sum(sq, axis=axis, keepdims=keepdims),
            _to_exact_scalar(count, v.dtype),
        )

    def std(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return self.sqrt(
            self.var(x, axis=axis, correction=correction, keepdims=keepdims)
        )

    def max(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return ns.max(self._as_vibe(x), axis=axis, keepdims=keepdims)

    def min(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return ns.min(self._as_vibe(x), axis=axis, keepdims=keepdims)

    def take(
        self, x: object, indices: object, /, *, axis: int | None = None
    ) -> SymbolicArray | _DeferredIntGather:
        # Support runtime gather on bool tensors via float32 cast + threshold.
        if (
            isinstance(x, SymbolicArray)
            and x.dtype == "bool"
            and isinstance(indices, (SymbolicArray, _DeferredIntGather))
        ):
            f_src = self.astype(x, "float32")
            f_out = self.take(f_src, indices, axis=axis)
            assert isinstance(f_out, SymbolicArray)
            return self.greater(f_out, 0.5)
        # Resolve exact registered gather aliases (e.g. take(atype, dst) == dst_type_e).
        if (
            axis in (0, -1, None)
            and isinstance(x, SymbolicArray)
            and isinstance(indices, SymbolicArray)
            and (id(x.node), id(indices.node)) in self._gather_aliases
        ):
            return self._gather_aliases[(id(x.node), id(indices.node))]
        # Resolve deferred 2D pair-table index `take(table, i * S + j, axis=0)`.
        if isinstance(indices, _DeferredPairIndex) and indices.j_idx is not None:
            pos = ns._take_axis(axis, self._as_vibe(x).ndim)
            if pos != 0:
                raise NotImplementedError(
                    "deferred pair-index take only supports axis=0"
                )
            tbl = self._as_vibe(x)
            stride = int(indices.stride)
            if tbl.shape[0] != stride * stride:
                raise ValueError(
                    f"pair-index table leading dim {tbl.shape[0]} != stride^2 ({stride * stride})"
                )
            tbl_2d = self.reshape(tbl, (stride, stride, *tbl.shape[1:]))
            idx_i: object = indices.i_idx
            idx_j: object = indices.j_idx
            # Fold constant species-subset maps on either axis before O(E) indexed_select.
            if (
                isinstance(idx_i, _DeferredIntGather)
                and idx_i.index is not None
                and isinstance(idx_i.source, SymbolicArray)
                and id(idx_i.source.node) in self._const_int_arrays
            ):
                tbl_2d = self.take(tbl_2d, idx_i.source, axis=0)
                idx_i = idx_i.index
            if (
                isinstance(idx_j, _DeferredIntGather)
                and idx_j.index is not None
                and isinstance(idx_j.source, SymbolicArray)
                and id(idx_j.source.node) in self._const_int_arrays
            ):
                tbl_2d = self.take(tbl_2d, idx_j.source, axis=1)
                idx_j = idx_j.index
            if isinstance(idx_i, _DeferredIntGather) or isinstance(
                idx_j, _DeferredIntGather
            ):
                # General exact fallback for chained deferred int64 gathers (e.g.
                # src_type_e[pair_q] * S + src_type_e[pair_k] in se_e3_tebd strip mode).
                t1 = self.take(tbl_2d, idx_i, axis=0)
                assert isinstance(t1, SymbolicArray)
                s_j = int(tbl_2d.shape[1])
                oh_j = self.take(
                    self.asarray(np.eye(s_j, dtype=t1.dtype), dtype=t1.dtype),
                    idx_j,
                    axis=0,
                )
                assert isinstance(oh_j, SymbolicArray)
                oh_shape = oh_j.shape + (1,) * (t1.ndim - oh_j.ndim)
                return self.sum(
                    self.multiply(t1, self.reshape(oh_j, oh_shape)),
                    axis=oh_j.ndim - 1,
                )
            return self.indexed_select(tbl_2d, ((0, idx_i), (1, idx_j)))
        # Fold chained constant int64 remapping: take(const_tbl, take(const_map, idx))
        # -> take(const_tbl[const_map], idx) so species subsetting needs no frontend hack.
        if (
            axis in (0, -1, None)
            and isinstance(x, SymbolicArray)
            and x.dtype == "int64"
            and id(x.node) in self._const_int_arrays
            and isinstance(indices, _DeferredIntGather)
        ):
            base_idx = indices.source if indices.index is None else indices
            if (
                isinstance(base_idx, _DeferredIntGather)
                and isinstance(base_idx.source, SymbolicArray)
                and id(base_idx.source.node) in self._const_int_arrays
            ):
                tbl = self._const_int_arrays[id(x.node)]
                rmap = self._const_int_arrays[id(base_idx.source.node)]
                composed = self.asarray(tbl[rmap], dtype="int64")
                res = self.take(composed, base_idx.index, axis=0)
                if res.shape != indices.shape:
                    return self.reshape(res, indices.shape)
                return res
        # Chained deferred int64 gather (e.g. atype_full[src_idx] where atype_full is deferred).
        if (
            isinstance(x, _DeferredIntGather)
            and x.ndim == 1
            and axis in (0, -1, None)
            and isinstance(indices, (SymbolicArray, _DeferredIntGather))
        ):
            eff_idx = (
                indices.source
                if (isinstance(indices, _DeferredIntGather) and indices.index is None)
                else indices
            )
            if (
                isinstance(eff_idx, SymbolicArray)
                and eff_idx.ndim == 1
                and x.index is not None
                and isinstance(x.index, SymbolicArray)
                and (id(x.index.node), id(eff_idx.node)) in self._gather_aliases
            ):
                aliased = self._gather_aliases[(id(x.index.node), id(eff_idx.node))]
                return _DeferredIntGather(
                    source=x.source, index=aliased, shape=indices.shape
                )
            if isinstance(eff_idx, SymbolicArray) and eff_idx.ndim == 1:
                return _DeferredIntGather(source=x, index=eff_idx, shape=indices.shape)
        if (
            isinstance(x, SymbolicArray)
            and x.dtype == "int64"
            and isinstance(indices, (SymbolicArray, _DeferredIntGather))
        ):
            pos = ns._take_axis(axis, x.ndim)
            if pos == 0 and x.ndim == 1:
                if isinstance(indices, SymbolicArray) and indices.ndim == 1:
                    return _DeferredIntGather(
                        source=x, index=indices, shape=indices.shape
                    )
                if (
                    isinstance(indices, _DeferredIntGather)
                    and indices.index is None
                    and isinstance(indices.source, SymbolicArray)
                    and indices.source.ndim == 1
                ):
                    return _DeferredIntGather(
                        source=x, index=indices.source, shape=indices.shape
                    )
        if isinstance(indices, _DeferredIntGather):
            if indices.index is None:
                # Pure shape view over indices.source (e.g. (1, N) over (N,)).
                gathered = self.take(x, indices.source, axis=axis)
                val = self._as_vibe(x)
                pos = ns._take_axis(axis, val.ndim)
                out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
                return self.reshape(gathered, out_shape)
            first = self.take(x, indices.source, axis=axis)
            res = self.take(first, indices.index, axis=axis)
            if indices.ndim != 1:
                val = self._as_vibe(x)
                pos = ns._take_axis(axis, val.ndim)
                out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
                return self.reshape(res, out_shape)
            return res
        val = self._as_vibe(x)
        if (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            idx_arr = self._const_int_arrays[id(indices.node)]
            if idx_arr.ndim == 1:
                return ns.take(val, tuple(int(v) for v in idx_arr.tolist()), axis=axis)
        if isinstance(indices, SymbolicArray):
            if indices.ndim == 1:
                return ns.take(val, indices, axis=axis)
            # Multi-dimensional runtime index gather: flatten indices, gather, reshape.
            pos = ns._take_axis(axis, val.ndim)
            flat_idx = ns.reshape(indices, (-1,))
            gathered = ns.take(val, flat_idx, axis=pos)
            out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
            return ns.reshape(gathered, out_shape)
        arr = np.asarray(indices, dtype=np.int64)
        if arr.ndim == 1:
            return ns.take(val, tuple(int(v) for v in arr.tolist()), axis=axis)
        pos = ns._take_axis(axis, val.ndim)
        gathered = ns.take(val, tuple(int(v) for v in arr.ravel().tolist()), axis=pos)
        out_shape = (
            val.shape[:pos] + tuple(int(d) for d in arr.shape) + val.shape[pos + 1 :]
        )
        return ns.reshape(gathered, out_shape)

    def take_along_axis(
        self, arr: object, indices: object, /, *, axis: int = -1
    ) -> SymbolicArray:
        """Lower static-index ``take_along_axis`` cleanly to TensorIR gather."""
        val = self._as_vibe(arr)
        pos = axis + val.ndim if axis < 0 else axis
        if (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            idx_np = self._const_int_arrays[id(indices.node)]
        elif not isinstance(indices, SymbolicArray):
            idx_np = np.asarray(indices, dtype=np.int64)
        else:
            raise NotImplementedError(
                "dynamic runtime take_along_axis is not supported; use take() along a 1D index"
            )
        if idx_np.ndim != val.ndim:
            raise ValueError(
                f"take_along_axis rank mismatch: arr.ndim={val.ndim}, indices.ndim={idx_np.ndim}"
            )
        # Validate and apply NumPy/Array-API broadcasting across non-target axes
        # so size-1 extents on ``arr`` expand to match ``indices`` before gathering.
        val_bcast_shape: list[int] = []
        for ax in range(val.ndim):
            if ax == pos:
                val_bcast_shape.append(int(val.shape[ax]))
            else:
                d_val = int(val.shape[ax])
                d_idx = int(idx_np.shape[ax])
                if d_val != d_idx and d_val != 1 and d_idx != 1:
                    raise ValueError(
                        f"take_along_axis non-target dim {ax} mismatch: arr={val.shape}, indices={idx_np.shape}"
                    )
                val_bcast_shape.append(max(d_val, d_idx))
        target_val_shape = tuple(val_bcast_shape)
        if target_val_shape != tuple(int(d) for d in val.shape):
            val = ns.broadcast_to(val, target_val_shape)
        # Check if idx_np is constant across all non-target axes (e.g. wignerd power selection).
        reduced_axes = tuple(ax for ax in range(idx_np.ndim) if ax != pos)
        if reduced_axes:
            sl = tuple(0 if ax != pos else slice(None) for ax in range(idx_np.ndim))
            first = idx_np[sl]
            bcast_shape = tuple(
                1 if ax != pos else idx_np.shape[pos] for ax in range(idx_np.ndim)
            )
            if np.array_equal(
                idx_np, np.broadcast_to(first.reshape(bcast_shape), idx_np.shape)
            ):
                return ns.take(val, tuple(int(v) for v in first.tolist()), axis=pos)
            # Handle static index tables that vary along one leading/static axis while
            # remaining constant across dynamic axes (e.g. Wigner-D l>=3 monomial tables).
            vary_axes = [
                ax
                for ax in reduced_axes
                if not np.all(idx_np == np.take(idx_np, [0], axis=ax))
            ]
            if len(vary_axes) == 1:
                vax = vary_axes[0]
                v_len = int(idx_np.shape[vax])
                sub_pos = pos - 1 if vax < pos else pos
                slices: list[SymbolicArray] = []
                for k in range(v_len):
                    idx_k = np.take(idx_np, k, axis=vax)
                    sl_k = tuple(
                        slice(None) if ax == sub_pos else 0 for ax in range(idx_k.ndim)
                    )
                    vec_k = tuple(int(v) for v in idx_k[sl_k].tolist())
                    val_sl = tuple(
                        k if ax == vax else slice(None) for ax in range(val.ndim)
                    )
                    slices.append(ns.take(val[val_sl], vec_k, axis=sub_pos))
                return ns.stack(tuple(slices), axis=vax)
        # General static index map when all non-axis dims are static: gather along flattened array.
        if val.shape == idx_np.shape or all(
            idx_np.shape[ax] == val.shape[ax] or idx_np.shape[ax] == 1
            for ax in range(val.ndim)
            if ax != pos
        ):
            # Broadcast idx_np to output shape on static non-pos dims where possible.
            raise NotImplementedError(
                f"non-uniform static take_along_axis with arr={val.shape}, indices={idx_np.shape}, axis={pos}"
            )
        raise NotImplementedError("unsupported take_along_axis shape")

    def scatter_add(
        self,
        target: object,
        indices: object,
        updates: object,
        *,
        axis: int = 0,
    ) -> SymbolicArray:
        return ns.scatter_add(
            self._as_vibe(target),
            self._as_vibe(indices),
            self._as_vibe(updates),
            axis=axis,
        )

    def scatter_max(
        self,
        target: object,
        indices: object,
        updates: object,
        *,
        axis: int = 0,
    ) -> SymbolicArray:
        # Preserve exact scatter_max semantics without unconditionally stopping
        # gradients; callers using scatter_max strictly as a gradient-invariant
        # shift (such as DPA4 softmax stabilization) must apply stop_gradient
        # explicitly so generic differentiable models never get silent zero forces.
        return ns.scatter_max(
            self._as_vibe(target),
            self._as_vibe(indices),
            self._as_vibe(updates),
            axis=axis,
        )

    def stop_gradient(self, x: object, /) -> SymbolicArray:
        return ns.stop_gradient(self._as_vibe(x))

    def cubic_spline_1d(
        self,
        x: object,
        coeffs: object,
        *,
        lower: float | Fraction,
        inv_step: float | Fraction,
        deriv: int = 0,
    ) -> SymbolicArray:
        """Evaluate a uniform 1D piecewise-cubic Hermite spline in TensorIR."""
        x_arr = self._as_vibe(x)
        c_arr = self._as_vibe(coeffs, dtype=x_arr.dtype)

        def _as_fraction(val: float | Fraction, name: str) -> Fraction:
            if isinstance(val, Fraction):
                return val
            if isinstance(val, (int, np.integer)):
                return Fraction(int(val))
            if isinstance(val, (float, np.floating)):
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"cubic_spline_1d {name} must be finite")
                return Fraction(fval)
            raise TypeError(
                f"cubic_spline_1d {name} must be a float or Fraction, got {type(val).__name__}"
            )

        return SymbolicArray(
            tensor_ir.cubic_spline_1d(
                x_arr.node,
                c_arr.node,
                _as_fraction(lower, "lower"),
                _as_fraction(inv_step, "inv_step"),
                deriv=deriv,
            )
        )

    def indexed_select(
        self,
        table: object,
        axes_and_indices: typing.Sequence[tuple[int, object]],
    ) -> SymbolicArray:
        """Multi-axis runtime gather ``table[idx0[e], idx1[e], ...]`` along one shared domain."""
        tbl = self._as_vibe(table)
        pairs: list[tuple[int, tensor_ir.Node]] = []
        domain_index: Index | None = None
        for ax, idx in axes_and_indices:
            if isinstance(idx, _DeferredIntGather):
                raise TypeError(
                    "indexed_select requires materialized 1D int64 index inputs"
                )
            idx_arr = self._as_vibe(idx, dtype="int64")
            if domain_index is None:
                domain_index = idx_arr.node.spec.indices[0]
            pairs.append((int(ax), idx_arr.node))
        assert domain_index is not None
        return SymbolicArray(
            tensor_ir.runtime_indexed_select(tbl.node, tuple(pairs), domain_index)
        )

    @contextmanager
    def activate(self) -> typing.Iterator[ArrayApiTracer]:
        """Temporarily bind ``__array_namespace__`` and ``device`` on ``SymbolicArray`` during tracing."""

        def _array_namespace(
            _self: SymbolicArray, *, api_version: str | None = None
        ) -> ArrayApiTracer:
            del api_version
            return self

        with _TRACE_PATCH_LOCK:
            orig_getitem = SymbolicArray.__getitem__

            def _getitem(arr_self: SymbolicArray, key: object) -> SymbolicArray:
                if (
                    arr_self.dtype == "int64"
                    and id(arr_self.node) in self._const_int_arrays
                ):
                    sub = self._const_int_arrays[id(arr_self.node)][
                        typing.cast("typing.Any", key)
                    ]
                    return self.asarray(np.asarray(sub, dtype=np.int64), dtype="int64")
                return orig_getitem(arr_self, typing.cast("typing.Any", key))

            patches: tuple[tuple[str, object], ...] = (
                ("__array_namespace__", _array_namespace),
                ("__array_ufunc__", None),
                ("device", "cpu"),
                ("__getitem__", _getitem),
                ("__add__", lambda a, b: self.add(a, b)),
                ("__radd__", lambda a, b: self.add(b, a)),
                ("__sub__", lambda a, b: self.subtract(a, b)),
                ("__rsub__", lambda a, b: self.subtract(b, a)),
                ("__mul__", lambda a, b: self.multiply(a, b)),
                ("__rmul__", lambda a, b: self.multiply(b, a)),
                ("__truediv__", lambda a, b: self.divide(a, b)),
                ("__rtruediv__", lambda a, b: self.divide(b, a)),
                ("__pow__", lambda a, b: self.pow(a, b)),
            )
            previous = {
                name: SymbolicArray.__dict__.get(name, _MISSING) for name, _ in patches
            }
            for name, value in patches:
                setattr(SymbolicArray, name, value)
            try:
                yield self
            finally:
                for name, old in previous.items():
                    if old is _MISSING:
                        delattr(SymbolicArray, name)
                    else:
                        setattr(SymbolicArray, name, old)


def build_energy_and_forces_program(
    energy_node: SymbolicArray,
    *,
    coords_name: str = "coords",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive conservative forces ``F = -dE/dR``."""
    primal = Program({"energy": energy_node.node})
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(coords_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == coords_name
    )
    seed_name = next(iter(reverse.input_map))
    grad_coords = rev_prog.outputs[grad_out_name]
    # Conservative force F = -dE/dR
    forces = tensor_ir.add(grad_coords, coefficients=(Fraction(-1),))
    # If the primal energy is linear in coords (e.g. mean(x) or sum(x)),
    # grad_coords is built purely from broadcasts/constants with no unreduced
    # symbolic axis binding. Anchor its shape to coords via an exact +0.0 term
    # so dynamic lowering binds forces to coords' dynamic axes without guessing
    # from trace extents.
    coords_node = rev_inputs.get(coords_name)
    if coords_node is not None and dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(grad_coords):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=coords_node.spec.dtype, role="constant"),
                ),
                coords_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(coords_node), zero_c),
                zero_c,
            )
            forces = tensor_ir.add(forces, zero_anchor)
    combined = optimize(
        Program(
            {"energy": rebuilt_primal.outputs["energy"], "forces": forces},
            tuple(dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, forces))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in weight_feeds.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=tuple(symbol_order),
        seed_input_name=seed_name,
    )


def build_hvp_program(
    traced: TracedMlipProgram,
    *,
    coords_name: str = "coords",
    forces_name: str = "forces",
    hvp_output_name: str = "hvp",
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive an analytic Hessian-vector product ``H v = -dF/dR · v`` via forward-over-reverse AD.

    Linearizes the reverse-mode conservative forces program with respect to
    ``coords_name`` along tangent input ``d_<coords_name>`` (default ``d_coords``).
    The resulting program reuses the exact same model weight names as ``traced``
    so exported CPU/WASM and WebGPU HVP bundles share ``weights.bin`` with zero
    duplicate weight storage.
    """
    ef = traced.program
    if forces_name not in ef.outputs:
        raise ValueError(
            f"Traced MLIP program is missing required output {forces_name!r}"
        )
    forces_prog = Program({forces_name: ef.outputs[forces_name]}, ef.definitions)
    coords_replacements = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in forces_prog.nodes
        if nd.op == "input" and nd.attrs["name"] == coords_name
    }
    if not coords_replacements:
        raise ValueError(
            f"Traced MLIP program has no live {coords_name!r} input for HVP differentiation"
        )
    forces_prog = ad_program._rebuild(forces_prog, coords_replacements)
    jvp = ad_program.linearize(
        forces_prog,
        (coords_name,),
        outputs=(forces_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    d_forces_name = f"{ad_program.TANGENT_PREFIX}{forces_name}"
    tangent_name = f"{ad_program.TANGENT_PREFIX}{coords_name}"
    # Since F = -dE/dR, H·v = (d^2 E / dR^2)·v = -dF/dR·v = -d_forces.
    hvp_node = tensor_ir.add(
        jvp.program.outputs[d_forces_name], coefficients=(Fraction(-1),)
    )
    jvp_inputs = {nd.attrs["name"]: nd for nd in jvp.program.nodes if nd.op == "input"}
    tangent_node = jvp_inputs.get(tangent_name)
    if tangent_node is not None and traced.dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(hvp_node):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=tangent_node.spec.dtype, role="constant"),
                ),
                tangent_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(tangent_node), zero_c),
                zero_c,
            )
            hvp_node = tensor_ir.add(hvp_node, zero_anchor)

    opt_hvp = optimize(
        Program(
            {hvp_output_name: hvp_node},
            tuple(dict.fromkeys((*jvp.program.nodes, hvp_node))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in opt_hvp.nodes if nd.op == "input"}
    hvp_feeds = {k: v for k, v in traced.weight_feeds.items() if k in live_inputs}
    hvp_dyn = {k: dict(v) for k, v in traced.dynamic_axes.items() if k in live_inputs}
    if tangent_name in live_inputs and coords_name in traced.dynamic_axes:
        hvp_dyn[tangent_name] = dict(traced.dynamic_axes[coords_name])
    return TracedMlipProgram(
        program=opt_hvp,
        weight_feeds=hvp_feeds,
        dynamic_axes=hvp_dyn,
        symbol_order=traced.symbol_order,
        seed_input_name=traced.seed_input_name,
    )


def tabulate_1d_subprogram(
    fn: typing.Callable[[ArrayApiTracer, SymbolicArray], SymbolicArray],
    *,
    lower: float,
    upper: float,
    step: float,
    dtype: str = "float32",
    lower_eval_eps: float = 0.0,
) -> tuple[np.ndarray, Fraction, Fraction]:
    """Tabulate a 1D Array-API function ``r -> y(r)`` into exact Cubic Hermite coefficients.

    Traces ``fn`` through :class:`ArrayApiTracer` over the ``M + 1`` knot grid
    ``r_k = lower + k * step`` and applies TensorIR forward-mode AD
    (:func:`ad_program.linearize`) to obtain machine-exact ``(y(r_k), dy/dr(r_k))``
    with zero external autodiff dependency and zero finite-difference noise.

    Returns
    -------
    coeffs
        Array of shape ``(M, W, 4)`` in ``dtype`` holding ``(a0, a1, a2, a3)``
        for each interval ``[r_m, r_{m+1}]`` with local coordinate ``dt in [0, 1]``.
    lower_frac
        Exact rational ``lower`` coordinate.
    inv_step_frac
        Exact rational ``1 / step``.
    """
    if step <= 0.0 or upper <= lower:
        raise ValueError(
            f"invalid 1D tabulation interval [{lower}, {upper}] step={step}"
        )
    n_intervals = round((upper - lower) / step)
    if n_intervals < 1:
        raise ValueError("tabulate_1d_subprogram requires at least 1 interval")
    # Use exact rational spacing so lower + M / inv_step == upper exactly.
    step_frac = Fraction(upper - lower).limit_denominator(10_000_000) / n_intervals
    lower_frac = Fraction(lower).limit_denominator(10_000_000)
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_intervals + 1
    knots = np.linspace(
        float(lower_frac),
        float(lower_frac) + n_intervals * h,
        n_knots,
        dtype=np.float64,
    )
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_frac) + float(lower_eval_eps))

    tracer = ArrayApiTracer(weight_min_elements=1)
    r_sym = tracer.register_input("r", (n_knots,), dtype=dtype, differentiable=True)
    with tracer.activate():
        y_sym = fn(tracer, r_sym)
    if y_sym.ndim != 2 or y_sym.shape[0] != n_knots:
        raise ValueError(
            f"tabulate_1d_subprogram expects output shape ({n_knots}, W), got {y_sym.shape}"
        )

    primal = optimize(Program({"y": y_sym.node}))
    jvp = ad_program.linearize(
        primal,
        ("r",),
        outputs=("y",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_r_name = f"{ad_program.TANGENT_PREFIX}r"
    d_y_name = f"{ad_program.TANGENT_PREFIX}y"
    np_dt = np.dtype(dtype)
    feeds: dict[str, np.ndarray] = {
        "r": knots.astype(np_dt),
        d_r_name: np.ones((n_knots,), dtype=np_dt),
    }
    live_inputs = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
    for name, arr in tracer.weights.items():
        if name in live_inputs:
            feeds[name] = arr
    primal_feeds = {
        k: v
        for k, v in feeds.items()
        if k in {nd.attrs["name"] for nd in primal.nodes if nd.op == "input"}
    }
    y_vals = np.asarray(execute(primal, primal_feeds).outputs["y"], dtype=np.float64)
    dy_vals = np.asarray(
        execute(jvp.program, feeds).outputs[d_y_name], dtype=np.float64
    )

    # Exact Cubic Hermite coefficients on dt = (r - r_m) / h in [0, 1].
    y0 = y_vals[:-1]
    y1 = y_vals[1:]
    dy0 = dy_vals[:-1]
    dy1 = dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.stack((a0, a1, a2, a3), axis=-1).astype(np_dt, copy=False)
    return np.ascontiguousarray(coeffs), lower_frac, inv_step_frac


def _prune_ad_zero_branches(program: Program) -> Program:
    """Eliminate dead forward-JVP branches anchored solely by AD ``_zero_like`` adds.

    ``ad_program._zero_like(x)`` represents a zero tensor as
    ``add(x, x, coefficients=(0, 0))``; because the general DFT optimizer keeps
    zero-coefficient add terms for domain checks, dead tangent subgraphs (such
    as duplicate JVP ``runtime_indexed_scatter_add`` and ``matmul`` chains)
    would otherwise stay live inside compiled MLIP programs.

    This pass originates zero-markers *exclusively* from ``add`` terms with
    exact ``(0, 1)`` coefficients (leaving intentional dynamic-axis anchors like
    ``x * 0.0`` untouched), drops zero-coefficient add terms, propagates those
    AD-zeros through linear/shape ops, and rebuilds the reachable DAG.
    """
    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    is_ad_zero: set[tensor_ir.Node] = set()

    def _make_zero(spec: TensorSpec) -> tensor_ir.Node:
        sc = tensor_ir.constant(
            Fraction(0),
            TensorSpec(
                dtype=spec.dtype,
                representation=spec.representation,
                role="constant",
            ),
        )
        return sc if not spec.indices else tensor_ir.broadcast(sc, spec.indices, ())

    for node in program.nodes:
        new_in = tuple(repl[ch] for ch in node.inputs)
        op = node.op
        if op == "add":
            coeffs = node.attrs["coefficients"]
            kept_in: list[tensor_ir.Node] = []
            kept_cf: list[Fraction] = []
            for ch, cf in zip(new_in, coeffs, strict=True):
                if cf == (0, 1) or ch in is_ad_zero:
                    continue
                kept_in.append(ch)
                kept_cf.append(Fraction(*cf))
            if not kept_in:
                z = _make_zero(node.spec)
                repl[node] = z
                is_ad_zero.add(z)
                continue
            if len(kept_in) == 1 and kept_cf[0] == 1:
                repl[node] = kept_in[0]
                continue
            if len(kept_in) != len(new_in):
                updated = tensor_ir.add(*kept_in, coefficients=tuple(kept_cf))
                repl[node] = updated
                continue
        elif (
            op
            in (
                "reduce",
                "reshape",
                "broadcast",
                "transpose",
                "slice",
                "gather",
                "indexed_gather",
                "scatter_add",
                "stop_gradient",
                "cast",
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
            )
            and new_in
            and new_in[0] in is_ad_zero
        ) or (op in ("multiply", "einsum") and any(ch in is_ad_zero for ch in new_in)):
            z = _make_zero(node.spec)
            repl[node] = z
            is_ad_zero.add(z)
            continue

        if new_in == node.inputs:
            repl[node] = node
        else:
            spec = tensor_ir._infer(op, new_in, node.attrs, node.spec)
            repl[node] = tensor_ir.Node(op, new_in, spec, node.attributes)

    new_outs = {name: repl[nd] for name, nd in program.outputs.items()}
    return Program(new_outs)


def build_edge_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive exact ``dE/d(edge_vec)`` for periodic MD.

    For any local graph potential whose energy is a function of directed edge
    vectors ``r_ij = R_j - R_i``, ``edge_grad = dE/dr_ij`` directly yields:
    - conservative forces ``F_i += +edge_grad[e]`` (dst) and ``F_j -= edge_grad[e]`` (src);
    - exact periodic virial ``W_ab = -sum_e r_ij[e, a] * edge_grad[e, b]``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(edge_vec_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == edge_vec_name
    )
    seed_name = next(iter(reverse.input_map))
    edge_grad = rev_prog.outputs[grad_out_name]
    # Anchor constant/broadcast-only edge gradients (e.g. linear energy = sum(edge_vec))
    # to the dynamic edge_vec input so symbolic shape propagation binds edge_grad to "E".
    edge_vec_node = rev_inputs.get(edge_vec_name)
    if edge_vec_node is not None and dynamic_axes.get(edge_vec_name):

        def _is_bc_or_const(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(_is_bc_or_const(ch) for ch in nd.inputs)
            return False

        if _is_bc_or_const(edge_grad):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=edge_vec_node.spec.dtype, role="constant"),
                ),
                edge_vec_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(edge_vec_node), zero_c),
                zero_c,
            )
            edge_grad = tensor_ir.add(edge_grad, zero_anchor)
    out_map: dict[str, tensor_ir.Node] = {
        "energy": rebuilt_primal.outputs["energy"],
        "edge_grad": edge_grad,
    }
    if atom_energy_node is not None:
        out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(
                    dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, edge_grad))
                ),
            )
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in weight_feeds.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=sym_order_live,
        seed_input_name=seed_name,
        index_target_symbols=idx_targets,
    )
