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
            mag = -_FINITE_NEG_INF_F32 if dtype == "float32" else -_FINITE_NEG_INF_F64
            fval = -mag if fval < 0 else mag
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


def _is_int64_like(x: object) -> builtins.bool:
    return isinstance(
        x,
        (
            _DeferredIntGather,
            _DeferredIntSlice,
            _DeferredIntTile,
            _DeferredIntMasked,
            _DeferredIntStaticTake,
            _DeferredPairIndex,
        ),
    ) or (isinstance(x, SymbolicArray) and x.dtype == "int64")


def _compute_sliced_shape(shape: tuple[int, ...], key: object) -> tuple[int, ...]:
    """Compute exact NumPy-compatible output shape for ``arr[key]``."""
    dummy = np.empty(shape, dtype=np.int8)
    return tuple(int(d) for d in dummy[typing.cast("typing.Any", key)].shape)


class _IntExprMixin:
    """Array-API dunder forwarding for lazy ``int64`` control-array views."""

    dtype: str = "int64"
    device: str = "cpu"
    shape: tuple[int, ...]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def _ns(self) -> ArrayApiTracer:
        return typing.cast(
            "ArrayApiTracer", typing.cast("typing.Any", self).__array_namespace__()
        )

    def __getitem__(self, key: object) -> typing.Any:
        return self._ns()._int_getitem(self, key)

    def __mul__(self, other: object) -> typing.Any:
        return self._ns().multiply(self, other)

    def __rmul__(self, other: object) -> typing.Any:
        return self._ns().multiply(other, self)

    def __add__(self, other: object) -> typing.Any:
        return self._ns().add(self, other)

    def __radd__(self, other: object) -> typing.Any:
        return self._ns().add(other, self)

    def __eq__(self, other: object) -> typing.Any:
        return self._ns().equal(self, other)

    def __ne__(self, other: object) -> typing.Any:
        return self._ns().not_equal(self, other)

    def __lt__(self, other: object) -> typing.Any:
        return self._ns().less(self, other)

    def __le__(self, other: object) -> typing.Any:
        return self._ns().less_equal(self, other)

    def __gt__(self, other: object) -> typing.Any:
        return self._ns().greater(self, other)

    def __ge__(self, other: object) -> typing.Any:
        return self._ns().greater_equal(self, other)


@dataclass(frozen=True, eq=False)
class _DeferredIntGather(_IntExprMixin):
    """Lazy composition ``source[index]`` or shape view for int64 control arrays.

    Because TensorIR restricts ``int64`` tensors to immutable inputs, gathering
    a floating table by ``atype[src_idx]`` is lowered identically as
    ``take(take(table, atype), src_idx)`` without materializing an ``int64``
    intermediate. When ``index is None``, this represents a pure shape view
    (for example ``reshape(atype, (1, N))``).
    """

    source: object
    index: object | None
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        base = self.index if self.index is not None else self.source
        return typing.cast("typing.Any", base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntSlice(_IntExprMixin):
    """Lazy slice/newaxis view ``base[key]`` over an ``int64`` control array."""

    base: object
    key: object
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntTile(_IntExprMixin):
    """Lazy ``tile(base, reps)`` view over an ``int64`` control array."""

    base: object
    reps: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntStaticTake(_IntExprMixin):
    """Lazy static-index ``take(base, indices, axis=axis)`` over an ``int64`` control array."""

    base: object
    indices: tuple[int, ...]
    axis: int
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntMasked(_IntExprMixin):
    """Lazy ``-1``-masked ``int64`` control array carrying its symbolic validity mask."""

    base: object
    mask: SymbolicArray
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredBoolAsInt:
    """Lazy ``astype(bool_mask, int64/int32)`` sentinel for mask-clamping & metadata."""

    mask: SymbolicArray
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mask.shape

    @property
    def ndim(self) -> int:
        return self.mask.ndim

    @property
    def size(self) -> int:
        return self.mask.size

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.mask).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredPairIndex(_IntExprMixin):
    """Lazy flattened 2D int64 index ``i_idx * stride + j_idx`` for pair-table lookup.

    Lowers ``take(table_2d_flat, i * S + j, axis=0)`` directly to O(E)
    ``indexed_select(reshape(table, (S, S, ...)), ((0, i), (1, j)))`` without
    materializing int64 arithmetic intermediates in TensorIR.
    """

    i_idx: object
    j_idx: object | None
    stride: int
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.i_idx).__array_namespace__(
            api_version=api_version
        )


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
        self._prefix_slices: dict[tuple[int, int], SymbolicArray] = {}
        self._int_value_bounds: dict[int, int] = {}
        self._int_valid_masks: dict[int, SymbolicArray] = {}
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

    def register_prefix_slice(self, src_extent: int, dst_idx: SymbolicArray) -> None:
        """Lower ``arr[..., :dst_len, ...]`` on an axis of extent ``src_extent`` to ``take(arr, dst_idx, axis)``.

        Allows dynamic ``(N, M)`` slicing (such as ``extended_coord[:, :nloc, :]``)
        to lower to ``runtime_indexed_select`` and differentiate cleanly via
        ``runtime_indexed_scatter_add`` without slicing a symbolic axis.
        """
        self._prefix_slices[(int(src_extent), int(dst_idx.shape[0]))] = dst_idx

    def _try_prefix_slice(self, arr: object, key: object) -> object | None:
        if not self._prefix_slices:
            return None
        shp = typing.cast("typing.Any", arr).shape
        keys = key if isinstance(key, tuple) else (key,)
        if any(_is_int64_like(k) for k in keys):
            return None
        expanded: list[object] = []
        n_ell = sum(1 for k in keys if k is Ellipsis)
        if n_ell > 1:
            return None
        n_real = sum(1 for k in keys if k is not None and k is not Ellipsis)
        for k in keys:
            if k is Ellipsis:
                expanded.extend([slice(None)] * (len(shp) - n_real))
            else:
                expanded.append(k)
        if n_real < len(shp) and n_ell == 0:
            expanded.extend([slice(None)] * (len(shp) - n_real))
        in_ax = 0
        out_ax = 0
        new_keys: list[object] = []
        takes: list[tuple[int, SymbolicArray]] = []
        for k in expanded:
            if k is None:
                new_keys.append(None)
                out_ax += 1
            elif isinstance(k, (int, np.integer)):
                new_keys.append(k)
                in_ax += 1
            elif isinstance(k, slice):
                if (
                    in_ax < len(shp)
                    and k.start in (None, 0)
                    and k.step in (None, 1)
                    and k.stop is not None
                    and (int(shp[in_ax]), int(k.stop)) in self._prefix_slices
                ):
                    takes.append(
                        (out_ax, self._prefix_slices[(int(shp[in_ax]), int(k.stop))])
                    )
                    new_keys.append(slice(None))
                else:
                    new_keys.append(k)
                in_ax += 1
                out_ax += 1
            else:
                return None
        if not takes:
            return None
        res = arr
        if not all(isinstance(k, slice) and k == slice(None) for k in new_keys):
            res = typing.cast("typing.Any", arr)[tuple(new_keys)]
        for ax_t, idx_t in takes:
            res = self.take(res, idx_t, axis=ax_t)
        return res

    def register_input(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        dtype: str,
        differentiable: builtins.bool = False,
        axis_spaces: typing.Sequence[IndexSpace | None] | None = None,
        value_bound: int | None = None,
        valid_mask: SymbolicArray | None = None,
    ) -> SymbolicArray:
        """Create a named symbolic input tensor.

        Parameters
        ----------
        value_bound
            Optional static exclusive upper bound ``K`` for non-negative
            categorical ``int64`` inputs taking values in ``[0, K)``, enabling
            exact lowering of ``x == k`` / ``x < k`` / ``x >= k`` via LUT take.
        valid_mask
            Optional boolean mask input paired with a ``-1``-padded ``int64``
            index input whose runtime values have ``-1`` pre-clamped to ``0``.
        """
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
        sym = SymbolicArray(tensor_ir.input_tensor(name, spec))
        if value_bound is not None:
            self._int_value_bounds[id(sym.node)] = int(value_bound)
        if valid_mask is not None:
            self._int_valid_masks[id(sym.node)] = valid_mask
        return sym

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
    ) -> typing.Any:
        del device, copy
        if isinstance(
            obj,
            (
                _DeferredIntGather,
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
                _DeferredPairIndex,
                _DeferredBoolAsInt,
            ),
        ):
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
    ) -> typing.Any:
        del device
        target = _norm_dtype(dtype)
        if isinstance(x, _DeferredBoolAsInt):
            if target == "int64":
                return x
            return self.astype(x.mask, target)
        if isinstance(
            x,
            (
                _DeferredPairIndex,
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
            ),
        ):
            if target == "int64":
                return x
            if isinstance(x, _DeferredIntSlice) and target == "bool":
                return self.astype(x.base, "bool")[x.key]
            if isinstance(x, _DeferredIntTile) and target == "bool":
                return self.tile(self.astype(x.base, "bool"), x.reps)
            if isinstance(x, _DeferredIntMasked) and target == "bool":
                return self.logical_and(x.mask, self.astype(x.base, "bool"))
            raise TypeError(f"cannot cast deferred int64 view to {target!r}")
        if isinstance(x, _DeferredIntGather):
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
                    return self.reshape(self.not_equal(gathered, 0.0), x.shape)
                if target in ("float32", "float64"):
                    f_tbl = self.asarray(tbl.astype(np.dtype(target)), dtype=target)
                    return self.reshape(self.take(f_tbl, x.index, axis=0), x.shape)
            raise TypeError("cannot cast deferred int64 gather to non-int64")
        val = self._as_vibe(x)
        if val.dtype == target:
            return val
        if val.dtype == "bool" and target == "int64":
            return _DeferredBoolAsInt(val)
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
        if _is_int64_like(x):
            target = "int64" if dtype is None else _norm_dtype(dtype)
            shp = typing.cast("typing.Any", x).shape
            return self.full(shp, fill_value, dtype=target, device=device)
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

    def _const_int_scalar(self, x: object) -> int | None:
        """Return integer scalar if ``x`` is a Python/NumPy int or constant int64 array."""
        if isinstance(x, (int, np.integer)) and not isinstance(x, builtins.bool):
            return int(x)
        if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
            arr = self._const_int_arrays[id(x.node)]
            if arr.size == 1 or np.all(arr == arr.flat[0]):
                return int(arr.flat[0])
        return None

    def _int_value_bound(self, x: object) -> int | None:
        """Return known static exclusive upper bound ``K`` for non-negative int64 ``x``."""
        if isinstance(x, SymbolicArray):
            if id(x.node) in self._int_value_bounds:
                return self._int_value_bounds[id(x.node)]
            if id(x.node) in self._const_int_arrays:
                arr = self._const_int_arrays[id(x.node)]
                if arr.size > 0 and int(np.min(arr)) >= 0:
                    return int(np.max(arr)) + 1
            return None
        if isinstance(x, _DeferredIntGather):
            return self._int_value_bound(x.source)
        if isinstance(
            x,
            (
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
            ),
        ):
            return self._int_value_bound(x.base)
        return None

    def _int_valid_mask(self, x: object) -> SymbolicArray | None:
        """Return symbolic boolean validity mask (entries ``!= -1`` / ``>= 0``) for int64 ``x``."""
        if isinstance(x, SymbolicArray):
            return self._int_valid_masks.get(id(x.node))
        if isinstance(x, _DeferredIntMasked):
            return x.mask
        if isinstance(x, _DeferredIntGather):
            if x.index is None:
                m = self._int_valid_mask(x.source)
                return self.reshape(m, x.shape) if m is not None else None
            ms = self._int_valid_mask(x.source)
            mi = self._int_valid_mask(x.index)
            if ms is not None:
                mg = self.reshape(self.take(ms, x.index, axis=0), x.shape)
                return (
                    self.logical_and(mg, self.reshape(mi, x.shape))
                    if mi is not None
                    else mg
                )
            return self.reshape(mi, x.shape) if mi is not None else None
        if isinstance(x, _DeferredIntSlice):
            m = self._int_valid_mask(x.base)
            return typing.cast("typing.Any", m)[x.key] if m is not None else None
        if isinstance(x, _DeferredIntTile):
            m = self._int_valid_mask(x.base)
            return self.tile(m, x.reps) if m is not None else None
        if isinstance(x, _DeferredIntStaticTake):
            m = self._int_valid_mask(x.base)
            return (
                typing.cast("SymbolicArray", self.take(m, x.indices, axis=x.axis))
                if m is not None
                else None
            )
        return None

    def _int_getitem(self, x: object, key: object) -> object:
        """Lazy slice/newaxis/gather indexing on any ``int64`` control array."""
        if _is_int64_like(key):
            return self.take(x, key, axis=0)
        if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
            sub = self._const_int_arrays[id(x.node)][typing.cast("typing.Any", key)]
            return self.asarray(np.asarray(sub, dtype=np.int64), dtype="int64")
        shp = typing.cast("typing.Any", x).shape
        # Handle fancy indexing on single-batch int64 array: arr[zeros_b, idx_arr]
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and len(shp) == 2
            and shp[0] == 1
            and isinstance(key[0], SymbolicArray)
            and id(key[0].node) in self._const_int_arrays
            and np.all(self._const_int_arrays[id(key[0].node)] == 0)
            and _is_int64_like(key[1])
        ):
            src_1d = self.reshape(x, (int(shp[1]),))
            idx_obj = key[1]
            idx_shp = typing.cast("typing.Any", idx_obj).shape
            return _DeferredIntGather(source=src_1d, index=idx_obj, shape=idx_shp)
        pref = self._try_prefix_slice(x, key)
        if pref is not None:
            return pref
        out_shape = _compute_sliced_shape(shp, key)
        keys = key if isinstance(key, tuple) else (key,)
        if out_shape == shp and all(
            k is Ellipsis or (isinstance(k, slice) and k == slice(None)) for k in keys
        ):
            return x
        if all(
            k is None or k is Ellipsis or (isinstance(k, slice) and k == slice(None))
            for k in keys
        ):
            return self.reshape(x, out_shape)
        return _DeferredIntSlice(base=x, key=key, shape=out_shape)

    def _int_compare(self, op: str, x1: object, x2: object) -> SymbolicArray:
        """Lower ``int64`` control-array comparisons against integer constants."""
        c1 = self._const_int_scalar(x1)
        c2 = self._const_int_scalar(x2)
        if c1 is not None and c2 is not None:
            fn_map = {
                "eq": c1 == c2,
                "ne": c1 != c2,
                "lt": c1 < c2,
                "le": c1 <= c2,
                "gt": c1 > c2,
                "ge": c1 >= c2,
            }
            return self.asarray(fn_map[op], dtype="bool")
        if c2 is None and c1 is not None:
            flip = {
                "eq": "eq",
                "ne": "ne",
                "lt": "gt",
                "le": "ge",
                "gt": "lt",
                "ge": "le",
            }
            return self._int_compare(flip[op], x2, c1)
        assert c2 is not None
        shp = typing.cast("typing.Any", x1).shape
        vm = self._int_valid_mask(x1)
        bound = self._int_value_bound(x1)

        if (
            (op == "ge" and c2 == 0)
            or (op == "ne" and c2 == -1)
            or (op == "gt" and c2 == -1)
        ):
            return vm if vm is not None else self.ones(shp, dtype="bool")
        if (
            (op == "lt" and c2 == 0)
            or (op == "eq" and c2 == -1)
            or (op == "le" and c2 == -1)
        ):
            return (
                self.logical_not(vm)
                if vm is not None
                else self.zeros(shp, dtype="bool")
            )

        if bound is not None:
            k_arr = np.arange(bound, dtype=np.int64)
            cmp_map = {
                "eq": k_arr == c2,
                "ne": k_arr != c2,
                "lt": k_arr < c2,
                "le": k_arr <= c2,
                "gt": k_arr > c2,
                "ge": k_arr >= c2,
            }
            lut = cmp_map[op]
            if np.all(lut):
                res = self.ones(shp, dtype="bool")
            elif not np.any(lut):
                res = self.zeros(shp, dtype="bool")
            else:
                f_lut = self.asarray(lut.astype(np.float32), dtype="float32")
                gathered = self.take(f_lut, x1, axis=0)
                assert isinstance(gathered, SymbolicArray)
                res = self.greater(self.reshape(gathered, shp), 0.5)
            if vm is not None:
                neg_val = {
                    "eq": -1 == c2,
                    "ne": -1 != c2,
                    "lt": -1 < c2,
                    "le": -1 <= c2,
                    "gt": -1 > c2,
                    "ge": -1 >= c2,
                }[op]
                return (
                    self.logical_or(self.logical_not(vm), res)
                    if neg_val
                    else self.logical_and(vm, res)
                )
            return res

        raise ValueError(
            f"unsupported int64 comparison {op!r} against {c2} without registered value_bound or valid_mask"
        )

    def add(self, x1: object, x2: object, /) -> typing.Any:
        if (
            isinstance(x1, _DeferredPairIndex)
            and x1.j_idx is None
            and _is_int64_like(x2)
        ):
            return _DeferredPairIndex(
                i_idx=x1.i_idx, j_idx=x2, stride=x1.stride, shape=x1.shape
            )
        if (
            isinstance(x2, _DeferredPairIndex)
            and x2.j_idx is None
            and _is_int64_like(x1)
        ):
            return _DeferredPairIndex(
                i_idx=x2.i_idx, j_idx=x1, stride=x2.stride, shape=x2.shape
            )
        return self._binary(ns.add, x1, x2)

    def subtract(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.subtract, x1, x2)

    def multiply(self, x1: object, x2: object, /) -> typing.Any:
        if _is_int64_like(x1) and (
            isinstance(x2, _DeferredBoolAsInt)
            or (isinstance(x2, SymbolicArray) and x2.dtype == "bool")
        ):
            m = x2.mask if isinstance(x2, _DeferredBoolAsInt) else x2
            return _DeferredIntMasked(
                base=x1.base if isinstance(x1, _DeferredIntMasked) else x1,
                mask=m,
                shape=typing.cast("typing.Any", x1).shape,
            )
        if _is_int64_like(x2) and (
            isinstance(x1, _DeferredBoolAsInt)
            or (isinstance(x1, SymbolicArray) and x1.dtype == "bool")
        ):
            m = x1.mask if isinstance(x1, _DeferredBoolAsInt) else x1
            return _DeferredIntMasked(
                base=x2.base if isinstance(x2, _DeferredIntMasked) else x2,
                mask=m,
                shape=typing.cast("typing.Any", x2).shape,
            )
        if _is_int64_like(x1) and isinstance(x2, (int, np.integer)):
            return _DeferredPairIndex(
                i_idx=x1,
                j_idx=None,
                stride=int(x2),
                shape=typing.cast("typing.Any", x1).shape,
            )
        if _is_int64_like(x2) and isinstance(x1, (int, np.integer)):
            return _DeferredPairIndex(
                i_idx=x2,
                j_idx=None,
                stride=int(x1),
                shape=typing.cast("typing.Any", x2).shape,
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
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("eq", x1, x2)
        return self._binary(ns.equal, x1, x2)

    def not_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("ne", x1, x2)
        return self._binary(ns.not_equal, x1, x2)

    def greater(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("gt", x1, x2)
        return self._binary(ns.greater, x1, x2)

    def greater_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("ge", x1, x2)
        return self._binary(ns.greater_equal, x1, x2)

    def less(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("lt", x1, x2)
        return self._binary(ns.less, x1, x2)

    def less_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("le", x1, x2)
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

    def where(self, condition: object, x1: object, x2: object, /) -> typing.Any:
        cond = self._as_vibe(condition)
        if _is_int64_like(x1):
            c2 = self._const_int_scalar(x2)
            if c2 == -1:
                old_m = self._int_valid_mask(x1)
                new_m = self.logical_and(old_m, cond) if old_m is not None else cond
                base = x1.base if isinstance(x1, _DeferredIntMasked) else x1
                return _DeferredIntMasked(
                    base=base,
                    mask=new_m,
                    shape=typing.cast("typing.Any", x1).shape,
                )
            if c2 == 0:
                return x1.base if isinstance(x1, _DeferredIntMasked) else x1
        if _is_int64_like(x2):
            c1 = self._const_int_scalar(x1)
            if c1 == -1:
                old_m = self._int_valid_mask(x2)
                inv_c = self.logical_not(cond)
                new_m = self.logical_and(old_m, inv_c) if old_m is not None else inv_c
                base = x2.base if isinstance(x2, _DeferredIntMasked) else x2
                return _DeferredIntMasked(
                    base=base,
                    mask=new_m,
                    shape=typing.cast("typing.Any", x2).shape,
                )
            if c1 == 0:
                return x2.base if isinstance(x2, _DeferredIntMasked) else x2
        # Handle boolean branch operands via exact boolean algebra (ns.where is float-only).
        if (
            (isinstance(x1, SymbolicArray) and x1.dtype == "bool")
            or (isinstance(x2, SymbolicArray) and x2.dtype == "bool")
            or (
                isinstance(x1, (builtins.bool, np.bool_))
                and isinstance(x2, (builtins.bool, np.bool_))
            )
        ):
            b1 = (
                self.full(cond.shape, builtins.bool(x1), dtype="bool")
                if isinstance(x1, (builtins.bool, np.bool_))
                else self._as_vibe(x1, dtype="bool")
            )
            b2 = (
                self.full(cond.shape, builtins.bool(x2), dtype="bool")
                if isinstance(x2, (builtins.bool, np.bool_))
                else self._as_vibe(x2, dtype="bool")
            )
            return self.logical_or(
                self.logical_and(cond, b1),
                self.logical_and(self.logical_not(cond), b2),
            )
        if (
            isinstance(x1, SymbolicArray)
            and x1.dtype in ("float32", "float64")
            and isinstance(x2, SymbolicArray)
            and x2.dtype == "int64"
            and id(x2.node) in self._const_int_arrays
        ):
            c2 = self._const_int_scalar(x2)
            x2 = (
                _to_exact_scalar(c2, x1.dtype)
                if c2 is not None
                else self.astype(x2, x1.dtype)
            )
        elif (
            isinstance(x2, SymbolicArray)
            and x2.dtype in ("float32", "float64")
            and isinstance(x1, SymbolicArray)
            and x1.dtype == "int64"
            and id(x1.node) in self._const_int_arrays
        ):
            c1 = self._const_int_scalar(x1)
            x1 = (
                _to_exact_scalar(c1, x2.dtype)
                if c1 is not None
                else self.astype(x1, x2.dtype)
            )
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

    def clip(self, x: object, /, min: object = None, max: object = None) -> object:
        if (
            _is_int64_like(x)
            and min is not None
            and int(typing.cast("typing.Any", min)) == 0
            and max is None
        ):
            return x.base if isinstance(x, _DeferredIntMasked) else x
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
    ) -> typing.Any:
        del copy
        if isinstance(x, _DeferredIntMasked):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntMasked(
                base=self.reshape(x.base, target),
                mask=self.reshape(x.mask, target),
                shape=target,
            )
        if isinstance(
            x,
            (
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntStaticTake,
                _DeferredPairIndex,
            ),
        ):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntGather(source=x, index=None, shape=target)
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

    def tile(self, x: object, reps: int | typing.Sequence[int], /) -> typing.Any:
        rep_tuple = (
            (int(reps),) if isinstance(reps, int) else tuple(int(r) for r in reps)
        )
        if _is_int64_like(x):
            if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
                return self.asarray(
                    np.tile(self._const_int_arrays[id(x.node)], rep_tuple),
                    dtype="int64",
                )
            cur_x = x
            cur_shp = typing.cast("typing.Any", cur_x).shape
            if len(rep_tuple) > len(cur_shp):
                pad = (1,) * (len(rep_tuple) - len(cur_shp))
                cur_x = self.reshape(cur_x, pad + tuple(int(d) for d in cur_shp))
                cur_shp = cur_x.shape
            elif len(rep_tuple) < len(cur_shp):
                rep_tuple = (1,) * (len(cur_shp) - len(rep_tuple)) + rep_tuple
            out_shape = tuple(
                int(d) * int(r) for d, r in zip(cur_shp, rep_tuple, strict=True)
            )
            return _DeferredIntTile(base=cur_x, reps=rep_tuple, shape=out_shape)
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

    def expand_dims(self, x: object, /, *, axis: int = 0) -> object:
        if _is_int64_like(x):
            shp = list(typing.cast("typing.Any", x).shape)
            pos = axis if axis >= 0 else len(shp) + 1 + axis
            shp.insert(pos, 1)
            return self.reshape(x, tuple(shp))
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.expand_dims(self._const_int_arrays[id(val.node)], axis=axis),
                dtype="int64",
            )
        return ns.expand_dims(val, axis=axis)

    def squeeze(self, x: object, /, axis: int | tuple[int, ...]) -> object:
        if _is_int64_like(x):
            shp = tuple(typing.cast("typing.Any", x).shape)
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            norm = {a % len(shp) for a in axes}
            out_shp = tuple(d for i, d in enumerate(shp) if i not in norm)
            return self.reshape(x, out_shp)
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
            sl: list[slice | int] = [slice(None)] * ndim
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
    ) -> typing.Any:
        # Unwrap _DeferredIntMasked before gathering (runtime indices are pre-clamped valid).
        if isinstance(indices, _DeferredIntMasked):
            return self.take(x, indices.base, axis=axis)
        # Commute _DeferredIntSlice: take(x, base[key], axis=pos) == take(x, base, axis=pos)[..., key, ...].
        if isinstance(indices, _DeferredIntSlice):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            base_keys = (
                indices.key if isinstance(indices.key, tuple) else (indices.key,)
            )
            full_key = (
                (slice(None),) * pos + base_keys + (slice(None),) * (val.ndim - pos - 1)
            )
            return gathered[full_key]
        # Commute _DeferredIntTile: take(x, tile(base, reps), axis=pos) == tile(take(x, base, axis=pos), ...).
        if isinstance(indices, _DeferredIntTile):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            full_reps = (1,) * pos + indices.reps + (1,) * (val.ndim - pos - 1)
            return self.tile(gathered, full_reps)
        # Commute _DeferredIntStaticTake: take(x, take(base, idxs, ax)) == take(take(x, base), idxs, ...).
        if isinstance(indices, _DeferredIntStaticTake):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            return self.take(gathered, indices.indices, axis=pos + indices.axis)
        # Static-index take on a deferred/symbolic int64 array (e.g. hybrid nlist slicing).
        if _is_int64_like(x) and not _is_int64_like(indices):
            idx_np = np.asarray(indices, dtype=np.int64)
            if idx_np.ndim == 1:
                x_shp = typing.cast("typing.Any", x).shape
                pos = ns._take_axis(axis, len(x_shp))
                out_shp = x_shp[:pos] + (int(idx_np.shape[0]),) + x_shp[pos + 1 :]
                return _DeferredIntStaticTake(
                    base=x,
                    indices=tuple(int(v) for v in idx_np.tolist()),
                    axis=pos,
                    shape=out_shp,
                )
        # Support runtime gather on bool tensors via float32 cast + threshold.
        if (
            isinstance(x, SymbolicArray)
            and x.dtype == "bool"
            and _is_int64_like(indices)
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
        if (
            axis == 1
            and isinstance(x, _DeferredIntGather)
            and len(x.shape) == 2
            and x.shape[0] == 1
            and isinstance(indices, SymbolicArray)
        ):
            if (
                x.index is None
                and isinstance(x.source, SymbolicArray)
                and (id(x.source.node), id(indices.node)) in self._gather_aliases
            ):
                aliased = self._gather_aliases[(id(x.source.node), id(indices.node))]
                return self.reshape(aliased, (1, *aliased.shape))
            if x.index is not None:
                sub_ax = 0 if len(typing.cast("typing.Any", x.index).shape) == 1 else 1
                sub_idx = self.take(x.index, indices, axis=sub_ax)
                out = self.take(x.source, sub_idx, axis=0)
                return self.reshape(out, (1, *indices.shape))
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
            if (
                not isinstance(idx_i, SymbolicArray)
                or not isinstance(idx_j, SymbolicArray)
                or idx_i.ndim != 1
                or idx_j.ndim != 1
            ):
                # General exact fallback for chained/multi-D deferred int64 gathers.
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
    ) -> object:
        """Lower static-index or single-batch broadcast-invariant ``take_along_axis``."""
        # Handle dynamic int64 take_along_axis along axis=1 when leading batch dim == 1
        # and trailing dims of indices are tiled copies of a 1D/2D index (e.g. neighbor gathers).
        if _is_int64_like(indices) and not (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            arr_shp = typing.cast("typing.Any", arr).shape
            pos = axis + len(arr_shp) if axis < 0 else axis
            idx_eff: object = indices
            while isinstance(idx_eff, (_DeferredIntTile, _DeferredIntMasked)):
                if isinstance(idx_eff, _DeferredIntTile):
                    if not all(r == 1 for r in idx_eff.reps[: pos + 1]):
                        break
                    idx_eff = idx_eff.base
                else:
                    idx_eff = idx_eff.base
            idx_shp = typing.cast("typing.Any", idx_eff).shape
            if pos == 0 and all(d == 1 for d in idx_shp[1:]):
                idx_1d = self.reshape(idx_eff, (int(idx_shp[0]),))
                return self.take(arr, idx_1d, axis=0)
            if (
                pos == 1
                and arr_shp[0] == 1
                and idx_shp[0] == 1
                and all(d == 1 for d in idx_shp[2:])
            ):
                k_len = int(idx_shp[1])
                idx_1d = self.reshape(idx_eff, (k_len,))
                if _is_int64_like(arr):
                    src_1d = self.reshape(arr, (int(arr_shp[1]),))
                    return _DeferredIntGather(
                        source=src_1d, index=idx_1d, shape=(1, k_len)
                    )
                val_arr = self._as_vibe(arr)
                gathered = self.take(val_arr, idx_1d, axis=1)
                assert isinstance(gathered, SymbolicArray)
                return gathered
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

            def _getitem(arr_self: SymbolicArray, key: object) -> object:
                if arr_self.dtype == "int64":
                    return self._int_getitem(arr_self, key)
                # Fancy indexing of float tensor by int64 symbolic index (e.g. tbl[atype]).
                if _is_int64_like(key):
                    return self.take(arr_self, key, axis=0)
                # Handle leading constant-zero + runtime int64 index, e.g.
                # coords[arange(1)[:, None, None], masked_nlist] when shape[0] == 1.
                if (
                    isinstance(key, tuple)
                    and len(key) == 2
                    and arr_self.shape[0] == 1
                    and isinstance(key[0], SymbolicArray)
                    and id(key[0].node) in self._const_int_arrays
                    and np.all(self._const_int_arrays[id(key[0].node)] == 0)
                    and _is_int64_like(key[1])
                ):
                    return self.take(orig_getitem(arr_self, 0), key[1], axis=0)
                pref = self._try_prefix_slice(arr_self, key)
                if pref is not None:
                    return pref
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
                ("__eq__", lambda a, b: self.equal(a, b)),
                ("__ne__", lambda a, b: self.not_equal(a, b)),
                ("__lt__", lambda a, b: self.less(a, b)),
                ("__le__", lambda a, b: self.less_equal(a, b)),
                ("__gt__", lambda a, b: self.greater(a, b)),
                ("__ge__", lambda a, b: self.greater_equal(a, b)),
                ("__and__", lambda a, b: self.logical_and(a, b)),
                ("__or__", lambda a, b: self.logical_or(a, b)),
                ("__invert__", lambda a: self.logical_not(a)),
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


def fold_static_weight_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
) -> tuple[Program, dict[str, np.ndarray]]:
    """Compile-time fold maximal subgraphs depending solely on static constants & weights.

    Eliminates runtime re-evaluation of static embedding/FiLM/type-pair tables
    (e.g. ``type_embedding``, ``pair_film``, stripped pair tables) across ALL
    models without any model-specific frontend precomputation.
    """
    feeds_out = dict(weight_feeds)
    weight_names = set(feeds_out.keys())

    static_nodes: set[tensor_ir.Node] = set()
    has_weight_ancestor: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if nd.op == "constant":
            static_nodes.add(nd)
        elif nd.op == "input":
            if nd.attrs["name"] in weight_names:
                static_nodes.add(nd)
                has_weight_ancestor.add(nd)
        elif nd.op == "broadcast":
            # Never fold broadcast into a static weight: downstream dynamic
            # shape propagation may upgrade a broadcast-created axis to N/E.
            continue
        elif nd.op in ("gather", "indexed_gather") and (
            (positions := nd.attrs.get("positions", ()))
            and len(positions) > 1
            and all(p == positions[0] for p in positions)
        ):
            # Never fold uniform-position gathers: dynamic shape propagation
            # promotes uniform-position gathers (e.g. taking index 0 N times)
            # to dynamically-sized broadcast axes.
            continue
        elif nd.inputs and all(ch in static_nodes for ch in nd.inputs):
            static_nodes.add(nd)
            if any(ch in has_weight_ancestor for ch in nd.inputs):
                has_weight_ancestor.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if (
            nd not in static_nodes
            or nd not in has_weight_ancestor
            or nd.op in ("input", "constant", "broadcast")
        ):
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in static_nodes for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, feeds_out

    sub_outs = {f"_sf_{i}": nd for i, nd in enumerate(boundaries)}
    sub_prog = Program(sub_outs)
    sub_in_names = {nd.attrs["name"] for nd in sub_prog.nodes if nd.op == "input"}
    sub_feeds = {k: feeds_out[k] for k in sub_in_names if k in feeds_out}
    eval_res = execute(sub_prog, sub_feeds).outputs

    repl_map: dict[tensor_ir.Node, tensor_ir.Node] = {}
    used_names = set(feeds_out.keys())
    next_id = 0
    for i, nd in enumerate(boundaries):
        arr = np.ascontiguousarray(
            np.asarray(eval_res[f"_sf_{i}"], dtype=np.dtype(nd.spec.dtype))
        )
        while f"w_folded_{next_id}" in used_names:
            next_id += 1
        wname = f"w_folded_{next_id}"
        used_names.add(wname)
        next_id += 1
        feeds_out[wname] = arr
        new_spec = TensorSpec(
            nd.spec.indices,
            dtype=nd.spec.dtype,
            representation=nd.spec.representation,
            role="input",
            differentiable=False,
        )
        repl_map[nd] = tensor_ir.input_tensor(wname, new_spec)

    rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
    for nd in program.nodes:
        if nd in repl_map:
            rebuilt[nd] = repl_map[nd]
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)

    folded_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in folded_prog.nodes if nd.op == "input"}
    feeds_live = {k: v for k, v in feeds_out.items() if k in live_in}
    return folded_prog, feeds_live


def auto_tabulate_1d_radial_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    rcut: float,
    spline_step: float = 0.01,
    edge_vec_name: str = "edge_vec",
    lower_eval_eps: float = 1e-6,
) -> tuple[Program, dict[str, np.ndarray]]:
    """Model-agnostic TensorIR pass tabulating pure 1D radial trunks into ``cubic_spline_1d``.

    Detects the scalar distance node ``r = sqrt(sum(edge_vec^2) [+ eps])`` and
    its maximal pure-1D downstream subgraph (depending solely on ``r`` and
    static constants/weights), computes exact values and TensorIR forward-mode
    derivatives ``dy/dr`` on ``[0, rcut]`` with spacing ``spline_step``, and
    replaces all boundary outputs with slices of a single ``cubic_spline_1d``.
    """
    if rcut <= 0.0 or spline_step <= 0.0:
        return program, dict(weight_feeds)

    edge_vec_node = next(
        (
            nd
            for nd in program.nodes
            if nd.op == "input" and nd.attrs["name"] == edge_vec_name
        ),
        None,
    )
    if edge_vec_node is None or len(edge_vec_node.spec.indices) != 2:
        return program, dict(weight_feeds)
    e_space = edge_vec_node.spec.indices[0].space
    e_ext = int(edge_vec_node.spec.shape[0])

    r_node: tensor_ir.Node | None = None
    sq_nodes: set[tensor_ir.Node] = set()
    sum_sq_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "multiply"
            and len(nd.inputs) == 2
            and nd.inputs[0] == edge_vec_node
            and nd.inputs[1] == edge_vec_node
        ) or (
            nd.op == "pow"
            and len(nd.inputs) == 1
            and nd.inputs[0] == edge_vec_node
            and nd.attrs.get("exponent") == (2, 1)
        ):
            sq_nodes.add(nd)
        elif (
            nd.op == "reduce"
            and nd.attrs.get("op", "sum") == "sum"
            and nd.inputs
            and nd.inputs[0] in sq_nodes
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
        ) or (
            nd.op in ("add", "reshape", "maximum", "where", "cast")
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
            and any(ch in sum_sq_nodes for ch in nd.inputs)
            and all(
                ch in sum_sq_nodes or ch.op in ("constant", "broadcast")
                for ch in nd.inputs
            )
        ):
            sum_sq_nodes.add(nd)
        elif (
            nd.op in ("sqrt", "pow")
            and nd.inputs
            and nd.inputs[0] in sum_sq_nodes
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
            and (nd.op == "sqrt" or nd.attrs.get("exponent") == (1, 2))
        ):
            r_node = nd
            break

    if r_node is None or r_node.spec.dtype not in ("float32", "float64"):
        return program, dict(weight_feeds)

    r_dtype = r_node.spec.dtype
    weight_names = set(weight_feeds.keys())
    static_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "constant"
            or (nd.op == "input" and nd.attrs["name"] in weight_names)
            or (nd.inputs and all(ch in static_nodes for ch in nd.inputs))
        ):
            static_nodes.add(nd)

    forbidden_ops = {
        "input",
        "constant",
        "scatter_add",
        "scatter_max",
        "runtime_take",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
        "cubic_spline_1d",
    }

    pure_1d: set[tensor_ir.Node] = {r_node}
    trivial_from_r: set[tensor_ir.Node] = {r_node}
    has_heavy_op: set[tensor_ir.Node] = set()
    heavy_ops = {"einsum", "exp", "sin", "cos", "tanh", "log", "pow"}

    for nd in program.nodes:
        if nd == r_node or nd.op in forbidden_ops or not nd.inputs:
            continue
        if not all(ch in pure_1d or ch in static_nodes for ch in nd.inputs):
            continue
        if not any(ch in pure_1d for ch in nd.inputs):
            continue
        if not nd.spec.indices or nd.spec.indices[0].space != e_space:
            continue
        if any(idx.space == e_space for idx in nd.spec.indices[1:]):
            continue
        pure_1d.add(nd)
        if nd.op in ("reshape", "broadcast", "slice", "cast", "stop_gradient") and all(
            ch in trivial_from_r or ch in static_nodes for ch in nd.inputs
        ):
            trivial_from_r.add(nd)
        if nd.op in heavy_ops or any(ch in has_heavy_op for ch in nd.inputs):
            has_heavy_op.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if nd not in pure_1d or nd in trivial_from_r or nd not in has_heavy_op:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in pure_1d for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, dict(weight_feeds)

    n_int = max(1, math.ceil(rcut / spline_step)) + 1
    upper = n_int * spline_step
    step_frac = Fraction(upper).limit_denominator(10_000_000) / n_int
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_int + 1
    knots = np.linspace(0.0, n_int * h, n_knots, dtype=np.float64)
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_eval_eps))

    g_space = ns._generic_space(n_knots)
    r_grid_idx = Index(r_node.spec.indices[0].name, g_space)
    r_grid_spec = TensorSpec(
        (r_grid_idx, *r_node.spec.indices[1:]),
        dtype=r_dtype,
        role="parameter",
        differentiable=True,
    )
    r_grid_in = tensor_ir.input_tensor("_tab_r", r_grid_spec)

    def _remap_spec(sp: TensorSpec) -> TensorSpec:
        if sp.indices and sp.indices[0].space == e_space:
            new_idxs = (Index(sp.indices[0].name, g_space), *sp.indices[1:])
        else:
            new_idxs = sp.indices
        return TensorSpec(
            new_idxs,
            dtype=sp.dtype,
            representation=sp.representation,
            role=sp.role,
            differentiable=sp.differentiable,
        )

    def _clone_remapped(
        nd: tensor_ir.Node, new_in: tuple[tensor_ir.Node, ...]
    ) -> tensor_ir.Node:
        remapped_spec = _remap_spec(nd.spec)
        if nd.op == "constant":
            return tensor_ir.constant(nd.attrs["value"], remapped_spec)
        attrs = nd.attributes
        if nd.op == "slice":
            rngs = nd.attrs.get("ranges")
            if rngs and len(rngs) > 0 and rngs[0] == (0, e_ext):
                new_rngs = ((0, n_knots), *rngs[1:])
                attrs = tuple((k, new_rngs if k == "ranges" else v) for k, v in attrs)
        inferred = tensor_ir._infer(nd.op, new_in, dict(attrs), remapped_spec)
        return tensor_ir.Node(nd.op, new_in, inferred, attrs)

    clone_map: dict[tensor_ir.Node, tensor_ir.Node] = {r_node: r_grid_in}
    for nd in program.nodes:
        if nd == r_node:
            continue
        if nd in static_nodes:
            has_remapped_in = any(clone_map.get(ch, ch) is not ch for ch in nd.inputs)
            is_edge_bc = (
                nd.op in ("broadcast", "constant")
                and nd.spec.indices
                and nd.spec.indices[0].space == e_space
                and not any(
                    ch.spec.indices and ch.spec.indices[0].space == e_space
                    for ch in nd.inputs
                )
            )
            if has_remapped_in or is_edge_bc:
                new_in = tuple(clone_map[ch] for ch in nd.inputs)
                clone_map[nd] = _clone_remapped(nd, new_in)
            else:
                clone_map[nd] = nd
            continue
        if nd not in pure_1d:
            continue
        new_in = tuple(clone_map[ch] for ch in nd.inputs)
        clone_map[nd] = _clone_remapped(nd, new_in)

    flat_parts: list[tensor_ir.Node] = []
    part_widths: list[int] = []
    for bnd in boundaries:
        c_nd = clone_map[bnd]
        if c_nd.spec.dtype != r_dtype:
            c_nd = tensor_ir.cast(c_nd, r_dtype)
        width = math.prod(int(d) for d in bnd.spec.shape[1:])
        part_widths.append(width)
        flat_spec = TensorSpec(
            (Index("axis_0", g_space), Index("axis_1", ns._generic_space(width))),
            dtype=r_dtype,
            role=c_nd.spec.role,
            differentiable=c_nd.spec.differentiable,
        )
        flat_parts.append(
            c_nd
            if c_nd.spec.shape == (n_knots, width)
            else tensor_ir.reshape(c_nd, flat_spec.indices)
        )

    concat_out = (
        flat_parts[0]
        if len(flat_parts) == 1
        else tensor_ir.concat(
            tuple(flat_parts),
            axis=1,
            index=Index("axis_1", ns._generic_space(sum(part_widths))),
        )
    )
    sub_primal = optimize(Program({"y": concat_out}))
    try:
        jvp = ad_program.linearize(
            sub_primal,
            ("_tab_r",),
            outputs=("y",),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        d_r_name = f"{ad_program.TANGENT_PREFIX}_tab_r"
        d_y_name = f"{ad_program.TANGENT_PREFIX}y"
        np_dt = np.dtype(r_dtype)
        r_feed = knots.astype(np_dt).reshape(r_grid_spec.shape)
        dr_feed = np.ones(r_grid_spec.shape, dtype=np_dt)
        jvp_in = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
        primal_in = {nd.attrs["name"] for nd in sub_primal.nodes if nd.op == "input"}
        feeds_jvp: dict[str, np.ndarray] = {"_tab_r": r_feed, d_r_name: dr_feed}
        feeds_p: dict[str, np.ndarray] = {"_tab_r": r_feed}
        for k, v in weight_feeds.items():
            if k in jvp_in:
                feeds_jvp[k] = v
            if k in primal_in:
                feeds_p[k] = v
        y_vals = np.asarray(execute(sub_primal, feeds_p).outputs["y"], dtype=np.float64)
        dy_vals = np.asarray(
            execute(jvp.program, feeds_jvp).outputs[d_y_name], dtype=np.float64
        )
    except (KeyError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return program, dict(weight_feeds)

    if not (np.all(np.isfinite(y_vals)) and np.all(np.isfinite(dy_vals))):
        return program, dict(weight_feeds)

    y0, y1 = y_vals[:-1], y_vals[1:]
    dy0, dy1 = dy_vals[:-1], dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.ascontiguousarray(
        np.stack((a0, a1, a2, a3), axis=-1).astype(np.dtype(r_dtype), copy=False)
    )

    feeds_out = dict(weight_feeds)
    spl_name = "w_auto_rad_spline"
    idx_suffix = 0
    while spl_name in feeds_out:
        idx_suffix += 1
        spl_name = f"w_auto_rad_spline_{idx_suffix}"
    feeds_out[spl_name] = coeffs

    w_spl = tensor_ir.input_tensor(
        spl_name,
        TensorSpec(
            ns._generic_indices(tuple(int(d) for d in coeffs.shape)),
            dtype=r_dtype,
            role="input",
            differentiable=False,
        ),
    )
    r_1d = (
        r_node
        if len(r_node.spec.indices) == 1
        else tensor_ir.reshape(r_node, (r_node.spec.indices[0],))
    )
    spl_node = tensor_ir.cubic_spline_1d(
        r_1d, w_spl, Fraction(0), inv_step_frac, deriv=0
    )

    repl_bnd: dict[tensor_ir.Node, tensor_ir.Node] = {}
    off = 0
    for bnd, w_i in zip(boundaries, part_widths, strict=True):
        if len(boundaries) == 1:
            sl = spl_node
        else:
            sl = tensor_ir.slice_tensor(spl_node, ((0, e_ext), (off, off + w_i)))
        off += w_i
        if sl.spec.shape != bnd.spec.shape:
            sl = tensor_ir.reshape(sl, bnd.spec.indices)
        if sl.spec.dtype != bnd.spec.dtype:
            sl = tensor_ir.cast(sl, bnd.spec.dtype)
        repl_bnd[bnd] = sl

    rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
    for nd in program.nodes:
        if nd in repl_bnd:
            rebuilt[nd] = repl_bnd[nd]
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)

    tab_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in tab_prog.nodes if nd.op == "input"}
    feeds_live = {k: v for k, v in feeds_out.items() if k in live_in}
    return tab_prog, feeds_live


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
    fold_static_weights: builtins.bool = True,
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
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
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
    if auto_tabulate_radial_rcut is not None:
        primal, cur_weights = auto_tabulate_1d_radial_subgraphs(
            primal,
            cur_weights,
            rcut=float(auto_tabulate_radial_rcut),
            spline_step=float(auto_tabulate_spline_step),
            edge_vec_name=edge_vec_name,
        )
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
    feeds = {k: v for k, v in cur_weights.items() if k in live_inputs}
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


def build_dense_nlist_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    coords_name: str = "extended_coord",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive exact ``dE/d(extended_coord)`` for any dense-``nlist`` MLIP.

    Differentiating with respect to unwrapped local + periodic-ghost coordinates
    ``extended_coord[0..nall)`` yields both conservative forces ``F = -coord_grad``
    and the exact periodic virial ``W_ab = sum_{k < nall} x_{k,a} * F_{k,b}``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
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
    coord_grad = rev_prog.outputs[grad_out_name]
    out_map: dict[str, tensor_ir.Node] = {
        "energy": rebuilt_primal.outputs["energy"],
        "coord_grad": coord_grad,
    }
    if atom_energy_node is not None:
        out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(
                    dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, coord_grad))
                ),
            )
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in cur_weights.items() if k in live_inputs}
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
