"""Typed selected-library transport for precision configuration policy."""

from __future__ import annotations

import ctypes as ct
import math
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Any

from . import _native
from ._metadata_native import bind

_NAMES = ("energy_tolerance", "density_tolerance", "screening_tolerance")


class ControlRole(IntEnum):
    """Model default merge or independent strict reference control recipe."""

    DEFAULT = 0
    AUDIT = 1
    VERIFY = 2


class RouteFacts(IntFlag):
    """Facts about the resolved model and transport, not policy decisions."""

    BUDGET = 1
    AUDIT_AUTO = 2
    CUDA = 4
    KS = 8
    METHOD_TRANSPORT = 16
    NONLOCAL = 32
    FOCK = 64
    PROPERTY_QUERY = 128
    MISSING_PROPERTY = 256


class Route(IntEnum):
    """Native disposition of the candidate configuration request."""

    KEEP = 0
    BUDGET_BACKEND_UNAVAILABLE = 1
    BUDGET_ATTEMPTS = 2
    AUTO_BACKEND_UNAVAILABLE = 3
    AUTO_ATTEMPT = 4
    PROPERTY_FALLBACK = 5


class Transport(IntEnum):
    """Native-selected budget transport for a configuration attempt."""

    NONE = 0
    LEGACY_KS = 1
    METHOD = 2


class _ControlContext(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in ("struct_size", "abi_version", "role", "override_mask")
    ] + [("defaults", ct.c_double * 3), ("requested", ct.c_double * 3)]


class _ControlResult(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("controls", ct.c_double * 3),
    ]


class _RouteContext(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in ("struct_size", "abi_version", "flags", "reserved")
    ]


class _RouteResult(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32)
        for name in (
            "struct_size",
            "abi_version",
            "route",
            "transport",
            "attempt_count",
        )
    ] + [("modes", ct.c_uint32 * 2)]


_CONTROLS = ct.CFUNCTYPE(
    ct.c_int, ct.POINTER(_ControlContext), ct.POINTER(_ControlResult)
)
_ROUTE = ct.CFUNCTYPE(ct.c_int, ct.POINTER(_RouteContext), ct.POINTER(_RouteResult))


@dataclass(frozen=True)
class Configuration:
    """Detached ordered attempts, selected by the native configuration owner."""

    route: Route
    transport: Transport
    attempts: tuple[str, ...]


def _query(library: Any, name: str, prototype: Any) -> Any:
    operation = bind(library, name, prototype)
    if operation is None:
        raise NotImplementedError(
            f"native library lacks required precision facade policy {name}"
        )
    return operation


def _header(record: ct.Structure) -> bool:
    return (
        record.struct_size == ct.sizeof(record)
        and record.abi_version == _native.ABI_VERSION
    )


def controls(
    library: Any,
    role: ControlRole,
    requested: dict,
    *,
    defaults: dict | None = None,
) -> dict[str, float]:
    """Merge explicit controls through the selected native recipe."""
    context = _ControlContext(
        ct.sizeof(_ControlContext), _native.ABI_VERSION, int(role)
    )
    for index, name in enumerate(_NAMES):
        if defaults is not None:
            context.defaults[index] = defaults[name]
        if requested.get(name) is not None:
            context.override_mask |= 1 << index
            context.requested[index] = float(requested[name])
    result = _ControlResult(ct.sizeof(_ControlResult), _native.ABI_VERSION)
    query = _query(
        library, "generativeqc_internal_precision_facade_controls_query_v1", _CONTROLS
    )
    query.argtypes = [ct.POINTER(_ControlContext), ct.POINTER(_ControlResult)]
    query.restype = ct.c_int
    status = query(ct.byref(context), ct.byref(result))
    if status == _native.STATUS_INVALID_ARGUMENT:
        raise ValueError("precision reference tolerance underflowed or is invalid")
    _native.check(library, status)
    if not _header(result) or any(
        not math.isfinite(value) or value <= 0 for value in result.controls
    ):
        raise RuntimeError("native precision facade returned invalid controls")
    return dict(zip(_NAMES, result.controls, strict=True))


def configuration(library: Any, facts: RouteFacts) -> Configuration:
    """Read the native attempt plan without interpreting its model policy."""
    context = _RouteContext(ct.sizeof(_RouteContext), _native.ABI_VERSION, int(facts))
    result = _RouteResult(ct.sizeof(_RouteResult), _native.ABI_VERSION)
    query = _query(
        library, "generativeqc_internal_precision_facade_route_query_v1", _ROUTE
    )
    query.argtypes = [ct.POINTER(_RouteContext), ct.POINTER(_RouteResult)]
    query.restype = ct.c_int
    _native.check(library, query(ct.byref(context), ct.byref(result)))
    try:
        route, transport = Route(result.route), Transport(result.transport)
        names = {_native.PRECISION_FP64: "fp64", _native.PRECISION_AUTO: "auto"}
        attempts = tuple(names[mode] for mode in result.modes[: result.attempt_count])
    except (ValueError, KeyError) as error:
        raise RuntimeError(
            "native precision facade returned an invalid route"
        ) from error
    if (
        not _header(result)
        or result.attempt_count > 2
        or len(attempts) != result.attempt_count
        or len(set(attempts)) != len(attempts)
        or (
            bool(attempts)
            != (
                route
                in (Route.BUDGET_ATTEMPTS, Route.AUTO_ATTEMPT, Route.PROPERTY_FALLBACK)
            )
        )
        or (transport == Transport.LEGACY_KS and attempts != ("auto",))
        or (route == Route.PROPERTY_FALLBACK and attempts != ("fp64",))
        or (route == Route.AUTO_ATTEMPT and attempts != ("auto",))
    ):
        raise RuntimeError("native precision facade returned an inconsistent route")
    return Configuration(route, transport, attempts)
