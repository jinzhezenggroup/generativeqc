"""Execution-result translation independent of model resolution.

Only the narrow native descriptor/diagnostic boundary lives here.  The
single-system and batch facades can therefore test status, backend, force, and
correlation translation without constructing a model or a native execution
context.
"""

from __future__ import annotations

import ctypes
import typing

import numpy as np

from . import _native
from ._api_types import CcPerformanceResult, CorrelationResult


def read_correlation_result(
    library: ctypes.CDLL,
    owner: ctypes.c_void_p,
    *,
    index: int | None = None,
    context: ctypes.c_void_p | None = None,
    mp2_component: bool = False,
) -> CorrelationResult | None:
    """Decode the optional post-HF diagnostic ABI into a stable record."""

    name = (
        "generativeqc_calculation_get_correlation_diagnostic"
        if index is None
        else "generativeqc_batch_get_correlation_diagnostic"
    )
    if mp2_component:
        if index is not None:
            raise ValueError("MP2 companions are single-system results")
        name = "generativeqc_calculation_get_mp2_component_diagnostic_v1"
    getter = getattr(library, name)
    diag = _native.CorrelationDiagnostic()
    diag.struct_size = ctypes.sizeof(diag)
    diag.abi_version = _native.ABI_VERSION
    args = (
        (owner, ctypes.byref(diag))
        if index is None
        else (owner, index, ctypes.byref(diag))
    )
    status = getter(*args)
    if status == _native.STATUS_NOT_IMPLEMENTED:
        return None
    _native.check(library, status, context=context)
    return correlation_result_from_diagnostic(diag)


def correlation_result_from_diagnostic(
    diag: _native.CorrelationDiagnostic,
) -> CorrelationResult:
    """Decode a detached native correlation diagnostic."""
    values = {
        field_name: getattr(diag, field_name)
        for field_name, _ in diag._fields_
        if field_name not in ("struct_size", "abi_version")
    }
    values["mo_host_staging"] = bool(values["mo_host_staging"])
    values["reference_execution_plan_reused"] = bool(
        values["reference_execution_plan_reused"]
    )
    for field_name in (
        "equation_hash",
        "response_operator_hash",
        "ccsd_replay_equation_hash",
        "ccsd_t_equation_hash",
    ):
        values[field_name] = values[field_name].decode("ascii")
    return CorrelationResult(**values)


def read_cc_performance_result(
    library: ctypes.CDLL,
    owner: ctypes.c_void_p,
    *,
    index: int | None = None,
    context: ctypes.c_void_p | None = None,
) -> CcPerformanceResult | None:
    """Decode the additive RCCSD/RCCSD(T) phase/work diagnostic."""

    name = (
        "generativeqc_calculation_get_cc_performance_diagnostic"
        if index is None
        else "generativeqc_batch_get_cc_performance_diagnostic"
    )
    getter = getattr(library, name)
    diag = _native.CcPerformanceDiagnostic()
    diag.struct_size = ctypes.sizeof(diag)
    diag.abi_version = _native.ABI_VERSION
    args = (
        (owner, ctypes.byref(diag))
        if index is None
        else (owner, index, ctypes.byref(diag))
    )
    status = getter(*args)
    if status == _native.STATUS_NOT_IMPLEMENTED:
        return None
    _native.check(library, status, context=context)
    counters = None
    response_values = None
    precision = getattr(library, "generativeqc_calculation_get_cc_precision_v1", None)
    if index is None and precision is not None:
        precision.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        precision.restype = ctypes.c_int
        output = (ctypes.c_uint64 * 6)()
        status = precision(owner, output, len(output))
        if status not in (
            _native.STATUS_NOT_IMPLEMENTED,
            _native.STATUS_PRECISION_UNAVAILABLE,
        ):
            _native.check(library, status, context=context)
            counters = tuple(output)
    response = getattr(library, "generativeqc_calculation_get_df_response_v1", None)
    if index is None and response is not None:
        response.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
        ]
        response.restype = ctypes.c_int
        counts = (ctypes.c_uint64 * 12)()
        seconds = (ctypes.c_double * 3)()
        status = response(owner, counts, len(counts), seconds, len(seconds))
        if status not in (
            _native.STATUS_NOT_IMPLEMENTED,
            _native.STATUS_PRECISION_UNAVAILABLE,
        ):
            _native.check(library, status, context=context)
            response_values = (tuple(counts), tuple(seconds))
    return cc_performance_result_from_diagnostic(
        diag, cc_precision=counters, df_response=response_values
    )


def cc_performance_result_from_diagnostic(
    diag: _native.CcPerformanceDiagnostic,
    *,
    cc_precision: tuple[int, ...] | None = None,
    df_response: tuple[tuple[int, ...], tuple[float, ...]] | None = None,
) -> CcPerformanceResult:
    """Decode detached CC timing/work diagnostics and optional telemetry."""
    values = {
        field_name: getattr(diag, field_name)
        for field_name, _ in diag._fields_
        if field_name not in ("struct_size", "abi_version")
    }
    if cc_precision is not None:
        for position, field in enumerate(
            (
                "ccsd_fp32_requested",
                "ccsd_fp32_executed",
                "ccsd_fp32_refused",
                "ccsd_fp32_evaluations",
                "ccsd_fp32_gemm_calls",
                "ccsd_fp32_cast_elements",
            )
        ):
            values[field] = (
                bool(cc_precision[position]) if position < 3 else cc_precision[position]
            )
    if df_response is not None:
        counters, seconds = df_response
        for position, field in enumerate(
            (
                "lambda_fp32_requested",
                "lambda_fp32_executed",
                "lambda_fp32_refused",
                "lambda_fp32_iterations",
                "lambda_fp64_iterations",
                "lambda_fp32_actions",
                "lambda_fp64_actions",
                "lambda_fp32_gemm_calls",
                "lambda_fp32_cast_elements",
                "lambda_auxiliary_batch_size",
                "lambda_numeric_capacity_bytes",
                "lambda_owned_device_bytes",
            )
        ):
            values[field] = (
                bool(counters[position]) if position < 3 else counters[position]
            )
        values.update(
            zip(
                ("lambda_seconds", "source_response_seconds", "orbital_seconds"),
                seconds,
                strict=True,
            )
        )
    return CcPerformanceResult(**values)


def read_spin_squared(
    library: ctypes.CDLL,
    owner: ctypes.c_void_p,
    *,
    index: int | None = None,
    context: ctypes.c_void_p | None = None,
) -> float | None:
    """Read the converged mean-field ``<S^2>`` scalar, or None when unavailable."""

    name = (
        "generativeqc_calculation_get_spin_squared_v1"
        if index is None
        else "generativeqc_batch_get_spin_squared_v1"
    )
    getter = getattr(library, name, None)
    if getter is None:
        return None
    value = ctypes.c_double()
    args = (
        (owner, ctypes.byref(value))
        if index is None
        else (owner, index, ctypes.byref(value))
    )
    status = getter(*args)
    if status == _native.STATUS_NOT_IMPLEMENTED:
        return None
    _native.check(library, status, context=context)
    return float(value.value)


def backend_name(executed_backend: int) -> str:
    """Translate the native backend enum without consulting model metadata."""

    return {
        _native.BACKEND_CPU_REFERENCE: "cpu",
        _native.BACKEND_CUDA: "cuda",
        _native.BACKEND_HYBRID_CUDA: "hybrid_cuda",
    }.get(executed_backend, "unknown")


def copy_force_array(force_storage: typing.Any, atom_count: int) -> np.ndarray | None:
    """Copy a native ``3*N`` force buffer into the public ``(N, 3)`` shape."""

    if force_storage is None:
        return None
    return np.ctypeslib.as_array(force_storage).copy().reshape(atom_count, 3)


def status_message(library: ctypes.CDLL, status: int) -> str:
    """Decode a native status without requiring a calculator or model."""

    return library.generativeqc_status_message(status).decode("utf-8")


__all__ = [
    "backend_name",
    "copy_force_array",
    "read_cc_performance_result",
    "read_correlation_result",
    "read_spin_squared",
    "status_message",
]
