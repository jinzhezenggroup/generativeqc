"""Device-free lifecycle tests for D3 and D4 native correction batches."""

from __future__ import annotations

import ctypes
import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import _native
from generativeqc.dispersion import D3CorrectionBatch, D4CorrectionBatch
from generativeqc_compiler.method import (
    DispersionCorrectionPrimitive,
    resolve_method,
)
from generativeqc_compiler.method.d4_derivative import PRODUCTION_D4_EEQ_DERIVATIVE


def _fake_d3_library(method: str) -> tuple[SimpleNamespace, list[str]]:
    graph = resolve_method(method)
    spec = next(
        p.specification
        for p in graph.primitives
        if isinstance(p, DispersionCorrectionPrimitive)
    )
    calls: list[str] = []

    def context_create(_desc: object, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x1001)
        calls.append("context_create")
        return _native.STATUS_SUCCESS

    def batch_prepare(
        _ctx: object, _systems: object, _count: int, _model: object, out: object
    ) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x2002)
        calls.append("d3_prepare")
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(
        generativeqc_d3_table_sha256=lambda: spec.table_sha256.encode("ascii"),
        generativeqc_d3_radii_sha256=lambda: spec.radii_sha256.encode("ascii"),
        generativeqc_d3_provider_identity=lambda: b"test.d3.provider",
        generativeqc_d3_scheduler_identity=lambda: b"test.d3.scheduler",
        generativeqc_d3_batch_variant_identity=lambda _batch: b"d3.bj-two-body",
        generativeqc_context_create=context_create,
        generativeqc_context_destroy=lambda _ctx: calls.append("context_destroy"),
        generativeqc_d3_batch_prepare=batch_prepare,
        generativeqc_d3_batch_destroy=lambda _batch: calls.append("d3_destroy"),
    )
    return library, calls


def _fake_d4_library(method: str) -> tuple[SimpleNamespace, list[str]]:
    graph = resolve_method(method)
    spec = next(
        p.specification
        for p in graph.primitives
        if isinstance(p, DispersionCorrectionPrimitive)
    )
    calls: list[str] = []

    def context_create(_desc: object, out: object) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x3003)
        calls.append("context_create")
        return _native.STATUS_SUCCESS

    def batch_prepare(
        _ctx: object, _systems: object, _count: int, _model: object, out: object
    ) -> int:
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x4004)
        calls.append("d4_prepare")
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(
        generativeqc_d4_table_sha256=lambda: spec.table_sha256.encode("ascii"),
        generativeqc_d4_charge_parameter_sha256=lambda: (
            spec.charge_parameter_sha256.encode("ascii")
        ),
        generativeqc_d4_derivative_identity=lambda: (
            PRODUCTION_D4_EEQ_DERIVATIVE.identity.encode("ascii")
        ),
        generativeqc_d4_provider_identity=lambda: b"test.d4.provider",
        generativeqc_d4_scheduler_identity=lambda: b"test.d4.scheduler",
        generativeqc_context_create=context_create,
        generativeqc_context_destroy=lambda _ctx: calls.append("context_destroy"),
        generativeqc_d4_batch_prepare=batch_prepare,
        generativeqc_d4_batch_destroy=lambda _batch: calls.append("d4_destroy"),
    )
    return library, calls


def test_d3_correction_batch_finalizer_destroys_unclosed_handles_on_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library, calls = _fake_d3_library("PBE-D3(BJ)")
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    batch = D3CorrectionBatch(
        "PBE-D3(BJ)", [([1, 1], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]))]
    )
    ref = weakref.ref(batch)
    del batch
    gc.collect()
    assert ref() is None
    assert calls == ["context_create", "d3_prepare", "d3_destroy", "context_destroy"]


def test_d3_correction_batch_explicit_close_is_idempotent_before_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library, calls = _fake_d3_library("PBE-D3(BJ)")
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    batch = D3CorrectionBatch(
        "PBE-D3(BJ)", [([1, 1], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]))]
    )
    batch.close()
    batch.close()
    with pytest.raises(RuntimeError, match="closed"):
        batch.diagnostic()
    ref = weakref.ref(batch)
    del batch
    gc.collect()
    assert ref() is None
    assert calls == ["context_create", "d3_prepare", "d3_destroy", "context_destroy"]


def test_d4_correction_batch_finalizer_destroys_unclosed_handles_on_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library, calls = _fake_d4_library("PBE-D4(BJ-EEQ-ATM)")
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    batch = D4CorrectionBatch(
        "PBE-D4(BJ-EEQ-ATM)",
        [([1, 1], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]), 0.0)],
    )
    ref = weakref.ref(batch)
    del batch
    gc.collect()
    assert ref() is None
    assert calls == ["context_create", "d4_prepare", "d4_destroy", "context_destroy"]


def test_d4_correction_batch_explicit_close_is_idempotent_before_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library, calls = _fake_d4_library("PBE-D4(BJ-EEQ-ATM)")
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: library)
    batch = D4CorrectionBatch(
        "PBE-D4(BJ-EEQ-ATM)",
        [([1, 1], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]), 0.0)],
    )
    batch.close()
    batch.close()
    with pytest.raises(RuntimeError, match="closed"):
        batch.diagnostic()
    ref = weakref.ref(batch)
    del batch
    gc.collect()
    assert ref() is None
    assert calls == ["context_create", "d4_prepare", "d4_destroy", "context_destroy"]
