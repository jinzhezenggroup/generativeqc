"""Unit tests for unified CUDA peak VRAM telemetry and benchmark JSON schemas."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from benchmarks import _support as support
from benchmarks import compare_gpu4pyscf_batch as batch_cmp
from benchmarks import compare_wb97mv_hessian_gpu4pyscf as hess_cmp

_REQUIRED_VRAM_KEYS = {
    "available",
    "peak_vram_bytes",
    "peak_vram_mib",
    "peak_vram_delta_bytes",
    "peak_vram_delta_mib",
    "baseline_vram_bytes",
    "device_total_vram_bytes",
    "vram_measurement_source",
    "sample_count",
    "allocator_peak_bytes",
    "allocator_source",
    "native_reported_peak_bytes",
}

_REQUIRED_SUMMARY_KEYS = {
    "peak_vram_bytes",
    "peak_vram_mib",
    "peak_vram_delta_bytes",
    "peak_vram_delta_mib",
    "vram_measurement_source",
    "vram",
}


def test_track_peak_vram_captures_transient_spike_and_delta() -> None:
    """Background polling must capture a mid-region spike even after deallocation."""
    gib = 1 << 30
    mib = 1 << 20
    total = 24 * gib
    # Baseline: 1 GiB used -> spike to 3.5 GiB used -> settle back to 1.25 GiB used.
    used_bytes = [1 * gib]

    def mem_info() -> tuple[int, int, str]:
        return total - used_bytes[0], total, "libcudart_cuda_mem_get_info"

    with support.track_peak_vram(
        poll_interval_seconds=0.005,
        synchronize=False,
        mem_info_fn=mem_info,
        allocator_fn=lambda: (None, None),
    ) as tracker:
        used_bytes[0] = 1 * gib + 2560 * mib
        time.sleep(0.03)
        used_bytes[0] = 1 * gib + 256 * mib

    telemetry = tracker.telemetry
    assert set(telemetry) == _REQUIRED_VRAM_KEYS
    assert telemetry["available"] is True
    assert telemetry["baseline_vram_bytes"] == 1 * gib
    assert telemetry["device_total_vram_bytes"] == total
    assert telemetry["peak_vram_bytes"] == 1 * gib + 2560 * mib
    assert telemetry["peak_vram_mib"] == pytest.approx(1024.0 + 2560.0)
    assert telemetry["peak_vram_delta_bytes"] == 2560 * mib
    assert telemetry["peak_vram_delta_mib"] == pytest.approx(2560.0)
    assert telemetry["vram_measurement_source"] == "libcudart_cuda_mem_get_info"
    assert telemetry["sample_count"] >= 3
    assert telemetry["allocator_peak_bytes"] is None
    assert telemetry["native_reported_peak_bytes"] is None
    # Strictly JSON serializable with no NaN/Inf.
    json.dumps(support.vram_summary_fields(telemetry), allow_nan=False)


def test_track_peak_vram_combines_mem_info_allocator_and_native_result() -> None:
    """Peak telemetry integrates cudaMemGetInfo, allocator pool, and native diagnostics."""
    mib = 1 << 20
    total = 16 * 1024 * mib
    fake_result = SimpleNamespace(
        correlation=SimpleNamespace(
            measured_endpoint_peak_bytes=640 * mib,
            planned_endpoint_peak_bytes=512 * mib,
            correlation_owned_device_bytes=256 * mib,
        ),
        resource_diagnostics={"device": {"peak_bytes": 480 * mib}},
    )

    with support.track_peak_vram(
        poll_interval_seconds=0.01,
        synchronize=False,
        mem_info_fn=lambda: (total - 500 * mib, total, "cupy_cuda_mem_get_info"),
        allocator_fn=lambda: (520 * mib, "cupy_memory_pool"),
    ) as tracker:
        tracker.record_native_result(fake_result)

    telemetry = tracker.telemetry
    assert telemetry["available"] is True
    assert telemetry["peak_vram_bytes"] == 640 * mib
    assert telemetry["peak_vram_mib"] == pytest.approx(640.0)
    assert telemetry["allocator_peak_bytes"] == 520 * mib
    assert telemetry["allocator_source"] == "cupy_memory_pool"
    assert telemetry["native_reported_peak_bytes"] == 640 * mib
    assert telemetry["vram_measurement_source"] == (
        "cupy_cuda_mem_get_info+cupy_memory_pool+generativeqc_native"
    )


def test_track_peak_vram_cpu_only_and_disabled_degrade_cleanly() -> None:
    """CPU-only hosts and disabled trackers return structured None values, never raise."""
    with support.track_peak_vram(
        enabled=True,
        synchronize=False,
        mem_info_fn=lambda: None,
        allocator_fn=lambda: (None, None),
    ) as cpu_tracker:
        pass

    assert set(cpu_tracker.telemetry) == _REQUIRED_VRAM_KEYS
    assert cpu_tracker.telemetry["available"] is False
    assert cpu_tracker.telemetry["peak_vram_bytes"] is None
    assert cpu_tracker.telemetry["peak_vram_mib"] is None
    assert cpu_tracker.telemetry["peak_vram_delta_bytes"] is None
    assert cpu_tracker.telemetry["vram_measurement_source"] == "unavailable"

    with support.track_peak_vram(enabled=False) as disabled_tracker:
        pass

    assert disabled_tracker.telemetry["available"] is False
    assert disabled_tracker.telemetry["peak_vram_bytes"] is None
    assert disabled_tracker.telemetry["vram_measurement_source"] == "disabled_non_cuda"


def test_query_cuda_memory_info_uses_cupy_and_torch_modules() -> None:
    """Provided CuPy or PyTorch modules are queried directly without importing extras."""
    fake_cp = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(memGetInfo=lambda: (6 << 30, 8 << 30))
        )
    )
    assert support.query_cuda_memory_info(cupy_module=fake_cp) == (
        6 << 30,
        8 << 30,
        "cupy_cuda_mem_get_info",
    )

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (10 << 30, 12 << 30),
        )
    )
    assert support.query_cuda_memory_info(torch_module=fake_torch) == (
        10 << 30,
        12 << 30,
        "torch_cuda_mem_get_info",
    )


def test_extract_native_peak_vram_bytes_handles_cbs_and_hessian_records() -> None:
    """Native extractor traverses CBS components, batch items, and Hessian diagnostics."""
    cbs_result = SimpleNamespace(
        components=[
            SimpleNamespace(
                result=SimpleNamespace(
                    correlation=SimpleNamespace(measured_endpoint_peak_bytes=128 << 20)
                )
            ),
            SimpleNamespace(
                result=SimpleNamespace(
                    correlation=SimpleNamespace(measured_endpoint_peak_bytes=384 << 20)
                )
            ),
        ]
    )
    assert support.extract_native_peak_vram_bytes(cbs_result) == (384 << 20)

    hessian_payload = {
        "diagnostics": {
            "df_workspace_bytes": 96 << 20,
            "resources": {"peak_device_bytes": 224 << 20},
        }
    }
    assert support.extract_native_peak_vram_bytes(hessian_payload) == (224 << 20)
    assert support.extract_native_peak_vram_bytes(None) is None


def test_summarize_vram_records_aggregates_peaks_and_handles_unavailable() -> None:
    """Aggregator computes max peak/delta across repeats and preserves unavailability."""
    mib = 1 << 20
    rec1 = {
        **support.unavailable_vram_telemetry(),
        "available": True,
        "peak_vram_bytes": 300 * mib,
        "peak_vram_mib": 300.0,
        "peak_vram_delta_bytes": 100 * mib,
        "peak_vram_delta_mib": 100.0,
        "baseline_vram_bytes": 200 * mib,
        "device_total_vram_bytes": 8192 * mib,
        "vram_measurement_source": "cupy_cuda_mem_get_info",
        "sample_count": 4,
    }
    rec2 = {
        **support.unavailable_vram_telemetry(),
        "available": True,
        "peak_vram_bytes": 450 * mib,
        "peak_vram_mib": 450.0,
        "peak_vram_delta_bytes": 260 * mib,
        "peak_vram_delta_mib": 260.0,
        "baseline_vram_bytes": 190 * mib,
        "device_total_vram_bytes": 8192 * mib,
        "vram_measurement_source": "cupy_cuda_mem_get_info+cupy_memory_pool",
        "sample_count": 5,
        "allocator_peak_bytes": 400 * mib,
        "allocator_source": "cupy_memory_pool",
    }
    summary = support.summarize_vram_records([rec1, rec2])
    assert summary["available"] is True
    assert summary["peak_vram_bytes"] == 450 * mib
    assert summary["peak_vram_mib"] == pytest.approx(450.0)
    assert summary["peak_vram_delta_bytes"] == 260 * mib
    assert summary["baseline_vram_bytes"] == 190 * mib
    assert summary["sample_count"] == 9
    assert summary["allocator_peak_bytes"] == 400 * mib

    unavail = support.summarize_vram_records(
        [support.unavailable_vram_telemetry("disabled_non_cuda")]
    )
    assert unavail["available"] is False
    assert unavail["peak_vram_bytes"] is None
    assert unavail["vram_measurement_source"] == "disabled_non_cuda"


def test_batch_benchmark_sample_schema_includes_vram_fields() -> None:
    """compare_gpu4pyscf_batch sample helpers emit unified VRAM telemetry fields."""
    mib = 1 << 20
    fake_cp = SimpleNamespace(
        cuda=SimpleNamespace(
            Stream=SimpleNamespace(null=SimpleNamespace(synchronize=lambda: None)),
            runtime=SimpleNamespace(
                memGetInfo=lambda: (7 * 1024 * mib, 8 * 1024 * mib)
            ),
        ),
        get_default_memory_pool=lambda: SimpleNamespace(
            total_bytes=lambda: 512 * mib, used_bytes=lambda: 256 * mib
        ),
    )
    fake_item = SimpleNamespace(
        converged=True,
        iterations=8,
        energy_change=1e-13,
        density_rms=1e-11,
        warm_start_used=True,
        warm_start_fallback=False,
        forces=np.zeros((2, 3), dtype=np.float64),
    )
    fake_result = SimpleNamespace(
        items=[fake_item],
        energies=np.array([-1.1]),
        resource_diagnostics={"device": {"peak_bytes": 256 * mib}},
    )
    fake_batch = SimpleNamespace(execute=lambda **kwargs: fake_result)

    sample = batch_cmp._generativeqc_sample(
        fake_batch, fake_cp, sequence_index=0, compute_forces=True
    )
    assert _REQUIRED_SUMMARY_KEYS <= set(sample)
    assert sample["peak_vram_bytes"] == 1024 * mib
    assert sample["peak_vram_mib"] == pytest.approx(1024.0)
    assert "cupy_cuda_mem_get_info" in sample["vram_measurement_source"]
    assert "Not recorded" not in json.dumps(sample)


def test_hessian_comparison_summary_aggregates_vram_by_engine() -> None:
    """compare_wb97mv_hessian_gpu4pyscf summary includes per-engine VRAM telemetry."""
    mib = 1 << 20
    mat = np.eye(6, dtype=np.float64).tolist()
    vram_native = {
        **support.unavailable_vram_telemetry(),
        "available": True,
        "peak_vram_bytes": 700 * mib,
        "peak_vram_mib": 700.0,
        "peak_vram_delta_bytes": 300 * mib,
        "peak_vram_delta_mib": 300.0,
        "vram_measurement_source": "cupy_cuda_mem_get_info",
        "sample_count": 3,
    }
    vram_ref = {
        **support.unavailable_vram_telemetry(),
        "available": True,
        "peak_vram_bytes": 1200 * mib,
        "peak_vram_mib": 1200.0,
        "peak_vram_delta_bytes": 800 * mib,
        "peak_vram_delta_mib": 800.0,
        "vram_measurement_source": "cupy_cuda_mem_get_info+cupy_memory_pool",
        "sample_count": 4,
    }
    rows: list[dict[str, Any]] = [
        {
            "engine": "generativeqc",
            "repeat": 0,
            "wall_seconds": 1.2,
            "result": {"matrix": mat},
            **support.vram_summary_fields(vram_native),
        },
        {
            "engine": "generativeqc",
            "repeat": 1,
            "wall_seconds": 1.0,
            "result": {"matrix": mat},
            **support.vram_summary_fields(vram_native),
        },
        {
            "engine": "gpu4pyscf",
            "repeat": 0,
            "wall_seconds": 2.5,
            "result": {"matrix": mat},
            **support.vram_summary_fields(vram_ref),
        },
        {
            "engine": "gpu4pyscf",
            "repeat": 1,
            "wall_seconds": 2.0,
            "result": {"matrix": mat},
            **support.vram_summary_fields(vram_ref),
        },
    ]
    summary = hess_cmp._summarize(rows, tolerance=1e-6)
    assert summary["accepted"] is True
    assert summary["vram_by_engine"]["generativeqc"]["peak_vram_bytes"] == 700 * mib
    assert summary["vram_by_engine"]["gpu4pyscf"]["peak_vram_bytes"] == 1200 * mib
