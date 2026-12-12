"""Shared reproducibility helpers for executable benchmark scripts."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _git_output(*arguments: str) -> str | None:
    """Return one Git value without making benchmark execution depend on Git."""

    try:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=_REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _distribution_version(names: Iterable[str]) -> str | None:
    """Resolve the first installed distribution name from a compatibility list."""

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _command_output(arguments: tuple[str, ...]) -> str | None:
    """Return normalized tool output without making metadata collection fatal."""

    try:
        completed = subprocess.run(
            arguments,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    output = completed.stdout.strip() or completed.stderr.strip()
    return "\n".join(line.rstrip() for line in output.splitlines()) or None


def _cuda_tool_path(name: str) -> str | None:
    """Resolve one CUDA tool from the selected toolkit before consulting PATH."""

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidate = Path(cuda_path) / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def _toolchain_metadata() -> dict[str, Any]:
    """Record the compilers that make a GPU benchmark reproducible."""

    tools: dict[str, Any] = {}
    for name in ("nvcc", "ptxas", "cuobjdump"):
        path = _cuda_tool_path(name)
        tools[name] = {
            "path": path,
            "version": _command_output((path, "--version")) if path else None,
        }
    cxx = os.environ.get("CXX") or shutil.which("c++")
    tools["host_cxx"] = {
        "path": cxx,
        "version": _command_output((cxx, "--version")) if cxx else None,
    }
    return tools


def _nvidia_smi_state(pci_bus_id: str, sampling_point: str) -> dict[str, Any] | None:
    """Sample the executed GPU without assuming CUDA and NVML ordinal order.

    CUDA_VISIBLE_DEVICES may contain remapped ordinals or UUIDs. The PCI address
    comes from the active CUDA device, so querying nvidia-smi by that address
    preserves scheduler visibility without interpreting its tokens ourselves.
    A snapshot describes collection time, never the clocks during a timed call.
    """

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    fields = (
        "pstate",
        "power.draw",
        "power.limit",
        "clocks.current.sm",
        "clocks.current.memory",
        "temperature.gpu",
        "uuid",
    )
    output = _command_output(
        (
            nvidia_smi,
            f"--id={pci_bus_id}",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        )
    )
    if output is None:
        return None
    row = tuple(item.strip() for item in output.splitlines()[0].split(","))
    if len(row) != len(fields):
        return None

    def number(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            return None

    return {
        "performance_state": row[0],
        "power_draw_watts": number(row[1]),
        "power_limit_watts": number(row[2]),
        "sm_clock_mhz": number(row[3]),
        "memory_clock_mhz": number(row[4]),
        "temperature_celsius": number(row[5]),
        "uuid": row[6],
        "sampling_point": sampling_point,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _source_status_payload(
    tracked_status: str | None,
    untracked_paths: str | None,
) -> dict[str, Any]:
    """Separate source dirtiness from newly generated result artifacts.

    A benchmark matrix commonly writes several new JSON files before they are
    committed together. Earlier files in that same matrix must not make later
    runs look as though they used modified scientific source. Tracked changes
    always count as dirty; only untracked ``benchmarks/results/*.json`` files
    are classified as pending generated evidence instead of source changes.
    """

    if tracked_status is None or untracked_paths is None:
        return {
            "dirty": None,
            "pending_generated_benchmark_artifacts": None,
        }
    untracked = [line for line in untracked_paths.splitlines() if line]
    pending_results = [
        path
        for path in untracked
        if path.startswith("benchmarks/results/") and path.endswith(".json")
    ]
    source_untracked = [path for path in untracked if path not in pending_results]
    return {
        "dirty": bool(tracked_status or source_untracked),
        "pending_generated_benchmark_artifacts": len(pending_results),
    }


def environment_metadata(
    *,
    distributions: dict[str, tuple[str, ...]] | None = None,
    accelerator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the source and runtime that produced a benchmark result.

    Benchmark numbers are useful only when they can be tied to exact source,
    dependency, and device state. Missing optional metadata is represented by
    ``null`` rather than preventing a run on minimal CPU installations.
    """

    head = _git_output("rev-parse", "HEAD")
    tracked_status = _git_output("status", "--porcelain=v1", "--untracked-files=no")
    untracked_paths = _git_output("ls-files", "--others", "--exclude-standard")
    source_status = _source_status_payload(tracked_status, untracked_paths)
    package_versions = {
        label: _distribution_version(candidates)
        for label, candidates in (distributions or {}).items()
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit": head,
            **source_status,
        },
        "host": {
            "node": platform.node(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "packages": package_versions,
        "runtime": {
            "generativeqc_library": os.environ.get("GENERATIVEQC_LIBRARY"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "toolchain": _toolchain_metadata(),
        "accelerator": accelerator,
    }


def cuda_accelerator_metadata(
    cupy_module: Any, *, sampling_point: str = "at metadata collection"
) -> dict[str, Any]:
    """Identify the executed device and label an optional instantaneous sample.

    Callers that know their measurement boundary should supply sampling_point;
    collecting metadata does not imply that a benchmark has already run.
    """

    device_id = cupy_module.cuda.Device().id
    properties = cupy_module.cuda.runtime.getDeviceProperties(device_id)
    pci_bus_id = cupy_module.cuda.runtime.deviceGetPCIBusId(device_id)
    if isinstance(pci_bus_id, bytes):
        pci_bus_id = pci_bus_id.decode("ascii")
    name = properties.get("name")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace").rstrip("\x00")
    return {
        "backend": "cuda",
        "device_id": device_id,
        "pci_bus_id": pci_bus_id,
        "name": name,
        "compute_capability": [
            properties.get("major"),
            properties.get("minor"),
        ],
        "total_global_memory_bytes": properties.get("totalGlobalMem"),
        "multiprocessor_count": properties.get("multiProcessorCount"),
        "clock_rate_khz": properties.get("clockRate"),
        "driver_version": cupy_module.cuda.runtime.driverGetVersion(),
        "runtime_version": cupy_module.cuda.runtime.runtimeGetVersion(),
        "nvidia_smi": _nvidia_smi_state(pci_bus_id, sampling_point),
    }


def benchmark_gate_failures(
    *,
    speedup: float,
    maximum_energy_error: float,
    maximum_force_error: float,
    generativeqc_converged: bool = True,
    reference_converged: bool = True,
    minimum_speedup: float | None = None,
    maximum_generativeqc_over_reference: float | None = None,
    maximum_energy_error_limit: float | None = None,
    maximum_force_error_limit: float | None = None,
) -> list[str]:
    """Return actionable failures for optional accuracy/performance gates."""

    failures = []
    if not generativeqc_converged:
        failures.append("one or more GENERATIVEQC systems did not converge")
    if not reference_converged:
        failures.append("one or more GPU4PySCF reference systems did not converge")
    if minimum_speedup is not None and speedup < minimum_speedup:
        failures.append(f"warm speedup {speedup:.6g}x is below {minimum_speedup:.6g}x")
    if maximum_generativeqc_over_reference is not None and (
        speedup <= 0.0 or 1.0 / speedup > maximum_generativeqc_over_reference
    ):
        ratio = float("inf") if speedup <= 0.0 else 1.0 / speedup
        failures.append(
            "GenerativeQC/reference warm ratio "
            f"{ratio:.6g}x exceeds "
            f"{maximum_generativeqc_over_reference:.6g}x"
        )
    if (
        maximum_energy_error_limit is not None
        and maximum_energy_error > maximum_energy_error_limit
    ):
        failures.append(
            "maximum energy error "
            f"{maximum_energy_error:.6g} Eh exceeds "
            f"{maximum_energy_error_limit:.6g} Eh"
        )
    if (
        maximum_force_error_limit is not None
        and maximum_force_error > maximum_force_error_limit
    ):
        failures.append(
            "maximum force error "
            f"{maximum_force_error:.6g} Eh/bohr exceeds "
            f"{maximum_force_error_limit:.6g} Eh/bohr"
        )
    return failures


def raw_output_path(path: str | Path) -> Path:
    """Compatibility wrapper around the stdlib-only retention guard."""
    try:
        from benchmarks._retention import raw_output_path as guard
    except ModuleNotFoundError:
        from _retention import raw_output_path as guard

    return guard(path, repository_root=_REPOSITORY_ROOT)


def write_result(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a stable, human-readable JSON benchmark artifact."""

    destination = raw_output_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


_BYTES_PER_MIB = float(1024 * 1024)
_LIBCUDART_LOCK = threading.Lock()
_LIBCUDART_LOADED = False
_LIBCUDART_HANDLE: ctypes.CDLL | None = None


def _load_libcudart() -> ctypes.CDLL | None:
    """Lazily load libcudart via ctypes so CUDA memory queries need zero extra deps."""

    global _LIBCUDART_LOADED, _LIBCUDART_HANDLE
    if _LIBCUDART_LOADED:
        return _LIBCUDART_HANDLE
    with _LIBCUDART_LOCK:
        if _LIBCUDART_LOADED:
            return _LIBCUDART_HANDLE
        candidates: list[str] = []
        cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda_path:
            for subdir in ("lib64", "lib"):
                candidate = Path(cuda_path) / subdir / "libcudart.so"
                if candidate.is_file():
                    candidates.append(str(candidate))
        candidates.extend(("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"))
        loaded: ctypes.CDLL | None = None
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                lib.cudaMemGetInfo.argtypes = [
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                lib.cudaMemGetInfo.restype = ctypes.c_int
                if hasattr(lib, "cudaDeviceSynchronize"):
                    lib.cudaDeviceSynchronize.argtypes = []
                    lib.cudaDeviceSynchronize.restype = ctypes.c_int
                loaded = lib
                break
            except (OSError, AttributeError):
                continue
        _LIBCUDART_HANDLE = loaded
        _LIBCUDART_LOADED = True
        return _LIBCUDART_HANDLE


def query_cuda_memory_info(
    *,
    cupy_module: Any = None,
    torch_module: Any = None,
) -> tuple[int, int, str] | None:
    """Return ``(free_bytes, total_bytes, source)`` for the active CUDA device, or None.

    Prefers an already-loaded or caller-provided CuPy/PyTorch runtime and falls
    back to ``libcudart`` via ``ctypes`` so native-only runs record VRAM with
    zero extra Python dependencies. Returns ``None`` cleanly on CPU-only hosts.
    """

    cp = cupy_module if cupy_module is not None else sys.modules.get("cupy")
    if cp is not None:
        with suppress(Exception):
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            free_i, total_i = int(free_b), int(total_b)
            if total_i > 0 and 0 <= free_i <= total_i:
                return free_i, total_i, "cupy_cuda_mem_get_info"

    torch = torch_module if torch_module is not None else sys.modules.get("torch")
    if torch is not None:
        with suppress(Exception):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                free_b, total_b = cuda.mem_get_info()
                free_i, total_i = int(free_b), int(total_b)
                if total_i > 0 and 0 <= free_i <= total_i:
                    return free_i, total_i, "torch_cuda_mem_get_info"

    libcudart = _load_libcudart()
    if libcudart is not None:
        with suppress(Exception):
            free_c = ctypes.c_size_t(0)
            total_c = ctypes.c_size_t(0)
            status = int(
                libcudart.cudaMemGetInfo(ctypes.byref(free_c), ctypes.byref(total_c))
            )
            if status == 0 and total_c.value > 0 and free_c.value <= total_c.value:
                return (
                    int(free_c.value),
                    int(total_c.value),
                    "libcudart_cuda_mem_get_info",
                )

    return None


def _query_allocator_peak_bytes(
    *,
    cupy_module: Any = None,
    torch_module: Any = None,
) -> tuple[int | None, str | None]:
    """Read optional CuPy/PyTorch CUDA allocator bytes without importing new packages."""

    observations: list[tuple[int, str]] = []
    cp = cupy_module if cupy_module is not None else sys.modules.get("cupy")
    if cp is not None:
        with suppress(Exception):
            pool = cp.get_default_memory_pool()
            pool_bytes = max(int(pool.total_bytes()), int(pool.used_bytes()))
            if pool_bytes >= 0:
                observations.append((pool_bytes, "cupy_memory_pool"))

    torch = torch_module if torch_module is not None else sys.modules.get("torch")
    if torch is not None:
        with suppress(Exception):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                torch_bytes = max(
                    int(cuda.max_memory_reserved()),
                    int(cuda.max_memory_allocated()),
                )
                if torch_bytes >= 0:
                    observations.append((torch_bytes, "torch_cuda_allocator"))

    if not observations:
        return None, None
    best_bytes = max(value for value, _ in observations)
    source = "+".join(dict.fromkeys(label for _, label in observations))
    return best_bytes, source


def _synchronize_cuda(
    *,
    cupy_module: Any = None,
    torch_module: Any = None,
) -> None:
    """Best-effort synchronization of the active CUDA device without failing on CPU."""

    cp = cupy_module if cupy_module is not None else sys.modules.get("cupy")
    if cp is not None:
        with suppress(Exception):
            cp.cuda.Stream.null.synchronize()
            return

    torch = torch_module if torch_module is not None else sys.modules.get("torch")
    if torch is not None:
        with suppress(Exception):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.synchronize()
                return

    libcudart = _load_libcudart()
    if libcudart is not None and hasattr(libcudart, "cudaDeviceSynchronize"):
        with suppress(Exception):
            libcudart.cudaDeviceSynchronize()


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def extract_native_peak_vram_bytes(result: Any) -> int | None:
    """Extract peak device bytes reported natively by a GenerativeQC result object."""

    if result is None:
        return None
    peaks: list[int] = []

    def inspect_mapping(mapping: Any) -> None:
        if not isinstance(mapping, dict):
            return
        for key in (
            "measured_endpoint_peak_bytes",
            "measured_peak_device_bytes",
            "peak_device_bytes",
            "device_peak_bytes",
            "planned_endpoint_peak_bytes",
            "df_workspace_bytes",
        ):
            val = _positive_int(mapping.get(key))
            if val is not None:
                peaks.append(val)
        device_section = mapping.get("device")
        if isinstance(device_section, dict):
            for key in ("peak_bytes", "measured_peak_bytes", "resident_bytes"):
                val = _positive_int(device_section.get(key))
                if val is not None:
                    peaks.append(val)
        for nested_key in ("resources", "diagnostics", "resource_diagnostics"):
            nested = mapping.get(nested_key)
            if isinstance(nested, dict):
                inspect_mapping(nested)

    if isinstance(result, dict):
        inspect_mapping(result)
        return max(peaks) if peaks else None

    correlation = getattr(result, "correlation", None)
    if correlation is not None:
        for attr in (
            "measured_endpoint_peak_bytes",
            "planned_endpoint_peak_bytes",
            "correlation_owned_device_bytes",
        ):
            val = _positive_int(getattr(correlation, attr, None))
            if val is not None:
                peaks.append(val)

    inspect_mapping(getattr(result, "resource_diagnostics", None))
    inspect_mapping(getattr(result, "diagnostics", None))

    for collection_attr in ("items", "components"):
        collection = getattr(result, collection_attr, None)
        if collection is not None:
            for element in collection:
                nested = extract_native_peak_vram_bytes(
                    getattr(element, "result", element)
                )
                if nested is not None:
                    peaks.append(nested)

    return max(peaks) if peaks else None


def _bytes_to_mib(value: int | None) -> float | None:
    return None if value is None else round(value / _BYTES_PER_MIB, 3)


def unavailable_vram_telemetry(source: str = "unavailable") -> dict[str, Any]:
    """Return the canonical structured VRAM record when CUDA telemetry is unavailable."""

    return {
        "available": False,
        "peak_vram_bytes": None,
        "peak_vram_mib": None,
        "peak_vram_delta_bytes": None,
        "peak_vram_delta_mib": None,
        "baseline_vram_bytes": None,
        "device_total_vram_bytes": None,
        "vram_measurement_source": source,
        "sample_count": 0,
        "allocator_peak_bytes": None,
        "allocator_source": None,
        "native_reported_peak_bytes": None,
    }


def vram_summary_fields(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Flatten canonical top-level peak VRAM keys alongside the detailed telemetry block."""

    return {
        "peak_vram_bytes": telemetry["peak_vram_bytes"],
        "peak_vram_mib": telemetry["peak_vram_mib"],
        "peak_vram_delta_bytes": telemetry["peak_vram_delta_bytes"],
        "peak_vram_delta_mib": telemetry["peak_vram_delta_mib"],
        "vram_measurement_source": telemetry["vram_measurement_source"],
        "vram": telemetry,
    }


def summarize_vram_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate peak VRAM across multiple sample telemetry dicts."""

    items = [record for record in records if isinstance(record, dict)]
    available = [item for item in items if item.get("available")]
    if not available:
        sources = list(
            dict.fromkeys(
                str(item.get("vram_measurement_source"))
                for item in items
                if item.get("vram_measurement_source")
            )
        )
        return unavailable_vram_telemetry(
            "+".join(sources) if sources else "unavailable"
        )

    def _max_field(key: str) -> int | None:
        values = [
            int(item[key]) for item in available if item.get(key) is not None
        ]
        return max(values) if values else None

    def _min_field(key: str) -> int | None:
        values = [
            int(item[key]) for item in available if item.get(key) is not None
        ]
        return min(values) if values else None

    peak_bytes = _max_field("peak_vram_bytes")
    delta_bytes = _max_field("peak_vram_delta_bytes")
    sources = list(
        dict.fromkeys(
            part
            for item in available
            for part in str(item.get("vram_measurement_source", "")).split("+")
            if part and part not in {"unavailable", "disabled_non_cuda"}
        )
    )
    alloc_sources = list(
        dict.fromkeys(
            part
            for item in available
            for part in str(item.get("allocator_source") or "").split("+")
            if part
        )
    )
    return {
        "available": True,
        "peak_vram_bytes": peak_bytes,
        "peak_vram_mib": _bytes_to_mib(peak_bytes),
        "peak_vram_delta_bytes": delta_bytes,
        "peak_vram_delta_mib": _bytes_to_mib(delta_bytes),
        "baseline_vram_bytes": _min_field("baseline_vram_bytes"),
        "device_total_vram_bytes": _max_field("device_total_vram_bytes"),
        "vram_measurement_source": "+".join(sources) if sources else "unavailable",
        "sample_count": sum(int(item.get("sample_count", 0)) for item in available),
        "allocator_peak_bytes": _max_field("allocator_peak_bytes"),
        "allocator_source": "+".join(alloc_sources) if alloc_sources else None,
        "native_reported_peak_bytes": _max_field("native_reported_peak_bytes"),
    }


class PeakVramTracker:
    """Poll CUDA ``memGetInfo`` and optional allocator/native peaks over a region."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_seconds: float = 0.02,
        synchronize: bool = True,
        cupy_module: Any = None,
        torch_module: Any = None,
        mem_info_fn: Callable[[], tuple[int, int, str] | None] | None = None,
        allocator_fn: Callable[[], tuple[int | None, str | None]] | None = None,
        sync_fn: Callable[[], None] | None = None,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        self._enabled = enabled
        self._poll_interval = float(poll_interval_seconds)
        self._synchronize = synchronize
        self._cupy = cupy_module
        self._torch = torch_module
        self._mem_info_fn = mem_info_fn or (
            lambda: query_cuda_memory_info(
                cupy_module=self._cupy, torch_module=self._torch
            )
        )
        self._allocator_fn = allocator_fn or (
            lambda: _query_allocator_peak_bytes(
                cupy_module=self._cupy, torch_module=self._torch
            )
        )
        self._sync_fn = sync_fn or (
            lambda: _synchronize_cuda(
                cupy_module=self._cupy, torch_module=self._torch
            )
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline_used_bytes: int | None = None
        self._peak_used_bytes: int | None = None
        self._device_total_bytes: int | None = None
        self._mem_info_source: str | None = None
        self._allocator_peak_bytes: int | None = None
        self._allocator_source: str | None = None
        self._native_peak_bytes: int | None = None
        self._sample_count = 0
        self._active = False
        self.telemetry: dict[str, Any] = unavailable_vram_telemetry(
            "disabled_non_cuda" if not enabled else "unavailable"
        )

    def sample(self) -> None:
        """Record one instantaneous device and allocator memory observation."""

        mem_info = self._mem_info_fn()
        alloc_bytes, alloc_source = self._allocator_fn()
        with self._lock:
            recorded = False
            if mem_info is not None:
                free_b, total_b, source = mem_info
                used_b = max(0, int(total_b) - int(free_b))
                self._device_total_bytes = int(total_b)
                self._mem_info_source = source
                if self._baseline_used_bytes is None:
                    self._baseline_used_bytes = used_b
                if self._peak_used_bytes is None or used_b > self._peak_used_bytes:
                    self._peak_used_bytes = used_b
                recorded = True
            if alloc_bytes is not None:
                alloc_i = int(alloc_bytes)
                if (
                    self._allocator_peak_bytes is None
                    or alloc_i > self._allocator_peak_bytes
                ):
                    self._allocator_peak_bytes = alloc_i
                if alloc_source:
                    self._allocator_source = alloc_source
                recorded = True
            if recorded:
                self._sample_count += 1

    def record_native_result(self, result: Any) -> None:
        """Attach optional native GenerativeQC peak device byte diagnostics."""

        native_peak = extract_native_peak_vram_bytes(result)
        if native_peak is None:
            return
        with self._lock:
            if (
                self._native_peak_bytes is None
                or native_peak > self._native_peak_bytes
            ):
                self._native_peak_bytes = native_peak
        if not self._active:
            self.telemetry = self._build_telemetry()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self._poll_interval):
            with suppress(Exception):
                # Never interrupt benchmark execution on a transient query error.
                self.sample()

    def _build_telemetry(self) -> dict[str, Any]:
        with self._lock:
            if not self._enabled:
                return unavailable_vram_telemetry("disabled_non_cuda")
            sources: list[str] = []
            candidates: list[int] = []
            if self._peak_used_bytes is not None:
                candidates.append(self._peak_used_bytes)
                if self._mem_info_source:
                    sources.append(self._mem_info_source)
            if self._allocator_peak_bytes is not None:
                candidates.append(self._allocator_peak_bytes)
                if self._allocator_source:
                    sources.append(self._allocator_source)
            if self._native_peak_bytes is not None:
                candidates.append(self._native_peak_bytes)
                sources.append("generativeqc_native")
            if not candidates:
                return unavailable_vram_telemetry("unavailable")
            peak_bytes = max(candidates)
            delta_bytes = (
                max(0, self._peak_used_bytes - self._baseline_used_bytes)
                if self._peak_used_bytes is not None
                and self._baseline_used_bytes is not None
                else None
            )
            return {
                "available": True,
                "peak_vram_bytes": peak_bytes,
                "peak_vram_mib": _bytes_to_mib(peak_bytes),
                "peak_vram_delta_bytes": delta_bytes,
                "peak_vram_delta_mib": _bytes_to_mib(delta_bytes),
                "baseline_vram_bytes": self._baseline_used_bytes,
                "device_total_vram_bytes": self._device_total_bytes,
                "vram_measurement_source": "+".join(dict.fromkeys(sources)),
                "sample_count": self._sample_count,
                "allocator_peak_bytes": self._allocator_peak_bytes,
                "allocator_source": self._allocator_source,
                "native_reported_peak_bytes": self._native_peak_bytes,
            }

    def start(self) -> PeakVramTracker:
        """Capture baseline VRAM and start background peak polling when available."""

        self._active = True
        if not self._enabled:
            self.telemetry = unavailable_vram_telemetry("disabled_non_cuda")
            return self
        if self._synchronize:
            self._sync_fn()
        self.sample()
        if self._sample_count > 0:
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="gqc-vram-poll",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        """Stop background polling, capture a final sample, and finalize telemetry."""

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 5.0 * self._poll_interval))
            self._thread = None
        if self._enabled:
            if self._synchronize:
                self._sync_fn()
            self.sample()
        self._active = False
        self.telemetry = self._build_telemetry()
        return self.telemetry


@contextmanager
def track_peak_vram(
    *,
    enabled: bool = True,
    poll_interval_seconds: float = 0.02,
    synchronize: bool = True,
    cupy_module: Any = None,
    torch_module: Any = None,
    mem_info_fn: Callable[[], tuple[int, int, str] | None] | None = None,
    allocator_fn: Callable[[], tuple[int | None, str | None]] | None = None,
    sync_fn: Callable[[], None] | None = None,
) -> Iterator[PeakVramTracker]:
    """Context manager capturing unified CUDA peak VRAM telemetry.

    Records peak device VRAM via ``cudaMemGetInfo`` (from CuPy, PyTorch, or
    ``libcudart`` via ``ctypes``), allocator peaks when available, and optional
    native GenerativeQC peak diagnostics passed to ``tracker.record_native_result``.
    On CPU-only hosts or when ``enabled=False``, degrades cleanly to structured
    ``None`` values with ``vram_measurement_source`` set to ``"unavailable"`` or
    ``"disabled_non_cuda"``.
    """

    tracker = PeakVramTracker(
        enabled=enabled,
        poll_interval_seconds=poll_interval_seconds,
        synchronize=synchronize,
        cupy_module=cupy_module,
        torch_module=torch_module,
        mem_info_fn=mem_info_fn,
        allocator_fn=allocator_fn,
        sync_fn=sync_fn,
    )
    tracker.start()
    try:
        yield tracker
    finally:
        tracker.stop()
