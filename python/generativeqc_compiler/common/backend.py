"""Backend contracts shared by lowering, tuning, and validation.

The mathematical integral representation deliberately does not import this
module.  Backends consume that representation and add their own target and
schedule records at the lowering boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class TargetInfo:
    """Backend-neutral execution limits used for schedule-shape validation.

    Portable runtimes may not expose a subgroup width or residency limit.
    ``None`` keeps those unknown instead of importing CUDA's warp/SM limits.
    Scalar schedules can still execute; subgroup schedules require a known width.
    """

    backend: str
    architecture: str
    subgroup_size: int | None
    maximum_workgroup_threads: int
    maximum_resident_workgroups: int | None

    def __post_init__(self) -> None:
        if not self.backend:
            raise ValueError("target backend must be named")
        if not self.architecture:
            raise ValueError("target architecture must be named")
        if (
            type(self.maximum_workgroup_threads) is not int
            or self.maximum_workgroup_threads < 1
        ):
            raise ValueError("target workgroup limit must be positive")
        if self.subgroup_size is not None and (
            type(self.subgroup_size) is not int or self.subgroup_size < 1
        ):
            raise ValueError("target subgroup size must be positive when known")
        if (
            self.subgroup_size is not None
            and self.maximum_workgroup_threads < self.subgroup_size
        ):
            raise ValueError("workgroup limit must contain one subgroup")
        if self.maximum_resident_workgroups is not None and (
            type(self.maximum_resident_workgroups) is not int
            or self.maximum_resident_workgroups < 1
        ):
            raise ValueError("resident workgroup limit must be positive when known")


@dataclass(frozen=True, slots=True)
class TargetScheduleShape:
    """Minimal schedule geometry that any accelerator backend can validate."""

    workgroup_threads: int
    subgroup_size: int | None

    def validate_for(self, target: TargetInfo) -> None:
        """Reject geometry that cannot execute on ``target``."""

        if self.subgroup_size is not None and (
            type(self.subgroup_size) is not int or self.subgroup_size < 1
        ):
            raise ValueError("schedule subgroup size must be positive when requested")
        if (
            self.subgroup_size is not None
            and self.subgroup_size != target.subgroup_size
        ):
            raise ValueError(
                f"schedule subgroup size {self.subgroup_size} does not match "
                f"target subgroup size {target.subgroup_size}"
            )
        if (
            type(self.workgroup_threads) is not int
            or not 1 <= self.workgroup_threads <= target.maximum_workgroup_threads
        ):
            raise ValueError("schedule workgroup exceeds the target thread limit")
        if (
            self.subgroup_size is not None
            and self.workgroup_threads % self.subgroup_size != 0
        ):
            raise ValueError("schedule workgroup must contain complete subgroups")


@runtime_checkable
class SourceEmitter(Protocol):
    """Lower a backend-specific kernel representation to source text."""

    def emit(self, kernel: object) -> str: ...


@runtime_checkable
class CompilerAdapter(Protocol):
    """Compile and link source without exposing a vendor CLI to the pipeline."""

    def compile(self, source: str, target: TargetInfo) -> object: ...


@runtime_checkable
class ResourceParser(Protocol):
    """Convert compiler diagnostics into backend-independent resource data."""

    def parse(self, diagnostics: str) -> object: ...


@runtime_checkable
class DeviceProbe(Protocol):
    """Query the device assigned to a benchmark execution environment."""

    def probe(self) -> TargetInfo: ...


@runtime_checkable
class BenchmarkExecutor(Protocol):
    """Execute one compiled benchmark artifact on its selected target."""

    def run(self, artifact: object, target: TargetInfo) -> object: ...


@runtime_checkable
class RegistryEmitter(Protocol):
    """Emit production dispatch metadata for one or more backend profiles."""

    def emit_registry(self, profiles: object) -> str: ...


@dataclass(frozen=True, slots=True)
class HipTargetInfo:
    """AMD ROCm/HIP accelerator capability contract for multi-backend lowering."""

    architecture: str
    wavefront_size: int = 64
    maximum_workgroup_threads: int = 1024
    maximum_workgroups_per_cu: int = 32
    lds_bytes: int = 65536
    cu_count: int | None = None
    matrix_core_fp64: bool = True
    interconnect: str = "xgmi"
    memory_bandwidth_gb_s: float | None = None

    def __post_init__(self) -> None:
        if not self.architecture or not self.architecture.startswith("gfx"):
            raise ValueError(
                f"HIP architecture must use canonical gfxXXXX notation, got {self.architecture!r}"
            )
        if type(self.wavefront_size) is not int or self.wavefront_size not in (32, 64):
            raise ValueError("HIP wavefront_size must be 32 or 64")
        if (
            type(self.maximum_workgroup_threads) is not int
            or self.maximum_workgroup_threads < self.wavefront_size
        ):
            raise ValueError("HIP workgroup limit must contain at least one wavefront")
        if (
            type(self.maximum_workgroups_per_cu) is not int
            or self.maximum_workgroups_per_cu < 1
        ):
            raise ValueError("HIP maximum_workgroups_per_cu must be positive")
        if type(self.lds_bytes) is not int or self.lds_bytes < 1:
            raise ValueError("HIP lds_bytes must be positive")
        if self.cu_count is not None and (
            type(self.cu_count) is not int or self.cu_count < 1
        ):
            raise ValueError("HIP cu_count must be positive when known")
        if type(self.matrix_core_fp64) is not bool:
            raise TypeError("HIP matrix_core_fp64 must be a bool")

    @property
    def target_info(self) -> TargetInfo:
        """Return the backend-neutral schedule-validation view."""
        return TargetInfo(
            backend="hip",
            architecture=self.architecture,
            subgroup_size=self.wavefront_size,
            maximum_workgroup_threads=self.maximum_workgroup_threads,
            maximum_resident_workgroups=self.maximum_workgroups_per_cu,
        )


@dataclass(frozen=True, slots=True)
class MetalTargetInfo:
    """Apple Metal GPU capability contract for multi-backend lowering.

    Apple Silicon GPUs lack native hardware IEEE-754 FP64 ALUs; ``supports_native_fp64``
    is explicitly ``False`` so strict-FP64 scientific lowering fails closed or
    routes to validated host/emulation policies instead of silently downcasting.
    """

    architecture: str
    simd_width: int = 32
    maximum_threadgroup_threads: int = 1024
    threadgroup_memory_bytes: int = 32768
    gpu_core_count: int | None = None
    supports_native_fp64: bool = False
    memory_bandwidth_gb_s: float | None = None

    def __post_init__(self) -> None:
        if not self.architecture:
            raise ValueError("Metal architecture name is required")
        if type(self.simd_width) is not int or self.simd_width < 1:
            raise ValueError("Metal simd_width must be positive")
        if (
            type(self.maximum_threadgroup_threads) is not int
            or self.maximum_threadgroup_threads < self.simd_width
        ):
            raise ValueError("Metal threadgroup limit must contain one SIMD group")
        if (
            type(self.threadgroup_memory_bytes) is not int
            or self.threadgroup_memory_bytes < 1
        ):
            raise ValueError("Metal threadgroup_memory_bytes must be positive")
        if self.gpu_core_count is not None and (
            type(self.gpu_core_count) is not int or self.gpu_core_count < 1
        ):
            raise ValueError("Metal gpu_core_count must be positive when known")
        if type(self.supports_native_fp64) is not bool:
            raise TypeError("Metal supports_native_fp64 must be a bool")

    @property
    def target_info(self) -> TargetInfo:
        """Return the backend-neutral schedule-validation view."""
        return TargetInfo(
            backend="metal",
            architecture=self.architecture,
            subgroup_size=self.simd_width,
            maximum_workgroup_threads=self.maximum_threadgroup_threads,
            maximum_resident_workgroups=None,
        )


MI250X_HIP_TARGET = HipTargetInfo(
    architecture="gfx90a",
    wavefront_size=64,
    maximum_workgroup_threads=1024,
    maximum_workgroups_per_cu=32,
    lds_bytes=65536,
    cu_count=110,
    matrix_core_fp64=True,
    interconnect="xgmi",
    memory_bandwidth_gb_s=1638.4,
)

MI300X_HIP_TARGET = HipTargetInfo(
    architecture="gfx942",
    wavefront_size=64,
    maximum_workgroup_threads=1024,
    maximum_workgroups_per_cu=32,
    lds_bytes=65536,
    cu_count=304,
    matrix_core_fp64=True,
    interconnect="xgmi",
    memory_bandwidth_gb_s=5300.0,
)

APPLE_M3_METAL_TARGET = MetalTargetInfo(
    architecture="apple9-m3",
    simd_width=32,
    maximum_threadgroup_threads=1024,
    threadgroup_memory_bytes=32768,
    supports_native_fp64=False,
)

APPLE_M4_METAL_TARGET = MetalTargetInfo(
    architecture="apple9-m4",
    simd_width=32,
    maximum_threadgroup_threads=1024,
    threadgroup_memory_bytes=32768,
    supports_native_fp64=False,
)
