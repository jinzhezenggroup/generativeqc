"""Manage verified single-architecture CUDA native backends for PyPI installs.

Plain ``pip install generativeqc`` ships a lightweight CPU-only wheel without
``nvidia-*-cu12`` dependencies. Users with an NVIDIA GPU can install the Linux
CUDA user-space runtime providers via ``pip install "generativeqc[cuda]"`` and
pair them with a verified, single-architecture CUDA native backend (for example
``sm_80``, ``sm_90``, or ``sm_120``) instead of downloading a gigabyte-scale
multi-architecture wheel.

Resolution order for ``load_library(device="cuda", device_id=...)`` when
``GENERATIVEQC_LIBRARY`` is not explicitly set:

1. Bundled native library if it already carries CUDA device images (zero
   overhead for full CUDA wheels and local CUDA source builds).
2. Explicit ``GENERATIVEQC_CUDA_BACKEND_DIR`` directory (verified against
   ``backend.json`` when present, or direct ``libgenerativeqc.so``).
3. Installed ``generativeqc.cuda_backends`` Python entry-point plugins.
4. Verified per-user XDG cache
   (``~/.cache/generativeqc/cuda-backends/<version>/<cuda>-<arch>/``).
5. Optional verified multi-mirror auto-fetch from GitHub Releases with
   automatic fastest-mirror racing across direct GitHub Releases and GitHub
   release proxies (``ghfast.top``, ``gh-proxy.com``) or custom
   ``GENERATIVEQC_CUDA_MIRRORS``, disabled when ``GENERATIVEQC_CUDA_AUTO_FETCH=0``.

Every downloaded archive is SHA-256 verified against the backend manifest,
extracted under an exclusive ``fcntl.flock`` lock with strict path-traversal
and symlink rejection, and atomically published into the cache via
``os.replace``.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import struct
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if sys.platform != "win32":
    import fcntl
else:
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

CUDA_LOCAL_VERSION = "cu129"
BACKEND_SCHEMA_VERSION = 1
DEFAULT_BACKEND_VARIANT = "standard"
HESSIAN_SLIM_BACKEND_VARIANT = "hessian-slim"
SUPPORTED_BACKEND_VARIANTS: tuple[str, ...] = (
    DEFAULT_BACKEND_VARIANT,
    HESSIAN_SLIM_BACKEND_VARIANT,
)
SUPPORTED_BACKEND_ARCHES: tuple[str, ...] = ("sm_80", "sm_90", "sm_120")
MANIFEST_FILENAME = "cuda-backends-manifest.json"
BACKEND_METADATA_FILENAME = "backend.json"
ENTRY_POINT_GROUP = "generativeqc.cuda_backends"

_GITHUB_RELEASE_BASE = (
    "https://github.com/jinzhezenggroup/generativeqc/releases/download/v{version}"
)

# GitHub Releases is the single release source of truth for compiled CUDA
# binaries (model hubs such as Hugging Face / ModelScope are reserved for ML
# models). All entries are raced concurrently so users never pick a mirror
# manually; every download is strictly SHA-256 verified against the manifest.
DEFAULT_BACKEND_MIRRORS: tuple[tuple[str, str], ...] = (
    ("github", _GITHUB_RELEASE_BASE),
    ("ghfast", f"https://ghfast.top/{_GITHUB_RELEASE_BASE}"),
    ("gh-proxy", f"https://gh-proxy.com/{_GITHUB_RELEASE_BASE}"),
)

_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR = 75
_CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR = 76
_TRUE_VALUES = frozenset({"1", "on", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "off", "false", "no"})
_ELF_CUDA_CACHE: dict[tuple[str, int, int], bool] = {}
_ELF_DYNAMIC_CACHE: dict[
    tuple[str, int, int], tuple[frozenset[str], tuple[str, ...]]
] = {}
_DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
_PROBE_TIMEOUT_SECONDS = 5.0
_USER_AGENT = "generativeqc-cuda-backend/1"
_REQUIRED_PROVIDER_SONAMES: tuple[str, ...] = (
    "libnvJitLink.so.12",
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcusparse.so.12",
    "libcusolver.so.11",
)


@dataclass(frozen=True)
class CudaDeviceInfo:
    """Descriptor for one visible host NVIDIA GPU."""

    device_id: int
    name: str
    compute_major: int
    compute_minor: int
    total_memory_bytes: int = 0

    @property
    def sm_version(self) -> int:
        """Return integer SM capability code (for example ``120`` for ``sm_120``)."""
        return self.compute_major * 10 + self.compute_minor

    @property
    def arch(self) -> str:
        """Return canonical SM architecture tag (for example ``sm_120``)."""
        return f"sm_{self.compute_major}{self.compute_minor}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize device metadata to a JSON-compatible dictionary."""
        return {
            "device_id": self.device_id,
            "name": self.name,
            "compute_major": self.compute_major,
            "compute_minor": self.compute_minor,
            "arch": self.arch,
            "total_memory_bytes": self.total_memory_bytes,
        }


@dataclass(frozen=True)
class CudaBackendArtifact:
    """One verifiable single-architecture CUDA backend archive in a manifest."""

    arch: str
    filename: str
    sha256: str
    size_bytes: int
    cuda_local_version: str
    abi_version: int
    platform_tag: str
    source_identity: str = ""
    urls: tuple[str, ...] = ()
    variant: str = DEFAULT_BACKEND_VARIANT
    hessian_aot_version: int = 0
    hessian_aot_profile: str = ""

    @property
    def has_hessian_aot(self) -> bool:
        """Return True when this artifact carries linked CUDA Hessian AOT v2."""
        return self.hessian_aot_version == 2

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        default_cuda: str = CUDA_LOCAL_VERSION,
        default_abi: int = 0,
    ) -> CudaBackendArtifact:
        """Parse and validate an artifact entry from a backend manifest."""
        arch = str(payload["arch"]).strip()
        filename = str(payload["filename"]).strip()
        sha256 = str(payload["sha256"]).strip().lower()
        size_bytes = int(payload.get("size_bytes", 0))
        variant = normalize_backend_variant(payload.get("variant"))
        hessian_aot_version = int(payload.get("hessian_aot_version", 0))
        hessian_aot_profile = str(payload.get("hessian_aot_profile", "")).strip()
        if not arch.startswith("sm_"):
            msg = f"Invalid CUDA backend architecture {arch!r}"
            raise ValueError(msg)
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            msg = f"Unsafe CUDA backend filename {filename!r}"
            raise ValueError(msg)
        if len(sha256) != 64 or any(ch not in "0123456789abcdef" for ch in sha256):
            msg = f"Invalid SHA-256 digest {sha256!r} for {filename}"
            raise ValueError(msg)
        raw_urls = payload.get("urls") or ()
        if not isinstance(raw_urls, list | tuple):
            msg = f"Invalid urls list for {filename}"
            raise TypeError(msg)
        urls = tuple(str(item).strip() for item in raw_urls if str(item).strip())
        return cls(
            arch=arch,
            filename=filename,
            sha256=sha256,
            size_bytes=size_bytes,
            cuda_local_version=str(payload.get("cuda_local_version", default_cuda)),
            abi_version=int(payload.get("abi_version", default_abi)),
            platform_tag=str(payload.get("platform", current_platform_tag())),
            source_identity=str(payload.get("source_identity", "")),
            urls=urls,
            variant=variant,
            hessian_aot_version=hessian_aot_version,
            hessian_aot_profile=hessian_aot_profile,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact entry to a JSON-compatible dictionary."""
        return {
            "arch": self.arch,
            "variant": self.variant,
            "hessian_aot_version": self.hessian_aot_version,
            "hessian_aot_profile": self.hessian_aot_profile,
            "filename": self.filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "cuda_local_version": self.cuda_local_version,
            "abi_version": self.abi_version,
            "platform": self.platform_tag,
            "source_identity": self.source_identity,
            "urls": list(self.urls),
        }


@dataclass(frozen=True)
class CudaBackendManifest:
    """Release manifest enumerating verified CUDA backend archives."""

    schema_version: int
    version: str
    cuda_local_version: str
    abi_version: int
    artifacts: tuple[CudaBackendArtifact, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CudaBackendManifest:
        """Parse and validate a ``cuda-backends-manifest.json`` dictionary."""
        schema_version = int(payload.get("schema_version", 0))
        if schema_version != BACKEND_SCHEMA_VERSION:
            msg = (
                f"Unsupported CUDA backend manifest schema_version={schema_version} "
                f"(expected {BACKEND_SCHEMA_VERSION})"
            )
            raise ValueError(msg)
        version = str(payload["version"]).strip()
        cuda_local = str(payload.get("cuda_local_version", CUDA_LOCAL_VERSION)).strip()
        abi_version = int(payload.get("abi_version", 0))
        raw_artifacts = payload.get("artifacts")
        if not isinstance(raw_artifacts, list):
            msg = "CUDA backend manifest is missing an 'artifacts' list"
            raise TypeError(msg)
        artifacts = tuple(
            CudaBackendArtifact.from_dict(
                item, default_cuda=cuda_local, default_abi=abi_version
            )
            for item in raw_artifacts
        )
        return cls(
            schema_version=schema_version,
            version=version,
            cuda_local_version=cuda_local,
            abi_version=abi_version,
            artifacts=artifacts,
        )

    def find(
        self,
        arch: str,
        *,
        platform_tag: str | None = None,
        variant: str = DEFAULT_BACKEND_VARIANT,
    ) -> CudaBackendArtifact | None:
        """Return the matching artifact for ``arch``, platform, and variant, if present."""
        target_platform = platform_tag or current_platform_tag()
        target_variant = normalize_backend_variant(variant)
        for artifact in self.artifacts:
            if (
                artifact.arch == arch
                and artifact.platform_tag == target_platform
                and artifact.variant == target_variant
            ):
                return artifact
        return None

    def available_arches(
        self,
        *,
        platform_tag: str | None = None,
        variant: str = DEFAULT_BACKEND_VARIANT,
    ) -> tuple[str, ...]:
        """Return available SM architectures for the requested platform and variant."""
        target_platform = platform_tag or current_platform_tag()
        target_variant = normalize_backend_variant(variant)
        return tuple(
            artifact.arch
            for artifact in self.artifacts
            if artifact.platform_tag == target_platform
            and artifact.variant == target_variant
        )

    def available_variants(self, *, platform_tag: str | None = None) -> tuple[str, ...]:
        """Return distinct backend variants available for the requested platform."""
        target_platform = platform_tag or current_platform_tag()
        return tuple(
            dict.fromkeys(
                artifact.variant
                for artifact in self.artifacts
                if artifact.platform_tag == target_platform
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "cuda_local_version": self.cuda_local_version,
            "abi_version": self.abi_version,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


@dataclass(frozen=True)
class InstalledCudaBackend:
    """Validated CUDA native backend directory ready for ``ctypes.CDLL``."""

    root: Path
    library_path: Path
    arch: str
    version: str
    cuda_local_version: str
    abi_version: int
    source_identity: str
    origin: str
    files: dict[str, str]
    variant: str = DEFAULT_BACKEND_VARIANT
    hessian_aot_version: int = 0
    hessian_aot_profile: str = ""

    @property
    def has_hessian_aot(self) -> bool:
        """Return True when this backend provides linked CUDA Hessian AOT v2."""
        return self.hessian_aot_version == 2

    def to_dict(self) -> dict[str, Any]:
        """Serialize backend descriptor to a JSON-compatible dictionary."""
        return {
            "root": str(self.root),
            "library_path": str(self.library_path),
            "arch": self.arch,
            "variant": self.variant,
            "hessian_aot_version": self.hessian_aot_version,
            "hessian_aot_profile": self.hessian_aot_profile,
            "has_hessian_aot": self.has_hessian_aot,
            "version": self.version,
            "cuda_local_version": self.cuda_local_version,
            "abi_version": self.abi_version,
            "source_identity": self.source_identity,
            "origin": self.origin,
            "file_count": len(self.files),
        }


@dataclass(frozen=True)
class CudaBackendStatus:
    """Diagnostic summary of CUDA backend availability for the active install."""

    package_version: str
    bundled_library: str | None
    bundled_has_cuda: bool
    cuda_runtime_providers: dict[str, bool]
    detected_devices: tuple[CudaDeviceInfo, ...]
    recommended_arch: str | None
    active_backend: InstalledCudaBackend | None
    cache_root: str
    auto_fetch_enabled: bool
    requested_variant: str | None = None

    @property
    def active_has_hessian_aot(self) -> bool:
        """Return True when the active CUDA backend provides linked CUDA Hessian AOT v2."""
        return self.active_backend is not None and self.active_backend.has_hessian_aot

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic status to a JSON-compatible dictionary."""
        return {
            "package_version": self.package_version,
            "bundled_library": self.bundled_library,
            "bundled_has_cuda": self.bundled_has_cuda,
            "cuda_runtime_providers": dict(self.cuda_runtime_providers),
            "detected_devices": [device.to_dict() for device in self.detected_devices],
            "recommended_arch": self.recommended_arch,
            "requested_variant": self.requested_variant,
            "active_has_hessian_aot": self.active_has_hessian_aot,
            "active_backend": (
                None if self.active_backend is None else self.active_backend.to_dict()
            ),
            "cache_root": self.cache_root,
            "auto_fetch_enabled": self.auto_fetch_enabled,
        }


def normalize_backend_variant(variant: str | None) -> str:
    """Validate and normalize a CUDA backend flavor name."""
    if variant is None:
        return DEFAULT_BACKEND_VARIANT
    normalized = str(variant).strip().lower()
    if not normalized:
        return DEFAULT_BACKEND_VARIANT
    if normalized not in SUPPORTED_BACKEND_VARIANTS:
        known = ", ".join(SUPPORTED_BACKEND_VARIANTS)
        msg = f"Unsupported CUDA backend variant {variant!r} (expected one of: {known})"
        raise ValueError(msg)
    return normalized


def configured_backend_variant() -> str | None:
    """Return the explicitly configured ``GENERATIVEQC_CUDA_BACKEND_VARIANT`` or ``None``."""
    raw = os.environ.get("GENERATIVEQC_CUDA_BACKEND_VARIANT")
    if raw is None or not raw.strip():
        return None
    return normalize_backend_variant(raw)


def current_platform_tag() -> str:
    """Return canonical platform tag used in backend archive names."""
    machine = platform.machine().lower()
    if machine in {"amd64", "x86_64"}:
        arch = "x86_64"
    elif machine in {"arm64", "aarch64"}:
        arch = "aarch64"
    else:
        arch = machine
    system = "linux" if sys.platform.startswith("linux") else sys.platform
    return f"{system}_{arch}"


def base_package_version() -> str:
    """Return the plain ``X.Y.Z`` GenerativeQC package version without local suffix."""
    try:
        raw = importlib.metadata.version("generativeqc")
    except importlib.metadata.PackageNotFoundError:
        from . import __version__

        raw = __version__
    return raw.split("+", 1)[0]


def backend_cache_root() -> Path:
    """Return the root directory for cached single-architecture CUDA backends."""
    if explicit := os.environ.get("GENERATIVEQC_CUDA_CACHE_DIR"):
        return Path(explicit).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = (
        Path(xdg_cache).expanduser()
        if xdg_cache and xdg_cache.strip()
        else Path.home() / ".cache"
    )
    return base / "generativeqc" / "cuda-backends"


def backend_install_dir(
    arch: str,
    *,
    version: str | None = None,
    cuda_local_version: str = CUDA_LOCAL_VERSION,
    variant: str = DEFAULT_BACKEND_VARIANT,
    cache_root: Path | None = None,
) -> Path:
    """Return the deterministic cache directory for one ``(version, cuda, arch, variant)`` backend."""
    root = backend_cache_root() if cache_root is None else Path(cache_root).expanduser()
    resolved_version = base_package_version() if version is None else version
    resolved_variant = normalize_backend_variant(variant)
    leaf = (
        f"{cuda_local_version}-{arch}"
        if resolved_variant == DEFAULT_BACKEND_VARIANT
        else f"{cuda_local_version}-{arch}-{resolved_variant}"
    )
    return root / resolved_version / leaf


def auto_fetch_enabled() -> bool:
    """Return whether runtime CUDA auto-fetch is enabled by environment configuration."""
    raw = os.environ.get("GENERATIVEQC_CUDA_AUTO_FETCH")
    if raw is None or not raw.strip():
        return True
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    return normalized not in _FALSE_VALUES


def configured_mirrors(
    version: str | None = None,
    *,
    mirror_override: str | None = None,
) -> list[tuple[str, str]]:
    """Return ordered ``(name, base_url)`` mirrors formatted for ``version``."""
    resolved_version = base_package_version() if version is None else version
    if mirror_override is not None:
        cleaned = mirror_override.strip()
        if cleaned.startswith(("https://", "http://")):
            return [("custom", cleaned.format(version=resolved_version).rstrip("/"))]
        for name, template in DEFAULT_BACKEND_MIRRORS:
            if name == cleaned:
                return [(name, template.format(version=resolved_version).rstrip("/"))]
        known = ", ".join(name for name, _ in DEFAULT_BACKEND_MIRRORS)
        msg = f"Unknown CUDA backend mirror {mirror_override!r} (expected URL or one of: {known})"
        raise ValueError(msg)

    env_mirrors = os.environ.get("GENERATIVEQC_CUDA_MIRRORS", "").strip()
    if env_mirrors:
        entries: list[tuple[str, str]] = []
        for idx, token in enumerate(env_mirrors.split(",")):
            item = token.strip()
            if not item:
                continue
            if item.startswith(("https://", "http://")):
                entries.append(
                    (f"custom-{idx}", item.format(version=resolved_version).rstrip("/"))
                )
            else:
                matched = next(
                    (
                        (name, template.format(version=resolved_version).rstrip("/"))
                        for name, template in DEFAULT_BACKEND_MIRRORS
                        if name == item
                    ),
                    None,
                )
                if matched is not None:
                    entries.append(matched)
        if entries:
            return entries

    return [
        (name, template.format(version=resolved_version).rstrip("/"))
        for name, template in DEFAULT_BACKEND_MIRRORS
    ]


def elf_has_cuda_device_image(path: Path) -> bool:
    """Inspect ELF64 section headers to detect embedded NVIDIA CUDA fatbins.

    Reads only the ELF header and section header string table without invoking
    ``dlopen`` or initializing a CUDA context, keeping bundled CUDA library
    checks sub-millisecond and side-effect free.
    """
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return False
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _ELF_CUDA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result = False
    try:
        with resolved.open("rb") as handle:
            ident = handle.read(64)
            if len(ident) < 64 or ident[:4] != b"\x7fELF":
                _ELF_CUDA_CACHE[cache_key] = False
                return False
            ei_class = ident[4]
            ei_data = ident[5]
            if ei_class != 2 or ei_data not in {1, 2}:
                _ELF_CUDA_CACHE[cache_key] = False
                return False
            endian = "<" if ei_data == 1 else ">"
            e_shoff = struct.unpack_from(f"{endian}Q", ident, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
                f"{endian}HHH", ident, 58
            )
            if (
                e_shoff == 0
                or e_shnum == 0
                or e_shentsize < 64
                or e_shstrndx >= e_shnum
            ):
                _ELF_CUDA_CACHE[cache_key] = False
                return False
            # Read section header for .shstrtab
            handle.seek(e_shoff + e_shstrndx * e_shentsize)
            shstr_hdr = handle.read(e_shentsize)
            if len(shstr_hdr) < 40:
                _ELF_CUDA_CACHE[cache_key] = False
                return False
            shstr_off, shstr_size = struct.unpack_from(f"{endian}QQ", shstr_hdr, 24)
            if shstr_size == 0 or shstr_size > 16 * 1024 * 1024:
                _ELF_CUDA_CACHE[cache_key] = False
                return False
            handle.seek(shstr_off)
            shstrtab = handle.read(shstr_size)
            result = (
                b".nv_fatbin\x00" in shstrtab
                or b"__nv_relfatbin\x00" in shstrtab
                or b".nvFatBinSegment\x00" in shstrtab
            )
    except OSError:
        result = False

    _ELF_CUDA_CACHE[cache_key] = result
    return result


def elf_dynamic_info(path: Path) -> tuple[frozenset[str], tuple[str, ...]]:
    """Inspect ELF64 ``SHT_DYNAMIC`` entries for ``DT_NEEDED`` and runpaths.

    Reads only section headers, the dynamic section, and its linked string
    table without invoking ``dlopen``. Returns ``(frozenset(), ())`` for
    non-ELF64 or unreadable files.
    """
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return frozenset(), ()
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _ELF_DYNAMIC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    needed: set[str] = set()
    runpaths: list[str] = []
    try:
        with resolved.open("rb") as handle:
            ident = handle.read(64)
            if len(ident) < 64 or ident[:4] != b"\x7fELF":
                _ELF_DYNAMIC_CACHE[cache_key] = (frozenset(), ())
                return frozenset(), ()
            ei_class = ident[4]
            ei_data = ident[5]
            if ei_class != 2 or ei_data not in {1, 2}:
                _ELF_DYNAMIC_CACHE[cache_key] = (frozenset(), ())
                return frozenset(), ()
            endian = "<" if ei_data == 1 else ">"
            e_shoff = struct.unpack_from(f"{endian}Q", ident, 40)[0]
            e_shentsize, e_shnum = struct.unpack_from(f"{endian}HH", ident, 58)
            if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
                _ELF_DYNAMIC_CACHE[cache_key] = (frozenset(), ())
                return frozenset(), ()
            dyn_header: tuple[int, int, int] | None = None
            for index in range(e_shnum):
                handle.seek(e_shoff + index * e_shentsize)
                section = handle.read(e_shentsize)
                if len(section) < 48:
                    break
                sh_type = struct.unpack_from(f"{endian}I", section, 4)[0]
                if sh_type == 6:  # SHT_DYNAMIC
                    sh_offset, sh_size = struct.unpack_from(f"{endian}QQ", section, 24)
                    sh_link = struct.unpack_from(f"{endian}I", section, 40)[0]
                    dyn_header = (sh_offset, sh_size, sh_link)
                    break
            if dyn_header is not None:
                dyn_off, dyn_size, strtab_index = dyn_header
                if 0 < dyn_size <= 4 * 1024 * 1024 and strtab_index < e_shnum:
                    handle.seek(e_shoff + strtab_index * e_shentsize)
                    strtab_hdr = handle.read(e_shentsize)
                    if len(strtab_hdr) >= 40:
                        str_off, str_size = struct.unpack_from(
                            f"{endian}QQ", strtab_hdr, 24
                        )
                        if 0 < str_size <= 16 * 1024 * 1024:
                            handle.seek(str_off)
                            strtab = handle.read(str_size)
                            handle.seek(dyn_off)
                            dyn_bytes = handle.read(dyn_size)
                            for offset in range(0, len(dyn_bytes) - 15, 16):
                                d_tag, d_val = struct.unpack_from(
                                    f"{endian}qQ", dyn_bytes, offset
                                )
                                if d_tag == 0:  # DT_NULL
                                    break
                                if d_tag not in (1, 15, 29):
                                    continue
                                if d_val >= len(strtab):
                                    continue
                                end = strtab.find(b"\x00", d_val)
                                raw = strtab[d_val:] if end == -1 else strtab[d_val:end]
                                value = raw.decode("utf-8", errors="surrogateescape")
                                if d_tag == 1:  # DT_NEEDED
                                    needed.add(value)
                                elif value:  # DT_RPATH (15) / DT_RUNPATH (29)
                                    for entry in value.split(os.pathsep):
                                        if entry:
                                            runpaths.append(entry)
    except OSError:
        needed.clear()
        runpaths.clear()

    result = (frozenset(needed), tuple(dict.fromkeys(runpaths)))
    _ELF_DYNAMIC_CACHE[cache_key] = result
    return result


def probe_library_hessian_aot_version(library_path: Path) -> int:
    """Return the linked CUDA Hessian AOT ABI version (``2`` when linked, else ``0``).

    Verifies CUDA runtime availability before ``dlopen`` so implib-linked
    binaries never crash when ``libcudart.so.12`` is unavailable.
    """
    from . import _cuda_runtime

    try:
        _cuda_runtime.ensure_cuda_runtime_for_library(library_path)
        handle = ctypes.CDLL(str(library_path), mode=os.RTLD_LOCAL)
    except OSError:
        return 0
    query = getattr(handle, "generativeqc_ks_hessian_cuda_version_v2", None)
    if query is None:
        return 0
    query.argtypes = []
    query.restype = ctypes.c_uint32
    try:
        return int(query())
    except OSError:
        return 0


def library_supports_cuda(
    library_or_path: Path | ctypes.CDLL,
    *,
    device_id: int = 0,
) -> bool:
    """Return whether a native library path or loaded ``CDLL`` was built with CUDA."""
    if isinstance(library_or_path, Path):
        return bool(elf_has_cuda_device_image(library_or_path))

    probe = getattr(library_or_path, "generativeqc_cuda_tuning_device", None)
    if probe is None:
        return False
    from . import _native
    from .profiles import DeviceDescriptor

    descriptor = DeviceDescriptor()
    descriptor.struct_size = ctypes.sizeof(descriptor)
    descriptor.abi_version = _native.ABI_VERSION
    probe.argtypes = [ctypes.c_int32, ctypes.POINTER(DeviceDescriptor)]
    probe.restype = ctypes.c_int
    status = int(probe(device_id, ctypes.byref(descriptor)))
    return status != _native.STATUS_NOT_IMPLEMENTED


def _load_host_libcuda() -> ctypes.CDLL | None:
    """Load the host NVIDIA kernel driver ``libcuda.so.1`` without toolkit stubs."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libcuda = ctypes.CDLL("libcuda.so.1", mode=os.RTLD_LOCAL)
    except OSError:
        return None
    name = getattr(libcuda, "_name", "") or ""
    if "/stubs/" in name.replace("\\", "/"):
        return None
    return libcuda


def _detect_devices_via_driver() -> tuple[CudaDeviceInfo, ...]:
    """Query visible NVIDIA GPUs via host ``libcuda.so.1`` honoring ``CUDA_VISIBLE_DEVICES``."""
    libcuda = _load_host_libcuda()
    if libcuda is None:
        return ()
    try:
        cu_init = libcuda.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int
        if cu_init(0) != 0:
            return ()

        cu_device_get_count = libcuda.cuDeviceGetCount
        cu_device_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_device_get_count.restype = ctypes.c_int
        count = ctypes.c_int(0)
        if cu_device_get_count(ctypes.byref(count)) != 0 or count.value <= 0:
            return ()

        cu_device_get = libcuda.cuDeviceGet
        cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu_device_get.restype = ctypes.c_int

        cu_device_get_name = libcuda.cuDeviceGetName
        cu_device_get_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu_device_get_name.restype = ctypes.c_int

        cu_device_get_attribute = libcuda.cuDeviceGetAttribute
        cu_device_get_attribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        cu_device_get_attribute.restype = ctypes.c_int

        cu_total_mem = getattr(libcuda, "cuDeviceTotalMem_v2", None) or getattr(
            libcuda, "cuDeviceTotalMem", None
        )
        if cu_total_mem is not None:
            cu_total_mem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
            cu_total_mem.restype = ctypes.c_int

        devices: list[CudaDeviceInfo] = []
        for ordinal in range(count.value):
            dev = ctypes.c_int(0)
            if cu_device_get(ctypes.byref(dev), ordinal) != 0:
                continue
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            if (
                cu_device_get_attribute(
                    ctypes.byref(major),
                    _CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                    dev.value,
                )
                != 0
                or cu_device_get_attribute(
                    ctypes.byref(minor),
                    _CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                    dev.value,
                )
                != 0
            ):
                continue
            name_buf = ctypes.create_string_buffer(256)
            if cu_device_get_name(name_buf, len(name_buf), dev.value) == 0:
                dev_name = name_buf.value.decode("utf-8", errors="replace").strip()
            else:
                dev_name = f"CUDA Device {ordinal}"
            total_mem = 0
            if cu_total_mem is not None:
                mem_val = ctypes.c_size_t(0)
                if cu_total_mem(ctypes.byref(mem_val), dev.value) == 0:
                    total_mem = int(mem_val.value)
            devices.append(
                CudaDeviceInfo(
                    device_id=ordinal,
                    name=dev_name,
                    compute_major=int(major.value),
                    compute_minor=int(minor.value),
                    total_memory_bytes=total_mem,
                )
            )
        return tuple(devices)
    except (AttributeError, OSError):
        return ()


def _detect_devices_via_cudart() -> tuple[CudaDeviceInfo, ...]:
    """Query visible NVIDIA GPUs via preloaded ``libcudart.so.12`` if available."""
    if not sys.platform.startswith("linux"):
        return ()
    from . import _cuda_runtime

    _cuda_runtime.preload_cuda_runtime_libraries()
    cudart = _cuda_runtime._cuda_runtime_handles.get("libcudart.so.12")
    if cudart is None:
        try:
            cudart = ctypes.CDLL("libcudart.so.12", mode=os.RTLD_LOCAL)
        except OSError:
            return ()
    try:
        get_count = cudart.cudaGetDeviceCount
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        count = ctypes.c_int(0)
        if get_count(ctypes.byref(count)) != 0 or count.value <= 0:
            return ()

        get_attr = cudart.cudaDeviceGetAttribute
        get_attr.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        get_attr.restype = ctypes.c_int
        devices: list[CudaDeviceInfo] = []
        for ordinal in range(count.value):
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            if (
                get_attr(
                    ctypes.byref(major),
                    _CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                    ordinal,
                )
                != 0
                or get_attr(
                    ctypes.byref(minor),
                    _CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                    ordinal,
                )
                != 0
            ):
                continue
            devices.append(
                CudaDeviceInfo(
                    device_id=ordinal,
                    name=f"CUDA Device {ordinal}",
                    compute_major=int(major.value),
                    compute_minor=int(minor.value),
                )
            )
        return tuple(devices)
    except (AttributeError, OSError):
        return ()


def detect_host_cuda_devices() -> tuple[CudaDeviceInfo, ...]:
    """Detect visible host NVIDIA GPUs while honoring ``CUDA_VISIBLE_DEVICES``."""
    # Prefer host libcuda.so.1 because it reports device name and VRAM cleanly
    # and works before nvidia-cuda-runtime-cu12 is installed.
    devices = _detect_devices_via_driver()
    if devices:
        return devices
    return _detect_devices_via_cudart()


def select_backend_arch(
    devices: Sequence[CudaDeviceInfo],
    *,
    available_arches: Sequence[str] = SUPPORTED_BACKEND_ARCHES,
    device_id: int = 0,
) -> str | None:
    """Choose the best matching CUDA backend architecture for ``device_id``.

    Prefers an exact native cubin match (e.g. ``sm_120`` for RTX 5090, ``sm_90``
    for H100/H200, ``sm_80`` for A100), falling back to PTX-compatible ``sm_80``
    for Ampere/Ada GPUs (``sm_86``/``sm_89``) or newer architectures when an
    exact build is not published. Pre-Ampere GPUs (``< sm_80``) return ``None``.
    """
    if not devices:
        return None
    target = next((dev for dev in devices if dev.device_id == device_id), None)
    if target is None:
        if 0 <= device_id < len(devices):
            target = devices[device_id]
        else:
            return None

    sm = target.sm_version
    if sm < 80:
        return None

    available = tuple(available_arches)
    if target.arch in available:
        return target.arch

    if sm >= 120:
        for candidate in ("sm_120", "sm_90", "sm_80"):
            if candidate in available:
                return candidate
    elif sm >= 90:
        for candidate in ("sm_90", "sm_80"):
            if candidate in available:
                return candidate
    else:
        # Ampere / Ada (sm_80, sm_86, sm_87, sm_89): sm_80 ships real + PTX80.
        if "sm_80" in available:
            return "sm_80"

    return None


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` using streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _safe_relative_path(root: Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` inside ``root``, rejecting traversal and symlinks."""
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        msg = f"Unsafe relative backend path: {rel_path!r}"
        raise ValueError(msg)
    # Check every path component prior to resolve(), which dereferences symlinks.
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            msg = f"Symlink entries are forbidden in CUDA backend directories: {rel_path!r}"
            raise ValueError(msg)
    candidate = (root / rel).resolve()
    resolved_root = root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        msg = f"Backend file escapes root directory: {rel_path!r}"
        raise ValueError(msg) from exc
    return candidate


def validate_backend_directory(
    directory: Path,
    *,
    origin: str = "cache",
    expected_version: str | None = None,
    expected_abi: int | None = None,
    require_metadata: bool = True,
) -> InstalledCudaBackend:
    """Validate a CUDA backend directory, verifying ``backend.json`` and SHA-256 sums."""
    resolved_dir = Path(directory).expanduser().resolve()
    if not resolved_dir.is_dir():
        msg = f"CUDA backend directory does not exist: {resolved_dir}"
        raise FileNotFoundError(msg)

    metadata_path = resolved_dir / BACKEND_METADATA_FILENAME
    if not metadata_path.is_file():
        if require_metadata:
            msg = f"Missing {BACKEND_METADATA_FILENAME} in {resolved_dir}"
            raise FileNotFoundError(msg)
        lib_path = resolved_dir / "libgenerativeqc.so"
        if not lib_path.is_file():
            msg = f"Missing libgenerativeqc.so in {resolved_dir}"
            raise FileNotFoundError(msg)
        if not elf_has_cuda_device_image(lib_path):
            msg = f"{lib_path} does not contain embedded CUDA device images"
            raise ValueError(msg)
        hessian_aot_version = probe_library_hessian_aot_version(lib_path)
        return InstalledCudaBackend(
            root=resolved_dir,
            library_path=lib_path,
            arch="unknown",
            version=expected_version or base_package_version(),
            cuda_local_version=CUDA_LOCAL_VERSION,
            abi_version=0 if expected_abi is None else expected_abi,
            source_identity="",
            origin=origin,
            files={"libgenerativeqc.so": _sha256_file(lib_path)},
            variant=DEFAULT_BACKEND_VARIANT,
            hessian_aot_version=hessian_aot_version,
            hessian_aot_profile="",
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema_version = int(metadata.get("schema_version", 0))
    if schema_version != BACKEND_SCHEMA_VERSION:
        msg = (
            f"Unsupported backend metadata schema_version={schema_version} in "
            f"{metadata_path}"
        )
        raise ValueError(msg)

    version = str(metadata["version"]).strip()
    if expected_version is not None and version != expected_version:
        msg = (
            f"CUDA backend version mismatch in {resolved_dir}: "
            f"found {version!r}, expected {expected_version!r}"
        )
        raise ValueError(msg)

    abi_version = int(metadata.get("abi_version", 0))
    if expected_abi is not None and abi_version != expected_abi:
        msg = (
            f"CUDA backend ABI mismatch in {resolved_dir}: "
            f"found {abi_version}, expected {expected_abi}"
        )
        raise ValueError(msg)

    arch = str(metadata["arch"]).strip()
    variant = normalize_backend_variant(metadata.get("variant"))
    hessian_aot_version = int(metadata.get("hessian_aot_version", 0))
    hessian_aot_profile = str(metadata.get("hessian_aot_profile", "")).strip()
    cuda_local = str(metadata.get("cuda_local_version", CUDA_LOCAL_VERSION)).strip()
    source_identity = str(metadata.get("source_identity", "")).strip()
    raw_files = metadata.get("files")
    if not isinstance(raw_files, dict) or "libgenerativeqc.so" not in raw_files:
        msg = f"Invalid 'files' map in {metadata_path}"
        raise ValueError(msg)

    verified_files: dict[str, str] = {}
    for rel_name, expected_digest in raw_files.items():
        digest_str = str(expected_digest).strip().lower()
        file_path = _safe_relative_path(resolved_dir, str(rel_name))
        if not file_path.is_file():
            msg = f"Missing CUDA backend payload file: {file_path}"
            raise FileNotFoundError(msg)
        actual_digest = _sha256_file(file_path)
        if actual_digest != digest_str:
            msg = (
                f"SHA-256 integrity mismatch for {file_path}: "
                f"expected {digest_str}, got {actual_digest}"
            )
            raise ValueError(msg)
        verified_files[str(rel_name)] = actual_digest

    library_path = _safe_relative_path(resolved_dir, "libgenerativeqc.so")
    return InstalledCudaBackend(
        root=resolved_dir,
        library_path=library_path,
        arch=arch,
        version=version,
        cuda_local_version=cuda_local,
        abi_version=abi_version,
        source_identity=source_identity,
        origin=origin,
        files=verified_files,
        variant=variant,
        hessian_aot_version=hessian_aot_version,
        hessian_aot_profile=hessian_aot_profile,
    )


def _validate_http_url(url: str) -> str:
    """Validate that a remote fetch URL uses HTTP or HTTPS."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        msg = f"Unsupported remote CUDA backend URL: {url!r}"
        raise ValueError(msg)
    return url


def _probe_url_latency(url: str, *, timeout: float = _PROBE_TIMEOUT_SECONDS) -> float:
    """Issue a lightweight 1-byte HTTP range probe and return elapsed seconds."""
    _validate_http_url(url)
    # Use a 1-byte GET range request rather than HEAD so signed GitHub S3
    # redirects and release proxies that disallow HEAD still answer cleanly.
    request = urllib.request.Request(  # noqa: S310 -- scheme validated above
        url,
        method="GET",
        headers={"User-Agent": _USER_AGENT, "Range": "bytes=0-0"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        status = getattr(response, "status", 200)
        if status >= 400:
            msg = f"HTTP {status} probing {url}"
            raise OSError(msg)
    return time.monotonic() - started


def select_fastest_mirror(
    urls: Sequence[str],
    *,
    timeout: float = _PROBE_TIMEOUT_SECONDS,
) -> list[str]:
    """Probe candidate mirror URLs concurrently and order reachable ones fastest first."""
    candidates = [url for url in urls if url]
    if len(candidates) <= 1:
        return candidates

    timings: dict[str, float] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(candidates), 4)
    ) as executor:
        future_map = {
            executor.submit(_probe_url_latency, url, timeout=timeout): url
            for url in candidates
        }
        for future in concurrent.futures.as_completed(future_map):
            url = future_map[future]
            try:
                timings[url] = future.result()
            except (OSError, ValueError):
                continue

    if not timings:
        return candidates
    ordered = sorted(timings, key=timings.__getitem__)
    for url in candidates:
        if url not in timings:
            ordered.append(url)
    return ordered


def _download_bytes(
    url: str, *, timeout: float = _DEFAULT_HTTP_TIMEOUT_SECONDS
) -> bytes:
    """Download a small manifest or metadata document over HTTP(S)."""
    _validate_http_url(url)
    request = urllib.request.Request(  # noqa: S310 -- scheme validated above
        url,
        headers={"User-Agent": _USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return bytes(response.read())


def _download_file_verified(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = _DEFAULT_HTTP_TIMEOUT_SECONDS,
) -> str:
    """Stream ``url`` to ``destination`` while computing and verifying SHA-256."""
    _validate_http_url(url)
    request = urllib.request.Request(  # noqa: S310 -- scheme validated above
        url,
        headers={"User-Agent": _USER_AGENT},
    )
    hasher = hashlib.sha256()
    with (
        urllib.request.urlopen(request, timeout=timeout) as response,  # noqa: S310
        destination.open("wb") as output,
    ):
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            output.write(chunk)
    digest = hasher.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        msg = (
            f"Downloaded archive SHA-256 mismatch from {url}: "
            f"expected {expected_sha256.lower()}, got {digest}"
        )
        raise ValueError(msg)
    return digest


def fetch_backend_manifest(
    *,
    manifest_ref: str | Path | None = None,
    version: str | None = None,
    mirror: str | None = None,
    timeout: float = _DEFAULT_HTTP_TIMEOUT_SECONDS,
) -> tuple[CudaBackendManifest, Path | None, list[tuple[str, str]]]:
    """Load a CUDA backend manifest from a local path, explicit URL, or mirrors.

    Returns ``(manifest, local_manifest_dir, resolved_mirrors)``.
    """
    if manifest_ref is None:
        env_manifest = os.environ.get("GENERATIVEQC_CUDA_MANIFEST", "").strip()
        if env_manifest:
            manifest_ref = env_manifest

    mirrors = configured_mirrors(version, mirror_override=mirror)
    if manifest_ref is not None:
        ref_str = str(manifest_ref)
        if ref_str.startswith(("https://", "http://")):
            payload = json.loads(
                _download_bytes(ref_str, timeout=timeout).decode("utf-8")
            )
            base_url = ref_str.rsplit("/", 1)[0]
            return (
                CudaBackendManifest.from_dict(payload),
                None,
                [("manifest", base_url)],
            )
        local_path = Path(ref_str).expanduser().resolve()
        payload = json.loads(local_path.read_text(encoding="utf-8"))
        return CudaBackendManifest.from_dict(payload), local_path.parent, mirrors

    manifest_urls = [f"{base}/{MANIFEST_FILENAME}" for _, base in mirrors]
    ordered_urls = select_fastest_mirror(manifest_urls)
    errors: list[str] = []
    for manifest_url in ordered_urls:
        try:
            payload = json.loads(
                _download_bytes(manifest_url, timeout=timeout).decode("utf-8")
            )
            base_url = manifest_url.rsplit("/", 1)[0]
            prioritized = [("selected", base_url)] + [
                entry for entry in mirrors if entry[1] != base_url
            ]
            return CudaBackendManifest.from_dict(payload), None, prioritized
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{manifest_url}: {exc}")

    detail = "; ".join(errors) if errors else "no mirrors configured"
    msg = f"Failed to fetch {MANIFEST_FILENAME} from all mirrors ({detail})"
    raise RuntimeError(msg)


@contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory file lock for concurrent cache installs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _extract_archive_safely(archive_path: Path, staging_dir: Path) -> None:
    """Extract a ``.tar.gz`` or ``.tar.zst`` archive with strict path/symlink checks."""
    staging_root = staging_dir.resolve()
    name_lower = archive_path.name.lower()
    if name_lower.endswith((".tar.zst", ".tzst")):
        # Use Python 3.14+ tarfile zstd support when available, else zstandard or zstd CLI.
        tar_path = staging_root.parent / f"{archive_path.stem}.decompressed.tar"
        try:
            zstandard = importlib.import_module("zstandard")

            dctx = zstandard.ZstdDecompressor()
            with archive_path.open("rb") as src, tar_path.open("wb") as dst:
                dctx.copy_stream(src, dst)
        except ModuleNotFoundError:
            import subprocess

            zstd_exe = shutil.which("zstd")
            if zstd_exe is None:
                msg = (
                    f"Cannot extract {archive_path.name}: install 'zstandard' or the "
                    "'zstd' CLI, or use a .tar.gz backend archive"
                )
                raise RuntimeError(msg) from None
            subprocess.run(
                [zstd_exe, "-d", "-f", "-q", "-o", str(tar_path), str(archive_path)],
                check=True,
            )
        try:
            _extract_tar_members(tar_path, staging_root)
        finally:
            tar_path.unlink(missing_ok=True)
        return

    _extract_tar_members(archive_path, staging_root)


def _extract_tar_members(tar_path: Path, staging_root: Path) -> None:
    """Extract ordinary files and directories from a tar archive, rejecting unsafe entries."""
    with tarfile.open(tar_path, mode="r:*") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                msg = (
                    f"Archive contains forbidden link or device entry: {member.name!r}"
                )
                raise ValueError(msg)
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                msg = f"Archive entry escapes staging root: {member.name!r}"
                raise ValueError(msg)
            destination = (staging_root / member_path).resolve()
            try:
                destination.relative_to(staging_root)
            except ValueError as exc:
                msg = f"Archive entry escapes staging root: {member.name!r}"
                raise ValueError(msg) from exc
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                destination.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is None:
                    msg = f"Unable to read tar member {member.name!r}"
                    raise ValueError(msg)
                with extracted, destination.open("wb") as output:
                    shutil.copyfileobj(extracted, output)
                if member.mode & 0o111:
                    destination.chmod(0o755)
                else:
                    destination.chmod(0o644)


def _atomic_publish_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically swap ``staging_dir`` into ``target_dir`` on the same filesystem."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists():
        backup_dir = target_dir.parent / f".{target_dir.name}.old.{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def install_cuda_backend(
    *,
    arch: str = "auto",
    version: str | None = None,
    variant: str = DEFAULT_BACKEND_VARIANT,
    manifest: str | Path | None = None,
    url: str | None = None,
    sha256: str | None = None,
    mirror: str | None = None,
    cache_root: Path | None = None,
    force: bool = False,
    device_id: int = 0,
    timeout: float = _DEFAULT_HTTP_TIMEOUT_SECONDS,
) -> InstalledCudaBackend:
    """Install and SHA-256 verify a single-architecture CUDA backend into the local cache."""
    from . import _native

    resolved_version = base_package_version() if version is None else version
    resolved_variant = normalize_backend_variant(variant)
    root = backend_cache_root() if cache_root is None else Path(cache_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)

    artifact: CudaBackendArtifact | None = None
    local_manifest_dir: Path | None = None
    mirrors: list[tuple[str, str]] = []
    resolved_arch = arch

    if url is not None:
        if resolved_arch == "auto":
            detected = detect_host_cuda_devices()
            chosen = select_backend_arch(detected, device_id=device_id)
            if chosen is None:
                msg = (
                    "Unable to auto-detect a supported NVIDIA GPU (sm_80+) for --url "
                    "install; pass --arch explicitly (e.g. --arch sm_120)"
                )
                raise RuntimeError(msg)
            resolved_arch = chosen
        expected_sha = None if sha256 is None else sha256.strip().lower()
        target_dir = backend_install_dir(
            resolved_arch,
            version=resolved_version,
            cuda_local_version=CUDA_LOCAL_VERSION,
            variant=resolved_variant,
            cache_root=root,
        )
        candidate_sources: list[str | Path] = [url]
    else:
        loaded_manifest, local_manifest_dir, mirrors = fetch_backend_manifest(
            manifest_ref=manifest,
            version=resolved_version,
            mirror=mirror,
            timeout=timeout,
        )
        available = loaded_manifest.available_arches(variant=resolved_variant)
        if resolved_arch == "auto":
            detected = detect_host_cuda_devices()
            chosen = select_backend_arch(
                detected, available_arches=available, device_id=device_id
            )
            if chosen is None:
                detected_summary = (
                    ", ".join(f"{dev.name} ({dev.arch})" for dev in detected)
                    or "no visible NVIDIA GPUs"
                )
                msg = (
                    f"No compatible CUDA backend architecture in manifest for "
                    f"variant={resolved_variant!r} "
                    f"(available={list(available)}, detected={detected_summary}). "
                    "GenerativeQC CUDA backends require Ampere (sm_80) or newer."
                )
                raise RuntimeError(msg)
            resolved_arch = chosen
        artifact = loaded_manifest.find(resolved_arch, variant=resolved_variant)
        if artifact is None:
            msg = (
                f"CUDA backend manifest for v{loaded_manifest.version} does not "
                f"provide {resolved_arch} (variant={resolved_variant!r}) for "
                f"{current_platform_tag()} (available: {list(available)})"
            )
            raise ValueError(msg)
        if artifact.abi_version != _native.ABI_VERSION:
            msg = (
                f"CUDA backend ABI version mismatch: manifest provides "
                f"{artifact.abi_version}, runtime requires {_native.ABI_VERSION}"
            )
            raise ValueError(msg)
        if (
            resolved_variant == HESSIAN_SLIM_BACKEND_VARIANT
            and not artifact.has_hessian_aot
        ):
            msg = (
                f"CUDA backend manifest entry {artifact.filename} for "
                f"variant={resolved_variant!r} does not advertise linked CUDA Hessian AOT v2"
            )
            raise ValueError(msg)
        if version is None:
            resolved_version = loaded_manifest.version
        expected_sha = artifact.sha256
        target_dir = backend_install_dir(
            artifact.arch,
            version=loaded_manifest.version,
            cuda_local_version=artifact.cuda_local_version,
            variant=resolved_variant,
            cache_root=root,
        )
        candidate_sources = []
        if local_manifest_dir is not None:
            local_archive = local_manifest_dir / artifact.filename
            if local_archive.is_file():
                candidate_sources.append(local_archive)
        remote_urls = list(artifact.urls)
        for _, mirror_base in mirrors:
            candidate_url = f"{mirror_base}/{artifact.filename}"
            if candidate_url not in remote_urls:
                remote_urls.append(candidate_url)
        if len(remote_urls) > 1:
            remote_urls = select_fastest_mirror(remote_urls)
        candidate_sources.extend(remote_urls)

    lock_path = target_dir.parent / f".{target_dir.name}.lock"
    with _exclusive_lock(lock_path):
        if not force and target_dir.is_dir():
            try:
                existing = validate_backend_directory(
                    target_dir,
                    origin="cache",
                    expected_version=resolved_version,
                    expected_abi=_native.ABI_VERSION,
                )
                if (
                    resolved_variant != HESSIAN_SLIM_BACKEND_VARIANT
                    or existing.has_hessian_aot
                ):
                    return existing
            except (OSError, ValueError):
                pass

        with tempfile.TemporaryDirectory(
            prefix=f".staging-{target_dir.name}-", dir=target_dir.parent
        ) as temp_name:
            temp_root = Path(temp_name)
            archive_name = (
                artifact.filename
                if artifact is not None
                else Path(urllib.parse.urlparse(str(candidate_sources[0])).path).name
                or "backend.tar.gz"
            )
            archive_path = temp_root / archive_name
            errors: list[str] = []
            downloaded = False
            for source in candidate_sources:
                if isinstance(source, Path):
                    actual = _sha256_file(source)
                    if expected_sha is not None and actual != expected_sha:
                        errors.append(
                            f"{source}: SHA-256 mismatch (expected {expected_sha}, got {actual})"
                        )
                        continue
                    shutil.copy2(source, archive_path)
                    downloaded = True
                    break
                if not str(source).startswith(("http://", "https://")):
                    local_candidate = Path(str(source)).expanduser().resolve()
                    if local_candidate.is_file():
                        actual = _sha256_file(local_candidate)
                        if expected_sha is not None and actual != expected_sha:
                            errors.append(
                                f"{local_candidate}: SHA-256 mismatch "
                                f"(expected {expected_sha}, got {actual})"
                            )
                            continue
                        shutil.copy2(local_candidate, archive_path)
                        downloaded = True
                        break
                try:
                    _download_file_verified(
                        str(source),
                        archive_path,
                        expected_sha256=expected_sha,
                        timeout=timeout,
                    )
                    downloaded = True
                    break
                except (OSError, ValueError) as exc:
                    archive_path.unlink(missing_ok=True)
                    errors.append(f"{source}: {exc}")

            if not downloaded:
                detail = "; ".join(errors) if errors else "no download sources"
                msg = (
                    f"Failed to fetch verified CUDA backend for {resolved_arch} "
                    f"(variant={resolved_variant}): {detail}"
                )
                raise RuntimeError(msg)

            payload_dir = temp_root / "payload"
            payload_dir.mkdir(parents=True, exist_ok=True)
            _extract_archive_safely(archive_path, payload_dir)
            # Validate integrity before atomic swap into cache.
            staged_backend = validate_backend_directory(
                payload_dir,
                origin="cache",
                expected_version=resolved_version if artifact is not None else None,
                expected_abi=_native.ABI_VERSION,
                require_metadata=True,
            )
            if (
                resolved_variant == HESSIAN_SLIM_BACKEND_VARIANT
                and not staged_backend.has_hessian_aot
            ):
                msg = (
                    f"Downloaded archive {archive_name} does not provide linked "
                    f"CUDA Hessian AOT v2 required for variant={resolved_variant!r}"
                )
                raise ValueError(msg)
            _atomic_publish_directory(payload_dir, target_dir)

        return validate_backend_directory(
            target_dir,
            origin="cache",
            expected_version=resolved_version if artifact is not None else None,
            expected_abi=_native.ABI_VERSION,
            require_metadata=True,
        )


def _parse_sm_arch(arch: str) -> int | None:
    """Parse ``sm_<NN>`` into an integer SM version, or ``None`` if unrecognized."""
    if not arch.startswith("sm_"):
        return None
    suffix = arch[3:]
    return int(suffix) if suffix.isdigit() else None


def _compatible_arches(preferred_arch: str | None) -> tuple[str, ...]:
    """Return supported CUDA architectures executable on ``preferred_arch``.

    CUDA cubins/PTX are forward-compatible (``arch_sm <= target_sm``) but never
    backward-compatible (``arch_sm > target_sm``), so higher-SM backends must
    never be selected for a lower-SM GPU.
    """
    if preferred_arch is None:
        return SUPPORTED_BACKEND_ARCHES
    pref_sm = _parse_sm_arch(preferred_arch)
    if pref_sm is None:
        return (preferred_arch,)
    arches: list[str] = [preferred_arch]
    for arch in reversed(SUPPORTED_BACKEND_ARCHES):
        arch_sm = _parse_sm_arch(arch)
        if arch != preferred_arch and arch_sm is not None and arch_sm <= pref_sm:
            arches.append(arch)
    return tuple(arches)


def _discover_entry_point_backends(
    *,
    expected_version: str,
    expected_abi: int,
    preferred_arch: str | None,
    variant: str | None = None,
) -> InstalledCudaBackend | None:
    """Resolve a validated CUDA backend from installed ``generativeqc.cuda_backends`` entry points."""
    try:
        entries = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    except (OSError, RuntimeError, ValueError, TypeError):
        return None
    requested_variant = None if variant is None else normalize_backend_variant(variant)
    pref_sm = None if preferred_arch is None else _parse_sm_arch(preferred_arch)
    candidates: list[InstalledCudaBackend] = []
    for ep in entries:
        try:
            provider = ep.load()
            directory = provider() if callable(provider) else provider
            backend = validate_backend_directory(
                Path(directory),
                origin="entry_point",
                expected_version=expected_version,
                expected_abi=expected_abi,
                require_metadata=False,
            )
        except (OSError, RuntimeError, ValueError, TypeError, ImportError):
            backend = None
        if backend is None:
            continue
        if preferred_arch is not None and backend.arch != preferred_arch:
            cand_sm = _parse_sm_arch(backend.arch)
            if pref_sm is None or cand_sm is None or cand_sm > pref_sm:
                continue
        if requested_variant == HESSIAN_SLIM_BACKEND_VARIANT:
            if not backend.has_hessian_aot:
                continue
        elif requested_variant is not None and backend.variant != requested_variant:
            continue
        candidates.append(backend)

    if not candidates:
        return None

    def _rank(item: InstalledCudaBackend) -> tuple[int, int, int]:
        arch_match = 0 if (preferred_arch is None or item.arch == preferred_arch) else 1
        cand_sm = _parse_sm_arch(item.arch) or 0
        hessian_pref = 0 if (requested_variant is None and item.has_hessian_aot) else 1
        return (arch_match, -cand_sm, hessian_pref)

    candidates.sort(key=_rank)
    return candidates[0]


def _discover_cached_backend(
    *,
    expected_version: str,
    expected_abi: int,
    preferred_arch: str | None,
    variant: str | None = None,
    cache_root: Path | None = None,
) -> InstalledCudaBackend | None:
    """Locate an already-installed and SHA-256-verified cached CUDA backend.

    When ``variant`` is ``None``, automatically prefers an already-installed
    verified ``hessian-slim`` backend for the matching architecture before
    falling back to ``standard``.
    """
    root = backend_cache_root() if cache_root is None else Path(cache_root).expanduser()
    arches_to_check = _compatible_arches(preferred_arch)

    variants_to_check: tuple[str, ...] = (
        (normalize_backend_variant(variant),)
        if variant is not None
        else (HESSIAN_SLIM_BACKEND_VARIANT, DEFAULT_BACKEND_VARIANT)
    )

    for arch in arches_to_check:
        for candidate_variant in variants_to_check:
            candidate_dir = backend_install_dir(
                arch,
                version=expected_version,
                cuda_local_version=CUDA_LOCAL_VERSION,
                variant=candidate_variant,
                cache_root=root,
            )
            if not candidate_dir.is_dir():
                continue
            try:
                installed = validate_backend_directory(
                    candidate_dir,
                    origin="cache",
                    expected_version=expected_version,
                    expected_abi=expected_abi,
                    require_metadata=True,
                )
            except (OSError, ValueError):
                continue
            if (
                candidate_variant == HESSIAN_SLIM_BACKEND_VARIANT
                and not installed.has_hessian_aot
            ):
                continue
            return installed
    return None


def resolve_cuda_library_path(
    bundled_library: Path | None,
    *,
    device_id: int = 0,
    allow_auto_fetch: bool | None = None,
    variant: str | None = None,
) -> Path | None:
    """Resolve the CUDA-capable ``libgenerativeqc.so`` path for ``device="cuda"``.

    Returns ``None`` if ``bundled_library`` already satisfies the requested
    CUDA backend (zero overhead on CUDA wheels and local CUDA builds unless
    ``GENERATIVEQC_CUDA_BACKEND_VARIANT=hessian-slim`` is requested on a
    bundled library lacking linked CUDA Hessian AOT v2). Otherwise resolves
    across explicit ``GENERATIVEQC_CUDA_BACKEND_DIR``, entry-point plugins,
    verified XDG cache (preferring an already-installed ``hessian-slim``
    backend when no variant is forced), and optional verified auto-fetch.
    """
    from . import _native

    if not sys.platform.startswith("linux"):
        return None
    requested_variant = (
        configured_backend_variant()
        if variant is None
        else normalize_backend_variant(variant)
    )
    if bundled_library is not None and elf_has_cuda_device_image(bundled_library):
        if requested_variant != HESSIAN_SLIM_BACKEND_VARIANT:
            return None
        if probe_library_hessian_aot_version(bundled_library) == 2:
            return None

    expected_version = base_package_version()
    expected_abi = _native.ABI_VERSION

    # Tier 3a: Explicit backend directory override.
    if env_dir := os.environ.get("GENERATIVEQC_CUDA_BACKEND_DIR", "").strip():
        backend = validate_backend_directory(
            Path(env_dir),
            origin="env_dir",
            expected_version=None,
            expected_abi=expected_abi,
            require_metadata=False,
        )
        return backend.library_path

    devices = detect_host_cuda_devices()
    preferred_arch = select_backend_arch(devices, device_id=device_id)

    # Tier 3b: Installed Python entry-point plugin (e.g. generativeqc-cuda-sm120).
    plugin_backend = _discover_entry_point_backends(
        expected_version=expected_version,
        expected_abi=expected_abi,
        preferred_arch=preferred_arch,
        variant=requested_variant,
    )
    if plugin_backend is not None:
        return plugin_backend.library_path

    # Tier 4: Verified local XDG cache.
    cached_backend = _discover_cached_backend(
        expected_version=expected_version,
        expected_abi=expected_abi,
        preferred_arch=preferred_arch,
        variant=requested_variant,
    )
    if cached_backend is not None:
        return cached_backend.library_path

    # Tier 5: Optional verified multi-mirror auto-fetch.
    fetch_variant = requested_variant or DEFAULT_BACKEND_VARIANT
    should_fetch = (
        auto_fetch_enabled() if allow_auto_fetch is None else allow_auto_fetch
    )
    if should_fetch and preferred_arch is not None:
        installed = install_cuda_backend(
            arch=preferred_arch,
            version=expected_version,
            variant=fetch_variant,
            device_id=device_id,
        )
        return installed.library_path

    if not devices:
        msg = (
            "CUDA execution requested on a CPU-only GenerativeQC installation, and "
            "no visible NVIDIA GPU was detected. Verify your NVIDIA driver and "
            "CUDA_VISIBLE_DEVICES, or pass device='cpu'."
        )
        raise RuntimeError(msg)

    if preferred_arch is None:
        detected_summary = ", ".join(f"{dev.name} ({dev.arch})" for dev in devices)
        msg = (
            f"Detected NVIDIA GPU(s) [{detected_summary}] are below GenerativeQC's "
            "Ampere (sm_80) minimum CUDA architecture requirement."
        )
        raise RuntimeError(msg)

    variant_flag = (
        f" --variant {fetch_variant}"
        if fetch_variant != DEFAULT_BACKEND_VARIANT
        else ""
    )
    msg = (
        f"No cached CUDA backend for {preferred_arch} (variant={fetch_variant}, "
        "auto-fetch is disabled via GENERATIVEQC_CUDA_AUTO_FETCH=0). "
        f"Install one with `generativeqc-cuda install --arch {preferred_arch}{variant_flag}` "
        "or set GENERATIVEQC_CUDA_BACKEND_DIR."
    )
    raise RuntimeError(msg)


def clear_cuda_backend_cache(
    *,
    version: str | None = None,
    cache_root: Path | None = None,
) -> list[Path]:
    """Remove cached CUDA backend directories and return the removed paths."""
    root = backend_cache_root() if cache_root is None else Path(cache_root).expanduser()
    removed: list[Path] = []
    if not root.exists():
        return removed
    if version is not None:
        target = root / version
        if target.exists():
            shutil.rmtree(target)
            removed.append(target)
        return removed
    for child in sorted(root.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
        removed.append(child)
    return removed


def backend_status(*, device_id: int = 0) -> CudaBackendStatus:
    """Inspect bundled library, NVIDIA runtime providers, visible GPUs, and cached backends."""
    from . import _cuda_runtime, _native

    _cuda_runtime.preload_cuda_runtime_libraries()
    providers = {
        soname: soname in _cuda_runtime._cuda_runtime_handles
        for soname in _REQUIRED_PROVIDER_SONAMES
    }

    bundled: Path | None = None
    for candidate in _native._candidate_paths():
        if candidate.exists():
            bundled = candidate.resolve()
            break
    bundled_has_cuda = bundled is not None and elf_has_cuda_device_image(bundled)

    devices = detect_host_cuda_devices()
    recommended_arch = select_backend_arch(devices, device_id=device_id)
    expected_version = base_package_version()
    requested_variant = configured_backend_variant()
    active: InstalledCudaBackend | None = None

    bundled_hessian_version = (
        probe_library_hessian_aot_version(bundled)
        if bundled is not None and bundled_has_cuda
        else 0
    )
    bundled_satisfies_request = (
        bundled is not None
        and bundled_has_cuda
        and (
            requested_variant != HESSIAN_SLIM_BACKEND_VARIANT
            or bundled_hessian_version == 2
        )
    )

    if bundled is not None and bundled_satisfies_request:
        active = InstalledCudaBackend(
            root=bundled.parent,
            library_path=bundled,
            arch=recommended_arch or "bundled",
            version=expected_version,
            cuda_local_version=CUDA_LOCAL_VERSION,
            abi_version=_native.ABI_VERSION,
            source_identity="",
            origin="bundled",
            files={bundled.name: _sha256_file(bundled)},
            variant=DEFAULT_BACKEND_VARIANT,
            hessian_aot_version=bundled_hessian_version,
            hessian_aot_profile="",
        )
    else:
        if env_dir := os.environ.get("GENERATIVEQC_CUDA_BACKEND_DIR", "").strip():
            try:
                active = validate_backend_directory(
                    Path(env_dir),
                    origin="env_dir",
                    expected_version=None,
                    expected_abi=_native.ABI_VERSION,
                    require_metadata=False,
                )
            except (OSError, ValueError):
                active = None
        if active is None:
            active = _discover_entry_point_backends(
                expected_version=expected_version,
                expected_abi=_native.ABI_VERSION,
                preferred_arch=recommended_arch,
                variant=requested_variant,
            )
        if active is None:
            active = _discover_cached_backend(
                expected_version=expected_version,
                expected_abi=_native.ABI_VERSION,
                preferred_arch=recommended_arch,
                variant=requested_variant,
            )

    return CudaBackendStatus(
        package_version=expected_version,
        bundled_library=None if bundled is None else str(bundled),
        bundled_has_cuda=bundled_has_cuda,
        cuda_runtime_providers=providers,
        detected_devices=devices,
        recommended_arch=recommended_arch,
        active_backend=active,
        cache_root=str(backend_cache_root()),
        auto_fetch_enabled=auto_fetch_enabled(),
        requested_variant=requested_variant,
    )
