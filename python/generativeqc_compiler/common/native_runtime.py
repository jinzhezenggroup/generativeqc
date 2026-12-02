"""Shared compiled-runtime artifact caching; process control stays in cuda_adapter."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import typing
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_resources import parse_resources
from generativeqc_compiler.common.cuda_runtime import CudaArtifact
from generativeqc_compiler.common.provenance import (
    atomic_json,
    canonical_hash,
    file_hash,
    toolchain_identity,
)

_CPU_ENV_KEYS = (
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "LIBRARY_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "SOURCE_DATE_EPOCH",
)
_CUDA_ENV_KEYS = (
    "NVCC_CCBIN",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "CPATH",
    "LIBRARY_PATH",
)
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_REPLAY_INDEX_DIR = ".replay-index"


def _target_payload(target: typing.Any) -> dict[str, typing.Any]:
    if is_dataclass(target) and not isinstance(target, type):
        return asdict(target)
    if isinstance(target, typing.Mapping):
        return dict(target)
    raise TypeError("target must be a target dataclass or mapping")


def _headers_payload(
    source: Path, headers: typing.Iterable[typing.Any]
) -> dict[str, str]:
    return {
        os.path.relpath(Path(p).resolve(), source.parent): file_hash(p) for p in headers
    }


def _env_payload(keys: tuple[str, ...]) -> dict[str, str]:
    return {k: os.environ.get(k, "") for k in keys}


def _runtime_semantic_fields(
    backend: str,
    source: Path,
    *,
    target: typing.Any,
    headers: typing.Iterable[typing.Any] = (),
    libraries: typing.Iterable[str] = (),
    options: typing.Any = None,
) -> dict[str, typing.Any]:
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"unsupported runtime backend: {backend!r}")
    cpu = backend == "cpu"
    if options is None:
        resolved_options: tuple[str, ...] = (
            ("-ffp-contract=off",) if cpu else ("--fmad=false",)
        )
    else:
        resolved_options = tuple(options)
    fields: dict[str, typing.Any] = {
        "schema": 2 if cpu else 1,
        "source": file_hash(source),
        "headers": _headers_payload(source, headers),
        "target": _target_payload(target),
        "flags": ["c++17", "O3", "shared", "fPIC", *resolved_options],
        "libraries": list(libraries),
        "environment": _env_payload(_CPU_ENV_KEYS if cpu else _CUDA_ENV_KEYS),
    }
    if cpu:
        fields["backend"] = "cpu"
    return fields


def _bundle_semantic_fields(
    sources: tuple[Path, ...],
    *,
    target: typing.Any,
    headers: tuple[Path, ...] = (),
    libraries: typing.Iterable[str] = (),
    options: typing.Any = None,
) -> dict[str, typing.Any]:
    if options is None:
        resolved_options: tuple[str, ...] = ("-ffp-contract=off",)
    else:
        resolved_options = tuple(options)
    logical_root = Path(os.path.commonpath([p.parent for p in (*sources, *headers)]))
    return {
        "schema": 2,
        "backend": "cpu-bundle",
        "sources": [
            {
                "name": source.relative_to(logical_root).as_posix(),
                "sha256": file_hash(source),
            }
            for source in sources
        ],
        "headers": [
            {
                "name": header.relative_to(logical_root).as_posix(),
                "sha256": file_hash(header),
            }
            for header in headers
        ],
        "target": _target_payload(target),
        "flags": ["c++17", "O3", "shared", "fPIC", *resolved_options],
        "libraries": list(libraries),
        "environment": _env_payload(_CPU_ENV_KEYS),
    }


def _cuda_object_semantic_fields(
    source: Path,
    *,
    target: typing.Any,
    headers: typing.Iterable[typing.Any] = (),
    options: typing.Iterable[str] = (),
) -> dict[str, typing.Any]:
    return {
        "schema": "generativeqc.cuda.object/1",
        "source": file_hash(source),
        "headers": _headers_payload(source, headers),
        "target": _target_payload(target),
        "flags": [
            "c++17",
            "O3",
            "relocatable-device-code",
            "fPIC",
            *tuple(options),
        ],
        "environment": _env_payload(_CUDA_ENV_KEYS),
    }


def _cuda_link_semantic_fields(
    objects: tuple[CudaObjectArtifact, ...],
    *,
    target: typing.Any,
    libraries: typing.Iterable[str] = (),
    options: typing.Iterable[str] = (),
) -> dict[str, typing.Any]:
    return {
        "schema": "generativeqc.cuda.link/1",
        "objects": [
            {
                "key": item.metadata.get("key"),
                "binary_sha256": item.metadata.get("binary_sha256"),
            }
            for item in objects
        ],
        "target": _target_payload(target),
        "flags": [
            "c++17",
            "O3",
            "shared",
            "relocatable-device-code",
            "fPIC",
            *tuple(options),
        ],
        "libraries": list(libraries),
        "environment": _env_payload(_CUDA_ENV_KEYS),
    }


def _record_replay_index(
    cache: Path,
    semantic_fields: dict[str, typing.Any],
    artifact_key: str,
) -> None:
    """Publish a semantic-key -> artifact-key index for toolchain-free replay.

    Replay lookup still verifies the full artifact identity and binary SHA-256
    fail-closed; this index only avoids probing local compiler binaries to find
    an already-cached artifact directory. Read-only cache directories skip index
    updates silently on cache hits.
    """
    semantic_key = canonical_hash(semantic_fields)
    index_path = cache / _REPLAY_INDEX_DIR / f"{semantic_key}.json"
    if index_path.is_file():
        try:
            existing = json.loads(index_path.read_text())
            if existing.get("artifact_key") == artifact_key:
                return
        except (OSError, ValueError):
            pass
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(
            index_path,
            {
                "schema": "generativeqc.native-runtime.replay-index/1",
                "semantic_key": semantic_key,
                "artifact_key": artifact_key,
            },
        )
    except OSError:
        # A read-only shared cache directory must still allow verified hits.
        return


def _resolve_replay_key(
    cache: Path,
    semantic_fields: dict[str, typing.Any],
    expected_key: str | None,
    label: str,
) -> str | None:
    if expected_key is not None:
        if not isinstance(expected_key, str) or not _SHA256_HEX.fullmatch(expected_key):
            raise ValueError(f"{label} replay expected_key must be a 64-hex SHA-256")
        return expected_key
    semantic_key = canonical_hash(semantic_fields)
    index_path = cache / _REPLAY_INDEX_DIR / f"{semantic_key}.json"
    if not index_path.exists():
        return None
    try:
        record = json.loads(index_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label} replay index integrity failure") from exc
    if (
        not isinstance(record, dict)
        or record.get("semantic_key") != semantic_key
        or not isinstance(record.get("artifact_key"), str)
        or not _SHA256_HEX.fullmatch(record["artifact_key"])
    ):
        raise ValueError(f"{label} replay index integrity failure")
    return record["artifact_key"]


def _verify_replay_entry(
    cache: Path,
    artifact_key: str,
    *,
    binary_name: str,
    semantic_fields: dict[str, typing.Any],
    expected_toolchain: typing.Mapping[str, typing.Any] | None,
    toolchain_field: str,
    label: str,
) -> tuple[Path, dict[str, typing.Any]] | None:
    destination = cache / artifact_key
    if not destination.exists():
        return None
    metadata_path = destination / "artifact.json"
    binary_path = destination / binary_name
    if not metadata_path.is_file() or not binary_path.is_file():
        raise ValueError(f"{label} replay cache integrity failure")
    try:
        metadata = json.loads(metadata_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{label} replay cache integrity failure") from exc
    identity = metadata.get("identity") if isinstance(metadata, dict) else None
    if (
        not isinstance(metadata, dict)
        or not isinstance(identity, dict)
        or metadata.get("key") != artifact_key
        or canonical_hash(identity) != artifact_key
    ):
        raise ValueError(f"{label} replay cache integrity failure")
    for field, expected_value in semantic_fields.items():
        if field not in identity or canonical_hash(identity[field]) != canonical_hash(
            expected_value
        ):
            raise ValueError(f"{label} replay semantic identity mismatch on {field!r}")
    if expected_toolchain is not None and (
        toolchain_field not in identity
        or canonical_hash(identity[toolchain_field])
        != canonical_hash(dict(expected_toolchain))
    ):
        raise ValueError(f"{label} replay toolchain identity mismatch")
    if metadata.get("binary_sha256") != file_hash(binary_path):
        raise ValueError(f"{label} replay binary integrity failure")
    return binary_path, metadata


@dataclass(frozen=True, slots=True)
class CudaObjectArtifact:
    """Hash-verified relocatable CUDA object for reuse across runtime wrappers."""

    path: Path
    metadata: dict[str, typing.Any]


def _cuda_host_identity(
    compiler: CudaCompilerAdapter,
) -> tuple[Path, dict[str, typing.Any]]:
    host_compiler = os.environ.get("NVCC_CCBIN") or shutil.which("gcc")
    if host_compiler is None:
        raise RuntimeError("CUDA host compiler not found")
    resolved = shutil.which(host_compiler)
    if resolved is None:
        raise RuntimeError(f"CUDA host compiler not found: {host_compiler}")
    path = Path(resolved).resolve()
    return path, {
        "host_compiler": file_hash(path),
        "host_version": subprocess.check_output(
            [str(path), "--version"], text=True, timeout=30
        ),
    }


def compile_cuda_object(
    compiler: typing.Any,
    cache: typing.Any,
    source: typing.Any,
    *,
    headers: typing.Any = (),
    options: typing.Any = (),
) -> CudaObjectArtifact:
    """Compile/cache one PIC relocatable CUDA object without loading a device."""

    if not isinstance(compiler, CudaCompilerAdapter):
        raise TypeError("CUDA object compilation requires a CUDA compiler adapter")
    source = Path(source).resolve()
    options = tuple(options)
    _, host = _cuda_host_identity(compiler)
    semantic_fields = _cuda_object_semantic_fields(
        source, target=compiler.target, headers=headers, options=options
    )
    identity = {
        **semantic_fields,
        "toolchain": toolchain_identity(compiler.nvcc),
        **host,
    }
    key = canonical_hash(identity)
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / key
    if not destination.exists():
        with tempfile.TemporaryDirectory(
            prefix=".cuda-object-", dir=cache
        ) as temporary:
            folder = Path(temporary)
            binary = folder / "object.o"
            result = compiler.compile(
                source,
                binary,
                options=(
                    "--relocatable-device-code=true",
                    "-Xcompiler=-fPIC",
                    *options,
                ),
            )
            (folder / "compiler.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(
                    f"CUDA object compilation failed: {result.stdout}{result.stderr}"
                )
            metadata = {
                "identity": identity,
                "key": key,
                "binary_sha256": file_hash(binary),
                "compile_seconds": result.duration_seconds,
                "resources": [asdict(x) for x in parse_resources(result.stderr)],
            }
            atomic_json(folder / "artifact.json", metadata)
            try:
                os.rename(folder, destination)
            except OSError:
                if not destination.is_dir():
                    raise
    metadata = json.loads((destination / "artifact.json").read_text())
    binary = destination / "object.o"
    if (
        canonical_hash(metadata.get("identity")) != key
        or metadata.get("key") != key
        or metadata.get("binary_sha256") != file_hash(binary)
    ):
        raise ValueError("CUDA object cache integrity failure")
    _record_replay_index(cache, semantic_fields, key)
    return CudaObjectArtifact(binary, metadata)


def replay_cuda_object(
    cache: typing.Any,
    source: typing.Any,
    *,
    target: typing.Any,
    headers: typing.Any = (),
    options: typing.Any = (),
    expected_key: str | None = None,
    expected_toolchain: typing.Mapping[str, typing.Any] | None = None,
) -> CudaObjectArtifact | None:
    """Replay one hash-verified CUDA object without probing NVCC or a host compiler.

    Returns ``None`` on a clean cache miss. Raises ``ValueError`` fail-closed
    on index corruption, metadata tampering, semantic/toolchain mismatch, or
    binary hash mismatch.
    """
    source = Path(source).resolve()
    cache = Path(cache).resolve()
    semantic_fields = _cuda_object_semantic_fields(
        source, target=target, headers=headers, options=options
    )
    artifact_key = _resolve_replay_key(
        cache, semantic_fields, expected_key, "CUDA object"
    )
    if artifact_key is None:
        return None
    verified = _verify_replay_entry(
        cache,
        artifact_key,
        binary_name="object.o",
        semantic_fields=semantic_fields,
        expected_toolchain=expected_toolchain,
        toolchain_field="toolchain",
        label="CUDA object",
    )
    if verified is None:
        return None
    return CudaObjectArtifact(*verified)


def link_cuda_objects(
    compiler: typing.Any,
    cache: typing.Any,
    objects: typing.Iterable[CudaObjectArtifact],
    *,
    libraries: typing.Any = (),
    options: typing.Any = (),
) -> CudaArtifact:
    """Device-link cached relocatable CUDA objects into one verified runtime."""

    if not isinstance(compiler, CudaCompilerAdapter):
        raise TypeError("CUDA object linking requires a CUDA compiler adapter")
    objects = tuple(objects)
    if not objects:
        raise ValueError("CUDA runtime link requires at least one object")
    for item in objects:
        if not item.path.is_file() or item.metadata.get("binary_sha256") != file_hash(
            item.path
        ):
            raise ValueError("CUDA object artifact integrity failure")
    libraries = tuple(libraries)
    options = tuple(options)
    _, host = _cuda_host_identity(compiler)
    semantic_fields = _cuda_link_semantic_fields(
        objects, target=compiler.target, libraries=libraries, options=options
    )
    identity = {
        **semantic_fields,
        "toolchain": toolchain_identity(compiler.nvcc),
        **host,
    }
    key = canonical_hash(identity)
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / key
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".cuda-link-", dir=cache) as temporary:
            folder = Path(temporary)
            library = folder / "runtime.so"
            result = compiler.link_shared_objects(
                [item.path for item in objects],
                library,
                libraries=libraries,
                options=options,
            )
            (folder / "compiler.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(
                    f"CUDA object link failed: {result.stdout}{result.stderr}"
                )
            metadata = {
                "identity": identity,
                "key": key,
                "binary_sha256": file_hash(library),
                "compile_seconds": result.duration_seconds,
                "resources": [asdict(x) for x in parse_resources(result.stderr)],
            }
            atomic_json(folder / "artifact.json", metadata)
            try:
                os.rename(folder, destination)
            except OSError:
                if not destination.is_dir():
                    raise
    metadata = json.loads((destination / "artifact.json").read_text())
    library = destination / "runtime.so"
    if (
        canonical_hash(metadata.get("identity")) != key
        or metadata.get("key") != key
        or metadata.get("binary_sha256") != file_hash(library)
    ):
        raise ValueError("CUDA linked-runtime cache integrity failure")
    _record_replay_index(cache, semantic_fields, key)
    return CudaArtifact(library, metadata)


def replay_linked_cuda_runtime(
    cache: typing.Any,
    objects: typing.Iterable[CudaObjectArtifact],
    *,
    target: typing.Any,
    libraries: typing.Any = (),
    options: typing.Any = (),
    expected_key: str | None = None,
    expected_toolchain: typing.Mapping[str, typing.Any] | None = None,
) -> CudaArtifact | None:
    """Replay one hash-verified device-linked CUDA runtime without probing NVCC.

    Verifies every input object's on-disk binary hash before checking the
    linked runtime cache. Returns ``None`` on a clean miss and raises
    ``ValueError`` fail-closed on any integrity or identity mismatch.
    """
    objects = tuple(objects)
    if not objects:
        raise ValueError("CUDA runtime link requires at least one object")
    for item in objects:
        if not item.path.is_file() or item.metadata.get("binary_sha256") != file_hash(
            item.path
        ):
            raise ValueError("CUDA object artifact integrity failure")
    cache = Path(cache).resolve()
    semantic_fields = _cuda_link_semantic_fields(
        objects, target=target, libraries=libraries, options=options
    )
    artifact_key = _resolve_replay_key(
        cache, semantic_fields, expected_key, "CUDA linked-runtime"
    )
    if artifact_key is None:
        return None
    verified = _verify_replay_entry(
        cache,
        artifact_key,
        binary_name="runtime.so",
        semantic_fields=semantic_fields,
        expected_toolchain=expected_toolchain,
        toolchain_field="toolchain",
        label="CUDA linked-runtime",
    )
    if verified is None:
        return None
    return CudaArtifact(*verified)


def compile_runtime(
    compiler: typing.Any,
    cache: typing.Any,
    source: typing.Any,
    *,
    headers: typing.Any = (),
    libraries: typing.Any = (),
    options: typing.Any = None,
) -> typing.Any:
    """Hash-verified native runtime cache using explicit CPU or CUDA adapters.

    Callers supply scientific source/header and library identities explicitly.
    Compilation does not execute GPU code or acquire a device.
    """
    source = Path(source).resolve()
    cpu = isinstance(compiler, CppCompilerAdapter)
    if options is None:
        options = ("-ffp-contract=off",) if cpu else ("--fmad=false",)
    semantic_fields = _runtime_semantic_fields(
        "cpu" if cpu else "cuda",
        source,
        target=compiler.target,
        headers=headers,
        libraries=libraries,
        options=options,
    )
    if cpu:
        executable = Path(compiler.cxx).resolve()
        identity = {
            **semantic_fields,
            "compiler": {
                "invocation": str(compiler.cxx),
                "path": str(executable),
                "sha256": file_hash(executable),
                "version": subprocess.check_output(
                    [str(executable), "--version"], text=True, timeout=30
                ),
            },
        }
    else:
        # Preserve the existing CUDA schema, keys and defaults exactly. Adding
        # CPU compilation must not relabel any accepted CUDA artifact/profile.
        host_compiler = os.environ.get("NVCC_CCBIN") or shutil.which("gcc")
        if host_compiler is None:
            raise RuntimeError("CUDA host compiler not found")
        host_compiler_path = Path(host_compiler).resolve()
        identity = {
            **semantic_fields,
            "toolchain": toolchain_identity(compiler.nvcc),
            "host_compiler": file_hash(host_compiler_path),
            "host_version": subprocess.check_output(
                [str(host_compiler_path), "--version"],
                text=True,
                timeout=30,
            ),
        }
    key = canonical_hash(identity)
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / key
    if not destination.exists():
        with tempfile.TemporaryDirectory(
            prefix=".native-runtime-", dir=cache
        ) as temporary:
            folder = Path(temporary)
            library = folder / "runtime.so"
            result = compiler.compile_shared(
                source, library, libraries=libraries, options=options
            )
            (folder / "compiler.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                label = "CPU" if cpu else "CUDA"
                raise RuntimeError(
                    f"{label} runtime compilation failed: {result.stdout}{result.stderr}"
                )
            metadata = {
                "identity": identity,
                "key": key,
                "binary_sha256": file_hash(library),
                "compile_seconds": result.duration_seconds,
                "resources": []
                if cpu
                else [asdict(x) for x in parse_resources(result.stderr)],
            }
            atomic_json(folder / "artifact.json", metadata)
            try:
                os.rename(folder, destination)
            except OSError:
                if not destination.is_dir():
                    raise
    metadata = json.loads((destination / "artifact.json").read_text())
    library = destination / "runtime.so"
    if canonical_hash(metadata.get("identity")) != key or metadata.get(
        "binary_sha256"
    ) != file_hash(library):
        raise ValueError(f"{'CPU' if cpu else 'CUDA'} runtime cache integrity failure")
    _record_replay_index(cache, semantic_fields, key)
    return CudaArtifact(library, metadata)


def replay_runtime_artifact(
    cache: typing.Any,
    source: typing.Any,
    *,
    backend: str,
    target: typing.Any,
    headers: typing.Any = (),
    libraries: typing.Any = (),
    options: typing.Any = None,
    expected_key: str | None = None,
    expected_toolchain: typing.Mapping[str, typing.Any] | None = None,
) -> CudaArtifact | None:
    """Replay one verified runtime artifact without probing any local compiler.

    Verifies source/header hashes, target, flags, libraries, environment,
    optional pinned toolchain metadata, and binary SHA-256 without invoking
    ``c++``, ``gcc``, ``nvcc``, ``ptxas``, or any compiler-cache launcher.
    Returns ``None`` on a clean miss and fails closed with ``ValueError`` on
    any integrity or identity mismatch.
    """
    source = Path(source).resolve()
    cache = Path(cache).resolve()
    semantic_fields = _runtime_semantic_fields(
        backend,
        source,
        target=target,
        headers=headers,
        libraries=libraries,
        options=options,
    )
    label = "CPU runtime" if backend == "cpu" else "CUDA runtime"
    artifact_key = _resolve_replay_key(cache, semantic_fields, expected_key, label)
    if artifact_key is None:
        return None
    verified = _verify_replay_entry(
        cache,
        artifact_key,
        binary_name="runtime.so",
        semantic_fields=semantic_fields,
        expected_toolchain=expected_toolchain,
        toolchain_field="compiler" if backend == "cpu" else "toolchain",
        label=label,
    )
    if verified is None:
        return None
    return CudaArtifact(*verified)


def compile_runtime_bundle(
    compiler: typing.Any,
    cache: typing.Any,
    sources: typing.Iterable[typing.Any],
    *,
    headers: typing.Any = (),
    libraries: typing.Any = (),
    options: typing.Any = None,
) -> typing.Any:
    """Compile exact CPU translation units into one hash-verified shared artifact.

    This is deliberately CPU-only for the first aggregation slice.  It preserves
    each generated program as an independent translation unit while paying the
    shared-library link/load cost once for the exact ordered source set.
    """
    if not isinstance(compiler, CppCompilerAdapter):
        raise TypeError(
            "native runtime bundles currently require a CPU compiler adapter"
        )
    sources = tuple(Path(source).resolve() for source in sources)
    if not sources:
        raise ValueError("native runtime bundle requires at least one source")
    if options is None:
        options = ("-ffp-contract=off",)
    options = tuple(options)
    libraries = tuple(libraries)
    headers = tuple(Path(header).resolve() for header in headers)
    semantic_fields = _bundle_semantic_fields(
        sources,
        target=compiler.target,
        headers=headers,
        libraries=libraries,
        options=options,
    )
    executable = Path(compiler.cxx).resolve()
    identity = {
        **semantic_fields,
        "compiler": {
            "invocation": str(compiler.cxx),
            "path": str(executable),
            "sha256": file_hash(executable),
            "version": subprocess.check_output(
                [str(executable), "--version"], text=True, timeout=30
            ),
        },
    }
    key = canonical_hash(identity)
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / key
    if not destination.exists():
        with tempfile.TemporaryDirectory(
            prefix=".native-runtime-bundle-", dir=cache
        ) as temporary:
            folder = Path(temporary)
            library = folder / "runtime.so"
            result = compiler.compile_shared_many(
                sources, library, libraries=libraries, options=options
            )
            (folder / "compiler.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(
                    "CPU runtime bundle compilation failed: "
                    + result.stdout
                    + result.stderr
                )
            metadata = {
                "identity": identity,
                "key": key,
                "binary_sha256": file_hash(library),
                "compile_seconds": result.duration_seconds,
                "source_count": len(sources),
                "resources": [],
            }
            atomic_json(folder / "artifact.json", metadata)
            try:
                os.rename(folder, destination)
            except OSError:
                if not destination.is_dir():
                    raise
    metadata = json.loads((destination / "artifact.json").read_text())
    library = destination / "runtime.so"
    if canonical_hash(metadata.get("identity")) != key or metadata.get(
        "binary_sha256"
    ) != file_hash(library):
        raise ValueError("CPU runtime bundle cache integrity failure")
    _record_replay_index(cache, semantic_fields, key)
    return CudaArtifact(library, metadata)


def replay_runtime_bundle(
    cache: typing.Any,
    sources: typing.Iterable[typing.Any],
    *,
    target: typing.Any,
    headers: typing.Any = (),
    libraries: typing.Any = (),
    options: typing.Any = None,
    expected_key: str | None = None,
    expected_toolchain: typing.Mapping[str, typing.Any] | None = None,
) -> CudaArtifact | None:
    """Replay one verified CPU multi-unit bundle without probing a local C++ compiler."""
    sources = tuple(Path(source).resolve() for source in sources)
    if not sources:
        raise ValueError("native runtime bundle requires at least one source")
    headers = tuple(Path(header).resolve() for header in headers)
    cache = Path(cache).resolve()
    semantic_fields = _bundle_semantic_fields(
        sources,
        target=target,
        headers=headers,
        libraries=libraries,
        options=options,
    )
    artifact_key = _resolve_replay_key(
        cache, semantic_fields, expected_key, "CPU runtime bundle"
    )
    if artifact_key is None:
        return None
    verified = _verify_replay_entry(
        cache,
        artifact_key,
        binary_name="runtime.so",
        semantic_fields=semantic_fields,
        expected_toolchain=expected_toolchain,
        toolchain_field="compiler",
        label="CPU runtime bundle",
    )
    if verified is None:
        return None
    return CudaArtifact(*verified)
