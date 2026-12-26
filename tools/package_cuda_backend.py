"""Package single-architecture GenerativeQC CUDA backends and manifests.

Packages a built single-architecture CUDA native library (``libgenerativeqc.so``)
and optional companion stationary-force AOT library + manifests into a
stripped, integrity-verified ``.tar.gz`` or ``.tar.zst`` archive with an
embedded ``backend.json`` descriptor and a release-level
``cuda-backends-manifest.json``.

Because stripping ``libgenerativeqc_stationary_force.so`` changes its binary
hash and byte size, this packager rewrites ``binary_sha256``, ``binary_bytes``,
and ``manifest_integrity_sha256`` in every staged
``generativeqc_stationary_*.json`` manifest to match the staged DSO while
never mutating the input build directory.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

if __package__ in {None, ""}:
    from wheel_metadata import parse_cmake_version
else:
    from .wheel_metadata import parse_cmake_version

BACKEND_SCHEMA_VERSION = 1
DEFAULT_CUDA_LOCAL_VERSION = "cu129"
DEFAULT_BACKEND_VARIANT = "standard"
HESSIAN_SLIM_BACKEND_VARIANT = "hessian-slim"
SUPPORTED_BACKEND_VARIANTS: tuple[str, ...] = (
    DEFAULT_BACKEND_VARIANT,
    HESSIAN_SLIM_BACKEND_VARIANT,
)
FORBIDDEN_PROVIDER_NEEDED = (
    "libcudart.so.12",
    "libcublas.so.12",
    "libcublasLt.so.12",
    "libcusolver.so.11",
    "libcusparse.so.12",
    "libnvJitLink.so.12",
    "libcuda.so.1",
)


def _stationary_aot_manifest_integrity(metadata: dict[str, Any]) -> str:
    """Recompute the canonical manifest integrity hash used by stationary_cuda.py."""
    payload = {
        "schema": "generativeqc.stationary-cuda-aot.manifest-integrity.v1",
        "manifest": {
            key: value
            for key, value in metadata.items()
            if key != "manifest_integrity_sha256"
        },
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_platform_tag() -> str:
    machine = platform.machine().lower()
    if machine in {"amd64", "x86_64"}:
        arch = "x86_64"
    elif machine in {"arm64", "aarch64"}:
        arch = "aarch64"
    else:
        arch = machine
    system = "linux" if sys.platform.startswith("linux") else sys.platform
    return f"{system}_{arch}"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _readelf_needed(path: Path) -> list[str]:
    readelf = shutil.which("readelf")
    if readelf is None:
        return []
    output = subprocess.check_output([readelf, "-d", str(path)], text=True)
    needed: list[str] = []
    for line in output.splitlines():
        if "(NEEDED)" in line and "[" in line and "]" in line:
            soname = line.split("[", 1)[1].split("]", 1)[0].strip()
            needed.append(soname)
    return needed


def _readelf_has_nv_fatbin(path: Path) -> bool:
    readelf = shutil.which("readelf")
    if readelf is None:
        return True
    output = subprocess.check_output([readelf, "-S", "-W", str(path)], text=True)
    return (
        ".nv_fatbin" in output
        or "__nv_relfatbin" in output
        or ".nvFatBinSegment" in output
    )


def _strip_dso(path: Path) -> bool:
    strip_exe = shutil.which("strip")
    if strip_exe is None:
        return False
    subprocess.run([strip_exe, "--strip-unneeded", str(path)], check=True)
    return True


def _probe_library_metadata(library_path: Path) -> tuple[int, str, int]:
    """Probe ABI version, source identity, and linked CUDA Hessian AOT version."""
    handle = ctypes.CDLL(str(library_path), mode=os.RTLD_LOCAL)
    get_abi = handle.generativeqc_get_abi_version
    get_abi.argtypes = []
    get_abi.restype = ctypes.c_uint32
    abi = int(get_abi())

    source_identity = ""
    get_ident = getattr(handle, "generativeqc_get_source_identity", None)
    if get_ident is not None:
        get_ident.argtypes = []
        get_ident.restype = ctypes.c_char_p
        raw = get_ident()
        if raw:
            source_identity = raw.decode("utf-8", errors="replace")

    hessian_aot_version = 0
    get_hessian = getattr(handle, "generativeqc_ks_hessian_cuda_version_v2", None)
    if get_hessian is not None:
        get_hessian.argtypes = []
        get_hessian.restype = ctypes.c_uint32
        hessian_aot_version = int(get_hessian())
    return abi, source_identity, hessian_aot_version


def _write_archive(
    staging_dir: Path,
    archive_path: Path,
    *,
    archive_format: str,
) -> None:
    files = sorted(path for path in staging_dir.rglob("*") if path.is_file())
    if archive_format == "tar.gz":
        with tarfile.open(archive_path, mode="w:gz", compresslevel=6) as archive:
            for item in files:
                rel = item.relative_to(staging_dir).as_posix()
                archive.add(item, arcname=rel, recursive=False)
        return

    if archive_format == "tar.zst":
        zstd_exe = shutil.which("zstd")
        if zstd_exe is None:
            msg = "tar.zst packaging requires the 'zstd' CLI"
            raise RuntimeError(msg)
        with tempfile.TemporaryDirectory() as tmp_name:
            raw_tar = Path(tmp_name) / "payload.tar"
            with tarfile.open(raw_tar, mode="w") as archive:
                for item in files:
                    rel = item.relative_to(staging_dir).as_posix()
                    archive.add(item, arcname=rel, recursive=False)
            subprocess.run(
                [
                    zstd_exe,
                    "-q",
                    "-f",
                    "-T0",
                    "-9",
                    "-o",
                    str(archive_path),
                    str(raw_tar),
                ],
                check=True,
            )
        return

    msg = f"Unsupported archive format: {archive_format!r} (expected tar.gz or tar.zst)"
    raise ValueError(msg)


def package_cuda_backend(
    *,
    build_dir: Path,
    arch: str,
    output_dir: Path,
    version: str | None = None,
    cuda_local_version: str = DEFAULT_CUDA_LOCAL_VERSION,
    variant: str = DEFAULT_BACKEND_VARIANT,
    hessian_aot_profile: str | None = None,
    require_hessian_aot: bool | None = None,
    platform_tag: str | None = None,
    archive_format: str = "tar.gz",
    strip_binaries: bool = True,
    require_provider_free: bool = True,
    check_elf: bool = True,
    probe_abi: bool = True,
    abi_version_override: int | None = None,
    source_identity_override: str | None = None,
    hessian_aot_version_override: int | None = None,
    urls: Sequence[str] = (),
) -> tuple[Path, dict[str, Any]]:
    """Package one single-architecture CUDA backend into a verified archive."""
    if not arch.startswith("sm_"):
        msg = f"Invalid CUDA architecture {arch!r} (expected e.g. sm_80, sm_90, sm_120)"
        raise ValueError(msg)
    resolved_variant = variant.strip().lower()
    if resolved_variant not in SUPPORTED_BACKEND_VARIANTS:
        msg = (
            f"Unsupported CUDA backend variant {variant!r} "
            f"(expected one of: {', '.join(SUPPORTED_BACKEND_VARIANTS)})"
        )
        raise ValueError(msg)
    resolved_require_hessian = (
        resolved_variant == HESSIAN_SLIM_BACKEND_VARIANT
        if require_hessian_aot is None
        else require_hessian_aot
    )
    resolved_hessian_profile = (
        ("slim" if resolved_variant == HESSIAN_SLIM_BACKEND_VARIANT else "")
        if hessian_aot_profile is None
        else hessian_aot_profile.strip()
    )

    resolved_build = build_dir.expanduser().resolve()
    resolved_output = output_dir.expanduser().resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    resolved_version = (
        parse_cmake_version(_repo_root() / "CMakeLists.txt")
        if version is None
        else version.strip()
    )
    resolved_platform = platform_tag or _default_platform_tag()

    # Locate libgenerativeqc.so (or libgenerativeqc.so.<ver>)
    main_lib = resolved_build / "libgenerativeqc.so"
    if not main_lib.exists():
        matches = sorted(resolved_build.glob("libgenerativeqc.so*"))
        if not matches:
            msg = f"libgenerativeqc.so not found in {resolved_build}"
            raise FileNotFoundError(msg)
        main_lib = matches[0]
    main_lib = main_lib.resolve()

    force_lib: Path | None = None
    candidate_force = resolved_build / "libgenerativeqc_stationary_force.so"
    if candidate_force.exists():
        force_lib = candidate_force.resolve()

    stationary_manifests = sorted(resolved_build.glob("generativeqc_stationary_*.json"))

    with tempfile.TemporaryDirectory(prefix="gqc-cuda-pkg-") as temp_name:
        staging = Path(temp_name)
        staged_main = staging / "libgenerativeqc.so"
        shutil.copy2(main_lib, staged_main)

        staged_force: Path | None = None
        if force_lib is not None:
            staged_force = staging / "libgenerativeqc_stationary_force.so"
            shutil.copy2(force_lib, staged_force)

        stripped_ok = False
        if strip_binaries:
            stripped_ok = _strip_dso(staged_main)
            if staged_force is not None:
                _strip_dso(staged_force)

        if check_elf:
            if not _readelf_has_nv_fatbin(staged_main):
                msg = f"{main_lib} does not contain embedded CUDA device images (.nv_fatbin)"
                raise ValueError(msg)
            if require_provider_free:
                for dso in [staged_main, *([staged_force] if staged_force else [])]:
                    needed = set(_readelf_needed(dso))
                    forbidden = sorted(needed & set(FORBIDDEN_PROVIDER_NEEDED))
                    if forbidden:
                        msg = (
                            f"{dso.name} links forbidden CUDA provider SONAMEs: {forbidden}. "
                            "Build with GENERATIVEQC_PYTHON_WHEEL=ON (Implib) for provider-free distribution."
                        )
                        raise ValueError(msg)

        if probe_abi and abi_version_override is None:
            abi_version, source_identity, probed_hessian_version = (
                _probe_library_metadata(staged_main)
            )
            hessian_aot_version = (
                probed_hessian_version
                if hessian_aot_version_override is None
                else int(hessian_aot_version_override)
            )
        else:
            abi_version = (
                0 if abi_version_override is None else int(abi_version_override)
            )
            source_identity = (
                "" if source_identity_override is None else source_identity_override
            )
            hessian_aot_version = (
                0
                if hessian_aot_version_override is None
                else int(hessian_aot_version_override)
            )
        if source_identity_override is not None:
            source_identity = source_identity_override
        if resolved_require_hessian and hessian_aot_version != 2:
            msg = (
                f"{main_lib} does not expose linked CUDA Hessian AOT v2 "
                f"(generativeqc_ks_hessian_cuda_version_v2() == {hessian_aot_version}). "
                "Build with -DGENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON "
                "-DGENERATIVEQC_HESSIAN_AOT_PROFILE=slim."
            )
            raise ValueError(msg)

        # Copy stationary manifests and synchronize binary_sha256, binary_bytes,
        # and manifest_integrity_sha256 to the staged (possibly stripped) force DSO.
        force_digest = _sha256_file(staged_force) if staged_force is not None else None
        force_bytes = staged_force.stat().st_size if staged_force is not None else None
        for manifest_src in stationary_manifests:
            manifest_dst = staging / manifest_src.name
            data = json.loads(manifest_src.read_text(encoding="utf-8"))
            if force_digest is not None:
                if "binary_sha256" in data:
                    data["binary_sha256"] = force_digest
                if "binary_bytes" in data and force_bytes is not None:
                    data["binary_bytes"] = force_bytes
                if "manifest_integrity_sha256" in data:
                    data["manifest_integrity_sha256"] = (
                        _stationary_aot_manifest_integrity(data)
                    )
            manifest_dst.write_text(
                json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        file_hashes: dict[str, str] = {}
        for item in sorted(staging.rglob("*")):
            if item.is_file():
                rel = item.relative_to(staging).as_posix()
                file_hashes[rel] = _sha256_file(item)

        backend_meta = {
            "schema_version": BACKEND_SCHEMA_VERSION,
            "version": resolved_version,
            "cuda_local_version": cuda_local_version,
            "arch": arch,
            "variant": resolved_variant,
            "hessian_aot_version": hessian_aot_version,
            "hessian_aot_profile": resolved_hessian_profile,
            "platform": resolved_platform,
            "abi_version": abi_version,
            "source_identity": source_identity,
            "stripped": stripped_ok,
            "files": file_hashes,
        }
        (staging / "backend.json").write_text(
            json.dumps(backend_meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        ext = "tar.gz" if archive_format == "tar.gz" else "tar.zst"
        variant_prefix = (
            ""
            if resolved_variant == DEFAULT_BACKEND_VARIANT
            else f"{resolved_variant}-"
        )
        archive_name = (
            f"generativeqc-cuda-{variant_prefix}{resolved_version}-{cuda_local_version}-"
            f"{arch}-{resolved_platform}.{ext}"
        )
        archive_path = resolved_output / archive_name
        _write_archive(staging, archive_path, archive_format=archive_format)

    archive_sha256 = _sha256_file(archive_path)
    archive_size = archive_path.stat().st_size
    (resolved_output / f"{archive_name}.sha256").write_text(
        f"{archive_sha256}  {archive_name}\n", encoding="utf-8"
    )

    artifact_entry: dict[str, Any] = {
        "arch": arch,
        "variant": resolved_variant,
        "hessian_aot_version": hessian_aot_version,
        "hessian_aot_profile": resolved_hessian_profile,
        "filename": archive_name,
        "sha256": archive_sha256,
        "size_bytes": archive_size,
        "cuda_local_version": cuda_local_version,
        "abi_version": abi_version,
        "platform": resolved_platform,
        "source_identity": source_identity,
        "urls": list(urls),
    }
    meta_path = resolved_output / f"{archive_name}.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "version": resolved_version,
                "cuda_local_version": cuda_local_version,
                "abi_version": abi_version,
                "artifact": artifact_entry,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return archive_path, artifact_entry


def build_backend_manifest(
    *,
    meta_files: Sequence[Path],
    output_path: Path,
    version: str | None = None,
    cuda_local_version: str = DEFAULT_CUDA_LOCAL_VERSION,
    base_urls: Sequence[str] = (),
) -> dict[str, Any]:
    """Combine per-architecture ``*.meta.json`` files into ``cuda-backends-manifest.json``."""
    if not meta_files:
        msg = "At least one .meta.json file is required to build a backend manifest"
        raise ValueError(msg)

    artifacts: list[dict[str, Any]] = []
    inferred_version: str | None = version
    inferred_abi: int | None = None

    for meta_path in sorted(meta_files):
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        rec_version = str(record["version"])
        rec_abi = int(record["abi_version"])
        if inferred_version is None:
            inferred_version = rec_version
        elif rec_version != inferred_version:
            msg = (
                f"Version mismatch across artifacts: {rec_version!r} vs "
                f"{inferred_version!r} in {meta_path}"
            )
            raise ValueError(msg)
        if inferred_abi is None:
            inferred_abi = rec_abi
        elif rec_abi != inferred_abi:
            msg = (
                f"ABI version mismatch across artifacts: {rec_abi} vs "
                f"{inferred_abi} in {meta_path}"
            )
            raise ValueError(msg)

        artifact = dict(record["artifact"])
        artifact.setdefault("variant", DEFAULT_BACKEND_VARIANT)
        artifact.setdefault("hessian_aot_version", 0)
        artifact.setdefault("hessian_aot_profile", "")
        urls = list(artifact.get("urls") or [])
        for base in base_urls:
            candidate = f"{base.rstrip('/')}/{artifact['filename']}"
            if candidate not in urls:
                urls.append(candidate)
        artifact["urls"] = urls
        artifacts.append(artifact)

    seen_keys: set[tuple[str, str, str]] = set()
    for item in artifacts:
        key = (
            str(item["platform"]),
            str(item["arch"]),
            str(item.get("variant", DEFAULT_BACKEND_VARIANT)),
        )
        if key in seen_keys:
            msg = f"Duplicate CUDA backend artifact entry for {key}"
            raise ValueError(msg)
        seen_keys.add(key)

    artifacts.sort(
        key=lambda item: (
            str(item["platform"]),
            str(item["arch"]),
            str(item.get("variant", DEFAULT_BACKEND_VARIANT)),
        )
    )
    manifest = {
        "schema_version": BACKEND_SCHEMA_VERSION,
        "version": inferred_version,
        "cuda_local_version": cuda_local_version,
        "abi_version": 0 if inferred_abi is None else inferred_abi,
        "artifacts": artifacts,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    digest = _sha256_file(output_path)
    output_path.with_name(f"{output_path.name}.sha256").write_text(
        f"{digest}  {output_path.name}\n", encoding="utf-8"
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package single-architecture GenerativeQC CUDA backends and manifests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pkg = sub.add_parser(
        "package", help="Package one single-arch CUDA build directory."
    )
    pkg.add_argument("--build-dir", required=True, type=Path)
    pkg.add_argument(
        "--arch", required=True, help="SM tag (e.g. sm_80, sm_90, sm_120)."
    )
    pkg.add_argument("--output-dir", required=True, type=Path)
    pkg.add_argument("--version", default=None)
    pkg.add_argument("--cuda-local-version", default=DEFAULT_CUDA_LOCAL_VERSION)
    pkg.add_argument(
        "--variant",
        choices=list(SUPPORTED_BACKEND_VARIANTS),
        default=DEFAULT_BACKEND_VARIANT,
        help="Backend flavor: 'standard' (energy/forces) or 'hessian-slim' (adds slim CUDA Hessian AOT).",
    )
    pkg.add_argument(
        "--hessian-aot-profile",
        default=None,
        help="Optional Hessian AOT profile label recorded in metadata (default: 'slim' for hessian-slim).",
    )
    pkg.add_argument(
        "--require-hessian-aot",
        action="store_true",
        default=None,
        help="Fail packaging unless generativeqc_ks_hessian_cuda_version_v2() == 2.",
    )
    pkg.add_argument("--platform", default=None)
    pkg.add_argument(
        "--format",
        dest="archive_format",
        choices=["tar.gz", "tar.zst"],
        default="tar.gz",
    )
    pkg.add_argument("--no-strip", action="store_true")
    pkg.add_argument("--allow-linked-cuda", action="store_true")
    pkg.add_argument("--no-check-elf", action="store_true")
    pkg.add_argument("--skip-abi-probe", action="store_true")
    pkg.add_argument("--abi-version", type=int, default=None)
    pkg.add_argument("--source-identity", default=None)
    pkg.add_argument("--hessian-aot-version", type=int, default=None)
    pkg.add_argument("--url", action="append", default=[])
    pkg.add_argument("--write-manifest", action="store_true")

    man = sub.add_parser(
        "manifest", help="Combine *.meta.json into cuda-backends-manifest.json."
    )
    man.add_argument("--artifact-dir", type=Path, default=None)
    man.add_argument("--meta", type=Path, action="append", default=[])
    man.add_argument("--output", required=True, type=Path)
    man.add_argument("--version", default=None)
    man.add_argument("--cuda-local-version", default=DEFAULT_CUDA_LOCAL_VERSION)
    man.add_argument("--base-url", action="append", default=[])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CUDA backend packaging and manifest generation."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "package":
        archive_path, entry = package_cuda_backend(
            build_dir=args.build_dir,
            arch=args.arch,
            output_dir=args.output_dir,
            version=args.version,
            cuda_local_version=args.cuda_local_version,
            variant=args.variant,
            hessian_aot_profile=args.hessian_aot_profile,
            require_hessian_aot=args.require_hessian_aot,
            platform_tag=args.platform,
            archive_format=args.archive_format,
            strip_binaries=not args.no_strip,
            require_provider_free=not args.allow_linked_cuda,
            check_elf=not args.no_check_elf,
            probe_abi=not args.skip_abi_probe,
            abi_version_override=args.abi_version,
            source_identity_override=args.source_identity,
            hessian_aot_version_override=args.hessian_aot_version,
            urls=args.url,
        )
        print(
            f"Packaged {archive_path.name}: {entry['size_bytes']} bytes "
            f"(sha256={entry['sha256'][:16]}...)"
        )
        if args.write_manifest:
            meta_files = sorted(args.output_dir.glob("*.meta.json"))
            manifest_path = args.output_dir / "cuda-backends-manifest.json"
            build_backend_manifest(
                meta_files=meta_files,
                output_path=manifest_path,
                version=args.version,
                cuda_local_version=args.cuda_local_version,
            )
            print(f"Wrote {manifest_path}")
        return 0

    meta_files = list(args.meta)
    if args.artifact_dir is not None:
        meta_files.extend(sorted(args.artifact_dir.glob("*.meta.json")))
    manifest = build_backend_manifest(
        meta_files=meta_files,
        output_path=args.output,
        version=args.version,
        cuda_local_version=args.cuda_local_version,
        base_urls=args.base_url,
    )
    print(
        f"Wrote {args.output} with {len(manifest['artifacts'])} artifact(s) "
        f"for v{manifest['version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
