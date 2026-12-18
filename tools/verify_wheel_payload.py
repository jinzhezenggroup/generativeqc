"""Verify repaired GenerativeQC CPU or CUDA wheel payloads and emit SHA-256 sums."""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

if __package__ in {None, ""}:
    from wheel_metadata import parse_cmake_version, resolve_wheel_metadata
else:
    from .wheel_metadata import parse_cmake_version, resolve_wheel_metadata

_CUDA_PROVIDER_PREFIXES = (
    "libcudart.so",
    "libcublas.so",
    "libcublasLt.so",
    "libcusolver.so",
    "libcusparse.so",
    "libnvJitLink.so",
    "libcuda.so",
    "cudart64_",
    "cublas64_",
    "cublasLt64_",
    "cusolver64_",
    "cusparse64_",
    "nvJitLink_",
    "nvcuda.dll",
)
_MACHO_MAGICS = (
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)


def _detect_wheel_platform(wheel_name: str) -> str:
    lower = wheel_name.lower()
    if "macosx" in lower:
        return "macos"
    if "win_amd64" in lower or "win_arm64" in lower or "win32" in lower:
        return "windows"
    return "linux"


def _has_platform_binary_magic(data: bytes, wheel_platform: str) -> bool:
    if wheel_platform == "linux":
        return data.startswith(b"\x7fELF")
    if wheel_platform == "macos":
        return len(data) >= 4 and data[:4] in _MACHO_MAGICS
    if wheel_platform == "windows":
        return data.startswith(b"MZ")
    return False


_FORBIDDEN_DT_NEEDED = (
    "libcudart.so.12",
    "libcublas.so.12",
    "libcusolver.so.11",
    "libcuda.so.1",
)
_REQUIRED_CUDA_PACKAGES = (
    "nvidia-cublas-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-cuda-runtime-cu12",
    "nvidia-nvjitlink-cu12",
)


def _base_requires_dist(metadata_text: str) -> list[str]:
    message = email.parser.Parser().parsestr(metadata_text)
    requirements: list[str] = []
    for raw in message.get_all("Requires-Dist") or []:
        if "extra ==" in raw or "extra==" in raw:
            continue
        requirements.append(raw)
    return requirements


def _parse_metadata(metadata_text: str) -> tuple[str, str, list[str]]:
    message = email.parser.Parser().parsestr(metadata_text)
    name = (message.get("Name") or "").strip()
    version = (message.get("Version") or "").strip()
    return name, version, _base_requires_dist(metadata_text)


def verify_wheel(
    wheel_path: pathlib.Path,
    *,
    variant: str,
    repo_root: pathlib.Path,
    expected_version: str | None = None,
    max_bytes: int | None = None,
    check_elf: bool = True,
) -> tuple[str, str, int]:
    """Validate a built wheel's metadata, notices, headers, native payload, and linkage."""
    if variant not in {"cpu", "cuda"}:
        msg = f"Unsupported wheel variant: {variant!r}"
        raise ValueError(msg)

    size_bytes = wheel_path.stat().st_size
    if max_bytes is not None and size_bytes > max_bytes:
        msg = (
            f"{variant.upper()} wheel {wheel_path.name} is {size_bytes} bytes, "
            f"exceeding the {max_bytes}-byte limit"
        )
        raise ValueError(msg)

    if expected_version is None:
        expected_version = resolve_wheel_metadata(repo_root, cuda=(variant == "cuda"))[
            "version"
        ]

    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        metadata_files = sorted(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        if len(metadata_files) != 1:
            msg = f"Expected exactly 1 METADATA file, found {metadata_files}"
            raise ValueError(msg)
        metadata_file = metadata_files[0]
        metadata_dir = metadata_file.split("/", 1)[0]

        name, version, base_deps = _parse_metadata(
            archive.read(metadata_file).decode("utf-8")
        )
        if name != "generativeqc":
            msg = f"Unexpected distribution Name {name!r} (expected 'generativeqc')"
            raise ValueError(msg)
        if version != expected_version:
            msg = (
                f"Unexpected {variant.upper()} wheel Version {version!r} "
                f"(expected {expected_version!r})"
            )
            raise ValueError(msg)

        dep_names = {
            dep.split(";", 1)[0]
            .split(">=", 1)[0]
            .split("==", 1)[0]
            .split("<", 1)[0]
            .strip()
            .lower()
            for dep in base_deps
        }
        if variant == "cpu":
            if "+" in version:
                msg = f"CPU/PyPI wheel must not carry a PEP 440 local version: {version!r}"
                raise ValueError(msg)
            nvidia_deps = sorted(dep for dep in dep_names if dep.startswith("nvidia-"))
            if nvidia_deps:
                msg = f"CPU wheel must not declare NVIDIA runtime dependencies: {nvidia_deps}"
                raise ValueError(msg)
        else:
            missing_cuda = [
                pkg for pkg in _REQUIRED_CUDA_PACKAGES if pkg not in dep_names
            ]
            if missing_cuda:
                msg = f"CUDA wheel missing NVIDIA runtime dependencies: {missing_cuda}"
                raise ValueError(msg)

        for license_file in (
            "LICENSE",
            "LICENSES/implib-MIT.txt",
            "THIRD_PARTY_NOTICES.md",
        ):
            installed_notice = f"{metadata_dir}/licenses/{license_file}"
            if installed_notice not in names:
                msg = f"Missing license notice {installed_notice}"
                raise ValueError(msg)
            if (
                archive.read(installed_notice)
                != (repo_root / license_file).read_bytes()
            ):
                msg = f"License notice mismatch for {installed_notice}"
                raise ValueError(msg)

        wheel_platform = _detect_wheel_platform(wheel_path.name)
        if wheel_platform == "macos":
            native_member = "generativeqc/lib/libgenerativeqc.dylib"
            expected_magic_label = "Mach-O"
        elif wheel_platform == "windows":
            native_member = "generativeqc/bin/generativeqc.dll"
            expected_magic_label = "PE"
        else:
            native_member = "generativeqc/lib/libgenerativeqc.so"
            expected_magic_label = "ELF"

        if native_member not in names:
            msg = f"Missing {native_member} in wheel"
            raise ValueError(msg)
        if not _has_platform_binary_magic(
            archive.read(native_member)[:4], wheel_platform
        ):
            msg = f"Expected {expected_magic_label} binary at {native_member}"
            raise ValueError(msg)

        if wheel_platform in {"linux", "macos"}:
            scripts = sorted(
                item for item in names if item.endswith(".data/scripts/generativeqc")
            )
            if len(scripts) != 1:
                msg = f"Expected 1 native CLI launcher script, found {scripts}"
                raise ValueError(msg)
            if not _has_platform_binary_magic(
                archive.read(scripts[0])[:4], wheel_platform
            ):
                msg = f"Expected {expected_magic_label} binary at {scripts[0]}"
                raise ValueError(msg)
            if not _has_platform_binary_magic(
                archive.read("generativeqc/bin/generativeqc")[:4], wheel_platform
            ):
                msg = (
                    f"Expected {expected_magic_label} binary at "
                    "generativeqc/bin/generativeqc"
                )
                raise ValueError(msg)
        elif (
            "generativeqc/bin/generativeqc.exe" in names
            and not _has_platform_binary_magic(
                archive.read("generativeqc/bin/generativeqc.exe")[:4], wheel_platform
            )
        ):
            msg = "Expected PE binary at generativeqc/bin/generativeqc.exe"
            raise ValueError(msg)

        for header in ("generativeqc.h", "generated_method_ids.h"):
            source = repo_root / "include/generativeqc" / header
            installed = f"generativeqc_compiler/assets/include/generativeqc/{header}"
            if installed not in names or archive.read(installed) != source.read_bytes():
                msg = f"Missing or mismatched compiler asset header {installed}"
                raise ValueError(msg)
        for header in (
            "generativeqc.h",
            "generativeqc.hpp",
            "generated_method_ids.h",
            "ks_hessian.h",
        ):
            source = repo_root / "include/generativeqc" / header
            installed = f"generativeqc/include/generativeqc/{header}"
            if installed not in names or archive.read(installed) != source.read_bytes():
                msg = f"Missing or mismatched SDK header {installed}"
                raise ValueError(msg)

        bundled_cuda = sorted(
            item
            for item in names
            if pathlib.PurePosixPath(item).name.startswith(_CUDA_PROVIDER_PREFIXES)
        )
        if bundled_cuda:
            msg = f"Wheel must not bundle CUDA provider DSOs: {bundled_cuda}"
            raise ValueError(msg)

        force_libraries = {
            item
            for item in names
            if item.startswith("generativeqc/lib/libgenerativeqc_stationary_")
            and item.endswith(".so")
        }
        if variant == "cpu":
            if force_libraries:
                msg = f"CPU wheel unexpectedly contains CUDA stationary force DSOs: {sorted(force_libraries)}"
                raise ValueError(msg)
        else:
            force_member = "generativeqc/lib/libgenerativeqc_stationary_force.so"
            if force_libraries != {force_member}:
                msg = (
                    f"Unexpected stationary force libraries: {sorted(force_libraries)}"
                )
                raise ValueError(msg)

        if check_elf and wheel_platform == "linux":
            with tempfile.TemporaryDirectory() as directory:
                temp_dir = pathlib.Path(directory)
                native = temp_dir / "libgenerativeqc.so"
                with (
                    archive.open("generativeqc/lib/libgenerativeqc.so") as payload,
                    native.open("wb") as output,
                ):
                    shutil.copyfileobj(payload, output)
                libraries_to_inspect = [native]

                if variant == "cuda":
                    force = temp_dir / "libgenerativeqc_stationary_force.so"
                    force_member = f"generativeqc/lib/{force.name}"
                    with (
                        archive.open(force_member) as payload,
                        force.open("wb") as output,
                    ):
                        shutil.copyfileobj(payload, output)
                    with force.open("rb") as payload:
                        force_digest = hashlib.file_digest(
                            payload, "sha256"
                        ).hexdigest()
                    exports = {
                        line.split()[0]
                        for line in subprocess.check_output(
                            [
                                "nm",
                                "-D",
                                "--defined-only",
                                "--format=posix",
                                str(force),
                            ],
                            text=True,
                        ).splitlines()
                    }
                    force_manifest_stem = "generativeqc/lib/generativeqc_stationary_"
                    records = {
                        item.removeprefix(force_manifest_stem).removesuffix(
                            ".json"
                        ): json.loads(archive.read(item))
                        for item in names
                        if item.startswith(force_manifest_stem)
                        and item.endswith(".json")
                    }
                    if not {"pbe_rks", "pbe_rks_spd"} <= records.keys():
                        msg = (
                            f"Missing required stationary manifests: {sorted(records)}"
                        )
                        raise ValueError(msg)
                    spd_bases = {
                        item.removesuffix("_spd")
                        for item in records
                        if item.endswith("_spd")
                    }
                    non_spd = {item for item in records if not item.endswith("_spd")}
                    if spd_bases != non_spd:
                        msg = f"Stationary manifest SPD/non-SPD mismatch: {sorted(records)}"
                        raise ValueError(msg)
                    for record_name, manifest in records.items():
                        prefix = f"generativeqc_aot_{record_name}_"
                        if manifest["symbol_prefix"] != prefix:
                            msg = f"Unexpected symbol_prefix for {record_name}"
                            raise ValueError(msg)
                        if manifest["binary_sha256"] != force_digest:
                            msg = f"Stationary force SHA-256 mismatch for {record_name}"
                            raise ValueError(msg)
                        if manifest["binary_bytes"] != force.stat().st_size:
                            msg = f"Stationary force size mismatch for {record_name}"
                            raise ValueError(msg)
                        required_exports = {
                            prefix + "stationary_create",
                            prefix + "stationary_destroy",
                        }
                        if not required_exports <= exports:
                            msg = f"Missing stationary exports for {record_name}"
                            raise ValueError(msg)
                    libraries_to_inspect.append(force)

                dynamic = "\n".join(
                    subprocess.check_output(["readelf", "-d", str(lib)], text=True)
                    for lib in libraries_to_inspect
                )
                for soname in _FORBIDDEN_DT_NEEDED:
                    if f"Shared library: [{soname}]" in dynamic:
                        msg = f"Unexpected direct CUDA DT_NEEDED edge {soname}"
                        raise ValueError(msg)

    with wheel_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return version, digest, size_bytes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify repaired GenerativeQC CPU or CUDA wheel payload."
    )
    parser.add_argument(
        "--wheel-dir",
        type=pathlib.Path,
        default=pathlib.Path("wheelhouse"),
        help="Directory containing exactly one repaired .whl file (unless --wheel is given).",
    )
    parser.add_argument(
        "--wheel",
        type=pathlib.Path,
        default=None,
        help="Explicit path to a single .whl file to verify.",
    )
    parser.add_argument(
        "--variant",
        choices=("cpu", "cuda"),
        required=True,
        help="Wheel variant to validate.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path.cwd(),
        help="Checkout root containing CMakeLists.txt, pyproject.toml, and headers.",
    )
    parser.add_argument(
        "--expected-version",
        default=None,
        help="Override expected PEP 440 wheel Version.",
    )
    parser.add_argument(
        "--expected-tag",
        default=None,
        help="Verify wheel base version matches vX.Y.Z tag.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Optional upper bound on wheel size in bytes (e.g. PyPI 100 MiB cap).",
    )
    parser.add_argument(
        "--write-sha256",
        action="store_true",
        help="Write <wheel_name>.sha256 alongside the wheel.",
    )
    parser.add_argument(
        "--skip-elf-checks",
        action="store_true",
        help="Skip readelf/nm inspection (for synthetic non-ELF test fixtures).",
    )
    args = parser.parse_args(argv)

    try:
        if args.wheel is not None:
            wheel = args.wheel
            if not wheel.is_file():
                msg = f"Wheel file not found: {wheel}"
                raise ValueError(msg)
        else:
            wheels = sorted(args.wheel_dir.glob("*.whl"))
            if len(wheels) != 1:
                msg = f"Expected exactly 1 wheel in {args.wheel_dir}, found {wheels}"
                raise ValueError(msg)
            wheel = wheels[0]
        if args.expected_tag is not None:
            base = parse_cmake_version(args.repo_root / "CMakeLists.txt")
            if args.expected_tag != f"v{base}":
                msg = f"Tag {args.expected_tag} does not match CMake version v{base}"
                raise ValueError(msg)
        version, digest, size_bytes = verify_wheel(
            wheel,
            variant=args.variant,
            repo_root=args.repo_root,
            expected_version=args.expected_version,
            max_bytes=args.max_bytes,
            check_elf=not args.skip_elf_checks,
        )
        if args.write_sha256:
            checksum_path = wheel.with_name(f"{wheel.name}.sha256")
            checksum_path.write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
            print(f"Wrote {checksum_path}")
        print(
            f"Verified {args.variant.upper()} wheel {wheel.name} "
            f"(version={version}, bytes={size_bytes}, sha256={digest})"
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"::error::{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
