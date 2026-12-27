"""Audit all qualified stationary CUDA AOT artifacts in a package directory.

This tool performs no CUDA initialization and never discovers NVCC. It validates
legacy s/p and component-expanded s/p/d artifacts against the same
plan/source/target/binary contract used by public forces, audits native-only
automatic Libxc profiles (``libxc_*``) against ``--native-library`` (and the
generated native registry when auditing a CMake build tree), reports exact
binary/package footprint, and can compare a checkout build directory with an
installed/wheel directory byte-for-byte.
"""

from __future__ import annotations

# Source-tree CLI bootstrap; installed dependencies remain ordinary imports.
import sys as _compiler_sys
from pathlib import Path as _CompilerPath

if __package__ in (None, ""):
    _compiler_sys.path.insert(
        0, str(_CompilerPath(__file__).resolve().parents[1] / "python")
    )

import argparse
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import generativeqc_compiler  # noqa: F401
from generative_compiler.common.provenance import file_hash
from generativeqc_compiler.method.stationary_cuda import (
    AUTOMATIC_STATIONARY_AOT_PROFILE_NAMES,
    AVAILABLE_STATIONARY_AOT_PROFILE_NAMES,
    QUALIFIED_SPD_COMPONENTS,
    QUALIFIED_STATIONARY_AOT_PROFILE_NAMES,
    QUALIFIED_STATIONARY_AOT_PROFILES,
    STATIONARY_AOT_LIBRARY_STEM,
    _profile_stem,
    _qualified_aot_profile,
    load_stationary_aot_artifact,
    stationary_aot_profile_contract_identity,
)

NATIVE_ONLY_STATIONARY_AOT_PROFILE_NAMES = frozenset(
    AUTOMATIC_STATIONARY_AOT_PROFILE_NAMES
)

QUALIFIED_STATIONARY_AOT = tuple(
    (profile.functional, profile.spin, _profile_stem(profile))
    for profile in QUALIFIED_STATIONARY_AOT_PROFILES
)

QUALIFIED_STATIONARY_PACKAGE = tuple(
    (functional, spin, name, None)
    for functional, spin, name in QUALIFIED_STATIONARY_AOT
) + tuple(
    (functional, spin, f"{name}_spd", QUALIFIED_SPD_COMPONENTS)
    for functional, spin, name in QUALIFIED_STATIONARY_AOT
)


@dataclass(frozen=True, slots=True)
class ArtifactAudit:
    name: str
    functional: int
    spin: str
    component_domain: tuple[str, ...] | None
    library: str
    binary_bytes: int
    binary_sha256: str
    source_identity: str
    contract_identity: str
    plan_identity: str
    artifact_key: str
    code_kinds: tuple[str, ...]
    driver_ptx_jit_possible: bool
    driver_ptx_jit_required: bool


@dataclass(frozen=True, slots=True)
class NativeArtifactAudit:
    """Audit record for a native-only (``libxc_*``) stationary AOT profile."""

    name: str
    functional: int
    spin: str
    consumer_profile: str
    library: str
    binary_bytes: int
    binary_sha256: str
    plan_identity: str
    contract_identity: str
    registry_verified: bool
    code_kinds: tuple[str, ...]
    driver_ptx_jit_possible: bool
    driver_ptx_jit_required: bool


@dataclass(frozen=True, slots=True)
class PackageAudit:
    directory: str
    architecture: str
    artifacts: tuple[ArtifactAudit, ...]
    aot_binary_bytes: int
    manifest_bytes: int
    aot_package_bytes: int
    native_library_bytes: int | None
    aot_to_native_ratio: float | None
    native_artifacts: tuple[NativeArtifactAudit, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "artifacts": [asdict(item) for item in self.artifacts],
            "native_artifacts": [asdict(item) for item in self.native_artifacts],
        }


def _inspect_native_registry(directory: Path, profile_names: tuple[str, ...]) -> bool:
    """Verify requested native-only profiles are registered in a build tree.

    Installed wheel directories do not ship generated C++ sources; return False
    there so callers still rely on compiled binary symbol/ELF verification.
    CMake build directories must contain the generated registry and fail closed
    when it is absent or omits a requested profile.
    """

    registry_path = directory / "generated/stationary_force/native_registry.cpp"
    if not registry_path.is_file():
        if (directory / "CMakeCache.txt").is_file():
            raise FileNotFoundError(
                f"CMake build tree is missing generated native stationary registry: {registry_path}"
            )
        return False

    registry_text = registry_path.read_text(encoding="utf-8")
    linked_entries = re.findall(
        r"&native_stationary_profile_([a-z0-9_]+)\(\)", registry_text
    )
    if len(linked_entries) != len(set(linked_entries)):
        raise ValueError("duplicate CUDA stationary graph in generated native registry")
    linked = set(linked_entries)
    missing = [name for name in profile_names if name not in linked]
    if missing:
        raise ValueError(
            "generated native stationary registry is missing profile(s): "
            + ", ".join(missing)
        )
    return True


def _inspect_automatic_point_sources(
    directory: Path, functional_code: int
) -> tuple[str, ...]:
    """Verify generated automatic XC CUDA shards and return exact point ELF markers."""

    shard_dir = directory / "generated/libxc_semilocal_cuda"
    if not shard_dir.is_dir():
        if (directory / "CMakeCache.txt").is_file():
            raise FileNotFoundError(
                f"CMake build tree is missing generated automatic XC CUDA directory: {shard_dir}"
            )
        return ()

    case_pattern = re.compile(
        rf"case\s+0x{functional_code:x}U:\s*return\s+&cuda_xc_detail::([a-z0-9_]+)::program;"
    )
    # The generator and CMake both name numbered translation units this way.
    # The unnumbered registry is a dispatcher and cannot prove a point binding.
    shard_name = re.compile(r"generated_libxc_semilocal_cuda_[0-9]+\.cu")
    shards = sorted(
        path for path in shard_dir.glob("*.cu") if shard_name.fullmatch(path.name)
    )
    if not shards:
        raise FileNotFoundError(
            f"no generated automatic XC CUDA shard translation units in {shard_dir}"
        )
    for shard_path in shards:
        text = shard_path.read_text(encoding="utf-8")
        match = case_pattern.search(text)
        if match is None:
            continue
        provider = match.group(1)
        program_pattern = re.compile(
            rf"namespace\s+(?:generativeqc::dft::cuda_xc_detail::)?{re.escape(provider)}\s*\{{(?:(?!\bnamespace\s).)*?"
            r"const\s+CudaXcPointProgram\s+program\s*\{(.*?)\};",
            re.DOTALL,
        )
        program_match = program_pattern.search(text)
        if program_match is None or "&launch_stationary" not in program_match.group(1):
            raise ValueError(
                f"generated automatic XC CUDA shard {shard_path.name} does not bind "
                f"&launch_stationary for functional 0x{functional_code:x}"
            )
        markers: list[str] = [provider]
        after_stationary = program_match.group(1).split("&launch_stationary", 1)[1]
        for ident in dict.fromkeys(re.findall(r'"([0-9a-f]{64})"', after_stationary)):
            markers.append(f"executable_{ident}")
            markers.append(f"parameter_family_{ident}")
        return tuple(markers)

    raise ValueError(
        f"generated automatic XC CUDA shards do not register functional 0x{functional_code:x}"
    )


def _read_native_library_symbols(native_library: Path) -> str:
    """List demangled defined symbols in a native shared library without CUDA init."""

    last_error = ""
    for extra_args in ((), ("--dynamic",)):
        result = subprocess.run(
            ["nm", *extra_args, "--demangle", "--defined-only", str(native_library)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        stdout = result.stdout.strip()
        if result.returncode == 0 and stdout:
            return result.stdout
        last_error = (result.stderr or result.stdout).strip()
    raise RuntimeError(
        f"failed to inspect defined symbols in {native_library}: {last_error or 'no symbols'}"
    )


def _inspect_native_cubin_symbols(
    native_library: Path,
    *,
    architecture: str,
    cuobjdump: Path | None = None,
) -> tuple[str | None, bool]:
    """Inspect embedded CUDA ELF symbols and PTX presence via cuobjdump.

    Returns ``(None, False)`` when ``cuobjdump`` is not explicitly supplied and
    not on ``PATH``, allowing callers to fail closed when native cubin evidence
    is required without discovering NVCC.
    """

    if cuobjdump is not None:
        tool = Path(cuobjdump).resolve()
        if not tool.is_file():
            raise FileNotFoundError(f"cuobjdump executable does not exist: {tool}")
    else:
        found = shutil.which("cuobjdump")
        if found is None:
            return None, False
        tool = Path(found)

    elf_run = subprocess.run(
        [
            str(tool),
            "--dump-elf-symbols",
            "-arch",
            architecture,
            str(native_library),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if elf_run.returncode == 0:
        elf_symbols = elf_run.stdout
    elif "does not contain device code" in elf_run.stderr.lower():
        elf_symbols = ""
    else:
        raise RuntimeError(
            f"cuobjdump --dump-elf-symbols failed for {native_library} ({architecture}): "
            f"{(elf_run.stderr or elf_run.stdout).strip()}"
        )

    ptx_run = subprocess.run(
        [str(tool), "--list-ptx", str(native_library)],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    if ptx_run.returncode == 0:
        has_ptx = "PTX file" in ptx_run.stdout
    elif "does not contain" in ptx_run.stderr.lower():
        has_ptx = False
    else:
        raise RuntimeError(
            f"cuobjdump --list-ptx failed for {native_library}: "
            f"{(ptx_run.stderr or ptx_run.stdout).strip()}"
        )

    return elf_symbols, has_ptx


def _compiler_point_cubin_markers(
    profile_name: str,
    *,
    functional_code: int,
    is_range_point: bool,
) -> tuple[str, ...]:
    """Derive exact XC point ELF markers from compiler metadata (for installed wheels)."""

    if is_range_point:
        return (f"range_{functional_code:x}_point_provider",)

    from generativeqc_compiler.xc.automatic_cuda_package import automatic_cuda_package
    from generativeqc_compiler.xc.automatic_semilocal import automatic_registry_entries

    matches = [
        entry for entry in automatic_registry_entries() if entry.code == functional_code
    ]
    if len(matches) != 1:
        raise ValueError(
            f"cannot resolve unique automatic XC registry entry for {profile_name} "
            f"(functional 0x{functional_code:x})"
        )
    entry = matches[0]
    workers, _ = automatic_cuda_package((entry.name,), (profile_name,))
    markers: list[str] = [f"automatic_{entry.name.lower()}_point_provider"]
    for ident, worker in workers.items():
        if worker.stationary:
            markers.append(f"executable_{ident}")
            markers.append(f"parameter_family_{ident}")
    return tuple(dict.fromkeys(markers))


def _native_profile_has_cubin(
    elf_symbols: str,
    *,
    consumer_profile: str,
    point_markers: tuple[str, ...],
) -> bool:
    """Require target-architecture cubin ELF for both force consumer and requested XC point."""

    force_prefix = f"generativeqc_native_{consumer_profile}_"
    if force_prefix not in elf_symbols or not point_markers:
        return False

    return any(
        "stationary_evaluate_points" in line
        and any(marker in line for marker in point_markers)
        for line in elf_symbols.splitlines()
    )


def _audit_native_only_profiles(
    directory: Path,
    *,
    architecture: str,
    native_library: Path | None,
    profiles: tuple[Any, ...],
    cuobjdump: Path | None = None,
) -> tuple[NativeArtifactAudit, ...]:
    """Audit automatic Libxc (``libxc_*``) profiles linked directly into libgenerativeqc."""

    profile_names = tuple(_profile_stem(profile) for profile in profiles)
    if native_library is None:
        raise ValueError(
            "native-only stationary AOT profile(s) execute only through the native "
            "library and require --native-library: " + ", ".join(profile_names)
        )

    from generativeqc_compiler.method.host_range_point import points as range_points
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_shared_group,
    )

    registry_verified = _inspect_native_registry(directory, profile_names)
    symbols = _read_native_library_symbols(native_library)
    if "generativeqc::dft::cuda_stationary_bindings()" not in symbols:
        raise ValueError(
            f"native library {native_library} is missing generativeqc::dft::cuda_stationary_bindings()"
        )
    if "generativeqc::dft::generated::automatic_cuda_point_entry(" not in symbols:
        raise ValueError(
            f"native library {native_library} is missing automatic_cuda_point_entry()"
        )

    range_codes = frozenset(item.code for item in range_points())
    elf_symbols, has_ptx = _inspect_native_cubin_symbols(
        native_library, architecture=architecture, cuobjdump=cuobjdump
    )
    binary_bytes = native_library.stat().st_size
    binary_sha256 = file_hash(native_library)
    library_str = str(native_library)

    records: list[NativeArtifactAudit] = []
    for profile in profiles:
        name = _profile_stem(profile)
        profile_symbol = f"generativeqc::dft::native_stationary_profile_{name}()"
        if profile_symbol not in symbols:
            raise ValueError(
                f"native library {native_library} is missing native stationary profile symbol {profile_symbol}"
            )

        shared_group = native_stationary_shared_group(name)
        shared_symbol = f"generativeqc::dft::native_stationary_profile_{shared_group}()"
        consumer_profile = shared_group if shared_symbol in symbols else name

        is_range_point = profile.functional in range_codes
        if is_range_point:
            point_launcher = (
                f"generativeqc::dft::cuda_xc_detail::"
                f"range_{profile.functional:x}_point_provider::launch_stationary("
            )
            if point_launcher not in symbols:
                raise ValueError(
                    f"native library {native_library} is missing stationary range-XC "
                    f"launcher {point_launcher} for {name}"
                )
        elif "generativeqc::dft::generated::automatic_cuda_point_shard_" not in symbols:
            raise ValueError(
                f"native library {native_library} was built without automatic XC CUDA "
                f"shards required by {name}"
            )

        point_markers = _inspect_automatic_point_sources(directory, profile.functional)

        if elf_symbols is None:
            code_kinds: tuple[str, ...] = ()
            driver_ptx_jit_possible = False
            driver_ptx_jit_required = True
        else:
            if not point_markers:
                point_markers = _compiler_point_cubin_markers(
                    name,
                    functional_code=profile.functional,
                    is_range_point=is_range_point,
                )
            has_cubin = _native_profile_has_cubin(
                elf_symbols,
                consumer_profile=consumer_profile,
                point_markers=point_markers,
            )
            kinds: list[str] = []
            if has_cubin:
                kinds.append("cubin")
            if has_ptx:
                kinds.append("ptx")
            code_kinds = tuple(kinds)
            driver_ptx_jit_possible = has_ptx
            driver_ptx_jit_required = not has_cubin

        records.append(
            NativeArtifactAudit(
                name=name,
                functional=profile.functional,
                spin=profile.spin,
                consumer_profile=consumer_profile,
                library=library_str,
                binary_bytes=binary_bytes,
                binary_sha256=binary_sha256,
                plan_identity=profile.plan.identity,
                contract_identity=stationary_aot_profile_contract_identity(name),
                registry_verified=registry_verified,
                code_kinds=code_kinds,
                driver_ptx_jit_possible=driver_ptx_jit_possible,
                driver_ptx_jit_required=driver_ptx_jit_required,
            )
        )

    return tuple(records)


def audit_stationary_aot_directory(
    directory: Path,
    *,
    architecture: str,
    native_library: Path | None = None,
    profiles: tuple[str, ...] | None = None,
    cuobjdump: Path | None = None,
) -> PackageAudit:
    """Validate a declared bounded profile inventory (the full catalog by default).

    Legacy packaged profiles require both s/p and s/p/d bundle domains. Native-only
    automatic Libxc profiles (``libxc_*``) are never packaged into the legacy
    Python stationary DSO bundle and are verified against ``native_library`` (and
    the generated native registry when auditing a build tree). Never infer
    coverage from files present: doing so would hide missing artifacts.
    """

    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"stationary AOT directory does not exist: {directory}")
    if type(architecture) is not str or not architecture.startswith("sm_"):
        raise ValueError("architecture must be an sm_XX identity")

    bundle_names = {
        f"lib{STATIONARY_AOT_LIBRARY_STEM}.so",
        f"lib{STATIONARY_AOT_LIBRARY_STEM}.dylib",
        f"{STATIONARY_AOT_LIBRARY_STEM}.dll",
    }
    binaries = {
        path.name
        for pattern in (
            "libgenerativeqc_stationary_*.so",
            "libgenerativeqc_stationary_*.dylib",
            "generativeqc_stationary_*.dll",
        )
        for path in directory.glob(pattern)
    }
    if binaries - bundle_names or len(binaries & bundle_names) > 1:
        raise ValueError(
            "unexpected stationary CUDA libraries: " + ", ".join(sorted(binaries))
        )

    resolved_native_library: Path | None = None
    native_bytes = None
    if native_library is not None:
        resolved_native_library = Path(native_library).resolve()
        if not resolved_native_library.is_file():
            raise FileNotFoundError(
                f"native GenerativeQC library does not exist: {resolved_native_library}"
            )
        native_bytes = resolved_native_library.stat().st_size

    records = []
    manifest_bytes = 0
    selected = QUALIFIED_STATIONARY_AOT_PROFILE_NAMES if profiles is None else profiles
    selected_profiles = tuple(
        _qualified_aot_profile(name) for name in dict.fromkeys(selected)
    )
    legacy_profiles = tuple(
        profile
        for profile in selected_profiles
        if _profile_stem(profile) not in NATIVE_ONLY_STATIONARY_AOT_PROFILE_NAMES
    )
    native_only_profiles = tuple(
        profile
        for profile in selected_profiles
        if _profile_stem(profile) in NATIVE_ONLY_STATIONARY_AOT_PROFILE_NAMES
    )

    inventory = tuple(
        (profile.functional, profile.spin, _profile_stem(profile) + suffix, domain)
        for suffix, domain in (("", None), ("_spd", QUALIFIED_SPD_COMPONENTS))
        for profile in legacy_profiles
    )
    for functional, spin, name, component_domain in inventory:
        profile_name = name.removesuffix("_spd")
        plan = _qualified_aot_profile(profile_name).plan
        artifact = load_stationary_aot_artifact(
            directory,
            functional=functional,
            spin=spin,
            plan=plan,
            architecture=architecture,
            component_domain=component_domain,
        )
        metadata = artifact.metadata
        manifest = directory / f"generativeqc_stationary_{name}.json"
        manifest_bytes += manifest.stat().st_size
        code_kinds = tuple(metadata["identity"]["target"]["code_kinds"])
        records.append(
            ArtifactAudit(
                name=name,
                functional=functional,
                spin=spin,
                component_domain=component_domain,
                library=str(Path(artifact.library).resolve()),
                binary_bytes=Path(artifact.library).stat().st_size,
                binary_sha256=metadata["binary_sha256"],
                source_identity=metadata["source_identity"],
                contract_identity=metadata["contract_identity"],
                plan_identity=metadata["plan_identity"],
                artifact_key=metadata["key"],
                code_kinds=code_kinds,
                driver_ptx_jit_possible=metadata["driver_ptx_jit_possible"],
                driver_ptx_jit_required=metadata["driver_ptx_jit_required"],
            )
        )

    native_records = (
        _audit_native_only_profiles(
            directory,
            architecture=architecture,
            native_library=resolved_native_library,
            profiles=native_only_profiles,
            cuobjdump=cuobjdump,
        )
        if native_only_profiles
        else ()
    )

    aot_binary_bytes = sum(
        {record.library: record.binary_bytes for record in records}.values()
    )
    ratio = aot_binary_bytes / native_bytes if native_bytes else None

    return PackageAudit(
        directory=str(directory),
        architecture=architecture,
        artifacts=tuple(records),
        aot_binary_bytes=aot_binary_bytes,
        manifest_bytes=manifest_bytes,
        aot_package_bytes=aot_binary_bytes + manifest_bytes,
        native_library_bytes=native_bytes,
        aot_to_native_ratio=ratio,
        native_artifacts=native_records,
    )


def assert_native_cubin_path(package: PackageAudit) -> None:
    """Require every qualified artifact to execute without driver PTX JIT."""

    missing = [
        item.name
        for item in (*package.artifacts, *package.native_artifacts)
        if "cubin" not in item.code_kinds or item.driver_ptx_jit_required
    ]
    if missing:
        raise ValueError(
            "stationary AOT package lacks a native cubin path for: "
            + ", ".join(sorted(missing))
        )


def assert_same_artifact_identity(
    checkout: PackageAudit, installed: PackageAudit
) -> None:
    """Require checkout and installed layouts to carry identical AOT artifacts."""

    if checkout.architecture != installed.architecture:
        raise ValueError("stationary AOT comparison architecture mismatch")
    left = {
        item.name: (
            item.binary_sha256,
            item.source_identity,
            item.contract_identity,
            item.plan_identity,
            item.artifact_key,
            item.code_kinds,
        )
        for item in checkout.artifacts
    }
    right = {
        item.name: (
            item.binary_sha256,
            item.source_identity,
            item.contract_identity,
            item.plan_identity,
            item.artifact_key,
            item.code_kinds,
        )
        for item in installed.artifacts
    }
    left_native = {
        item.name: (
            item.binary_sha256,
            item.consumer_profile,
            item.contract_identity,
            item.plan_identity,
            item.code_kinds,
        )
        for item in checkout.native_artifacts
    }
    right_native = {
        item.name: (
            item.binary_sha256,
            item.consumer_profile,
            item.contract_identity,
            item.plan_identity,
            item.code_kinds,
        )
        for item in installed.native_artifacts
    }
    if left != right or left_native != right_native:
        changed = sorted(
            {
                name
                for name in set(left) | set(right)
                if left.get(name) != right.get(name)
            }
            | {
                name
                for name in set(left_native) | set(right_native)
                if left_native.get(name) != right_native.get(name)
            }
        )
        raise ValueError(
            "installed stationary AOT identity differs from checkout: "
            + ", ".join(changed)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--compare-directory", type=Path)
    parser.add_argument("--compare-native-library", type=Path)
    parser.add_argument(
        "--cuobjdump",
        type=Path,
        help="Optional explicit cuobjdump path for native-only (libxc_*) cubin inspection",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile",
        action="append",
        choices=AVAILABLE_STATIONARY_AOT_PROFILE_NAMES,
        help="Repeat for a deliberately bounded package inventory; default is the full catalog",
    )
    parser.add_argument(
        "--require-native-cubin",
        action="store_true",
        help="fail if any qualified artifact would require driver PTX JIT",
    )
    args = parser.parse_args()

    primary = audit_stationary_aot_directory(
        args.directory,
        architecture=args.architecture,
        native_library=args.native_library,
        profiles=None if args.profile is None else tuple(args.profile),
        cuobjdump=args.cuobjdump,
    )
    if args.require_native_cubin:
        assert_native_cubin_path(primary)
    payload: dict[str, Any] = {"primary": primary.to_payload()}
    if args.compare_directory is not None:
        installed = audit_stationary_aot_directory(
            args.compare_directory,
            architecture=args.architecture,
            native_library=args.compare_native_library,
            profiles=None if args.profile is None else tuple(args.profile),
            cuobjdump=args.cuobjdump,
        )
        assert_same_artifact_identity(primary, installed)
        if args.require_native_cubin:
            assert_native_cubin_path(installed)
        payload["comparison"] = installed.to_payload()
        payload["identity_match"] = True

    text = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)


if __name__ == "__main__":
    main()
