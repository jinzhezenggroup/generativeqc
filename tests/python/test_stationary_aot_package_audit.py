import ctypes
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tools import audit_stationary_aot_package as audit

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_packaged_entry_namespaces_dispatch_to_distinct_symbols(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    from generativeqc._stationary_cuda_policies import _PackagedStationarySymbols
    from generativeqc_compiler.method.stationary_cuda import (
        stationary_aot_symbol_prefix,
    )

    source = tmp_path / "force.cpp"
    source.write_text(
        'extern "C" int generativeqc_aot_pbe_rks_stationary_metrics() { return 1; }\n'
        'extern "C" int generativeqc_aot_pbe_uks_stationary_metrics() { return 2; }\n'
        'extern "C" int generativeqc_aot_pbe_rks_spd_stationary_metrics() { return 3; }\n'
        'extern "C" int stationary_metrics() { return 4; }\n'
    )
    library = tmp_path / "libgenerativeqc_stationary_force.so"
    native_cxx.build_shared([source], library)
    binary = ctypes.CDLL(str(library))
    for expected, record in enumerate(("pbe_rks", "pbe_uks", "pbe_rks_spd"), start=1):
        abi = _PackagedStationarySymbols(binary, stationary_aot_symbol_prefix(record))
        assert abi.stationary_metrics() == expected
    missing = _PackagedStationarySymbols(
        binary, stationary_aot_symbol_prefix("pbe_uks_spd")
    )
    with pytest.raises(AttributeError, match="pbe_uks_spd_stationary_metrics"):
        missing.stationary_metrics()


def _fake_loader(
    directory: Path,
    *,
    functional: int,
    spin: str,
    plan: object,
    component_domain: tuple[str, ...] | None = None,
    **_: object,
) -> object:
    matches = [
        profile
        for profile in audit.QUALIFIED_STATIONARY_AOT_PROFILES
        if profile.functional == functional
        and profile.spin == spin
        and profile.plan.identity == plan.identity
    ]
    assert len(matches) == 1
    base = audit._profile_stem(matches[0])
    name = base if component_domain is None else f"{base}_spd"
    library = directory / "libgenerativeqc_stationary_force.so"
    metadata = {
        "binary_sha256": "shared-binary",
        "source_identity": f"source-{name}",
        "contract_identity": f"contract-{name}",
        "plan_identity": f"plan-{name}",
        "key": f"key-{name}",
        "identity": {"target": {"code_kinds": ["cubin"]}},
        "driver_ptx_jit_possible": False,
        "driver_ptx_jit_required": False,
    }
    return SimpleNamespace(library=library, metadata=metadata)


def _layout(root: Path, *, binary_size: int = 10) -> None:
    root.mkdir()
    (root / "libgenerativeqc_stationary_force.so").write_bytes(b"x" * binary_size)
    for _, _, name, _ in audit.QUALIFIED_STATIONARY_PACKAGE:
        (root / f"generativeqc_stationary_{name}.json").write_bytes(b"{}\n")


def test_package_audit_reports_complete_legacy_and_component_footprint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "build"
    _layout(root, binary_size=10)
    native = root / "libgenerativeqc.so"
    native.write_bytes(b"n" * 120)
    monkeypatch.setattr(audit, "load_stationary_aot_artifact", _fake_loader)

    result = audit.audit_stationary_aot_directory(
        root, architecture="sm_120", native_library=native
    )

    count = 2 * len(audit.QUALIFIED_STATIONARY_AOT_PROFILES)
    assert len(result.artifacts) == count
    assert result.aot_binary_bytes == 10
    assert result.manifest_bytes == 3 * count
    assert result.aot_package_bytes == 10 + 3 * count
    assert result.native_library_bytes == 120
    assert result.aot_to_native_ratio == pytest.approx(10 / 120)
    assert sum(item.component_domain is None for item in result.artifacts) == count // 2
    assert (
        sum(item.component_domain is not None for item in result.artifacts)
        == count // 2
    )
    assert {
        "pbe0_rks",
        "pbe0_uks",
        "b3lyp_rks",
        "b3lyp_uks",
        "m06_2x_rks",
        "m06_2x_uks",
    } <= {item.name for item in result.artifacts}
    assert all(item.code_kinds == ("cubin",) for item in result.artifacts)
    assert not any(item.driver_ptx_jit_required for item in result.artifacts)


def test_package_audit_checks_both_domains_of_a_declared_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "subset"
    _layout(root)
    monkeypatch.setattr(audit, "load_stationary_aot_artifact", _fake_loader)
    result = audit.audit_stationary_aot_directory(
        root, architecture="sm_120", profiles=("pbe0_rks", "pbe0_rks")
    )
    assert {item.name for item in result.artifacts} == {"pbe0_rks", "pbe0_rks_spd"}
    assert len(result.artifacts) == 2
    with pytest.raises(ValueError, match="unknown stationary AOT profile"):
        audit.audit_stationary_aot_directory(
            root, architecture="sm_120", profiles=("unknown_rks",)
        )


def test_checkout_and_installed_identity_must_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkout = tmp_path / "checkout"
    installed = tmp_path / "installed"
    _layout(checkout)
    _layout(installed)
    monkeypatch.setattr(audit, "load_stationary_aot_artifact", _fake_loader)

    left = audit.audit_stationary_aot_directory(checkout, architecture="sm_120")
    right = audit.audit_stationary_aot_directory(installed, architecture="sm_120")
    audit.assert_same_artifact_identity(left, right)

    changed = list(right.artifacts)
    changed[0] = replace(changed[0], binary_sha256="repaired-wheel-binary")
    mismatch = replace(right, artifacts=tuple(changed))
    with pytest.raises(ValueError, match="lda_rks"):
        audit.assert_same_artifact_identity(left, mismatch)


def test_native_cubin_gate_rejects_ptx_only_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "build"
    _layout(root)
    monkeypatch.setattr(audit, "load_stationary_aot_artifact", _fake_loader)

    package = audit.audit_stationary_aot_directory(root, architecture="sm_120")
    changed = list(package.artifacts)
    changed[0] = replace(
        changed[0],
        code_kinds=("ptx",),
        driver_ptx_jit_possible=True,
        driver_ptx_jit_required=True,
    )
    ptx_only = replace(package, artifacts=tuple(changed))

    with pytest.raises(ValueError, match="lda_rks"):
        audit.assert_native_cubin_path(ptx_only)


def test_package_audit_cli_runs_from_uninstalled_checkout(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(root / "tools/audit_stationary_aot_package.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--require-native-cubin" in result.stdout


def test_package_audit_rejects_real_loader_integrity_failures(tmp_path: Path) -> None:
    import json

    from generative_compiler.common.provenance import file_hash
    from generativeqc_compiler.method.stationary_cuda import (
        STATIONARY_AOT_BUNDLE_SCHEMA,
        stationary_aot_manifest_integrity,
        stationary_aot_profile_contract_identity,
        stationary_aot_symbol_prefix,
    )

    root = tmp_path / "actual-loader"
    root.mkdir()
    library = root / "libgenerativeqc_stationary_force.so"
    library.write_bytes(b"opaque audit fixture")
    for functional, spin, name, component_domain in audit.QUALIFIED_STATIONARY_PACKAGE:
        profile_name = name.removesuffix("_spd")
        profile = audit._qualified_aot_profile(profile_name)
        plan = profile.plan
        metadata = {
            "schema": STATIONARY_AOT_BUNDLE_SCHEMA,
            "symbol_prefix": stationary_aot_symbol_prefix(name),
            "functional": functional,
            "spin": spin,
            "plan_identity": plan.identity,
            "weight_programs": {
                name: "0" * 64
                for name in (
                    "one_electron",
                    "coulomb",
                    "overlap_pulay",
                    *(("exact_exchange",) if plan.exchange is not None else ()),
                )
            },
            "partition_iterations": 3,
            "architectures": ["sm_120"],
            "code_objects": [{"architecture": "sm_120", "kind": "cubin"}],
            "contract_identity": stationary_aot_profile_contract_identity(
                profile_name, component_domain=component_domain
            ),
            "source_identity": f"opaque-fixture-{name}",
            "binary_sha256": file_hash(library),
            "binary_bytes": library.stat().st_size,
            "compile_contract": {"fp64": True, "fmad": False},
        }
        if component_domain is not None:
            metadata.update(
                {
                    "component_domain": list(component_domain),
                    "primitive_shard_width": 16,
                    "primitive_shards": 23,
                }
            )
        metadata["manifest_integrity_sha256"] = stationary_aot_manifest_integrity(
            metadata
        )
        (root / f"generativeqc_stationary_{name}.json").write_text(json.dumps(metadata))
    result = audit.audit_stationary_aot_directory(root, architecture="sm_120")
    assert len(result.artifacts) == 2 * len(audit.QUALIFIED_STATIONARY_AOT_PROFILES)
    audit.assert_native_cubin_path(result)
    original = library.read_bytes()
    library.write_bytes(b"X" + original[1:])
    with pytest.raises(ValueError, match="binary integrity"):
        audit.audit_stationary_aot_directory(root, architecture="sm_120")
    library.write_bytes(original)
    manifest = root / "generativeqc_stationary_pbe_uks.json"
    metadata = json.loads(manifest.read_text())
    metadata["contract_identity"] = "foreign-contract"
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="contract_identity"):
        audit.audit_stationary_aot_directory(root, architecture="sm_120")


def test_package_audit_rejects_old_duplicate_libraries(tmp_path: Path) -> None:
    root = tmp_path / "mixed"
    _layout(root)
    (root / "libgenerativeqc_stationary_pbe_rks.so").write_bytes(b"old sidecar")
    with pytest.raises(ValueError, match="unexpected stationary CUDA libraries"):
        audit.audit_stationary_aot_directory(root, architecture="sm_120")


def _build_native_stationary_fixture(
    tmp_path: Path,
    native_cxx: "NativeCxx",
    *,
    profile: str,
    shared_group: str | None = None,
    include_profile_symbol: bool = True,
    include_range_launcher: bool = True,
    functional_code: int = 262154,
) -> Path:
    """Compile a minimal shared library exporting native stationary C++ symbols."""

    lines = [
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace generativeqc::dft {",
        "struct CudaStationaryBinding { const char* name; };",
        "struct CudaXcPointProgram { std::uint32_t code; };",
        "int cuda_stationary_bindings() { return 1; }",
    ]
    if shared_group is not None:
        lines.append(
            f"const CudaStationaryBinding& native_stationary_profile_{shared_group}() {{"
            f' static const CudaStationaryBinding b{{"{shared_group}"}}; return b; }}'
        )
    if include_profile_symbol:
        lines.append(
            f"const CudaStationaryBinding& native_stationary_profile_{profile}() {{"
            f' static const CudaStationaryBinding b{{"{profile}"}}; return b; }}'
        )
    lines.extend(
        [
            "namespace generated {",
            "const CudaXcPointProgram* automatic_cuda_point_entry(std::uint32_t) { return nullptr; }",
            "}  // namespace generated",
        ]
    )
    if include_range_launcher:
        lines.extend(
            [
                f"namespace cuda_xc_detail::range_{functional_code:x}_point_provider {{",
                "void launch_stationary(void*, const double*, std::size_t, std::size_t, void*, int*, const int*) {}",
                "}  // namespace cuda_xc_detail",
            ]
        )
    lines.append("}  // namespace generativeqc::dft")
    source = tmp_path / f"{profile}_native_fixture.cpp"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    library = tmp_path / "libgenerativeqc.so"
    native_cxx.build_shared([source], library)
    return library


def _write_native_build_metadata(
    root: Path,
    *,
    profiles: tuple[str, ...],
    functional_code: int = 262154,
    bind_stationary: bool = True,
) -> None:
    """Write minimal CMake build-tree registry and automatic XC shard files."""

    (root / "CMakeCache.txt").write_text(
        "GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA:BOOL=ON\n", encoding="utf-8"
    )
    registry_dir = root / "generated/stationary_force"
    registry_dir.mkdir(parents=True, exist_ok=True)
    entries = "\n".join(
        f"    &native_stationary_profile_{name}()," for name in profiles
    )
    (registry_dir / "native_registry.cpp").write_text(
        "namespace generativeqc::dft {\n"
        "static const void* bindings[] = {\n"
        f"{entries}\n"
        "};\n}\n",
        encoding="utf-8",
    )
    shard_dir = root / "generated/libxc_semilocal_cuda"
    shard_dir.mkdir(parents=True, exist_ok=True)
    launcher = "&launch_stationary" if bind_stationary else "nullptr"
    (shard_dir / "generated_libxc_semilocal_cuda_0.cu").write_text(
        f"namespace generativeqc::dft::cuda_xc_detail::range_{functional_code:x}_point_provider {{\n"
        "const CudaXcPointProgram program{\n"
        f'    "WB97X", "science", "id", 0x{functional_code:x}U, 7U, 1U, 4,\n'
        f'    &launch, &launch_batch, {{}}, "science", nullptr, {launcher}}};\n'
        "}\n"
        "namespace generativeqc::dft::generated {\n"
        "const CudaXcPointProgram* automatic_cuda_point_shard_0(std::uint32_t code) noexcept {\n"
        "  switch (code) {\n"
        f"    case 0x{functional_code:x}U: return &cuda_xc_detail::range_{functional_code:x}_point_provider::program;\n"
        "    default: return nullptr;\n"
        "  }\n}\n}\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("contents", (None, "", "// no matching functional"))
def test_automatic_point_source_audit_rejects_missing_or_malformed_units(
    tmp_path: Path, contents: str | None
) -> None:
    (tmp_path / "CMakeCache.txt").touch()
    shard_dir = tmp_path / "generated/libxc_semilocal_cuda"
    if contents is None:
        with pytest.raises(
            FileNotFoundError, match="missing generated automatic XC CUDA directory"
        ):
            audit._inspect_automatic_point_sources(tmp_path, 262154)
        shard_dir.mkdir(parents=True)
        (shard_dir / "generated_libxc_semilocal_cuda_registry.cpp").touch()
        (shard_dir / "generated_libxc_semilocal_cuda_0_copy.cu").touch()
        with pytest.raises(
            FileNotFoundError, match="no generated automatic XC CUDA shard"
        ):
            audit._inspect_automatic_point_sources(tmp_path, 262154)
    else:
        shard_dir.mkdir(parents=True)
        (shard_dir / "generated_libxc_semilocal_cuda_3.cu").write_text(
            contents, encoding="utf-8"
        )
        with pytest.raises(ValueError, match="do not register functional 0x4000a"):
            audit._inspect_automatic_point_sources(tmp_path, 262154)


def test_package_audit_accepts_mixed_legacy_and_native_only_libxc_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Issue #3512: mixed legacy + native-only libxc_* profiles audit cleanly."""
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_shared_group,
    )

    profile = "libxc_262154_rks"
    shared_group = native_stationary_shared_group(profile)
    root = tmp_path / "build"
    _layout(root)
    _write_native_build_metadata(root, profiles=("b3lyp_rks", "wb97mv_rks", profile))
    native = _build_native_stationary_fixture(
        root, native_cxx, profile=profile, shared_group=shared_group
    )
    monkeypatch.setattr(audit, "load_stationary_aot_artifact", _fake_loader)
    monkeypatch.setattr(
        audit,
        "_inspect_native_cubin_symbols",
        lambda *_args, **_kwargs: (
            (
                f"STT_FUNC _Z38generativeqc_native_{shared_group}_geometryv\n"
                "STT_FUNC _ZN12generativeqc3dft14cuda_xc_detail23range_4000a_point_provider"
                "26stationary_evaluate_pointsILi4ENS2_15range_4000a_ptrEEEvv\n"
            ),
            False,
        ),
    )

    result = audit.audit_stationary_aot_directory(
        root,
        architecture="sm_90",
        native_library=native,
        profiles=("b3lyp_rks", "wb97mv_rks", profile),
    )

    assert {item.name for item in result.artifacts} == {
        "b3lyp_rks",
        "b3lyp_rks_spd",
        "wb97mv_rks",
        "wb97mv_rks_spd",
    }
    assert len(result.native_artifacts) == 1
    native_item = result.native_artifacts[0]
    assert native_item.name == profile
    assert native_item.functional == 262154
    assert native_item.spin == "unpolarized"
    assert native_item.consumer_profile == shared_group
    assert native_item.registry_verified is True
    assert native_item.code_kinds == ("cubin",)
    assert native_item.driver_ptx_jit_required is False
    audit.assert_native_cubin_path(result)

    # Installed wheel directory has no generated C++ registry but matches binary identity.
    installed = tmp_path / "installed"
    _layout(installed)
    installed_native = installed / "libgenerativeqc.so"
    installed_native.write_bytes(native.read_bytes())
    installed_audit = audit.audit_stationary_aot_directory(
        installed,
        architecture="sm_90",
        native_library=installed_native,
        profiles=("b3lyp_rks", "wb97mv_rks", profile),
    )
    assert installed_audit.native_artifacts[0].registry_verified is False
    audit.assert_same_artifact_identity(result, installed_audit)

    # A changed native library hash in the installed wheel must fail identity comparison.
    mismatched_native = replace(
        installed_audit,
        native_artifacts=(
            replace(
                installed_audit.native_artifacts[0], binary_sha256="repaired-native"
            ),
        ),
    )
    with pytest.raises(ValueError, match=profile):
        audit.assert_same_artifact_identity(result, mismatched_native)


def test_package_audit_accepts_semilocal_automatic_libxc_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Semilocal automatic Libxc entries (non-range) audit via shard + cubin symbols."""
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_shared_group,
    )
    from generativeqc_compiler.xc.automatic_semilocal import automatic_registry_entries

    entry = automatic_registry_entries()[0]
    profile = f"libxc_{entry.code}_rks"
    shared_group = native_stationary_shared_group(profile)
    provider = f"automatic_{entry.name.lower()}_point_provider"
    worker_ident = "a" * 64
    foreign_ident = "b" * 64

    root = tmp_path / "semilocal-auto"
    root.mkdir()
    (root / "CMakeCache.txt").write_text(
        "GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA:BOOL=ON\n", encoding="utf-8"
    )
    registry_dir = root / "generated/stationary_force"
    registry_dir.mkdir(parents=True)
    (registry_dir / "native_registry.cpp").write_text(
        "namespace generativeqc::dft {\n"
        f"static const void* bindings[] = {{ &native_stationary_profile_{profile}() }};\n"
        "}\n",
        encoding="utf-8",
    )
    shard_dir = root / "generated/libxc_semilocal_cuda"
    shard_dir.mkdir(parents=True)
    (shard_dir / "generated_libxc_semilocal_cuda_0.cu").write_text(
        f"namespace generativeqc::dft::cuda_xc_detail::{provider} {{\n"
        "const CudaXcPointProgram program{\n"
        f'    "{entry.name}", "expr", "id", {entry.code}U, 1U, 1U, 1,\n'
        f'    &launch, &launch_batch, {{}}, "expr", nullptr, &launch_stationary, "{worker_ident}", "{worker_ident}"}};\n'
        "}\n"
        "namespace generativeqc::dft::generated {\n"
        "const CudaXcPointProgram* automatic_cuda_point_shard_0(std::uint32_t code) noexcept {\n"
        "  switch (code) {\n"
        f"    case 0x{entry.code:x}U: return &cuda_xc_detail::{provider}::program;\n"
        "    default: return nullptr;\n"
        "  }\n}\n}\n",
        encoding="utf-8",
    )

    source = root / "semilocal_native_fixture.cpp"
    source.write_text(
        "#include <cstdint>\n"
        "namespace generativeqc::dft {\n"
        "struct CudaStationaryBinding { const char* name; };\n"
        "struct CudaXcPointProgram { std::uint32_t code; };\n"
        "int cuda_stationary_bindings() { return 1; }\n"
        f"const CudaStationaryBinding& native_stationary_profile_{shared_group}() {{"
        f' static const CudaStationaryBinding b{{"{shared_group}"}}; return b; }}\n'
        f"const CudaStationaryBinding& native_stationary_profile_{profile}() {{"
        f' static const CudaStationaryBinding b{{"{profile}"}}; return b; }}\n'
        "namespace generated {\n"
        "const CudaXcPointProgram* automatic_cuda_point_shard_0(std::uint32_t) noexcept { return nullptr; }\n"
        "const CudaXcPointProgram* automatic_cuda_point_entry(std::uint32_t code) noexcept {"
        " return automatic_cuda_point_shard_0(code); }\n"
        "}}\n",
        encoding="utf-8",
    )
    native = root / "libgenerativeqc.so"
    native_cxx.build_shared([source], native)

    # An unrelated functional's executable cubin must NOT satisfy this profile's gate.
    monkeypatch.setattr(
        audit,
        "_inspect_native_cubin_symbols",
        lambda *_args, **_kwargs: (
            (
                f"STT_FUNC _Z38generativeqc_native_{shared_group}_geometryv\n"
                f"STT_FUNC _ZN12generativeqc3dft14cuda_xc_detail75executable_{foreign_ident}"
                "26stationary_evaluate_pointsILi1ENS2_9EvaluatorEEEvv\n"
            ),
            False,
        ),
    )
    foreign_only = audit.audit_stationary_aot_directory(
        root, architecture="sm_90", native_library=native, profiles=(profile,)
    )
    assert foreign_only.native_artifacts[0].code_kinds == ()
    assert foreign_only.native_artifacts[0].driver_ptx_jit_required is True
    with pytest.raises(ValueError, match=profile):
        audit.assert_native_cubin_path(foreign_only)

    # Matching the requested functional's worker identity passes the cubin gate.
    monkeypatch.setattr(
        audit,
        "_inspect_native_cubin_symbols",
        lambda *_args, **_kwargs: (
            (
                f"STT_FUNC _Z38generativeqc_native_{shared_group}_geometryv\n"
                f"STT_FUNC _ZN12generativeqc3dft14cuda_xc_detail75executable_{worker_ident}"
                "26stationary_evaluate_pointsILi1ENS2_9EvaluatorEEEvv\n"
            ),
            False,
        ),
    )

    result = audit.audit_stationary_aot_directory(
        root, architecture="sm_90", native_library=native, profiles=(profile,)
    )
    assert len(result.native_artifacts) == 1
    assert result.native_artifacts[0].code_kinds == ("cubin",)
    audit.assert_native_cubin_path(result)

    # Without cuobjdump on PATH, cubin status remains unverified and fails the cubin gate.
    monkeypatch.undo()
    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    unverified = audit.audit_stationary_aot_directory(
        root, architecture="sm_90", native_library=native, profiles=(profile,)
    )
    assert unverified.native_artifacts[0].code_kinds == ()
    assert unverified.native_artifacts[0].driver_ptx_jit_required is True
    with pytest.raises(ValueError, match=profile):
        audit.assert_native_cubin_path(unverified)


def test_package_audit_supports_native_only_libxc_without_legacy_dso(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Auditing only libxc_* profiles does not require libgenerativeqc_stationary_force.so."""
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_shared_group,
    )

    profile = "libxc_262154_rks"
    shared_group = native_stationary_shared_group(profile)
    root = tmp_path / "native-only"
    root.mkdir()
    _write_native_build_metadata(root, profiles=(profile,))
    native = _build_native_stationary_fixture(
        root, native_cxx, profile=profile, shared_group=shared_group
    )
    monkeypatch.setattr(
        audit,
        "_inspect_native_cubin_symbols",
        lambda *_args, **_kwargs: (
            (
                f"STT_FUNC _Z38generativeqc_native_{shared_group}_geometryv\n"
                "STT_FUNC _ZN12generativeqc3dft14cuda_xc_detail23range_4000a_point_provider"
                "26stationary_evaluate_pointsILi4ENS2_15range_4000a_ptrEEEvv\n"
            ),
            False,
        ),
    )

    result = audit.audit_stationary_aot_directory(
        root,
        architecture="sm_90",
        native_library=native,
        profiles=(profile,),
    )
    assert result.artifacts == ()
    assert result.aot_binary_bytes == 0
    assert result.manifest_bytes == 0
    assert len(result.native_artifacts) == 1
    audit.assert_native_cubin_path(result)


def test_package_audit_native_only_fails_closed_on_missing_prerequisites(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Missing --native-library, registry, symbols, stationary point, or cubin must fail closed."""
    from generativeqc_compiler.method.stationary_native_cuda import (
        native_stationary_shared_group,
    )

    profile = "libxc_262154_rks"
    shared_group = native_stationary_shared_group(profile)

    # 1. Missing --native-library fails explicitly rather than looking for legacy manifests.
    root = tmp_path / "no-native-lib"
    root.mkdir()
    with pytest.raises(ValueError, match="require --native-library"):
        audit.audit_stationary_aot_directory(
            root, architecture="sm_90", profiles=(profile,)
        )

    # 2. Missing native_registry.cpp entry in a CMake build tree fails closed.
    missing_reg = tmp_path / "missing-registry-entry"
    missing_reg.mkdir()
    _write_native_build_metadata(missing_reg, profiles=("b3lyp_rks",))
    native = _build_native_stationary_fixture(
        missing_reg, native_cxx, profile=profile, shared_group=shared_group
    )
    with pytest.raises(ValueError, match="missing profile"):
        audit.audit_stationary_aot_directory(
            missing_reg,
            architecture="sm_90",
            native_library=native,
            profiles=(profile,),
        )

    # 3. Missing symbol in libgenerativeqc.so fails closed.
    missing_sym = tmp_path / "missing-symbol"
    missing_sym.mkdir()
    _write_native_build_metadata(missing_sym, profiles=(profile,))
    broken_native = _build_native_stationary_fixture(
        missing_sym,
        native_cxx,
        profile=profile,
        shared_group=shared_group,
        include_profile_symbol=False,
    )
    with pytest.raises(ValueError, match="missing native stationary profile symbol"):
        audit.audit_stationary_aot_directory(
            missing_sym,
            architecture="sm_90",
            native_library=broken_native,
            profiles=(profile,),
        )

    # 4. Shard compiled without &launch_stationary fails closed.
    no_stationary = tmp_path / "no-stationary-point"
    no_stationary.mkdir()
    _write_native_build_metadata(
        no_stationary, profiles=(profile,), bind_stationary=False
    )
    native_ok = _build_native_stationary_fixture(
        no_stationary, native_cxx, profile=profile, shared_group=shared_group
    )
    with pytest.raises(ValueError, match="&launch_stationary"):
        audit.audit_stationary_aot_directory(
            no_stationary,
            architecture="sm_90",
            native_library=native_ok,
            profiles=(profile,),
        )

    # 5. Missing target-architecture cubin ELF fails --require-native-cubin gate.
    no_cubin = tmp_path / "no-cubin"
    no_cubin.mkdir()
    _write_native_build_metadata(no_cubin, profiles=(profile,))
    native_no_cubin = _build_native_stationary_fixture(
        no_cubin, native_cxx, profile=profile, shared_group=shared_group
    )
    monkeypatch.setattr(
        audit,
        "_inspect_native_cubin_symbols",
        lambda *_args, **_kwargs: ("", True),
    )
    ptx_only = audit.audit_stationary_aot_directory(
        no_cubin,
        architecture="sm_90",
        native_library=native_no_cubin,
        profiles=(profile,),
    )
    assert ptx_only.native_artifacts[0].code_kinds == ("ptx",)
    assert ptx_only.native_artifacts[0].driver_ptx_jit_required is True
    with pytest.raises(ValueError, match=profile):
        audit.assert_native_cubin_path(ptx_only)
