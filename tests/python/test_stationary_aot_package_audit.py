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
    from generativeqc._stationary_cuda import _PackagedStationarySymbols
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

    from generativeqc_compiler.common.provenance import file_hash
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
