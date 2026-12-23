from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from generativeqc import _generated_methods, _native
from generativeqc.ks import resolve_ks_method
from generativeqc_compiler.method import compile_ks_execution_plan

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ABI_IDS = {
    "rhf": 1,
    "uhf": 2,
    "rccsd(t)": 4,
    "mp2": 5,
    "lda-rks": 6,
    "pbe-rks": 7,
    "lda-uks": 8,
    "pbe-uks": 9,
    "r2scan-rks": 10,
    "r2scan-uks": 11,
    "rccsd": 12,
    "gfn1-xtb": 23,
    "gfn2-xtb": 15,
    "pbe-d4-rks": 18,
    "df-rccsd(t)": 19,
    "ump2": 20,
    "uccsd": 21,
    "uccsd(t)": 22,
}


def test_public_method_generated_metadata_is_fresh() -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/generate_method_manifest.py"),
            "--check",
        ],
        cwd=ROOT,
        check=True,
    )


def test_native_provider_ids_are_explicit() -> None:
    payload = json.loads(
        (ROOT / "manifests/public_methods.json").read_text(encoding="utf-8")
    )
    actual = {entry["name"]: entry["abi_id"] for entry in payload["methods"]}
    assert actual == EXPECTED_ABI_IDS
    assert dict(_generated_methods.METHOD_NAME_TO_ID) == {
        **EXPECTED_ABI_IDS,
        "ccsd(t)": 4,
        "gfn1": 23,
        "gfn2": 15,
        "df-ccsd(t)": 19,
    }


def test_public_composite_selectors_are_generated_from_manifest() -> None:
    assert dict(_generated_methods.COMPOSITE_METHOD_ALIASES) == {
        "r2scan-3c": ("R2SCAN-3c", "unpolarized"),
        "r2scan-3c-rks": ("R2SCAN-3c", "unpolarized"),
        "r2scan-3c-uks": ("R2SCAN-3c", "polarized"),
        "gqc-rxn-3c": ("GQC-RXN-3C", "unpolarized"),
        "gqc-rxn-3c-rks": ("GQC-RXN-3C", "unpolarized"),
        "gqc-rxn-3c-uks": ("GQC-RXN-3C", "polarized"),
    }


def test_public_method_provider_sets_are_generated() -> None:
    assert _generated_methods.HF_METHOD_IDS == frozenset({1, 2})
    assert _generated_methods.NATIVE_DFT_METHOD_IDS == frozenset(
        {6, 7, 8, 9, 10, 11, 18}
    )


def test_public_dft_abi_rows_do_not_own_scientific_composition() -> None:
    payload = json.loads(
        (ROOT / "manifests/public_methods.json").read_text(encoding="utf-8")
    )
    dft_rows = [entry for entry in payload["methods"] if entry["provider"] == "dft"]
    assert dft_rows
    assert all(
        "compiler_method" not in entry and "spin" not in entry for entry in dft_rows
    )

    for entry in dft_rows:
        runtime_method, runtime_functional = resolve_ks_method(entry["name"])
        plan = compile_ks_execution_plan(runtime_method)
        assert plan.method.identity == runtime_method.identity
        assert runtime_functional.spin == runtime_method.spin

    generated_dft = [
        metadata
        for metadata in _generated_methods.METHOD_METADATA.values()
        if metadata["provider"] == "dft"
    ]
    assert generated_dft
    assert all(
        "compiler_method" not in metadata and "spin" not in metadata
        for metadata in generated_dft
    )


@pytest.mark.parametrize(
    "field,value",
    (("compiler_method", "PBE"), ("spin", "unpolarized")),
)
def test_manifest_rejects_reintroduced_dft_scientific_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    from tools import generate_method_manifest as generator

    payload = json.loads(generator.MANIFEST.read_text())
    entry = next(method for method in payload["methods"] if method["provider"] == "dft")
    entry[field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(generator, "MANIFEST", path)
    with pytest.raises(ValueError, match="unknown method manifest fields"):
        generator.load_manifest()


def test_native_binding_reexports_generated_method_constants() -> None:
    for symbol, value in _generated_methods.METHOD_CONSTANTS.items():
        assert getattr(_native, symbol) == value


@pytest.mark.parametrize(
    "field,value",
    [
        ("abi_id", 2**31),
        ("supports_batch", "false"),
        ("supports_batch", 1),
        ("properties", {"energy": True}),
        ("properties", ["energy", "energy"]),
    ],
)
def test_manifest_rejects_lossy_abi_and_capability_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    from tools import generate_method_manifest as generator

    payload = json.loads(generator.MANIFEST.read_text())
    payload["methods"][0][field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(generator, "MANIFEST", path)
    with pytest.raises(ValueError):
        generator.load_manifest()
