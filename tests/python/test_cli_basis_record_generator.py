from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from generativeqc._model_resolution import _named_basis_record

ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = ROOT / "tools/generate_cli_basis_pack.py"
PACK_PATH = ROOT / "python/generativeqc/data/basis_pack.json"


def _generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "native_basis_pack_generator", GENERATOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_basis_record_generator_matches_python_identity_for_catalog() -> None:
    generator = _generator()
    source_payload, _ = generator.load_pack(PACK_PATH)
    source_checksum = hashlib.sha256(
        json.dumps(
            source_payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    for name, source_basis in source_payload["bases"].items():
        for representation in ("cartesian", "spherical"):
            transported = generator.basis_record_json(
                name,
                source_basis,
                representation,
                str(source_payload["source"]),
                source_checksum,
            )
            expected = _named_basis_record(name, representation).to_payload()
            expected_json = json.dumps(
                expected,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            assert transported == expected_json


def test_native_basis_generator_fails_closed_on_ecp_metadata() -> None:
    generator = _generator()
    payload = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    payload["bases"]["sto-3g"]["elements"]["1"][0]["ecp_terms"] = []
    with TemporaryDirectory(prefix="gqc-native-basis-generator-") as directory:
        path = Path(directory) / "basis-pack.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            generator.load_pack(path)
        except ValueError as error:
            assert "metadata" in str(error)
        else:
            raise AssertionError("native basis generator discarded ECP metadata")
