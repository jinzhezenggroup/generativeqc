"""Verify discovery docs are derived from the repository-owned basis data."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from tools.render_basis_catalog_doc import PACK, render_basis_catalog_source

ROOT = Path(__file__).resolve().parents[2]


def test_generated_reference_describes_each_catalog_entry() -> None:
    source = [(ROOT / "docs/reference/basis_catalog.md").read_text(encoding="utf-8")]
    dependencies = []
    app = SimpleNamespace(env=SimpleNamespace(note_dependency=dependencies.append))
    render_basis_catalog_source(app, "reference/basis_catalog", source)

    pack = json.loads(PACK.read_text(encoding="utf-8"))
    rows = {
        row.split("|")[1].strip().strip("`"): row
        for row in source[0].splitlines()
        if row.startswith("| `")
    }
    assert rows.keys() == pack["bases"].keys()
    assert {"6-31g**", "aug-cc-pvdz", "aug-cc-pvtz"} <= rows.keys()
    for alias, target in pack["aliases"].items():
        assert f"`{alias}`" in rows[target]
    assert str(PACK) in dependencies
