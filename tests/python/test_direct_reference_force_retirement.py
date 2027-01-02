"""Structural gate for retiring persistent-ERI handwritten Direct-HF force kernels."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_reference_force_retirement_ledger_marks_fallback_only() -> None:
    ledger = json.loads(
        (ROOT / "manifests/cuda_ownership/direct_hf_retirement.json").read_text(
            encoding="utf-8"
        )
    )
    entry = next(
        item
        for item in ledger["families"]
        if item["id"] == "retained-reference-force-consumer"
    )
    assert entry["status"] == "unsupported-fallback"
    assert "compute_forces disables persistent_eri" in entry["current_selector"]


def test_reference_force_ledger_excludes_export_from_fallback_scope() -> None:
    ledger = json.loads(
        (ROOT / "manifests/cuda_ownership/direct_hf_retirement.json").read_text(
            encoding="utf-8"
        )
    )
    entry = next(
        item
        for item in ledger["families"]
        if item["id"] == "retained-reference-force-consumer"
    )
    # Export returns before force dispatch; it is not an additional force
    # domain that a generated replacement must implement before retirement.
    for field in ("capability", "schedule_requirements", "retirement_condition"):
        assert "reference" not in entry[field].lower()
        assert "export" not in entry[field].lower()
    assert "unsupported non-quartet" in entry["capability"]
    assert "export returns before force dispatch" in entry["current_selector"]


def test_reference_force_manifest_excludes_export_from_fallback_scope() -> None:
    manifest = json.loads(
        (
            ROOT
            / "manifests/cuda_ownership/files/src/scf/cuda/direct_reference_force.cu.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["role"] == "scientific"
    reason = manifest["reason"].lower()
    assert "unsupported non-quartet" in reason
    assert "physical-reference export" not in reason
