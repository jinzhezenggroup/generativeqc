"""Tests for automated wheel JIT asset and transitive header closure checking."""

from __future__ import annotations

from pathlib import Path

from tools.check_wheel_jit_assets import audit_wheel_jit_assets

ROOT = Path(__file__).resolve().parents[2]


def test_repository_wheel_jit_assets_have_complete_closure() -> None:
    report = audit_wheel_jit_assets(ROOT)
    assert report["errors"] == []
    assert report["force_include_entries"] >= 80
    assert report["checked_native_files"] >= 80


def test_audit_detects_missing_transitive_local_header(tmp_path: Path) -> None:
    (tmp_path / "src/runtime").mkdir(parents=True)
    (tmp_path / "src/runtime/a.hpp").write_text(
        '#pragma once\n#include "b.hpp"\n', encoding="utf-8"
    )
    (tmp_path / "src/runtime/b.hpp").write_text("#pragma once\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikit-build.wheel.force-include]\n"
        '"src/runtime/a.hpp" = "generativeqc_compiler/assets/src/runtime/a.hpp"\n',
        encoding="utf-8",
    )

    report = audit_wheel_jit_assets(tmp_path)
    errors = report["errors"]
    assert isinstance(errors, list)
    assert len(errors) == 1
    assert "src/runtime/b.hpp" in errors[0]


def test_audit_detects_non_canonical_destination(tmp_path: Path) -> None:
    (tmp_path / "src/runtime").mkdir(parents=True)
    (tmp_path / "src/runtime/a.hpp").write_text("#pragma once\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        "[tool.scikit-build.wheel.force-include]\n"
        '"src/runtime/a.hpp" = "wrong/location/a.hpp"\n',
        encoding="utf-8",
    )

    report = audit_wheel_jit_assets(tmp_path)
    errors = report["errors"]
    assert isinstance(errors, list)
    assert len(errors) == 1
    assert "non-canonical wheel destination" in errors[0]
