"""Tests for the unified build-time codegen CLI (`tools/codegen.py`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODEGEN = ROOT / "tools" / "codegen.py"


def test_codegen_list_reports_sorted_targets() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(CODEGEN), "--list"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    targets = result.stdout.splitlines()
    assert targets == sorted(targets)
    assert "gcp_scalar" in targets
    assert "direct_recurrence" in targets
    assert len(targets) >= 25


def test_codegen_preserves_narrow_depfile_imports(tmp_path: Path) -> None:
    """Running one target must not eagerly import unrelated compiler subsystems."""
    output = tmp_path / "generated_gcp_scalar.hpp"
    depfile = tmp_path / "generated_gcp_scalar.hpp.d"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_codegen.py"),
            "--depfile",
            str(depfile),
            "--target",
            str(output),
            "--source-root",
            str(ROOT),
            str(CODEGEN),
            "gcp_scalar",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert output.is_file()
    deps = depfile.read_text(encoding="utf-8")
    assert "gcp_scalar.py" in deps
    assert "cuda_gmres.py" not in deps
    assert "d4_derivative.py" not in deps


def test_codegen_directory_target_is_idempotent(tmp_path: Path) -> None:
    out_dir = tmp_path / "direct_pair_support"
    cmd = [
        sys.executable,
        str(CODEGEN),
        "direct_pair_support",
        "--output-directory",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    files = sorted(out_dir.iterdir())
    assert files
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in files}
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in sorted(out_dir.iterdir())}
    assert mtimes_before == mtimes_after
