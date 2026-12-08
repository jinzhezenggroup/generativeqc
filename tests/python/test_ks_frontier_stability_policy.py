"""Run the closed-shell frontier restart policy (#3606) on a CPU."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_frontier_restart_policy_accepts_only_lower_stable_states(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Classify probed states and rank strictly downhill line-search seeds."""
    root = Path(__file__).resolve().parents[2]
    exe = required_native_cxx.build_executable(
        [root / "tests/native/ks_frontier_stability_probe.cpp"],
        tmp_path / "ks_frontier_stability",
        compile_args=("-std=c++20", f"-I{root / 'src'}", f"-I{root / 'include'}"),
    )
    subprocess.run([str(exe)], check=True, timeout=15)
