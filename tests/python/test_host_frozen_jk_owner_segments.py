"""Check the native dense frozen J/K offset and list bounds without CUDA."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_frozen_jk_owner_segment_bounds(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    root = Path(__file__).resolve().parents[2]
    executable = required_native_cxx.build_executable(
        [root / "tests/native/frozen_jk_owner_segments.cpp"],
        tmp_path / "frozen-jk-owner-segments",
        compile_args=(
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root / "src"),
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=10)
