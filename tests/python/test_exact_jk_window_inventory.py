"""Exercise the production exact J/K host planner without a CUDA toolkit."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
NATIVE_TESTS = ROOT / "tests/native"


@pytest.fixture(scope="module")
def exact_jk_window_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    build = tmp_path_factory.mktemp("exact-jk-window")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/generate_wb97mv_nuclear_jk.py"),
            "--output",
            str(build / "response/wb97mv_nuclear_jk.cuh"),
        ],
        check=True,
        timeout=60,
    )
    return native_cxx.build_executable(
        [
            NATIVE_TESTS / "exact_jk_window_probe.cpp",
            ROOT / "src/dft/hessian_aot.cpp",
        ],
        build / "exact-jk-window",
        compile_args=[
            "-std=c++20",
            "-O2",
            f"-I{NATIVE_TESTS / 'fixtures/exact_jk_window'}",
            f"-I{build}",
            f"-I{ROOT / 'src'}",
        ],
    )


@pytest.mark.parametrize(
    "case",
    [
        "cartesian-sp",
        "spherical-d",
        "coincident",
        "limits",
        "retention-cap",
        "certificate",
        "missing-closure",
    ],
)
def test_exact_jk_window_inventory(exact_jk_window_probe: Path, case: str) -> None:
    result = subprocess.run(
        [exact_jk_window_probe, case],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
