"""Exercise the dense canonical J/K planner on HORM shell topologies without CUDA."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def test_horm_frozen_mixed_window_admission(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    source = (ROOT / "src/dft/cuda_wb97mv_nuclear_jk.cu").read_text()
    # Compile the production planner and its helpers with a synthetic AOT
    # registry. The sticky CUDA status check and kernels need a device compiler.
    start = source.index("namespace generativeqc::dft {")
    if "#ifdef GENERATIVEQC_EXACT_JK_HOST_PROBE" in source:
        end = source.index("#ifdef GENERATIVEQC_EXACT_JK_HOST_PROBE", start)
        host = source[start:end]
    else:
        end = source.index("bool disjoint(", start)
        first = source.index("// This is a sticky failure flag", start)
        last = source.index("// A closure key", first)
        host = source[start:first] + source[last:end]
    (tmp_path / "exact_jk_host_planner.hpp").write_text(host + "\n}\n}\n")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/generate_wb97mv_nuclear_jk.py"),
            "--output",
            str(tmp_path / "response/wb97mv_nuclear_jk.cuh"),
        ],
        cwd=ROOT,
        check=True,
        timeout=60,
    )
    executable = required_native_cxx.build_executable(
        [
            ROOT / "tests/native/frozen_jk_mixed_admission.cpp",
            ROOT / "src/dft/hessian_aot.cpp",
        ],
        tmp_path / "frozen-jk-mixed-admission",
        compile_args=(
            "-std=c++20",
            "-O2",
            f"-I{ROOT / 'tests/native/fixtures/hessian_budget'}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
            f"-I{tmp_path}",
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=120)
