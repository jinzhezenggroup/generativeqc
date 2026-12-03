"""The order-two generated-math adapter must own its header dependencies."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from generativeqc_compiler.integral.lowering.fock_accumulation import (
    emit_direct_fock_accumulation_header,
)
from generativeqc_compiler.integral.weighted_eri_cuda import (
    emit_low_order_weighted_header,
)

ROOT = Path(__file__).resolve().parents[2]


def test_order2_force_names_its_generated_and_geometry_owners() -> None:
    source = (ROOT / "src/scf/cuda/direct_force_order2.cuh").read_text()
    assert "#include <weighted_eri.cuh>" in source
    assert '#include "scf/cuda/gaussian_geometry.cuh"' in source


def test_order2_force_header_compiles_without_prior_native_math(tmp_path: Path) -> None:
    compiler = os.environ.get("GENERATIVEQC_NVCC") or shutil.which("nvcc")
    if not compiler:
        pytest.skip("NVCC unavailable for the standalone CUDA header gate")
    (tmp_path / "weighted_eri.cuh").write_text(emit_low_order_weighted_header())
    (tmp_path / "generated_direct_fock_accumulation.cuh").write_text(
        emit_direct_fock_accumulation_header()
    )
    source = tmp_path / "probe.cu"
    source.write_text('#include "scf/cuda/direct_force_order2.cuh"\n')
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-c",
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "include"),
            "-I" + str(tmp_path),
            str(source),
            "-o",
            str(tmp_path / "probe.o"),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
