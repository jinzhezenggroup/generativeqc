"""Compile the whole borrowed CUDA view boundary in runtime-supported C++17.

Host recording providers expose GEAM/SYRK or omit them. These tests cover capability,
ABI forwarding and error provenance, not device numerics or CUDA execution.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _cpp_source_support import cpp_function_definition, cpp_record_definition

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("standard", ("c++17", "c++20"))
@pytest.mark.parametrize("has_geam", (False, True))
@pytest.mark.parametrize("has_syrk", (False, True))
def test_borrowed_cuda_view_language_contract(
    tmp_path: Path,
    required_native_cxx: NativeCxx,
    standard: str,
    has_geam: bool,
    has_syrk: bool,
) -> None:
    source = (ROOT / "src/tensor/cuda_runtime.cuh").read_text()
    first = cpp_record_definition(source, "ColumnGemmView")
    last = cpp_function_definition(source, "submit_column_geam", include_template=True)
    # Keep the entire contiguous provider section, including capability declarations
    # that selective function extraction would otherwise leave uncompiled.
    start = source.index(first)
    end = source.index(last) + len(last)
    (tmp_path / "borrowed_tensor_views.inc").write_text(source[start:end])
    executable = required_native_cxx.build_executable(
        [ROOT / "tests/native/test_tensor_borrowed_cuda_views.cpp"],
        tmp_path / "probe",
        compile_args=(
            f"-std={standard}",
            "-O0",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic-errors",
            "-I" + str(tmp_path),
            *(("-DGENERATIVEQC_TEST_HAS_GEAM",) if has_geam else ()),
            *(("-DGENERATIVEQC_TEST_HAS_SYRK",) if has_syrk else ()),
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=15)


@pytest.mark.parametrize("standard", ("c++17", "c++20"))
def test_splitk_column_gemm_split_selection(
    tmp_path: Path,
    required_native_cxx: NativeCxx,
    standard: str,
) -> None:
    source = (ROOT / "src/tensor/cuda_runtime.cuh").read_text()
    selector = cpp_function_definition(source, "select_splitk_column_gemm_splits")
    probe = tmp_path / "splitk_probe.cpp"
    probe.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <climits>\n#include <cstddef>\n"
        + selector
        + r"""
int main() {
  assert(select_splitk_column_gemm_splits(0, 36, 100000, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 0, 100000, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, 0, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, -5, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, 100000, 1000000, 1, 4096) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, 100000, 1000000, 64, 0) == 1);
  // Overflow-safe check for huge m * n:
  assert(select_splitk_column_gemm_splits(INT_MAX, INT_MAX, 100000, 1000000) == 1);
  // Insufficient scratch for 2 splits:
  assert(select_splitk_column_gemm_splits(36, 36, 200000, 36 * 36 * 2 - 1) == 1);
  // Exactly 2 splits by scratch:
  assert(select_splitk_column_gemm_splits(36, 36, 200000, 36 * 36 * 2) == 2);
  // Bounded by reduction / min_chunk:
  assert(select_splitk_column_gemm_splits(36, 36, 4096 * 5 + 123, 1000000) == 5);
  // Bounded by max_splits:
  assert(select_splitk_column_gemm_splits(36, 36, 3500000, 1000000, 64, 4096) == 64);
  // Small K falls back to single GEMM:
  assert(select_splitk_column_gemm_splits(36, 36, 8191, 1000000, 64, 4096) == 1);
  return 0;
}
"""
    )
    executable = required_native_cxx.build_executable(
        [probe],
        tmp_path / "splitk_probe",
        compile_args=(
            f"-std={standard}",
            "-O0",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic-errors",
        ),
    )
    subprocess.run([str(executable)], check=True, timeout=15)
