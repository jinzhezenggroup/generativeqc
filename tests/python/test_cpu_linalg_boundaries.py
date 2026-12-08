"""Compile the actual scalar provider and check independent boundary results."""

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def boundary_binary(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: object
) -> Path:
    output = tmp_path_factory.mktemp("cpu-linalg") / "boundaries"
    native_cxx.build_executable(
        [
            ROOT / "tests/native/cpu_linalg_boundary_cases.cpp",
            ROOT / "src/tensor/cpu_linalg.cpp",
        ],
        output,
        compile_args=("-std=c++20", "-O2", "-I" + str(ROOT / "src")),
        compile_timeout=90,
    )
    return output


@pytest.mark.parametrize(
    "mode",
    [
        "beta_zero",
        "empty_inner",
        "alpha_zero",
        "gemm_extent",
        "gemv_alpha_zero",
        "gemv_empty_input",
        "gemv_extent",
        "ger_alpha_zero",
        "ger_extent",
        "symm_alpha_zero",
        "symm_extent",
        "syr_alpha_zero",
        "syr_extent",
        "syr2_scaled_overflow",
        "syr2_scaled_underflow",
        "syr2_alpha_zero",
        "syr2_extent",
        "syrk_alpha_zero",
        "syrk_extent",
        "syr2k_alpha_zero",
        "syr2k_extent",
        "trsm_alpha_zero",
        "trsm_extent",
        "trmm_alpha_zero",
        "trmm_extent",
        "cholesky_extent",
        "large_spectrum",
        "tiny_spectrum",
        "compensated_gemm_cancellation",
        "compensated_gemm_alpha_zero",
        "compensated_gemm_stride_overflow",
    ],
)
def test_cpu_linalg_boundary(boundary_binary: Path, mode: str) -> None:
    run = subprocess.run(
        [str(boundary_binary), mode],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert run.returncode == 0, (mode, run.stdout, run.stderr)


@pytest.fixture(scope="module")
def probe_binary(tmp_path_factory: pytest.TempPathFactory, native_cxx: object) -> Path:
    output = tmp_path_factory.mktemp("cpu-probe") / "probe"
    native_cxx.build_executable(
        [
            ROOT / "benchmarks/cpu_linalg_probe.cpp",
            ROOT / "src/tensor/cpu_linalg.cpp",
        ],
        output,
        compile_args=("-std=c++20", "-O2", "-I" + str(ROOT / "src")),
        compile_timeout=90,
    )
    return output


@pytest.mark.parametrize("provider", ["auto", "scalar"])
def test_probe_multithread_contract(probe_binary: Path, provider: str) -> None:
    run = subprocess.run(
        [str(probe_binary), "8", "1", provider, "4"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    record = json.loads(run.stdout)
    assert record["schema"] == "generativeqc.cpu-linalg-probe.v1"
    assert record["operation"] == "gemm"
    assert record["requested_provider"] == (
        "automatic" if provider == "auto" else provider
    )
    assert (record["m"], record["n"], record["k"]) == (8, 8, 8)
    assert record["transpose_a"] == record["transpose_b"] == "N"
    assert record["provider_threads"] == 4
    assert record["cpu_target"] in {
        "x86_64-generic",
        "x86_64-avx2",
        "x86_64-avx2-fma",
        "x86_64-avx512f-fma",
        "aarch64-generic",
        "generic",
    }


def test_probe_reports_unavailable_provider(probe_binary: Path) -> None:
    run = subprocess.run(
        [str(probe_binary), "8", "1", "openblas", "1"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert run.returncode == 1
    assert "unavailable" in run.stderr
