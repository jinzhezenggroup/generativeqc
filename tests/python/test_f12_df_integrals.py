"""Compiled geminal DF centers against independent Libint2 primitives."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from generativeqc_compiler.integral.df_derivatives_cuda import (
    emit_df_derivatives_cpu,
    emit_df_derivatives_cuda,
)
from generativeqc_compiler.integral.f12_df import emit_f12_df_component

from benchmarks.f12_df_integrals import check, polynomial_adapter

ROOT = Path(__file__).resolve().parents[2]


def _visible_cuda_compute_cap() -> str:
    """Query the compute capability of CUDA-visible device 0."""
    for lib_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11"):
        try:
            cudart = ctypes.CDLL(lib_name)
        except OSError:
            continue
        major = ctypes.c_int()
        minor = ctypes.c_int()
        if (
            cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0) == 0
            and cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0) == 0
        ):
            return f"{major.value}{minor.value}"
    cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        first_gpu = visible.split(",")[0].strip()
        if first_gpu and first_gpu != "-1":
            cmd = ["nvidia-smi", "-i", first_gpu, *cmd[1:]]
    cap = subprocess.check_output(cmd, text=True).splitlines()[0]
    return cap.strip().replace(".", "")


def _cuda_arch() -> str | None:
    if os.environ.get("GENERATIVEQC_TEST_CUDA") != "1":
        return None
    cc = _visible_cuda_compute_cap()
    nvcc = shutil.which("nvcc")
    if nvcc:
        supported = subprocess.check_output(
            [nvcc, "--list-gpu-arch"], text=True
        ).splitlines()
        if f"compute_{cc}" not in supported and supported:
            return supported[-1].strip()
    return f"sm_{cc}"


@pytest.mark.parametrize("polynomial", [False, True])
def test_compiled_primitive_values_and_centers(
    tmp_path: Path, polynomial: bool
) -> None:
    arch = _cuda_arch()
    compiler = "nvcc" if arch else "c++"
    if not shutil.which(compiler) or not (
        shutil.which("sccache") or shutil.which("ccache")
    ):
        if arch:
            raise RuntimeError("allocated CUDA test needs nvcc and compiler cache")
        pytest.skip("host compiler and compiler cache required")
    data = json.loads(
        (ROOT / "tests/reference_data/f12/libint_df_primitives.json").read_text()
    )
    # On host, keep the default test bounded; on allocated CUDA, qualify the
    # complete archived panel through orbital g and auxiliary h, including ggh.
    if arch is None:
        selected = (0, 1, 4, 5)
        data["components"] = [data["components"][i] for i in selected]
        data["rows"] = [row for row in data["rows"] if row["input"][0] in selected]
        for row in data["rows"]:
            row["input"][0] = selected.index(row["input"][0])
    report = check(data, tmp_path, arch, polynomial=polynomial)
    assert report["backend"] == ("cuda-fp64" if arch else "host-fp64")
    assert report["max_value_and_derivative_scaled_error"] < 3e-10


@pytest.mark.parametrize(
    ("components", "name"),
    [
        (("",), "test"),
        (("aaaa", ""), "test"),
        (("xxxxxx", ""), "test"),
        (("", ""), "invalid-name"),
    ],
)
def test_reject_unsupported_components(components: tuple[str, ...], name: str) -> None:
    with pytest.raises(ValueError):
        emit_f12_df_component(components, name)


@pytest.mark.parametrize(
    "components", [[], [("x",)], [("a", "")], [("xxxxx", "x", "")], [("xxxxxx", "x")]]
)
def test_polynomial_signature_limits(components: list[tuple[str, ...]]) -> None:
    with pytest.raises(ValueError):
        polynomial_adapter(components, cuda=False)


def test_fitted_geminal_and_cabs_domain_guards() -> None:
    with pytest.raises(ValueError, match="FP64"):
        emit_df_derivatives_cuda(fitted_geminal=True, scalar_type="float")
    with pytest.raises(ValueError, match="CABS h"):
        emit_df_derivatives_cuda(cabs_h=True, maximum_orbital=4, auxiliary_h=True)
    with pytest.raises(ValueError, match="CABS i"):
        emit_df_derivatives_cuda(cabs_i=True, maximum_orbital=6, auxiliary_h=True)
    cpu_source = emit_df_derivatives_cpu(fitted_geminal=True)
    assert "fitted_geminal_moments" in cpu_source
    assert "GENERATIVEQC_GENERATED_F12_DF_DERIVATIVES_CPU_HPP" in cpu_source
    assert "__device__" not in cpu_source
