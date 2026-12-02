"""Actual radial contractions and pure-function projections against Libint2."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from generativeqc_compiler.integral.f12_contracted import emit_f12_df_contracted

from benchmarks.f12_contracted_integrals import check

ROOT = Path(__file__).resolve().parents[2]


def _cuda_arch() -> str | None:
    if os.environ.get("GENERATIVEQC_TEST_CUDA") != "1":
        return None
    cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).splitlines()[0]
    cc = cap.strip().replace(".", "")
    nvcc = shutil.which("nvcc")
    if nvcc:
        supported = subprocess.check_output(
            [nvcc, "--list-gpu-arch"], text=True
        ).splitlines()
        if f"compute_{cc}" not in supported and supported:
            return supported[-1].strip()
    return f"sm_{cc}"


def test_contracted_values_and_nuclear_response(tmp_path: Path) -> None:
    arch = _cuda_arch()
    compiler = "nvcc" if arch else "c++"
    if not shutil.which(compiler) or not (
        shutil.which("sccache") or shutil.which("ccache")
    ):
        if arch:
            raise RuntimeError("allocated CUDA test needs nvcc and compiler cache")
        pytest.skip("host compiler and compiler cache required")
    data = json.loads(
        (
            ROOT / "tests/reference_data/f12/libint_contracted_full_shells.json"
        ).read_text()
    )
    # On host, retain normalized contraction, pure d and dense external weights
    # on whole Cartesian shells while keeping the default runtime small. On an
    # allocated GPU, qualify the full archived panel including pure g and O core.
    fixture = copy.deepcopy(data)
    if arch is None:
        selected = (0, 1, 4, 5)
        fixture["groups"] = [data["groups"][i] for i in selected]
        fixture["rows"] = [row for row in fixture["rows"] if row["group"] in selected]
        for row in fixture["rows"]:
            row["group"] = selected.index(row["group"])
    report = check(fixture, tmp_path, arch)
    assert report["backend"] == ("cuda-fp64" if arch else "host-fp64")
    assert report["max_value_and_gradient_scaled_error"] < 3e-10
    assert report["invalid_inputs_preserve_output"]


@pytest.mark.parametrize(
    ("components", "name"),
    [
        ((), "project"),
        ((("",),), "project"),
        ((("", ""), ("", "")), "project"),
        ((("x", ""), ("", "x")), "project"),
        ((("a", ""),), "project"),
        ((("", ""),), "bad name"),
    ],
)
def test_invalid_signature(components: tuple[tuple[str, ...], ...], name: str) -> None:
    with pytest.raises(ValueError):
        emit_f12_df_contracted(components, name)
