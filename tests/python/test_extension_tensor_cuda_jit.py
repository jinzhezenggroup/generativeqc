"""Qualify the strict-FP64 public boundary, not the entire CUDA TensorIR backend."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc.extensions import tensor
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter

if TYPE_CHECKING:
    from pathlib import Path

    from generativeqc_compiler.tensor.cuda_plan import TensorPlan

CUDA = {"target": "cuda", "cuda_arch": "sm_120"}


def _program(coefficient: int = -1, dtype: str = "float64") -> tensor.Program:
    space = tensor.IndexSpace("sample", "batch", 7)
    spec = tensor.TensorSpec(
        (tensor.Index("i", space),),
        dtype=dtype,
        role="input",
        differentiable=dtype == "float64",
    )
    sample = tensor.input_tensor("sample", spec)
    square = tensor.multiply(sample, sample)
    return tensor.Program(
        {
            "value": tensor.reduce_sum(
                tensor.exp(tensor.add(square, coefficients=(coefficient,))), (0,)
            )
        }
    )


def test_cuda_inspection_and_invalid_requests_do_not_activate_tools(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("inspection or rejected request activated the toolchain")

    monkeypatch.setattr(shutil, "which", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    program = _program()
    report = tensor.compile_capabilities(program, **CUDA)
    assert report["compilable"] and not report["toolchain_checked"]
    assert not report["validated"] and not report["production_promoted"]
    assert report["identity"] != tensor.compile_capabilities(program)["identity"]
    changed = tensor.compile_capabilities(_program(-2), **CUDA)
    assert changed["logical_hash"] != report["logical_hash"]
    assert changed["generated_source_hash"] != report["generated_source_hash"]
    assert changed["identity"] != report["identity"]
    cache = tmp_path / "unused"
    for candidate, options, reason in [
        (program, {**CUDA, "cuda_arch": "sm_90"}, "cuda_arch"),
        (program, {**CUDA, "max_work": 0}, "work budget"),
        (program, {**CUDA, "max_nodes": 0}, "node budget"),
        (program, {**CUDA, "max_bytes": 0}, "budget"),
        (_program(dtype="float32"), CUDA, "FP64"),
        (
            tensor.Program({"value": tensor.sqrt(program.outputs["value"])}),
            CUDA,
            "operation",
        ),
    ]:
        refusal = tensor.compile_capabilities(candidate, **options)
        assert not refusal["compilable"] and refusal["identity"] is None
        with pytest.raises(ValueError, match=reason):
            tensor.compile(candidate, cache=cache, **options)
    assert not cache.exists()


def test_cuda_missing_explicit_toolchain_has_no_fallback(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="NVCC"):
        tensor.compile(
            _program(), compiler=tmp_path / "missing-nvcc", cache=tmp_path, **CUDA
        )
    assert not list(tmp_path.iterdir())


def test_cuda_selects_explicit_relative_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from generativeqc_compiler.tensor import cuda_execute

    local = tmp_path / "nvcc"
    fallback = tmp_path / "bin" / "nvcc"
    fallback.parent.mkdir()
    for compiler in (local, fallback):
        compiler.touch(mode=0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(fallback.parent))
    monkeypatch.delenv("NVCC_PREPEND_FLAGS", raising=False)
    monkeypatch.delenv("NVCC_APPEND_FLAGS", raising=False)

    class EndOfProbe(Exception):
        pass

    def capture(plan: TensorPlan, compiler: CudaCompilerAdapter, cache: Path) -> None:
        assert compiler.nvcc == local
        raise EndOfProbe

    monkeypatch.setattr(cuda_execute, "compile_cuda", capture)
    with pytest.raises(EndOfProbe):
        tensor.compile(_program(), compiler="./nvcc", cache=tmp_path, **CUDA)


def test_cuda_refuses_target_or_arithmetic_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "--use_fast_math")
    assert tensor.compile_capabilities(_program(), **CUDA)["compilable"]
    with pytest.raises(ValueError, match="NVCC flag overrides"):
        tensor.compile(_program(), cache=tmp_path, **CUDA)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ARRAY_API_CUDA_TEST") != "1",
    reason="requires an explicit Slurm GPU allocation",
)
def test_slurm_public_cuda_primal_adjoint_and_artifact_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert os.environ.get("SLURM_JOB_ID")
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }
    primal = _program()
    derivative = tensor.transpose_program(primal, ("value",), inputs=("sample",))
    combined = tensor.Program({**primal.outputs, **derivative.program.outputs})
    report = tensor.compile_capabilities(combined, **CUDA)
    sample = np.linspace(-1.5, 1.5, 14, dtype=np.float64)[::2]
    cotangent = np.asarray(1.75)
    expected = np.exp(-(sample**2))
    seed = next(
        name for name, source in derivative.input_map.items() if source == "value"
    )
    gradient = next(
        name for name, source in derivative.output_map.items() if source == "sample"
    )
    feeds = {"sample": sample, seed: cotangent}

    with tensor.compile(combined, cache=tmp_path, **CUDA) as compiled:
        info = compiled.inspect()
        assert info["identity"] == report["identity"]
        assert info["generated_source_hash"] == report["generated_source_hash"]
        assert info["resources"] == report["resources"]
        assert info["device"] == 0 and info["cuda_arch"] == "sm_120"
        artifact = compiled.artifact
        assert artifact["metadata"]["binary_sha256"]
        outputs = compiled.execute(feeds)
        np.testing.assert_allclose(
            outputs["value"], expected.sum(), rtol=2e-13, atol=2e-14
        )
        np.testing.assert_allclose(
            outputs[gradient],
            -2 * sample * expected * cotangent,
            rtol=2e-13,
            atol=2e-14,
        )
        with pytest.raises(ValueError, match="float64 ndarray"):
            compiled.execute({**feeds, "sample": sample.astype(np.float32)})
    with pytest.raises(RuntimeError, match="closed"):
        compiled.execute(feeds)

    with tensor.compile(_program(-2), cache=tmp_path, **CUDA) as changed:
        assert changed.identity != compiled.identity
        assert changed.artifact["metadata"]["key"] != artifact["metadata"]["key"]
        np.testing.assert_allclose(
            changed.execute({"sample": sample})["value"],
            np.exp(-2 * sample**2).sum(),
            rtol=2e-13,
            atol=2e-14,
        )

    def reject_recompile(*args: object, **kwargs: object) -> None:
        raise AssertionError("artifact replay recompiled the program")

    monkeypatch.setattr(CudaCompilerAdapter, "compile_shared", reject_recompile)
    with tensor.compile(combined, cache=tmp_path, **CUDA) as replay:
        assert replay.artifact == artifact
        np.testing.assert_array_equal(replay.execute(feeds)["value"], outputs["value"])
