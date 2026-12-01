"""Independent value, index-domain, and derivative checks for captured linalg."""

from __future__ import annotations

import os
from contextlib import closing
from typing import TYPE_CHECKING, Any

import array_api_strict as strict
import numpy as np
import pytest
from generativeqc.experimental import array_api as xp
from generativeqc_compiler.array_api import input_array
from generativeqc_compiler.tensor import Index, IndexSpace, TensorSpec, interpreter
from generativeqc_compiler.tensor.program import Program

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "shape,offset",
    (((2, 3, 5), 1), ((4, 3), -1), ((3, 2), 10**50), ((0, 2), 0), ((0, 2, 3), 0)),
)
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_captured_diagonal_and_trace_against_strict(
    shape: tuple[int, ...], offset: int, dtype: str
) -> None:
    matrix = np.arange(np.prod(shape), dtype=dtype).reshape(shape)[..., ::-1]
    oracle = strict.asarray(matrix)
    oracle_offset = min(offset, matrix.shape[-1])
    expected = {
        "diagonal": np.asarray(strict.linalg.diagonal(oracle, offset=oracle_offset)),
        "trace": np.asarray(strict.linalg.trace(oracle, offset=oracle_offset)),
    }
    with closing(
        xp.compile(
            lambda operands: {
                "diagonal": xp.linalg.diagonal(operands, offset=offset),
                "trace": xp.linalg.trace(operands, offset=offset),
            },
            backend="reference",
        )
    ) as compiled:
        out = compiled(matrix)
        replay = Program.loads(compiled.lower(matrix).dumps())
    for actual in (out, interpreter.execute(replay, {"operands": matrix}).outputs):
        for name, wanted in expected.items():
            assert actual[name].dtype == wanted.dtype
            np.testing.assert_array_equal(actual[name], wanted)


def test_reference_linalg_real_promotion_and_explicit_dtype() -> None:
    left = np.array([1, 2], dtype=np.float32)
    right = np.array([1 + 2.0**-30, 3.0], dtype=np.float64)
    with closing(
        xp.compile(
            lambda first, second: xp.linalg.outer(first, second), backend="reference"
        )
    ) as compiled:
        result = compiled(left, right)
    np.testing.assert_array_equal(result, np.outer(left, right))
    assert result.dtype == np.float64
    matrix = np.diag([1e8, 1, -1e8]).astype(np.float32)
    with closing(
        xp.compile(
            lambda array: xp.linalg.trace(array, dtype=xp.float64), backend="reference"
        )
    ) as compiled:
        result = compiled(matrix)
    assert result.dtype == np.float64 and result == 1


def test_diagonal_preserves_scientific_index_identity() -> None:
    alpha = Index("p", IndexSpace("ao", "ao", 3, spin="alpha"))
    alpha_col = Index("q", alpha.space)
    beta = Index("q", IndexSpace("ao_beta", "ao", 3, spin="beta"))
    density = input_array("density", TensorSpec((alpha, alpha_col), role="input"))
    cross = input_array("cross", TensorSpec((alpha, beta), role="input"))
    diagonal = xp.linalg.diagonal(density)
    assert diagonal.node.spec.indices == (alpha,)
    assert xp.linalg.trace(density).shape == ()
    for operation in (xp.linalg.diagonal, xp.linalg.trace):
        with pytest.raises(ValueError, match="identical matrix domains"):
            operation(cross)
        with pytest.raises(ValueError, match="zero offset"):
            operation(density, offset=1)
        with pytest.raises(TypeError, match="static integer"):
            operation(density, offset=True)
    assert tuple(
        index.domain for index in xp.linalg.outer(diagonal, diagonal).node.spec.indices
    ) == (alpha.domain, alpha.domain)


def _linalg_cuts(x: Any) -> dict[str, Any]:
    """Exercise both diagonal spellings and a non-reducing outer product."""
    diagonal = xp.linalg.diagonal(x, offset=1)
    return {
        "diagonal": diagonal,
        "trace": xp.linalg.trace(x, offset=-1),
        "outer": xp.linalg.outer(diagonal, diagonal),
    }


def _check_native_linalg(
    backend: str, dtype: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc_compiler.tensor import autodiff

    def forbid_reference(*args: object, **kwargs: object) -> None:
        pytest.fail("native linalg delegated to reference execution")

    monkeypatch.setattr(interpreter, "execute", forbid_reference)
    monkeypatch.setattr(autodiff, "jvp", forbid_reference)
    monkeypatch.setattr(autodiff, "vjp", forbid_reference)
    options: dict[str, object] = {"backend": backend, "cache": tmp_path}
    if backend == "cuda":
        options["cuda_arch"] = os.environ.get("GENERATIVEQC_TENSOR_ARCH")
    matrix = np.array([[2.0, -0.0, 1.0], [7.0, -3.0, -2.0]], dtype=dtype)
    direction = np.array([[3.0, 4.0, 5.0], [1.0, 0.0, 2.0]], dtype=dtype)
    wanted_diag = np.diagonal(matrix, offset=1)
    diag_direction = np.diagonal(direction, offset=1)
    wanted = {
        "diagonal": wanted_diag,
        "trace": np.trace(matrix, offset=-1),
        "outer": np.outer(wanted_diag, wanted_diag),
    }
    expected_jvp = {
        "diagonal": diag_direction,
        "trace": np.trace(direction, offset=-1),
        "outer": np.outer(wanted_diag, diag_direction)
        + np.outer(diag_direction, wanted_diag),
    }
    with closing(xp.compile(_linalg_cuts, **options)) as compiled:
        forward = compiled(matrix)
        assert compiled.compilation_info()["native_executables"] == 1
    primal, tangent = xp.jvp(_linalg_cuts, (matrix,), (direction,), **options)
    for name, value in wanted.items():
        np.testing.assert_array_equal(forward[name], value)
        np.testing.assert_array_equal(primal[name], value)
        np.testing.assert_array_equal(np.signbit(primal[name]), np.signbit(value))
        np.testing.assert_array_equal(tangent[name], expected_jvp[name])
    seeds = {
        "diagonal": np.array([9, 10], dtype=dtype),
        "trace": np.array(-11, dtype=dtype),
        "outer": np.array([[1, 2], [3, 4]], dtype=dtype),
    }
    _, pullback = xp.vjp(_linalg_cuts, matrix, **options)
    try:
        (replayed,) = pullback(seeds)
    finally:
        pullback.close()
    wanted_bar = np.zeros_like(matrix)
    wanted_bar[(0, 1), (1, 2)] = (
        seeds["diagonal"] + (seeds["outer"] + seeds["outer"].T) @ wanted_diag
    )
    wanted_bar[1, 0] = seeds["trace"]
    np.testing.assert_array_equal(replayed, wanted_bar)
    assert np.vdot(replayed, direction) == sum(
        np.vdot(tangent[name], seed) for name, seed in seeds.items()
    )


def test_native_cpu_linalg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _check_native_linalg("cpu", "float64", tmp_path, monkeypatch)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ARRAY_API_CUDA_TEST") != "1",
    reason="requires explicit allowed-node Slurm GPU allocation",
)
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_slurm_native_linalg(
    dtype: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    assert os.environ.get("SLURMD_NODENAME") in {
        f"{prefix}{number}" for prefix in ("n", "node") for number in range(1, 6)
    }
    _check_native_linalg("cuda", dtype, tmp_path, monkeypatch)
