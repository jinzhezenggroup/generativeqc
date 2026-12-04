"""Positional join coverage across reference replay, native CPU, and AD."""

from pathlib import Path
from typing import Any

import array_api_strict as strict
import numpy as np
import pytest
from generativeqc.experimental import array_api as xp
from generativeqc_compiler.array_api import input_array
from generativeqc_compiler.tensor import autodiff, interpreter
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.types import Index, IndexSpace, TensorSpec


@pytest.mark.parametrize("dtype", (np.float32, np.float64, np.bool_))
@pytest.mark.parametrize(
    "op,shapes,axis",
    (
        ("concat", ((2, 1, 2), (2, 0, 2), (2, 3, 2)), -2),
        ("concat", ((2, 0), (2, 0)), 0),
        ("concat", ((), (2, 3), (2, 0)), None),
        ("stack", ((2, 3), (2, 3)), -1),
        ("stack", ((), ()), 0),
        ("stack", ((0, 2),), -2),
    ),
)
def test_capture_matches_independent_array_api(
    op: str, shapes: tuple, axis: int | None, dtype: type
) -> None:
    rng = np.random.default_rng(2111)
    values = []
    for shape in shapes:
        data = rng.integers(-3, 4, size=shape).astype(dtype)
        values.append(data[..., ::-1] if data.ndim else data)
    expected = np.asarray(
        getattr(strict, op)([strict.asarray(value) for value in values], axis=axis)
    )

    def capture(*operands: Any) -> Any:
        return getattr(xp, op)(list(operands), axis=axis)

    functions = (
        lambda first: capture(first),
        lambda first, second: capture(first, second),
        lambda first, second, third: capture(first, second, third),
    )
    join = xp.compile(functions[len(values) - 1], backend="reference")

    program = Program.loads(join.lower(*values).dumps())
    feeds = dict(zip(("first", "second", "third"), values, strict=False))
    for result in (
        join(*values),
        interpreter.execute(program, feeds).outputs["output"],
    ):
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)
        assert not any(np.shares_memory(result, value) for value in values)
    join.close()


@pytest.mark.parametrize("op", (xp.concat, xp.stack))
def test_reference_promotes_real_dtypes_without_rounding_fp64(op: Any) -> None:
    left = np.array([1.5], dtype=np.float32)
    right = np.array([1.0 + 2.0**-30], dtype=np.float64)
    expected = np.asarray(
        getattr(strict, op.__name__)([strict.asarray(left), strict.asarray(right)])
    )
    compiled = xp.compile(lambda left, right: op((left, right)), backend="reference")
    result = compiled(left, right)
    assert result.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(result, expected)
    compiled.close()


@pytest.mark.parametrize("axis", (0, -1))
def test_concat_transposed_first_operand(axis: int) -> None:
    """Join by position even when the leading operand has reordered axes."""
    left = np.arange(6, dtype=np.float64).reshape(2, 3)
    right = 10.0 + np.arange(6, dtype=np.float64).reshape(3, 2)
    compiled = xp.compile(
        lambda left, right: xp.concat((xp.matrix_transpose(left), right), axis=axis),
        backend="reference",
    )
    try:
        result = compiled(left, right)
        np.testing.assert_array_equal(
            result, np.concatenate((left.T, right), axis=axis)
        )
    finally:
        compiled.close()


@pytest.mark.parametrize("backend", ("reference", "cpu"))
def test_join_differential_and_transpose(backend: str, tmp_path: Path) -> None:
    def join(left: Any, empty: Any, right: Any) -> Any:
        return xp.concat((left, empty, right, left), axis=1)

    left = np.arange(4.0).reshape(2, 2)
    empty = np.empty((2, 0))
    right = np.array([[3.0], [5.0]])
    primals = (left, empty, right)
    tangents = (0.25 - left, empty, right * -0.5)
    primal, tangent = xp.jvp(join, primals, tangents, backend=backend, cache=tmp_path)
    cotangent = np.arange(1.0, 11.0).reshape(2, 5)
    np.testing.assert_array_equal(primal, np.concatenate((*primals, left), axis=1))
    np.testing.assert_array_equal(
        tangent, np.concatenate((*tangents, tangents[0]), axis=1)
    )
    _, pullback = xp.vjp(join, *primals, backend=backend, cache=tmp_path)
    try:
        bars = pullback(cotangent)
    finally:
        pullback.close()
    np.testing.assert_array_equal(bars[0], cotangent[:, :2] + cotangent[:, 3:])
    np.testing.assert_array_equal(bars[1], empty)
    np.testing.assert_array_equal(bars[2], cotangent[:, 2:3])
    assert np.vdot(tangent, cotangent) == sum(
        np.vdot(direction, bar) for direction, bar in zip(tangents, bars, strict=True)
    )
    if backend == "reference":
        # The interpreter's AD rules are separate from generated derivative graphs.
        names = ("left", "empty", "right")
        compiled = xp.compile(join, backend="reference", differentiable=names)
        program = compiled.lower(*primals)
        compiled.close()
        feeds = dict(zip(names, primals, strict=True))
        directions = dict(zip(names, tangents, strict=True))
        seeds = {"output": cotangent}
        forward = autodiff.jvp(program, feeds, directions)
        reverse = autodiff.vjp(program, feeds, seeds)
        np.testing.assert_array_equal(forward.output_tangents["output"], tangent)
        for name, expected_bar in zip(names, bars, strict=True):
            np.testing.assert_array_equal(reverse.input_cotangents[name], expected_bar)
        assert autodiff.dot_test(program, feeds, directions, seeds).passed


def test_native_join_preserves_boolean_bytes_and_signed_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("native join fell back to reference execution")

    monkeypatch.setattr(interpreter, "execute", forbidden)
    monkeypatch.setattr(autodiff, "vjp", forbidden)

    @xp.compile(cache=tmp_path)
    def forward(value: Any) -> dict[str, Any]:
        return {
            "numbers": xp.concat((value[:, :0], value, value), axis=-1),
            "mask": xp.stack((value > 0, value < 0), axis=1),
        }

    values = np.array([[0.0, -0.0, 1.0], [3.0, -1.0, -0.0]])
    output = forward(values)
    expected = np.concatenate((values, values), axis=1)
    np.testing.assert_array_equal(
        output["numbers"].view(np.uint64), expected.view(np.uint64)
    )
    np.testing.assert_array_equal(
        output["mask"], np.stack((values > 0, values < 0), axis=1)
    )
    assert output["mask"].dtype == np.bool_
    assert forward.compilation_info()["native_executables"] == 1
    empty = np.empty((0, 3))
    assert forward(empty)["numbers"].shape == (0, 6)
    forward.close()


def test_native_stack_with_constant_direction_and_selected_adjoint(
    tmp_path: Path,
) -> None:
    def stack(left: Any, right: Any) -> Any:
        return xp.stack((left, xp.ones_like(left), right), axis=-1)

    left, right = np.array([1.0, 3.0]), np.array([4.0, 2.0])
    primal, tangent = xp.jvp(stack, (left, right), (right, -left), cache=tmp_path)
    np.testing.assert_array_equal(primal, np.stack((left, np.ones(2), right), axis=-1))
    np.testing.assert_array_equal(
        tangent, np.stack((right, np.zeros(2), -left), axis=-1)
    )
    seed = np.arange(6.0).reshape(2, 3)
    _, pullback = xp.vjp(stack, left, right, argnums=1, cache=tmp_path)
    try:
        (selected_bar,) = pullback(seed)
    finally:
        pullback.close()
    np.testing.assert_array_equal(selected_bar, seed[:, 2])


def test_invalid_capture_and_backend_boundaries(tmp_path: Path) -> None:
    values = np.ones((2, 3))
    invalid = (
        (lambda value: xp.concat([]), ValueError, "1 to 64"),
        (lambda value: xp.stack([value] * 65), ValueError, "1 to 64"),
        (lambda value: xp.concat([value, value[:, :1]]), ValueError, "matching shapes"),
        (lambda value: xp.stack([value, value[0]]), ValueError, "same shape"),
        (lambda value: xp.concat([value], axis=-3), ValueError, "axis"),
        (lambda value: xp.stack([value], axis=True), TypeError, "axis"),
        (lambda value: xp.stack([value, value > 0]), TypeError, "float"),
    )
    for function, error, match in invalid:
        with pytest.raises(error, match=match):
            xp.compile(function, backend="reference").lower(values)
    ao = Index("p", IndexSpace("ao", "ao", 2))
    annotated = input_array("ao_values", TensorSpec((ao,), role="input"))
    for op in (xp.concat, xp.stack):
        with pytest.raises(ValueError, match="scientific domains"):
            op([annotated])

    def join(value: Any) -> Any:
        return xp.concat((value, value), axis=0)

    with pytest.raises(ValueError, match="float64"):
        xp.compile(join, cache=tmp_path)(values.astype(np.float32))
    from generativeqc_compiler.common.cuda_target import cuda_target_info
    from generativeqc_compiler.tensor.cuda_emit import emit_cuda
    from generativeqc_compiler.tensor.cuda_plan import plan_cuda

    bool_program = xp.compile(join, backend="cuda", cuda_arch="sm_80").lower(
        values.astype(np.bool_)
    )
    bool_plan = plan_cuda(bool_program, cuda_target_info("sm_80"))
    assert bool_plan.precision == "bool"
    assert "unsigned char" in emit_cuda(bool_plan)
    with pytest.raises(ValueError, match="work budget"):
        xp.compile(join, max_work=1, cache=tmp_path)(values)
    with pytest.raises(ValueError, match="byte.*budget"):
        xp.compile(join, max_bytes=1, cache=tmp_path)(values)
